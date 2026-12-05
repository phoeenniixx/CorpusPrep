"""The model client. The one place in the pipeline that talks to Ollama."""

import hashlib
import json
import os
import queue
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from corpus_prep.config import ModelsConfig

#: counts over every client of this process, for the timing line the CLI prints
TOTALS = {"requests": 0, "cache_hits": 0, "model_seconds": 0.0}


class LLMError(RuntimeError):
    """A request that got no usable answer."""


class PromptTooLong(LLMError):
    """The prompt does not fit the context window. The caller must shorten it."""


class LLMClient:
    """Sends one question at a time to a model and caches every answer.

    Each request carries a JSON schema, and Ollama returns only JSON that
    fits it. Answers are stored on disk under a hash of the request, so a
    rerun reads them back and does not call the model.

    With several endpoints, each one handles a single request at a time and
    ``map`` spreads independent work across them. Which endpoint answered is
    not part of the cache key, so it has no effect on the output.

    Parameters
    ----------
    cfg : ModelsConfig
        Model name, endpoints and sampling settings.
    seed : int
        The default sampling seed of every request.
    cache_dir : str
        Directory of the response cache.

    Attributes
    ----------
    stats : dict
        Counts of ``requests`` answered and of ``cache_hits`` among them.
    """

    def __init__(self, cfg: ModelsConfig, seed: int, cache_dir: str):
        self.cfg = cfg
        self.seed = seed
        self.stats = {"requests": 0, "cache_hits": 0}
        self._sent: dict[str, int] = {}  # requests sent per endpoint, touched only while it is held
        self._free = queue.Queue()
        for endpoint in cfg.endpoints:
            self._free.put(endpoint.rstrip("/"))
        os.makedirs(cache_dir, exist_ok=True)
        self._db = sqlite3.connect(os.path.join(cache_dir, "llm.sqlite"), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, answer TEXT)")
        self._lock = threading.Lock()

    def choose(self, prompt: str, schema: dict, fields: tuple[str, ...], *, need_majority: bool = True) -> dict:
        """Ask a question ``votes`` times and return the most picked answer.

        Each of ``fields`` gets the value most of the answers gave it, and a
        tie goes to the value seen first. The other fields come from the
        first answer that has all those values, or from the first answer.
        With ``need_majority``, the first of ``fields`` must reach
        ``min_vote_share`` of the answers, or ``LLMError`` is raised.

        The answers are sampled at ``vote_temperature`` with seeds counted
        up from the client's seed. With ``votes`` at 1 this is ``ask``.
        """
        if self.cfg.votes <= 1:
            return self.ask(prompt, schema)
        answers = [
            self.ask(prompt, schema, seed=self.seed + k, temperature=self.cfg.vote_temperature)
            for k in range(self.cfg.votes)
        ]
        won = {}
        for n, field in enumerate(fields):
            # Counter keeps first-seen order, so most_common breaks a tie by the earliest seed
            [(value, count)] = Counter(json.dumps(a[field], sort_keys=True) for a in answers).most_common(1)
            if n == 0 and need_majority and count / len(answers) < self.cfg.min_vote_share:
                raise LLMError(f"no majority for {field}, the top answer has {count} of {len(answers)} votes")
            won[field] = json.loads(value)
        match = next((a for a in answers if all(a[f] == v for f, v in won.items())), answers[0])
        return {**match, **won}

    def ask(self, prompt: str, schema: dict, *, system: str | None = None, seed=None, temperature=None) -> dict:
        """Return the model's answer to ``prompt`` as a dict that fits ``schema``.

        Raises ``PromptTooLong`` when the prompt cannot fit the context
        window, and ``LLMError`` when the server fails or the answer is cut
        off. A failed request is not cached.
        """
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body = {
            "model": self.cfg.generator,
            "messages": messages,
            "format": schema,
            "think": self.cfg.think,
            "stream": False,
            "options": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "seed": self.seed if seed is None else seed,
                "num_ctx": self.cfg.num_ctx,
                "num_predict": self.cfg.max_output_tokens,
            },
        }
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

        with self._lock:
            self.stats["requests"] += 1
            TOTALS["requests"] += 1
            row = self._db.execute("SELECT answer FROM responses WHERE key = ?", (key,)).fetchone()
            if row:
                self.stats["cache_hits"] += 1
                TOTALS["cache_hits"] += 1
                return json.loads(row[0])

        room = self.cfg.num_ctx - self.cfg.max_output_tokens
        if sum(len(m["content"]) for m in messages) / 3 > room:
            raise PromptTooLong(f"prompt is over about {room} tokens")

        endpoint = self._free.get()
        try:
            started = time.monotonic()
            reply = self._post(f"{endpoint}/api/chat", body)
            with self._lock:
                TOTALS["model_seconds"] += time.monotonic() - started
            self._sent[endpoint] = self._sent.get(endpoint, 0) + 1
            if self.cfg.unload_every and self._sent[endpoint] % self.cfg.unload_every == 0:
                # Ollama's RAM use grows with every request. Unloading frees it,
                # and the next request reloads the model.
                self._post(f"{endpoint}/api/generate", {"model": self.cfg.generator, "keep_alive": 0})
        finally:
            self._free.put(endpoint)

        if reply.get("done_reason") == "length":
            raise LLMError(f"answer cut off at {self.cfg.max_output_tokens} tokens")
        try:
            answer = json.loads(reply["message"]["content"])
        except (KeyError, json.JSONDecodeError) as exc:
            raise LLMError(f"answer is not JSON: {str(reply)[:200]}") from exc

        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, json.dumps(answer))
            )
            self._db.commit()
        return answer

    def map(self, fn, items) -> list:
        """Run ``fn(item)`` for every item, one worker per endpoint, results in input order.

        ``fn`` handles one conversation and calls ``ask`` as often as it
        needs. The steps inside one conversation therefore stay in order
        while different conversations run side by side.
        """
        with ThreadPoolExecutor(max_workers=len(self.cfg.endpoints)) as pool:
            return list(pool.map(fn, items))

    def describe(self) -> dict:
        """Return the model digest and Ollama version, for the manifest.

        Raises ``LLMError`` when an endpoint does not have the model.
        """
        info = {"model": self.cfg.generator, "endpoints": {}}
        for endpoint in (e.rstrip("/") for e in self.cfg.endpoints):
            tags = self._get(f"{endpoint}/api/tags")["models"]
            digests = {m["name"]: m["digest"] for m in tags}
            if self.cfg.generator not in digests:
                raise LLMError(
                    f"model {self.cfg.generator!r} is missing on {endpoint}, "
                    f"which has {sorted(digests)}"
                )
            info["endpoints"][endpoint] = {
                "digest": digests[self.cfg.generator],
                "ollama_version": self._get(f"{endpoint}/api/version")["version"],
            }
        return info

    def _get(self, url: str) -> dict:
        return request_json(url, timeout=self.cfg.timeout_s, retries=self.cfg.retries)

    def _post(self, url: str, body: dict) -> dict:
        return request_json(url, body, timeout=self.cfg.timeout_s, retries=self.cfg.retries)


def request_json(url: str, body: dict | None = None, *, timeout: float, retries: int) -> dict:
    """GET ``url``, or POST ``body`` to it as JSON, and return the JSON reply.

    A connection failure is tried again up to ``retries`` times. An HTTP error
    is not, because the server answered and would answer the same again.
    """
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:300]
            raise LLMError(f"{url} returned {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise LLMError(f"{url} failed: {exc}") from exc
            time.sleep(2**attempt)


def load_prompt(name: str) -> str:
    """Return the text of a prompt template from the ``prompts`` folder."""
    path = os.path.join(os.path.dirname(__file__), "prompts", name)
    with open(path, encoding="utf-8") as f:
        return f.read()
