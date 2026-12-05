"""The model client against a fake Ollama server: cache, endpoints and failures."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from corpus_prep.config import ModelsConfig
from corpus_prep.llm import LLMClient, LLMError, PromptTooLong

SCHEMA = {"type": "object", "properties": {"echo": {"type": "string"}}, "required": ["echo"]}


class FakeOllama:
    """Answers /api/chat with ``{"echo": <the user prompt>}`` and records what it saw."""

    def __init__(self, delay=0.0, content=None, done_reason="stop", models=("qwen3:4b",)):
        fake = self
        self.bodies, self.unloads, self.in_flight, self.max_in_flight = [], [], 0, 0
        lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload):
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send({"models": [{"name": m, "digest": f"sha-{m}"} for m in models]})
                else:
                    self._send({"version": "0.0.test"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/generate":
                    fake.unloads.append(body)
                    self._send({"done": True})
                    return
                with lock:
                    fake.bodies.append(body)
                    fake.in_flight += 1
                    fake.max_in_flight = max(fake.max_in_flight, fake.in_flight)
                time.sleep(delay)
                text = content
                if text is None:
                    text = json.dumps({"echo": body["messages"][-1]["content"]})
                with lock:
                    fake.in_flight -= 1
                self._send({"message": {"content": text}, "done_reason": done_reason})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def servers():
    made = []

    def make(**kwargs):
        made.append(FakeOllama(**kwargs))
        return made[-1]

    yield make
    for server in made:
        server.close()


def client(tmp_path, *servers, **changes):
    cfg = {
        "generator": "qwen3:4b",
        "endpoints": [s.url for s in servers],
        "temperature": 0,
        "num_ctx": 8192,
        "max_output_tokens": 512,
        "think": False,
        "timeout_s": 5,
        "retries": 0,
        "unload_every": 0,
        "votes": 1,
        "vote_temperature": 0.7,
        "min_vote_share": 0.6,
    }
    return LLMClient(ModelsConfig(**{**cfg, **changes}), seed=42, cache_dir=str(tmp_path))


@pytest.mark.parametrize(
    "picks, need_majority, expected",
    [
        (["a", "b", "a"], True, {"tool": "a", "note": "A"}),
        (["b", "a", "a"], True, {"tool": "a", "note": "A"}),
        (["a", "b", "c"], True, None),  # no answer has 60% of the votes
        (["b", "a", "c"], False, {"tool": "b", "note": "B"}),  # a tie goes to the first seed
    ],
)
def test_choose_returns_the_most_picked_answer(tmp_path, servers, monkeypatch, picks, need_majority, expected):
    llm = client(tmp_path, servers(), votes=3)
    sent, answers = [], iter({"tool": p, "note": p.upper()} for p in picks)
    monkeypatch.setattr(llm, "ask", lambda prompt, schema, **kw: sent.append(kw) or next(answers))
    if expected is None:
        with pytest.raises(LLMError, match="no majority"):
            llm.choose("q", {}, ("tool",), need_majority=need_majority)
    else:
        assert llm.choose("q", {}, ("tool",), need_majority=need_majority) == expected
    assert sent == [{"seed": seed, "temperature": 0.7} for seed in (42, 43, 44)]


def test_one_vote_is_a_plain_question(tmp_path, servers):
    server = servers()
    llm = client(tmp_path, server)
    assert llm.choose("q", {}, ("echo",)) == llm.ask("q", {}) == {"echo": "q"}
    assert len(server.bodies) == 1 and server.bodies[0]["options"]["temperature"] == 0


def test_repeat_question_is_served_from_cache(tmp_path, servers):
    server = servers()
    llm = client(tmp_path, server)
    assert llm.ask("hello", SCHEMA) == {"echo": "hello"}
    assert llm.ask("hello", SCHEMA) == {"echo": "hello"}
    assert len(server.bodies) == 1
    assert llm.stats == {"requests": 2, "cache_hits": 1}


def test_cache_survives_a_new_client(tmp_path, servers):
    """A restarted Kaggle session must resume from disk without calling the model."""
    server = servers()
    client(tmp_path, server).ask("hello", SCHEMA)
    assert client(tmp_path, server).ask("hello", SCHEMA) == {"echo": "hello"}
    assert len(server.bodies) == 1


@pytest.mark.parametrize(
    "second_call",
    [
        {"seed": 7},
        {"system": "be brief"},
        {"schema": {**SCHEMA, "required": []}},
    ],
)
def test_changed_request_is_not_a_cache_hit(tmp_path, servers, second_call):
    server = servers()
    llm = client(tmp_path, server)
    llm.ask("hello", SCHEMA)
    schema = second_call.pop("schema", SCHEMA)
    llm.ask("hello", schema, **second_call)
    assert len(server.bodies) == 2


def test_cache_does_not_depend_on_the_endpoint(tmp_path, servers):
    first, second = servers(), servers()
    client(tmp_path, first).ask("hello", SCHEMA)
    client(tmp_path, second).ask("hello", SCHEMA)
    assert len(second.bodies) == 0


def test_map_uses_every_endpoint_one_request_each(tmp_path, servers):
    """Two servers share the work, and neither ever holds two requests at once."""
    a, b = servers(delay=0.05), servers(delay=0.05)
    llm = client(tmp_path, a, b)
    prompts = [f"p{i}" for i in range(12)]
    answers = llm.map(lambda p: llm.ask(p, SCHEMA)["echo"], prompts)
    assert answers == prompts
    assert a.bodies and b.bodies
    assert len(a.bodies) + len(b.bodies) == 12
    assert a.max_in_flight == 1 and b.max_in_flight == 1


def test_cut_off_answer_fails_and_is_not_cached(tmp_path, servers):
    server = servers(done_reason="length", content='{"echo": "hel')
    llm = client(tmp_path, server)
    for _ in range(2):
        with pytest.raises(LLMError, match="cut off"):
            llm.ask("hello", SCHEMA)
    assert len(server.bodies) == 2


def test_prompt_over_the_window_is_not_sent(tmp_path, servers):
    server = servers()
    llm = client(tmp_path, server, num_ctx=1024, max_output_tokens=24)
    with pytest.raises(PromptTooLong):
        llm.ask("word " * 1000, SCHEMA)
    assert server.bodies == []


def test_model_is_unloaded_every_n_sent_requests(tmp_path, servers):
    """Cache hits send nothing, so they must not count towards an unload."""
    server = servers()
    llm = client(tmp_path, server, unload_every=2)
    for prompt in ("a", "b", "a", "a", "c", "d", "e"):
        llm.ask(prompt, SCHEMA)
    assert len(server.bodies) == 5
    assert server.unloads == [{"model": "qwen3:4b", "keep_alive": 0}] * 2


def test_describe_reports_digest_or_missing_model(tmp_path, servers):
    has, lacks = servers(), servers(models=("gemma3:4b",))
    info = client(tmp_path, has).describe()
    assert info["endpoints"][has.url] == {"digest": "sha-qwen3:4b", "ollama_version": "0.0.test"}
    with pytest.raises(LLMError, match="gemma3:4b"):
        client(tmp_path, has, lacks).describe()
