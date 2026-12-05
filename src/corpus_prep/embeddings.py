"""Sentence embeddings from Ollama, cached on disk."""

import hashlib
import os
import sqlite3
import threading

import numpy as np

from corpus_prep.config import EmbeddingsConfig
from corpus_prep.llm import request_json


class Embedder:
    """Turns texts into vectors. Texts with similar meaning get similar vectors.

    Vectors are rounded and cached under a hash of the model name and the
    text. ``on_cpu`` runs the model on the CPU, so the numbers are the same
    on every machine.
    """

    def __init__(self, cfg: EmbeddingsConfig, cache_dir: str):
        self.cfg = cfg
        os.makedirs(cache_dir, exist_ok=True)
        self._db = sqlite3.connect(os.path.join(cache_dir, "embeddings.sqlite"), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one row per text, in the order given. Safe to call from several threads."""
        with self._lock:
            return self._embed(texts)

    def _embed(self, texts: list[str]) -> np.ndarray:
        texts = [(self.cfg.prefix + t)[: self.cfg.max_chars] for t in texts]
        keys = [hashlib.sha256(f"{self.cfg.model}\n{t}".encode()).hexdigest() for t in texts]
        vectors = {}
        for key in set(keys):
            row = self._db.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone()
            if row:
                vectors[key] = np.frombuffer(row[0], dtype=np.float32)

        missing = sorted({(k, t) for k, t in zip(keys, texts, strict=True) if k not in vectors})
        for start in range(0, len(missing), self.cfg.batch_size):
            batch = missing[start : start + self.cfg.batch_size]
            body = {"model": self.cfg.model, "input": [t for _, t in batch]}
            if self.cfg.on_cpu:
                body["options"] = {"num_gpu": 0}
            reply = request_json(
                f"{self.cfg.endpoint.rstrip('/')}/api/embed",
                body,
                timeout=self.cfg.timeout_s,
                retries=self.cfg.retries,
            )
            for (key, _), vector in zip(batch, reply["embeddings"], strict=True):
                vectors[key] = np.round(np.asarray(vector, dtype=np.float32), 5)
                self._db.execute(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?)", (key, vectors[key].tobytes())
                )
            self._db.commit()
        return np.stack([vectors[k] for k in keys]) if keys else np.zeros((0, 0), np.float32)


def unit(vectors) -> np.ndarray:
    """Return the rows scaled to length 1, so a dot product is a cosine."""
    X = np.asarray(vectors, dtype=float)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def merge_similar(counts: dict[str, int], embedder, threshold: float) -> dict[str, str]:
    """Map each string to the most frequent string that means about the same.

    Strings go from most to least frequent. Each joins the first earlier
    string with a cosine of at least ``threshold``, or stays itself.
    """
    names = sorted(counts, key=lambda s: (-counts[s], s))
    if not names:
        return {}
    X = unit(embedder.embed(names))
    leaders, same = [], {}
    for k, name in enumerate(names):
        match = next((j for j in leaders if X[k] @ X[j] >= threshold), None)
        if match is None:
            leaders.append(k)
        same[name] = names[k if match is None else match]
    return same
