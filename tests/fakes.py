"""Offline fakes: an LLM that calls one tool then answers, and an in-memory cache."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Optional

import numpy as np

from src.cache.semantic_cache import CacheLookup, distance_to_similarity, is_hit, normalize_query


class FakeEmbedder:
    """Bag-of-words hashing embedder: same words -> same vector. Good enough for logic tests."""

    dim = 64

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in normalize_query(text).split():
            v[hash(w) % self.dim] += 1.0
        n = float(np.linalg.norm(v)) or 1.0
        return v / n


class InMemoryCache:
    """Same contract as SemanticCache (lookup/set), brute-force cosine instead of HNSW."""

    def __init__(self, threshold: float = 0.95, embedder: Optional[FakeEmbedder] = None):
        self.threshold = threshold
        self.embedder = embedder or FakeEmbedder()
        self.rows: list[dict] = []
        self.lookups = 0
        self.index_name = "in-memory"
        self.tracer = None

    def _embed_sync(self, text: str):
        if self.tracer is None:
            return self.embedder.embed(text)
        with self.tracer.span("Embedding Generation", as_type="embedding", model="fake", input=text):
            return self.embedder.embed(text)

    async def ensure_index(self) -> None:
        return None

    async def size(self) -> int:
        return len(self.rows)

    async def lookup(self, query_text: str) -> CacheLookup:
        self.lookups += 1
        q = await asyncio.to_thread(self._embed_sync, query_text)
        if not self.rows:
            return CacheLookup(hit=False, embed_ms=0.4, search_ms=0.2, path="none")
        best = max(self.rows, key=lambda r: float(np.dot(q, r["vec"])))
        distance = 1.0 - float(np.dot(q, best["vec"]))
        sim = distance_to_similarity(distance)
        if not is_hit(distance, self.threshold):
            return CacheLookup(hit=False, similarity=sim, distance=distance, embed_ms=0.4, search_ms=0.2)
        return CacheLookup(hit=True, similarity=sim, distance=distance, response=best["response"],
                           tokens_saved=best["tokens"], cost_saved_usd=best["cost"],
                           original_latency_ms=best["latency"], matched_query=best["query"],
                           embed_ms=0.4, search_ms=0.2)

    async def set(self, query_text: str, response_text: str, tokens_used: int, ttl=None, *, cost_usd=0.0,
                  latency_ms=0.0, vector=None) -> str:
        self.rows.append({"query": query_text, "response": response_text, "tokens": tokens_used,
                          "cost": cost_usd, "latency": latency_ms, "vec": self.embedder.embed(query_text)})
        return f"mem:{len(self.rows)}"


def _usage(p, c):
    return SimpleNamespace(prompt_tokens=p, completion_tokens=c, total_tokens=p + c)


def _tool_call(name: str, args: dict, i: int = 1):
    return SimpleNamespace(id=f"call_{i}", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                           model_dump=lambda: {"id": f"call_{i}", "type": "function",
                                               "function": {"name": name, "arguments": json.dumps(args)}})


class FakeLLM:
    """Round 1: asks for a tool. Round 2: answers. Counts calls so tests can prove a cache hit skipped it."""

    def __init__(self, tool: str = "search_policies", args: Optional[dict] = None, answer: str = "Fresh answer."):
        self.calls = 0
        self.tool, self.args, self.answer = tool, args or {"topic": "kubernetes access"}, answer
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls += 1
        has_tool_result = any(m.get("role") == "tool" for m in kwargs["messages"])
        if not has_tool_result:
            msg = SimpleNamespace(content=None, tool_calls=[_tool_call(self.tool, self.args)])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=_usage(180, 20))
        msg = SimpleNamespace(content=f"{self.answer} (call {self.calls})", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=_usage(260, 45))
