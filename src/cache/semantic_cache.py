"""Redis vector-similarity semantic cache (RediSearch HNSW, COSINE).

Math (see README "Semantic Cache Mathematical Specification"):
    RediSearch COSINE returns a DISTANCE  d = 1 - cos_sim  (0 = identical, 2 = opposite)
    similarity  s = 1 - d
    HIT  <=>  s >= threshold  <=>  d <= 1 - threshold          (0.95 -> d <= 0.05)

Bypass policy: queries that depend on "now" (time-relative words) or contain
personal data (emails, phone numbers, SSNs, card numbers) are NEVER read from or
written to the cache. Answers that used a live (non-deterministic) tool are not
stored either (decided by the agent, see agent/backend.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional, Protocol

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.field import NumericField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

# HNSW parameters (documented in README)
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_RUNTIME = 64


# ---------------------------------------------------------------------------
# Distance <-> similarity (the #1 audit bug lives here)
# ---------------------------------------------------------------------------
def distance_to_similarity(distance: float) -> float:
    return 1.0 - float(distance)


def is_hit(distance: float, threshold: float) -> bool:
    """threshold is a SIMILARITY. A hit needs a SMALL distance."""
    return float(distance) <= (1.0 - threshold) + 1e-9


# ---------------------------------------------------------------------------
# Bypass guards
# ---------------------------------------------------------------------------
_TEMPORAL = re.compile(
    r"\b(now|right now|currently|current|today|tonight|tomorrow|yesterday|this (morning|afternoon|evening|week|month)|"
    r"latest|live|real[- ]?time|at the moment|time is it|what time|date today|status)\b",
    re.IGNORECASE,
)
_PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"\b(\+?1[ -.]?)?\(?\d{3}\)?[ -.]?\d{3}[ -.]?\d{4}\b"),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}


def bypass_reason(query: str) -> Optional[str]:
    """Return why this query must skip the cache, or None if it is cacheable."""
    for kind, rx in _PII.items():
        if rx.search(query):
            return f"pii:{kind}"
    m = _TEMPORAL.search(query)
    if m:
        return f"time-dependent:'{m.group(0).lower()}'"
    return None


# ---------------------------------------------------------------------------
# Query normalisation (cheap, deterministic, before embedding)
# ---------------------------------------------------------------------------
_ABBREVIATIONS = {
    r"\bk8s\b": "kubernetes",
    r"\bpw\b|\bpwd\b": "password",
    r"\bdb\b": "database",
    r"\bprod\b": "production",
    r"\benv\b": "environment",
}


def normalize_query(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower().strip()
    for pattern, repl in _ABBREVIATIONS.items():
        t = re.sub(pattern, repl, t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# Embeddings (local ONNX model via fastembed: ~5-15 ms on CPU, no API cost)
# ---------------------------------------------------------------------------
class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        # threads=1: on small cloud instances (Render free = 0.1 CPU) onnxruntime would
        # otherwise spawn one thread per *host* core and the threads fight each other.
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=1)
        self.dim = int(self.embed("warm up").shape[0])

    def embed(self, text: str) -> np.ndarray:
        vec = np.asarray(next(iter(self._model.embed([text]))), dtype=np.float32)
        norm = float(np.linalg.norm(vec)) or 1.0
        return vec / norm


@lru_cache(maxsize=2)
def get_embedder(model_name: str, cache_dir: str | None = None) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(model_name, cache_dir)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
@dataclass
class CacheLookup:
    hit: bool
    similarity: Optional[float] = None
    distance: Optional[float] = None
    response: Optional[str] = None
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    original_latency_ms: float = 0.0
    matched_query: Optional[str] = None
    embed_ms: float = 0.0
    search_ms: float = 0.0
    exact_ms: float = 0.0
    path: str = "vector"  # "exact" (hash lookup, no embedding) | "vector" (KNN) | "none"
    embedding_reused: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict:
        return {
            "cached": self.hit,
            "similarity": None if self.similarity is None else round(self.similarity, 4),
            "response": self.response,
            "tokens_saved": self.tokens_saved,
        }


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        *,
        threshold: float = 0.95,
        index_name: str = "llmops:cache-idx",
        key_prefix: str = "llmops:cache:",
        ttl_seconds: int = 86_400,
        tracer: Any = None,
    ):
        if not 0.5 <= threshold <= 1.0:
            raise ValueError("threshold is a cosine SIMILARITY, e.g. 0.95 (not a distance)")
        self.redis = redis
        self.embedder = embedder
        self.threshold = threshold
        self.index_name = index_name
        self.key_prefix = key_prefix
        self.ttl_seconds = ttl_seconds
        self.tracer = tracer  # src.telemetry.tracing.Tracer (optional)
        # small in-process LRU: normalized text -> vector (skips re-embedding repeats)
        self._vec_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._vec_cache_max = 2048

    def key_for(self, query_text: str) -> str:
        return self.key_prefix + hashlib.sha256(normalize_query(query_text).encode()).hexdigest()[:24]

    # -- index ---------------------------------------------------------------
    async def ensure_index(self) -> None:
        try:
            await self.redis.ft(self.index_name).info()
            return
        except ResponseError:
            pass  # index does not exist yet
        schema = (
            TextField("query"),
            TextField("response"),
            NumericField("tokens_used"),
            NumericField("cost_usd"),
            NumericField("latency_ms"),
            NumericField("created_at"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.embedder.dim,
                    "DISTANCE_METRIC": "COSINE",
                    "M": HNSW_M,
                    "EF_CONSTRUCTION": HNSW_EF_CONSTRUCTION,
                    "EF_RUNTIME": HNSW_EF_RUNTIME,
                },
            ),
        )
        definition = IndexDefinition(prefix=[self.key_prefix], index_type=IndexType.HASH)
        try:
            await self.redis.ft(self.index_name).create_index(schema, definition=definition)
        except ResponseError as exc:  # another worker created it first
            if "already exists" not in str(exc).lower():
                raise

    async def drop_index(self, delete_documents: bool = True) -> None:
        try:
            await self.redis.ft(self.index_name).dropindex(delete_documents=delete_documents)
        except ResponseError:
            pass

    # -- embedding -------------------------------------------------------------
    def _embed_sync(self, text: str) -> np.ndarray:
        """Runs in a worker thread (ONNX inference is CPU-bound and must not block the event loop)."""
        if self.tracer is None:
            return self.embedder.embed(normalize_query(text))
        with self.tracer.span("Embedding Generation", as_type="embedding",
                              model=getattr(self.embedder, "model_name", "embedder"), input=text) as s:
            vec = self.embedder.embed(normalize_query(text))
            s.update(metadata={"dim": int(vec.shape[0])})
            return vec

    async def _embed(self, text: str) -> tuple[np.ndarray, float]:
        norm = normalize_query(text)
        cached = self._vec_cache.get(norm)
        if cached is not None:
            self._vec_cache.move_to_end(norm)
            return cached, 0.0
        t0 = time.perf_counter()
        # asyncio.to_thread COPIES contextvars, so the "Embedding Generation" span created in
        # the worker thread stays a child of "Semantic Cache Lookup".
        # loop.run_in_executor(None, ...) does NOT copy them -> orphaned span (audit Bug 2).
        vec = await asyncio.to_thread(self._embed_sync, text)
        self._vec_cache[norm] = vec
        if len(self._vec_cache) > self._vec_cache_max:
            self._vec_cache.popitem(last=False)
        return vec, (time.perf_counter() - t0) * 1000

    # -- read ------------------------------------------------------------------
    async def lookup(self, query_text: str) -> CacheLookup:
        # Tier 1: exact (normalized) repeat -> one HMGET, no embedding, no ANN search.
        t0 = time.perf_counter()
        row = await self.redis.hmget(self.key_for(query_text),
                                     ["response", "tokens_used", "cost_usd", "latency_ms", "query"])
        exact_ms = (time.perf_counter() - t0) * 1000
        if row and row[0] is not None:
            dec = [v.decode() if isinstance(v, bytes) else v for v in row]
            return CacheLookup(hit=True, similarity=1.0, distance=0.0, response=dec[0],
                               tokens_saved=int(float(dec[1] or 0)), cost_saved_usd=float(dec[2] or 0),
                               original_latency_ms=float(dec[3] or 0), matched_query=dec[4],
                               exact_ms=exact_ms, path="exact")

        # Tier 2: semantic match -> embedding + HNSW KNN.
        reused = normalize_query(query_text) in self._vec_cache
        vec, embed_ms = await self._embed(query_text)
        t0 = time.perf_counter()
        q = (
            Query("*=>[KNN 1 @embedding $vec AS distance]")
            .sort_by("distance")
            .return_fields("query", "response", "tokens_used", "cost_usd", "latency_ms", "distance")
            .paging(0, 1)
            .dialect(2)
        )
        res = await self.redis.ft(self.index_name).search(q, query_params={"vec": vec.tobytes()})
        search_ms = (time.perf_counter() - t0) * 1000
        common = dict(embed_ms=embed_ms, search_ms=search_ms, exact_ms=exact_ms, embedding_reused=reused)
        if not res.docs:
            return CacheLookup(hit=False, path="none", **common)

        doc = res.docs[0]
        distance = float(doc.distance)
        similarity = distance_to_similarity(distance)
        if not is_hit(distance, self.threshold):
            return CacheLookup(hit=False, similarity=similarity, distance=distance,
                               matched_query=doc.query, path="vector", **common)
        return CacheLookup(
            hit=True,
            similarity=similarity,
            distance=distance,
            response=doc.response,
            tokens_saved=int(float(doc.tokens_used)),
            cost_saved_usd=float(doc.cost_usd),
            original_latency_ms=float(doc.latency_ms),
            matched_query=doc.query,
            path="vector",
            **common,
        )

    async def get(self, query_text: str) -> Optional[dict]:
        """Spec API: the cached payload on a hit, else None."""
        r = await self.lookup(query_text)
        return r.as_payload() if r.hit else None

    # -- write -----------------------------------------------------------------
    async def set(
        self,
        query_text: str,
        response_text: str,
        tokens_used: int,
        ttl: Optional[int] = None,
        *,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        vector: Optional[np.ndarray] = None,
    ) -> str:
        if vector is None:
            vector, _ = await self._embed(query_text)
        key = self.key_for(query_text)
        mapping = {
            "query": query_text,
            "response": response_text,
            "tokens_used": int(tokens_used),
            "cost_usd": float(cost_usd),
            "latency_ms": float(latency_ms),
            "created_at": time.time(),
            "embedding": np.asarray(vector, dtype=np.float32).tobytes(),
        }
        pipe = self.redis.pipeline(transaction=True)
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, int(ttl or self.ttl_seconds))
        await pipe.execute()
        return key

    async def size(self) -> int:
        info = await self.redis.ft(self.index_name).info()
        return int(info.get("num_docs", 0))


def dumps_payload(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False)
