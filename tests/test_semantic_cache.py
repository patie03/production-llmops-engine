"""Semantic cache: exact hits, paraphrase hits, dissimilar misses, bypass, and the distance math."""

from __future__ import annotations

import pytest

from src.agent.backend import Agent
from src.cache.semantic_cache import bypass_reason, distance_to_similarity, is_hit, normalize_query
from src.config import Settings
from src.telemetry.tracing import Tracer
from tests.fakes import FakeLLM

STORED_Q = "How do I reset my password?"
STORED_A = "Go to https://sso.acme.internal/reset, confirm with MFA, and pick a 14+ character password."
# Paraphrase pair chosen from scripts/calibrate_threshold.py (bge-small: 0.977 similarity).
K8S_Q = "How do I request access to the staging Kubernetes cluster?"
K8S_A = "Open a 'K8s Staging Access' ticket, get team-lead approval, then run `opsctl login --cluster staging`."
PARAPHRASE_Q = "What is the procedure to get access to the staging k8s cluster?"
UNRELATED_Q = "Which VPN gateway should the US-West office use?"


# ----------------------------------------------------------------------------- live Redis tests
@pytest.mark.redis
async def test_1_exact_match_hit(semantic_cache):
    await semantic_cache.set(STORED_Q, STORED_A, tokens_used=310, cost_usd=0.0001)
    payload = await semantic_cache.get(STORED_Q)
    assert payload is not None
    assert payload["cached"] is True
    assert payload["similarity"] > 0.99
    assert payload["response"] == STORED_A
    assert payload["tokens_saved"] == 310


@pytest.mark.redis
async def test_2_semantic_paraphrase_hit(semantic_cache):
    await semantic_cache.set(K8S_Q, K8S_A, tokens_used=420)
    r = await semantic_cache.lookup(PARAPHRASE_Q)
    assert r.hit is True, f"similarity was {r.similarity}"
    assert r.similarity >= 0.95
    assert r.response == K8S_A
    assert r.matched_query == K8S_Q


@pytest.mark.redis
async def test_3_dissimilar_query_miss(semantic_cache):
    await semantic_cache.set(STORED_Q, STORED_A, tokens_used=310)
    r = await semantic_cache.lookup(UNRELATED_Q)
    assert r.hit is False
    assert r.similarity is not None and r.similarity < 0.80
    assert await semantic_cache.get(UNRELATED_Q) is None


@pytest.mark.redis
async def test_4_force_refresh_bypasses_cache(semantic_cache, test_settings):
    llm = FakeLLM()
    agent = Agent(test_settings, semantic_cache, Tracer(test_settings), llm)
    q = "How do I request access to the staging Kubernetes cluster?"

    first = await agent.run(q, "s1")
    assert first.cached is False and first.stored_in_cache is True
    calls_after_first = llm.calls

    second = await agent.run(q, "s1")
    assert second.cached is True and llm.calls == calls_after_first  # served from Redis, no LLM call

    forced = await agent.run(q, "s1", force_refresh=True)
    assert forced.cached is False
    assert forced.cache_bypass_reason == "force_refresh"
    assert llm.calls > calls_after_first  # fresh generation happened
    assert forced.response != second.response  # new text, not the cached copy


# ----------------------------------------------------------------------------- offline math & guards
def test_distance_is_not_similarity():
    """Audit Bug 1 guard: RediSearch COSINE returns DISTANCE (0 = identical)."""
    assert distance_to_similarity(0.0) == 1.0
    assert is_hit(0.03, threshold=0.95) is True   # similarity 0.97
    assert is_hit(0.05, threshold=0.95) is True   # exactly at the threshold
    assert is_hit(0.06, threshold=0.95) is False  # similarity 0.94
    assert is_hit(0.95, threshold=0.95) is False  # the inverted bug would call this a hit


def test_threshold_must_be_a_similarity():
    with pytest.raises(ValueError):
        Settings(semantic_cache_threshold=0.05, _env_file=None)
    assert Settings(semantic_cache_threshold=0.95, _env_file=None).max_cosine_distance == 0.05


@pytest.mark.parametrize("q,expected", [
    ("What time is it right now?", "time-dependent"),
    ("Is payments-api healthy today?", "time-dependent"),
    ("Reset the password for jane.doe@acme.com", "pii:email"),
    ("My SSN is 123-45-6789, update my file", "pii:ssn"),
    ("How do I reset my password?", None),
])
def test_bypass_guard_blocks_dynamic_and_personal_queries(q, expected):
    reason = bypass_reason(q)
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and reason.startswith(expected)


def test_normalize_query_expands_abbreviations():
    assert normalize_query("Access to staging K8s env?") == "access to staging kubernetes environment"


@pytest.mark.redis
async def test_exact_repeat_uses_fast_path_without_embedding(semantic_cache):
    """Latency fix: an exact (normalized) repeat is one Redis HMGET; no embedding, no ANN search."""
    await semantic_cache.set(K8S_Q, K8S_A, tokens_used=420)
    calls = {"n": 0}
    real = semantic_cache.embedder.embed

    def counting(text):
        calls["n"] += 1
        return real(text)

    semantic_cache.embedder.embed = counting
    semantic_cache._vec_cache.clear()
    try:
        r = await semantic_cache.lookup("how do I request access to the staging kubernetes cluster")
        assert r.hit and r.path == "exact" and r.similarity == 1.0
        assert calls["n"] == 0
        # a paraphrase still needs one embedding... but only the first time
        await semantic_cache.lookup(PARAPHRASE_Q)
        await semantic_cache.lookup(PARAPHRASE_Q)
        assert calls["n"] == 1
    finally:
        semantic_cache.embedder.embed = real
