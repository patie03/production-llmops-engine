"""Health endpoint, end-to-end API flow, latency budget, and container hardening checks."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.main import create_app
from tests.conftest import _redis_url
from tests.fakes import FakeEmbedder, FakeLLM, InMemoryCache

ROOT = Path(__file__).resolve().parents[1]


def _settings(**kw) -> Settings:
    base = dict(openai_api_key="sk-test", langfuse_public_key="", langfuse_secret_key="", _env_file=None)
    base.update(kw)
    return Settings(**base)


# ----------------------------------------------------------------------------- Test 6 (real Redis)
@pytest.mark.redis
def test_6_health_endpoint_confirms_redis(redis_client):
    run = uuid.uuid4().hex[:8]
    settings = _settings(redis_url=_redis_url(), cache_index_name=f"llmops-test:{run}:idx",
                         cache_key_prefix=f"llmops-test:{run}:")
    app = create_app(settings=settings, embedder=FakeEmbedder(), llm=FakeLLM())
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "ok"
        assert body["redis"] == "connected"
        assert body["vector_index"] == settings.cache_index_name
        assert body["redis_ping_ms"] < 1000
        # cleanup the throw-away index
        import asyncio
        asyncio.run(_drop(settings))


async def _drop(settings):
    from redis.asyncio import Redis

    r = Redis.from_url(settings.redis_url.get_secret_value())
    try:
        await r.ft(settings.cache_index_name).dropindex(delete_documents=True)
    except Exception:
        pass
    await r.aclose()


# ----------------------------------------------------------------------------- offline API tests
def test_health_reports_503_when_redis_is_down():
    app = create_app(settings=_settings(redis_url="redis://127.0.0.1:1/0"), embedder=FakeEmbedder(),
                     llm=FakeLLM(), cache=InMemoryCache())
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 503
        assert r.json()["redis"].startswith("unreachable")


def test_cache_hit_latency_budget_and_api_contract(monkeypatch):
    """Miss -> hit through the real HTTP API. The hit must answer in < 25 ms of server time."""
    import src.main as main

    async def _no_stats(*_a, **_k):
        return None

    monkeypatch.setattr(main, "_record_stats", _no_stats)
    llm, cache = FakeLLM(), InMemoryCache()
    app = create_app(settings=_settings(redis_url="redis://127.0.0.1:1/0"), embedder=FakeEmbedder(),
                     llm=llm, cache=cache)
    with TestClient(app) as client:
        q = {"message": "How do I request access to the staging Kubernetes cluster?", "session_id": "t"}
        miss = client.post("/api/chat", json=q).json()
        hit = client.post("/api/chat", json=q).json()
        forced = client.post("/api/chat", json={**q, "force_refresh": True}).json()
    assert miss["cached"] is False and miss["prompt_tokens"] > 0 and miss["cost_usd"] > 0
    assert hit["cached"] is True and hit["similarity"] > 0.99 and hit["cost_usd"] == 0
    assert hit["latency_ms"] < 25
    assert forced["cached"] is False and forced["cache_bypass_reason"] == "force_refresh"
    assert llm.calls == 4  # 2 for the miss, 0 for the hit, 2 for the forced refresh


def test_live_tool_answers_are_never_cached(monkeypatch):
    """Cache-pollution guard: answers built from the LIVE status tool must not be stored."""
    import src.main as main

    async def _no_stats(*_a, **_k):
        return None

    monkeypatch.setattr(main, "_record_stats", _no_stats)
    cache = InMemoryCache()
    app = create_app(settings=_settings(redis_url="redis://127.0.0.1:1/0"), embedder=FakeEmbedder(),
                     llm=FakeLLM(tool="get_service_status", args={"service": "payments-api"}), cache=cache)
    with TestClient(app) as client:
        r = client.post("/api/chat", json={"message": "Give me the payments-api health"}).json()
    assert r["stored_in_cache"] is False and cache.rows == []


# ----------------------------------------------------------------------------- container hardening
def test_dockerfile_is_multistage_and_non_root():
    df = (ROOT / "Dockerfile").read_text()
    assert len(re.findall(r"^FROM\s", df, re.M)) >= 2, "multi-stage build expected"
    assert re.search(r"^USER\s+appuser", df, re.M), "container must not run as root"
    assert "HEALTHCHECK" in df
    assert not re.search(r"COPY\s+\.env", df), ".env must never be copied into an image layer"


def test_dockerignore_keeps_secrets_out_of_the_build_context():
    ignored = (ROOT / ".dockerignore").read_text().split()
    for entry in (".env", ".venv", "__pycache__", ".git"):
        assert entry in ignored, f"{entry} missing from .dockerignore"


def test_compose_has_healthchecks_and_private_redis():
    compose = (ROOT / "docker-compose.yml").read_text()
    assert compose.count("healthcheck:") >= 2
    assert "condition: service_healthy" in compose
    assert "127.0.0.1:6379:6379" in compose  # Redis never exposed on public interfaces


# ----------------------------------------------------------------------------- deployed service
@pytest.mark.skipif(not os.getenv("LIVE_BASE_URL"), reason="set LIVE_BASE_URL to check the cloud deployment")
def test_live_cloud_health():
    r = httpx.get(os.environ["LIVE_BASE_URL"].rstrip("/") + "/health", timeout=90)
    assert r.status_code == 200 and r.json()["redis"] == "connected"
