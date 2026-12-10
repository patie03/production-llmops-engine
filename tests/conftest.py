"""Shared fixtures.

Tests marked `redis` need a Redis with the Search module (RediSearch):
  - local:  docker compose up -d redis      (REDIS_URL=redis://localhost:6379/0)
  - cloud:  your Redis Cloud URL in .env
They use their own throw-away index + key prefix and delete it afterwards.
"""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from src.config import Settings, get_settings


def _redis_url() -> str:
    # docker compose uses the hostname "redis"; from the host machine that is localhost.
    url = os.getenv("TEST_REDIS_URL") or get_settings().redis_url.get_secret_value()
    return url.replace("redis://redis:", "redis://localhost:")


@pytest.fixture(scope="session")
def real_embedder():
    from src.cache.semantic_cache import get_embedder

    s = get_settings()
    return get_embedder(s.embedding_model, s.embedding_cache_dir)


@pytest_asyncio.fixture
async def redis_client():
    client = Redis.from_url(_redis_url(), decode_responses=False, socket_timeout=5)
    try:
        await client.ping()
        await client.execute_command("FT._LIST")
    except Exception as exc:
        await client.aclose()
        pytest.skip(f"Redis with RediSearch not reachable ({type(exc).__name__}). "
                    "Start it with `docker compose up -d redis` or set REDIS_URL.")
    yield client
    await client.aclose()


@pytest_asyncio.fixture
async def semantic_cache(redis_client, real_embedder):
    from src.cache.semantic_cache import SemanticCache

    run = uuid.uuid4().hex[:8]
    cache = SemanticCache(redis_client, real_embedder, threshold=0.95,
                          index_name=f"llmops-test:{run}:idx", key_prefix=f"llmops-test:{run}:", ttl_seconds=300)
    await cache.ensure_index()
    yield cache
    await cache.drop_index(delete_documents=True)


@pytest.fixture
def test_settings() -> Settings:
    return Settings(openai_api_key="sk-test", langfuse_public_key="", langfuse_secret_key="",
                    redis_url="redis://localhost:6379/0", _env_file=None)
