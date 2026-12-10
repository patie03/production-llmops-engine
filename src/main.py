"""FastAPI entrypoint: /api/chat, /api/stats, /health, /metrics and the web cockpit at /."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from src.agent.backend import Agent, ChatResult
from src.app import COCKPIT_HTML
from src.cache.semantic_cache import SemanticCache, get_embedder
from src.config import Settings, get_settings
from src.telemetry.tracing import Tracer

log = logging.getLogger("llmops")
STATS_KEY = "llmops:stats"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=100)
    force_refresh: bool = False


def build_state(app: FastAPI, settings: Settings, *, redis: Optional[Redis] = None, embedder=None,
                tracer: Optional[Tracer] = None, llm=None) -> None:
    app.state.settings = settings
    app.state.redis = redis or Redis.from_url(settings.redis_url.get_secret_value(), decode_responses=False,
                                              socket_timeout=5, health_check_interval=30)
    app.state.embedder = embedder or get_embedder(settings.embedding_model, settings.embedding_cache_dir)
    app.state.cache = SemanticCache(
        app.state.redis, app.state.embedder, threshold=settings.semantic_cache_threshold,
        index_name=settings.cache_index_name, key_prefix=settings.cache_key_prefix,
        ttl_seconds=settings.cache_ttl_seconds,
    )
    app.state.tracer = tracer or Tracer(settings)
    app.state.llm = llm or AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value().strip() or "missing",
                                       max_retries=2, timeout=30)
    app.state.agent = Agent(settings, app.state.cache, app.state.tracer, app.state.llm)


def create_app(**overrides) -> FastAPI:
    """App factory. Tests pass overrides (fake LLM, in-memory cache...); production passes nothing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = overrides.pop("settings", None) or get_settings()
        cache_override = overrides.pop("cache", None)
        build_state(app, settings, **overrides)
        if cache_override is not None:
            app.state.cache = cache_override
            app.state.agent = Agent(settings, cache_override, app.state.tracer, app.state.llm)
        try:
            await app.state.cache.ensure_index()
        except Exception as exc:  # start anyway; /health reports it
            log.error("could not create the vector index: %s", type(exc).__name__)
        yield
        app.state.tracer.flush()
        await app.state.redis.aclose()

    app = FastAPI(title="Production LLMOps Engine", version="1.0.0", lifespan=lifespan)
    app.include_router(router)
    return app


router = APIRouter()


# ---------------------------------------------------------------------------
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def cockpit() -> str:
    return COCKPIT_HTML


@router.post("/api/chat", response_model=ChatResult)
async def chat(req: ChatRequest, request: Request) -> ChatResult:
    st = request.app.state
    try:
        result: ChatResult = await st.agent.run(req.message, req.session_id, req.force_refresh)
    except Exception as exc:
        log.exception("chat failed")
        raise HTTPException(status_code=502, detail=f"upstream error: {type(exc).__name__}") from None
    finally:
        # export spans soon, but never block the response on Langfuse
        asyncio.get_running_loop().run_in_executor(None, st.tracer.flush)
    await _record_stats(st.redis, result)
    return result


async def _record_stats(redis: Redis, r: ChatResult) -> None:
    try:
        pipe = redis.pipeline(transaction=False)
        pipe.hincrby(STATS_KEY, "total", 1)
        if r.cached:
            pipe.hincrby(STATS_KEY, "hits", 1)
            pipe.hincrbyfloat(STATS_KEY, "latency_saved_ms", r.latency_saved_ms)
            pipe.hincrbyfloat(STATS_KEY, "dollars_saved", r.cost_saved_usd)
            pipe.hincrby(STATS_KEY, "tokens_saved", r.tokens_saved)
        else:
            pipe.hincrbyfloat(STATS_KEY, "dollars_spent", r.cost_usd)
        await pipe.execute()
    except Exception:
        log.warning("stats update failed")


@router.get("/api/stats")
async def stats(request: Request) -> dict:
    raw = await request.app.state.redis.hgetall(STATS_KEY)
    d = {k.decode() if isinstance(k, bytes) else k: float(v) for k, v in raw.items()}
    total = int(d.get("total", 0))
    hits = int(d.get("hits", 0))
    return {
        "total_queries": total,
        "cache_hits": hits,
        "hit_rate_pct": round(100 * hits / total, 1) if total else 0.0,
        "latency_saved_s": round(d.get("latency_saved_ms", 0.0) / 1000, 2),
        "dollars_saved": round(d.get("dollars_saved", 0.0), 6),
        "dollars_spent": round(d.get("dollars_spent", 0.0), 6),
        "tokens_saved": int(d.get("tokens_saved", 0)),
    }


@router.post("/api/stats/reset", include_in_schema=False)
async def reset_stats(request: Request) -> dict:
    await request.app.state.redis.delete(STATS_KEY)
    return {"ok": True}


@router.get("/health")
async def health(request: Request):
    st = request.app.state
    t0 = time.perf_counter()
    body = {"status": "ok", "redis": "connected", "vector_index": None, "cached_entries": None,
            "embedding_model": st.settings.embedding_model, "tracing": "langfuse" if st.tracer.enabled else "disabled",
            "llm_configured": st.settings.llm_enabled}
    try:
        await st.redis.ping()
    except Exception as exc:
        body.update(status="degraded", redis=f"unreachable ({type(exc).__name__})")
        return JSONResponse(body, status_code=503)
    try:
        body["cached_entries"] = await st.cache.size()
        body["vector_index"] = st.cache.index_name
    except Exception:
        body["vector_index"] = "missing (is RediSearch enabled?)"
        body["status"] = "degraded"
        return JSONResponse(body, status_code=503)
    body["redis_ping_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return body


@router.get("/metrics", response_class=PlainTextResponse)
async def metrics(request: Request) -> str:
    s = await stats(request)
    return "\n".join([
        f"llmops_queries_total {s['total_queries']}",
        f"llmops_cache_hits_total {s['cache_hits']}",
        f"llmops_cache_hit_ratio {s['hit_rate_pct'] / 100:.4f}",
        f"llmops_latency_saved_seconds_total {s['latency_saved_s']}",
        f"llmops_usd_saved_total {s['dollars_saved']}",
        f"llmops_usd_spent_total {s['dollars_spent']}",
    ]) + "\n"


app = create_app()
