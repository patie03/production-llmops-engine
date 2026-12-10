"""Core agent: semantic cache -> LLM (with tool calls) -> cache update, fully traced."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field

from src.agent.tools import TOOLS, run_tool
from src.cache.semantic_cache import CacheLookup, bypass_reason
from src.config import Settings
from src.telemetry.tracing import Tracer

SYSTEM_PROMPT = (
    "You are Acme's internal operations assistant. Use the tools to answer questions about "
    "engineering policies, runbooks and live service health. Answer in 2-4 short sentences, "
    "only from tool results. If no tool has the answer, say you don't know."
)
MAX_TOOL_ROUNDS = 3


class Step(BaseModel):
    name: str
    start_ms: float
    duration_ms: float
    detail: str = ""


class ChatResult(BaseModel):
    response: str
    cached: bool
    similarity: Optional[float] = None
    latency_ms: float
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    latency_saved_ms: float = 0.0
    model: str = ""
    tools_used: list[str] = Field(default_factory=list)
    cache_bypass_reason: Optional[str] = None
    stored_in_cache: bool = False
    matched_query: Optional[str] = None
    session_id: str = ""
    trace_id: Optional[str] = None
    trace_url: Optional[str] = None
    steps: list[Step] = Field(default_factory=list)


class CacheLike(Protocol):
    async def lookup(self, query_text: str) -> CacheLookup: ...
    async def set(self, query_text: str, response_text: str, tokens_used: int, ttl: Optional[int] = None,
                  **kwargs: Any) -> str: ...


class Agent:
    def __init__(self, settings: Settings, cache: CacheLike, tracer: Tracer, llm: Any):
        self.settings = settings
        self.cache = cache
        self.tracer = tracer
        self.llm = llm  # openai.AsyncOpenAI (or a fake in tests)
        if getattr(cache, "tracer", "absent") is None:
            cache.tracer = tracer  # lets the cache open its "Embedding Generation" span

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        s = self.settings
        return prompt_tokens / 1e6 * s.llm_input_cost_per_1m + completion_tokens / 1e6 * s.llm_output_cost_per_1m

    async def run(self, message: str, session_id: Optional[str] = None, force_refresh: bool = False) -> ChatResult:
        session_id = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        steps: list[Step] = []

        def mark(name: str, t0: float, detail: str = "") -> None:
            steps.append(Step(name=name, start_ms=round((t0 - t_start) * 1000, 2),
                              duration_ms=round((time.perf_counter() - t0) * 1000, 2), detail=detail))

        with self.tracer.trace("chat-request", session_id=session_id, input={"message": message},
                               metadata={"force_refresh": force_refresh}) as root:
            trace_id = self.tracer.current_trace_id()

            # 1) bypass guard ------------------------------------------------------
            t0 = time.perf_counter()
            reason = "force_refresh" if force_refresh else bypass_reason(message)
            with self.tracer.span("Cache Bypass Guard", input={"message": message}) as s:
                s.update(output={"bypass": bool(reason), "reason": reason})
            mark("Bypass Guard", t0, reason or "cacheable")

            # 2) semantic cache lookup --------------------------------------------------
            lookup: Optional[CacheLookup] = None
            if not reason:
                t0 = time.perf_counter()
                with self.tracer.span("Semantic Cache Lookup", input={"query": message},
                                      metadata={"threshold": self.settings.semantic_cache_threshold,
                                                "max_distance": self.settings.max_cosine_distance}) as span:
                    lookup = await self.cache.lookup(message)
                    span.update(output={
                        "hit": lookup.hit,
                        "similarity": None if lookup.similarity is None else round(lookup.similarity, 4),
                        "distance": None if lookup.distance is None else round(lookup.distance, 4),
                        "matched_query": lookup.matched_query,
                        "search_ms": round(lookup.search_ms, 2),
                        "path": lookup.path,
                        "embed_ms": round(lookup.embed_ms, 2),
                        "exact_ms": round(lookup.exact_ms, 2),
                        "embedding_reused": lookup.embedding_reused,
                    })
                # waterfall rows: exact-match lookup, then (if needed) embedding and vector search
                off = (t0 - t_start) * 1000
                steps.append(Step(name="Exact-Match Lookup", start_ms=round(off, 2),
                                  duration_ms=round(lookup.exact_ms, 2),
                                  detail="hit" if lookup.path == "exact" else "no exact repeat"))
                if lookup.path != "exact":
                    off += lookup.exact_ms
                    steps.append(Step(name="Embedding", start_ms=round(off, 2), duration_ms=round(lookup.embed_ms, 2),
                                      detail="reused from memory" if lookup.embedding_reused else "bge-small ONNX"))
                    off += lookup.embed_ms
                    steps.append(Step(name="Vector Search", start_ms=round(off, 2),
                                      duration_ms=round(lookup.search_ms, 2), detail="Redis HNSW KNN-1"))

            if lookup and lookup.hit:
                latency = (time.perf_counter() - t_start) * 1000
                root.update(output={"response": lookup.response},
                            metadata={"cache": "hit", "similarity": round(lookup.similarity or 0, 4),
                                      "tokens_saved": lookup.tokens_saved, "cost_saved_usd": lookup.cost_saved_usd})
                return ChatResult(
                    response=lookup.response or "", cached=True, similarity=lookup.similarity, latency_ms=latency,
                    tokens_saved=lookup.tokens_saved, cost_saved_usd=lookup.cost_saved_usd,
                    latency_saved_ms=max(0.0, lookup.original_latency_ms - latency),
                    matched_query=lookup.matched_query, session_id=session_id, trace_id=trace_id,
                    trace_url=self.tracer.trace_url(trace_id), steps=steps, model="redis-vector-cache",
                )

            # 3) LLM + tools --------------------------------------------------------------
            messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": message}]
            prompt_tokens = completion_tokens = 0
            tools_used: list[str] = []
            all_cacheable = True
            answer = ""
            for round_no in range(MAX_TOOL_ROUNDS + 1):
                t0 = time.perf_counter()
                gen_name = "LLM Generation" if round_no == 0 else "LLM Generation (final)"
                with self.tracer.span(gen_name, as_type="generation", model=self.settings.llm_model,
                                      input=messages[-2:] if round_no else messages,
                                      model_parameters={"temperature": 0}) as gen:
                    resp = await self.llm.chat.completions.create(
                        model=self.settings.llm_model, messages=messages, temperature=0,
                        tools=[t.spec for t in TOOLS.values()], tool_choice="auto",
                    )
                    pt, ct = int(resp.usage.prompt_tokens), int(resp.usage.completion_tokens)
                    prompt_tokens, completion_tokens = prompt_tokens + pt, completion_tokens + ct
                    msg = resp.choices[0].message
                    gen.update(
                        output=msg.content or [tc.function.name for tc in (msg.tool_calls or [])],
                        usage_details={"input": pt, "output": ct, "total": pt + ct},
                        cost_details={"input": pt / 1e6 * self.settings.llm_input_cost_per_1m,
                                      "output": ct / 1e6 * self.settings.llm_output_cost_per_1m},
                    )
                mark("LLM Call" if round_no == 0 else "LLM Call (final)", t0, f"{pt} in / {ct} out tokens")

                if not msg.tool_calls:
                    answer = (msg.content or "").strip()
                    break
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [tc.model_dump() if hasattr(tc, "model_dump") else tc
                                                for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    t0 = time.perf_counter()
                    with self.tracer.span(f"Tool Execution: {tc.function.name}", as_type="tool",
                                          input=json.loads(tc.function.arguments or "{}")) as tool_span:
                        result, cacheable = await asyncio.to_thread(run_tool, tc.function.name, tc.function.arguments)
                        tool_span.update(output=result, metadata={"cacheable": cacheable})
                    mark("Tool Dispatch", t0, tc.function.name)
                    tools_used.append(tc.function.name)
                    all_cacheable = all_cacheable and cacheable
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
            else:
                answer = answer or "Sorry, I could not finish that request."

            cost = self._cost(prompt_tokens, completion_tokens)
            latency = (time.perf_counter() - t_start) * 1000

            # 4) cache update (only deterministic, non-personal answers) ----------------------
            stored = False
            store_reason = reason or ("live tool used: not cacheable" if not all_cacheable else None)
            t0 = time.perf_counter()
            with self.tracer.span("Cache Update") as upd:
                if store_reason is None and answer:
                    await self.cache.set(message, answer, prompt_tokens + completion_tokens,
                                         cost_usd=cost, latency_ms=latency)
                    stored = True
                upd.update(output={"stored": stored, "skipped_because": store_reason})
            mark("Cache Update", t0, "stored" if stored else f"skipped ({store_reason})")

            root.update(output={"response": answer},
                        metadata={"cache": "miss" if not reason else "bypass", "cost_usd": round(cost, 6),
                                  "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                  "tools_used": tools_used})
            return ChatResult(
                response=answer, cached=False,
                similarity=lookup.similarity if lookup else None,
                latency_ms=(time.perf_counter() - t_start) * 1000, cost_usd=cost,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, model=self.settings.llm_model,
                tools_used=tools_used, cache_bypass_reason=reason, stored_in_cache=stored,
                matched_query=lookup.matched_query if lookup else None, session_id=session_id,
                trace_id=trace_id, trace_url=self.tracer.trace_url(trace_id), steps=steps,
            )
