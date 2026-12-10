"""Tracing: one root trace with correctly nested child spans, tokens, cost and latency."""

from __future__ import annotations

import asyncio
import json

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.agent.backend import Agent
from src.telemetry.tracing import Tracer
from tests.fakes import FakeLLM, InMemoryCache


@pytest.fixture
def traced(test_settings):
    exporter = InMemorySpanExporter()
    tracer = Tracer(test_settings, span_exporter=exporter)
    cache = InMemoryCache()
    llm = FakeLLM()
    agent = Agent(test_settings, cache, tracer, llm)
    yield agent, tracer, exporter
    tracer.shutdown()


def _spans(tracer, exporter):
    tracer.flush()
    return {s.name: s for s in exporter.get_finished_spans()}


async def test_5_span_context_integrity(traced):
    agent, tracer, exporter = traced
    result = await agent.run("How do I request access to the staging Kubernetes cluster?", "sess-test")
    spans = _spans(tracer, exporter)

    root = spans["chat-request"]
    for name in ("Semantic Cache Lookup", "LLM Generation", "Cache Update"):
        assert name in spans, f"missing span {name}"
        child = spans[name]
        assert child.context.trace_id == root.context.trace_id      # same trace
        assert child.parent is not None and child.parent.span_id == root.context.span_id  # direct child
        assert child.end_time - child.start_time > 0               # non-zero latency

    gen = spans["LLM Generation"]
    usage = json.loads(gen.attributes["langfuse.observation.usage_details"])
    assert usage["input"] > 0 and usage["output"] > 0
    cost = json.loads(gen.attributes["langfuse.observation.cost_details"])
    assert cost["input"] > 0 and cost["output"] > 0
    assert gen.attributes["langfuse.observation.type"] == "generation"
    assert root.attributes["session.id"] == "sess-test"

    tool = spans["Tool Execution: search_policies"]
    assert tool.parent.span_id == root.context.span_id
    assert result.prompt_tokens == 180 + 260 and result.completion_tokens == 20 + 45
    assert result.trace_id == format(root.context.trace_id, "032x")


async def test_embedding_span_stays_inside_cache_lookup(traced):
    """Audit Bug 2 guard: the embedding runs in a worker thread; its span must NOT be orphaned."""
    agent, tracer, exporter = traced
    await agent.run("What is the VPN policy?", "sess-test")
    spans = _spans(tracer, exporter)
    emb, lookup = spans["Embedding Generation"], spans["Semantic Cache Lookup"]
    assert emb.context.trace_id == lookup.context.trace_id
    assert emb.parent.span_id == lookup.context.span_id


async def test_run_in_executor_would_orphan_the_span(test_settings):
    """Documents audit Bug 2: the AI draft's loop.run_in_executor() loses the trace context."""
    exporter = InMemorySpanExporter()
    tracer = Tracer(test_settings, span_exporter=exporter)

    def work(name):
        with tracer.span(name):
            pass

    with tracer.trace("root", session_id="s"):
        await asyncio.get_running_loop().run_in_executor(None, work, "buggy: run_in_executor")
        await asyncio.to_thread(work, "fixed: to_thread")
    spans = _spans(tracer, exporter)
    root = spans["root"]
    assert spans["buggy: run_in_executor"].context.trace_id != root.context.trace_id   # orphaned!
    assert spans["fixed: to_thread"].context.trace_id == root.context.trace_id
    tracer.shutdown()


async def test_concurrent_requests_get_separate_traces(traced):
    """Two requests in flight at once must not leak spans into each other's trace."""
    agent, tracer, exporter = traced
    a, b = await asyncio.gather(agent.run("VPN policy?", "s-a"), agent.run("On-call policy?", "s-b"))
    tracer.flush()
    assert a.trace_id != b.trace_id
    by_trace: dict[int, set[str]] = {}
    for s in exporter.get_finished_spans():
        by_trace.setdefault(s.context.trace_id, set()).add(s.attributes.get("session.id"))
    assert all(len(sessions) == 1 for sessions in by_trace.values())


async def test_cache_hit_trace_has_no_llm_span(traced):
    agent, tracer, exporter = traced
    q = "How do I reset my password?"
    await agent.run(q, "s1")
    tracer.flush()
    exporter.clear()
    hit = await agent.run(q, "s1")
    spans = _spans(tracer, exporter)
    assert hit.cached is True
    assert "Semantic Cache Lookup" in spans and "LLM Generation" not in spans
