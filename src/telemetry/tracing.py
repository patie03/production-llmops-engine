"""Langfuse (OpenTelemetry-based) tracing setup.

Trace shape for every /api/chat request:

    chat-request                      (root, as_type="agent", session_id, tags=[cache-hit|cache-miss])
    ├── Cache Bypass Guard            (span: bypass reason, if any)
    ├── Semantic Cache Lookup         (span: similarity, distance, hit/miss, duration)
    │   └── Embedding Generation      (as_type="embedding": model, dim, latency)
    ├── LLM Generation                (as_type="generation": model, input/output tokens, USD cost)
    ├── Tool Execution: <name>        (as_type="tool": arguments, return payload)
    ├── LLM Generation (final)        (as_type="generation")
    └── Cache Update                  (span: stored? why not?)

Context propagation: Langfuse v3+ is built on OpenTelemetry, whose "current span"
lives in contextvars. `with start_as_current_observation(...)` blocks keep the
context across `await`; thread hops must use asyncio.to_thread (copies contextvars).
"""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from langfuse import Langfuse, propagate_attributes
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from src.config import Settings


class _NoopObservation:
    def update(self, **_: Any) -> "_NoopObservation":
        return self


class Tracer:
    """Thin wrapper so the rest of the app never touches SDK details."""

    def __init__(self, settings: Settings, span_exporter: Optional[SpanExporter] = None):
        self.settings = settings
        self.host = settings.langfuse_host
        self.enabled = settings.tracing_enabled or span_exporter is not None
        self._project_id: Optional[str] = None
        self.client: Optional[Langfuse] = None
        if self.enabled:
            # The SDK keeps ONE client per public key; tests (span_exporter) get a unique key
            # so every test gets its own exporter.
            public_key = (f"pk-lf-inmemory-{uuid.uuid4().hex[:8]}" if span_exporter is not None
                          else settings.langfuse_public_key)
            self.client = Langfuse(
                public_key=public_key,
                secret_key=settings.langfuse_secret_key.get_secret_value().strip() or "sk-lf-local",
                host=self.host,
                environment=settings.app_env,
                span_exporter=span_exporter,
                # Own provider: never fight with another library over the global one.
                tracer_provider=TracerProvider(),
            )
            if span_exporter is None:
                # Resolve the project id ONCE, off the request path (the SDK's
                # get_trace_url() does a blocking HTTP call every time).
                threading.Thread(target=self._resolve_project_id, daemon=True).start()

    def _resolve_project_id(self) -> None:
        try:
            projects = self.client.api.projects.get()  # type: ignore[union-attr]
            if projects.data:
                self._project_id = projects.data[0].id
        except Exception:
            self._project_id = None

    # -- context managers ----------------------------------------------------
    @contextmanager
    def trace(self, name: str, *, session_id: str, input: Any = None, metadata: Optional[dict] = None,
              tags: Optional[list[str]] = None) -> Iterator[Any]:
        if not self.client:
            yield _NoopObservation()
            return
        with self.client.start_as_current_observation(name=name, as_type="agent", input=input,
                                                      metadata=metadata) as root:
            with propagate_attributes(session_id=session_id, tags=tags or [], trace_name=name):
                yield root

    @contextmanager
    def span(self, name: str, *, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        if not self.client:
            yield _NoopObservation()
            return
        with self.client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
            yield obs

    # -- ids & links -----------------------------------------------------------
    def current_trace_id(self) -> Optional[str]:
        return self.client.get_current_trace_id() if self.client else None

    def trace_url(self, trace_id: Optional[str]) -> Optional[str]:
        if not (trace_id and self._project_id):
            return None
        return f"{self.host}/project/{self._project_id}/traces/{trace_id}"

    def flush(self) -> None:
        if self.client:
            self.client.flush()

    def shutdown(self) -> None:
        if self.client:
            self.client.shutdown()
