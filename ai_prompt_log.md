# AI Prompt & Audit Log

**Student:** Patience Kalanga · **AI assistant:** Claude (Anthropic)
**Goal:** Generate the semantic cache, tracing, API and Docker setup with AI, then audit it like a
platform engineer before it goes to production.

---

## 1. Initial prompt (sent to the AI)

```text
You are a Principal AI Platform and LLMOps Infrastructure Architect.

Build a production-grade, containerized LLMOps service in Python 3.11+ featuring distributed
tracing with Langfuse, an in-memory semantic cache using Redis Vector Similarity Search, and a
FastAPI backend.

Semantic Cache (src/cache/semantic_cache.py):
 - Embed queries with sentence-transformers/all-MiniLM-L6-v2 (or text-embedding-3-small).
 - Connect to Redis; create a RediSearch vector index (HNSW or FLAT, COSINE).
 - get(query_text) -> Optional[dict]: KNN query; if cosine similarity >= 0.95 (distance <= 0.05)
   return {"cached": True, "similarity": float, "response": str, "tokens_saved": int}.
 - set(query_text, response_text, tokens_used, ttl=86400).

Distributed Tracing (src/telemetry/tracing.py):
 - Root trace (session id, input, cache hit/miss), child spans "Semantic Cache Lookup",
   "LLM Generation" (model, input/output tokens, USD cost, latency), "Tool Execution".

FastAPI Backend (src/main.py):
 - POST /api/chat {"message", "session_id", "force_refresh"}; check cache unless force_refresh;
   on miss call the agent, store the result, log the full waterfall. GET /health checks Redis.

Containerization:
 - Multi-stage Dockerfile using uv; docker-compose.yml with `api` (port 8000) and
   `redis` (redis/redis-stack-server:latest, port 6379, persistent volume).

Domain: an internal operations assistant (policies, runbooks, live service status).
Provide clean, modular, production-ready code.
```

## 2. What the AI generated (draft v0)

The AI returned a compact first draft: `semantic_cache.py`, a combined tracing + FastAPI file, a
`Dockerfile` and a `docker-compose.yml`. It is saved **unchanged** in
[`docs/ai_draft_v0/`](docs/ai_draft_v0/) as evidence. It ran and looked fine in a quick demo, but
the audit found the problems below. Each one is fixed in `src/` and guarded by a test.

---

## 3. Audit findings (before → after)

### Bug 1: Distance vs. similarity inversion in RediSearch 🔴 critical
RediSearch `COSINE` returns a **distance** (`0 = identical`). The draft treated it as a similarity:

```diff
# docs/ai_draft_v0/semantic_cache.py
-    q = Query("*=>[KNN 1 @embedding $vec AS score]")...
-        score = float(res.docs[0].score)
-        if score >= SIMILARITY_THRESHOLD:          # "score above 0.95 means similar"
-            return {"cached": True, "similarity": score, ...}
# src/cache/semantic_cache.py
+def distance_to_similarity(distance): return 1.0 - float(distance)
+def is_hit(distance, threshold):      # threshold is a SIMILARITY
+    return float(distance) <= (1.0 - threshold) + 1e-9
```
**Impact:**
- A totally unrelated question has distance ≈ 0.33–1.0. Every one of those (≥ 0.95) became a
  **cache hit that served someone else's answer**.
- An exact repeat (distance 0.0) **missed**.
- The "similarity" shown to users was really a distance.

**Guards:**
- `test_distance_is_not_similarity` (asserts `is_hit(0.95) is False`)
- `test_3_dissimilar_query_miss` (live Redis)
- `Settings` rejects `SEMANTIC_CACHE_THRESHOLD=0.05`, so a distance can't be passed as the threshold.

### Bug 2: Detached async spans / broken trace-context propagation 🔴 critical
The draft:
1. created observations with `start_observation()`, which are **not** made "current", so child
   spans had no parent;
2. ran the embedding with `loop.run_in_executor(None, ...)`, which does **not** copy
   `contextvars`, where OpenTelemetry keeps the active span;
3. ended spans manually and skipped `end()` on the early-return path.

```diff
-    root = langfuse.start_observation(name="chat", input=body)        # not made "current"
-    hit = await loop.run_in_executor(None, cache.get, body["message"])  # context lost in thread
-    span = langfuse.start_observation(name="Semantic Cache Lookup")   # orphan
+    with self.tracer.trace("chat-request", session_id=session_id, input={"message": message}) as root:
+        with self.tracer.span("Semantic Cache Lookup", ...) as span:
+            lookup = await self.cache.lookup(message)
+# src/cache/semantic_cache.py
+        vec = await asyncio.to_thread(self._embed_sync, text)   # copies contextvars
```
**Proof:** `test_run_in_executor_would_orphan_the_span` runs both versions side by side. The
`run_in_executor` span ends up in a **different trace id**, and the `to_thread` span stays inside
the root. Other guards:
- `test_5_span_context_integrity` (every child shares the root's trace id and parent)
- `test_concurrent_requests_get_separate_traces`

### Bug 3: Cache pollution by dynamic, personal and tool-dependent prompts 🟠 high
The draft cached **every** answer for 24 h:
- "Is payments-api healthy right now?" would replay a stale status all day.
- A question containing someone's email or SSN would be stored and served to anyone asking
  something similar.

```diff
-    cache.set(body["message"], answer, resp.usage.total_tokens)      # caches EVERYTHING
+    reason = "force_refresh" if force_refresh else bypass_reason(message)   # time words / PII
+    ...
+    store_reason = reason or ("live tool used: not cacheable" if not all_cacheable else None)
+    if store_reason is None and answer:
+        await self.cache.set(message, answer, prompt_tokens + completion_tokens, ...)
```
Each tool declares `cacheable` (`get_service_status` is live, so it is **not** cacheable).
**Guards:**
- `test_bypass_guard_blocks_dynamic_and_personal_queries` (5 cases)
- `test_live_tool_answers_are_never_cached`
- `test_4_force_refresh_bypasses_cache`

### Bug 4: Docker runs as root and secrets leak into image layers 🔴 security
```diff
# docs/ai_draft_v0/Dockerfile
-FROM python:3.11
-COPY . .                    # copies .env (API keys!) and .venv into the image
-RUN pip install uv && uv sync
-CMD ["uv", "run", "uvicorn", ...]   # runs as root
# Dockerfile
+FROM python:3.11-slim AS builder ... uv sync --frozen --no-dev --no-install-project
+FROM python:3.11-slim AS runtime
+RUN groupadd --system appuser && useradd --system --gid appuser ... appuser
+COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
+COPY --chown=appuser:appuser src ./src
+USER appuser
+HEALTHCHECK ... /health
# .dockerignore
+.env
+.venv
+__pycache__
+.git
```
Also fixed in `docker-compose.yml`:
- The draft published Redis on `0.0.0.0:6379` (anyone on the network could reach it). It is now
  `127.0.0.1` only.
- There were no health checks, and `depends_on` didn't wait for Redis to be **healthy**.

**Guards:** `test_dockerfile_is_multistage_and_non_root`,
`test_dockerignore_keeps_secrets_out_of_the_build_context`,
`test_compose_has_healthchecks_and_private_redis`.

### Bug 5: Health check that never checks anything 🟠 high
```diff
-@app.get("/health")
-def health():
-    return {"status": "ok"}                                          # never checks Redis
+    await st.redis.ping()                      # -> 503 "unreachable" if it fails
+    body["cached_entries"] = await st.cache.size()   # -> 503 if the vector index is missing
```
Render uses `/health` to decide whether to send traffic, so a fake "ok" would keep a broken
instance live. **Guards:** `test_6_health_endpoint_confirms_redis` (real Redis Cloud) and
`test_health_reports_503_when_redis_is_down`.

### Bug 6 (found while testing): blocking network call on every request 🟡 medium
To build the "open in Langfuse" link I first used the SDK's `get_trace_url()`. While testing I saw
it makes a **blocking HTTP call** to the Langfuse API (to look up the project id) **every time**.
That added latency inside an async request handler and failed outright when Langfuse was
unreachable.
```diff
-    trace_url = langfuse.get_trace_url(trace_id=trace_id)      # HTTP call per request
+    threading.Thread(target=self._resolve_project_id, daemon=True).start()   # once, at start-up
+    return f"{self.host}/project/{self._project_id}/traces/{trace_id}"       # pure string
```

### Bug 7 (found after deploying): cache hits took 434–800 ms in the cloud 🟠 high
On Render's free plan (**0.1 vCPU**) the "Cache Check" span took **433 ms**, mostly the ONNX
embedding. ONNX Runtime also started one thread per *host* core, and those threads competed for
0.1 CPU. A cache that is barely faster than its own overhead doesn't meet the < 25 ms goal.

Fix: a **two-tier lookup** plus thread pinning.
```diff
+    # Tier 1: exact (normalized) repeat -> one HMGET, no embedding, no ANN search
+    row = await self.redis.hmget(self.key_for(query_text), [...])
+    if row and row[0] is not None:
+        return CacheLookup(hit=True, similarity=1.0, path="exact", ...)
+    # Tier 2: semantic match -> embedding (LRU-memoized per normalized text) + HNSW KNN
+    vec, embed_ms = await self._embed(query_text)      # 0 ms when the text was seen before
-    self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
+    self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=1)
# Dockerfile
+    OMP_NUM_THREADS=1
```
The UI waterfall now splits the cache check into **Exact-Match Lookup → Embedding → Vector
Search**, so the cost of each part is visible. **Test:**
`test_exact_repeat_uses_fast_path_without_embedding` (no embedding on exact repeats; a paraphrase
is embedded only once).

---

## 4. Verification
- `uv run pytest -v`: **25 passed, 1 skipped** (the cloud check runs with `LIVE_BASE_URL`). The
  cache tests ran against the **real Redis Cloud** vector index.
- Empirical threshold calibration across 3 embedding models (README §3). At 0.95 there are zero
  false positives (max unrelated similarity 0.67).
- Live cloud run after the Bug 7 fix: exact repeat **23 ms**, repeated paraphrase **41 ms**,
  first-time paraphrase **118 ms** (was 434–800 ms).
- Manual run:
  - The A query **missed** (3.9 s, 540+83 tokens, $0.00013).
  - The paraphrase B **hit** (similarity **0.977**, $0).
  - "right now" was **bypassed** and not cached.
  - The Langfuse trace shows the whole waterfall with tokens and cost.

## 5. Lessons learned
- **Read the metric's definition.** "COSINE" in a vector DB is a *distance*. One inverted `>=`
  turns a cache into a misinformation machine.
- Tracing is only useful if context **propagates**: use context managers, and use `to_thread`
  instead of `run_in_executor`.
- A cache needs a **policy**, not just a threshold: decide what must never be cached (time, PII,
  live tools).
- Containers should be secure by default: non-root, no secrets in layers, and real health checks.
