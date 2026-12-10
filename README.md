# Production LLMOps Engine

### Distributed tracing · Redis vector semantic cache · Containerized cloud deployment

This is an internal **operations assistant**. It answers questions about engineering policies,
summarizes runbooks, and checks live service health through tools. It is built like a production
service:

- **Semantic cache (Redis + RediSearch HNSW, cosine).** A question that means the same as an
  earlier one is answered straight from Redis, at $0 and without calling the model.
- **Distributed tracing (Langfuse, built on OpenTelemetry).** Every request becomes one trace with
  child spans for the bypass guard, cache lookup, embedding, every LLM call (with prompt/completion
  tokens and USD cost), every tool call, and the cache update.
- **Containers.** A non-root multi-stage `Dockerfile` built with `uv`, plus a `docker-compose.yml`
  with health checks and network isolation.
- **Cloud.** The Docker image runs on **Render**, and the managed vector store is **Redis Cloud**
  (Redis 8, Search & Query).

| | |
|---|---|
| Observability platform | Langfuse Cloud (OpenTelemetry-based SDK v5) |
| Semantic cache vector engine | Redis (RediSearch, HNSW, COSINE) |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384-d, local ONNX via `fastembed` (no API cost) |
| LLM | `gpt-4o-mini` with function calling (3 ops tools) |
| Cloud | Render (Docker web service) + Redis Cloud |
| Cache threshold | cosine similarity ≥ **0.95** (distance ≤ **0.05**) |

---

## 1. System Architecture

```mermaid
flowchart LR
    U[Client / Browser] --> LB[Render cloud load balancer<br/>HTTPS]
    LB --> API[FastAPI container<br/>non-root appuser]
    API --> G{Bypass guard<br/>force_refresh? time words? PII?}
    G -- bypass --> LLM
    G -- cacheable --> E[Local embedding<br/>bge-small 384-d]
    E --> R[(Redis Cloud<br/>RediSearch HNSW COSINE)]
    R -- "HIT: distance <= 0.05" --> HIT[Immediate cached response<br/>$0, no model call]
    R -- MISS --> LLM[LLM gateway<br/>gpt-4o-mini]
    LLM --> T[Tool dispatch<br/>policies / runbooks / live status]
    T --> LLM
    LLM --> CU[Cache update<br/>only deterministic answers, TTL 24h]
    API -. async batched OTel spans .-> X[Telemetry exporter<br/>Langfuse SDK BatchSpanProcessor]
    X -. HTTPS .-> LF[Langfuse Cloud<br/>trace waterfall, tokens, cost]
```

**Request lifecycle (`POST /api/chat`):**
1. **Root trace** `chat-request`, with the `session_id`, input, and `force_refresh` flag.
2. **Cache Bypass Guard.** `force_refresh=true`, time words ("now", "today", "status"...) or
   personal data (email, SSN, phone, card number) skip the cache in **both** directions.
3. **Semantic Cache Lookup**, which contains the **Embedding Generation** span. The query is
   normalized (`k8s → kubernetes`), embedded, and searched with a KNN-1 HNSW query.
4. **Hit:** the response comes back with `cached, similarity, tokens_saved, cost_saved_usd`.
   **Miss:** `LLM Generation` runs, then `Tool Execution: <name>`, then `LLM Generation (final)`.
5. **Cache Update.** The answer is stored with a 24 h TTL, **unless** a live tool
   (`get_service_status`) was used. Live data must never be replayed from the cache.
6. Spans are exported in the background. The response never waits for Langfuse.

```
production-llmops-engine/
├── Dockerfile                  # multi-stage, uv, non-root, model baked in, HEALTHCHECK
├── docker-compose.yml          # api + redis-stack-server, health checks, private network
├── .dockerignore               # keeps .env / .venv / .git out of the build context
├── src/
│   ├── config.py               # typed settings (pydantic-settings, SecretStr)
│   ├── cache/semantic_cache.py # Redis vector cache: index, KNN lookup, set, bypass guard
│   ├── telemetry/tracing.py    # Langfuse/OTel tracer wrapper + trace deep links
│   ├── agent/backend.py        # cache -> LLM -> tools -> cache update, fully traced
│   ├── agent/tools.py          # mock ops tools (cacheable vs. live)
│   ├── main.py                 # FastAPI: /api/chat, /api/stats, /health, /metrics, UI
│   └── app.py                  # LLMOps Live Operations Cockpit (web UI)
├── tests/                      # 26 tests: cache, tracing, health/e2e, container hardening
├── scripts/calibrate_threshold.py   # empirical threshold measurement
└── docs/ai_draft_v0/           # the AI's first draft, unchanged, for the audit
```

## 2. Containerization & Deployment Architecture

**`Dockerfile` (multi-stage):**

| Stage | What happens | Why |
|---|---|---|
| `builder` (python:3.11-slim) | `pip install uv`, then `uv sync --frozen --no-dev --no-install-project` from `uv.lock` only | Reproducible locked dependencies, cached layer, no pytest in production |
| `builder` | Downloads the ONNX embedding model into `/models` | No model download at start-up, so cold starts are fast and work offline (`HF_HUB_OFFLINE=1`) |
| `runtime` (python:3.11-slim) | Copies only `.venv`, `/models` and `src/` | Small image: no compilers, no uv, no tests |
| `runtime` | `useradd appuser`, then **`USER appuser`** | The process is **not root** |
| `runtime` | `HEALTHCHECK` calls `/health`; `CMD uvicorn ... --port ${PORT}` | Render/Railway inject `$PORT`; the container reports its own health |

`.env` is **never** copied into a layer: `.dockerignore` excludes `.env`, `.venv`, `.git`,
`__pycache__` and `tests`. Secrets arrive only as runtime environment variables.

**`docker-compose.yml`:**
- `api` builds the image and loads `env_file: .env` at runtime. It `depends_on: redis
  (condition: service_healthy)`, has its own health check, a `read_only` filesystem with
  `tmpfs /tmp`, and `no-new-privileges`.
- `redis` runs `redis/redis-stack-server` (RediSearch). It has an AOF persistent volume
  `redis-data`, a `redis-cli ping` health check, and is published on **127.0.0.1 only**.
- Networks: `redis` is attached only to `backend`. `api` bridges `frontend` (egress to OpenAI
  and Langfuse) and `backend`.
- Telemetry exporter: the Langfuse SDK inside `api` batches OpenTelemetry spans
  (BatchSpanProcessor) and ships them over HTTPS to Langfuse Cloud, so no extra container is
  needed.

**Cloud (Render + Redis Cloud):** Render builds the same `Dockerfile` from GitHub and runs it as a
web service (US East / Virginia, next to the Redis Cloud database in `us-east-1`). All secrets are
Render environment variables. `/health` is the Render health-check path.

## 3. Semantic Cache Mathematical Specification

**Embedding.** `BAAI/bge-small-en-v1.5` runs locally on CPU through ONNX Runtime and produces
**384 dimensions**, L2-normalized FLOAT32.

**Index (RediSearch):**
```
FT.CREATE llmops:cache-idx ON HASH PREFIX 1 llmops:cache:
  SCHEMA query TEXT  response TEXT  tokens_used NUMERIC  cost_usd NUMERIC  latency_ms NUMERIC  created_at NUMERIC
         embedding VECTOR HNSW 12 TYPE FLOAT32 DIM 384 DISTANCE_METRIC COSINE M 16 EF_CONSTRUCTION 200 EF_RUNTIME 64
```
- **HNSW `M = 16`**: graph edges per node. A good recall/memory balance for small-to-medium caches.
- **`EF_CONSTRUCTION = 200`**: candidate list size while building. A higher value gives a better
  graph at slightly slower inserts.
- **`EF_RUNTIME = 64`**: candidate list size at query time, for high recall on KNN-1.

**Two-tier lookup:**
1. **Exact tier.** The key is `sha256(normalize(query))`. One `HMGET` costs about one Redis round
   trip, with **no embedding and no ANN**, and returns similarity 1.0.
2. **Semantic tier.** Embed (memoized in an in-process LRU of 2,048 entries), then
   `*=>[KNN 1 @embedding $vec AS distance]` (DIALECT 2), sorted by `distance`.

**Distance vs. similarity.** This is the most important line in the cache. RediSearch `COSINE`
returns a **distance**:

$$ d = 1 - \cos(\vec q, \vec c) \qquad s = 1 - d \qquad \textbf{HIT} \iff s \ge 0.95 \iff d \le 0.05 $$

`d = 0` means identical meaning, so a **small** distance is good. The code and the tests
(`test_distance_is_not_similarity`) assert `is_hit(0.95) is False`. That is exactly the bug the AI
draft had (see the audit).

**Empirical calibration** (`scripts/calibrate_threshold.py`, measured on real models):

| Pair | bge-small | MiniLM-L6 | bge-base |
|---|---|---|---|
| "How do I request access to the staging Kubernetes cluster?" ~ "What is the procedure to get access to the staging k8s cluster?" | **0.977** | 0.952 | 0.952 |
| "...staging Kubernetes cluster?" ~ "How can I request access to the staging Kubernetes cluster?" | **0.999** | 0.998 | 0.999 |
| "What is the VPN policy?" ~ "What's our VPN policy?" | **0.964** | 0.937 | 0.895 |
| "How do I reset my password?" ~ "What are the steps to change my login password?" | 0.865 | 0.752 | 0.854 |
| **Highest unrelated pair** (15 pairs) | **0.669** | 0.152 | 0.561 |

**Conclusions:**
- `bge-small` was chosen because it gives the best paraphrase scores and a 0.28 safety gap above
  the worst unrelated pair.
- At **0.95** the cache has **zero false positives**. It deliberately **misses** loose paraphrases
  that swap several key words (0.86–0.89). This is the conservative choice for an ops assistant,
  where a wrong cached answer costs more than one extra model call.
- Lowering the threshold to ~0.85 would catch those too while staying above every unrelated pair.
  That is a documented trade-off, not a default.

**Measured on the live deployment** (Render free tier: 0.1 vCPU, 512 MB, Oregon; Redis Cloud):

| Request | Path | Server latency | Cost |
|---|---|---|---|
| New question (miss) | LLM + tool + LLM | ~3,500–3,900 ms | ~$0.00013 |
| Exact repeat | exact tier (1 HMGET) | **23 ms** | $0 |
| Paraphrase, first time | embed + HNSW KNN | 118 ms (434 ms before the Bug 7 fix) | $0 |
| Same paraphrase again | memoized embedding + KNN | **41 ms** | $0 |

The first-time paraphrase cost is the CPU-bound embedding on a 0.1-vCPU instance. On the paid
0.5-vCPU tier, or with a GPU/ONNX-optimized host, it drops accordingly.

**Write path:** HSET with an embedding blob, then EXPIRE 24 h, in one transaction (MULTI/EXEC).

**Bypass policy:**
- Not read and not written: `force_refresh`, time-relative words, and PII (email, SSN, phone,
  card).
- Read but not written: answers that used the live `get_service_status` tool.

## 4. Environment & Secrets Configuration

| Variable | Example | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | `sk-...` | LLM calls (only on cache misses) |
| `REDIS_URL` | `redis://default:<password>@<host>:<port>` (cloud) or `redis://redis:6379/0` (compose) | Vector cache + stats |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | Cosine **similarity** for a hit. Values outside [0.5, 1] are rejected, so a distance such as 0.05 can't be passed by mistake |
| `LANGFUSE_PUBLIC_KEY` | `pk-lf-...` | Tracing |
| `LANGFUSE_SECRET_KEY` | `sk-lf-...` | Tracing |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | EU region (US: `https://us.cloud.langfuse.com`) |
| *(optional)* `LLM_MODEL`, `EMBEDDING_MODEL`, `CACHE_TTL_SECONDS` | | Overrides |

Copy `.env.example` to `.env` for local runs. `.env` is ignored by git **and** by Docker. In the
cloud, set the same names as Render environment variables. Secrets are `SecretStr` in
`src/config.py`, so they never appear in logs or error messages.

## 5. Local & Cloud Execution Commands

```bash
# local, without Docker (uses the Redis from REDIS_URL)
uv sync
uv run uvicorn src.main:app --port 8000          # open http://localhost:8000
uv run pytest -v                                 # 26 tests (Redis tests need RediSearch)

# full stack with Docker
docker compose up --build -d
docker compose ps
curl -f http://localhost:8000/health
docker compose exec api python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:8000/health').read())"

# re-run the threshold calibration
uv run python scripts/calibrate_threshold.py

# check the cloud deployment from your laptop
LIVE_BASE_URL=https://<your-app>.onrender.com uv run pytest -v -k live_cloud
```

**Render deployment:**
1. **New → Web Service → Build from GitHub → this repo.**
2. **Language: Docker**, Region **Virginia (US East)**, instance type **Free**.
3. Add the variables from section 4. `REDIS_URL` is the Redis Cloud URL.
4. Set **Health Check Path** to `/health`, then click **Deploy**.

**API:** `POST /api/chat {"message", "session_id", "force_refresh"}` · `GET /health` ·
`GET /api/stats` · `GET /metrics` (Prometheus text) · `GET /` (cockpit UI).

## 6. AI Audit Log Summary

The first draft was generated by an AI assistant (Claude) from the prompt in
[`ai_prompt_log.md`](ai_prompt_log.md). It is kept unchanged in [`docs/ai_draft_v0/`](docs/ai_draft_v0/).

| # | Flaw in the AI draft | Impact | Fix (and test) |
|---|---|---|---|
| 1 | **Distance/similarity inversion:** `if score >= 0.95` on a RediSearch COSINE *distance* | Almost every unrelated query became a cache **hit** with a wrong answer, while identical queries **missed** | `is_hit = distance <= 1 - threshold`; `test_distance_is_not_similarity`, `test_3_dissimilar_query_miss` |
| 2 | **Detached async spans:** `start_observation()` never made current, embedding run in `loop.run_in_executor` | Orphaned spans in Langfuse, no waterfall | Context-manager spans plus `asyncio.to_thread` (copies contextvars); `test_run_in_executor_would_orphan_the_span`, `test_5_span_context_integrity` |
| 3 | **Cache pollution:** every answer cached, including "right now" questions, personal data and live tool results | Stale health data and other users' data replayed for 24 h | Bypass guard plus a "live tool means don't store" rule; `test_bypass_guard_*`, `test_live_tool_answers_are_never_cached` |
| 4 | **Root container + secrets in layers:** single-stage `COPY . .` as root, no `.dockerignore` | `.env` baked into the image; container compromise gives root | Multi-stage, `USER appuser`, `.dockerignore`; `test_dockerfile_is_multistage_and_non_root`, `test_dockerignore_*` |
| 5 | **Fake health check:** `/health` returned "ok" without touching Redis | The platform keeps routing traffic to a broken instance | Real `PING` plus index check, 503 when down; `test_6_*`, `test_health_reports_503_when_redis_is_down` |
| 6 | Blocking `get_trace_url()` in the request path (found while testing) | An extra HTTP round trip to Langfuse on **every** request | Project id resolved once in a background thread, URL built locally |
| 7 | Cache hits took 434–800 ms on Render's 0.1-CPU free plan (found after deploying) | The cache was barely faster than its own overhead | Two-tier lookup (exact-hash fast path, then embedding + KNN), an LRU of embeddings, ONNX pinned to 1 thread; `test_exact_repeat_uses_fast_path_without_embedding` |

The full before/after diffs are in [`ai_prompt_log.md`](ai_prompt_log.md).
