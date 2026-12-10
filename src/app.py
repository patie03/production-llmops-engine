"""LLMOps Live Operations Cockpit: a single-page web UI served by FastAPI at "/".

(FastAPI + HTML instead of Streamlit, so the whole stack ships as ONE container:
one Render service, one health check, no second port.)
"""

COCKPIT_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLMOps Live Operations Cockpit</title>
<style>
  :root{--bg:#0f1115;--panel:#171a21;--line:#2a2f3a;--text:#e7e9ee;--muted:#9aa3b2;--hit:#22c55e;--miss:#f59e0b;
        --bypass:#a78bfa;--accent:#60a5fa;--bad:#ef4444}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);
  font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
  header{padding:18px 28px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:14px}
  header h1{font-size:20px;margin:0} header .sub{color:var(--muted);font-size:13px}
  .pill{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid var(--line);color:var(--muted)}
  .pill.ok{color:var(--hit);border-color:#1f5f3a} .pill.bad{color:var(--bad);border-color:#6b2424}
  main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(320px,1fr);gap:20px;padding:20px 28px;max-width:1400px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
  .card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
  textarea{width:100%;min-height:70px;resize:vertical;background:#0c0e12;color:var(--text);border:1px solid var(--line);
    border-radius:8px;padding:10px;font:inherit}
  .row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:10px}
  button{background:var(--accent);color:#06121f;border:0;border-radius:8px;padding:9px 16px;font-weight:600;cursor:pointer}
  button:disabled{opacity:.5;cursor:wait} button.ghost{background:transparent;color:var(--muted);border:1px solid var(--line);font-weight:500}
  .chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
  .chip{font-size:12px;background:#0c0e12;border:1px solid var(--line);color:var(--muted);padding:5px 10px;border-radius:999px;cursor:pointer}
  .chip:hover{color:var(--text)}
  .stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
  .stat{background:#0c0e12;border:1px solid var(--line);border-radius:10px;padding:12px}
  .stat .v{font-size:24px;font-weight:700} .stat .l{font-size:12px;color:var(--muted)}
  .msg{border-top:1px solid var(--line);padding:14px 0}
  .q{color:var(--muted);font-size:13px;margin-bottom:6px}
  .badge{display:inline-block;font-weight:700;font-size:13px;padding:5px 10px;border-radius:8px;margin-bottom:8px}
  .badge.hit{background:#0f2a1b;color:var(--hit);border:1px solid #1f5f3a}
  .badge.miss{background:#2a1f0a;color:var(--miss);border:1px solid #6b4a12}
  .badge.bypass{background:#1e1736;color:var(--bypass);border:1px solid #4c3d86}
  .meta{font-size:12px;color:var(--muted);margin-top:6px}
  a{color:var(--accent)}
  .wf{margin-top:8px} .wf .r{display:grid;grid-template-columns:150px 1fr 80px;gap:8px;align-items:center;font-size:12px;margin:4px 0}
  .wf .track{position:relative;height:14px;background:#0c0e12;border-radius:4px;border:1px solid var(--line)}
  .wf .bar{position:absolute;top:0;bottom:0;border-radius:3px;min-width:3px}
  .muted{color:var(--muted)} code{background:#0c0e12;padding:1px 5px;border-radius:4px}
  @media (max-width:900px){main{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body>
<header>
  <div>
    <h1>&#9881;&#65039; LLMOps Live Operations Cockpit</h1>
    <div class="sub">Redis vector semantic cache &middot; Langfuse distributed tracing &middot; FastAPI on Docker</div>
  </div>
  <span id="health" class="pill">checking&hellip;</span>
</header>
<main>
  <section>
    <div class="card">
      <h2>Interactive chat console</h2>
      <textarea id="msg" placeholder="Ask the ops assistant&hellip;">How do I request access to the staging Kubernetes cluster?</textarea>
      <div class="row">
        <button id="send">Send</button>
        <label><input type="checkbox" id="bypass"> Force Cache Bypass</label>
        <span class="muted" style="font-size:12px">session <code id="sid"></code></span>
      </div>
      <div class="chips">
        <span class="chip" data-q="How do I request access to the staging Kubernetes cluster?">A: staging k8s access</span>
        <span class="chip" data-q="What is the procedure to get access to the staging k8s cluster?">B: paraphrase of A</span>
        <span class="chip" data-q="How do I reset my password?">password reset</span>
        <span class="chip" data-q="What are the steps of the redis failover runbook?">runbook</span>
        <span class="chip" data-q="Is the payments-api healthy right now?">live status (bypass)</span>
        <span class="chip" data-q="What is the VPN policy?">unrelated: VPN</span>
      </div>
    </div>
    <div class="card" style="margin-top:20px">
      <h2>Responses &amp; trace inspection drawer</h2>
      <div id="log"><div class="muted">No queries yet.</div></div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>Real-time telemetry &amp; savings</h2>
      <div class="stats">
        <div class="stat"><div class="v" id="s_total">0</div><div class="l">Total queries</div></div>
        <div class="stat"><div class="v" id="s_rate">0%</div><div class="l">Cache hit rate</div></div>
        <div class="stat"><div class="v" id="s_lat">0.0s</div><div class="l">Latency saved</div></div>
        <div class="stat"><div class="v" id="s_usd">$0.0000</div><div class="l">API dollars saved</div></div>
      </div>
      <div class="row"><button class="ghost" id="reset">Reset counters</button></div>
    </div>
    <div class="card" style="margin-top:20px">
      <h2>How a request flows</h2>
      <ol class="muted" style="padding-left:18px;margin:0;font-size:13px">
        <li>Bypass guard: time words, personal data, or <b>Force Cache Bypass</b> skip the cache.</li>
        <li>Exact repeat? One Redis hash lookup, no AI math. Otherwise: local embedding (bge-small, 384-d) &rarr; Redis HNSW KNN search (COSINE).</li>
        <li>Hit if similarity &ge; <b id="thr">0.95</b> (distance &le; 0.05) &rarr; instant answer, $0.</li>
        <li>Miss &rarr; LLM + tools &rarr; answer stored in Redis for 24 h (unless a live tool was used).</li>
        <li>Every step is a span in the Langfuse trace.</li>
      </ol>
    </div>
  </aside>
</main>
<script>
const $ = (id) => document.getElementById(id);
function store(k, v){ try{ if(v===undefined) return localStorage.getItem(k); localStorage.setItem(k, v);}catch(e){ return null; } }
let sid = store("llmops_sid"); if(!sid){ sid = "sess-" + Math.random().toString(36).slice(2, 10); store("llmops_sid", sid); }
$("sid").textContent = sid;
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const colors = {"Bypass Guard":"#a78bfa","Cache Check":"#22c55e","Exact-Match Lookup":"#22c55e","Embedding":"#34d399","Vector Search":"#10b981","LLM Call":"#f59e0b","LLM Call (final)":"#f59e0b",
                "Tool Dispatch":"#60a5fa","Cache Update":"#94a3b8"};

async function refreshStats(){
  try{
    const s = await (await fetch("/api/stats")).json();
    $("s_total").textContent = s.total_queries;
    $("s_rate").textContent = s.hit_rate_pct + "%";
    $("s_lat").textContent = s.latency_saved_s.toFixed(1) + "s";
    $("s_usd").textContent = "$" + s.dollars_saved.toFixed(4);
  }catch(e){}
}
async function refreshHealth(){
  try{
    const r = await fetch("/health"); const h = await r.json();
    $("health").textContent = r.ok ? `healthy · Redis connected · ${h.cached_entries} cached` : `degraded · ${h.redis}`;
    $("health").className = "pill " + (r.ok ? "ok" : "bad");
  }catch(e){ $("health").textContent = "unreachable"; $("health").className = "pill bad"; }
}
function waterfall(steps, total){
  if(!steps || !steps.length) return "";
  const span = Math.max(total, ...steps.map(s => s.start_ms + s.duration_ms), 1);
  return '<div class="wf">' + steps.map(s => {
    const left = (s.start_ms / span) * 100, width = Math.max((s.duration_ms / span) * 100, 0.6);
    return `<div class="r"><span>${esc(s.name)}</span><div class="track" title="${esc(s.detail)}">
      <div class="bar" style="left:${left}%;width:${width}%;background:${colors[s.name] || "#64748b"}"></div></div>
      <span class="muted">${s.duration_ms.toFixed(1)} ms</span></div>`;
  }).join("") + "</div>";
}
function render(q, r){
  let badge;
  if(r.cached){
    badge = `<span class="badge hit">⚡ CACHE HIT (Redis Vector Store · ${r.latency_ms.toFixed(0)}ms · $0.0000)</span>`;
  } else if(r.cache_bypass_reason){
    badge = `<span class="badge bypass">↻ CACHE BYPASS (${esc(r.cache_bypass_reason)}) · ${r.latency_ms.toFixed(0)}ms · $${r.cost_usd.toFixed(4)}</span>`;
  } else {
    badge = `<span class="badge miss">🤖 CACHE MISS (Frontier API · ${r.latency_ms.toFixed(0)}ms · $${r.cost_usd.toFixed(4)})</span>`;
  }
  const sim = r.similarity == null ? "n/a" : r.similarity.toFixed(4);
  const meta = r.cached
    ? `cosine similarity <b>${sim}</b> · matched “${esc(r.matched_query)}” · tokens saved ${r.tokens_saved} · $${r.cost_saved_usd.toFixed(5)} saved`
    : `model ${esc(r.model)} · ${r.prompt_tokens} prompt + ${r.completion_tokens} completion tokens · nearest similarity ${sim}` +
      (r.tools_used.length ? ` · tools: ${esc(r.tools_used.join(", "))}` : "") +
      ` · ${r.stored_in_cache ? "stored in cache" : "not cached"}`;
  const link = r.trace_url ? `<a href="${esc(r.trace_url)}" target="_blank" rel="noopener">Open this trace in Langfuse ↗</a>`
                           : `<span class="muted">trace ${esc(r.trace_id || "n/a")}</span>`;
  const div = document.createElement("div");
  div.className = "msg";
  div.innerHTML = `<div class="q">“${esc(q)}”</div>${badge}<div>${esc(r.response)}</div>
    <div class="meta">${meta}</div><details style="margin-top:8px"><summary class="muted" style="cursor:pointer">
    Trace inspection drawer</summary><div class="meta">${link}</div>${waterfall(r.steps, r.latency_ms)}</details>`;
  const log = $("log"); if(log.firstChild && log.firstChild.classList && log.firstChild.classList.contains("muted")) log.innerHTML = "";
  log.prepend(div);
}
async function send(){
  const q = $("msg").value.trim(); if(!q) return;
  $("send").disabled = true; $("send").textContent = "Thinking…";
  try{
    const r = await fetch("/api/chat", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({message:q, session_id:sid, force_refresh:$("bypass").checked})});
    const data = await r.json();
    if(!r.ok) throw new Error(data.detail || r.status);
    render(q, data);
  }catch(e){ alert("Request failed: " + e.message); }
  $("send").disabled = false; $("send").textContent = "Send";
  refreshStats(); refreshHealth();
}
$("send").onclick = send;
$("msg").addEventListener("keydown", e => { if(e.key === "Enter" && !e.shiftKey){ e.preventDefault(); send(); } });
document.querySelectorAll(".chip").forEach(c => c.onclick = () => { $("msg").value = c.dataset.q; });
$("reset").onclick = async () => { await fetch("/api/stats/reset", {method:"POST"}); refreshStats(); };
refreshStats(); refreshHealth();
</script>
</body>
</html>
"""
