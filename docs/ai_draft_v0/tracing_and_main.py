# AI DRAFT v0 - NOT USED. See src/telemetry/tracing.py, src/agent/backend.py and src/main.py.
import asyncio
from fastapi import FastAPI
from langfuse import Langfuse
from openai import AsyncOpenAI
import semantic_cache as cache

app = FastAPI()
langfuse = Langfuse()
client = AsyncOpenAI()


@app.post("/api/chat")
async def chat(body: dict):
    root = langfuse.start_observation(name="chat", input=body)        # not made "current"
    loop = asyncio.get_running_loop()
    if not body.get("force_refresh"):
        hit = await loop.run_in_executor(None, cache.get, body["message"])  # embedding in a thread
        span = langfuse.start_observation(name="Semantic Cache Lookup")   # created outside root context
        span.update(output={"hit": bool(hit)}); span.end()
        if hit:
            root.end()
            return hit
    resp = await client.chat.completions.create(
        model="gpt-4o-mini", messages=[{"role": "user", "content": body["message"]}])
    answer = resp.choices[0].message.content
    gen = langfuse.start_observation(name="LLM Generation", as_type="generation", model="gpt-4o-mini")
    gen.update(usage_details={"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens})
    gen.end()
    cache.set(body["message"], answer, resp.usage.total_tokens)      # caches EVERYTHING
    root.end()
    return {"cached": False, "response": answer}


@app.get("/health")
def health():
    return {"status": "ok"}                                          # never checks Redis
