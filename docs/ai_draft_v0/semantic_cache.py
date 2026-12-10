# AI DRAFT v0 - NOT USED. See src/cache/semantic_cache.py for the audited version.
import json, time
import numpy as np
import redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer

SIMILARITY_THRESHOLD = 0.95
model = SentenceTransformer("all-MiniLM-L6-v2")
r = redis.Redis.from_url("redis://redis:6379/0")


def create_index():
    r.ft("cache").create_index(
        [TextField("query"), TextField("response"),
         VectorField("embedding", "HNSW", {"TYPE": "FLOAT32", "DIM": 384, "DISTANCE_METRIC": "COSINE"})],
        definition=IndexDefinition(prefix=["cache:"], index_type=IndexType.HASH),
    )


def get(query_text):
    vec = model.encode(query_text).astype(np.float32).tobytes()
    q = Query("*=>[KNN 1 @embedding $vec AS score]").return_fields("response", "score").dialect(2)
    res = r.ft("cache").search(q, query_params={"vec": vec})
    if res.docs:
        score = float(res.docs[0].score)
        if score >= SIMILARITY_THRESHOLD:          # "score above 0.95 means similar"
            return {"cached": True, "similarity": score, "response": res.docs[0].response}
    return None


def set(query_text, response_text, tokens_used, ttl=86400):
    vec = model.encode(query_text).astype(np.float32).tobytes()
    key = f"cache:{abs(hash(query_text))}"
    r.hset(key, mapping={"query": query_text, "response": response_text,
                         "tokens_used": tokens_used, "embedding": vec})
    r.expire(key, ttl)
