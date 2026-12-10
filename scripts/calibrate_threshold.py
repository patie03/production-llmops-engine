"""Empirical threshold calibration: how similar are paraphrases vs. unrelated questions?

Run:  uv run python scripts/calibrate_threshold.py
Writes results/calibration.json and prints a table. Uses only local models (no API cost).
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cache.semantic_cache import normalize_query  # noqa: E402

MODELS = ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5"]

PARAPHRASES = [
    ("How do I reset my password?", "What are the steps to reset my password?"),
    ("How do I reset my password?", "What are the steps to change my login password?"),
    ("How do I reset my password?", "how do i reset my password"),
    ("How do I request access to the staging Kubernetes cluster?",
     "What is the procedure to get permissions for the staging k8s environment?"),
    ("How do I request access to the staging Kubernetes cluster?",
     "What is the procedure to get access to the staging k8s cluster?"),
    ("How do I request access to the staging Kubernetes cluster?",
     "How can I request access to the staging Kubernetes cluster?"),
    ("What are the steps of the redis failover runbook?", "Walk me through the redis failover runbook steps"),
    ("What is the VPN policy?", "What's our VPN policy?"),
]
UNRELATED = [
    "How do I reset my password?",
    "Which VPN gateway should the US-West office use?",
    "How do I request access to the staging Kubernetes cluster?",
    "What are the steps of the redis failover runbook?",
    "Who approves cloud spend over $500?",
    "When does on-call hand-off happen?",
]


def main() -> None:
    from fastembed import TextEmbedding

    out = {}
    for name in MODELS:
        m = TextEmbedding(model_name=name)

        def emb(t: str) -> np.ndarray:
            v = np.asarray(next(iter(m.embed([normalize_query(t)]))), dtype=np.float32)
            return v / np.linalg.norm(v)

        para = [(a, b, float(emb(a) @ emb(b))) for a, b in PARAPHRASES]
        unrel = [(a, b, float(emb(a) @ emb(b))) for a, b in combinations(UNRELATED, 2)]
        out[name] = {"paraphrases": para, "unrelated": unrel,
                     "max_unrelated": max(s for *_, s in unrel), "min_paraphrase": min(s for *_, s in para)}
        print(f"\n=== {name}")
        for a, b, s in para:
            print(f"  PARA {s:.4f}  {a!r} ~ {b!r}")
        print(f"  max unrelated similarity: {out[name]['max_unrelated']:.4f}")

    path = Path(__file__).resolve().parents[1] / "results" / "calibration.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
