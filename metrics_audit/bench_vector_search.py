"""
metrics_audit/bench_vector_search.py
------------------------------------
Honest micro-benchmark for retrieval.index.CandidateIndex NumPy cosine search.
Tests both 768-d (claim baseline) and 3072-d (actual gemini-embedding-001 dimension)
across N = 60, 1_000, 10_000, 50_000 candidate vectors with warm-up and 20 repetitions.
"""

import json
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retrieval.embedder import FakeEmbedder, normalize_vectors  # noqa: E402
from retrieval.index import CandidateIndex  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def bench_pool(n_candidates: int, dim: int, top_k: int = 10, warmup: int = 5, reps: int = 20) -> dict:
    rng = np.random.default_rng(42)
    vectors = normalize_vectors(rng.standard_normal((n_candidates, dim), dtype=np.float32))
    query = normalize_vectors(rng.standard_normal((1, dim), dtype=np.float32))[0]

    df = pd.DataFrame({
        "name": [f"Candidate {i}" for i in range(n_candidates)],
        "email": [f"cand{i}@example.com" for i in range(n_candidates)],
        "skills": ["Python, FastAPI, Docker" for _ in range(n_candidates)],
        "years_experience": [5 for _ in range(n_candidates)],
        "location": ["Remote" for _ in range(n_candidates)],
        "summary": ["Backend software engineer" for _ in range(n_candidates)],
    })

    index = CandidateIndex(embedder=FakeEmbedder(dimension=dim))
    index.df = df
    index.vectors = vectors

    for _ in range(warmup):
        index.search(query, top_k=top_k)

    latencies_ms = []
    dot_only_ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = index.search(query, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        scores = np.dot(index.vectors, query)
        _ = np.argsort(scores)[::-1][:top_k]
        dot_only_ms.append((time.perf_counter() - t1) * 1000.0)

    return {
        "n_candidates": n_candidates,
        "dim": dim,
        "vector_matrix_mb": round(vectors.nbytes / (1024 * 1024), 2),
        "index_search_min_ms": round(min(latencies_ms), 3),
        "index_search_p50_ms": round(median(latencies_ms), 3),
        "index_search_p95_ms": round(percentile(latencies_ms, 95), 3),
        "index_search_max_ms": round(max(latencies_ms), 3),
        "numpy_dot_sort_p50_ms": round(median(dot_only_ms), 3),
        "numpy_dot_sort_p95_ms": round(percentile(dot_only_ms, 95), 3),
    }


def main():
    configs = [
        (60, 768),
        (1000, 768),
        (10000, 768),
        (50000, 768),
        (60, 3072),
        (1000, 3072),
        (10000, 3072),
        (50000, 3072),
    ]
    results = [bench_pool(n, d) for n, d in configs]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
