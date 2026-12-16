"""
metrics_audit/bench_live_gemini.py
----------------------------------
Measures live Gemini API performance for HireFlow:
1. Cold (uncached) vs Warm (cached) GeminiEmbedder on 60 candidates.
2. Live end-to-end pipeline.invoke() (JD Parser -> Candidate Matcher -> Outreach -> Scheduler), 3 runs.
3. Live Recruiter Chat (conversational Gemini call + search tool call).
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Ensure offline test flag is NOT set
os.environ.pop("HIREFLOW_TEST_MODE", None)

from agents.jd_parser import run_jd_parser  # noqa: E402
from agents.recruiter_chat import handle_recruiter_chat  # noqa: E402
from pipeline.graph import pipeline  # noqa: E402
from retrieval.embedder import GeminiEmbedder  # noqa: E402


def bench_embeddings() -> dict:
    df = pd.read_csv(ROOT / "evals" / "dataset" / "candidates.csv").fillna("")
    texts = [
        f"Skills: {r['skills']} | Experience: {r['years_experience']} years | Location: {r['location']} | Summary: {r['summary']}"
        for _, r in df.iterrows()
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        emb = GeminiEmbedder(cache_dir=Path(tmpdir))
        t0 = time.perf_counter()
        vecs = emb.embed_texts(texts)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        warm_runs = []
        for _ in range(3):
            t1 = time.perf_counter()
            _ = emb.embed_texts(texts)
            warm_runs.append((time.perf_counter() - t1) * 1000.0)

        return {
            "candidate_count": len(texts),
            "embedding_model": emb.model_name,
            "vector_dim": int(vecs.shape[1]),
            "cold_uncached_ms": round(cold_ms, 1),
            "warm_cached_min_ms": round(min(warm_runs), 1),
            "warm_cached_p50_ms": round(median(warm_runs), 1),
            "warm_cached_max_ms": round(max(warm_runs), 1),
        }


def bench_live_pipeline(reps: int = 3) -> dict:
    raw_jd = (
        "We are seeking a Senior ML Engineer with 5+ years of experience in "
        "Python, PyTorch, NLP, transformers, and FastAPI. Remote. Full-time."
    )
    csv_path = str(ROOT / "evals" / "dataset" / "candidates.csv")

    runs = []
    for i in range(reps):
        state = {
            "raw_jd": raw_jd,
            "candidates_csv_path": csv_path,
            "parsed_jd": None,
            "ranked_candidates": None,
            "outreach_messages": None,
            "schedule": None,
            "errors": [],
        }
        t0 = time.perf_counter()
        out = pipeline.invoke(state)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        outreach = out.get("outreach_messages") or []
        max_words = max((len(m.get("body", "").split()) for m in outreach), default=0)
        runs.append({
            "run": i + 1,
            "latency_ms": round(dt_ms, 1),
            "job_title": (out.get("parsed_jd") or {}).get("job_title"),
            "ranked_count": len(out.get("ranked_candidates") or []),
            "outreach_count": len(outreach),
            "outreach_max_words": max_words,
            "schedule_count": len(out.get("schedule") or []),
            "errors": out.get("errors") or [],
        })

    latencies = [r["latency_ms"] for r in runs]
    return {
        "reps": reps,
        "min_ms": round(min(latencies), 1),
        "p50_ms": round(median(latencies), 1),
        "max_ms": round(max(latencies), 1),
        "runs": runs,
    }


def bench_jd_parser(reps: int = 3) -> dict:
    raw_jd = (
        "We are seeking a Senior ML Engineer with 5+ years of experience in "
        "Python, PyTorch, NLP, transformers, and FastAPI. Remote. Full-time."
    )
    latencies = []
    titles = []
    errors_total = 0
    for _ in range(reps):
        t0 = time.perf_counter()
        res = run_jd_parser({"raw_jd": raw_jd, "errors": []})
        latencies.append((time.perf_counter() - t0) * 1000.0)
        titles.append((res.get("parsed_jd") or {}).get("job_title"))
        errors_total += len(res.get("errors") or [])
    return {
        "reps": reps,
        "min_ms": round(min(latencies), 1),
        "p50_ms": round(median(latencies), 1),
        "max_ms": round(max(latencies), 1),
        "titles": titles,
        "errors_total": errors_total,
    }


def bench_live_chat(reps: int = 3) -> dict:
    conv_latencies = []
    conv_chars = []
    search_latencies = []
    search_tools = []
    for i in range(reps):
        t0 = time.perf_counter()
        conv = handle_recruiter_chat(
            message="What qualities matter most when evaluating a Senior ML Engineer?",
            session_id=f"audit-live-chat-{i}",
        )
        conv_latencies.append((time.perf_counter() - t0) * 1000.0)
        conv_chars.append(len(conv.get("reply", "")))

        t1 = time.perf_counter()
        search = handle_recruiter_chat(
            message="Find candidates for Senior ML Engineer with Python and PyTorch",
            session_id=f"audit-live-chat-{i}",
        )
        search_latencies.append((time.perf_counter() - t1) * 1000.0)
        search_tools.append([tc.get("tool") for tc in search.get("tool_calls", [])])

    return {
        "reps": reps,
        "conversational_min_ms": round(min(conv_latencies), 1),
        "conversational_p50_ms": round(median(conv_latencies), 1),
        "conversational_max_ms": round(max(conv_latencies), 1),
        "conversational_reply_chars": conv_chars,
        "search_min_ms": round(min(search_latencies), 1),
        "search_p50_ms": round(median(search_latencies), 1),
        "search_max_ms": round(max(search_latencies), 1),
        "search_tool_calls": search_tools,
    }


def main():
    emb = bench_embeddings()
    print("EMBEDDINGS:", json.dumps(emb, indent=2), flush=True)
    jd = bench_jd_parser(reps=3)
    print("JD_PARSER:", json.dumps(jd, indent=2), flush=True)
    chat = bench_live_chat(reps=3)
    print("LIVE_CHAT:", json.dumps(chat, indent=2), flush=True)
    pipe = bench_live_pipeline(reps=1)
    print("LIVE_PIPELINE:", json.dumps(pipe, indent=2), flush=True)


if __name__ == "__main__":
    main()
