# HireFlow Retrieval & Ranking Evaluation Report

**Date:** `2026-12-16 21:50:06 UTC` | **Commit:** `d7a1333` | **Dataset:** 8 JDs x 60 Candidates (480 annotations)

| Retrieval Mode | P@5 | P@10 | R@5 | R@10 | MRR | NDCG@5 | NDCG@10 | Groundedness | Avg Latency (ms) | LLM Calls/Run |
|---|---|---|---|---|---|---|---|---|---|---|
| **keyword** | 1.0000 | 0.7750 | 0.3857 | 0.5683 | 1.0000 | 0.9878 | 0.9517 | 100.0% | 7.5 ms | 0.0 |
| **embedding** | 1.0000 | 0.8000 | 0.3857 | 0.5871 | 1.0000 | 0.9891 | 0.9521 | 100.0% | 19.6 ms | 0.0 |
| **hybrid** | 1.0000 | 0.8125 | 0.3857 | 0.5931 | 1.0000 | 1.0000 | 0.9556 | 100.0% | 19.0 ms | 0.0 |
| **hybrid + LLM** | 1.0000 | 0.8125 | 0.3857 | 0.5931 | 1.0000 | 1.0000 | 0.9556 | 100.0% | 355.1 ms | 1.0 |
