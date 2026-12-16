"""
metrics_audit/sanity_check_dataset.py
-------------------------------------
Audits evals/dataset/ for label distribution, duplicate entries, and
how easily a trivial exact-skill-count baseline scores on the synthetic set.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.metrics import mean_reciprocal_rank, ndcg_at_k, precision_at_k, recall_at_k  # noqa: E402


def main():
    ds_dir = ROOT / "evals" / "dataset"
    jobs = json.loads((ds_dir / "job_descriptions.json").read_text(encoding="utf-8"))
    labels = json.loads((ds_dir / "relevance_labels.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ds_dir / "candidates.csv").fillna("")

    label_counts = Counter()
    per_job = {}
    for j in jobs:
        jid = j["id"]
        c = Counter(labels[jid].values())
        label_counts.update(c)
        per_job[jid] = {"title": j["title"], "counts": dict(c)}

    # Trivial baseline: rank solely by exact required_skills string-in-skills count
    p5s, p10s, r5s, r10s, ndcg5s, ndcg10s, rets, rels = [], [], [], [], [], [], [], []
    for j in jobs:
        jid = j["id"]
        gt = labels[jid]
        rel = {em for em, s in gt.items() if s >= 1}
        req = [s.lower().strip() for s in j["required_skills"]]
        scored = []
        for _, row in df.iterrows():
            c_skills = {s.strip().lower() for s in str(row["skills"]).split(",")}
            hits = sum(1 for s in req if s in c_skills)
            scored.append((hits, row["email"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        ret = [em for _, em in scored[:10]]
        rets.append(ret)
        rels.append(rel)
        p5s.append(precision_at_k(ret, rel, 5))
        p10s.append(precision_at_k(ret, rel, 10))
        r5s.append(recall_at_k(ret, rel, 5))
        r10s.append(recall_at_k(ret, rel, 10))
        ndcg5s.append(ndcg_at_k(ret, gt, 5))
        ndcg10s.append(ndcg_at_k(ret, gt, 10))

    summary = {
        "num_jobs": len(jobs),
        "num_candidates": len(df),
        "unique_emails": int(df["email"].nunique()),
        "total_annotations": sum(label_counts.values()),
        "label_distribution": {str(k): v for k, v in sorted(label_counts.items())},
        "per_job_counts": per_job,
        "trivial_exact_skill_count_baseline": {
            "p@5": round(sum(p5s) / len(p5s), 4),
            "p@10": round(sum(p10s) / len(p10s), 4),
            "r@5": round(sum(r5s) / len(r5s), 4),
            "r@10": round(sum(r10s) / len(r10s), 4),
            "mrr": round(mean_reciprocal_rank(rets, rels), 4),
            "ndcg@5": round(sum(ndcg5s) / len(ndcg5s), 4),
            "ndcg@10": round(sum(ndcg10s) / len(ndcg10s), 4),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
