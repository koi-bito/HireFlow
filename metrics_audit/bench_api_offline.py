"""
metrics_audit/bench_api_offline.py
----------------------------------
Benchmarks the FastAPI app over real localhost HTTP (uvicorn + httpx)
for non-LLM endpoints (/health, /runs, /results/{run_id}, /feedback) using
a temporary SQLite DB. Reports cold-import time, server boot time, RPS,
p50/p95/p99 latencies, and error rates.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def bench_concurrent_get(client: httpx.Client, url: str, label: str, total_requests: int, concurrency: int) -> dict:
    for _ in range(5):
        client.get(url)

    latencies_ms = []
    errors = 0

    def one_call(_):
        t0 = time.perf_counter()
        r = client.get(url)
        dt = (time.perf_counter() - t0) * 1000.0
        return r.status_code, dt

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for status, dt in pool.map(one_call, range(total_requests)):
            latencies_ms.append(dt)
            if status >= 400:
                errors += 1
    total_s = time.perf_counter() - t_start

    return {
        "endpoint": label,
        "requests": total_requests,
        "concurrency": concurrency,
        "rps": round(total_requests / total_s, 1),
        "error_rate": round(errors / total_requests, 4),
        "p50_ms": round(median(latencies_ms), 2),
        "p95_ms": round(percentile(latencies_ms, 95), 2),
        "p99_ms": round(percentile(latencies_ms, 99), 2),
        "min_ms": round(min(latencies_ms), 2),
        "max_ms": round(max(latencies_ms), 2),
    }


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "bench_hireflow.db")
        env = os.environ.copy()
        env["HIREFLOW_TEST_MODE"] = "1"
        env["DB_PATH"] = db_path
        env["GOOGLE_API_KEY"] = "dummy-bench-key"

        # Seed DB with 20 realistic runs for /runs and /results/{run_id} benchmarking
        seed_code = (
            "import storage.db as db; "
            "db.init_db(); "
            "[db.save_run(f'run-{i}', {'run_id': f'run-{i}', 'ranked_candidates': [{'name': 'A', 'email': 'a@x.com', 'score': 90}], 'errors': []}, job_title='ML Engineer') for i in range(20)]"
        )
        subprocess.run([sys.executable, "-c", seed_code], env=env, cwd=str(ROOT), check=True)

        # Measure cold import time
        t_imp = time.perf_counter()
        subprocess.run([sys.executable, "-c", "import app"], env=env, cwd=str(ROOT), capture_output=True, text=True, check=True)
        cold_import_ms = round((time.perf_counter() - t_imp) * 1000.0, 1)

        port = find_free_port()
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            env=env,
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            t_boot = time.perf_counter()
            with httpx.Client(timeout=30.0, trust_env=False) as client:
                ready = False
                for _ in range(300):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Uvicorn exited early ({proc.returncode})")
                    try:
                        r = client.get(f"{base}/health")
                        if r.status_code == 200:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                if not ready:
                    raise RuntimeError("Uvicorn failed to start within 15s")
                boot_ms = round((time.perf_counter() - t_boot) * 1000.0, 1)

                health_bench = bench_concurrent_get(client, f"{base}/health", "GET /health", 200, 10)
                runs_bench = bench_concurrent_get(client, f"{base}/runs?limit=10&offset=0", "GET /runs", 200, 10)
                results_bench = bench_concurrent_get(client, f"{base}/results/run-0", "GET /results/{run_id}", 200, 10)

                fb_latencies = []
                fb_errors = 0
                for i in range(20):
                    t0 = time.perf_counter()
                    r = client.post(f"{base}/feedback", json={
                        "candidate_email": f"cand{i}@example.com",
                        "job_title": "ML Engineer",
                        "action": "shortlisted",
                        "run_id": "run-0",
                    })
                    fb_latencies.append((time.perf_counter() - t0) * 1000.0)
                    if r.status_code != 200:
                        fb_errors += 1

                output = {
                    "cold_import_ms": cold_import_ms,
                    "server_boot_ms": boot_ms,
                    "endpoints": [health_bench, runs_bench, results_bench],
                    "post_feedback_20reps": {
                        "min_ms": round(min(fb_latencies), 2),
                        "p50_ms": round(median(fb_latencies), 2),
                        "p95_ms": round(percentile(fb_latencies, 95), 2),
                        "max_ms": round(max(fb_latencies), 2),
                        "error_rate": round(fb_errors / 20, 4),
                    },
                }
                print(json.dumps(output, indent=2))
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
