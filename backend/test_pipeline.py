"""Quick smoke test: send real rows from a sample dataframe CSV through the
running local server (uvicorn backend.main:app) and compare against the
reference `output` column. Works with any CSV sharing the same schema as
random_sample_dataframe.csv / mcq_sample_dataframe.csv (patch_id, input,
output, type, s1_features, s2_features, ...).

Results are saved incrementally (row by row, not just at the end) to a CSV
under backend/test_results/ so a long run isn't lost if the terminal closes
or the run is interrupted partway through.

Usage (server must already be running separately):
    python -m backend.test_pipeline [csv_path] [--limit N]

    python -m backend.test_pipeline random_sample_dataframe.csv
    python -m backend.test_pipeline multi_query_image_sample_dataframe.csv --limit 20
"""

import argparse
import ast
import csv
import os
import time
from datetime import datetime

import pandas as pd
import requests

DEFAULT_CSV_PATH = "random_sample_dataframe.csv"
SERVER_URL = "http://localhost:8000"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results")

TASK_TO_ENDPOINT = {
    "mcq": "/bin_mcq",
    "binary": "/bin_mcq",
    "captioning": "/caption",
}


def parse_feat(cell: str):
    return ast.literal_eval(cell)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default=DEFAULT_CSV_PATH)
    parser.add_argument("--limit", type=int, default=None, help="only test the first N rows")
    args = parser.parse_args()

    print(f"loading {args.csv_path} ...")
    df = pd.read_csv(args.csv_path)
    if args.limit:
        df = df.head(args.limit)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.csv_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"{stem}_{timestamp}.csv")
    print(f"saving results incrementally to {out_path}")

    latencies_ms = []

    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["patch_id", "type", "query", "reference", "predicted", "latency_ms"])

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            task_type = str(row["type"]).strip().lower()
            endpoint = TASK_TO_ENDPOINT.get(task_type)
            if endpoint is None:
                print(f"[{i}/{len(df)}] [skip] patch_id={row['patch_id']} unsupported type={task_type!r}")
                continue

            s1_feat = parse_feat(row["s1_features"])
            s2_feat = parse_feat(row["s2_features"])

            t0 = time.perf_counter()
            resp = requests.post(
                f"{SERVER_URL}{endpoint}",
                json={"s1_feat": s1_feat, "s2_feat": s2_feat, "query": row["input"]},
                timeout=120,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            answer = resp.json()["answer"]
            latencies_ms.append((task_type, elapsed_ms))

            writer.writerow([row["patch_id"], task_type, row["input"], row["output"], answer, f"{elapsed_ms:.0f}"])
            out_f.flush()  # write-through so a crash/interrupt doesn't lose completed rows

            print(f"[{i}/{len(df)}] {task_type:10s} ref={str(row['output'])[:20]!r:22s} "
                  f"pred={str(answer)[:20]!r:22s} {elapsed_ms:.0f} ms")

    if latencies_ms:
        print(f"\n{'='*90}")
        print("LATENCY SUMMARY (wall-clock, includes HTTP round-trip)")
        overall = [ms for _, ms in latencies_ms]
        print(f"  n={len(overall)}  mean={sum(overall)/len(overall):.0f} ms  "
              f"min={min(overall):.0f} ms  max={max(overall):.0f} ms")
        for t in sorted(set(t for t, _ in latencies_ms)):
            vals = [ms for tt, ms in latencies_ms if tt == t]
            print(f"  {t:12s} n={len(vals)}  mean={sum(vals)/len(vals):.0f} ms")
        print(f"\nresults saved to {out_path}")


if __name__ == "__main__":
    main()
