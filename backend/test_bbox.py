"""Bounding-box test: sends real rows from a bbox sample dataframe CSV
through the running local server's /bbox endpoint, parses the model's raw
output into (x1, y1, x2, y2), and scores it against the reference box via
IoU (matching the training notebook's own compute_iou() approach).

Usage (server must already be running):
    python -m backend.test_bbox bounding_box_sample_dataframe.csv [--limit N]
"""

import argparse
import ast
import csv
import os
import time
from datetime import datetime

import pandas as pd
import requests

from .models.tasks.bbox import parse_bbox

SERVER_URL = "http://localhost:8000"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results")


def parse_feat(cell: str):
    return ast.literal_eval(cell)


def parse_ref_box(raw: str):
    """Reference boxes are stored as '[x1 y1, x2 y2]' — same format the
    model is asked to produce. Reuse the same parser for consistency."""
    return parse_bbox(raw)


def iou(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    print(f"loading {args.csv_path} ...")
    df = pd.read_csv(args.csv_path)
    df = df[df["type"].str.strip().str.lower() == "bounding box"].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.csv_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"{stem}_{timestamp}.csv")
    print(f"saving results incrementally to {out_path}")

    ious = []
    parse_failures = 0
    latencies_ms = []

    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["patch_id", "query", "reference_raw", "predicted_raw",
                          "reference_box", "predicted_box", "iou", "latency_ms"])

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            s1_feat = parse_feat(row["s1_features"])
            s2_feat = parse_feat(row["s2_features"])

            t0 = time.perf_counter()
            resp = requests.post(
                f"{SERVER_URL}/bbox",
                json={"s1_feat": s1_feat, "s2_feat": s2_feat, "query": row["input"]},
                timeout=120,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()
            raw_answer = data["answer"]
            pred_box = tuple(data["bbox"]) if data.get("bbox") is not None else None

            ref_box = parse_ref_box(row["output"])
            score = iou(pred_box, ref_box)
            if pred_box is None:
                parse_failures += 1
            ious.append(score)
            latencies_ms.append(elapsed_ms)

            writer.writerow([row["patch_id"], row["input"], row["output"], raw_answer,
                              ref_box, pred_box, f"{score:.4f}", f"{elapsed_ms:.0f}"])
            out_f.flush()

            print(f"[{i}/{len(df)}] iou={score:.3f}  ref={ref_box}  "
                  f"pred={pred_box}  {elapsed_ms:.0f} ms")

    if ious:
        print(f"\n{'='*90}")
        print(f"n={len(ious)}  mean_iou={sum(ious)/len(ious):.4f}  "
              f"parse_failures={parse_failures}/{len(ious)}")
        print(f"latency mean={sum(latencies_ms)/len(latencies_ms):.0f} ms")
        print(f"\nresults saved to {out_path}")


if __name__ == "__main__":
    main()
