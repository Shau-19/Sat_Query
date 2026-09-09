"""Cross-modal ablation test: for every row across bbox/captioning/mcq/binary,
runs inference three times — S1-only (S2 zeroed), S2-only (S1 zeroed), and
S1+S2 fused (both real) — to measure how much cross-modal fusion actually
contributes versus a single sensor alone.

Combines multi_query_image_sample_dataframe.csv (binary/mcq/captioning) and
bounding_box_sample_dataframe.csv (bbox) into one run, one combined report.

Usage (server must already be running):
    python -m backend.test_cross_modal
    python -m backend.test_cross_modal --limit 20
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
from .score_captioning import bleu4, rouge_l, token_f1

SERVER_URL = "http://localhost:8000"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results")
FEAT_DIM = 2048

TASK_TO_ENDPOINT = {"mcq": "/bin_mcq", "binary": "/bin_mcq", "captioning": "/caption", "bounding box": "/bbox"}

MODES = ["s1_only", "s2_only", "fused"]


def parse_feat(cell: str):
    return ast.literal_eval(cell)


def iou(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def call_endpoint(endpoint, s1_feat, s2_feat, query):
    resp = requests.post(
        f"{SERVER_URL}{endpoint}",
        json={"s1_feat": s1_feat, "s2_feat": s2_feat, "query": query},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def score_row(task_type, reference, data):
    """Returns a dict of metric_name -> score for this single prediction."""
    zeros = [0.0] * FEAT_DIM
    if task_type == "bounding box":
        pred_box = tuple(data["bbox"]) if data.get("bbox") is not None else None
        ref_box = parse_bbox(str(reference))
        return {"iou": iou(pred_box, ref_box)}, data["answer"]
    if task_type == "captioning":
        pred = data["answer"]
        ref = str(reference)
        return {"token_f1": token_f1(pred, ref), "rouge_l": rouge_l(pred, ref), "bleu4": bleu4(pred, ref)}, pred
    # binary / mcq
    pred = data["answer"]
    correct = str(pred).strip().lower() == str(reference).strip().lower()
    return {"accuracy": float(correct)}, pred


def load_rows(limit):
    df1 = pd.read_csv("multi_query_image_sample_dataframe.csv")
    df2 = pd.read_csv("bounding_box_sample_dataframe.csv")
    df2 = df2[df2["type"].str.strip().str.lower() == "bounding box"]
    df = pd.concat([df1, df2], ignore_index=True)
    df["type"] = df["type"].str.strip().str.lower()
    df = df[df["type"].isin(TASK_TO_ENDPOINT.keys())].reset_index(drop=True)
    if limit:
        df = df.head(limit)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = load_rows(args.limit)
    print(f"{len(df)} rows loaded across tasks: {df['type'].value_counts().to_dict()}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"cross_modal_report_{timestamp}.csv")
    print(f"saving results incrementally to {out_path}")

    zeros = [0.0] * FEAT_DIM

    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["patch_id", "s1_name", "type", "mode", "query", "reference",
                          "predicted", "metric", "score", "latency_ms"])

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            task_type = row["type"]
            endpoint = TASK_TO_ENDPOINT[task_type]
            s1_feat = parse_feat(row["s1_features"])
            s2_feat = parse_feat(row["s2_features"])

            for mode in MODES:
                if mode == "s1_only":
                    feats = (s1_feat, zeros)
                elif mode == "s2_only":
                    feats = (zeros, s2_feat)
                else:
                    feats = (s1_feat, s2_feat)

                t0 = time.perf_counter()
                try:
                    data = call_endpoint(endpoint, feats[0], feats[1], row["input"])
                except requests.HTTPError as e:
                    print(f"[{i}/{len(df)}] [{mode}] [error] {e}")
                    continue
                elapsed_ms = (time.perf_counter() - t0) * 1000

                metrics, predicted = score_row(task_type, row["output"], data)
                for metric_name, score in metrics.items():
                    writer.writerow([row["patch_id"], row["s1_name"], task_type, mode,
                                      row["input"], row["output"], predicted, metric_name,
                                      f"{score:.4f}", f"{elapsed_ms:.0f}"])
                out_f.flush()

                metric_str = ", ".join(f"{k}={v:.3f}" for k, v in metrics.items())
                print(f"[{i}/{len(df)}] [{mode:8s}] {task_type:12s} {metric_str} {elapsed_ms:.0f} ms")

    print(f"\nresults saved to {out_path}")
    summarize(out_path)


def summarize(long_csv_path):
    """Builds the ranked summary report: per (task, mode) mean score, plus
    the single best-performing patch_id/s1_name per mode."""
    df = pd.read_csv(long_csv_path)

    print(f"\n{'='*90}")
    print("MEAN SCORE BY TASK x MODE")
    primary_metric = {"bounding box": "iou", "captioning": "token_f1", "binary": "accuracy", "mcq": "accuracy"}
    for task, metric in primary_metric.items():
        sub = df[(df["type"] == task) & (df["metric"] == metric)]
        if sub.empty:
            continue
        print(f"\n{task} ({metric}):")
        for mode in MODES:
            m = sub[sub["mode"] == mode]["score"]
            if len(m):
                print(f"  {mode:8s} n={len(m):3d}  mean={m.mean():.4f}")

    summary_path = os.path.join(RESULTS_DIR, "cross_modal_summary.csv")
    rows = []
    for task, metric in primary_metric.items():
        sub = df[(df["type"] == task) & (df["metric"] == metric)]
        if sub.empty:
            continue
        for mode in MODES:
            m = sub[sub["mode"] == mode]
            if m.empty:
                continue
            rows.append({"task": task, "mode": mode, "metric": metric,
                         "n": len(m), "mean_score": round(m["score"].mean(), 4)})
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"\nmean-score summary saved to {summary_path}")

    # Best-performing identifier per TASK x MODE (the curated shortlist to keep
    # handy) — s1_only keyed by s1_name, s2_only/fused keyed by patch_id, using
    # each task's own primary metric so bbox is ranked on IoU, captioning on
    # token-F1, binary/mcq on accuracy — never blended across tasks.
    best_path = os.path.join(RESULTS_DIR, "cross_modal_best_per_mode.csv")
    best_rows = []
    for task, metric in primary_metric.items():
        for mode, key_col in [("s1_only", "s1_name"), ("s2_only", "patch_id"), ("fused", "patch_id")]:
            sub = df[(df["type"] == task) & (df["metric"] == metric) & (df["mode"] == mode)]
            if sub.empty:
                continue
            per_key = sub.groupby(key_col)["score"].mean().sort_values(ascending=False)
            best_id = per_key.index[0]
            best_rows.append({"task": task, "mode": mode, "metric": metric,
                              "identifier_type": key_col, "best_identifier": best_id,
                              "score": round(per_key.iloc[0], 4)})
            print(f"BEST [{task} / {mode}] -> {key_col}={best_id}  ({metric}={per_key.iloc[0]:.4f})")
    pd.DataFrame(best_rows).to_csv(best_path, index=False)
    print(f"\nbest-per-task-per-mode (curated shortlist) saved to {best_path}")


if __name__ == "__main__":
    main()
