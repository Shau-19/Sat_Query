"""Computes per-type accuracy + latency stats from a saved test_pipeline.py
results CSV, and captioning F1/ROUGE-L via score_captioning's formulas.
Prints a single JSON blob so it's easy to pull into a report.

Usage:
    python -m backend.summarize_results backend/test_results/<file>.csv
"""

import json
import sys

import pandas as pd

from .score_captioning import bleu4, rouge_l, token_f1


def main():
    csv_path = sys.argv[1]
    df = pd.read_csv(csv_path)

    out = {"file": csv_path, "n_total": len(df), "by_type": {}}

    for t, group in df.groupby(df["type"].str.strip().str.lower()):
        n = len(group)
        lat = group["latency_ms"].astype(float)
        entry = {
            "n": n,
            "latency_mean_ms": round(lat.mean(), 1),
            "latency_min_ms": round(lat.min(), 1),
            "latency_max_ms": round(lat.max(), 1),
        }
        if t == "captioning":
            f1 = group.apply(lambda r: token_f1(r["predicted"], r["reference"]), axis=1)
            rl = group.apply(lambda r: rouge_l(r["predicted"], r["reference"]), axis=1)
            b4 = group.apply(lambda r: bleu4(r["predicted"], r["reference"]), axis=1)
            most_common = group["reference"].value_counts().idxmax()
            base_f1 = group["reference"].apply(lambda ref: token_f1(most_common, ref)).mean()
            base_rl = group["reference"].apply(lambda ref: rouge_l(most_common, ref)).mean()
            base_b4 = group["reference"].apply(lambda ref: bleu4(most_common, ref)).mean()
            entry["token_f1"] = round(f1.mean(), 4)
            entry["rouge_l"] = round(rl.mean(), 4)
            entry["bleu4"] = round(b4.mean(), 4)
            entry["baseline_token_f1"] = round(base_f1, 4)
            entry["baseline_rouge_l"] = round(base_rl, 4)
            entry["baseline_bleu4"] = round(base_b4, 4)
        else:
            correct = (group["reference"].astype(str).str.strip().str.lower()
                       == group["predicted"].astype(str).str.strip().str.lower())
            entry["correct"] = int(correct.sum())
            entry["accuracy"] = round(correct.mean(), 4)

        out["by_type"][t] = entry

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
