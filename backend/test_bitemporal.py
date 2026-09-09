"""Tests the bi-temporal engine against real CDVQA feature-map data.

Loads cdvqa_features_200_subset.pkl (columns: img_id, feature_maps_img1,
feature_maps_img2, query, answer — each feature map is a real unpooled
Siamese-ResNet50 output, shape (2048, 8, 8)) and sends each row to
/bitemporal, scoring exact-match accuracy against the real ground truth.

NOTE on question_type: this pickle has no question_type column. For this
TEST ONLY, question_type is inferred from keywords in the query text (see
_infer_question_type below) — a rough heuristic, not something to reuse in
the frontend, which will let the user pick the type explicitly instead (per
the actual product design). A wrong inferred type routes to the wrong
classification head and produces a meaningless answer for that row, so
mislabeled rows are reported separately, not silently averaged in.

Usage (server must already be running):
    python -m backend.test_bitemporal cdvqa_features_200_subset.pkl [--limit N]
"""

import argparse
import csv
import os
import pickle
import re
import time
from datetime import datetime

import numpy as np
import requests

SERVER_URL = "http://localhost:8000"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_results")

# Keyword-based question_type inference — TEST-ONLY shortcut (see module
# docstring). Ordered so more specific phrases are checked before generic
# ones. CDVQA land-cover class names (used to detect "of <class>" =
# per-type ratio vs. a bare "of the imagery" = overall ratio).
_CLASS_NAMES = (r"non-vegetated ground surface|nvg-surface|building|tree|water|"
                r"low.?vegetation|playground")

_TYPE_PATTERNS = [
    ("change_to_what", re.compile(r"mainly changed to|changed (mostly|mainly) to|change(d)? to what", re.I)),
    ("largest_change", re.compile(r"largest change|changed the most|greatest change", re.I)),
    ("smallest_change", re.compile(r"smallest change|changed the least|least change", re.I)),
    # per-class-type ratio: "change ratio/percentage OF <a specific class>"
    ("change_ratio_types", re.compile(
        rf"(change (ratio|percentage) of ({_CLASS_NAMES})|percentage of ({_CLASS_NAMES}))", re.I)),
    # overall ratio/percentage: mentions ratio/percentage but NOT tied to a
    # specific class name — "change ratio of the imagery", "percentage of
    # changed/unchanged regions", "how much has changed", etc.
    ("change_ratio", re.compile(
        r"change ratio|non-change ratio|change percentage|percentage of (changed|non-change|unchanged)"
        r"|percentage of change|how much (of the area )?(has )?chang", re.I)),
    ("increase_or_not", re.compile(r"increase", re.I)),
    ("decrease_or_not", re.compile(r"decrease", re.I)),
    ("change_or_not", re.compile(r"chang(e|ed)", re.I)),  # fallback — broadest, checked last
]


def infer_question_type(query: str):
    for type_name, pattern in _TYPE_PATTERNS:
        if pattern.search(query):
            return type_name
    return None


def to_nested_list(arr) -> list:
    return np.asarray(arr, dtype=float).tolist()


def call_bitemporal(t1_feat, t2_feat, query, question_type):
    resp = requests.post(
        f"{SERVER_URL}/bitemporal",
        json={"t1_feat": t1_feat, "t2_feat": t2_feat, "query": query, "question_type": question_type},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["answer"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pkl_path")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    print(f"loading {args.pkl_path} ...")
    with open(args.pkl_path, "rb") as f:
        df = pickle.load(f)
    if args.limit:
        df = df.head(args.limit)
    print(f"{len(df)} rows loaded")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.pkl_path))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULTS_DIR, f"{stem}_{timestamp}.csv")
    print(f"saving results incrementally to {out_path}")

    correct = 0
    scored = 0
    skipped_unknown_type = 0
    latencies_ms = []

    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["img_id", "query", "inferred_type", "reference", "predicted", "correct", "latency_ms"])

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            query = row["query"]
            reference = str(row["answer"])
            qtype = infer_question_type(query)

            if qtype is None:
                skipped_unknown_type += 1
                writer.writerow([row["img_id"], query, "UNKNOWN", reference, "", "", ""])
                print(f"[{i}/{len(df)}] [skip] id={row['img_id']!s:8s} could not infer question_type: {query!r}")
                continue

            t1 = to_nested_list(row["feature_maps_img1"])
            t2 = to_nested_list(row["feature_maps_img2"])

            t0 = time.perf_counter()
            try:
                predicted = call_bitemporal(t1, t2, query, qtype)
            except requests.HTTPError as e:
                print(f"[{i}/{len(df)}] [error] {e}")
                writer.writerow([row["img_id"], query, qtype, reference, "ERROR", "", ""])
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies_ms.append(elapsed_ms)

            is_correct = predicted.strip().lower() == reference.strip().lower()
            correct += int(is_correct)
            scored += 1

            writer.writerow([row["img_id"], query, qtype, reference, predicted, is_correct, f"{elapsed_ms:.0f}"])
            out_f.flush()

            mark = "OK" if is_correct else "--"
            print(f"[{i}/{len(df)}] [{mark}] id={row['img_id']!s:8s} type={qtype:18s} ref={reference:15s} pred={predicted:15s} {elapsed_ms:.0f} ms")

    print(f"\n{'='*90}")
    print(f"scored={scored}  correct={correct}  accuracy={correct/scored:.2%}" if scored else "no rows scored")
    print(f"skipped (unknown question_type): {skipped_unknown_type}/{len(df)}")
    if latencies_ms:
        print(f"latency mean={sum(latencies_ms)/len(latencies_ms):.0f} ms  "
              f"min={min(latencies_ms):.0f} ms  max={max(latencies_ms):.0f} ms")
    print(f"\nresults saved to {out_path}")


if __name__ == "__main__":
    main()
