"""Isolated captioning sanity check — mirrors satquery_caption_inference.ipynb's
own "Does the model actually read the image?" cell. Compares:
  - real S1/S2 features for a patch
  - zeroed ("blind") features
  - swapped-in another patch's features
against the running server's /caption endpoint. If real/blind/swapped all
produce near-identical captions, the projector isn't actually influencing
generation — that's a wiring bug, not a training-quality issue. If they
differ but the real-feature output still doesn't match the reference well,
that points at the adapter itself (training-quality / prompt mismatch), not
the pipeline.

Usage (server must already be running):
    python -m backend.test_caption_sanity <csv_path> [--rows N]
"""

import argparse
import ast

import pandas as pd
import requests

SERVER_URL = "http://localhost:8000"
FEAT_DIM = 2048


def parse_feat(cell: str):
    return ast.literal_eval(cell)


def caption(s1_feat, s2_feat, query):
    resp = requests.post(
        f"{SERVER_URL}/caption",
        json={"s1_feat": s1_feat, "s2_feat": s2_feat, "query": query},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["answer"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--rows", type=int, default=3)
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    df = df[df["type"].str.strip().str.lower() == "captioning"].reset_index(drop=True)
    if len(df) < 2:
        print("need at least 2 captioning rows in this CSV to test swapping")
        return

    zero = [0.0] * FEAT_DIM

    for i in range(min(args.rows, len(df))):
        r = df.iloc[i]
        j = (i + len(df) // 2) % len(df)  # a different row, for the swap test
        other = df.iloc[j]

        s1 = parse_feat(r["s1_features"])
        s2 = parse_feat(r["s2_features"])
        s1_other = parse_feat(other["s1_features"])
        s2_other = parse_feat(other["s2_features"])

        real = caption(s1, s2, r["input"])
        blind = caption(zero, zero, r["input"])
        swapped = caption(s1_other, s2_other, r["input"])

        print(f"\n{'='*90}")
        print(f"patch_id   : {r['patch_id']}")
        print(f"instruction: {r['input']}")
        print(f"reference  : {str(r['output'])[:300]}")
        print(f"\nreal    ({r['patch_id']}) : {real[:300]}")
        print(f"blind   (zeros)            : {blind[:300]}")
        print(f"swapped ({other['patch_id']}): {swapped[:300]}")
        print(f"\nreal == blind   : {real == blind}")
        print(f"real == swapped : {real == swapped}")


if __name__ == "__main__":
    main()
