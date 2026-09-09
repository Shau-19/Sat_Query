"""Scores a saved captioning test_pipeline.py results CSV using the same
token-F1 / ROUGE-L formulas as the training notebook
(QA_BIGEARTH_FULL(VQA).ipynb / satquery_caption_inference.ipynb), so results
here are directly comparable to what the model showed during training eval.

Usage:
    python -m backend.score_captioning backend/test_results/<file>.csv
"""

import math
import re
import sys
from collections import Counter

import pandas as pd


def _tok(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu4(pred, ref):
    """Standard sentence-level BLEU-4 with brevity penalty (n=1..4,
    uniform weights), self-contained (no nltk/sacrebleu dependency) —
    matches the training notebook's own hand-rolled metric approach."""
    p, r = _tok(pred), _tok(ref)
    if not p or not r:
        return float(p == r)

    precisions = []
    for n in range(1, 5):
        p_ngrams = _ngrams(p, n)
        r_ngrams = _ngrams(r, n)
        if not p_ngrams:
            precisions.append(0.0)
            continue
        overlap = sum((p_ngrams & r_ngrams).values())
        precisions.append(overlap / sum(p_ngrams.values()))

    if min(precisions) == 0.0:
        return 0.0

    geo_mean = math.exp(sum(math.log(pr) for pr in precisions) / 4)
    bp = 1.0 if len(p) > len(r) else math.exp(1 - len(r) / len(p))
    return bp * geo_mean


def token_f1(pred, ref):
    p, r = _tok(pred), _tok(ref)
    if not p or not r:
        return float(p == r)
    n = sum((Counter(p) & Counter(r)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(r)
    return 2 * pr * rc / (pr + rc)


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(cur[j], prev[j + 1]))
        prev = cur
    return prev[-1]


def rouge_l(pred, ref):
    p, r = _tok(pred), _tok(ref)
    if not p or not r:
        return float(p == r)
    l = _lcs(p, r)
    if l == 0:
        return 0.0
    pr, rc = l / len(p), l / len(r)
    return 2 * pr * rc / (pr + rc)


def main():
    csv_path = sys.argv[1]
    df = pd.read_csv(csv_path)
    df = df[df["type"] == "captioning"].reset_index(drop=True)
    if df.empty:
        print("no captioning rows found in this file")
        return

    df["f1"] = df.apply(lambda r: token_f1(r["predicted"], r["reference"]), axis=1)
    df["rouge_l"] = df.apply(lambda r: rouge_l(r["predicted"], r["reference"]), axis=1)
    df["bleu4"] = df.apply(lambda r: bleu4(r["predicted"], r["reference"]), axis=1)

    # Constant-caption baseline: the most common reference caption used as
    # the prediction for every row. Matches the notebook's own baseline
    # check — a model that only barely beats "always guess the most common
    # caption" hasn't really learned to read the image.
    most_common = df["reference"].value_counts().idxmax()
    base_f1 = df["reference"].apply(lambda ref: token_f1(most_common, ref)).mean()
    base_rl = df["reference"].apply(lambda ref: rouge_l(most_common, ref)).mean()
    base_bleu = df["reference"].apply(lambda ref: bleu4(most_common, ref)).mean()

    print(f"n={len(df)}")
    print(f"model     : token_f1={df['f1'].mean():.4f}  rouge_l={df['rouge_l'].mean():.4f}  bleu4={df['bleu4'].mean():.4f}")
    print(f"baseline  : token_f1={base_f1:.4f}  rouge_l={base_rl:.4f}  bleu4={base_bleu:.4f}")
    print(f"lift      : {df['f1'].mean() - base_f1:+.4f} f1, {df['rouge_l'].mean() - base_rl:+.4f} rouge_l, "
          f"{df['bleu4'].mean() - base_bleu:+.4f} bleu4")

    print("\nper-row:")
    for _, r in df.iterrows():
        print(f"  f1={r['f1']:.3f}  rouge_l={r['rouge_l']:.3f}  bleu4={r['bleu4']:.3f}  patch_id={r['patch_id']}")


if __name__ == "__main__":
    main()
