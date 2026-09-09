"""Tests the pre-inference enrichment stage end-to-end against real CSV rows:
builds a metadata dict from the CSV's own columns (country/season/climate_zone
/lat/lon), runs it through enrich_query() (Tavily search + template fill),
and sends BOTH the raw and enriched query to the running server so you can
compare answers side by side.

Requires TAVILY_API_KEY set (backend/.env is loaded automatically by
importing backend.enrichment, same as main.py does).

Usage (server must already be running):
    python -m backend.test_enrichment binary_sample_dataframe.csv --rows 3
"""

import argparse
import ast

import pandas as pd
import requests
from dotenv import load_dotenv
import os

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from .enrichment import build_search_query, enrich_query
from .score_captioning import bleu4, rouge_l, token_f1

SERVER_URL = "http://localhost:8000"

TASK_TO_ENDPOINT = {
    "mcq": "/bin_mcq",
    "binary": "/bin_mcq",
    "captioning": "/caption",
}


def parse_feat(cell: str):
    return ast.literal_eval(cell)


def build_metadata(row) -> dict:
    """Pulls the metadata this CSV actually has into the shape
    enrichment.py expects (country/region key, at minimum)."""
    return {
        "country": row.get("country"),
        "season": row.get("season"),
        "climate_zone": row.get("climate_zone"),
        "latitude": row.get("latitude"),
        "longitude": row.get("longitude"),
    }


def call_endpoint(endpoint, s1_feat, s2_feat, query):
    resp = requests.post(
        f"{SERVER_URL}{endpoint}",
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
    df = df[df["type"].str.strip().str.lower().isin(TASK_TO_ENDPOINT.keys())].reset_index(drop=True)

    for i in range(min(args.rows, len(df))):
        row = df.iloc[i]
        task_type = str(row["type"]).strip().lower()
        endpoint = TASK_TO_ENDPOINT[task_type]

        s1_feat = parse_feat(row["s1_features"])
        s2_feat = parse_feat(row["s2_features"])
        metadata = build_metadata(row)

        search_query = build_search_query(metadata, row["input"])
        enriched = enrich_query(row["input"], metadata)

        print(f"\n{'='*90}")
        print(f"patch_id      : {row['patch_id']}")
        print(f"metadata      : country={metadata['country']} season={metadata['season']} "
              f"climate={metadata['climate_zone']}")
        print(f"raw query     : {row['input']}")
        print(f"search query  : {search_query}")
        print(f"enriched query: {enriched[:300]}{'...' if len(enriched) > 300 else ''}")
        print(f"reference     : {row['output']}")

        raw_answer = call_endpoint(endpoint, s1_feat, s2_feat, row["input"])
        enriched_answer = call_endpoint(endpoint, s1_feat, s2_feat, enriched)

        print(f"answer (raw)     : {raw_answer}")
        print(f"answer (enriched): {enriched_answer}")

        if task_type == "captioning":
            ref = str(row["output"])
            f1_raw, f1_enriched = token_f1(raw_answer, ref), token_f1(enriched_answer, ref)
            rl_raw, rl_enriched = rouge_l(raw_answer, ref), rouge_l(enriched_answer, ref)
            b4_raw, b4_enriched = bleu4(raw_answer, ref), bleu4(enriched_answer, ref)
            print(f"token-F1  : raw={f1_raw:.3f}  enriched={f1_enriched:.3f}  delta={f1_enriched - f1_raw:+.3f}")
            print(f"ROUGE-L   : raw={rl_raw:.3f}  enriched={rl_enriched:.3f}  delta={rl_enriched - rl_raw:+.3f}")
            print(f"BLEU-4    : raw={b4_raw:.3f}  enriched={b4_enriched:.3f}  delta={b4_enriched - b4_raw:+.3f}")


if __name__ == "__main__":
    main()
