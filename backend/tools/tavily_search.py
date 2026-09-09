"""Tavily web search client — used only by the pre-inference query
enrichment stage (see backend/enrichment.py). Deterministic tool call: no
LLM decides whether to search here, the metadata-presence check upstream
already made that call.

Requires TAVILY_API_KEY set in the environment. Get a key at
https://tavily.com after creating an account.
"""

import logging
import os
import re

import requests

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_SNIPPET_CHARS = 180  # per-result cap, keeps the enriched prompt bounded — tightened
                      # from 300: there is no LLM downstream filtering search results
                      # before they reach the fine-tuned model, so less text means
                      # less room for an off-topic result to derail the answer.
_MAX_SNIPPETS = 2     # only the top N raw snippets when falling back — keeps noise down

# Encyclopedic/geographic/climate-data sources only — universally applicable
# (not tied to any one country), chosen because they're general-reference
# sites unlikely to carry opinion, marketing, or SEO-bait content. This is
# the search-restriction half of the enrichment-noise fix: even for the
# regional-context questions enrichment.py still allows (climate, rainfall,
# terrain — see its _TOPIC_KEYWORDS `safe` flag), the search itself stays
# scoped to a small set of trustworthy general references rather than the
# open web.
_TRUSTED_DOMAINS = [
    "en.wikipedia.org",
    "worldbank.org",
    "climate-data.org",
    "britannica.com",
    "weather-and-climate.com",
    "meteoblue.com",
]

logger = logging.getLogger("satquery.tools.tavily")

# Strips common scraped-page noise: citation bylines ("by X · 2023 · Cited by
# N —"), markdown headers ("# ..."), and leading/trailing whitespace — this
# is what was leaking into enriched prompts as junk before this cleanup.
_CITATION_PREFIX_RE = re.compile(r"^\s*by\s+.+?—\s*", re.IGNORECASE)
_MD_HEADER_RE = re.compile(r"^#+\s*", re.MULTILINE)


class TavilySearchError(Exception):
    pass


def _clean_snippet(text: str) -> str:
    text = _CITATION_PREFIX_RE.sub("", text)
    text = _MD_HEADER_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > _SNIPPET_CHARS:
        # cut at the last sentence boundary before the cap, not mid-word
        cut = text[:_SNIPPET_CHARS]
        last_period = cut.rfind(". ")
        text = cut[:last_period + 1] if last_period > 0 else cut
    return text


def search(query: str, max_results: int = 3, timeout: float = 10.0) -> str:
    """Runs a Tavily search and returns clean context text, ready to drop
    into the enrichment template's {search_context} placeholder. Prefers
    Tavily's own synthesized `answer` (include_answer=True) — a single,
    clean fact rather than raw scraped snippets — and only falls back to
    cleaned, sentence-bounded snippets if no answer was synthesized. Returns
    "" if there's nothing usable — callers should treat empty context as
    "nothing found", not an error."""
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise TavilySearchError(
            "TAVILY_API_KEY not set — get a key at https://tavily.com and "
            "set it in the environment before calling tavily_search.search()"
        )

    logger.info(f"[tavily] searching: {query!r} (max_results={max_results})")

    try:
        resp = requests.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": True,
                "include_domains": _TRUSTED_DOMAINS,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.RequestException:
        logger.exception(f"[tavily] search failed for query: {query!r}")
        raise

    data = resp.json()
    results = data.get("results", [])
    answer = data.get("answer")

    logger.info(f"[tavily] got {len(results)} result(s) for: {query!r} "
                f"(synthesized answer: {'yes' if answer else 'no'})")
    for r in results:
        logger.info(f"[tavily]   - {r.get('url', '(no url)')} — {r.get('title', '(no title)')}")

    if answer:
        context = answer.strip()
    else:
        snippets = [_clean_snippet(r.get("content", "")) for r in results[:_MAX_SNIPPETS]
                    if r.get("content")]
        context = "\n".join(s for s in snippets if s)

    logger.info(f"[tavily] search_context ({len(context)} chars): {context[:200]!r}"
                f"{'...' if len(context) > 200 else ''}")
    return context
