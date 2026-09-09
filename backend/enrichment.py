"""Pre-inference query enrichment.

Deterministic gate (no LLM decides whether to enrich — this is a plain
presence check, same principle as the Grand Router/Band Router being
hardcoded rather than model calls):

    metadata present for this image?
        no  -> flow unchanged, raw query goes to the fine-tuned LLM as-is
        yes -> web search using metadata + query topic -> fold results into
               the query via a fixed template -> enriched query goes to the
               fine-tuned LLM instead of the raw one

Metadata extraction itself isn't implemented yet (see README's Open Work —
the per-branch "Metadata Extract" step is still just a design placeholder),
so `metadata` here is whatever dict a caller has available; pass None/{} to
get the unchanged-flow behavior.
"""

import re
from typing import Optional

from .tools.tavily_search import search as tavily_search

ENRICHMENT_TEMPLATE = (
    "Image metadata: {metadata_summary}\n"
    "Relevant context: {search_context}\n"
    "Question: {original_query}"
)


def _summarize_metadata(metadata: dict) -> str:
    """Plain 'key: value' text so the LLM sees the metadata directly, not
    just its downstream effect on the search query. Skips empty/None
    fields rather than printing them as 'None'."""
    parts = []
    for key in ("country", "region", "season", "climate_zone", "latitude", "longitude"):
        value = metadata.get(key)
        if value not in (None, ""):
            parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else "none"

# Fixed topic keyword sets keyed to what the question is actually asking
# about — deterministic string matching, no LLM call. Each maps a detected
# intent to a narrow, land-cover/geography-focused search phrase instead of
# dumping the raw instruction sentence at a search engine (that produced
# generic country-trivia results with no bearing on the actual patch — see
# the enrichment-noise investigation). Checked in order; first match wins,
# so more specific intents (rain/climate) are listed before the generic
# land-cover fallback.
#
# `safe` marks whether web search can actually help answer this kind of
# question. Regional-context questions (climate, rainfall, terrain) ask
# about something genuinely true of the whole area, so a web search adds
# real signal. Content questions (agriculture, forest, urban, water,
# captioning's "describe this image") ask about THIS SPECIFIC PATCH's
# actual pixels — a web search can only return area-wide generalizations
# ("this region is mostly forest"), which measurably misled the model in
# testing (a real arable-land patch got hallucinated as "coniferous forest"
# after a search result mentioned regional forest cover). For those,
# enrichment is skipped entirely — the model's own visual features are the
# only real source of truth, and a wrong-but-plausible-sounding web result
# is worse than no context at all.
_TOPIC_KEYWORDS: list[tuple[str, re.Pattern, str, bool]] = [
    ("rainfall", re.compile(r"\brain|precipitat|monsoon|wet season|dry season\b", re.I), "average rainfall and precipitation patterns", True),
    ("climate", re.compile(r"\bclimate|temperature|weather\b", re.I), "climate and typical weather conditions", True),
    ("terrain", re.compile(r"\belevation|terrain|mountain|hill|valley|slope|topograph\b", re.I), "terrain and elevation", True),
    ("water", re.compile(r"\bwater|river|lake|coast|wetland|flood\b", re.I), "water bodies, rivers, and flooding risk", False),
    ("urban", re.compile(r"\burban|building|city|town|infrastructure|road\b", re.I), "urban development and land use", False),
    ("agriculture", re.compile(r"\bagricultur|crop|farm|arable|cultivat\b", re.I), "agriculture and land cultivation", False),
    ("forest", re.compile(r"\bforest|tree|wood|vegetation\b", re.I), "forest cover and vegetation", False),
    ("describe", re.compile(r"\bdescribe|caption|land cover|land-cover\b", re.I), "predominant land cover and land use", False),
]
_DEFAULT_TOPIC = "predominant land cover and land use"
_DEFAULT_SAFE = False  # unrecognized questions default to skipping enrichment, not guessing


def _detect_topic(query: str) -> tuple[str, bool]:
    """Returns (search phrase, is_safe_to_enrich)."""
    for _name, pattern, phrase, safe in _TOPIC_KEYWORDS:
        if pattern.search(query):
            return phrase, safe
    return _DEFAULT_TOPIC, _DEFAULT_SAFE


def _location_phrase(metadata: dict) -> str:
    """Prefers a real place name (country/region) for search-engine
    readability — raw lat/long alone rarely returns useful geography
    results from a text search engine — but folds coordinates in too when
    available, so the query is grounded in this specific location, not
    just the country at large."""
    place = metadata.get("country") or metadata.get("region") or ""
    lat, lon = metadata.get("latitude"), metadata.get("longitude")
    if lat not in (None, "") and lon not in (None, ""):
        return f"{place} (near {lat:.2f}, {lon:.2f})".strip()
    return place


def build_search_query(metadata: dict, query: str) -> str:
    """Builds a narrow, land-cover-focused search query from the metadata's
    location and a fixed topic keyword detected in the question — never the
    raw instruction sentence. This must stay conservative: there is no LLM
    downstream filtering what a search engine returns, so a broad query
    (e.g. "Switzerland <full question text>") tends to surface generic
    country-level trivia that has no bearing on this specific patch and can
    actively mislead the model (observed: a generic "Switzerland is X%
    forest" result caused a captioning hallucination on an arable-land
    patch) — the fix is a narrower, more targeted query, not a broader one."""
    location = _location_phrase(metadata)
    topic, _safe = _detect_topic(query)
    return f"{topic} in {location}".strip() if location else topic


def enrich_query(query: str, metadata: Optional[dict]) -> str:
    """Returns the query to actually send to the fine-tuned LLM: unchanged
    if no metadata is present, or if the question is about this specific
    patch's actual visual content (land cover, captioning, etc.) rather than
    genuine regional context (climate, rainfall, terrain) that a web search
    can meaningfully speak to — see _TOPIC_KEYWORDS' `safe` flag. Otherwise
    enriched with web search context."""
    if not metadata:
        return query

    _topic, is_safe = _detect_topic(query)
    if not is_safe:
        return query

    search_query = build_search_query(metadata, query)
    search_context = tavily_search(search_query)

    if not search_context:
        # nothing found — don't inject an empty/useless context block
        return query

    return ENRICHMENT_TEMPLATE.format(
        metadata_summary=_summarize_metadata(metadata),
        search_context=search_context,
        original_query=query,
    )
