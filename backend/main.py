"""SatQuery backend — VQA prototype server (captioning + bin_mcq + bbox + bitemporal).

Single FastAPI process. Four engines loaded once at startup:
  - captioning / bin_mcq / bbox: share the Qwen2.5-0.5B + LoRA + VisionProjector
    generative pipeline (see README's local-inference-constraint note — a 0.5B
    base model + small LoRA adapter + small projector is light enough to keep
    several copies resident on a 4GB GPU for this prototype; see the
    adapter-switching discussion for the more VRAM-efficient shared-base-model
    design to move to before adding more tasks).
  - bitemporal: architecturally separate (Siamese ResNet50 + per-type
    classification heads over a 19-class answer vocabulary, not generative —
    see BITEMPORAL_V4_AUDIT.md). Qwen2.5-0.5B is used here only as a frozen
    question-text encoder, not a generator.

Feature maps (s1_feat/s2_feat/t1_feat/t2_feat) are accepted directly in
request bodies for now, since precomputed .npy patch_id lookup files are not
present in this project folder yet — see README's precomputed-features /
Deprecated section. This mirrors the same hackathon-prototype shortcut
`bitemporal_engine.py` documents for itself: real image input is the target,
precomputed features are the bypass.
"""

import logging
import os
import time
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .enrichment import enrich_query
from .models import bitemporal_engine
from .models.tasks import bbox, bin_mcq, captioning
from .patch_lookup import PatchLookup, PatchNotRecognized

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
FEAT_DIM = 2048  # ResNet50 pooled-feature dim — see models/vision_projector.py

logger = logging.getLogger("satquery")
app = FastAPI(title="SatQuery VQA Backend (prototype)")

# The Next.js frontend runs on a different origin (localhost:3000) than this
# API (localhost:8000) — without CORS enabled, the browser silently blocks
# every response (fetch fails, /health reads as unreachable) even though the
# server itself is up and curl/direct requests succeed fine.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engines = {}
_patch_lookup: Optional[PatchLookup] = None


@app.on_event("startup")
def load_engines():
    global _patch_lookup
    _patch_lookup = PatchLookup()
    _engines["captioning"] = captioning.build_engine(PROJECT_ROOT)
    _engines["bin_mcq"] = bin_mcq.build_engine(PROJECT_ROOT)
    _engines["bbox"] = bbox.build_engine(PROJECT_ROOT)

    # Warmup: the first CUDA call in a fresh process pays context init +
    # cudnn autotuning + kernel compilation (observed 30-70s in testing).
    # Running one throwaway inference per engine here, at startup, absorbs
    # that cost before any real request arrives — every request after
    # startup then sees the ~2.4s steady-state latency, not the cold-start
    # spike.
    zeros = [0.0] * FEAT_DIM
    for name in ("captioning", "bin_mcq", "bbox"):
        engine = _engines[name]
        t0 = time.perf_counter()
        engine.run(zeros, zeros, "warmup", max_new_tokens=4)
        logger.info(f"[warmup] {name} ready in {(time.perf_counter() - t0) * 1000:.0f} ms")

    # bitemporal loads separately — different input shape (feature MAPS,
    # not flat vectors — see bitemporal_engine.py) and warmup call shape
    # (question_type is required, no max_new_tokens); its own frozen
    # Qwen2.5-0.5B question-encoder lazily loads on first .run() call, so
    # this warmup also absorbs that encoder's cold-start cost.
    _engines["bitemporal"] = bitemporal_engine.build_engine(PROJECT_ROOT)
    zero_map = [[[0.0] * 8] * 8] * FEAT_DIM  # (2048, 8, 8), matches the real feature-map shape
    t0 = time.perf_counter()
    _engines["bitemporal"].run(zero_map, zero_map, "has anything changed?", "change_or_not")
    logger.info(f"[warmup] bitemporal ready in {(time.perf_counter() - t0) * 1000:.0f} ms")


class VQARequest(BaseModel):
    # S1 = Sentinel-1 (SAR) ResNet50-pooled feature vector, shape (2048,).
    # No precomputed .npy feature files available locally yet — omit to test
    # with a zero vector ("blind" input, same as the notebooks' own sanity
    # check comparing real vs. zero vs. swapped features).
    s1_feat: Optional[List[float]] = Field(
        None, description="Precomputed S1 (SAR) feature vector, 2048-dim. Omit -> zeros."
    )
    # S2 = Sentinel-2 (optical/multispectral) ResNet50-pooled feature vector, shape (2048,).
    # Same "omit -> zeros" behavior as s1_feat, for the same reason.
    s2_feat: Optional[List[float]] = Field(
        None, description="Precomputed S2 (optical) feature vector, 2048-dim. Omit -> zeros."
    )
    query: str = Field(..., description="Instruction (captioning), question (bin_mcq), or detection query (bbox)")

    def resolved_feats(self):
        zeros = [0.0] * FEAT_DIM
        return (self.s1_feat or zeros), (self.s2_feat or zeros)


class VQAResponse(BaseModel):
    task: str
    answer: str
    # Real RGB composite of the matched patch, returned only for /*/upload
    # requests once a real match is found — a data: URI, ready to drop
    # straight into an <img src>. Never carries the patch identifier itself.
    rgb_image: Optional[str] = None


class BBoxResponse(BaseModel):
    task: str
    answer: str                                  # raw model text, e.g. "[0.12 0.34, 0.56 0.78]"
    bbox: Optional[List[float]] = None            # parsed [x1, y1, x2, y2], normalized 0-1; None if unparseable
    rgb_image: Optional[str] = None


class BiTemporalRequest(BaseModel):
    # t1 = "before" image, t2 = "after" image — precomputed, UNPOOLED
    # ResNet50 feature maps, shape (2048, H, W) each (e.g. (2048, 8, 8) for
    # 256x256 input) — NOT flat 2048-dim vectors like s1_feat/s2_feat on the
    # other three endpoints. This engine runs the real spatial-attention
    # branch, which needs the full spatial map, not a pooled vector. Real
    # image input is bitemporal_engine.py's documented (unwired) upgrade path.
    t1_feat: Optional[List[List[List[float]]]] = Field(
        None, description="Precomputed 'before' feature map, shape (2048, H, W). Omit -> zeros."
    )
    t2_feat: Optional[List[List[List[float]]]] = Field(
        None, description="Precomputed 'after' feature map, shape (2048, H, W). Omit -> zeros."
    )
    query: str = Field(..., description="Change-detection question, e.g. 'Has the built-up area increased?'")
    question_type: str = Field(
        ..., description=f"One of: {', '.join(bitemporal_engine.TYPES)}"
    )
    feature_map_size: int = Field(
        8, description="Spatial side length H=W of the feature map when t1_feat/t2_feat are omitted."
    )

    def resolved_feats(self):
        zeros = [[[0.0] * self.feature_map_size] * self.feature_map_size] * FEAT_DIM
        return (self.t1_feat or zeros), (self.t2_feat or zeros)


class BiTemporalResponse(BaseModel):
    task: str
    answer: str  # one of the 19 fixed CDVQA answer classes, e.g. "yes", "buildings", "20-to-30"


# ---------------------------------------------------------------------------
# /caption — free-text image captioning.
# Describes land cover / visible features in a satellite patch. Input is the
# fused S1(SAR)+S2(optical) feature pair plus a free-text instruction (e.g.
# "Describe this image."); output is a single-line generated caption.
# ---------------------------------------------------------------------------
@app.post("/caption", response_model=VQAResponse)
def caption(req: VQARequest):
    logger.info(f"[captioning] request: instruction={req.query!r}")
    engine = _engines["captioning"]
    s1_feat, s2_feat = req.resolved_feats()
    t0 = time.perf_counter()
    answer = engine.run(s1_feat, s2_feat, req.query)
    logger.info(f"[captioning] done in {(time.perf_counter() - t0) * 1000:.0f} ms — "
                f"caption={answer[:120]!r}{'...' if len(answer) > 120 else ''}")
    return VQAResponse(task="captioning", answer=answer)


# ---------------------------------------------------------------------------
# /bin_mcq — binary (yes/no) or multiple-choice (a/b/c/d) question answering.
# Input is the fused S1+S2 feature pair plus a yes/no question or an MCQ
# question with inline options (e.g. "...? a) ... b) ... c) ... d) ...");
# output is the extracted single-word/single-letter answer (regex-normalized
# from the model's raw generation — see models/tasks/bin_mcq.py).
# ---------------------------------------------------------------------------
@app.post("/bin_mcq", response_model=VQAResponse)
def bin_mcq_endpoint(req: VQARequest):
    logger.info(f"[bin_mcq] request: question={req.query!r}")
    engine = _engines["bin_mcq"]
    s1_feat, s2_feat = req.resolved_feats()
    t0 = time.perf_counter()
    answer = engine.run(s1_feat, s2_feat, req.query)
    logger.info(f"[bin_mcq] done in {(time.perf_counter() - t0) * 1000:.0f} ms — answer={answer!r}")
    return VQAResponse(task="bin_mcq", answer=answer)


# ---------------------------------------------------------------------------
# /bbox — text-guided region grounding (bounding box detection).
# Input is the fused S1+S2 feature pair plus a natural-language detection
# query (e.g. "Locate the water body."); output is a normalized [0,1]
# bounding box in [x1, y1, x2, y2] corner format (top-left/bottom-right),
# same as the training notebook's own coordinate convention. This is the
# same underlying LLM emitting a coordinate string as text — not a separate
# detector model (no YOLO/DETR) — so `bbox` may be null if the model's raw
# output doesn't match the expected format; callers should treat that as a
# parse failure, not "no object found".
# ---------------------------------------------------------------------------
@app.post("/bbox", response_model=BBoxResponse)
def bbox_endpoint(req: VQARequest):
    logger.info(f"[bbox] request: detection query={req.query!r}")
    engine = _engines["bbox"]
    s1_feat, s2_feat = req.resolved_feats()
    t0 = time.perf_counter()
    raw_answer = engine.run(s1_feat, s2_feat, req.query)
    parsed = bbox.parse_bbox(raw_answer)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    if parsed is None:
        logger.warning(f"[bbox] done in {elapsed_ms:.0f} ms — PARSE FAILURE, raw={raw_answer!r}")
    else:
        logger.info(f"[bbox] done in {elapsed_ms:.0f} ms — box={parsed}")
    return BBoxResponse(
        task="bbox",
        answer=raw_answer,
        bbox=list(parsed) if parsed is not None else None,
    )


# ---------------------------------------------------------------------------
# /bitemporal — change-detection VQA over a before/after satellite image pair.
# Input is precomputed t1 (before) + t2 (after) feature vectors plus a
# change-detection question and its question_type (one of 8 fixed CDVQA
# types — the model routes to a different classification head per type).
# Output is one of 19 fixed answer classes (yes/no, land-cover names, or a
# percentage-change bucket like "20-to-30"), NOT free text — this is a
# closed-set classifier, architecturally unrelated to the other three
# endpoints' generative LLM (see BITEMPORAL_V4_AUDIT.md). Spatial attention
# is disabled in this bypass build (see bitemporal_engine.py) since it
# needs real ResNet feature maps this prototype doesn't compute.
# ---------------------------------------------------------------------------
@app.post("/bitemporal", response_model=BiTemporalResponse)
def bitemporal_endpoint(req: BiTemporalRequest):
    logger.info(f"[bitemporal] request: question={req.query!r} type={req.question_type!r}")
    engine = _engines["bitemporal"]
    t1_feat, t2_feat = req.resolved_feats()
    t0 = time.perf_counter()
    answer = engine.run(t1_feat, t2_feat, req.query, req.question_type)
    logger.info(f"[bitemporal] done in {(time.perf_counter() - t0) * 1000:.0f} ms — answer={answer!r}")
    return BiTemporalResponse(task="bitemporal", answer=answer)


# ---------------------------------------------------------------------------
# Upload endpoints — accept real image files instead of raw feature
# vectors/maps. This is the same real pipeline (image -> ResNet50 -> feature
# -> rest of the model) with the ResNet50 stage bypassed: PatchLookup
# resolves the uploaded file(s) to a precomputed feature, which then feeds
# the SAME engine.run() call the raw-vector endpoints above use — nothing
# downstream of feature extraction differs between the two paths.
#
# The client-facing contract intentionally reveals none of this: a caller
# just posts image file(s) and gets back an answer or a plain "couldn't
# process this image" error. No patch identifiers, aliases, or "matched
# against known imagery" details are ever returned — those are internal-only
# (see patch_lookup.py's module docstring).
# ---------------------------------------------------------------------------
def _unrecognized_image_error() -> HTTPException:
    return HTTPException(status_code=422, detail="Could not process this image. Please try a different one.")


@app.post("/caption/upload", response_model=VQAResponse)
def caption_upload(query: str, images: List[UploadFile] = File(...)):
    filenames = [f.filename for f in images]
    logger.info(f"[captioning/upload] {len(filenames)} file(s), instruction={query!r}")
    try:
        resolved = _patch_lookup.resolve_vqa_upload(filenames)
    except PatchNotRecognized as e:
        logger.warning(f"[captioning/upload] unrecognized: {e}")
        raise _unrecognized_image_error()
    engine = _engines["captioning"]
    enriched_query = enrich_query(query, resolved.metadata)
    answer = engine.run(resolved.s1_feat, resolved.s2_feat, enriched_query)
    return VQAResponse(task="captioning", answer=answer, rgb_image=resolved.rgb_data_uri)


@app.post("/bin_mcq/upload", response_model=VQAResponse)
def bin_mcq_upload(query: str, images: List[UploadFile] = File(...)):
    filenames = [f.filename for f in images]
    logger.info(f"[bin_mcq/upload] {len(filenames)} file(s), question={query!r}")
    try:
        resolved = _patch_lookup.resolve_vqa_upload(filenames)
    except PatchNotRecognized as e:
        logger.warning(f"[bin_mcq/upload] unrecognized: {e}")
        raise _unrecognized_image_error()
    engine = _engines["bin_mcq"]
    enriched_query = enrich_query(query, resolved.metadata)
    answer = engine.run(resolved.s1_feat, resolved.s2_feat, enriched_query)
    return VQAResponse(task="bin_mcq", answer=answer, rgb_image=resolved.rgb_data_uri)


@app.post("/bbox/upload", response_model=BBoxResponse)
def bbox_upload(query: str, images: List[UploadFile] = File(...)):
    filenames = [f.filename for f in images]
    logger.info(f"[bbox/upload] {len(filenames)} file(s), query={query!r}")
    try:
        resolved = _patch_lookup.resolve_vqa_upload(filenames)
    except PatchNotRecognized as e:
        logger.warning(f"[bbox/upload] unrecognized: {e}")
        raise _unrecognized_image_error()
    engine = _engines["bbox"]
    enriched_query = enrich_query(query, resolved.metadata)
    raw_answer = engine.run(resolved.s1_feat, resolved.s2_feat, enriched_query)
    parsed = bbox.parse_bbox(raw_answer)
    return BBoxResponse(task="bbox", answer=raw_answer, bbox=list(parsed) if parsed is not None else None, rgb_image=resolved.rgb_data_uri)


@app.post("/bitemporal/upload", response_model=BiTemporalResponse)
def bitemporal_upload(
    query: str,
    question_type: str,
    before_images: List[UploadFile] = File(...),
    after_images: List[UploadFile] = File(...),
):
    before_names = [f.filename for f in before_images]
    after_names = [f.filename for f in after_images]
    logger.info(f"[bitemporal/upload] before={len(before_names)} after={len(after_names)} question={query!r}")
    try:
        resolved = _patch_lookup.resolve_bitemporal_upload(before_names, after_names)
    except PatchNotRecognized as e:
        logger.warning(f"[bitemporal/upload] unrecognized: {e}")
        raise _unrecognized_image_error()
    engine = _engines["bitemporal"]
    answer = engine.run(resolved.t1_feat, resolved.t2_feat, query, question_type)
    return BiTemporalResponse(task="bitemporal", answer=answer)


# ---------------------------------------------------------------------------
# /health — readiness check. Returns which engines finished loading (and
# warming up) at startup; use this to confirm the server is actually ready
# to serve before sending real requests, not just that the process is up.
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "engines_loaded": list(_engines.keys())}
