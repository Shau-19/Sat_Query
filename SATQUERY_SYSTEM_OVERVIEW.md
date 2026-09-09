# SatQuery — System Overview

A single reference tying together the four model specs (`object_detection_model_reference.md`,
`satquery_cdvqa_bitemporal.md`, `satquery_vqa_captioning.md`, `BIN_MCQ_MODEL_SPEC.md`) with what is
**actually built and running** in `backend/` and `frontend/`. Written for slide-making: each
section is self-contained and can be lifted almost directly onto a PPT slide.

---

## 1. One-line pitch

SatQuery answers natural-language questions about satellite imagery — describing a scene,
answering yes/no or multiple-choice questions, locating a region with a bounding box, and
detecting what changed between two time-separated passes of the same place — via four
purpose-built model pipelines behind one FastAPI backend and one Next.js frontend.

---

## 2. The four tasks at a glance

| Task | Endpoint | Input | Output | Answer space | Model family |
|---|---|---|---|---|---|
| **Captioning** | `POST /caption` | S1+S2 pooled features + instruction | free-text description | open vocabulary | Qwen2.5-0.5B + LoRA + VisionProjector |
| **Binary / MCQ VQA** | `POST /bin_mcq` | S1+S2 pooled features + question | one word/letter | `{yes,no,a,b,c,d}` | Qwen2.5-0.5B + LoRA + VisionProjector |
| **Region grounding (bbox)** | `POST /bbox` | S1+S2 pooled features + query | bounding box | `[x1 y1, x2 y2]` normalized | Qwen2.5-0.5B + LoRA + VisionProjector |
| **Bi-temporal change VQA** | `POST /bitemporal` | two unpooled `(2048,8,8)` feature maps + question + type | one closed-set class | 19-class CDVQA vocabulary | Siamese ResNet50 + spatial attention + per-type heads |

Three of the four tasks (captioning, bin_mcq, bbox) share **one architecture and one training
recipe** — only the prompt template, target length, and answer-parsing regex differ. Bi-temporal
is **architecturally separate**: a closed-set classifier, not a generative LLM pipeline (see §4).

---

## 3. Shared architecture — captioning / bin_mcq / bbox

**Full intended pipeline (raw imagery in):**

```
 Sentinel-1 (SAR) image ──▶ ResNet50 backbone ──▶ global-avg-pool ──▶ s1_feat (2048,)
 Sentinel-2 (optical) image ──▶ ResNet50 backbone ──▶ global-avg-pool ──▶ s2_feat (2048,)
                                                                              │
                                                                              ▼
 s1_feat ──▶ VisionProjector.s1_proj ──▶ soft token ──┐
               Linear(2048→1024)→GELU→                ├─▶ spliced into LLM
               Linear(1024→896)→LayerNorm              │  embedding sequence
 s2_feat ──▶ VisionProjector.s2_proj ──▶ soft token ──┘  at <S1>/<S2> positions
                                                                     │
                        tokenized prompt (system + <S1><S2> +       │
                        instruction/question + suffix)              ▼
                                                          Qwen2.5-0.5B-Instruct + LoRA
                                                                     │
                                                                     ▼
                                                          greedy-decoded text → task-specific parser
```

- **The pipeline starts from raw S1/S2 imagery**, run through a ResNet50 backbone and globally
  pooled to a `(2048,)` vector per sensor — this ResNet50 stage is frozen (not trained in this
  project; a standard pretrained backbone) and sits entirely upstream of the VisionProjector,
  which is the first *trained* component.
- **VisionProjector** is the only trained vision component: two independent MLP branches
  (S1, S2 do not share weights) mapping 2048→896 (Qwen's hidden size), sharing one output
  `LayerNorm`. ~4.8M params, trained from scratch.
- **LoRA adapter** on the frozen Qwen2.5-0.5B-Instruct base: `r=16, alpha=32, dropout=0.05`,
  targeting all attention + MLP projections (`q/k/v/o_proj`, `gate/up/down_proj`).
- **Token splicing**: `<S1>`/`<S2>` are added as real vocabulary tokens; their *embedding row* is
  overwritten with the projector's output right before the forward pass — the LLM has no
  architectural awareness these came from satellite data, it just sees embedding rows.
- **Greedy decoding** throughout (`do_sample=False`) for reproducibility; `no_repeat_ngram_size=4`
  to prevent sub-1B-model repetition loops on long captioning generations.
- Each task differs only in: **system prompt wording**, **max_new_tokens** (6–8 for bin_mcq, up to
  ~350 for captioning, 24 for bbox), and its **postprocess/parser** (regex extracting yes/no/letter,
  a bbox tuple, or passing caption text through unchanged).

### Per-task specifics

- **Captioning** — target caption length is bimodal (short for single-class scenes, longer for
  multi-class); reference text comes from a template-extraction + LLM-paraphrase + self-refine
  pipeline (BigEarthNet.txt), so references carry precise area figures ("~526,000 sqm"), which
  caps achievable exact-overlap scores even for a qualitatively correct caption.
- **Binary/MCQ** — one model handles both; `qtype` is passed alongside the question purely for
  **answer parsing**, it does not change the prompt or forward pass. No confidence score exists —
  generation is deterministic greedy decoding, not a softmax over answer options.
- **Bbox** — same architecture, prompt asks for `[x1 y1, x2 y2]` normalized coordinates; parsed
  with a tolerant regex (`\[?\s*([\d.]+)\s+([\d.]+)\s*,\s*([\d.]+)\s+([\d.]+)\s*\]?`). Single-box
  output only — cannot return multiple detections for one query. Because the vision input is a
  *global pooled* vector (not a spatial token grid), the model has no explicit per-pixel signal;
  localization is learned purely from text-to-coordinate correlation, so `reference`-style queries
  (free-text description, no coordinate hint) are inherently harder than `point`-style queries
  (a coordinate hint embedded in the query text).

---

## 4. Bi-temporal change detection — a separate architecture

Unlike the other three tasks, bi-temporal is **not** a generative LLM pipeline — it's a
closed-set classifier over a fixed 19-answer vocabulary, following the CDVQA baseline
(Yuan et al., arXiv:2112.06343):

**Full intended pipeline (raw imagery in):**

```
 x_t1 (before image) ──┐
                        ├─► Siamese ResNet50 (SAME shared weights, frozen — one backbone,
 x_t2 (after image)  ──┘     run twice, not two independently-trained towers)
        │
        ▼ produces UNPOOLED feature maps f1, f2 — shape (2048, 8, 8) each,
          a spatial grid, not a single pooled vector
        │
        ├──► global-avg-pool ──► p1,p2 ──► visual_proj([p1,p2,|p1-p2|]) ──► v
        │
        └──► spatial_proj(concat[f1,f2,|f1-f2|]) ──► flatten ──► attn_norm
                    │
                    ▼ question-guided softmax attention (einsum, √d-scaled)
                 attended
```

- **The pipeline starts from the two raw before/after images**, both passed through the *same*
  frozen ResNet50 backbone (true Siamese — shared weights, not two separately trained networks) to
  produce **unpooled** `(2048, 8, 8)` spatial feature maps — this is what feeds both the
  pooled-vector branch (`v`) and the spatial-attention branch (`attended`) above.

 question text ──► frozen Qwen2.5-0.5B (sentence-encoder only, no LoRA, no generation) ──► qfeat
                              │
                              ▼ text_proj(text_norm(qfeat)) ──► q

              trunk(concat[v, q, v*q, attended]) ──► h (512-dim)
                              │
                              ▼ per-question-type linear head (8 heads, masked to that
                                 type's valid answer subset via -1e4 fill elsewhere)
                              ▼
                        argmax over 19-class vocabulary
```

- **Question type is a required input** (`change_or_not`, `change_to_what`, `largest_change`,
  `smallest_change`, `change_ratio`, `change_ratio_types`, `increase_or_not`, `decrease_or_not`) —
  it routes to a dedicated linear head over a masked subset of the 19 classes, so the model can
  never predict an invalid class for that question type.
- **19-class answer vocabulary** (by frequency): `no, yes, 0%-10%, 0, NVG surface, buildings, low
  vegetation, 10%-20%, trees, 20%-30%, water, 80%-90%, 30%-40%, 90%-100%, 70%-80%, 40%-50%,
  60%-70%, 50%-60%, playgrounds`.
- **This is genuinely a hard task at published SOTA** — best baseline configurations top out
  around 68-69% overall / 58-60% average accuracy (average across the 8 question types,
  unweighted) even with a full training run; per-type difficulty ranges from ~26% (`smallest
  change`) to ~84% (`change or not`), so a single headline accuracy number hides where the model
  actually struggles.
- Qwen2.5-0.5B appears here too, but only as a **frozen one-shot question-text encoder** — never
  for generation, never LoRA-tuned. This is easy to conflate with the other three tasks' use of
  Qwen but is a fundamentally different role.

---

## 5. Backend — what's actually implemented (`backend/`)

Single FastAPI process, four engines loaded once at startup (`backend/main.py`):

```
backend/
├── main.py                      # FastAPI app: /caption /bin_mcq /bbox /bitemporal /health
├── models/
│   ├── vision_projector.py      # shared VisionProjector nn.Module
│   ├── qwen_vqa_engine.py       # shared QwenVQAEngine + TaskConfig — captioning/bin_mcq/bbox
│   ├── bitemporal_engine.py     # separate CDVQAModel + BiTemporalEngine
│   └── tasks/
│       ├── captioning.py        # per-task prompt/config
│       ├── bin_mcq.py
│       └── bbox.py              # + parse_bbox() regex
├── enrichment.py                # pre-inference query enrichment (see §6)
├── tools/tavily_search.py       # Tavily web-search client for enrichment
└── test_*.py                    # real-data test scripts (see §8)
```

- All four engines are loaded and **warmed up at server startup** — one throwaway inference per
  engine absorbs CUDA context init / cudnn autotuning (observed 30-70s cold), so every real
  request after startup sees steady-state latency (~2.4-3.5s observed) rather than a cold-start
  spike.
- Endpoints accept **precomputed feature vectors directly in the request body** (`s1_feat`/
  `s2_feat` for the three generative tasks, `t1_feat`/`t2_feat` as full `(2048,8,8)` feature maps
  for bitemporal) rather than raw images — see §7 for why.
- Routing between tasks is a plain REST dispatch (one endpoint per task) — no LLM-based router
  deciding which model handles a request; the frontend/caller picks the endpoint deterministically
  based on which task the user selected.

---

## 6. Query enrichment (pre-inference, deterministic gate)

A metadata-gated web-search enrichment stage sits in front of the fine-tuned model call:

```
metadata present for this image?
    no  → query unchanged, sent to the model as-is
    yes → build a search query (location + question topic)
          → Tavily web search (include_answer=True, synthesized answer preferred
             over raw snippets; regex-cleaned snippet as fallback only)
          → fold into a fixed template alongside the raw question
          → enriched query sent to the model instead of the raw one
```

- The gate is a **plain presence check**, not an LLM decision — same principle as the task
  routing above: deterministic where possible, LLM only where genuinely needed.
- Template (`enrichment.py`) explicitly surfaces the metadata summary, the search context, and
  the original question — all three are visible to the model, not just implicitly folded into
  search query construction.
- **Measured effect**: helps on metadata-derivable facts (correcting hallucinated
  country/season/climate in captions) but does not fix deeper visual-content errors (wrong
  land-cover class, wrong area figures) — those come from the vision pathway, which enrichment
  doesn't touch. Results are noisy run-to-run (Tavily's search/synthesis isn't deterministic), so
  treat single-row deltas as illustrative, not a stable benchmark number.

---

## 7. Known shortcuts (hackathon-prototype scope, stated honestly)

- **No live ResNet50 feature extraction.** The real pipeline for every task begins at raw
  Sentinel-1/Sentinel-2 imagery run through a frozen ResNet50 backbone (§3, §4) — the running
  server skips that stage entirely and accepts the already-computed `(2048,)` pooled vectors
  (generative tasks) or `(2048,8,8)` feature maps (bi-temporal) directly in the request body. There
  is no code path in the running server that takes a raw image and produces its own features. The
  real image-input path is written but intentionally unwired (documented as
  `NotImplementedError`/"unwired upgrade path" in the code) — a deliberate, documented cut for
  hackathon scope, not an oversight.
- **Single 4GB VRAM GPU, sequential loading.** All engines load into one process; no distributed
  serving.
- **No session/conversation memory.** Each request is fully self-contained — one query per image,
  no follow-up context carried between requests.
- **Bi-temporal `question_type` is user-selected, not inferred**, in the real product design — a
  regex-based type inference exists only inside `test_bitemporal.py` for offline evaluation
  against a dataset that lacks a `question_type` column; it is explicitly documented as
  test-only and not reused in the frontend.

---

## 8. Real-data validation performed

Every engine was tested against genuine held-out sample data (not synthetic placeholders), with
real metrics:

| Task | Test data | Metric(s) | Result |
|---|---|---|---|
| Bin/MCQ | sample dataframe | exact-match accuracy | ~65-70% (above chance) |
| Bbox | sample dataframe | mean IoU | ~0.45, 0 parse failures |
| Captioning | sample dataframe | token-F1 / ROUGE-L / BLEU-4 | below a naive constant-caption baseline on all three — genuine training-quality gap, confirmed via blind-feature and feature-swap sanity checks (model does react to different features, but converges on similar wrong answers) |
| Bi-temporal | `cdvqa_features_200_subset.pkl` (real unpooled `(2048,8,8)` feature maps) | exact-match accuracy | 20% on a 20-row sample; forward-pass verified line-for-line against the training notebook's `CDVQAModel.forward()` — the gap is isolated to the ratio-bucket heads collapsing toward low-change predictions (likely majority-class bias from training-data imbalance), not a pipeline bug |

The bi-temporal engine runs the **real spatial-attention branch** (question-guided softmax
attention over the genuine unpooled feature map), not a bypassed/zeroed approximation — this was
specifically wired in once real `(2048,8,8)` feature-map data became available, replacing an
earlier version that zeroed out that branch as a shape-compatibility bypass.

---

## 9. Frontend (`frontend/`, Next.js App Router)

Single-page app (`app/page.tsx`), cloned from `github.com/Shau-19/satquery` and adapted to match
the backend's real contract:

- **Landing page** — animated rotating-globe hero, "how it answers" flow (Ask → Locate → Read),
  a two-mode chooser (single image vs. compare two images), example readings, capability summary.
- **App shell** — mode picker → **Single image query** (caption / yes-no / MCQ / region-finding)
  or **Compare before & after** (bi-temporal, 8 question types with inline help text per type).
- **Real demo data** (`lib/demo-data.ts`) — 6 genuine patches (Lithuania, Switzerland, Ireland,
  Austria, Finland, Kosovo) each carrying its own real 2048-value S1/S2 ResNet50-pooled feature
  vector plus a reference query/answer pulled from the tested sample CSVs — not synthetic
  placeholder arrays. Answers genuinely vary by which patch is selected because the underlying
  features are genuinely different.
- **Confidence / evidence / execution-summary / downloadable-report elements** are present per
  result (`EvidencePackage` / `CompareEvidencePackage` components) — confidence is explicitly
  labeled "pending backend signal" rather than fabricated, since the current checkpoints are
  greedy-decoded (no softmax-confidence signal exists yet to surface honestly).
- **Health check** — polls `/health` on load; submissions are disabled with a visible notice if
  the backend isn't reporting all four engines loaded.
- Talks to the backend via `NEXT_PUBLIC_SATQUERY_API_URL` (defaults to `http://localhost:8000`).

---

## 10. Glossary (cross-cutting terms)

| Term | Meaning |
|---|---|
| **LoRA / PEFT** | Low-Rank Adaptation — freezes the base LLM, trains small low-rank adapter matrices instead of the full model. |
| **Vision projector / soft token** | Small MLP mapping a pooled feature vector into the LLM's embedding space as a "soft token" — carries continuous visual info in place of a normal vocabulary token. |
| **Token splicing** | Overwriting the embedding of a placeholder token (`<S1>`/`<S2>`) with a projected feature vector before the LLM's forward pass. |
| **Siamese encoder** | Two inputs (t1, t2) processed by the *same* weights — not two independently trained towers. |
| **Change Enhancing Module (CEM) / spatial attention** | Question-guided attention over the two timesteps' feature maps, used to weight *where* to look for change — the mechanism this repo's bi-temporal engine actually wires in. |
| **Closed-set classification** | Answer restricted to a fixed vocabulary (19 classes here), vs. open-vocabulary free-text generation. |
| **Greedy decoding** | Always picks the single most-likely next token — deterministic, used throughout for reproducible eval. |
| **IoU** | Intersection-over-Union — bounding-box overlap metric, 0 (no overlap) to 1 (perfect match). |
