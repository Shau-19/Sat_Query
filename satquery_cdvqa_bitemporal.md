# SatQuery-AI — Bi-Temporal Change Detection VQA (CDVQA)

Technical reference for change-detection-based visual question answering:
querying **pairs** of images from two acquisition times with natural-language
questions about what changed between them. Source: Yuan et al., "Change
Detection Meets Visual Question Answering" (arXiv:2112.06343).

Scope: bi-temporal / change VQA only — distinct from the single-patch
captioning/VQA pipeline described separately.

---

## 1. Task Definition

**Input:** two co-registered images of the same location, `x_t1` (pre-event)
and `x_t2` (post-event), plus a natural-language question about the change
between them.

**Output:** a single-token answer, drawn from a fixed 19-class answer
vocabulary (see §5). CDVQA is framed as a **classification problem**, not
open-ended generation — the model selects the highest-probability class from
a closed answer set.

**Why this is harder than single-image RSVQA:** answering requires (1)
locating *where* something changed, (2) identifying *what* land-cover class
occupies that region in each frame, and (3) in several question types,
*arithmetic/comparison* over pixel counts across the two frames. The paper's
own framing: this needs "careful observation and even calculation," unlike
single-image questions.

---

## 2. Question Taxonomy (5 types, 8 reported sub-metrics)

Generated automatically from pixel-level semantic change maps — no manual
annotation. Each question is deterministically derivable from comparing
`s_t1` and `s_t2` (per-pixel semantic labels, 0–6, at each timestep).

| Type | Example | Answer space | Derivation |
|---|---|---|---|
| **Change or not** | "Have the regions of buildings changed?" | yes / no | class `l_i` present in changed-set `L_t1` or `L_t2` → yes |
| **Change or not (single image)** | "Did the areas of trees change in the pre-event image?" | yes / no | class-specific change confined to one timestep |
| **Increase/decrease or not** | "Have the areas of water increased?" | yes / no | sign of `A_t2^i − A_t1^i` |
| **Change to what** | "What have the regions of X mainly changed to?" | land-cover class | majority label at co-located pixels in the other timestep |
| **Largest/smallest change** | "What is the smallest change?" | land-cover class | `argmax`/`argmin` over `A_t1^i + A_t2^i` across classes |
| **Change ratio (overall)** | "How much of the area has changed?" | 1-of-11 binned range | changed-pixel-count ÷ total, discretized |
| **Change ratio (per-class)** | "What is the change ratio of trees in the second image?" | 1-of-11 binned range | `A^i / total_area`, per class per timestep |

**Binning:** continuous ratios are quantized into 11 categories — `0%`,
`(0,10%]`, `(10,20%]`, … `(90,100%]` — because the baseline model treats
answer prediction as classification, and continuous regression targets
aren't directly compatible with that formulation.

**Reported metrics per type (8, used in all result tables):** `change ratio`,
`class change ratio`, `change or not`, `change to what`, `increase or not`,
`decrease or not`, `smallest change`, `largest change` — plus **Average
Accuracy** (mean across the 8 types, unweighted) and **Overall Accuracy**
(micro, weighted by sample count per type).

---

## 3. Dataset Construction

### 3.1 Source imagery — SECOND

- Bi-temporal high-resolution **optical RGB** aerial images, 0.5–3 m
  resolution, multiple sensors/platforms.
- Geography: several Chinese cities (Shanghai, Hangzhou, Chengdu, etc.).
- 4,662 pairs total; **2,968 publicly released**, 512×512 px each.
- Each pair ships with **pixel-level semantic change maps** for both
  timesteps, 7 classes: non-change, non-vegetated ground (NVG) surface,
  buildings, playgrounds, water, low vegetation, trees. Labeled by domain
  experts (per SECOND's own claims).

### 3.2 Automatic QA generation

No manual question-writing: questions and answers are template-generated
directly from the semantic change maps (>1 synonymous template per question
type, randomly sampled per instance for lexical variety). Sampling
probabilities are **weighted away from yes/no types** to counter their
natural over-representation, since binary change-or-not/increase-or-not
otherwise dominates.

**Yield:** ~16 QA pairs per image pair on average → **122,000+ total QA
pairs** from 2,968 image pairs.

### 3.3 Splits

| Split | Image pairs | QA pairs | Notes |
|---|---|---|---|
| Train | 1,600 (53.9%) | 65,967 | |
| Validation | 400 (13.5%) | 16,441 | |
| **Test set 1** | 968 (32.6%, shared pool) | 39,686 | same answer/question distribution as train |
| **Test set 2** | *(same 968 pairs)* | 31,036 | **different** distribution — harder, more "change to what" / ratio-type questions |

Split is by **geographic image pair**, not by QA pair — prevents the same
underlying scene leaking across train/test via different questions.

Two test sets exist specifically to probe **distribution-shift robustness**:
test set 1 mirrors training distribution; test set 2 deliberately shifts
toward harder question types to stress generalization.

### 3.4 Class imbalance

Answer distribution is long-tailed: `no` alone is ~31% of all answers in
both train and test-1 (dominant because `change or not` / `increase or not`
are the most frequent question types and skew heavily negative). Rarest bins
(e.g. `50%-60%` change ratio) are <0.25% of samples. **This imbalance is
inherent to the task and must inform loss weighting / evaluation choices**
— raw overall accuracy is inflated by the `yes`/`no` majority classes.

---

## 4. Baseline Architecture

Four-stage pipeline (see paper Fig. 2), plus one auxiliary module:

```
 x_t1 ──► [Siamese Encoder f1] ──► F1 ┐
                                       ├─► Change Enhancing Module ─► Fc1, Fc2
 x_t2 ──► [Siamese Encoder f2] ──► F2 ┘         (shared weights f1≡f2)
                                                        │
                                                        ▼
                                          Multi-temporal Fusion ──► Fv
                                                        │
              Question ──► [RNN: skip-thoughts encoder] ──► Vq
                                                        │
                                                        ▼
                                     Multi-modal Fusion (concat) ──► Fm
                                                        │
                                                        ▼
                                    Answer Prediction (2× FC, 19-way softmax)
```

### 4.1 Multi-temporal (Siamese) Encoder

- Both timesteps pass through **identical architecture + shared weights**
  (`f1 ≡ f2`, true Siamese — not two independently-trained towers).
- Backbones benchmarked: ResNet-18, ResNet-101, ResNet-152, ViT-B/16.
- **Finding:** backbone depth barely matters (ResNet-18 ≈ ResNet-152 on
  accuracy). Swapping the *architecture family* to a Transformer (ViT) gives
  a small but consistent gain, attributed to self-attention producing more
  representative features — not to parameter count. **Backbone capacity is
  not the bottleneck for this task.**

### 4.2 Change Enhancing Module (CEM)

Standard self-attention needs one input; CDVQA has two. CEM adapts the
Q/K/V pattern to a **cross-image similarity** instead:

```
Fs  = |f_q(F1) − f_k(F2)|                    # 1×1 conv "query"/"key" transforms
Mce = σ(f_c(Fs))                             # 1×1 conv → change-enhancing map, σ = ReLU
Fc1 = (I + θ·Mce) ⊙ F1                        # θ: learnable scalar, init 0
Fc2 = (I + θ·Mce) ⊙ F2
```

`θ` starts at exactly 0 (module is a no-op at init, so training can't be
destabilized early) and is learned end-to-end. `Mce` upweights spatial
locations where `F1`/`F2` disagree — the model's only mechanism for learning
*where* to look, since no pixel-level change ground truth is given to the
VQA model itself (only to the upstream QA-generation process).

**Ablation result:** CEM is a net positive on most sub-metrics (e.g.
`increase or not`: 0.6902 → 0.7443 on test-1 with ResNet-101), but is **not
uniformly positive** — `class change ratio` and `smallest/largest change`
sometimes regress slightly on test set 2. Net effect: Average Accuracy
+0.024, Overall Accuracy +0.014 on test-1; larger gains on test-2.

### 4.3 Multi-temporal Fusion

Combines `Fc1`/`Fc2` into one visual feature `Fv`. Five candidates
benchmarked: concatenation, element-wise sum, subtraction, L2-normalized
subtraction, elementwise multiplication.

**Finding — counterintuitive:** subtraction (the "obvious" choice for change
detection, since it directly highlights differences) **underperforms**
concatenation and summation. Normalizing before subtracting doesn't fix it.
**Concatenation is consistently best** across both test sets and all
backbones — attributed to its extra learnable parameters (the following FC
layers) giving the fusion more flexibility than a fixed arithmetic op.

### 4.4 Language Encoding

- **Pretrained skip-thoughts** encoder-decoder RNN (Kiros et al.) — chosen
  for consistency with prior RS-VQA work (RSVQA), not benchmarked against
  alternatives in this paper.
- Only the encoder half is used to produce the question embedding `Vq`.

### 4.5 Multi-modal Fusion + Answer Prediction

- Visual feature `Fv` is flattened to a vector, concatenated with `Vq`
  (fusion strategy not ablated — deliberately kept simple per the paper).
- Classifier: 2 fully-connected layers (hidden dim 256 → 19-way softmax).
- **19-class closed answer vocabulary** (by frequency): `no, yes, 0%-10%, 0,
  NVG surface, buildings, low vegetation, 10%-20%, trees, 20%-30%, water,
  80%-90%, 30%-40%, 90%-100%, 70%-80%, 40%-50%, 60%-70%, 50%-60%,
  playgrounds`.

---

## 5. Training Configuration

| | |
|---|---|
| Optimizer | Adam, lr = 1e-4 |
| Batch size | 70 (ResNet backbones); 32 (ViT-B/16, 384×384 input, GPU-memory constrained) |
| Input resolution | 256×256 (ResNet); 384×384 (ViT, architecturally required) |
| Epochs | 50 |
| Backbone weights | **frozen** during training — only fusion/CEM/language/classifier heads receive gradient |

---

## 6. Benchmark Results (reference points)

### 6.1 Best baseline configuration (ResNet-152 or ViT-B/16, w/ CEM, concat fusion)

| Metric | Test set 1 | Test set 2 |
|---|---|---|
| Overall Accuracy | ~0.68–0.69 | ~0.63–0.65 |
| Average Accuracy | ~0.58–0.60 | ~0.55–0.58 |

The gap between overall and average accuracy is diagnostic of class
imbalance — overall accuracy is pulled up by the dominant `yes`/`no` classes.

### 6.2 Per-question-type difficulty ranking (hardest → easiest, test set 1)

| Rank | Type | Accuracy | Note |
|---|---|---|---|
| Hardest | `smallest change` | ~0.26–0.31 | requires exact min over 6 classes' pixel counts |
| | `change ratio` (overall) | ~0.34–0.39 | 11-way fine-grained bin, easy to be off by one bin |
| | `largest change` | ~0.46–0.48 | argmax over 6 classes |
| | `change to what` | ~0.57–0.65 | requires co-located pixel majority-vote |
| | `increase or not` | ~0.69–0.75 | binary, but needs area comparison |
| | `class change ratio` | ~0.71–0.77 | binned, but per-class (more training signal) |
| | `decrease or not` | ~0.72–0.79 | binary + area comparison |
| Easiest | `change or not` | ~0.82–0.84 | pure presence check, dominant answer class |

**Implication for this app's UX/eval:** don't report a single "accuracy"
number to end users — the spread across question types is enormous (0.26 to
0.84), so a headline metric hides which question categories the model
actually struggles with.

### 6.3 Ablations worth surfacing in-product

- **CEM ablation (ResNet-101):** consistently helps `increase/decrease or
  not` (+5–8 pts) and `change ratio` (+4–5 pts); roughly neutral-to-mixed on
  `change or not` and `smallest/largest change`.
- **Fusion strategy (ResNet-101):** concat > sum > NSub ≈ Mul > Sub across
  every single sub-metric on both test sets — this is the most consistent
  finding in the paper.
- **Backbone family:** ResNet-18 ≈ ResNet-101 ≈ ResNet-152; ViT-B/16 gives
  the largest single jump (+0.3–1 pt overall) — architecture family matters
  more than depth within a family.
- **Cross-dataset generalization (HTCD, 138 pairs, 3,303 QA, out-of-domain):**
  a CDVQA-trained model beats random-init by a wide margin (Overall Accuracy
  0.156 vs. 0.056) but is **far below in-domain performance** (0.68) —
  substantial domain gap between training and deployment scenes. **Any
  production deployment on imagery unlike SECOND's source cities should
  expect a similar performance cliff.**

---

## 7. Known Limitations (surfaced by the paper's own discussion)

- **No pixel-level change supervision reaches the VQA model itself** — CEM
  learns "where changed" implicitly from QA labels only, which caps how
  precise its localization can get. The paper explicitly flags this as the
  reason land-cover-class-dependent questions underperform.
- **Baseline treats answer prediction as fixed-vocabulary classification**,
  not generation — this pipeline **cannot answer novel question phrasings
  or produce free-text answers**; it only scores a closed 19-way softmax.
  Any product surfacing "ask anything" framing over this architecture is
  overselling it — the answer space is fixed at train time.
- **Long-tail answer imbalance is unaddressed** in the baseline (no
  class-weighted loss reported) — expect the model to default toward
  majority classes (`no`, `yes`, `0%-10%`) under any distribution shift.
- Overall/average accuracy never exceeds ~0.60/~0.70 respectively across
  every configuration tested — **this is a genuinely hard task at current
  SOTA (as of the paper), not a solved one.**

---

## 8. Relationship to This Project's Other Pipeline

This CDVQA architecture is **single-frame-pair-in, closed-vocabulary-class-
out** — a fundamentally different design from the projector+LoRA captioning
pipeline (single image, open-vocabulary generation via an LLM) documented
separately for this project. If a bi-temporal feature is added to the
product, expect:

- A **separate encoder path** (Siamese, shared weights across the two
  timesteps) rather than the single-image feature extraction used elsewhere.
- **Classification, not generation**, unless the closed-vocabulary baseline
  is replaced with a generative multi-temporal VLM (not covered by this
  paper) — the UX implication is answers come from a fixed list, not free
  text, unless this is deliberately changed.
- A **change-highlighting visualization** (§4.2's `Mce` map) is a natural
  frontend affordance — the paper visualizes this as an attention-map
  overlay (Fig. 10) showing which regions the model weighted for its answer,
  which is directly reusable as an explainability feature.
