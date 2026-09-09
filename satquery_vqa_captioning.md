# SatQuery-AI — VQA / Captioning Architecture

Technical reference for the visual-question-answering and captioning pipeline.
Scope: **VQA + captioning only**. Scene classification benchmarks are out of
scope for this document.

---

## 1. Task Definition

Given the fused Sentinel-1 (SAR) and Sentinel-2 (optical) representation of a
satellite image patch, the model performs one of:

| Task | Input | Target | Answer space |
|---|---|---|---|
| **Captioning** | patch + instruction | free-form description | open vocabulary, ~170 tokens median |
| **Binary VQA** | patch + yes/no question | single word | `{yes, no}` |
| **MCQ VQA** | patch + 4-way question | single letter | `{a, b, c, d}` |

All three share one architecture and one training loop; only the prompt
template, target length, and decoding constraints differ per task.

---

## 2. Dataset

### 2.1 Provenance — reBEN (refined BigEarthNet)

Source imagery and labels derive from **reBEN**, Clasen et al. 2024
(arXiv:2407.03653), a refinement of the original BigEarthNet-MM benchmark:

- **549,488** aligned Sentinel-1 / Sentinel-2 patch pairs, each covering
  **1200 m × 1200 m**, drawn from 125 Sentinel-2 tiles over 10 European
  countries, <1% cloud cover.
- Sentinel-2 reprocessed with **sen2cor v2.11** (vs. v2.5.5 in the original
  BigEarthNet), yielding corrected bottom-of-atmosphere reflectance.
- Labels re-derived from **CLC2018 (V2020_20u1)**, the current CORINE Land
  Cover map, using the same **19-class LULC nomenclature** as BigEarthNet —
  corrects the label noise present in the original release.
- Each patch carries both a **pixel-level reference map** and **scene-level
  multi-labels**; patches with <75% pixel annotation coverage are excluded.
- **Geographical split algorithm**: each tile is partitioned into an outer
  frame (→ train), an inner frame (→ val), and an inner square (→ test), with
  `p = q = 0.25` sized to reproduce BigEarthNet's ~2:1:1 split ratio while
  reducing train/test spatial correlation — the original BigEarthNet's
  grid-based split is known to leak spatially adjacent patches across splits.
- 60 m Sentinel-2 bands (B1, B9) excluded — cloud-screening bands with no
  scene-content signal; 20 m bands upsampled to 10 m via nearest-neighbour.

This project's VQA/captioning layer is built on top of pre-extracted feature
vectors from this corpus, not raw GeoTIFFs — see §3.

### 2.2 QA / caption annotation layer — BigEarthNet.txt

The natural-language layer (`BigEarthNet.txt.parquet` / `BigEarth_BIN_MCQ.parquet`)
is drawn from **BigEarthNet.txt** (Herzog et al., arXiv:2603.29630), a
text-annotation layer built directly on top of reBEN/BigEarthNet v2.0 patches:

| | |
|---|---|
| Co-registered S1/S2 image pairs | 464,044 (reBEN filtered to remove unclassified pixels) |
| Total text annotations | ~9.6M |
| Task categories | captioning, binary VQA, MCQ VQA, referring expression detection *(this pipeline: captioning + binary + MCQ only)* |
| Vocabulary | 12,394 unique terms |
| Caption stats | mean 107 words / 4.5 sentences per caption |

```
columns: patch_id, input, output, type, category, [split]
type ∈ {"captioning", "binary", "mcq"}   # ref. exp. detection out of scope here
```

- **`patch_id`** joins 1:1 against the feature-array patch-ID index (§3).
- **`input`** — the instruction/question text.
- **`output`** — the reference caption / yes-no / letter answer.
- Rows are filtered by `type` per training run; `captioning` and QA types are
  **disjoint** — one run trains on one task family at a time.

**Caption length is bimodal** — single-class scenes produce short captions
(no adjacency clauses to add), multi-class scenes vary with scene complexity.
This matches the on-corpus measurement used to size `max_target_len` in this
pipeline (p50≈171, p95≈278, max≈343 tokens) — consistent with the paper's
reported ~107-word / bimodal-length distribution once re-tokenized.

#### Annotation generation pipeline (source of the `output` text)

Three stages, relevant background for interpreting what the model is asked
to reproduce:

1. **Template-based extraction.** LULC attributes pulled directly from each
   patch's pixel-level CLC2018 reference map: class *presence*, instance
   *count*, *size* per instance (rounded to the nearest 1000 m²), and pairwise
   *adjacency*. Classes are tiered by coverage — primary (>25%), secondary
   (5–25%), marginal (<5%) — and slotted into fixed templates, then appended
   with season / country / Köppen-Geiger climate zone.
2. **LLM-based linguistic augmentation.** A quantized Llama-4-Scout-17B
   paraphrases the template output (prohibited from adding unsupported
   content), then a self-refinement pass checks the paraphrase against the
   original template to strip hallucinations and restore anything dropped.
   Manually verified on 3,209 sampled captions: 93.76% average correctness
   across 4 criteria (linguistic correctness, factual accuracy, completeness,
   no generation artifacts); 77.50% pass all four simultaneously.
3. **VQA generation.** Binary questions target the same four spatial
   categories (presence/count/size/adjacency); "no" answers are deliberately
   constructed so the queried class *is present* but the stated quantity is
   wrong (prevents models from solving "no" via class-absence alone). MCQs
   extend this to relative position, country, season, and climate zone, with
   1 correct + 3 distractor options per question.

Practical implication: reference captions carry near-exact spatial
measurements ("~526,000 sqm") and can include hallucination residue that
survived refinement — token-overlap metrics will never reach 1.0 even for a
"correct" prediction that paraphrases rather than reproduces exact numbers.

### 2.3 Split construction (this pipeline)

Independent of reBEN's own split, this pipeline can build a custom split at
run time:

```
test  = min(test_val_frac × N, max_split_samples)
val   = min(test_val_frac × remaining, max_split_samples)
train = remaining
```

seeded and shuffled per-run (`seed=42`), with an optional `data_fraction` to
subsample the whole corpus before splitting — used for fast iteration cycles.

---

## 3. Visual Features

The model does **not** consume raw imagery. It consumes pre-extracted,
globally-pooled feature vectors.

| Property | Value |
|---|---|
| Feature dim | **2048** (per sensor) |
| Total patches | **480,038** |
| Storage | `float32`, flat binary, memory-mapped (`np.memmap`) |
| Files | `s1_features.npy` / `s1_patch_ids.npy`, `s2_features.npy` / `s2_patch_ids.npy` |
| Alignment | S1/S2 arrays are row-aligned — `s1_ids[i] == s2_ids[i]` for all `i` |

`np.memmap` has no header; shape is externally supplied and must match the
true file layout exactly, or every row silently reads back misaligned bytes.

The upstream CNN encoder that produced these 2048-d vectors from raw
Sentinel-1/2 imagery sits **outside** this repo's VQA pipeline — this layer
starts from the feature arrays.

---

## 4. Model Architecture

**Class: shallow multimodal projection into a frozen-base causal LM (LLaVA-style, feature-level).**

```
 Sentinel-1 feat (2048,) ─┐
                          ├─► VisionProjector ─► 2 soft tokens ─┐
 Sentinel-2 feat (2048,) ─┘        (per sensor)                 │
                                                                  ▼
        tokenized prompt  ──────────────────────────►  embedding lookup
                                                                  │
                  <S1> position, <S2> position  ◄── overwritten with
                                                     projected vectors
                                                                  │
                                                                  ▼
                                             Qwen2.5-0.5B-Instruct + LoRA
                                                                  │
                                                                  ▼
                                                        generated tokens
```

### 4.1 Vision Projector

Two independent MLP branches (S1, S2 do **not** share weights) plus a shared
output normalization:

```python
s1_proj: Linear(2048 → 1024) → GELU → Linear(1024 → 896)
s2_proj: Linear(2048 → 1024) → GELU → Linear(1024 → 896)
ln:      LayerNorm(896)                      # shared, applied to both branches
```

- `896` = target LLM hidden size (Qwen2.5-0.5B).
- ~4.8M trainable parameters, trained **from scratch** (no pretrained init).
- Output: two vectors per example, functioning as two "soft tokens."

### 4.2 Base LLM

| | |
|---|---|
| Model | **Qwen/Qwen2.5-0.5B-Instruct** |
| Hidden size | 896 |
| Precision | bfloat16 (fp32 fallback on CPU) |
| Quantization | **none** — full bf16 weights, no 4-bit/8-bit |
| Adaptation | **LoRA**, r=16, α=32, dropout=0.05 |
| LoRA targets | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| Trainable params | 8.8M LoRA + 4.8M projector ≈ **1.75%** of 503M total |

Base weights are frozen; only LoRA adapters + projector receive gradients.

### 4.3 Vocabulary extension

Two special tokens are added post-load:

```
<S1>, <S2>  →  new token IDs, embedding matrix resized to fit
```

These tokens are placeholders only — their learned embedding rows are never
read at inference; the embedding at their sequence position is **overwritten**
by the projector output before the forward pass. `resize_token_embeddings`
must run before any LoRA/adapter attachment, or the shapes desync.

### 4.4 The multimodal splice (core mechanism)

```python
inputs_embeds = embed_layer(input_ids).clone()
s1_tok, s2_tok = projector(s1_feat, s2_feat)
inputs_embeds[batch, s1_pos] = s1_tok      # overwrite <S1> row
inputs_embeds[batch, s2_pos] = s2_tok      # overwrite <S2> row
model(inputs_embeds=inputs_embeds, ...)    # NOT input_ids
```

The LLM has no architectural awareness that two "tokens" originated from
satellite features — they are indistinguishable from any other embedding row
by the time they reach the transformer stack. Generation from `inputs_embeds`
returns **only newly generated tokens** — no prompt echo, no slicing needed.

---

## 5. Prompt Format

```
{SYSTEM_PROMPT}
<S1><S2>
Instruction: {input}
Caption:
```

**System prompt (captioning):**
> "You are a remote-sensing vision-language assistant. You are given the fused
> Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a
> satellite image patch, marked below by the `<S1>` and `<S2>` tokens. Write a
> single concise caption describing the land cover and features visible in the
> image. Respond with the caption only."

QA variants (binary/mcq) constrain the answer space explicitly in-prompt
("answer with exactly one word: 'yes' or 'no'" / "...one letter: 'a','b','c','d'").

Loss is masked to the answer span only (`labels = [-100]*prompt_len + target_ids`)
— the model is never scored on reproducing its own prompt.

---

## 6. Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, two param groups |
| LR (projector) | 2e-4 |
| LR (LoRA) | 1e-4 |
| Weight decay | 0.01 |
| Schedule | cosine, 3% linear warmup |
| Grad clip | max-norm 1.0 |
| Precision | bf16 autocast (base), fp32 (projector) |
| Max prompt tokens | 192–320 (task-dependent) |
| Max target tokens | 8 (binary/mcq) / up to 352 (captioning) |

**Captioning-specific note:** target token budget must exceed the p95 caption
length (measured ≈278 tokens on this corpus) — an undersized budget silently
truncates references and, because EOS is appended post-truncation, actively
trains the model to terminate mid-sentence.

---

## 7. Inference / Decoding

- **Greedy decoding** (`do_sample=False`) for reproducible eval.
- **`no_repeat_ngram_size=4`** — sub-1B models degrade into repetition loops
  ("forest forest forest…") on long greedy generations; this caps that without
  suppressing legitimate short repeats common in land-cover text.
- Generation length: ≥224 new tokens for captioning (must cover the
  reference-length distribution, not just the median).

---

## 8. Evaluation Metrics

Free-form captions make exact-match/accuracy meaningless (reports ≈0%
regardless of quality). Three complementary, dependency-free metrics:

| Metric | Sensitivity | Use |
|---|---|---|
| **Token-F1** | bag-of-words, order-invariant | are the right land-cover terms present |
| **ROUGE-L** | LCS-based, order-sensitive | catches word-salad that F1 misses |
| **BLEU-4** | contiguous n-gram precision, smoothed | fluency / phrasing quality |

Binary/MCQ tasks use straightforward accuracy against a regex-extracted
`{yes,no}` / `{a,b,c,d}` answer.

**Cross-reference:** the paper's own benchmark reports BLEU-4 as its primary
captioning metric (Table 7), alongside ROUGE, METEOR, CIDEr, BERTScore,
SBERT-Cosine, and an LLM-judge score (CLAIR). BLEU-4 scores across all 10
evaluated SOTA VLMs stayed under 2% — captioning BLEU is inherently low on
this task because references contain precise, hard-to-guess numeric area
values, so treat this pipeline's own BLEU-4 as directionally useful but not
comparable in absolute terms to loosely-related image-captioning literature.

### Required sanity baselines (this dataset is templated)

Because captions share heavy boilerplate phrasing, high absolute scores are
**not** sufficient evidence the model uses the visual input:

1. **Blind-feature ablation** — zero the S1/S2 vectors; if scores don't drop,
   the projector contributes nothing.
2. **Feature-swap control** — feed patch A's prompt with patch B's features;
   an unchanged caption means the visual pathway is dead.
3. **Constant-caption floor** — score the single most frequent training
   caption against every test reference; the model must beat this, and on
   this corpus the floor is non-trivial.

---

## 9. External Benchmark Reference (BigEarthNet.txt paper)

For calibrating "is this score good," the paper's benchmark split (1,082
manually-verified image pairs; 6,927 binary, 5,550 MCQ, 970 caption
annotations) evaluated 10 off-the-shelf SOTA VLMs zero-shot, then fine-tuned
InternVL-3-1B (RS-InternVL) on BigEarthNet.txt train/val:

| Model | Params | Captioning (BLEU-4) | Binary VQA (acc.) | MCQ (acc.) |
|---|---|---|---|---|
| Best RS-specialized (EarthMind) | 4B | 1.66 | 58.38 | 35.26 |
| Best general CV (GPT-5.2 / LLaVA) | — | 0.96 | 61.96 | 37.55 |
| **RS-InternVL, fine-tuned on BigEarthNet.txt** | **1B** | **34.04** | **73.29** | **51.49** |

Two things this establishes as reference points:

- **Zero-shot ceiling is low.** Even frontier general-purpose VLMs score
  under 2% BLEU-4 on captioning and under 62% on binary VQA — the task
  genuinely requires domain fine-tuning; the multi-sensor spectral content
  and precise LULC/area/adjacency phrasing aren't things off-the-shelf VLMs
  do well.
- **Fine-tuning delivers a large, consistent jump** even at small scale
  (1B params, 5.8M trainable via LoRA+projector — architecturally close to
  this pipeline's own setup). BLEU-4 34.04 vs. ≤1.66 zero-shot is the
  headline result the paper uses to argue the bottleneck is data, not model
  capacity.
- Binary VQA saturating near 55–62% even after good fine-tuning reflects an
  inherent task difficulty floor (near-random on 4-way distractor questions
  designed to defeat class-absence shortcuts), not necessarily a modeling
  failure.

**RS-InternVL's architecture for comparison** (same design pattern as this
pipeline, different scale/backbone): frozen BigEarthNet-pretrained ViT
encoders per sensor → linear projection into the LLM embedding space →
projected tokens concatenated with instruction tokens → LoRA (r=8, α=32,
dropout=0.1) on the LLM only. 5.8M trainable / 1.1B total. This pipeline's
projector+LoRA design mirrors that split (train the adapters, freeze the
backbones) at a smaller base-model scale (0.5B vs. 1B) and with pre-extracted
pooled features rather than a jointly-loaded ViT.

---

## 10. Artifact / Checkpoint Contents

A trained checkpoint = **two required files**, saved together:

```
lora_adapter/           # PEFT adapter weights + resized embedding matrix
                         # + tokenizer (carries <S1>/<S2> special tokens)
projector.pt            # VisionProjector state_dict — NOT part of the adapter
```

The base model (`Qwen/Qwen2.5-0.5B-Instruct`) is not bundled; it resolves
from HuggingFace Hub by name at load time. Loading order is load-bearing:
`resize_token_embeddings()` **before** `PeftModel.from_pretrained()`, or the
adapter's saved embedding rows for `<S1>`/`<S2>` fail to fit.
