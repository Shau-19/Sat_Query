# Object Detection (Referring Expression Detection) Model — Integration Reference

> Scope: this document covers **only the object-detection / bounding-box task**. The project
> also has separate models for VQA and Binary/MCQ tasks — those are out of scope here and use
> different prompts, outputs, and (likely) different checkpoints.

---

## 1. What this task is

This model performs **referring expression detection** on satellite imagery: given a satellite
image patch (as a pair of Sentinel-1 + Sentinel-2 feature vectors) and a natural-language query,
it outputs a single **bounding box** localizing the region the query refers to.

This mirrors the "Ref. Exp. Detection" category in the BigEarthNet.txt paper (Herzog et al.,
2026), which itself has two sub-types:

| Category | What the query gives the model | Example input | Example output |
|---|---|---|---|
| **`point`** (Referring Point Detection) | A specific (x, y) point known to lie inside the target instance | `Output a bounding box enclosing the land cover class instance positioned at <point>(0.83, 0.06)</point>.` | `[0.49 0.0, 1.0 0.2]` |
| **`reference`** (Referring LULC Detection) | A free-text description of the target instance, no coordinate hint | `Where can the <ref>largest area of urban fabric</ref> be found?` | `[0.0 0.55, 0.2 1.0]` |

Both categories share the same output format and the same underlying model — the only
difference is what kind of information is embedded in the query text. The frontend should treat
them as one task ("localize this thing in the image") but may want different input UI for each
(a click-a-point interaction for `point`, a free-text box for `reference`).

This is a **single-object, single-box** task. The model outputs exactly one bounding box per
query, not a list of detections.

---

## 2. Data provenance

- Source dataset: **BigEarthNet.txt** (Herzog, Adler, Hackel, Shu, Zavras, Papoutsis, Rota, Demir —
  TU Berlin / BIFOLD / University of Trento / NTUA, 2026). 464,044 co-registered Sentinel-1 (SAR)
  + Sentinel-2 (optical) image pairs with 9.6M text annotations across captioning, binary VQA,
  MCQ, and referring expression detection.
- Underlying imagery/splits come from **BigEarthNet v2.0 (reBEN)**, 10 European countries, with
  CORINE Land Cover (CLC) 2018 reference maps.
- The model in this repo was trained on a **derived parquet file** (`BigEarth_BBOX.parquet`)
  filtered to `type == "bounding box"` rows only, joined against precomputed ViT feature arrays
  via `patch_id`.
- **Important run-specific detail:** the training run this checkpoint came from used
  `data_fraction = 0.005` — i.e. only **~0.5% of the eligible bounding-box rows** were actually
  used for training (a fast-iteration subsample, out of a base pool sized against
  `total_patches = 480,038`). If a larger/more accurate checkpoint has been or will be trained,
  confirm which `data_fraction` and `epoch{N}` checkpoint is the one actually meant to be
  deployed — the frontend should not assume this is the final, fully-trained model.

---

## 3. Input features: what "the image" actually is to this model

The model **never sees raw pixels**. For each `patch_id` (one satellite image patch), two
**pre-extracted, globally-pooled ViT feature vectors** are provided:

- `s1_feat`: shape `(2048,)`, float32 — pooled feature from a ViT run over the Sentinel-1 (SAR) view of the patch.
- `s2_feat`: shape `(2048,)`, float32 — pooled feature from a ViT run over the Sentinel-2 (optical) view of the same patch.

These are **whole-image summary vectors**, not a spatial grid of patch tokens. This is a real
limitation worth understanding for the frontend/product: the model has no explicit per-pixel or
per-region spatial signal from the vision encoder itself — any localization ability it has was
learned purely from text-to-coordinate patterns during fine-tuning (which works reasonably for
`point` queries, where the coordinate is literally given in the text, and is inherently harder
for `reference` queries, which require inferring location from a global summary + description).

**Practical consequence for the frontend:** to run inference on a *new* image (not already in
the training feature arrays), you need a pipeline that still produces these same two 2048-d
pooled vectors from a raw S1/S2 image pair, using the *same* ViT encoder used at training time
(BigEarthNet-pretrained ViTs per the paper's methodology). If that encoder isn't available to
the frontend/backend, inference is only possible for `patch_id`s already present in the
precomputed `s1_features.npy` / `s2_features.npy` arrays.

---

## 4. Model architecture

Three components, of which two are trained and one is frozen:

1. **Base LLM (frozen, mostly):** `Qwen/Qwen2.5-0.5B-Instruct` — a small open-source causal
   language model. Its base weights are frozen; only LoRA adapters (below) are trained on top of it.
2. **LoRA adapters (trained):** rank `r=16`, `alpha=32`, `dropout=0.05`, applied to
   `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` — i.e. all attention and MLP
   projection matrices in every transformer block. This is what lets the base LLM specialize to
   the bbox-output task without retraining all of its weights.
3. **Vision projector `VisionProjector` (trained, from scratch):** a small MLP with two
   independent branches:
   - `s1_proj`: `Linear(2048 → 1024) → GELU → Linear(1024 → hidden_size)`
   - `s2_proj`: `Linear(2048 → 1024) → GELU → Linear(1024 → hidden_size)`
   - shared `LayerNorm(hidden_size)` applied to both branch outputs
   - `hidden_size` = the LLM's embedding dimension (`llm.config.hidden_size`)

   This maps each modality's pooled 2048-d feature into a single "soft token" living in the
   LLM's own embedding space — one soft token for S1, one for S2, per example.

**How the visual info enters the LLM ("token splicing"):** two special tokens, `<S1>` and
`<S2>`, are added to the tokenizer vocabulary (and the LLM's embedding table is resized to fit
them). In the prompt template these placeholder tokens sit at fixed positions. Before the LLM's
forward pass, the sequence is tokenized and embedded normally, and then the embedding at the
`<S1>` position is *overwritten* with `s1_proj(s1_feat)`, and the `<S2>` position with
`s2_proj(s2_feat)`. This is the same mechanism used by LLaVA-style vision-language models — the
LLM only ever operates on embeddings, so this "swap in the real vector" trick is fully
differentiable and requires no architecture changes to the base LLM itself.

---

## 5. Prompt template (exact)

```text
You are a remote-sensing vision-language assistant. You are given the fused Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite image patch, marked below by the <S1> and <S2> tokens. Answer the object detection query with a bounding box in the exact format [x1 y1, x2 y2], where all coordinates are normalized to the range [0, 1].
<S1><S2>
Query: {query_text}
Answer:
```

- `{query_text}` is substituted with the raw natural-language question (the `point` or
  `reference` style query, exactly as shown in section 1's examples).
- The model is expected to continue directly after `Answer:` with the bbox string.
- **This exact prompt text must be reproduced by any inference-time code** — the model was
  fine-tuned against this specific wording and token layout; changing it (even rewording the
  system prompt) is likely to degrade output quality/format-adherence.

---

## 6. Output format

The target/expected completion is a single line of the form:

```
[x1 y1, x2 y2]
```

- Four floating point numbers, normalized to `[0, 1]`.
- `(x1, y1)` = top-left corner, `(x2, y2)` = bottom-right corner (image coordinate convention:
  origin `(0,0)` at top-left of the patch, x increases rightward, y increases downward).
- Space-separated within each coordinate pair, comma-separated between the two pairs, wrapped
  in square brackets. Example: `[0.64 0.0, 1.0 0.71]`.
- Exactly **one** box per answer — never multiple boxes, never extra commentary.

**Parsing regex used at inference/eval time** (tolerant of missing brackets, since generated
text can be slightly malformed):

```
\[?\s*([\d.]+)\s+([\d.]+)\s*,\s*([\d.]+)\s+([\d.]+)\s*\]?
```

Any frontend/backend that consumes model output should reuse this exact pattern (or an
equivalent) rather than assuming perfectly well-formed brackets every time.

To actually draw the box, multiply the four normalized values by the target image's pixel
width/height (`x1*W, y1*H, x2*W, y2*H`) — the model has no notion of absolute pixel size, only
the `[0,1]`-normalized frame of whatever patch the S1/S2 features came from.

---

## 7. Inference procedure

1. Look up (or compute) `s1_feat` and `s2_feat` (each `(2048,)` float32) for the target patch.
2. Build the prompt from `query_text` using the exact template in section 5.
3. Tokenize the prompt; locate the token positions of `<S1>` and `<S2>` in the resulting id sequence.
4. Run the tokens through the LLM's embedding layer, then overwrite the `<S1>`/`<S2>` embedding
   positions with `projector(s1_feat)` / `projector(s2_feat)` respectively.
5. Call `model.generate(inputs_embeds=..., attention_mask=..., max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.pad_token_id)`
   — **greedy decoding**, no sampling, capped at 24 new tokens (bbox strings are short).
6. Decode the generated ids to text and parse with the regex in section 6.

Note: generation is driven by `inputs_embeds`, not `input_ids` — a backend implementation must
support this (standard in `transformers`, but worth calling out since some serving frameworks
assume token-id-only generation).

---

## 8. Saved artifacts / checkpoint layout

Checkpoints are saved **per epoch** under `save_dir` (default `/content/checkpoints/`):

```
checkpoints/
  epoch0/
    lora_adapter/        # PEFT adapter weights + tokenizer files (incl. resized vocab w/ <S1>,<S2>)
    projector.pt         # raw torch state_dict() of the VisionProjector MLP
  epoch1/
    lora_adapter/
    projector.pt
  ...
```

**Both pieces are required to reconstruct the fine-tuned model — the LoRA adapter alone is not
enough**, since the vision projector (the only component that understands the 2048-d features at
all) is a separate `nn.Module` not tracked by PEFT/HF's `save_pretrained`.

Reload procedure:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("<epoch_dir>/lora_adapter")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
base.resize_token_embeddings(len(tokenizer))
llm = PeftModel.from_pretrained(base, "<epoch_dir>/lora_adapter")

projector = VisionProjector(feat_dim=2048, hidden_dim=1024, llm_hidden=llm.config.hidden_size).to(DEVICE)
projector.load_state_dict(torch.load("<epoch_dir>/projector.pt", map_location=DEVICE))
```
`VisionProjector` is a small custom class (see section 4) — it must be redefined identically in
any inference codebase; it is not shipped inside `projector.pt` (that file is weights only).

**Actual training length note:** the training loop hardcodes `for epoch in range(6)` (6 epochs),
even though `CONFIG["num_epochs"] = 3` is defined and used elsewhere only for the LR scheduler's
total-step calculation. In practice this means the scheduler assumed 3 epochs' worth of steps
but training ran for 6 — so the LR schedule likely decayed to (near) zero partway through and
epochs 4–6 trained at a very low LR. Worth checking the actual loss curve to determine which
`epoch{N}` checkpoint had the best validation IoU before picking one for deployment.

---

## 9. Evaluation metric

**Mean IoU (Intersection over Union)** between the parsed predicted box and the parsed
ground-truth box, averaged over a sample of examples. If either box fails to parse, that
example's IoU is counted as `0.0`. This is the same metric the BigEarthNet.txt paper reports as
`mIoU` for referring expression detection (Tables 5–6, 8) — useful as an external reference point
for what "good" looks like: paper baselines range from single digits (weak RS-specific VLMs) up
to ~39% (GPT on referring point detection, the easiest sub-task) and a fine-tuned InternVL3-1B
(much larger backbone, real spatial ViT tokens, full-scale training data) reaching 65.84% overall.
This project's Qwen2.5-0.5B + pooled-feature setup should be expected to land well below that
ceiling given the smaller LLM, non-spatial visual features, and (per section 2) very small
training subsample used in this specific run.

---

## 10. Known limitations (important context for product decisions)

- **No spatial visual grounding.** The vision features are global pooled vectors per modality,
  not a patch/token grid. The model cannot literally "look at" specific sub-regions of the image
  — it can only correlate query text (and, for `point` queries, an explicit coordinate given in
  the text) with the target box, using the pooled feature as weak contextual grounding. Expect
  `reference`-category (text-only) queries to perform noticeably worse than `point`-category ones.
- **Small training subsample in the run examined.** `data_fraction = 0.005` was used, meaning
  the checkpoint(s) produced were trained on roughly 0.5% of the eligible data. Confirm the
  actual production checkpoint used a representative training set before treating its outputs as
  reliable.
- **Single-box output only.** The model cannot return multiple detections for a query implying
  more than one region (e.g. "all urban areas").
- **No raw-image overlay by default.** Because inputs are pre-extracted features, there's no
  guarantee the frontend has the corresponding raw satellite raster to draw the box onto. If
  visual overlay is required, the frontend/backend needs a separate lookup from `patch_id` to
  the actual Sentinel-1/Sentinel-2 image tile (e.g. via the original BigEarthNet v2.0 archive).
- **Format robustness.** Output parsing uses a tolerant regex, but format drift (extra text,
  missing brackets, multiple numbers) is possible, especially from an undertrained checkpoint —
  always treat "no box parsed" as a valid, handleable outcome in the UI.

---

## 11. Glossary

| Term | Meaning in this context |
|---|---|
| **SFT (Supervised Fine-Tuning)** | Training the model on labeled (query → target answer) pairs with a standard next-token-prediction loss, computed only on the answer portion (loss masked to `-100` over the prompt). |
| **LoRA (Low-Rank Adaptation)** | A parameter-efficient fine-tuning method: freezes the base LLM's weights and injects small trainable low-rank matrices into specific layers, drastically reducing the number of trainable parameters. |
| **PEFT** | The HuggingFace library implementing LoRA (and other parameter-efficient fine-tuning methods); `get_peft_model` wraps a base model with LoRA adapters. |
| **Vision projector / adapter MLP** | The small trainable neural network (here: `VisionProjector`) that maps vision-encoder features into the LLM's embedding space, so the LLM can "read" visual information as if it were more text tokens. |
| **Soft token / visual token** | An embedding vector inserted directly into the LLM's input sequence (in place of a normal discrete token's embedding) that carries continuous visual information rather than corresponding to any vocabulary word. |
| **Token splicing** | The technique of overwriting specific embedding positions (here, at `<S1>`/`<S2>`) with projected visual features before the LLM's forward pass — the mechanism this project uses to fuse vision and language. |
| **ViT (Vision Transformer)** | The image encoder architecture used upstream (not part of this repo's training code) to produce the pooled 2048-d S1/S2 feature vectors from raw imagery. |
| **Pooled / global feature** | A single vector summarizing an entire image (e.g. via a CLS token or average pooling), as opposed to a grid of per-patch/per-location feature vectors. |
| **Referring expression detection** | The task of localizing (with a bounding box) the specific object/region a natural-language expression refers to. |
| **Referring point detection** | A variant where the query includes a point known to lie within the target region, making localization easier (reduces to boundary estimation around the hint). |
| **Referring LULC detection** | A variant where the query is a free-text land-use/land-cover description with no coordinate hint. |
| **LULC** | Land Use / Land Cover — the CORINE Land Cover class taxonomy (e.g. "Urban fabric", "Arable land", "Inland wetlands") that BigEarthNet.txt's annotations are built around. |
| **IoU (Intersection over Union)** | The standard bounding-box accuracy metric: area of overlap between predicted and ground-truth boxes divided by area of their union. Ranges 0 (no overlap) to 1 (perfect match). |
| **mIoU** | Mean IoU, averaged across a set of examples — the headline metric reported for this task. |
| **Sentinel-1 (S1)** | ESA satellite providing Synthetic Aperture Radar (SAR) imagery — sensitive to surface structure/roughness, works day/night and through cloud cover. |
| **Sentinel-2 (S2)** | ESA satellite providing multispectral optical imagery (visible + near-infrared + shortwave-infrared bands). |
| **patch_id** | Unique string identifier tying together one S1 image, one S2 image, and their associated text annotations — the join key between feature arrays and the query dataframe. |
| **Greedy decoding** | Generation strategy that always picks the single most-likely next token (no sampling/randomness) — used here (`do_sample=False`) since bbox strings need to be precise, not creative. |
| **Normalized coordinates** | Bounding box coordinates expressed as fractions of image width/height (range `[0,1]`) rather than absolute pixel values, so the same output format works regardless of the source image's actual resolution. |
