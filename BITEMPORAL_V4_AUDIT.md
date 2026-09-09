# BiTemporal v4 (CDVQA) Audit

Source files inspected:
- `e:\SatQuery\Hail_Mary\BiTemporal final\bi_temporal_qwen_v4 (1).ipynb` (31 cells, parsed directly from notebook JSON)
- `e:\SatQuery\Hail_Mary\BiTemporal final\bi-temporal.pth.zip` (loaded with `torch.load(..., weights_only=False)` using the project venv, `e:\SatQuery\SatQuery\Scripts\python.exe`, torch/Python 3.11.9)
- Compared against `e:\SatQuery\backend\models\vision_projector.py`, `e:\SatQuery\backend\models\qwen_vqa_engine.py`, `e:\SatQuery\backend\models\tasks\bin_mcq.py`

---

## 1. Architecture summary (from the notebook)

This notebook trains **CDVQA v4**, a bi-temporal (before/after satellite image pair) change-detection VQA classifier for the CDVQA dataset. It is a from-scratch training run, not a fine-tune of an existing SatQuery checkpoint.

**Key design point (cell 0 / cell 12 markdown+code):** Qwen2.5-0.5B is used **only once, offline, before training starts**, to encode the dataset's 300 unique question strings into fixed embedding vectors (`build_question_cache`, cell 12). The embeddings are cached in a Python dict (`QUESTION_CACHE`) keyed by question text, the Qwen model is then deleted and `torch.cuda.empty_cache()` is called, and **Qwen never appears again** — not in the model definition, not in the training loop, not in the checkpoint. This is explicitly the point of the "v4" rewrite (previous version, v3, fine-tuned Qwen inline; v4 treats the 300 question strings as a closed set with no generalization value, per the markdown rationale).

**Model (`CDVQAModel`, cell 16):**
- **Visual backbone:** `torchvision.models.resnet50` (ImageNet1k weights by default; `build_resnet()` also supports loading arbitrary state dicts / safetensors as backbone init). Applied independently to both temporal images (`img_t1`, `img_t2`) — a **Siamese ResNet50**, truncated before the FC layer (`conv1...layer4`), `feat_dim=2048`.
- **Visual fusion:** global-average-pool both feature maps → `[p1, p2, |p1-p2|]` concatenated (`2048*3=6144`) → `visual_proj` (Linear 6144→512, LayerNorm, ReLU).
- **Text path:** the pre-cached Qwen question vector (`text_dim=896`, i.e. Qwen2.5-0.5B's hidden size) is LayerNorm'd (`text_norm`) then projected (`text_proj`: Linear 896→512, LayerNorm, ReLU). No tokenizer, no Qwen weights are loaded at train or inference time — the vector is just a fixed input tensor fetched from `QUESTION_CACHE`.
- **Spatial attention (optional, enabled by default `USE_SPATIAL_ATTENTION=True`):** a 1x1 conv (`spatial_proj`, 6144→512) projects the concatenated `[f1, f2, |f1-f2|]` feature *maps* (not pooled), then does query(question)-guided softmax attention over spatial locations (`einsum` dot-product attention, cell 16 forward) to produce an additional 512-d attended visual vector.
- **Fusion trunk:** concatenates `[v, q, v*q]` (+ attended vector if spatial attention on) → total `512*4=2048` when spatial attention is on → `trunk` (Linear 2048→512, LayerNorm, ReLU, Dropout 0.4).
- **Per-type classification heads (`PER_TYPE_HEADS=True`):** rather than one shared classifier head, there are 8 separate `nn.Linear(512, len(class_subset))` heads, one per CDVQA question type (`change_or_not`, `change_ratio`, `change_ratio_types`, `change_to_what`, `decrease_or_not`, `increase_or_not`, `largest_change`, `smallest_change`). Each type only predicts over its own valid-answer subset (`TYPE_COLS`, stored as non-persistent buffers `cols_i` at train time — see checkpoint section). At inference the full-class logit tensor is filled with `-1e4` (`NEG`) everywhere except the columns valid for that sample's type, so cross-entropy over the full 19-class space is well-defined without leaking impossible classes.
- Output is a `(batch, NUM_CLASSES=19)` logit tensor.

**Data / labels:** CDVQA-style Train/Val/Test JSON splits (questions/answers/images), answer strings normalized and merged (`normalize_answer`, `canon_answer`), filtered to answers with ≥20 training examples (`MIN_CLASS_COUNT=20`) → 19 valid classes. Answers are grouped into `binary` (yes/no), `semantic` (building/tree/water/etc. land-cover words), and `ratio` (percentage-change bins) for reporting. Images are pre-resized to 256x256 once to disk to avoid CPU-bound decoding (cell 3/9). Standard ImageNet normalization + flip augmentation for train.

**Training:** AdamW with separate LR for backbone (1e-4) vs new layers (3e-4), linear warmup+decay schedule, AMP (bf16 or fp16 depending on GPU compute capability — T4 in practice uses fp16), gradient clipping, weighted random sampler for class balance, 6 epochs, batch size 32. Loss is `nn.CrossEntropyLoss` with `label_smoothing` forced to 0 (a bug fix noted in cell 0: label smoothing was leaking mass onto the `-1e4` masked/impossible columns, causing the reported `loss=342` bug in a prior run). Checkpointing is resumable (`save_checkpoint`/`load_checkpoint`, cell 22) and interrupt-safe.

This is a **pure discriminative classifier**, not a generative VLM: at inference the model outputs a 19-way softmax over CDVQA answer classes, not free text.

---

## 2. Checkpoint structure (from `torch.load`)

`bi-temporal.pth.zip` is a zip-format torch archive (937 internal entries — standard PyTorch zip serialization, not a custom container) whose internal folder is literally named `latest_v4/`, i.e. this is exactly the file written by `save_checkpoint()` in cell 22 (`CKPT_PATH = ".../latest_v4.pth"`), just re-zipped/renamed for transfer. It loads successfully with `torch.load(path, map_location="cpu", weights_only=False)` — no missing files, no pickle errors.

Top-level dict keys (matches `save_checkpoint` exactly):
```
epoch, global_step, model_state, optimizer_state, scheduler_state,
scaler_state, history, best_macro_f1, valid_answers, types
```

Observed run metadata:
- `epoch`: 6 (i.e. completed all 6 configured epochs)
- `global_step`: 12366
- `best_macro_f1`: 0.4897 (~49%)
- `types` (8): `change_or_not, change_ratio, change_ratio_types, change_to_what, decrease_or_not, increase_or_not, largest_change, smallest_change`
- `valid_answers` (19): `no, yes, nvg-surface, 0, 0-to-10, buildings, low-vegetation, trees, 10-to-20, water, 80-to-90, 20-to-30, 90-to-100, 70-to-80, 30-to-40, 60-to-70, 40-to-50, playgrounds, 50-to-60`

`model_state` (352 tensors total). Non-backbone tensors and shapes:
```
text_norm.weight / bias           (896,)
text_proj.0.weight                (512, 896)     -- Linear(896->512)
text_proj.0.bias                  (512,)
text_proj.1.weight / bias         (512,)         -- LayerNorm(512)
visual_proj.0.weight               (512, 6144)    -- Linear(6144->512)
visual_proj.0.bias                (512,)
visual_proj.1.weight / bias        (512,)         -- LayerNorm(512)
spatial_proj.weight                (512, 6144, 1, 1)  -- Conv2d 1x1
spatial_proj.bias                  (512,)
attn_norm.weight / bias            (512,)         -- LayerNorm(512)
trunk.0.weight                     (512, 2048)    -- Linear(2048->512)
trunk.0.bias                       (512,)
trunk.1.weight / bias              (512,)         -- LayerNorm(512)
heads.0..7.weight/bias              per-type Linear(512, {2,11,9,6,2,2,6,6})
```
The remaining ~330 tensors are the standard ResNet50 `backbone.*` conv/bn parameters (confirmed: `backbone.0` = stem conv `(64,3,7,7)`, through `backbone.4`..`backbone.7` = layer1..layer4 bottleneck blocks).

Confirms exactly what the notebook code predicts:
- `text_dim=896` (Qwen2.5-0.5B hidden size) baked into `text_norm`/`text_proj.0` shapes — but **no Qwen weights themselves are anywhere in the checkpoint**, consistent with cell 12 deleting the encoder after building the cache.
- The per-type `cols_i` tensors (registered via `register_buffer(..., persistent=False)`) are **not present** in `model_state` — expected, since `persistent=False` buffers are excluded from `state_dict()`. This means the checkpoint alone does not carry which answer-index subset each head is restricted to; that information must be reconstructed from `valid_answers` + `types` + the original dataset's `type_answers` mapping (i.e. `TYPE_COLS` in the notebook), which is not itself serialized. **The saved `types` list and `valid_answers` list are present, but the actual type→answer-index mapping is not** — see gaps below.
- `optimizer_state`, `scheduler_state`, `scaler_state`, `history` are also present — this is a full resumable-training checkpoint, not a lightweight inference-only weights file (contrast with the existing project's `projector.pt`, which is inference-only).

---

## 3. Loadability verdict

**The checkpoint loads without error** via plain `torch.load(..., weights_only=False)` — it is a well-formed, complete PyTorch checkpoint for the `CDVQAModel` class defined in the notebook (`model.load_state_dict(ck["model_state"])` would succeed with `strict=True` given a freshly constructed `CDVQAModel` of matching config, since all parameter names/shapes line up with the forward pass in cell 16).

However, **loading it usefully outside the notebook is not just a "point `torch.load` at the file" job**, because:
1. `CDVQAModel` is defined only inline in the notebook — it does not exist as an importable module anywhere in `e:\SatQuery\backend`. It would need to be re-implemented (or the notebook's class extracted verbatim) as a standalone `.py` module before `load_state_dict` can even be called.
2. Reconstructing the per-type head routing (`TYPE_COLS` / `cols_i` buffers) requires re-deriving them from the training data's `type_answers` distribution (cell 8) — this is **not** stored in the checkpoint. Without it, the 8 separate output heads cannot be mapped back to the shared 19-class answer space correctly (i.e. you would not know which head's output columns correspond to which global class indices).
3. Inference requires **recomputing Qwen question embeddings at request time** (or maintaining a cache of them) — the checkpoint contains no Qwen weights and no embedding cache, only the trained projection layers that consume an 896-d vector. Any serving code needs its own Qwen2.5-0.5B tokenizer+model instance (or the notebook's pre-built `QUESTION_CACHE`) purely to produce that 896-d vector; this is a one-time encode-and-discard operation exactly as in training, not a LoRA/generation pipeline.
4. Image preprocessing (resize-256 + ImageNet normalize, cell 20 `eval_tf`) must be replicated exactly.

None of these are exotic blockers — they are "port glue code" work, not fundamental incompatibilities. The checkpoint itself is sound and self-consistent with the notebook code.

---

## 4. Blocking gaps to actually wire this into SatQuery's backend

- **No importable model class.** `CDVQAModel`/`build_resnet` exist only as notebook cells; nothing under `backend/models` defines this architecture. A new module (e.g. `backend/models/bitemporal_cdvqa.py`) would need to be written, copying cells 16 (model) faithfully.
- **Missing type→class-index mapping in the checkpoint.** `TYPE_COLS` (built in cell 8 from the *training dataset's* per-type answer distribution) is required to route each head's output back into the 19-way global answer space, and it is not serialized in `bi-temporal.pth.zip`. It must be re-derived from `valid_answers` + `types` + hardcoded knowledge of which answers belong to which CDVQA question type (visible in the printed per-type breakdown in cell 8's output, but not saved as data) — i.e. this needs to be hand-reconstructed or the training dataset JSONs need to be re-run through cell 6+8 once to regenerate `TYPE_COLS` and pickle it alongside the weights.
- **No standalone Qwen-embedding-cache artifact shipped.** Only the *trained model's own* weights are in this zip; the 300-question `QUESTION_CACHE` dict (or equivalently, a small wrapper that runs Qwen2.5-0.5B once per novel question at request time) is not included and must be reproduced.
- **No inference-time image pipeline code outside the notebook** (pre-resize, normalize, dataset lookup by `im1`/`im2` folder convention) — needs porting.
- **This is a from-scratch architecture**, unrelated to `backend/models/qwen_vqa_engine.py`'s LoRA+embedding-splice mechanism — see section 5. Integrating it means adding a wholly separate inference path, not extending `QwenVQAEngine`.
- **Model quality**: `best_macro_f1 ≈ 0.49` after 6 epochs — moderate, not state-of-the-art; worth knowing before treating this as a drop-in production model.

---

## 5. Qwen-sharing hypothesis: contradicted

The existing SatQuery backend pattern (`vision_projector.py`, `qwen_vqa_engine.py`, `bin_mcq.py`) is built around Qwen2.5-0.5B as a **live generative backbone at inference time**: a base `AutoModelForCausalLM` + LoRA adapter (`PeftModel`) generates free-form text, with satellite image features spliced into the prompt via a small `VisionProjector` MLP that maps `feat_dim` (2048, i.e. ResNet50-pooled) vision features into two special `<S1>`/`<S2>` token embedding slots inside Qwen's own embedding space (`llm_hidden` dimension). Qwen does the reasoning and produces the answer text at request time.

**BiTemporal v4 does not share this pattern at all.** In v4:
- Qwen2.5-0.5B is used exactly once, offline, purely as a frozen sentence encoder to cache 300 fixed question-string embeddings, and is then discarded (`del enc; torch.cuda.empty_cache()`, cell 12) — it is never loaded again, not in the model, not in the checkpoint, not at inference time in the trained model's own forward pass.
- There is no LoRA adapter, no `PeftModel`, no causal-LM generation, no `<S1>/<S2>` token splicing, no prompt construction at all.
- The trained model (`CDVQAModel`) is a completely separate, self-contained classifier: Siamese ResNet50 + per-type linear heads producing a discrete 19-way softmax classification, not generated text.
- The only structural echo of the existing pattern is that both approaches use ResNet-style pooled visual features and both historically touch "Qwen2.5-0.5B" — but the existing engine treats Qwen as the answer-generating LLM, while v4 treats Qwen as a one-shot, throwaway text-embedding lookup table for a closed set of 300 questions. These are different architectures serving different purposes (open-ended generative VQA vs. closed-set classification), and the BiTemporal v4 checkpoint **cannot** be loaded into `QwenVQAEngine`/`VisionProjector` as-is — there is no LoRA adapter directory, no `projector.pt` in the `s1_proj`/`s2_proj` shape convention (v4's `visual_proj`/`text_proj`/`spatial_proj` are shaped completely differently, e.g. `visual_proj.0.weight` is `(512,6144)` vs. the existing projector's `s1_proj.0.weight` convention keyed to `llm_hidden`), and no shared inference entry point.

**Conclusion: the hypothesis that BiTemporal v4 shares Qwen infrastructure with the existing bin_mcq/captioning/object-detection tasks is contradicted.** It is an architecturally independent, non-generative classifier that happens to have used Qwen only as a disposable preprocessing tool during data prep, not as part of its runtime graph. Integrating it requires a new, parallel inference path — it cannot be plugged into the existing `QwenVQAEngine` abstraction.
