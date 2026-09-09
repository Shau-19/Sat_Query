# SatQuery AI — Binary / MCQ Satellite VQA Model — Integration Spec

This document describes **one of several models** in the SatQuery AI system
(the others are a free-form VQA model and an Object Detection / bounding-box
model — **do not** confuse their I/O contracts with this one). This spec
covers only the **Binary (yes/no) + Multiple-Choice Question (MCQ)** model.
It is written for whoever is building the frontend/backend integration layer
that will load this model's saved weights and serve predictions.

Dataset and architectural lineage: this model is a lightweight, from-scratch
re-implementation of the ideas in **BigEarthNet.txt** (Herzog, Adler et al.,
2026) and its **RS‑InternVL** baseline — a multi-sensor (Sentinel‑1 + Sentinel‑2)
vision‑language dataset/model for Earth observation. Our model is *not*
InternVL — it's a much smaller custom LLM + projector stack trained on a
BigEarthNet.txt-style binary/MCQ subset — but the task definitions, prompt
semantics, and answer conventions below directly follow that paper's binary
VQA / MCQ task design.

---

## 1. Task Definition

**Task type:** Closed-form Visual Question Answering (VQA) over a single
co-registered Sentinel-1 (SAR) + Sentinel-2 (optical) satellite image patch.

Two question sub-types share one model and one inference path:

| qtype    | Question shape                                   | Valid answers        |
|----------|---------------------------------------------------|-----------------------|
| `binary` | Yes/No question about the scene (presence, count, size, adjacency of a land-cover class, etc.) | exactly one token: `yes` or `no` |
| `mcq`    | Multiple-choice question with **4 embedded options (a–d)** already written into the question text | exactly one letter: `a`, `b`, `c`, or `d` |

Example `binary`:
> Does any inland water border inland wetlands in this scene? → `Yes`

Example `mcq`:
> Which season is shown in the satellite image? a) Spring, b) Summer,
> c) Winter, d) Autumn → `b`

The underlying semantic categories these questions are drawn from (per
BigEarthNet.txt): **Presence, Area/Size, Counting, Adjacency** (binary set),
plus **Relative Position, Country, Season, Climate Zone** (mcq-only
additions). The frontend does not need to handle these sub-categories
specially — they only affect the *wording* of the question, not the I/O
contract.

**This model never outputs bounding boxes, captions, or free text answers.**
Its entire output space is `{yes, no, a, b, c, d}`.

---

## 2. Model Architecture

```
 S1 feature (2048-d) ──▶ VisionProjector.s1_proj (Linear→GELU→Linear→LayerNorm) ──▶ 1 soft token ──┐
                                                                                                     ├──▶ inserted into LLM input embeddings at the <S1>/<S2> placeholder positions
 S2 feature (2048-d) ──▶ VisionProjector.s2_proj (Linear→GELU→Linear→LayerNorm) ──▶ 1 soft token ──┘

 Text prompt (system prompt + "<S1><S2>" + "Question: ..." + "Answer:")
        │
        ▼
 Tokenizer (Qwen2.5-0.5B-Instruct tokenizer + 2 added special tokens: <S1>, <S2>)
        │
        ▼
 Qwen/Qwen2.5-0.5B-Instruct  (base LLM, LoRA fine-tuned)
        │
        ▼
 Greedy-decoded short text (≤6 new tokens) → parsed to {yes,no,a,b,c,d}
```

Key facts:

- **Base LLM:** `Qwen/Qwen2.5-0.5B-Instruct` (text-only causal LM — this is
  **not** a native vision-language model; visual information is injected as
  two "soft tokens" directly into the embedding sequence).
- **Vision input is NOT raw pixels.** The model consumes **pre-extracted,
  pooled feature vectors**, one 2048-dim vector per sensor per patch (S1 and
  S2 separately). Whatever backbone produced these `.npy` feature files at
  training time (a frozen CNN/ViT encoder run once over the imagery) must be
  run identically at inference time to produce the same 2048-dim vectors from
  new imagery. **The frontend/inference server needs access to that feature
  extractor**, not just this repo's checkpoint — this notebook only consumes
  already-extracted features (`s1_features.npy` / `s2_features.npy`,
  memory-mapped, shape `(num_patches, 2048)`, aligned to a `patch_id` list).
- **VisionProjector**: small trainable MLP (`Linear(2048→1024) → GELU →
  Linear(1024→llm_hidden) → LayerNorm`), one branch for S1 and one for S2.
  Each branch maps its 2048-d pooled feature to **exactly one token
  embedding** in the LLM's hidden size (896 for Qwen2.5-0.5B). This is the
  only trained "vision" component — there is no cross-attention, no patch
  grid, no multiple visual tokens per image.
- **LoRA adapter** on the base LLM: `r=16, alpha=32, dropout=0.05`, target
  modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`.
- **Two new special tokens** added to the tokenizer/embedding table:
  `<S1>` and `<S2>` — placeholders in the prompt whose embedding gets
  overwritten with the projected S1/S2 soft token before the forward pass.
- Trainable parameters = LoRA adapter weights + VisionProjector weights only;
  the base LLM weights and the (external) vision feature extractor are frozen.

---

## 3. Exact Prompt Format (must be reproduced exactly at inference)

```python
SYSTEM_PROMPT = (
    "You are a remote-sensing vision-language assistant. You are given the fused "
    "Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite "
    "image patch, marked below by the <S1> and <S2> tokens. Answer the question about "
    "the image. If the question is a yes/no question, answer with exactly one word: "
    "'yes' or 'no'. If the question is multiple-choice, answer with exactly one "
    "letter: 'a', 'b', 'c', or 'd'."
)

def build_prompt(query_text: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n"
        f"<S1><S2>\n"
        f"Question: {query_text}\n"
        f"Answer:"
    )
```

For `mcq` questions, `query_text` already contains the 4 options inline
(e.g. `"Which season is shown...? a) Spring, b) Summer, c) Winter, d) Autumn"`)
— the frontend does not need to format options separately, just pass the
full question string as written by the user/dataset.

The `<S1>` and `<S2>` placeholder tokens **must both be present** in the
tokenized prompt exactly once each; their embedding positions are where the
projected vision tokens get substituted before the LLM forward/generate call.

---

## 4. Inference Contract

### Input (per single query)
| Field | Type | Notes |
|---|---|---|
| `patch_id` | string | Identifies which S1/S2 feature pair to use |
| `s1_feat`  | float32 vector, shape `(2048,)` | Pre-extracted Sentinel-1 feature for this patch |
| `s2_feat`  | float32 vector, shape `(2048,)` | Pre-extracted Sentinel-2 feature for this patch |
| `question` | string | Full natural-language question text (mcq options embedded if applicable) |
| `qtype`    | `"binary"` \| `"mcq"` | Needed only for **answer parsing**, not for the forward pass itself |

### Output (per single query)
| Field | Type | Notes |
|---|---|---|
| `raw_text` | string | Raw greedy-decoded generation (may contain stray words/punctuation) |
| `answer`   | `"yes"` \| `"no"` \| `"a"` \| `"b"` \| `"c"` \| `"d"` \| `null` | Parsed/normalized answer; `null` if nothing matched (see §5) |

### Inference pseudocode
```python
prompt = build_prompt(question)
ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt").input_ids
inputs_embeds = llm.get_input_embeddings()(ids).clone()

s1_tok, s2_tok = projector(s1_feat.unsqueeze(0), s2_feat.unsqueeze(0))  # each -> (1, llm_hidden)

ids_list = ids[0].tolist()
inputs_embeds[0, ids_list.index(S1_ID)] = s1_tok[0]
inputs_embeds[0, ids_list.index(S2_ID)] = s2_tok[0]

out_ids = llm.generate(
    inputs_embeds=inputs_embeds,
    attention_mask=torch.ones_like(ids),
    max_new_tokens=6,
    do_sample=False,          # greedy — deterministic, matches training-time eval
    pad_token_id=tokenizer.pad_token_id,
)
raw_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
answer = normalize_answer(raw_text, qtype)
```

`max_new_tokens=6` and `do_sample=False` (greedy decoding) match what the
training notebook uses for all evaluation — keep these for consistent
behavior with reported accuracy numbers.

---

## 5. Answer Normalization / Parsing (must be reimplemented server-side)

The model is a text generator, not a classifier — its raw output must be
regex-parsed into the closed answer set. Reference implementation:

```python
import re

def normalize_answer(text: str, qtype: str):
    text = text.strip().lower()
    if qtype == "binary":
        m = re.search(r"\b(yes|no)\b", text)
        return m.group(1) if m else None
    else:  # "mcq"
        m = re.search(r"\b([abcd])\b", text)
        return m.group(1) if m else None
```

- If `normalize_answer` returns `None`, the model failed to produce a
  recognizable answer (rare with greedy decoding + short `max_new_tokens`,
  but the frontend should handle this — e.g. show "model could not produce a
  clear answer" rather than crashing or silently defaulting to one option).
- Do **not** attempt to salvage more information out of `raw_text` beyond
  this regex — the paper's own benchmark (see §7) explicitly tracks how often
  models fail to produce an extractable answer ("IF" = instruction-following
  column in the benchmark tables) as a first-class failure mode, not
  something to paper over with fuzzier parsing.

---

## 6. Saved Artifacts Produced by Training (what the frontend/backend loads)

Each epoch's checkpoint directory (`CONFIG["save_dir"]/epoch{N}/`) contains:

```
epoch{N}/
├── lora_adapter/          # output of llm.save_pretrained(...) — a PEFT adapter, NOT full model weights
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json / tokenizer_config.json / vocab files
│   └── special_tokens_map.json   # includes the added <S1>/<S2> tokens
└── projector.pt           # torch.save(projector.state_dict(), ...) — VisionProjector weights only
```

To reconstruct a working model at inference time you must:
1. Load `Qwen/Qwen2.5-0.5B-Instruct` base weights.
2. Load the tokenizer **from `lora_adapter/`** (not the base repo) — it
   already has `<S1>`/`<S2>` added and `resize_token_embeddings` applied to
   match.
3. Call `llm.resize_token_embeddings(len(tokenizer))` on the base model
   **before** attaching the adapter, so embedding matrix sizes match.
4. Attach the LoRA adapter (`PeftModel.from_pretrained(base_llm,
   "epoch{N}/lora_adapter")`).
5. Re-instantiate `VisionProjector(feat_dim=2048, hidden_dim=1024,
   llm_hidden=<llm.config.hidden_size>)` and `load_state_dict` from
   `projector.pt`.
6. Both LoRA-wrapped LLM and projector should be set to `.eval()` for
   inference.

There is no single "final" checkpoint by default — training saves one
directory **per epoch**; pick the epoch directory with the best combined
test accuracy from the training logs (or re-run the final per-epoch eval
cell to compare).

---

## 7. Reference Numbers (for setting frontend/UX expectations)

From the BigEarthNet.txt paper's own benchmark (§4.1, Table 2/3/4), *general*
off-the-shelf VLMs (GPT-5.2, Qwen3-VL, GeoChat, EarthMind, etc., evaluated
zero-shot on this same task family) score in these ranges — useful context
for what "good" performance looks like on this task before/after fine-tuning:

| | Binary VQA accuracy | MCQ accuracy |
|---|---|---|
| Best RS-specialist VLM (zero-shot) | 58.4% | 35.3% |
| Best general CV VLM (zero-shot) | 62.0% | 37.6% |
| Fine-tuned on BigEarthNet.txt (RS-InternVL, paper's own model) | 73.3% | 51.5% |

This project's model is a *much smaller* (0.5B LLM, single pooled feature
vector per sensor instead of patch-grid tokens) and *more narrowly trained*
system than RS-InternVL, so treat these as rough orientation, not a
guaranteed target — actual accuracy should be read from this project's own
`print_epoch_qa_eval` logs (10 random binary + 10 random mcq test questions,
sampled fresh per epoch) and the final combined test-set accuracy
(`evaluate(..., n_samples=...)` over up to 300 test rows).

---

## 8. Things the Frontend Must NOT Assume

- **No confidence score exists.** Generation is greedy/deterministic; there
  is no softmax-over-answer-options probability to surface as "confidence."
  If a confidence-style UI element is wanted, it would need new work (e.g.
  comparing the logprob of the generated answer token), not something this
  checkpoint currently exposes.
- **No support for open-ended/free-text answers** — any question that isn't
  a clean yes/no or a 4-option MCQ with embedded choices is out of scope for
  this model (route those to the separate VQA model).
- **No bounding boxes / localization output** — that's the separate Object
  Detection model.
- **The two 2048-d feature vectors are the only visual input.** There is no
  path in this architecture for feeding raw image pixels directly at
  inference — new imagery must go through the same (external, frozen)
  feature-extraction step used to build `s1_features.npy`/`s2_features.npy`
  before this model can be queried on it.
- **`qtype` must be supplied alongside the question** at inference time
  purely for answer parsing purposes (it does not change the prompt or the
  forward pass) — the frontend/caller is responsible for knowing which kind
  of question it's sending (e.g. because the UI itself presented either a
  yes/no toggle or a 4-option picker to the end user).

---

## 9. Reference

Herzog, J.-L., Adler, M.J., Hackel, L., Shu, Y., Zavras, A., Papoutsis, I.,
Rota, P., Demir, B. *BigEarthNet.txt: A Large-Scale Multi-Sensor Image-Text
Dataset and Benchmark for Earth Observation.* arXiv:2603.29630 (2026).
https://txt.bigearth.net
