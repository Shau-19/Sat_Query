# Notebook Audit — Hail_Mary_Final backend-readiness review

Scope: `e:\SatQuery\Hail_Mary_Final\Hail_Mary\` only (4 notebooks + associated weight files). Read-only, static analysis of notebook JSON (code cells only). No cells executed, no weights loaded into a running model.

---

## 1. Bi-Temporal - CDVQA (`bi_temporal.ipynb` + `latest_checkpoint.pth`)

### pip installs (verbatim)
```
!pip install sentence-transformers
```
Also: `!apt-get install -y unrar` (system package, not pip).

### Imports actually used
```python
from google.colab import drive
import os, json, glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models          # `models` imported but CDVQABaseline itself is never defined in this notebook (see below)
from PIL import Image
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
```

### Model architecture actually used — NOT an LLM at all
**Critical finding: this notebook does NOT define `CDVQABaseline` anywhere in its own cells.** It is instantiated and trained (`model = CDVQABaseline(text_dim=384, num_classes=19).to(device)`) but the class body never appears in the extracted code cells. The only external code source pulled in is `!git clone https://github.com/YZHJessica/CDVQA.git` (cell 3), and there is no `sys.path.append`, `import`, or `from CDVQA import ...` anywhere afterward tying that clone to `CDVQABaseline`. Either the class was defined in a cell that was deleted/not saved, or it was defined interactively and never captured in the notebook's persisted source — in the artifact actually present in this repo, **`CDVQABaseline`'s class definition is missing**.

However, the **checkpoint file itself** (`latest_checkpoint.pth`) was inspected directly (structure only, not loaded into a model) and fully reveals the architecture that was actually trained:

- `checkpoint['model_state']` has 329 tensor entries, structured as:
  - **`backbone.*`** (318 keys): a standard **torchvision ResNet50** state dict (conv1/bn1 stem, then layer1–layer4 as `backbone.4`../`backbone.7`.. bottleneck blocks with conv1/bn1/conv2/bn2/conv3/bn3 + downsample). This is one shared-weight CNN applied to both temporal images (confirmed by dataset code passing `img_t1`, `img_t2` — both go through the same `model(img_t1, img_t2, text_features)` call).
  - **`cem.*`** (6 keys): a "change exploration module" — `cem.theta` (scalar), `cem.fq` (Conv2d 2048→2048, 1x1), `cel.fk` (Conv2d 2048→2048, 1x1), `cem.fc` (Conv2d 2048→1, 1x1). This is a self-attention-style cross-temporal fusion block (query/key convs + a learned scale `theta` + a 1-channel gating/output conv) applied to the two ResNet50 feature maps to produce a fused change representation.
  - **`classifier.*`** (4 keys): `classifier.0` = Linear(4480 → 256), `classifier.3` = Linear(256 → 19). Input dim 4480 = 2048 (t1 pooled feat) + 2048 (t2 pooled feat, or the cem-fused feature) + 384 (sentence-transformer question embedding). Output dim 19 matches the 19-way `valid_answers` classification list defined in `CDVQADataset` (yes/no, land-cover percentage buckets, class names).
  - Also present: `optimizer_state` (Adam), `scaler_state` (AMP GradScaler), `epoch: 2`, `loss: 0.722`.

- **This is a classic Siamese-CNN + cross-attention change-detection VQA classifier — a closed-set 19-way classification head, not a generative model, not Qwen, no LoRA, no PEFT adapter of any kind.** Text is handled via a **frozen `sentence-transformers` `all-MiniLM-L6-v2`** encoder (384-dim), pre-computed once into a `text_cache` dict keyed by question string — not trained, not related to Qwen's tokenizer/embedding space at all.

**This directly contradicts the assumption that bi-temporal shares the Qwen2.5-0.5B + LoRA pipeline.** It is an architecturally separate, closed-vocabulary classifier. Any FastAPI backend will need a distinct code path for this task: load a `torchvision.models.resnet50` backbone (shared weights across two images) + a custom `cem` attention module + a small classifier head + a frozen `SentenceTransformer('all-MiniLM-L6-v2')`, and produce a prediction from a **fixed 19-class label set**, not free-form generation.

### Input / output format
- Input: two RGB images (t1, t2, resized 256x256, ImageNet-normalized) + a raw question string.
- Output: an index into a hardcoded 19-class list: `["no","yes","0%-10%","0","NVG surface","buildings","low vegetation","10%-20%","trees","20%-30%","water","80%-90%","30%-40%","90%-100%","70%-80%","40%-50%","60%-70%","50%-60%","playgrounds"]`. No structured JSON, no bounding box, no free text generation — argmax over a fixed logit vector.

### Precomputed vs. live inference
- **Live CNN forward pass**: YES for images — `ResNet50` runs directly on raw PNG images loaded via PIL (`Image.open(...).convert("RGB")`) at training/eval time; no precomputed image features here (unlike the other 3 notebooks).
- **Text**: precomputed once per unique question string into a `text_cache` (SentenceTransformer forward pass done in bulk up front, not per-sample at inference), but the encoder itself is trivially cheap to run live (it's just MiniLM) so this is a non-issue for a backend — you'd just call the encoder per incoming question instead of batch pre-caching.

### Python version hints
No 3.10+-only syntax observed (no `match`, no `X | None` type hints, no walrus-heavy usage beyond basics). Plain f-strings, standard `Dataset`/`DataLoader` idioms. Compatible with Python 3.9–3.12+; nothing blocks 3.1x.

### GPU/CUDA assumptions
- `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` — manual device placement, no `device_map="auto"`, no multi-GPU logic.
- Mixed precision via `torch.cuda.amp.autocast` + `GradScaler` (training only; note `torch.cuda.amp.autocast` is the **legacy** API — newer code should use `torch.autocast(device_type=...)`, which the eval cell (`evaluate_ground_truth_vs_predicted`) already does correctly).
- No explicit dtype cast (`float32` throughout; no bf16/fp16 for the CNN itself, only inside autocast context during training).
- Colab-specific code: `from google.colab import drive; drive.mount('/content/Drive')`; hardcoded paths `/content/second_dataset`, `/content/CDVQA`, `/content/Drive/MyDrive/satquery_ai/second_dataset.zip`, `/content/Drive/MyDrive/CDVQA_Weights/latest_checkpoint.pth`. All need to become configurable local paths.

### Custom classes/functions to extract
- `CDVQADataset` (fully defined, cell 6) — reusable as-is minus Colab paths.
- `CDVQABaseline` — **class body is absent from this notebook's saved source.** This must be recovered from elsewhere (the cloned `CDVQA` GitHub repo's own source, or re-derived from the checkpoint's key structure documented above) before any backend inference code can be written for this task. Flag this as a blocking gap.
- `train_model()`, `evaluate_ground_truth_vs_predicted()`, `evaluate_ratio_bins()` — training/eval-only, not needed for inference backend.

---

## 2. Bin_MCQ - BigEarth (`QA_BIGEARTH_FULL(bin_mcq).ipynb`)

### pip installs (verbatim)
```
!pip install -q -U transformers accelerate peft bitsandbytes sentencepiece
!pip uninstall -y torchao -q
```

### Imports actually used
```python
from google.colab import drive
from google.colab import files
import os, re, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from pathlib import Path
```
Note: `bitsandbytes` is installed and imported (`BitsAndBytesConfig`), but `CONFIG["use_4bit"] = False`, so quantization is never actually engaged in this run — it's a toggle, not a hard dependency for inference as currently configured.

### Model architecture actually used
- Base LLM: `Qwen/Qwen2.5-0.5B-Instruct` via `AutoModelForCausalLM`, `torch_dtype=bfloat16` (if CUDA) else `float32`, `device_map="auto"`.
- Tokenizer: `AutoTokenizer.from_pretrained`, pad_token = eos_token if unset, plus `add_special_tokens({"additional_special_tokens": ["<S1>", "<S2>"]})` **before** `llm.resize_token_embeddings(len(tokenizer))`, then LoRA applied (`get_peft_model`) — same order/pattern as the caption inference notebook already reviewed.
- LoRA config: r=16, alpha=32, dropout=0.05, target_modules = `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`, task_type=CAUSAL_LM. **Verified identical** (as a set) in `Bin_MCQ - BigEarth/model_weights/lora_adapter/adapter_config.json` and `VQA_Captioning - BigEarth/modelweights/lora_adapter/adapter_config.json` — both also show `peft_version: "0.20.0"`, `base_model_name_or_path: "Qwen/Qwen2.5-0.5B-Instruct"`, `modules_to_save: null`, `bias: "none"`. **Confirmed reconciled** with the caption notebook's already-known config.
- `VisionProjector` class: **structurally identical** to the one in the caption inference notebook — `s1_proj`/`s2_proj` each `Linear(feat_dim, hidden_dim) → GELU → Linear(hidden_dim, llm_hidden)`, then a **shared** `LayerNorm(llm_hidden)` applied to both projected tokens inside `forward`. Verified via direct load of `Bin_MCQ - BigEarth/model_weights/projector.pt`: `s1_proj.0.weight (1024,2048)`, `s1_proj.2.weight (896,1024)`, `s2_proj.0.weight (1024,2048)`, `s2_proj.2.weight (896,1024)`, `ln.weight (896,)` — confirms `feat_dim=2048`, `projector_hidden=1024`, `llm_hidden=896` (Qwen2.5-0.5B's hidden size), all float32. **Byte-for-byte identical layer shapes** to `VQA_Captioning - BigEarth/modelweights/projector.pt`.
- Special-token splicing and generation pattern also identical to the caption notebook: `<S1>`/`<S2>` tokens' embedding positions replaced with projected vectors inside `inputs_embeds`, then `model.generate(inputs_embeds=..., attention_mask=...)`, decode with `skip_special_tokens=True` (no prompt slicing needed, generate-from-embeds returns only new tokens).

### Input / output format
- System prompt (distinct from the captioning one, must be reconciled at serving time — **do not reuse the captioning system prompt for this task**):
  > "You are a remote-sensing vision-language assistant. You are given the fused Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite image patch, marked below by the `<S1>` and `<S2>` tokens. Answer the question about the image. If the question is a yes/no question, answer with exactly one word: 'yes' or 'no'. If the question is multiple-choice, answer with exactly one letter: 'a', 'b', 'c', or 'd'."
- Prompt template: `f"{SYSTEM_PROMPT}\n<S1><S2>\nQuestion: {query_text}\nAnswer:"`
- Output: free-generated text, then regex-normalized — `\b(yes|no)\b` for binary, `\b([abcd])\b` for MCQ (`normalize_answer()`, cell 12). Output is plain text at the model level; the **letter/yes-no extraction is a post-processing regex**, not a constrained decode.

### Precomputed vs. live inference
**Precomputed only.** `s1_feats`/`s2_feats` loaded via `np.memmap(..., dtype="float32", shape=(TOTAL_PATCHES=480038, FEAT_DIM=2048))` from `/content/drive/MyDrive/satquery_ai/s1_outputs/s1_features.npy` and `s2_outputs/s2_features.npy`, keyed by `patch_id`. **No live ResNet50 (or any CNN) forward pass anywhere in this notebook.** Confirms the same nuance already known from the caption-inference notebook, now also holding for Bin_MCQ.

### Python version hints
No 3.10+-only syntax. Dict-based CONFIG, f-strings, standard typing (`text_dim: int` etc. via plain annotations, no `|` unions, no `Optional[]` even). Compatible with 3.1x.

### GPU/CUDA assumptions
- `compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32`; `device_map="auto"`; projector explicitly `.to(DEVICE)` where `DEVICE = next(llm.parameters()).device`. No multi-GPU-specific logic (device_map="auto" would shard across multiple GPUs if present, but nothing else assumes >1 GPU).
- Colab-specific: `from google.colab import drive; drive.mount('/content/drive')`, `from google.colab import files` (unused — commented-out upload block). Hardcoded paths: `/content/drive/MyDrive/satquery_ai/BigEarth_BIN_MCQ.parquet`, `/content/drive/MyDrive/satquery_ai/s1_outputs/...`, `/content/drive/MyDrive/satquery_ai/s2_outputs/...`, `/content/checkpoints`.

### Custom classes/functions to extract
- `build_prompt()`, `QASFTDataset`, `VisionProjector` (identical to caption notebook — good candidate for a single shared `vision_projector.py` module), `forward_with_visual_tokens()` (training-only, not needed for inference), `normalize_answer()`, `generate_answer()` (inference-relevant, nearly identical to caption notebook's `generate_caption()` minus the post-processing).

---

## 3. Object_Detection - BigEarth (`OBJECT_DETECTION_BIGEARTH_FULL.ipynb`)

### pip installs (verbatim)
```
!pip install -q -U transformers accelerate peft bitsandbytes sentencepiece
!pip uninstall -y torchao -q
```
Identical to Bin_MCQ's install line.

### Imports actually used
```python
from google.colab import files
import os, re, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import matplotlib.pyplot as plt
import matplotlib.patches as patches
```
Note: **no `from google.colab import drive` / `drive.mount()` call anywhere in this notebook** — it reads straight from `/content/...` paths, implying data was uploaded directly to the Colab VM rather than mounted from Drive (or this cell was stripped). Only `google.colab.files` is imported (and unused, same commented-out upload block pattern as the other two).

### Model architecture actually used — same Qwen+LoRA+Projector pattern, NOT a separate detector
**Important finding: Object Detection is NOT YOLO, DETR, or any dedicated grounding model.** It uses the exact same base LLM (`Qwen/Qwen2.5-0.5B-Instruct`), same LoRA config (r=16, alpha=32, dropout=0.05, same target_modules), and the same `VisionProjector` class (identical code, `feat_dim=2048`, `projector_hidden=1024`) as Bin_MCQ and VQA_Captioning. The "detection" is really the LLM emitting a **bounding-box coordinate string as text**, then parsed with a regex.

- **No `adapter_config.json` / `lora_adapter/` / `projector.pt` weight files are shipped for this task** in the folder listing — only the notebook itself exists under `Object_Detection - BigEarth\`. If a trained checkpoint exists it wasn't saved into this project folder; the notebook only shows it saving to `/content/checkpoints/epoch{N}/` (Colab-ephemeral), never zipping/downloading the result (unlike the VQA notebook, which does `!zip ... Best_VQA.zip` and `files.download(...)`). **This means there is currently no persisted object-detection checkpoint to load for a backend** — only the training recipe is preserved.

### Input / output format
- System prompt: "...Answer the object detection query with a bounding box in the exact format `[x1 y1, x2 y2]`, where all coordinates are normalized to the range `[0, 1]`."
- Prompt template: `f"{SYSTEM_PROMPT}\n<S1><S2>\nQuery: {query_text}\nAnswer:"`
- Output: plain generated text, parsed via `BBOX_RE = re.compile(r"\[?\s*([\d.]+)\s+([\d.]+)\s*,\s*([\d.]+)\s+([\d.]+)\s*\]?")` into `(x1, y1, x2, y2)` — **normalized [0,1] coordinates**, top-left/bottom-right convention (confirmed by `plot_bbox_comparison`'s inverted y-axis matching "image convention" with (0,0) top-left). No pixel-space output, no COCO-style `[x,y,w,h]` — this is `[x1,y1,x2,y2]` normalized corner format. IoU is computed directly in this normalized space (`compute_iou()`).

### Precomputed vs. live inference
**Precomputed only**, same pattern as Bin_MCQ but loaded plainly (not memmap'd via a hardcoded `TOTAL_PATCHES`/`FEAT_DIM` shape reconstruction — uses `np.load(..., mmap_mode="r")` directly on `.npy` files with their own embedded shape header): `s1_features.npy`/`s2_features.npy` + `s1_patch_ids.npy`/`s2_patch_ids.npy`, joined against `only_bboxes_subset.csv` (plain CSV via `pd.read_csv`, unlike the other two which use `.parquet`). No live CNN/ViT forward pass on raw images anywhere.

### Python version hints
Same style as the others — no 3.10+ syntax gates. Fine for 3.1x.

### GPU/CUDA assumptions
Same as Bin_MCQ: `bfloat16`/`float32` compute dtype branch on `torch.cuda.is_available()`, `device_map="auto"`, manual `.to(DEVICE)` for the projector. No multi-GPU-specific code, no explicit Drive mount (paths assume files already present at `/content/*.npy` and `/content/only_bboxes_subset.csv` — must become configurable local paths regardless).

### Custom classes/functions to extract
- `BBoxSFTDataset`, `VisionProjector` (identical to the other two — same shared-module candidate), `parse_bbox()`, `compute_iou()`, `generate_bbox()` (inference-relevant), `plot_bbox_comparison()` (visualization-only, not needed in a backend but useful for a debug/test endpoint).

---

## 4. VQA_Captioning - BigEarth (`QA_BIGEARTH_FULL(VQA).ipynb`) — training counterpart to `satquery_caption_inference.ipynb`

### pip installs (verbatim)
```
!pip install -q -U transformers accelerate peft bitsandbytes sentencepiece
!pip uninstall -y torchao -q
```
Identical to the other two BigEarth notebooks. (Recall the already-reviewed `satquery_caption_inference.ipynb` used `pip install -q -U transformers accelerate peft sentencepiece` — **no `bitsandbytes`**, since that inference-only notebook never needed quantization support. Not a conflict, just a narrower subset consistent with inference-only usage.)

### Imports actually used
```python
from google.colab import drive
from google.colab import files
import os, re, json, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from collections import Counter
import math
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from pathlib import Path
import shutil
```
`math` and `Counter` are used for the hand-rolled BLEU-4/ROUGE-L/token-F1 caption metrics (no `nltk`/`evaluate` dependency — confirmed self-contained, matches the notebook's own comment that neither is on the Colab allow-list).

### Model architecture actually used
Same base as all three others: `Qwen/Qwen2.5-0.5B-Instruct`, same LoRA config, same `VisionProjector` (feat_dim=2048, hidden=1024). This is the **training notebook** whose output (`modelweights/lora_adapter/`, `modelweights/projector.pt`) is what the already-reviewed `satquery_caption_inference.ipynb` loads for inference — confirmed consistent: same system prompt text (byte-identical), same prompt template (`<S1><S2>\nInstruction: {instruction}\nCaption:`), same special-token-splice + `generate(inputs_embeds=...)` pattern, same "no prompt slicing needed" comment.

`adapter_config.json` for this task (`VQA_Captioning - BigEarth/modelweights/lora_adapter/adapter_config.json`) verified: peft 0.20.0, r=16, alpha=32, dropout=0.05, same 7 target_modules, `base_model_name_or_path: "Qwen/Qwen2.5-0.5B-Instruct"`, `modules_to_save: null` — **identical to Bin_MCQ's adapter_config.json** (both files match field-for-field aside from target_modules list ordering, which is a set so order is immaterial for `peft` loading).

`projector.pt` verified identical tensor shapes to Bin_MCQ's (see section 2) — both are drop-in-compatible `VisionProjector(2048, 1024, 896)` state dicts.

### Input / output format
- Same fused-S1/S2-token mechanism. Output: **free-form caption text**, post-processed with `text.strip().split("\n")[0].strip()` (keep first line only) and `no_repeat_ngram_size=4` in generation config to avoid greedy-decoding repetition loops ("forest forest forest").
- Evaluation is via custom BLEU-4/ROUGE-L/token-F1 (not exact-match accuracy, since free text).
- **This notebook trains ONLY on `type == "captioning"` rows** (explicitly filtered, cell comment warns "Do NOT also filter to 'captioning' here -- the two sets are disjoint" — meaning the underlying parquet ALSO contains binary/mcq rows for a differently-named CSV, consistent with Bin_MCQ's separate parquet). Despite the folder name "VQA_Captioning," **this particular notebook only implements the captioning half**; the "VQA" (binary/mcq) half for this same BigEarthNet split lives in the separate `Bin_MCQ - BigEarth` notebook/folder. No general open-ended VQA (free-text question answering beyond binary/mcq/captioning) is implemented anywhere in the 4 notebooks.

### Precomputed vs. live inference
**Precomputed only.** Same memmap pattern as Bin_MCQ: `TOTAL_PATCHES=480038`, `FEAT_DIM=2048`, loaded from `{BASE}/s1_outputs/s1_features.npy` / `s2_outputs/s2_features.npy` where `BASE = "/content/drive/MyDrive/Projects/satquery_ai"` (note: **different Drive subpath than Bin_MCQ's `/content/drive/MyDrive/satquery_ai/...`** — an inconsistent path convention across notebooks that must be reconciled into one local config). No live CNN/ViT forward pass on raw images. This matches what was already established from the inference notebook review.

### Python version hints
No 3.10+-only syntax. Fine for 3.1x.

### GPU/CUDA assumptions
Same bfloat16/float32 branch + `device_map="auto"` pattern as the other two training notebooks. Colab-specific: `drive.mount('/content/drive')`, hardcoded `/content/drive/MyDrive/Projects/satquery_ai/...`, `/content/checkpoints`, plus at the end: `!zip -r Best_VQA.zip /content/checkpoints/epoch2` and `shutil.make_archive(...) + files.download(...)` — both Colab-only artifact-export mechanisms, not needed in a backend (weights are already extracted into `modelweights/`).

### Custom classes/functions to extract
- `CaptionSFTDataset`, `VisionProjector` (identical, third copy), `token_f1()`/`rouge_l()`/`bleu4()`/`caption_metrics()` (useful if the backend wants to self-report caption quality, otherwise optional), `generate_caption()` (already known from the inference notebook, confirmed identical logic here).

---

## Cross-Notebook Conflicts & Consolidated Requirements

### Reconciled pip install list
All four training-adjacent notebooks (Bin_MCQ, Object_Detection, VQA_Captioning) use the **same install line**:
```
pip install -q -U transformers accelerate peft bitsandbytes sentencepiece
```
The already-reviewed caption **inference** notebook used a narrower line (no `bitsandbytes`):
```
pip install -q -U transformers accelerate peft sentencepiece
```
**No version conflicts detected** — none of the notebooks pin exact versions (all use `-U`, i.e. "latest available at run time"), so there's no cross-notebook pin mismatch to reconcile, but this also means **the exact transformers/peft/accelerate versions actually used during training were never recorded** except indirectly via `adapter_config.json`'s `"peft_version": "0.20.0"`. Recommended consolidated requirements for the FastAPI backend:
```
transformers>=4.x   # pin to whatever version supports Qwen2.5 (>=4.46 recommended) — verify exact compatible version against peft 0.20.0's release date
accelerate
peft==0.20.0         # match training-time version exactly; adapter_config.json format can change across peft versions
sentencepiece
bitsandbytes          # OPTIONAL — only needed if 4-bit quantization is turned on; every notebook trained with use_4bit=False, so bitsandbytes is not load-bearing for inference and can be dropped unless you intend to quantize
torch                 # with CUDA build matching local GPU
torchvision           # needed ONLY for the Bi-Temporal task (ResNet50 backbone) and image transforms
sentence-transformers # needed ONLY for the Bi-Temporal task (text encoder, all-MiniLM-L6-v2)
numpy
pandas
scikit-learn           # only used in Bi-Temporal's evaluation cells (classification_report, confusion_matrix) — optional for a pure inference backend
matplotlib             # visualization only (bbox plotting, confusion matrix heatmap) — optional for a pure inference backend, useful for a debug endpoint
tqdm
pyarrow (or fastparquet) # required by pandas to read the .parquet files used in Bin_MCQ / VQA_Captioning
```
One explicit flag: `!pip uninstall -y torchao -q` appears in Bin_MCQ, Object_Detection, and VQA_Captioning (but not the caption-inference notebook or Bi-Temporal). This suggests `torchao` being present caused a conflict (likely with a specific `transformers`/`bitsandbytes` combination on Colab's preinstalled image) — worth avoiding `torchao` in the backend's environment entirely, or at least testing for the same conflict if it gets pulled in transitively.

### Colab-specific / hardcoded paths that must become configurable
| Notebook | Path | Purpose |
|---|---|---|
| Bi-Temporal | `/content/Drive` (mount point), `/content/second_dataset`, `/content/CDVQA`, `/content/Drive/MyDrive/satquery_ai/second_dataset.zip`, `/content/Drive/MyDrive/CDVQA_Weights/latest_checkpoint.pth` | dataset + checkpoint |
| Bin_MCQ | `/content/drive` (mount point), `/content/drive/MyDrive/satquery_ai/BigEarth_BIN_MCQ.parquet`, `/content/drive/MyDrive/satquery_ai/s1_outputs/{s1_features.npy,s1_patch_ids.npy}`, `/content/drive/MyDrive/satquery_ai/s2_outputs/{s2_features.npy,s2_patch_ids.npy}`, `/content/checkpoints` | QA parquet + features + checkpoints |
| Object_Detection | `/content/s1_features.npy`, `/content/s1_patch_ids.npy`, `/content/s2_features.npy`, `/content/s2_patch_ids.npy`, `/content/only_bboxes_subset.csv`, `/content/checkpoints` (no Drive mount cell present) | bbox CSV + features |
| VQA_Captioning | `/content/drive` (mount point), `/content/drive/MyDrive/Projects/satquery_ai/s1_outputs/...`, `.../s2_outputs/...`, `/content/BigEarthNet.txt.parquet`, `/content/checkpoints` | captioning parquet + features |

Note the **inconsistent Drive subpath convention**: Bin_MCQ uses `MyDrive/satquery_ai/...` while VQA_Captioning uses `MyDrive/Projects/satquery_ai/...` — these are two different feature-array copies (or at least two different paths to what should be the same BigEarthNet S1/S2 feature set) and should be unified to one path in local deployment, with a sanity check that `TOTAL_PATCHES=480038` / `FEAT_DIM=2048` and patch-id ordering actually match between whatever files get consolidated.

Also: `from google.colab import drive` / `files` calls and `!apt-get`, `!unzip`, `!unrar`, `!zip`, `files.download(...)` shell/Colab-only invocations across all four notebooks need to be stripped entirely for a local venv.

### Architecture assumption confirmation / contradiction

**(a) All VQA-family tasks share ONE Qwen2.5-0.5B base + swappable LoRA adapters — CONFIRMED**, and now confirmed across three notebooks (Bin_MCQ, Object_Detection, VQA_Captioning), not just the two originally checked. All three use `Qwen/Qwen2.5-0.5B-Instruct`, identical LoRA hyperparameters (r=16, alpha=32, dropout=0.05, same 7 target_modules, task_type=CAUSAL_LM), and the adapter_config.json files for Bin_MCQ and VQA_Captioning are field-for-field identical (peft 0.20.0, modules_to_save=null). **Caveat**: Object_Detection has no shipped `adapter_config.json`/weights in this project folder at all — only training code exists, so its LoRA adapter (if trained) was never saved into `Hail_Mary_Final`. Treat object detection as "recipe only, no trained checkpoint present" until such a checkpoint is located or retrained.

**(b) Bi-temporal also runs through this same shared LLM — CONTRADICTED.** `latest_checkpoint.pth`'s state dict is unambiguously a ResNet50 CNN backbone + a custom cross-temporal attention fusion module (`cem`) + a small 19-way linear classifier head, fused with a frozen `sentence-transformers` MiniLM text embedding (384-dim) — there is no Qwen, no LoRA, no PEFT, no token embedding table, no `VisionProjector`-shaped weights anywhere in this checkpoint. Bi-temporal is a **closed-set classification model**, architecturally unrelated to the shared Qwen+LoRA+projector stack used by the other three tasks. It needs its own separate inference code path in the backend: a ResNet50 + custom attention head + MiniLM sentence encoder, outputting one of 19 fixed labels — not a `model.generate()` call at all. Additionally, the notebook's own source for the `CDVQABaseline` class definition is missing from the saved notebook cells; only the checkpoint's tensor shapes let us reverse-engineer the architecture (documented in full in section 1 above). If a working PyTorch class isn't recovered from elsewhere, this checkpoint cannot currently be loaded by any code proven to exist in this project folder — the `class CDVQABaseline(nn.Module): ...` definition must be re-authored to match the exact tensor shapes and submodule names (`backbone.*`, `cem.theta/fq/fk/fc`, `classifier.0/3`) before `load_state_dict` will succeed.

**(c) Vision features are precomputed offline rather than extracted live at inference time — CONFIRMED for Bin_MCQ, Object_Detection, and VQA_Captioning.** All three load `s1_features.npy`/`s2_features.npy` (2048-dim, ResNet50-pooled-output convention per FEAT_DIM=2048) via `np.memmap` or `np.load(mmap_mode="r")`, keyed by `patch_id`. No live ResNet50/CNN/ViT forward pass on raw images appears in any of these three notebooks — this holds across the whole VQA-family stack, not just captioning. **Not confirmed for Bi-Temporal**, which is the outlier: it runs ResNet50 live on raw PNG images at both train and eval time (no precomputed features involved at all for that task). So "features are always precomputed" is true for 3 of 4 tasks but false for bi-temporal.

**(d) The S1/S2 projector fuses both modalities per call rather than doing mutually-exclusive band routing — CONFIRMED, and now verified identically across all three Qwen-based tasks (Bin_MCQ, Object_Detection, VQA_Captioning), not just captioning.** The `VisionProjector` class source is byte-identical in all three training notebooks: two independent `s1_proj`/`s2_proj` `Linear→GELU→Linear` heads, sharing one `LayerNorm`, both always computed and both always spliced into their respective `<S1>`/`<S2>` positions every forward/generate call — there is no conditional branch anywhere that would route only one modality through. `projector.pt` tensor shapes were independently verified identical between Bin_MCQ and VQA_Captioning (`s1_proj.0.weight (1024,2048)`, `s2_proj.0.weight (1024,2048)`, `ln.weight (896,)`), confirming both shipped checkpoints are drop-in compatible with one shared `VisionProjector(feat_dim=2048, hidden_dim=1024, llm_hidden=896)` module definition.

### Summary of blocking / high-priority gaps for backend construction
1. **Bi-Temporal's `CDVQABaseline` class definition is missing from the notebook** — must be reconstructed from the checkpoint's tensor shapes (documented above) before that model can be loaded at all.
2. **Object_Detection has no trained/shipped adapter or projector weights in this folder** — only the training notebook exists; a working object-detection inference endpoint has nothing to load yet.
3. **Inconsistent Google Drive base paths** between Bin_MCQ (`MyDrive/satquery_ai/`) and VQA_Captioning (`MyDrive/Projects/satquery_ai/`) for what should be the same underlying S1/S2 feature arrays — reconcile to one local path and verify the two are actually the same data (same `TOTAL_PATCHES`, same patch-id ordering) before consolidating.
4. **`modules_to_save: null`** in both verified `adapter_config.json` files means the resized `<S1>`/`<S2>` token embedding rows are NOT tracked by PEFT's own adapter-saving mechanism — the caption inference notebook's known workaround (resize embeddings, then load adapter, relying on the base model's embedding matrix already being resized to the right vocab size before adapter application) must be replicated exactly for Bin_MCQ and Object_Detection too, since the same `modules_to_save: null` gap applies to them.
5. **`bitsandbytes`** is installed everywhere but never actually engaged (`use_4bit: False` in every CONFIG) — safe to drop from the runtime dependency set unless quantization is desired for the local GPU deployment.
