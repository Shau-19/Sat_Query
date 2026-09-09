import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

NEG = -1e4
PROJ_DIM = 512
FEAT_DIM = 2048
TEXT_DIM = 896

VALID_ANSWERS = [
    "no", "yes", "nvg-surface", "0", "0-to-10", "buildings", "low-vegetation",
    "trees", "10-to-20", "water", "80-to-90", "20-to-30", "90-to-100",
    "70-to-80", "30-to-40", "60-to-70", "40-to-50", "playgrounds", "50-to-60",
]
ANS_TO_IDX = {a: i for i, a in enumerate(VALID_ANSWERS)}
NUM_CLASSES = len(VALID_ANSWERS)

TYPES = [
    "change_or_not", "change_ratio", "change_ratio_types", "change_to_what",
    "decrease_or_not", "increase_or_not", "largest_change", "smallest_change",
]
TYPE_TO_IDX = {t: i for i, t in enumerate(TYPES)}

_TYPE_ANSWERS = {
    "change_or_not": ["no", "yes"],
    "change_ratio": ["0", "0-to-10", "10-to-20", "80-to-90", "20-to-30", "90-to-100",
                      "70-to-80", "30-to-40", "60-to-70", "40-to-50", "50-to-60"],
    "change_ratio_types": ["0", "0-to-10", "10-to-20", "20-to-30", "70-to-80",
                            "30-to-40", "60-to-70", "40-to-50", "50-to-60"],
    "change_to_what": ["nvg-surface", "buildings", "low-vegetation", "trees",
                        "water", "playgrounds"],
    "decrease_or_not": ["no", "yes"],
    "increase_or_not": ["no", "yes"],
    "largest_change": ["nvg-surface", "buildings", "low-vegetation", "trees",
                        "water", "playgrounds"],
    "smallest_change": ["nvg-surface", "buildings", "low-vegetation", "trees",
                         "water", "playgrounds"],
}
TYPE_COLS = [
    torch.tensor(sorted(ANS_TO_IDX[a] for a in _TYPE_ANSWERS[t]), dtype=torch.long)
    for t in TYPES
]


class CDVQAModel(nn.Module):
    def __init__(self, proj_dim=PROJ_DIM, text_dim=TEXT_DIM):
        super().__init__()
        self.text_dim = text_dim
        self.feat_dim = FEAT_DIM
        self.proj_dim = proj_dim

        self.text_norm = nn.LayerNorm(self.text_dim)
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(inplace=True)
        )
        self.visual_proj = nn.Sequential(
            nn.Linear(self.feat_dim * 3, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(inplace=True)
        )

        self.spatial_proj = nn.Conv2d(self.feat_dim * 3, proj_dim, 1)
        self.attn_norm = nn.LayerNorm(proj_dim)
        fused = proj_dim * 4

        self.trunk = nn.Sequential(
            nn.Linear(fused, 512), nn.LayerNorm(512), nn.ReLU(inplace=True), nn.Dropout(0.4)
        )

        self.heads = nn.ModuleList([nn.Linear(512, len(c)) for c in TYPE_COLS])
        for i, c in enumerate(TYPE_COLS):
            self.register_buffer(f"cols_{i}", c, persistent=False)

    def forward_from_feature_maps(self, f1: torch.Tensor, f2: torch.Tensor,
                                   qfeat: torch.Tensor, type_ids: torch.Tensor) -> torch.Tensor:
        # f1/f2 are real unpooled Siamese-ResNet50 feature maps, shape (batch, 2048, H, W).
        # ResNet50 pipeline (bypassed here): raw before/after image -> Siamese ResNet50 backbone
        # (shared weights) -> unpooled (2048, H, W) feature map per image. This method skips
        # self.backbone entirely and takes f1/f2 as already-computed inputs — see
        # extract_resnet_features() below for the real, unwired live-ResNet50 path.
        q = self.text_proj(self.text_norm(qfeat))

        p1 = f1.mean(dim=(2, 3))
        p2 = f2.mean(dim=(2, 3))
        v = self.visual_proj(torch.cat([p1, p2, (p1 - p2).abs()], dim=1))

        fmap_input = torch.cat([f1, f2, (f1 - f2).abs()], dim=1)
        fmap = self.spatial_proj(fmap_input)
        fmap = fmap.flatten(2).transpose(1, 2)
        fmap = self.attn_norm(fmap)
        scores = torch.einsum("bnd,bd->bn", fmap, q) / math.sqrt(q.size(-1))
        attended = torch.einsum("bn,bnd->bd", scores.softmax(dim=1), fmap)

        h = self.trunk(torch.cat([v, q, v * q, attended], dim=1))

        out = h.new_full((h.size(0), NUM_CLASSES), NEG)
        for t, head in enumerate(self.heads):
            m = (type_ids == t)
            if not m.any():
                continue
            rows = m.nonzero(as_tuple=True)[0]
            cols = getattr(self, f"cols_{t}")
            out[rows.unsqueeze(1), cols.unsqueeze(0)] = head(h[rows]).to(out.dtype)
        return out


def extract_resnet_features(image: "np.ndarray") -> np.ndarray:
    # Real ResNet50 pipeline (not wired in): Resize(256,256) + ImageNet normalize -> Siamese
    # ResNet50 backbone -> raw unpooled feature map, shape (2048, 8, 8) at this input resolution.
    # This is the upgrade path once the backend accepts raw images instead of precomputed
    # t1_feat/t2_feat. To activate: uncomment below and call once per image inside
    # BiTemporalEngine.run() in place of accepting t1_feat/t2_feat directly.
    raise NotImplementedError(
        "extract_resnet_features is the real image-input path, intentionally not wired in yet. "
        "The active prototype path is BiTemporalEngine.run(t1_feat, t2_feat, ...)."
    )
    # ResNet50 forward pass (commented out — not executed):
    # from torchvision import transforms
    # norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # eval_tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(), norm])
    # resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    # backbone = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
    #                           resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4)
    # x = eval_tf(image).unsqueeze(0)
    # with torch.no_grad():
    #     feat_map = backbone(x)  # (1, 2048, 8, 8) at 256x256 input
    # return feat_map.squeeze(0).numpy()


class BiTemporalEngine:
    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.valid_answers = ckpt.get("valid_answers", VALID_ANSWERS)
        self.types = ckpt.get("types", TYPES)

        self.model = CDVQAModel()
        # strict=False: this build never constructs backbone.* (ResNet50 itself is still
        # bypassed), so those checkpoint keys are expected to report as unused.
        missing, unexpected = self.model.load_state_dict(ckpt["model_state"], strict=False)
        real_missing = [k for k in missing if not k.startswith("backbone.")]
        if real_missing:
            raise RuntimeError(f"Unexpected missing checkpoint keys: {real_missing}")

        self.model = self.model.to(self.device).eval()

        self._qwen_tokenizer = None
        self._qwen_model = None

    def _embed_question(self, question: str) -> torch.Tensor:
        # One-shot Qwen2.5-0.5B embedding of the question text — frozen, no LoRA, no generation.
        if self._qwen_model is None:
            from transformers import AutoModel, AutoTokenizer
            base_model = "Qwen/Qwen2.5-0.5B"
            self._qwen_tokenizer = AutoTokenizer.from_pretrained(base_model)
            self._qwen_model = AutoModel.from_pretrained(
                base_model, low_cpu_mem_usage=True
            ).to(self.device).eval()

        with torch.no_grad():
            ids = self._qwen_tokenizer(question, return_tensors="pt").to(self.device)
            out = self._qwen_model(**ids)
            emb = out.last_hidden_state.mean(dim=1)
        return emb

    @torch.no_grad()
    def run(self, t1_feat, t2_feat, question: str, question_type: str) -> str:
        # t1_feat/t2_feat: real unpooled ResNet50 feature maps, each shape (2048, H, W).
        if question_type not in TYPE_TO_IDX:
            raise ValueError(f"Unknown question_type {question_type!r}, expected one of {self.types}")

        f1 = torch.as_tensor(np.asarray(t1_feat), dtype=torch.float32, device=self.device).unsqueeze(0)
        f2 = torch.as_tensor(np.asarray(t2_feat), dtype=torch.float32, device=self.device).unsqueeze(0)
        if f1.dim() != 4 or f1.shape[1] != FEAT_DIM:
            raise ValueError(
                f"t1_feat/t2_feat must be feature maps shaped (2048, H, W); got {tuple(f1.shape[1:])}"
            )

        qfeat = self._embed_question(question).to(torch.float32)
        type_ids = torch.tensor([TYPE_TO_IDX[question_type]], device=self.device)

        logits = self.model.forward_from_feature_maps(f1, f2, qfeat, type_ids)
        pred_idx = int(logits.argmax(dim=1).item())
        return self.valid_answers[pred_idx] if pred_idx < len(self.valid_answers) else VALID_ANSWERS[pred_idx]


def build_engine(project_root: str) -> BiTemporalEngine:
    checkpoint_path = os.path.join(
        project_root, "backend", "models", "weights", "bitemporal", "bi-temporal.pth.zip"
    )
    return BiTemporalEngine(checkpoint_path)
