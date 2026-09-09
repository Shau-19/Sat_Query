"""Shared VisionProjector module.

Architecture verified byte-identical across all three Qwen-based training
notebooks (Bin_MCQ, Object_Detection, VQA_Captioning) and confirmed via
NOTEBOOK_AUDIT.md tensor-shape inspection of both shipped projector.pt files.
Do not change layer names/order — checkpoints are loaded with strict=True.
"""

import torch
import torch.nn as nn


class VisionProjector(nn.Module):
    def __init__(self, feat_dim: int, hidden_dim: int, llm_hidden: int):
        super().__init__()
        self.s1_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, llm_hidden)
        )
        self.s2_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, llm_hidden)
        )
        self.ln = nn.LayerNorm(llm_hidden)

    def forward(self, s1_feat: torch.Tensor, s2_feat: torch.Tensor):
        return self.ln(self.s1_proj(s1_feat)), self.ln(self.s2_proj(s2_feat))
