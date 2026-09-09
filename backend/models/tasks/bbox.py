import os
import re
from typing import Optional, Tuple

from ..qwen_vqa_engine import QwenVQAEngine, TaskConfig

_WEIGHTS_DIR = os.path.join("backend", "models", "weights", "bbox")

SYSTEM_PROMPT = (
    "You are a remote-sensing vision-language assistant. You are given the fused "
    "Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite "
    "image patch, marked below by the <S1> and <S2> tokens. Answer the object "
    "detection query with a bounding box in the exact format [x1 y1, x2 y2], where "
    "all coordinates are normalized to the range [0, 1]."
)

_BBOX_RE = re.compile(r"\[?\s*([\d.]+)\s+([\d.]+)\s*,\s*([\d.]+)\s+([\d.]+)\s*\]?")


def parse_bbox(raw_text: str) -> Optional[Tuple[float, float, float, float]]:
    # Extracts (x1, y1, x2, y2) from the model's raw text output; returns None on parse failure.
    m = _BBOX_RE.search(raw_text)
    if not m:
        return None
    x1, y1, x2, y2 = (float(g) for g in m.groups())
    return (x1, y1, x2, y2)


def _postprocess(raw_text: str) -> str:
    # Keeps the postprocess signature consistent (str -> str) across every task's TaskConfig.
    return raw_text.strip()


def build_task_config(project_root: str) -> TaskConfig:
    # ResNet50 pipeline (bypassed): raw S1/S2 image -> ResNet50 backbone -> global-avg-pool ->
    # 2048-d feature vector. This prototype accepts that pooled vector directly as s1_feat/s2_feat
    # instead of running a live ResNet50 — see qwen_vqa_engine.py's run() docstring.
    weights_dir = os.path.join(project_root, _WEIGHTS_DIR)
    return TaskConfig(
        name="bbox",
        adapter_dir=os.path.join(weights_dir, "lora_adapter"),
        projector_path=os.path.join(weights_dir, "projector.pt"),
        system_prompt=SYSTEM_PROMPT,
        query_label="Query",
        prompt_suffix="Answer:",
        max_new_tokens=32,
        no_repeat_ngram_size=4,
        postprocess=_postprocess,
    )


def build_engine(project_root: str) -> QwenVQAEngine:
    return QwenVQAEngine(build_task_config(project_root))
