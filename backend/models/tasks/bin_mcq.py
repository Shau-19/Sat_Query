import os
import re

from ..qwen_vqa_engine import QwenVQAEngine, TaskConfig

_WEIGHTS_DIR = os.path.join("backend", "models", "weights", "bin_mcq")

SYSTEM_PROMPT = (
    "You are a remote-sensing vision-language assistant. You are given the fused "
    "Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite "
    "image patch, marked below by the <S1> and <S2> tokens. Answer the question about "
    "the image. If the question is a yes/no question, answer with exactly one word: "
    "'yes' or 'no'. If the question is multiple-choice, answer with exactly one letter: "
    "'a', 'b', 'c', or 'd'."
)

_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_MCQ_RE = re.compile(r"\b([abcd])\b", re.IGNORECASE)


def normalize_answer(raw_text: str) -> str:
    # Extracts the yes/no or a/b/c/d answer from free-generated text; returns raw text unchanged on no match.
    m = _YES_NO_RE.search(raw_text)
    if m:
        return m.group(1).lower()
    m = _MCQ_RE.search(raw_text)
    if m:
        return m.group(1).lower()
    return raw_text.strip()


def build_task_config(project_root: str) -> TaskConfig:
    # ResNet50 pipeline (bypassed): raw S1/S2 image -> ResNet50 backbone -> global-avg-pool ->
    # 2048-d feature vector. This prototype accepts that pooled vector directly as s1_feat/s2_feat
    # instead of running a live ResNet50 — see qwen_vqa_engine.py's run() docstring.
    weights_dir = os.path.join(project_root, _WEIGHTS_DIR)
    return TaskConfig(
        name="bin_mcq",
        adapter_dir=os.path.join(weights_dir, "lora_adapter"),
        projector_path=os.path.join(weights_dir, "projector.pt"),
        system_prompt=SYSTEM_PROMPT,
        query_label="Question",
        prompt_suffix="Answer:",
        max_new_tokens=8,
        no_repeat_ngram_size=4,
        postprocess=normalize_answer,
    )


def build_engine(project_root: str) -> QwenVQAEngine:
    return QwenVQAEngine(build_task_config(project_root))
