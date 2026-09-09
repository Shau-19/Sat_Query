import os

from ..qwen_vqa_engine import QwenVQAEngine, TaskConfig

_WEIGHTS_DIR = os.path.join("backend", "models", "weights", "captioning")

SYSTEM_PROMPT = (
    "You are a remote-sensing vision-language assistant. You are given the fused "
    "Sentinel-1 (SAR) and Sentinel-2 (optical) visual representation of a satellite "
    "image patch, marked below by the <S1> and <S2> tokens. Write a single concise "
    "caption describing the land cover and features visible in the image. Respond "
    "with the caption only."
)


def postprocess_caption(raw_text: str) -> str:
    # Keeps first line only, matching training-time post-processing so serving behavior matches eval.
    return raw_text.strip().split("\n")[0].strip()


def build_task_config(project_root: str) -> TaskConfig:
    # ResNet50 pipeline (bypassed): raw S1/S2 image -> ResNet50 backbone -> global-avg-pool ->
    # 2048-d feature vector. This prototype accepts that pooled vector directly as s1_feat/s2_feat
    # instead of running a live ResNet50 — see qwen_vqa_engine.py's run() docstring.
    weights_dir = os.path.join(project_root, _WEIGHTS_DIR)
    return TaskConfig(
        name="captioning",
        adapter_dir=os.path.join(weights_dir, "lora_adapter"),
        projector_path=os.path.join(weights_dir, "projector.pt"),
        system_prompt=SYSTEM_PROMPT,
        query_label="Instruction",
        prompt_suffix="Caption:",
        max_new_tokens=224,
        no_repeat_ngram_size=4,
        postprocess=postprocess_caption,
    )


def build_engine(project_root: str) -> QwenVQAEngine:
    return QwenVQAEngine(build_task_config(project_root))
