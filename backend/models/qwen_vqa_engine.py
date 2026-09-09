import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .vision_projector import VisionProjector


@dataclass
class TaskConfig:
    name: str
    adapter_dir: str
    projector_path: str
    system_prompt: str
    query_label: str
    prompt_suffix: str
    feat_dim: int = 2048
    max_new_tokens: int = 32
    no_repeat_ngram_size: int = 4
    num_beams: int = 1
    postprocess: Optional[Callable[[str], str]] = None


class QwenVQAEngine:
    def __init__(self, task: TaskConfig, device: Optional[str] = None):
        # Loads once per task (captioning / bin_mcq / bbox); call .run() per request.
        self.task = task
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        # Tokenizer comes from the adapter dir, not the base model repo — it already has <S1>/<S2>.
        self.tokenizer = AutoTokenizer.from_pretrained(task.adapter_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        adapter_cfg_path = os.path.join(task.adapter_dir, "adapter_config.json")
        import json
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
        base_model_name = adapter_cfg["base_model_name_or_path"]

        # Load base model, then resize embeddings BEFORE attaching the adapter — the adapter's
        # saved <S1>/<S2> embedding rows only fit a resized matrix.
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, dtype=self.dtype, low_cpu_mem_usage=True
        )
        base.resize_token_embeddings(len(self.tokenizer))

        self.model = PeftModel.from_pretrained(base, task.adapter_dir).to(self.device).eval()

        # Projector loaded separately — it is not part of the PEFT adapter's own save format.
        proj_state = torch.load(task.projector_path, map_location="cpu")
        w0 = proj_state["s1_proj.0.weight"]
        w2 = proj_state["s1_proj.2.weight"]
        feat_dim_ckpt = w0.shape[1]
        proj_hidden = w0.shape[0]
        llm_hidden = w2.shape[0]
        if feat_dim_ckpt != task.feat_dim:
            raise ValueError(
                f"[{task.name}] projector feat_dim mismatch: checkpoint has "
                f"{feat_dim_ckpt}, TaskConfig says {task.feat_dim}"
            )
        if self.model.config.hidden_size != llm_hidden:
            raise ValueError(
                f"[{task.name}] projector expects {llm_hidden}d hidden, "
                f"base model is {self.model.config.hidden_size}d"
            )

        self.projector = VisionProjector(feat_dim_ckpt, proj_hidden, llm_hidden)
        self.projector.load_state_dict(proj_state)
        self.projector = self.projector.to(self.device).float().eval()

        self.s1_id = self.tokenizer.convert_tokens_to_ids("<S1>")
        self.s2_id = self.tokenizer.convert_tokens_to_ids("<S2>")
        unk_id = self.tokenizer.unk_token_id
        if self.s1_id == unk_id or self.s2_id == unk_id:
            raise ValueError(
                f"[{task.name}] <S1>/<S2> not found in tokenizer vocab — "
                f"is adapter_dir={task.adapter_dir!r} correct?"
            )

    def _build_prompt(self, query_text: str) -> str:
        return (
            f"{self.task.system_prompt}\n<S1><S2>\n"
            f"{self.task.query_label}: {query_text}\n{self.task.prompt_suffix}"
        )

    @torch.no_grad()
    def run(
        self,
        s1_feat: np.ndarray,
        s2_feat: np.ndarray,
        query_text: str,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        # ResNet50 pipeline (bypassed): raw S1/S2 image -> ResNet50 backbone -> global-avg-pool ->
        # 2048-d feature vector. s1_feat/s2_feat here are that already-pooled vector, accepted
        # directly instead of running a live ResNet50 forward pass on raw imagery — a live-image
        # path would compute these upstream and hand them in with the exact same shape.
        prompt = self._build_prompt(query_text)
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        emb = self.model.get_input_embeddings()(ids).clone()

        s1 = torch.as_tensor(np.asarray(s1_feat), dtype=torch.float32, device=self.device).reshape(1, -1)
        s2 = torch.as_tensor(np.asarray(s2_feat), dtype=torch.float32, device=self.device).reshape(1, -1)
        s1_tok, s2_tok = self.projector(s1, s2)

        id_list = ids[0].tolist()
        if self.s1_id in id_list:
            emb[0, id_list.index(self.s1_id)] = s1_tok[0].to(emb.dtype)
        if self.s2_id in id_list:
            emb[0, id_list.index(self.s2_id)] = s2_tok[0].to(emb.dtype)

        out = self.model.generate(
            inputs_embeds=emb,
            attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=self.device),
            max_new_tokens=max_new_tokens or self.task.max_new_tokens,
            do_sample=False,
            num_beams=self.task.num_beams,
            no_repeat_ngram_size=self.task.no_repeat_ngram_size,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

        del ids, emb, s1, s2, s1_tok, s2_tok, out
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return self.task.postprocess(text) if self.task.postprocess else text
