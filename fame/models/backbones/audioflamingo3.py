"""Audio-Flamingo-3, mirroring `QwenAudioWrapper`'s contract so the pipeline runs on it unchanged.

Native path: text embeddings from `get_input_embeddings`, audio spliced via `get_audio_features`
and masked_scatter at `audio_token_id`. LoRA targets q/k/v/o.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import torch
from torch import nn


class AudioFlamingo3Wrapper(nn.Module):
    def __init__(
        self,
        model_name_or_path: str = "nvidia/audio-flamingo-3-hf",
        torch_dtype: torch.dtype = torch.bfloat16,
        cache_dir: str | None = None,
        hf_token: str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        from transformers import AutoProcessor, AudioFlamingo3ForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, cache_dir=cache_dir, token=hf_token)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(
            model_name_or_path, cache_dir=cache_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True, token=hf_token,
        )
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.audio_token_id = int(self.model.config.audio_token_id)
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False

    # ---- native frozen audio path: returns (T, H) embeds with audio spliced in ----
    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        conv = [{"role": "user", "content": [
            {"type": "audio", "audio": np.asarray(wave_np, dtype=np.float32)},
            {"type": "text", "text": prompt}]}]
        inp = self.processor.apply_chat_template(
            conv, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        ids = inp["input_ids"]
        ie = self.input_embeddings(ids)
        feats = inp["input_features"].to(self.dtype)
        af = self.model.get_audio_features(feats, inp["input_features_mask"], return_dict=True).pooler_output
        mask = (ids == self.audio_token_id).unsqueeze(-1)
        native = ie.masked_scatter(mask, af.to(ie.dtype))
        return native[0]  # (T, H)

    # ---- LoRA (base frozen; only adapters trainable) ----
    def apply_lora(self, lora_cfg: dict[str, Any]) -> int:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=int(lora_cfg.get("r", 16)), lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=list(lora_cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
            bias="none", task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(self.model, cfg)
        if hasattr(self.model, "enable_input_require_grads"):
            try:
                self.model.enable_input_require_grads()
            except Exception:
                pass
        self.lora_enabled = True
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def lora_trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_state_dict(self) -> dict[str, Any]:
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.model)

    def load_lora_state_dict(self, state: dict[str, Any]) -> None:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model, state)

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        return self.model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                          labels=labels, use_cache=False)
