"""Ultravox v0.5 backbone: Whisper-large-v3-turbo encoder + Llama-3.1-8B-Instruct.

Hidden 4096; tower output (1500, 1280); stack_factor 8, so a 30 s clip becomes 188 LLM audio
tokens. The tower output has the same shape Qwen2-Audio, AF3 and Voxtral produce, so the five
expert adapters carry over at their existing dimensions.

Three things differ from the other wrappers:

1. The native path is a slice assignment, not a masked_scatter. The processor returns
   `audio_token_start_idx` / `audio_token_len` and the model writes
   `inputs_embeds[b][s:s+n] = audio_embeds[b][:n]`. `audio_token_index` is one past the end of
   the vocabulary and never appears in `input_ids`, so a masked_scatter would splice nothing.
2. `text_model_id` in the released config points at a gated repo, and `UltravoxConfig.__init__`
   resolves it eagerly, before `from_pretrained` applies any kwargs. Point ULTRAVOX_PATH at a
   local copy of the snapshot whose config.json names a text model you can load.
3. The projector is cast to bf16 unconditionally by `_create_multi_modal_projector`, so its
   input must be cast to match even in an fp32 load.

LoRA is scoped to `.language_model`. That matters more here than elsewhere: `q_proj`/`k_proj`/
`v_proj` also exist in the audio tower, so an unscoped config would adapt the frozen encoder
and change `native_embeds` itself.
"""
from __future__ import annotations
from typing import Any
import os
import numpy as np
import torch
from torch import nn

# See docstring note 2: the released snapshot's config.json names a gated text model, and loading
# it directly raises before any override can take effect.
_ULTRAVOX_LOCAL = os.environ.get("ULTRAVOX_PATH", "fixie-ai/ultravox-v0_5-llama-3_1-8b")


class UltravoxWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoModel, AutoProcessor
        path = model_name_or_path or _ULTRAVOX_LOCAL
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = AutoModel.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch_dtype, low_cpu_mem_usage=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])   # 4096
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wave = np.asarray(wave_np, dtype=np.float32)
        # "<|audio|>" is the placeholder UltravoxProcessor expands into audio_token_len positions;
        # the count depends on clip length, so the offsets must come from the processor, never from
        # a constant.
        turns = [{"role": "user", "content": "<|audio|>\n" + prompt}]
        text = self.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
        inp = self.processor(audio=wave, text=text, sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in dict(inp).items()}

        ie = self.input_embeddings(inp["input_ids"])
        tower = self.model.audio_tower(
            inp["audio_values"].to(next(self.model.audio_tower.parameters()).dtype),
            audio_len=inp.get("audio_lens")).last_hidden_state
        proj = self.model.multi_modal_projector
        aemb = proj(tower.to(next(proj.parameters()).dtype)).to(ie.dtype)   # docstring note 3

        s = int(inp["audio_token_start_idx"][0])
        n = int(inp["audio_token_len"][0])
        native = ie.clone()
        native[0][s:s + n] = aemb[0][:n]                                   # docstring note 1
        return native[0]

    def apply_lora(self, lora_cfg: dict[str, Any]) -> int:
        from peft import LoraConfig, get_peft_model
        lm = getattr(self.model, "language_model", None)
        if lm is None:
            raise RuntimeError("apply_lora: model has no .language_model to adapt")
        cfg = LoraConfig(r=int(lora_cfg.get("r", 16)), lora_alpha=int(lora_cfg.get("alpha", 32)),
                         lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                         target_modules=list(lora_cfg.get(
                             "target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
                         bias="none", task_type="CAUSAL_LM")
        self.model.language_model = get_peft_model(lm, cfg)
        if hasattr(self.model, "enable_input_require_grads"):
            try:
                self.model.enable_input_require_grads()
            except Exception:
                pass
        self.lora_enabled = True
        return int(sum(p.numel() for p in self.model.language_model.parameters() if p.requires_grad))

    def lora_trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_state_dict(self):
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.model.language_model)

    def load_lora_state_dict(self, state):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model.language_model, state)

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        # Straight to the language model rather than through UltravoxModel.forward. The audio is
        # already merged into input_embeds by native_embeds, so the outer forward would only re-check
        # audio args it does not have; going direct also skips its `if self.training` loss_config
        # branch, which is KL-divergence-capable and not what this pipeline wants.
        return self.model.language_model(
            inputs_embeds=input_embeds, attention_mask=attention_mask, labels=labels, use_cache=False)
