"""Voxtral-Mini-3B-2507 backbone: Ministral-3B LLM over a Whisper-large-v3-scale encoder.

Native path: text embeds, then masked_scatter of the projected audio embeddings at
`config.audio_token_id`. Hidden 3072; a 30 s clip becomes 375 audio tokens (1500 tower frames
reshaped 4:1).

Two environment quirks are handled in `_prepare_imports`:

1. `ProcessorMixin.__repr__` deepcopies the tokenizer while transformers logs the processor it
   just loaded, and that deepcopy fails on Voxtral's tekken vocabulary. The f-string is eager,
   so raising the log level does not help; the repr has to be neutralised first.
2. Voxtral's chat templating lives in `mistral-common`, not in the HF repo (which ships no
   chat_template.jinja and no tokenizer_config.json). Set MISTRAL_COMMON_PATH if it is
   installed out of tree rather than into the active environment.
"""
from __future__ import annotations
from typing import Any
import os
import sys
import numpy as np
import torch
from torch import nn

DEFAULT_MODEL = "mistralai/Voxtral-Mini-3B-2507"
_MC_PATH = os.environ.get("MISTRAL_COMMON_PATH")


def _prepare_imports() -> None:
    if _MC_PATH and _MC_PATH not in sys.path:
        sys.path.insert(0, _MC_PATH)
    from transformers.processing_utils import ProcessorMixin
    ProcessorMixin.__repr__ = lambda self: f"<{self.__class__.__name__}>"


class VoxtralWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        _prepare_imports()
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        path = model_name_or_path or DEFAULT_MODEL
        self.processor = AutoProcessor.from_pretrained(path)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            path, dtype=torch_dtype, low_cpu_mem_usage=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])   # 3072
        self.audio_token_id = int(self.model.config.audio_token_id)      # 24
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        # Voxtral's processor takes audio by path/url, not as an array, so the waveform goes through
        # a temp file. It also chunks audio into 30 s segments; the pipeline runs --max-seconds 30,
        # which is exactly one chunk (375 audio tokens). A longer clip would silently become several.
        import os
        import tempfile
        import soundfile as sf
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(tmp, np.asarray(wave_np, dtype=np.float32), 16000)
            conv = [{"role": "user", "content": [
                {"type": "audio", "path": tmp},
                {"type": "text", "text": prompt}]}]
            inp = dict(self.processor.apply_chat_template(conv))
        finally:
            os.unlink(tmp)
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        ids = inp["input_ids"]
        ie = self.input_embeddings(ids)
        ae = self.model.get_audio_features(inp["input_features"].to(self.dtype), return_dict=True).pooler_output
        mask = (ids == self.audio_token_id).unsqueeze(-1).expand_as(ie)
        native = ie.masked_scatter(mask, ae.to(ie.dtype))
        return native[0]

    def apply_lora(self, lora_cfg: dict[str, Any]) -> int:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=int(lora_cfg.get("r", 16)), lora_alpha=int(lora_cfg.get("alpha", 32)),
                         lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
        self.model = get_peft_model(self.model, cfg)
        if hasattr(self.model, "enable_input_require_grads"):
            try:
                self.model.enable_input_require_grads()
            except Exception:
                pass
        self.lora_enabled = True
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def lora_trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_state_dict(self):
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.model)

    def load_lora_state_dict(self, state):
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model, state)

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        # input_features stays None: the audio is already merged into input_embeds by native_embeds,
        # and passing it again would re-scatter over token ids this path does not have.
        return self.model(inputs_embeds=input_embeds, attention_mask=attention_mask, labels=labels,
                          use_cache=False)
