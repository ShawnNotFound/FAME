"""Baichuan-Omni-1.5 (7B). Remote code (`OmniForCausalLM`), continuous mel path:

    waveform -> OmniAudioProcessor.extract_fbank_features -> `audios`
    OmniAudioProcessor.inference_output_length -> `encoder_length`, `bridge_length`
    input_ids carry <audio_start> + bridge_length x <audio_pad> + <audio_end>
    OmniForCausalLM.forward(input_ids, audios=, encoder_length=, bridge_length=) splices internally

The model also has an `audios_tokens` path taking discrete VQ codes; that is the audio generation
side (flow-matching vocoder). Understanding uses the mel path above.

As in the Qwen-Audio-Chat wrapper, the LM is driven from cached input_ids rather than
inputs_embeds, because the audio splice happens inside the model's own forward and re-deriving it
outside would risk a silent misalignment. `native_embeds` still returns embeddings because the
scoring path reads their shape, and the forward asserts the cache matches the sequence being
scored.

Scored natively; no LoRA hooks.
"""
from __future__ import annotations
from typing import Any
import sys
import numpy as np
import torch
from torch import nn


class BaichuanOmniWrapper(nn.Module):
    def __init__(self, model_name_or_path: str, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
        if model_name_or_path not in sys.path:
            sys.path.insert(0, model_name_or_path)   # its processor module is not exported via auto_map
        from processor_omni import OmniAudioProcessor
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch_dtype, low_cpu_mem_usage=True, trust_remote_code=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.acfg = cfg.audio_config
        self.aproc = OmniAudioProcessor(self.acfg)
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        self.prefers_wrapper_forward = True
        self._cache = None

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wav = torch.as_tensor(np.asarray(wave_np, dtype=np.float32)).reshape(1, -1)
        feat, valid = self.aproc.extract_fbank_features(wav)
        enc_len, bridge_len = self.aproc.inference_output_length(self.acfg, valid)
        enc_len = int(enc_len); bridge_len = int(bridge_len)
        a = self.acfg
        tok = self.tokenizer
        # the audio span the model expects: <start> + bridge_length pads + <end>
        span = (tok.decode([a.audio_start_token_id])
                + tok.decode([a.audio_pad_token_id]) * bridge_len
                + tok.decode([a.audio_end_token_id]))
        ids = tok(span + prompt, return_tensors="pt").input_ids.to(dev)
        n_pad = int((ids == a.audio_pad_token_id).sum().item())
        # a mismatch here would misalign the splice and still produce plausible accuracy
        if n_pad != bridge_len:
            raise RuntimeError(f"audio span mismatch: {n_pad} pad tokens vs bridge_length {bridge_len}")
        audios = torch.from_numpy(feat)[None].to(dev, self.dtype)
        self._cache = (ids, audios,
                       torch.tensor([enc_len], device=dev), torch.tensor([bridge_len], device=dev))
        return self.input_embeddings(ids)[0]

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        if self._cache is None:
            raise RuntimeError("native_embeds must run before the forward")
        ids, audios, enc, bri = self._cache
        if ids.shape[1] != input_embeds.shape[1]:
            raise RuntimeError(f"cached ids len {ids.shape[1]} != embeds len {input_embeds.shape[1]}")
        return self.model(input_ids=ids, audios=audios, encoder_length=enc,
                          bridge_length=bri, use_cache=False)
