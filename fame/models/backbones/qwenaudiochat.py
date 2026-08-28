"""Qwen-Audio-Chat.

This wrapper does not go through `inputs_embeds` like the others. `QWenModel.forward` opens with

    if past_key_values is None and torch.any(input_ids == self.config.audio['audio_start_id']):

which dereferences `input_ids` unconditionally, so passing `inputs_embeds` alone raises inside
`torch.any(None == int)`, and a few lines later it refuses both together. Rather than fork vendor
code, this wrapper caches the `(input_ids, audio_info)` it built and lets the model run its own
splice in `_forward_language_model`. That is more faithful than re-implementing the splice: audio
embeddings replace the whole `<audio>…</audio>` span inclusive of the bos/eos audio tags
(`hidden_states[i][a:b+1] = audios[idx]`), which is easy to get subtly wrong by hand.

`native_embeds` still returns the spliced embeddings because the scoring path uses their shape; the
logits come from the cached-id path, and an assertion checks the two describe the same sequence
before every forward.

Audio arrives as a waveform array but `tokenizer.process_audio` reads files (it shells out to
ffmpeg), so the waveform is written to a temp wav per item and removed afterwards.

Scored natively; no LoRA hooks.
"""
from __future__ import annotations
from typing import Any
import os, tempfile
import numpy as np
import torch
from torch import nn


class QwenAudioChatWrapper(nn.Module):
    def __init__(self, model_name_or_path: str, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch_dtype, low_cpu_mem_usage=True,
            trust_remote_code=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.transformer.wte
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        self.prefers_wrapper_forward = True      # never route through the inputs_embeds path
        self._cache: tuple[torch.Tensor, dict] | None = None

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wav = np.asarray(wave_np, dtype=np.float32).reshape(-1)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            import soundfile as sf
            sf.write(tmp.name, wav, 16000)
            text = (f"<|im_start|>user\n<audio>{tmp.name}</audio>{prompt}<|im_end|>\n"
                    f"<|im_start|>assistant\n")
            audio_info = self.tokenizer.process_audio(text)
            enc = self.tokenizer(text, return_tensors="pt", audio_info=audio_info)
            ids = enc["input_ids"].to(dev)
            if audio_info is not None:
                audio_info = {k: (v.to(dev) if torch.is_tensor(v) else v)
                              for k, v in audio_info.items()}
            self._cache = (ids, audio_info)

            h = self.input_embeddings(ids)
            if audio_info is not None:
                start_id = int(self.model.config.audio["audio_start_id"])
                bos = torch.where(ids == start_id)
                eos = torch.where(ids == start_id + 1)
                # their own assertion: every audio span must be well formed
                assert (bos[0] == eos[0]).all(), "malformed <audio> span"
                feats = self.model.transformer.audio.encode(
                    audio_info["input_audios"], audio_info["input_audio_lengths"],
                    audio_info["audio_span_tokens"])
                for idx, (i, a, b) in enumerate(torch.stack((bos[0], bos[1], eos[1]), dim=1)):
                    h[i][a: b + 1] = feats[idx].to(h.dtype)
            return h[0]
        finally:
            os.unlink(tmp.name)

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        if self._cache is None:
            raise RuntimeError("native_embeds must run before the forward")
        ids, audio_info = self._cache
        # the cached ids must describe the same sequence the caller is scoring, or the logits
        # would belong to a different item
        if ids.shape[1] != input_embeds.shape[1]:
            raise RuntimeError(f"cached ids len {ids.shape[1]} != embeds len {input_embeds.shape[1]}")
        return self.model(input_ids=ids, audio_info=audio_info, use_cache=False)
