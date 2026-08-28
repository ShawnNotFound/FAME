"""MERaLiON-AudioLLM-Whisper-SEA-LION.

Whisper-large-v2 speech encoder -> `ln_speech` -> `speech_audio_adapter` -> spliced into a SEA-LION
(Gemma-2-based) decoder at `speech_token_index` via masked_scatter. The native path below
reproduces the sequence in the model's own forward rather than re-deriving it: encoder
`last_hidden_state`, then `ln_speech`, then the adapter. Skipping `ln_speech` would feed the
decoder unnormalised features.

Remote code, loaded through `AutoModelForSpeechSeq2Seq` per its own auto_map.

Scored natively; no LoRA hooks.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import torch
from torch import nn


class MERaLiONWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        path = model_name_or_path or "MERaLiON/MERaLiON-AudioLLM-Whisper-SEA-LION"
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, torch_dtype=torch_dtype, low_cpu_mem_usage=True, trust_remote_code=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.text_decoder.base_model.embed_tokens
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.speech_token_id = int(getattr(self.model.config, "speech_token_index", 255999))
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        # Gemma-family decoders mis-build their sliding-window mask when handed inputs_embeds with
        # use_cache=False, so route through this wrapper's own forward rather than qwen.model(...).
        self.prefers_wrapper_forward = True

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wav = np.asarray(wave_np, dtype=np.float32).reshape(-1)
        text = self._prompt(prompt)
        # NOTE: no return_tensors= here. MERaLiON's processor hardcodes return_tensors="pt" for both
        # the tokenizer and the feature extractor and then forwards **kwargs to both, so passing it
        # raises "got multiple values for keyword argument 'return_tensors'".
        inp = self.processor(text=text, audios=wav, sampling_rate=16000)
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        ids = inp["input_ids"]
        ie = self.input_embeddings(ids)

        feats = inp.get("input_features")
        if feats is None:
            return ie[0]
        enc_dev = self.model.speech_encoder.device
        fam = inp.get("feature_attention_mask")
        hs = self.model.speech_encoder(
            feats.to(enc_dev).to(self.dtype),
            attention_mask=(fam.to(enc_dev) if fam is not None else None)).last_hidden_state
        af = self.model.speech_audio_adapter(self.model.ln_speech(hs))
        af = af.reshape(-1, af.shape[-1])

        n_slots = int((ids == self.speech_token_id).sum().item())
        # A count mismatch scatters audio into the wrong positions and still yields a plausible
        # accuracy, so it is checked rather than assumed.
        if n_slots != af.shape[0]:
            raise RuntimeError(f"speech slot mismatch: {n_slots} slots vs {af.shape[0]} adapter frames")
        mask = (ids == self.speech_token_id).unsqueeze(-1).expand_as(ie)
        return ie.masked_scatter(mask, af.to(ie.dtype))[0]

    def _prompt(self, question: str) -> str:
        """MERaLiON's template expects the audio placeholder inside a chat turn."""
        tok = self.tokenizer
        content = f"Given the following audio context: <SpeechHere>\n\n{question}"
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            return tok.apply_chat_template([{"role": "user", "content": content}],
                                           tokenize=False, add_generation_prompt=True)
        return content

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        return self.model.text_decoder(inputs_embeds=input_embeds, attention_mask=attention_mask,
                                       labels=labels, use_cache=False)
