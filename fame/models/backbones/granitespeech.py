"""Granite-Speech-3.3-2b: a Granite-3.3-2b decoder, a Conformer speech encoder and a BLIP-2
q-former projector. Supported natively by transformers as `GraniteSpeechForConditionalGeneration`,
so no remote code is involved.

Audio path: text embeddings, then the projector output is spliced into the positions holding
`audio_token_index` -- the same masked_scatter contract as the Qwen2.5-Omni wrapper.

Scored natively; no LoRA hooks.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import torch
from torch import nn


class GraniteSpeechWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoProcessor, GraniteSpeechForConditionalGeneration
        path = model_name_or_path or "ibm-granite/granite-speech-3.3-2b"
        self.processor = AutoProcessor.from_pretrained(path)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = GraniteSpeechForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch_dtype, low_cpu_mem_usage=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        # config.json writes `audio_token_index`; the modeling code reads `audio_token_id`. Accept
        # either rather than pinning the one this revision happens to use.
        self.audio_token_id = int(getattr(self.model.config, "audio_token_id", None)
                                  or getattr(self.model.config, "audio_token_index", 49159))
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        # Granite ships a speech LoRA that its own generate() enables around audio inputs. We score
        # logits directly rather than calling generate(), so make the adapter state explicit instead
        # of inheriting whatever the last caller left enabled.
        for fn in ("enable_adapters", "set_adapter"):
            f = getattr(self.model, fn, None)
            if f is not None:
                try:
                    f() if fn == "enable_adapters" else f("speech")
                    break
                except Exception:
                    pass

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wav = torch.as_tensor(np.asarray(wave_np, dtype=np.float32)).reshape(1, -1)
        chat = [{"role": "user", "content": f"<|audio|>{prompt}"}]
        text = self.processor.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True)
        inp = self.processor(text=text, audio=wav, return_tensors="pt", sampling_rate=16000)
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        ids = inp["input_ids"]
        ie = self.input_embeddings(ids)

        feats = inp.get("input_features")
        if feats is None:
            return ie[0]
        # get_audio_features returns BaseModelOutputWithPooling where `last_hidden_state` is the
        # PRE-projector encoder output (1500 frames for 30 s) and the q-former projection is stashed
        # in `pooler_output` (300 frames). The model's own forward reads .pooler_output — taking
        # last_hidden_state instead is a 5:1 length mismatch, which the slot guard below catches.
        af = self.model.get_audio_features(feats.to(self.dtype), return_dict=True).pooler_output
        af = af.reshape(-1, af.shape[-1])
        n_slots = int((ids == self.audio_token_id).sum().item())
        # A count mismatch would scatter audio into the wrong positions and still produce a
        # plausible accuracy, so it is checked rather than assumed.
        if n_slots != af.shape[0]:
            raise RuntimeError(f"audio slot mismatch: {n_slots} <audio> tokens vs {af.shape[0]} "
                               f"projector frames")
        mask = (ids == self.audio_token_id).unsqueeze(-1).expand_as(ie)
        return ie.masked_scatter(mask, af.to(ie.dtype))[0]

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        return self.model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                          labels=labels, use_cache=False)
