"""SALMONN. Assembled from four separately downloaded parts, which is why this wrapper is thicker
than the rest: a Vicuna LLM, a Whisper-large-v2 encoder, BEATs iter3+ (AS2M cpt2) and the released
`salmonn_*.pth`, which carries the window-level Q-Former, the speech-to-LLM projection and a LoRA.

ENV: the repository pins transformers 4.28 / peft 0.3; on transformers 5.x the import fails at
`apply_chunking_to_forward`, which was removed from `modeling_utils`. transformers 4.48 still
carries it.

BEATs is not distributed on HuggingFace; `WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2`
mirrors the checkpoint the paper names.

The native path reproduces `generate()`: `encode_speech` (Whisper + BEATs into the window-level
Q-Former), `prompt_wrap` around the `<SpeechHere>` marker, then BOS. It is not re-derived, because
the Q-Former windowing is easy to get subtly wrong.

Scored natively; the LoRA it ships is part of the released checkpoint and is not trained here.
"""
from __future__ import annotations
from typing import Any
import os
import sys
import numpy as np
import torch
from torch import nn

# clone of https://github.com/bytedance/SALMONN
REPO = os.environ.get("SALMONN_REPO", "SALMONN")
PROMPT = "USER: <Speech><SpeechHere></Speech> {}\nASSISTANT:"


class SALMONNWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.float16,
                 hf_token: str | None = None, **kw: Any) -> None:
        super().__init__()
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from models.salmonn import SALMONN
        from transformers import WhisperFeatureExtractor
        paths = kw.get("paths") or {}
        self.model = SALMONN(
            llama_path=paths["llama"], whisper_path=paths["whisper"], beats_path=paths["beats"],
            lora=True, lora_rank=8, lora_alpha=32, lora_dropout=0.0,
            use_speech_Qformer=True, num_speech_query_token=1, window_level_Qformer=True,
            second_per_window=0.333333, second_stride=0.333333,
            low_resource=False, multi_prompt=True, prompt_template="USER: {}\nASSISTANT:",
        )
        sd = torch.load(paths["ckpt"], map_location="cpu")
        missing, unexpected = self.model.load_state_dict(sd["model"], strict=False)
        # the ckpt carries ONLY the trained parts (Q-Former, projection, LoRA); the frozen encoders
        # and the LLM come from their own downloads, so `missing` is expected and large. What must be
        # empty is `unexpected` -- anything there means the ckpt does not match this architecture.
        if unexpected:
            raise RuntimeError(f"SALMONN ckpt has {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
        print(f"[salmonn] loaded ckpt: {len(sd['model'])} tensors applied, {len(missing)} left to the "
              f"frozen encoders/LLM, 0 unexpected")
        # THE FIX. SALMONN's methods wrap themselves in `maybe_autocast()`, which forces fp16.
        # The window-level Q-Former overflows there and returns all-NaN — and because NaN comparisons
        # are always False, the downstream letter scorer's max() falls through to the FIRST option,
        # which is why an unpatched run answers "A" to 100% of items with no error raised anywhere.
        # An outer `autocast(enabled=False)` does NOT help: their inner context re-enables it. So the
        # method itself is replaced with a null context, letting each module run in its native dtype
        # (Q-Former/ln are fp32 from the ckpt; Whisper and BEATs were verified clean either way).
        import contextlib
        self.model.maybe_autocast = lambda dtype=None: contextlib.nullcontext()
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.feat = WhisperFeatureExtractor.from_pretrained(paths["whisper"])
        self.tokenizer = self.model.llama_tokenizer
        self.input_embeddings = self.model.llama_model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        self.prefers_wrapper_forward = True

    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        wav = np.asarray(wave_np, dtype=np.float32).reshape(-1)
        spec = self.feat(wav, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        raw = torch.from_numpy(wav)[None].to(dev)
        # encode_speech must run in fp32. The window-level Q-Former overflows in fp16 and returns
        # all-NaN (Whisper and BEATs outputs are clean at that point -- the NaN appears inside
        # _encode_auditory_feature). SALMONN's own code hides this behind maybe_autocast(); calling
        # the method directly does not, so force the dtype here.
        speech_embeds, speech_atts = self.model.encode_speech(spec.float(), raw_wav=raw.float())
        speech_embeds, _ = self.model.prompt_wrap(
            speech_embeds, speech_atts, [PROMPT.format(prompt)], multi_prompt=True)
        bos = torch.ones([1, 1], dtype=torch.long, device=dev) * self.tokenizer.bos_token_id
        # use the resolved embedding layer: under the LoRA wrapper `llama_model.model` is itself a
        # LlamaForCausalLM, so reaching for `.model.embed_tokens` raises.
        bos_emb = self.input_embeddings(bos)
        return torch.cat([bos_emb.to(speech_embeds.dtype), speech_embeds], dim=1)[0]

    def _forward_language_model(self, input_embeds, attention_mask, labels):
        return self.model.llama_model(inputs_embeds=input_embeds.to(self.dtype),
                                      attention_mask=attention_mask, use_cache=False)
