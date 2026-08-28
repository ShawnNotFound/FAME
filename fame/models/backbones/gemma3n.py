"""Gemma-3n-E2B-it, mirroring `QwenAudioWrapper`'s contract so the pipeline runs on it unchanged.

Two things make Gemma-3n different from the other wrappers:

1. `per_layer_inputs`. Gemma-3n's AltUp text stack consumes a second tensor alongside the hidden
   states, built from `embed_tokens_per_layer(input_ids)`. `Gemma3nModel.forward` derives it from
   `input_ids` and sets it to None whenever `inputs_embeds` is passed instead, which is the only
   mode this pipeline uses; dropping it changes the output substantially. The wrapper therefore
   reconstructs `per_layer_inputs` itself and threads it through. Positions the pipeline appends
   (the expert tokens and the answer tokens) get the id-0 per-layer input, which is what
   `Gemma3nModel.forward` does for audio and vision soft tokens.

2. Because `per_layer_inputs` has to be passed explicitly, `language_model` and `lm_head` are
   called directly rather than `Gemma3nForConditionalGeneration.forward`. Final-logit softcapping
   is applied by hand to match; it leaves the argmax unchanged, since tanh is monotone, but not
   the loss.

The module references captured in `__init__` survive `get_peft_model`, which injects LoRA layers in
place, so the direct calls still route through the adapters.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class _Out:
    """Minimal stand-in for CausalLMOutputWithPast — the pipeline only reads .loss and .logits."""

    def __init__(self, loss: torch.Tensor | None, logits: torch.Tensor) -> None:
        self.loss, self.logits = loss, logits


class _PerLayerTrackingEmbedding(nn.Module):
    """Records the per-layer inputs for every id the pipeline embeds directly.

    Per-layer inputs can only be built from token ids, and the pipeline gets its answer/letter
    embeddings by calling `qwen.input_embeddings(ids)` itself — by the time the sequence reaches
    `_forward_language_model` the ids are gone. This shim keeps them. Everything the pipeline
    appends lands at the END of the sequence (`[native, experts, answer]`), so the wrapper can
    stitch together [prefix from native_embeds | id-0 rows for the expert tokens | these].

    Handing the answer positions id-0 per-layer inputs instead is not a small approximation --
    dropping the per-layer inputs changes the argmax on most items, and the answer tokens are
    exactly the positions the loss is computed on.
    """

    def __init__(self, base: nn.Module, get_per_layer_inputs, vocab_per_layer: int) -> None:
        super().__init__()
        self.base = base
        self.get_pli = get_per_layer_inputs      # bound method: a plain attr, not a submodule
        self.vocab_per_layer = int(vocab_per_layer)
        self.pending: torch.Tensor | None = None

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def num_embeddings(self) -> int:
        return int(self.base.weight.shape[0])

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.base(ids)
        i = ids if ids.dim() == 2 else ids[None]
        m = torch.logical_and(i >= 0, i < self.vocab_per_layer)
        pli = self.get_pli(torch.where(m, i, torch.zeros_like(i)))
        self.pending = pli if self.pending is None else torch.cat([self.pending, pli], 1)
        return out


class Gemma3nWrapper(nn.Module):
    def __init__(
        self,
        model_name_or_path: str = "google/gemma-3n-E2B-it",
        torch_dtype: torch.dtype = torch.bfloat16,
        hf_token: str | None = None,
        **_: Any,
    ) -> None:
        super().__init__()
        from transformers import AutoProcessor, Gemma3nForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, token=hf_token)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self.model = Gemma3nForConditionalGeneration.from_pretrained(
            model_name_or_path, dtype=torch_dtype, low_cpu_mem_usage=True, token=hf_token)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        # direct handles (LoRA is injected in place, so these stay live after apply_lora)
        self._inner = self.model.model                 # Gemma3nModel
        self._lm = self._inner.language_model          # Gemma3nTextModel
        self._lm_head = self.model.lm_head
        self._embed_raw = self.model.get_input_embeddings()
        self.input_embeddings = _PerLayerTrackingEmbedding(
            self._embed_raw, self._lm.get_per_layer_inputs, self._inner.vocab_size_per_layer_input)
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])       # 2048
        self.dtype = self.input_embeddings.weight.dtype
        self.softcap = self.model.config.get_text_config().final_logit_softcapping
        self.vocab_size = int(self.model.config.text_config.vocab_size)
        self._pli: torch.Tensor | None = None          # per-layer inputs for the last native_embeds
        self.lora_enabled = False
        # evaluate_stage1.forward_language_model calls `qwen.model(...)` with use_cache=False by
        # default; both halves of that are wrong for Gemma-3n (per_layer_inputs get dropped, and the
        # sliding-window mask is never materialised). This opts us into the wrapper's own forward.
        self.prefers_wrapper_forward = True

    # ---- native frozen audio path: returns (T, H) embeds with audio spliced in ----
    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        dev = self.input_embeddings.weight.device
        inner, lm = self._inner, self._lm
        self.input_embeddings.pending = None      # a new question starts a new suffix
        conv = [{"role": "user", "content": [
            {"type": "audio", "audio": np.asarray(wave_np, dtype=np.float32)},
            {"type": "text", "text": prompt}]}]
        inp = self.processor.apply_chat_template(
            conv, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inp = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
        ids = inp["input_ids"]
        ie = self._embed_raw(ids)                 # raw table: the prefix pli is built explicitly below

        # per-layer inputs: ids outside the per-layer vocab (audio/vision soft tokens) map to 0
        pl_mask = torch.logical_and(ids >= 0, ids < inner.vocab_size_per_layer_input)
        self._pli = lm.get_per_layer_inputs(torch.where(pl_mask, ids, torch.zeros_like(ids)))

        # vision / audio soft-token embedders (mirrors Gemma3nModel.forward)
        v_off, v_n = inner.embed_vision.vocab_offset, inner.embed_vision.vocab_size
        a_off, a_n = inner.embed_audio.vocab_offset, inner.embed_audio.vocab_size
        v_mask = torch.logical_and(ids >= v_off, ids < a_off)
        v_ids = torch.where(v_mask, ids, torch.full_like(ids, v_off + v_n - 1))
        ie = torch.where(v_mask.unsqueeze(-1), inner.embed_vision(input_ids=v_ids).to(ie.dtype), ie)
        a_mask = ids >= a_off
        a_ids = torch.where(a_mask, ids, torch.full_like(ids, a_off + a_n - 1))
        ie = torch.where(a_mask.unsqueeze(-1), inner.embed_audio(input_ids=a_ids).to(ie.dtype), ie)

        # audio tower -> soft tokens, padded out to audio_soft_tokens_per_image
        feats = inp["input_features"].to(self.dtype)
        fmask = inp["input_features_mask"]
        ao = inner.get_audio_features(feats, ~fmask, return_dict=True)
        af, mel = ao.pooler_output, ao.audio_mel_mask
        pad_emb = inner.embed_audio(input_ids=torch.tensor([[inner.vocab_size - 1]], device=af.device))
        af = torch.where(mel.unsqueeze(-1), pad_emb, af)
        b, t, d = af.shape
        n_extra = inner.config.audio_soft_tokens_per_image - t
        if n_extra > 0:
            af = torch.cat((af, pad_emb.expand(b, n_extra, d)), 1)
        af = af.to(ie.device, ie.dtype)
        _, special = inner.get_placeholder_mask(ids, inputs_embeds=ie, audio_features=af)
        return ie.masked_scatter(special, af)[0]       # (T, H)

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
        seq_len = input_embeds.shape[1]
        pli, suffix = self._pli, self.input_embeddings.pending
        if pli is None or pli.shape[1] > seq_len:
            pli = None                                  # no cached prefix: fall back to projection-only
        else:
            n_suf = 0 if suffix is None else min(suffix.shape[1], seq_len - pli.shape[1])
            gap = seq_len - pli.shape[1] - n_suf        # the 32 expert tokens: no ids, no per-layer input
            parts = [pli]
            if gap > 0:
                parts.append(self._lm.get_per_layer_inputs(
                    torch.zeros((pli.shape[0], gap), dtype=torch.long, device=pli.device)))
            if n_suf > 0:
                parts.append(suffix[:, -n_suf:])
            pli = torch.cat(parts, 1) if len(parts) > 1 else pli
        # use_cache=True is NOT an optimisation here, it is a correctness requirement. With
        # use_cache=False and no cache object, Gemma-3n's sliding-attention layers never get a
        # materialised window mask and silently attend causally over the whole sequence; on a 30s
        # speech clip that turns "Slow down when you're speaking" into '<br>\nThis is why we shareablee'.
        # Passing a throw-away DynamicCache reproduces `generate` exactly. It is discarded on return.
        from transformers.cache_utils import DynamicCache
        hs = self._lm(inputs_embeds=input_embeds, per_layer_inputs=pli,
                      attention_mask=attention_mask, use_cache=True,
                      past_key_values=DynamicCache(config=self._lm.config)).last_hidden_state
        logits = self._lm_head(hs)
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return _Out(loss, logits)
