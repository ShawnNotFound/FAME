"""Kimi-Audio-7B-Instruct.

Kimi does not consume audio as spliced-in embeddings. It runs two parallel token streams and needs
both to be well-formed:

  * a discrete audio stream -- semantic tokens from GLM-4-Voice's `WhisperVQEncoder`, shifted by
    `kimia_token_offset` and wrapped in `media_begin`/`media_end`. Kimi ships no tokenizer of its
    own and uses `THUDM/glm-4-voice-tokenizer`, the same checkpoint the GLM-4-Voice wrapper loads;
  * a continuous stream -- whisper-large-v3 features (5120-d = 1280 x 4 stacked) added on top of
    the discrete embeddings through `vq_adaptor`, gated by `is_continuous_mask`.

Its `forward` asserts the media spans line up with `is_continuous_mask`, so passing `inputs_embeds`
alone is not an option and re-deriving the layout by hand would be guesswork. This wrapper
therefore follows the Qwen-Audio-Chat precedent: build the real inputs with the vendor's own
`KimiAPromptManager`, cache them, and let the model run its own splice in
`_forward_language_model`. `native_embeds` returns embeddings only because the scoring path reads
their shape.

ENV: transformers 4.48. The GLM speech tokenizer is reached through
`kimia_infer.models.tokenizer.glm4.speech_tokenizer`, and on transformers 5.x
`WhisperVQEncoder.from_pretrained` loads 66 of 249 tensors while the progress bar reads 249/249 --
a silent random init that would produce meaningless codes for every clip.

Needs `flash_attn`: the whisper-large-v3 encoder layer calls `forward_flash_attn` unconditionally,
with no fallback path. Point KIMI_FA at it if it is installed out of tree, and KIMI_REPO at the
vendor repository.

The caller passes an already-cropped waveform. The vendor path tokenises from a file, so the crop
is written to a temp wav rather than passing the original path.

Scored natively; no LoRA hooks.
"""
from __future__ import annotations

import os
import sys
import tempfile
from typing import Any

import numpy as np
import torch
from torch import nn

# clone of https://github.com/MoonshotAI/Kimi-Audio
_KIMI_REPO = os.environ.get("KIMI_REPO", "Kimi-Audio")
_FA_DIR = os.environ.get("KIMI_FA", "")


class _TikTokenShim:
    """Adapter so Kimi's TikTokenTokenizer satisfies the HF `tokenizer(text, ...)` call.

    The letter scorer builds its answer-token table with
    `encode_text` -> `tokenizer(text, add_special_tokens=False)`. Kimi ships a bespoke
    `TikTokenTokenizer` whose `__call__` inherits the HF base implementation but lacks the
    `split_special_tokens` attribute that base implementation reads, so the call dies with
    `AttributeError: TikTokenTokenizer has no attribute split_special_tokens`.

    Its real entry point is `.encode(text, bos=False, eos=False)` -- the same one the vendor's own
    `KimiAPromptManager._tokenize_text` uses -- so this routes `__call__` there and returns the
    dict shape `encode_text` expects. Everything else is delegated untouched, so `.decode`,
    `.encode` and the special-token ids stay exactly the vendor's.
    """

    def __init__(self, tok):
        self._tok = tok

    def __call__(self, text, add_special_tokens=False, **_):
        return {"input_ids": self._tok.encode(text, bos=False, eos=False)}

    def __getattr__(self, name):
        return getattr(self._tok, name)


class KimiAudioWrapper(nn.Module):
    prefers_wrapper_forward = True

    def __init__(self, model_name_or_path: str, torch_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        for p in (_FA_DIR, _KIMI_REPO):
            if p and p not in sys.path:
                sys.path.insert(0, p)
        from transformers import AutoModelForCausalLM
        from kimia_infer.api.prompt_manager import KimiAPromptManager

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch_dtype, trust_remote_code=True).eval()
        cfg = self.model.config
        self.prompt_manager = KimiAPromptManager(
            model_path=model_name_or_path,
            kimia_token_offset=cfg.kimia_token_offset,
            kimia_text_audiodelaytokens=cfg.kimia_mimo_audiodelaytokens)
        self.tokenizer = _TikTokenShim(self.prompt_manager.text_tokenizer)
        self._cached: dict[str, Any] | None = None
        print(f"[kimi] loaded; token_offset={cfg.kimia_token_offset} "
              f"delay={cfg.kimia_mimo_audiodelaytokens}", flush=True)

    @property
    def input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    # ------------------------------------------------------------------ build the real inputs
    def _build(self, messages: list[dict]) -> torch.Tensor:
        hist = self.prompt_manager.get_prompt(messages, output_type="text")
        audio_ids, text_ids, cont_mask, _, _ = hist.to_tensor()
        dev = next(self.model.parameters()).device
        self._cached = {
            "input_ids": audio_ids.to(dev),
            "text_input_ids": text_ids.to(dev),
            "is_continuous_mask": cont_mask.to(dev),
            "whisper_input_feature": [f.to(dev) for f in hist.continuous_feature],
        }
        # shape-only stand-in for the harness; the real splice happens in the vendor forward
        return self.input_embeddings(self._cached["input_ids"][0])

    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        wave = np.asarray(wave_np, dtype=np.float32).reshape(-1)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            tmp = fh.name
        try:
            import soundfile as sf
            sf.write(tmp, wave, 16000)
            return self._build([
                {"role": "user", "message_type": "audio", "content": tmp},
                {"role": "user", "message_type": "text", "content": prompt},
            ])
        finally:
            os.unlink(tmp)

    # ------------------------------------------------------------------ vendor forward
    def _forward_language_model(self, input_embeds, attention_mask, labels=None):
        if self._cached is None:
            raise RuntimeError("native_embeds must run before the forward")
        out = self.model(**self._cached, return_dict=True)
        # Kimi emits BOTH streams: logits = (audio_logits, text_logits). The letter scorer wants
        # text. Returning the tuple unchanged would silently score the 16896-way AUDIO vocabulary.
        audio_logits, text_logits = out.logits
        return type("KimiOut", (), {"logits": text_logits, "loss": None})()
