"""GLM-4-Voice-9B.

GLM-4-Voice reaches its language model through discrete tokens rather than a continuous adapter.
Its speech tokenizer quantises audio at 12.5 Hz into one 16384-entry codebook, and those ids are
written into the prompt as ordinary vocabulary tokens: `<|audio_0|>` is id 152353 and
`<|audio_1234|>` is 153587, an exact offset into one contiguous block of the same embedding table
that holds `the` and `<|user|>`.

Two consequences for this file:

1. `native_embeds` is an embedding lookup. There is no `get_audio_features`, no projector, no
   masked_scatter and no audio token id to align -- the native path is
   `input_embeddings(tokenizer(prompt_with_audio_tokens))`.

2. The speech tokenizer is a second checkpoint (`THUDM/glm-4-voice-tokenizer`, a 344M
   `WhisperVQEncoder`), not a submodule of the 9B, and it is not reachable through AutoProcessor --
   there is no processor config. It is loaded here and cached on the instance.

ENV: transformers 4.48, for both stages. Two independent reasons:
  (a) the 9B's remote code reads `config.max_length`, which transformers 5.x removed from
      `PretrainedConfig`, so the model cannot be constructed there;
  (b) on transformers 5.x `WhisperVQEncoder.from_pretrained` loads 66 of 249 tensors and leaves
      `codebook.weight`, `conv1` and `conv2` at random init, with no warning and a progress bar
      reading 249/249. `_assert_weights_loaded` checks by value for that reason.

`streaming_transcription` after `<|assistant|>` is load-bearing rather than decoration: it is what
`web_demo.py` emits, and without it the model's top-1 next token is the marker itself.

LoRA targets `query_key_value` and `dense`, ChatGLM's names for the attention projections -- the
same attention-only footprint the other wrappers get from q/k/v/o_proj, since ChatGLM fuses qkv
into one matrix. The MLP (`dense_h_to_4h` / `dense_4h_to_h`) is excluded to match.
"""
from __future__ import annotations
from typing import Any
import os
import sys
import numpy as np
import torch
from torch import nn

DEFAULT_MODEL = os.environ.get("GLM4V_MODEL", "THUDM/glm-4-voice-9b")
DEFAULT_TOKENIZER = os.environ.get("GLM4V_TOKENIZER", "THUDM/glm-4-voice-tokenizer")
# clone of https://github.com/THUDM/GLM-4-Voice, for its `speech_tokenizer` package
_GLM_REPO = os.environ.get("GLM4V_REPO", "GLM-4-Voice")

_SYSTEM = ("User will provide you with an audio clip and a question about it. "
           "Answer with text only.")


class GLM4VoiceWrapper(nn.Module):
    def __init__(self, model_name_or_path: str | None = None, torch_dtype: torch.dtype = torch.bfloat16,
                 hf_token: str | None = None, **_: Any) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = model_name_or_path or DEFAULT_MODEL
        # AutoModel would return the headless `ChatGLMModel`, which has no output head at all, so
        # every logit-based read would be of the last hidden state. AutoModelForCausalLM is required.
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch_dtype, low_cpu_mem_usage=True, trust_remote_code=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.input_embeddings = self.model.get_input_embeddings()
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])   # 4096
        self.dtype = self.input_embeddings.weight.dtype
        self.lora_enabled = False
        self._vq: dict[str, Any] = {}
        # MANDATORY for this backbone, not an optimisation. `evaluate_stage1.forward_language_model`
        # calls `qwen.model(inputs_embeds=..., attention_mask=..., use_cache=False)` by default, and
        # ChatGLMModel.forward opens with an unguarded `batch_size, seq_length = input_ids.shape`
        # (modeling_chatglm.py:874), so every eval cell dies with `'NoneType' has no attribute
        # 'shape'`. Only `_forward_language_model` supplies the zeros shape-carrier. Training worked
        # without this because the trainer calls the wrapper method directly -- which is exactly why
        # a full 2000-step run finished before any of its 36 eval cells could produce a number.
        self.prefers_wrapper_forward = True

    # ------------------------------------------------------------------ speech tokenizer
    def _speech_tokenizer(self) -> dict[str, Any]:
        """Load and cache the 344M VQ front end, verifying its weights by value.

        Lazy so it lands on the right device after `.to(device)`, and so a text-only smoke test does
        not pay for it. The by-VALUE check is not paranoia: see this module's docstring -- the
        failure mode it catches is silent, leaves every key present, and prints a 249/249 progress
        bar while handing back random convolutions.
        """
        if self._vq:
            return self._vq
        if _GLM_REPO not in sys.path:
            sys.path.insert(0, _GLM_REPO)
        import transformers.utils as _tu
        if not hasattr(_tu, "is_flash_attn_greater_or_equal_2_10"):
            _tu.is_flash_attn_greater_or_equal_2_10 = lambda *a, **k: False
        from transformers import WhisperFeatureExtractor
        from speech_tokenizer.modeling_whisper import WhisperVQEncoder

        tk = DEFAULT_TOKENIZER
        enc = WhisperVQEncoder.from_pretrained(tk).eval()
        self._assert_tokenizer_weights(enc, tk)
        dev = self.input_embeddings.weight.device
        self._vq = {"enc": enc.to(dev), "fe": WhisperFeatureExtractor.from_pretrained(tk)}
        print(f"[glm4voice] speech tokenizer loaded from {tk} "
              f"({sum(p.numel() for p in enc.parameters())/1e6:.0f}M params)")
        return self._vq

    @staticmethod
    def _assert_tokenizer_weights(enc: nn.Module, path: str) -> None:
        import glob as _glob
        from safetensors.torch import load_file
        files = sorted(_glob.glob(os.path.join(path, "*.safetensors")))
        if not files:
            return                                    # remote id, not a local snapshot: nothing to check
        sd = enc.state_dict()
        n = bad = 0
        for f in files:
            for k, v in load_file(f).items():
                if k not in sd:
                    continue
                n += 1
                if not torch.equal(v.float(), sd[k].float()):
                    bad += 1
        if bad:
            import transformers
            raise RuntimeError(
                f"[glm4voice] {bad}/{n} speech-tokenizer tensors do NOT match the checkpoint on disk "
                f"-- from_pretrained left them at random init under transformers "
                f"{transformers.__version__}. Use the `phi4` env (4.48.2). Refusing to encode audio "
                f"with a random quantiser; this exact failure voided a stage-1 run.")
        print(f"[glm4voice] speech-tokenizer weight check PASSED: {n}/{n} tensors match")

    @torch.no_grad()
    def extract_codes(self, wave_np: np.ndarray) -> list[int]:
        """Quantise a 16 kHz mono waveform to GLM's discrete speech codes.

        This re-implements `speech_tokenizer.utils.extract_speech_token` rather than calling it,
        for one reason: that function hard-codes `device="cuda"` in two places, so it cannot run on
        CPU and cannot follow the model if it is ever placed elsewhere. Everything else is kept
        deliberately identical -- same non-overlapping 30 s chunking, same `padding="longest"` with
        `pad_to_multiple_of=stride`, same subsampling of the attention mask by
        conv1.stride * conv2.stride then pooling_kernel_size. It has to return exactly the repository
        function's ids: these ids are the audio, and a one-token shift would change every clip.
        """
        vq = self._speech_tokenizer()
        enc, fe = vq["enc"], vq["fe"]
        dev = next(enc.parameters()).device
        audio = np.asarray(wave_np, dtype=np.float32)
        stride = int(enc.conv1.stride[0] * enc.conv2.stride[0]
                     * (enc.config.pooling_kernel_size or 1) * fe.hop_length)
        chunks = [audio[t * 16000: (t + 30) * 16000]
                  for t in range(0, max(1, -(-len(audio) // (30 * 16000))) * 30, 30)]
        chunks = [c for c in chunks if len(c)] or [audio]
        out: list[int] = []
        for c in chunks:
            f = fe([c], sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
                   padding="longest", pad_to_multiple_of=stride).to(device=dev)
            toks = enc(**f).quantized_token_ids
            am = f.attention_mask[:, ::enc.conv1.stride[0] * enc.conv2.stride[0]]
            am = am[:, ::enc.config.pooling_kernel_size]
            assert am.shape == toks.shape, f"mask {tuple(am.shape)} != codes {tuple(toks.shape)}"
            out.extend(toks[0][am[0].bool()].tolist())
        return out

    def audio_token_string(self, wave_np: np.ndarray) -> str:
        ids = self.extract_codes(wave_np)
        if not ids:
            raise RuntimeError("[glm4voice] speech tokenizer returned zero audio tokens")
        return "<|begin_of_audio|>" + "".join(f"<|audio_{x}|>" for x in ids) + "<|end_of_audio|>"

    # ------------------------------------------------------------------ contract
    @torch.no_grad()
    def native_embeds(self, wave_np: np.ndarray, prompt: str) -> torch.Tensor:
        """(T, H) embeddings of the full native turn, ending exactly where the answer begins.

        No masked_scatter and no projector: `<|audio_N|>` tokens are looked up from the same table as
        the words around them. The trailing `streaming_transcription\\n` is required -- see the module
        docstring -- and the caller appends the 32 expert tokens and then the target after this.
        """
        dev = self.input_embeddings.weight.device
        audio = self.audio_token_string(wave_np)
        text = (f"<|system|>\n{_SYSTEM}<|user|>\n{audio}\n{prompt}"
                f"<|assistant|>streaming_transcription\n")
        ids = self.tokenizer([text], return_tensors="pt")["input_ids"].to(dev)
        return self.input_embeddings(ids)[0]

    def apply_lora(self, lora_cfg: dict[str, Any]) -> int:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=int(lora_cfg.get("r", 16)), lora_alpha=int(lora_cfg.get("alpha", 32)),
                         lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                         target_modules=["query_key_value", "dense"], bias="none", task_type="CAUSAL_LM")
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
        """ChatGLM needs a shape-carrier `input_ids` even in the inputs_embeds path.

        `ChatGLMModel.forward` opens with an unguarded `batch_size, seq_length = input_ids.shape`
        (modeling_chatglm.py:874), so passing only `inputs_embeds` raises
        `AttributeError: 'NoneType' object has no attribute 'shape'`. Every other backbone here
        accepts inputs_embeds alone, and the pipeline has no input_ids to give -- the sequence is
        native embeds + 32 projected expert vectors + the target, and the middle block has no token
        ids by construction.

        A zero tensor of the right shape is EXACTLY equivalent, not a workaround, and the three
        places input_ids reaches are each checked:
          * the embedding lookup is skipped -- it is guarded by `if inputs_embeds is None`, so the
            zeros are never embedded;
          * `get_masks` (line 768) reads only `.shape` and `.device`;
          * nothing else in either forward touches it -- `ChatGLMForConditionalGeneration.forward`
            passes it straight through, and the loss shifts `labels`, not ids.
        With our all-ones mask and no padding, `full_attention_mask` stays None and attention takes
        the `is_causal=True` sdpa path (line 265), which is the correct causal-LM behaviour.
        """
        ids = torch.zeros(input_embeds.shape[:2], dtype=torch.long, device=input_embeds.device)
        return self.model(input_ids=ids, inputs_embeds=input_embeds, attention_mask=attention_mask,
                          labels=labels, use_cache=False)
