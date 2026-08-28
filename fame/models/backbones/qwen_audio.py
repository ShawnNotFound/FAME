from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn


class QwenAudioWrapper(nn.Module):
    """Qwen2-Audio host model: frozen backbone, optional LoRA on the language model.

    Two entry points are used by the pipeline:

    * `forward` / `build_inputs_embeds` splice already-projected MoE tokens between the prompt
      and the target answer. This is the Stage 1 gradient path into the experts and projector.
    * `native_embeds` produces Qwen2-Audio's own audio+text prefix, which is what the expert
      tokens are appended to from Stage 2 on.
    """

    def __init__(
        self,
        model_name_or_path: str,
        trust_remote_code: bool = True,
        torch_dtype: str | torch.dtype | None = "bf16",
        device_map: str | dict[str, Any] | None = None,
        gradient_checkpointing: bool = True,
        hf_token: str | None = None,
    ) -> None:
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.processor, self.tokenizer, self.model = load_processor_tokenizer_model(
            model_name_or_path=model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            device_map=device_map,
            hf_token=hf_token,
        )
        freeze_module(self.model)
        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        self.input_embeddings = get_text_embedding_layer(self.model)
        self.hidden_size = int(self.input_embeddings.weight.shape[-1])
        self.lora_enabled = False
        self.last_audio_summary: torch.Tensor | None = None
        self.last_audio_positions: torch.Tensor | None = None

    def apply_lora(self, lora_cfg: dict[str, Any]) -> int:
        """Wrap the frozen language model with LoRA adapters (trainable; base stays frozen).
        Returns the number of trainable LoRA params. Only the LM is targeted (not audio_tower)."""
        from peft import LoraConfig, get_peft_model

        lm = getattr(self.model, "language_model", None)
        if lm is None:
            raise RuntimeError("apply_lora: model has no .language_model to adapt")
        cfg = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("alpha", 32)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            target_modules=list(lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model.language_model = get_peft_model(lm, cfg)
        # needed so gradient checkpointing works with LoRA + inputs_embeds
        if hasattr(self.model, "enable_input_require_grads"):
            try:
                self.model.enable_input_require_grads()
            except Exception:
                pass
        self.lora_enabled = True
        n = sum(p.numel() for p in self.model.language_model.parameters() if p.requires_grad)
        return int(n)

    def lora_trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_state_dict(self) -> dict[str, Any]:
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.model.language_model)

    def load_lora_state_dict(self, state: dict[str, Any]) -> None:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model.language_model, state)

    def forward(
        self,
        projected_audio_embeddings: torch.Tensor,
        prompts: list[str],
        targets: list[str],
    ) -> dict[str, Any]:
        if projected_audio_embeddings.ndim != 3:
            raise ValueError("projected_audio_embeddings must have shape [B, T, H]")
        if projected_audio_embeddings.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Projected hidden size {projected_audio_embeddings.shape[-1]} does not "
                f"match Qwen hidden size {self.hidden_size}"
            )
        input_embeds, attention_mask, labels = self.build_inputs_embeds(
            projected_audio_embeddings, prompts, targets
        )
        # Do not wrap this call in torch.no_grad(): frozen Qwen weights should not
        # accumulate gradients, but autograd must flow through the LLM computation
        # back to the inserted audio embeddings and projection layer.
        outputs = self._forward_language_model(input_embeds, attention_mask, labels)
        return {"loss": outputs.loss, "logits": outputs.logits, "outputs": outputs}

    def build_inputs_embeds(
        self,
        projected_audio_embeddings: torch.Tensor,
        prompts: list[str],
        targets: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(prompts) != projected_audio_embeddings.shape[0] or len(targets) != len(prompts):
            raise ValueError("Batch size mismatch between audio embeddings, prompts, and targets")
        device = projected_audio_embeddings.device
        embed = self.input_embeddings
        dtype = embed.weight.dtype
        eos_id = getattr(self.tokenizer, "eos_token_id", None)

        sequences: list[torch.Tensor] = []
        label_sequences: list[torch.Tensor] = []
        for idx, (prompt, target) in enumerate(zip(prompts, targets)):
            prompt_ids = encode_text(self.tokenizer, prompt)
            target_ids = encode_text(self.tokenizer, target)
            if eos_id is not None:
                target_ids = target_ids + [int(eos_id)]
            if not target_ids:
                raise ValueError("Target answer tokenized to an empty sequence")
            prompt_tensor = torch.tensor(prompt_ids, device=device, dtype=torch.long)
            target_tensor = torch.tensor(target_ids, device=device, dtype=torch.long)
            prompt_embeds = embed(prompt_tensor).to(dtype=dtype)
            target_embeds = embed(target_tensor).to(dtype=dtype)
            audio_tokens = projected_audio_embeddings[idx].to(dtype=dtype)
            sequence = torch.cat([prompt_embeds, audio_tokens, target_embeds], dim=0)
            labels = torch.cat(
                [
                    torch.full(
                        (prompt_embeds.shape[0] + audio_tokens.shape[0],),
                        -100,
                        device=device,
                        dtype=torch.long,
                    ),
                    target_tensor,
                ],
                dim=0,
            )
            sequences.append(sequence)
            label_sequences.append(labels)

        input_embeds = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        labels = torch.nn.utils.rnn.pad_sequence(
            label_sequences, batch_first=True, padding_value=-100
        )
        attention_mask = torch.zeros(
            input_embeds.shape[:2], device=device, dtype=torch.long
        )
        for idx, sequence in enumerate(sequences):
            attention_mask[idx, : sequence.shape[0]] = 1
        return input_embeds, attention_mask, labels

    @torch.no_grad()
    @torch.no_grad()
    def native_embeds(self, wave_np, prompt: str) -> torch.Tensor:
        """Qwen2-Audio's own audio+text prefix: the frozen native path the MoE tokens append to.

        Records two things for downstream analyses: the time-mean of the scattered audio
        features on `self.last_audio_summary`, which the data-dependent (`audio`) routing
        baseline reads, and the audio token positions on `self.last_audio_positions`.
        """
        import numpy as np
        from transformers.masking_utils import create_bidirectional_mask

        from fame.eval.forced_choice import audio_prompt_for_qwen

        device = self.input_embeddings.weight.device
        text = audio_prompt_for_qwen(self.processor, prompt)
        inputs = self.processor(text=text, audio=np.asarray(wave_np, dtype=np.float32),
                                sampling_rate=16000, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        features = inputs["input_features"].to(device, torch.bfloat16)
        feature_mask = inputs["feature_attention_mask"].to(device)
        embeds = self.input_embeddings(input_ids)

        tower = self.model.audio_tower
        feat_len, out_len = tower._get_feat_extract_output_lengths(feature_mask.sum(-1))
        bsz, _, max_mel = features.shape
        max_seq_len = (max_mel - 2) // 2 + 1
        seq_range = torch.arange(0, max_seq_len, device=device).unsqueeze(0).expand(bsz, max_seq_len)
        attention_mask = create_bidirectional_mask(
            config=tower.config,
            inputs_embeds=torch.zeros((bsz, max_seq_len, 1), dtype=embeds.dtype, device=device),
            attention_mask=(~(seq_range >= feat_len.unsqueeze(1))).long())
        audio = self.model.multi_modal_projector(tower(features, attention_mask=attention_mask).last_hidden_state)
        keep = torch.arange(audio.shape[1], device=device)[None, :] < out_len[:, None]
        audio = audio[keep]
        self.last_audio_summary = audio.float().mean(0)
        audio_id = int(self.model.config.audio_token_id)
        is_audio = input_ids[0] == audio_id
        self.last_audio_positions = is_audio.nonzero(as_tuple=False).flatten()
        mask = is_audio[None].unsqueeze(-1).expand_as(embeds)
        return embeds.masked_scatter(mask, audio.to(embeds.dtype))[0]

    def generate_answers(
        self,
        projected_audio_embeddings: torch.Tensor,
        prompts: list[str],
        max_new_tokens: int = 16,
    ) -> list[str]:
        input_embeds, attention_mask = self.build_generation_inputs(
            projected_audio_embeddings, prompts
        )
        generation_model = getattr(self.model, "language_model", self.model)
        generated = generation_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        return [
            self.tokenizer.decode(row, skip_special_tokens=True).strip()
            for row in generated
        ]

    def build_generation_inputs(
        self, projected_audio_embeddings: torch.Tensor, prompts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = projected_audio_embeddings.device
        embed = self.input_embeddings
        dtype = embed.weight.dtype
        sequences: list[torch.Tensor] = []
        for idx, prompt in enumerate(prompts):
            prompt_ids = encode_text(self.tokenizer, prompt)
            prompt_tensor = torch.tensor(prompt_ids, device=device, dtype=torch.long)
            prompt_embeds = embed(prompt_tensor).to(dtype=dtype)
            audio_tokens = projected_audio_embeddings[idx].to(dtype=dtype)
            sequences.append(torch.cat([prompt_embeds, audio_tokens], dim=0))
        input_embeds = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        attention_mask = torch.zeros(input_embeds.shape[:2], device=device, dtype=torch.long)
        for idx, sequence in enumerate(sequences):
            attention_mask[idx, : sequence.shape[0]] = 1
        return input_embeds, attention_mask

    def _forward_language_model(
        self,
        input_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Any:
        kwargs = {
            "inputs_embeds": input_embeds,
            "attention_mask": attention_mask,
            "labels": labels,
            "use_cache": False,
        }
        try:
            return self.model(**kwargs)
        except TypeError as exc:
            language_model = getattr(self.model, "language_model", None)
            if language_model is None:
                raise exc
            return language_model(**kwargs)


def load_processor_tokenizer_model(
    model_name_or_path: str,
    trust_remote_code: bool,
    torch_dtype: str | torch.dtype | None,
    device_map: str | dict[str, Any] | None,
    hf_token: str | None,
) -> tuple[Any, Any, nn.Module]:
    try:
        import transformers
        from transformers import AutoProcessor, AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise ImportError("transformers is required to load the Qwen wrapper") from exc

    processor = AutoProcessor.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code, token=hf_token
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=trust_remote_code, token=hf_token
        )
    model_class = resolve_model_class(transformers, model_name_or_path, trust_remote_code, hf_token)
    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "torch_dtype": resolve_torch_dtype(torch_dtype),
        "token": hf_token,
        "low_cpu_mem_usage": True,
    }
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = model_class.from_pretrained(model_name_or_path, **kwargs)
    model.eval()
    return processor, tokenizer, model


def resolve_model_class(
    transformers_module: Any,
    model_name_or_path: str,
    trust_remote_code: bool,
    hf_token: str | None,
) -> Any:
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception as exc:  # pragma: no cover
        raise ImportError("transformers AutoConfig/AutoModelForCausalLM are required") from exc

    architecture_names = read_architecture_names(model_name_or_path)
    if not architecture_names:
        try:
            cfg = AutoConfig.from_pretrained(
                model_name_or_path, trust_remote_code=trust_remote_code, token=hf_token
            )
            architecture_names = list(getattr(cfg, "architectures", []) or [])
        except Exception:
            architecture_names = []
    for architecture in architecture_names:
        model_class = getattr(transformers_module, architecture, None)
        if model_class is not None:
            return model_class
    if any("Audio" in name or "Omni" in name for name in architecture_names):
        raise RuntimeError(
            f"Model config requests {architecture_names}, but the installed Transformers "
            "package does not expose that class. Upgrade Transformers or install a "
            "checkpoint with trust_remote_code-compatible modeling files."
        )
    return AutoModelForCausalLM


def read_architecture_names(model_name_or_path: str) -> list[str]:
    config_path = Path(model_name_or_path) / "config.json"
    if not config_path.exists():
        return []
    try:
        return list(json.loads(config_path.read_text(encoding="utf-8")).get("architectures", []) or [])
    except json.JSONDecodeError:
        return []


def resolve_torch_dtype(dtype: str | torch.dtype | None) -> torch.dtype | str | None:
    if dtype in (None, "auto"):
        return "auto"
    if isinstance(dtype, torch.dtype):
        return dtype
    normalized = str(dtype).lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unknown torch dtype {dtype!r}")


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def get_text_embedding_layer(model: nn.Module) -> nn.Embedding:
    if hasattr(model, "get_input_embeddings"):
        embedding = model.get_input_embeddings()
        if embedding is not None:
            return embedding
    for candidate in ("language_model", "model", "text_model"):
        child = getattr(model, candidate, None)
        if child is not None and hasattr(child, "get_input_embeddings"):
            embedding = child.get_input_embeddings()
            if embedding is not None:
                return embedding
    raise RuntimeError("Could not locate the Qwen text input embedding layer")


def encode_text(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(token_id) for token_id in ids]


def detect_qwen_hidden_size_from_config(model_name_or_path: str) -> int | None:
    config_path = Path(model_name_or_path) / "config.json"
    if not config_path.exists():
        return None
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    for key_path in (
        ("hidden_size",),
        ("text_config", "hidden_size"),
        ("llm_config", "hidden_size"),
        ("language_config", "hidden_size"),
    ):
        cursor: Any = cfg
        for key in key_path:
            cursor = cursor.get(key) if isinstance(cursor, dict) else None
        if cursor is not None:
            return int(cursor)
    # Known Qwen2-Audio 7B configs in some snapshots omit text hidden_size.
    if cfg.get("model_type") == "qwen2_audio":
        return 3584
    return None
