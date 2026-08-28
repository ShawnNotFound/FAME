from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from fame.data.collate import AudioMoECollator
from fame.data.manifest import AudioManifestDataset
from fame.models.moe_encoder import AudioMoEEncoder
from fame.models.projection import AudioProjection
from fame.training.checkpointing import load_stage1_checkpoint

BACKBONE_WRAPPERS = {
    "qwen": ("fame.models.backbones.qwen_audio", "QwenAudioWrapper"),
    "omni": ("fame.models.backbones.qwen25omni", "Qwen25OmniWrapper"),
    "af3": ("fame.models.backbones.audioflamingo3", "AudioFlamingo3Wrapper"),
    "voxtral": ("fame.models.backbones.voxtral", "VoxtralWrapper"),
    "ultravox": ("fame.models.backbones.ultravox", "UltravoxWrapper"),
    "gemma3n": ("fame.models.backbones.gemma3n", "Gemma3nWrapper"),
    "glm4voice": ("fame.models.backbones.glm4voice", "GLM4VoiceWrapper"),
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge, used to let a Stage 2 config override a Stage 1 config field."""
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_backbone(model_cfg: dict[str, Any], device: torch.device, hf_token: str | None = None,
                   gradient_checkpointing: bool = False):
    """Instantiate the frozen host LALM named by ``model.backbone``.

    Gradient checkpointing is on in Stage 1, where the answer loss backpropagates through the
    whole language model to reach the experts, and off from Stage 2 on, where the trainable
    parameters all sit at or after the expert block.
    """
    name = str(model_cfg.get("backbone", "qwen")).lower()
    if name not in BACKBONE_WRAPPERS:
        raise ValueError(f"unknown backbone {name!r}; expected one of {sorted(BACKBONE_WRAPPERS)}")
    module_name, class_name = BACKBONE_WRAPPERS[name]
    import importlib

    wrapper_cls = getattr(importlib.import_module(module_name), class_name)
    if name == "qwen":
        model = wrapper_cls(
            model_name_or_path=str(model_cfg["model_name_or_path"]),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
            torch_dtype=model_cfg.get("torch_dtype", "bf16"),
            gradient_checkpointing=gradient_checkpointing,
            hf_token=hf_token,
        )
    else:
        model = wrapper_cls(model_name_or_path=str(model_cfg.get("model_name_or_path", "")), hf_token=hf_token)
    return model.to(device)


def load_stage1_modules(
    config: dict[str, Any],
    device: torch.device,
    hf_token: str | None = None,
) -> tuple[dict[str, Any], Path, Any, AudioMoEEncoder, AudioProjection]:
    """Rebuild the Stage 1 artefacts (backbone, MoE encoder, projector) from a Stage 2 config.

    The MoE is built from the Stage 1 checkpoint's own config, so the expert bank always matches
    the weights being loaded.
    """
    stage1_checkpoint = Path(config["stage1"]["checkpoint"])
    checkpoint = torch.load(stage1_checkpoint, map_location="cpu", weights_only=False)
    stage1_config = deep_merge(checkpoint.get("config") or {},
                               config.get("stage1_config_overrides") or {})
    model_cfg = {**stage1_config["model"], **(config.get("model_override") or {})}
    backbone = build_backbone(model_cfg, device, hf_token)
    backbone.eval()
    hidden = int(backbone.hidden_size)
    moe_encoder = AudioMoEEncoder(stage1_config["moe"]).to(device)
    projection = AudioProjection.from_config(stage1_config["projector"], output_size=hidden).to(device)
    load_stage1_checkpoint(stage1_checkpoint, moe_encoder, projection)
    return stage1_config, stage1_checkpoint, backbone, moe_encoder, projection


def build_audio_dataloader(config: dict[str, Any], split: str = "train") -> DataLoader:
    data_cfg = config["data"]
    path = data_cfg["train_manifest"] if split == "train" else data_cfg.get("val_manifest")
    if path is None:
        raise ValueError(f"No manifest configured for split={split}")
    dataset = AudioManifestDataset(
        path,
        config.get("audio") or {},
        split=split,
        load_audio=True,
        limit=data_cfg.get("limit_train_samples" if split == "train" else "limit_val_samples"),
    )
    batch_size = int(config["training"].get("batch_size" if split == "train" else "eval_batch_size", 1))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=int(data_cfg.get("num_workers", 0)),
        collate_fn=AudioMoECollator(target_format="answer_letter"),
        pin_memory=True,
    )


def freeze_module(module: torch.nn.Module, frozen: bool = True) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(not frozen)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: (value.to(device, non_blocking=True) if torch.is_tensor(value) else value)
        for key, value in batch.items()
    }
