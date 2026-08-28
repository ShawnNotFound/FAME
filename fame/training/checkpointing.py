from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def save_stage1_checkpoint(
    output_dir: str | Path,
    moe_encoder: Any,
    projection: Any,
    optimizer: Any | None,
    step: int,
    config: dict[str, Any],
) -> Path:
    checkpoint_dir = Path(output_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"step_{step:08d}.ckpt"
    payload: dict[str, Any] = {
        "moe_encoder": moe_encoder.state_dict(),
        "projection": projection.state_dict(),
        "step": step,
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
    return path


def load_stage1_checkpoint(
    checkpoint_path: str | Path,
    moe_encoder: Any,
    projection: Any,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    moe_encoder.load_state_dict(checkpoint["moe_encoder"], strict=True)
    # The projector maps expert features to the host LLM's hidden width. Stage 1 always runs its
    # answer loss through Qwen2-Audio, so on a backbone with a different hidden size the saved
    # projector does not fit and Stage 2 starts from a fresh one -- which is what Stage 2 trains
    # anyway. The expert adapters, which are what Stage 1 is for, always load.
    try:
        projection.load_state_dict(checkpoint["projection"], strict=True)
    except RuntimeError as exc:
        if "size mismatch" not in str(exc):
            raise
        print(f"[checkpoint] projector width differs from the Stage 1 checkpoint; starting from a "
              f"fresh projector. {str(exc).splitlines()[0]}", flush=True)
    return checkpoint


def trainable_parameter_count(*modules: Any) -> int:
    return sum(
        parameter.numel()
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    )
