from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from fame.data.manifest import EXPERT_TO_ID


def compute_total_loss(
    llm_loss: torch.Tensor,
    moe_outputs: dict[str, Any],
    batch: dict[str, Any],
    loss_config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage 1 objective: answer loss plus the per-aspect classification loss."""
    aux_loss = compute_aux_loss(moe_outputs, batch).to(llm_loss.device)
    total = llm_loss + float(loss_config.get("lambda_aux", 0.0)) * aux_loss
    return total, {"lm_answer": llm_loss, "aux": aux_loss, "total": total}


def compute_aux_loss(moe_outputs: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
    """Cross-entropy of each expert's auxiliary head against its own aspect labels.

    Only the experts present in the batch contribute, so every head is optimised solely
    against its own corpus.
    """
    aux_logits = moe_outputs.get("aux_logits") or {}
    labels = batch.get("labels")
    if not aux_logits or labels is None:
        return moe_outputs["features"].sum() * 0.0

    expert_ids = batch["expert_ids"].to(labels.device)
    losses: list[torch.Tensor] = []
    for expert_name, logits in aux_logits.items():
        mask = expert_ids == EXPERT_TO_ID[expert_name]
        if not bool(mask.any()):
            continue
        selected = labels[mask]
        if logits.shape[0] == labels.shape[0]:
            # soft routing runs every expert on every row; oracle routing already sub-selected
            logits = logits[mask]
        # rows without an aspect class carry -100; an all-ignored batch would give nan
        if selected.numel() == 0 or not bool((selected != -100).any()):
            continue
        if logits.ndim == 3:
            # the structure head is per-frame; its aspect label is clip-level
            logits = logits.mean(dim=1)
        losses.append(F.cross_entropy(logits, selected.to(logits.device)))

    if not losses:
        return moe_outputs["features"].sum() * 0.0
    return torch.stack(losses).mean()
