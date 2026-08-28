from __future__ import annotations

from typing import Any

import torch
from torch import nn

from fame.data.manifest import EXPERTS, EXPERT_TO_ID

from .experts import build_shared_adapter_expert, build_shared_backbone, parse_expert_init


class AudioMoEEncoder(nn.Module):
    """Frozen shared audio encoder + one trainable adapter per aspect expert.

    Two forward modes:
      * ``expert_ids``    one-hot / oracle routing, used in Stage 1;
      * ``routing_probs`` soft mixture over all five experts, used from Stage 2 on.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.expert_names = list(config.get("expert_names", EXPERTS))
        unknown = [name for name in self.expert_names if name not in EXPERT_TO_ID]
        if unknown:
            raise ValueError(f"Unknown expert names: {unknown}")
        self.init_cfg = parse_expert_init(config)
        self.shared_audio_backbone = build_shared_backbone(config)
        backbone_size = int(getattr(self.shared_audio_backbone, "hidden_size"))
        self.experts = nn.ModuleDict(
            {name: build_shared_adapter_expert(name, config, backbone_size) for name in self.expert_names}
        )

    def forward(
        self,
        audio: torch.Tensor,
        expert_ids: torch.Tensor | None = None,
        routing_probs: torch.Tensor | None = None,
        token_gate: Any = None,
    ) -> dict[str, Any]:
        if routing_probs is not None:
            return self._forward_soft(audio, routing_probs, token_gate)
        if expert_ids is None:
            raise ValueError("expert_ids or routing_probs must be provided")
        return self._forward_oracle(audio, expert_ids)

    def _forward_oracle(self, audio: torch.Tensor, expert_ids: torch.Tensor) -> dict[str, Any]:
        batch_size = audio.shape[0]
        selected: list[torch.Tensor | None] = [None] * batch_size
        aux_logits: dict[str, torch.Tensor] = {}
        expert_features: dict[str, torch.Tensor] = {}
        shared = self.shared_audio_backbone(audio)

        for name in self.expert_names:
            indices = (expert_ids == EXPERT_TO_ID[name]).nonzero(as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            output = self.experts[name].forward_features(shared.index_select(0, indices))
            expert_features[name] = output["features"]
            aux_logits[name] = output["aux_logits"]
            for offset, batch_idx in enumerate(indices.tolist()):
                selected[batch_idx] = output["features"][offset]

        missing = [idx for idx, item in enumerate(selected) if item is None]
        if missing:
            raise ValueError(f"No expert output was produced for batch indices {missing}")
        features = torch.stack([item for item in selected if item is not None], dim=0)
        routing = torch.zeros(batch_size, len(self.expert_names), device=audio.device, dtype=features.dtype)
        for col, name in enumerate(self.expert_names):
            routing[:, col] = (expert_ids == EXPERT_TO_ID[name]).to(features.dtype)
        return {
            "features": features,
            "expert_features": expert_features,
            "routing_probs": routing,
            "aux_logits": aux_logits,
        }

    def _forward_soft(
        self, audio: torch.Tensor, routing_probs: torch.Tensor, token_gate: Any = None
    ) -> dict[str, Any]:
        aux_logits: dict[str, torch.Tensor] = {}
        expert_features: dict[str, torch.Tensor] = {}
        all_features: list[torch.Tensor] = []
        shared = self.shared_audio_backbone(audio)
        for name in self.expert_names:
            output = self.experts[name].forward_features(shared)
            expert_features[name] = output["features"]
            aux_logits[name] = output["aux_logits"]
            all_features.append(output["features"])
        stacked = torch.stack(all_features, dim=1)                     # (B, E, T, D)
        if token_gate is None:
            weights = routing_probs[:, :, None, None].to(stacked.dtype)
        else:
            token_weights = token_gate(stacked)                        # (B, E, T)
            if token_weights.shape[:3] != stacked.shape[:3]:
                raise ValueError(f"token_gate returned {tuple(token_weights.shape)}, "
                                 f"expected {tuple(stacked.shape[:3])}")
            weights = token_weights[:, :, :, None].to(stacked.dtype)
        return {
            "features": (stacked * weights).sum(dim=1),
            "expert_features": expert_features,
            "routing_probs": routing_probs,
            "aux_logits": aux_logits,
        }
