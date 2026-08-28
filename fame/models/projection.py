from __future__ import annotations

from typing import Any

import torch
from torch import nn


class AudioProjection(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        projector_type: str = "mlp",
        num_audio_tokens: int = 64,
        dropout: float = 0.1,
        output_token_norm: float | None = None,
    ) -> None:
        super().__init__()
        self.projector_type = projector_type
        self.num_audio_tokens = int(num_audio_tokens)
        # Optional: rescale the emitted block so its mean per-token L2 norm equals this. None
        # keeps the projector's own scale.
        #
        # It exists because this projector's output scale is roughly backbone-independent while the
        # scale of the tokens it is spliced next to is not. On a backbone whose native audio tokens
        # are ordinary embedding-table rows, the expert block can land orders of magnitude above the
        # residual stream's working scale, and a block that large passes through the layers largely
        # unmodified. The rescale is per-sample on the block mean, not per-token, so relative
        # magnitudes within the block survive and only its overall scale is pinned. It adds no
        # parameters, so checkpoints stay compatible either way.
        self.output_token_norm = float(output_token_norm) if output_token_norm else None
        if projector_type != "mlp":
            raise ValueError("projector_type must be 'mlp'")
        self.projector = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, output_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_size, output_size),
        )

    @classmethod
    def from_config(cls, config: dict[str, Any], output_size: int) -> "AudioProjection":
        input_size = int(config.get("input_size", config.get("hidden_size", 512)))
        return cls(
            input_size=input_size,
            output_size=output_size,
            projector_type=str(config.get("projector_type", "mlp")),
            num_audio_tokens=int(config.get("num_audio_tokens", 64)),
            dropout=float(config.get("dropout", 0.1)),
            output_token_norm=config.get("output_token_norm"),
        )

    def _rescale(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.output_token_norm is None:
            return tokens
        mean_norm = tokens.float().norm(dim=-1).mean(dim=-1, keepdim=True).clamp_min(1e-8)
        return tokens * (self.output_token_norm / mean_norm).unsqueeze(-1).to(tokens.dtype)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = self.projector(features)
        return self._rescale(resample_sequence(projected, self.num_audio_tokens))


def resample_sequence(features: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Pool the expert feature sequence down to a fixed number of LLM tokens."""
    if num_tokens <= 0 or features.shape[1] == num_tokens:
        return features
    pooled = torch.nn.functional.adaptive_avg_pool1d(features.transpose(1, 2), num_tokens)
    return pooled.transpose(1, 2).contiguous()
