from __future__ import annotations

import torch
from torch import nn


class ClassificationAuxHead(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = features.mean(dim=1)
        return self.net(pooled)


class FrameAuxHead(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_labels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def build_aux_head(expert_name: str, hidden_size: int, num_labels: int, dropout: float) -> nn.Module:
    if expert_name == "structure":
        return FrameAuxHead(hidden_size, num_labels, dropout)
    return ClassificationAuxHead(hidden_size, num_labels, dropout)

