from __future__ import annotations

import torch
from torch import nn


class PairPredictor(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0, mode: str = "mlp"):
        super().__init__()
        self.mode = mode
        if mode == "dot":
            self.net = None
        else:
            hidden_dim = hidden_dim or dim
            self.net = nn.Sequential(
                nn.Linear(dim * 3, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, herb: torch.Tensor, disease: torch.Tensor) -> torch.Tensor:
        if self.mode == "dot":
            return (herb * disease).sum(dim=-1)
        features = torch.cat([herb, disease, herb * disease], dim=-1)
        return self.net(features).squeeze(-1)

