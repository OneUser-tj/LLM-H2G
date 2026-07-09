from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


def row_normalized_sparse(
    edges: torch.Tensor,
    shape: Tuple[int, int],
    transpose: bool = False,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    if edges.numel() == 0:
        idx = torch.empty((2, 0), dtype=torch.long, device=device)
        vals = torch.empty((0,), dtype=torch.float32, device=device)
        final_shape = (shape[1], shape[0]) if transpose else shape
        return torch.sparse_coo_tensor(idx, vals, final_shape, device=device).coalesce()

    edges = edges.to(device=device, dtype=torch.long)
    row = edges[:, 1] if transpose else edges[:, 0]
    col = edges[:, 0] if transpose else edges[:, 1]
    final_shape = (shape[1], shape[0]) if transpose else shape
    deg = torch.bincount(row, minlength=final_shape[0]).float().clamp_min(1.0)
    vals = 1.0 / deg[row]
    idx = torch.stack([row, col], dim=0)
    return torch.sparse_coo_tensor(idx, vals, final_shape, device=device).coalesce()


class ResidualHypergraphBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.compound_linear = nn.Linear(dim, dim)
        self.protein_linear = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        compound: torch.Tensor,
        protein: torch.Tensor,
        hc_h2c: torch.Tensor,
        hc_c2h: torch.Tensor,
        pd_p2d: torch.Tensor,
        pd_d2p: torch.Tensor,
        cp_c2p: torch.Tensor | None = None,
        cp_p2c: torch.Tensor | None = None,
        use_bridge: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        herb_edge = torch.sparse.mm(hc_c2h, compound)
        compound_msg = torch.sparse.mm(hc_h2c, herb_edge)

        disease_edge = torch.sparse.mm(pd_p2d, protein)
        protein_msg = torch.sparse.mm(pd_d2p, disease_edge)

        if use_bridge and cp_c2p is not None and cp_p2c is not None:
            compound_msg = compound_msg + torch.sparse.mm(cp_p2c, protein)
            protein_msg = protein_msg + torch.sparse.mm(cp_c2p, compound)

        compound = F.leaky_relu(self.compound_linear(compound_msg)) + compound
        protein = F.leaky_relu(self.protein_linear(protein_msg)) + protein
        compound = F.normalize(self.dropout(compound), dim=-1)
        protein = F.normalize(self.dropout(protein), dim=-1)
        return compound, protein, herb_edge, disease_edge

