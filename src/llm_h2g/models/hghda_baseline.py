from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .hypergraph_layers import ResidualHypergraphBlock, row_normalized_sparse
from .predictor import PairPredictor


class HGHDALike(nn.Module):
    def __init__(
        self,
        num_herbs: int,
        num_compounds: int,
        num_proteins: int,
        num_diseases: int,
        hc_edges: torch.Tensor,
        pd_edges: torch.Tensor,
        compound_features: torch.Tensor,
        protein_features: torch.Tensor,
        hidden_dim: int = 64,
        num_layers: int = 5,
        dropout: float = 0.0,
        predictor: str = "mlp",
    ):
        super().__init__()
        self.num_herbs = num_herbs
        self.num_diseases = num_diseases
        self.register_buffer("hc_edges", hc_edges.long())
        self.register_buffer("pd_edges", pd_edges.long())
        self.register_buffer("compound_input", compound_features.float())
        self.register_buffer("protein_input", protein_features.float())

        self.compound_projector = nn.Linear(compound_features.shape[1], hidden_dim)
        self.protein_projector = nn.Linear(protein_features.shape[1], hidden_dim)
        self.layers = nn.ModuleList([ResidualHypergraphBlock(hidden_dim, dropout) for _ in range(num_layers)])
        self.predictor = PairPredictor(hidden_dim, hidden_dim, dropout=dropout, mode=predictor)

    def _matrices(self, device: torch.device) -> Dict[str, torch.Tensor]:
        hc_shape = (self.num_herbs, self.compound_input.shape[0])
        pd_shape = (self.protein_input.shape[0], self.num_diseases)
        return {
            "hc_c2h": row_normalized_sparse(self.hc_edges, hc_shape, transpose=False, device=device),
            "hc_h2c": row_normalized_sparse(self.hc_edges, hc_shape, transpose=True, device=device),
            "pd_d2p": row_normalized_sparse(self.pd_edges, pd_shape, transpose=False, device=device),
            "pd_p2d": row_normalized_sparse(self.pd_edges, pd_shape, transpose=True, device=device),
        }

    def encode_all(self) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        device = self.compound_input.device
        mats = self._matrices(device)
        compound = self.compound_projector(self.compound_input)
        protein = self.protein_projector(self.protein_input)
        herb_layers = []
        disease_layers = []

        for layer in self.layers:
            compound, protein, herb_edge, disease_edge = layer(
                compound,
                protein,
                mats["hc_h2c"],
                mats["hc_c2h"],
                mats["pd_p2d"],
                mats["pd_d2p"],
            )
            herb_layers.append(herb_edge)
            disease_layers.append(disease_edge)

        herb = torch.stack(herb_layers, dim=0).sum(dim=0)
        disease = torch.stack(disease_layers, dim=0).sum(dim=0)
        aux = {"compound_top": compound, "protein_top": protein, "herb_top": herb, "disease_top": disease}
        return herb, disease, aux

    def forward(self, pairs: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        herb_all, disease_all, aux = self.encode_all()
        herb = herb_all[pairs[:, 0]]
        disease = disease_all[pairs[:, 1]]
        return self.predictor(herb, disease), aux

