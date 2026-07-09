from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .hghda_baseline import HGHDALike
from .hypergraph_layers import row_normalized_sparse


class LLMH2G(HGHDALike):
    def __init__(
        self,
        *args,
        cp_edges: torch.Tensor,
        semantic_features: Optional[Dict[str, torch.Tensor]] = None,
        use_bridge: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.register_buffer("cp_edges", cp_edges.long())
        self.use_bridge = use_bridge
        self.semantic_features = nn.ParameterDict()
        self.semantic_projectors = nn.ModuleDict()
        self.hidden_dim = self.compound_projector.out_features

        if semantic_features:
            for key, tensor in semantic_features.items():
                clean_key = key.replace("-", "_")
                self.semantic_features[clean_key] = nn.Parameter(tensor.float(), requires_grad=False)
                self.semantic_projectors[clean_key] = nn.Linear(tensor.shape[1], self.hidden_dim)

    def _semantic(self, key: str) -> Optional[torch.Tensor]:
        clean_key = key.replace("-", "_")
        if clean_key not in self.semantic_features:
            return None
        return self.semantic_projectors[clean_key](self.semantic_features[clean_key])

    def _bridge_matrices(self, device: torch.device) -> Dict[str, torch.Tensor]:
        cp_shape = (self.compound_input.shape[0], self.protein_input.shape[0])
        return {
            "cp_c2p": row_normalized_sparse(self.cp_edges, cp_shape, transpose=True, device=device),
            "cp_p2c": row_normalized_sparse(self.cp_edges, cp_shape, transpose=False, device=device),
        }

    def encode_all(self) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        device = self.compound_input.device
        mats = self._matrices(device)
        bridge = self._bridge_matrices(device)

        compound_sem = self._semantic("compound")
        protein_sem = self._semantic("protein")
        herb_sem = self._semantic("herb")
        disease_sem = self._semantic("disease")

        compound = compound_sem if compound_sem is not None else self.compound_projector(self.compound_input)
        protein = protein_sem if protein_sem is not None else self.protein_projector(self.protein_input)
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
                bridge["cp_c2p"],
                bridge["cp_p2c"],
                use_bridge=self.use_bridge,
            )
            herb_layers.append(herb_edge)
            disease_layers.append(disease_edge)

        herb = torch.stack(herb_layers, dim=0).sum(dim=0)
        disease = torch.stack(disease_layers, dim=0).sum(dim=0)
        if herb_sem is not None:
            herb = herb + herb_sem
        if disease_sem is not None:
            disease = disease + disease_sem

        aux = {
            "compound_sem": compound_sem,
            "protein_sem": protein_sem,
            "herb_sem": herb_sem,
            "disease_sem": disease_sem,
            "compound_top": compound,
            "protein_top": protein,
            "herb_top": herb,
            "disease_top": disease,
        }
        return herb, disease, aux

