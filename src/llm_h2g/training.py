from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

from .data import HeteroGraphData, make_cold_start_folds, make_round_robin_folds, make_stratified_folds
from .losses import info_nce_loss
from .models import HGHDALike, LLMH2G
from .utils.metrics import binary_metrics


def _device(config: Dict[str, Any]) -> torch.device:
    requested = config.get("runtime", {}).get("device", "cuda")
    gpu_id = config.get("runtime", {}).get("gpu_id", 0)
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")


def _load_semantic_features(path: Optional[str], device: torch.device) -> Optional[Dict[str, torch.Tensor]]:
    if not path:
        return None
    tensor_path = Path(path)
    if not tensor_path.exists():
        return None
    loaded = torch.load(tensor_path, map_location=device)
    return {key: value.to(device).float() for key, value in loaded.items()}


def build_model(model_name: str, data: HeteroGraphData, config: Dict[str, Any], device: torch.device):
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    hidden_dim = int(model_cfg.get("hidden_dim", 64))
    kwargs = dict(
        num_herbs=data.num_herbs,
        num_compounds=data.num_compounds,
        num_proteins=data.num_proteins,
        num_diseases=data.num_diseases,
        hc_edges=torch.as_tensor(data.hc_edges, device=device),
        pd_edges=torch.as_tensor(data.pd_edges, device=device),
        compound_features=data.compound_features.to(device),
        protein_features=data.protein_features.to(device),
        hidden_dim=hidden_dim,
        num_layers=int(model_cfg.get("num_layers", 5)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        predictor=str(model_cfg.get("predictor", "mlp")),
    )
    if model_name == "hghda":
        return HGHDALike(**kwargs).to(device)
    if model_name == "llm_h2g":
        semantic = _load_semantic_features(config.get("semantic", {}).get("embedding_cache"), device)
        if semantic is None and train_cfg.get("synthetic_semantic_for_smoke", False):
            gen = torch.Generator(device=device).manual_seed(int(config.get("seed", 2026)))
            semantic = {
                "herb": torch.randn(data.num_herbs, hidden_dim, generator=gen, device=device),
                "compound": torch.randn(data.num_compounds, hidden_dim, generator=gen, device=device),
                "protein": torch.randn(data.num_proteins, hidden_dim, generator=gen, device=device),
                "disease": torch.randn(data.num_diseases, hidden_dim, generator=gen, device=device),
            }
        return LLMH2G(
            **kwargs,
            cp_edges=torch.as_tensor(data.cp_edges, device=device),
            semantic_features=semantic,
            use_bridge=bool(model_cfg.get("use_bridge", True)),
        ).to(device)
    raise ValueError(f"Unknown model: {model_name}")


def _batch_iter(indices: np.ndarray, batch_size: int, shuffle: bool, seed: int):
    idx = np.asarray(indices).copy()
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    for start in range(0, len(idx), batch_size):
        yield idx[start : start + batch_size]


def _contrastive_from_aux(aux: Dict[str, torch.Tensor], pairs: torch.Tensor, temperature: float) -> torch.Tensor:
    losses = []
    herb_sem = aux.get("herb_sem")
    disease_sem = aux.get("disease_sem")
    if herb_sem is not None:
        herb_ids = torch.unique(pairs[:, 0])
        losses.append(info_nce_loss(herb_sem[herb_ids], aux["herb_top"][herb_ids], temperature))
    if disease_sem is not None:
        disease_ids = torch.unique(pairs[:, 1])
        losses.append(info_nce_loss(disease_sem[disease_ids], aux["disease_top"][disease_ids], temperature))
    if not losses:
        return pairs.new_tensor(0.0, dtype=torch.float32)
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, pairs: np.ndarray, batch_size: int, device: torch.device) -> Dict[str, float]:
    model.eval()
    scores = []
    labels = []
    for batch_idx in _batch_iter(np.arange(len(pairs)), batch_size, shuffle=False, seed=0):
        batch = torch.as_tensor(pairs[batch_idx, :2], dtype=torch.long, device=device)
        logits, _ = model(batch)
        scores.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(pairs[batch_idx, 2])
    return binary_metrics(np.concatenate(labels), np.concatenate(scores))


def train_one_fold(
    model_name: str,
    data: HeteroGraphData,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    config: Dict[str, Any],
    fold_id: int,
) -> Dict[str, float]:
    device = _device(config)
    train_cfg = config.get("training", {})
    model = build_model(model_name, data, config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 0.001)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    batch_size = int(train_cfg.get("batch_size", 4096))
    epochs = int(train_cfg.get("epochs", 5))
    # Sparse hypergraph propagation is kept in fp32 because torch sparse mm does
    # not reliably support autocast/half across CUDA builds.
    amp = False
    scaler = GradScaler(enabled=amp)
    contrastive_weight = float(train_cfg.get("contrastive_weight", 0.1 if model_name == "llm_h2g" else 0.0))
    temperature = float(train_cfg.get("temperature", 0.2))
    pairs = data.hd_pairs

    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_idx in _batch_iter(train_idx, batch_size, shuffle=True, seed=int(config.get("seed", 2026)) + epoch):
            batch_np = pairs[batch_idx]
            batch_pairs = torch.as_tensor(batch_np[:, :2], dtype=torch.long, device=device)
            batch_labels = torch.as_tensor(batch_np[:, 2], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=amp):
                logits, aux = model(batch_pairs)
                loss = F.binary_cross_entropy_with_logits(logits, batch_labels)
                if contrastive_weight > 0:
                    loss = loss + contrastive_weight * _contrastive_from_aux(aux, batch_pairs, temperature)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu())
        print(f"fold={fold_id} epoch={epoch + 1}/{epochs} loss={total_loss:.4f}")

    metrics = evaluate(model, pairs[test_idx], int(train_cfg.get("eval_batch_size", batch_size)), device)
    metrics["fold"] = float(fold_id)
    metrics["seconds"] = float(time.time() - start_time)

    checkpoint_dir = config.get("output", {}).get("checkpoint_dir")
    if checkpoint_dir:
        checkpoint_path = Path(checkpoint_dir) / f"{model_name}_fold{fold_id}.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "fold": fold_id,
                "metrics": metrics,
                "config": config,
                "state_dict": model.state_dict(),
            },
            checkpoint_path,
        )
        metrics["checkpoint_path"] = str(checkpoint_path)
    return metrics


def run_cross_validation(model_name: str, data: HeteroGraphData, config: Dict[str, Any]) -> list[Dict[str, float]]:
    eval_cfg = config.get("evaluation", {})
    n_splits = int(eval_cfg.get("folds", 5))
    fold_mode = eval_cfg.get("fold_mode", "stratified")
    if fold_mode == "hghda":
        folds = make_round_robin_folds(len(data.hd_pairs), n_splits)
    elif fold_mode == "cold":
        inv_herb = {idx: raw for raw, idx in data.herb_raw_to_idx.items()}
        pair_herbs = [inv_herb[int(h)] for h in data.hd_pairs[:, 0]]
        folds = make_cold_start_folds(
            pair_herbs,
            n_splits,
            seed=int(eval_cfg.get("fold_seed", 42)),
        )
    elif fold_mode == "stratified":
        folds = make_stratified_folds(
            data.hd_pairs[:, 2],
            n_splits=n_splits,
            seed=int(config.get("seed", 2026)),
        )
    else:
        raise ValueError(f"Unsupported evaluation fold_mode: {fold_mode!r}")
    requested_fold = config.get("evaluation", {}).get("single_fold")
    results = []
    for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
        if requested_fold is not None and int(requested_fold) != fold_id:
            continue
        results.append(train_one_fold(model_name, data, train_idx, test_idx, config, fold_id))
    return results
