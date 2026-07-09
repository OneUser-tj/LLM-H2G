from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from llm_h2g.data import load_hghda_data
from llm_h2g.training import build_model


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            loaded = json.load(handle)
            return loaded.get("config", loaded)
        return yaml.safe_load(handle)


def load_name_table(path: str | Path | None) -> dict[str, str]:
    if not path:
        return {}
    table_path = Path(path)
    if not table_path.exists():
        return {}
    out: dict[str, str] = {}
    with table_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "id" not in reader.fieldnames or "name" not in reader.fieldnames:
            return {}
        for row in reader:
            raw_id = (row.get("id") or "").strip()
            name = (row.get("name") or "").strip()
            if raw_id and name:
                out[raw_id] = name
    return out


def inverse_mapping(mapping: dict[str, int]) -> dict[int, str]:
    return {idx: raw for raw, idx in mapping.items()}


def batched_pairs(num_herbs: int, num_diseases: int, batch_size: int, known_positive: set[tuple[int, int]]):
    pairs = []
    for h in range(num_herbs):
        for d in range(num_diseases):
            if (h, d) in known_positive:
                continue
            pairs.append((h, d))
            if len(pairs) >= batch_size:
                yield np.asarray(pairs, dtype=np.int64)
                pairs = []
    if pairs:
        yield np.asarray(pairs, dtype=np.int64)


def update_topk(
    top: list[tuple[float, int, int]],
    scores: np.ndarray,
    pairs: np.ndarray,
    top_k: int,
) -> list[tuple[float, int, int]]:
    for score, (h, d) in zip(scores.tolist(), pairs.tolist()):
        top.append((float(score), int(h), int(d)))
    top.sort(key=lambda item: item[0], reverse=True)
    if len(top) > top_k:
        del top[top_k:]
    return top


def score_with_checkpoint(
    checkpoint_path: Path,
    model_name: str,
    data,
    config: dict[str, Any],
    device: torch.device,
    batch_size: int,
    top_k: int,
    known_positive: set[tuple[int, int]],
) -> list[tuple[float, int, int]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(model_name, data, config, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    top: list[tuple[float, int, int]] = []
    with torch.no_grad():
        herb_all, disease_all, _ = model.encode_all()
        for pairs_np in batched_pairs(data.num_herbs, data.num_diseases, batch_size, known_positive):
            pairs = torch.as_tensor(pairs_np, dtype=torch.long, device=device)
            logits = model.predictor(herb_all[pairs[:, 0]], disease_all[pairs[:, 1]])
            scores = torch.sigmoid(logits).detach().cpu().numpy()
            top = update_topk(top, scores, pairs_np, top_k)
    return top


def score_ensemble(
    checkpoint_paths: list[Path],
    model_name: str,
    data,
    config: dict[str, Any],
    device: torch.device,
    batch_size: int,
    top_k: int,
    known_positive: set[tuple[int, int]],
) -> tuple[list[tuple[float, float, int, int]], list[tuple[float, float, int, int]], list[tuple[float, float, int, int]]]:
    encoded_models = []
    model = build_model(model_name, data, config, device)
    for fold_id, checkpoint_path in enumerate(checkpoint_paths, start=1):
        print(f"[case] loading and encoding fold {fold_id}/{len(checkpoint_paths)}: {checkpoint_path}", file=sys.stderr, flush=True)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.no_grad():
            herb_all, disease_all, _ = model.encode_all()
        predictor = type(model.predictor)(
            model.predictor.net[0].in_features // 3 if model.predictor.net is not None else herb_all.shape[1],
            model.predictor.net[0].out_features if model.predictor.net is not None else None,
            dropout=0.0,
            mode=model.predictor.mode,
        ).to(device)
        predictor.load_state_dict(model.predictor.state_dict())
        predictor.eval()
        encoded_models.append((herb_all.detach(), disease_all.detach(), predictor))
        print(f"[case] encoded fold {fold_id}/{len(checkpoint_paths)}", file=sys.stderr, flush=True)

    top: list[tuple[float, float, int, int]] = []
    disease_best_score = np.full(data.num_diseases, -np.inf, dtype=np.float64)
    disease_best_std = np.zeros(data.num_diseases, dtype=np.float64)
    disease_best_herb = np.full(data.num_diseases, -1, dtype=np.int64)
    herb_best_score = np.full(data.num_herbs, -np.inf, dtype=np.float64)
    herb_best_std = np.zeros(data.num_herbs, dtype=np.float64)
    herb_best_disease = np.full(data.num_herbs, -1, dtype=np.int64)
    with torch.no_grad():
        for batch_id, pairs_np in enumerate(
            batched_pairs(data.num_herbs, data.num_diseases, batch_size, known_positive), start=1
        ):
            pairs = torch.as_tensor(pairs_np, dtype=torch.long, device=device)
            fold_scores = []
            for herb_all, disease_all, predictor in encoded_models:
                logits = predictor(herb_all[pairs[:, 0]], disease_all[pairs[:, 1]])
                fold_scores.append(torch.sigmoid(logits).detach().cpu())
            score_tensor = torch.stack(fold_scores, dim=0)
            mean_scores = score_tensor.mean(dim=0).numpy()
            std_scores = score_tensor.std(dim=0, unbiased=False).numpy()
            for mean_score, std_score, (h, d) in zip(mean_scores.tolist(), std_scores.tolist(), pairs_np.tolist()):
                top.append((float(mean_score), float(std_score), int(h), int(d)))
                if mean_score > disease_best_score[d]:
                    disease_best_score[d] = mean_score
                    disease_best_std[d] = std_score
                    disease_best_herb[d] = h
                if mean_score > herb_best_score[h]:
                    herb_best_score[h] = mean_score
                    herb_best_std[h] = std_score
                    herb_best_disease[h] = d
            top.sort(key=lambda item: item[0], reverse=True)
            if len(top) > top_k:
                del top[top_k:]
            if batch_id % 20 == 0:
                print(f"[case] scored {batch_id} candidate batches", file=sys.stderr, flush=True)
    disease_top = [
        (float(disease_best_score[d]), float(disease_best_std[d]), int(disease_best_herb[d]), int(d))
        for d in range(data.num_diseases)
        if disease_best_herb[d] >= 0
    ]
    herb_top = [
        (float(herb_best_score[h]), float(herb_best_std[h]), int(h), int(herb_best_disease[h]))
        for h in range(data.num_herbs)
        if herb_best_disease[h] >= 0
    ]
    disease_top.sort(key=lambda item: item[0], reverse=True)
    herb_top.sort(key=lambda item: item[0], reverse=True)
    return top, disease_top[:top_k], herb_top[:top_k]


def write_case_table(
    output_path: Path,
    rows: list[dict[str, Any]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM-H2G case analysis with saved checkpoints.")
    parser.add_argument("--config", default="configs/ethnobotany.yaml")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--model", default="llm_h2g")
    parser.add_argument("--output-dir", default="results/case_analysis/ethnobotany")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ensemble", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    config = load_config(root / args.config)
    data_cfg = config.get("data", {})
    data = load_hghda_data(
        data_cfg.get("path", "dataset.zip"),
        max_positive=data_cfg.get("max_positive"),
        negative_ratio=float(data_cfg.get("negative_ratio", 1.0)),
        seed=int(config.get("seed", 2026)),
    )
    known_positive = {(int(h), int(d)) for h, d, y in data.hd_pairs.tolist() if int(y) == 1}
    sampled_pair_label = {(int(h), int(d)): int(y) for h, d, y in data.hd_pairs.tolist()}

    checkpoint_dir = root / args.checkpoint_dir
    checkpoint_paths = sorted(checkpoint_dir.glob(f"{args.model}_fold*.pt"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No checkpoints found under {checkpoint_dir}")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    herb_inv = inverse_mapping(data.herb_raw_to_idx)
    disease_inv = inverse_mapping(data.disease_raw_to_idx)
    text_tables = config.get("semantic", {}).get("text_tables", {})
    herb_names = load_name_table(text_tables.get("herb"))
    disease_names = load_name_table(text_tables.get("disease"))

    metadata = {
        "config": args.config,
        "checkpoint_dir": args.checkpoint_dir,
        "model": args.model,
        "num_checkpoints": len(checkpoint_paths),
        "num_herbs": data.num_herbs,
        "num_diseases": data.num_diseases,
        "known_positive_pairs": len(known_positive),
        "candidate_pairs_scored": data.num_herbs * data.num_diseases - len(known_positive),
        "top_k": args.top_k,
        "batch_size": args.batch_size,
        "device": str(device),
        "ensemble": bool(args.ensemble),
    }
    print(f"[case] metadata: {metadata}", file=sys.stderr, flush=True)

    def row(rank: int, score: float, h: int, d: int, score_std: float | None = None) -> dict[str, Any]:
        herb_id = herb_inv[h]
        disease_id = disease_inv[d]
        base = {
            "rank": rank,
            "score_mean": score,
            "score_std": "" if score_std is None else score_std,
            "herb_index": h,
            "herb_id": herb_id,
            "herb_name": herb_names.get(herb_id, herb_id),
            "disease_index": d,
            "disease_id": disease_id,
            "disease_name": disease_names.get(disease_id, disease_id),
            "sampled_pair_label": sampled_pair_label.get((h, d), ""),
            "is_known_positive": int((h, d) in known_positive),
        }
        return base

    if args.ensemble:
        top, disease_top, herb_top = score_ensemble(
            checkpoint_paths, args.model, data, config, device, args.batch_size, args.top_k, known_positive
        )
        rows = [row(i + 1, score, h, d, score_std=std) for i, (score, std, h, d) in enumerate(top)]
        write_case_table(out_dir / "top_candidates_ensemble.csv", rows)
        disease_rows = [
            row(i + 1, score, h, d, score_std=std) for i, (score, std, h, d) in enumerate(disease_top)
        ]
        write_case_table(out_dir / "top_diverse_by_disease_ensemble.csv", disease_rows)
        herb_rows = [row(i + 1, score, h, d, score_std=std) for i, (score, std, h, d) in enumerate(herb_top)]
        write_case_table(out_dir / "top_diverse_by_herb_ensemble.csv", herb_rows)
    else:
        summary_rows = []
        for checkpoint_path in checkpoint_paths:
            top = score_with_checkpoint(
                checkpoint_path, args.model, data, config, device, args.batch_size, args.top_k, known_positive
            )
            fold_name = checkpoint_path.stem.replace(f"{args.model}_", "")
            rows = [row(i + 1, score, h, d) for i, (score, h, d) in enumerate(top)]
            write_case_table(out_dir / f"top_candidates_{fold_name}.csv", rows)
            summary_rows.append(
                {
                    "fold": fold_name,
                    "checkpoint": str(checkpoint_path),
                    "top_score": rows[0]["score_mean"],
                    "top_herb_name": rows[0]["herb_name"],
                    "top_disease_name": rows[0]["disease_name"],
                }
            )
        write_case_table(out_dir / "fold_top_summary.csv", summary_rows)

    with (out_dir / "case_analysis_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
