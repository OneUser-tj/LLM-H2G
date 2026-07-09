from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Dict, List

from llm_h2g.utils import load_config


FIELDNAMES = [
    "dataset",
    "hidden_dim",
    "num_layers",
    "contrastive_weight",
    "temperature",
    "lr",
    "weight_decay",
    "batch_size",
    "epochs",
    "fold",
    "seed",
    "status",
    "auroc",
    "auprc",
    "f1",
    "precision",
    "recall",
    "seconds",
    "gpu",
    "error",
]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _base_config(dataset: str) -> Dict[str, Any]:
    if dataset == "tcm_suite":
        cfg = load_config("configs/server.yaml")
        cfg.setdefault("data", {})["path"] = "dataset.zip"
        cfg.setdefault("semantic", {})["embedding_cache"] = "cache/pubmedbert/entity_embeddings.pt"
        cfg.setdefault("training", {})["weight_decay"] = 0.00015
        cfg.setdefault("training", {})["batch_size"] = 4096
        cfg.setdefault("model", {})["num_layers"] = 4
        cfg["training"]["contrastive_weight"] = 0.004
        cfg["training"]["temperature"] = 0.9
    elif dataset == "ethnobotany":
        cfg = load_config("configs/ethnobotany.yaml")
        cfg.setdefault("training", {})["weight_decay"] = 0.0001
        cfg.setdefault("training", {})["batch_size"] = 2048
        cfg.setdefault("model", {})["num_layers"] = 4
        cfg["training"]["contrastive_weight"] = 0.008
        cfg["training"]["temperature"] = 0.1
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    cfg.setdefault("seed", 2026)
    cfg.setdefault("runtime", {})["device"] = "cuda"
    cfg.setdefault("runtime", {})["gpu_id"] = 0
    cfg.setdefault("model", {})["name"] = "llm_h2g"
    cfg["model"]["use_bridge"] = True
    cfg.setdefault("training", {})["epochs"] = 4
    cfg["training"]["lr"] = 0.0014
    cfg.setdefault("training", {})["eval_batch_size"] = 8192
    cfg.setdefault("evaluation", {})["folds"] = 5
    cfg["evaluation"]["single_fold"] = None
    cfg.setdefault("output", {}).pop("checkpoint_dir", None)
    return cfg


def run_one(dataset: str, hidden_dim: int, gpu: str, out_dir: Path) -> List[Dict[str, Any]]:
    from llm_h2g.data import load_hghda_data
    from llm_h2g.training import run_cross_validation
    from llm_h2g.utils import seed_everything

    cfg = _base_config(dataset)
    cfg["model"]["hidden_dim"] = hidden_dim
    seed = int(cfg.get("seed", 2026))
    seed_everything(seed)

    data_cfg = cfg.get("data", {})
    data = load_hghda_data(
        data_cfg.get("path", "dataset.zip"),
        max_positive=data_cfg.get("max_positive"),
        negative_ratio=float(data_cfg.get("negative_ratio", 1.0)),
        seed=seed,
    )
    rows: List[Dict[str, Any]] = []
    try:
        metrics = run_cross_validation("llm_h2g", data, cfg)
        for row in metrics:
            rows.append(
                {
                    "dataset": dataset,
                    "hidden_dim": hidden_dim,
                    "num_layers": int(cfg["model"]["num_layers"]),
                    "contrastive_weight": float(cfg["training"]["contrastive_weight"]),
                    "temperature": float(cfg["training"]["temperature"]),
                    "lr": float(cfg["training"]["lr"]),
                    "weight_decay": float(cfg["training"]["weight_decay"]),
                    "batch_size": int(cfg["training"]["batch_size"]),
                    "epochs": int(cfg["training"]["epochs"]),
                    "fold": int(float(row["fold"])),
                    "seed": seed,
                    "status": "ok",
                    "auroc": row.get("auroc"),
                    "auprc": row.get("auprc"),
                    "f1": row.get("f1"),
                    "precision": row.get("precision"),
                    "recall": row.get("recall"),
                    "seconds": row.get("seconds"),
                    "gpu": gpu,
                    "error": "",
                }
            )
    except Exception as exc:
        rows.append(
            {
                "dataset": dataset,
                "hidden_dim": hidden_dim,
                "num_layers": int(cfg["model"]["num_layers"]),
                "contrastive_weight": float(cfg["training"]["contrastive_weight"]),
                "temperature": float(cfg["training"]["temperature"]),
                "lr": float(cfg["training"]["lr"]),
                "weight_decay": float(cfg["training"]["weight_decay"]),
                "batch_size": int(cfg["training"]["batch_size"]),
                "epochs": int(cfg["training"]["epochs"]),
                "fold": "",
                "seed": seed,
                "status": "failed",
                "auroc": "",
                "auprc": "",
                "f1": "",
                "precision": "",
                "recall": "",
                "seconds": "",
                "gpu": gpu,
                "error": repr(exc),
            }
        )
    result_path = out_dir / "raw" / f"{dataset}_hidden_dim_{hidden_dim}.csv"
    _write_csv(result_path, rows)
    return rows


def worker_main(args: argparse.Namespace) -> None:
    rows = run_one(args.dataset, args.hidden_dim, os.environ.get("CUDA_VISIBLE_DEVICES", ""), Path(args.out_dir))
    _write_csv(Path(args.out_dir) / "raw" / f"{args.dataset}_hidden_dim_{args.hidden_dim}.csv", rows)


def _run_subprocess(dataset: str, hidden_dim: int, gpu: str, out_dir: Path) -> List[Dict[str, Any]]:
    log_path = out_dir / "logs" / f"{dataset}_hidden_dim_{hidden_dim}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "llm_h2g.scripts.run_hidden_dim_supplement",
        "--worker",
        "--dataset",
        dataset,
        "--hidden-dim",
        str(hidden_dim),
        "--out-dir",
        str(out_dir),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"GPU={gpu} CMD={' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    raw_path = out_dir / "raw" / f"{dataset}_hidden_dim_{hidden_dim}.csv"
    if proc.returncode != 0 or not raw_path.exists():
        return [
            {
                "dataset": dataset,
                "hidden_dim": hidden_dim,
                "num_layers": "",
                "contrastive_weight": "",
                "temperature": "",
                "lr": "",
                "weight_decay": "",
                "batch_size": "",
                "epochs": "",
                "fold": "",
                "seed": 2026,
                "status": "failed",
                "auroc": "",
                "auprc": "",
                "f1": "",
                "precision": "",
                "recall": "",
                "seconds": "",
                "gpu": gpu,
                "error": log_path.read_text(encoding="utf-8", errors="replace")[-4000:],
            }
        ]
    with raw_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def master_main(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if len(gpus) < 3:
        raise SystemExit("Please provide at least three GPUs, e.g. --gpus 5,6,7")
    specs = [
        ("tcm_suite", 256, gpus[0]),
        ("tcm_suite", 512, gpus[1]),
        ("ethnobotany", 256, gpus[2]),
        ("ethnobotany", 512, gpus[2]),
    ]
    all_rows: List[Dict[str, Any]] = []
    gpu_locks = {gpu: threading.Lock() for gpu in gpus}

    def run_locked(dataset: str, hidden_dim: int, gpu: str) -> List[Dict[str, Any]]:
        with gpu_locks[gpu]:
            return _run_subprocess(dataset, hidden_dim, gpu, out_dir)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = []
        for dataset, hidden_dim, gpu in specs:
            futures.append(pool.submit(run_locked, dataset, hidden_dim, gpu))
        for future in as_completed(futures):
            all_rows.extend(future.result())
    _write_csv(out_dir / "hidden_dim_supplement_all_folds.csv", all_rows)

    summary_rows: List[Dict[str, Any]] = []
    for dataset, hidden_dim, _gpu in specs:
        rows = [row for row in all_rows if row["dataset"] == dataset and str(row["hidden_dim"]) == str(hidden_dim)]
        ok = [row for row in rows if row["status"] == "ok"]
        base = deepcopy(ok[0] if ok else rows[0])
        for field in ["fold", "seconds", "error"]:
            base[field] = ""
        base["status"] = "ok" if len(ok) == 5 else "failed"
        for metric in ["auroc", "auprc", "f1", "precision", "recall"]:
            vals = [float(row[metric]) for row in ok if row.get(metric) not in {"", None}]
            base[metric] = sum(vals) / len(vals) if vals else ""
        summary_rows.append(base)
    _write_csv(out_dir / "hidden_dim_supplement_summary.csv", summary_rows)
    print(f"Saved supplement results to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="hidden_dim_supplement_results")
    parser.add_argument("--gpus", default="5,6,7")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dataset", choices=["tcm_suite", "ethnobotany"])
    parser.add_argument("--hidden-dim", type=int)
    args = parser.parse_args()
    if args.worker:
        worker_main(args)
    else:
        master_main(args)


if __name__ == "__main__":
    main()
