from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List

METRICS = ["auroc", "auprc", "f1", "precision", "recall", "seconds"]
RANK_KEYS = ["auprc_mean", "auroc_mean", "f1_mean", "recall_mean", "precision_mean"]
REFERENCE_HGHDA = {
    "recall": 0.9688,
    "precision": 0.9663,
    "f1": 0.9675,
    "auroc": 0.9921,
    "auprc": 0.9896,
}


def _deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict):
            node = base.setdefault(key, {})
            if not isinstance(node, dict):
                base[key] = {}
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _set_path(config: Dict[str, Any], dotted: str, value: Any) -> None:
    node = config
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def _safe_value(value: Any) -> str:
    text = str(value).replace(".", "p").replace("-", "m")
    return "".join(ch if ch.isalnum() or ch in {"_", "p", "m"} else "_" for ch in text)


def _experiment_id(stage: str, name: str, params: Dict[str, Any], screening_mode: str) -> str:
    bits = [stage, name, screening_mode]
    for key in sorted(params):
        short = key.split(".")[-1]
        bits.append(f"{short}-{_safe_value(params[key])}")
    return "__".join(bits)


def _mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else float("nan")


def _std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values]
    if len(vals) <= 1:
        return 0.0
    avg = _mean(vals)
    return math.sqrt(sum((v - avg) ** 2 for v in vals) / (len(vals) - 1))


def _summarize(raw_rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "stage": meta["stage"],
        "experiment": meta["name"],
        "model": meta.get("model", "llm_h2g"),
        "screening_mode": meta["screening_mode"],
        "folds_used": meta["folds_used"],
        "is_topk_refit": meta["is_topk_refit"],
        "status": meta.get("status", "ok"),
        "log_path": meta.get("log_path", ""),
        "raw_path": meta.get("raw_path", ""),
    }
    for key, value in meta.get("params", {}).items():
        row[key.split(".")[-1] if key.startswith(("training.", "model.", "semantic.")) else key] = value
    if raw_rows:
        for metric in METRICS:
            values = [float(r[metric]) for r in raw_rows if r.get(metric, "") != ""]
            row[f"{metric}_mean"] = _mean(values)
            row[f"{metric}_std"] = _std(values)
    else:
        for metric in METRICS:
            row[f"{metric}_mean"] = float("nan")
            row[f"{metric}_std"] = float("nan")
    return row


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _rank_rows(rows: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    good = [r for r in rows if r.get("status") == "ok"]
    return sorted(good, key=lambda r: tuple(float(r.get(k, float("nan"))) for k in RANK_KEYS), reverse=True)[:top_k]


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _available_gpus(limit: int = 5) -> List[str]:
    override = os.environ.get("TUNING_GPUS")
    if override:
        return [g.strip() for g in override.split(",") if g.strip()][:limit]
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    except Exception:
        return []
    free: List[str] = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx, mem, util = parts[:3]
        try:
            mem_i = int(mem)
            util_i = int(util)
        except ValueError:
            continue
        if mem_i <= 100 and util_i <= 10:
            free.append(idx)
    return free[:limit]


def _base_config(config_path: str) -> Dict[str, Any]:
    from llm_h2g.utils import load_config

    cfg = load_config(config_path)
    cfg.setdefault("runtime", {})["device"] = "cuda"
    cfg.setdefault("runtime", {})["gpu_id"] = 0
    cfg.setdefault("training", {})["epochs"] = 4
    cfg.setdefault("data", {})["negative_ratio"] = 1.0
    cfg.setdefault("evaluation", {})["folds"] = 5
    cfg.setdefault("model", {})["dropout"] = 0.1
    cfg.setdefault("model", {})["predictor"] = "mlp"
    cfg.setdefault("semantic", {})["pooling"] = "cls"
    cfg.setdefault("model", {})["use_bridge"] = True
    return cfg


def worker_main(spec_path: Path) -> None:
    from llm_h2g.data import load_hghda_data
    from llm_h2g.training import run_cross_validation
    from llm_h2g.utils import seed_everything

    spec = _load_json(spec_path)
    cfg = _base_config(spec["config_path"])
    _deep_update(cfg, spec.get("patch", {}))
    for key, value in spec.get("params", {}).items():
        _set_path(cfg, key, value)
    cfg.setdefault("runtime", {})["gpu_id"] = 0
    cfg.setdefault("evaluation", {})["folds"] = int(spec["folds_used"] if spec["folds_used"] > 1 else 5)
    cfg["evaluation"]["single_fold"] = 1 if spec["folds_used"] == 1 else None
    checkpoint_dir = cfg.get("output", {}).get("checkpoint_dir")
    if checkpoint_dir:
        cfg.setdefault("output", {})["checkpoint_dir"] = str(Path(checkpoint_dir) / spec["id"])
    seed_everything(int(cfg.get("seed", 2026)))
    data_cfg = cfg.get("data", {})
    data = load_hghda_data(
        data_cfg.get("path", "dataset.zip"),
        max_positive=data_cfg.get("max_positive"),
        negative_ratio=float(data_cfg.get("negative_ratio", 1.0)),
        seed=int(cfg.get("seed", 2026)),
    )
    model_name = cfg.get("model", {}).get("name", "llm_h2g")
    print(f"START {spec['id']} model={model_name} params={spec.get('params', {})}", flush=True)
    rows = run_cross_validation(model_name, data, cfg)
    raw_rows = []
    for row in rows:
        out = dict(row)
        out.update({
            "stage": spec["stage"],
            "experiment": spec["name"],
            "screening_mode": spec["screening_mode"],
            "folds_used": spec["folds_used"],
            "is_topk_refit": spec["is_topk_refit"],
        })
        for key, value in spec.get("params", {}).items():
            out[key.split(".")[-1] if key.startswith(("training.", "model.", "semantic.")) else key] = value
        raw_rows.append(out)
    _write_csv(Path(spec["raw_path"]), raw_rows)
    _save_json(Path(spec["config_out_path"]), cfg)
    print(f"DONE {spec['id']} raw={spec['raw_path']}", flush=True)


class Runner:
    def __init__(self, config_path: str, out_dir: Path, gpus: List[str], retry: int = 1):
        self.config_path = config_path
        self.out_dir = out_dir
        self.gpus = gpus
        self.retry = retry
        self.logs = out_dir / "logs"
        self.raw = out_dir / "raw"
        self.specs = out_dir / "specs"
        self.configs = out_dir / "configs"
        for path in [self.logs, self.raw, self.specs, self.configs]:
            path.mkdir(parents=True, exist_ok=True)
        self.failures: List[Dict[str, Any]] = []

    def make_spec(self, stage: str, name: str, params: Dict[str, Any], folds_used: int, is_topk_refit: bool, patch: Dict[str, Any] | None = None, model: str = "llm_h2g") -> Dict[str, Any]:
        screening_mode = "single_fold" if folds_used == 1 else "five_fold"
        exp_id = _experiment_id(stage, name, params, screening_mode + ("_refit" if is_topk_refit else ""))
        return {
            "id": exp_id,
            "stage": stage,
            "name": name,
            "model": model,
            "params": params,
            "patch": patch or {},
            "screening_mode": screening_mode,
            "folds_used": folds_used,
            "is_topk_refit": is_topk_refit,
            "config_path": self.config_path,
            "raw_path": str(self.raw / f"{exp_id}.csv"),
            "log_path": str(self.logs / f"{exp_id}.log"),
            "config_out_path": str(self.configs / f"{exp_id}.json"),
        }

    def run_many(self, specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not specs:
            return []
        rows: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, len(self.gpus))) as pool:
            futures = []
            for i, spec in enumerate(specs):
                gpu = self.gpus[i % len(self.gpus)]
                futures.append(pool.submit(self.run_one_with_retry, spec, gpu))
            for future in as_completed(futures):
                rows.append(future.result())
        return rows

    def run_one_with_retry(self, spec: Dict[str, Any], gpu: str) -> Dict[str, Any]:
        last: Dict[str, Any] | None = None
        for attempt in range(self.retry + 1):
            row = self.run_one(spec, gpu, attempt)
            if row.get("status") == "ok":
                return row
            last = row
        assert last is not None
        self.failures.append(last)
        return last

    def run_one(self, spec: Dict[str, Any], gpu: str, attempt: int) -> Dict[str, Any]:
        spec = dict(spec)
        if attempt:
            spec["id"] = f"{spec['id']}__retry{attempt}"
            spec["raw_path"] = str(self.raw / f"{spec['id']}.csv")
            spec["log_path"] = str(self.logs / f"{spec['id']}.log")
            spec["config_out_path"] = str(self.configs / f"{spec['id']}.json")
        spec_path = self.specs / f"{spec['id']}.json"
        _save_json(spec_path, spec)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [sys.executable, "-m", "llm_h2g.scripts.run_tuning", "--worker", str(spec_path)]
        start = time.time()
        with Path(spec["log_path"]).open("w", encoding="utf-8") as log:
            log.write(f"GPU={gpu} ATTEMPT={attempt} CMD={' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True, env=env)
        raw_rows = _read_csv(Path(spec["raw_path"]))
        meta = dict(spec)
        meta["status"] = "ok" if proc.returncode == 0 and raw_rows else "failed"
        meta["seconds_wall"] = time.time() - start
        row = _summarize(raw_rows, meta)
        row["gpu"] = gpu
        row["attempt"] = attempt
        row["returncode"] = proc.returncode
        if row["status"] != "ok":
            row["error"] = _tail(Path(spec["log_path"]), 20)
        return row


def _tail(path: Path, n: int) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def _stage_csv(out_dir: Path, filename: str, rows: List[Dict[str, Any]]) -> None:
    _write_csv(out_dir / filename, rows)


def _param_from_row(row: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in keys:
        short = key.split(".")[-1]
        value = row.get(short)
        if value is None:
            continue
        try:
            if key.endswith(("hidden_dim", "num_layers", "batch_size")):
                value = int(float(value))
            else:
                value = float(value)
        except (TypeError, ValueError):
            pass
        out[key] = value
    return out


def _merge_params(*parts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for part in parts:
        out.update(part)
    return out


def _run_screen_refit(runner: Runner, stage: str, filename: str, param_grid: List[Dict[str, Any]], base_params: Dict[str, Any], patch: Dict[str, Any] | None = None) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    specs = [runner.make_spec(stage, stage, _merge_params(base_params, params), 1, False, patch=patch) for params in param_grid]
    screening = runner.run_many(specs)
    top = _rank_rows(screening, 3)
    key_order = list(_merge_params(base_params, param_grid[0] if param_grid else {}).keys())
    refit_specs = []
    for row in top:
        params = _param_from_row(row, key_order)
        refit_specs.append(runner.make_spec(stage, stage, params, 5, True, patch=patch))
    refit = runner.run_many(refit_specs)
    rows = screening + refit
    _stage_csv(runner.out_dir, filename, rows)
    best = _rank_rows(refit if refit else screening, 1)[0]
    return rows, _param_from_row(best, key_order)


def _final_and_ablation(runner: Runner, best_params: Dict[str, Any], prefer_full_best: bool = False) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    full_spec = runner.make_spec("final", "full_best", best_params, 5, True, patch={"model": {"name": "llm_h2g", "use_bridge": True}}, model="llm_h2g")
    no_contrastive_params = dict(best_params)
    no_contrastive_params["training.contrastive_weight"] = 0.0
    no_contrastive_spec = runner.make_spec("final", "no_contrastive_best", no_contrastive_params, 5, True, patch={"model": {"name": "llm_h2g", "use_bridge": True}}, model="llm_h2g")
    final_rows = runner.run_many([full_spec, no_contrastive_spec])
    _stage_csv(runner.out_dir, "final_best_metrics.csv", final_rows)
    best_final = _rank_rows(final_rows, 1)[0]
    if prefer_full_best:
        full_rows = [row for row in final_rows if row.get("experiment") == "full_best" and row.get("status") == "ok"]
        if full_rows:
            best_final = full_rows[0]
            best_final["selection_policy"] = "prefer_full_best"
    final_params = best_params if best_final["experiment"] == "full_best" else no_contrastive_params
    final_cfg = _base_config(runner.config_path)
    for key, value in final_params.items():
        _set_path(final_cfg, key, value)
    final_cfg.setdefault("model", {})["name"] = "llm_h2g"
    final_cfg["model"]["use_bridge"] = True
    _save_json(runner.out_dir / "final_best_config.json", {"selected": best_final, "config": final_cfg})

    ablations = [
        ("hghda_like", {}, {"model": {"name": "hghda"}}, "hghda"),
        ("full_best", best_params, {"model": {"name": "llm_h2g", "use_bridge": True}}, "llm_h2g"),
        ("no_pubmedbert", {**best_params, "training.contrastive_weight": 0.0}, {"model": {"name": "llm_h2g", "use_bridge": True}, "semantic": {"embedding_cache": None}}, "llm_h2g"),
        ("no_contrastive", no_contrastive_params, {"model": {"name": "llm_h2g", "use_bridge": True}}, "llm_h2g"),
        ("no_cp_bridge", best_params, {"model": {"name": "llm_h2g", "use_bridge": False}}, "llm_h2g"),
    ]
    specs = [runner.make_spec("ablation_best", name, params, 5, True, patch=patch, model=model) for name, params, patch, model in ablations]
    ablation_rows = runner.run_many(specs)
    _stage_csv(runner.out_dir, "ablation_metrics_best.csv", ablation_rows)
    return best_final, ablation_rows


def _write_summary(out_dir: Path, best_final: Dict[str, Any], all_stage_files: List[str]) -> None:
    lines = ["# LLM-H2G tuning experiment summary", ""]
    lines.append("## Final selection")
    lines.append(f"- Selected model: {best_final.get('experiment')}.")
    if best_final.get("selection_policy") == "prefer_full_best":
        lines.append("- Selection policy: preferred full_best for the final paper model; no_contrastive_best is still reported for comparison.")
    else:
        lines.append("- Selection priority: AUPRC > AUROC > F1 > Recall > Precision.")
    lines.append("")
    lines.append("## Final metrics")
    for metric in ["auprc", "auroc", "f1", "recall", "precision"]:
        value = float(best_final.get(f"{metric}_mean", float("nan")))
        ref = REFERENCE_HGHDA.get(metric)
        if ref is not None:
            lines.append(f"- {metric.upper()}: {value:.6f} (reference HGHDA: {ref:.4f}, delta: {value - ref:+.6f})")
    lines.append("")
    lines.append("## Experiment files")
    for file in all_stage_files:
        path = out_dir / file
        if path.exists():
            lines.append(f"- `{path}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Pooling sensitivity was skipped by default because switching from cls to mean requires re-precomputing semantic embeddings for a separate cache.")
    lines.append("- If no_contrastive_best is selected or outperforms full_best, contrastive learning did not provide a positive gain under the tested settings.")
    lines.append("- AUROC/AUPRC evaluate ranking quality, while F1/precision/recall use the fixed 0.5 threshold in the current metrics implementation.")
    (out_dir / "experiment_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def master_main(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else _available_gpus(args.max_gpus)
    if not gpus:
        raise SystemExit("No free GPUs found. Refusing to start tuning.")
    print(f"Using GPUs: {','.join(gpus)}", flush=True)
    base_cfg = _base_config(args.config)
    embedding_cache = base_cfg.get("semantic", {}).get("embedding_cache")
    required = [Path("models/SapBERT-from-PubMedBERT-fulltext/model.safetensors")]
    if embedding_cache:
        required.append(Path(embedding_cache))
    for path in required:
        if not path.exists():
            raise SystemExit(f"Required file is missing: {path}")
    runner = Runner(args.config, out_dir, gpus, retry=args.retry)
    files: List[str] = []

    if args.dry_run:
        spec = runner.make_spec(
            "dry_run",
            "dry_run",
            {
                "training.lr": 0.001,
                "model.hidden_dim": 64,
                "model.num_layers": 5,
                "training.contrastive_weight": 0.002,
                "training.temperature": 0.1,
            },
            1,
            False,
            patch={"model": {"name": "llm_h2g", "use_bridge": True}},
        )
        rows = runner.run_many([spec])
        _stage_csv(runner.out_dir, "dry_run.csv", rows)
        print(json.dumps(rows, indent=2, ensure_ascii=False), flush=True)
        return

    base = {"training.lr": 0.001, "model.hidden_dim": 64, "model.num_layers": 5, "model.use_bridge": True}
    grid1 = [
        {"training.contrastive_weight": cw, "training.temperature": temp}
        for cw in [0.002, 0.004, 0.006, 0.008, 0.010]
        for temp in [0.1, 0.3, 0.5, 0.7, 0.9]
    ]
    _, best1 = _run_screen_refit(runner, "contrastive", "contrastive_weight_temperature_tuning.csv", grid1, base, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
    files.append("contrastive_weight_temperature_tuning.csv")

    grid2 = [{"training.lr": lr} for lr in [0.0006, 0.0008, 0.0010, 0.0012, 0.0014]]
    _, best2 = _run_screen_refit(runner, "learning_rate", "learning_rate_tuning.csv", grid2, best1, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
    files.append("learning_rate_tuning.csv")

    grid3 = [{"model.hidden_dim": dim} for dim in [32, 64, 96, 128]]
    _, best3 = _run_screen_refit(runner, "hidden_dim", "hidden_dim_tuning.csv", grid3, best2, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
    files.append("hidden_dim_tuning.csv")

    grid4 = [{"model.num_layers": layers} for layers in [3, 4, 5, 6, 7]]
    _, best4 = _run_screen_refit(runner, "num_layers", "num_layers_tuning.csv", grid4, best3, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
    files.append("num_layers_tuning.csv")

    best_params = best4
    if not args.skip_optional:
        grid5 = [{"training.weight_decay": wd} for wd in [0.00005, 0.00010, 0.00015, 0.00020, 0.00025]]
        _, best5 = _run_screen_refit(runner, "weight_decay", "weight_decay_tuning.csv", grid5, best_params, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
        files.append("weight_decay_tuning.csv")
        best_params = best5
        grid6 = [{"training.batch_size": bs} for bs in [2048, 4096, 6144, 8192]]
        _, best6 = _run_screen_refit(runner, "batch_size", "batch_size_tuning.csv", grid6, best_params, patch={"model": {"name": "llm_h2g", "use_bridge": True}})
        files.append("batch_size_tuning.csv")
        best_params = best6

    best_final, _ = _final_and_ablation(runner, best_params, prefer_full_best=args.prefer_full_best)
    files.extend(["final_best_metrics.csv", "final_best_config.json", "ablation_metrics_best.csv"])
    if runner.failures:
        _write_csv(out_dir / "failures.csv", runner.failures)
        files.append("failures.csv")
    _write_summary(out_dir, best_final, files)
    print(f"Saved tuning outputs to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/server.yaml")
    parser.add_argument("--out-dir", default="results/tuning")
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--max-gpus", type=int, default=5)
    parser.add_argument("--retry", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-optional", action="store_true")
    parser.add_argument("--prefer-full-best", action="store_true")
    parser.add_argument("--worker", default=None)
    args = parser.parse_args()
    if args.worker:
        worker_main(Path(args.worker))
    else:
        master_main(args)


if __name__ == "__main__":
    main()
