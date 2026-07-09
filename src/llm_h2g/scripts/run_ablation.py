from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from pathlib import Path

from llm_h2g.data import load_hghda_data
from llm_h2g.training import run_cross_validation
from llm_h2g.utils import load_config, seed_everything
from llm_h2g.utils.io import ensure_dir


ABLATIONS = {
    "hghda_like": {"model": {"name": "hghda"}},
    "full": {"model": {"name": "llm_h2g", "use_bridge": True}, "training": {"contrastive_weight": 0.1}},
    "no_pubmedbert": {
        "model": {"name": "llm_h2g", "use_bridge": True},
        "semantic": {"embedding_cache": None},
        "training": {"contrastive_weight": 0.0},
    },
    "no_contrastive": {"model": {"name": "llm_h2g", "use_bridge": True}, "training": {"contrastive_weight": 0.0}},
    "no_cp_bridge": {"model": {"name": "llm_h2g", "use_bridge": False}, "training": {"contrastive_weight": 0.1}},
}


def _deep_update(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict):
            base.setdefault(key, {})
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    base_config = load_config(args.config)
    seed_everything(int(base_config.get("seed", 2026)))
    data = load_hghda_data(
        base_config.get("data", {}).get("path", "dataset.zip"),
        max_positive=base_config.get("data", {}).get("max_positive"),
        negative_ratio=float(base_config.get("data", {}).get("negative_ratio", 1.0)),
        seed=int(base_config.get("seed", 2026)),
    )
    out_dir = ensure_dir(base_config.get("output", {}).get("dir", "results/llm_h2g"))
    all_rows = []
    for name, patch in ABLATIONS.items():
        cfg = _deep_update(deepcopy(base_config), patch)
        rows = run_cross_validation(cfg.get("model", {}).get("name", "llm_h2g"), data, cfg)
        for row in rows:
            row = dict(row)
            row["ablation"] = name
            all_rows.append(row)
    path = Path(out_dir) / "ablation_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved ablation metrics to {path}")


if __name__ == "__main__":
    main()
