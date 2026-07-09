from __future__ import annotations

import argparse
from pathlib import Path
import csv

from llm_h2g.data import load_hghda_data
from llm_h2g.training import run_cross_validation
from llm_h2g.utils import load_config, seed_everything
from llm_h2g.utils.io import ensure_dir, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", choices=["hghda", "llm_h2g"], default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model:
        config.setdefault("model", {})["name"] = args.model
    if args.output_dir:
        config.setdefault("output", {})["dir"] = args.output_dir

    seed_everything(int(config.get("seed", 2026)))
    data_cfg = config.get("data", {})
    data = load_hghda_data(
        data_cfg.get("path", "dataset.zip"),
        max_positive=data_cfg.get("max_positive"),
        negative_ratio=float(data_cfg.get("negative_ratio", 1.0)),
        seed=int(config.get("seed", 2026)),
    )
    model_name = config.get("model", {}).get("name", "hghda")
    results = run_cross_validation(model_name, data, config)

    out_dir = ensure_dir(config.get("output", {}).get("dir", "results/llm_h2g"))
    csv_path = Path(out_dir) / f"{model_name}_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    write_json(Path(out_dir) / f"{model_name}_config.json", config)
    print(f"Saved metrics to {csv_path}")


if __name__ == "__main__":
    main()

