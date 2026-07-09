from __future__ import annotations

import argparse
from copy import deepcopy

from llm_h2g.data import load_hghda_data
from llm_h2g.training import run_cross_validation
from llm_h2g.utils import load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(int(config.get("seed", 2026)))

    smoke = deepcopy(config)
    smoke.setdefault("data", {})["max_positive"] = int(smoke.get("data", {}).get("smoke_max_positive", 1000))
    smoke.setdefault("evaluation", {})["folds"] = 2
    smoke["evaluation"]["single_fold"] = 1
    smoke.setdefault("training", {})["epochs"] = 1
    smoke["training"]["batch_size"] = int(smoke["training"].get("smoke_batch_size", 512))
    smoke["training"]["synthetic_semantic_for_smoke"] = True
    smoke.setdefault("runtime", {})["device"] = smoke["runtime"].get("device", "cpu")

    data = load_hghda_data(
        smoke.get("data", {}).get("path", "dataset.zip"),
        max_positive=smoke["data"]["max_positive"],
        negative_ratio=float(smoke["data"].get("negative_ratio", 1.0)),
        seed=int(smoke.get("seed", 2026)),
    )
    print(
        "Loaded:",
        data.num_herbs,
        "herbs",
        data.num_compounds,
        "compounds",
        data.num_proteins,
        "proteins",
        data.num_diseases,
        "diseases",
        len(data.hd_pairs),
        "H-D samples",
    )
    for model_name in ["hghda", "llm_h2g"]:
        smoke["model"]["name"] = model_name
        results = run_cross_validation(model_name, data, smoke)
        print(model_name, results)


if __name__ == "__main__":
    main()

