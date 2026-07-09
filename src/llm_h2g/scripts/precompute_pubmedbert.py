from __future__ import annotations

import argparse
from pathlib import Path

from llm_h2g.data import load_hghda_data
from llm_h2g.data.text_builder import build_texts, load_name_table, load_text_table
from llm_h2g.encoders import save_pubmedbert_embeddings
from llm_h2g.utils import load_config


def _provided(path: str | None, mode: str) -> dict[str, str]:
    if not path:
        return {}
    if mode == "name":
        return load_name_table(path)
    if mode == "text":
        return load_text_table(path)
    raise ValueError(f"Unsupported semantic input mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_hghda_data(
        config.get("data", {}).get("path", "dataset.zip"),
        max_positive=config.get("data", {}).get("max_positive"),
        negative_ratio=float(config.get("data", {}).get("negative_ratio", 1.0)),
        seed=int(config.get("seed", 2026)),
        load_pairs=False,
    )
    sem_cfg = config.get("semantic", {})
    text_cfg = sem_cfg.get("text_tables", {})
    mode = sem_cfg.get("input_mode", "name")
    use_template = bool(sem_cfg.get("use_template_for_missing", False))
    groups = {
        "herb": build_texts(data.herb_raw_to_idx, "Herb", _provided(text_cfg.get("herb"), mode), use_template),
        "compound": build_texts(
            data.compound_raw_to_idx,
            "Chemical compound",
            _provided(text_cfg.get("compound"), mode),
            use_template,
        ),
        "protein": build_texts(
            data.protein_raw_to_idx,
            "Target protein",
            _provided(text_cfg.get("protein"), mode),
            use_template,
        ),
        "disease": build_texts(
            data.disease_raw_to_idx,
            "Disease",
            _provided(text_cfg.get("disease"), mode),
            use_template,
        ),
    }
    save_pubmedbert_embeddings(
        groups,
        output_path=sem_cfg.get("embedding_cache", "cache/pubmedbert/entity_embeddings.pt"),
        model_name=sem_cfg.get("model_name", "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"),
        batch_size=int(sem_cfg.get("batch_size", 32)),
        max_length=int(sem_cfg.get("max_length", 25)),
        device=config.get("runtime", {}).get("device", "cuda"),
        pooling=sem_cfg.get("pooling", "cls"),
    )


if __name__ == "__main__":
    main()
