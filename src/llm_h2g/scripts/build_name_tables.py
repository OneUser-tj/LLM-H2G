from __future__ import annotations

import argparse
import csv
from pathlib import Path

from llm_h2g.data import load_hghda_data
from llm_h2g.utils import load_config


def _clean(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value.upper() == "NA" else value


def _load_raw(path: Path, id_col: str, preferred_cols: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_id = _clean(row.get(id_col))
            if not raw_id:
                continue
            for col in preferred_cols:
                name = _clean(row.get(col))
                if name:
                    out[raw_id] = name
                    break
    return out


def _write_names(path: Path, raw_to_idx: dict[str, int], names: dict[str, str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "name"])
        for raw_id in sorted(raw_to_idx, key=lambda x: raw_to_idx[x]):
            name = names.get(raw_id, raw_id)
            if name == raw_id:
                missing += 1
            writer.writerow([raw_id, name])
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-dir", default="raw_tcmsuite")
    parser.add_argument("--out-dir", default="data_texts")
    args = parser.parse_args()

    config = load_config(args.config)
    data = load_hghda_data(
        config.get("data", {}).get("path", "dataset.zip"),
        max_positive=config.get("data", {}).get("max_positive"),
        negative_ratio=float(config.get("data", {}).get("negative_ratio", 1.0)),
        seed=int(config.get("seed", 2026)),
        load_pairs=False,
    )

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    sources = {
        "herb": (
            raw_dir / "herb.csv",
            data.herb_raw_to_idx,
            ["englishName", "latinName", "pinyinName", "xbLatinName", "xbChineseName"],
        ),
        "compound": (
            raw_dir / "compound.csv",
            data.compound_raw_to_idx,
            ["latinName", "omimName", "cid"],
        ),
        "protein": (
            raw_dir / "target_protein.csv",
            data.protein_raw_to_idx,
            ["gene", "xbTargetName", "stringcode"],
        ),
        "disease": (
            raw_dir / "disease.csv",
            data.disease_raw_to_idx,
            ["name", "xbDiseaseName", "xbDiseaseId"],
        ),
    }

    for entity, (raw_path, raw_to_idx, cols) in sources.items():
        names = _load_raw(raw_path, "id1", cols)
        missing = _write_names(out_dir / f"{entity}_names.csv", raw_to_idx, names)
        print(f"{entity}: wrote {len(raw_to_idx)} names, missing={missing}")


if __name__ == "__main__":
    main()

