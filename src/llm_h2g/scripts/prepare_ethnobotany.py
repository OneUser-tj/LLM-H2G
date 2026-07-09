from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import zipfile
from typing import Dict, Iterable, List, Tuple

import numpy as np


def _zip_csv(zip_path: Path, member: str):
    zf = zipfile.ZipFile(zip_path)
    handle = zf.open(member)
    text = (line.decode("utf-8", errors="replace") for line in handle)
    return zf, csv.DictReader(text)


def _unique_preserve(values: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _write_edges(path: Path, pairs: Iterable[Tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        for left, right in pairs:
            if left and right:
                handle.write(f"{left}\t{right}\n")
                count += 1
    return count


def _write_name_table(path: Path, rows: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "name"])
        writer.writeheader()
        for raw_id, name in rows.items():
            writer.writerow({"id": raw_id, "name": name or raw_id})


def _stable_vector(raw_id: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(raw_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    norm = float(np.linalg.norm(vec)) or 1.0
    return vec / norm


def _write_features(path: Path, ids: List[str], dim: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for raw_id in ids:
            vec = _stable_vector(raw_id, dim)
            handle.write(" ".join(f"{x:.8f}" for x in vec.tolist()) + "\n")


def _read_inputs(zip_path: Path):
    hc_pairs: List[Tuple[str, str]] = []
    hd_pairs: List[Tuple[str, str]] = []
    pd_pairs: List[Tuple[str, str]] = []
    herb_names: Dict[str, str] = {}
    compound_names: Dict[str, str] = {}
    protein_names: Dict[str, str] = {}
    disease_names: Dict[str, str] = {}

    zf, reader = _zip_csv(zip_path, "ethnobotany/herb-component.csv")
    with zf:
        for row in reader:
            herb = (row.get("plant_curie") or "").strip()
            herb_name = (row.get("plant name") or "").strip()
            compound = (row.get("chemical_curie") or "").strip()
            compound_name = (row.get("chemical name") or "").strip()
            if herb and compound:
                hc_pairs.append((herb, compound))
                herb_names.setdefault(herb, herb_name or herb)
                compound_names.setdefault(compound, compound_name or compound)

    zf, reader = _zip_csv(zip_path, "ethnobotany/herb-disease.csv")
    with zf:
        for row in reader:
            herb = (row.get("plant_curie") or "").strip()
            herb_name = (row.get("plant_name") or "").strip()
            disease = (row.get("disease_curie") or "").strip()
            if herb and disease:
                hd_pairs.append((herb, disease))
                herb_names.setdefault(herb, herb_name or herb)
                disease_names.setdefault(disease, disease)

    zf, reader = _zip_csv(zip_path, "ethnobotany/target-disease.csv")
    with zf:
        for row in reader:
            protein = (row.get("GeneID") or "").strip()
            protein_name = (row.get("# GeneSymbol") or "").strip()
            disease = (row.get("DiseaseID") or "").strip()
            disease_name = (row.get("DiseaseName") or "").strip()
            if protein and disease:
                protein_id = f"gene:{protein}"
                pd_pairs.append((protein_id, disease))
                protein_names.setdefault(protein_id, protein_name or protein_id)
                disease_names.setdefault(disease, disease_name or disease)

    return hc_pairs, hd_pairs, pd_pairs, herb_names, compound_names, protein_names, disease_names


def _sample_negatives(herbs: List[str], diseases: List[str], positives: set[Tuple[str, str]], n: int, seed: int) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    negatives: set[Tuple[str, str]] = set()
    max_pairs = len(herbs) * len(diseases) - len(positives)
    if n > max_pairs:
        raise ValueError(f"Requested {n} negatives but only {max_pairs} are available")
    attempts = 0
    while len(negatives) < n:
        item = (rng.choice(herbs), rng.choice(diseases))
        attempts += 1
        if item not in positives:
            negatives.add(item)
        if attempts > n * 1000 and len(negatives) < n:
            for herb in herbs:
                for disease in diseases:
                    item = (herb, disease)
                    if item not in positives:
                        negatives.add(item)
                        if len(negatives) >= n:
                            break
                if len(negatives) >= n:
                    break
    out = list(negatives)
    rng.shuffle(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ethnobotany.zip")
    parser.add_argument("--out-dir", default="results/ethnobotany/preprocessing")
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    zip_path = Path(args.input)
    out_dir = Path(args.out_dir)
    processed = out_dir / "processed"
    tables = out_dir / "text_tables"
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    hc_pairs, hd_pairs, pd_pairs, herb_names, compound_names, protein_names, disease_names = _read_inputs(zip_path)
    hc_pairs = list(dict.fromkeys(hc_pairs))
    hd_pairs = list(dict.fromkeys(hd_pairs))
    pd_pairs = list(dict.fromkeys(pd_pairs))

    herbs_hc = _unique_preserve(left for left, _ in hc_pairs)
    herbs_hd = _unique_preserve(left for left, _ in hd_pairs)
    compounds = _unique_preserve(right for _, right in hc_pairs)
    proteins = _unique_preserve(left for left, _ in pd_pairs)
    diseases_hd = _unique_preserve(right for _, right in hd_pairs)
    diseases_pd = _unique_preserve(right for _, right in pd_pairs)

    positives = set(hd_pairs)
    n_negative = int(round(len(hd_pairs) * float(args.negative_ratio)))
    negative_pairs = _sample_negatives(herbs_hd, diseases_hd, positives, n_negative, int(args.seed))

    counts = {
        "hc_edges": _write_edges(processed / "H_C.txt", hc_pairs),
        "cp_edges": _write_edges(processed / "C_P.txt", []),
        "pd_edges": _write_edges(processed / "P_D.txt", pd_pairs),
        "hd_positive_edges": _write_edges(processed / "H_D.txt", hd_pairs),
        "hd_negative_edges": _write_edges(processed / "negativehdlist.txt", negative_pairs),
    }
    _write_features(processed / "compound_embedding-64.txt", compounds, int(args.feature_dim))
    _write_features(processed / "protein_low.txt", proteins, int(args.feature_dim))

    _write_name_table(tables / "herb_names.csv", {k: herb_names.get(k, k) for k in _unique_preserve(herbs_hc + herbs_hd)})
    _write_name_table(tables / "compound_names.csv", {k: compound_names.get(k, k) for k in compounds})
    _write_name_table(tables / "protein_names.csv", {k: protein_names.get(k, k) for k in proteins})
    _write_name_table(tables / "disease_names.csv", {k: disease_names.get(k, k) for k in _unique_preserve(diseases_pd + diseases_hd)})

    summary = {
        **counts,
        "herbs_from_hc": len(herbs_hc),
        "herbs_from_hd": len(herbs_hd),
        "compounds": len(compounds),
        "proteins": len(proteins),
        "diseases_from_hd": len(diseases_hd),
        "diseases_from_pd": len(diseases_pd),
        "feature_dim": int(args.feature_dim),
        "negative_ratio": float(args.negative_ratio),
        "seed": int(args.seed),
        "notes": [
            "C_P.txt is intentionally empty because ethnobotany.zip does not include compound-target edges.",
            "MONDO and MESH disease IDs are retained as distinct IDs because no mapping file was provided.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
