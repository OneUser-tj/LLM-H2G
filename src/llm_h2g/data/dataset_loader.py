from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import zipfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import torch


EdgeArray = np.ndarray


@dataclass
class HeteroGraphData:
    hc_edges: EdgeArray
    cp_edges: EdgeArray
    pd_edges: EdgeArray
    hd_pairs: EdgeArray
    compound_features: torch.Tensor
    protein_features: torch.Tensor
    herb_raw_to_idx: Dict[str, int]
    compound_raw_to_idx: Dict[str, int]
    protein_raw_to_idx: Dict[str, int]
    disease_raw_to_idx: Dict[str, int]

    @property
    def num_herbs(self) -> int:
        return len(self.herb_raw_to_idx)

    @property
    def num_compounds(self) -> int:
        return len(self.compound_raw_to_idx)

    @property
    def num_proteins(self) -> int:
        return len(self.protein_raw_to_idx)

    @property
    def num_diseases(self) -> int:
        return len(self.disease_raw_to_idx)


class DataSource:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._zip: Optional[zipfile.ZipFile] = None
        if self.path.is_file() and self.path.suffix.lower() == ".zip":
            self._zip = zipfile.ZipFile(self.path)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def _zip_name(self, basename: str) -> str:
        assert self._zip is not None
        matches = [name for name in self._zip.namelist() if Path(name).name == basename]
        if not matches:
            raise FileNotFoundError(f"{basename} not found in {self.path}")
        return matches[0]

    def lines(self, basename: str) -> Iterable[str]:
        if self._zip is None:
            file_path = self.path / basename
            if not file_path.exists():
                matches = list(self.path.rglob(basename))
                if not matches:
                    raise FileNotFoundError(f"{basename} not found under {self.path}")
                file_path = matches[0]
            with file_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    yield line
        else:
            with self._zip.open(self._zip_name(basename)) as handle:
                for raw in handle:
                    yield raw.decode("utf-8", errors="replace")


def _read_edges(source: DataSource, basename: str, cols: int = 2) -> List[Tuple[str, ...]]:
    rows: List[Tuple[str, ...]] = []
    for line in source.lines(basename):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < cols:
            continue
        rows.append(tuple(parts[:cols]))
    return rows


def _unique_preserve(values: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _read_feature_matrix(source: DataSource, basename: str) -> torch.Tensor:
    rows = []
    for line in source.lines(basename):
        stripped = line.strip()
        if stripped:
            rows.append([float(x) for x in stripped.split()])
    return torch.tensor(rows, dtype=torch.float32)


def _reservoir_sample_pairs(
    source: DataSource,
    basename: str,
    target_size: int,
    rng: random.Random,
    herb_map: Dict[str, int],
    disease_map: Dict[str, int],
    label: int,
) -> List[Tuple[int, int, int]]:
    sample: List[Tuple[int, int, int]] = []
    seen = 0
    for line in source.lines(basename):
        parts = line.strip().split("\t")
        if len(parts) < 2 or parts[0] not in herb_map or parts[1] not in disease_map:
            continue
        item = (herb_map[parts[0]], disease_map[parts[1]], label)
        seen += 1
        if len(sample) < target_size:
            sample.append(item)
            continue
        j = rng.randrange(seen)
        if j < target_size:
            sample[j] = item
    return sample


def _load_labeled_pairs(
    source: DataSource,
    herb_map: Dict[str, int],
    disease_map: Dict[str, int],
    max_positive: Optional[int],
    negative_ratio: float,
    seed: int,
) -> np.ndarray:
    positives: List[Tuple[int, int, int]] = []
    for line in source.lines("H_D.txt"):
        parts = line.strip().split("\t")
        if len(parts) < 2 or parts[0] not in herb_map or parts[1] not in disease_map:
            continue
        positives.append((herb_map[parts[0]], disease_map[parts[1]], 1))

    rng = random.Random(seed)
    if max_positive is not None and len(positives) > max_positive:
        positives = rng.sample(positives, max_positive)

    n_negative = int(round(len(positives) * negative_ratio))
    negatives = _reservoir_sample_pairs(
        source,
        "negativehdlist.txt",
        n_negative,
        rng,
        herb_map,
        disease_map,
        label=0,
    )
    pairs = positives + negatives
    rng.shuffle(pairs)
    return np.asarray(pairs, dtype=np.int64)


def _load_labeled_pairs_hghda(
    source: DataSource,
    herb_map: Dict[str, int],
    disease_map: Dict[str, int],
    seed: int,
) -> np.ndarray:
    # Replicates HGHDA util/io.py loadDataSet: positives kept in H_D.txt file order,
    # then 1:1 negatives drawn with random.Random(seed).sample over the raw lines of
    # negativehdlist.txt and appended after the positives. No shuffling: the record
    # order defines the ind % k fold assignment, so it must match HGHDA exactly.
    positives: List[Tuple[int, int, int]] = []
    for line in source.lines("H_D.txt"):
        parts = line.strip().split("\t")
        if len(parts) < 2 or parts[0] not in herb_map or parts[1] not in disease_map:
            continue
        positives.append((herb_map[parts[0]], disease_map[parts[1]], 1))

    raw_negatives = list(source.lines("negativehdlist.txt"))
    sampled = random.Random(seed).sample(raw_negatives, min(len(positives), len(raw_negatives)))
    negatives: List[Tuple[int, int, int]] = []
    for line in sampled:
        parts = line.strip().split("\t")
        if len(parts) < 2 or parts[0] not in herb_map or parts[1] not in disease_map:
            continue
        negatives.append((herb_map[parts[0]], disease_map[parts[1]], 0))
    return np.asarray(positives + negatives, dtype=np.int64)


def data_load_kwargs(config: Mapping[str, Any]) -> Dict[str, Any]:
    data_cfg = config.get("data", {})
    return {
        "max_positive": data_cfg.get("max_positive"),
        "negative_ratio": float(data_cfg.get("negative_ratio", 1.0)),
        "seed": int(config.get("seed", 2026)),
        "pair_mode": data_cfg.get("pair_mode", "default"),
        "negative_seed": data_cfg.get("negative_seed"),
    }


def _map_edges(rows: List[Tuple[str, ...]], left: Dict[str, int], right: Dict[str, int]) -> np.ndarray:
    mapped = [(left[a], right[b]) for a, b, *_ in rows if a in left and b in right]
    return np.asarray(mapped, dtype=np.int64)


def load_hghda_data(
    data_path: str | Path,
    max_positive: Optional[int] = None,
    negative_ratio: float = 1.0,
    seed: int = 2026,
    load_pairs: bool = True,
    pair_mode: str = "default",
    negative_seed: Optional[int] = None,
) -> HeteroGraphData:
    source = DataSource(data_path)
    try:
        hc_raw = _read_edges(source, "H_C.txt", cols=2)
        cp_raw = _read_edges(source, "C_P.txt", cols=2)
        pd_raw = _read_edges(source, "P_D.txt", cols=2)
        hd_raw = _read_edges(source, "H_D.txt", cols=2)

        herb_ids = _unique_preserve([row[0] for row in hc_raw] + [row[0] for row in hd_raw])
        compound_ids = _unique_preserve(row[1] for row in hc_raw)
        protein_ids = _unique_preserve([row[1] for row in cp_raw] + [row[0] for row in pd_raw])
        disease_ids = _unique_preserve([row[1] for row in pd_raw] + [row[1] for row in hd_raw])

        herb_map = {raw: idx for idx, raw in enumerate(herb_ids)}
        compound_map = {raw: idx for idx, raw in enumerate(compound_ids)}
        protein_map = {raw: idx for idx, raw in enumerate(protein_ids)}
        disease_map = {raw: idx for idx, raw in enumerate(disease_ids)}

        compound_features = _read_feature_matrix(source, "compound_embedding-64.txt")
        protein_features = _read_feature_matrix(source, "protein_low.txt")
        if compound_features.shape[0] != len(compound_map):
            raise ValueError(
                f"compound feature rows {compound_features.shape[0]} != compounds {len(compound_map)}"
            )
        if protein_features.shape[0] != len(protein_map):
            raise ValueError(
                f"protein feature rows {protein_features.shape[0]} != proteins {len(protein_map)}"
            )

        if not load_pairs:
            hd_pairs = np.empty((0, 3), dtype=np.int64)
        elif pair_mode == "hghda":
            if max_positive is not None:
                raise ValueError("pair_mode='hghda' replicates the HGHDA protocol and does not support max_positive")
            hd_pairs = _load_labeled_pairs_hghda(
                source,
                herb_map,
                disease_map,
                seed=int(negative_seed if negative_seed is not None else seed),
            )
        elif pair_mode == "default":
            hd_pairs = _load_labeled_pairs(
                source,
                herb_map,
                disease_map,
                max_positive=max_positive,
                negative_ratio=negative_ratio,
                seed=seed,
            )
        else:
            raise ValueError(f"Unsupported pair_mode: {pair_mode!r}")

        return HeteroGraphData(
            hc_edges=_map_edges(hc_raw, herb_map, compound_map),
            cp_edges=_map_edges(cp_raw, compound_map, protein_map),
            pd_edges=_map_edges(pd_raw, protein_map, disease_map),
            hd_pairs=hd_pairs,
            compound_features=compound_features,
            protein_features=protein_features,
            herb_raw_to_idx=herb_map,
            compound_raw_to_idx=compound_map,
            protein_raw_to_idx=protein_map,
            disease_raw_to_idx=disease_map,
        )
    finally:
        source.close()
