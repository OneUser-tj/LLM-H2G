from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, Mapping


def template_text(entity_type: str, raw_id: str, name: str | None = None, description: str | None = None) -> str:
    label = name or raw_id
    if description:
        return f"{entity_type}: {label}. {description}"
    return (
        f"{entity_type}: {label}. This entity is related to traditional Chinese medicine, "
        "biomedical mechanisms, pharmacological effects, and disease association prediction."
    )


def load_text_table(path: str | Path, key_col: str = "id", text_col: str = "text") -> Dict[str, str]:
    out: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if key_col not in reader.fieldnames or text_col not in reader.fieldnames:
            raise ValueError(f"{path} must contain columns {key_col!r} and {text_col!r}")
        for row in reader:
            key = row.get(key_col, "").strip()
            text = row.get(text_col, "").strip()
            if key and text:
                out[key] = text
    return out


def load_name_table(path: str | Path, key_col: str = "id", name_col: str = "name") -> Dict[str, str]:
    out: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if key_col not in reader.fieldnames or name_col not in reader.fieldnames:
            raise ValueError(f"{path} must contain columns {key_col!r} and {name_col!r}")
        for row in reader:
            key = row.get(key_col, "").strip()
            name = row.get(name_col, "").strip()
            if key and name:
                out[key] = name
    return out


def build_texts(
    raw_to_idx: Mapping[str, int],
    entity_type: str,
    provided_texts: Mapping[str, str] | None = None,
    use_template_for_missing: bool = False,
) -> list[str]:
    texts = [""] * len(raw_to_idx)
    provided_texts = provided_texts or {}
    for raw, idx in raw_to_idx.items():
        if raw in provided_texts:
            texts[idx] = provided_texts[raw]
        elif use_template_for_missing:
            texts[idx] = template_text(entity_type, raw)
        else:
            texts[idx] = raw
    return texts
