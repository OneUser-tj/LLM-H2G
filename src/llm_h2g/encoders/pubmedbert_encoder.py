from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import torch


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


@torch.no_grad()
def encode_texts(
    texts: List[str],
    model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    batch_size: int = 32,
    max_length: int = 25,
    device: str = "cuda",
    pooling: str = "cls",
) -> torch.Tensor:
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install transformers to precompute PubMedBERT embeddings.") from exc

    runtime_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(runtime_device)
    model.eval()

    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(runtime_device) for key, value in encoded.items()}
        output = model(**encoded)
        if pooling == "cls":
            pooled = output.last_hidden_state[:, 0, :]
        elif pooling == "mean":
            pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")
        chunks.append(pooled.cpu())
    return torch.cat(chunks, dim=0)


def save_pubmedbert_embeddings(
    text_groups: Dict[str, List[str]],
    output_path: str | Path,
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str,
    pooling: str = "cls",
) -> None:
    tensors = {
        key: encode_texts(
            texts,
            model_name=model_name,
            batch_size=batch_size,
            max_length=max_length,
            device=device,
            pooling=pooling,
        )
        for key, texts in text_groups.items()
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, output_path)
