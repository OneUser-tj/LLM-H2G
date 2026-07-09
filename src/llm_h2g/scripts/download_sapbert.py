from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen, Request
import zipfile


DEFAULT_REPO = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
REQUIRED_FILES = [
    "config.json",
    "pytorch_model.bin",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.txt",
]


def download_file(repo: str, filename: str, out_dir: Path, force: bool = False) -> None:
    out_path = out_dir / filename
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        print(f"skip {filename}: already exists")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    request = Request(url, headers={"User-Agent": "llm-h2g-downloader"})
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with urlopen(request, timeout=120) as response, tmp_path.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    tmp_path.replace(out_path)
    verify_file(out_path)
    print(f"downloaded {filename}: {out_path.stat().st_size} bytes")


def verify_file(path: Path) -> None:
    if path.name == "pytorch_model.bin":
        if path.stat().st_size < 100 * 1024 * 1024:
            raise RuntimeError(
                f"{path} is too small for a BERT checkpoint. "
                "The download is likely incomplete; rerun with --force."
            )
        try:
            import torch

            state = torch.load(path, map_location="cpu")
            if not isinstance(state, dict) or len(state) < 10:
                raise RuntimeError(f"{path} does not look like a valid PyTorch state dict.")
        except Exception as exc:
            raise RuntimeError(f"{path} failed PyTorch checkpoint verification.") from exc
    elif path.name.endswith(".json") or path.name.endswith(".txt"):
        if path.stat().st_size <= 0:
            raise RuntimeError(f"{path} is empty.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--out-dir", default="models/SapBERT-from-PubMedBERT-fulltext")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    for filename in REQUIRED_FILES:
        download_file(args.repo, filename, out_dir, force=args.force)


if __name__ == "__main__":
    main()
