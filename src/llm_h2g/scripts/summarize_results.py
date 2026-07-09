from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    args = parser.parse_args()
    df = pd.read_csv(args.csv_path)
    group_cols = [col for col in ["ablation"] if col in df.columns]
    metrics = ["auroc", "auprc", "f1", "precision", "recall"]
    if group_cols:
        summary = df.groupby(group_cols)[metrics].agg(["mean", "std"])
    else:
        summary = df[metrics].agg(["mean", "std"])
    out = Path(args.csv_path).with_name(Path(args.csv_path).stem + "_summary.csv")
    summary.to_csv(out)
    print(summary)
    print(f"Saved summary to {out}")


if __name__ == "__main__":
    main()

