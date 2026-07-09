from __future__ import annotations
"""
Targeted de novo predictions for well-known medicinal herbs (Ethnobotany).

Restricts scoring to herbs whose names match a curated list of well-studied
medicinal genera/species, excludes known positives and a blocklist of generic
"hub" disease terms, and reports each herb's top specific-disease unannotated
predictions. These are candidates that are more likely to have supporting
pharmacological literature.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from llm_h2g.data import load_hghda_data
from llm_h2g.training import build_model


def load_config(path: Path):
    import yaml
    with path.open("r", encoding="utf-8") as h:
        if path.suffix.lower() == ".json":
            d = json.load(h); return d.get("config", d)
        return yaml.safe_load(h)


def load_names(path):
    out = {}
    if not path or not Path(path).exists():
        return out
    with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as h:
        r = csv.DictReader(h)
        for row in r:
            i = (row.get("id") or "").strip(); n = (row.get("name") or "").strip()
            if i and n: out[i] = n
    return out


def inv(m): return {v: k for k, v in m.items()}

FAMOUS = [
    "Curcuma longa", "Curcuma aromatica", "Curcuma xanthorrhiza", "Curcuma zedoaria",
    "Glycyrrhiza", "Scutellaria", "Panax", "Zingiber", "Lycium",
    "Rhodiola", "Trigonella", "Astragalus membranaceus", "Astragalus mongholicus",
    "Berberis", "Withania", "Silybum", "Camellia sinensis", "Salvia miltiorrhiza",
    "Angelica sinensis", "Paeonia", "Rheum palmatum", "Coptis", "Ganoderma",
    "Andrographis", "Bacopa", "Centella asiatica", "Momordica charantia",
    "Ocimum", "Moringa", "Terminalia chebula", "Boswellia", "Crocus sativus",
    "Hypericum perforatum", "Vitis vinifera", "Allium sativum", "Cinnamomum",
]

BLOCK = {
    "Abnormalities, Drug-Induced", "Chemically-Induced Disorders",
    "Drug-Related Side Effects and Adverse Reactions", "Abnormalities, Radiation-Induced",
    "Neoplasms", "Disease", "Syndrome", "Death", "Inflammation",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="results/ethnobotany/metrics/tuning/final_best_config.json")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--model", default="llm_h2g")
    ap.add_argument("--output-dir", default="results/case_analysis/famous_denovo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--topk", type=int, default=8)
    args = ap.parse_args()

    root = Path.cwd()
    cfg = load_config(root / args.config)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    gid = int(cfg.get("runtime", {}).get("gpu_id", 0))
    if dev.type == "cuda": dev = torch.device(f"cuda:{gid}")

    dcfg = cfg.get("data", {})
    data = load_hghda_data(dcfg.get("path", "dataset.zip"), max_positive=dcfg.get("max_positive"),
                           negative_ratio=float(dcfg.get("negative_ratio", 1.0)), seed=int(cfg.get("seed", 2026)))
    NH, ND = data.num_herbs, data.num_diseases
    herb_inv = inv(data.herb_raw_to_idx); dis_inv = inv(data.disease_raw_to_idx)
    tt = cfg.get("semantic", {}).get("text_tables", {})
    hn = load_names(tt.get("herb")); dn = load_names(tt.get("disease"))

    # match famous herbs by name
    targets = []
    for h in range(NH):
        name = hn.get(herb_inv[h], "")
        if any(f.lower() in name.lower() for f in FAMOUS):
            targets.append(h)
    print(f"[famous] matched {len(targets)} herbs", flush=True)

    known = np.zeros((NH, ND), dtype=bool)
    for h, d, y in data.hd_pairs.tolist():
        if int(y) == 1: known[int(h), int(d)] = True
    block_d = set(d for d in range(ND) if dn.get(dis_inv[d], "") in BLOCK)

    ckpts = sorted((root / args.checkpoint_dir).glob(f"{args.model}_fold*.pt"))
    encoded = []
    for i, cp in enumerate(ckpts, 1):
        m = build_model(args.model, data, cfg, dev)
        m.load_state_dict(torch.load(cp, map_location=dev)["state_dict"]); m.eval()
        with torch.no_grad():
            ha, da, _ = m.encode_all()
        encoded.append((ha.detach(), da.detach(), m))
    print(f"[famous] encoded {len(encoded)} folds", flush=True)

    d_all = torch.arange(ND, device=dev)
    rows = []
    with torch.no_grad():
        for h in targets:
            hb = torch.full((ND,), h, device=dev)
            fold = []
            for ha, da, m in encoded:
                fold.append(torch.sigmoid(m.predictor(ha[hb], da[d_all])).cpu())
            mean = torch.stack(fold, 0).mean(0).numpy()
            std = torch.stack(fold, 0).std(0, unbiased=False).numpy()
            order = np.argsort(-mean)
            cnt = 0
            for d in order:
                if known[h, d] or d in block_d: continue
                rows.append({"herb_id": herb_inv[h], "herb_name": hn.get(herb_inv[h], herb_inv[h]),
                             "disease_id": dis_inv[d], "disease_name": dn.get(dis_inv[d], dis_inv[d]),
                             "score_mean": float(mean[d]), "score_std": float(std[d])})
                cnt += 1
                if cnt >= args.topk: break

    rows.sort(key=lambda r: -r["score_mean"])
    out = root / args.output_dir; out.mkdir(parents=True, exist_ok=True)
    with (out / "famous_denovo.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["herb_id", "herb_name", "disease_id", "disease_name", "score_mean", "score_std"])
        w.writeheader(); w.writerows(rows)
    print(f"[famous] wrote {len(rows)} rows", flush=True)
    # print a compact per-herb best-specific-disease view
    seen = set()
    for r in rows:
        if r["herb_name"] in seen: continue
        seen.add(r["herb_name"])
        print(f"[famous]  {r['herb_name']:32s} -> {r['disease_name'][:40]:40s} {r['score_mean']:.4f}", flush=True)
    print("[famous] done", flush=True)


if __name__ == "__main__":
    main()
