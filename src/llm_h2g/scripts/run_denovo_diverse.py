from __future__ import annotations
"""
Diverse de novo herb->disease predictions for LLM-H2G (Ethnobotany).

Scores every UNANNOTATED (herb, disease) pair with the five-fold ensemble, then
greedily selects high-confidence predictions that are diverse in BOTH herb and
disease (each herb and each disease used at most once), optionally skipping a
small blocklist of generic non-specific disease terms. This produces several
distinct groups of new associations instead of one hub-dominated cluster.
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
            d = json.load(h)
            return d.get("config", d)
        return yaml.safe_load(h)


def load_names(path):
    out = {}
    if not path or not Path(path).exists():
        return out
    with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as h:
        r = csv.DictReader(h)
        if not r.fieldnames or "id" not in r.fieldnames or "name" not in r.fieldnames:
            return out
        for row in r:
            i = (row.get("id") or "").strip(); n = (row.get("name") or "").strip()
            if i and n:
                out[i] = n
    return out


def inv(m):
    return {v: k for k, v in m.items()}


BLOCK = {
    "Abnormalities, Drug-Induced",
    "Chemically-Induced Disorders",
    "Drug-Related Side Effects and Adverse Reactions",
    "Abnormalities, Radiation-Induced",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="results/ethnobotany/metrics/tuning/final_best_config.json")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--model", default="llm_h2g")
    ap.add_argument("--output-dir", default="results/case_analysis/ethnobotany_denovo_diverse")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--herb-chunk", type=int, default=64)
    ap.add_argument("--pool", type=int, default=30000)
    ap.add_argument("--n-groups", type=int, default=25)
    ap.add_argument("--min-score", type=float, default=0.90)
    args = ap.parse_args()

    root = Path.cwd()
    cfg = load_config(root / args.config)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    gid = int(cfg.get("runtime", {}).get("gpu_id", 0))
    if dev.type == "cuda":
        dev = torch.device(f"cuda:{gid}")

    dcfg = cfg.get("data", {})
    data = load_hghda_data(dcfg.get("path", "dataset.zip"),
                           max_positive=dcfg.get("max_positive"),
                           negative_ratio=float(dcfg.get("negative_ratio", 1.0)),
                           seed=int(cfg.get("seed", 2026)))
    NH, ND = data.num_herbs, data.num_diseases
    print(f"[denovo] H={NH} D={ND}", flush=True)

    known = np.zeros((NH, ND), dtype=bool)
    for h, d, y in data.hd_pairs.tolist():
        if int(y) == 1:
            known[int(h), int(d)] = True

    ckpts = sorted((root / args.checkpoint_dir).glob(f"{args.model}_fold*.pt"))
    if not ckpts:
        raise FileNotFoundError(args.checkpoint_dir)
    print(f"[denovo] {len(ckpts)} checkpoints", flush=True)

    encoded = []
    for i, cp in enumerate(ckpts, 1):
        m = build_model(args.model, data, cfg, dev)
        m.load_state_dict(torch.load(cp, map_location=dev)["state_dict"])
        m.eval()
        with torch.no_grad():
            ha, da, _ = m.encode_all()
        encoded.append((ha.detach(), da.detach(), m))
        print(f"[denovo] encoded fold {i}/{len(ckpts)}", flush=True)

    d_idx_all = torch.arange(ND, device=dev)
    pool = []  # (score, std, h, d)
    with torch.no_grad():
        for h0 in range(0, NH, args.herb_chunk):
            h1 = min(NH, h0 + args.herb_chunk)
            hc = h1 - h0
            hb = torch.arange(h0, h1, device=dev).repeat_interleave(ND)   # (hc*ND,)
            db = d_idx_all.repeat(hc)                                     # (hc*ND,)
            fold = []
            for ha, da, m in encoded:
                logit = m.predictor(ha[hb], da[db])
                fold.append(torch.sigmoid(logit).cpu())
            st = torch.stack(fold, 0)
            mean = st.mean(0).numpy().reshape(hc, ND)
            std = st.std(0, unbiased=False).numpy().reshape(hc, ND)
            block = known[h0:h1]
            mean_m = np.where(block, -1.0, mean)
            # take this chunk's best few per row to limit pool growth
            for r in range(hc):
                row = mean_m[r]
                top = np.argpartition(-row, min(5, ND - 1))[:5]
                for d in top:
                    s = row[d]
                    if s >= args.min_score:
                        pool.append((float(s), float(std[r, d]), h0 + r, int(d)))
            if (h0 // args.herb_chunk) % 40 == 0:
                print(f"[denovo] scored herbs {h1}/{NH}, pool={len(pool)}", flush=True)
    pool.sort(key=lambda x: -x[0])
    pool = pool[: args.pool]
    print(f"[denovo] pool size {len(pool)}", flush=True)

    herb_inv = inv(data.herb_raw_to_idx); dis_inv = inv(data.disease_raw_to_idx)
    tt = cfg.get("semantic", {}).get("text_tables", {})
    hn = load_names(tt.get("herb")); dn = load_names(tt.get("disease"))

    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # greedy diverse selection: distinct herb AND distinct disease, skip block
    used_h, used_d = set(), set()
    groups = []
    for s, sd, h, d in pool:
        dname = dn.get(dis_inv[d], dis_inv[d])
        if h in used_h or d in used_d:
            continue
        if dname in BLOCK:
            continue
        used_h.add(h); used_d.add(d)
        groups.append((s, sd, h, d))
        if len(groups) >= args.n_groups:
            break

    def w(name, rows, fields):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=fields); wr.writeheader(); wr.writerows(rows)

    grows = []
    for rk, (s, sd, h, d) in enumerate(groups, 1):
        grows.append({"rank": rk, "score_mean": s, "score_std": sd,
                      "herb_index": h, "herb_id": herb_inv[h], "herb_name": hn.get(herb_inv[h], herb_inv[h]),
                      "disease_index": d, "disease_id": dis_inv[d], "disease_name": dn.get(dis_inv[d], dis_inv[d]),
                      "is_known_positive": int(known[h, d])})
    w("diverse_denovo_associations.csv", grows,
      ["rank", "score_mean", "score_std", "herb_index", "herb_id", "herb_name",
       "disease_index", "disease_id", "disease_name", "is_known_positive"])

    # also dump the raw high-score pool (top 300) for reference
    prows = []
    for rk, (s, sd, h, d) in enumerate(pool[:300], 1):
        prows.append({"rank": rk, "score_mean": s, "score_std": sd,
                      "herb_id": herb_inv[h], "herb_name": hn.get(herb_inv[h], herb_inv[h]),
                      "disease_id": dis_inv[d], "disease_name": dn.get(dis_inv[d], dis_inv[d])})
    w("top_pool_reference.csv", prows,
      ["rank", "score_mean", "score_std", "herb_id", "herb_name", "disease_id", "disease_name"])

    with (out / "denovo_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"n_groups": len(groups), "pool": len(pool), "min_score": args.min_score,
                   "checkpoints": [str(c) for c in ckpts], "blocklist": sorted(BLOCK)}, f, indent=2, ensure_ascii=False)
    print(f"[denovo] wrote {len(groups)} diverse groups", flush=True)
    for s, sd, h, d in groups[:15]:
        print(f"[denovo]  {hn.get(herb_inv[h],herb_inv[h])} -> {dn.get(dis_inv[d],dis_inv[d])}  score={s:.4f}", flush=True)
    print("[denovo] done", flush=True)


if __name__ == "__main__":
    main()
