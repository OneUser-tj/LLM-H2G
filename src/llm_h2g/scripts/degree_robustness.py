from __future__ import annotations
"""
Experiment A: degree-stratified robustness on Ethnobotany.

For each herb, its 'degree' = number of known positive herb-disease associations.
We re-evaluate the trained five-fold LLM-H2G (with semantic) and HGHDA (no
semantic) on their held-out test pairs, pool predictions across folds, and
compute AUROC/AUPRC within herb-degree bins. The gap (LLM-H2G - HGHDA) is the
semantic gain; we expect it to be largest for low-degree (sparse) herbs.
"""
import csv, json
from pathlib import Path
import numpy as np
import torch
from llm_h2g.data import load_hghda_data, make_stratified_folds
from llm_h2g.training import build_model
from llm_h2g.utils.metrics import binary_metrics

ROOT = Path.cwd()
CFG = ROOT / "results/ethnobotany/metrics/tuning/final_best_config.json"
LLM_DIR = ROOT / "results/ethnobotany/checkpoints/main/final__full_best__five_fold_refit__hidden_dim-128__num_layers-4__use_bridge-1p0__batch_size-2048__contrastive_weight-0p008__lr-0p0014__temperature-0p1__weight_decay-0p0001"
HGHDA_DIR = ROOT / "results/ethnobotany/checkpoints/main"
OUT = ROOT / "results/case_analysis/degree_robustness"


def load_config(path):
    with open(path) as h:
        d = json.load(h); return d.get("config", d)


def predict(ckpt_path, data, device, pairs):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = build_model(ck.get("model_name", cfg.get("model", {}).get("name")), data, cfg, device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    with torch.no_grad():
        herb_all, dis_all, _ = model.encode_all()
        out = []
        for s in range(0, len(pairs), 100000):
            b = torch.as_tensor(pairs[s:s+100000, :2], dtype=torch.long, device=device)
            out.append(torch.sigmoid(model.predictor(herb_all[b[:,0]], dis_all[b[:,1]])).cpu().numpy())
    return np.concatenate(out)


def main():
    cfg = load_config(CFG)
    dev = torch.device("cuda:%d" % int(cfg.get("runtime", {}).get("gpu_id", 0)) if torch.cuda.is_available() else "cpu")
    dcfg = cfg["data"]
    data = load_hghda_data(dcfg["path"], max_positive=dcfg.get("max_positive"),
                           negative_ratio=float(dcfg.get("negative_ratio", 1.0)), seed=int(cfg.get("seed", 2026)))
    pairs = data.hd_pairs  # (N,3) herb,disease,label
    # herb positive-degree
    deg = np.zeros(data.num_herbs, dtype=np.int64)
    for h, d, y in pairs.tolist():
        if int(y) == 1: deg[int(h)] += 1

    folds = make_stratified_folds(pairs[:, 2], n_splits=5, seed=int(cfg.get("seed", 2026)))
    all_lab, all_llm, all_hg, all_deg = [], [], [], []
    for fid, (_, test_idx) in enumerate(folds, 1):
        tp = pairs[test_idx]
        llm = predict(LLM_DIR / f"llm_h2g_fold{fid}.pt", data, dev, tp)
        hg = predict(HGHDA_DIR / f"hghda_fold{fid}.pt", data, dev, tp)
        all_lab.append(tp[:, 2]); all_llm.append(llm); all_hg.append(hg)
        all_deg.append(deg[tp[:, 0]])
        print(f"[deg] fold {fid}: {len(tp)} test pairs", flush=True)
    lab = np.concatenate(all_lab); llm = np.concatenate(all_llm); hg = np.concatenate(all_hg); dg = np.concatenate(all_deg)

    bins = [(1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10**9, "8+")]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"\n{'bin':>6} {'n':>7} {'pos':>6} {'LLM_AUPRC':>10} {'HG_AUPRC':>10} {'d_AUPRC':>8} {'LLM_AUROC':>10} {'HG_AUROC':>10} {'d_AUROC':>8}")
    for lo, hi, name in bins:
        m = (dg >= lo) & (dg <= hi)
        if m.sum() == 0 or lab[m].sum() == 0 or lab[m].sum() == m.sum():
            print(f"{name:>6} skip (n={int(m.sum())}, pos={int(lab[m].sum())})"); continue
        ml = binary_metrics(lab[m], llm[m]); mh = binary_metrics(lab[m], hg[m])
        row = {"bin": name, "n": int(m.sum()), "pos": int(lab[m].sum()),
               "llm_auprc": ml["auprc"], "hghda_auprc": mh["auprc"], "gain_auprc": ml["auprc"]-mh["auprc"],
               "llm_auroc": ml["auroc"], "hghda_auroc": mh["auroc"], "gain_auroc": ml["auroc"]-mh["auroc"]}
        rows.append(row)
        print(f"{name:>6} {row['n']:>7} {row['pos']:>6} {row['llm_auprc']:>10.4f} {row['hghda_auprc']:>10.4f} {row['gain_auprc']:>8.4f} {row['llm_auroc']:>10.4f} {row['hghda_auroc']:>10.4f} {row['gain_auroc']:>8.4f}")
    # overall
    mo_l = binary_metrics(lab, llm); mo_h = binary_metrics(lab, hg)
    rows.append({"bin": "all", "n": int(len(lab)), "pos": int(lab.sum()),
                 "llm_auprc": mo_l["auprc"], "hghda_auprc": mo_h["auprc"], "gain_auprc": mo_l["auprc"]-mo_h["auprc"],
                 "llm_auroc": mo_l["auroc"], "hghda_auroc": mo_h["auroc"], "gain_auroc": mo_l["auroc"]-mo_h["auroc"]})
    with (OUT / "degree_robustness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # degree distribution for reference
    with (OUT / "herb_degree_hist.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["degree", "num_herbs"])
        u, c = np.unique(deg[deg > 0], return_counts=True)
        for uu, cc in zip(u.tolist(), c.tolist()): w.writerow([uu, cc])
    print("\n[deg] wrote", OUT / "degree_robustness.csv")


if __name__ == "__main__":
    main()
