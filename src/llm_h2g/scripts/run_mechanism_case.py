from __future__ import annotations
"""
Mechanism-level case analysis for LLM-H2G on TCM-suite.

For high-confidence *unannotated* herb->disease predictions that are also
bridge-reachable through the herb--compound--target--disease chain, we identify
the compounds and target proteins that mediate the prediction, using:
  (1) structural path counting over B_HC, B_CT (=C_P) and B_TD (=P_D); and
  (2) gradient attribution of the predicted score w.r.t. layer-0 compound and
      target embeddings, averaged over the five-fold ensemble.

Outputs go to --output-dir.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from llm_h2g.data import load_hghda_data
from llm_h2g.training import build_model


def load_config(path: Path) -> dict[str, Any]:
    import yaml
    with path.open("r", encoding="utf-8") as h:
        if path.suffix.lower() == ".json":
            d = json.load(h)
            return d.get("config", d)
        return yaml.safe_load(h)


def load_name_table(path):
    out = {}
    if not path:
        return out
    p = Path(path)
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8", errors="replace", newline="") as h:
        r = csv.DictReader(h)
        if not r.fieldnames or "id" not in r.fieldnames or "name" not in r.fieldnames:
            return out
        for row in r:
            i = (row.get("id") or "").strip()
            n = (row.get("name") or "").strip()
            if i and n:
                out[i] = n
    return out


def inv(m):
    return {v: k for k, v in m.items()}


def to_sparse(edges: np.ndarray, shape, device):
    if edges.size == 0:
        idx = torch.empty((2, 0), dtype=torch.long, device=device)
        val = torch.empty((0,), dtype=torch.float32, device=device)
    else:
        e = torch.as_tensor(edges, dtype=torch.long, device=device)
        idx = torch.stack([e[:, 0], e[:, 1]], dim=0)
        val = torch.ones(e.shape[0], dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, shape, device=device).coalesce()


def encode_all_with_grad(model):
    """Mirror LLMH2G.encode_all but keep layer-0 compound/target embeddings as grad leaves."""
    device = model.compound_input.device
    mats = model._matrices(device)
    bridge = model._bridge_matrices(device)
    c_sem = model._semantic("compound")
    p_sem = model._semantic("protein")
    h_sem = model._semantic("herb")
    d_sem = model._semantic("disease")
    c0 = (c_sem if c_sem is not None else model.compound_projector(model.compound_input)).detach().clone().requires_grad_(True)
    p0 = (p_sem if p_sem is not None else model.protein_projector(model.protein_input)).detach().clone().requires_grad_(True)
    compound, protein = c0, p0
    herb_layers, dis_layers = [], []
    for layer in model.layers:
        compound, protein, herb_edge, dis_edge = layer(
            compound, protein,
            mats["hc_h2c"], mats["hc_c2h"], mats["pd_p2d"], mats["pd_d2p"],
            bridge["cp_c2p"], bridge["cp_p2c"], use_bridge=model.use_bridge,
        )
        herb_layers.append(herb_edge)
        dis_layers.append(dis_edge)
    herb = torch.stack(herb_layers, 0).sum(0)
    disease = torch.stack(dis_layers, 0).sum(0)
    if h_sem is not None:
        herb = herb + h_sem
    if d_sem is not None:
        disease = disease + d_sem
    return herb, disease, c0, p0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tcm_case.yaml")
    ap.add_argument("--checkpoint-dir", default="results/case_analysis/tcm_checkpoints")
    ap.add_argument("--model", default="llm_h2g")
    ap.add_argument("--output-dir", default="results/case_analysis/tcm_mechanism")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--score-batch", type=int, default=200000)
    ap.add_argument("--top-candidates", type=int, default=40)
    ap.add_argument("--min-paths", type=int, default=2, help="min #compound-target bridges to qualify")
    ap.add_argument("--n-cases", type=int, default=5, help="run full mechanism analysis on top-N candidates")
    ap.add_argument("--topn-members", type=int, default=15)
    args = ap.parse_args()

    root = Path.cwd()
    cfg = load_config(root / args.config)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    gpu_id = int(cfg.get("runtime", {}).get("gpu_id", 0))
    if dev.type == "cuda":
        dev = torch.device(f"cuda:{gpu_id}")

    data_cfg = cfg.get("data", {})
    data = load_hghda_data(
        data_cfg.get("path", "dataset.zip"),
        max_positive=data_cfg.get("max_positive"),
        negative_ratio=float(data_cfg.get("negative_ratio", 1.0)),
        seed=int(cfg.get("seed", 2026)),
    )
    NH, NC, NP, ND = data.num_herbs, data.num_compounds, data.num_proteins, data.num_diseases
    print(f"[mech] entities H={NH} C={NC} P={NP} D={ND}", flush=True)

    # known positives (all of them) -> exclude from candidates
    known = np.zeros((NH, ND), dtype=bool)
    for h, d, y in data.hd_pairs.tolist():
        if int(y) == 1:
            known[int(h), int(d)] = True

    # sparse relation matrices
    B_HC = to_sparse(data.hc_edges, (NH, NC), dev)   # H x C
    B_CP = to_sparse(data.cp_edges, (NC, NP), dev)   # C x P
    B_PD = to_sparse(data.pd_edges, (NP, ND), dev)   # P x D

    # bridge path counts: reach[h,d] = # of (c,t) paths h-c-t-d
    with torch.no_grad():
        HC_CP = torch.sparse.mm(B_HC, B_CP.to_dense())          # dense H x P
        # (D x P sparse) @ (P x H dense) = dense D x H, then transpose -> H x D
        reach_t = torch.sparse.mm(B_PD.t(), HC_CP.t().contiguous())
        reach = reach_t.t().contiguous().cpu().numpy()  # H x D float path counts
    print(f"[mech] bridge-reachable (h,d) pairs with >=1 path: {(reach>0).sum()}", flush=True)

    # Known-positive interpretability cases: TCM positives ARE the bridge-reachable
    # set, so we explain high-confidence *known* positives via their compounds/targets.
    cand_mask = (reach >= args.min_paths) & known
    cand_h, cand_d = np.nonzero(cand_mask)
    print(f"[mech] candidate pairs (paths>={args.min_paths}, known-positive): {len(cand_h)}", flush=True)

    # ----- ensemble scoring of candidate pairs -----
    ckpt_dir = root / args.checkpoint_dir
    ckpts = sorted(ckpt_dir.glob(f"{args.model}_fold*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {ckpt_dir}")
    print(f"[mech] {len(ckpts)} checkpoints", flush=True)

    encoded = []  # (herb_all, disease_all, model)
    for i, cp in enumerate(ckpts, 1):
        m = build_model(args.model, data, cfg, dev)
        st = torch.load(cp, map_location=dev)
        m.load_state_dict(st["state_dict"])
        m.eval()
        with torch.no_grad():
            h_all, d_all, _ = m.encode_all()
        encoded.append((h_all.detach(), d_all.detach(), m))
        print(f"[mech] encoded fold {i}/{len(ckpts)}", flush=True)

    ch = torch.as_tensor(cand_h, dtype=torch.long, device=dev)
    cd = torch.as_tensor(cand_d, dtype=torch.long, device=dev)
    n = len(cand_h)
    mean_scores = np.zeros(n, dtype=np.float64)
    std_scores = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, n, args.score_batch):
            e = min(n, s + args.score_batch)
            hb, db = ch[s:e], cd[s:e]
            fold = []
            for h_all, d_all, m in encoded:
                logit = m.predictor(h_all[hb], d_all[db])
                fold.append(torch.sigmoid(logit).cpu())
            st = torch.stack(fold, 0)
            mean_scores[s:e] = st.mean(0).numpy()
            std_scores[s:e] = st.std(0, unbiased=False).numpy()
            print(f"[mech] scored {e}/{n}", flush=True)

    order = np.argsort(-mean_scores)
    # de-duplicate by herb so the shortlist covers distinct herbs (diverse cases)
    seen_h = set()
    dedup = []
    for k in order:
        h = int(cand_h[k])
        if h in seen_h:
            continue
        seen_h.add(h)
        dedup.append(k)
    order = np.array(dedup, dtype=np.int64)
    herb_inv = inv(data.herb_raw_to_idx)
    dis_inv = inv(data.disease_raw_to_idx)
    comp_inv = inv(data.compound_raw_to_idx)
    prot_inv = inv(data.protein_raw_to_idx)
    tt = cfg.get("semantic", {}).get("text_tables", {})
    hn = load_name_table(tt.get("herb"))
    dn = load_name_table(tt.get("disease"))
    cn = load_name_table(tt.get("compound"))
    pn = load_name_table(tt.get("protein"))

    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # candidate table
    cand_rows = []
    for rank, k in enumerate(order[: args.top_candidates], 1):
        h, d = int(cand_h[k]), int(cand_d[k])
        cand_rows.append({
            "rank": rank,
            "score_mean": float(mean_scores[k]),
            "score_std": float(std_scores[k]),
            "path_count": int(reach[h, d]),
            "herb_index": h, "herb_id": herb_inv[h], "herb_name": hn.get(herb_inv[h], herb_inv[h]),
            "disease_index": d, "disease_id": dis_inv[d], "disease_name": dn.get(dis_inv[d], dis_inv[d]),
        })
    with (out / "tcm_bridge_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cand_rows[0].keys()))
        w.writeheader(); w.writerows(cand_rows)
    print(f"[mech] wrote candidate table with {len(cand_rows)} rows", flush=True)

    # adjacency lookups for mechanism
    hc = data.hc_edges  # [h,c]
    cp = data.cp_edges  # [c,p]
    pd = data.pd_edges  # [p,d]
    from collections import defaultdict
    herb2comp = defaultdict(set)
    for h, c in hc.tolist():
        herb2comp[int(h)].add(int(c))
    comp2prot = defaultdict(set)
    for c, p in cp.tolist():
        comp2prot[int(c)].add(int(p))
    dis2prot = defaultdict(set)
    for p, d in pd.tolist():
        dis2prot[int(d)].add(int(p))

    summary = []
    for rank, k in enumerate(order[: args.n_cases], 1):
        h, d = int(cand_h[k]), int(cand_d[k])
        comps = herb2comp[h]
        dprots = dis2prot[d]
        # bridging (c,t): c in comps, t in dprots, edge c-t exists
        pair_edges = []
        comp_hits = defaultdict(set)   # compound -> set of disease-targets it hits
        prot_hits = defaultdict(set)   # target -> set of herb-compounds hitting it
        for c in comps:
            ts = comp2prot[c] & dprots
            for t in ts:
                pair_edges.append((c, t))
                comp_hits[c].add(t)
                prot_hits[t].add(c)
        # gradient attribution averaged over folds
        gc = np.zeros(NC, dtype=np.float64)
        gp = np.zeros(NP, dtype=np.float64)
        for _, _, m in encoded:
            herb, disease, c0, p0 = encode_all_with_grad(m)
            score = m.predictor(herb[h:h + 1], disease[d:d + 1]).squeeze()
            m.zero_grad(set_to_none=True)
            if c0.grad is not None: c0.grad = None
            if p0.grad is not None: p0.grad = None
            score.backward()
            gc += c0.grad.norm(dim=1).detach().cpu().numpy()
            gp += p0.grad.norm(dim=1).detach().cpu().numpy()
        gc /= len(encoded); gp /= len(encoded)

        tag = f"case{rank}_h{h}_d{d}"
        # compound rows
        crows = []
        for c in sorted(comp_hits, key=lambda x: (-len(comp_hits[x]), -gc[x])):
            crows.append({
                "compound_index": c, "compound_id": comp_inv[c],
                "compound_name": cn.get(comp_inv[c], comp_inv[c]),
                "n_targets_to_disease": len(comp_hits[c]),
                "grad_importance": float(gc[c]),
            })
        for i, r in enumerate(crows, 1): r["rank"] = i
        crows = crows[: args.topn_members]
        trows = []
        for t in sorted(prot_hits, key=lambda x: (-len(prot_hits[x]), -gp[x])):
            trows.append({
                "target_index": t, "target_id": prot_inv[t],
                "target_name": pn.get(prot_inv[t], prot_inv[t]),
                "n_compounds_from_herb": len(prot_hits[t]),
                "grad_importance": float(gp[t]),
            })
        for i, r in enumerate(trows, 1): r["rank"] = i
        trows = trows[: args.topn_members]

        def dump(name, rows, fields):
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        if crows:
            dump(f"{tag}_compounds.csv", crows, ["rank", "compound_index", "compound_id", "compound_name", "n_targets_to_disease", "grad_importance"])
        if trows:
            dump(f"{tag}_targets.csv", trows, ["rank", "target_index", "target_id", "target_name", "n_compounds_from_herb", "grad_importance"])
        path_rows = [{"compound_id": comp_inv[c], "compound_name": cn.get(comp_inv[c], comp_inv[c]),
                      "target_id": prot_inv[t], "target_name": pn.get(prot_inv[t], prot_inv[t])} for c, t in pair_edges]
        if path_rows:
            dump(f"{tag}_paths.csv", path_rows, ["compound_id", "compound_name", "target_id", "target_name"])

        summary.append({
            "rank": rank, "score_mean": float(mean_scores[k]), "score_std": float(std_scores[k]),
            "path_count": int(reach[h, d]),
            "herb_id": herb_inv[h], "herb_name": hn.get(herb_inv[h], herb_inv[h]),
            "disease_id": dis_inv[d], "disease_name": dn.get(dis_inv[d], dis_inv[d]),
            "n_bridge_compounds": len(comp_hits), "n_bridge_targets": len(prot_hits),
            "n_bridge_edges": len(pair_edges),
            "top_compound": crows[0]["compound_name"] if crows else "",
            "top_target": trows[0]["target_name"] if trows else "",
        })
        print(f"[mech] case{rank}: {hn.get(herb_inv[h],herb_inv[h])} -> {dn.get(dis_inv[d],dis_inv[d])} "
              f"score={mean_scores[k]:.4f} paths={int(reach[h,d])} "
              f"bridgeC={len(comp_hits)} bridgeT={len(prot_hits)}", flush=True)

    with (out / "mechanism_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    with (out / "mechanism_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"num_candidates": int(len(cand_h)), "min_paths": args.min_paths,
                   "n_cases": args.n_cases, "checkpoints": [str(c) for c in ckpts]}, f, indent=2, ensure_ascii=False)
    print("[mech] done", flush=True)


if __name__ == "__main__":
    main()
