from __future__ import annotations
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
    if not path or not Path(path).exists(): return out
    with Path(path).open("r", encoding="utf-8", errors="replace", newline="") as h:
        for row in csv.DictReader(h):
            i=(row.get("id") or "").strip(); n=(row.get("name") or "").strip()
            if i and n: out[i]=n
    return out

def inv(m): return {v:k for k,v in m.items()}

# specific well-known medicinal species to probe
PROBE = ["Curcuma longa","Curcuma xanthorrhiza","Glycyrrhiza","Scutellaria baicalensis",
         "Panax","Zingiber","Camellia sinensis","Salvia miltiorrhiza","Astragalus membranaceus",
         "Lycium","Berberis","Rhodiola","Withania","Silybum","Paeonia"]
HUBS = {"Abnormalities, Drug-Induced","Chemically-Induced Disorders",
        "Drug-Related Side Effects and Adverse Reactions","Abnormalities, Radiation-Induced",
        "Striae Distensae","Radiation Injuries, Experimental","Radiation Injuries"}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", default="results/ethnobotany/metrics/tuning/final_best_config.json")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--model", default="llm_h2g")
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    root=Path.cwd(); cfg=load_config(root/args.config)
    dev=torch.device(args.device if (args.device=="cpu" or torch.cuda.is_available()) else "cpu")
    gid=int(cfg.get("runtime",{}).get("gpu_id",0))
    if dev.type=="cuda": dev=torch.device(f"cuda:{gid}")
    dcfg=cfg.get("data",{})
    data=load_hghda_data(dcfg.get("path","dataset.zip"),max_positive=dcfg.get("max_positive"),
                         negative_ratio=float(dcfg.get("negative_ratio",1.0)),seed=int(cfg.get("seed",2026)))
    NH,ND=data.num_herbs,data.num_diseases
    herb_inv=inv(data.herb_raw_to_idx); dis_inv=inv(data.disease_raw_to_idx)
    tt=cfg.get("semantic",{}).get("text_tables",{})
    hn=load_names(tt.get("herb")); dn=load_names(tt.get("disease"))
    known=np.zeros((NH,ND),dtype=bool)
    for h,d,y in data.hd_pairs.tolist():
        if int(y)==1: known[int(h),int(d)]=True
    ckpts=sorted((root/args.checkpoint_dir).glob(f"{args.model}_fold*.pt"))
    enc=[]
    for cp in ckpts:
        m=build_model(args.model,data,cfg,dev); m.load_state_dict(torch.load(cp,map_location=dev)["state_dict"]); m.eval()
        with torch.no_grad(): ha,da,_=m.encode_all()
        enc.append((ha.detach(),da.detach(),m))
    d_all=torch.arange(ND,device=dev)
    # pick one representative species per probe term (first match)
    chosen=[]
    used=set()
    for term in PROBE:
        for h in range(NH):
            nm=hn.get(herb_inv[h],"")
            if term.lower() in nm.lower() and term not in used:
                chosen.append((term,h,nm)); used.add(term); break
    print(f"[diag] probing {len(chosen)} species; ND={ND}", flush=True)
    for term,h,nm in chosen:
        hb=torch.full((ND,),h,device=dev)
        with torch.no_grad():
            fold=[torch.sigmoid(m.predictor(ha[hb],da[d_all])).cpu() for ha,da,m in enc]
        mean=torch.stack(fold,0).mean(0).numpy()
        mean=np.where(known[h],-1,mean)
        n07=int((mean>0.7).sum()); n09=int((mean>0.9).sum()); n099=int((mean>0.99).sum())
        # top non-hub diseases
        order=np.argsort(-mean)
        tops=[]
        for d in order:
            dname=dn.get(dis_inv[d],dis_inv[d])
            if dname in HUBS: continue
            tops.append(f"{dname[:34]}({mean[d]:.3f})")
            if len(tops)>=12: break
        print(f"\n=== {nm} ===  >0.7:{n07}  >0.9:{n09}  >0.99:{n099}  (of {ND})", flush=True)
        print("  top non-hub: "+" | ".join(tops), flush=True)
    print("[diag] done", flush=True)

if __name__=="__main__":
    main()
