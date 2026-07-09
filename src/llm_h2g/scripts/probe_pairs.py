from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from llm_h2g.data import load_hghda_data
from llm_h2g.training import build_model

def load_config(path):
    import yaml
    with open(path,"r",encoding="utf-8") as h:
        if str(path).endswith(".json"):
            d=json.load(h); return d.get("config",d)
        return yaml.safe_load(h)

def load_names(path):
    out={}
    if not path or not Path(path).exists(): return out
    with open(path,"r",encoding="utf-8",errors="replace",newline="") as h:
        for row in csv.DictReader(h):
            i=(row.get("id") or "").strip(); n=(row.get("name") or "").strip()
            if i and n: out[i]=n
    return out

def inv(m): return {v:k for k,v in m.items()}

# herb species substring -> candidate disease-name substrings (distinct classic uses)
MAP = [
    ("Silybum marianum", ["Chemical and Drug Induced Liver Injury","Liver Cirrhosis","Fatty Liver","Hepatitis"]),
    ("Curcuma longa", ["Colorectal Neoplasms","Colitis, Ulcerative","Colitis","Inflammatory Bowel Diseases"]),
    ("Scutellaria baicalensis", ["Lung Neoplasms","Carcinoma, Hepatocellular","Respiratory Tract Infections"]),
    ("Salvia miltiorrhiza", ["Venous Thromboembolism","Myocardial Ischemia","Atherosclerosis","Liver Cirrhosis"]),
    ("Zingiber officinale", ["Nausea","Vomiting","Osteoarthritis","Arthritis, Rheumatoid","Dysmenorrhea"]),
    ("Panax ginseng", ["Erectile Dysfunction","Fatigue","Cognition Disorders","Diabetes Mellitus, Type 2"]),
    ("Camellia sinensis", ["Prostatic Neoplasms","Breast Neoplasms","Obesity"]),
    ("Withania somnifera", ["Anxiety Disorders","Sleep Initiation and Maintenance Disorders","Cognition Disorders"]),
    ("Glycyrrhiza glabra", ["Peptic Ulcer","Stomach Ulcer","Gastritis","Bronchitis"]),
    ("Glycyrrhiza uralensis", ["Peptic Ulcer","Gastritis","Pharyngitis"]),
    ("Astragalus membranaceus", ["Diabetic Nephropathies","Kidney Diseases","Heart Failure"]),
    ("Lycium barbarum", ["Macular Degeneration","Diabetic Retinopathy","Retinal Diseases"]),
]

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
    # disease name -> index (exact, case-insensitive)
    dname2idx={}
    for d in range(ND):
        dname2idx.setdefault(dn.get(dis_inv[d],"").lower(), d)
    known=set((int(h),int(d)) for h,d,y in data.hd_pairs.tolist() if int(y)==1)
    ckpts=sorted((root/args.checkpoint_dir).glob(f"{args.model}_fold*.pt"))
    enc=[]
    for cp in ckpts:
        m=build_model(args.model,data,cfg,dev); m.load_state_dict(torch.load(cp,map_location=dev)["state_dict"]); m.eval()
        with torch.no_grad(): ha,da,_=m.encode_all()
        enc.append((ha.detach(),da.detach(),m))
    def score(h,d):
        with torch.no_grad():
            hb=torch.tensor([h],device=dev); db=torch.tensor([d],device=dev)
            s=[torch.sigmoid(m.predictor(ha[hb],da[db])).item() for ha,da,m in enc]
        return float(np.mean(s)), float(np.std(s))
    for herb_sub, dis_list in MAP:
        # first matching herb species (prefer exact-ish)
        h=None; hname=None
        for hi in range(NH):
            nm=hn.get(herb_inv[hi],"")
            if herb_sub.lower() in nm.lower():
                h=hi; hname=nm; break
        if h is None:
            print(f"[probe] HERB NOT FOUND: {herb_sub}"); continue
        print(f"\n### {hname}  (idx {h})")
        for ds in dis_list:
            d=dname2idx.get(ds.lower())
            if d is None:
                print(f"    [no disease in vocab] {ds}"); continue
            sm,sd=score(h,d)
            kp=int((h,d) in known)
            print(f"    {ds[:44]:44s} score={sm:.4f}  known={kp}")
    print("[probe] done")

if __name__=="__main__":
    main()
