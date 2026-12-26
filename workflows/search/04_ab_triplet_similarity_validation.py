#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Use all three A/B pairs as replicated local case studies.
Combines WT baselines, exact K1/K2 top candidates and GA K1/K2/K3 best candidates,
then audits max similarity to training using the same metric as the global search.
"""
from __future__ import annotations
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from importlib.machinery import SourceFileLoader

# Reuse exact similarity implementation from script 02 to guarantee identical metric.
HERE=Path(__file__).resolve().parent
simmod=SourceFileLoader("simmod",str(HERE/"02_filter_composition_and_similarity.py")).load_module()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pairs",required=True)
    p.add_argument("--wt_baselines",required=True)
    p.add_argument("--exhaustive_dir",required=True)
    p.add_argument("--ga_dir",required=True)
    p.add_argument("--train_csv",nargs="+",required=True)
    p.add_argument("--out_dir",required=True)
    p.add_argument("--novelty_threshold",type=float,default=0.65)
    p.add_argument("--ap_threshold",type=float,default=1.5)
    p.add_argument("--p_threshold",type=float,default=0.90)
    p.add_argument("--top_exact_each_k",type=int,default=50)
    args=p.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(args.pairs); wt=pd.read_csv(args.wt_baselines)
    rows=[]
    # WT A/B
    for _,r in wt.iterrows():
        rows.append({"pair_id":r["pair_id"],"source":f"WT_{r['role']}","sequence":r["sequence"],
                     "K":0,"AP_mean":r["pred_AP"],"P_SA_mean":r["pred_P_SA"],"mutations":"WT"})
    # exact K1/K2 top50
    for f in sorted(Path(args.exhaustive_dir).glob("*_K[12]_top50.csv")):
        d=pd.read_csv(f).head(args.top_exact_each_k)
        for _,r in d.iterrows():
            rows.append({"pair_id":r["pair_id"],"source":f"Exact_K{int(r['K'])}","sequence":r["mutant_sequence"],
                         "K":int(r["K"]),"AP_mean":r["AP_mean"],"P_SA_mean":r["P_SA_mean"],"mutations":r["mutations"]})
    # GA best each run, deduplicate exact same sequence per pair/K
    g=pd.read_csv(Path(args.ga_dir)/"ga_best_each_run.csv")
    g=g.sort_values("AP_mean",ascending=False).drop_duplicates(["pair_id","K","best_sequence"])
    for _,r in g.iterrows():
        rows.append({"pair_id":r["pair_id"],"source":f"GA_K{int(r['K'])}","sequence":r["best_sequence"],
                     "K":int(r["K"]),"AP_mean":r["AP_mean"],"P_SA_mean":r["P_SA_mean"],"mutations":r["mutations"]})
    d=pd.DataFrame(rows).drop_duplicates(["pair_id","source","sequence"])

    train=set()
    for x in args.train_csv: train.update(simmod.load_sequences(x))
    train=sorted(train); groups,lists=simmod.build_groups(train)
    maxs=[]; near=[]
    for s in d["sequence"]:
        z,n,_=simmod.max_similarity_one(s,groups,lists); maxs.append(z); near.append(n)
    d["MaxSim_train"]=maxs; d["nearest_train_sequence"]=near
    d["joint_positive"]=(d["AP_mean"]>=args.ap_threshold)&(d["P_SA_mean"]>=args.p_threshold)
    d["novel_joint_positive"]=d["joint_positive"]&(d["MaxSim_train"]<args.novelty_threshold)
    d.to_csv(out/"AB_triplet_similarity_audit.csv",index=False)

    summary=[]
    for pair,gp in d.groupby("pair_id"):
        b=gp[gp["source"]=="WT_B"].iloc[0] if (gp["source"]=="WT_B").any() else None
        feasible=gp[gp["novel_joint_positive"]]
        summary.append({"pair_id":pair,"WT_B_AP":float(b["AP_mean"]) if b is not None else np.nan,
                        "WT_B_P_SA":float(b["P_SA_mean"]) if b is not None else np.nan,
                        "WT_B_MaxSim_train":float(b["MaxSim_train"]) if b is not None else np.nan,
                        "n_novel_joint_positive":len(feasible),
                        "minimal_K_novel_conversion":int(feasible[feasible["K"]>0]["K"].min()) if (feasible["K"]>0).any() else np.nan,
                        "best_novel_AP":float(feasible["AP_mean"].max()) if len(feasible) else np.nan})

        plt.figure(figsize=(8,6))
        for src,gg in gp.groupby("source"):
            plt.scatter(gg["MaxSim_train"],gg["AP_mean"],s=28,alpha=0.65,label=src)
        plt.axvline(args.novelty_threshold,linestyle="--",linewidth=1.2)
        plt.axhline(args.ap_threshold,linestyle="--",linewidth=1.2)
        plt.xlabel("Maximum similarity to training set")
        plt.ylabel("Predicted aggregation propensity (AP)")
        plt.title(pair)
        plt.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(out/f"{pair}_MaxSim_vs_AP.png",dpi=300); plt.close()
    pd.DataFrame(summary).to_csv(out/"AB_triplet_summary.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False)); print("Saved to",out)

if __name__=="__main__": main()
