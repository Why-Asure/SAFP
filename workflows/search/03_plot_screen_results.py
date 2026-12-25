#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--audited_csv",required=True)
    p.add_argument("--final_csv",required=True)
    p.add_argument("--out_dir",required=True)
    p.add_argument("--novelty_threshold",type=float,default=0.65)
    p.add_argument("--ap_threshold",type=float,default=1.5)
    args=p.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(args.audited_csv); f=pd.read_csv(args.final_csv)

    # Primary requested plot: x=max similarity, y=predicted AP; classification probability shown by color.
    plt.figure(figsize=(8.5,6.5))
    sc=plt.scatter(a["MaxSim_train_all"],a["AP_mean"],c=a["P_SA_mean"],s=18,alpha=0.55)
    if len(f):
        plt.scatter(f["MaxSim_train_all"],f["AP_mean"],facecolors="none",edgecolors="black",s=42,linewidths=0.8,label="Final novel candidates")
    plt.axvline(args.novelty_threshold,linestyle="--",linewidth=1.3)
    plt.axhline(args.ap_threshold,linestyle="--",linewidth=1.3)
    plt.xlabel("Maximum similarity to training set")
    plt.ylabel("Predicted aggregation propensity (AP)")
    cb=plt.colorbar(sc); cb.set_label("P(Self-assembly)")
    if len(f): plt.legend()
    plt.tight_layout(); plt.savefig(out/"MaxSim_train_vs_predicted_AP.png",dpi=300); plt.close()

    # Bias diagnostic: does AP mainly increase with aromatic content?
    plt.figure(figsize=(8.5,6.5))
    sc=plt.scatter(a["aromatic_fraction"],a["AP_mean"],c=a["MaxSim_train_all"],s=18,alpha=0.55)
    plt.axhline(args.ap_threshold,linestyle="--",linewidth=1.3)
    plt.xlabel("Aromatic-residue fraction (F/W/Y)")
    plt.ylabel("Predicted aggregation propensity (AP)")
    cb=plt.colorbar(sc); cb.set_label("Maximum similarity to training set")
    plt.tight_layout(); plt.savefig(out/"Aromatic_fraction_vs_predicted_AP.png",dpi=300); plt.close()

    if "MaxSim_experimental_positive" in a.columns:
        plt.figure(figsize=(8.5,6.5))
        sc=plt.scatter(a["MaxSim_experimental_positive"],a["AP_mean"],c=a["P_SA_mean"],s=18,alpha=0.55)
        plt.axhline(args.ap_threshold,linestyle="--",linewidth=1.3)
        plt.xlabel("Maximum similarity to experimentally confirmed positive set")
        plt.ylabel("Predicted aggregation propensity (AP)")
        cb=plt.colorbar(sc); cb.set_label("P(Self-assembly)")
        plt.tight_layout(); plt.savefig(out/"MaxSim_experimental_positive_vs_AP.png",dpi=300); plt.close()

    print("Figures saved to",out)

if __name__=="__main__": main()
