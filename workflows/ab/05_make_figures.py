#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_make_figures.py

生成主分析图：
1. A/B delta_AP saturation heatmap
2. A/B delta_P(SA) heatmap
3. B rescue capacity by position
4. A knockout sensitivity by position
5. GA evolution trajectory (best AP)
6. Optional epistasis heatmaps

服务器无 Times New Roman 时自动使用 DejaVu Serif。
"""
from __future__ import annotations
import argparse
from pathlib import Path
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

AA20=list("ACDEFGHIKLMNPQRSTVWY")


def heatmap(mat, title, outpath, center_zero=True, xlabel="Substituted amino acid"):
    arr=mat.to_numpy(dtype=float)
    fig,ax=plt.subplots(figsize=(11,4.8))
    if center_zero:
        vmax=np.nanmax(np.abs(arr))
        vmax=1e-6 if not np.isfinite(vmax) or vmax==0 else vmax
        im=ax.imshow(arr,aspect="auto",vmin=-vmax,vmax=vmax,cmap="coolwarm")
    else:
        im=ax.imshow(arr,aspect="auto",cmap="viridis")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels([f"P{x}" for x in mat.index])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Position")
    ax.set_title(title)
    fig.colorbar(im,ax=ax)
    fig.tight_layout()
    fig.savefig(outpath,dpi=300,bbox_inches="tight")
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--saturation_dir",required=True)
    ap.add_argument("--ga_dir",default=None)
    ap.add_argument("--epistasis_dir",default=None)
    ap.add_argument("--out_dir",required=True)
    args=ap.parse_args()

    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    sat=pd.read_csv(Path(args.saturation_dir)/"saturation_mutagenesis_long.csv", dtype={"pair_id":str}, keep_default_na=False)
    pos=pd.read_csv(Path(args.saturation_dir)/"position_summary.csv", dtype={"pair_id":str}, keep_default_na=False)

    for (pid,role),g in sat.groupby(["pair_id","role"],sort=False):
        for col,label in [("delta_AP","ΔAP"),("delta_P_SA","ΔP(SA)")]:
            mat=g.pivot(index="position",columns="mut_aa",values=col).reindex(columns=AA20)
            heatmap(
                mat,
                f"{pid} {role}: {label} saturation mutagenesis",
                out/f"{pid}_{role}_{col}_heatmap.png",
                center_zero=True,
            )

    # 每个 pair 的 A knockout / B rescue 位点强度
    for pid,g in pos.groupby("pair_id",sort=False):
        b=g[g.role=="B"].sort_values("position")
        a=g[g.role=="A"].sort_values("position")
        if len(b):
            fig,ax=plt.subplots(figsize=(7,4.5))
            ax.bar(b["position"],b["max_delta_AP"])
            ax.axhline(0,linestyle="--",linewidth=1)
            ax.set_xlabel("Position")
            ax.set_ylabel("Maximum ΔAP among 19 substitutions")
            ax.set_title(f"{pid}: B rescue capacity")
            fig.tight_layout()
            fig.savefig(out/f"{pid}_B_rescue_capacity.png",dpi=300,bbox_inches="tight")
            plt.close(fig)
        if len(a):
            fig,ax=plt.subplots(figsize=(7,4.5))
            ax.bar(a["position"],-a["min_delta_AP"])
            ax.set_xlabel("Position")
            ax.set_ylabel("- minimum ΔAP among 19 substitutions")
            ax.set_title(f"{pid}: A loss-of-function sensitivity")
            fig.tight_layout()
            fig.savefig(out/f"{pid}_A_knockout_sensitivity.png",dpi=300,bbox_inches="tight")
            plt.close(fig)

    if args.ga_dir:
        histories=glob.glob(str(Path(args.ga_dir)/"*_history.csv"))
        if histories:
            hist=pd.concat([pd.read_csv(x, dtype={"pair_id":str}, keep_default_na=False) for x in histories],ignore_index=True)
            # 对不同seed先按 generation 取 mean ± std
            for (pid,k),g in hist.groupby(["pair_id","K"]):
                s=g.groupby("generation")["best_AP"].agg(["mean","std"]).reset_index()
                fig,ax=plt.subplots(figsize=(7,4.5))
                ax.plot(s["generation"],s["mean"],linewidth=2)
                if s["std"].notna().any():
                    lo=(s["mean"]-s["std"].fillna(0)).to_numpy()
                    hi=(s["mean"]+s["std"].fillna(0)).to_numpy()
                    ax.fill_between(s["generation"].to_numpy(),lo,hi,alpha=0.2)
                ax.axhline(1.5,linestyle="--",linewidth=1)
                ax.set_xlabel("Generation")
                ax.set_ylabel("Best predicted AP")
                ax.set_title(f"{pid}, K={k}: GA trajectory")
                fig.tight_layout()
                fig.savefig(out/f"{pid}_K{k}_GA_AP_trajectory.png",dpi=300,bbox_inches="tight")
                plt.close(fig)

    if args.epistasis_dir:
        for p in Path(args.epistasis_dir).glob("*_position_mean_epistasis.csv"):
            mat=pd.read_csv(p,index_col=0)
            heatmap(
                mat,
                p.stem.replace("_"," "),
                out/f"{p.stem}.png",
                xlabel="Position",
                center_zero=True,
            )

    print(f"Figures saved to: {out}")


if __name__=="__main__":
    main()
