#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_epistasis_analysis.py

使用 B 的：
    saturation single mutants
    exhaustive K=2 double mutants

计算：
    epsilon_AP = AP_double - AP_single_i - AP_single_j + AP_WT

epsilon > 0：双突变产生正协同（positive epistasis）
epsilon < 0：两个单突变组合后互相抵消

输出：
    每个具体双突变的 epsilon
    position-position mean/max epistasis matrix
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


MUT_RE = re.compile(r"([A-Z])(\d+)([A-Z])")


def parse_mutations(s):
    out = []
    for token in str(s).split(";"):
        m = MUT_RE.fullmatch(token.strip())
        if not m:
            continue
        out.append((m.group(1), int(m.group(2)), m.group(3)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--saturation_dir", required=True)
    ap.add_argument("--exhaustive_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(args.pairs, dtype={"pair_id":str}, keep_default_na=False)
    b_df = pairs[pairs["role"]=="B"]
    sat = pd.read_csv(Path(args.saturation_dir)/"saturation_mutagenesis_long.csv", dtype={"pair_id":str}, keep_default_na=False)
    base = pd.read_csv(Path(args.saturation_dir)/"wt_model_baselines.csv", dtype={"pair_id":str}, keep_default_na=False)
    base = base[base["role"]=="B"].set_index("pair_id")

    for _, b in b_df.iterrows():
        pid = b["pair_id"]
        wt_ap = float(base.loc[pid,"pred_AP"])

        g = sat[
            (sat["pair_id"]==pid)
            & (sat["role"]=="B")
            & (sat["is_wt_cell"]==0)
        ]
        single_ap = {
            (int(r.position), r.mut_aa): float(r.AP_mean)
            for _,r in g.iterrows()
        }

        k2_path = Path(args.exhaustive_dir)/f"{pid}_K2_all.csv"
        if not k2_path.exists():
            print(f"[SKIP] missing {k2_path}")
            continue
        d = pd.read_csv(k2_path)

        eps_rows=[]
        for _,r in d.iterrows():
            muts=parse_mutations(r["mutations"])
            if len(muts)!=2:
                continue
            _,p1,a1=muts[0]
            _,p2,a2=muts[1]
            ap1=single_ap[(p1,a1)]
            ap2=single_ap[(p2,a2)]
            eps=float(r["AP_mean"] - ap1 - ap2 + wt_ap)
            eps_rows.append({
                "pair_id":pid,
                "mutation1":f"{b['sequence'][p1-1]}{p1}{a1}",
                "mutation2":f"{b['sequence'][p2-1]}{p2}{a2}",
                "pos1":p1,
                "pos2":p2,
                "AP_double":r["AP_mean"],
                "AP_single1":ap1,
                "AP_single2":ap2,
                "AP_WT":wt_ap,
                "epsilon_AP":eps,
            })
        e=pd.DataFrame(eps_rows)
        e.to_csv(out/f"{pid}_double_mutant_epistasis.csv",index=False)

        mean_mat=e.pivot_table(index="pos1",columns="pos2",values="epsilon_AP",aggfunc="mean")
        max_mat=e.pivot_table(index="pos1",columns="pos2",values="epsilon_AP",aggfunc="max")
        mean_mat.to_csv(out/f"{pid}_position_mean_epistasis.csv")
        max_mat.to_csv(out/f"{pid}_position_max_epistasis.csv")

    print(f"Saved to: {out}")


if __name__=="__main__":
    main()
