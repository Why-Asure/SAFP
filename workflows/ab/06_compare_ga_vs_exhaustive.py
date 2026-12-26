#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_compare_ga_vs_exhaustive.py

K=1/K=2 用 exhaustive 已知全局最优。
本脚本比较每个 GA seed 是否找到相同/接近的最优值，
仅比较相同输入、相同可行性标准下的模型预测结果。
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exhaustive_dir",required=True)
    ap.add_argument("--ga_dir",required=True)
    ap.add_argument("--out_csv",required=True)
    ap.add_argument("--require-matched-inputs", action="store_true",
                    help="Require verified saturation, matching model hashes, pairs and cutoffs.")
    args=ap.parse_args()
    if args.require_matched_inputs:
        from safp.design import check_comparison_sources
        check_comparison_sources(args.exhaustive_dir, args.ga_dir)
    else:
        print("Comparison without fingerprint verification. Use --require-matched-inputs for new runs.")

    ex=pd.read_csv(Path(args.exhaustive_dir)/"exhaustive_summary.csv", dtype={"pair_id":str}, keep_default_na=False)
    ga=pd.read_csv(Path(args.ga_dir)/"ga_best_each_run.csv", dtype={"pair_id":str}, keep_default_na=False)

    ex=ex[ex["K"].isin([1,2])][
        ["pair_id","K","best_AP","best_P_SA","best_sequence","best_mutations"]
    ].rename(columns={
        "best_AP":"exact_best_AP",
        "best_P_SA":"exact_best_P_SA",
        "best_sequence":"exact_best_sequence",
        "best_mutations":"exact_best_mutations",
    })

    ga = ga[ga["K"].isin([1, 2])]
    if args.require_matched_inputs:
        keys = lambda df: set(zip(df.pair_id, df.K))
        if keys(ga) != keys(ex):
            raise ValueError("Different pair IDs or K values for GA and exhaustive comparison.")
    m=ga.merge(ex,on=["pair_id","K"],how="inner", validate="many_to_one")
    if m.empty:
        raise ValueError("No matching pair IDs at K=1 or K=2.")
    m["AP_gap_to_exact"]=m["exact_best_AP"]-m["AP_mean"]
    m["found_exact_sequence"]=(m["best_sequence"]==m["exact_best_sequence"]).astype(int)
    Path(args.out_csv).parent.mkdir(parents=True,exist_ok=True)
    m.to_csv(args.out_csv,index=False)

    print(
        m.groupby(["pair_id","K"])[
            ["AP_gap_to_exact","found_exact_sequence"]
        ].agg(["mean","std","max"]).to_string()
    )


if __name__=="__main__":
    main()
