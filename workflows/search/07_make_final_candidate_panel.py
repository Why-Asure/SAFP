#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_make_final_candidate_panel.py

从完成expanded novelty + 5-fold ensemble后的候选中，构建一个论文/CGMD用的分层候选panel。
它不重新预测，只做透明的分组选择。

推荐分组：
A. strict novel + high ensemble AP
B. strict novel + F/W/Y <= 1 anti-shortcut
C. strict novel + low similarity to experimental positives (if available)
D. negative controls (需要单独提供，否则本脚本不自动创造)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

AROM = set("FWY")


def aromatic_count(s: str) -> int:
    return sum(a in AROM for a in str(s))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--n_high_ap", type=int, default=10)
    p.add_argument("--n_anti_shortcut", type=int, default=10)
    p.add_argument("--n_exp_novel", type=int, default=10)
    p.add_argument("--ap_threshold", type=float, default=1.5)
    p.add_argument("--p_threshold", type=float, default=0.90)
    args = p.parse_args()

    d = pd.read_csv(args.input_csv).copy()
    if "aromatic_count" not in d.columns:
        d["aromatic_count"] = d["sequence"].map(aromatic_count)

    # 严格候选：train + full reference novel，并要求5-fold均值通过。
    mask = pd.Series(True, index=d.index)
    if "novel_train_and_full" in d.columns:
        mask &= d["novel_train_and_full"].astype(bool)
    if "ensemble_mean_joint_positive" in d.columns:
        mask &= d["ensemble_mean_joint_positive"].astype(bool)
    else:
        if "AP_ens_mean" in d.columns:
            mask &= d["AP_ens_mean"] >= args.ap_threshold
        if "P_SA_ens_mean" in d.columns:
            mask &= d["P_SA_ens_mean"] >= args.p_threshold
    if "all_folds_joint_positive" in d.columns:
        # 推荐最保守版本：所有fold都通过。如果太严格，可以用户自己改成 n_folds>=4。
        mask &= d["all_folds_joint_positive"].astype(bool)

    pool = d[mask].copy()
    if pool.empty:
        raise ValueError("No candidates satisfy strict conditions. Inspect thresholds/columns first.")

    score = "AP_ens_mean" if "AP_ens_mean" in pool.columns else "AP_mean"
    pcol = "P_SA_ens_mean" if "P_SA_ens_mean" in pool.columns else "P_SA_mean"
    pool = pool.sort_values([score, pcol], ascending=[False, False])

    selected = []
    used = set()

    def add_group(sub, n, group):
        nonlocal selected, used
        for _, r in sub.iterrows():
            s = r["sequence"]
            if s in used:
                continue
            z = r.copy()
            z["selection_group"] = group
            selected.append(z)
            used.add(s)
            if sum(1 for x in selected if x["selection_group"] == group) >= n:
                break

    add_group(pool, args.n_high_ap, "A_high_AP_strict_novel")
    add_group(pool[pool["aromatic_count"] <= 1], args.n_anti_shortcut, "B_aromatic_le1_strict_novel")

    if "MaxSim_experimental_positive" in pool.columns:
        exp = pool.sort_values(["MaxSim_experimental_positive", score], ascending=[True, False])
        add_group(exp, args.n_exp_novel, "C_low_exp_similarity_strict_novel")

    out = pd.DataFrame(selected)
    if out.empty:
        raise ValueError("Selection produced no rows")
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out[["selection_group", "sequence", score, pcol, "aromatic_count"] +
              (["MaxSim_train", "MaxSim_full_reference"] if "MaxSim_train" in out.columns else [])].to_string(index=False))
    print("Saved:", args.out_csv)


if __name__ == "__main__":
    main()
