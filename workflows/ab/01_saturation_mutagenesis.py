#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01_saturation_mutagenesis.py

对三对 A/B 做 in-silico saturation mutagenesis (ISM)。

每条 L 长度序列：
    每个位点 -> 其他19种天然氨基酸
    + 原始AA作为 delta=0 的热图基准

定义：
    delta_AP = AP_pred(mutant) - AP_pred(WT)
    delta_PSA = P_SA(mutant) - P_SA(WT)

注意：delta 一定使用同一个模型的 WT 预测作为基准，
而不是 mutant prediction - dataset true AP。
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model_adapter import EnsemblePredictor
from safp.design import add_model_arguments, build_predictor, validate_pairs, validate_saturation, write_manifest

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def make_mutants(seq: str):
    rows = []
    for pos, wt in enumerate(seq):
        # 原始AA保留一格，便于 20 列 heatmap
        rows.append({
            "position": pos + 1,
            "wt_aa": wt,
            "mut_aa": wt,
            "mutant_sequence": seq,
            "is_wt_cell": 1,
        })
        for aa in AA20:
            if aa == wt:
                continue
            mut = list(seq)
            mut[pos] = aa
            rows.append({
                "position": pos + 1,
                "wt_aa": wt,
                "mut_aa": aa,
                "mutant_sequence": "".join(mut),
                "is_wt_cell": 0,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    add_model_arguments(ap)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--ap_threshold", type=float, default=1.5)
    ap.add_argument("--p_threshold", type=float, default=0.90)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)

    pairs = validate_pairs(args.pairs)
    predictor = build_predictor(args, EnsemblePredictor)
    write_manifest(out, args, predictor)

    all_rows = []
    baseline_rows = []

    for _, p in pairs.iterrows():
        pid = p["pair_id"]
        role = p["role"]
        wt_seq = str(p["sequence"]).strip().upper()
        true_ap = float(p["true_ap"])

        wt_pred = predictor.predict([wt_seq])
        wt_ap = float(wt_pred["AP_mean"][0])
        wt_p = float(wt_pred["P_SA_mean"][0])

        baseline_rows.append({
            "pair_id": pid,
            "role": role,
            "sequence": wt_seq,
            "true_AP": true_ap,
            "pred_AP": wt_ap,
            "pred_P_SA": wt_p,
            "AP_error": wt_ap - true_ap,
            "model_consistent_with_true_class": int((wt_ap > args.ap_threshold) == (true_ap > args.ap_threshold)),
        })

        muts = make_mutants(wt_seq)
        unique_seqs = list(dict.fromkeys(x["mutant_sequence"] for x in muts))
        pred = predictor.predict(unique_seqs)
        pred_map = {
            s: (float(apm), float(aps), float(pm), float(ps))
            for s, apm, aps, pm, ps in zip(
                unique_seqs,
                pred["AP_mean"], pred["AP_std"],
                pred["P_SA_mean"], pred["P_SA_std"],
            )
        }

        for m in muts:
            apm, aps, pm, ps = pred_map[m["mutant_sequence"]]
            is_rescue = int(
                role == "B"
                and apm > args.ap_threshold
                and pm > args.p_threshold
            )
            is_knockout = int(
                role == "A"
                and (
                    apm <= args.ap_threshold
                    or pm < 0.5
                )
            )
            all_rows.append({
                "pair_id": pid,
                "role": role,
                "wt_sequence": wt_seq,
                "true_AP_WT": true_ap,
                "WT_pred_AP": wt_ap,
                "WT_pred_P_SA": wt_p,
                **m,
                "AP_mean": apm,
                "AP_std": aps,
                "P_SA_mean": pm,
                "P_SA_std": ps,
                "delta_AP": 0.0 if m["is_wt_cell"] else apm - wt_ap,
                "delta_P_SA": 0.0 if m["is_wt_cell"] else pm - wt_p,
                "crosses_AP_1p5": int(apm > args.ap_threshold),
                "consensus_SA": int(apm > args.ap_threshold and pm > args.p_threshold),
                "B_rescue": is_rescue,
                "A_knockout": is_knockout,
            })

    long_df = pd.DataFrame(all_rows)
    baseline_df = pd.DataFrame(baseline_rows)
    long_df.to_csv(out / "saturation_mutagenesis_long.csv", index=False)
    baseline_df.to_csv(out / "wt_model_baselines.csv", index=False)

    # 每个 role / pair 输出矩阵
    for (pid, role), g in long_df.groupby(["pair_id", "role"], sort=False):
        for value in ["delta_AP", "delta_P_SA", "AP_mean", "P_SA_mean", "B_rescue", "A_knockout"]:
            mat = g.pivot(index="position", columns="mut_aa", values=value)
            mat = mat.reindex(columns=list(AA20))
            mat.to_csv(out / f"{pid}_{role}_{value}_matrix.csv")

    # 位点总结
    summary_rows = []
    mutated = long_df[long_df["is_wt_cell"] == 0].copy()
    for (pid, role, pos), g in mutated.groupby(["pair_id","role","position"]):
        best = g.sort_values(["delta_AP","delta_P_SA"], ascending=False).iloc[0]
        worst = g.sort_values(["delta_AP","delta_P_SA"], ascending=True).iloc[0]
        summary_rows.append({
            "pair_id": pid,
            "role": role,
            "position": int(pos),
            "wt_aa": g.iloc[0]["wt_aa"],
            "best_mut_aa": best["mut_aa"],
            "max_delta_AP": best["delta_AP"],
            "best_mut_P_SA": best["P_SA_mean"],
            "worst_mut_aa": worst["mut_aa"],
            "min_delta_AP": worst["delta_AP"],
            "rescue_fraction_19": g["B_rescue"].mean() if role == "B" else np.nan,
            "knockout_fraction_19": g["A_knockout"].mean() if role == "A" else np.nan,
            "mean_delta_AP": g["delta_AP"].mean(),
        })
    pd.DataFrame(summary_rows).to_csv(out / "position_summary.csv", index=False)

    print("\n=== WT MODEL BASELINES ===")
    print(baseline_df.to_string(index=False))
    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
