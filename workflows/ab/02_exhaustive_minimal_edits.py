#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_exhaustive_minimal_edits.py

对每个 B 做 EXACT K-site mutation exhaustive search。

默认建议：
    K=1,2 全穷举
可选：
    K=3 也能穷举，但数量明显增大

候选数：
    C(L,K) * 19^K

这一步的意义：
1) K=1/K=2 给出真正全局最优，不依赖 GA 随机性；
2) 后续可用来检查 GA 是否真的搜到了接近最优解；
3) K=2 结果还能用于 epistasis 分析。
"""
from __future__ import annotations
import argparse
import itertools
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from model_adapter import EnsemblePredictor
from safp.design import add_model_arguments, build_predictor, validate_pairs, validate_saturation, write_manifest

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def raw_phys(seq):
    p = ProteinAnalysis(seq)
    return np.array([
        p.molecular_weight() / 1000.0,
        p.aromaticity(),
        p.instability_index() / 100.0,
        p.gravy(),
        p.isoelectric_point() / 10.0,
    ], dtype=float)


def iter_exact_k_mutants(seq: str, k: int):
    L = len(seq)
    for positions in itertools.combinations(range(L), k):
        aa_choices = [
            [aa for aa in AA20 if aa != seq[pos]]
            for pos in positions
        ]
        for replacements in itertools.product(*aa_choices):
            chars = list(seq)
            muts = []
            for pos, aa in zip(positions, replacements):
                old = chars[pos]
                chars[pos] = aa
                muts.append(f"{old}{pos+1}{aa}")
            yield "".join(chars), ";".join(muts), ",".join(str(x+1) for x in positions)


def score_stream(
    predictor,
    seq_iter: Iterable,
    wt_seq: str,
    wt_ap: float,
    wt_p: float,
    pair_id: str,
    k: int,
    batch_size: int,
    ap_threshold: float,
    p_threshold: float,
):
    wt_phys = raw_phys(wt_seq)
    batch = []

    def flush(batch):
        if not batch:
            return []
        seqs = [x[0] for x in batch]
        pred = predictor.predict(seqs)
        rows = []
        for i, (seq, muts, positions) in enumerate(batch):
            phys_dist = float(np.linalg.norm(raw_phys(seq) - wt_phys))
            rows.append({
                "pair_id": pair_id,
                "K": k,
                "WT_sequence": wt_seq,
                "mutant_sequence": seq,
                "mutations": muts,
                "mutated_positions": positions,
                "AP_mean": float(pred["AP_mean"][i]),
                "AP_std": float(pred["AP_std"][i]),
                "P_SA_mean": float(pred["P_SA_mean"][i]),
                "P_SA_std": float(pred["P_SA_std"][i]),
                "delta_AP": float(pred["AP_mean"][i] - wt_ap),
                "delta_P_SA": float(pred["P_SA_mean"][i] - wt_p),
                "phys_distance_raw5": phys_dist,
                "feasible": int(
                    pred["AP_mean"][i] > ap_threshold
                    and pred["P_SA_mean"][i] > p_threshold
                ),
            })
        return rows

    for item in seq_iter:
        batch.append(item)
        if len(batch) >= batch_size:
            yield from flush(batch)
            batch = []
    if batch:
        yield from flush(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--saturation_dir", required=True)
    add_model_arguments(ap)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=[1,2])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--ap_threshold", type=float, default=1.5)
    ap.add_argument("--p_threshold", type=float, default=0.90)
    ap.add_argument("--top_n", type=int, default=200)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)

    pair_df = validate_pairs(args.pairs, args.ks)
    b_df = pair_df[pair_df["role"] == "B"].copy()

    baselines = pd.read_csv(Path(args.saturation_dir) / "wt_model_baselines.csv", dtype={"pair_id":str}, keep_default_na=False)
    baselines = baselines[baselines["role"] == "B"].set_index("pair_id")

    predictor = build_predictor(args, EnsemblePredictor)
    verified = validate_saturation(args, predictor)
    write_manifest(out, args, predictor, verified)

    all_top = []
    count_rows = []

    for _, b in b_df.iterrows():
        pid = b["pair_id"]
        wt = b["sequence"]
        wt_ap = float(baselines.loc[pid, "pred_AP"])
        wt_p = float(baselines.loc[pid, "pred_P_SA"])

        for k in args.ks:
            if k < 1 or k > len(wt):
                continue
            n_expected = int(
                np.math.comb(len(wt), k) * (19 ** k)
            ) if hasattr(np, "math") else None
            # Python版本兼容
            import math
            n_expected = math.comb(len(wt), k) * (19 ** k)
            print(f"[Exhaustive] {pid} | L={len(wt)} | K={k} | N={n_expected:,}")

            rows = []
            for r in score_stream(
                predictor=predictor,
                seq_iter=iter_exact_k_mutants(wt, k),
                wt_seq=wt,
                wt_ap=wt_ap,
                wt_p=wt_p,
                pair_id=pid,
                k=k,
                batch_size=args.batch_size,
                ap_threshold=args.ap_threshold,
                p_threshold=args.p_threshold,
            ):
                rows.append(r)

            df = pd.DataFrame(rows)
            # 排序：先满足 AP+分类双条件，再 AP，再 P(SA)，最后理化变化小
            df = df.sort_values(
                ["feasible","AP_mean","P_SA_mean","phys_distance_raw5"],
                ascending=[False,False,False,True],
            ).reset_index(drop=True)

            full_path = out / f"{pid}_K{k}_all.csv"
            df.to_csv(full_path, index=False)
            top = df.head(args.top_n).copy()
            top["rank"] = np.arange(1, len(top) + 1)
            top.to_csv(out / f"{pid}_K{k}_top{args.top_n}.csv", index=False)
            all_top.append(top)

            count_rows.append({
                "pair_id": pid,
                "K": k,
                "n_total": len(df),
                "n_feasible": int(df["feasible"].sum()),
                "feasible_rate": float(df["feasible"].mean()),
                "best_AP": float(df.iloc[0]["AP_mean"]),
                "best_P_SA": float(df.iloc[0]["P_SA_mean"]),
                "best_sequence": df.iloc[0]["mutant_sequence"],
                "best_mutations": df.iloc[0]["mutations"],
            })

    if all_top:
        pd.concat(all_top, ignore_index=True).to_csv(out / "all_pairs_top_candidates.csv", index=False)
    pd.DataFrame(count_rows).to_csv(out / "exhaustive_summary.csv", index=False)
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
