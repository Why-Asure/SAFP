#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00_validate_pairs.py

用途
----
1. 验证 pairs.csv 中每对 A/B 是否真的存在于原始数据集；
2. 输出真实 AP、长度、当前 sliding-position identity、composition overlap；
3. 输出5个与 Full+Phys 一致的原始理化特征；
4. 如果给了 train_split.csv，检查 A/B 是否被模型训练集直接见过；
5. 如果给了 cluster assignment，可报告它们的 cluster_id。

这里不调用模型，只做 pair 数据质量审计。
"""
from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from safp.design import validate_pairs
from Bio.SeqUtils.ProtParam import ProteinAnalysis


AA20 = "ACDEFGHIKLMNPQRSTVWY"


def clean_seq(s):
    seq = str(s).upper().strip()
    if not seq or set(seq) - set(AA20):
        raise ValueError(f"Nonstandard or empty sequence in reference: {s!r}")
    return seq


def sliding_identity_long_norm(a: str, b: str):
    """
    与前面 LCO 讨论一致：
    允许无 gap 的相对滑动/overhang；
    取所有 offset 中 exact residue match 最大值；
    用更长序列长度归一化。
    """
    a, b = clean_seq(a), clean_seq(b)
    best = 0
    best_offset = None
    for offset in range(-(len(b) - 1), len(a)):
        matches = 0
        for i, aa in enumerate(a):
            j = i - offset
            if 0 <= j < len(b) and aa == b[j]:
                matches += 1
        if matches > best:
            best = matches
            best_offset = offset
    return best / max(len(a), len(b)), best, best_offset


def composition_overlap(a: str, b: str):
    ca, cb = Counter(a), Counter(b)
    common = sum(min(ca[x], cb[x]) for x in set(ca) | set(cb))
    return common / max(len(a), len(b)), common


def phys(seq):
    p = ProteinAnalysis(seq)
    return {
        "MW_kDa": p.molecular_weight() / 1000.0,
        "aromaticity": p.aromaticity(),
        "instability_div100": p.instability_index() / 100.0,
        "GRAVY": p.gravy(),
        "pI_div10": p.isoelectric_point() / 10.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--train_csv", default=None)
    ap.add_argument("--cluster_csv", default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset, keep_default_na=False)
    df = df.rename(columns={"Feature": "sequence", "Label": "raw_label"})
    if "raw_label" not in df.columns:
        for column in ("ap", "AP"):
            if column in df.columns:
                df = df.rename(columns={column: "raw_label"})
                break
    df["sequence"] = df["sequence"].map(clean_seq)
    df["raw_label"] = pd.to_numeric(df["raw_label"], errors="coerce")

    pairs = validate_pairs(args.pairs)

    train_set = None
    if args.train_csv:
        t = pd.read_csv(args.train_csv, keep_default_na=False)
        seq_col = "sequence" if "sequence" in t.columns else "Feature"
        train_set = set(t[seq_col].astype(str).map(clean_seq))

    cluster_map = None
    if args.cluster_csv:
        c = pd.read_csv(args.cluster_csv, keep_default_na=False)
        if "sequence" not in c.columns or "cluster_id" not in c.columns:
            raise ValueError("cluster_csv must contain sequence,cluster_id")
        c["sequence"] = c["sequence"].map(clean_seq)
        cluster_map = dict(zip(c["sequence"], c["cluster_id"].astype(str)))

    rows = []
    for _, r in pairs.iterrows():
        seq = r["sequence"]
        found = df[df["sequence"] == seq]
        if len(found) == 0:
            raise ValueError(f"Sequence not found in dataset: {seq}")
        dataset_label = float(found.iloc[0]["raw_label"])
        if (not np.isfinite(found["raw_label"]).all()
                or not np.allclose(found["raw_label"], dataset_label, atol=1e-6, rtol=0)
                or not np.isclose(dataset_label, float(r["true_ap"]), atol=1e-6, rtol=0)):
            raise ValueError(f"Missing or conflicting reference AP for {seq}. Check pairs.csv and dataset.")
        x = {
            "pair_id": r["pair_id"],
            "role": r["role"],
            "sequence": seq,
            "length": len(seq),
            "pairs_csv_true_ap": float(r["true_ap"]),
            "dataset_true_ap": dataset_label,
            "class_true": int(dataset_label > 1.5),
            "seen_in_train": (seq in train_set) if train_set is not None else np.nan,
            "cluster_id": cluster_map.get(seq, "") if cluster_map is not None else "",
        }
        x.update(phys(seq))
        rows.append(x)

    detail = pd.DataFrame(rows)
    detail.to_csv(out / "pair_sequence_audit.csv", index=False)

    pair_rows = []
    for pid, g in detail.groupby("pair_id", sort=False):
        A = g[g["role"] == "A"].iloc[0]
        B = g[g["role"] == "B"].iloc[0]
        sim, nmatch, offset = sliding_identity_long_norm(A.sequence, B.sequence)
        comp, ncommon = composition_overlap(A.sequence, B.sequence)
        pair_rows.append({
            "pair_id": pid,
            "A": A.sequence,
            "B": B.sequence,
            "len_A": len(A.sequence),
            "len_B": len(B.sequence),
            "AP_A_true": A.dataset_true_ap,
            "AP_B_true": B.dataset_true_ap,
            "delta_true_AP_A_minus_B": A.dataset_true_ap - B.dataset_true_ap,
            "sliding_identity_long_norm": sim,
            "best_exact_matches": nmatch,
            "best_offset": offset,
            "composition_overlap": comp,
            "common_residue_count": ncommon,
            "same_length": len(A.sequence) == len(B.sequence),
        })

    summary = pd.DataFrame(pair_rows)
    summary.to_csv(out / "pair_level_audit.csv", index=False)

    print("\n=== PAIR AUDIT ===")
    print(summary.to_string(index=False))
    if train_set is not None:
        print("\n=== TRAIN-SEEN CHECK ===")
        print(detail[["pair_id","role","sequence","seen_in_train"]].to_string(index=False))
        if detail["seen_in_train"].fillna(False).any():
            print(
                "\n[IMPORTANT] At least one A/B is in the supplied training split. "
                "For a strong mechanistic/generalization claim, use a checkpoint "
                "where the entire A/B cluster is held out."
            )


if __name__ == "__main__":
    main()
