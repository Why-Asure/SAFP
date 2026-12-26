#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_expand_novelty_references.py

对候选同时计算三个参考空间的最大相似度：
1) training set       -> 是否依赖训练近邻
2) full/reference set -> 是否相对整个已有参考数据仍然新颖
3) experimental-positive set (optional) -> 与实验确认自组装肽的关系

相似度严格沿用当前项目定义：
    max exact matches over all ungapped shifts / longer-sequence length
并加入 exact-substring guard，避免短5-mer完整出现在更长reference序列中却因分母较长而被误判novel。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

AA_STR = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {a: i for i, a in enumerate(AA_STR)}


def clean_seq(s: str) -> str:
    s = str(s).upper().strip()
    return "".join(a for a in s if a in AA_TO_INT)


def load_sequences(paths: List[str]) -> List[str]:
    seqs = set()
    for p in paths:
        d = pd.read_csv(p)
        col = "sequence" if "sequence" in d.columns else ("Feature" if "Feature" in d.columns else None)
        if col is None:
            raise ValueError(f"No sequence/Feature column in {p}")
        for s in d[col].dropna():
            s = clean_seq(s)
            if s:
                seqs.add(s)
    return sorted(seqs)


def encode_group(seqs: List[str]) -> np.ndarray:
    if not seqs:
        return np.empty((0, 0), dtype=np.int8)
    L = len(seqs[0])
    arr = np.empty((len(seqs), L), dtype=np.int8)
    for i, s in enumerate(seqs):
        arr[i] = [AA_TO_INT[x] for x in s]
    return arr


def build_groups(seqs: List[str]):
    groups: Dict[int, np.ndarray] = {}
    lists: Dict[int, List[str]] = {}
    for L in sorted(set(map(len, seqs))):
        x = [s for s in seqs if len(s) == L]
        groups[L] = encode_group(x)
        lists[L] = x
    return groups, lists


def max_similarity_one(candidate: str, groups, lists) -> Tuple[float, str | None, int]:
    c = np.asarray([AA_TO_INT[a] for a in candidate], dtype=np.int8)
    lc = len(candidate)
    best = -1.0
    best_seq = None
    best_matches = 0

    # 先检查理论上能达到高相似度的长度，便于early skip。
    lengths = sorted(groups.keys(), key=lambda lt: min(lc, lt) / max(lc, lt), reverse=True)
    for lt in lengths:
        max_possible = min(lc, lt) / max(lc, lt)
        if max_possible <= best:
            continue
        arr = groups[lt]
        if len(arr) == 0:
            continue
        denom = max(lc, lt)
        best_counts = np.zeros(arr.shape[0], dtype=np.int16)
        for offset in range(-(lc - 1), lt):
            t0 = max(0, offset)
            t1 = min(lt, offset + lc)
            if t1 <= t0:
                continue
            c0 = t0 - offset
            c1 = c0 + (t1 - t0)
            counts = np.sum(arr[:, t0:t1] == c[c0:c1], axis=1)
            best_counts = np.maximum(best_counts, counts)
        idx = int(np.argmax(best_counts))
        score = float(best_counts[idx]) / denom
        if score > best:
            best = score
            best_seq = lists[lt][idx]
            best_matches = int(best_counts[idx])
            if best >= 1.0:
                break
    return best, best_seq, best_matches


def make_windows(reference: List[str], L: int) -> set[str]:
    windows = set()
    for s in reference:
        if len(s) >= L:
            windows.update(s[i:i+L] for i in range(len(s)-L+1))
    return windows


def merge_candidates(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        path = Path(p)
        d = pd.read_csv(path)
        col = "sequence" if "sequence" in d.columns else ("Feature" if "Feature" in d.columns else None)
        if col is None:
            raise ValueError(f"No sequence/Feature column in {p}")
        if col != "sequence":
            d = d.rename(columns={col: "sequence"})
        d["sequence"] = d["sequence"].map(clean_seq)
        d = d[d["sequence"].str.len() > 0].copy()
        d["source_panel"] = path.parent.name
        frames.append(d)
    all_df = pd.concat(frames, ignore_index=True, sort=False)
    src = all_df.groupby("sequence")["source_panel"].apply(lambda x: ";".join(sorted(set(map(str, x))))).rename("source_panels")
    base = all_df.drop_duplicates("sequence", keep="first").drop(columns=["source_panel"], errors="ignore")
    return base.merge(src, on="sequence", how="left").reset_index(drop=True)


def annotate_reference(df: pd.DataFrame, seqs: List[str], prefix: str, threshold: float) -> pd.DataFrame:
    groups, lists = build_groups(seqs)
    if not groups:
        raise ValueError(f"Reference set {prefix} is empty")
    # 当前应用是5-mer候选；为稳健起见按候选长度分别构建substring窗口。
    windows_by_L = {L: make_windows(seqs, L) for L in sorted(df["sequence"].str.len().unique())}
    seq_set = set(seqs)

    maxs, nears, matches, contained, exactdup = [], [], [], [], []
    for s in tqdm(df["sequence"], desc=f"Similarity to {prefix}", unit="candidate"):
        sim, near, m = max_similarity_one(s, groups, lists)
        maxs.append(sim)
        nears.append(near)
        matches.append(m)
        contained.append(s in windows_by_L[len(s)])
        exactdup.append(s in seq_set)

    df[f"MaxSim_{prefix}"] = maxs
    df[f"nearest_{prefix}_sequence"] = nears
    df[f"best_matches_{prefix}"] = matches
    df[f"contained_exactly_in_{prefix}"] = contained
    df[f"exact_duplicate_in_{prefix}"] = exactdup
    df[f"novel_to_{prefix}"] = (
        (df[f"MaxSim_{prefix}"] < threshold)
        & (~df[f"contained_exactly_in_{prefix}"])
    )
    return df


def sim_bin(x: float) -> str:
    if pd.isna(x):
        return "NA"
    if x < 0.30:
        return "<0.30"
    if x < 0.50:
        return "0.30-0.50"
    if x < 0.65:
        return "0.50-0.65"
    return ">=0.65"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate_csvs", nargs="+", required=True)
    p.add_argument("--train_csv", nargs="+", required=True)
    p.add_argument("--full_reference_csv", nargs="+", required=True)
    p.add_argument("--experimental_positive_csv", nargs="+", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--novelty_threshold", type=float, default=0.65)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = merge_candidates(args.candidate_csvs)
    print(f"Unique candidate sequences: {len(df)}")

    train = load_sequences(args.train_csv)
    full = load_sequences(args.full_reference_csv)
    print(f"Training reference sequences: {len(train)}")
    print(f"Full reference sequences: {len(full)}")

    # 先删除旧列，确保全部按同一实现重新计算。
    for prefix in ["train", "full_reference", "experimental_positive"]:
        cols = [c for c in df.columns if prefix in c]
        df = df.drop(columns=cols, errors="ignore")

    df = annotate_reference(df, train, "train", args.novelty_threshold)
    df = annotate_reference(df, full, "full_reference", args.novelty_threshold)

    if args.experimental_positive_csv:
        exp = load_sequences(args.experimental_positive_csv)
        print(f"Experimental-positive reference sequences: {len(exp)}")
        df = annotate_reference(df, exp, "experimental_positive", args.novelty_threshold)
        df["experimental_positive_similarity_bin"] = df["MaxSim_experimental_positive"].map(sim_bin)

    df["novel_train_and_full"] = df["novel_to_train"] & df["novel_to_full_reference"]
    df["full_reference_similarity_bin"] = df["MaxSim_full_reference"].map(sim_bin)

    all_path = out / "candidates_with_expanded_novelty.csv"
    df.to_csv(all_path, index=False)

    strict = df[df["novel_train_and_full"]].copy()
    if "AP_ens_mean" in strict.columns:
        sort_cols = ["AP_ens_mean", "P_SA_ens_mean", "MaxSim_full_reference"]
        asc = [False, False, True]
    else:
        sort_cols = [c for c in ["AP_mean", "P_SA_mean", "MaxSim_full_reference"] if c in strict.columns]
        asc = [False, False, True][:len(sort_cols)]
    if sort_cols:
        strict = strict.sort_values(sort_cols, ascending=asc)
    strict.to_csv(out / "strict_train_and_full_novel_candidates.csv", index=False)

    summary = {
        "n_candidates": int(len(df)),
        "novelty_threshold": float(args.novelty_threshold),
        "n_novel_to_train": int(df["novel_to_train"].sum()),
        "n_novel_to_full_reference": int(df["novel_to_full_reference"].sum()),
        "n_novel_train_and_full": int(df["novel_train_and_full"].sum()),
        "n_exact_duplicate_full_reference": int(df["exact_duplicate_in_full_reference"].sum()),
        "n_exact_substring_full_reference": int(df["contained_exactly_in_full_reference"].sum()),
    }
    if args.experimental_positive_csv:
        summary.update({
            "n_novel_to_experimental_positive": int(df["novel_to_experimental_positive"].sum()),
            "n_exact_duplicate_experimental_positive": int(df["exact_duplicate_in_experimental_positive"].sum()),
        })
    with open(out / "expanded_novelty_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== EXPANDED NOVELTY SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved to:", out)


if __name__ == "__main__":
    main()
