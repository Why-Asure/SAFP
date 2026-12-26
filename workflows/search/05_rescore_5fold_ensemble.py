#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_rescore_5fold_ensemble.py

对一个或多个候选CSV做逐fold重新预测，保留每个fold的 AP / P(SA)，
并计算 ensemble mean/std、all-fold consensus 等指标。

重要：
- 每个 run_dir 必须是一个独立fold训练得到的目录；
- 每个 run_dir 必须有自己的 scaler_info.json；
- SingleRunPredictor 会用该fold自己的 reg scaler 做 inverse transform，
  所以不同fold的 AP 可以安全地在原始AP尺度上求均值。
- 模型按fold顺序逐个加载，避免一次把5个模型同时放进GPU导致显存不足。
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from model_adapter import SingleRunPredictor

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_seq(s: str) -> str:
    s = str(s).upper().strip()
    return "".join(a for a in s if a in VALID_AA)


def load_and_merge_candidate_csvs(paths: List[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        path = Path(p)
        df = pd.read_csv(path)
        seq_col = "sequence" if "sequence" in df.columns else ("Feature" if "Feature" in df.columns else None)
        if seq_col is None:
            raise ValueError(f"No sequence/Feature column in {p}")
        if seq_col != "sequence":
            df = df.rename(columns={seq_col: "sequence"})
        df["sequence"] = df["sequence"].map(clean_seq)
        df = df[df["sequence"].str.len() > 0].copy()
        df["source_panel"] = path.parent.name
        df["source_file"] = path.name
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True, sort=False)

    # 合并重复序列，同时保留其来自哪些panel的信息。
    src = (
        all_df.groupby("sequence")["source_panel"]
        .apply(lambda x: ";".join(sorted(set(map(str, x)))))
        .rename("source_panels")
    )
    base = all_df.sort_values(
        [c for c in ["AP_mean", "P_SA_mean"] if c in all_df.columns],
        ascending=False,
    ).drop_duplicates("sequence", keep="first")
    base = base.drop(columns=["source_panel"], errors="ignore").merge(src, on="sequence", how="left")
    return base.reset_index(drop=True)


def validate_run_dir(run_dir: str) -> None:
    r = Path(run_dir)
    missing = []
    if not (r / "scaler_info.json").exists():
        missing.append("scaler_info.json")
    if not (r / "best_model").exists():
        missing.append("best_model/")
    else:
        if not any((r / "best_model" / x).exists() for x in ["model.safetensors", "pytorch_model.bin"]):
            # 允许best_model目录里有其他safetensors/bin，由model_adapter自己找
            has_any = list((r / "best_model").glob("*.safetensors")) or list((r / "best_model").glob("*.bin"))
            if not has_any:
                missing.append("best_model/model.safetensors or pytorch_model.bin")
    if missing:
        raise FileNotFoundError(f"Run dir {run_dir} missing: {missing}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate_csvs", nargs="+", required=True,
                    help="One or more candidate CSVs; duplicates are merged by sequence")
    ap.add_argument("--training_script", required=True)
    ap.add_argument("--run_dirs", nargs="+", required=True,
                    help="Independent fold run directories")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ap_threshold", type=float, default=1.5)
    ap.add_argument("--p_threshold", type=float, default=0.90)
    ap.add_argument("--expected_models", type=int, default=5,
                    help="Safety check. Set 0 to disable.")
    args = ap.parse_args()

    if args.expected_models > 0 and len(args.run_dirs) != args.expected_models:
        raise ValueError(
            f"Expected {args.expected_models} model run dirs, but got {len(args.run_dirs)}. "
            "Do not call this a 5-fold ensemble unless you truly provide 5 independent fold checkpoints."
        )

    for r in args.run_dirs:
        validate_run_dir(r)

    df = load_and_merge_candidate_csvs(args.candidate_csvs)
    seqs = df["sequence"].tolist()
    print(f"Candidates after deduplication: {len(seqs)}")

    ap_folds = []
    p_folds = []

    for i, run_dir in enumerate(args.run_dirs, start=1):
        print("=" * 90)
        print(f"Fold/model {i}/{len(args.run_dirs)}")
        print(run_dir)
        predictor = SingleRunPredictor(
            training_script=args.training_script,
            run_dir=run_dir,
            device=args.device,
            batch_size=args.batch_size,
        )
        pred = predictor.predict(seqs)
        ap_arr = np.asarray(pred["AP"], dtype=float)
        p_arr = np.asarray(pred["P_SA"], dtype=float)
        ap_folds.append(ap_arr)
        p_folds.append(p_arr)
        df[f"AP_fold{i}"] = ap_arr
        df[f"P_SA_fold{i}"] = p_arr

        # 顺序释放GPU模型，避免5个模型同时占显存。
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ap_mat = np.vstack(ap_folds)
    p_mat = np.vstack(p_folds)
    n_models = ap_mat.shape[0]

    df["AP_ens_mean"] = ap_mat.mean(axis=0)
    df["AP_ens_std"] = ap_mat.std(axis=0, ddof=1) if n_models > 1 else 0.0
    df["AP_ens_min"] = ap_mat.min(axis=0)
    df["AP_ens_max"] = ap_mat.max(axis=0)
    df["P_SA_ens_mean"] = p_mat.mean(axis=0)
    df["P_SA_ens_std"] = p_mat.std(axis=0, ddof=1) if n_models > 1 else 0.0
    df["P_SA_ens_min"] = p_mat.min(axis=0)
    df["P_SA_ens_max"] = p_mat.max(axis=0)

    joint = (ap_mat >= args.ap_threshold) & (p_mat >= args.p_threshold)
    df["n_folds_joint_positive"] = joint.sum(axis=0)
    df["frac_folds_joint_positive"] = joint.mean(axis=0)
    df["all_folds_joint_positive"] = joint.all(axis=0)
    df["ensemble_mean_joint_positive"] = (
        (df["AP_ens_mean"] >= args.ap_threshold)
        & (df["P_SA_ens_mean"] >= args.p_threshold)
    )

    # 一个保守排序：先全fold一致，再均值高，再模型间分歧小。
    df = df.sort_values(
        ["all_folds_joint_positive", "AP_ens_mean", "P_SA_ens_mean", "AP_ens_std", "P_SA_ens_std"],
        ascending=[False, False, False, True, True],
    ).reset_index(drop=True)
    df["ensemble_rank"] = np.arange(1, len(df) + 1)

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary = {
        "n_input_unique_candidates": int(len(df)),
        "n_models": int(n_models),
        "ap_threshold": float(args.ap_threshold),
        "p_threshold": float(args.p_threshold),
        "n_all_folds_joint_positive": int(df["all_folds_joint_positive"].sum()),
        "n_ensemble_mean_joint_positive": int(df["ensemble_mean_joint_positive"].sum()),
        "median_AP_ens_std": float(df["AP_ens_std"].median()),
        "median_P_SA_ens_std": float(df["P_SA_ens_std"].median()),
        "run_dirs": list(map(str, args.run_dirs)),
    }
    summary_path = out.with_name(out.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== 5-FOLD ENSEMBLE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved:", out)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
