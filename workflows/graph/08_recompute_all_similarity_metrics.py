#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute all classification/regression metrics for Graph-LCO similarity groups.

Creates metrics CSVs, sample-count CSVs, subset CSVs, and PNG/PDF plots for:
1) mutually exclusive MaxSim groups: Low / Medium / High
2) cumulative MaxSim thresholds: <=0.5000, <=0.5556, <=0.5714, <=0.6000, <=0.6250

Expected input columns (aliases are supported):
  class_label, pred_class, pred_class_prob, reg_label_raw, pred_reg_label,
  max_similarity_to_train; sequence is optional.
"""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
    average_precision_score, mean_absolute_error, mean_squared_error,
    r2_score, log_loss,
)

EPS = 1e-8
ALIASES = {
    "sequence": ["sequence", "Sequence", "Feature", "peptide", "seq"],
    "class_label": ["class_label", "true_class", "y_true_cls", "label_class"],
    "pred_class": ["pred_class", "predicted_class", "y_pred_cls", "class_pred"],
    "pred_class_prob": ["pred_class_prob", "prob_positive", "pred_prob", "y_prob", "class_probability"],
    "reg_label_raw": ["reg_label_raw", "raw_label", "reg_label", "y_true_reg", "true_regression"],
    "pred_reg_label": ["pred_reg_label", "pred_reg", "reg_pred", "y_pred_reg", "predicted_regression"],
    "max_similarity_to_train": ["max_similarity_to_train", "maxsim_to_train", "max_sim_to_train", "MaxSim", "maxsim"],
}


def configure_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "Times New Roman" if "Times New Roman" in names else "DejaVu Serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.linewidth"] = 1.1
    print(f"[FONT] {plt.rcParams['font.family']}")


def normalize_columns(df):
    rename = {}
    for target, candidates in ALIASES.items():
        if target in df.columns:
            continue
        for candidate in candidates:
            if candidate in df.columns:
                rename[candidate] = target
                break
    df = df.rename(columns=rename)
    required = ["class_label", "pred_class", "pred_class_prob", "reg_label_raw", "pred_reg_label", "max_similarity_to_train"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"输入 CSV 缺少必要列 {missing}。实际列为：{df.columns.tolist()}\n"
            "请检查 test_predictions.csv 是否包含分类预测概率、回归真实/预测值和 max_similarity_to_train。"
        )
    return df


def safe_auc(y, p):
    try:
        return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    except Exception:
        return np.nan


def safe_auprc(y, p):
    try:
        return float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    except Exception:
        return np.nan


def safe_corr(fn, y, p):
    try:
        if len(y) < 2 or np.std(y) == 0 or np.std(p) == 0:
            return np.nan
        result = fn(y, p)
        value = getattr(result, "statistic", result[0])
        return float(value) if np.isfinite(value) else np.nan
    except Exception:
        return np.nan


def evaluate(sub, group_type, group_name, range_text):
    n = len(sub)
    base = {"group_type": group_type, "group": group_name, "range": range_text, "n": int(n)}
    if n == 0:
        return {**base, "SAFP_n": 0, "Non_SAFP_n": 0}

    y = pd.to_numeric(sub["class_label"], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(sub["pred_class"], errors="coerce").to_numpy(dtype=float)
    prob = pd.to_numeric(sub["pred_class_prob"], errors="coerce").to_numpy(dtype=float)
    yreg = pd.to_numeric(sub["reg_label_raw"], errors="coerce").to_numpy(dtype=float)
    preg = pd.to_numeric(sub["pred_reg_label"], errors="coerce").to_numpy(dtype=float)
    valid_cls = np.isfinite(y) & np.isfinite(pred) & np.isfinite(prob)
    valid_reg = np.isfinite(yreg) & np.isfinite(preg)
    y, pred, prob = y[valid_cls].astype(int), pred[valid_cls].astype(int), prob[valid_cls]
    yreg, preg = yreg[valid_reg], preg[valid_reg]

    if len(y):
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        clipped_prob = np.clip(prob, 1e-7, 1 - 1e-7)
        try:
            cls_logloss = float(log_loss(y, np.column_stack([1 - clipped_prob, clipped_prob]), labels=[0, 1]))
        except Exception:
            cls_logloss = np.nan
        cls = {
            "n_classification": int(len(y)),
            "SAFP_n": int(np.sum(y == 1)),
            "Non_SAFP_n": int(np.sum(y == 0)),
            "positive_fraction": float(np.mean(y == 1)),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
            "ACC": float(accuracy_score(y, pred)),
            "Precision": float(precision_score(y, pred, zero_division=0)),
            "Recall": float(recall_score(y, pred, zero_division=0)),
            "Sensitivity": float(recall_score(y, pred, zero_division=0)),
            "Specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
            "F1": float(f1_score(y, pred, zero_division=0)),
            "MCC": float(matthews_corrcoef(y, pred)) if len(np.unique(y)) > 1 else np.nan,
            "AUC": safe_auc(y, prob),
            "AUPRC": safe_auprc(y, prob),
            "Classification_LogLoss": cls_logloss,
        }
    else:
        cls = {"n_classification": 0, "SAFP_n": 0, "Non_SAFP_n": 0}

    if len(yreg):
        mse = float(mean_squared_error(yreg, preg))
        reg = {
            "n_regression": int(len(yreg)),
            "MAE": float(mean_absolute_error(yreg, preg)),
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(yreg, preg)) if len(yreg) >= 2 else np.nan,
            "Pearson": safe_corr(pearsonr, yreg, preg),
            "Spearman": safe_corr(spearmanr, yreg, preg),
        }
    else:
        reg = {"n_regression": 0}

    sim = pd.to_numeric(sub["max_similarity_to_train"], errors="coerce")
    comp = {
        "positive_fraction": cls.get("positive_fraction", np.nan),
        "raw_label_mean": float(np.mean(yreg)) if len(yreg) else np.nan,
        "raw_label_std": float(np.std(yreg, ddof=1)) if len(yreg) > 1 else np.nan,
        "raw_label_min": float(np.min(yreg)) if len(yreg) else np.nan,
        "raw_label_max": float(np.max(yreg)) if len(yreg) else np.nan,
        "MaxSim_mean": float(sim.mean()) if sim.notna().any() else np.nan,
        "MaxSim_min": float(sim.min()) if sim.notna().any() else np.nan,
        "MaxSim_max": float(sim.max()) if sim.notna().any() else np.nan,
    }
    return {**base, **cls, **reg, **comp}


METRICS = {
    "ACC": ("↑", "classification"),
    "Precision": ("↑", "classification"),
    "Recall": ("↑", "classification"),
    "Specificity": ("↑", "classification"),
    "F1": ("↑", "classification"),
    "MCC": ("↑", "classification"),
    "AUC": ("↑", "classification"),
    "AUPRC": ("↑", "classification"),
    "Classification_LogLoss": ("↓", "classification"),
    "R2": ("↑", "regression"),
    "RMSE": ("↓", "regression"),
    "MAE": ("↓", "regression"),
    "MSE": ("↓", "regression"),
    "Pearson": ("↑", "regression"),
    "Spearman": ("↑", "regression"),
}


def save_metric_plot(metrics, mode, metric, arrow, outdir):
    part = metrics.loc[metrics["group_type"] == mode].copy()
    if metric not in part or not np.isfinite(pd.to_numeric(part[metric], errors="coerce")).any():
        return
    values = pd.to_numeric(part[metric], errors="coerce").to_numpy(dtype=float)
    x = np.arange(len(part))
    labels = [f"{r.group}\n(n={int(r.n):,})" for r in part.itertuples()]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    if mode == "exclusive":
        bars = ax.bar(x, values, width=0.62)
        # 柱图包含零基线，负相关与负 R² 也要显示。
        lo,hi=min(0.,float(np.nanmin(values))),max(0.,float(np.nanmax(values)))
        pad=.13*(hi-lo) if hi>lo else .1
        ax.set_ylim(lo-pad if lo<0 else 0,hi+pad)
        for bar, val in zip(bars, values):
            if np.isfinite(val):
                ax.annotate(f"{val:.4f}", (bar.get_x() + bar.get_width()/2, val),
                            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9)
        xlabel = "Mutually exclusive MaxSim groups"
    else:
        ax.plot(x, values, marker="o", linewidth=2.0, markersize=6)
        for xi, val in zip(x, values):
            if np.isfinite(val):
                ax.annotate(f"{val:.4f}", (xi, val), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        xlabel = "Cumulative MaxSim threshold"
        # 根据本次的实际范围留白，防止沿用历史数值后裁掉整条曲线。
        lo,hi=float(np.nanmin(values)),float(np.nanmax(values))
        pad=max((hi-lo)*.18,abs(hi)*.015,1e-4)
        ax.set_ylim(lo-pad,hi+pad)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{metric} {arrow}")
    ax.set_title(f"{metric} by {('mutually exclusive groups' if mode == 'exclusive' else 'cumulative MaxSim threshold')}")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    prefix = "exclusive" if mode == "exclusive" else "cumulative"
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{prefix}_{metric}.{ext}", dpi=400 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def save_sample_count_plot(metrics, mode, outdir):
    part = metrics.loc[metrics.group_type == mode].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    x = np.arange(len(part))
    bars = ax.bar(x, part["n"].astype(int))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.group}\n{r.range}\n(n={int(r.n):,})" for r in part.itertuples()])
    ax.set_ylabel("Number of test peptides")
    ax.set_title("Sample counts by MaxSim group" if mode == "exclusive" else "Sample counts by cumulative MaxSim threshold")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for b, v in zip(bars, part["n"]):
        ax.annotate(f"{int(v):,}", (b.get_x()+b.get_width()/2, b.get_height()), xytext=(0, 4), textcoords="offset points", ha="center")
    fig.tight_layout()
    prefix = "exclusive" if mode == "exclusive" else "cumulative"
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{prefix}_sample_counts.{ext}", dpi=400 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prediction_csv", required=True, help="Graph-LCO test_predictions.csv with max_similarity_to_train")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    configure_font()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = normalize_columns(pd.read_csv(args.prediction_csv))
    for c in ["class_label", "pred_class", "pred_class_prob", "reg_label_raw", "pred_reg_label", "max_similarity_to_train"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        if len(df)==0 or not np.isfinite(df[c]).all():
            raise ValueError(f"缺失或非有限数值，停止统计 {c}")
    if not df.class_label.isin([0,1]).all() or not df.pred_class.isin([0,1]).all():
        raise ValueError("分类标签必须为 0/1")
    if not df.pred_class_prob.between(0,1).all() or not df.max_similarity_to_train.between(0,.65,inclusive='left').all():
        raise ValueError("请检查分类概率或 MaxSim 区间")
    if not (df.class_label == (df.reg_label_raw > 1.5)).all():
        raise ValueError("真实标签与 AP > 1.5 不一致")
    df["class_label"] = df["class_label"].astype(int)
    df["pred_class"] = df["pred_class"].astype(int)
    df["max_similarity_to_train"] = df["max_similarity_to_train"].astype(float)
    sim = df["max_similarity_to_train"]
    print(f"[DATA] valid rows={len(df)}; MaxSim min={sim.min():.6f}, max={sim.max():.6f}")

    group_defs = [
        ("exclusive", "Low", "MaxSim ≤ 0.50", sim <= 0.50 + EPS),
        ("exclusive", "Medium", "0.50 < MaxSim < 0.60", (sim > 0.50 + EPS) & (sim < 0.60 - EPS)),
        ("exclusive", "High", "0.60 ≤ MaxSim < 0.65", (sim >= 0.60 - EPS) & (sim < 0.65 - EPS)),
    ]
    exclusive_masks = [g[3] for g in group_defs]
    coverage = np.sum([m.to_numpy(dtype=int) for m in exclusive_masks], axis=0)
    if not np.all(coverage == 1):
        raise RuntimeError(f"Exclusive groups overlap or fail to cover {int(np.sum(coverage != 1))} rows. MaxSim range may extend beyond the predefined groups.")

    rows = []
    count_rows = []
    for mode, name, rng, mask in group_defs:
        sub = df.loc[mask].copy()
        rows.append(evaluate(sub, mode, name, rng))
        count_rows.append({"group_type": mode, "group": name, "range": rng, "n": len(sub),
                           "SAFP_n": int((sub.class_label == 1).sum()), "Non_SAFP_n": int((sub.class_label == 0).sum()),
                           "positive_fraction": float((sub.class_label == 1).mean()) if len(sub) else np.nan})
        sub.to_csv(outdir / f"{name.lower()}_similarity_samples.csv", index=False)

    thresholds = [
        ("≤0.5000", 0.5000000),
        ("≤0.5556", 0.5555556),
        ("≤0.5714", 0.5714286),
        ("≤0.6000", 0.6000000),
        ("≤0.6250", 0.6250000),
    ]
    for name, cutoff in thresholds:
        mask = sim <= cutoff + EPS
        sub = df.loc[mask].copy()
        rows.append(evaluate(sub, "cumulative", name, f"MaxSim ≤ {cutoff:.4f}"))
        count_rows.append({"group_type": "cumulative", "group": name, "range": f"MaxSim ≤ {cutoff:.4f}", "n": len(sub),
                           "SAFP_n": int((sub.class_label == 1).sum()), "Non_SAFP_n": int((sub.class_label == 0).sum()),
                           "positive_fraction": float((sub.class_label == 1).mean()) if len(sub) else np.nan})
        # Per-threshold prediction subsets are useful for audits; include only if user needs them.
        sub.to_csv(outdir / f"cumulative_{name.replace('≤','le').replace('.','p')}_samples.csv", index=False)

    metrics = pd.DataFrame(rows)
    counts = pd.DataFrame(count_rows)
    metrics.to_csv(outdir / "all_similarity_metrics.csv", index=False, float_format="%.8f")
    metrics.loc[metrics.group_type == "exclusive"].to_csv(outdir / "exclusive_similarity_group_metrics.csv", index=False, float_format="%.8f")
    metrics.loc[metrics.group_type == "cumulative"].to_csv(outdir / "cumulative_similarity_metrics.csv", index=False, float_format="%.8f")
    counts.to_csv(outdir / "similarity_group_sample_counts.csv", index=False)
    composition_cols = ["group_type", "group", "range", "n", "SAFP_n", "Non_SAFP_n", "positive_fraction", "raw_label_mean", "raw_label_std", "raw_label_min", "raw_label_max", "MaxSim_mean", "MaxSim_min", "MaxSim_max"]
    metrics[[c for c in composition_cols if c in metrics.columns]].to_csv(outdir / "similarity_group_composition.csv", index=False, float_format="%.8f")

    for mode in ["exclusive", "cumulative"]:
        save_sample_count_plot(metrics, mode, outdir)
        for metric, (arrow, _) in METRICS.items():
            save_metric_plot(metrics, mode, metric, arrow, outdir)

    print("\n[EXCLUSIVE GROUPS]")
    cols = ["group", "range", "n", "SAFP_n", "Non_SAFP_n", "ACC", "Precision", "Recall", "Specificity", "F1", "MCC", "AUC", "AUPRC", "R2", "RMSE", "MAE", "MSE", "Pearson", "Spearman"]
    print(metrics.loc[metrics.group_type == "exclusive", [c for c in cols if c in metrics.columns]].to_string(index=False))
    print("\n[CUMULATIVE GROUPS]")
    print(metrics.loc[metrics.group_type == "cumulative", [c for c in cols if c in metrics.columns]].to_string(index=False))
    print(f"\n[DONE] Outputs saved to: {outdir}")
    print("[NOTE] Classification_LogLoss is recomputed from the positive-class probabilities in the prediction CSV.")

if __name__ == "__main__":
    main()
