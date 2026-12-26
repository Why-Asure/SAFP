# -*- coding: utf-8 -*-
"""
04_augment_random_split_maxsim_FINAL.py

直接读取原 Random-split 实验实际保存的 train/test/prediction 文件，
不重新采样、不重新 train_test_split。

Similarity 与最终 Graph-LCO FIXED 版本保持一致：
- no gap
- shorter peptide must be fully contained in longer peptide
- no terminal overhang
- max exact positional matches / longer peptide length
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads, get_num_threads
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, matthews_corrcoef, mean_absolute_error,
    mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score
)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: i + 1 for i, aa in enumerate(AA)}


def clean_sequence(seq):
    seq = str(seq).upper().strip()
    return "".join(ch for ch in seq if ch in AA_TO_INT)


def load_and_clean(path):
    df = pd.read_csv(path)
    if "Feature" in df.columns and "sequence" not in df.columns:
        df = df.rename(columns={"Feature": "sequence"})
    if "sequence" not in df.columns:
        raise ValueError(f"{path} 缺少 sequence 列。columns={df.columns.tolist()}")
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).map(clean_sequence)
    return df


def encode_query_reference(query_sequences, reference_sequences):
    seqs = list(query_sequences) + list(reference_sequences)
    lens = np.asarray([len(s) for s in seqs], dtype=np.int16)
    max_len = int(lens.max())
    encoded = np.zeros((len(seqs), max_len), dtype=np.uint8)

    for i, seq in enumerate(seqs):
        for j, aa in enumerate(seq):
            encoded[i, j] = AA_TO_INT[aa]

    query_idx = np.arange(len(query_sequences), dtype=np.int64)
    train_idx = np.arange(
        len(query_sequences), len(seqs), dtype=np.int64
    )
    return encoded, lens, query_idx, train_idx


@njit(cache=True, inline="always")
def pair_similarity(encoded, lens, i, j):
    la = int(lens[i])
    lb = int(lens[j])
    longer = la if la >= lb else lb
    best = 0

    if la >= lb:
        # j 完整滑动于 i 内部
        for start in range(la - lb + 1):
            matches = 0
            for k in range(lb):
                if encoded[i, start + k] == encoded[j, k]:
                    matches += 1
            if matches > best:
                best = matches
    else:
        # i 完整滑动于 j 内部
        for start in range(lb - la + 1):
            matches = 0
            for k in range(la):
                if encoded[j, start + k] == encoded[i, k]:
                    matches += 1
            if matches > best:
                best = matches

    return best / longer


@njit(parallel=True, cache=True)
def compute_maxsim(encoded, lens, query_idx, train_idx):
    out = np.zeros(len(query_idx), dtype=np.float32)

    for q in prange(len(query_idx)):
        i = int(query_idx[q])
        best = 0.0
        for r in range(len(train_idx)):
            j = int(train_idx[r])
            sim = pair_similarity(encoded, lens, i, j)
            if sim > best:
                best = sim
                if best >= 1.0:
                    break
        out[q] = best
    return out


def safe_auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return np.nan


def safe_auprc(y, p):
    try:
        return float(average_precision_score(y, p))
    except Exception:
        return np.nan


def safe_corr(func, y, p):
    try:
        v = float(func(y, p)[0])
        return np.nan if np.isnan(v) else v
    except Exception:
        return np.nan


def evaluate(df, subset):
    needed = {"class_label", "reg_label_raw", "pred_reg_label"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"预测数据缺少列: {sorted(missing)}")
    if len(df) == 0:
        return {"subset": subset, "n": 0}

    y = df["class_label"].astype(int).to_numpy()

    if "pred_class" in df.columns:
        pred = df["pred_class"].astype(int).to_numpy()
    elif "pred_class_prob" in df.columns:
        pred = (df["pred_class_prob"].astype(float).to_numpy() >= 0.5).astype(int)
    else:
        raise ValueError("缺少 pred_class / pred_class_prob。")

    if "pred_class_prob" in df.columns:
        prob = df["pred_class_prob"].astype(float).to_numpy()
    else:
        prob = pred.astype(float)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    yreg = df["reg_label_raw"].astype(float).to_numpy()
    preg = df["pred_reg_label"].astype(float).to_numpy()
    mse = float(mean_squared_error(yreg, preg))

    return {
        "subset": subset,
        "n": int(len(df)),
        "positive_n": int((y == 1).sum()),
        "negative_n": int((y == 0).sum()),
        "ACC": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, zero_division=0)),
        "Recall": float(recall_score(y, pred, zero_division=0)),
        "Sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
        "Specificity": float(tn / (tn + fp)) if tn + fp else np.nan,
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "AUC": safe_auc(y, prob),
        "AUPRC": safe_auprc(y, prob),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "MAE": float(mean_absolute_error(yreg, preg)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(yreg, preg)) if len(df) >= 2 else np.nan,
        "Pearson": safe_corr(pearsonr, yreg, preg),
        "Spearman": safe_corr(spearmanr, yreg, preg),
        "MaxSim_min": float(df["max_similarity_to_train"].min()),
        "MaxSim_mean": float(df["max_similarity_to_train"].mean()),
        "MaxSim_max": float(df["max_similarity_to_train"].max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--prediction_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--threshold", type=float, default=0.65)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    set_num_threads(args.threads)
    print(f"[NUMBA] threads={get_num_threads()}")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    train = load_and_clean(args.train_csv)
    test = load_and_clean(args.test_csv)
    pred = load_and_clean(args.prediction_csv)

    print(f"[DATA] train={len(train):,}, test={len(test):,}, pred={len(pred):,}")

    if len(test) != len(pred):
        raise RuntimeError(
            f"test/pred 行数不同: test={len(test)}, pred={len(pred)}"
        )

    test_seq = test["sequence"].tolist()
    pred_seq = pred["sequence"].tolist()
    same_order = test_seq == pred_seq
    same_multiset = sorted(test_seq) == sorted(pred_seq)

    print(f"[CHECK] test/pred same sequence order={same_order}")
    print(f"[CHECK] test/pred same sequence multiset={same_multiset}")

    if not same_multiset:
        raise RuntimeError("test_split.csv 与 test_predictions.csv 不是同一批序列。")

    # 如果只是顺序不同，按 sequence 将 test 的必要信息映射到 pred。
    # 当前用户已验证 same_order=True，所以通常不会进入此分支。
    if not same_order:
        print("[WARN] 顺序不同，但序列集合一致；MaxSim 按 prediction sequence 直接计算。")

    encoded, lens, query_idx, train_idx = encode_query_reference(
        pred["sequence"].tolist(),
        train["sequence"].tolist()
    )

    print(
        f"[MAXSIM] Random test -> Random train: "
        f"{len(query_idx):,} x {len(train_idx):,}"
    )

    maxsim = compute_maxsim(encoded, lens, query_idx, train_idx)
    pred["max_similarity_to_train"] = maxsim

    print(
        "[MAXSIM] all random test: "
        f"min={maxsim.min():.6f}, "
        f"mean={maxsim.mean():.6f}, "
        f"max={maxsim.max():.6f}"
    )

    threshold = float(args.threshold)
    high = pred[
        pred["max_similarity_to_train"] >= threshold - 1e-12
    ].copy()

    print(
        f"[HIGH-SIM] MaxSim >= {threshold:.2f}: "
        f"n={len(high):,}/{len(pred):,} "
        f"({100.0 * len(high) / len(pred):.2f}%)"
    )

    # 保存逐样本结果
    pred.to_csv(
        outdir / "random_test_predictions_with_maxsim.csv",
        index=False
    )
    high.to_csv(
        outdir / "random_test_ge065_predictions.csv",
        index=False
    )

    # 相似度分布，方便论文报告
    dist = pd.DataFrame({
        "condition": [
            "<0.50", "0.50-<0.55", "0.55-<0.60",
            "0.60-<0.65", ">=0.65"
        ],
        "n": [
            int((maxsim < 0.50).sum()),
            int(((maxsim >= 0.50) & (maxsim < 0.55)).sum()),
            int(((maxsim >= 0.55) & (maxsim < 0.60)).sum()),
            int(((maxsim >= 0.60) & (maxsim < 0.65)).sum()),
            int((maxsim >= 0.65).sum()),
        ]
    })
    dist["percentage"] = 100.0 * dist["n"] / len(pred)
    dist.to_csv(outdir / "random_test_maxsim_distribution.csv", index=False)

    rows = [evaluate(pred, "Random test - all")]
    if len(high):
        rows.append(evaluate(high, f"Random test - MaxSim >= {threshold:.2f}"))

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        outdir / "random_split_similarity_metrics.csv",
        index=False
    )

    summary = {
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "prediction_n": int(len(pred)),
        "same_sequence_order": bool(same_order),
        "threshold": threshold,
        "high_similarity_n": int(len(high)),
        "high_similarity_percentage": float(100.0 * len(high) / len(pred)),
        "maxsim_min": float(maxsim.min()),
        "maxsim_mean": float(maxsim.mean()),
        "maxsim_max": float(maxsim.max()),
        "metrics": rows,
    }

    with open(
        outdir / "random_split_similarity_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 110)
    print("Random split similarity analysis")
    print("=" * 110)

    cols = [
        "subset", "n", "positive_n", "negative_n",
        "ACC", "F1", "MCC", "AUC", "AUPRC",
        "Specificity", "RMSE", "MAE", "MSE",
        "R2", "Pearson", "Spearman",
        "MaxSim_mean", "MaxSim_max"
    ]
    print(metrics[cols].to_string(index=False))

    print("\nMaxSim distribution:")
    print(dist.to_string(index=False))

    print("=" * 110)
    print(f"[DONE] {outdir}")


if __name__ == "__main__":
    main()
