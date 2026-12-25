#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_seq(s: str) -> str:
    s = str(s).upper().strip()
    return "".join(a for a in s if a in AA)


def composition_features(seq: str):
    from collections import Counter
    s = clean_seq(seq); L = len(s); c = Counter(s)
    arom = set("FWY"); hyd = set("AVILMFWY"); charged = set("DEKR")
    probs = np.asarray(list(c.values()), dtype=float) / L
    entropy = float(-(probs * np.log2(probs)).sum())
    return {
        "unique_aa": len(c),
        "max_residue_count": max(c.values()),
        "max_residue_fraction": max(c.values()) / L,
        "aromatic_count": sum(a in arom for a in s),
        "aromatic_fraction": sum(a in arom for a in s) / L,
        "hydrophobic_fraction": sum(a in hyd for a in s) / L,
        "charged_fraction": sum(a in charged for a in s) / L,
        "entropy": entropy,
    }


def detect_col(df, candidates):
    for c in candidates:
        if c in df.columns: return c
    return None


def select_precision_threshold(val, target_precision, ap_threshold, prob_col=None, label_col=None):
    if prob_col is None:
        prob_col = detect_col(val, ["P_SA_mean", "pred_P_SA", "P_SA", "prob_sa", "prob_positive", "positive_probability"])
    if prob_col is None:
        raise ValueError(f"Cannot detect probability column. Columns={list(val.columns)}")

    if label_col is None:
        label_col = detect_col(val, ["class_label", "class_labels", "true_class", "label", "labels", "class_true"])
    if label_col is not None:
        y = pd.to_numeric(val[label_col], errors="coerce").to_numpy()
        if np.nanmax(y) > 1:
            y = (y > ap_threshold).astype(int)
        else:
            y = y.astype(int)
    else:
        raw = detect_col(val, ["raw_label", "Label", "true_AP", "dataset_true_ap", "reg_label_raw"])
        if raw is None:
            raise ValueError("Cannot detect class label or continuous AP label in validation CSV.")
        y = (pd.to_numeric(val[raw], errors="coerce").to_numpy() > ap_threshold).astype(int)

    p = pd.to_numeric(val[prob_col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    rows = []
    for t in np.linspace(0, 1, 1001):
        pred = p >= t
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else np.nan
        recall = tp / (tp + fn) if tp + fn else np.nan
        rows.append((t, tp, fp, fn, precision, recall, int(pred.sum())))
    tab = pd.DataFrame(rows, columns=["threshold","tp","fp","fn","precision","recall","predicted_positive"])
    valid = tab[(tab["precision"] >= target_precision) & (tab["predicted_positive"] > 0)]
    if len(valid):
        # lowest threshold reaching desired precision; tie -> highest recall
        chosen = valid.sort_values(["threshold","recall"], ascending=[True,False]).iloc[0]
    else:
        chosen = tab.dropna().sort_values(["precision","recall"], ascending=[False,False]).iloc[0]
    return tab, chosen.to_dict(), prob_col, label_col


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--train_csv", default=None)
    p.add_argument("--val_predictions", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--target_precision", type=float, default=0.95)
    p.add_argument("--ap_threshold", type=float, default=1.5)
    p.add_argument("--prob_col", default=None)
    p.add_argument("--label_col", default=None)
    args = p.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, path in [("full_dataset", args.dataset), ("train", args.train_csv)]:
        if not path: continue
        df = pd.read_csv(path)
        seq_col = "sequence" if "sequence" in df.columns else "Feature"
        seqs = df[seq_col].dropna().map(clean_seq)
        seqs = seqs[seqs.str.len() > 0]
        dist = seqs.str.len().value_counts().sort_index().rename_axis("length").reset_index(name="count")
        dist["fraction"] = dist["count"] / dist["count"].sum()
        dist.to_csv(out / f"{name}_length_distribution.csv", index=False)
        results[f"{name}_n"] = int(len(seqs))

        for L in sorted(dist["length"].unique()):
            g = seqs[seqs.str.len() == L]
            feats = pd.DataFrame([composition_features(s) for s in g])
            q = feats.quantile([0.01,0.05,0.50,0.95,0.99]).T
            q.columns = ["q01","q05","q50","q95","q99"]
            q.to_csv(out / f"{name}_composition_quantiles_L{L}.csv")

    if args.val_predictions:
        val = pd.read_csv(args.val_predictions)
        tab, chosen, prob_col, label_col = select_precision_threshold(
            val, args.target_precision, args.ap_threshold, args.prob_col, args.label_col
        )
        tab.to_csv(out / "classification_threshold_scan.csv", index=False)
        with open(out / "classification_threshold_choice.json", "w", encoding="utf-8") as f:
            json.dump({"chosen": chosen, "prob_col": prob_col, "label_col": label_col,
                       "target_precision": args.target_precision}, f, indent=2, ensure_ascii=False)
        print("Chosen classification cutoff:", chosen)

    with open(out / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved to", out)

if __name__ == "__main__":
    main()
