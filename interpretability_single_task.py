#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five interpretability figures from two independent single-task runs.

Regression run: SHAP, permutation importance, residue attention, UMAP.
Classification run: predicted-class physicochemical distributions.

Run this file from the SAFP project root (the directory containing safp/).
No model is retrained. A multitask run is explicitly rejected.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import shap
import umap
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy.stats import mannwhitneyu
from sklearn.metrics import mean_squared_error, silhouette_score

from safp.runner import load_run, _loader, _model_inputs, predict_dataframe
from safp.data import compute_physchem

FEATURES = ["MW", "Aromaticity", "Instability", "GRAVY", "pI"]
FEATURE_LABELS = ["MW (Da)", "Aromaticity", "Instability index", "GRAVY", "pI"]
CLASS_ORDER = ["Non-SAFP", "SAFP"]
CLASS_COLORS = {"Non-SAFP": "#6598C5", "SAFP": "#E59674"}
SEED = 42
DPI = 600


def setup_plotting():
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in available else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": family, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    sns.set_style("whitegrid", {"grid.linestyle": ":", "grid.alpha": 0.3})


def savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def require_col(df, names, purpose):
    for name in names:
        if name in df.columns:
            return name
    raise KeyError(f"Missing {purpose}; tried {names}. Found: {list(df.columns)}")


def load_test_run(run_dir: Path, task: str):
    cfg_file = run_dir / "train_config.json"
    pred_file = run_dir / "test_predictions.csv"
    if not cfg_file.is_file() or not pred_file.is_file():
        raise FileNotFoundError(
            f"{run_dir} must contain train_config.json and test_predictions.csv"
        )
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if cfg.get("task") != task:
        raise ValueError(
            f"Run {run_dir} has task={cfg.get('task')!r}; expected {task!r}. "
            "This workflow must not use a multitask run."
        )
    df = pd.read_csv(pred_file, keep_default_na=False)
    seq_col = require_col(df, ["sequence"], "sequence")
    ap_col = require_col(df, ["ap"], "reference AP")
    df = df.copy()
    df["sequence"] = df[seq_col].astype(str).str.strip().str.upper()
    df["ap"] = pd.to_numeric(df[ap_col], errors="coerce")
    if not np.isfinite(df.ap).all() or not df.sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all() or df.sequence.duplicated().any():
        raise ValueError(f"Invalid AP, sequence or duplicate in {pred_file}")
    if cfg.get("class_threshold", 1.5) != 1.5:
        raise ValueError("These plots require AP > 1.5.")
    if task == "regression" and (cfg["model"]["ablation_mode"] != "Full+Phys" or cfg.get("features",{}).get("mode","phys5")!="phys5"):
        raise ValueError("Permutation and SHAP panels require Full+Phys with phys5.")
    if df.empty:
        raise ValueError(f"No valid test rows in {pred_file}")
    return df


def check_same_split(reg, cls):
    if reg["sequence"].tolist() != cls["sequence"].tolist():
        raise ValueError(
            "The two single-task runs do not have the same ordered test sequences. "
            "Re-export both models on the same fixed test split; do not merge by row index."
        )
    if not np.allclose(reg["ap"], cls["ap"], rtol=0, atol=1e-8):
        raise ValueError("Reference AP values differ between the two test files.")


def classifier_groups(df):
    # This deliberately uses the independent classifier output, not AP thresholding.
    if "predicted_class" in df:
        vals = df["predicted_class"].astype(str).str.strip().str.lower()
        mapped = vals.map({
            "safp": "SAFP", "1": "SAFP", "true": "SAFP",
            "non-safp": "Non-SAFP", "nonsafp": "Non-SAFP",
            "0": "Non-SAFP", "false": "Non-SAFP",
        })
        if mapped.isna().any():
            raise ValueError("Unrecognized values in predicted_class.")
        return mapped.to_numpy()
    col = require_col(df, ["predicted_label", "pred_class"], "classifier predicted label")
    labels = pd.to_numeric(df[col], errors="raise").astype(int).to_numpy()
    return np.where(labels == 1, "SAFP", "Non-SAFP")


def raw_properties(sequences):
    # Unscaled physical units for plotting, not the z-scored neural-network inputs.
    values = []
    for seq in sequences:
        p = ProteinAnalysis(seq)
        values.append([
            p.molecular_weight(), p.aromaticity(), p.instability_index(),
            p.gravy(), p.isoelectric_point()
        ])
    return np.asarray(values, dtype=float)


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.clip(q, 0, 1)
    return out


def stars(q):
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "ns"


def figure2_physchem(cls, out):
    groups = classifier_groups(cls)
    raw = raw_properties(cls["sequence"].tolist())
    dat = pd.DataFrame(raw, columns=FEATURES)
    dat.insert(0, "sequence", cls["sequence"].to_numpy())
    dat.insert(1, "reference_ap", cls["ap"].to_numpy())
    dat["predicted_class"] = groups
    dat.to_csv(out / "physicochemical_values_by_sequence.csv", index=False)

    fig, axes = plt.subplots(1, 5, figsize=(12.2, 2.7))
    stats = []
    for ax, feature, label in zip(axes, FEATURES, FEATURE_LABELS):
        sns.violinplot(
            data=dat, x="predicted_class", y=feature, order=CLASS_ORDER,
            hue="predicted_class", hue_order=CLASS_ORDER, legend=False, dodge=False,
            palette=CLASS_COLORS, inner=None, cut=0, linewidth=.8, ax=ax
        )
        sns.boxplot(
            data=dat, x="predicted_class", y=feature, order=CLASS_ORDER,
            width=.15, showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#333333", "linewidth": .7},
            whiskerprops={"color": "#333333", "linewidth": .7},
            medianprops={"color": "#222222", "linewidth": 1.0}, ax=ax
        )
        ax.set_title(label)
        ax.set_xlabel("")
        ax.set_ylabel(label if feature == "MW" else "")
        ax.tick_params(axis="x", rotation=18)
        a = dat.loc[dat.predicted_class == "Non-SAFP", feature]
        b = dat.loc[dat.predicted_class == "SAFP", feature]
        p = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
        stats.append({
            "feature": feature, "n_non_safp": len(a), "n_safp": len(b),
            "median_non_safp": a.median(), "median_safp": b.median(),
            "mannwhitney_p": p
        })
    valid = [i for i, x in enumerate(stats) if np.isfinite(x["mannwhitney_p"])]
    if valid:
        qs = bh_adjust([stats[i]["mannwhitney_p"] for i in valid])
        for i, q in zip(valid, qs):
            stats[i]["fdr_q"] = float(q)
            stats[i]["significance"] = stars(q)
    pd.DataFrame(stats).to_csv(out / "physicochemical_distribution_statistics.csv", index=False)
    fig.suptitle("Physicochemical property distributions by predicted class", y=1.04)
    fig.tight_layout()
    savefig(fig, out / "fig2_physicochemical_distributions")


def extract_features(reg_run, reg_df, device, batch_size):
    model, tokenizer, phys_scaler, target_scaler, cfg = load_run(reg_run, device=device)
    if cfg.get("task") != "regression":
        raise ValueError("The feature source must be the single-task AP regression run.")
    cfg["training"]["eval_batch_size"] = batch_size
    loader = _loader(reg_df, phys_scaler, target_scaler, tokenizer, cfg, train=False)
    all_features, row_ids = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            outputs = model(**_model_inputs(batch, device))
            if outputs.get("features") is None:
                raise RuntimeError("Model did not return outputs['features'].")
            all_features.append(outputs["features"].float().cpu().numpy())
            row_ids.extend(np.asarray(batch["indices"], dtype=int).tolist())
    features = np.concatenate(all_features, axis=0)
    order = np.argsort(row_ids)
    features = features[order]
    if len(features) != len(reg_df):
        raise RuntimeError("Feature count differs from test sample count.")
    return model, tokenizer, phys_scaler, target_scaler, cfg, features


class APHead(torch.nn.Module):
    """Regression head wrapper returning AP in original units for SHAP."""
    def __init__(self, head, scaler):
        super().__init__()
        self.head = head
        mean = 0.0 if scaler is None else float(scaler.mean_[0])
        scale = 1.0 if scaler is None else float(scaler.scale_[0])
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("scale", torch.tensor(scale))

    def forward(self, x):
        z = self.head(x).reshape(-1, 1)
        return z * self.scale.to(z.device, z.dtype) + self.mean.to(z.device, z.dtype)


def figure1_shap(model, features, target_scaler, device, out,
                 background_n=80, explain_n=300, top_n=18):
    if not hasattr(model, "regression_head") or model.regression_head is None:
        raise RuntimeError("Regression head not found in the loaded model.")
    rng = np.random.default_rng(SEED)
    n = len(features)
    bg_idx = rng.choice(n, min(n, background_n), replace=False)
    ex_idx = rng.choice(n, min(n, explain_n), replace=False)
    head = APHead(model.regression_head, target_scaler).to(device).eval()
    background = torch.tensor(features[bg_idx], dtype=torch.float32, device=device)
    explain = torch.tensor(features[ex_idx], dtype=torch.float32, device=device)
    explainer = shap.GradientExplainer(head, background)
    vals = explainer.shap_values(explain)
    if isinstance(vals, list):
        vals = vals[0]
    vals = np.asarray(vals)
    if vals.ndim == 3 and vals.shape[-1] == 1:
        vals = vals[..., 0]
    if vals.ndim != 2:
        raise RuntimeError(f"Unexpected SHAP result shape: {vals.shape}")

    # Post-LayerNorm coordinates, leaving out the last five physical slots.
    seq_dim = vals.shape[1] - 5
    seq_vals = vals[:, :seq_dim]
    seq_x = features[ex_idx, :seq_dim]
    mean_abs = np.mean(np.abs(seq_vals), axis=0)
    top = np.argsort(mean_abs)[-min(top_n, seq_dim):][::-1]
    pd.DataFrame({
        "feature": [f"dim_{i}" for i in top],
        "mean_abs_shap_ap": mean_abs[top],
        "mean_shap_ap": np.mean(seq_vals[:, top], axis=0)
    }).to_csv(out / "shap_top_dimensions.csv", index=False)
    np.savez_compressed(
        out / "shap_values_and_features.npz",
        shap_values=seq_vals[:, top], feature_values=seq_x[:, top],
        feature_indices=top, explained_row_indices=ex_idx, background_test_indices=bg_idx
    )

    shap.summary_plot(
        seq_vals[:, top], seq_x[:, top],
        feature_names=[f"dim_{i}" for i in top],
        max_display=len(top), show=False, plot_size=None
    )
    fig = plt.gcf()
    fig.set_size_inches(8.0, 5.2)
    plt.title("SHAP of fused coordinates (sequence branch positions)")
    savefig(fig, out / "fig1_shap_attribution")


def ap_predictions(model, loader, target_scaler, device, phys_override=None):
    model.eval()
    pred = []
    with torch.no_grad():
        for batch in loader:
            ids = np.asarray(batch["indices"], dtype=int)
            inputs = _model_inputs(batch, device)
            if phys_override is not None:
                inputs["physchem"] = torch.as_tensor(
                    phys_override[ids], dtype=inputs["physchem"].dtype, device=device
                )
            out = model(**inputs)
            y = out["regression"].float().cpu().numpy().reshape(-1, 1)
            if target_scaler is not None:
                y = target_scaler.inverse_transform(y)
            pred.extend(y.ravel().tolist())
    return np.asarray(pred, dtype=float)


def figure3_permutation(model, tokenizer, phys_scaler, target_scaler, cfg,
                        reg_df, device, repeats, out):
    loader = _loader(reg_df, phys_scaler, target_scaler, tokenizer, cfg, train=False)
    scaled = phys_scaler.transform(compute_physchem(reg_df["sequence"])).astype(np.float32)
    y = reg_df["ap"].to_numpy(dtype=float)
    baseline_pred = ap_predictions(model, loader, target_scaler, device)
    np.testing.assert_allclose(baseline_pred, reg_df.predicted_ap.to_numpy(dtype=float), rtol=2e-5, atol=2e-6, err_msg="Reloaded AP differs from saved AP")
    baseline_rmse = float(np.sqrt(mean_squared_error(y, baseline_pred)))
    rng = np.random.default_rng(SEED)
    rows = []
    for j, name in enumerate(FEATURES):
        for r in range(repeats):
            p = rng.permutation(len(reg_df))
            altered = scaled.copy()
            altered[:, j] = scaled[p, j]
            pred = ap_predictions(model, loader, target_scaler, device, altered)
            rmse = float(np.sqrt(mean_squared_error(y, pred)))
            pct = 100 * (rmse - baseline_rmse) / baseline_rmse if baseline_rmse else np.nan
            rows.append({
                "feature": name, "repeat": r + 1,
                "baseline_rmse": baseline_rmse, "permuted_rmse": rmse,
                "rmse_increase_pct": pct
            })
    reps = pd.DataFrame(rows)
    reps.to_csv(out / "permutation_repeats.csv", index=False)
    summary = (reps.groupby("feature")["rmse_increase_pct"]
               .agg(mean="mean", sd="std", median="median")
               .reindex(FEATURES).reset_index())
    summary.to_csv(out / "permutation_importance_computed.csv", index=False)

    ordered = summary.sort_values("mean", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(ordered.feature, ordered["mean"], xerr=ordered["sd"].fillna(0),
            color="#557DB8", edgecolor="white", capsize=2)
    ax.axvline(0, color="#444444", lw=.8)
    ax.set_xlabel("RMSE increase after permutation (%)")
    ax.set_title("Permutation importance of physicochemical features")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    savefig(fig, out / "fig3_permutation_importance")


def figure4_attention(reg_run, reg_df, device, batch_size, out):
    _, records = predict_dataframe(
        reg_run, reg_df[["sequence", "ap"]].copy(),
        device=device, batch_size=batch_size, export_attention=True
    )
    if len(records) != len(reg_df):
        raise RuntimeError("Residue attention records do not match test sample count.")
    # Select the three highest-reference-AP test peptides dynamically.
    selected = np.argsort(reg_df.ap.to_numpy(dtype=float))[-min(3, len(reg_df)):][::-1]
    rows = []
    for i in selected:
        rec = records[int(i)]
        for r in rec.get("residues", []):
            rows.append({
                "test_row": int(i), "sequence": rec.get("sequence", reg_df.iloc[int(i)].sequence),
                "reference_ap": float(reg_df.iloc[int(i)].ap),
                "position": int(r["position"]), "amino_acid": r["amino_acid"],
                "attention_weight": float(r["weight"])
            })
    pd.DataFrame(rows).to_csv(out / "residue_attention_weights.csv", index=False)

    cmap = LinearSegmentedColormap.from_list(
        "residue_attention", ["#F7F9C8", "#40C3C5", "#1687C8", "#08306B"]
    )
    fig, axes = plt.subplots(len(selected), 1, figsize=(9.5, 1.55 * len(selected) + .8), layout="constrained")
    if len(selected) == 1:
        axes = [axes]
    for ax, i in zip(axes, selected):
        rec = records[int(i)]
        residues = rec.get("residues", [])
        aas = [r["amino_acid"] for r in residues]
        weights = np.asarray([r["weight"] for r in residues], dtype=float)
        if len(weights) == 0:
            raise RuntimeError(f"No residue attention for test row {i}.")
        if "".join(aas) != reg_df.iloc[int(i)].sequence or not np.isclose(weights.sum(), 1, atol=1e-5) or (weights < 0).any():
            raise ValueError("Invalid pooling weights or residue alignment")
        ax.imshow(weights.reshape(1, -1), aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(aas)))
        ax.set_xticklabels(aas)
        ax.set_yticks([])
        ax.set_title(
            f"{reg_df.iloc[int(i)].sequence}  (AP = {reg_df.iloc[int(i)].ap:.3f})",
            loc="left", fontsize=9, pad=3
        )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=.04, pad=.14,
                 label="Residue pooling weight")
    fig.suptitle("Residue-level attention pooling weights")
    savefig(fig, out / "fig4_residue_attention")


def figure5_umap(features, reg_df, out, max_points=5000):
    n = len(features)
    if n > max_points:
        rng = np.random.default_rng(SEED)
        chosen = np.sort(rng.choice(n, max_points, replace=False))
    else:
        chosen = np.arange(n)
    x = features[chosen]
    ap = reg_df.ap.to_numpy(dtype=float)[chosen]
    labels = np.where(ap > 1.5, "Self-assembling (AP > 1.5)",
                      "Non-assembling (AP <= 1.5)")
    binary = (ap > 1.5).astype(int)
    sil = silhouette_score(x, binary) if len(np.unique(binary)) == 2 and len(x) > 2 else np.nan

    reducer = umap.UMAP(
        n_components=2, n_neighbors=min(15, len(x)-1), min_dist=.1,
        metric="euclidean", random_state=SEED, transform_seed=SEED
    )
    xy = reducer.fit_transform(x)
    coords = pd.DataFrame({
        "source_test_row": chosen,
        "sequence": reg_df.iloc[chosen].sequence.to_numpy(),
        "reference_ap": ap, "reference_class": labels,
        "UMAP-1": xy[:, 0], "UMAP-2": xy[:, 1]
    })
    coords.to_csv(out / "umap_coordinates.csv", index=False)
    (out / "umap_metrics.json").write_text(json.dumps({
        "n_test": int(n), "n_plotted": int(len(chosen)),
        "representation_dimension": int(features.shape[1]),
        "silhouette_original_representation": None if not np.isfinite(sil) else float(sil),
        "class_rule": "SAFP iff reference AP > 1.5; Non-SAFP iff AP <= 1.5",
        "random_state": SEED
    }, indent=2), encoding="utf-8")

    colors = {
        "Self-assembling (AP > 1.5)": "#4C9FA5",
        "Non-assembling (AP <= 1.5)": "#D77A91"
    }
    fig, ax = plt.subplots(figsize=(6.6, 5))
    for name in colors:
        m = coords.reference_class == name
        ax.scatter(coords.loc[m, "UMAP-1"], coords.loc[m, "UMAP-2"],
                   s=13, alpha=.78, c=colors[name], label=name, linewidths=0)
    ax.text(.02, .98, f"Silhouette (original space) = {sil:.3f}" if np.isfinite(sil)
            else "Silhouette = NA",
            transform=ax.transAxes, ha="left", va="top",
            bbox={"boxstyle": "round,pad=.3", "facecolor": "white",
                  "edgecolor": "#777777", "alpha": .9})
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP of fused regression-model representations")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, out / "fig5_umap_representation")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regression-run", required=True,
                   help="Complete single-task regression run directory.")
    p.add_argument("--classification-run", required=True,
                   help="Complete single-task classification run directory.")
    p.add_argument("--output-dir", default="interpretability_single_task_results")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--shap-background", type=int, default=80)
    p.add_argument("--shap-explain", type=int, default=300)
    p.add_argument("--shap-top", type=int, default=18)
    p.add_argument("--permutation-repeats", type=int, default=20)
    p.add_argument("--umap-max-points", type=int, default=5000)
    a = p.parse_args()

    if min(a.batch_size, a.shap_background, a.shap_explain, a.shap_top, a.permutation_repeats) < 1 or a.umap_max_points < 4:
        p.error("Require positive counts and at least 4 UMAP points.")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    setup_plotting()
    reg_run = Path(a.regression_run).resolve()
    cls_run = Path(a.classification_run).resolve()
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)

    reg_df = load_test_run(reg_run, "regression")
    cls_df = load_test_run(cls_run, "classification")
    check_same_split(reg_df, cls_df)
    if len(reg_df) < 4 or len(set(classifier_groups(cls_df))) != 2:
        raise ValueError("Need >= 4 test rows and both predicted classes for these panels.")

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    # Provenance/paired test table.
    merged = reg_df[["sequence", "ap"]].copy()
    pred_col = require_col(reg_df, ["predicted_ap"], "regression prediction")
    merged["regression_predicted_ap"] = pd.to_numeric(reg_df[pred_col], errors="coerce")
    merged["classification_predicted_class"] = classifier_groups(cls_df)
    if "prob_safp" in cls_df:
        merged["classification_prob_safp"] = pd.to_numeric(cls_df["prob_safp"], errors="coerce")
    merged.to_csv(out / "matched_test_predictions.csv", index=False)

    # Figure 2: classifier model only.
    figure2_physchem(cls_df, out)

    # Figures 1, 3, 4, 5: AP regression model only.
    model, tokenizer, phys_scaler, target_scaler, cfg, features = extract_features(
        reg_run, reg_df, device, a.batch_size
    )
    figure1_shap(model, features, target_scaler, device, out,
                 a.shap_background, a.shap_explain, a.shap_top)
    figure3_permutation(model, tokenizer, phys_scaler, target_scaler, cfg,
                        reg_df, device, a.permutation_repeats, out)
    figure4_attention(reg_run, reg_df, device, a.batch_size, out)
    figure5_umap(features, reg_df, out, a.umap_max_points)

    manifest = {
        "classification_run": str(cls_run),
        "regression_run": str(reg_run),
        "classification_task": "classification",
        "regression_task": "regression",
        "test_n": int(len(reg_df)),
        "fused_feature_shape": list(features.shape),
        "figure_sources": {
            "fig1_shap": "single-task AP regression model",
            "fig2_physchem_distribution": "single-task classification model predicted classes",
            "fig3_permutation": "single-task AP regression model",
            "fig4_attention": "single-task AP regression model residue-pooling attention",
            "fig5_umap": "single-task AP regression model fused features; color by reference AP > 1.5"
        },
        "notes": [
            "No multitask model is loaded.",
            "No model retraining is performed.",
            "Permutation importance uses 20 (or user-specified) repeats per physicochemical feature.",
            "Residue attention is learned pooling weight, not causal residue importance."
        ]
    }
    (out / "interpretability_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    print(f"Saved all figures and raw tables to: {out}")


if __name__ == "__main__":
    main()
