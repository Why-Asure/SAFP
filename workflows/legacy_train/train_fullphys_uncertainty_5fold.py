#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
True 5-fold wrapper for:
    workflows/legacy_train/esm_multiframework_save_splits.py

Purpose
-------
Keep the original Full+Phys + Uncertainty model/training implementation unchanged,
but replace its single 70/20/10 split with StratifiedKFold(5).

Each fold:
  * uses 80% as training and 20% as held-out validation fold
  * fits phys_scaler ONLY on that fold's training data
  * fits reg_scaler ONLY on that fold's training labels
  * saves best_model/, scaler_info.json, data_splits/, predictions, metrics, etc.
    through the original run_main()
  * uses a separate output directory

IMPORTANT
---------
The original run_main() expects train/val/test. For this CV wrapper, the held-out
fold is returned as both val and test so the original saving/evaluation pipeline
can be reused without changing the model/loss code. Therefore the per-fold
"test_*" metrics are OOF/held-out-fold metrics, but the same held-out fold is also
used for early stopping/model selection. They are CV validation metrics, NOT a
separate untouched external test set.
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ORIGINAL_SCRIPT = "workflows/legacy_train/esm_multiframework_save_splits.py"
DEFAULT_OUTPUT_ROOT = "local/legacy/fullphys_uncertainty_5fold"
N_FOLDS = 5


def load_original_module(path: str):
    spec = importlib.util.spec_from_file_location("mt_original", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import original training script: {path}")
    module = importlib.util.module_from_spec(spec)
    # 让 dataclass 的字符串注解能通过模块名解析。
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def build_balanced_dataframe(m, data_path: str) -> pd.DataFrame:
    """Reproduce the original data cleaning + 1:1 balanced sampling."""
    df = pd.read_csv(data_path).copy()

    rename_map = {}
    if "Feature" in df.columns and "sequence" not in df.columns:
        rename_map["Feature"] = "sequence"
    if "Label" in df.columns and "raw_label" not in df.columns:
        rename_map["Label"] = "raw_label"
    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"sequence", "raw_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}; "
            f"current columns: {df.columns.tolist()}"
        )

    df = df.dropna(subset=["sequence", "raw_label"]).copy()
    df["sequence"] = df["sequence"].astype(str).map(m.clean_sequence)
    df = df[df["sequence"].str.len() > 0].copy()

    df["reg_label_raw"] = pd.to_numeric(df["raw_label"], errors="coerce")
    df = df.dropna(subset=["reg_label_raw"]).copy()
    df["class_label"] = (
        df["reg_label_raw"] > m.CLASS_THRESHOLD
    ).astype(np.int64)

    if m.USE_BALANCED_SAMPLING:
        pos = df[df["class_label"] == 1]
        neg = df[df["class_label"] == 0]
        n = min(len(pos), len(neg), m.NUM_EACH_CLASS)
        if n <= 0:
            raise ValueError("Cannot perform 1:1 balanced sampling.")

        pos = pos.sample(n=n, random_state=m.RANDOM_SEED)
        neg = neg.sample(n=n, random_state=m.RANDOM_SEED)
        df = (
            pd.concat([pos, neg], axis=0)
            .sample(frac=1.0, random_state=m.RANDOM_SEED)
            .reset_index(drop=True)
        )
    else:
        df = df.reset_index(drop=True)

    # Stable row id for auditing fold membership.
    df["cv_row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def make_fold_loader(m, full_df: pd.DataFrame, train_idx, val_idx, fold_no: int):
    """Create a replacement for original load_and_split_data()."""

    def load_and_split_data_5fold(data_path: str, output_dir=None):
        del data_path  # full_df was prepared once before CV

        train_df = full_df.iloc[train_idx].copy().reset_index(drop=True)
        val_df = full_df.iloc[val_idx].copy().reset_index(drop=True)

        m.logger.info(
            "Fold %d/%d: train=%d, held-out=%d",
            fold_no, N_FOLDS, len(train_df), len(val_df)
        )
        m.logger.info(
            "Fold %d class counts - train=%s, held-out=%s",
            fold_no,
            train_df["class_label"].value_counts().sort_index().to_dict(),
            val_df["class_label"].value_counts().sort_index().to_dict(),
        )

        # ----- Physchem features: fit ONLY on fold training data -----
        train_phys = np.asarray(
            [m.extract_physchem_features(s) for s in train_df["sequence"]],
            dtype=np.float32,
        )
        val_phys = np.asarray(
            [m.extract_physchem_features(s) for s in val_df["sequence"]],
            dtype=np.float32,
        )

        phys_scaler = StandardScaler()
        train_df["phys_features"] = list(
            phys_scaler.fit_transform(train_phys).astype(np.float32)
        )
        val_df["phys_features"] = list(
            phys_scaler.transform(val_phys).astype(np.float32)
        )

        # ----- Regression label: fit ONLY on fold training labels -----
        reg_scaler = StandardScaler()
        train_df["reg_label"] = (
            reg_scaler.fit_transform(train_df[["reg_label_raw"]])
            .reshape(-1)
            .astype(np.float32)
        )
        val_df["reg_label"] = (
            reg_scaler.transform(val_df[["reg_label_raw"]])
            .reshape(-1)
            .astype(np.float32)
        )

        # Original run_main expects a test_df. Reuse held-out fold to preserve
        # the original prediction/saving code. Treat "test_*" as CV validation.
        test_df = val_df.copy()

        if output_dir is not None:
            split_dir = os.path.join(output_dir, "data_splits")
            os.makedirs(split_dir, exist_ok=True)

            train_df.to_csv(
                os.path.join(split_dir, "train_split.csv"), index=False
            )
            val_df.to_csv(
                os.path.join(split_dir, "val_split.csv"), index=False
            )
            # Compatibility with original downstream tools:
            test_df.to_csv(
                os.path.join(split_dir, "test_split.csv"), index=False
            )

            basic_cols = [
                "cv_row_id", "sequence", "raw_label", "reg_label_raw",
                "reg_label", "class_label"
            ]
            basic_cols = [c for c in basic_cols if c in train_df.columns]

            train_df[basic_cols].to_csv(
                os.path.join(split_dir, "train_split_basic.csv"), index=False
            )
            val_df[basic_cols].to_csv(
                os.path.join(split_dir, "val_split_basic.csv"), index=False
            )
            test_df[basic_cols].to_csv(
                os.path.join(split_dir, "test_split_basic.csv"), index=False
            )

            fold_meta = {
                "fold": fold_no,
                "n_folds": N_FOLDS,
                "train_size": int(len(train_df)),
                "heldout_size": int(len(val_df)),
                "random_seed": int(m.RANDOM_SEED),
                "class_threshold": float(m.CLASS_THRESHOLD),
                "train_class_counts": {
                    str(k): int(v)
                    for k, v in train_df["class_label"].value_counts()
                    .sort_index().to_dict().items()
                },
                "heldout_class_counts": {
                    str(k): int(v)
                    for k, v in val_df["class_label"].value_counts()
                    .sort_index().to_dict().items()
                },
                "note": (
                    "Held-out fold is used as eval_dataset for early stopping "
                    "and also passed as test_df for compatibility with the "
                    "original run_main. test_* metrics are CV held-out metrics, "
                    "not an independent external test set."
                ),
            }
            with open(
                os.path.join(output_dir, "fold_info.json"),
                "w", encoding="utf-8"
            ) as f:
                json.dump(fold_meta, f, indent=2, ensure_ascii=False)

        return train_df, val_df, test_df, reg_scaler, phys_scaler

    return load_and_split_data_5fold



def normalize_fold_metadata(fold_dir: str, produced_dir: str, fold_no: int) -> dict:
    """Fix moved paths, create val_predictions.csv, and return fold metrics."""
    fold_path = Path(fold_dir)
    produced_path = Path(produced_dir)

    # Original pipeline calls the held-out fold "test". Keep the original file for
    # compatibility, but add a correctly named copy for CV interpretation.
    test_pred = fold_path / "test_predictions.csv"
    val_pred = fold_path / "val_predictions.csv"
    if test_pred.exists() and not val_pred.exists():
        shutil.copy2(test_pred, val_pred)

    exp_path = fold_path / "experiment_info.json"
    exp = {}
    if exp_path.exists():
        with exp_path.open("r", encoding="utf-8") as f:
            exp = json.load(f)

        old_root = str(produced_path)
        new_root = str(fold_path)
        exp["output_dir"] = new_root
        exp["cv_fold"] = int(fold_no)
        exp["cv_n_folds"] = int(N_FOLDS)
        exp["cv_metric_role"] = (
            "test_* metrics are held-out fold metrics; the held-out fold was also "
            "used as eval_dataset for early stopping/model selection."
        )
        best_ckpt = exp.get("best_model_checkpoint")
        if isinstance(best_ckpt, str) and best_ckpt.startswith(old_root):
            exp["best_model_checkpoint"] = new_root + best_ckpt[len(old_root):]

        with exp_path.open("w", encoding="utf-8") as f:
            json.dump(exp, f, indent=4, ensure_ascii=False)

    metrics = exp.get("metrics", {}) if isinstance(exp, dict) else {}
    record = {"fold": int(fold_no)}
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                record[k] = float(v)
    if isinstance(exp, dict):
        if isinstance(exp.get("best_metric"), (int, float)):
            record["best_metric"] = float(exp["best_metric"])
        record["best_model_checkpoint"] = exp.get("best_model_checkpoint")
    return record


def write_cv_summary(output_root: str) -> None:
    """Aggregate all available completed fold metrics into CSV/JSON summaries."""
    rows = []
    for fold_no in range(1, N_FOLDS + 1):
        fold_dir = Path(output_root) / f"fold_{fold_no}"
        exp_path = fold_dir / "experiment_info.json"
        if not exp_path.exists():
            continue
        with exp_path.open("r", encoding="utf-8") as f:
            exp = json.load(f)
        row = {"fold": fold_no}
        metrics = exp.get("metrics", {})
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    row[k] = float(v)
        if isinstance(exp.get("best_metric"), (int, float)):
            row["best_metric"] = float(exp["best_metric"])
        row["best_model_checkpoint"] = exp.get("best_model_checkpoint")
        rows.append(row)

    if not rows:
        return

    df = pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)
    df.to_csv(Path(output_root) / "cv_all_fold_metrics.csv", index=False)

    numeric_cols = [
        c for c in df.columns
        if c != "fold" and pd.api.types.is_numeric_dtype(df[c])
    ]
    summary_rows = []
    summary_json = {
        "n_completed_folds": int(len(df)),
        "expected_folds": int(N_FOLDS),
        "metrics": {},
    }
    for c in numeric_cols:
        vals = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append({"metric": c, "mean": mean, "std": std, "n": int(len(vals))})
        summary_json["metrics"][c] = {"mean": mean, "std": std, "n": int(len(vals))}

    pd.DataFrame(summary_rows).to_csv(
        Path(output_root) / "cv_summary.csv", index=False
    )
    with (Path(output_root) / "cv_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

def parse_wrapper_args():
    p = argparse.ArgumentParser(
        description="5-fold Full+Phys + Uncertainty wrapper"
    )
    p.add_argument("--original_script", default=ORIGINAL_SCRIPT)
    p.add_argument(
        "--data_path",
        default="local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv"
    )
    p.add_argument(
        "--model_name",
        default="models/esm2_8m"
    )
    p.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--start_fold", type=int, default=1, choices=range(1, 6))
    p.add_argument("--end_fold", type=int, default=5, choices=range(1, 6))
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing fold directory before training it."
    )
    return p.parse_args()


def main():
    args = parse_wrapper_args()
    if args.start_fold > args.end_fold:
        raise ValueError("--start_fold must be <= --end_fold")

    m = load_original_module(args.original_script)

    # Hard checks: do not silently train a different experiment.
    if m.ABLATION_MODE != "Full+Phys":
        raise RuntimeError(
            f"Original ABLATION_MODE={m.ABLATION_MODE!r}; expected 'Full+Phys'."
        )
    if m.normalize_framework_name(m.LOSS_FRAMEWORK) != "Uncertainty":
        raise RuntimeError(
            f"Original LOSS_FRAMEWORK={m.LOSS_FRAMEWORK!r}; "
            "expected 'Uncertainty'."
        )

    os.makedirs(args.output_root, exist_ok=True)
    full_df = build_balanced_dataframe(m, args.data_path)

    print("=" * 80)
    print("TRUE 5-FOLD FULL+PHYS + UNCERTAINTY")
    print(f"Original script : {args.original_script}")
    print(f"Data            : {args.data_path}")
    print(f"Balanced N      : {len(full_df)}")
    print(f"Class counts    : {full_df['class_label'].value_counts().sort_index().to_dict()}")
    print(f"Output root     : {args.output_root}")
    print("=" * 80)

    skf = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=m.RANDOM_SEED,
    )
    folds = list(skf.split(full_df, full_df["class_label"].to_numpy()))

    original_loader = m.load_and_split_data

    for fold_idx, (train_idx, val_idx) in enumerate(folds, start=1):
        if fold_idx < args.start_fold or fold_idx > args.end_fold:
            continue

        fold_dir = os.path.join(args.output_root, f"fold_{fold_idx}")
        if os.path.exists(fold_dir):
            if args.overwrite:
                shutil.rmtree(fold_dir)
            else:
                raise FileExistsError(
                    f"{fold_dir} already exists. "
                    "Use --overwrite only if you intentionally want to retrain it."
                )

        # Monkey-patch only the data split/scaler function.
        m.load_and_split_data = make_fold_loader(
            m, full_df, train_idx, val_idx, fold_idx
        )

        # run_main parses sys.argv from the original script.
        old_argv = sys.argv[:]
        sys.argv = [
            args.original_script,
            "--loss_framework", "Uncertainty",
            "--ablation_mode", "Full+Phys",
            "--model_name", args.model_name,
            "--data_path", args.data_path,
            # build_output_dir(root, mode, framework, run_name) will create
            # root/version_Full+Phys/Uncertainty/fold_N, so pass a temporary
            # parent and then normalize the location below.
            "--output_root", args.output_root,
            "--run_name", f"fold_{fold_idx}",
        ]

        try:
            # Original output path is:
            # output_root/version_Full+Phys/Uncertainty/fold_N
            m.run_main()
        finally:
            sys.argv = old_argv
            m.load_and_split_data = original_loader

        produced = os.path.join(
            args.output_root, "version_Full+Phys", "Uncertainty",
            f"fold_{fold_idx}"
        )

        # Normalize to the requested clean structure:
        # output_root/fold_N/
        if os.path.abspath(produced) != os.path.abspath(fold_dir):
            if not os.path.isdir(produced):
                raise FileNotFoundError(
                    f"Expected produced fold directory not found: {produced}"
                )
            if os.path.exists(fold_dir):
                shutil.rmtree(fold_dir)
            shutil.move(produced, fold_dir)

        # Verify artifacts required by ensemble rescoring.
        required = [
            os.path.join(fold_dir, "best_model"),
            os.path.join(fold_dir, "scaler_info.json"),
            os.path.join(fold_dir, "data_splits", "train_split.csv"),
            os.path.join(fold_dir, "data_splits", "val_split.csv"),
        ]
        missing = [p for p in required if not os.path.exists(p)]
        if missing:
            raise RuntimeError(
                f"Fold {fold_idx} finished but required artifacts are missing: "
                f"{missing}"
            )

        normalize_fold_metadata(
            fold_dir=fold_dir, produced_dir=produced, fold_no=fold_idx
        )
        write_cv_summary(args.output_root)

        print(f"\n[OK] Fold {fold_idx} complete: {fold_dir}\n")

        # Free GPU cache between folds.
        if hasattr(m, "torch") and m.torch.cuda.is_available():
            m.torch.cuda.empty_cache()

    # Remove empty wrapper directories if possible.
    for p in [
        os.path.join(args.output_root, "version_Full+Phys", "Uncertainty"),
        os.path.join(args.output_root, "version_Full+Phys"),
    ]:
        try:
            os.rmdir(p)
        except OSError:
            pass

    write_cv_summary(args.output_root)

    print("=" * 80)
    print("Requested folds finished.")
    print("Check each fold for best_model/ and scaler_info.json.")
    print(f"CV metrics: {os.path.join(args.output_root, 'cv_all_fold_metrics.csv')}")
    print(f"CV summary: {os.path.join(args.output_root, 'cv_summary.csv')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
