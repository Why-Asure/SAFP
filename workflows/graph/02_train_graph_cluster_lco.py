# -*- coding: utf-8 -*-
"""
train_graph_cluster_lco.py

Train the existing MT-ESM model on a fixed graph-cluster leave-cluster-out split.
The original model architecture/loss/metrics are reused from the user's full script.
Only the data split is replaced. A numerically safe fp16 attention pooling patch is
applied because the original masked_fill can overflow under autocast.
"""
import argparse
import importlib.util
import sys
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.preprocessing import StandardScaler
from transformers import EarlyStoppingCallback, EsmForSequenceClassification, EsmTokenizer, Trainer


def import_original_script(path: str):
    spec = importlib.util.spec_from_file_location("mt_esm_original", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import original script: {path}")
    module = importlib.util.module_from_spec(spec)
    # 让 dataclass 的字符串注解能通过模块名解析。
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def safe_attention_pooling(self, last_hidden_state, attention_mask):
    scores = self.attention_query(last_hidden_state).float()
    scores = scores.masked_fill(
        attention_mask.unsqueeze(-1) == 0,
        torch.finfo(torch.float32).min,
    )
    weights = F.softmax(scores, dim=1).to(dtype=last_hidden_state.dtype)
    return torch.sum(last_hidden_state * weights, dim=1)


def load_fixed_graph_split(base, split_csv: str):
    df = pd.read_csv(split_csv)
    required = {"sequence", "reg_label_raw", "class_label", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"split file missing columns: {sorted(missing)}")

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"].isin(["valid", "val"])].copy()
    test_df = df[df["split"] == "test"].copy()
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError(
            f"Empty split: train={len(train_df)}, valid={len(val_df)}, test={len(test_df)}"
        )

    base.logger.info(
        "Graph split: train=%d, valid=%d, test=%d",
        len(train_df), len(val_df), len(test_df)
    )
    base.logger.info(
        "Positive fraction: train=%.4f, valid=%.4f, test=%.4f",
        train_df["class_label"].mean(),
        val_df["class_label"].mean(),
        test_df["class_label"].mean(),
    )

    train_phys = np.asarray(
        [base.extract_physchem_features(s) for s in train_df["sequence"]], dtype=np.float32
    )
    val_phys = np.asarray(
        [base.extract_physchem_features(s) for s in val_df["sequence"]], dtype=np.float32
    )
    test_phys = np.asarray(
        [base.extract_physchem_features(s) for s in test_df["sequence"]], dtype=np.float32
    )

    phys_scaler = StandardScaler()
    train_df["phys_features"] = list(phys_scaler.fit_transform(train_phys).astype(np.float32))
    val_df["phys_features"] = list(phys_scaler.transform(val_phys).astype(np.float32))
    test_df["phys_features"] = list(phys_scaler.transform(test_phys).astype(np.float32))

    reg_scaler = StandardScaler()
    train_df["reg_label"] = reg_scaler.fit_transform(train_df[["reg_label_raw"]]).reshape(-1).astype(np.float32)
    val_df["reg_label"] = reg_scaler.transform(val_df[["reg_label_raw"]]).reshape(-1).astype(np.float32)
    test_df["reg_label"] = reg_scaler.transform(test_df[["reg_label_raw"]]).reshape(-1).astype(np.float32)

    return train_df, val_df, test_df, reg_scaler, phys_scaler


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--original_script", default="workflows/legacy_train/esm_multiframework_save_splits.py")
    p.add_argument("--split_csv", required=True)
    p.add_argument("--model_name", default="models/esm2_8m")
    p.add_argument("--output_root", default="local/legacy/graph_cluster_lco")
    p.add_argument("--loss_framework", default="Uncertainty",
                   choices=["WeightedSum", "EqualWeight", "Uncertainty", "GradNorm"])
    p.add_argument("--ablation_mode", default="Full+Phys",
                   choices=["A", "B", "C", "Full", "Full+Phys"])
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume_from_checkpoint", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    base = import_original_script(args.original_script)

    # Runtime-only numerical stability fix; mathematical pooling definition is unchanged.
    base.MultiTaskAdvancedESM._attention_pooling = safe_attention_pooling

    framework = base.normalize_framework_name(args.loss_framework)
    mode = args.ablation_mode
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        args.output_root, f"version_{mode}", framework, run_name
    )
    os.makedirs(output_dir, exist_ok=True)

    base.setup_logging(output_dir)
    base.set_seed(base.RANDOM_SEED)
    base.logger.info("=" * 72)
    base.logger.info("MT-ESM graph-cluster leave-cluster-out experiment")
    base.logger.info("ABLATION_MODE=%s", mode)
    base.logger.info("LOSS_FRAMEWORK=%s", framework)
    base.logger.info("SPLIT_CSV=%s", args.split_csv)
    base.logger.info("OUTPUT_DIR=%s", output_dir)
    base.logger.info("=" * 72)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        base.logger.info("GPU=%s", torch.cuda.get_device_name(0))

    train_df, val_df, test_df, reg_scaler, phys_scaler = load_fixed_graph_split(
        base, args.split_csv
    )

    # Save the exact data actually used by this run.
    split_dir = Path(output_dir) / "data_splits"
    split_dir.mkdir(exist_ok=True)
    train_df.to_csv(split_dir / "train_split.csv", index=False)
    val_df.to_csv(split_dir / "valid_split.csv", index=False)
    test_df.to_csv(split_dir / "test_split.csv", index=False)

    tokenizer = EsmTokenizer.from_pretrained(args.model_name)
    base_model = EsmForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=base.LORA_R,
        lora_alpha=base.LORA_ALPHA,
        lora_dropout=base.LORA_DROPOUT,
        target_modules=base.LORA_TARGET_MODULES,
        modules_to_save=["classifier"],
    )
    base_model = get_peft_model(base_model, lora_config)

    model = base.MultiTaskAdvancedESM(
        esm_model=base_model,
        mode=mode,
        loss_framework=framework,
        hidden_dim=base_model.config.hidden_size,
        phys_dim=5,
        weighted_cls_weight=base.WEIGHTED_SUM_CLS_WEIGHT,
        weighted_reg_weight=base.WEIGHTED_SUM_REG_WEIGHT,
        gradnorm_alpha=base.GRADNORM_ALPHA,
        gradnorm_lambda=base.GRADNORM_LAMBDA,
    )
    device = torch.device("cuda" if cuda_available else "cpu")
    model.to(device)

    train_dataset = base.MultiTaskPeptideDataset(train_df, tokenizer, max_len=base.MAX_LEN)
    val_dataset = base.MultiTaskPeptideDataset(val_df, tokenizer, max_len=base.MAX_LEN)
    test_dataset = base.MultiTaskPeptideDataset(test_df, tokenizer, max_len=base.MAX_LEN)

    training_args = base.build_training_arguments(
        output_dir=output_dir, cuda_available=cuda_available
    )
    weight_history_callback = base.TaskWeightHistoryCallback(framework=framework)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=base.build_compute_metrics(reg_scaler),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=base.EARLY_STOPPING_PATIENCE),
            base.MultiTaskLoggingCallback(),
            weight_history_callback,
        ],
    )

    base.logger.info("Start training on graph-cluster split...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    base.save_loss_plot(trainer.state.log_history, output_dir, mode, framework)
    weight_history_callback.save(output_dir)

    best_model_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)

    test_results = trainer.predict(test_dataset)
    cls_logits, reg_logits = test_results.predictions
    cls_probabilities = torch.softmax(
        torch.as_tensor(cls_logits, dtype=torch.float32), dim=1
    )[:, 1].cpu().numpy()
    cls_predictions = np.argmax(cls_logits, axis=1)

    reg_prediction_scaled = np.asarray(reg_logits).reshape(-1)
    reg_prediction_raw = reg_scaler.inverse_transform(
        reg_prediction_scaled.reshape(-1, 1)
    ).reshape(-1)

    prediction_df = test_df.copy()
    prediction_df["pred_class"] = cls_predictions
    prediction_df["pred_class_prob"] = cls_probabilities
    prediction_df["pred_reg_label"] = reg_prediction_raw
    prediction_df["reg_error"] = prediction_df["pred_reg_label"] - prediction_df["reg_label_raw"]
    prediction_df["reg_abs_error"] = np.abs(prediction_df["reg_error"])

    prediction_path = os.path.join(output_dir, "test_predictions.csv")
    prediction_df.to_csv(prediction_path, index=False)

    scaler_info = {
        "reg_scaler_mean": reg_scaler.mean_.tolist(),
        "reg_scaler_scale": reg_scaler.scale_.tolist(),
        "phys_scaler_mean": phys_scaler.mean_.tolist(),
        "phys_scaler_scale": phys_scaler.scale_.tolist(),
    }
    with open(os.path.join(output_dir, "scaler_info.json"), "w", encoding="utf-8") as f:
        json.dump(scaler_info, f, indent=2, ensure_ascii=False)

    metrics_json = {k: base.json_safe(v) for k, v in test_results.metrics.items()}
    experiment_info = {
        "task_type": "multitask_classification_regression",
        "split_method": "graph_cluster_leave_cluster_out",
        "similarity_definition": "max ungapped sliding exact matches / longer sequence length",
        "graph_threshold": 0.65,
        "split_csv": args.split_csv,
        "loss_framework": framework,
        "ablation_mode": mode,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": args.model_name,
        "output_dir": output_dir,
        "balanced_sampling": False,
        "class_threshold": base.CLASS_THRESHOLD,
        "random_seed": base.RANDOM_SEED,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "final_task_weight_state": model.get_task_weight_state(),
        "metrics": metrics_json,
    }
    with open(os.path.join(output_dir, "experiment_info.json"), "w", encoding="utf-8") as f:
        json.dump(experiment_info, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("Graph-cluster LCO test metrics")
    print("=" * 78)
    for k, v in sorted(test_results.metrics.items()):
        if isinstance(v, (float, int, np.floating, np.integer)):
            print(f"{k:32s}: {float(v):.6f}")
    print("=" * 78)
    print(f"Predictions: {prediction_path}")


if __name__ == "__main__":
    main()
