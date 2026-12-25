#!/usr/bin/env python3
"""核对相同划分后汇总消融结果，可输出多种子均值与样本标准差。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd


GROUP_COLUMNS = [
    "condition_sha256",
    "task", "backbone", "backbone_family", "tuning_mode", "feature_mode", "ss_source",
    "representation_dim", "layer_index", "classification_loss", "loss_framework",
    "standardize_target", "head_learning_rate", "backbone_learning_rate", "effective_batch",
    "epochs_limit", "patience", "lora_r", "lora_alpha", "ablation_mode", "cnn_channels",
    "head_hidden_dim", "head_dropout", "lora_dropout", "weight_decay", "mixed_precision",
    "cls_weight", "reg_weight", "monitor",
]


def condition_fingerprint(cfg, feature_metadata=None, source_manifest=None):
    """完整训练条件去掉run身份后求哈希，防止漏列使不同设置被错误合并。"""
    condition = copy.deepcopy(cfg)
    for key in ["seed", "run_name", "data_dir", "output_root"]:
        condition.pop(key, None)
    feature_cfg = condition.get("features", {})
    if feature_cfg.get("mode") == "phys5_external_ss3":
        metadata = feature_metadata or {}
        digest = metadata.get("snapshot_sha256") or metadata.get("sha256")
        if not digest:
            raise ValueError("外部SS模式缺少快照哈希，不能判断是否属于同一实验条件。")
        feature_cfg["external_ss_csv"] = {"content_sha256": digest}
    condition["python_source_hashes"] = {
        k: v for k, v in (source_manifest or {}).items() if k.endswith(".py")
    }
    raw = json.dumps(condition, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read_run(directory):
    run = Path(directory)
    metrics = json.loads((run / "final_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    model, training, loss = cfg["model"], cfg["training"], cfg["loss"]
    info = json.loads((run / "experiment_info.json").read_text(encoding="utf-8"))
    metadata_path = run / "feature_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    source_path = run / "source_manifest.json"
    source_manifest = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else {}
    row = {
        "condition_sha256": condition_fingerprint(cfg, metadata, source_manifest),
        "run": str(run), "task": metrics["task"], "seed": cfg["seed"], "best_epoch": metrics["best_epoch"],
        "backbone": model["pretrained_model_name_or_path"], "backbone_family": model.get("backbone_family", "esm"),
        "tuning_mode": model.get("tuning_mode", "lora"), "feature_mode": cfg.get("features", {}).get("mode", "phys5"),
        "ss_source": cfg.get("features", {}).get("external_ss_source") or "none",
        "representation_dim": model.get("representation_dim") or "native", "layer_index": model["layer_index"],
        "classification_loss": loss["classification_loss"] if cfg["task"] != "regression" else "unused",
        "loss_framework": loss["framework"] if cfg["task"] == "multitask" else "single_task",
        "standardize_target": loss["standardize_target"], "head_learning_rate": training["learning_rate"],
        "backbone_learning_rate": training.get("backbone_learning_rate") or training["learning_rate"],
        "effective_batch": training["train_batch_size"] * training["gradient_accumulation_steps"],
        "epochs_limit": training["epochs"], "patience": training["patience"],
        "lora_r": model["lora_r"] if model.get("tuning_mode", "lora") == "lora" else 0,
        "lora_alpha": model["lora_alpha"] if model.get("tuning_mode", "lora") == "lora" else 0,
        "ablation_mode": model["ablation_mode"], "cnn_channels": model["cnn_channels"],
        "head_hidden_dim": model["head_hidden_dim"], "head_dropout": model["head_dropout"],
        "lora_dropout": model["lora_dropout"] if model.get("tuning_mode", "lora") == "lora" else 0.0,
        "weight_decay": training["weight_decay"], "mixed_precision": training["mixed_precision"],
        "cls_weight": loss["cls_weight"], "reg_weight": loss["reg_weight"], "monitor": training["monitor"],
    }
    row.update(pd.json_normalize(metrics["test"]).iloc[0].to_dict())
    row.update({"parameters." + k: v for k, v in info.get("parameters", {}).items() if isinstance(v, (int, float))})
    resource_file = run / "resource_metrics.json"
    if resource_file.exists():
        resources = json.loads(resource_file.read_text(encoding="utf-8"))
        for key in ["training_seconds", "session_total_seconds", "test_inference_seconds",
                    "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes"]:
            row["resources." + key] = resources.get(key)
        row["resources.resumed"] = resources.get("resumed", False)
        row["resources.timing_scope"] = resources.get("timing_scope", "unknown")
    return row, metrics["split_fingerprint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--summary-csv", help="按相同设置汇总跨seed均值/SD；只有一个seed时SD为空")
    args = parser.parse_args()
    outputs = [Path(args.output_csv)] + ([Path(args.summary_csv)] if args.summary_csv else [])
    if len({p.resolve() for p in outputs}) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("输出路径须各不相同且尚不存在。")
    rows, signatures = zip(*(read_run(directory) for directory in args.runs))
    if any(signature != signatures[0] for signature in signatures[1:]):
        parser.error("数据划分SHA256不同，不能作为同划分下的配对对照。")
    frame = pd.DataFrame(rows)
    # 同一条件同一seed的重复run不能冒充独立重复。
    if frame.duplicated(GROUP_COLUMNS + ["seed"]).any():
        parser.error("发现同设置同seed的重复run；请去重后再汇总。")
    summary = None
    if args.summary_csv:
        metric_cols = [c for c in frame.select_dtypes(include="number").columns
                       if c not in GROUP_COLUMNS + ["seed"] and not c.startswith("resources.")]
        # 续训资源仅是最后会话，不能与完整run直接求资源均值。
        full_resources = "resources.resumed" in frame and not frame["resources.resumed"].fillna(False).any()
        if full_resources:
            metric_cols += [c for c in frame.select_dtypes(include="number").columns if c.startswith("resources.")]
        groups = frame.groupby(GROUP_COLUMNS, dropna=False, sort=False)
        summary = groups[metric_cols].agg(["mean", "std"])
        summary.columns = [f"{metric}.{stat}" for metric, stat in summary.columns]
        summary = summary.reset_index()
        summary.insert(len(GROUP_COLUMNS), "n_seeds", groups.size().to_numpy())
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(outputs[0], index=False)
    if summary is not None:
        summary.to_csv(outputs[1], index=False)
    print(f"已汇总{len(frame)}个run，划分相同。输出：{outputs[0]}")
    if summary is not None:
        print(f"跨seed均值与SD：{outputs[1]}。SD是训练随机性波动，不是95%置信区间。")


if __name__ == "__main__":
    main()
