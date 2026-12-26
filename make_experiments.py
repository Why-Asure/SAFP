#!/usr/bin/env python3
"""生成三组受控实验配置；只生成文件，不自动下载权重或启动训练。"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from safp.config import load_config, validate_config


def experiment_variants(suites, paths, include_external=False):
    """同一基线只生成一次；骨干比较统一使用320维投影与冻结策略。"""
    variants = {}

    def add(name, suite, family="esm", source=None, tuning="lora", features="phys5", projection=None):
        if name in variants:
            variants[name]["suites"].append(suite)
            return
        variants[name] = {
            "name": name, "suites": [suite], "family": family,
            "source": source or paths["esm8"], "tuning": tuning,
            "features": features, "projection": projection,
        }

    if "lora" in suites:
        for tuning in ("frozen", "lora", "full"):
            add(f"esm8_{tuning}_phys5", "lora", tuning=tuning)
    if "backbones" in suites:
        for short, family, source in (
            ("esm8", "esm", paths["esm8"]),
            ("esm35", "esm", paths["esm35"]),
            ("protbert", "protbert", paths["protbert"]),
            ("prott5", "prott5", paths["prott5"]),
        ):
            add(f"{short}_frozen_proj320_phys5", "backbones", family, source,
                tuning="frozen", projection=320)
    if "features" in suites:
        add("esm8_lora_phys5", "features")
        add("esm8_lora_phys5_ssprop3", "features", features="phys5_ssprop3")
        add("esm8_lora_phys5_aac20", "features", features="phys5_aac20")
        if include_external:
            add("esm8_lora_phys5_external_ss3", "features", features="phys5_external_ss3")
    return list(variants.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", default="configs/multitask.json")
    parser.add_argument("--layer-index", type=int, default=-1, help="任务比较的表示层，默认末层。跨骨干时请核实层号含义。")
    parser.add_argument("--suites", nargs="+", choices=["lora", "backbones", "features"], default=["lora", "features"])
    parser.add_argument("--tasks", nargs="+", choices=["classification", "regression", "multitask"], default=["multitask"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 3407])
    parser.add_argument("--data-dir", default="data/prepared")
    parser.add_argument("--output-dir", required=True, help="保存JSON与plan.json的新目录")
    parser.add_argument("--run-root", default="runs/ablation")
    parser.add_argument("--esm8-path", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--esm35-path", default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--protbert-path", default="Rostlab/prot_bert")
    parser.add_argument("--prott5-path", default="Rostlab/prot_t5_xl_half_uniref50-enc")
    parser.add_argument("--external-ss-csv")
    parser.add_argument("--external-ss-source")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if bool(args.external_ss_csv) != bool(args.external_ss_source):
        parser.error("外部SS实验必须同时指定 --external-ss-csv 与 --external-ss-source。")
    out = Path(args.output_dir)
    if out.exists():
        parser.error("输出目录已存在；请使用新名称，避免覆盖实验设置。")
    base = load_config(args.base_config)
    paths = {"esm8": args.esm8_path, "esm35": args.esm35_path,
             "protbert": args.protbert_path, "prott5": args.prott5_path}
    variants = experiment_variants(list(dict.fromkeys(args.suites)), paths, bool(args.external_ss_csv))
    pending, plan = [], []
    for task in dict.fromkeys(args.tasks):
        for variant in variants:
            for seed in dict.fromkeys(args.seeds):
                cfg = copy.deepcopy(base)
                name = f"{task}__{variant['name']}__seed{seed}"
                cfg.update(task=task, seed=seed, data_dir=args.data_dir,
                           output_root=args.run_root, run_name=name)
                cfg["model"].update(backbone_family=variant["family"], tuning_mode=variant["tuning"],
                                    pretrained_model_name_or_path=variant["source"],
                                    representation_dim=variant["projection"], ablation_mode="Full+Phys",
                                    layer_index=args.layer_index, esm_config=None, backbone_config=None,
                                    revision=base["model"].get("revision") if variant["source"] == base["model"]["pretrained_model_name_or_path"] else None,
                                    local_files_only=args.local_files_only)
                cfg["features"].update(mode=variant["features"], external_ss_csv=None, external_ss_source=None)
                if variant["features"] == "phys5_external_ss3":
                    cfg["features"].update(external_ss_csv=args.external_ss_csv, external_ss_source=args.external_ss_source)
                # 切换任务时用对应固定选模指标，不沿用另一任务的monitor。
                cfg["training"]["monitor"] = "auto"
                validate_config(cfg)
                filename = name + ".json"
                pending.append((filename, cfg))
                plan.append({"config": filename, "task": task, "seed": seed,
                             "variant": variant["name"], "suites": variant["suites"],
                             "run_name": name})
    out.mkdir(parents=True)
    for filename, cfg in pending:
        (out / filename).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "plan.json").write_text(json.dumps({
        "schema": 1, "status": "planned_not_executed", "experiments": plan,
        "notes": ["复用相同数据划分；种子只改变训练随机性。",
                  "backbones组全部Frozen+320维投影，不与无投影的LoRA组直接归因比较。",
                  "ssprop3是组成型倾向，external_ss3才是外部预测概率；没有生成结构数据。",
                  "本计划是预先指定的受控设置。学习率调优另在验证集完成，测试集不用于调参。"]
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已生成 {len(plan)} 个训练配置：{out / 'plan.json'}")
    print("先检查：python run_experiments.py --plan " + str(out / "plan.json"))
    print("确认数据和模型路径后，加 --execute 按顺序训练。")


if __name__ == "__main__":
    main()
