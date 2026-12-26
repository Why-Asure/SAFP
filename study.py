"""用两套独立模型依次完成训练与校验、空间搜索或 A/B 突变分析。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("必须是正整数。全空间搜索请显式指定 --full。")
    return n


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    train = sub.add_parser("train", help="依次训练两个单任务模型，复核指标和重新加载的预测")
    train.add_argument("--data", type=Path, default=Path("data/prepared"))
    train.add_argument("--base", type=Path, required=True, help="本地 ESM2 基座目录")
    train.add_argument("--epochs", type=positive, help="默认使用配置文件中的轮数")
    train.add_argument("--runs", type=Path, default=Path("runs"))

    screen = sub.add_parser("screen", help="定长枚举。默认仅扫描前 1000 条")
    screen.add_argument("--length", type=positive, default=5)
    size = screen.add_mutually_exclusive_group()
    size.add_argument("--limit", type=positive, default=1000)
    size.add_argument("--full", action="store_true", help="扫描完整的 20^L 空间")
    screen.add_argument("--reference", type=Path, help="组成参考，需有同长度序列。与 --train 一起使用")
    screen.add_argument("--train", nargs="+", type=Path, help="相似度参考训练集，允许多份")
    mutation = sub.add_parser("mutate", help="父本审计、单点突变、穷举、GA、上位性和可视化")
    mutation.add_argument("--pairs", type=Path, required=True)
    mutation.add_argument("--dataset", type=Path, required=True)
    mutation.add_argument("--train", type=Path, help="检查父本是否在该训练集里")
    mutation.add_argument("--quick", action="store_true", help="只缩小 GA 规模，仍完整枚举 K=1,2")
    for opt in (screen, mutation):
        opt.add_argument("--cls", type=Path, default=Path("runs/cls_L2"))
        opt.add_argument("--reg", type=Path, default=Path("runs/reg_L2"))
        opt.add_argument("--batch", type=positive, default=128)
        opt.add_argument("--out", type=Path, required=True, help="新的输出目录，拒绝覆盖")
    for opt in (train, screen, mutation):
        opt.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        opt.add_argument("--dry-run", action="store_true", help="只打印计划，不读数据、不写文件")
    return p


def execute(args):
    def call(*parts):
        cmd = [sys.executable, *map(str, parts)]
        print("+", shlex.join(cmd), flush=True)
        if not args.dry_run:
            env = dict(os.environ)
            env.setdefault("MPLBACKEND", "Agg")
            subprocess.run(cmd, env=env, check=True)

    if args.stage == "train":
        cls, reg = args.runs / "cls_L2", args.runs / "reg_L2"
        if not args.dry_run:
            if any(x.exists() for x in (cls, reg)):
                raise FileExistsError("请选择新的 --runs 目录，已有训练结果会保留。")
            for f in (args.data / "data_manifest.json", args.base / "config.json"):
                if not f.is_file():
                    raise FileNotFoundError(f)
        opts = ["--data-dir", args.data, "--output-root", args.runs,
                "--model-path", args.base.resolve(), "--local-files-only", "--device", args.device]
        if args.epochs:
            opts.extend(["--epochs", args.epochs])
        for task, run, length in (("classification", cls, 64), ("regression", reg, 32)):
            call(f"train_{task}.py", "--config", f"configs/{task}_L2.json", *opts,
                 "--run-name", run.name, "--max-length", length)
        call("tools/audit.py", "--runs", cls, reg)
        for run in (cls, reg):
            call("verify_metrics.py", run)
        call("verify_reload.py", cls, reg, "--device", args.device)
        return

    root = args.out
    common = ["--classification_run", args.cls, "--regression_run", args.reg,
              "--batch_size", args.batch, "--device", args.device]
    if args.stage == "screen" and bool(args.reference) != bool(args.train):
        raise ValueError("筛选需同时给出 --reference 和 --train，或同时省略这两项仅进行评分。")
    if not args.dry_run:
        for run in (args.cls, args.reg):
            if not (run / "best_model/model.pt").is_file():
                raise FileNotFoundError(f"请提供新版完整 run，未找到 {run}/best_model/model.pt")
        if args.stage == "mutate":
            from safp.design import validate_pairs
            validate_pairs(args.pairs, [1, 2] if args.quick else [1, 2, 3])
        root.mkdir(parents=True, exist_ok=False)

    if args.stage == "screen":
        pool, subset = root / "screen", root / "filter"
        call("workflows/search/01_exhaustive_screen_fixed_length.py", *common,
             "--length", args.length, "--max_sequences", 0 if args.full else args.limit,
             "--out_dir", pool)
        if not args.reference:
            return
        if not args.dry_run:
            summary = json.loads((pool / "screen_summary.json").read_text(encoding="utf-8"))
            if summary["n_joint_pass"] == 0:
                print("没有通过双阈值的条目。已保留筛选摘要，跳过组成过滤及绘图。")
                return
        call("workflows/search/02_filter_composition_and_similarity.py",
             "--candidates", pool / f"L{args.length}_joint_candidates_raw.csv",
             "--dataset", args.reference, "--train_csv", *args.train, "--out_dir", subset)
        if not args.dry_run:
            with (subset / "audited_candidates.csv").open(encoding="utf-8") as fd:
                if not next(csv.DictReader(fd), None):
                    print("通过组成约束的条目为零。已保留过滤摘要，跳过绘图。")
                    return
        call("workflows/search/03_plot_screen_results.py",
             "--audited_csv", subset / "audited_candidates.csv",
             "--final_csv", subset / "final_candidates.csv", "--out_dir", root / "figures")
        return

    sat, exact, ga, epi = (root / name for name in ("saturation", "exact", "ga", "epistasis"))
    call("workflows/ab/00_validate_pairs.py", "--pairs", args.pairs, "--dataset", args.dataset,
         "--out_dir", root / "pairs_audit", *(["--train_csv", args.train] if args.train else []))
    common.extend(["--pairs", args.pairs])
    call("workflows/ab/01_saturation_mutagenesis.py", *common, "--out_dir", sat)
    common.extend(["--saturation_dir", sat])
    call("workflows/ab/02_exhaustive_minimal_edits.py", *common, "--out_dir", exact, "--ks", 1, 2)
    short = ["--ks", 1, 2, "--population", 12, "--elite_n", 2, "--generations", 3, "--seeds", 11]
    call("workflows/ab/03_mutation_guided_ga.py", *common, "--out_dir", ga,
         *(short if args.quick else []))
    call("workflows/ab/06_compare_ga_vs_exhaustive.py", "--require-matched-inputs",
         "--exhaustive_dir", exact, "--ga_dir", ga, "--out_csv", root / "ga_vs_exact.csv")
    call("workflows/ab/04_epistasis_analysis.py", "--pairs", args.pairs, "--saturation_dir", sat,
         "--exhaustive_dir", exact, "--out_dir", epi)
    call("workflows/ab/05_make_figures.py", "--saturation_dir", sat, "--ga_dir", ga,
         "--epistasis_dir", epi, "--out_dir", root / "figures")


if __name__ == "__main__":
    if Path.cwd().resolve() != ROOT:
        raise SystemExit("请先 cd 到仓库根目录再运行 study.py。")
    execute(parser().parse_args())
