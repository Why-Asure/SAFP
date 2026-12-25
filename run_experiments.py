#!/usr/bin/env python3
"""读取实验计划，默认仅列命令；--execute 才启动顺序训练。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--variant", help="仅运行包含该文字的实验名称")
    parser.add_argument("--task", choices=["classification", "regression", "multitask"])
    args = parser.parse_args()
    plan_path = Path(args.plan).resolve()
    entries = json.loads(plan_path.read_text(encoding="utf-8"))["experiments"]
    root = Path(__file__).resolve().parent
    commands = []
    for entry in entries:
        if args.variant and args.variant not in entry["variant"]:
            continue
        if args.task and args.task != entry["task"]:
            continue
        if entry["task"] not in {"classification", "regression", "multitask"}:
            raise ValueError("计划包含未知任务。")
        config = (plan_path.parent / entry["config"]).resolve()
        if config.parent != plan_path.parent or not config.is_file():
            raise ValueError(f"配置不在计划目录中或不存在：{entry['config']}")
        commands.append([sys.executable, str(root / f"train_{entry['task']}.py"), "--config", str(config)])
    if not commands:
        parser.error("没有匹配的实验。")
    for index, command in enumerate(commands, 1):
        print(f"[{index}/{len(commands)}] {shlex.join(command)}", flush=True)
        if args.execute:
            subprocess.run(command, cwd=root, check=True)  # 失败立即停下，不隐藏错误继续跑。
    if not args.execute:
        print("仅预览，未训练。加 --execute 才实际运行；GPU上请在已分配资源的作业内执行。")


if __name__ == "__main__":
    main()
