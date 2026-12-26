"""在已激活的独立 Python 3.12 环境中安装本项目。CPU 精确锁与 CUDA 依赖分开处理。"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def steps(backend):
    cpu = backend == "cpu"
    torch = ["torch==2.5.1", "--index-url", f"https://download.pytorch.org/whl/{backend}"]
    yield ["-m", "pip", "install"] + (["--no-deps"] if cpu else []) + torch
    if cpu:
        yield ["-m", "pip", "install", "-r", "env/requirements-linux-cpu-py312.lock"]
    else:
        yield ["-m", "pip", "install", "-r", "requirements.txt", "-r", "requirements-figures.txt",
               "-r", "env/legacy-extra.txt", "-c", "env/constraints-py312.txt"]
    yield ["-m", "pip", "install", "-e", ".", "--no-deps"]
    yield ["-m", "pip", "check"]
    yield ["-c", "import torch, safp.runner, transformers, peft; "
           "print('safp',safp.runner.__file__); print('torch',torch.__version__,"
           "'CUDA build',torch.version.cuda,'device visible',torch.cuda.is_available()); "
           "print('transformers',transformers.__version__,'peft',peft.__version__); "
           f"assert torch.version.cuda == {repr(None if cpu else '12.4')}, 'Unexpected torch build'"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", required=True, choices=["cpu", "cu124"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run:
        if sys.version_info[:2] != (3, 12):
            p.error("本安装助手使用 Python 3.12，请新建环境并保留原服务器环境。")
        in_venv = sys.prefix != sys.base_prefix
        conda_name = os.environ.get("CONDA_DEFAULT_ENV", "")
        if not in_venv and conda_name in ("", "base", "ESM2_lora"):
            p.error("请先激活单独的 safp-research Conda 或 venv 环境。")
        if not in_venv and Path(os.environ.get("CONDA_PREFIX", "")).resolve() != Path(sys.prefix).resolve():
            p.error("python 与激活的环境不匹配。")
    for step in steps(args.backend):
        cmd = [sys.executable] + step
        print("+", shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
