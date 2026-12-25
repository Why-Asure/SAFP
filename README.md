# SAFP-Research · 自组装肽识别、回归与序列搜索

**0.4.0rc1** · 中文使用说明见 [安装与操作](docs/OPERATIONS.md) 和 [本地验收记录](docs/VALIDATION.md)。
先在独立环境执行 `python tools/install.py --backend cpu`，再运行人工示例。真实研究数据请保留在仓库之外。

|实验|统一入口|核心输出|
|---|---|---|
|SAFP 分类|`study.py train` 或 `train_classification.py`|类别、P(SAFP)、分类指标|
|AP 回归|`study.py train` 或 `train_regression.py`|连续 AP、MAE、RMSE、相关性|
|空间搜索|`study.py screen`|筛选统计、候选序列、相似度与多样性|
|突变优化|`study.py mutate`|突变效应、精确穷举、GA 对照、上位性|


Research code for self-assembling peptide (SAFP) classification, aggregation
propensity (AP) regression, sequence-space screening and mutation-guided
optimization. **Release candidate — private review first.**

This repository keeps the original research workflows and provides unified
single-task training and separate-model scoring. The two single-task models
are trained independently; downstream scores can also come from the distinct
historical joint-model route. Neither route is experimental confirmation of
peptide self-assembly.

[中文安装与操作手册](docs/OPERATIONS.md) · [历史模型与复现](docs/REPRODUCIBILITY.md) ·
[发布检查](docs/RELEASE.md) · [验证范围](docs/VALIDATION.md)

## Workflow

```mermaid
flowchart TD
 A["Peptide sequences and AP labels"] --> B[Clean and fix train / validation / test splits]
 B --> C[Independent classification model]
 B --> D[Independent AP regression model]
 C --> E[SAFP probability]
 D --> F[Predicted AP]
 E --> G[Fixed-length sequence-space screening]
 F --> G
 G --> H[Composition / novelty / diversity filtering]
 E --> I["A/B peptide mutation scoring"]
 F --> I
 I --> J[Saturation mutagenesis]
 J --> K[Exact K-site enumeration]
 J --> L[Mutation-guided genetic algorithm]
 K --> M[Compare GA with exhaustive optimum]
 L --> M
```

Architecture: ESM2-t6-8M-UR50D, Q/K/V LoRA, learned residue attention pooling,
1D CNN kernels 3/5/7, and five physicochemical descriptors. The Full+Phys
configuration produces a 709-dimensional feature vector (320+384+5).
Classification uses AP > 1.5 as the dataset label definition; regression
predicts continuous AP. Configurations are new training recipes, **not**
assertions of exact historical training hyperparameters.

## Installation (Linux, modern environment)

Python 3.12 recommended. Install in a fresh environment; do not upgrade the
original research server environment in place.

```bash
conda create -n safp-research python=3.12 pip -y
conda activate safp-research
python tools/install.py --backend cpu
python -m pip check
python -c "import safp.runner; print(safp.runner.__file__)"
```

For CUDA 12.4 use `python tools/install.py --backend cu124` in a separate environment. See the tested CPU lock in
`env/requirements-linux-cpu-py312.lock`. Historical checkpoint replay uses
a separate legacy environment (Python 3.9, Transformers 4.30.2, PEFT 0.3.0).

## Offline smoke test

After environment installation, the smoke script uses a randomly initialized
tiny ESM and fictional data. It does not require pretrained weights or a
network connection, and its output must not be interpreted as research data.

```bash
python -m unittest discover -s tests -v
python tools/smoke.py --design --out local/smoke_release
```

Add `--figures` for five optional interpretation figures. This release adds
independent-model downstream CLI tests to the earlier synthetic test suite.
See the validation document for what has and has not been executed.

## Main research commands

Prepare real data (columns `sequence,AP`; use licensed data only), then train
with the same frozen splits, or with separately documented historical splits:

```bash
python prepare_data.py --mode random --data-csv data/peptides.csv --output-dir data/prepared
python train_classification.py --config configs/classification_L2.json --data-dir data/prepared --run-name cls_L2 --device cuda
python train_regression.py --config configs/regression_L2.json --data-dir data/prepared --run-name reg_L2 --max-length 32 --device cuda
```

Screen using the two saved runs (classifier probability and original-scale AP
computed for the same sequences):

```bash
python workflows/search/01_exhaustive_screen_fixed_length.py \
  --classification_run runs/cls_L2 --regression_run runs/reg_L2 \
  --length 5 --max_sequences 1000 --out_dir outputs/pilot --device cuda
```

The pilot is a deterministic prefix, not a random sample. Remove the
`--max_sequences` limit for the full 20^5 library only after testing. See the
manual for composition/similarity screening, A/B pair format, saturation,
exact enumeration, GA, and epistasis.

## Coordinated workflow

The training command below consumes the frozen split and a local ESM2 directory.
Choose this route or the individual commands above. All output paths must be fresh.
Use `--dry-run` to inspect the ordered commands. Omit `--quick` for the configured multi-seed GA.

```bash
python study.py train --base "$HOME/esm2_8m_local" --device cuda
python study.py screen --limit 1000 --out outputs/pilot --device cuda
python study.py mutate --dataset data/peptides.csv --pairs data/pairs.csv \
  --train data/prepared/train.csv --quick --out outputs/ab_pilot --device cuda
```

## Repository

| Path | Purpose |
|---|---|
| `safp/`, `configs/` | Common model, data and training implementation |
| `train_classification.py`, `train_regression.py` | Main single-task entry points |
| `prepare_data.py`, `predict.py` | Data preparation and inference |
| `workflows/search/` | Fixed-length screening and candidate filters |
| `workflows/ab/` | In-silico mutation, exhaustive search, GA and comparison |
| `workflows/legacy_train/`, `workflows/legacy_replay/` | Historical definitions and strict replay |
| `workflows/graph/`, `interpretability_single_task.py` | Optional generalization and explanation workflows |
| `tests/`, `tools/`, `.github/workflows/` | Tests, audits, synthetic smoke and CI |
| `examples/`, `env/`, `docs/` | Fictional inputs, environments and manuals |

No real peptide tables, unpublished output tables, trained checkpoints, private
paths, or private manifests are distributed in this source package. No license
or author information is assumed; the project owners should approve both
before making the repository public.
