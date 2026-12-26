# MT-ESM-SAP

**ESM2-based prediction and computational design of self-assembling peptides**

[![Core tests](https://github.com/Why-Asure/SAFP/actions/workflows/core.yml/badge.svg?branch=main)](https://github.com/Why-Asure/SAFP/actions/workflows/core.yml)
![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB)
![Version 0.4.0rc1](https://img.shields.io/badge/version-0.4.0rc1-64748b)

[Architecture](#model-architecture) · [Installation](#installation) · [Quick verification](#quick-verification) · [Research workflows](#research-workflows) · [Reproducibility](#validation-and-reproducibility) · [Chinese user manual](docs/OPERATIONS.md)

## Overview

MT-ESM-SAP is a peptide sequence modeling framework for self-assembling peptide (SAFP) classification and aggregation propensity (AP) regression. It combines a protein language model with parameter-efficient adaptation, multi-scale convolution, residue-level attention pooling and physicochemical features.

The main research workflow uses **two independently trained single-task models**: a classifier that estimates the probability of self-assembly under the dataset's label definition, and a regressor that predicts continuous AP. Their scores can be integrated into downstream sequence-space screening and mutation-guided optimization. The repository also preserves distinct historical and optional joint-model workflows for comparison.

| Research task | Entry point | Output |
| --- | --- | --- |
| SAFP classification | `train_classification.py` | Class prediction, P(SAFP), classification metrics |
| AP regression | `train_regression.py` | Continuous AP, regression metrics |
| Sequence-space screening | `study.py screen` | Scored sequences and filtered candidates |
| Mutation optimization | `study.py mutate` | Mutation effects, exact search, GA and epistasis |

## Model architecture

![MT-ESM-SAP architecture and research workflow: independent prediction models with ESM2, LoRA, attention pooling, multi-scale CNN and physicochemical features](docs/mt-esm-sap-architecture.svg)

The Full+Phys architecture uses ESM2-t6-8M-UR50D with LoRA on the query, key and value projections, a selected hidden layer, learned residue attention pooling (320D), and three 1D convolution branches with kernel sizes 3, 5 and 7 (128 channels each; 384D after masked max pooling). Five standardized physicochemical descriptors (molecular weight, aromaticity, instability index, GRAVY and isoelectric point) are concatenated with the learned representations, yielding a 709D vector normalized by LayerNorm.

Each single-task run trains its own instance of this architecture and its own prediction head. The classifier uses the dataset label definition AP > 1.5; the regressor predicts continuous AP on the original scale (inverse transformed when the target is standardized). The supplied L2 configurations are current training recipes, not a claim of exact historical hyperparameter recovery.

## Installation

Linux is the verified platform; Python 3.12 is recommended. Use a fresh environment rather than upgrading an existing historical research environment.

```bash
git clone https://github.com/Why-Asure/SAFP.git
cd SAFP
conda create -n safp-research python=3.12 pip -y
conda activate safp-research
python tools/install.py --backend cpu
python -m pip check
```

For CUDA 12.4, use `python tools/install.py --backend cu124` in a separate environment and check compatibility on a GPU node. The verified Linux CPU dependency lock is [env/requirements-linux-cpu-py312.lock](env/requirements-linux-cpu-py312.lock). For historical environments, see [historical reproducibility](docs/REPRODUCIBILITY.md).

## Quick verification

After installation, run the automated tests and end-to-end smoke test:

```bash
python -m unittest discover -s tests -v
python tools/smoke.py --design --figures --out local/smoke_release
```

The smoke test generates fictional inputs and a randomly initialized tiny ESM model. It runs without downloading pretrained weights and verifies training, model persistence, inference and the downstream design pipeline. Use a fresh output directory for repeated runs.

The live **Core tests** badge above reports the status of the repository's [GitHub Actions workflow](.github/workflows/core.yml), which checks the CPU environment, unit tests, smoke test and quick A/B workflow. It does not certify scientific performance or experimental validation.

## Research workflows

All commands below start from the repository root. Use authorized datasets and retain the actual train/validation/test splits, configuration, checkpoints and scalers. The examples in this repository are fictional.

### 1. Prepare data and train independent models

Input CSV: `sequence,AP` (continuous AP, not binary labels). For historical comparisons, use the original frozen splits where available; the following random split is for a new experiment.

```bash
python prepare_data.py --mode random --data-csv data/peptides.csv --output-dir data/prepared
python train_classification.py --config configs/classification_L2.json --data-dir data/prepared --run-name cls_L2 --device cuda
python train_regression.py --config configs/regression_L2.json --data-dir data/prepared --run-name reg_L2 --max-length 32 --device cuda
```

Alternatively, train and audit both models using the coordinated interface and your local pretrained ESM2 directory:

```bash
python study.py train --base "$HOME/esm2_8m_local" --device cuda
```

### 2. Predict and verify

```bash
python predict.py --run-dir runs/cls_L2 --sequence ARHWTV --output-csv outputs/cls_one.csv --device cpu
python predict.py --run-dir runs/reg_L2 --input-csv examples/query.csv --output-csv outputs/reg_batch.csv --device cpu
python verify_metrics.py runs/cls_L2
python verify_metrics.py runs/reg_L2
python verify_reload.py runs/cls_L2 runs/reg_L2 --device cpu
```

Each trained run contains model and tokenizer files, scaler parameters, frozen splits, predictions, metrics, a training configuration and provenance records.

### 3. Screen peptide sequence space

```bash
python study.py screen --cls runs/cls_L2 --reg runs/reg_L2 \
  --length 5 --limit 1000 --out outputs/pilot --device cuda
```

The pilot is a deterministic prefix, not a random sample. After checking the pilot, use the documented full-space option for all 20⁵ = 3,200,000 pentapeptides. Composition, similarity and diversity filtering use explicit reference datasets; read the operation manual before full-scale screening.

### 4. Optimize peptide sequences

```bash
python study.py mutate --cls runs/cls_L2 --reg runs/reg_L2 \
  --dataset data/peptides.csv --pairs data/pairs.csv \
  --train data/prepared/train.csv --quick --out outputs/ab_pilot --device cuda
```

This workflow includes saturation mutagenesis, exact K-site enumeration, mutation-guided genetic algorithms and comparison of GA results with the exact optimum where enumerated. It also supports epistasis analysis. See the manual for input pair format, thresholds, full GA settings and interpretation. Use `--dry-run` with the coordinated commands to inspect their execution plan.

## Repository structure

| Path | Purpose |
| --- | --- |
| [`safp/`](safp/) | Model, features, training and inference implementation |
| [`configs/`](configs/) | Training configurations and ablation settings |
| [`workflows/search/`](workflows/search/) | Sequence-space screening and candidate filters |
| [`workflows/ab/`](workflows/ab/) | In-silico mutation, exact search, GA and epistasis |
| [`workflows/graph/`](workflows/graph/) | Similarity-aware data splitting and generalization |
| [`workflows/legacy_train/`](workflows/legacy_train/) and [`workflows/legacy_replay/`](workflows/legacy_replay/) | Historical training and strict replay |
| [`tests/`](tests/), [`tools/`](tools/) | Tests, audits and synthetic smoke checks |
| [`examples/`](examples/), [`env/`](env/), [`docs/`](docs/) | Fictional inputs, environment specifications and documentation |

## Validation and reproducibility

The original source snapshot (version 0.4.0rc1) recorded 52 passing unit tests and successful Linux CPU smoke tests using synthetic data. The initial public import also completed its [GitHub Actions core workflow](https://github.com/Why-Asure/SAFP/actions/runs/51987121548) successfully.

These checks establish software execution and data-flow behavior, not reproduction of all reported research results. Historical classification sample replay agreed with archived predictions, but historical regression checkpoint identity and downstream scoring identity remain unconfirmed. See [historical experiments and reproducibility](docs/REPRODUCIBILITY.md) for exact scope.

This source repository does not distribute actual research datasets, trained checkpoints, unpublished prediction tables or private verification manifests. Running the scientific workflows requires the appropriate authorized inputs. Computational predictions are not experimental confirmation of peptide self-assembly.

## Documentation

- [Chinese installation and operation manual](docs/OPERATIONS.md) — full commands, environments, training, screening and optimization.
- [Validation record (Chinese)](docs/VALIDATION.md) — tested procedures and their limits.
- [Historical experiments and reproducibility](docs/REPRODUCIBILITY.md) — checkpoint formats, replay and evidence preservation.

## Code availability

The source is publicly available at **https://github.com/Why-Asure/SAFP**.

For the original released source snapshot, see commit [`7a18797`](https://github.com/Why-Asure/SAFP/commit/7a1879792646cfff22ce2934520eca313ef5aebd). A public repository is not itself an open-source license; reuse and redistribution terms have not yet been specified.
