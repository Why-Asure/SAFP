# -*- coding: utf-8 -*-
"""
MT-ESM：自组装肽分类 + 回归多任务联合训练（统一多框架版）

同一个 Python 文件支持四种多任务损失框架：
    1. WeightedSum  ：固定加权和
    2. EqualWeight  ：分类损失与回归损失等权相加
    3. Uncertainty  ：可学习的同方差不确定性加权
    4. GradNorm     ：根据任务训练速度和梯度强度动态调整任务权重

网络结构保持一致：
    ESM2 + LoRA + 多尺度 CNN + Attention Pooling + 理化特征
    ├── classification_head：自组装肽二分类
    └── regression_head：连续 Label 回归

默认只需修改 LOSS_FRAMEWORK：
    LOSS_FRAMEWORK = "WeightedSum"
    LOSS_FRAMEWORK = "EqualWeight"
    LOSS_FRAMEWORK = "Uncertainty"
    LOSS_FRAMEWORK = "GradNorm"

也可以通过命令行切换，不修改源文件：
    python -u workflows/legacy_train/esm_multiframework_save_splits.py \
        --loss_framework Uncertainty

运行示例：
    nohup python -u \
        workflows/legacy_train/esm_multiframework_save_splits.py \
        --loss_framework GradNorm \
        > mt_esm_gradnorm.log 2>&1 &

说明：
    本文件中的 GradNorm 在分类头和回归头分叉处的共享表示张量上计算梯度范数。
    这样能够兼容 HuggingFace Trainer、梯度累积和单 GPU 训练，并避免为每个
    batch 对完整 ESM2 共享参数重复执行高成本二阶反向传播。
"""

import argparse
import inspect
import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import (
    EarlyStoppingCallback,
    EsmForSequenceClassification,
    EsmTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.utils import ModelOutput


# ============================================================
# 1. 全局配置：论文实验时主要修改这一部分
# ============================================================

MODEL_NAME = "models/esm2_8m"
DATA_PATH = "local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv"
OUTPUT_ROOT = "local/legacy/multitask_framework_comparison"

# 模型结构模式：
# "Full+Phys" = ESM2 + CNN + Attention + 理化特征
# "Full"      = ESM2 + CNN + Attention
# "A"         = 仅 ESM2 Mean Pooling
# "B"         = ESM2 + CNN
# "C"         = ESM2 + Attention
ABLATION_MODE = "Full+Phys"  # 可选：A  、B、C、Full、Full+Phys

# 四选一：WeightedSum / EqualWeight / Uncertainty / GradNorm
LOSS_FRAMEWORK = "Uncertainty"

# 分类标签阈值：Label > 1.5 为自组装肽
CLASS_THRESHOLD = 1.5

# 数据平衡
USE_BALANCED_SAMPLING = True
NUM_EACH_CLASS = 2000

# 随机性与训练参数
RANDOM_SEED = 42
MAX_LEN = 64
NUM_EPOCHS = 40
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.1
DATALOADER_NUM_WORKERS = 4
EARLY_STOPPING_PATIENCE = 5
SAVE_TOTAL_LIMIT = 2

# WeightedSum 固定权重
WEIGHTED_SUM_CLS_WEIGHT = 1.0
WEIGHTED_SUM_REG_WEIGHT = 0.5

# Uncertainty Weighting 初始 log variance
UNCERTAINTY_INIT_LOG_VAR_CLS = 0.0
UNCERTAINTY_INIT_LOG_VAR_REG = 0.0
UNCERTAINTY_LOG_VAR_MIN = -10.0
UNCERTAINTY_LOG_VAR_MAX = 10.0

# GradNorm 参数
GRADNORM_ALPHA = 1.5
GRADNORM_LAMBDA = 1.0
GRADNORM_EPS = 1e-8

# LoRA 参数
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["query", "key", "value"]

# 绘图字体。服务器安装 Times New Roman 后会生效。
PLOT_FONT_FAMILY = "Times New Roman"
plt.rcParams["font.family"] = PLOT_FONT_FAMILY
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


SUPPORTED_FRAMEWORKS = {
    "WeightedSum",
    "EqualWeight",
    "Uncertainty",
    "GradNorm",
}

FRAMEWORK_ALIASES = {
    "weightedsum": "WeightedSum",
    "weighted_sum": "WeightedSum",
    "combine": "WeightedSum",
    "equalweight": "EqualWeight",
    "equal_weight": "EqualWeight",
    "equal": "EqualWeight",
    "uncertainty": "Uncertainty",
    "uncertaintyweighting": "Uncertainty",
    "uncertainty_weighting": "Uncertainty",
    "gradnorm": "GradNorm",
    "grad_norm": "GradNorm",
}

logger = logging.getLogger("MT_ESM")


# ============================================================
# 2. 参数、日志和随机种子
# ============================================================

def normalize_framework_name(name: str) -> str:
    """将命令行或配置中的框架名称统一为标准名称。"""
    raw_name = str(name).strip()
    if raw_name in SUPPORTED_FRAMEWORKS:
        return raw_name

    normalized = FRAMEWORK_ALIASES.get(raw_name.lower())
    if normalized is None:
        raise ValueError(
            f"不支持的 LOSS_FRAMEWORK：{name}。"
            f"可选值：{sorted(SUPPORTED_FRAMEWORKS)}"
        )
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MT-ESM 分类 + 回归统一多任务框架训练脚本"
    )
    parser.add_argument(
        "--loss_framework",
        type=str,
        default=LOSS_FRAMEWORK,
        help="WeightedSum / EqualWeight / Uncertainty / GradNorm",
    )
    parser.add_argument(
        "--ablation_mode",
        type=str,
        default=ABLATION_MODE,
        choices=["A", "B", "C", "Full", "Full+Phys"],
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=MODEL_NAME,
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=DATA_PATH,
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=OUTPUT_ROOT,
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="可选。为空时自动使用日期时间生成独立运行目录。",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="可选。指定 checkpoint 路径继续训练。",
    )
    return parser.parse_args()


def build_output_dir(
    output_root: str,
    mode: str,
    framework: str,
    run_name: Optional[str],
) -> str:
    if not run_name:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    output_dir = os.path.join(
        output_root,
        f"version_{mode}",
        framework,
        run_name,
    )
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def setup_logging(output_dir: str) -> None:
    """同时向终端和 training.log 输出日志。"""
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        os.path.join(output_dir, "training.log"),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. 自定义输出
# ============================================================

@dataclass
class MultiTaskOutput(ModelOutput):
    """Trainer 只读取联合 loss 和两个任务的 logits。"""

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[
        Tuple[torch.FloatTensor, torch.FloatTensor]
    ] = None
    hidden_states: Optional[
        Tuple[torch.FloatTensor, ...]
    ] = None
    attentions: Optional[
        Tuple[torch.FloatTensor, ...]
    ] = None


# ============================================================
# 4. 理化特征
# ============================================================

def clean_sequence(seq: str) -> str:
    seq = str(seq).upper().strip()
    valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join(
        amino_acid
        for amino_acid in seq
        if amino_acid in valid_amino_acids
    )


def extract_physchem_features(sequence: str) -> list:
    """
    五个理化特征：
    1. molecular_weight / 1000
    2. aromaticity
    3. instability_index / 100
    4. GRAVY
    5. isoelectric_point / 10
    """
    sequence = clean_sequence(sequence)
    if not sequence:
        return [0.0] * 5

    try:
        analysis = ProteinAnalysis(sequence)
        return [
            analysis.molecular_weight() / 1000.0,
            analysis.aromaticity(),
            analysis.instability_index() / 100.0,
            analysis.gravy(),
            analysis.isoelectric_point() / 10.0,
        ]
    except Exception as exc:
        logger.warning(
            "理化特征提取失败，改用零向量。sequence=%s, error=%s",
            sequence,
            exc,
        )
        return [0.0] * 5


# ============================================================
# 5. 数据读取、划分和标准化
# ============================================================

def load_and_split_data(data_path: str, output_dir: Optional[str] = None):
    logger.info("正在读取数据：%s", data_path)

    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"数据文件不存在：{data_path}")

    dataframe = pd.read_csv(data_path)
    dataframe = dataframe.rename(
        columns={"Feature": "sequence", "Label": "raw_label"}
    )

    required_columns = {"sequence", "raw_label"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"数据缺少必要列：{sorted(missing_columns)}。"
            f"当前列：{dataframe.columns.tolist()}"
        )

    dataframe = dataframe.dropna(
        subset=["sequence", "raw_label"]
    ).copy()
    dataframe["sequence"] = (
        dataframe["sequence"].astype(str).map(clean_sequence)
    )
    dataframe = dataframe[
        dataframe["sequence"].str.len() > 0
    ].copy()

    dataframe["reg_label_raw"] = pd.to_numeric(
        dataframe["raw_label"], errors="coerce"
    )
    dataframe = dataframe.dropna(
        subset=["reg_label_raw"]
    ).copy()
    dataframe["class_label"] = (
        dataframe["reg_label_raw"] > CLASS_THRESHOLD
    ).astype(np.int64)

    class_counts = dataframe["class_label"].value_counts().to_dict()
    logger.info("平衡采样前类别分布：%s", class_counts)

    if USE_BALANCED_SAMPLING:
        positive_df = dataframe[
            dataframe["class_label"] == 1
        ]
        negative_df = dataframe[
            dataframe["class_label"] == 0
        ]

        sample_size = min(
            len(positive_df),
            len(negative_df),
            NUM_EACH_CLASS,
        )

        if sample_size <= 0:
            raise ValueError(
                "无法进行 1:1 平衡采样，至少一个类别没有样本。"
            )

        positive_df = positive_df.sample(
            n=sample_size,
            random_state=RANDOM_SEED,
        )
        negative_df = negative_df.sample(
            n=sample_size,
            random_state=RANDOM_SEED,
        )

        dataframe = (
            pd.concat([positive_df, negative_df], axis=0)
            .sample(frac=1.0, random_state=RANDOM_SEED)
            .reset_index(drop=True)
        )

        logger.info(
            "完成 1:1 平衡采样：正样本=%d，负样本=%d，总数=%d",
            sample_size,
            sample_size,
            len(dataframe),
        )

    # 70% 训练、20% 验证、10% 测试
    train_val_df, test_df = train_test_split(
        dataframe,
        test_size=0.10,
        random_state=RANDOM_SEED,
        stratify=dataframe["class_label"],
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2222,
        random_state=RANDOM_SEED,
        stratify=train_val_df["class_label"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    logger.info("正在提取理化特征……")

    train_phys = np.asarray(
        [
            extract_physchem_features(sequence)
            for sequence in train_df["sequence"]
        ],
        dtype=np.float32,
    )
    val_phys = np.asarray(
        [
            extract_physchem_features(sequence)
            for sequence in val_df["sequence"]
        ],
        dtype=np.float32,
    )
    test_phys = np.asarray(
        [
            extract_physchem_features(sequence)
            for sequence in test_df["sequence"]
        ],
        dtype=np.float32,
    )

    phys_scaler = StandardScaler()
    train_df["phys_features"] = list(
        phys_scaler.fit_transform(train_phys).astype(np.float32)
    )
    val_df["phys_features"] = list(
        phys_scaler.transform(val_phys).astype(np.float32)
    )
    test_df["phys_features"] = list(
        phys_scaler.transform(test_phys).astype(np.float32)
    )

    # 仅使用训练集拟合回归标签 scaler，防止数据泄漏。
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
    test_df["reg_label"] = (
        reg_scaler.transform(test_df[["reg_label_raw"]])
        .reshape(-1)
        .astype(np.float32)
    )

    logger.info(
        "数据划分完成：训练集=%d，验证集=%d，测试集=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    logger.info(
        "原始回归标签：min=%.6f，max=%.6f，mean=%.6f，std=%.6f",
        dataframe["reg_label_raw"].min(),
        dataframe["reg_label_raw"].max(),
        dataframe["reg_label_raw"].mean(),
        dataframe["reg_label_raw"].std(),
    )

    # ------------------------------------------------------------
    # 保存本次真实使用的 train / val / test 划分
    # ------------------------------------------------------------
    # 作用：
    # 1. 后续 L1 相似度分层实验需要知道真实训练集序列；
    # 2. 避免用 random_state 重新“复现划分”带来的不确定性；
    # 3. 保证 similarity analysis 使用的 train/test 与本次模型训练完全一致。
    #
    # 注意：
    # output_dir 是 run_main() 中自动创建的本次实验输出目录，例如：
    # local/legacy/multitask_framework_comparison/version_Full+Phys/Uncertainty/run_202607xx_xxxxxx
    # ------------------------------------------------------------
    if output_dir is not None:
        split_save_dir = os.path.join(output_dir, "data_splits")
        os.makedirs(split_save_dir, exist_ok=True)

        # 推荐保存一份完整划分，便于之后复查和复现实验。
        train_df.to_csv(os.path.join(split_save_dir, "train_split.csv"), index=False)
        val_df.to_csv(os.path.join(split_save_dir, "val_split.csv"), index=False)
        test_df.to_csv(os.path.join(split_save_dir, "test_split.csv"), index=False)

        # 额外保存一份轻量版，只包含 L1 相似度分析最常用的列。
        split_basic_cols = [
            "sequence",
            "raw_label",
            "reg_label_raw",
            "reg_label",
            "class_label",
        ]
        split_basic_cols = [col for col in split_basic_cols if col in train_df.columns]

        train_df[split_basic_cols].to_csv(
            os.path.join(split_save_dir, "train_split_basic.csv"),
            index=False,
        )
        val_df[split_basic_cols].to_csv(
            os.path.join(split_save_dir, "val_split_basic.csv"),
            index=False,
        )
        test_df[split_basic_cols].to_csv(
            os.path.join(split_save_dir, "test_split_basic.csv"),
            index=False,
        )

        logger.info("数据划分文件已保存到：%s", split_save_dir)

    return (
        train_df,
        val_df,
        test_df,
        reg_scaler,
        phys_scaler,
    )


# ============================================================
# 6. Dataset
# ============================================================

class MultiTaskPeptideDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: EsmTokenizer,
        max_len: int,
    ):
        self.sequences = dataframe["sequence"].tolist()
        self.class_labels = (
            dataframe["class_label"].astype(int).tolist()
        )
        self.reg_labels = (
            dataframe["reg_label"].astype(float).tolist()
        )
        self.phys_features = dataframe["phys_features"].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.sequences[index],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "class_labels": torch.tensor(
                self.class_labels[index],
                dtype=torch.long,
            ),
            "reg_labels": torch.tensor(
                self.reg_labels[index],
                dtype=torch.float32,
            ),
            "phys_features": torch.tensor(
                self.phys_features[index],
                dtype=torch.float32,
            ),
        }


# ============================================================
# 7. 指标
# ============================================================

def safe_pearson(
    prediction: np.ndarray,
    target: np.ndarray,
) -> float:
    try:
        result = float(pearsonr(prediction, target)[0])
        return 0.0 if np.isnan(result) else result
    except Exception:
        return 0.0


def safe_spearman(
    prediction: np.ndarray,
    target: np.ndarray,
) -> float:
    try:
        result = float(spearmanr(prediction, target)[0])
        return 0.0 if np.isnan(result) else result
    except Exception:
        return 0.0


def build_compute_metrics(reg_scaler: StandardScaler):
    """
    分类指标在原始 0/1 标签上计算。
    回归指标在 inverse_transform 后的原始 Label 尺度上计算。
    reg_loss_scaled 为训练使用的标准化标签尺度上的 MSE。
    """

    def compute_metrics(prediction_output):
        cls_logits, reg_logits = prediction_output.predictions
        class_labels, reg_labels_scaled = prediction_output.label_ids

        cls_logits = np.asarray(cls_logits)
        reg_logits = np.asarray(reg_logits)
        class_labels = (
            np.asarray(class_labels).reshape(-1).astype(np.int64)
        )
        reg_labels_scaled = np.asarray(
            reg_labels_scaled
        ).reshape(-1)

        cls_predictions = np.argmax(cls_logits, axis=1)
        cls_probabilities = (
            torch.softmax(
                torch.as_tensor(
                    cls_logits,
                    dtype=torch.float32,
                ),
                dim=1,
            )[:, 1]
            .cpu()
            .numpy()
        )

        tn, fp, fn, tp = confusion_matrix(
            class_labels,
            cls_predictions,
            labels=[0, 1],
        ).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0

        try:
            auc = float(
                roc_auc_score(class_labels, cls_probabilities)
            )
        except Exception:
            auc = 0.0

        try:
            auprc = float(
                average_precision_score(
                    class_labels,
                    cls_probabilities,
                )
            )
        except Exception:
            auprc = 0.0

        cls_loss_only = float(
            F.cross_entropy(
                torch.as_tensor(
                    cls_logits,
                    dtype=torch.float32,
                ),
                torch.as_tensor(
                    class_labels,
                    dtype=torch.long,
                ),
            ).item()
        )

        reg_prediction_scaled = reg_logits.reshape(-1)
        reg_target_scaled = reg_labels_scaled.reshape(-1)

        reg_loss_scaled = float(
            mean_squared_error(
                reg_target_scaled,
                reg_prediction_scaled,
            )
        )

        reg_prediction_raw = reg_scaler.inverse_transform(
            reg_prediction_scaled.reshape(-1, 1)
        ).reshape(-1)
        reg_target_raw = reg_scaler.inverse_transform(
            reg_target_scaled.reshape(-1, 1)
        ).reshape(-1)

        reg_mae = float(
            mean_absolute_error(
                reg_target_raw,
                reg_prediction_raw,
            )
        )
        reg_mse = float(
            mean_squared_error(
                reg_target_raw,
                reg_prediction_raw,
            )
        )
        reg_rmse = float(np.sqrt(reg_mse))
        reg_r2 = float(
            r2_score(reg_target_raw, reg_prediction_raw)
        )

        return {
            # 单任务损失
            "cls_loss_only": cls_loss_only,
            "reg_loss_scaled": reg_loss_scaled,

            # 分类指标
            "cls_accuracy": float(
                accuracy_score(class_labels, cls_predictions)
            ),
            "cls_precision": float(
                precision_score(
                    class_labels,
                    cls_predictions,
                    zero_division=0,
                )
            ),
            "cls_sensitivity": float(sensitivity),
            "cls_specificity": float(specificity),
            "cls_f1": float(
                f1_score(
                    class_labels,
                    cls_predictions,
                    zero_division=0,
                )
            ),
            "cls_mcc": float(
                matthews_corrcoef(
                    class_labels,
                    cls_predictions,
                )
            ),
            "cls_auc": auc,
            "cls_auprc": auprc,
            "cls_tp": int(tp),
            "cls_tn": int(tn),
            "cls_fp": int(fp),
            "cls_fn": int(fn),

            # 回归指标
            "reg_mae": reg_mae,
            "reg_mse": reg_mse,
            "reg_rmse": reg_rmse,
            "reg_r2": reg_r2,
            "reg_pearson_r": safe_pearson(
                reg_prediction_raw,
                reg_target_raw,
            ),
            "reg_spearman_rho": safe_spearman(
                reg_prediction_raw,
                reg_target_raw,
            ),
        }

    return compute_metrics


# ============================================================
# 8. 模型
# ============================================================

class MultiTaskAdvancedESM(nn.Module):
    """统一支持四种多任务损失框架。"""

    def __init__(
        self,
        esm_model,
        mode: str,
        loss_framework: str,
        hidden_dim: int,
        phys_dim: int = 5,
        weighted_cls_weight: float = 1.0,
        weighted_reg_weight: float = 0.5,
        gradnorm_alpha: float = 1.5,
        gradnorm_lambda: float = 1.0,
    ):
        super().__init__()

        self.esm = esm_model.esm
        self.mode = mode
        self.loss_framework = normalize_framework_name(
            loss_framework
        )
        self.phys_dim = phys_dim

        if weighted_cls_weight <= 0 or weighted_reg_weight <= 0:
            raise ValueError("WeightedSum 的任务权重必须大于 0。")

        self.weighted_cls_weight = float(weighted_cls_weight)
        self.weighted_reg_weight = float(weighted_reg_weight)
        self.gradnorm_alpha = float(gradnorm_alpha)
        self.gradnorm_lambda = float(gradnorm_lambda)

        # Uncertainty Weighting 的可学习 log variance。
        self.log_var_cls = nn.Parameter(
            torch.tensor(
                [UNCERTAINTY_INIT_LOG_VAR_CLS],
                dtype=torch.float32,
            ),
            requires_grad=(self.loss_framework == "Uncertainty"),
        )
        self.log_var_reg = nn.Parameter(
            torch.tensor(
                [UNCERTAINTY_INIT_LOG_VAR_REG],
                dtype=torch.float32,
            ),
            requires_grad=(self.loss_framework == "Uncertainty"),
        )

        # GradNorm 原始任务权重。
        # softplus 后归一化，使两个任务权重始终为正且总和为 2。
        self.gradnorm_raw_weights = nn.Parameter(
            torch.zeros(2, dtype=torch.float32),
            requires_grad=(self.loss_framework == "GradNorm"),
        )

        # 第一个训练 batch 的任务损失，作为 GradNorm 相对训练速度基准。
        self.register_buffer(
            "gradnorm_initial_losses",
            torch.full((2,), float("nan"), dtype=torch.float32),
        )

        # CNN 分支
        if mode in {"Full", "Full+Phys", "B"}:
            self.conv3 = nn.Conv1d(
                hidden_dim,
                128,
                kernel_size=3,
                padding=1,
            )
            self.conv5 = nn.Conv1d(
                hidden_dim,
                128,
                kernel_size=5,
                padding=2,
            )
            self.conv7 = nn.Conv1d(
                hidden_dim,
                128,
                kernel_size=7,
                padding=3,
            )

        # Attention Pooling 分支
        if mode in {"Full", "Full+Phys", "C"}:
            self.attention_query = nn.Linear(hidden_dim, 1)

        if mode == "Full+Phys":
            combined_dim = hidden_dim + 128 * 3 + phys_dim
        elif mode in {"Full", "B"}:
            combined_dim = hidden_dim + 128 * 3
        elif mode in {"A", "C"}:
            combined_dim = hidden_dim
        else:
            raise ValueError(
                f"未知 ABLATION_MODE：{mode}。"
                "可选：A、B、C、Full、Full+Phys。"
            )

        if mode in {"Full", "Full+Phys", "B"}:
            self.fusion_norm = nn.LayerNorm(combined_dim)

        self.classification_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    @staticmethod
    def _mean_pooling(
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(
            dtype=last_hidden_state.dtype
        )
        numerator = torch.sum(
            last_hidden_state * mask,
            dim=1,
        )
        denominator = torch.clamp(
            mask.sum(dim=1),
            min=1e-9,
        )
        return numerator / denominator

    def _attention_pooling(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attention_scores = self.attention_query(
            last_hidden_state
        )
        attention_scores = attention_scores.masked_fill(
            attention_mask.unsqueeze(-1) == 0,
            torch.finfo(last_hidden_state.dtype).min,
        )
        attention_weights = F.softmax(
            attention_scores,
            dim=1,
        )
        return torch.sum(
            last_hidden_state * attention_weights,
            dim=1,
        )

    def _cnn_pooling(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_mask = attention_mask.unsqueeze(-1).to(
            dtype=last_hidden_state.dtype
        )
        hidden_masked = last_hidden_state * hidden_mask
        convolution_input = hidden_masked.transpose(1, 2)

        conv3_output = F.relu(self.conv3(convolution_input))
        conv5_output = F.relu(self.conv5(convolution_input))
        conv7_output = F.relu(self.conv7(convolution_input))

        padding_mask = (attention_mask == 0).unsqueeze(1)
        minimum_value = torch.finfo(conv3_output.dtype).min

        conv3_output = conv3_output.masked_fill(
            padding_mask,
            minimum_value,
        )
        conv5_output = conv5_output.masked_fill(
            padding_mask,
            minimum_value,
        )
        conv7_output = conv7_output.masked_fill(
            padding_mask,
            minimum_value,
        )

        pooled3 = torch.max(conv3_output, dim=2).values
        pooled5 = torch.max(conv5_output, dim=2).values
        pooled7 = torch.max(conv7_output, dim=2).values

        return pooled3, pooled5, pooled7

    def extract_shared_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        esm_output = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )

        hidden_state = esm_output.last_hidden_state
        mean_pooled = self._mean_pooling(
            hidden_state,
            attention_mask,
        )

        if self.mode == "A":
            merged_features = mean_pooled

        elif self.mode == "C":
            merged_features = self._attention_pooling(
                hidden_state,
                attention_mask,
            )

        elif self.mode == "B":
            pooled3, pooled5, pooled7 = self._cnn_pooling(
                hidden_state,
                attention_mask,
            )
            merged_features = torch.cat(
                [mean_pooled, pooled3, pooled5, pooled7],
                dim=-1,
            )
            merged_features = self.fusion_norm(
                merged_features
            )

        elif self.mode == "Full":
            attention_pooled = self._attention_pooling(
                hidden_state,
                attention_mask,
            )
            pooled3, pooled5, pooled7 = self._cnn_pooling(
                hidden_state,
                attention_mask,
            )
            merged_features = torch.cat(
                [
                    attention_pooled,
                    pooled3,
                    pooled5,
                    pooled7,
                ],
                dim=-1,
            )
            merged_features = self.fusion_norm(
                merged_features
            )

        elif self.mode == "Full+Phys":
            if phys_features is None:
                raise ValueError(
                    "Full+Phys 模式必须提供 phys_features。"
                )

            attention_pooled = self._attention_pooling(
                hidden_state,
                attention_mask,
            )
            pooled3, pooled5, pooled7 = self._cnn_pooling(
                hidden_state,
                attention_mask,
            )
            phys_features = phys_features.to(
                dtype=hidden_state.dtype
            )

            merged_features = torch.cat(
                [
                    attention_pooled,
                    pooled3,
                    pooled5,
                    pooled7,
                    phys_features,
                ],
                dim=-1,
            )
            merged_features = self.fusion_norm(
                merged_features
            )

        else:
            raise RuntimeError(
                f"未处理的 ABLATION_MODE：{self.mode}"
            )

        return merged_features

    def get_gradnorm_weights(self) -> torch.Tensor:
        positive_weights = (
            F.softplus(self.gradnorm_raw_weights)
            + GRADNORM_EPS
        )
        return 2.0 * positive_weights / positive_weights.sum()

    def _weighted_sum_loss(
        self,
        cls_loss: torch.Tensor,
        reg_loss: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.weighted_cls_weight * cls_loss
            + self.weighted_reg_weight * reg_loss
        )

    @staticmethod
    def _equal_weight_loss(
        cls_loss: torch.Tensor,
        reg_loss: torch.Tensor,
    ) -> torch.Tensor:
        return cls_loss + reg_loss

    def _uncertainty_loss(
        self,
        cls_loss: torch.Tensor,
        reg_loss: torch.Tensor,
    ) -> torch.Tensor:
        # s = log(sigma^2)。限制范围可以降低数值溢出风险。
        cls_log_var = torch.clamp(
            self.log_var_cls,
            min=UNCERTAINTY_LOG_VAR_MIN,
            max=UNCERTAINTY_LOG_VAR_MAX,
        )
        reg_log_var = torch.clamp(
            self.log_var_reg,
            min=UNCERTAINTY_LOG_VAR_MIN,
            max=UNCERTAINTY_LOG_VAR_MAX,
        )

        classification_term = (
            torch.exp(-cls_log_var) * cls_loss
            + cls_log_var
        )
        regression_term = (
            0.5 * torch.exp(-reg_log_var) * reg_loss
            + 0.5 * reg_log_var
        )

        return (
            classification_term + regression_term
        ).squeeze()

    def _gradnorm_loss(
        self,
        cls_loss: torch.Tensor,
        reg_loss: torch.Tensor,
        shared_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        GradNorm 的 Trainer 兼容实现。

        共享网络参数仅由加权任务损失更新；任务权重仅由 GradNorm
        平衡项更新。梯度范数在两个任务头的共享输入表示上计算。
        """
        task_losses = torch.stack([cls_loss, reg_loss])
        task_weights = self.get_gradnorm_weights()

        # 评估阶段处于 no_grad，不能计算 GradNorm 平衡项。
        # 此时使用当前动态权重计算验证/测试联合损失。
        if not self.training or not torch.is_grad_enabled():
            return torch.sum(
                task_weights.detach() * task_losses
            )

        if torch.isnan(self.gradnorm_initial_losses).any():
            with torch.no_grad():
                self.gradnorm_initial_losses.copy_(
                    task_losses.detach()
                    .float()
                    .clamp_min(GRADNORM_EPS)
                )

        cls_feature_grad = torch.autograd.grad(
            cls_loss,
            shared_features,
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )[0]
        reg_feature_grad = torch.autograd.grad(
            reg_loss,
            shared_features,
            retain_graph=True,
            create_graph=False,
            allow_unused=False,
        )[0]

        # detach 基础任务梯度，使 GradNorm 平衡项只更新任务权重。
        base_gradient_norms = torch.stack(
            [
                torch.linalg.vector_norm(
                    cls_feature_grad.detach().float()
                ),
                torch.linalg.vector_norm(
                    reg_feature_grad.detach().float()
                ),
            ]
        ).clamp_min(GRADNORM_EPS)

        weighted_gradient_norms = (
            task_weights * base_gradient_norms
        )

        with torch.no_grad():
            loss_ratios = (
                task_losses.detach().float()
                / self.gradnorm_initial_losses.clamp_min(
                    GRADNORM_EPS
                )
            )
            inverse_training_rates = (
                loss_ratios
                / loss_ratios.mean().clamp_min(GRADNORM_EPS)
            )
            target_gradient_norms = (
                weighted_gradient_norms.detach().mean()
                * inverse_training_rates.pow(
                    self.gradnorm_alpha
                )
            )

        gradnorm_balance_loss = F.l1_loss(
            weighted_gradient_norms,
            target_gradient_norms,
            reduction="sum",
        )

        # detach 权重，保证任务损失本身不直接更新任务权重。
        network_task_loss = torch.sum(
            task_weights.detach() * task_losses
        )

        return (
            network_task_loss
            + self.gradnorm_lambda * gradnorm_balance_loss
        )

    def combine_task_losses(
        self,
        cls_loss: torch.Tensor,
        reg_loss: torch.Tensor,
        shared_features: torch.Tensor,
    ) -> torch.Tensor:
        if self.loss_framework == "WeightedSum":
            return self._weighted_sum_loss(
                cls_loss,
                reg_loss,
            )

        if self.loss_framework == "EqualWeight":
            return self._equal_weight_loss(
                cls_loss,
                reg_loss,
            )

        if self.loss_framework == "Uncertainty":
            return self._uncertainty_loss(
                cls_loss,
                reg_loss,
            )

        if self.loss_framework == "GradNorm":
            return self._gradnorm_loss(
                cls_loss,
                reg_loss,
                shared_features,
            )

        raise RuntimeError(
            f"未处理的 LOSS_FRAMEWORK：{self.loss_framework}"
        )

    def get_task_weight_state(self) -> Dict[str, float]:
        """返回当前多任务权重，便于日志、绘图和 JSON 保存。"""
        if self.loss_framework == "WeightedSum":
            return {
                "classification_effective_weight": (
                    self.weighted_cls_weight
                ),
                "regression_effective_weight": (
                    self.weighted_reg_weight
                ),
            }

        if self.loss_framework == "EqualWeight":
            return {
                "classification_effective_weight": 1.0,
                "regression_effective_weight": 1.0,
            }

        if self.loss_framework == "Uncertainty":
            cls_log_var = float(
                torch.clamp(
                    self.log_var_cls.detach(),
                    UNCERTAINTY_LOG_VAR_MIN,
                    UNCERTAINTY_LOG_VAR_MAX,
                )
                .cpu()
                .item()
            )
            reg_log_var = float(
                torch.clamp(
                    self.log_var_reg.detach(),
                    UNCERTAINTY_LOG_VAR_MIN,
                    UNCERTAINTY_LOG_VAR_MAX,
                )
                .cpu()
                .item()
            )
            return {
                "log_var_cls": cls_log_var,
                "log_var_reg": reg_log_var,
                "sigma_cls": float(
                    np.exp(0.5 * cls_log_var)
                ),
                "sigma_reg": float(
                    np.exp(0.5 * reg_log_var)
                ),
                "classification_effective_weight": float(
                    np.exp(-cls_log_var)
                ),
                "regression_effective_weight": float(
                    0.5 * np.exp(-reg_log_var)
                ),
            }

        if self.loss_framework == "GradNorm":
            task_weights = (
                self.get_gradnorm_weights()
                .detach()
                .cpu()
                .numpy()
            )
            initial_losses = (
                self.gradnorm_initial_losses.detach()
                .cpu()
                .numpy()
            )
            return {
                "classification_effective_weight": float(
                    task_weights[0]
                ),
                "regression_effective_weight": float(
                    task_weights[1]
                ),
                "gradnorm_alpha": self.gradnorm_alpha,
                "gradnorm_lambda": self.gradnorm_lambda,
                "initial_cls_loss": (
                    None
                    if np.isnan(initial_losses[0])
                    else float(initial_losses[0])
                ),
                "initial_reg_loss": (
                    None
                    if np.isnan(initial_losses[1])
                    else float(initial_losses[1])
                ),
            }

        return {}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.Tensor] = None,
        reg_labels: Optional[torch.Tensor] = None,
    ) -> MultiTaskOutput:
        shared_features = self.extract_shared_features(
            input_ids=input_ids,
            attention_mask=attention_mask,
            phys_features=phys_features,
        )

        cls_logits = self.classification_head(
            shared_features
        )
        reg_logits = self.regression_head(
            shared_features
        )

        total_loss = None

        if class_labels is not None and reg_labels is not None:
            cls_loss = F.cross_entropy(
                cls_logits,
                class_labels.long(),
            )
            reg_loss = F.mse_loss(
                reg_logits.squeeze(-1),
                reg_labels.float(),
            )

            total_loss = self.combine_task_losses(
                cls_loss=cls_loss,
                reg_loss=reg_loss,
                shared_features=shared_features,
            )

        return MultiTaskOutput(
            loss=total_loss,
            logits=(cls_logits, reg_logits),
            hidden_states=None,
            attentions=None,
        )


# ============================================================
# 9. 日志回调和绘图
# ============================================================

class MultiTaskLoggingCallback(TrainerCallback):
    def on_evaluate(
        self,
        args,
        state,
        control,
        metrics=None,
        **kwargs,
    ):
        if not metrics:
            return

        logger.info(
            (
                "Epoch %.2f | JointLoss %.6f | "
                "ClsLoss %.6f | AUC %.4f | MCC %.4f | F1 %.4f | "
                "RegLossScaled %.6f | MAE %.4f | RMSE %.4f | "
                "R2 %.4f | Pearson %.4f"
            ),
            float(metrics.get("epoch", 0.0)),
            float(metrics.get("eval_loss", 0.0)),
            float(metrics.get("eval_cls_loss_only", 0.0)),
            float(metrics.get("eval_cls_auc", 0.0)),
            float(metrics.get("eval_cls_mcc", 0.0)),
            float(metrics.get("eval_cls_f1", 0.0)),
            float(metrics.get("eval_reg_loss_scaled", 0.0)),
            float(metrics.get("eval_reg_mae", 0.0)),
            float(metrics.get("eval_reg_rmse", 0.0)),
            float(metrics.get("eval_reg_r2", 0.0)),
            float(metrics.get("eval_reg_pearson_r", 0.0)),
        )


class TaskWeightHistoryCallback(TrainerCallback):
    def __init__(self, framework: str):
        self.framework = framework
        self.history = []

    @staticmethod
    def unwrap_model(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    def on_evaluate(
        self,
        args,
        state,
        control,
        model=None,
        metrics=None,
        **kwargs,
    ):
        if model is None:
            return

        model = self.unwrap_model(model)
        if not hasattr(model, "get_task_weight_state"):
            return

        weight_state = model.get_task_weight_state()
        record = {
            "epoch": float(state.epoch or 0.0),
            "global_step": int(state.global_step),
            **weight_state,
        }
        self.history.append(record)

        logger.info(
            "Framework=%s | TaskWeightState=%s",
            self.framework,
            json.dumps(weight_state, ensure_ascii=False),
        )

    def save(self, output_dir: str) -> None:
        if not self.history:
            logger.warning("没有任务权重历史，跳过保存。")
            return

        history_path = os.path.join(
            output_dir,
            "task_weight_history.json",
        )
        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(
                self.history,
                file,
                indent=4,
                ensure_ascii=False,
            )

        epochs = [record["epoch"] for record in self.history]
        cls_weights = [
            record["classification_effective_weight"]
            for record in self.history
        ]
        reg_weights = [
            record["regression_effective_weight"]
            for record in self.history
        ]

        plt.figure(figsize=(10, 6))
        plt.plot(
            epochs,
            cls_weights,
            marker="o",
            linewidth=2,
            label="Classification weight",
        )
        plt.plot(
            epochs,
            reg_weights,
            marker="s",
            linewidth=2,
            label="Regression weight",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Effective task weight")
        plt.title(f"Task Weight Evolution - {self.framework}")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()

        figure_path = os.path.join(
            output_dir,
            "task_weight_evolution.png",
        )
        plt.savefig(figure_path, dpi=300)
        plt.close()

        logger.info("任务权重历史已保存：%s", history_path)
        logger.info("任务权重曲线已保存：%s", figure_path)


def save_loss_plot(
    log_history: list,
    output_dir: str,
    mode: str,
    framework: str,
) -> None:
    train_records = [
        record
        for record in log_history
        if "loss" in record and "eval_loss" not in record
    ]
    eval_records = [
        record
        for record in log_history
        if "eval_loss" in record
    ]

    train_losses = [
        record["loss"] for record in train_records
    ]
    train_epochs = [
        record.get("epoch", 0.0)
        for record in train_records
    ]
    eval_losses = [
        record["eval_loss"] for record in eval_records
    ]
    eval_epochs = [
        record.get("epoch", 0.0)
        for record in eval_records
    ]

    if not eval_losses:
        logger.warning("没有 eval_loss，跳过损失曲线。")
        return

    best_index = int(np.argmin(eval_losses))
    best_epoch = eval_epochs[best_index]
    best_loss = eval_losses[best_index]

    plt.figure(figsize=(12, 7))

    if train_losses:
        plt.plot(
            train_epochs,
            train_losses,
            linewidth=2.5,
            label="Train joint loss",
        )

    plt.plot(
        eval_epochs,
        eval_losses,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Validation joint loss",
    )
    plt.axvline(
        x=best_epoch,
        linestyle="--",
        linewidth=2,
        label=f"Best epoch {best_epoch:.2f}",
    )
    plt.annotate(
        f"Min validation loss: {best_loss:.4f}",
        xy=(best_epoch, best_loss),
        xytext=(best_epoch + 0.5, best_loss + 0.05),
        arrowprops={
            "facecolor": "black",
            "shrink": 0.05,
            "width": 1,
            "headwidth": 5,
        },
    )
    plt.title(
        f"[{mode}] MT-ESM Training - {framework}",
        fontsize=16,
        fontweight="bold",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Joint loss")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    figure_path = os.path.join(
        output_dir,
        "multitask_loss_curve.png",
    )
    plt.savefig(figure_path, dpi=300)
    plt.close()
    logger.info("损失曲线已保存：%s", figure_path)


# ============================================================
# 10. TrainingArguments 版本兼容
# ============================================================

def build_training_arguments(
    output_dir: str,
    cuda_available: bool,
) -> TrainingArguments:
    kwargs = {
        "output_dir": os.path.join(output_dir, "checkpoints"),
        "num_train_epochs": NUM_EPOCHS,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "per_device_eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),
        "logging_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": WARMUP_RATIO,
        "save_total_limit": SAVE_TOTAL_LIMIT,
        "report_to": "none",
        "fp16": cuda_available,
        "label_names": ["class_labels", "reg_labels"],
        "dataloader_num_workers": DATALOADER_NUM_WORKERS,
        "dataloader_pin_memory": cuda_available,
        "seed": RANDOM_SEED,
        "data_seed": RANDOM_SEED,
    }

    # Transformers 新版使用 eval_strategy，旧版使用 evaluation_strategy。
    signature = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in signature.parameters:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"

    return TrainingArguments(**kwargs)


# ============================================================
# 11. 保存工具
# ============================================================

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total_parameters, trainable_parameters


def json_safe(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    return value


# ============================================================
# 12. 主流程
# ============================================================

def run_main() -> None:
    args = parse_args()
    framework = normalize_framework_name(
        args.loss_framework
    )
    mode = args.ablation_mode

    output_dir = build_output_dir(
        output_root=args.output_root,
        mode=mode,
        framework=framework,
        run_name=args.run_name,
    )
    setup_logging(output_dir)
    set_seed(RANDOM_SEED)

    logger.info("=" * 72)
    logger.info("MT-ESM 统一多任务框架实验")
    logger.info("ABLATION_MODE：%s", mode)
    logger.info("LOSS_FRAMEWORK：%s", framework)
    logger.info("OUTPUT_DIR：%s", output_dir)
    logger.info("=" * 72)

    cuda_available = torch.cuda.is_available()
    logger.info("CUDA 是否可用：%s", cuda_available)
    if cuda_available:
        logger.info(
            "当前 GPU：%s",
            torch.cuda.get_device_name(0),
        )
    else:
        logger.warning(
            "未检测到 GPU，将使用 CPU，训练速度会明显下降。"
        )

    (
        train_df,
        val_df,
        test_df,
        reg_scaler,
        phys_scaler,
    ) = load_and_split_data(args.data_path, output_dir=output_dir)

    logger.info("正在加载 ESM tokenizer……")
    tokenizer = EsmTokenizer.from_pretrained(
        args.model_name
    )

    logger.info("正在加载 ESM2 权重……")
    base_model = EsmForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=["classifier"],
    )
    base_model = get_peft_model(
        base_model,
        lora_config,
    )

    model = MultiTaskAdvancedESM(
        esm_model=base_model,
        mode=mode,
        loss_framework=framework,
        hidden_dim=base_model.config.hidden_size,
        phys_dim=5,
        weighted_cls_weight=WEIGHTED_SUM_CLS_WEIGHT,
        weighted_reg_weight=WEIGHTED_SUM_REG_WEIGHT,
        gradnorm_alpha=GRADNORM_ALPHA,
        gradnorm_lambda=GRADNORM_LAMBDA,
    )

    device = torch.device(
        "cuda" if cuda_available else "cpu"
    )
    model.to(device)

    if hasattr(base_model, "print_trainable_parameters"):
        base_model.print_trainable_parameters()

    total_parameters, trainable_parameters = count_parameters(
        model
    )
    logger.info(
        "模型总参数=%d，可训练参数=%d，可训练比例=%.4f%%",
        total_parameters,
        trainable_parameters,
        100.0 * trainable_parameters / total_parameters,
    )
    logger.info(
        "初始任务权重状态：%s",
        json.dumps(
            model.get_task_weight_state(),
            ensure_ascii=False,
        ),
    )

    train_dataset = MultiTaskPeptideDataset(
        train_df,
        tokenizer,
        max_len=MAX_LEN,
    )
    val_dataset = MultiTaskPeptideDataset(
        val_df,
        tokenizer,
        max_len=MAX_LEN,
    )
    test_dataset = MultiTaskPeptideDataset(
        test_df,
        tokenizer,
        max_len=MAX_LEN,
    )

    training_args = build_training_arguments(
        output_dir=output_dir,
        cuda_available=cuda_available,
    )

    weight_history_callback = TaskWeightHistoryCallback(
        framework=framework
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=build_compute_metrics(reg_scaler),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=(
                    EARLY_STOPPING_PATIENCE
                )
            ),
            MultiTaskLoggingCallback(),
            weight_history_callback,
        ],
    )

    logger.info("开始训练……")
    trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )

    # load_best_model_at_end=True，因此此处 model 已恢复到最佳验证损失权重。
    save_loss_plot(
        trainer.state.log_history,
        output_dir,
        mode,
        framework,
    )
    weight_history_callback.save(output_dir)

    best_model_dir = os.path.join(
        output_dir,
        "best_model",
    )
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    logger.info("最佳模型已保存：%s", best_model_dir)

    logger.info("正在独立测试集上进行最终评估……")
    test_results = trainer.predict(test_dataset)

    print("\n" + "═" * 76)
    print(
        f"MT-ESM [{mode}] {framework} 最终测试报告"
    )
    print("═" * 76)

    print("\n【任务损失】")
    print(
        "➤ CLASSIFICATION LOSS : "
        f"{test_results.metrics.get('test_cls_loss_only', 0.0):.6f}"
    )
    print(
        "➤ REGRESSION LOSS     : "
        f"{test_results.metrics.get('test_reg_loss_scaled', 0.0):.6f}"
    )
    print(
        "➤ JOINT TEST LOSS     : "
        f"{test_results.metrics.get('test_loss', 0.0):.6f}"
    )

    print("\n【分类任务：是否自组装】")
    classification_metrics = [
        "cls_accuracy",
        "cls_precision",
        "cls_sensitivity",
        "cls_specificity",
        "cls_f1",
        "cls_mcc",
        "cls_auc",
        "cls_auprc",
    ]
    for metric_name in classification_metrics:
        value = test_results.metrics.get(
            "test_" + metric_name,
            0.0,
        )
        display_name = metric_name.replace(
            "cls_", ""
        ).upper()
        print(f"➤ {display_name:18}: {float(value):.4f}")

    print(
        "Confusion Matrix: "
        f"TP={test_results.metrics.get('test_cls_tp', 0)}, "
        f"TN={test_results.metrics.get('test_cls_tn', 0)}, "
        f"FP={test_results.metrics.get('test_cls_fp', 0)}, "
        f"FN={test_results.metrics.get('test_cls_fn', 0)}"
    )

    print("\n【回归任务：连续 Label 预测】")
    regression_metrics = [
        "reg_mae",
        "reg_mse",
        "reg_rmse",
        "reg_r2",
        "reg_pearson_r",
        "reg_spearman_rho",
    ]
    for metric_name in regression_metrics:
        value = test_results.metrics.get(
            "test_" + metric_name,
            0.0,
        )
        display_name = metric_name.replace(
            "reg_", ""
        ).upper()
        print(f"➤ {display_name:18}: {float(value):.4f}")

    final_weight_state = model.get_task_weight_state()
    print("\n【最终任务权重状态】")
    for key, value in final_weight_state.items():
        if value is None:
            print(f"➤ {key:32}: None")
        elif isinstance(value, (int, float)):
            print(f"➤ {key:32}: {float(value):.6f}")
        else:
            print(f"➤ {key:32}: {value}")
    print("═" * 76)

    # 保存测试集预测结果。
    cls_logits, reg_logits = test_results.predictions
    cls_probabilities = (
        torch.softmax(
            torch.as_tensor(
                cls_logits,
                dtype=torch.float32,
            ),
            dim=1,
        )[:, 1]
        .cpu()
        .numpy()
    )
    cls_predictions = np.argmax(cls_logits, axis=1)

    reg_prediction_scaled = np.asarray(
        reg_logits
    ).reshape(-1)
    reg_prediction_raw = reg_scaler.inverse_transform(
        reg_prediction_scaled.reshape(-1, 1)
    ).reshape(-1)

    prediction_df = test_df.copy()
    prediction_df["pred_class"] = cls_predictions
    prediction_df["pred_class_prob"] = cls_probabilities
    prediction_df["pred_reg_label"] = reg_prediction_raw
    prediction_df["reg_error"] = (
        prediction_df["pred_reg_label"]
        - prediction_df["reg_label_raw"]
    )
    prediction_df["reg_abs_error"] = np.abs(
        prediction_df["reg_error"]
    )

    prediction_path = os.path.join(
        output_dir,
        "test_predictions.csv",
    )
    prediction_df.to_csv(
        prediction_path,
        index=False,
    )
    logger.info("测试集预测结果已保存：%s", prediction_path)

    scaler_info = {
        "reg_scaler_mean": reg_scaler.mean_.tolist(),
        "reg_scaler_scale": reg_scaler.scale_.tolist(),
        "phys_scaler_mean": phys_scaler.mean_.tolist(),
        "phys_scaler_scale": phys_scaler.scale_.tolist(),
    }
    with open(
        os.path.join(output_dir, "scaler_info.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            scaler_info,
            file,
            indent=4,
            ensure_ascii=False,
        )

    metrics_json = {
        key: json_safe(value)
        for key, value in test_results.metrics.items()
    }

    experiment_info = {
        "task_type": "multitask_classification_regression",
        "loss_framework": framework,
        "ablation_mode": mode,
        "date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "model_path": args.model_name,
        "data_path": args.data_path,
        "output_dir": output_dir,
        "class_threshold": CLASS_THRESHOLD,
        "use_balanced_sampling": USE_BALANCED_SAMPLING,
        "num_each_class": NUM_EACH_CLASS,
        "random_seed": RANDOM_SEED,
        "max_len": MAX_LEN,
        "num_epochs": NUM_EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "weighted_sum_cls_weight": (
            WEIGHTED_SUM_CLS_WEIGHT
        ),
        "weighted_sum_reg_weight": (
            WEIGHTED_SUM_REG_WEIGHT
        ),
        "uncertainty_init_log_var_cls": (
            UNCERTAINTY_INIT_LOG_VAR_CLS
        ),
        "uncertainty_init_log_var_reg": (
            UNCERTAINTY_INIT_LOG_VAR_REG
        ),
        "gradnorm_alpha": GRADNORM_ALPHA,
        "gradnorm_lambda": GRADNORM_LAMBDA,
        "gradnorm_reference": "shared_feature_tensor",
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "lora_target_modules": LORA_TARGET_MODULES,
        "final_task_weight_state": final_weight_state,
        "best_model_checkpoint": (
            trainer.state.best_model_checkpoint
        ),
        "best_metric": trainer.state.best_metric,
        "metrics": metrics_json,
    }

    experiment_info_path = os.path.join(
        output_dir,
        "experiment_info.json",
    )
    with open(
        experiment_info_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_info,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "实验信息已保存：%s",
        experiment_info_path,
    )
    logger.info("全部流程完成。")


if __name__ == "__main__":
    run_main()
