# -*- coding: utf-8 -*-
"""
自组装肽二分类：ESM2 + LoRA + 多尺度 CNN + Attention Pooling + PhysChem + EDL

核心变化：
1. 分类头输出 raw evidence scores，不再直接解释为 Softmax logits。
2. evidence = softplus(raw_output)，alpha = evidence + 1。
3. probability = alpha / sum(alpha)。
4. uncertainty = K / sum(alpha)，二分类 K=2。
5. 使用 EDL MSE + Dirichlet variance + annealed KL 训练。
6. 保存 evidence、alpha、probability、total evidence 和 uncertainty。
7. 增加 ECE、Brier、NLL、错误检测 AUROC 等指标。
8. 修正理化特征数据泄漏、Padding 池化、max_length 和完整模型保存。
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import random
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from tqdm import tqdm
from transformers import (
    EarlyStoppingCallback,
    EsmForSequenceClassification,
    EsmTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput


# ============================================================
# 1. 实验配置
# ============================================================

# 深度学习消融：A / B / C / Full / Full+Phys
# 传统基线：RF / SVM
ABLATION_MODE = "Full+Phys"

# balanced_4000_ablation：正负各最多2000，7:2:1分层划分
# official_t4000：官方开发集 + 独立T4000测试集
DATA_PROTOCOL = "official_t4000"

MODEL_NAME = "models/esm2_8m"
DATA_PATH = "local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv"

OFFICIAL_TRAIN_PATH = "local/input/esm2/official_t4000_train.csv"
OFFICIAL_TEST_PATH = "local/input/esm2/official_t4000_test.csv"
OFFICIAL_VAL_SIZE = 0.10

CLASS_THRESHOLD = 1.5
NUM_EACH_CLASS = 2000
RANDOM_STATE = 42

# hidden_states[0]通常是Embedding；hidden_states[2]通常是第2个Transformer层。
LAYER_INDEX = 2
MAX_SEQ_LEN = 64

TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 8
NUM_TRAIN_EPOCHS = 150
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
EARLY_STOPPING_PATIENCE = 5

# EDL设置
EDL_ANNEALING_EPOCHS = 10
EDL_KL_MAX_WEIGHT = 1.0
USE_CLASS_WEIGHTS = False
ECE_NUM_BINS = 15

REPRESENTATION_SPACE = "mean"

OUTPUT_DIR = os.path.abspath(
    f"local/legacy/edl_classification/{DATA_PROTOCOL}/version_{ABLATION_MODE}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, "training.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
PHYS_COLUMN_NAMES = [
    "phys_mw",
    "phys_aromaticity",
    "phys_instability",
    "phys_gravy",
    "phys_pi",
]


# ============================================================
# 2. 通用函数
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def clean_sequence(sequence: str) -> str:
    sequence = str(sequence).upper().strip()
    return "".join(aa for aa in sequence if aa in VALID_AA)


def json_safe_dict(data: Dict) -> Dict:
    result = {}
    for key, value in data.items():
        if isinstance(value, np.integer):
            result[key] = int(value)
        elif isinstance(value, np.floating):
            result[key] = float(value)
        elif isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().tolist()
        else:
            result[key] = value
    return result


# ============================================================
# 3. 数据读取与理化特征
# ============================================================

def prepare_dataframe(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件不存在：{path}")

    df = pd.read_csv(path).rename(
        columns={"Feature": "sequence", "Label": "raw_label"}
    )

    required = {"sequence", "raw_label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"数据缺少必要列：{sorted(missing)}")

    df = df.dropna(subset=["sequence", "raw_label"]).copy()
    df["sequence"] = df["sequence"].map(clean_sequence)
    df["raw_label"] = pd.to_numeric(df["raw_label"], errors="coerce")
    df = df.dropna(subset=["raw_label"])
    df = df[df["sequence"].str.len() > 0].copy()

    df["label"] = (df["raw_label"] > CLASS_THRESHOLD).astype(int)
    df = df.reset_index(drop=True)
    df["sample_id"] = np.arange(len(df))
    return df


def extract_physchem_features(sequence: str) -> List[float]:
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
        logger.warning("理化特征提取失败：sequence=%s, error=%s", sequence, exc)
        return [0.0] * 5


def add_raw_physchem_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    matrix = np.asarray(
        [extract_physchem_features(sequence) for sequence in df["sequence"]],
        dtype=np.float32,
    )
    for index, column in enumerate(PHYS_COLUMN_NAMES):
        df[column] = matrix[:, index]
    return df


def fit_and_apply_physchem_scaler(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """只在训练集上fit，避免验证/测试信息泄漏。"""
    train_df = add_raw_physchem_columns(train_df)
    val_df = add_raw_physchem_columns(val_df)
    test_df = add_raw_physchem_columns(test_df)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[PHYS_COLUMN_NAMES].to_numpy())
    val_scaled = scaler.transform(val_df[PHYS_COLUMN_NAMES].to_numpy())
    test_scaled = scaler.transform(test_df[PHYS_COLUMN_NAMES].to_numpy())

    train_df["phys_features"] = list(train_scaled.astype(np.float32))
    val_df["phys_features"] = list(val_scaled.astype(np.float32))
    test_df["phys_features"] = list(test_scaled.astype(np.float32))

    with open(os.path.join(OUTPUT_DIR, "physchem_scaler.pkl"), "wb") as file:
        pickle.dump(scaler, file)

    return train_df, val_df, test_df, scaler


# ============================================================
# 4. 数据协议
# ============================================================

def split_balanced_4000(
    dataframe: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    positive = dataframe[dataframe["label"] == 1]
    negative = dataframe[dataframe["label"] == 0]
    n = min(len(positive), len(negative), NUM_EACH_CLASS)
    if n == 0:
        raise ValueError("至少一个类别没有样本，无法平衡采样。")

    positive_sampled = positive.sample(n=n, random_state=RANDOM_STATE)
    negative_sampled = negative.sample(n=n, random_state=RANDOM_STATE)
    balanced = pd.concat([positive_sampled, negative_sampled], ignore_index=True)
    balanced = balanced.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    train_val_df, test_df = train_test_split(
        balanced,
        test_size=0.10,
        random_state=RANDOM_STATE,
        stratify=balanced["label"],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2222,
        random_state=RANDOM_STATE,
        stratify=train_val_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def split_official_t4000() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    development_df = prepare_dataframe(OFFICIAL_TRAIN_PATH)
    test_df = prepare_dataframe(OFFICIAL_TEST_PATH)
    train_df, val_df = train_test_split(
        development_df,
        test_size=OFFICIAL_VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=development_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def save_data_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    split_dir = os.path.join(OUTPUT_DIR, "data_splits")
    os.makedirs(split_dir, exist_ok=True)
    columns = ["sample_id", "sequence", "raw_label", "label", *PHYS_COLUMN_NAMES]
    columns = [column for column in columns if column in train_df.columns]
    train_df[columns].to_csv(os.path.join(split_dir, "train_split.csv"), index=False)
    val_df[columns].to_csv(os.path.join(split_dir, "val_split.csv"), index=False)
    test_df[columns].to_csv(os.path.join(split_dir, "test_split.csv"), index=False)


def log_split_statistics(name: str, dataframe: pd.DataFrame) -> None:
    total = len(dataframe)
    positives = int(dataframe["label"].sum())
    negatives = int((dataframe["label"] == 0).sum())
    logger.info(
        "%s: total=%d, positive=%d, negative=%d, positive_ratio=%.4f, AP_mean=%.4f, AP_std=%.4f",
        name,
        total,
        positives,
        negatives,
        positives / total if total else 0.0,
        dataframe["raw_label"].mean(),
        dataframe["raw_label"].std(),
    )


def load_and_split_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    logger.info("当前数据协议：%s", DATA_PROTOCOL)
    if DATA_PROTOCOL == "balanced_4000_ablation":
        dataframe = prepare_dataframe(DATA_PATH)
        train_df, val_df, test_df = split_balanced_4000(dataframe)
    elif DATA_PROTOCOL == "official_t4000":
        train_df, val_df, test_df = split_official_t4000()
    else:
        raise ValueError("DATA_PROTOCOL必须是balanced_4000_ablation或official_t4000。")

    train_df, val_df, test_df, scaler = fit_and_apply_physchem_scaler(
        train_df, val_df, test_df
    )
    save_data_splits(train_df, val_df, test_df)
    log_split_statistics("TRAIN", train_df)
    log_split_statistics("VALIDATION", val_df)
    log_split_statistics("TEST", test_df)

    train_sequences = set(train_df["sequence"])
    val_sequences = set(val_df["sequence"])
    test_sequences = set(test_df["sequence"])
    logger.info(
        "sequence overlap: train-val=%d, train-test=%d, val-test=%d",
        len(train_sequences & val_sequences),
        len(train_sequences & test_sequences),
        len(val_sequences & test_sequences),
    )
    return train_df, val_df, test_df, scaler


# ============================================================
# 5. Dataset
# ============================================================

class PeptideDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe: pd.DataFrame, tokenizer: EsmTokenizer, max_len: int = MAX_SEQ_LEN):
        self.sequences = dataframe["sequence"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()
        self.phys_features = list(dataframe["phys_features"])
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
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
            "phys_features": torch.tensor(self.phys_features[index], dtype=torch.float32),
        }


# ============================================================
# 6. EDL核心
# ============================================================

def evidence_from_raw(raw_output: torch.Tensor) -> torch.Tensor:
    return F.softplus(raw_output)


def dirichlet_kl_divergence(alpha: torch.Tensor) -> torch.Tensor:
    """KL[Dir(alpha) || Dir(1)]，返回每条样本的KL。"""
    num_classes = alpha.size(1)
    beta = torch.ones((1, num_classes), dtype=alpha.dtype, device=alpha.device)
    sum_alpha = alpha.sum(dim=1, keepdim=True)
    sum_beta = beta.sum(dim=1, keepdim=True)

    log_normalizer_alpha = torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(
        dim=1, keepdim=True
    )
    log_normalizer_beta = torch.lgamma(sum_beta) - torch.lgamma(beta).sum(
        dim=1, keepdim=True
    )
    digamma_term = torch.digamma(alpha) - torch.digamma(sum_alpha)

    kl = (
        log_normalizer_alpha
        - log_normalizer_beta
        + ((alpha - beta) * digamma_term).sum(dim=1, keepdim=True)
    )
    return kl.squeeze(1)


def evidential_classification_loss(
    alpha: torch.Tensor,
    labels: torch.Tensor,
    kl_weight: float,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """EDL MSE误差 + Dirichlet方差 + 退火KL。"""
    num_classes = alpha.size(1)
    targets = F.one_hot(labels, num_classes=num_classes).to(alpha.dtype)
    strength = alpha.sum(dim=1, keepdim=True)
    probabilities = alpha / strength

    error_term = torch.sum((targets - probabilities) ** 2, dim=1)
    variance_term = torch.sum(
        alpha * (strength - alpha) / (strength.pow(2) * (strength + 1.0)),
        dim=1,
    )

    adjusted_alpha = targets + (1.0 - targets) * alpha
    kl_term = dirichlet_kl_divergence(adjusted_alpha)
    per_sample_loss = error_term + variance_term + float(kl_weight) * kl_term

    if class_weights is not None and class_weights.numel() > 0:
        per_sample_loss = per_sample_loss * class_weights[labels]

    return per_sample_loss.mean()


def edl_statistics_torch(raw_output: torch.Tensor) -> Dict[str, torch.Tensor]:
    evidence = evidence_from_raw(raw_output)
    alpha = evidence + 1.0
    strength = alpha.sum(dim=1, keepdim=True)
    probabilities = alpha / strength
    num_classes = alpha.size(1)
    uncertainty = (num_classes / strength).squeeze(1)
    predictive_entropy = -torch.sum(
        probabilities * torch.log(probabilities.clamp(min=1e-12)), dim=1
    )
    return {
        "evidence": evidence,
        "alpha": alpha,
        "strength": strength.squeeze(1),
        "probabilities": probabilities,
        "uncertainty": uncertainty,
        "predictive_entropy": predictive_entropy,
    }


# ============================================================
# 7. 评价指标
# ============================================================

def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    num_bins: int = ECE_NUM_BINS,
) -> float:
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0

    for index in range(num_bins):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]
        if index == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)
        count = int(in_bin.sum())
        if count == 0:
            continue
        bin_accuracy = correctness[in_bin].mean()
        bin_confidence = confidences[in_bin].mean()
        ece += (count / len(labels)) * abs(bin_accuracy - bin_confidence)
    return float(ece)


def compute_metrics(prediction) -> Dict[str, float]:
    labels = np.asarray(prediction.label_ids).reshape(-1).astype(int)
    raw_output = prediction.predictions
    if isinstance(raw_output, tuple):
        raw_output = raw_output[0]

    stats = edl_statistics_torch(torch.as_tensor(raw_output, dtype=torch.float32))
    probabilities = stats["probabilities"].cpu().numpy()
    uncertainties = stats["uncertainty"].cpu().numpy()
    evidence = stats["evidence"].cpu().numpy()
    strength = stats["strength"].cpu().numpy()

    predictions = probabilities.argmax(axis=1)
    positive_probabilities = probabilities[:, 1]
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0

    if len(np.unique(labels)) == 2:
        auc_value = roc_auc_score(labels, positive_probabilities)
        auprc_value = average_precision_score(labels, positive_probabilities)
    else:
        auc_value = float("nan")
        auprc_value = float("nan")

    correct_mask = predictions == labels
    wrong_mask = ~correct_mask
    correct_uncertainty = (
        float(uncertainties[correct_mask].mean()) if np.any(correct_mask) else float("nan")
    )
    wrong_uncertainty = (
        float(uncertainties[wrong_mask].mean()) if np.any(wrong_mask) else float("nan")
    )

    error_labels = wrong_mask.astype(int)
    error_detection_auc = (
        roc_auc_score(error_labels, uncertainties)
        if len(np.unique(error_labels)) == 2
        else float("nan")
    )

    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[labels]
    brier_score = np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    true_probabilities = probabilities[np.arange(len(labels)), labels]
    nll = -np.mean(np.log(np.clip(true_probabilities, 1e-12, 1.0)))
    ece = expected_calibration_error(probabilities, labels)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "sensitivity": sensitivity,
        "recall": recall_score(labels, predictions, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(labels, predictions, zero_division=0),
        "mcc": matthews_corrcoef(labels, predictions),
        "auc": auc_value,
        "auprc": auprc_value,
        "mean_uncertainty": float(uncertainties.mean()),
        "median_uncertainty": float(np.median(uncertainties)),
        "correct_uncertainty": correct_uncertainty,
        "wrong_uncertainty": wrong_uncertainty,
        "uncertainty_gap": (
            wrong_uncertainty - correct_uncertainty
            if np.isfinite(wrong_uncertainty) and np.isfinite(correct_uncertainty)
            else float("nan")
        ),
        "error_detection_auc": error_detection_auc,
        "mean_total_evidence": float((strength - probabilities.shape[1]).mean()),
        "mean_positive_evidence": float(evidence[:, 1].mean()),
        "ece": ece,
        "brier": float(brier_score),
        "nll": float(nll),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# 8. 回调
# ============================================================

class EDLAnnealingCallback(TrainerCallback):
    def __init__(self, annealing_epochs: int, maximum_weight: float):
        self.annealing_epochs = max(1, annealing_epochs)
        self.maximum_weight = maximum_weight

    @staticmethod
    def _unwrap_model(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        current_epoch = float(state.epoch) if state.epoch is not None else 0.0
        progress = min(1.0, (current_epoch + 1.0) / self.annealing_epochs)
        weight = self.maximum_weight * progress
        target_model = self._unwrap_model(model)
        if hasattr(target_model, "set_edl_kl_weight"):
            target_model.set_edl_kl_weight(weight)
        logger.info(
            "EDL KL annealing: epoch=%.2f, kl_weight=%.4f",
            current_epoch + 1.0,
            weight,
        )


class VisualLoggingCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        print(
            "\n"
            f"Epoch {metrics.get('epoch', 0.0):.2f} | "
            f"Loss={metrics.get('eval_loss', float('nan')):.4f} | "
            f"ACC={metrics.get('eval_accuracy', float('nan')):.4f} | "
            f"MCC={metrics.get('eval_mcc', float('nan')):.4f} | "
            f"AUC={metrics.get('eval_auc', float('nan')):.4f} | "
            f"AUPRC={metrics.get('eval_auprc', float('nan')):.4f}\n"
            f"Mean uncertainty={metrics.get('eval_mean_uncertainty', float('nan')):.4f} | "
            f"Correct uncertainty={metrics.get('eval_correct_uncertainty', float('nan')):.4f} | "
            f"Wrong uncertainty={metrics.get('eval_wrong_uncertainty', float('nan')):.4f} | "
            f"ECE={metrics.get('eval_ece', float('nan')):.4f}"
        )


def save_loss_plot(log_history: List[Dict]) -> None:
    train_loss = [item["loss"] for item in log_history if "loss" in item]
    train_epochs = [item["epoch"] for item in log_history if "loss" in item]
    eval_loss = [item["eval_loss"] for item in log_history if "eval_loss" in item]
    eval_epochs = [item["epoch"] for item in log_history if "eval_loss" in item]
    if not eval_loss:
        logger.warning("没有eval_loss，跳过绘图。")
        return

    best_index = int(np.argmin(eval_loss))
    best_epoch = eval_epochs[best_index]
    best_loss = eval_loss[best_index]

    plt.figure(figsize=(10, 6))
    if train_loss:
        plt.plot(train_epochs, train_loss, label="Train EDL Loss", linewidth=2)
    plt.plot(eval_epochs, eval_loss, label="Validation EDL Loss", marker="o", linewidth=2)
    plt.axvline(best_epoch, linestyle="--", label=f"Best epoch={best_epoch:.2f}")
    plt.scatter([best_epoch], [best_loss], zorder=3)
    plt.xlabel("Epoch")
    plt.ylabel("EDL loss")
    plt.title(f"[{ABLATION_MODE}] Evidential classification dynamics")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"loss_plot_EDL_{ABLATION_MODE}.png")
    plt.savefig(path, dpi=300)
    plt.close()


# ============================================================
# 9. EDL模型
# ============================================================

class AdvancedESMEDL(nn.Module):
    def __init__(
        self,
        esm_model,
        mode: str = ABLATION_MODE,
        hidden_dim: int = 320,
        num_labels: int = 2,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        valid_modes = {"A", "B", "C", "Full", "Full+Phys"}
        if mode not in valid_modes:
            raise ValueError(f"不支持的模式：{mode}，可选={sorted(valid_modes)}")

        self.esm = esm_model.esm
        self.mode = mode
        self.num_labels = num_labels
        self.phys_dim = 5
        self.layer_index = LAYER_INDEX
        self.edl_kl_weight = 0.0

        if class_weights is None:
            class_weights = torch.empty(0, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights.to(dtype=torch.float32))

        self.use_cnn = mode in {"B", "Full", "Full+Phys"}
        self.use_attention = mode in {"C", "Full", "Full+Phys"}

        if self.use_cnn:
            self.conv3 = nn.Conv1d(hidden_dim, 128, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(hidden_dim, 128, kernel_size=5, padding=2)
            self.conv7 = nn.Conv1d(hidden_dim, 128, kernel_size=7, padding=3)

        if self.use_attention:
            self.attention_query = nn.Linear(hidden_dim, 1)

        if mode == "Full+Phys":
            combined_dim = hidden_dim + 128 * 3 + self.phys_dim
        elif mode in {"Full", "B"}:
            combined_dim = hidden_dim + 128 * 3
        else:
            combined_dim = hidden_dim

        self.combined_dim = combined_dim
        self.fusion_norm = (
            nn.LayerNorm(combined_dim)
            if mode in {"B", "Full", "Full+Phys"}
            else nn.Identity()
        )

        # 输出2个raw evidence scores，而不是普通Softmax logits。
        self.evidence_head = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_labels),
        )

    def set_edl_kl_weight(self, weight: float) -> None:
        self.edl_kl_weight = float(weight)

    @staticmethod
    def _masked_mean_pool(hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        return (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def _attention_pool(self, hidden_state, attention_mask):
        scores = self.attention_query(hidden_state)
        scores = scores.masked_fill(
            attention_mask.unsqueeze(-1) == 0,
            torch.finfo(scores.dtype).min,
        )
        weights = F.softmax(scores, dim=1)
        pooled = torch.sum(hidden_state * weights, dim=1)
        return pooled, weights

    def _cnn_pool(self, hidden_state, attention_mask):
        valid_mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        x_conv = (hidden_state * valid_mask).transpose(1, 2)
        c3 = F.relu(self.conv3(x_conv))
        c5 = F.relu(self.conv5(x_conv))
        c7 = F.relu(self.conv7(x_conv))

        padding_mask = (attention_mask == 0).unsqueeze(1)
        minimum_value = torch.finfo(c3.dtype).min
        c3 = c3.masked_fill(padding_mask, minimum_value)
        c5 = c5.masked_fill(padding_mask, minimum_value)
        c7 = c7.masked_fill(padding_mask, minimum_value)

        p3 = torch.max(c3, dim=2).values
        p5 = torch.max(c5, dim=2).values
        p7 = torch.max(c7, dim=2).values
        return p3, p5, p7

    def forward(
        self,
        input_ids,
        attention_mask,
        phys_features=None,
        labels=None,
    ) -> SequenceClassifierOutput:
        outputs = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        if not 0 <= self.layer_index < len(outputs.hidden_states):
            raise ValueError(f"LAYER_INDEX={self.layer_index}超出hidden_states范围。")

        hidden_state = outputs.hidden_states[self.layer_index]
        mean_pooled = self._masked_mean_pool(hidden_state, attention_mask)

        if self.mode == "A":
            merged = mean_pooled

        elif self.mode == "B":
            p3, p5, p7 = self._cnn_pool(hidden_state, attention_mask)
            merged = torch.cat([mean_pooled, p3, p5, p7], dim=-1)
            merged = self.fusion_norm(merged)

        elif self.mode == "C":
            merged, _ = self._attention_pool(hidden_state, attention_mask)

        elif self.mode == "Full":
            attention_pooled, _ = self._attention_pool(hidden_state, attention_mask)
            p3, p5, p7 = self._cnn_pool(hidden_state, attention_mask)
            merged = torch.cat([attention_pooled, p3, p5, p7], dim=-1)
            merged = self.fusion_norm(merged)

        elif self.mode == "Full+Phys":
            if phys_features is None:
                raise ValueError("Full+Phys模式必须提供phys_features。")
            attention_pooled, _ = self._attention_pool(hidden_state, attention_mask)
            p3, p5, p7 = self._cnn_pool(hidden_state, attention_mask)
            merged = torch.cat(
                [attention_pooled, p3, p5, p7, phys_features], dim=-1
            )
            merged = self.fusion_norm(merged)

        else:
            raise ValueError(f"未知模式：{self.mode}")

        raw_output = self.evidence_head(merged)
        loss = None
        if labels is not None:
            evidence = evidence_from_raw(raw_output)
            alpha = evidence + 1.0
            weights = self.class_weights if self.class_weights.numel() > 0 else None
            loss = evidential_classification_loss(
                alpha=alpha,
                labels=labels,
                kl_weight=self.edl_kl_weight,
                class_weights=weights,
            )

        return SequenceClassifierOutput(
            loss=loss,
            logits=raw_output,
            hidden_states=None,
            attentions=None,
        )


# ============================================================
# 10. 隐藏层检查和预测保存
# ============================================================

def validate_hidden_state_index(model, tokenizer, device) -> None:
    encoded = tokenizer(
        ["ACDEFGHIK"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    ).to(device)
    model.eval()
    with torch.no_grad():
        outputs = model.esm(**encoded, output_hidden_states=True)

    number_of_states = len(outputs.hidden_states)
    if not 0 <= LAYER_INDEX < number_of_states:
        raise ValueError(
            f"LAYER_INDEX={LAYER_INDEX}超出范围；合法索引0~{number_of_states - 1}。"
        )
    selected_shape = tuple(outputs.hidden_states[LAYER_INDEX].shape)
    logger.info(
        "hidden_states数量=%d；选择hidden_states[%d]，shape=%s",
        number_of_states,
        LAYER_INDEX,
        selected_shape,
    )


def save_test_predictions(test_df: pd.DataFrame, prediction_output) -> pd.DataFrame:
    raw_output = prediction_output.predictions
    if isinstance(raw_output, tuple):
        raw_output = raw_output[0]

    stats = edl_statistics_torch(torch.as_tensor(raw_output, dtype=torch.float32))
    evidence = stats["evidence"].cpu().numpy()
    alpha = stats["alpha"].cpu().numpy()
    probabilities = stats["probabilities"].cpu().numpy()
    strength = stats["strength"].cpu().numpy()
    uncertainty = stats["uncertainty"].cpu().numpy()
    predictive_entropy = stats["predictive_entropy"].cpu().numpy()
    predictions = probabilities.argmax(axis=1)
    true_labels = test_df["label"].astype(int).to_numpy()

    result = pd.DataFrame(
        {
            "sample_id": test_df["sample_id"].to_numpy(),
            "sequence": test_df["sequence"].to_numpy(),
            "raw_label": test_df["raw_label"].astype(float).to_numpy(),
            "true_label": true_labels,
            "pred_class": predictions,
            "prob_non_safp": probabilities[:, 0],
            "prob_safp": probabilities[:, 1],
            "evidence_non_safp": evidence[:, 0],
            "evidence_safp": evidence[:, 1],
            "alpha_non_safp": alpha[:, 0],
            "alpha_safp": alpha[:, 1],
            "dirichlet_strength": strength,
            "total_evidence": strength - probabilities.shape[1],
            "uncertainty": uncertainty,
            "predictive_entropy": predictive_entropy,
            "correct": (predictions == true_labels).astype(int),
        }
    )
    path = os.path.join(OUTPUT_DIR, "test_predictions_edl.csv")
    result.to_csv(path, index=False)

    uncertainty_summary = {
        "mean": float(np.mean(uncertainty)),
        "std": float(np.std(uncertainty)),
        "q05": float(np.quantile(uncertainty, 0.05)),
        "q25": float(np.quantile(uncertainty, 0.25)),
        "median": float(np.quantile(uncertainty, 0.50)),
        "q75": float(np.quantile(uncertainty, 0.75)),
        "q95": float(np.quantile(uncertainty, 0.95)),
    }
    with open(
        os.path.join(OUTPUT_DIR, "uncertainty_summary.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(uncertainty_summary, file, indent=4, ensure_ascii=False)
    return result


# ============================================================
# 11. 传统基线
# ============================================================

def masked_mean_pool(hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
    return (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def extract_esm_embeddings(model, tokenizer, sequences, device, batch_size=32):
    model.eval()
    sequence_list = list(sequences)
    embeddings = []
    for start in tqdm(
        range(0, len(sequence_list), batch_size),
        desc="Extract ESM embeddings",
    ):
        batch_sequences = sequence_list[start : start + batch_size]
        encoded = tokenizer(
            batch_sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(device)
        with torch.no_grad():
            outputs = model.esm(**encoded, output_hidden_states=True)
            hidden_state = outputs.hidden_states[LAYER_INDEX]
            if REPRESENTATION_SPACE == "mean":
                feature = masked_mean_pool(hidden_state, encoded["attention_mask"])
            elif REPRESENTATION_SPACE in {"cls", "pooler_output"}:
                feature = hidden_state[:, 0, :]
            else:
                raise ValueError("REPRESENTATION_SPACE必须是mean、cls或pooler_output。")
        embeddings.append(feature.cpu().numpy())
    return np.vstack(embeddings)


def run_traditional_baseline(train_df, test_df, tokenizer, device) -> None:
    base_model = EsmForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(device)
    validate_hidden_state_index(base_model, tokenizer, device)

    x_train = extract_esm_embeddings(
        base_model, tokenizer, train_df["sequence"], device
    )
    x_test = extract_esm_embeddings(base_model, tokenizer, test_df["sequence"], device)
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    if ABLATION_MODE == "RF":
        classifier = RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        )
    else:
        classifier = SVC(probability=True, kernel="rbf", random_state=RANDOM_STATE)

    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)
    probabilities = classifier.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    metrics = {
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_precision": precision_score(y_test, predictions, zero_division=0),
        "test_recall": recall_score(y_test, predictions, zero_division=0),
        "test_specificity": tn / (tn + fp) if tn + fp > 0 else 0.0,
        "test_f1": f1_score(y_test, predictions, zero_division=0),
        "test_mcc": matthews_corrcoef(y_test, predictions),
        "test_auc": roc_auc_score(y_test, probabilities),
        "test_auprc": average_precision_score(y_test, probabilities),
        "test_tp": int(tp),
        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
    }
    with open(
        os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(json_safe_dict(metrics), file, indent=4)
    with open(
        os.path.join(OUTPUT_DIR, f"{ABLATION_MODE.lower()}_model.pkl"), "wb"
    ) as file:
        pickle.dump(classifier, file)


# ============================================================
# 12. 类别权重与主流程
# ============================================================

def build_class_weights(train_df: pd.DataFrame) -> Optional[torch.Tensor]:
    if not USE_CLASS_WEIGHTS:
        return None
    counts = (
        train_df["label"].value_counts().reindex([0, 1], fill_value=0).to_numpy(dtype=np.float64)
    )
    if np.any(counts == 0):
        raise ValueError("训练集中有类别样本数为0，无法计算类别权重。")
    total = counts.sum()
    weights = total / (len(counts) * counts)
    logger.info("类别权重：non-SAFP=%.4f，SAFP=%.4f", weights[0], weights[1])
    return torch.tensor(weights, dtype=torch.float32)


def run_main() -> None:
    set_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("任务：EDL自组装肽二分类；device=%s", device)
    if torch.cuda.is_available():
        logger.info("GPU：%s", torch.cuda.get_device_name(0))

    train_df, val_df, test_df, scaler = load_and_split_data()
    tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)

    if ABLATION_MODE in {"RF", "SVM"}:
        run_traditional_baseline(train_df, test_df, tokenizer, device)
        return

    raw_model = EsmForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value"],
    )
    peft_model = get_peft_model(raw_model, lora_config).to(device)
    validate_hidden_state_index(peft_model, tokenizer, device)

    model = AdvancedESMEDL(
        esm_model=peft_model,
        mode=ABLATION_MODE,
        hidden_dim=peft_model.config.hidden_size,
        num_labels=2,
        class_weights=build_class_weights(train_df),
    ).to(device)

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    logger.info(
        "参数：total=%s，trainable=%s，ratio=%.4f%%",
        f"{total_parameters:,}",
        f"{trainable_parameters:,}",
        100.0 * trainable_parameters / total_parameters,
    )

    train_dataset = PeptideDataset(train_df, tokenizer)
    val_dataset = PeptideDataset(val_df, tokenizer)
    test_dataset = PeptideDataset(test_df, tokenizer)

    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        evaluation_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        save_total_limit=1,
        report_to="none",
        # EDL使用lgamma/digamma，fp16可能数值不稳，默认关闭。
        fp16=False,
        seed=RANDOM_STATE,
        data_seed=RANDOM_STATE,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EDLAnnealingCallback(
                annealing_epochs=EDL_ANNEALING_EPOCHS,
                maximum_weight=EDL_KL_MAX_WEIGHT,
            ),
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE
            ),
            VisualLoggingCallback(),
        ],
    )

    logger.info(
        "训练开始：mode=%s，protocol=%s，effective_batch_size=%d",
        ABLATION_MODE,
        DATA_PROTOCOL,
        TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
    )
    trainer.train()
    save_loss_plot(trainer.state.log_history)

    best_model_dir = os.path.join(OUTPUT_DIR, "best_model")
    os.makedirs(best_model_dir, exist_ok=True)
    trainer.save_model(best_model_dir)
    # 额外保存完整外层模型，确保evidence_head/CNN/Attention都可恢复。
    torch.save(
        model.state_dict(),
        os.path.join(best_model_dir, "full_model_state_dict.pt"),
    )
    tokenizer.save_pretrained(best_model_dir)

    logger.info("正在独立测试集上进行EDL评估...")
    test_results = trainer.predict(test_dataset)

    target_metrics = [
        "loss",
        "accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "mcc",
        "auc",
        "auprc",
        "mean_uncertainty",
        "correct_uncertainty",
        "wrong_uncertainty",
        "uncertainty_gap",
        "error_detection_auc",
        "ece",
        "brier",
        "nll",
    ]

    print("\n" + "=" * 72)
    print(f"EDL分类实验 [{ABLATION_MODE}] 最终测试结果")
    print("=" * 72)
    for metric_name in target_metrics:
        value = test_results.metrics.get(f"test_{metric_name}", float("nan"))
        print(f"{metric_name.upper():24}: {value:.6f}")
    print(
        "Confusion Matrix："
        f"TP={test_results.metrics.get('test_tp')}，"
        f"TN={test_results.metrics.get('test_tn')}，"
        f"FP={test_results.metrics.get('test_fp')}，"
        f"FN={test_results.metrics.get('test_fn')}"
    )
    print("=" * 72)

    with open(
        os.path.join(OUTPUT_DIR, "final_metrics_edl.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe_dict(test_results.metrics),
            file,
            indent=4,
            ensure_ascii=False,
        )

    save_test_predictions(test_df.reset_index(drop=True), test_results)

    experiment_info = {
        "task": "binary_classification_edl",
        "ablation_mode": ABLATION_MODE,
        "data_protocol": DATA_PROTOCOL,
        "class_threshold": CLASS_THRESHOLD,
        "model_path": MODEL_NAME,
        "layer_index": LAYER_INDEX,
        "max_seq_len": MAX_SEQ_LEN,
        "train_size": len(train_df),
        "validation_size": len(val_df),
        "test_size": len(test_df),
        "effective_batch_size": TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
        "edl_evidence_activation": "softplus",
        "edl_annealing_epochs": EDL_ANNEALING_EPOCHS,
        "edl_kl_max_weight": EDL_KL_MAX_WEIGHT,
        "use_class_weights": USE_CLASS_WEIGHTS,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(
        os.path.join(OUTPUT_DIR, "experiment_info.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(experiment_info, file, indent=4, ensure_ascii=False)

    logger.info("全部流程完成，结果目录：%s", OUTPUT_DIR)


if __name__ == "__main__":
    run_main()
