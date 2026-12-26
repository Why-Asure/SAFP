# -*- coding: utf-8 -*-
"""
自组装肽分类任务：ESM2 + LoRA + 多尺度 CNN + Attention Pooling + PhysChem

本版本针对原代码完成以下修正：
[修改1] 理化特征仅在训练集上拟合 StandardScaler，避免验证/测试集数据泄漏。
[修改2] 明确区分 balanced_4000_ablation 与 official_t4000 两种实验协议。
[修改3] 验证 Hugging Face hidden_states 索引含义及 LAYER_INDEX 合法性。
[修改4] MAX_SEQ_LEN 改为 64，避免特殊 token 导致长度 32 的肽被截断。
[修改5] B、Full、Full+Phys 共用完全相同的 CNN Padding Mask 和池化逻辑。
[修改6] B 模式完成特征拼接后正确应用 LayerNorm。
[修改7] RF/SVM 分支修正 max_length 参数，并使用 masked mean pooling。
[修改8] Trainer 中加入 VisualLoggingCallback。
[修改9] 保存数据划分、Scaler、最佳模型、最终指标和 test_predictions.csv。

说明
----
默认仍使用 balanced_4000_ablation：
正负样本各 2000 条，总计 4000 条，按 7:2:1 划分。

若要运行论文 T4000 官方测试集，请将：
    DATA_PROTOCOL = "official_t4000"
并填写：
    OFFICIAL_TRAIN_PATH
    OFFICIAL_TEST_PATH

注意：official_t4000 模式会从官方开发/训练数据中划出验证集用于早停，
官方 4000 条测试集保持完全独立，不参与模型选择。
"""

import os
import json
import pickle
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    matthews_corrcoef,
    average_precision_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from Bio.SeqUtils.ProtParam import ProteinAnalysis

from transformers import (
    EsmTokenizer,
    EsmForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    TrainerCallback,
)
from transformers.modeling_outputs import SequenceClassifierOutput
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm


# ============================================================
# 1. 实验配置
# ============================================================

# 深度学习消融：
# "Full+Phys": ESM2 + CNN + Attention + 5维理化特征
# "Full"     : ESM2 + CNN + Attention
# "A"        : ESM2 + masked mean pooling
# "B"        : ESM2 + masked mean pooling + CNN
# "C"        : ESM2 + Attention pooling
# 传统基线：
# "RF", "SVM"
ABLATION_MODE = "Full+Phys"

# [修改2] 明确实验协议，避免把 balanced_4000 消融结果误写成 T4000 主基准结果。
# 可选：
# "balanced_4000_ablation"：正负各2000，7:2:1随机分层划分
# "official_t4000"        ：读取独立官方 train/test 文件
DATA_PROTOCOL = "official_t4000"

MODEL_NAME = "models/esm2_8m"
DATA_PATH = "local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv"

# official_t4000 模式需要填写以下两个路径。
OFFICIAL_TRAIN_PATH = "local/input/esm2/official_t4000_train.csv"
OFFICIAL_TEST_PATH = "local/input/esm2/official_t4000_test.csv"
OFFICIAL_VAL_SIZE = 0.10

CLASS_THRESHOLD = 1.5
NUM_EACH_CLASS = 2000
RANDOM_STATE = 42

# [修改3] hidden_states[0] 通常是 embedding 输出；
# hidden_states[1] 是第1个 Transformer 层输出；
# 因此 LAYER_INDEX=2 通常表示第2个 Transformer 层输出。
LAYER_INDEX = 2

# [修改4] ESM tokenizer 会加入特殊 token。
# 设为64，可避免真实长度32的短肽因 CLS/EOS token 被截断。
MAX_SEQ_LEN = 64

TRAIN_BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 8
NUM_TRAIN_EPOCHS = 150

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

OUTPUT_DIR = os.path.abspath(
    f"local/legacy/ablation_study/version_{ABLATION_MODE}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(OUTPUT_DIR, "training.log"),
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ============================================================
# 2. 通用工具函数
# ============================================================

def clean_sequence(sequence: str) -> str:
    """只保留20种标准氨基酸，并统一为大写。"""
    sequence = str(sequence).upper().strip()
    return "".join(aa for aa in sequence if aa in VALID_AA)


def json_safe_dict(data: Dict) -> Dict:
    """将 NumPy/Torch 标量转换成可写入 JSON 的 Python 类型。"""
    result = {}
    for key, value in data.items():
        if isinstance(value, (np.integer,)):
            result[key] = int(value)
        elif isinstance(value, (np.floating,)):
            result[key] = float(value)
        elif isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().tolist()
        else:
            result[key] = value
    return result


def prepare_dataframe(path: str) -> pd.DataFrame:
    """
    读取 CSV，统一列名、清洗序列并生成分类标签。

    输入要求：
        Feature：肽序列
        Label：连续 AP 值

    输出：
        sequence：清洗后的序列
        raw_label：原始连续 AP
        label：二分类标签，AP > 1.5 为 1
    """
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
    df["sequence"] = df["sequence"].astype(str).map(clean_sequence)
    df["raw_label"] = pd.to_numeric(df["raw_label"], errors="coerce")
    df = df.dropna(subset=["raw_label"])
    df = df[df["sequence"].str.len() > 0].copy()

    # 保留原始连续 AP，同时生成分类标签。
    df["label"] = (df["raw_label"] > CLASS_THRESHOLD).astype(int)

    # 给每条样本保留唯一编号，便于保存预测结果和追踪。
    df = df.reset_index(drop=True)
    df["sample_id"] = np.arange(len(df))

    return df


# ============================================================
# 3. 理化特征
# ============================================================

PHYS_COLUMN_NAMES = [
    "phys_mw",
    "phys_aromaticity",
    "phys_instability",
    "phys_gravy",
    "phys_pi",
]


def extract_physchem_features(sequence: str) -> List[float]:
    """
    提取5维原始理化特征：
    1. MW / 1000
    2. Aromaticity
    3. Instability / 100
    4. GRAVY
    5. pI / 10
    """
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
        logger.warning("序列 %s 理化特征提取失败：%s", sequence, exc)
        return [0.0] * 5


def add_raw_physchem_columns(df: pd.DataFrame) -> pd.DataFrame:
    """计算原始5维理化特征，并以独立列保存。"""
    df = df.copy()
    raw_phys = np.asarray(
        [extract_physchem_features(seq) for seq in df["sequence"]],
        dtype=np.float32,
    )

    for index, column in enumerate(PHYS_COLUMN_NAMES):
        df[column] = raw_phys[:, index]

    return df


def fit_and_apply_physchem_scaler(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    [修改1] 只使用训练集拟合 StandardScaler。

    正确流程：
        scaler.fit(train)
        scaler.transform(train)
        scaler.transform(val)
        scaler.transform(test)

    验证集和测试集不参与均值/标准差估计，避免数据泄漏。
    """
    train_df = add_raw_physchem_columns(train_df)
    val_df = add_raw_physchem_columns(val_df)
    test_df = add_raw_physchem_columns(test_df)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[PHYS_COLUMN_NAMES].values)
    val_scaled = scaler.transform(val_df[PHYS_COLUMN_NAMES].values)
    test_scaled = scaler.transform(test_df[PHYS_COLUMN_NAMES].values)

    train_df["phys_features"] = list(train_scaled.astype(np.float32))
    val_df["phys_features"] = list(val_scaled.astype(np.float32))
    test_df["phys_features"] = list(test_scaled.astype(np.float32))

    scaler_path = os.path.join(output_dir, "physchem_scaler.pkl")
    with open(scaler_path, "wb") as file:
        pickle.dump(scaler, file)
    logger.info("理化特征 Scaler 已保存：%s", scaler_path)

    return train_df, val_df, test_df, scaler


# ============================================================
# 4. 数据划分
# ============================================================

def split_balanced_4000(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    平衡小样本消融协议：
    正负样本各最多2000条，总计最多4000条，按7:2:1划分。
    """
    df_pos = df[df["label"] == 1]
    df_neg = df[df["label"] == 0]

    n = min(len(df_pos), len(df_neg), NUM_EACH_CLASS)
    if n == 0:
        raise ValueError("至少一个类别没有样本，无法进行二分类平衡采样。")

    pos_sampled = df_pos.sample(n=n, random_state=RANDOM_STATE)
    neg_sampled = df_neg.sample(n=n, random_state=RANDOM_STATE)

    balanced = pd.concat([pos_sampled, neg_sampled], ignore_index=True)
    balanced = balanced.sample(
        frac=1.0,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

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
    """
    官方 T4000 协议：
    - OFFICIAL_TEST_PATH 保持为独立测试集；
    - 从官方开发/训练数据中划出一部分验证集用于早停；
    - 官方测试集不参与 Scaler 拟合、早停或模型选择。

    注意：
    如果论文写“54159条训练序列”，应准确说明它是开发/训练集合；
    若其中一部分用于内部验证，需在 Methods 中报告具体比例。
    """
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
    output_dir: str,
) -> None:
    """
    [修改9] 保存本次真实使用的数据划分。

    不把 phys_features 数组列写入基础 CSV，避免后续读取时变成字符串。
    原始理化特征独立列会被保留。
    """
    split_dir = os.path.join(output_dir, "data_splits")
    os.makedirs(split_dir, exist_ok=True)

    save_columns = [
        "sample_id",
        "sequence",
        "raw_label",
        "label",
        *PHYS_COLUMN_NAMES,
    ]
    save_columns = [column for column in save_columns if column in train_df.columns]

    train_df[save_columns].to_csv(
        os.path.join(split_dir, "train_split.csv"),
        index=False,
    )
    val_df[save_columns].to_csv(
        os.path.join(split_dir, "val_split.csv"),
        index=False,
    )
    test_df[save_columns].to_csv(
        os.path.join(split_dir, "test_split.csv"),
        index=False,
    )

    logger.info("数据划分已保存：%s", split_dir)


def load_and_split_data(
    data_path: str,
    output_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    根据 DATA_PROTOCOL 加载和划分数据，并正确标准化理化特征。
    """
    logger.info("当前数据协议：%s", DATA_PROTOCOL)

    if DATA_PROTOCOL == "balanced_4000_ablation":
        df = prepare_dataframe(data_path)
        train_df, val_df, test_df = split_balanced_4000(df)

    elif DATA_PROTOCOL == "official_t4000":
        train_df, val_df, test_df = split_official_t4000()

    else:
        raise ValueError(
            "DATA_PROTOCOL 必须是 balanced_4000_ablation 或 official_t4000。"
        )

    train_df, val_df, test_df, scaler = fit_and_apply_physchem_scaler(
        train_df,
        val_df,
        test_df,
        output_dir,
    )

    save_data_splits(train_df, val_df, test_df, output_dir)

    logger.info(
        "数据划分完成：train=%d，val=%d，test=%d；"
        "train正/负=%d/%d，val正/负=%d/%d，test正/负=%d/%d",
        len(train_df),
        len(val_df),
        len(test_df),
        int(train_df["label"].sum()),
        int((train_df["label"] == 0).sum()),
        int(val_df["label"].sum()),
        int((val_df["label"] == 0).sum()),
        int(test_df["label"].sum()),
        int((test_df["label"] == 0).sum()),
    )

    return train_df, val_df, test_df, scaler


# ============================================================
# 5. Dataset
# ============================================================

class PeptideDataset(torch.utils.data.Dataset):
    """将序列、标签和理化特征转换为 Trainer 可使用的数据集。"""

    def __init__(
        self,
        seqs: Sequence[str],
        labels: Sequence[int],
        phys_features: Sequence[Sequence[float]],
        tokenizer: EsmTokenizer,
        max_len: int = MAX_SEQ_LEN,
    ):
        self.seqs = list(seqs)
        self.labels = list(labels)
        self.phys_features = list(phys_features)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.seqs[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "phys_features": torch.tensor(
                self.phys_features[idx],
                dtype=torch.float32,
            ),
        }


# ============================================================
# 6. ESM hidden-state 索引检查
# ============================================================

def validate_hidden_state_index(
    peft_model,
    tokenizer: EsmTokenizer,
    device: torch.device,
) -> None:
    """
    [修改3] 实际检查 hidden_states 数量和 LAYER_INDEX。

    对6层 ESM2，通常：
        len(hidden_states) = 7
        hidden_states[0]   = embedding output
        hidden_states[1]   = encoder layer 1
        ...
        hidden_states[6]   = encoder layer 6
    """
    encoded = tokenizer(
        ["ACDEFGHIK"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
    ).to(device)

    peft_model.eval()
    with torch.no_grad():
        outputs = peft_model.esm(
            **encoded,
            output_hidden_states=True,
        )

    hidden_states = outputs.hidden_states
    number_of_states = len(hidden_states)

    logger.info(
        "ESM hidden_states 数量=%d；索引0通常为embedding输出。",
        number_of_states,
    )

    if not 0 <= LAYER_INDEX < number_of_states:
        raise ValueError(
            f"LAYER_INDEX={LAYER_INDEX} 超出范围。"
            f"当前 hidden_states 合法索引为 0~{number_of_states - 1}。"
        )

    selected_shape = tuple(hidden_states[LAYER_INDEX].shape)
    logger.info(
        "当前选择 hidden_states[%d]，形状=%s。"
        "若索引0为embedding，则该索引通常对应第%d个Transformer层输出。",
        LAYER_INDEX,
        selected_shape,
        LAYER_INDEX,
    )


# ============================================================
# 7. RF/SVM 静态 ESM 特征提取
# ============================================================

def masked_mean_pool(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """忽略 Padding 的平均池化。"""
    mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
    summed = torch.sum(hidden_state * mask, dim=1)
    denominator = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denominator


def extract_esm_embeddings(
    model,
    tokenizer: EsmTokenizer,
    sequences: Sequence[str],
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """
    [修改7]
    - tokenizer 参数使用 max_length；
    - mean pooling 使用 attention_mask，排除 Padding；
    - 使用批量提取提高速度。
    """
    model.eval()
    all_embeddings: List[np.ndarray] = []
    sequence_list = list(sequences)

    logger.info("正在提取 ESM2 静态嵌入特征...")

    for start in tqdm(
        range(0, len(sequence_list), batch_size),
        desc="Extract ESM embeddings",
    ):
        batch_sequences = sequence_list[start:start + batch_size]

        encoded = tokenizer(
            batch_sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(device)

        with torch.no_grad():
            outputs = model.esm(
                **encoded,
                output_hidden_states=True,
            )
            hidden_state = outputs.hidden_states[LAYER_INDEX]

            if REPRESENTATION_SPACE == "mean":
                feature = masked_mean_pool(
                    hidden_state,
                    encoded["attention_mask"],
                )
            elif REPRESENTATION_SPACE in {"pooler_output", "cls"}:
                feature = hidden_state[:, 0, :]
            else:
                raise ValueError(
                    "REPRESENTATION_SPACE 必须是 mean、pooler_output 或 cls。"
                )

        all_embeddings.append(feature.cpu().numpy())

    return np.vstack(all_embeddings)


# 静态特征表征方式，仅供 RF/SVM 分支使用。
REPRESENTATION_SPACE = "mean"


# ============================================================
# 8. 评价指标
# ============================================================

def compute_metrics(prediction) -> Dict[str, float]:
    """计算分类任务完整评价指标。"""
    labels = np.asarray(prediction.label_ids).astype(int)
    logits = prediction.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    logits_tensor = torch.as_tensor(logits, dtype=torch.float32)
    probabilities = torch.softmax(logits_tensor, dim=1)[:, 1].cpu().numpy()
    predicted_classes = np.argmax(logits, axis=1)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted_classes,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # 极端情况下某个验证子集可能只有一个类别，此时 AUC 不可定义。
    if len(np.unique(labels)) == 2:
        auc_value = roc_auc_score(labels, probabilities)
        auprc_value = average_precision_score(labels, probabilities)
    else:
        auc_value = float("nan")
        auprc_value = float("nan")

    return {
        "accuracy": accuracy_score(labels, predicted_classes),
        "precision": precision_score(
            labels,
            predicted_classes,
            zero_division=0,
        ),
        "sensitivity": sensitivity,
        "recall": recall_score(
            labels,
            predicted_classes,
            zero_division=0,
        ),
        "specificity": specificity,
        "f1": f1_score(
            labels,
            predicted_classes,
            zero_division=0,
        ),
        "mcc": matthews_corrcoef(labels, predicted_classes),
        "auc": auc_value,
        "auprc": auprc_value,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# 9. 日志回调和 Loss 曲线
# ============================================================

class VisualLoggingCallback(TrainerCallback):
    """每次验证后打印核心指标。"""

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

        epoch = metrics.get("epoch", 0.0)
        loss = metrics.get("eval_loss", float("nan"))
        auc_value = metrics.get("eval_auc", float("nan"))
        mcc = metrics.get("eval_mcc", float("nan"))
        accuracy = metrics.get("eval_accuracy", float("nan"))
        specificity = metrics.get("eval_specificity", float("nan"))
        auprc = metrics.get("eval_auprc", float("nan"))

        print(
            f"\nEpoch {epoch:.2f} | "
            f"Loss={loss:.4f} | ACC={accuracy:.4f} | "
            f"AUC={auc_value:.4f} | AUPRC={auprc:.4f} | "
            f"MCC={mcc:.4f} | Specificity={specificity:.4f}"
        )


def save_professional_plots(log_history: List[Dict], output_dir: str) -> None:
    """保存训练集与验证集 Loss 曲线。"""
    train_loss = [item["loss"] for item in log_history if "loss" in item]
    train_epochs = [item["epoch"] for item in log_history if "loss" in item]
    eval_loss = [
        item["eval_loss"] for item in log_history if "eval_loss" in item
    ]
    eval_epochs = [
        item["epoch"] for item in log_history if "eval_loss" in item
    ]

    if not eval_loss:
        logger.warning("log_history 中没有 eval_loss，跳过 Loss 绘图。")
        return

    best_index = int(np.argmin(eval_loss))
    best_epoch = eval_epochs[best_index]
    best_val_loss = eval_loss[best_index]

    plt.figure(figsize=(10, 6))

    if train_loss:
        plt.plot(
            train_epochs,
            train_loss,
            label="Train Loss",
            linewidth=2,
        )

    plt.plot(
        eval_epochs,
        eval_loss,
        label="Validation Loss",
        marker="o",
        linewidth=2,
    )
    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best epoch={best_epoch:.2f}",
    )
    plt.scatter(
        [best_epoch],
        [best_val_loss],
        zorder=3,
    )

    plt.title(f"[{ABLATION_MODE}] Classification training dynamics")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(
        output_dir,
        f"loss_plot_{ABLATION_MODE}.png",
    )
    plt.savefig(output_path, dpi=300)
    plt.close()

    logger.info("Loss 曲线已保存：%s", output_path)


# ============================================================
# 10. 模型结构
# ============================================================

class AdvancedESM(nn.Module):
    """
    ESM2 + LoRA + 多尺度 CNN + Attention Pooling + PhysChem 分类模型。
    """

    def __init__(
        self,
        esm_model,
        mode: str = ABLATION_MODE,
        hidden_dim: int = 320,
        num_labels: int = 2,
    ):
        super().__init__()

        self.esm = esm_model.esm
        self.mode = mode
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.phys_dim = 5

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

        if mode in {"Full", "Full+Phys", "C"}:
            self.attention_query = nn.Linear(hidden_dim, 1)

        if mode == "Full+Phys":
            combined_dim = hidden_dim + 128 * 3 + self.phys_dim
        elif mode in {"Full", "B"}:
            combined_dim = hidden_dim + 128 * 3
        elif mode in {"A", "C"}:
            combined_dim = hidden_dim
        else:
            raise ValueError(f"不支持的深度学习模式：{mode}")

        self.combined_dim = combined_dim

        # Full、Full+Phys、B 都有多分支拼接，因此统一使用 LayerNorm。
        if mode in {"Full", "Full+Phys", "B"}:
            self.fusion_norm = nn.LayerNorm(combined_dim)

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_labels),
        )

    @staticmethod
    def _masked_mean_pool(
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """对有效 token 做平均池化。"""
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        summed = torch.sum(hidden_state * mask, dim=1)
        denominator = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / denominator

    def _attention_pool(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention pooling，并返回 pooled feature 和 attention weights。"""
        scores = self.attention_query(hidden_state)
        scores = scores.masked_fill(
            attention_mask.unsqueeze(-1) == 0,
            torch.finfo(scores.dtype).min,
        )
        weights = F.softmax(scores, dim=1)
        pooled = torch.sum(hidden_state * weights, dim=1)
        return pooled, weights

    def _cnn_pool(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        [修改5] B、Full、Full+Phys 共用同一个 CNN 特征提取函数。

        统一处理：
        1. CNN 输入前屏蔽 Padding；
        2. 卷积后再次屏蔽 Padding；
        3. 使用相同的全局最大池化。
        """
        valid_mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        hidden_masked = hidden_state * valid_mask

        # [B, L, D] -> [B, D, L]
        x_conv = hidden_masked.transpose(1, 2)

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
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        phys_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> SequenceClassifierOutput:
        outputs = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        hidden_state = outputs.hidden_states[LAYER_INDEX]

        mean_pooled = self._masked_mean_pool(
            hidden_state,
            attention_mask,
        )

        if self.mode == "A":
            merged = mean_pooled

        elif self.mode == "B":
            # [修改5] 使用统一 CNN mask/pooling。
            p3, p5, p7 = self._cnn_pool(
                hidden_state,
                attention_mask,
            )
            merged = torch.cat(
                [mean_pooled, p3, p5, p7],
                dim=-1,
            )
            # [修改6] B 模式正确应用 LayerNorm。
            merged = self.fusion_norm(merged)

        elif self.mode == "C":
            attention_pooled, _ = self._attention_pool(
                hidden_state,
                attention_mask,
            )
            merged = attention_pooled

        elif self.mode == "Full":
            attention_pooled, _ = self._attention_pool(
                hidden_state,
                attention_mask,
            )
            p3, p5, p7 = self._cnn_pool(
                hidden_state,
                attention_mask,
            )
            merged = torch.cat(
                [attention_pooled, p3, p5, p7],
                dim=-1,
            )
            merged = self.fusion_norm(merged)

        elif self.mode == "Full+Phys":
            if phys_features is None:
                raise ValueError(
                    "Full+Phys 模式必须提供 phys_features。"
                )

            attention_pooled, _ = self._attention_pool(
                hidden_state,
                attention_mask,
            )
            p3, p5, p7 = self._cnn_pool(
                hidden_state,
                attention_mask,
            )

            merged = torch.cat(
                [
                    attention_pooled,
                    p3,
                    p5,
                    p7,
                    phys_features,
                ],
                dim=-1,
            )
            merged = self.fusion_norm(merged)

        else:
            raise ValueError(f"未知模式：{self.mode}")

        logits = self.classifier(merged)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=None,
            attentions=None,
        )


# ============================================================
# 11. 保存预测结果
# ============================================================

def save_test_predictions(
    test_df: pd.DataFrame,
    prediction_output,
    output_dir: str,
) -> pd.DataFrame:
    """
    [修改9] 保存测试集逐样本预测结果。

    输出列：
        sample_id
        sequence
        raw_label
        true_label
        pred_class
        pred_class_prob
        pred_non_safp_prob
        correct
    """
    logits = prediction_output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]

    probabilities = torch.softmax(
        torch.as_tensor(logits, dtype=torch.float32),
        dim=1,
    ).cpu().numpy()

    predicted_classes = np.argmax(logits, axis=1)
    true_labels = test_df["label"].astype(int).to_numpy()

    predictions_df = pd.DataFrame(
        {
            "sample_id": test_df["sample_id"].to_numpy(),
            "sequence": test_df["sequence"].to_numpy(),
            "raw_label": test_df["raw_label"].astype(float).to_numpy(),
            "true_label": true_labels,
            "pred_class": predicted_classes,
            "pred_class_prob": probabilities[:, 1],
            "pred_non_safp_prob": probabilities[:, 0],
            "correct": (predicted_classes == true_labels).astype(int),
        }
    )

    output_path = os.path.join(output_dir, "test_predictions.csv")
    predictions_df.to_csv(output_path, index=False)
    logger.info("测试集预测结果已保存：%s", output_path)

    return predictions_df


# ============================================================
# 12. 传统 ML 分支
# ============================================================

def run_traditional_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer: EsmTokenizer,
    device: torch.device,
) -> None:
    """运行 RF 或 SVM 基准，并保存指标和逐样本预测。"""
    logger.info("开始传统机器学习基准：%s", ABLATION_MODE)

    base_model = EsmForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    ).to(device)

    # [修改3] RF/SVM 也验证 hidden-state 索引。
    validate_hidden_state_index(
        base_model,
        tokenizer,
        device,
    )

    x_train = extract_esm_embeddings(
        base_model,
        tokenizer,
        train_df["sequence"],
        device,
    )
    x_test = extract_esm_embeddings(
        base_model,
        tokenizer,
        test_df["sequence"],
        device,
    )

    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    if ABLATION_MODE == "RF":
        classifier = RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    else:
        classifier = SVC(
            probability=True,
            kernel="rbf",
            random_state=RANDOM_STATE,
        )

    classifier.fit(x_train, y_train)
    predicted_classes = classifier.predict(x_test)
    probabilities = classifier.predict_proba(x_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predicted_classes,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "test_accuracy": accuracy_score(y_test, predicted_classes),
        "test_precision": precision_score(
            y_test,
            predicted_classes,
            zero_division=0,
        ),
        "test_recall": recall_score(
            y_test,
            predicted_classes,
            zero_division=0,
        ),
        "test_specificity": (
            tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ),
        "test_f1": f1_score(
            y_test,
            predicted_classes,
            zero_division=0,
        ),
        "test_mcc": matthews_corrcoef(y_test, predicted_classes),
        "test_auc": roc_auc_score(y_test, probabilities),
        "test_auprc": average_precision_score(y_test, probabilities),
        "test_tp": int(tp),
        "test_tn": int(tn),
        "test_fp": int(fp),
        "test_fn": int(fn),
    }

    with open(
        os.path.join(OUTPUT_DIR, "final_metrics.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(json_safe_dict(metrics), file, indent=4)

    predictions_df = pd.DataFrame(
        {
            "sample_id": test_df["sample_id"].to_numpy(),
            "sequence": test_df["sequence"].to_numpy(),
            "raw_label": test_df["raw_label"].to_numpy(),
            "true_label": y_test,
            "pred_class": predicted_classes,
            "pred_class_prob": probabilities,
            "pred_non_safp_prob": 1.0 - probabilities,
            "correct": (predicted_classes == y_test).astype(int),
        }
    )
    predictions_df.to_csv(
        os.path.join(OUTPUT_DIR, "test_predictions.csv"),
        index=False,
    )

    with open(
        os.path.join(OUTPUT_DIR, f"{ABLATION_MODE.lower()}_model.pkl"),
        "wb",
    ) as file:
        pickle.dump(classifier, file)

    logger.info("传统基准完成，结果已保存到：%s", OUTPUT_DIR)


# ============================================================
# 13. 主训练流程
# ============================================================

def run_main() -> None:
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")

    logger.info("CUDA 是否可用：%s", cuda_available)
    if cuda_available:
        logger.info("当前 GPU：%s", torch.cuda.get_device_name(0))
    else:
        logger.warning("未检测到 GPU，将使用 CPU。")

    train_df, val_df, test_df, phys_scaler = load_and_split_data(
        DATA_PATH,
        OUTPUT_DIR,
    )

    tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)

    if ABLATION_MODE in {"RF", "SVM"}:
        run_traditional_baseline(
            train_df,
            test_df,
            tokenizer,
            device,
        )
        return

    # 只应用一次 LoRA。
    raw_model = EsmForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value"],
        # 自定义分类头位于 AdvancedESM 外层，会由 Trainer 正常训练和保存；
        # 不需要保存 ESM 官方未使用的 classifier。
    )

    peft_model = get_peft_model(
        raw_model,
        lora_config,
    )

    # [修改3] 启动训练前确认 hidden-state 索引。
    peft_model.to(device)
    validate_hidden_state_index(
        peft_model,
        tokenizer,
        device,
    )

    model = AdvancedESM(
        esm_model=peft_model,
        mode=ABLATION_MODE,
        hidden_dim=peft_model.config.hidden_size,
        num_labels=2,
    ).to(device)

    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()

    train_dataset = PeptideDataset(
        train_df["sequence"],
        train_df["label"],
        train_df["phys_features"],
        tokenizer,
        max_len=MAX_SEQ_LEN,
    )
    val_dataset = PeptideDataset(
        val_df["sequence"],
        val_df["label"],
        val_df["phys_features"],
        tokenizer,
        max_len=MAX_SEQ_LEN,
    )
    test_dataset = PeptideDataset(
        test_df["sequence"],
        test_df["label"],
        test_df["phys_features"],
        tokenizer,
        max_len=MAX_SEQ_LEN,
    )

    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        evaluation_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        learning_rate=3e-5,
        weight_decay=0.1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,

        save_total_limit=1,
        report_to="none",
        fp16=False,
        seed=RANDOM_STATE,
        data_seed=RANDOM_STATE,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=5,
            ),
            # [修改8] 原代码定义了回调但没有添加；现在正式启用。
            VisualLoggingCallback(),
        ],
    )

    logger.info(
        "开始训练：mode=%s，protocol=%s，有效batch size=%d",
        ABLATION_MODE,
        DATA_PROTOCOL,
        TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
    )

    trainer.train()

    save_professional_plots(
        trainer.state.log_history,
        OUTPUT_DIR,
    )

    # [修改9] 保存训练结束时已恢复的最佳模型。
    best_model_dir = os.path.join(OUTPUT_DIR, "best_model")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    logger.info("最佳模型已保存：%s", best_model_dir)

    logger.info("正在独立测试集上评估...")
    test_results = trainer.predict(test_dataset)

    print("\n" + "=" * 60)
    print(f"分类实验 [{ABLATION_MODE}] 最终测试结果")
    print("=" * 60)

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
    ]

    for metric_name in target_metrics:
        metric_value = test_results.metrics.get(
            f"test_{metric_name}",
            float("nan"),
        )
        print(f"{metric_name.upper():15}: {metric_value:.4f}")

    print(
        "Confusion Matrix: "
        f"TP={test_results.metrics.get('test_tp')}，"
        f"TN={test_results.metrics.get('test_tn')}，"
        f"FP={test_results.metrics.get('test_fp')}，"
        f"FN={test_results.metrics.get('test_fn')}"
    )
    print("=" * 60)

    # [修改9] 保存最终指标。
    final_metrics_path = os.path.join(
        OUTPUT_DIR,
        "final_metrics.json",
    )
    with open(
        final_metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            json_safe_dict(test_results.metrics),
            file,
            indent=4,
            ensure_ascii=False,
        )
    logger.info("最终指标已保存：%s", final_metrics_path)

    # [修改9] 保存测试集逐样本预测。
    save_test_predictions(
        test_df.reset_index(drop=True),
        test_results,
        OUTPUT_DIR,
    )

    experiment_info = {
        "task": "binary_classification",
        "ablation_mode": ABLATION_MODE,
        "data_protocol": DATA_PROTOCOL,
        "class_threshold": CLASS_THRESHOLD,
        "model_path": MODEL_NAME,
        "layer_index": LAYER_INDEX,
        "max_seq_len": MAX_SEQ_LEN,
        "train_size": len(train_df),
        "validation_size": len(val_df),
        "test_size": len(test_df),
        "train_batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": (
            TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
        ),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(
        os.path.join(OUTPUT_DIR, "experiment_info.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            experiment_info,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("全部流程完成，结果目录：%s", OUTPUT_DIR)


if __name__ == "__main__":
    run_main()
