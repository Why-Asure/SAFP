# -*- coding: utf-8 -*-
"""
ESM2-LoRA 自组装肽连续 Label 回归实验代码
"""

import os
import json
import logging
from datetime import datetime
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from Bio.SeqUtils.ProtParam import ProteinAnalysis

import matplotlib.pyplot as plt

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


# ============================================================
# 1. 实验配置区
# ============================================================

# ABLATION_MODE 控制当前实验使用哪一种模型结构。
# 深度学习消融模式：
#   "A"         : 仅 ESM2 mean/cls pooling
#   "B"         : ESM2 + 多尺度 CNN
#   "C"         : ESM2 + Attention pooling
#   "Full"      : ESM2 + CNN + Attention
#   "Full+Phys" : ESM2 + CNN + Attention + 理化性质
# 传统机器学习基线：
#   "RF"        : Random Forest Regressor
#   "SVR"       : Support Vector Regressor
ABLATION_MODE = "Full+Phys"

# LAYER_INDEX 控制取 ESM2 哪一层 hidden_states。
# HuggingFace 的 hidden_states 通常包含 embedding 层：
#   hidden_states[0] = embedding output
#   hidden_states[1] = 第 1 个 Transformer block 输出
#   ...
# 对 ESM2-8M，通常会有 embedding + 6 层 encoder 输出。
# 因此，如果想取“第 x 层 encoder”，一般对应 hidden_states[x]。
LAYER_INDEX = 2

# POOLING_METHOD 控制如何把 [B, L, D] 的残基级表示变成 [B, D]。
# "mean" : 对有效氨基酸 token 做 masked mean pooling
# "cls"  : 取第一个 token 的表示
POOLING_METHOD = "mean"

# 本地 ESM2 模型路径
MODEL_NAME = "models/esm2_8m"

# 数据路径，要求至少包含 Feature 和 Label 两列
DATA_PATH = "local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv"

# 最大序列长度。肽段通常较短，32 或 64 都可以。
MAX_SEQ_LEN = 32

# 数据划分与随机种子
RANDOM_STATE = 42
TEST_SIZE = 0.1
VAL_SIZE_IN_TRAIN_VAL = 0.2222

# Trainer 训练参数
NUM_EPOCHS = 50
TRAIN_BATCH_SIZE = 32
EVAL_BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 1
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
EVAL_STEPS = 500
SAVE_STEPS = 500
EARLY_STOPPING_PATIENCE = 8

# LoRA 参数
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["query", "key", "value"]

# 输出目录包含 layer 和 pooling 信息，方便比较不同表征空间
OUTPUT_DIR = (
    f"local/legacy/regression_comparison/"
    f"layer{LAYER_INDEX}_{POOLING_METHOD}/{ABLATION_MODE}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. 日志配置
# ============================================================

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


def set_seed(seed: int = RANDOM_STATE) -> None:
    """固定随机种子，减少不同运行之间的波动。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. 序列清洗与理化特征提取
# ============================================================

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def clean_sequence(sequence: str) -> str:
    """
    只保留 20 种标准氨基酸。

    原因：ProteinAnalysis 对非标准氨基酸、空字符或异常字符可能报错。
    """
    sequence = str(sequence).upper().strip()
    return "".join(aa for aa in sequence if aa in VALID_AA)


def extract_physchem_features(sequence: str) -> List[float]:
    """
    提取 5 个理化性质特征：
    1. molecular_weight / 1000：分子量缩放；
    2. aromaticity：芳香性，反映 F/W/Y 等芳香残基比例；
    3. instability_index / 100：不稳定指数缩放；
    4. GRAVY：平均疏水性；
    5. isoelectric_point / 10：等电点缩放。
    """
    sequence = clean_sequence(sequence)
    if len(sequence) == 0:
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
    except Exception:
        # 如果某条序列理化特征计算失败，返回零向量，避免程序中断。
        return [0.0] * 5


# ============================================================
# 4. 数据读取、划分与理化特征标准化
# ============================================================


def load_and_split_data(data_path: str):
    """
    读取数据并划分 train/val/test。

    关键点：
    先划分 train/val/test，再用训练集 fit StandardScaler，
    val/test 只 transform，避免测试集统计信息泄漏到训练过程。
    """
    logger.info("正在进行回归任务数据集划分与特征提取...")

    df = pd.read_csv(data_path).rename(
        columns={"Feature": "sequence", "Label": "label"}
    )

    # 保留必要列，并转为正确类型
    df = df.dropna(subset=["sequence", "label"]).copy()
    df["sequence"] = df["sequence"].astype(str).map(clean_sequence)
    df = df[df["sequence"].str.len() > 0].copy()
    df["label"] = df["label"].astype(float)

    # 随机划分数据集。回归任务没有 stratify；如果 Label 分布极不均匀，可按分箱后 stratify。
    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=VAL_SIZE_IN_TRAIN_VAL,
        random_state=RANDOM_STATE,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    # 分别提取理化特征
    train_phys = np.array(
        [extract_physchem_features(seq) for seq in train_df["sequence"]],
        dtype=np.float32,
    )
    val_phys = np.array(
        [extract_physchem_features(seq) for seq in val_df["sequence"]],
        dtype=np.float32,
    )
    test_phys = np.array(
        [extract_physchem_features(seq) for seq in test_df["sequence"]],
        dtype=np.float32,
    )

    # 只在训练集 fit，避免数据泄漏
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

    logger.info(
        "数据划分完成：train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    logger.info(
        "Label范围：min=%.4f, max=%.4f, mean=%.4f",
        df["label"].min(),
        df["label"].max(),
        df["label"].mean(),
    )

    # 保存划分，方便后续做 train-test similarity 分析
    split_dir = os.path.join(OUTPUT_DIR, "data_splits")
    os.makedirs(split_dir, exist_ok=True)
    train_df.to_csv(os.path.join(split_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(split_dir, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(split_dir, "test_split.csv"), index=False)

    return train_df, val_df, test_df, phys_scaler


# ============================================================
# 5. 静态 ESM2 特征提取器：用于 RF / SVR
# ============================================================


def masked_mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    对 ESM2 输出做 masked mean pooling。

    hidden_states: [B, L, D]
    attention_mask: [B, L]

    不直接用 hidden_states.mean(dim=1)，因为那会把 PAD token 也平均进去。
    对短肽来说，PAD 很多，会明显污染静态特征。
    """
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = torch.sum(hidden_states * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


def get_static_embeddings(model, tokenizer, df, device):
    """
    提取静态 ESM2 embedding，用于传统机器学习模型 RF/SVR。

    RF/SVR 不参与端到端训练，所以需要先把每条序列变成固定长度向量：
      sequence -> ESM2 hidden state -> pooling -> feature vector

    RF/SVR 默认使用 ESM embedding + 理化特征。
    """
    model.eval()
    embeddings = []

    logger.info(
        "正在提取层 %d 的 ESM2 静态特征，pooling=%s...",
        LAYER_INDEX,
        POOLING_METHOD,
    )

    sequences = df["sequence"].tolist()
    batch_size = 32

    for i in tqdm(range(0, len(sequences), batch_size)):
        batch_seqs = sequences[i: i + batch_size]

        inputs = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
        ).to(device)

        with torch.no_grad():
            outputs = model.esm(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_layer = outputs.hidden_states[LAYER_INDEX]

            if POOLING_METHOD == "mean":
                feat = masked_mean_pooling(hidden_layer, inputs["attention_mask"])
            elif POOLING_METHOD == "cls":
                feat = hidden_layer[:, 0, :]
            else:
                raise ValueError(f"未知 POOLING_METHOD: {POOLING_METHOD}")

            embeddings.append(feat.cpu().numpy())

    X_esm = np.vstack(embeddings)

    if "Phys" in ABLATION_MODE or ABLATION_MODE in ["RF", "SVR"]:
        X_phys = np.array(df["phys_features"].tolist(), dtype=np.float32)
        return np.hstack([X_esm, X_phys])

    return X_esm


# ============================================================
# 6. Dataset：供 HuggingFace Trainer 使用
# ============================================================


class PeptideDataset(torch.utils.data.Dataset):
    """
    将 DataFrame 中的序列、标签和理化特征包装成 Trainer 能读取的数据集。

    __getitem__ 返回的 key 必须和模型 forward 参数匹配：
      input_ids, attention_mask, labels, phys_features
    """

    def __init__(self, seqs, labels, phys_features, tokenizer, max_len=MAX_SEQ_LEN):
        self.seqs = list(seqs)
        self.labels = list(labels)
        self.phys_features = list(phys_features)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.seqs[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            # 回归标签，MSELoss 要求 float
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
            # 理化性质特征，仅 Full+Phys 模式真正使用；其他模式 forward 会忽略。
            "phys_features": torch.tensor(self.phys_features[idx], dtype=torch.float),
        }


# ============================================================
# 7. 评价指标
# ============================================================


def safe_corr(func, preds, labels) -> float:
    """
    Pearson / Spearman 在预测为常数时可能返回 nan。
    这里做保护，避免 Trainer 因 nan 指标异常。
    """
    try:
        value = func(preds, labels)[0]
        if np.isnan(value):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def compute_metrics(pred):
    """
    Trainer 在 evaluation / prediction 阶段调用此函数。

    pred.predictions: 模型输出 logits，这里就是回归预测值
    pred.label_ids  : 真实 label
    """
    labels = np.asarray(pred.label_ids).reshape(-1)
    preds = np.asarray(pred.predictions).reshape(-1)

    mae = mean_absolute_error(labels, preds)
    mse = mean_squared_error(labels, preds)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(labels, preds)

    pearson_r = safe_corr(pearsonr, preds, labels)
    spearman_rho = safe_corr(spearmanr, preds, labels)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
    }


class VisualLoggingCallback(TrainerCallback):
    """每次评估时，打印更直观的回归指标。"""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            mse = metrics.get("eval_mse", 0)
            rmse = metrics.get("eval_rmse", 0)
            mae = metrics.get("eval_mae", 0)
            r2 = metrics.get("eval_r2", 0)
            p_r = metrics.get("eval_pearson_r", 0)

            print(
                f"📊 Epoch {metrics.get('epoch'):.1f} | "
                f"MSE: {mse:.4f} | RMSE: {rmse:.4f} | "
                f"MAE: {mae:.4f} | R2: {r2:.4f} | "
                f"Pearson: {p_r:.4f}"
            )


# ============================================================
# 8. Loss 曲线绘制
# ============================================================


def save_professional_plots(log_history, output_dir):
    """
    保存训练 loss 与验证 loss 曲线。

    evaluation_strategy="steps" 时，eval_loss 不是每个 epoch 都有，
    而是在每 eval_steps 记录一次。
    """
    train_loss = [x["loss"] for x in log_history if "loss" in x and "eval_loss" not in x]
    train_epochs = [x.get("epoch", 0) for x in log_history if "loss" in x and "eval_loss" not in x]

    eval_loss = [x["eval_loss"] for x in log_history if "eval_loss" in x]
    eval_epochs = [x.get("epoch", 0) for x in log_history if "eval_loss" in x]

    if not eval_loss:
        logger.warning("没有 eval_loss，跳过 loss 曲线绘制。")
        return

    best_idx = int(np.argmin(eval_loss))

    plt.figure(figsize=(12, 7))
    if train_loss:
        plt.plot(train_epochs, train_loss, label="Train Loss", color="#1f77b4", lw=2)

    plt.plot(eval_epochs, eval_loss, label="Val Loss", color="#ff7f0e", marker="o")
    plt.axvline(
        x=eval_epochs[best_idx],
        color="red",
        linestyle="--",
        label=f"Best Model: Epoch {eval_epochs[best_idx]:.2f}",
    )

    plt.title(f"[{ABLATION_MODE}] Regression Dynamics")
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"loss_plot_{ABLATION_MODE}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info("Loss 曲线已保存：%s", save_path)


# ============================================================
# 9. 深度学习模型结构：AdvancedESM
# ============================================================


class AdvancedESM(nn.Module):
    """
    回归版 Advanced ESM 模型。

    输入：peptide sequence
    主干：ESM2 encoder
    可选模块：CNN / Attention / PhysChem
    输出：连续 Label 回归预测值
    """

    def __init__(self, esm_model, mode="Full", hidden_dim=320):
        super().__init__()

        # 只使用 ESM encoder，不使用原始分类头
        self.esm = esm_model.esm
        self.mode = mode
        self.phys_dim = 5

        # CNN 分支：捕捉局部 motif。
        # kernel_size=3/5/7 分别对应短、中、稍长的局部氨基酸片段模式。
        if mode in ["Full", "Full+Phys", "B"]:
            self.conv3 = nn.Conv1d(hidden_dim, 128, kernel_size=3, padding=1)
            self.conv5 = nn.Conv1d(hidden_dim, 128, kernel_size=5, padding=2)
            self.conv7 = nn.Conv1d(hidden_dim, 128, kernel_size=7, padding=3)

        # Attention pooling 分支：为每个氨基酸位置学习一个权重。
        # 权重高的位置可用于后续 attention heatmap 解释。
        if mode in ["Full", "Full+Phys", "C"]:
            self.attention_query = nn.Linear(hidden_dim, 1)

        # 根据模式动态计算融合后的向量维度。
        combined_dim = hidden_dim
        if mode in ["Full", "Full+Phys", "B"]:
            combined_dim += 128 * 3
        if "Phys" in mode:
            combined_dim += self.phys_dim

        # LayerNorm 用于融合后特征归一化，减少不同分支尺度差异。
        self.fusion_norm = nn.LayerNorm(combined_dim)

        # 回归头：融合特征 -> 连续 Label
        self.regressor = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def _attention_pooling(self, hidden_state, attention_mask):
        """
        Attention pooling：
        1. 每个位置得到 attention score；
        2. padding 位置设为极小值；
        3. softmax 得到权重；
        4. 对所有残基表示加权求和。
        """
        attn_scores = self.attention_query(hidden_state)
        attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=1)
        return torch.sum(hidden_state * attn_weights, dim=1)

    def _mean_pooling(self, hidden_state, attention_mask):
        """Masked mean pooling，避免 PAD token 参与平均。"""
        mask = attention_mask.unsqueeze(-1).to(hidden_state.dtype)
        return torch.sum(hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

    def _cnn_pooling(self, hidden_state, attention_mask):
        """
        多尺度 CNN + max pooling。

        步骤：
        1. [B, L, D] 转成 [B, D, L] 以适配 Conv1d；
        2. 分别经过 kernel=3/5/7 的卷积；
        3. ReLU 激活；
        4. padding 位置 mask；
        5. 沿序列长度做 max pooling。
        """
        x_conv = (hidden_state * attention_mask.unsqueeze(-1)).transpose(1, 2)

        c3 = F.relu(self.conv3(x_conv))
        c5 = F.relu(self.conv5(x_conv))
        c7 = F.relu(self.conv7(x_conv))

        pool_mask = (attention_mask == 0).unsqueeze(1)
        c3 = c3.masked_fill(pool_mask, -1e9)
        c5 = c5.masked_fill(pool_mask, -1e9)
        c7 = c7.masked_fill(pool_mask, -1e9)

        p3 = torch.max(c3, dim=2)[0]
        p5 = torch.max(c5, dim=2)[0]
        p7 = torch.max(c7, dim=2)[0]
        return p3, p5, p7

    def forward(self, input_ids, attention_mask, phys_features=None, labels=None):
        """
        Trainer 每个 batch 会调用 forward。

        返回 SequenceClassifierOutput：
          loss   : MSE loss
          logits : 回归预测值
        """
        outputs = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        # 取指定层的 ESM 表示，而不是固定最后一层
        hidden_state = outputs.hidden_states[LAYER_INDEX]

        # 主分支 f_main：Full / Full+Phys / C 使用 attention pooling；A / B 使用 mean pooling。
        if self.mode in ["Full", "Full+Phys", "C"]:
            f_main = self._attention_pooling(hidden_state, attention_mask)
        else:
            f_main = self._mean_pooling(hidden_state, attention_mask)

        # 根据消融模式拼接不同特征
        features = [f_main]

        if self.mode in ["Full", "Full+Phys", "B"]:
            p3, p5, p7 = self._cnn_pooling(hidden_state, attention_mask)
            features.extend([p3, p5, p7])

        if "Phys" in self.mode:
            if phys_features is None:
                raise ValueError("Full+Phys 模式必须提供 phys_features。")
            features.append(phys_features)

        merged = torch.cat(features, dim=-1)

        # 融合后归一化，再输入回归头
        logits = self.regressor(self.fusion_norm(merged)).squeeze(-1)

        loss = None
        if labels is not None:
            loss = nn.MSELoss()(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


# ============================================================
# 10. 主流程
# ============================================================


def run_main():
    set_seed(RANDOM_STATE)
    train_df, val_df, test_df, phys_scaler = load_and_split_data(DATA_PATH)

    tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("当前设备：%s", device)

    # ========================================================
    # 分支 A：传统回归模型 RF / SVR
    # ========================================================
    if ABLATION_MODE in ["RF", "SVR"]:
        logger.info("进入传统机器学习基线分支：%s", ABLATION_MODE)

        # 这里只用 ESM2 做静态特征提取，不训练 ESM2。
        base_model = EsmForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(device)

        X_train = get_static_embeddings(base_model, tokenizer, train_df, device)
        X_test = get_static_embeddings(base_model, tokenizer, test_df, device)

        y_train = train_df["label"].values
        y_test = test_df["label"].values

        if ABLATION_MODE == "RF":
            regressor = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        else:
            regressor = SVR(kernel="rbf")

        logger.info("正在训练传统回归模型：%s", ABLATION_MODE)
        regressor.fit(X_train, y_train)
        preds = regressor.predict(X_test)

        mse = mean_squared_error(y_test, preds)
        metrics = {
            "mae": mean_absolute_error(y_test, preds),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": r2_score(y_test, preds),
            "pearson_r": safe_corr(pearsonr, preds, y_test),
            "spearman_rho": safe_corr(spearmanr, preds, y_test),
        }

        print(f"\n🏆 {ABLATION_MODE} 回归结果")
        for key, value in metrics.items():
            print(f"➤ {key.upper():15}: {value:.4f}")

        pred_df = test_df.copy()
        pred_df["pred_reg_label"] = preds
        pred_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)

        with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
        return

    # ========================================================
    # 分支 B：深度学习消融实验
    # ========================================================
    logger.info("进入深度学习消融分支：%s", ABLATION_MODE)

    # 1. 加载 ESM2 预训练模型。
    # 使用 EsmForSequenceClassification 只是为了方便加载权重；AdvancedESM 内部只取 base_model.esm。
    raw_model = EsmForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)

    # 2. LoRA 高效微调配置。这里只 get_peft_model 一次。
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=["classifier"],
    )
    peft_model = get_peft_model(raw_model, lora_config)

    # 3. 构建自己的回归模型。AdvancedESM 使用 peft_model.esm 作为共享编码器。
    model = AdvancedESM(
        esm_model=peft_model,
        mode=ABLATION_MODE,
        hidden_dim=peft_model.config.hidden_size,
    ).to(device)

    if hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()

    train_ds = PeptideDataset(train_df["sequence"], train_df["label"], train_df["phys_features"], tokenizer)
    val_ds = PeptideDataset(val_df["sequence"], val_df["label"], val_df["phys_features"], tokenizer)
    test_ds = PeptideDataset(test_df["sequence"], test_df["label"], test_df["phys_features"], tokenizer)

    training_args = TrainingArguments(
        output_dir=os.path.join(OUTPUT_DIR, "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        logging_steps=EVAL_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        save_total_limit=10,
        report_to="none",
        fp16=False,
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE),
            VisualLoggingCallback(),
        ],
    )

    logger.info("🚀 开始回归任务消融实验：%s", ABLATION_MODE)
    trainer.train()

    try:
        save_professional_plots(trainer.state.log_history, OUTPUT_DIR)
    except Exception as e:
        logger.warning("绘图失败，跳过绘图步骤。错误原因：%s", e)

    # 测试集最终评估
    test_results = trainer.predict(test_ds)

    print(f"\n{'═' * 60}")
    print(f"🏆 回归实验 [{ABLATION_MODE}] 最终报告")
    print(f"{'═' * 60}")

    target_metrics = ["loss", "mse", "rmse", "mae", "r2", "pearson_r", "spearman_rho"]
    for metric_name in target_metrics:
        value = test_results.metrics.get(f"test_{metric_name}", 0.0)
        display_name = "MSE (LOSS)" if metric_name == "loss" else metric_name.upper()
        print(f"➤ {display_name:15}: {value:.4f}")
    print("═" * 60)

    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_results.metrics, f, indent=4)

    # 保存测试集预测结果，方便后续画散点图、误差分布图和对比图。
    preds = np.asarray(test_results.predictions).reshape(-1)
    pred_df = test_df.copy()
    pred_df["pred_reg_label"] = preds
    pred_df["reg_error"] = pred_df["pred_reg_label"] - pred_df["label"]
    pred_df["reg_abs_error"] = np.abs(pred_df["reg_error"])
    pred_df.to_csv(os.path.join(OUTPUT_DIR, "test_predictions.csv"), index=False)

    experiment_info = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ablation_mode": ABLATION_MODE,
        "layer_index": LAYER_INDEX,
        "pooling_method": POOLING_METHOD,
        "model_name": MODEL_NAME,
        "data_path": DATA_PATH,
        "max_seq_len": MAX_SEQ_LEN,
        "num_epochs": NUM_EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "metrics": test_results.metrics,
    }

    with open(os.path.join(OUTPUT_DIR, "experiment_info.json"), "w", encoding="utf-8") as f:
        json.dump(experiment_info, f, indent=4, ensure_ascii=False)

    logger.info("测试集预测结果和实验信息已保存到：%s", OUTPUT_DIR)


if __name__ == "__main__":
    run_main()
