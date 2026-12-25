"""Historical model classes copied from user's integrated legacy source.
Only definitions; no training, directory creation, or logging side effects.
Fixed LAYER_INDEX=2, ABLATION_MODE=Full+Phys for the replay candidates.
"""
import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers.modeling_outputs import SequenceClassifierOutput

ABLATION_MODE = "Full+Phys"
LAYER_INDEX = 2

class LegacyClassificationESM(nn.Module):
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

class LegacyRegressionESM(nn.Module):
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
