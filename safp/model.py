"""三任务共用的蛋白语言模型、局部卷积、注意力池化与辅助特征网络。

支持 ESM、ProtBert、ProtT5 编码器，以及 frozen / lora / full 三种训练策略。
模型返回分类原始分数和回归值；概率转换与 AP 反标准化由训练、推理模块处理。
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import re
from typing import Any, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoConfig, BertConfig, BertModel, EsmConfig, EsmModel, T5Config, T5EncoderModel,
)


class PeptideModel(nn.Module):
    """共享特征网络；最后一层表示默认进入 CNN、注意力池化和任务头。

    initialize_pretrained=False 只重建结构，调用方必须随后严格加载完整权重。
    保留 self.esm 属性名，避免破坏原有检查点键名和调用接口；其内容也可为 BERT/T5。
    """

    VALID_TASKS = {"classification", "regression", "multitask"}
    VALID_MODES = {"A", "B", "C", "Full", "Full+Phys"}
    VALID_FAMILIES = {"esm", "protbert", "prott5"}
    VALID_TUNING_MODES = {"frozen", "lora", "full"}
    AUXILIARY_DIMS = {
        "phys5": 5,
        "phys5_ssprop3": 8,
        "phys5_aac20": 25,
        "phys5_external_ss3": 8,
    }

    def __init__(self, cfg: Mapping[str, Any], initialize_pretrained: bool = True):
        super().__init__()
        self.cfg = deepcopy(dict(cfg))
        mc = dict(cfg.get("model", {}))
        self.task = str(cfg.get("task", "multitask"))
        self.mode = str(mc.get("ablation_mode", "Full+Phys"))
        self.family = str(mc.get("backbone_family", "esm"))
        self.tuning_mode = str(mc.get("tuning_mode", "lora"))
        self.layer_index = int(mc.get("layer_index", -1))
        for value, allowed, name in (
            (self.task, self.VALID_TASKS, "task"),
            (self.mode, self.VALID_MODES, "ablation_mode"),
            (self.family, self.VALID_FAMILIES, "backbone_family"),
            (self.tuning_mode, self.VALID_TUNING_MODES, "tuning_mode"),
        ):
            if value not in allowed:
                raise ValueError(f"未知 {name}={value}; 可选 {sorted(allowed)}")

        source = str(mc.get("pretrained_model_name_or_path", "facebook/esm2_t6_8M_UR50D"))
        loading_args = {"local_files_only": bool(mc.get("local_files_only", False))}
        if mc.get("revision"):
            loading_args["revision"] = str(mc["revision"])
        config_classes = {"esm": EsmConfig, "protbert": BertConfig, "prott5": T5Config}
        expected_model_type = {"esm": "esm", "protbert": "bert", "prott5": "t5"}[self.family]
        # 通用结构字段优先；esm_config 是兼容旧版 ESM 检查点的读取入口。
        saved_config = mc.get("backbone_config")
        if saved_config is None:
            saved_config = mc.get("esm_config")
        if saved_config is not None:
            saved_config = dict(saved_config)
            if saved_config.get("model_type", expected_model_type) != expected_model_type:
                raise ValueError("保存的骨干结构与 backbone_family 不一致。")
            # 部分 Transformers 版本会用关键字参数覆盖字典中的 attention 设置。
            backbone_config = config_classes[self.family].from_dict(
                saved_config, attn_implementation=saved_config.get("attn_implementation")
            )
        elif initialize_pretrained:
            backbone_config = AutoConfig.from_pretrained(source, **loading_args)
        else:
            raise ValueError("离线重建需要 model.backbone_config（旧 ESM 可用 esm_config）。")
        if backbone_config.model_type != expected_model_type:
            raise ValueError(
                f"backbone_family={self.family} 要求 model_type={expected_model_type}，"
                f"实际为 {backbone_config.model_type}。"
            )
        self.backbone_config = backbone_config
        self.esm_config = backbone_config  # 仅为原调用方保留同一配置对象的兼容属性。
        self.backbone_hidden_dim = int(
            backbone_config.d_model if self.family == "prott5" else backbone_config.hidden_size
        )
        n_layers = int(
            backbone_config.num_layers if self.family == "prott5" else backbone_config.num_hidden_layers
        )
        if self.layer_index != -1 and not 0 <= self.layer_index <= n_layers:
            raise ValueError(f"layer_index 应为 -1 或 0…{n_layers}；0 对应嵌入输出。")
        model_classes = {"esm": EsmModel, "protbert": BertModel, "prott5": T5EncoderModel}
        model_kwargs = {} if self.family == "prott5" else {"add_pooling_layer": False}
        if initialize_pretrained:
            backbone = model_classes[self.family].from_pretrained(
                source, config=backbone_config, **model_kwargs, **loading_args
            )
        else:
            backbone = model_classes[self.family](backbone_config, **model_kwargs)

        if self.tuning_mode == "lora":
            lora_r = int(mc.get("lora_r", 16))
            lora_alpha = int(mc.get("lora_alpha", 32))
            lora_dropout = float(mc.get("lora_dropout", 0.1))
            if lora_r < 1 or lora_alpha < 1 or not 0 <= lora_dropout < 1:
                raise ValueError("LoRA 的 r/alpha 必须为正，dropout 必须处于 [0,1)。")
            backbone.requires_grad_(False)
            # T5 的投影层名为 q/k/v，ESM 和 BERT 使用 query/key/value。
            target_modules = ["q", "k", "v"] if self.family == "prott5" else ["query", "key", "value"]
            self.esm = get_peft_model(
                backbone,
                LoraConfig(
                    r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                    target_modules=target_modules, bias="none", inference_mode=False,
                ),
            )
            if not any("lora_" in name and p.requires_grad for name, p in self.esm.named_parameters()):
                raise RuntimeError("未找到可训练 LoRA 参数，请检查骨干与目标模块名。")
        else:
            self.esm = backbone
            # frozen 训练下游网络；full 则把全部骨干参数也交给优化器。
            self.esm.requires_grad_(self.tuning_mode == "full")
            if self.tuning_mode == "frozen":
                self.esm.eval()

        representation_dim = mc.get("representation_dim")
        if representation_dim is not None:
            if isinstance(representation_dim, bool) or not isinstance(representation_dim, int) or representation_dim < 1:
                raise ValueError("representation_dim 必须为正整数或 null。")
        self.hidden_dim = self.backbone_hidden_dim if representation_dim is None else representation_dim
        feature_mode = str(cfg.get("features", {}).get("mode", "phys5"))
        if feature_mode not in self.AUXILIARY_DIMS:
            raise ValueError(f"不支持辅助特征模式 {feature_mode}。")
        self.auxiliary_feature_dim = self.AUXILIARY_DIMS[feature_mode]
        self.use_cnn = self.mode in {"B", "Full", "Full+Phys"}
        self.use_attention = self.mode in {"C", "Full", "Full+Phys"}
        channels = int(mc.get("cnn_channels", 128))
        head_hidden = int(mc.get("head_hidden_dim", 256))
        head_dropout = float(mc.get("head_dropout", 0.5))
        if channels < 1 or head_hidden < 1 or not 0 <= head_dropout < 1:
            raise ValueError("CNN/预测头维度必须为正，head_dropout 必须处于 [0,1)。")
        self.feature_dim = self.hidden_dim + (3 * channels if self.use_cnn else 0)
        if self.mode == "Full+Phys":
            self.feature_dim += self.auxiliary_feature_dim

        # 所有下游层都在 CPU 上构造；独立重置 CPU 生成器后再恢复外层随机状态。
        # 这样，同一骨干维度下的 frozen/LoRA/full 会使用完全相同的下游初始化。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(cfg.get("seed", 42)))
            self.representation_projection = (
                nn.Identity() if representation_dim is None
                else nn.Linear(self.backbone_hidden_dim, self.hidden_dim)
            )
            if self.use_cnn:
                self.convolutions = nn.ModuleList(
                    [nn.Conv1d(self.hidden_dim, channels, k, padding=k // 2) for k in (3, 5, 7)]
                )
            if self.use_attention:
                self.attention_query = nn.Linear(self.hidden_dim, 1)
            self.fusion_norm = nn.LayerNorm(self.feature_dim) if self.use_cnn else nn.Identity()

            def head(output_dim: int) -> nn.Module:
                return nn.Sequential(
                    nn.Linear(self.feature_dim, head_hidden), nn.LayerNorm(head_hidden),
                    nn.ReLU(), nn.Dropout(head_dropout), nn.Linear(head_hidden, output_dim),
                )

            self.classification_head = head(2) if self.task in {"classification", "multitask"} else None
            self.regression_head = head(1) if self.task in {"regression", "multitask"} else None

    def train(self, mode: bool = True):
        """切换下游训练状态时，完全冻结的骨干始终维持 eval。"""
        super().train(mode)
        if self.tuning_mode == "frozen":
            self.esm.eval()
        return self

    def export_backbone_config(self) -> dict[str, Any]:
        """导出用于完整检查点离线重建的模型结构，不包含权重。"""
        saved = deepcopy(self.backbone_config.to_dict())
        # Transformers 的普通 to_dict 会省略已选择的 attention 实现。
        # 显式保存，避免 BERT 离线恢复时由 SDPA 切换为 eager，造成额外数值差异。
        saved["attn_implementation"] = self.backbone_config._attn_implementation
        return saved

    def export_esm_config(self) -> dict[str, Any]:
        """旧版调用接口；新训练记录应使用 export_backbone_config。"""
        return self.export_backbone_config()

    def parameter_summary(self) -> dict[str, int | str]:
        """分别统计骨干、LoRA、下游可训练参数，不把注册参数等同实际梯度。"""
        backbone_trainable = sum(p.numel() for p in self.esm.parameters() if p.requires_grad)
        lora_trainable = sum(
            p.numel() for name, p in self.esm.named_parameters() if "lora_" in name and p.requires_grad
        )
        downstream_trainable = sum(
            p.numel() for name, p in self.named_parameters() if not name.startswith("esm.") and p.requires_grad
        )
        unused_upper_lora = 0
        if self.layer_index != -1:
            pattern = r"encoder\.block\.(\d+)\." if self.family == "prott5" else r"encoder\.layer\.(\d+)\."
            for name, parameter in self.esm.named_parameters():
                layer_match = re.search(pattern, name)
                if parameter.requires_grad and "lora_" in name and layer_match and int(layer_match.group(1)) >= self.layer_index:
                    unused_upper_lora += parameter.numel()
        return {
            "backbone_family": self.family,
            "tuning_mode": self.tuning_mode,
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": backbone_trainable + downstream_trainable,
            "backbone_trainable": backbone_trainable,
            "downstream_trainable": downstream_trainable,
            "lora_trainable": lora_trainable,
            "backbone_lora_trainable": lora_trainable,
            "backbone_hidden_dim": self.backbone_hidden_dim,
            "representation_dim": self.hidden_dim,
            "feature_dim": self.feature_dim,
            "auxiliary_feature_dim": self.auxiliary_feature_dim if self.mode == "Full+Phys" else 0,
            "lora_above_selected_layer_without_gradient": unused_upper_lora,
        }

    @staticmethod
    def _validate_masks(input_ids: Tensor, attention_mask: Tensor, residue_mask: Tensor) -> Tensor:
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape or residue_mask.shape != input_ids.shape:
            raise ValueError("input_ids、attention_mask、residue_mask 必须为相同的 [B,L] 形状。")
        valid = residue_mask.bool()
        if torch.any(valid & ~attention_mask.bool()):
            raise ValueError("residue_mask 不能包含 attention_mask 标为 padding 的位置。")
        if torch.any(valid.sum(dim=1) == 0):
            raise ValueError("每条序列至少需要一个有效氨基酸残基。")
        return valid

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        physchem: Tensor | None = None,
        residue_mask: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        """返回任务预测和残基池化权重；physchem 保留原接口名但维度由特征配置决定。

        residue_mask 只标记真实氨基酸。attention 是新增池化模块的权重，
        不是蛋白语言模型内部的多头自注意力矩阵。A/B 使用均值池化并返回 None。
        """
        if residue_mask is None:
            raise ValueError("必须显式提供 residue_mask，不能将特殊标记当作氨基酸。")
        valid = self._validate_masks(input_ids, attention_mask, residue_mask)
        # 仅完全冻结时关闭骨干自动微分；LoRA 和 full 必须保留梯度路径。
        with torch.no_grad() if self.tuning_mode == "frozen" else nullcontext():
            backbone_output = self.esm(
                input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=self.layer_index != -1, return_dict=True,
            )
            hidden = (
                backbone_output.last_hidden_state if self.layer_index == -1
                else backbone_output.hidden_states[self.layer_index]
            )
        # 可选投影属于可训练下游；冻结骨干时它也必须位于 no_grad 上下文之外。
        hidden = self.representation_projection(hidden)
        mask = valid.unsqueeze(-1)
        weights = None
        if self.use_attention:
            scores = self.attention_query(hidden).squeeze(-1).float()
            scores = scores.masked_fill(~valid, torch.finfo(torch.float32).min)
            weights = F.softmax(scores, dim=1).masked_fill(~valid, 0.0)
            global_feature = (hidden * weights.unsqueeze(-1).to(hidden.dtype)).sum(dim=1)
        else:
            global_feature = (hidden * mask.to(hidden.dtype)).sum(dim=1) / valid.sum(dim=1, keepdim=True).to(hidden.dtype)
        pieces = [global_feature]
        if self.use_cnn:
            conv_input = (hidden * mask.to(hidden.dtype)).transpose(1, 2)
            for conv in self.convolutions:
                local = F.relu(conv(conv_input))
                local = local.masked_fill(~valid.unsqueeze(1), torch.finfo(local.dtype).min)
                pieces.append(local.max(dim=2).values)
        if self.mode == "Full+Phys":
            required_shape = (input_ids.shape[0], self.auxiliary_feature_dim)
            if physchem is None or physchem.shape != required_shape:
                raise ValueError(f"Full+Phys 需要形状为 {required_shape} 的标准化辅助特征。")
            pieces.append(physchem.to(hidden.dtype))
        features = self.fusion_norm(torch.cat(pieces, dim=-1))
        return {
            "class_logits": self.classification_head(features) if self.classification_head is not None else None,
            "regression": self.regression_head(features).squeeze(-1) if self.regression_head is not None else None,
            "attention": weights,
            "features": features,
        }
