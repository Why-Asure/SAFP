#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_adapter.py

把训练完成的 FULL+Phys 多任务模型包装成统一的批量预测接口。

要求 run_dir 中至少存在：
    best_model/model.safetensors   或 best_model/pytorch_model.bin
    scaler_info.json
    experiment_info.json（推荐）
    best_model/ tokenizer files（训练脚本已经 save_pretrained）

训练脚本必须是用户实际训练该 checkpoint 时使用的脚本，
例如：
    workflows/legacy_train/esm_multiframework_save_splits.py

重要：
1) 新序列的5维理化特征必须使用训练时的 phys scaler；
2) 回归头输出必须用训练时的 reg scaler inverse transform 回原始 AP 尺度；
3) 如果传入多个 run_dir，则输出 ensemble mean/std。
"""
from __future__ import annotations

import importlib.util
import sys
import os
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
from transformers import EsmTokenizer, EsmForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

try:
    from safetensors.torch import load_file as safe_load_file
except Exception:
    safe_load_file = None


def _load_python_module(path: str):
    path = str(Path(path).resolve())
    spec = importlib.util.spec_from_file_location("user_training_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import training script: {path}")
    module = importlib.util.module_from_spec(spec)
    # 让 dataclass 的字符串注解能通过模块名解析。
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def _load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_state_file(best_model_dir: Path) -> Path:
    candidates = [
        best_model_dir / "model.safetensors",
        best_model_dir / "pytorch_model.bin",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No model.safetensors/pytorch_model.bin found in {best_model_dir}"
    )


def _load_state_dict(path: Path):
    if path.suffix == ".safetensors":
        if safe_load_file is None:
            raise ImportError("Please install safetensors: pip install safetensors")
        return safe_load_file(str(path))
    return torch.load(str(path), map_location="cpu", weights_only=True)


class SingleRunPredictor:
    def __init__(
        self,
        training_script: str,
        run_dir: str,
        device: str = "cuda",
        batch_size: int = 256,
    ):
        self.training_script = str(training_script)
        self.run_dir = Path(run_dir)
        self.best_model_dir = self.run_dir / "best_model"
        self.batch_size = int(batch_size)

        if device == "cuda" and not torch.cuda.is_available():
            print("[WARN] CUDA unavailable; falling back to CPU.")
            device = "cpu"
        self.device = torch.device(device)

        self.mod = _load_python_module(self.training_script)
        self.scaler_info = _load_json(self.run_dir / "scaler_info.json")
        self.exp_info = _load_json(self.run_dir / "experiment_info.json")

        required_scalers = [
            "reg_scaler_mean", "reg_scaler_scale",
            "phys_scaler_mean", "phys_scaler_scale",
        ]
        missing = [k for k in required_scalers if k not in self.scaler_info]
        if missing:
            raise KeyError(
                f"{self.run_dir}/scaler_info.json missing keys: {missing}"
            )

        self.reg_mean = float(np.asarray(self.scaler_info["reg_scaler_mean"]).reshape(-1)[0])
        self.reg_scale = float(np.asarray(self.scaler_info["reg_scaler_scale"]).reshape(-1)[0])
        self.phys_mean = np.asarray(self.scaler_info["phys_scaler_mean"], dtype=np.float32)
        self.phys_scale = np.asarray(self.scaler_info["phys_scaler_scale"], dtype=np.float32)

        mode = self.exp_info.get("ablation_mode", getattr(self.mod, "ABLATION_MODE", "Full+Phys"))
        framework = self.exp_info.get("loss_framework", getattr(self.mod, "LOSS_FRAMEWORK", "Uncertainty"))
        model_name = self.exp_info.get("model_path", getattr(self.mod, "MODEL_NAME", None))
        model_name = os.environ.get("SAFP_LEGACY_BASE") or model_name
        if model_name is None:
            raise ValueError("MODEL_NAME/model_path cannot be resolved.")

        # tokenizer 优先用 best_model 中保存的文件
        tokenizer_source = self.best_model_dir if self.best_model_dir.exists() else model_name
        self.tokenizer = EsmTokenizer.from_pretrained(str(tokenizer_source))

        base_model = EsmForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        )

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=getattr(self.mod, "LORA_R", 16),
            lora_alpha=getattr(self.mod, "LORA_ALPHA", 32),
            lora_dropout=getattr(self.mod, "LORA_DROPOUT", 0.1),
            target_modules=getattr(
                self.mod, "LORA_TARGET_MODULES", ["query", "key", "value"]
            ),
            modules_to_save=["classifier"],
        )
        base_model = get_peft_model(base_model, lora_config)

        self.model = self.mod.MultiTaskAdvancedESM(
            esm_model=base_model,
            mode=mode,
            loss_framework=framework,
            hidden_dim=base_model.config.hidden_size,
            phys_dim=5,
            weighted_cls_weight=getattr(self.mod, "WEIGHTED_SUM_CLS_WEIGHT", 1.0),
            weighted_reg_weight=getattr(self.mod, "WEIGHTED_SUM_REG_WEIGHT", 0.5),
            gradnorm_alpha=getattr(self.mod, "GRADNORM_ALPHA", 1.5),
            gradnorm_lambda=getattr(self.mod, "GRADNORM_LAMBDA", 1.0),
        )

        state_file = _find_state_file(self.best_model_dir)
        state = _load_state_dict(state_file)
        # 完整权重必须逐项匹配训练结构，防止部分参数保持随机初始化。
        self.model.load_state_dict(state, strict=True)

        self.model.to(self.device)
        self.model.eval()
        self.max_len = int(getattr(self.mod, "MAX_LEN", 64))

    def _clean(self, seq: str) -> str:
        if hasattr(self.mod, "clean_sequence"):
            return self.mod.clean_sequence(seq)
        valid = set("ACDEFGHIKLMNPQRSTVWY")
        return "".join(x for x in str(seq).upper().strip() if x in valid)

    def _raw_phys(self, seq: str) -> np.ndarray:
        if not hasattr(self.mod, "extract_physchem_features"):
            raise AttributeError(
                "Training script must contain extract_physchem_features(sequence)."
            )
        return np.asarray(self.mod.extract_physchem_features(seq), dtype=np.float32)

    def predict(self, sequences: List[str]) -> Dict[str, np.ndarray]:
        seqs = [self._clean(s) for s in sequences]
        if any(len(s) == 0 for s in seqs):
            raise ValueError("Empty sequence after cleaning.")

        all_ap = []
        all_p = []

        with torch.no_grad():
            for start in range(0, len(seqs), self.batch_size):
                batch = seqs[start:start + self.batch_size]

                raw_phys = np.vstack([self._raw_phys(s) for s in batch]).astype(np.float32)
                scaled_phys = (raw_phys - self.phys_mean) / self.phys_scale

                enc = self.tokenizer(
                    batch,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(self.device)
                attention_mask = enc["attention_mask"].to(self.device)
                phys = torch.tensor(
                    scaled_phys,
                    dtype=torch.float32,
                    device=self.device,
                )

                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    phys_features=phys,
                )
                cls_logits, reg_logits = out.logits

                prob_sa = torch.softmax(cls_logits.float(), dim=1)[:, 1]
                reg_scaled = reg_logits.float().reshape(-1)

                ap_raw = (
                    reg_scaled.detach().cpu().numpy() * self.reg_scale
                    + self.reg_mean
                )
                all_ap.append(ap_raw)
                all_p.append(prob_sa.detach().cpu().numpy())

        return {
            "AP": np.concatenate(all_ap).astype(float),
            "P_SA": np.concatenate(all_p).astype(float),
        }


class EnsemblePredictor:
    def __init__(
        self,
        training_script: str,
        run_dirs: List[str],
        device: str = "cuda",
        batch_size: int = 256,
    ):
        if not run_dirs:
            raise ValueError("At least one --run_dir is required.")
        self.models = [
            SingleRunPredictor(
                training_script=training_script,
                run_dir=r,
                device=device,
                batch_size=batch_size,
            )
            for r in run_dirs
        ]

    def predict(self, sequences: List[str]) -> Dict[str, np.ndarray]:
        ap_runs = []
        p_runs = []
        for i, model in enumerate(self.models, 1):
            print(f"[Predict] model {i}/{len(self.models)} | n={len(sequences)}")
            out = model.predict(sequences)
            ap_runs.append(out["AP"])
            p_runs.append(out["P_SA"])

        ap_runs = np.vstack(ap_runs)
        p_runs = np.vstack(p_runs)

        return {
            "AP_mean": ap_runs.mean(axis=0),
            "AP_std": ap_runs.std(axis=0, ddof=1) if len(self.models) > 1 else np.zeros(ap_runs.shape[1]),
            "P_SA_mean": p_runs.mean(axis=0),
            "P_SA_std": p_runs.std(axis=0, ddof=1) if len(self.models) > 1 else np.zeros(p_runs.shape[1]),
        }
