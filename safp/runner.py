"""三个训练入口共用的训练/验证/测试、完整保存与离线预测流程。"""  # 说明本模块负责三任务共用的训练、验证、测试、模型保存和推理流程。
from __future__ import annotations  # 延后解释类型注解，避免类尚未定义时就求值；不改变训练计算。

import copy  # 导入深复制工具，用于复制配置，防止训练时修改调用者的原配置。
import json  # 导入 JSON 读写工具，用于配置、模型信息及运行记录。
import math  # 导入数学函数，用于向上取整、有限数检查和阈值一致性比较。
import pickle  # 导入 pickle，仅为旧分析代码导出标准化器兼容文件。
import random  # 导入 Python 随机数模块，用于工作进程播种及断点随机状态恢复。
import re  # 导入正则表达式，限制实验输出目录名称中的字符。
import time  # 记录训练、验证和测试耗时。
import shutil  # 导入文件复制工具，用于保存本次实验使用的数据与源代码快照。
from contextlib import nullcontext  # 导入空上下文管理器，使全精度与混合精度共用同一段训练代码。
from datetime import datetime  # 导入时间对象，为运行目录和环境记录生成时间戳。
from pathlib import Path  # 导入 Path，以跨平台方式组合文件夹和文件路径。
from uuid import uuid4  # 导入随机 UUID，为自动生成的运行目录追加短标识，降低重名概率。
from zoneinfo import ZoneInfo  # 导入时区对象，明确运行时间戳使用 Asia/Shanghai。

import numpy as np  # 导入 NumPy，用于特征数组、批次拼接、标准化及随机状态处理。
import pandas as pd  # 导入 pandas，用于肽序列表格、预测结果和训练日志 CSV。
import torch  # 导入 PyTorch，用于张量、GPU、梯度、优化器及模型权重保存。
from sklearn.preprocessing import StandardScaler  # 导入 StandardScaler，将训练集特征或 AP 按均值和标准差变换。
from torch.utils.data import DataLoader, Dataset  # 导入 Dataset 与 DataLoader，实现逐样本访问和小批量装载。
from transformers import get_linear_schedule_with_warmup  # 导入 ESM 分词器及带预热的线性学习率调度器。

from .config import load_config, validate_config  # 导入配置检查函数，在开始训练或加载模型前检查参数是否合法。
from .data import load_prepared_splits, normalize_sequence  # 导入固定理化特征顺序、特征计算、已保存划分读取和序列规范化函数。
from .features import feature_names, compute_features, external_feature_metadata
from .tokenization import load_tokenizer, encode_residue_batch, validate_sequence_tokenization
from .losses import TaskObjective, classification_probabilities  # 导入任务损失模块，以及把 CE/EDL 原始分类输出转换为概率的函数。
from .metrics import evaluate_predictions, save_figures  # 导入逐样本预测指标计算和图形输出功能。
from .model import PeptideModel  # 导入三任务共享模型类；任务设置决定实际建立哪些预测头。
from .utils import (atomic_torch_save, environment_info, get_logger, json_safe,  # 开始导入安全保存、环境记录、日志及可 JSON 化数据转换工具。
                    scaler_from_dict, scaler_to_dict, seed_everything, sha256_file, write_json)  # 继续导入标准化器转换、随机播种、文件哈希和 JSON 保存工具。


class PeptideDataset(Dataset):
    """动态辅助特征 Dataset；physchem 键名保留以兼容现有模型调用。"""
    def __init__(self, frame, physchem, targets=None):
        self.frame = frame.reset_index(drop=True)
        self.physchem = np.asarray(physchem, dtype=np.float32)
        self.targets = np.zeros(len(frame), dtype=np.float32) if targets is None else np.asarray(targets, dtype=np.float32).reshape(-1)
        if len(self.targets) != len(frame) or self.physchem.ndim != 2 or self.physchem.shape[0] != len(frame) or self.physchem.shape[1] < 1:
            raise ValueError("样本、辅助特征和 AP 标签数量或维度不一致。")
        if not np.isfinite(self.physchem).all() or not np.isfinite(self.targets).all():
            raise ValueError("辅助特征或 AP 目标包含非有限值。")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return {"index": index, "sequence": row["sequence"], "physchem": self.physchem[index],
                "label": int(row["label"]) if "label" in row else 0, "reg_target": self.targets[index]}


class PeptideCollator:
    """按所选蛋白模型编码；实际残基数和顺序必须与输入严格一致。"""
    def __init__(self, tokenizer, max_length, backbone_family="esm"):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.backbone_family = backbone_family

    def __call__(self, rows):
        encoded = encode_residue_batch(self.tokenizer, [row["sequence"] for row in rows],
                                       self.max_length, self.backbone_family)
        return {**encoded,
                "physchem": torch.from_numpy(np.stack([row["physchem"] for row in rows])),
                "class_labels": torch.tensor([row["label"] for row in rows], dtype=torch.long),
                "reg_targets": torch.tensor([row["reg_target"] for row in rows], dtype=torch.float32),
                "indices": [row["index"] for row in rows]}


def resolve_device(requested="auto"):  # 解析用户设置的运行设备，默认 auto 根据 CUDA 可用性选择。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)  # auto 优先选 CUDA，否则 CPU；显式设备字符串直接转为 torch.device。
    if device.type == "cuda" and not torch.cuda.is_available():  # 检查用户要求 CUDA 时，当前 PyTorch 是否真的能够使用 CUDA。
        raise RuntimeError("指定了 CUDA，但当前 PyTorch 无法使用 GPU；请检查安装或指定 --device cpu。")  # CUDA 不可用时明确报错，不悄悄改变用户指定的设备。
    if device.type not in {"cpu", "cuda"}:  # 限制当前实现只接受 CPU 或 CUDA，避免在未适配设备上继续运行。
        raise ValueError("此版本支持 CPU 或 CUDA；device 可填 auto/cpu/cuda/cuda:0。")  # 给出支持的设备写法，例如 cpu、cuda 或 cuda:0。
    return device  # 返回已核查的设备对象，后续模型与批次都迁移到此处。


def _autocast(device, mode):  # 根据设备与精度设置生成前向计算上下文。
    if mode == "no":  # 判断是否关闭混合精度。
        return nullcontext()  # 关闭时返回空上下文，不改变模型的常规浮点计算方式。
    if device.type != "cuda":  # 开启混合精度时，检查当前设备是否是 CUDA。
        raise ValueError("fp16/bf16 仅在 CUDA 上启用；CPU 验证请用 mixed_precision=no。")  # 本版不在 CPU 上启用 fp16/bf16，提示改为全精度。
    if mode == "bf16" and not torch.cuda.is_bf16_supported():  # 选择 bf16 时额外查询 GPU 是否支持该类型。
        raise ValueError("当前 GPU 不支持 bfloat16。")  # 不支持 bf16 时停止，避免到训练计算时才产生不兼容错误。
    return torch.autocast(device_type="cuda", dtype=torch.float16 if mode == "fp16" else torch.bfloat16)  # 生成 CUDA autocast 上下文；fp16 用半精度，其余允许项用 bfloat16。


def _model_inputs(batch, device):  # 从批次字典筛选模型前向需要的四种张量，并迁移到运行设备。
    return {key: batch[key].to(device, non_blocking=True) for key in  # 对选中的每个张量调用 to(device)；允许条件满足时异步传输。
            ("input_ids", "attention_mask", "physchem", "residue_mask")}  # 只传 token、注意力掩码、理化特征和残基掩码，不把标签当作模型特征。


def _seed_worker(worker_id):  # 定义 DataLoader 子进程的随机初始化函数；worker_id 由加载器传入。
    worker_seed = torch.initial_seed() % 2**32  # 从 PyTorch 为该工作进程生成的种子导出 NumPy/Python 可用的 32 位种子。
    np.random.seed(worker_seed)  # 固定该工作进程的 NumPy 随机序列。
    random.seed(worker_seed)  # 固定该工作进程的 Python 随机序列，避免不同加载进程无序扰动复现。


def _loader(frame, phys_scaler, target_scaler, tokenizer, cfg, train=False, generator=None):
    # 辅助特征类型由配置确定，标准化器始终使用训练集拟合后保存的版本。
    features = phys_scaler.transform(compute_features(frame["sequence"], cfg)).astype(np.float32)
    raw = frame["ap"].to_numpy(dtype=float).reshape(-1, 1) if "ap" in frame else None
    targets = None if raw is None else (target_scaler.transform(raw) if target_scaler is not None else raw).reshape(-1)
    return DataLoader(PeptideDataset(frame, features, targets),
                      batch_size=cfg["training"]["train_batch_size" if train else "eval_batch_size"],
                      shuffle=train, drop_last=False, num_workers=cfg["training"]["num_workers"],
                      collate_fn=PeptideCollator(tokenizer, cfg["model"]["max_length"], cfg["model"].get("backbone_family", "esm")),
                      worker_init_fn=_seed_worker, generator=generator, pin_memory=torch.cuda.is_available(),
                      persistent_workers=False)


@torch.inference_mode()  # 关闭本函数内的梯度与部分自动求导开销，确保它只做推理。
def _predict(model, loader, frame, target_scaler, cfg, device, export_attention=False):  # 定义批量推理流程，可选择返回每条肽的残基池化注意力权重。
    model.eval()  # 把模型切换为评估模式，关闭 Dropout 等训练期随机行为。
    probs_all, reg_all, uncertainty_all, indices, attentions = [], [], [], [], []  # 建立各类输出与原行号的列表，逐批收集后再统一拼接。
    for batch in loader:  # 按加载器给出的顺序遍历所有批次。
        outputs = model(**_model_inputs(batch, device))  # 把四种输入移到设备并执行前向，得到分类、回归、注意力等输出。
        indices.extend(batch["indices"])  # 记录当前批次对应的原表行号，防止预测与样本错位。
        if outputs["class_logits"] is not None:  # 仅当模型具有分类头时处理类别输出。
            probs, uncertainty = classification_probabilities(outputs["class_logits"], cfg["loss"]["classification_loss"])  # 按配置转换概率：CE 用 Softmax，EDL 用 Dirichlet 均值并返回 u。
            probs_all.append(probs.float().cpu().numpy())  # 把本批次分类概率转到 CPU 的 NumPy 数组，加入收集列表。
            if uncertainty is not None:  # 判断是否确实有 EDL 的逐样本不确定性；普通 CE 返回 None。
                uncertainty_all.append(uncertainty.float().cpu().numpy())  # 收集 EDL 不确定性，不对普通分类器凭空生成该指标。
        if outputs["regression"] is not None:  # 仅当模型具有回归头时处理 AP 相关输出。
            reg_all.append(outputs["regression"].float().cpu().numpy())  # 收集回归头的 [B] 输出；启用目标标准化时，此刻仍是标准化 AP。
        if export_attention and outputs["attention"] is not None:  # 只有用户要求导出、且当前模型有注意力池化分支时提取残基权重。
            raw_weights = outputs["attention"].float().cpu()  # 把本批次 [B,L] 注意力权重转换为 CPU float32。
            for row, idx in enumerate(batch["indices"]):  # 遍历该批次内各条序列，并取得它在原表中的位置。
                sequence = frame.iloc[idx]["sequence"]  # 读出与当前注意力向量对应的原始肽序列。
                weights = raw_weights[row][batch["residue_mask"][row]].tolist()  # 只取真实残基位置的权重，移除 BOS、EOS 和补齐位置。
                attentions.append({"sample_id": str(frame.iloc[idx]["sample_id"]), "sequence": sequence,  # 为该序列建立注意力记录，保存样本编号和序列。
                                   "attention_type": "learned_residue_pooling_not_ESM_self_attention",  # 明确权重来自新增的残基池化模块，不是 ESM 内部的多头注意力矩阵。
                                   "residues": [{"position": i+1, "amino_acid": aa, "weight": w}  # 为每个残基保存从 1 开始的位置、氨基酸字母和数值权重。
                                                for i, (aa, w) in enumerate(zip(sequence, weights))]})  # 将序列字母与对应权重逐一配对，完成这条肽的注意力记录。
    result = frame.iloc[indices].reset_index(drop=True).copy()  # 按照实际收集的行号复制原表，确保结果中的真值和序列对应。
    result["length"] = result["sequence"].str.len()  # 新增 length 列，记录每条肽的真实氨基酸数量。
    if probs_all:  # 若收集到了分类输出，就创建分类结果列。
        probabilities = np.concatenate(probs_all)  # 把各批次概率沿样本维拼接成 [N,2]。
        if not np.isfinite(probabilities).all():  # 检查全部概率是否为有限数。
            raise FloatingPointError("分类推理结果含 NaN/无穷值。")  # 概率含 NaN/无穷值时停止，不把无效预测写成正常结果。
        result["prob_non_safp"] = probabilities[:, 0]  # 第 0 列保存为 Non-SAFP 概率。
        result["prob_safp"] = probabilities[:, 1]  # 第 1 列保存为 SAFP 概率。
        result["predicted_label"] = (probabilities[:, 1] > .5).astype(int)  # 用 P(SAFP)>0.5 判为正类；恰好 0.5 判负，与两类 argmax 的平局约定一致。
        result["predicted_class"] = np.where(result["predicted_label"] == 1, "SAFP", "Non-SAFP")  # 将数字预测标签映射为便于阅读的 SAFP/Non-SAFP 名称。
    if uncertainty_all:  # 若存在 EDL 不确定性输出，则增加对应结果列。
        result["edl_uncertainty"] = np.concatenate(uncertainty_all)  # 将各批次 u 拼接为逐样本 edl_uncertainty。
    if reg_all:  # 若收集到了回归输出，则创建 AP 结果列。
        pred = np.concatenate(reg_all).reshape(-1, 1)  # 拼接回归预测并整理为 [N,1]，满足 scaler 的接口。
        if target_scaler is not None:  # 判断训练时是否启用了 AP 标准化。
            pred = target_scaler.inverse_transform(pred)  # 使用训练集保存的均值与尺度反变换，恢复原始 AP 量纲。
        if not np.isfinite(pred).all():  # 检查反变换后的 AP 是否均为有限数。
            raise FloatingPointError("AP 推理结果含 NaN/无穷值。")  # 发现 NaN/无穷 AP 时停止，不输出无效的连续预测。
        result["predicted_ap"] = pred.reshape(-1)  # 将原始量纲的 AP 展平后保存为 predicted_ap。
        result["predicted_label_from_ap"] = (result["predicted_ap"] > cfg["class_threshold"]).astype(int)  # 另按 AP>分类阈值生成辅助类别；它不是分类头概率的替代值。
        if probs_all:  # 只有联合模型同时有分类头输出时，才能比较两个头的判断。
            result["head_disagreement"] = result["predicted_label"] != result["predicted_label_from_ap"]  # 记录分类头类别与 AP 阈值类别是否不同；True 表示两个任务头意见不一致。
    return result, attentions  # 返回逐样本预测表及可选的残基注意力记录列表。


def _selection_score(metrics, predictions, target_scaler, cfg):  # 把验证结果转换为用于早停和最佳模型选择的单一分数，越小越好。
    monitor = cfg["training"]["monitor"]  # 读取配置中指定的验证监测指标。
    if monitor == "auto":  # 若设置为 auto，则根据当前任务选择默认规则。
        monitor = {"classification": "nll", "regression": "rmse", "multitask": "joint_fixed"}[cfg["task"]]  # 分类选 NLL，回归选原 AP 的 RMSE，联合选固定 NLL+标准化 MSE。
    if monitor == "nll":  # 进入分类负对数似然指标分支。
        return float(metrics["classification"]["nll"]), monitor  # 返回验证分类 NLL 和指标名称，不使用测试集结果。
    if monitor == "rmse":  # 进入连续 AP 回归的 RMSE 指标分支。
        return float(metrics["regression"]["rmse"]), monitor  # 返回原 AP 量纲的验证 RMSE 及指标名称。
    scale = float(target_scaler.scale_[0]) if target_scaler is not None else 1.0  # 取训练集 AP 标准化尺度；未标准化时使用 1，不引入验证集统计量。
    mse = np.mean(((predictions["predicted_ap"] - predictions["ap"]) / scale) ** 2)  # 把原 AP 预测误差除以训练集尺度，再求平方均值，得到训练尺度 MSE。
    return float(metrics["classification"]["nll"] + mse), monitor  # 固定等权相加 NLL 与 MSE，不让可学习任务权重改变选模尺度。


def _capture_rng(generator):  # 捕获训练的各类随机状态，以便在完整 epoch 边界恢复。
    state = np.random.get_state()  # 获取 NumPy 随机生成器状态，包括算法名、整数状态和高斯缓存。
    return {"python": random.getstate(), "numpy_algorithm": state[0],  # 开始保存 Python 随机状态和 NumPy 随机算法名称。
            "numpy_keys": torch.tensor(state[1].astype(np.int64)), "numpy_position": state[2],  # 把 NumPy 整数状态转成可随 checkpoint 安全加载的张量，并保存状态位置。
            "numpy_has_gauss": state[3], "numpy_cached_gaussian": state[4],  # 保存 NumPy 高斯采样缓存标志和缓存值，避免恢复后随机序列偏移。
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],  # 保存 CPU Torch 和各 CUDA 设备的随机状态；无 GPU 时保存空列表。
            "loader": generator.get_state()}  # 保存训练加载器专用生成器状态，恢复后样本打乱顺序才能继续一致。


def _restore_rng(state, generator):  # 根据 checkpoint 中的状态恢复所有随机生成器。
    random.setstate(state["python"])  # 恢复 Python random 的内部状态。
    np.random.set_state((state["numpy_algorithm"], state["numpy_keys"].cpu().numpy().astype(np.uint32),  # 把保存的 NumPy 整数张量还原为 uint32 数组，并开始组装其状态元组。
                         state["numpy_position"], state["numpy_has_gauss"], state["numpy_cached_gaussian"]))  # 补齐 NumPy 的位置和高斯缓存状态，恢复完整随机生成器。
    torch.set_rng_state(state["torch"].cpu())  # 恢复 CPU PyTorch 随机状态，包括后续 Dropout 所需随机序列。
    if torch.cuda.is_available() and state["cuda"]:  # 只有 CUDA 可用且 checkpoint 有 GPU 随机状态时才恢复 CUDA 状态。
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])  # 将保存的各 GPU 状态恢复到对应 CUDA 随机生成器。
    generator.set_state(state["loader"].cpu())  # 恢复 DataLoader 的随机生成器，延续训练样本打乱顺序。


def _snapshot_source(run_dir):  # 保存本次运行使用的源文件快照及哈希，用于追溯和续训核验。
    project = Path(__file__).resolve().parents[1]  # 从当前 runner.py 的位置向上找到项目根目录。
    selected = list((project / "safp").glob("*.py")) + list(project.glob("*.py"))  # 收集 safp 包内与项目根目录的 Python 源文件。
    selected += [p for p in (project/"requirements.txt", project/"README_运行说明.md", project/"VERSION_NOTES.md") if p.exists()]  # 把存在的依赖清单、运行说明和版本说明也加入源文件快照。
    manifest = {}  # 创建相对文件名到 SHA-256 的映射。
    for source in selected:  # 逐个处理需要记录的源码或说明文件。
        relative = source.relative_to(project)  # 计算相对于项目根目录的路径，使快照保留原文件结构。
        dest = run_dir / "source_snapshot" / relative  # 把快照目标设置为当前 run 的 source_snapshot 下对应位置。
        dest.parent.mkdir(parents=True, exist_ok=True)  # 创建目标文件的父目录，支持 safp 等子目录。
        shutil.copy2(source, dest)  # 复制源文件及其元数据，不修改原项目文件。
        manifest[str(relative)] = sha256_file(source)  # 计算原文件内容的 SHA-256，登记到快照清单。
    write_json(run_dir / "source_manifest.json", manifest)  # 保存 source_manifest.json，后续续训用它核对代码是否改变。
    return manifest  # 返回源码哈希映射，最终实验信息也记录它。



def _snapshot_features(cfg, run_dir):
    """保存特征定义；外部结构表作为输入快照保存，不写入已有的数据划分 CSV。"""
    metadata = {"mode": cfg.get("features", {}).get("mode", "phys5"),
                "feature_order": feature_names(cfg), "standardizer_fit_split": "train"}
    if metadata["mode"] == "phys5_external_ss3":
        original = Path(cfg["features"]["external_ss_csv"]).expanduser().resolve()
        external = external_feature_metadata(cfg)
        target = run_dir / "features" / "external_ss3.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        # 保存相对位置使 run 文件夹可以整体迁移到另一台机器。
        cfg["features"]["external_ss_csv"] = "features/external_ss3.csv"
        metadata.update({"external": external, "snapshot_file": "features/external_ss3.csv",
                         "snapshot_sha256": sha256_file(target),
                         "external_ss_source": cfg["features"]["external_ss_source"]})
    write_json(run_dir / "feature_metadata.json", metadata)
    return metadata


def _runtime_feature_config(cfg, run_dir):
    """把保存的相对快照路径解析为当前 run 路径，并验证其 SHA-256。"""
    runtime = copy.deepcopy(cfg)
    if runtime.get("features", {}).get("mode", "phys5") != "phys5_external_ss3":
        return runtime
    metadata_path = Path(run_dir) / "feature_metadata.json"
    if not metadata_path.is_file():
        raise ValueError("外部结构特征 run 缺少 feature_metadata.json。")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("feature_order") != feature_names(cfg):
        raise ValueError("保存的结构特征列顺序与当前配置不一致。")
    if metadata.get("external_ss_source") != cfg["features"]["external_ss_source"]:
        raise ValueError("保存的结构预测器来源与当前配置不一致。")
    relative = Path(metadata.get("snapshot_file", ""))
    if relative.is_absolute() or ".." in relative.parts or not str(relative):
        raise ValueError("外部结构快照必须位于 run 内部。")
    snapshot = Path(run_dir) / relative
    if not snapshot.is_file() or sha256_file(snapshot) != metadata.get("snapshot_sha256"):
        raise ValueError("外部结构特征快照缺失或 SHA-256 不一致。")
    runtime["features"]["external_ss_csv"] = str(snapshot.resolve())
    return runtime


def _restore_scalers(saved, cfg):
    """按完整列名与维度验证标准化器，拒绝把不同特征实验混用。"""
    names = feature_names(cfg)
    if saved.get("feature_order") != names or saved.get("fit_split") != "train":
        raise ValueError("辅助特征列顺序或标准化器拟合划分记录不一致。")
    phys = scaler_from_dict(saved["physchem"])
    target = scaler_from_dict(saved["target"])
    if phys is None or int(phys.n_features_in_) != len(names):
        raise ValueError("保存的辅助特征标准化器维度不正确。")
    return phys, target


def _validate_resume_configuration(previous, requested, run_dir):
    """只忽略运行时写入的骨干结构；外部表原路径须具有相同字节内容。"""
    comparison = copy.deepcopy(previous)
    for key in ("esm_config", "backbone_config"):
        if key in comparison["model"] or key in requested["model"]:
            comparison["model"][key] = requested["model"].get(key)
    if previous.get("features", {}).get("mode") == "phys5_external_ss3":
        _runtime_feature_config(previous, run_dir)
        incoming = requested["features"].get("external_ss_csv")
        saved_path = previous["features"].get("external_ss_csv")
        if incoming != saved_path:
            metadata = json.loads((Path(run_dir) / "feature_metadata.json").read_text(encoding="utf-8"))
            candidate = Path(incoming).expanduser() if incoming else None
            if candidate is None or not candidate.is_file() or sha256_file(candidate) != metadata["snapshot_sha256"]:
                raise ValueError("续训使用的外部结构表与保存快照不同。")
            comparison["features"]["external_ss_csv"] = incoming
    if comparison != requested:
        raise ValueError("续训配置与原 run 不一致。使用原 train_config.json；改变配置应新开运行。")


def _memory_usage(device):
    if device.type != "cuda":
        return {"peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None}
    return {"peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}

def _optimizer(model, objective, cfg):
    """骨干/下游采用独立学习率；偏置、归一化和任务权重不施加 weight decay。"""
    head_lr = float(cfg["training"]["learning_rate"])
    backbone_lr = cfg["training"].get("backbone_learning_rate")
    backbone_lr = head_lr if backbone_lr is None else float(backbone_lr)
    backbone_ids = {id(parameter) for parameter in model.esm.parameters()}
    grouped = {("backbone", True): [], ("backbone", False): [], ("head", True): [], ("head", False): []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            family = "backbone" if id(parameter) in backbone_ids else "head"
            decay = parameter.ndim >= 2 and not name.endswith(".bias")
            grouped[(family, decay)].append(parameter)
    groups = []
    for (family, decay), parameters in grouped.items():
        if parameters:
            groups.append({"params": parameters, "lr": backbone_lr if family == "backbone" else head_lr,
                           "weight_decay": cfg["training"]["weight_decay"] if decay else 0.0,
                           "group_name": family + ("_decay" if decay else "_no_decay")})
    objective_parameters = [parameter for parameter in objective.parameters() if parameter.requires_grad]
    if objective_parameters:
        groups.append({"params": objective_parameters, "lr": head_lr, "weight_decay": 0.0,
                       "group_name": "task_weights_no_decay"})
    return torch.optim.AdamW(groups, lr=head_lr)


def _new_run_dir(cfg):  # 为一次新实验创建独立输出目录，避免与已有 run 混写。
    name = cfg.get("run_name")  # 读取用户指定的 run_name，未指定时为 None。
    if name is None:  # 若未指定名称，则自动构造名称。
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")  # 按上海时区生成年月日和时分秒时间戳。
        name = f"{cfg['task']}_{stamp}_{uuid4().hex[:6]}"  # 把任务名、时间戳和短 UUID 拼成运行名称。
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:  # 只允许普通文件名字符，并拒绝 . 或 .. 这种目录跳转名称。
        raise ValueError("run_name 只能包含字母、数字、点、下划线和连字符。")  # 运行名不合要求时停止，提示合法字符范围。
    path = Path(cfg["output_root"]).resolve() / name  # 把输出根目录转为绝对路径后追加运行名称。
    path.mkdir(parents=True, exist_ok=False)  # 禁止覆盖已有实验。  # 新建运行目录；exist_ok=False 使已有同名目录直接报错而非覆盖。
    return path  # 返回本次新运行的完整目录路径。


def run_training(cfg, resume_from=None):
    """训练全部 epochs 或早停；恢复最佳验证 checkpoint 后只评估一次测试集。

    resume_from 仅接受本代码产生的 checkpoints/last.pt（完整 epoch 边界）。
    不允许在恢复时改变模型/损失/数据/epoch 调度；需要新设置应另开实验。
    """
    session_started = time.perf_counter()
    cfg = copy.deepcopy(validate_config(cfg))
    torch.set_num_threads(cfg['training']['cpu_threads'])
    seed_everything(cfg['seed'], cfg['training']['deterministic'])
    device = resolve_device(cfg['training']['device'])
    _autocast(device, cfg['training']['mixed_precision'])
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    resume = None
    if resume_from:
        checkpoint = Path(resume_from).resolve()
        if checkpoint.is_dir():
            checkpoint = checkpoint / 'checkpoints' / 'last.pt'
        if checkpoint.name != 'last.pt' or checkpoint.parent.name != 'checkpoints':
            raise ValueError('断点续训请指定本代码的 checkpoints/last.pt 或其 run 目录。')
        run_dir = checkpoint.parent.parent
        previous = json.loads((run_dir / 'train_config.json').read_text(encoding='utf-8'))
        _validate_resume_configuration(previous, cfg, run_dir)
        cfg = previous
        splits, manifest = load_prepared_splits(run_dir / 'data_splits')
        resume = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if resume.get('kind') != 'training_epoch_checkpoint':
            raise ValueError('不是完整训练 checkpoint，不能用于续训。')
        if (run_dir / 'final_metrics.json').exists():
            raise ValueError('此 run 已完成测试评估。请保留现有结果，新实验使用新的 run。')
    else:
        splits, manifest = load_prepared_splits(cfg['data_dir'])
        if not math.isclose(float(manifest['classification_threshold']), cfg['class_threshold'], abs_tol=1e-12):
            raise ValueError('配置的 AP 分类阈值与保存划分不同，请统一后重新准备数据。')
        if cfg['task'] != 'regression' and splits['train']['label'].nunique() < 2:
            raise ValueError('分类训练集只有一个类别，请检查 AP 列和划分。')
        if cfg.get('features', {}).get('mode') == 'phys5_external_ss3':
            # 在创建run和训练前核对结构表覆盖，检查输入可用性不使用测试标签。
            for split_name, frame in splits.items():
                try:
                    compute_features(frame['sequence'], cfg)
                except ValueError as exc:
                    raise ValueError(f'{split_name} 划分的外部结构特征不完整或不合法：{exc}') from exc
        run_dir = _new_run_dir(cfg)
        snapshot = run_dir / 'data_splits'
        snapshot.mkdir()
        for filename in ['data_manifest.json'] + [manifest['splits'][name]['file'] for name in ('train', 'val', 'test')]:
            source = Path(cfg['data_dir']) / filename
            target = snapshot / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if (Path(cfg['data_dir']) / 'duplicate_report.csv').is_file():
            shutil.copy2(Path(cfg['data_dir']) / 'duplicate_report.csv', snapshot / 'duplicate_report.csv')
    logger = get_logger(run_dir)
    logger.info('task=%s | device=%s | data_protocol=%s', cfg['task'], device, manifest.get('protocol', manifest.get('mode')))
    logger.info('split sizes: %s', {name: len(frame) for name, frame in splits.items()})
    if resume is None:
        write_json(run_dir / 'environment.json', environment_info())
    else:
        stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        write_json(run_dir / 'resume_environments' / f'environment_{stamp}.json', environment_info())
    split_fingerprint = {name: manifest['splits'][name]['sha256'] for name in ('train', 'val', 'test')}
    if resume is not None and resume['split_fingerprint'] != split_fingerprint:
        raise ValueError('续训划分与 checkpoint 记录不一致。')
    if resume is None:
        # 外部特征独立快照；拟合标准化器时只用训练集。
        feature_metadata = _snapshot_features(cfg, run_dir)
        runtime_cfg = _runtime_feature_config(cfg, run_dir)
        phys_scaler = StandardScaler().fit(compute_features(splits['train']['sequence'], runtime_cfg))
        target_scaler = None
        if cfg['task'] != 'classification' and cfg['loss']['standardize_target']:
            target_scaler = StandardScaler().fit(splits['train'][['ap']].to_numpy(dtype=float))
        write_json(run_dir / 'scalers.json', {'feature_order': feature_names(cfg), 'physchem': scaler_to_dict(phys_scaler), 'target': scaler_to_dict(target_scaler), 'fit_split': 'train'})
        with (run_dir / 'physchem_scaler.pkl').open('wb') as handle:
            pickle.dump(phys_scaler, handle)
        if target_scaler is not None:
            with (run_dir / 'target_scaler.pkl').open('wb') as handle:
                pickle.dump(target_scaler, handle)
        model = PeptideModel(cfg, initialize_pretrained=True)
        cfg['model']['backbone_config'] = model.export_backbone_config()
        if cfg['model'].get('backbone_family', 'esm') == 'esm':
            cfg['model']['esm_config'] = model.export_esm_config()
        tokenizer = load_tokenizer(cfg)
        # 只检查各划分输入序列的长度/残基对应，不读取测试标签进行选模。
        for frame in splits.values():
            validate_sequence_tokenization(tokenizer, frame['sequence'], cfg['model']['max_length'], cfg['model'].get('backbone_family', 'esm'))
        (run_dir / 'best_model').mkdir(exist_ok=True)
        tokenizer.save_pretrained(run_dir / 'best_model' / 'tokenizer')
        write_json(run_dir / 'train_config.json', cfg)
        source_fingerprint = _snapshot_source(run_dir)
    else:
        saved_scalers = json.loads((run_dir / 'scalers.json').read_text(encoding='utf-8'))
        phys_scaler, target_scaler = _restore_scalers(saved_scalers, cfg)
        runtime_cfg = _runtime_feature_config(cfg, run_dir)
        feature_metadata = json.loads((run_dir / 'feature_metadata.json').read_text(encoding='utf-8')) if (run_dir / 'feature_metadata.json').exists() else {'mode': 'phys5', 'feature_order': feature_names(cfg)}
        model = PeptideModel(cfg, initialize_pretrained=False)
        tokenizer = load_tokenizer(cfg, run_dir / 'best_model' / 'tokenizer', local_files_only=True)
        source_fingerprint = json.loads((run_dir / 'source_manifest.json').read_text(encoding='utf-8'))
        project = Path(__file__).resolve().parents[1]
        for filename, digest in source_fingerprint.items():
            if filename.endswith('.py') and (not (project / filename).is_file() or sha256_file(project / filename) != digest):
                raise ValueError(f'续训源码与原 run 不同：{filename}。请使用 source_snapshot 中的代码。')
    model.to(device)
    objective = TaskObjective(cfg).to(device)
    logger.info('parameters=%s', model.parameter_summary())
    generator = torch.Generator().manual_seed(cfg['seed'])
    train_loader = _loader(splits['train'], phys_scaler, target_scaler, tokenizer, runtime_cfg, train=True, generator=generator)
    val_loader = _loader(splits['val'], phys_scaler, target_scaler, tokenizer, runtime_cfg)
    optimizer = _optimizer(model, objective, cfg)
    accumulation = cfg['training']['gradient_accumulation_steps']
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = steps_per_epoch * cfg['training']['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * cfg['training']['warmup_ratio']), num_training_steps=total_steps)
    amp_scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and cfg['training']['mixed_precision'] == 'fp16')
    history, best_score, best_epoch, bad_epochs, global_step, start_epoch = ([], math.inf, 0, 0, 0, 0)
    if resume is not None:
        model.load_state_dict(resume['model_state'], strict=True)
        objective.load_state_dict(resume['objective_state'], strict=True)
        optimizer.load_state_dict(resume['optimizer_state'])
        scheduler.load_state_dict(resume['scheduler_state'])
        amp_scaler.load_state_dict(resume['amp_state'])
        history, best_score, best_epoch = (resume['history'], resume['best_score'], resume['best_epoch'])
        bad_epochs, global_step, start_epoch = (resume['bad_epochs'], resume['global_step'], resume['epoch'])
        _restore_rng(resume['rng'], generator)
        logger.info('从 epoch %d 边界恢复；总计划 epochs=%d 不变。', start_epoch, cfg['training']['epochs'])
    trainable = [p for p in list(model.parameters()) + list(objective.parameters()) if p.requires_grad]
    training_started = time.perf_counter()
    for epoch in range(start_epoch, cfg['training']['epochs']):
        if bad_epochs >= cfg['training']['patience']:
            break
        model.train()
        objective.train()
        optimizer.zero_grad(set_to_none=True)
        running, detail_sums, seen = (0.0, {}, 0)
        for step, batch in enumerate(train_loader):
            batch_n = len(batch['indices'])
            group_start = step // accumulation * accumulation
            group_end = min(group_start + accumulation, len(train_loader))
            group_n = sum((min(cfg['training']['train_batch_size'], len(splits['train']) - j * cfg['training']['train_batch_size']) for j in range(group_start, group_end)))
            with _autocast(device, cfg['training']['mixed_precision']):
                outputs = model(**_model_inputs(batch, device))
                loss, details = objective(outputs, batch['class_labels'].to(device), batch['reg_targets'].to(device), epoch=epoch + step / len(train_loader))
            amp_scaler.scale(loss * (batch_n / group_n)).backward()
            running += float(loss.detach()) * batch_n
            seen += batch_n
            for key, value in details.items():
                detail_sums[key] = detail_sums.get(key, 0.0) + float(value.detach()) * batch_n
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg['training']['max_grad_norm'], error_if_nonfinite=not amp_scaler.is_enabled())
                old_scale = amp_scaler.get_scale()
                amp_scaler.step(optimizer)
                amp_scaler.update()
                if amp_scaler.get_scale() >= old_scale:
                    scheduler.step()
                    global_step += 1
                    objective.constrain_parameters()
                optimizer.zero_grad(set_to_none=True)
        val_predictions, _ = _predict(model, val_loader, splits['val'], target_scaler, cfg, device)
        val_metrics = evaluate_predictions(val_predictions)
        score, monitor = _selection_score(val_metrics, val_predictions, target_scaler, cfg)
        if not math.isfinite(score):
            raise FloatingPointError('验证指标非有限数，不能选择最佳模型。')
        record = {'epoch': epoch + 1, 'train_loss': running / seen, 'train_details': {k: v / seen for k, v in detail_sums.items()}, 'validation_score': score, 'selection_metric': monitor, 'validation_metrics': val_metrics, 'task_weights': objective.get_weight_state(), 'global_step': global_step, 'learning_rate': optimizer.param_groups[0]['lr'], 'learning_rates': {group['group_name']: group['lr'] for group in optimizer.param_groups}}
        history.append(json_safe(record))
        improved = score < best_score - cfg['training']['min_delta']
        if improved:
            best_score, best_epoch, bad_epochs = (score, epoch + 1, 0)
            atomic_torch_save({'kind': 'best_validation_checkpoint', 'model_state': model.state_dict(), 'objective_state': objective.state_dict(), 'epoch': best_epoch, 'validation_score': best_score, 'split_fingerprint': split_fingerprint}, run_dir / 'best_model' / 'model.pt')
            val_predictions.to_csv(run_dir / 'validation_predictions.csv', index=False)
            write_json(run_dir / 'best_model' / 'selection.json', {'epoch': best_epoch, 'score': best_score, 'metric': monitor, 'validation_metrics': val_metrics})
        else:
            bad_epochs += 1
        write_json(run_dir / 'training_history.json', history)
        pd.json_normalize(history).to_csv(run_dir / 'training_history.csv', index=False)
        write_json(run_dir / 'task_weight_history.json', [{'epoch': h['epoch'], **h['task_weights']} for h in history])
        atomic_torch_save({'kind': 'training_epoch_checkpoint', 'model_state': model.state_dict(), 'objective_state': objective.state_dict(), 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(), 'amp_state': amp_scaler.state_dict(), 'epoch': epoch + 1, 'best_score': best_score, 'best_epoch': best_epoch, 'bad_epochs': bad_epochs, 'global_step': global_step, 'history': history, 'split_fingerprint': split_fingerprint, 'rng': _capture_rng(generator)}, run_dir / 'checkpoints' / 'last.pt')
        logger.info('epoch=%d | train_loss=%.6f | val_%s=%.6f | best_epoch=%d | patience=%d/%d', epoch + 1, running / seen, monitor, score, best_epoch, bad_epochs, cfg['training']['patience'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_started
    best = torch.load(run_dir / 'best_model' / 'model.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best['model_state'], strict=True)
    objective.load_state_dict(best['objective_state'], strict=True)
    test_loader = _loader(splits['test'], phys_scaler, target_scaler, tokenizer, runtime_cfg)
    test_started = time.perf_counter()
    predictions, attention = _predict(model, test_loader, splits['test'], target_scaler, cfg, device, cfg['output']['save_attention'])
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    test_seconds = time.perf_counter() - test_started
    predictions.to_csv(run_dir / 'test_predictions.csv', index=False)
    final_metrics = {'task': cfg['task'], 'best_epoch': best['epoch'], 'validation_selection_score': best['validation_score'], 'data_protocol': manifest.get('protocol', manifest.get('mode')), 'split_fingerprint': split_fingerprint, 'test': evaluate_predictions(predictions)}
    if attention:
        write_json(run_dir / 'test_attention.json', attention)
    if cfg['output']['plots']:
        save_figures(predictions, run_dir / 'figures', history)
    resources = {'training_seconds': training_seconds, 'test_inference_seconds': test_seconds,
                 'session_total_seconds': time.perf_counter() - session_started,
                 'timing_scope': 'current invocation; training_seconds includes training and validation, not historical sessions',
                 'resumed': resume is not None, 'epochs_completed_this_session': len(history) - start_epoch,
                 'device': str(device), **_memory_usage(device)}
    write_json(run_dir / 'resource_metrics.json', resources)
    write_json(run_dir / 'experiment_info.json', {'software_version': '0.4.0rc1', 'backbone_family': cfg['model'].get('backbone_family', 'esm'), 'tuning_mode': cfg['model'].get('tuning_mode', 'lora'), 'feature_mode': cfg.get('features', {}).get('mode', 'phys5'), 'feature_metadata': feature_metadata, 'resources': resources, 'task': cfg['task'], 'created_or_finished_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'best_epoch': best['epoch'], 'trained_epochs': len(history), 'seed': cfg['seed'], 'split_fingerprint': split_fingerprint, 'parameters': model.parameter_summary(), 'layer_index': cfg['model']['layer_index'], 'classification_loss': cfg['loss']['classification_loss'], 'task_weights_at_best': objective.get_weight_state(), 'source_fingerprint': source_fingerprint, 'model_sha256': sha256_file(run_dir / 'best_model' / 'model.pt'), 'standardizers_fit_split': 'train', 'selection_data': 'validation only', 'test_used_for_model_selection': False})
    write_json(run_dir / 'final_metrics.json', final_metrics)
    logger.info('完成：最佳 epoch=%d；测试指标=%s', best['epoch'], json.dumps(json_safe(final_metrics['test']), ensure_ascii=False))
    logger.info('输出目录：%s', run_dir)
    return run_dir


def load_run(run_dir, device="cpu"):
    """恢复完整 run；骨干、tokenizer、标准化器和外部特征快照均可离线加载。"""
    path = Path(run_dir).resolve()
    # 兼容旧 ESM run 缺少本轮新增字段的配置，但仍严格加载所有模型权重。
    cfg = load_config(path / "train_config.json")
    scalers = json.loads((path / "scalers.json").read_text(encoding="utf-8"))
    phys_scaler, target_scaler = _restore_scalers(scalers, cfg)
    runtime_cfg = _runtime_feature_config(cfg, path)
    info_path = path / "experiment_info.json"
    checkpoint_path = path / "best_model" / "model.pt"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if sha256_file(checkpoint_path) != info["model_sha256"]:
            raise ValueError("model.pt 的 SHA256 与 experiment_info.json 不一致。")
    model = PeptideModel(cfg, initialize_pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(resolve_device(device)).eval()
    tokenizer = load_tokenizer(cfg, path / "best_model" / "tokenizer", local_files_only=True)
    return model, tokenizer, phys_scaler, target_scaler, runtime_cfg


def predict_dataframe(run_dir, frame, device="cpu", batch_size=64, export_attention=False,
                      external_ss_csv=None, external_ss_source=None):
    """预测新序列；外部 SS3 模式需提供覆盖这些序列且来自同一预测器的概率表。"""
    if len(frame) == 0 or "sequence" not in frame:
        raise ValueError("输入必须是非空且包含 sequence 列的数据表。")
    if int(batch_size) < 1:
        raise ValueError("batch_size 必须为正整数。")
    frame = frame.copy().reset_index(drop=True)
    frame["sequence"] = frame["sequence"].map(normalize_sequence)
    if "sample_id" not in frame:
        frame.insert(0, "sample_id", [f"query_{i+1:06d}" for i in range(len(frame))])
    model, tokenizer, phys_scaler, target_scaler, cfg = load_run(run_dir, device)
    if external_ss_csv is not None or external_ss_source is not None:
        if cfg.get("features", {}).get("mode") != "phys5_external_ss3":
            raise ValueError("当前 run 不使用外部 SS3，不能为它指定结构概率表。")
        if external_ss_csv is None:
            raise ValueError("指定外部结构预测来源时也必须提供 external_ss_csv。")
        saved_source = cfg["features"]["external_ss_source"]
        if external_ss_source is not None and external_ss_source != saved_source:
            raise ValueError("新结构表的预测器来源与训练配置不一致；请使用相同版本和参数。")
        cfg["features"]["external_ss_csv"] = str(Path(external_ss_csv).expanduser().resolve())
        # compute_features 会再次核查概率、重复序列以及全部查询序列是否都有特征。
        external_feature_metadata(cfg)
    cfg["training"]["eval_batch_size"] = int(batch_size)
    cfg["training"]["num_workers"] = 0
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    loader = _loader(frame, phys_scaler, target_scaler, tokenizer, cfg)
    return _predict(model, loader, frame, target_scaler, cfg, resolve_device(device), export_attention)
