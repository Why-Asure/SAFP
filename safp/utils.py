"""文件、随机性和审计辅助函数。"""  # 说明此模块提供文件保存、随机性控制、日志和实验追溯工具。
from __future__ import annotations  # 延后解析类型注解，减轻类型定义顺序的约束。

import hashlib  # 导入哈希算法库，用 SHA-256 判断数据或代码字节是否改变。
import importlib.metadata  # 导入已安装包的元数据查询工具，记录实际依赖版本。
import json  # 导入 JSON 编解码工具，保存可读配置和实验信息。
import logging  # 导入标准日志模块，统一终端与文件日志格式。
import math  # 导入数学工具，用于检查数值是否有限。
import os  # 导入操作系统接口，配置 CUDA 确定性相关环境变量。
import platform  # 导入平台信息模块，记录操作系统和运行环境。
import random  # 导入 Python 随机数模块，固定其种子。
import sys  # 导入解释器信息和标准输出对象，用于环境记录与日志。
from pathlib import Path  # 导入 Path，以统一方式处理文件路径。

import numpy as np  # 导入 NumPy，用于数组、数值类型和随机数控制。
import torch  # 导入 PyTorch，用于随机种子、设备信息和模型状态保存。


def seed_everything(seed, deterministic=True):  # 定义统一播种函数，deterministic 决定是否要求确定性运算。
    # CUBLAS 在第一次 CUDA 矩阵运算前设置。  # 说明 cuBLAS 的工作空间配置应在第一次 CUDA 矩阵计算前设置。
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 环境变量尚未设置时指定确定性所需的 cuBLAS 工作空间；不覆盖已有值。
    random.seed(seed)  # 固定 Python random 的随机序列。
    np.random.seed(seed)  # 固定 NumPy 全局随机序列。
    torch.manual_seed(seed)  # 固定 PyTorch 随机种子，影响随机初始化和 Dropout 等操作。
    if torch.cuda.is_available():  # 检查 CUDA 是否可用，避免在无 GPU 环境中调用 CUDA 播种。
        torch.cuda.manual_seed_all(seed)  # 固定全部可见 GPU 的随机种子。
    torch.backends.cudnn.benchmark = not deterministic  # 要求确定性时关闭 cuDNN 自动寻找不同计算方案的 benchmark。
    torch.backends.cudnn.deterministic = deterministic  # 设置 cuDNN 的确定性选项，减少相同输入重复运行的差异。
    torch.use_deterministic_algorithms(deterministic)  # 要求 PyTorch 使用确定性算法；遇到无确定性实现的操作可能报错，而非保证跨硬件逐位相同。


def json_safe(value):  # 定义递归转换器，把日志中的张量、数组等转换为 JSON 可接受的类型。
    if isinstance(value, dict):  # 判断当前值是否为字典。
        return {str(k): json_safe(v) for k, v in value.items()}  # 把键转成字符串，并递归转换字典中的每个值。
    if isinstance(value, (list, tuple)):  # 判断是否为列表或元组等序列容器。
        return [json_safe(v) for v in value]  # 逐项递归处理并输出列表，便于 JSON 保存嵌套结构。
    if isinstance(value, Path):  # 判断是否为 Path 路径对象。
        return str(value)  # 把路径对象转换成文本路径。
    if isinstance(value, torch.Tensor):  # 判断是否为 PyTorch 张量。
        return json_safe(value.detach().cpu().tolist())  # 先脱离计算图并移到 CPU，再转成普通列表或标量并继续清理。
    if isinstance(value, np.ndarray):  # 判断是否为 NumPy 数组。
        return json_safe(value.tolist())  # 把数组转换成 Python 列表，递归处理其中的值。
    if isinstance(value, np.generic):  # 判断是否为 NumPy 标量，例如 np.float32 或 np.int64。
        return json_safe(value.item())  # 用 item 取得普通 Python 标量，再执行有限数等检查。
    if isinstance(value, float) and not math.isfinite(value):  # 识别 NaN、正无穷和负无穷等不能写入严格 JSON 的浮点值。
        return None  # 将这些无定义或无效值转换为 None，最终 JSON 表示为 null。
    return value  # 其他已兼容的值保持不变。


def write_json(path, value):  # 定义统一 JSON 保存函数，写入前做类型清理并使用临时文件替换。
    path = Path(path)  # 把传入路径规范化为 Path 对象。
    path.parent.mkdir(parents=True, exist_ok=True)  # 递归创建父目录；已存在的目录不重复报错。
    tmp = path.with_name(path.name + ".tmp")  # 构造与目标同目录的 .tmp 临时文件路径。
    tmp.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # 先递归清理数值，再用中文可读、两空格缩进和严格有限数格式写入 UTF-8 临时文件。
    tmp.replace(path)  # 写入结束后用临时文件替换目标，减少中途失败留下半个正式文件的风险。


def sha256_file(path):  # 定义计算文件 SHA-256 的工具函数。
    digest = hashlib.sha256()  # 创建空的 SHA-256 摘要累加器。
    with Path(path).open("rb") as handle:  # 以二进制方式打开文件，确保按实际字节计算而非文本解码结果。
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):  # 每次读取 1 MiB，读到空字节串表示结束，避免整份大模型文件读入内存。
            digest.update(chunk)  # 将当前数据块加入哈希状态。
    return digest.hexdigest()  # 返回完整文件的十六进制 SHA-256 字符串。


def atomic_torch_save(value, path):  # 定义模型/优化器状态的临时文件保存与替换流程。
    path = Path(path)  # 规范化目标路径。
    path.parent.mkdir(parents=True, exist_ok=True)  # 创建 checkpoint 所需父目录。
    tmp = path.with_name(path.name + ".tmp")  # 建立同目录临时权重文件名。
    torch.save(value, tmp)  # 先用 torch.save 将对象完整写入临时文件。
    tmp.replace(path)  # 保存成功后替换正式 checkpoint，避免直接覆盖时留下不完整模型文件。


def get_logger(run_dir):  # 为某次运行建立专用日志器，同时记录到屏幕和 software.log。
    logger = logging.getLogger("safp." + str(Path(run_dir).resolve()))  # 使用运行目录的绝对路径区分日志器名称，避免不同实验共享同一个日志器。
    logger.setLevel(logging.INFO)  # 把最低日志级别设为 INFO，记录正常训练进度和更严重消息。
    logger.propagate = False  # 禁止继续向上级日志器传播，减少一条日志重复打印。
    for handler in list(logger.handlers):  # 复制现有 handler 列表后逐个处理，避免迭代时修改原列表出现遗漏。
        handler.close()  # 关闭旧 handler，释放此前打开的日志文件等资源。
        logger.removeHandler(handler)  # 从日志器移除旧 handler，重复加载同一 run 时不重复输出。
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")  # 设置每行日志为时间、级别、消息三部分。
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(Path(run_dir) / "software.log", encoding="utf-8")):  # 创建终端 handler 和 UTF-8 文件 handler，让用户实时查看并保留日志。
        handler.setFormatter(formatter)  # 为当前 handler 应用统一日志格式。
        logger.addHandler(handler)  # 把 handler 注册到当前运行日志器。
    return logger  # 返回配置完成的 logger。


def environment_info():  # 采集当前解释器、依赖库、CUDA 和 GPU 信息，用于实验复现记录。
    versions = {}  # 初始化依赖名称到版本号的映射。
    for package in ("torch", "transformers", "peft", "numpy", "pandas", "scikit-learn", "scipy", "biopython", "matplotlib", "accelerate", "safetensors"):  # 遍历本项目训练和绘图实际依赖的主要库。
        try:  # 开始尝试读取某个包的安装版本。
            versions[package] = importlib.metadata.version(package)  # 查询该包实际安装的版本，而不是照抄 requirements 中的要求。
        except importlib.metadata.PackageNotFoundError:  # 捕获当前环境未安装该包的情况。
            versions[package] = None  # 未安装则记录 None，不让环境记录步骤中断整个流程。
    return {"python": sys.version, "platform": platform.platform(), "versions": versions,  # 开始返回 Python、操作系统平台和依赖版本字典。
            "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,  # 记录 CUDA 当前是否可用，以及 PyTorch 构建关联的 CUDA 版本。
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}  # 有 CUDA 时记录第一个可见 GPU 名称；无 GPU 时写 null。


def scaler_to_dict(scaler):  # 把已拟合 StandardScaler 转成可读、可迁移的普通字典。
    if scaler is None:  # 检查该任务是否本来就没有此标准化器，例如纯分类不需要 AP scaler。
        return None  # 没有 scaler 时返回 None，不伪造均值或标准差。
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "var": scaler.var_.tolist(),  # 保存逐维训练均值、有效缩放尺度和方差，数组转成普通列表。
            "n_features_in": int(scaler.n_features_in_), "n_samples_seen": int(scaler.n_samples_seen_)}  # 保存特征维数和拟合样本数，便于完整重建与审计。


def scaler_from_dict(data):  # 从已保存的字典重建 StandardScaler，不使用新数据重新拟合。
    if data is None:  # 检查保存记录是否表示该 scaler 未启用。
        return None  # 未启用则继续返回 None，与训练时保持一致。
    from sklearn.preprocessing import StandardScaler  # 在需要恢复 scaler 时导入 StandardScaler 类。
    scaler = StandardScaler()  # 建立空 StandardScaler，后面填入训练时的统计属性。
    scaler.mean_ = np.asarray(data["mean"], dtype=np.float64)  # 将保存的训练均值恢复为 float64 数组。
    scaler.scale_ = np.asarray(data["scale"], dtype=np.float64)  # 恢复训练时的逐维缩放尺度；常量特征的 scale 通常为 1。
    scaler.var_ = np.asarray(data["var"], dtype=np.float64)  # 恢复训练方差，保持 scaler 对象属性完整。
    scaler.n_features_in_ = int(data["n_features_in"])  # 恢复原输入特征数量。
    scaler.n_samples_seen_ = int(data["n_samples_seen"])  # 恢复拟合时看到的样本数量。
    if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all() or (scaler.scale_ <= 0).any():  # 检查均值与尺度有限，且尺度全部为正，防止除零或无效变换。
        raise ValueError("保存的标准化参数含有无效数值。")  # 发现无效标准化参数时停止加载，避免输出无法解释的预测。
    return scaler  # 返回与训练时统计参数相同的 scaler，可直接 transform/inverse_transform。
