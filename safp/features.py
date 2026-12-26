"""显式特征消融：原理化特征、组成型结构倾向、氨基酸组成或外部 SS3 概率。

结构倾向只按残基集合统计，不是实际二级结构预测；H/Turn/Sheet 三项可以重叠。
外部 SS3 需由用户指定的独立预测器生成，本模块不生成或伪造结构预测。
"""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .data import PHYS_FEATURE_NAMES, compute_physchem, normalize_sequence


FEATURE_MODES = frozenset({"phys5", "phys5_ssprop3", "phys5_aac20", "phys5_external_ss3"})
AAC_ORDER = "ACDEFGHIKLMNPQRSTVWY"  # AAC20 按固定顺序输出，训练和推理不按字母出现顺序重排。
SSPROP_NAMES = ["ssprop_helix_composition", "ssprop_turn_composition", "ssprop_sheet_composition"]
SSPROP_GROUPS = ("EMALK", "NPGSD", "VIYFWLT")  # 与 Biopython 1.84 的定义一致；L 同时计入第一、第三项。
EXTERNAL_COLUMNS = ("ss_h", "ss_e", "ss_c")  # 外部输入为 Helix / Strand / Coil 的每序列平均概率。
PROBABILITY_SUM_TOLERANCE = 1e-4  # 允许浮点导出舍入，但不会把任意三项分数自动归一化。


def _settings(cfg: Mapping) -> tuple[str, Mapping]:
    """读取完整配置；旧配置没有 features 节时沿用原来的五项特征。"""
    settings = cfg.get("features", {})
    if not isinstance(settings, Mapping):
        raise ValueError("features 必须是配置对象。")
    mode = settings.get("mode", "phys5")
    if mode not in FEATURE_MODES:
        raise ValueError(f"未知 features.mode={mode!r}；可选 {sorted(FEATURE_MODES)}。")
    return str(mode), settings


def feature_names(cfg: Mapping) -> list[str]:
    """返回显式特征的完整列顺序，供模型维度、标准化器和输出清单共同使用。"""
    mode, _ = _settings(cfg)
    names = list(PHYS_FEATURE_NAMES)
    if mode == "phys5_ssprop3":
        names.extend(SSPROP_NAMES)
    elif mode == "phys5_aac20":
        names.extend(f"aac_{aa}" for aa in AAC_ORDER)
    elif mode == "phys5_external_ss3":
        names.extend(f"external_{column}" for column in EXTERNAL_COLUMNS)
    return names


def _read_external_table(cfg: Mapping) -> tuple[dict[str, np.ndarray], dict]:
    """严格读取独立 SS3 结果，并保存实际读取字节的哈希用于复现。"""
    _, settings = _settings(cfg)
    raw_path = settings.get("external_ss_csv")
    source = settings.get("external_ss_source")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("外部 SS3 模式必须填写 features.external_ss_csv。")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("外部 SS3 模式必须填写 features.external_ss_source，说明独立预测器及版本。")
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到外部 SS3 概率文件：{path}")
    payload = path.read_bytes()  # 从同一份字节解析与计算哈希，避免记录的文件与读入内容不一致。
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    try:
        header = [str(name).strip().lower() for name in next(reader)]
    except StopIteration as exc:
        raise ValueError("外部 SS3 文件为空，需提供 sequence,ss_h,ss_e,ss_c 表头。") from exc
    if len(header) != len(set(header)):
        raise ValueError("外部 SS3 文件包含重复列名。")
    required = {"sequence", *EXTERNAL_COLUMNS}
    if set(header) != required:
        raise ValueError("外部 SS3 文件只允许 sequence,ss_h,ss_e,ss_c 四列；禁止包含 AP、label 或其他额外字段。")
    sequence_index = header.index("sequence")
    probability_indices = [header.index(name) for name in EXTERNAL_COLUMNS]
    table: dict[str, np.ndarray] = {}
    duplicate_count = 0
    row_count = 0
    for row_number, row in enumerate(reader, start=2):
        if not row or not any(cell.strip() for cell in row):
            continue  # CSV 尾部的空白行没有样本意义，可以忽略。
        if len(row) != len(header):
            raise ValueError(f"外部 SS3 文件第 {row_number} 行的字段数与表头不一致。")
        row_count += 1
        try:
            sequence = normalize_sequence(row[sequence_index])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"外部 SS3 文件第 {row_number} 行的序列非法：{exc}") from exc
        try:
            values = np.asarray([float(row[index]) for index in probability_indices], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"外部 SS3 文件第 {row_number} 行缺失或包含非数值概率。") from exc
        if not np.isfinite(values).all() or np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError(f"外部 SS3 文件第 {row_number} 行的概率必须是 [0,1] 内有限数值。")
        if not np.isclose(values.sum(), 1.0, rtol=0.0, atol=PROBABILITY_SUM_TOLERANCE):
            raise ValueError(f"外部 SS3 文件第 {row_number} 行的 H/E/C 概率和必须为 1（容差 1e-4）。")
        if sequence in table:
            if not np.array_equal(table[sequence], values):
                raise ValueError(f"外部 SS3 文件中序列 {sequence} 出现冲突的重复概率。")
            duplicate_count += 1
            continue
        table[sequence] = values
    if not table:
        raise ValueError("外部 SS3 文件没有可使用的序列及概率记录。")
    metadata = {
        "mode": "phys5_external_ss3",
        "source": source.strip(),
        "path": str(path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "input_rows": row_count,
        "unique_sequences": len(table),
        "identical_duplicate_rows_ignored": duplicate_count,
        "columns": list(EXTERNAL_COLUMNS),
        "semantics": "per-sequence mean residue probabilities in H/E/C order",
        "probability_sum_tolerance": PROBABILITY_SUM_TOLERANCE,
        "provenance_note": "source is user-declared; it does not independently verify predictor training data or short-peptide validity",
    }
    return table, metadata


def external_feature_metadata(cfg: Mapping) -> dict:
    """外部特征返回可保存的来源信息；纯序列计算模式无需额外文件，返回空字典。"""
    mode, _ = _settings(cfg)
    if mode != "phys5_external_ss3":
        return {}
    _, metadata = _read_external_table(cfg)
    return metadata


def compute_features(sequences: Iterable[str], cfg: Mapping) -> np.ndarray:
    """生成未做数据集 z-score 的 float32 特征；标准化器仍只在训练集拟合。"""
    mode, _ = _settings(cfg)
    normalized = [normalize_sequence(sequence) for sequence in sequences]
    physical = compute_physchem(normalized)  # 五项既定物理描述及其固定单位缩放完全复用原实现。
    if mode == "phys5":
        return physical
    if mode == "phys5_external_ss3":
        table, _ = _read_external_table(cfg)
        missing = list(dict.fromkeys(sequence for sequence in normalized if sequence not in table))
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(f"外部 SS3 文件缺少 {len(missing)} 条所需序列，例如：{preview}。")
        extras = np.asarray([table[sequence] for sequence in normalized], dtype=np.float32).reshape(-1, 3)
    else:
        rows = []
        for sequence in normalized:
            counts = Counter(sequence)
            length = len(sequence)
            if mode == "phys5_ssprop3":
                rows.append([sum(counts[aa] for aa in group) / length for group in SSPROP_GROUPS])
            else:
                rows.append([counts[aa] / length for aa in AAC_ORDER])
        width = 3 if mode == "phys5_ssprop3" else 20
        extras = np.asarray(rows, dtype=np.float32).reshape(-1, width)
    result = np.concatenate([physical, extras], axis=1)
    if result.shape != (len(normalized), len(feature_names(cfg))) or not np.isfinite(result).all():
        raise ValueError("生成的显式特征维度或数值非法。")
    return result
