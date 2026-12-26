# 模块文档开头：声明分类、回归、联合任务采用相同的数据字段、划分文件及哈希核查规则。
# 说明数据模块只负责数据整理和原始特征计算，不在这里拟合 StandardScaler。
# 明确标准化应由训练入口只使用 train 拟合；清洗不删未知残基、不截断肽，也不默认合并冲突 AP。
"""三项任务共用的数据契约：连续 AP、固定划分、可核查的文件哈希。

本模块不拟合标准化器。理化特征和 AP 的 StandardScaler 必须由训练入口
只在 train 上拟合。默认不删除未知残基，不对序列进行截断，不合并冲突 AP。
"""  # 结束模块说明字符串；这部分是文档，不是运行步骤。

from __future__ import annotations  # 延迟求值类型注解，允许使用 str | Path 等类型提示而不把它们当作训练计算。

import csv  # 导入标准 CSV 解析器，用来检查原始表头是否有重复字段。
import hashlib  # 导入哈希库，用于文件 SHA-256 和由序列生成稳定样本 ID。
import json  # 导入 JSON 工具，用于读写 manifest、清洗记录和重复 AP 数值列表。
import math  # 导入数学工具，主要用 isfinite 检查分类阈值是否为有限数。
import re  # 导入正则表达式工具，清理序列中的空格、制表符和换行。
import warnings  # 导入警告工具，对单一类别等非阻断情况发出说明。
from datetime import datetime, timezone  # 导入日期及 UTC 时区，用于保存数据准备的时间记录。
from pathlib import Path  # 导入 Path，统一处理 CSV 路径、目录与文件读写。
from typing import Any, Iterable  # 导入类型提示 Any 和 Iterable，说明输入可以是一般对象或可迭代序列集合。

import numpy as np  # 导入 NumPy，用于有限值检查、数值数组和固定数据类型。
import pandas as pd  # 导入 pandas，用于读取和整理肽序列、AP、类别标签及聚类编号表。
from sklearn.model_selection import GroupShuffleSplit, train_test_split  # 导入按组划分与随机划分函数，分别支持组独立和类别分层的数据协议。


AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")  # 定义允许的20种标准氨基酸单字母集合；frozenset 防止程序意外修改该规则。
PHYS_FEATURE_NAMES = [  # 开始定义五维理化特征的固定列顺序，训练和预测必须使用完全相同的顺序。
    "molecular_weight_div_1000",  # 第一维名称：分子量除以1000后的数值。
    "aromaticity",  # 第二维名称：芳香性，即 ProteinAnalysis 返回的 aromaticity。
    "instability_index_div_100",  # 第三维名称：不稳定指数除以100后的数值。
    "gravy",  # 第四维名称：平均疏水性 GRAVY。
    "isoelectric_point_div_10",  # 第五维名称：等电点除以10后的数值。
]  # 结束五项理化特征名称列表；后续 scaler 与模型按这个顺序解释输入。
SPLIT_NAMES = ("train", "val", "test")  # 固定三个数据集合的名称为 train、val、test，便于不同任务共用接口。
SEQUENCE_ALIASES = ("sequence", "feature", "seq", "peptide")  # 列出可自动识别的序列列别名；比较时会转小写，因此 Feature 也能识别。
AP_ALIASES = (  # 开始定义连续 AP 列的优先别名，兼容不同版本实验输出。
    "ap", "raw_label", "reg_label_raw", "label_raw", "aggregation_propensity",  # 接受 ap、raw_label、reg_label_raw、label_raw、aggregation_propensity 等原始分数列名。
    "ap_score",  # 补充接受 ap_score 作为连续 AP 列名。
)  # 结束 AP 列名别名元组；Label 在后续函数中作为备用选择处理。


def sha256_file(path: str | Path) -> str:  # 定义文件哈希函数，输入路径，返回该文件实际字节的 SHA-256 十六进制字符串。
    """计算实际字节的 SHA-256，避免三项任务误用不同划分。"""  # 函数说明：通过比较文件哈希，识别三项任务是否真正读取了同一份划分。
    digest = hashlib.sha256()  # 创建空的 SHA-256 摘要对象，后续逐块加入文件内容。
    with Path(path).open("rb") as handle:  # 以二进制只读方式打开文件，避免文本编码或换行转换改变哈希依据。
        for block in iter(lambda: handle.read(1024 * 1024), b""):  # 每次读取1 MiB，直到读到空字节串，避免一次性把大 CSV 全部载入内存。
            digest.update(block)  # 把当前字节块加入摘要，累计得到整个文件的哈希。
    return digest.hexdigest()  # 返回完整64位十六进制 SHA-256；文件任意字节变化通常都会改变它。


def normalize_sequence(sequence: Any) -> str:  # 定义单条序列规范化函数，输入可能是任意类型，成功后返回标准大写序列。
    """仅去除空白并转大写；非标准残基、空值均明确报错。"""  # 函数说明：只去空白、转大写；遇到空值或非法残基必须明确报错。
    if not isinstance(sequence, str):  # 先检查输入是否为字符串，避免把缺失值、数字等误解释成肽序列。
        raise ValueError(f"肽序列必须是非空字符串，收到 {sequence!r}。")  # 遇到非字符串输入时停止，并在错误信息中显示收到的对象。
    cleaned = re.sub(r"\s+", "", sequence).upper()  # 删除所有空白字符并转为大写；不会删除其他未知字符后改变原序列。
    if not cleaned:  # 检查清理后的序列是否为空，例如输入原本只有空格。
        raise ValueError("发现空肽序列；请修正输入文件，程序不会静默删除该样本。")  # 空序列直接报错，要求修正输入而不是静默丢弃样本。
    illegal = sorted(set(cleaned) - AMINO_ACIDS)  # 求出序列字符集合中不属于20种允许氨基酸的字符，并排序供提示使用。
    if illegal:  # 若发现至少一个非法字符，进入错误处理分支。
        raise ValueError(  # 构造包含原序列、非法字符和处理原则的 ValueError。
            f"序列 {sequence!r} 含非标准氨基酸字符 {illegal}。"  # 错误信息列出哪条序列包含哪些非标准字符，便于定位输入问题。
            "本实验仅接受 20 种标准氨基酸；程序不会删除字符后改变原序列。"  # 说明当前实验仅支持标准20种氨基酸，不会自动删掉字符来伪造新序列。
        )  # 结束非法残基错误信息，实际执行到这里时函数会抛出异常。
    return cleaned  # 所有检查通过后返回清理好的序列。


def _read_csv(path: str | Path) -> pd.DataFrame:  # 定义内部 CSV 读取函数，返回 DataFrame，并在读取阶段检查文件和表头。
    path = Path(path)  # 把输入路径转成 Path，后续可直接使用 is_file/open 等文件方法。
    if not path.is_file():  # 检查路径是否指向存在的普通文件。
        raise FileNotFoundError(f"未找到 CSV：{path}")  # 文件不存在时给出明确路径，避免后续出现难定位的读取错误。
    # 先检查原始表头，避免 pandas 将重复 AP 自动改名为 AP.1 后被静默忽略。  # 原注释解释为什么先读原始表头：防止重复 AP 被 pandas 自动改名后隐蔽地忽略。
    with path.open("r", encoding="utf-8-sig", newline="") as handle:  # 以支持 BOM 的 UTF-8 编码读取表头，newline='' 交给 csv 模块处理换行。
        header = next(csv.reader(handle), [])  # 读取第一行作为字段名；文件为空时得到空列表。
    stripped_header = [column.strip() for column in header]  # 去掉每个字段名前后的空白，以识别如 AP 与 ' AP ' 的重复。
    if not stripped_header or len(stripped_header) != len(set(stripped_header)):  # 同时检查表头是否为空，以及清理后的字段名是否重复。
        raise ValueError(f"CSV 表头为空或含重复列名：{path}")  # 空表头或重复表头停止处理，要求用户明确修正原文件。
    # keep_default_na=False 很重要：合法二肽 NA 不应被 pandas 当作缺失值。  # 原注释强调 NA 是合法肽序列，不能被 pandas 的默认缺失值规则吞掉。
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")  # 把所有列先按字符串读取，并关闭默认 NA 转换；数值 AP 稍后单独解析。
    if frame.empty:  # 检查只有表头、没有样本行的情况。
        raise ValueError(f"CSV 没有样本：{path}")  # 无样本 CSV 无法划分或训练，因此明确报错。
    stripped = [str(c).strip() for c in frame.columns]  # 再次将 DataFrame 的列名去掉首尾空白，保证后续列选择使用统一名称。
    if len(stripped) != len(set(stripped)):  # 核查列名规范化后是否仍存在重复。
        raise ValueError(f"CSV 列名去除空白后重复：{path}")  # 若列名清理产生歧义，则提示文件路径并停止。
    frame.columns = stripped  # 将规范化后的列名赋回数据表。
    return frame  # 返回尚未做序列/AP清洗的原始字符串表。


def _column_candidates(frame: pd.DataFrame, aliases: Iterable[str]) -> list[str]:  # 定义列别名筛选工具，从表中返回所有匹配指定别名的真实列名。
    allowed = set(aliases)  # 把别名转为集合，便于快速做成员判断。
    return [c for c in frame.columns if c.lower() in allowed]  # 按原表列顺序筛选，比较时不区分大小写，但返回原本的列名。


def _select_sequence_column(frame: pd.DataFrame, explicit: str | None) -> str:  # 定义序列列选择规则：显式指定优先，否则通过别名自动识别。
    if explicit is not None:  # 判断用户是否给了具体的序列列名。
        if explicit not in frame.columns:  # 显式列名必须确实存在于输入表中。
            raise ValueError(f"未找到指定序列列 {explicit!r}，可用列为 {list(frame.columns)}。")  # 指定列不存在时，列出可用字段帮助用户修正 --sequence-column。
        return explicit  # 显式列检查通过后直接采用，不再自动猜其他列。
    candidates = _column_candidates(frame, SEQUENCE_ALIASES)  # 未指定时，从 sequence/feature/seq/peptide 中寻找候选列。
    if not candidates:  # 检查是否一个可识别的序列列都没有。
        raise ValueError("未找到 sequence/Feature 序列列；请指定 --sequence-column。")  # 找不到序列列时要求用户显式指定字段。
    if len(candidates) > 1:  # 存在多个候选列时，不能直接假设它们内容相同。
        columns = [frame[c].map(normalize_sequence) for c in candidates]  # 把每个候选列都规范化，比较真实氨基酸序列而不是大小写和空格差异。
        if not all(columns[0].equals(other) for other in columns[1:]):  # 检查所有候选列是否逐行一致。
            raise ValueError(f"存在多个不一致的序列列 {candidates}；请指定 --sequence-column。")  # 多个序列字段不一致时拒绝自动选择，避免训练到错误输入。
    return candidates[0]  # 只有一个候选或多个候选完全一致时，使用第一个真实列名。


def _numeric_ap(series: pd.Series, column: str) -> pd.Series:  # 定义连续 AP 数值解析函数，返回 float64 Series，并保留明确的错误定位。
    try:  # 将数值转换放进异常处理，便于统一解释空值和非数字输入。
        # Python float 的文本往返能保留 float64 精度；部分 pandas 数值解析路径  # 原注释说明使用 Python float 的目的：保留 float64 文本往返精度。
        # 会使最后一位发生变化，导致重复导入 manifest 时 AP/CSV 字节漂移。  # 原注释指出末位漂移可能改变再次导出 CSV 的字节，进而改变 manifest 哈希。
        values = series.map(float).astype(np.float64)  # 逐项用 float 解析 AP，再统一为 float64；此处不做阈值二值化或标准化。
    except (ValueError, TypeError) as exc:  # 捕获 AP 字符串无法转换或类型不合适的情况。
        raise ValueError(f"AP 列 {column!r} 含缺失值或非数字；请提供原始连续 AP。") from exc  # 将底层异常转成明确的 AP 字段错误，同时保留原始异常链。
    invalid = ~np.isfinite(values.to_numpy())  # 找出 NaN、正无穷和负无穷；取反后的 invalid 为无效值位置掩码。
    if invalid.any():  # 只要存在一个非有限 AP，就进入错误分支。
        rows = (np.flatnonzero(invalid)[:5] + 2).tolist()  # 取前5个错误位置并加2，转换为包含表头的实际 CSV 行号。
        raise ValueError(f"AP 列 {column!r} 含 NaN/无穷值，CSV 行号示例：{rows}。")  # 在错误中给出这些行号，帮助修复源数据。
    return values  # 返回经过数值与有限性检查的连续 AP。


def _select_ap_column(frame: pd.DataFrame, explicit: str | None) -> str:  # 定义连续 AP 列选择规则，兼容旧字段，同时防止误用0/1类别标签。
    if explicit is not None:  # 优先处理用户显式给出的 AP 列名。
        if explicit not in frame.columns:  # 核查指定的 AP 字段是否存在。
            raise ValueError(f"未找到指定 AP 列 {explicit!r}，可用列为 {list(frame.columns)}。")  # 字段不存在则列出当前可用列名。
        candidates = [explicit]  # 将指定列作为唯一候选，避免后续自动选择覆盖用户决定。
    else:  # 未指定字段时使用自动识别分支。
        candidates = _column_candidates(frame, AP_ALIASES)  # 先寻找 ap/raw_label/reg_label_raw 等明确表示连续分数的列。
        if not candidates:  # 只有这些优先字段全不存在时，才考虑 Label。
            candidates = _column_candidates(frame, ("label",))  # 将 label/Label 作为备用候选，保留旧版 Feature/Label 数据格式兼容。
    if not candidates:  # 优先列和备用列均未找到时，说明无法确定连续 AP。
        raise ValueError(  # 构造缺少 AP 字段的详细错误信息。
            "未找到连续 AP 列。支持 AP/raw_label/reg_label_raw/Label，"  # 列出本代码能够识别的常用连续 AP 字段。
            "或通过 --ap-column 指定。只有 0/1 分类标签无法训练 AP 回归。"  # 说明可使用 --ap-column 指定，并强调0/1标签不能替代回归目标。
        )  # 结束缺失连续 AP 的异常构造。
    values = [_numeric_ap(frame[column], column) for column in candidates]  # 把所有候选 AP 列转换为有限 float64 数值，以便检查它们是否一致。
    if len(candidates) > 1 and not all(values[0].equals(v) for v in values[1:]):  # 多个候选列存在时逐行比较数值；不接受内容不同的歧义字段。
        raise ValueError(f"存在多个不一致的 AP 列 {candidates}；请指定 --ap-column。")  # 发现不同 AP 列不一致时要求明确指定来源。
    selected = candidates[0]  # 选择已经通过一致性检查的第一列。
    if selected.lower() == "label" and set(values[0].unique()).issubset({0.0, 1.0}):  # 若选择的是 Label 且所有值都属于0/1，判定其可能是类别标签而非原始 AP。
        raise ValueError(  # 构造误用二分类标签的错误信息。
            f"{selected!r} 仅包含 0/1，疑似分类标签，不能自动当作连续 AP。"  # 明确指出当前字段只有0/1，因此不能自动用作连续 AP。
            "请提供原始 AP/raw_label/reg_label_raw 列。"  # 提示应提供 AP/raw_label/reg_label_raw 等原始分数列。
        )  # 结束二分类标签误用异常。
    return selected  # 返回最终选定的 AP 列名，而不是已经解析后的数值本身。


def _stable_id(sequence: str) -> str:  # 定义由序列内容产生稳定样本 ID 的辅助函数。
    return "pep_" + hashlib.sha256(sequence.encode("ascii")).hexdigest()[:20]  # 将标准序列按 ASCII 编码、计算 SHA-256，取前20位并加 pep_ 前缀；同一序列得到同一 ID。


def read_peptide_table(  # 定义读入并规范化一份有监督肽数据表的主函数，后续展开其参数。
    path: str | Path,  # path 是需要读取的原始或旧版 CSV 路径。
    *,  # 星号要求后面的参数用名称传入，减少把列名或阈值按位置传错的风险。
    sequence_column: str | None = None,  # sequence_column 可显式指定序列列，None 时自动识别别名。
    ap_column: str | None = None,  # ap_column 可显式指定连续 AP 列，None 时按预定义规则选择。
    cluster_column: str | None = None,  # cluster_column 可指定已有聚类编号列；不传时寻找 cluster_id。
    threshold: float = 1.5,  # 分类阈值默认1.5，正类必须严格大于该值。
    conflict_policy: str = "error",  # 同序列 AP 冲突时默认 error；只有显式选择 mean 才会按均值聚合。
) -> tuple[pd.DataFrame, dict[str, Any]]:  # 函数返回规范化 DataFrame 与清洗报告两个对象。
    # 函数文档开头：说明其输出统一 sequence/ap/label 等字段。
    # 说明 mean 是用户明确决定后才应启用的标签聚合方式。
    # 提醒相同序列在不同条件下的测量不一定适合直接求均值，应先依据实验设计处理。
    """读取旧版或原始 CSV，生成 sequence/ap/label 等统一字段。

    conflict_policy='mean' 只应在使用者已决定聚合同序列测量值时显式启用；
    相同序列但不同实验条件的数据通常应先按实验设计在外部整理。
    """  # 结束数据读取主函数的说明字符串。
    if not math.isfinite(threshold):  # 检查阈值不是 NaN 或无穷，以免所有标签被错误构造。
        raise ValueError("分类阈值必须是有限数值。")  # 非法阈值直接报错。
    if conflict_policy not in {"error", "mean"}:  # 核查冲突处理策略只允许 error 或 mean。
        raise ValueError("conflict_policy 必须为 error 或 mean。")  # 未知策略报错，避免拼写错误导致意外的处理方式。
    source = _read_csv(path)  # 读取原始 CSV，完成文件存在性、表头和空表检查。
    seq_column = _select_sequence_column(source, sequence_column)  # 确定这份数据实际使用哪个序列字段。
    score_column = _select_ap_column(source, ap_column)  # 确定实际使用哪个连续 AP 字段，并防止字段歧义。
    sequences = []  # 创建存储规范化序列的列表，保持原始行顺序。
    for row_number, value in enumerate(source[seq_column], start=2):  # 逐行遍历序列列，行号从2开始对应 CSV 表头后的第一条记录。
        try:  # 对每条序列单独捕获清洗异常，以便附上文件和行号。
            sequences.append(normalize_sequence(value))  # 规范化当前序列并追加到列表；非法字符不被删除。
        except ValueError as exc:  # 捕获本行的序列检查失败。
            raise ValueError(f"{path} 第 {row_number} 行：{exc}") from exc  # 重新抛出带文件路径及实际 CSV 行号的错误，方便定位。
    frame = pd.DataFrame({"sequence": sequences, "ap": _numeric_ap(source[score_column], score_column)})  # 新建仅含标准 sequence 和原始连续 ap 的表；其他旧列不会无条件带入训练。
    if cluster_column is None:  # 未显式指定 cluster 列时尝试自动识别。
        cluster_candidates = _column_candidates(source, ("cluster_id",))  # 搜索大小写兼容的 cluster_id 字段。
        if len(cluster_candidates) > 1:  # 若找到多个 cluster_id 候选，则需要消除歧义。
            raise ValueError("存在多个 cluster_id 列；请指定 --cluster-column。")  # 要求用户明确指定 --cluster-column，避免误用组编号。
        cluster_column = cluster_candidates[0] if cluster_candidates else None  # 有唯一候选则采用；没有聚类字段则保持 None。
    if cluster_column is not None:  # 仅当有聚类字段时才执行簇信息处理。
        if cluster_column not in source:  # 显式或自动选定的 cluster 字段必须存在于原表。
            raise ValueError(f"指定 cluster 列不存在：{cluster_column}")  # 指定不存在的聚类列时停止。
        clusters = source[cluster_column].astype(str).str.strip()  # 将组编号转为字符串并去首尾空白，统一不同 CSV 的比较形式。
        if clusters.eq("").any():  # 检查是否存在空聚类编号。
            raise ValueError(f"{path} 的 cluster_id 存在空值。")  # 空组编号无法可靠判断组独立，因此报错。
        frame["cluster_id"] = clusters  # 把规范化的聚类编号加入输出表。
        assignments = frame.groupby("sequence", sort=False)["cluster_id"].nunique()  # 按规范化序列分组，统计每条序列被赋予多少个不同 cluster_id。
        inconsistent = assignments[assignments > 1]  # 筛出同一序列对应多个簇编号的异常分配。
        if not inconsistent.empty:  # 只要存在这种不一致，就不能简单保留第一条来掩盖问题。
            raise ValueError(  # 构造序列与聚类分配矛盾的错误。
                "同一规范化序列被分配到不同 cluster_id，不能选择性保留："  # 说明同一序列不能被选择性归入不同簇。
                f"{inconsistent.index[:5].tolist()}"  # 列出最多5条出现冲突的序列，供定位修正。
            )  # 结束聚类归属冲突异常。
    duplicate_records: list[dict[str, Any]] = []  # 创建逐组重复样本记录列表，之后会写入清洗报告。
    conflicts = []  # 创建存在不同 AP 的重复序列列表。
    duplicate_rows = frame.loc[frame.sequence.duplicated(keep=False)]  # 取出所有重复序列涉及的行，keep=False 会保留每组的全部重复记录供分析。
    for seq, group in duplicate_rows.groupby("sequence", sort=False):  # 只对重复子表按序列分组，避免反复扫描整个数据集。
        ap_values = group.ap.unique()  # 获取同一序列组内不同的 AP 数值。
        is_conflict = len(ap_values) > 1  # 不同 AP 超过1个就记为标签冲突，而不只是完全重复。
        if is_conflict:  # 判断当前重复序列是否存在 AP 冲突。
            conflicts.append(seq)  # 把冲突序列加入列表，稍后根据用户策略决定停止或聚合。
        duplicate_records.append({  # 开始为当前重复组记录处理依据。
            "sequence": seq,  # 记录发生重复的规范化序列。
            "input_rows": len(group),  # 记录这条序列原本出现的行数。
            "distinct_ap_values": json.dumps([float(v) for v in ap_values]),  # 将不同 AP 值转成普通浮点列表并存为 JSON 文本，便于 CSV 报告阅读。
            "action": "mean_explicitly_requested" if is_conflict else "keep_one_identical",  # 完全相同 AP 记为保留一条；冲突组记为显式均值聚合，error 策略稍后会在保存前终止。
        })  # 结束当前重复组的报告记录。
    if conflicts and conflict_policy == "error":  # 若存在冲突且策略为默认 error，则不继续生成训练数据。
        raise ValueError(  # 构造带冲突数量及处理建议的错误。
            f"发现 {len(conflicts)} 条相同序列具有冲突 AP，示例：{conflicts[:5]}。"  # 报告冲突序列总数和最多5个例子。
            "默认停止。请先核查实验条件和标签；确需按序列均值聚合时显式传入 --conflict-policy mean。"  # 要求先核对条件和标签；只有明确选择 mean 才可以改变数据标签。
        )  # 结束冲突 AP 异常，默认策略在此停止。
    if conflicts:  # 若有冲突且程序没有因 error 停止，说明用户已明确选择 mean。
        columns = {"ap": "mean"}  # 设置 AP 的组内聚合方式为均值。
        if "cluster_id" in frame:  # 如果存在 cluster_id，还需在聚合后保留簇信息。
            columns["cluster_id"] = "first"  # 同序列簇号前面已核验一致，因此保留首个簇号不会改变组归属。
        frame = frame.groupby("sequence", sort=False, as_index=False).agg(columns)  # 按序列聚合：AP 求均值，可选 cluster_id 保留首项，输出仍一条序列一行。
    else:  # 没有 AP 冲突时走单纯去重分支，不改变 AP 数值。
        frame = frame.drop_duplicates("sequence", keep="first").reset_index(drop=True)  # 同一序列只保留第一条并重置行索引；此时重复行的 AP 已确认完全相同。
    frame.insert(0, "sample_id", frame.sequence.map(_stable_id))  # 在第一列插入稳定 sample_id，便于跨任务和输出结果追踪同一肽。
    frame["label"] = (frame.ap > threshold).astype(np.int64)  # 按严格 AP>threshold 构造 int64 二分类标签；AP恰等于1.5时默认是负类。
    frame = frame[["sample_id", "sequence", "ap", "label"] + (["cluster_id"] if "cluster_id" in frame else [])]  # 固定输出列的顺序，并仅在有簇信息时附加 cluster_id。
    if frame.sample_id.duplicated().any():  # 检查截短哈希生成的样本 ID 是否发生碰撞。
        raise RuntimeError("样本哈希 ID 冲突，请保留原始文件并联系维护者。")  # 极少见的 ID 冲突会明确停止，避免不同序列被当成同一样本。
    report = {  # 开始构建数据清洗概要报告。
        "input_rows": len(source),  # 记录原 CSV 总行数。
        "output_rows": len(frame),  # 记录清洗与去重后的样本数。
        "normalized_sequence_rows": sum(a != b for a, b in zip(source[seq_column], sequences)),  # 统计因去空白或转大写而实际改变文本的序列行数。
        "duplicates_removed": len(source) - len(frame),  # 记录去重或聚合减少的行数。
        "conflicting_sequences": len(conflicts),  # 记录存在不同 AP 的重复序列组数量。
        "conflict_policy": conflict_policy,  # 保存本次明确采用的冲突处理策略。
        "sequence_column": seq_column,  # 记录实际选用的原序列字段名。
        "ap_column": score_column,  # 记录实际选用的原 AP 字段名。
        "cluster_column": cluster_column,  # 记录聚类列来源；没有时为 None。
        "duplicate_records": duplicate_records,  # 保留每条重复序列的具体 AP 和处理记录。
    }  # 结束清洗报告字典。
    return frame.reset_index(drop=True), report  # 返回从0开始编号的规范化表，以及清洗报告；此处仍没有拟合任何标准化器。


def compute_physchem(sequences: Iterable[str]) -> np.ndarray:  # 定义批量理化特征计算函数，输入序列集合，返回二维数值数组。
    """计算原实验定义的五项特征；此处固定缩放不等于训练集 z-score。"""  # 函数说明：先做固定单位缩放，这不同于稍后仅在训练集拟合的 z-score 标准化。
    try:  # 尝试按需加载理化特征库，未用此功能时无需提前创建 ProteinAnalysis。
        from Bio.SeqUtils.ProtParam import ProteinAnalysis  # 导入 Biopython 的 ProteinAnalysis，用于计算五项既定理化特征。
    except ImportError as exc:  # 捕获未安装 Biopython 的情况。
        raise ImportError("理化特征需要 Biopython，请先安装 requirements.txt。") from exc  # 给出安装 requirements.txt 的具体提示，并保留导入错误链。
    rows = []  # 创建每条肽的五维特征向量列表。
    for seq in sequences:  # 逐条处理输入肽序列，保持与输入样本一一对应的顺序。
        sequence = normalize_sequence(seq)  # 再次严格规范化序列，确保 ProteinAnalysis 不接收非法残基。
        analysis = ProteinAnalysis(sequence)  # 为当前肽创建理化分析对象，各项特征使用同一条序列。
        vector = [  # 开始构造按固定顺序排列的五维向量。
            analysis.molecular_weight() / 1000.0,  # 调用分子量计算，并除以1000，与项目原始特征定义一致。
            analysis.aromaticity(),  # 计算芳香性数值，作为向量第二维。
            analysis.instability_index() / 100.0,  # 计算不稳定指数并除以100，作为第三维。
            analysis.gravy(),  # 计算 GRAVY 平均疏水性，作为第四维。
            analysis.isoelectric_point() / 10.0,  # 计算等电点并除以10，作为第五维。
        ]  # 结束当前肽的五维特征列表。
        if not np.isfinite(vector).all():  # 检查所有特征都是有限数，防止 NaN/无穷传播到 scaler 和神经网络。
            raise ValueError(f"序列 {sequence} 的理化特征包含非有限值。")  # 异常时报告具体序列，帮助定位特征计算问题。
        rows.append(vector)  # 将通过检查的向量加入结果列表。
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)  # 转换为 float32 的[N,5]数组；N为输入肽数量，这里不计算训练集均值和方差。


def _check_fractions(val_fraction: float, test_fraction: float) -> None:  # 定义划分比例检查函数，确保训练、验证、测试都有剩余空间。
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):  # 要求验证和测试比例各自在(0,1)内，且两者之和小于1。
        raise ValueError("val/test 比例须大于 0，且二者之和小于 1。")  # 非法比例直接报错；训练比例由1−验证比例−测试比例得到。


def random_splits(  # 定义按分类标签进行分层随机划分的函数。
    frame: pd.DataFrame,  # frame 是已经规范化且去重的数据表。
    *,  # 后续参数须按名称传入，减少比例、seed和采样数混淆。
    seed: int = 42,  # 固定随机种子默认42，便于重复得到同一划分。
    val_fraction: float = 0.2,  # 验证集默认占全体样本的20%。
    test_fraction: float = 0.1,  # 测试集默认占全体样本的10%。
    balanced_per_class: int | None = None,  # 可选每类抽取数量；默认None保留全量数据，2000对应旧平衡4000消融设置。
) -> dict[str, pd.DataFrame]:  # 返回包含 train/val/test 三个 DataFrame 的字典。
    """按 AP 导出的类别分层；默认完整数据 70%/20%/10%。"""  # 函数说明：在没有显式平衡采样时，使用完整数据做约70/20/10类别分层划分。
    _check_fractions(val_fraction, test_fraction)  # 在实际分割前检查比例是否合法。
    if balanced_per_class is not None:  # 只有用户指定每类样本数时，才执行正负平衡下采样。
        if balanced_per_class < 1:  # 抽取数量至少为1。
            raise ValueError("balanced_per_class 必须大于 0。")  # 不接受0或负数的每类采样数。
        sizes = frame.label.value_counts()  # 统计当前表中每个类别拥有多少样本。
        if any(int(sizes.get(label, 0)) < balanced_per_class for label in (0, 1)):  # 核查正、负两类是否都满足指定采样数量；不存在的类别按0处理。
            raise ValueError(f"每类不足 {balanced_per_class} 个样本；不能完成明确指定的平衡采样。")  # 任一类别不足时停止，不偷偷放回采样或改变用户要求的数量。
        frame = pd.concat([  # 开始把正负类别各自抽取的子表拼成平衡数据表。
            frame[frame.label.eq(label)].sample(n=balanced_per_class, random_state=seed)  # 对当前类别无放回抽取指定数量，使用固定seed保证可复现。
            for label in (0, 1)  # 分别对负类0和正类1执行上述抽样。
        ], ignore_index=True)  # 拼接两类样本并重置索引，得到可选的平衡子集。
    try:  # 捕获后续分层拆分因样本不足等原因产生的异常。
        development, test = train_test_split(  # 第一次拆分：从全部或已平衡的数据中留出测试集。
            frame, test_size=test_fraction, random_state=seed, stratify=frame.label,  # 测试比例按全体计算，固定seed，并按label保持两类比例。
        )  # 结束第一次拆分，得到开发集 development 与测试集 test。
        train, val = train_test_split(  # 第二次拆分：仅从开发集内部取验证集。
            development, test_size=val_fraction / (1 - test_fraction),  # 把全体20%的验证目标换算为开发集内比例，例如0.2/0.9。
            random_state=seed, stratify=development.label,  # 再次固定seed，并在开发集类别上分层，避免验证划分失衡。
        )  # 结束第二次拆分，得到训练集和验证集。
    except ValueError as exc:  # 捕获无法按当前样本数和类别数量分层的情况。
        raise ValueError(  # 构造比底层异常更易理解的数据划分错误。
            "无法完成指定比例的分层划分，通常因为样本或某一类别太少。"  # 说明常见原因是总样本或某个类别样本太少。
            "请提供足够数据或显式指定已有划分；程序不会静默改为非分层随机划分。"  # 要求补足数据或显式提供原划分，不自动退化为另一种实验协议。
        ) from exc  # 保留底层异常链，便于进一步排查具体分层失败原因。
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}  # 返回三个集合，并分别重置索引；真正的样本身份仍由sample_id追踪。


def group_splits(  # 定义已有聚类编号的整体留出函数，不在此计算序列相似度。
    frame: pd.DataFrame,  # 输入为包含 cluster_id 的规范化肽数据表。
    *,  # 后续比例与seed必须用关键字传入。
    seed: int = 42,  # 默认seed42控制组的随机分配顺序。
    val_fraction: float = 0.2,  # 验证集目标比例默认20%，这里实际作用于组数量。
    test_fraction: float = 0.1,  # 测试集目标比例默认10%，这里实际作用于组数量。
) -> dict[str, pd.DataFrame]:  # 返回按已有组分开的 train/val/test 表。
    # 函数文档说明：整组分配会使大小不等的簇对应到不同样本比例。
    # 明确本函数不建立相似度图，也不验证聚类是否为阈值图的完整连通分量。
    # 因此这里只能保证指定组不交叉，不能自行证明所有跨集合相似度都低于某阈值。
    """整体分配已有 cluster_id；比例作用于组数量，不保证样本比例相等。

    本函数不建立相似度图，不判断 cluster_id 是否为某阈值下的完整连通分量，
    因此仅可称 group holdout，不能凭此宣称任意跨集合相似度低于某阈值。
    """  # 结束按组划分函数的协议说明。
    _check_fractions(val_fraction, test_fraction)  # 先校验验证与测试比例，确保仍有训练组。
    if "cluster_id" not in frame:  # 核查输入是否带有已有 cluster_id。
        raise ValueError("group 模式要求已有 cluster_id 列；程序不自动创建相似度聚类。")  # 没有组编号时停止；不会临时创建未经说明的相似度聚类。
    try:  # 捕获组数量不足等分割错误。
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)  # 创建一次组随机分割器，按组留出测试比例，不拆散同组样本。
        dev_idx, test_idx = next(splitter.split(frame, groups=frame.cluster_id))  # 按 cluster_id 得到开发组和测试组对应的行位置索引。
        development = frame.iloc[dev_idx]  # 取开发组内全部样本，作为后续划分训练和验证的范围。
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction / (1 - test_fraction), random_state=seed)  # 创建第二个组分割器，把验证目标比例换算为剩余组内比例。
        train_idx, val_idx = next(splitter.split(development, groups=development.cluster_id))  # 仅在开发组中分出训练组和验证组；所有同组样本一起移动。
    except ValueError as exc:  # 捕获因组数不足等原因导致的失败。
        raise ValueError("可用 cluster 数量不足以形成非空 train/val/test；请检查已有聚类和比例。") from exc  # 提示无法形成三个非空集合，要求核查聚类与比例。
    return {  # 开始组织最终按组划分结果。
        "train": development.iloc[train_idx].reset_index(drop=True),  # 用开发集内部训练索引取训练表并重置索引。
        "val": development.iloc[val_idx].reset_index(drop=True),  # 用开发集内部验证索引取验证表并重置索引。
        "test": frame.iloc[test_idx].reset_index(drop=True),  # 用第一次留出的全表测试索引取测试表并重置索引。
    }  # 结束结果字典；group函数不修改任何 AP 值。


def validate_splits(  # 定义保存前和训练加载时都会调用的数据契约检查函数。
    splits: dict[str, pd.DataFrame],  # 输入是 train/val/test 到 DataFrame 的映射。
    *,  # 后面的阈值与簇独立开关必须以参数名明确传递。
    threshold: float = 1.5,  # 使用默认1.5或显式提供的阈值核查二分类标签规则。
    enforce_cluster_disjoint: bool = False,  # 默认不强制组独立；明确采用按组协议时须传True。
) -> dict[str, Any]:  # 返回诊断字典，记录警告和跨集合重叠计数。
    """验证样本/标签一致性及跨集合的序列、可选 cluster 泄漏。"""  # 函数文档说明核查样本身份、标签、跨集合序列以及可选簇泄漏。
    if not math.isfinite(threshold):  # 分类阈值必须是有限数，不能是NaN或无穷。
        raise ValueError("分类阈值必须是有限数值。")  # 无效阈值直接终止检查。
    if set(splits) != set(SPLIT_NAMES):  # 检查输入字典的键是否恰好为 train、val、test。
        raise ValueError("必须同时提供 train、val、test 三个集合。")  # 缺少集合或多出未知集合都不能当成标准训练协议。
    diagnostics: dict[str, Any] = {"warnings": [], "sequence_overlaps": {}, "cluster_overlaps": {}}  # 初始化诊断记录，包括警告、序列交叉计数和簇交叉计数。
    any_clusters = any("cluster_id" in split for split in splits.values())  # 检查是否有任意一个集合包含 cluster_id。
    if enforce_cluster_disjoint and not all("cluster_id" in split for split in splits.values()):  # 若要求组独立，则三个集合都必须提供组编号。
        raise ValueError("要求 cluster 独立，但至少一个 split 缺少 cluster_id。")  # 组独立检查信息不完整时停止，不在缺失列下继续声称无泄漏。
    if any_clusters and not all("cluster_id" in split for split in splits.values()):  # 即使未强制组独立，也不接受只有部分集合具有 cluster_id 的不一致格式。
        raise ValueError("cluster_id 只存在于部分 split，无法一致核查；请补全或明确移除该列。")  # 要求补全或明确移除组列，避免三个集合按不同定义处理。
    for name, split in splits.items():  # 逐个检查训练、验证、测试集合内部的数据质量。
        if split.empty:  # 检查当前集合是否为空。
            raise ValueError(f"{name} 集为空。")  # 空集合会破坏训练/验证/测试流程，因此明确报错。
        required = {"sample_id", "sequence", "ap", "label"}  # 定义标准表必须具备的四个字段。
        if not required.issubset(split.columns):  # 核查这些字段是否全部存在于当前表。
            raise ValueError(f"{name} 缺少标准字段：{sorted(required - set(split.columns))}")  # 缺字段时列出具体缺失项。
        normalized = split.sequence.map(normalize_sequence)  # 按统一规则重新规范化本集合中的全部序列。
        if not normalized.equals(split.sequence):  # 比较重新规范化的序列和保存值，检查文件是否仍含空白或小写等未整理内容。
            raise ValueError(f"{name} 的序列未规范化，请重新运行 prepare_data.py。")  # 要求重新准备数据，不能在训练加载时悄悄改变已经登记哈希的序列。
        if split.sequence.duplicated().any() or split.sample_id.duplicated().any():  # 检查同一集合内部是否有重复序列或重复样本ID。
            raise ValueError(f"{name} 存在重复序列或重复 sample_id。")  # 发现内部重复时停止，避免重复计数和样本权重意外变化。
        if split.sample_id.isna().any() or split.sample_id.astype(str).str.strip().eq("").any():  # 检查 sample_id 是否为缺失值或空字符串。
            raise ValueError(f"{name} 存在空 sample_id。")  # 空身份标识会妨碍结果追踪，因此不允许。
        ap = _numeric_ap(split.ap, "ap")  # 再次确认 AP 可解析且全部为有限数。
        expected = (ap > threshold).astype(np.int64).to_numpy()  # 依据当前阈值重新计算应有的0/1标签数组。
        actual = pd.to_numeric(split.label, errors="raise").to_numpy()  # 将保存的label转换成数值数组，准备逐样本核对。
        if not np.array_equal(expected, actual):  # 逐项检查实际标签是否与 AP 阈值规则完全一致。
            raise ValueError(f"{name} 的分类标签不等于 (AP > {threshold})，不能混用标签规则。")  # 标签规则不一致时停止，防止混用 AP>=1.5、AP>1.5 或其他标签版本。
        if split.label.nunique() < 2:  # 检测当前集合是否只包含一个类别。
            message = f"{name} 仅含一个类别；该集合 ROC-AUC 等指标将不可计算。"  # 构造提醒：单一真实类别时 ROC-AUC 等指标没有正常定义。
            diagnostics["warnings"].append(message)  # 将该提醒写入最终保存的诊断报告。
            warnings.warn(message, UserWarning, stacklevel=2)  # 同时向运行者发出警告，但数据检查函数本身不因此停止。
        if any_clusters and (split.cluster_id.isna().any() or split.cluster_id.astype(str).str.strip().eq("").any()):  # 有组字段时，检查本集合是否存在缺失或空的 cluster_id。
            raise ValueError(f"{name} 存在空 cluster_id。")  # 缺少组归属的样本无法可靠核查组交叉，因此报错。
    for index, left in enumerate(SPLIT_NAMES):  # 按固定顺序选择左侧集合，准备检查不同集合之间的交叉。
        for right in SPLIT_NAMES[index + 1:]:  # 只遍历其后面的集合，得到 train/val、train/test、val/test 三对且不重复。
            key = f"{left}__{right}"  # 为当前集合对生成诊断键，如 train__test。
            overlap = set(splits[left].sequence) & set(splits[right].sequence)  # 用序列集合求交集，计算两份数据是否含完全相同的肽。
            diagnostics["sequence_overlaps"][key] = len(overlap)  # 记录本集合对的重复序列数量，即使为0也保留核查证据。
            if overlap:  # 只要有跨集合完全重复序列就违反当前独立划分要求。
                raise ValueError(f"{left}/{right} 存在 {len(overlap)} 条重复序列，示例：{sorted(overlap)[:5]}。")  # 报出重复数量与最多5个例子，要求修正划分而不是静默删除。
            id_overlap = set(splits[left].sample_id) & set(splits[right].sample_id)  # 进一步检查 sample_id 交集，保证样本身份也没有跨集合复用。
            if id_overlap:  # 判断是否出现重复ID，即使序列文本不相同也需要排查。
                raise ValueError(f"{left}/{right} 存在重复 sample_id。")  # 跨集合样本ID重复时停止。
            if any_clusters:  # 存在完整聚类字段时，额外统计簇编号交叉。
                clusters = set(splits[left].cluster_id.astype(str)) & set(splits[right].cluster_id.astype(str))  # 把簇编号统一为字符串后求交集，避免数字/字符串类型差异影响比较。
                diagnostics["cluster_overlaps"][key] = len(clusters)  # 记录本集合对共享的 cluster_id 数量。
                if enforce_cluster_disjoint and clusters:  # 只有明确要求簇独立且发现共享簇时，才因此终止。
                    raise ValueError(f"{left}/{right} 存在 {len(clusters)} 个相同 cluster_id，违反按组留出约束。")  # 提示该划分违反已有组的整体留出约束；不将不同簇自动解释成低相似度。
    return diagnostics  # 所有检查通过后返回诊断信息供 manifest 保存。


def locate_existing_splits(directory: str | Path) -> dict[str, Path]:  # 定义查找旧实验划分文件的兼容工具，返回三个集合的实际路径。
    """定位以往脚本的标准文件名；有歧义时要求用户明确指定三个 CSV。"""  # 函数说明：根据常见文件名寻找，遇到多个不同版本时不自动猜测。
    directory = Path(directory)  # 将原划分目录规范为 Path 对象。
    names = {  # 开始列出各集合兼容的历史文件名。
        "train": ("train.csv", "train_split.csv"),  # 训练集接受 train.csv 或 train_split.csv。
        "val": ("val.csv", "val_split.csv", "validation.csv", "validation_split.csv", "valid.csv", "valid_split.csv"),  # 验证集接受 val、validation、valid 等常见命名。
        "test": ("test.csv", "test_split.csv"),  # 测试集接受 test.csv 或 test_split.csv。
    }  # 结束兼容名称表。
    result = {}  # 初始化三个集合到文件路径的结果映射。
    for split, candidates in names.items():  # 逐个处理 train/val/test 以及它们可能的文件名。
        found = [directory / filename for filename in candidates if (directory / filename).is_file()]  # 仅保留目录中实际存在的候选文件。
        if not found:  # 检查当前集合是否没有任何可用文件。
            raise FileNotFoundError(f"{directory} 缺少 {split} 文件，支持 {list(candidates)}。")  # 缺文件时给出可接受的命名，帮助找到正确输出目录。
        if len(found) > 1 and len({sha256_file(p) for p in found}) > 1:  # 如果找到多份候选，通过 SHA256 判断其内容是否不同。
            raise ValueError(f"{directory} 内有多个不同的 {split} 候选；请用 external 模式指定准确文件。")  # 候选内容不一致时拒绝任选一个，要求用 external 显式指定文件。
        result[split] = found[0]  # 唯一候选或所有候选内容完全一致时采用第一条路径。
    return result  # 返回 train/val/test 的真实路径映射。


def save_prepared_splits(  # 定义保存固定划分和元数据的函数，供数据准备入口调用。
    splits: dict[str, pd.DataFrame],  # splits 是已经生成或导入的三个标准数据表。
    output_dir: str | Path,  # output_dir 是准备保存数据契约的新目录。
    *,  # 后面的协议、阈值和记录选项只能按名称传入。
    threshold: float = 1.5,  # 记录并核查分类阈值，默认1.5。
    protocol: str,  # protocol 必填，说明数据来自随机、已有划分、外部测试或已有组留出。
    source_files: Iterable[str | Path],  # source_files 是实际输入文件集合，用于保留路径、哈希和字节大小。
    preparation_options: dict[str, Any],  # preparation_options 保存这次命令参数，方便复现准备过程。
    cleaning_reports: dict[str, dict[str, Any]] | None = None,  # 可选清洗报告记录去重、冲突和字段选择等信息。
    enforce_cluster_disjoint: bool = False,  # 该开关决定是否必须满足三个集合的 cluster_id 完全独立。
    official_t4000_declared: bool = False,  # 记录用户是否声明采用官方 T4000 测试集，不自动认证其来源。
) -> dict[str, Any]:  # 函数返回与写入磁盘一致的 manifest 字典。
    """保存真实划分和 manifest；非空输出目录拒绝覆盖，防止混杂实验。"""  # 函数说明：非空输出目录不能被覆盖，避免原实验划分被改变。
    diagnostics = validate_splits(splits, threshold=threshold, enforce_cluster_disjoint=enforce_cluster_disjoint)  # 先执行完整数据契约检查，再进行任何正式保存。
    if official_t4000_declared and len(splits["test"]) != 4000:  # 若声明官方 T4000，核查整理去重后的测试样本数是否恰为4000。
        raise ValueError(f"声明 official_t4000 但去重核查后的测试集数量为 {len(splits['test'])}，应为 4000。")  # 数量不符则停止；数量相符也只是一项检查，不代表来源已经独立认证。
    output = Path(output_dir).resolve()  # 将输出目录转换为绝对路径，统一后续文件定位。
    if output.exists() and any(output.iterdir()):  # 若目录已存在且内部已有内容，则不允许直接混入新划分。
        raise FileExistsError(f"输出目录非空：{output}。请使用新的目录，避免覆盖已用于实验的数据划分。")  # 提示换一个新目录，保留原实验数据不被覆写。
    output.mkdir(parents=True, exist_ok=True)  # 创建输出目录及缺失的父目录；已存在的空目录可继续使用。
    manifest: dict[str, Any] = {  # 开始构建记录本次数据协议的 manifest。
        "schema_version": 1,  # 设定数据清单格式版本为1，加载时据此检查兼容性。
        "created_utc": datetime.now(timezone.utc).isoformat(),  # 记录UTC时间的ISO字符串，便于跨服务器追溯。
        "protocol": protocol,  # 保存明确的数据划分协议名称。
        "classification_threshold": float(threshold),  # 以普通浮点数保存分类 AP 阈值。
        "label_rule": "SAFP=1 iff AP > classification_threshold; otherwise Non-SAFP=0",  # 将正负标签的严格不等式规则写成可读文本。
        "official_t4000_declared": bool(official_t4000_declared),  # 保存官方 T4000 是否由用户声明的布尔值。
        "official_t4000_note": (  # 开始根据官方声明决定是否写入来源说明。
            "用户声明来源为官方独立测试集；程序核查样本数及重叠，不能独立认证数据来源。"  # 说明程序只核查样本数与重叠，不能单独认证官方数据来源。
            if official_t4000_declared else None  # 仅在声明官方 T4000 时保存这段说明，否则设为None。
        ),  # 结束 official_t4000_note 字段的条件表达式。
        "enforce_cluster_disjoint": bool(enforce_cluster_disjoint),  # 记录本次是否强制簇独立，供后续加载时采用相同检查。
        "similarity_threshold_verified": False,  # 明确标记没有验证任意跨集合序列对的相似度阈值。
        "group_note": "整体分配/核查已有 cluster_id，不自动证明任意序列间相似度阈值。",  # 解释本程序只分配或核查现有 cluster_id，不据此声称严格相似度界限。
        "preparation_options": preparation_options,  # 保存命令参数和准备选项的完整记录。
        "sources": [],  # 初始化源文件列表，稍后逐个记录路径和哈希。
        "splits": {},  # 初始化各划分文件的统计与哈希信息。
        "diagnostics": diagnostics,  # 加入前面得到的警告、序列重叠和簇重叠诊断。
        "phys_feature_names": PHYS_FEATURE_NAMES,  # 保存五项理化特征的固定顺序，防止后续使用不同列顺序。
        "scalers_fitted": False,  # 明确声明准备阶段尚未拟合标准化器，scaler由训练入口用train拟合。
        "cleaning_reports": {},  # 初始化清洗报告概要映射。
    }  # 结束 manifest 的基础字段初始化。
    for file in source_files:  # 逐个处理本次真实读取的源文件。
        path = Path(file).resolve()  # 将每个源文件路径解析为绝对路径。
        manifest["sources"].append({"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size})  # 保存该文件的绝对路径、SHA256与字节数，形成来源追踪记录。
    duplicate_records = []  # 初始化合并后的重复序列明细列表。
    for source, report in (cleaning_reports or {}).items():  # 遍历各来源对应的清洗报告；未提供报告时遍历空字典。
        manifest["cleaning_reports"][source] = {k: v for k, v in report.items() if k != "duplicate_records"}  # 把概要字段写入manifest，较大的duplicate_records明细另存CSV。
        duplicate_records.extend({"source": source, **record} for record in report.get("duplicate_records", []))  # 给每条重复明细加上来源标识，再合并进总列表。
    if duplicate_records:  # 只有确实存在重复记录时才生成重复明细文件。
        pd.DataFrame(duplicate_records).to_csv(output / "duplicate_report.csv", index=False)  # 将重复序列、AP差异和处理方式写入duplicate_report.csv，不额外写DataFrame索引。
    for name in SPLIT_NAMES:  # 按固定顺序保存训练、验证和测试集合。
        frame = splits[name].reset_index(drop=True).copy()  # 复制当前表并重置行索引，避免保存操作修改调用者的数据对象。
        # API 也允许用户传入数字字符串；统计和导出前统一真实数值类型。  # 原注释说明API也可能收到数字字符串，需要在统计和导出前统一为真正数值。
        frame["ap"] = _numeric_ap(frame.ap, "ap")  # 将AP再次转换为经有限性检查的float64数值。
        frame["label"] = pd.to_numeric(frame.label, errors="raise").astype(np.int64)  # 将类别标签转换成int64，确保0/1统计不会受到字符串类型影响。
        path = output / f"{name}.csv"  # 构造标准输出文件名，如train.csv。
        frame.to_csv(path, index=False, lineterminator="\n")  # 按固定换行符保存CSV，不把DataFrame索引作为额外字段写入。
        manifest["splits"][name] = {  # 开始记录当前划分文件的哈希与样本统计。
            "file": path.name,  # 只记录CSV文件名，使整个准备目录可搬到其他路径后继续加载。
            "sha256": sha256_file(path),  # 计算实际刚写出的文件字节哈希，而不是仅记录内存表内容。
            "n_samples": len(frame),  # 记录本集合的总样本数。
            "n_positive": int(frame.label.eq(1).sum()),  # 统计label等于1的正类样本数。
            "n_negative": int(frame.label.eq(0).sum()),  # 统计label等于0的负类样本数。
            "positive_fraction": float(frame.label.mean()),  # 0/1标签均值就是正类比例，便于检查各集合类别分布。
            "min_length": int(frame.sequence.str.len().min()),  # 记录当前集合最短肽长度。
            "max_length": int(frame.sequence.str.len().max()),  # 记录当前集合最长肽长度，后续可与模型编码长度限制对照。
            "min_ap": float(frame.ap.min()),  # 记录原始AP最小值，便于核查标签量纲和数据范围。
            "max_ap": float(frame.ap.max()),  # 记录原始AP最大值。
            "n_clusters": int(frame.cluster_id.nunique()) if "cluster_id" in frame else None,  # 有聚类字段时记录不同簇的数量，否则为None。
        }  # 结束当前集合的清单条目。
    (output / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")  # 以中文可读、缩进JSON保存manifest，禁止写入JSON不标准的NaN/Infinity。
    return manifest  # 返回已保存的清单，供CLI打印概要或后续调用继续使用。


def load_prepared_splits(directory: str | Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:  # 定义训练时读取固定划分的函数，返回三个表和数据清单。
    """读取并重新核查 manifest、文件哈希、标签和泄漏；不重新划分。"""  # 函数说明：加载时重查哈希、标签和泄漏，不自动重新划分数据。
    directory = Path(directory).resolve()  # 把准备目录转换为绝对路径。
    manifest_path = directory / "data_manifest.json"  # 定位必须存在的data_manifest.json。
    if not manifest_path.is_file():  # 检查目录里是否有本代码的数据契约清单。
        raise FileNotFoundError(f"缺少 {manifest_path}；请先使用 prepare_data.py 导入现有划分或生成一次划分。")  # 缺清单时要求先导入或准备划分，不直接把任意CSV当成已验证数据。
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))  # 读取UTF-8 JSON并解析为Python字典。
    if manifest.get("schema_version") != 1:  # 检查清单格式版本是否为当前支持的1。
        raise ValueError("不支持的数据 manifest 版本。")  # 不支持的版本停止，防止按错误字段解释数据。
    threshold = float(manifest["classification_threshold"])  # 从清单中取回分类阈值，加载时沿用该阈值核查标签。
    if not math.isfinite(threshold):  # 验证保存的阈值仍是有限数。
        raise ValueError("manifest 中的分类阈值无效。")  # 清单阈值损坏时直接报错。
    splits: dict[str, pd.DataFrame] = {}  # 初始化三个标准表的结果字典。
    for name in SPLIT_NAMES:  # 逐个读取train、val、test的清单条目。
        info = manifest["splits"][name]  # 取得当前集合的文件名、哈希、数量等记录。
        path = (directory / info["file"]).resolve()  # 根据清单中的相对文件名确定CSV的实际绝对路径。
        if path.parent != directory:  # 要求CSV必须直接位于该准备目录，不允许清单绕到外部文件。
            raise ValueError("manifest 的划分文件必须位于其当前目录，不能引用外部路径。")  # 发现外部或不合规则路径时拒绝加载。
        if sha256_file(path) != info["sha256"]:  # 重新计算CSV字节哈希，与准备时的清单进行比较。
            raise ValueError(f"{name} 文件哈希与 manifest 不一致：{path}。数据已改变，请重新准备并记录。")  # 文件已改变时要求重新准备并记录，不能沿用旧清单假装同一划分。
        frame = _read_csv(path)  # 读取当前CSV并执行基础表头和空表检查。
        required = {"sample_id", "sequence", "ap", "label"}  # 定义加载后必须存在的四个标准字段。
        if not required.issubset(frame):  # 检查保存文件是否包含全部必要字段。
            raise ValueError(f"{path} 缺少标准字段 {sorted(required - set(frame))}。")  # 缺字段时给出具体名称，防止后续训练才失败。
        frame["ap"] = _numeric_ap(frame.ap, "ap")  # 恢复连续AP的float64数值类型。
        numeric_label = pd.to_numeric(frame.label, errors="raise")  # 把label列解析为数值，但还不直接强制转整数。
        if not numeric_label.isin([0, 1]).all():  # 先检查每个标签是否确实属于0或1，避免如0.5被强转整数掩盖。
            raise ValueError(f"{name} 包含非 0/1 分类标签。")  # 发现非二分类标签时停止。
        frame["label"] = numeric_label.astype(np.int64)  # 在值合法后将类别标签统一为int64。
        if len(frame) != int(info["n_samples"]):  # 比较真实读取样本数与manifest登记数量。
            raise ValueError(f"{name} 样本数与 manifest 不一致。")  # 数量不一致说明文件或清单不匹配，拒绝使用。
        splits[name] = frame  # 保存当前集合的数据表到splits映射。
    validate_splits(splits, threshold=threshold, enforce_cluster_disjoint=bool(manifest.get("enforce_cluster_disjoint", False)))  # 三个文件读完后重新检查序列、sample_id、AP阈值标签及协议规定的簇独立。
    if manifest.get("official_t4000_declared") and len(splits["test"]) != 4000:  # 如果清单保留官方T4000声明，再次核查测试数量。
        raise ValueError("manifest 声明 official_t4000，但实际测试集不是 4000 条。")  # 官方声明与测试数量不符时明确报错。
    return splits, manifest  # 返回三个验证通过的固定集合及其manifest，训练入口据此拟合scaler并训练。


def load_prediction_csv(path: str | Path, sequence_column: str | None = None) -> pd.DataFrame:  # 定义仅用于预测的CSV读取函数；它不要求AP或类别标签。
    """推理 CSV 仅需序列；保留重复输入并用独立行 ID 标识，不要求 AP。"""  # 函数文档说明推理保留重复序列，用逐行ID区分输入，不像训练准备那样按序列去重。
    source = _read_csv(path)  # 读取预测CSV，保留合法NA肽并检查表头和空表。
    column = _select_sequence_column(source, sequence_column)  # 根据显式参数或别名确定输入序列字段。
    sequences = []  # 创建规范化后的预测序列列表。
    for row_number, seq in enumerate(source[column], start=2):  # 按CSV行号逐条处理输入，保持原来的行顺序。
        try:  # 对单行的序列清洗单独捕获异常。
            sequences.append(normalize_sequence(seq))  # 规范化当前序列并加入列表，不去重。
        except ValueError as exc:  # 捕获空序列或非法字符问题。
            raise ValueError(f"{path} 第 {row_number} 行：{exc}") from exc  # 错误附上文件路径和CSV行号，便于用户修正候选表。
    if "sample_id" in source:  # 如果预测文件已有sample_id，则优先保留用户提供的身份标识。
        ids = source.sample_id.astype(str).str.strip()  # 把这些ID转为字符串并去掉首尾空白。
        if ids.eq("").any() or ids.duplicated().any():  # 核查预测输入的ID是否非空且逐行唯一；重复序列可以保留，但ID应区分各行。
            raise ValueError("推理 CSV 的 sample_id 必须非空且逐行唯一。")  # 无效或重复ID时要求修正，不悄悄覆盖用户标识。
    else:  # 没有sample_id时自动为每个输入行生成独立编号。
        ids = [f"input_{index + 1:08d}" for index in range(len(source))]  # 生成input_00000001等顺序ID，因此相同序列的多次输入仍有不同标识。
    return pd.DataFrame({"sample_id": ids, "sequence": sequences})  # 返回只包含sample_id和标准sequence的预测表，后续推理再计算特征与输出结果。
