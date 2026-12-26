# -*- coding: utf-8 -*-
"""
01_build_graph_cluster_split_FIXED.py

功能
============================================================
构建 Graph-cluster Leave-Cluster-Out 数据划分。

总体流程：

原始肽数据
    ↓
去除完全重复序列
    ↓
计算 position-identity
    ↓
similarity >= 0.65 建图
    ↓
Union-Find 求 connected components
    ↓
每个 component 作为一个 cluster
    ↓
整簇划分 train / valid / test
    ↓
计算 validation/test 对 train 的最大相似度
    ↓
保存完整划分结果与审计信息


本脚本采用的 position-identity 定义
============================================================

对于两个肽 A、B：

    Sim(A, B)
        = max exact matches over valid ungapped alignments
          / max(len(A), len(B))

其中：

1. 不允许 gap；
2. 较短肽在较长肽内部逐位置滑动；
3. 较短肽必须完全位于较长肽范围内；
4. 不允许 terminal overhang；
5. 对所有合法 offset，统计逐位相同残基数量；
6. 取最大匹配数；
7. 分母为较长肽长度。


例子
============================================================

long  = ABCDEFGHIJ
short = CDEFG

合法对齐：

ABCDEFGHIJ
  CDEFG

如果 5 个全部一致：

    similarity = 5 / 10 = 0.5


Graph 构建
============================================================

若：

    similarity >= 0.65

则两条肽之间建立一条 edge。


Cluster
============================================================

使用 Union-Find 求 graph connected components。

一个 connected component 就是一个 cluster。

同一个 cluster 中所有序列必须全部进入：
    train
或者
    valid
或者
    test

绝对不能拆开。


输出
============================================================

output_dir/
│
├── graph_edges.npz
├── graph_cluster_split.csv
├── cluster_size_distribution.csv
├── split_audit.json
│
└── data_splits/
    ├── train_split.csv
    ├── valid_split.csv
    └── test_split.csv


运行示例
============================================================

conda activate ESM2_lora

python -u 01_build_graph_cluster_split_FIXED.py \
    --data_csv local/collection_of_peptide_data_deduplicated.csv \
    --output_dir local/legacy/graph_cluster_split_065_fixed \
    --threshold 0.65 \
    --threads 32


注意
============================================================

62,144 条序列共有约 19.3 亿个 pair。

因此本代码使用：
    Numba
    prange
    多线程并行

第一次运行时 Numba 会先进行 JIT 编译。
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit, prange, set_num_threads, get_num_threads
except ModuleNotFoundError as exc:
    # 轻量环境只调用分簇分配逻辑，建图使用独立核查器。原脚本直接运行仍需 numba。
    if __name__ == "__main__" or exc.name != "numba":
        raise
    def njit(*args, **kwargs):
        return lambda fn: fn
    prange = range



# ============================================================
# 1. 基本配置
# ============================================================

AA = "ACDEFGHIKLMNPQRSTVWY"

AA_TO_INT = {
    aa: i + 1
    for i, aa in enumerate(AA)
}

# AP > 1.5 定义为自组装肽
CLASS_THRESHOLD = 1.5


# ============================================================
# 2. 数据清理
# ============================================================

def clean_sequence(seq: str) -> str:
    """
    仅保留 20 种标准氨基酸。
    """
    seq = str(seq).upper().strip()

    return "".join(
        ch
        for ch in seq
        if ch in AA_TO_INT
    )


def load_unique_dataset(
    csv_path: str,
) -> pd.DataFrame:
    """
    读取数据并去除完全重复序列。

    输入支持：
        Feature -> sequence
        Label   -> raw_label

    同时生成：
        reg_label_raw
        class_label
        row_id
    """

    df = pd.read_csv(csv_path)

    df = df.rename(
        columns={
            "Feature": "sequence",
            "Label": "raw_label",
        }
    )

    required = {
        "sequence",
        "raw_label",
    }

    missing = required.difference(
        df.columns
    )

    if missing:
        raise ValueError(
            f"缺少必要列：{sorted(missing)}\n"
            f"当前列：{df.columns.tolist()}"
        )

    # --------------------------------------------------------
    # 删除空值
    # --------------------------------------------------------

    df = df.dropna(
        subset=[
            "sequence",
            "raw_label",
        ]
    ).copy()

    # --------------------------------------------------------
    # 清理序列
    # --------------------------------------------------------

    df["sequence"] = (
        df["sequence"]
        .astype(str)
        .map(clean_sequence)
    )

    df = df[
        df["sequence"].str.len() > 0
    ].copy()

    # --------------------------------------------------------
    # 连续 Label
    # --------------------------------------------------------

    df["reg_label_raw"] = pd.to_numeric(
        df["raw_label"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["reg_label_raw"]
    ).copy()

    # --------------------------------------------------------
    # 检查：
    # 相同序列是否对应多个不同 Label
    # --------------------------------------------------------

    conflicts = (
        df.groupby("sequence")[
            "reg_label_raw"
        ]
        .nunique()
    )

    conflicts = conflicts[
        conflicts > 1
    ]

    if len(conflicts) > 0:

        examples = (
            conflicts
            .index
            .tolist()[:10]
        )

        raise ValueError(
            "发现完全相同的序列对应多个不同 Label。\n"
            "请先人工处理这些冲突序列。\n"
            f"示例：{examples}"
        )

    # --------------------------------------------------------
    # 完全重复序列去重
    # --------------------------------------------------------

    before = len(df)

    df = (
        df.drop_duplicates(
            subset=["sequence"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    removed = before - len(df)

    # --------------------------------------------------------
    # 分类标签
    # --------------------------------------------------------

    df["class_label"] = (
        df["reg_label_raw"]
        > CLASS_THRESHOLD
    ).astype(np.int64)

    df["row_id"] = np.arange(
        len(df),
        dtype=np.int64,
    )

    print(
        f"[DATA] before={before:,}, "
        f"unique={len(df):,}, "
        f"removed={removed:,}"
    )

    print(
        "[DATA] positive_fraction="
        f"{df['class_label'].mean():.6f}"
    )

    return df


# ============================================================
# 3. 序列数值编码
# ============================================================

def encode_sequences(
    sequences,
):
    """
    将氨基酸序列编码成整数矩阵。

    A,C,D... -> 1,2,3...
    padding   -> 0
    """

    lens = np.asarray(
        [
            len(seq)
            for seq in sequences
        ],
        dtype=np.int16,
    )

    max_len = int(
        lens.max()
    )

    encoded = np.zeros(
        (
            len(sequences),
            max_len,
        ),
        dtype=np.uint8,
    )

    for i, seq in enumerate(
        sequences
    ):

        for j, aa in enumerate(seq):

            encoded[i, j] = (
                AA_TO_INT[aa]
            )

    return encoded, lens


# ============================================================
# 4. Position-identity
# ============================================================

@njit(
    cache=True,
    inline="always",
)
def _is_edge(
    encoded,
    lens,
    i,
    j,
    threshold,
):
    """
    判断序列 i 和 j 的 similarity
    是否 >= threshold。

    重要：
    较短序列必须完整位于较长序列内部。

    不允许：
        terminal overhang

    不允许：
        internal gap

    similarity =
        最大逐位相同残基数
        /
        较长序列长度
    """

    la = int(lens[i])
    lb = int(lens[j])

    # --------------------------------------------------------
    # 较长长度
    # --------------------------------------------------------

    if la >= lb:

        long_len = la
        short_len = lb

    else:

        long_len = lb
        short_len = la

    # --------------------------------------------------------
    # similarity >= threshold
    # 所至少需要的 exact match 数
    # --------------------------------------------------------

    required = int(
        math.ceil(
            threshold
            * long_len
            - 1e-12
        )
    )

    # --------------------------------------------------------
    # 即使短序列全部匹配，
    # 也不可能达到阈值
    # --------------------------------------------------------

    if short_len < required:

        return False

    # ========================================================
    # 情况 1：
    # i 是较长序列
    # ========================================================

    if la >= lb:

        # 短肽 j 在长肽 i 中完整滑动
        #
        # 例如：
        #
        # long length = 10
        # short length = 7
        #
        # start 可以：
        # 0,1,2,3
        #
        # 共 10-7+1=4 个合法位置

        for start in range(
            la - lb + 1
        ):

            matches = 0

            for k in range(lb):

                if (
                    encoded[i, start + k]
                    ==
                    encoded[j, k]
                ):

                    matches += 1

                    # 达到阈值后可直接返回
                    if matches >= required:

                        return True

    # ========================================================
    # 情况 2：
    # j 是较长序列
    # ========================================================

    else:

        for start in range(
            lb - la + 1
        ):

            matches = 0

            for k in range(la):

                if (
                    encoded[j, start + k]
                    ==
                    encoded[i, k]
                ):

                    matches += 1

                    if matches >= required:

                        return True

    return False


@njit(
    cache=True,
    inline="always",
)
def _pair_similarity(
    encoded,
    lens,
    i,
    j,
):
    """
    返回两个序列真正的 position-identity。

    该函数必须与 _is_edge()
    使用完全相同的 alignment 定义。

    用于：
        validation -> train MaxSim
        test       -> train MaxSim
    """

    la = int(lens[i])
    lb = int(lens[j])

    if la >= lb:

        long_len = la

    else:

        long_len = lb

    best = 0

    # ========================================================
    # i 是长序列
    # ========================================================

    if la >= lb:

        for start in range(
            la - lb + 1
        ):

            matches = 0

            for k in range(lb):

                if (
                    encoded[i, start + k]
                    ==
                    encoded[j, k]
                ):

                    matches += 1

            if matches > best:

                best = matches

    # ========================================================
    # j 是长序列
    # ========================================================

    else:

        for start in range(
            lb - la + 1
        ):

            matches = 0

            for k in range(la):

                if (
                    encoded[j, start + k]
                    ==
                    encoded[i, k]
                ):

                    matches += 1

            if matches > best:

                best = matches

    return (
        best
        /
        long_len
    )


# ============================================================
# 5. 全数据扫描 graph edges
# ============================================================

@njit(
    parallel=True,
    cache=True,
)
def count_edges_per_i(
    encoded,
    lens,
    threshold,
):
    """
    第一遍扫描：

    只统计每个 i 对应多少条 edge。

    这样可以提前知道总 edge 数，
    避免 Python list 保存数十亿 pair。
    """

    n = len(lens)

    counts = np.zeros(
        n,
        dtype=np.int64,
    )

    for i in prange(
        n - 1
    ):

        count = 0

        for j in range(
            i + 1,
            n,
        ):

            if _is_edge(
                encoded,
                lens,
                i,
                j,
                threshold,
            ):

                count += 1

        counts[i] = count

    return counts


@njit(
    parallel=True,
    cache=True,
)
def fill_edges(
    encoded,
    lens,
    threshold,
    offsets,
    counts,
):
    """
    第二遍扫描：

    已知每个 i 的 edge 数后，
    将真正的 edges 写入 numpy array。
    """

    total = int(
        offsets[-1]
        + counts[-1]
    )

    edges = np.empty(
        (
            total,
            2,
        ),
        dtype=np.int32,
    )

    n = len(lens)

    for i in prange(
        n - 1
    ):

        pos = int(
            offsets[i]
        )

        for j in range(
            i + 1,
            n,
        ):

            if _is_edge(
                encoded,
                lens,
                i,
                j,
                threshold,
            ):

                edges[
                    pos,
                    0,
                ] = i

                edges[
                    pos,
                    1,
                ] = j

                pos += 1

    return edges


# ============================================================
# 6. Query -> Reference 最大相似度
# ============================================================

@njit(
    parallel=True,
    cache=True,
)
def max_similarity_query_to_reference(
    encoded,
    lens,
    query_idx,
    ref_idx,
):
    """
    对每条 query peptide：

        MaxSim(query, reference)

    用于：

        validation -> training
        test       -> training
    """

    output = np.zeros(
        len(query_idx),
        dtype=np.float32,
    )

    for q in prange(
        len(query_idx)
    ):

        i = int(
            query_idx[q]
        )

        best = 0.0

        for r in range(
            len(ref_idx)
        ):

            j = int(
                ref_idx[r]
            )

            similarity = (
                _pair_similarity(
                    encoded,
                    lens,
                    i,
                    j,
                )
            )

            if similarity > best:

                best = similarity

                if best >= 1.0:

                    break

        output[q] = best

    return output


# ============================================================
# 7. Union-Find
# ============================================================

class UnionFind:
    """
    并查集。

    用于将 similarity graph
    转换成 connected components。
    """

    def __init__(
        self,
        n,
    ):

        self.parent = np.arange(
            n,
            dtype=np.int32,
        )

        self.rank = np.zeros(
            n,
            dtype=np.int8,
        )

    def find(
        self,
        x,
    ):

        x = int(x)

        while (
            self.parent[x]
            != x
        ):

            self.parent[x] = (
                self.parent[
                    self.parent[x]
                ]
            )

            x = int(
                self.parent[x]
            )

        return x

    def union(
        self,
        a,
        b,
    ):

        root_a = self.find(a)
        root_b = self.find(b)

        if root_a == root_b:

            return

        if (
            self.rank[root_a]
            <
            self.rank[root_b]
        ):

            root_a, root_b = (
                root_b,
                root_a,
            )

        self.parent[
            root_b
        ] = root_a

        if (
            self.rank[root_a]
            ==
            self.rank[root_b]
        ):

            self.rank[
                root_a
            ] += 1


# ============================================================
# 8. Graph -> cluster
# ============================================================

def build_clusters(
    n,
    edges,
):
    """
    connected component = cluster
    """

    uf = UnionFind(n)

    for a, b in edges:

        uf.union(
            int(a),
            int(b),
        )

    roots = np.asarray(
        [
            uf.find(i)
            for i in range(n)
        ],
        dtype=np.int32,
    )

    _, cluster_ids = np.unique(
        roots,
        return_inverse=True,
    )

    return cluster_ids.astype(
        np.int32
    )


# ============================================================
# 9. Cluster size distribution
# ============================================================

def cluster_size_table(
    df,
):
    """
    生成类似论文表格的 cluster size distribution。
    """

    sizes = (
        df.groupby(
            "cluster_id"
        )
        .size()
    )

    groups = [
        (
            "1 (singleton)",
            sizes.eq(1),
        ),
        (
            "2",
            sizes.eq(2),
        ),
        (
            "3-5",
            sizes.between(
                3,
                5,
            ),
        ),
        (
            "6-10",
            sizes.between(
                6,
                10,
            ),
        ),
        (
            "11-100",
            sizes.between(
                11,
                100,
            ),
        ),
        (
            ">100",
            sizes.gt(100),
        ),
    ]

    rows = []

    for (
        label,
        mask,
    ) in groups:

        selected = sizes[
            mask
        ]

        n_clusters = int(
            mask.sum()
        )

        n_peptides = int(
            selected.sum()
        )

        rows.append(
            {
                "cluster_size": label,

                "n_clusters":
                    n_clusters,

                "cluster_percent":
                    100.0
                    * n_clusters
                    / len(sizes),

                "n_peptides":
                    n_peptides,

                "peptide_percent":
                    100.0
                    * n_peptides
                    / len(df),
            }
        )

    # Total
    rows.append(
        {
            "cluster_size":
                "Total",

            "n_clusters":
                int(len(sizes)),

            "cluster_percent":
                100.0,

            "n_peptides":
                int(len(df)),

            "peptide_percent":
                100.0,
        }
    )

    return pd.DataFrame(
        rows
    )


# ============================================================
# 10. Train / Valid / Test 目标规模
# ============================================================

def target_sizes(
    n,
):
    """
    对当前论文数据 62,144 条：
        train = 48,465
        valid =  4,350
        test  =  9,329

    如果以后换其他数据，
    默认使用约 78% / 7% / 15%。
    """

    if n == 62144:

        return {
            "train": 48465,
            "valid": 4350,
            "test": 9329,
        }

    train = int(
        round(
            n * 0.78
        )
    )

    valid = int(
        round(
            n * 0.07
        )
    )

    test = (
        n
        - train
        - valid
    )

    return {
        "train": train,
        "valid": valid,
        "test": test,
    }


# ============================================================
# 11. 整簇 Train / Valid / Test 划分
# ============================================================

def assign_clusters(
    df,
    seed=42,
):
    """
    整簇分配，并同时约束：

    1. train / valid / test 总样本数；
    2. 三个 split 的正负样本比例；
    3. 同一个 cluster 绝不拆分。

    方法：

    1) 先计算每个 cluster：
           size
           positive number
           negative number

    2) 非 singleton cluster 按 size 从大到小分配；

    3) 分配时不允许：
           总数超过目标
           正样本数超过目标
           负样本数超过目标

    4) 最后使用大量 singleton
       精确填补剩余容量。

    这样可以避免由于大 cluster 标签组成偏斜，
    导致 validation / test 出现明显 label drift。
    """

    rng = np.random.default_rng(
        seed
    )

    targets = target_sizes(
        len(df)
    )

    # ========================================================
    # 全数据正样本统计
    # ========================================================

    total_positive = int(
        df["class_label"].sum()
    )

    total_n = len(df)

    positive_rate = (
        total_positive
        /
        total_n
    )

    # ========================================================
    # 计算每个 split 目标正样本数
    #
    # 使用 largest remainder method，
    # 确保三个 split 的正样本总和
    # 等于原始总正样本数。
    # ========================================================

    exact_positive_targets = {
        split:
            targets[split]
            * positive_rate

        for split in targets
    }

    target_positive = {
        split:
            int(
                np.floor(
                    exact_positive_targets[
                        split
                    ]
                )
            )

        for split in targets
    }

    remaining_positive = (
        total_positive
        -
        sum(
            target_positive.values()
        )
    )

    remainder_order = sorted(
        targets.keys(),

        key=lambda split:
            (
                exact_positive_targets[
                    split
                ]
                -
                np.floor(
                    exact_positive_targets[
                        split
                    ]
                )
            ),

        reverse=True,
    )

    for split in (
        remainder_order[
            :remaining_positive
        ]
    ):

        target_positive[
            split
        ] += 1

    # ========================================================
    # 目标负样本数
    # ========================================================

    target_negative = {
        split:
            targets[split]
            -
            target_positive[split]

        for split in targets
    }

    # ========================================================
    # 每个 cluster 的统计
    # ========================================================

    cluster_summary = (
        df.groupby(
            "cluster_id"
        )
        .agg(
            size=(
                "sequence",
                "size",
            ),

            pos=(
                "class_label",
                "sum",
            ),
        )
        .reset_index()
    )

    cluster_summary[
        "neg"
    ] = (
        cluster_summary[
            "size"
        ]
        -
        cluster_summary[
            "pos"
        ]
    )

    # 随机 tie-breaker
    cluster_summary[
        "rand"
    ] = rng.random(
        len(
            cluster_summary
        )
    )

    # ========================================================
    # 非 singleton cluster
    # ========================================================

    multi = (
        cluster_summary[
            cluster_summary[
                "size"
            ] > 1
        ]
        .sort_values(
            [
                "size",
                "rand",
            ],

            ascending=[
                False,
                True,
            ],
        )
        .copy()
    )

    # ========================================================
    # singleton cluster
    # ========================================================

    singleton = (
        cluster_summary[
            cluster_summary[
                "size"
            ] == 1
        ]
        .copy()
    )

    splits = [
        "train",
        "valid",
        "test",
    ]

    current_n = {
        split: 0
        for split in splits
    }

    current_positive = {
        split: 0
        for split in splits
    }

    current_negative = {
        split: 0
        for split in splits
    }

    assignment = {}

    # ========================================================
    # 先分配所有非 singleton cluster
    # ========================================================

    for row in multi.itertuples(
        index=False
    ):

        cluster_id = int(
            row.cluster_id
        )

        cluster_size = int(
            row.size
        )

        cluster_positive = int(
            row.pos
        )

        cluster_negative = int(
            row.neg
        )

        candidates = []

        for split in splits:

            # ------------------------------------------------
            # 硬约束：
            # 总样本不能超过目标
            # ------------------------------------------------

            if (
                current_n[split]
                + cluster_size
                >
                targets[split]
            ):

                continue

            # ------------------------------------------------
            # 正样本不能超过目标
            # ------------------------------------------------

            if (
                current_positive[split]
                + cluster_positive
                >
                target_positive[split]
            ):

                continue

            # ------------------------------------------------
            # 负样本不能超过目标
            # ------------------------------------------------

            if (
                current_negative[split]
                + cluster_negative
                >
                target_negative[split]
            ):

                continue

            new_n = (
                current_n[split]
                + cluster_size
            )

            new_positive = (
                current_positive[split]
                + cluster_positive
            )

            new_negative = (
                current_negative[split]
                + cluster_negative
            )

            # ------------------------------------------------
            # 填充进度
            # ------------------------------------------------

            n_fill = (
                new_n
                /
                max(
                    1,
                    targets[split],
                )
            )

            positive_fill = (
                new_positive
                /
                max(
                    1,
                    target_positive[
                        split
                    ],
                )
            )

            negative_fill = (
                new_negative
                /
                max(
                    1,
                    target_negative[
                        split
                    ],
                )
            )

            # ------------------------------------------------
            # score 越小越好
            #
            # 希望：
            # 总数填充进度
            # 正样本填充进度
            # 负样本填充进度
            # 尽量同步
            # ------------------------------------------------

            score = (
                (
                    n_fill
                    -
                    positive_fill
                ) ** 2
                +
                (
                    n_fill
                    -
                    negative_fill
                ) ** 2
                +
                1e-3
                * (
                    1.0
                    -
                    n_fill
                )
            )

            candidates.append(
                (
                    score,
                    split,
                )
            )

        # ====================================================
        # 没有任何 split 可以接收该 cluster
        # ====================================================

        if not candidates:

            raise RuntimeError(
                "当前 cluster 无法在保持总样本数和标签比例约束下分配。\n"
                f"cluster_id={cluster_id}, "
                f"size={cluster_size}, "
                f"positive={cluster_positive}, "
                f"negative={cluster_negative}\n"
                "可以尝试更换 --seed。"
            )

        _, best_split = min(
            candidates,
            key=lambda x: x[0],
        )

        assignment[
            cluster_id
        ] = best_split

        current_n[
            best_split
        ] += cluster_size

        current_positive[
            best_split
        ] += cluster_positive

        current_negative[
            best_split
        ] += cluster_negative

    # ========================================================
    # 将 singleton 分成：
    # positive singleton
    # negative singleton
    # ========================================================

    positive_singletons = (
        singleton.loc[
            singleton["pos"] == 1,
            "cluster_id",
        ]
        .astype(int)
        .to_numpy()
    )

    negative_singletons = (
        singleton.loc[
            singleton["pos"] == 0,
            "cluster_id",
        ]
        .astype(int)
        .to_numpy()
    )

    rng.shuffle(
        positive_singletons
    )

    rng.shuffle(
        negative_singletons
    )

    positive_pointer = 0
    negative_pointer = 0

    # ========================================================
    # 用 singleton 精确补足
    # ========================================================

    for split in splits:

        need_positive = (
            target_positive[split]
            -
            current_positive[split]
        )

        need_negative = (
            target_negative[split]
            -
            current_negative[split]
        )

        if (
            need_positive < 0
            or
            need_negative < 0
        ):

            raise RuntimeError(
                f"{split} 已经超过标签目标："
                f"need_positive={need_positive}, "
                f"need_negative={need_negative}"
            )

        # ----------------------------------------------------
        # 检查 singleton 是否足够
        # ----------------------------------------------------

        if (
            positive_pointer
            + need_positive
            >
            len(
                positive_singletons
            )
        ):

            raise RuntimeError(
                "正类 singleton 数不足，"
                "无法完成精确划分。"
            )

        if (
            negative_pointer
            + need_negative
            >
            len(
                negative_singletons
            )
        ):

            raise RuntimeError(
                "负类 singleton 数不足，"
                "无法完成精确划分。"
            )

        # ----------------------------------------------------
        # positive singleton
        # ----------------------------------------------------

        selected_positive = (
            positive_singletons[
                positive_pointer:
                positive_pointer
                + need_positive
            ]
        )

        for cluster_id in (
            selected_positive
        ):

            assignment[
                int(cluster_id)
            ] = split

        positive_pointer += (
            need_positive
        )

        # ----------------------------------------------------
        # negative singleton
        # ----------------------------------------------------

        selected_negative = (
            negative_singletons[
                negative_pointer:
                negative_pointer
                + need_negative
            ]
        )

        for cluster_id in (
            selected_negative
        ):

            assignment[
                int(cluster_id)
            ] = split

        negative_pointer += (
            need_negative
        )

        current_n[
            split
        ] += (
            need_positive
            +
            need_negative
        )

        current_positive[
            split
        ] += need_positive

        current_negative[
            split
        ] += need_negative

    # ========================================================
    # 所有 singleton 应全部用完
    # ========================================================

    if (
        positive_pointer
        != len(
            positive_singletons
        )
        or
        negative_pointer
        != len(
            negative_singletons
        )
    ):

        raise RuntimeError(
            "存在未分配 singleton："
            f"positive_left="
            f"{len(positive_singletons)-positive_pointer}, "
            f"negative_left="
            f"{len(negative_singletons)-negative_pointer}"
        )

    # ========================================================
    # 写回 dataframe
    # ========================================================

    output = df.copy()

    output[
        "split"
    ] = (
        output[
            "cluster_id"
        ]
        .map(
            assignment
        )
    )

    # --------------------------------------------------------
    # 检查是否存在未分配 cluster
    # --------------------------------------------------------

    if (
        output["split"]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "发现未分配 cluster。"
        )

    # --------------------------------------------------------
    # 核心审计：
    # 一个 cluster 只能出现在一个 split
    # --------------------------------------------------------

    split_count_per_cluster = (
        output.groupby(
            "cluster_id"
        )["split"]
        .nunique()
    )

    if (
        split_count_per_cluster.max()
        != 1
    ):

        raise RuntimeError(
            "发现某个 cluster "
            "被拆分到多个 split。"
        )

    # ========================================================
    # 输出统计
    # ========================================================

    print(
        "[SPLIT] target:",
        targets,
    )

    print(
        "[SPLIT] actual:",
        output[
            "split"
        ]
        .value_counts()
        .to_dict(),
    )

    print(
        "[SPLIT] target positive counts:",
        target_positive,
    )

    print(
        "[SPLIT] positive fractions:"
    )

    print(
        output.groupby(
            "split"
        )[
            "class_label"
        ]
        .mean()
    )

    return (
        output,
        targets,
    )


# ============================================================
# 12. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Graph-cluster "
            "leave-cluster-out split"
        )
    )

    parser.add_argument(
        "--data_csv",
        required=True,
        help=(
            "输入数据 CSV。"
            "支持 Feature/Label。"
        ),
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help="输出目录",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.65,
        help=(
            "建图相似度阈值，"
            "默认 0.65"
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=32,
        help="Numba CPU 线程数",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="cluster split 随机种子",
    )

    parser.add_argument(
        "--reuse_edges_npz",
        default=None,
        help=(
            "可选。复用已有 "
            "graph_edges.npz。"
            "注意：必须来自完全相同的"
            "相似度定义和 threshold。"
        ),
    )

    parser.add_argument(
        "--skip_max_similarity",
        action="store_true",
        help=(
            "如果只想构建 graph/split，"
            "暂时不计算 valid/test "
            "到 train 的 MaxSim。"
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # 输出目录
    # ========================================================

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_dir = (
        output_dir
        /
        "data_splits"
    )

    split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Numba threads
    # ========================================================

    set_num_threads(
        args.threads
    )

    print(
        f"[NUMBA] threads="
        f"{get_num_threads()}"
    )

    # ========================================================
    # 数据读取
    # ========================================================

    df = load_unique_dataset(
        args.data_csv
    )

    sequences = (
        df["sequence"]
        .tolist()
    )

    encoded, lens = (
        encode_sequences(
            sequences
        )
    )

    n = len(df)

    total_pairs = (
        n
        * (n - 1)
        // 2
    )

    print(
        f"[PAIR] total_pairs="
        f"{total_pairs:,}"
    )

    # ========================================================
    # Graph edge
    # ========================================================

    if args.reuse_edges_npz:

        print(
            "[GRAPH] reusing edges:"
        )

        print(
            args.reuse_edges_npz
        )

        loaded = np.load(
            args.reuse_edges_npz
        )

        edges = loaded[
            "edges"
        ]

        print(
            f"[GRAPH] reused edges="
            f"{len(edges):,}"
        )

    else:

        print(
            f"[GRAPH] scanning "
            f"N={n:,}, "
            f"threshold="
            f"{args.threshold}"
        )

        # ----------------------------------------------------
        # 第一遍：
        # 统计 edge 数
        # ----------------------------------------------------

        counts = (
            count_edges_per_i(
                encoded,
                lens,
                args.threshold,
            )
        )

        offsets = np.zeros(
            n,
            dtype=np.int64,
        )

        if n > 1:

            offsets[1:] = (
                np.cumsum(
                    counts[:-1]
                )
            )

        total_edges = int(
            counts.sum()
        )

        print(
            f"[GRAPH] edges="
            f"{total_edges:,}"
        )

        # ----------------------------------------------------
        # 第二遍：
        # 写入 edge
        # ----------------------------------------------------

        edges = fill_edges(
            encoded,
            lens,
            args.threshold,
            offsets,
            counts,
        )

        edge_path = (
            output_dir
            /
            "graph_edges.npz"
        )

        np.savez_compressed(
            edge_path,
            edges=edges,
        )

        print(
            f"[GRAPH] saved: "
            f"{edge_path}"
        )

    # ========================================================
    # Connected components
    # ========================================================

    df[
        "cluster_id"
    ] = build_clusters(
        n,
        edges,
    )

    cluster_sizes = (
        df.groupby(
            "cluster_id"
        )
        .size()
    )

    df[
        "cluster_size"
    ] = (
        df[
            "cluster_id"
        ]
        .map(
            cluster_sizes
        )
        .astype(int)
    )

    n_clusters = int(
        len(cluster_sizes)
    )

    largest_cluster = int(
        cluster_sizes.max()
    )

    n_singletons = int(
        (
            cluster_sizes
            == 1
        )
        .sum()
    )

    print(
        f"[CLUSTER] "
        f"n={n_clusters:,}, "
        f"largest="
        f"{largest_cluster:,}, "
        f"singletons="
        f"{n_singletons:,}"
    )

    # ========================================================
    # Cluster size table
    # ========================================================

    cluster_table = (
        cluster_size_table(
            df
        )
    )

    cluster_table_path = (
        output_dir
        /
        "cluster_size_distribution.csv"
    )

    cluster_table.to_csv(
        cluster_table_path,
        index=False,
    )

    print(
        f"[CLUSTER] table saved: "
        f"{cluster_table_path}"
    )

    # ========================================================
    # Whole-cluster split
    # ========================================================

    df, targets = (
        assign_clusters(
            df,
            seed=args.seed,
        )
    )

    # ========================================================
    # Audit 1：
    # threshold edge 是否跨 split
    # ========================================================

    split_array = (
        df[
            "split"
        ]
        .to_numpy()
    )

    violations = 0

    for (
        a,
        b,
    ) in edges:

        if (
            split_array[
                int(a)
            ]
            !=
            split_array[
                int(b)
            ]
        ):

            violations += 1

    print(
        "[AUDIT] "
        "cross-split edges "
        ">= threshold: "
        f"{violations}"
    )

    if violations != 0:

        raise RuntimeError(
            "存在 similarity >= threshold "
            "的跨 split edge。"
        )

    # ========================================================
    # Audit 2：
    # Valid/Test -> Train 最大相似度
    # ========================================================

    if not args.skip_max_similarity:

        train_idx = (
            df.index[
                df[
                    "split"
                ]
                ==
                "train"
            ]
            .to_numpy(
                dtype=np.int64
            )
        )

        for split in [
            "valid",
            "test",
        ]:

            query_idx = (
                df.index[
                    df[
                        "split"
                    ]
                    ==
                    split
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )

            print(
                f"[MAXSIM] "
                f"{split} -> train: "
                f"{len(query_idx):,} "
                f"x "
                f"{len(train_idx):,}"
            )

            values = (
                max_similarity_query_to_reference(
                    encoded,
                    lens,
                    query_idx,
                    train_idx,
                )
            )

            df.loc[
                query_idx,
                "max_similarity_to_train",
            ] = values

            print(
                f"[MAXSIM] {split}: "
                f"max="
                f"{float(values.max()):.6f}, "
                f"mean="
                f"{float(values.mean()):.6f}"
            )

        # train 自身不定义这个值
        df.loc[
            df["split"]
            == "train",
            "max_similarity_to_train",
        ] = np.nan

    # ========================================================
    # 保存完整 graph split
    # ========================================================

    split_csv_path = (
        output_dir
        /
        "graph_cluster_split.csv"
    )

    df.to_csv(
        split_csv_path,
        index=False,
    )

    # ========================================================
    # 分别保存 train / valid / test
    # ========================================================

    for split in [
        "train",
        "valid",
        "test",
    ]:

        split_df = df[
            df[
                "split"
            ]
            ==
            split
        ].copy()

        split_path = (
            split_dir
            /
            f"{split}_split.csv"
        )

        split_df.to_csv(
            split_path,
            index=False,
        )

        print(
            f"[SAVE] {split}: "
            f"{len(split_df):,} -> "
            f"{split_path}"
        )

    # ========================================================
    # Audit JSON
    # ========================================================

    audit = {
        "n_unique_sequences":
            int(len(df)),

        "threshold":
            float(
                args.threshold
            ),

        "similarity_definition":
            (
                "max exact matches with "
                "shorter peptide fully contained "
                "in longer peptide / longer length"
            ),

        "allow_internal_gap":
            False,

        "allow_terminal_overhang":
            False,

        "n_edges":
            int(
                len(edges)
            ),

        "n_clusters":
            int(
                df[
                    "cluster_id"
                ]
                .nunique()
            ),

        "largest_cluster":
            int(
                largest_cluster
            ),

        "n_singleton_clusters":
            int(
                n_singletons
            ),

        "target_sizes":
            targets,

        "actual_sizes":
            {
                key:
                    int(value)

                for (
                    key,
                    value,
                )
                in (
                    df[
                        "split"
                    ]
                    .value_counts()
                    .to_dict()
                    .items()
                )
            },

        "class_positive_fraction":
            {
                key:
                    float(value)

                for (
                    key,
                    value,
                )
                in (
                    df.groupby(
                        "split"
                    )[
                        "class_label"
                    ]
                    .mean()
                    .to_dict()
                    .items()
                )
            },

        "cross_split_edges_ge_threshold":
            int(
                violations
            ),
    }

    # ========================================================
    # 加入 MaxSim 审计
    # ========================================================

    if not args.skip_max_similarity:

        audit[
            "valid_max_similarity_to_train"
        ] = float(
            df.loc[
                df["split"]
                == "valid",
                "max_similarity_to_train",
            ]
            .max()
        )

        audit[
            "test_max_similarity_to_train"
        ] = float(
            df.loc[
                df["split"]
                == "test",
                "max_similarity_to_train",
            ]
            .max()
        )

    audit_path = (
        output_dir
        /
        "split_audit.json"
    )

    with open(
        audit_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            audit,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ========================================================
    # 最终汇总
    # ========================================================

    print()
    print(
        "=" * 72
    )

    print(
        "Graph-cluster split completed"
    )

    print(
        "=" * 72
    )

    print(
        f"Unique peptides : "
        f"{len(df):,}"
    )

    print(
        f"Edges           : "
        f"{len(edges):,}"
    )

    print(
        f"Clusters        : "
        f"{n_clusters:,}"
    )

    print(
        f"Largest cluster : "
        f"{largest_cluster:,}"
    )

    print(
        f"Singletons      : "
        f"{n_singletons:,}"
    )

    print()

    print(
        "Split sizes:"
    )

    print(
        df[
            "split"
        ]
        .value_counts()
    )

    print()

    print(
        "Positive fractions:"
    )

    print(
        df.groupby(
            "split"
        )[
            "class_label"
        ]
        .mean()
    )

    print()

    print(
        "Cross-split threshold "
        f"edges: {violations}"
    )

    if not args.skip_max_similarity:

        valid_max = (
            df.loc[
                df["split"]
                == "valid",
                "max_similarity_to_train",
            ]
            .max()
        )

        test_max = (
            df.loc[
                df["split"]
                == "test",
                "max_similarity_to_train",
            ]
            .max()
        )

        print(
            "Valid max similarity "
            f"to train: "
            f"{valid_max:.6f}"
        )

        print(
            "Test max similarity "
            f"to train : "
            f"{test_max:.6f}"
        )

    print(
        "=" * 72
    )

    print(
        f"[DONE] "
        f"{split_csv_path}"
    )

    print(
        f"[DONE] "
        f"{audit_path}"
    )


# ============================================================
# 13. Entry
# ============================================================

if __name__ == "__main__":

    main()