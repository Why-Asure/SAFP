# -*- coding: utf-8 -*-
"""
build_graph_cluster_split.py

Create a graph-cluster leave-cluster-out split using long-normalized sliding
position identity. Edges are added when similarity >= threshold; connected
components are kept intact when assigning train/valid/test.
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


AA = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {aa: i + 1 for i, aa in enumerate(AA)}
CLASS_THRESHOLD = 1.5


def clean_sequence(seq: str) -> str:
    seq = str(seq).upper().strip()
    return "".join(ch for ch in seq if ch in AA_TO_INT)


def load_unique_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path).rename(columns={"Feature": "sequence", "Label": "raw_label"})
    missing = {"sequence", "raw_label"}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.dropna(subset=["sequence", "raw_label"]).copy()
    df["sequence"] = df["sequence"].astype(str).map(clean_sequence)
    df["reg_label_raw"] = pd.to_numeric(df["raw_label"], errors="coerce")
    df = df.dropna(subset=["reg_label_raw"])
    df = df[df["sequence"].str.len() > 0].copy()

    conflicts = df.groupby("sequence")["reg_label_raw"].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        raise ValueError(
            "Identical sequences have conflicting labels. Resolve them first. "
            f"Examples: {conflicts.index.tolist()[:10]}"
        )

    before = len(df)
    df = df.drop_duplicates(subset=["sequence"], keep="first").reset_index(drop=True)
    df["class_label"] = (df["reg_label_raw"] > CLASS_THRESHOLD).astype(np.int64)
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    print(f"[DATA] before={before:,}, unique={len(df):,}, removed={before-len(df):,}")
    print(f"[DATA] positive_fraction={df['class_label'].mean():.6f}")
    return df


def encode_sequences(sequences):
    lens = np.asarray([len(s) for s in sequences], dtype=np.int16)
    max_len = int(lens.max())
    encoded = np.zeros((len(sequences), max_len), dtype=np.uint8)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq):
            encoded[i, j] = AA_TO_INT[aa]
    return encoded, lens


@njit(cache=True, inline="always")
def _is_edge(encoded, lens, i, j, threshold):
    la = int(lens[i])
    lb = int(lens[j])
    long_len = la if la >= lb else lb
    short_len = lb if la >= lb else la
    required = int(math.ceil(threshold * long_len - 1e-12))
    if short_len < required:
        return False

    for shift in range(-(lb - 1), la):
        ia_start = shift if shift > 0 else 0
        ia_end = la
        tmp = lb + shift
        if tmp < ia_end:
            ia_end = tmp
        if ia_end <= ia_start or ia_end - ia_start < required:
            continue
        matches = 0
        for ia in range(ia_start, ia_end):
            jb = ia - shift
            if encoded[i, ia] == encoded[j, jb]:
                matches += 1
                if matches >= required:
                    return True
    return False


@njit(cache=True, inline="always")
def _pair_similarity(encoded, lens, i, j):
    la = int(lens[i])
    lb = int(lens[j])
    long_len = la if la >= lb else lb
    best = 0
    for shift in range(-(lb - 1), la):
        ia_start = shift if shift > 0 else 0
        ia_end = la
        tmp = lb + shift
        if tmp < ia_end:
            ia_end = tmp
        if ia_end <= ia_start:
            continue
        matches = 0
        for ia in range(ia_start, ia_end):
            jb = ia - shift
            if encoded[i, ia] == encoded[j, jb]:
                matches += 1
        if matches > best:
            best = matches
    return best / long_len


@njit(parallel=True, cache=True)
def count_edges_per_i(encoded, lens, threshold):
    n = len(lens)
    counts = np.zeros(n, dtype=np.int64)
    for i in prange(n - 1):
        c = 0
        for j in range(i + 1, n):
            if _is_edge(encoded, lens, i, j, threshold):
                c += 1
        counts[i] = c
    return counts


@njit(parallel=True, cache=True)
def fill_edges(encoded, lens, threshold, offsets, counts):
    total = int(offsets[-1] + counts[-1])
    edges = np.empty((total, 2), dtype=np.int32)
    n = len(lens)
    for i in prange(n - 1):
        pos = int(offsets[i])
        for j in range(i + 1, n):
            if _is_edge(encoded, lens, i, j, threshold):
                edges[pos, 0] = i
                edges[pos, 1] = j
                pos += 1
    return edges


@njit(parallel=True, cache=True)
def max_similarity_query_to_reference(encoded, lens, query_idx, ref_idx):
    out = np.zeros(len(query_idx), dtype=np.float32)
    for q in prange(len(query_idx)):
        i = int(query_idx[q])
        best = 0.0
        for rr in range(len(ref_idx)):
            j = int(ref_idx[rr])
            s = _pair_similarity(encoded, lens, i, j)
            if s > best:
                best = s
                if best >= 1.0:
                    break
        out[q] = best
    return out


class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x):
        x = int(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = int(self.parent[x])
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def build_clusters(n, edges):
    uf = UnionFind(n)
    for a, b in edges:
        uf.union(int(a), int(b))
    roots = np.asarray([uf.find(i) for i in range(n)], dtype=np.int32)
    _, cluster_ids = np.unique(roots, return_inverse=True)
    return cluster_ids.astype(np.int32)


def cluster_size_table(df):
    sizes = df.groupby("cluster_id").size()
    groups = [
        ("1 (singleton)", sizes.eq(1)),
        ("2", sizes.eq(2)),
        ("3-5", sizes.between(3, 5)),
        ("6-10", sizes.between(6, 10)),
        ("11-100", sizes.between(11, 100)),
        (">100", sizes.gt(100)),
    ]
    rows = []
    for label, mask in groups:
        selected = sizes[mask]
        n_clusters = int(mask.sum())
        n_peptides = int(selected.sum())
        rows.append({
            "cluster_size": label,
            "n_clusters": n_clusters,
            "cluster_percent": 100 * n_clusters / len(sizes),
            "n_peptides": n_peptides,
            "peptide_percent": 100 * n_peptides / len(df),
        })
    rows.append({
        "cluster_size": "Total",
        "n_clusters": int(len(sizes)),
        "cluster_percent": 100.0,
        "n_peptides": int(len(df)),
        "peptide_percent": 100.0,
    })
    return pd.DataFrame(rows)


def target_sizes(n):
    if n == 62144:
        return {"train": 48465, "valid": 4350, "test": 9329}
    train = int(round(n * 0.78))
    valid = int(round(n * 0.07))
    return {"train": train, "valid": valid, "test": n - train - valid}


def assign_clusters(df, seed=42):
    """Deterministic cluster-wise split with exact target sizes when singleton supply allows it."""
    rng = np.random.default_rng(seed)
    targets = target_sizes(len(df))
    overall_pos = float(df["class_label"].mean())
    target_pos = {k: targets[k] * overall_pos for k in targets}

    summary = df.groupby("cluster_id").agg(
        size=("sequence", "size"), pos=("class_label", "sum")
    ).reset_index()
    summary["rand"] = rng.random(len(summary))

    multi = summary[summary["size"] > 1].sort_values(
        ["size", "rand"], ascending=[False, True]
    )
    single = summary[summary["size"] == 1].copy()

    splits = ["train", "valid", "test"]
    cur_n = {s: 0 for s in splits}
    cur_pos = {s: 0 for s in splits}
    assignment = {}

    for row in multi.itertuples(index=False):
        cid, size, pos = int(row.cluster_id), int(row.size), int(row.pos)
        scored = []
        for sp in splits:
            new_n = cur_n[sp] + size
            new_pos = cur_pos[sp] + pos
            overflow = max(0, new_n - targets[sp])
            size_gap = abs(targets[sp] - new_n) / max(1, targets[sp])
            pos_gap = abs(target_pos[sp] - new_pos) / max(1.0, target_pos[sp])
            scored.append((1000.0 * overflow + size_gap + 0.2 * pos_gap, sp))
        _, best = min(scored, key=lambda x: x[0])
        assignment[cid] = best
        cur_n[best] += size
        cur_pos[best] += pos

    pos_ids = single.loc[single["pos"] == 1, "cluster_id"].astype(int).to_numpy()
    neg_ids = single.loc[single["pos"] == 0, "cluster_id"].astype(int).to_numpy()
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)
    pos_ptr = neg_ptr = 0

    for sp in ["valid", "test", "train"]:
        remain = targets[sp] - cur_n[sp]
        if remain < 0:
            raise RuntimeError(f"{sp} overflow before singleton filling; try another seed")
        desired_pos = int(round(target_pos[sp] - cur_pos[sp]))
        desired_pos = max(0, min(remain, desired_pos))

        take_pos = min(desired_pos, len(pos_ids) - pos_ptr)
        take_neg = min(remain - take_pos, len(neg_ids) - neg_ptr)
        if take_pos + take_neg < remain:
            extra = min(remain - take_pos - take_neg, len(pos_ids) - pos_ptr - take_pos)
            take_pos += extra
        if take_pos + take_neg < remain:
            extra = min(remain - take_pos - take_neg, len(neg_ids) - neg_ptr - take_neg)
            take_neg += extra

        for cid in pos_ids[pos_ptr:pos_ptr + take_pos]:
            assignment[int(cid)] = sp
        for cid in neg_ids[neg_ptr:neg_ptr + take_neg]:
            assignment[int(cid)] = sp
        pos_ptr += take_pos
        neg_ptr += take_neg
        cur_n[sp] += take_pos + take_neg
        cur_pos[sp] += take_pos

    leftovers = [(int(cid), 1) for cid in pos_ids[pos_ptr:]] + [(int(cid), 0) for cid in neg_ids[neg_ptr:]]
    for cid, label in leftovers:
        deficits = {sp: targets[sp] - cur_n[sp] for sp in splits}
        best = max(deficits, key=deficits.get)
        assignment[cid] = best
        cur_n[best] += 1
        cur_pos[best] += label

    out = df.copy()
    out["split"] = out["cluster_id"].map(assignment)
    if out["split"].isna().any():
        raise RuntimeError("Some clusters were not assigned")
    if out.groupby("cluster_id")["split"].nunique().max() != 1:
        raise RuntimeError("A cluster was split across partitions")

    print("[SPLIT] target:", targets)
    print("[SPLIT] actual:", out["split"].value_counts().to_dict())
    print("[SPLIT] positive fractions:")
    print(out.groupby("split")["class_label"].mean())
    return out, targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--threshold", type=float, default=0.65)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse_edges_npz", default=None)
    p.add_argument("--skip_max_similarity", action="store_true")
    args = p.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "data_splits").mkdir(exist_ok=True)

    set_num_threads(args.threads)
    print(f"[NUMBA] threads={get_num_threads()}")

    df = load_unique_dataset(args.data_csv)
    encoded, lens = encode_sequences(df["sequence"].tolist())
    n = len(df)

    if args.reuse_edges_npz:
        edges = np.load(args.reuse_edges_npz)["edges"]
        print(f"[GRAPH] reused edges={len(edges):,}")
    else:
        print(f"[GRAPH] scanning N={n:,}, threshold={args.threshold}")
        counts = count_edges_per_i(encoded, lens, args.threshold)
        offsets = np.zeros(n, dtype=np.int64)
        if n > 1:
            offsets[1:] = np.cumsum(counts[:-1])
        print(f"[GRAPH] edges={int(counts.sum()):,}")
        edges = fill_edges(encoded, lens, args.threshold, offsets, counts)
        np.savez_compressed(outdir / "graph_edges.npz", edges=edges)

    df["cluster_id"] = build_clusters(n, edges)
    sizes = df.groupby("cluster_id").size()
    df["cluster_size"] = df["cluster_id"].map(sizes).astype(int)
    print(f"[CLUSTER] n={len(sizes):,}, largest={int(sizes.max()):,}, singletons={int((sizes==1).sum()):,}")
    cluster_size_table(df).to_csv(outdir / "cluster_size_distribution.csv", index=False)

    df, targets = assign_clusters(df, args.seed)

    split_arr = df["split"].to_numpy()
    violations = sum(split_arr[int(a)] != split_arr[int(b)] for a, b in edges)
    print(f"[AUDIT] cross-split edges >= threshold: {violations}")

    if not args.skip_max_similarity:
        train_idx = df.index[df["split"] == "train"].to_numpy(dtype=np.int64)
        for sp in ["valid", "test"]:
            query_idx = df.index[df["split"] == sp].to_numpy(dtype=np.int64)
            print(f"[MAXSIM] {sp} -> train: {len(query_idx):,} x {len(train_idx):,}")
            vals = max_similarity_query_to_reference(encoded, lens, query_idx, train_idx)
            df.loc[query_idx, "max_similarity_to_train"] = vals
            print(f"[MAXSIM] {sp}: max={vals.max():.6f}, mean={vals.mean():.6f}")
        df.loc[df["split"] == "train", "max_similarity_to_train"] = np.nan

    df.to_csv(outdir / "graph_cluster_split.csv", index=False)
    for sp in ["train", "valid", "test"]:
        df[df["split"] == sp].to_csv(outdir / "data_splits" / f"{sp}_split.csv", index=False)

    audit = {
        "n_unique_sequences": int(len(df)),
        "threshold": float(args.threshold),
        "n_edges": int(len(edges)),
        "n_clusters": int(df["cluster_id"].nunique()),
        "largest_cluster": int(sizes.max()),
        "n_singleton_clusters": int((sizes == 1).sum()),
        "target_sizes": targets,
        "actual_sizes": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "class_positive_fraction": {k: float(v) for k, v in df.groupby("split")["class_label"].mean().to_dict().items()},
        "cross_split_edges_ge_threshold": int(violations),
    }
    if not args.skip_max_similarity:
        audit["valid_max_similarity_to_train"] = float(df.loc[df["split"] == "valid", "max_similarity_to_train"].max())
        audit["test_max_similarity_to_train"] = float(df.loc[df["split"] == "test", "max_similarity_to_train"].max())

    with open(outdir / "split_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"[DONE] {outdir / 'graph_cluster_split.csv'}")


if __name__ == "__main__":
    main()
