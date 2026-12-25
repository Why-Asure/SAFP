#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_mutation_guided_ga.py

Mutation-guided Genetic Algorithm for B -> self-assembling optimization.

分别独立运行 EXACT K=1, K=2, K=3：
    exactly K positions different from original B.

GA 使用 saturation mutagenesis 的信息做“有偏提议”：
    guidance_prob (默认0.70)：
        更倾向选择 delta_AP 高、delta_PSA 高的位点/氨基酸
    1-guidance_prob：
        仍然随机探索，避免被单点效应困住

Selection:
    tournament size=3
    使用可解释的 lexicographic 排序，不使用人为加权总分：
        1. 是否同时 AP>1.5 且 P(SA)>0.9
        2. AP 更高
        3. P(SA) 更高
        4. 理化变化更小
        5. ensemble AP_std 更小

Crossover:
    合并父代 mutation sets，再修复为 exactly K 个 mutation。

Mutation:
    修改 mutation position 或 replacement AA；始终保持 exactly K。

建议：
K=1/K=2 的 GA 结果与 exhaustive 结果比较，验证 GA 搜索可靠性。
"""
from __future__ import annotations
import argparse
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from model_adapter import EnsemblePredictor
from safp.design import add_model_arguments, build_predictor, validate_pairs, validate_saturation, write_manifest

AA20 = "ACDEFGHIKLMNPQRSTVWY"


def raw_phys(seq):
    p = ProteinAnalysis(seq)
    return np.array([
        p.molecular_weight()/1000.0,
        p.aromaticity(),
        p.instability_index()/100.0,
        p.gravy(),
        p.isoelectric_point()/10.0,
    ], dtype=float)


def hamming(a,b):
    return sum(x != y for x,y in zip(a,b))


def individual_to_seq(wt, individual):
    chars = list(wt)
    for pos, aa in individual:
        chars[pos] = aa
    return "".join(chars)


def normalize_individual(ind):
    return tuple(sorted(ind, key=lambda x: x[0]))


def build_guidance(sat_df, pair_id):
    g = sat_df[
        (sat_df["pair_id"] == pair_id)
        & (sat_df["role"] == "B")
        & (sat_df["is_wt_cell"] == 0)
    ].copy()
    if len(g) == 0:
        raise ValueError(f"No B saturation rows for {pair_id}")

    # 正向增益；加很小 epsilon 以保证所有选项都有非零概率
    g["guide_score"] = (
        np.maximum(g["delta_AP"].to_numpy(), 0.0)
        + 0.25 * np.maximum(g["delta_P_SA"].to_numpy(), 0.0)
        + 1e-4
    )
    pos_score = g.groupby("position")["guide_score"].max().to_dict()
    aa_score = defaultdict(dict)
    for _, r in g.iterrows():
        aa_score[int(r["position"]) - 1][r["mut_aa"]] = float(r["guide_score"])
    return pos_score, aa_score


def weighted_choice(items, weights, rng):
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        return rng.choice(items)
    weights = weights / weights.sum()
    idx = rng.choices(range(len(items)), weights=weights.tolist(), k=1)[0]
    return items[idx]


def sample_individual(wt, k, pos_score, aa_score, guidance_prob, rng):
    available = list(range(len(wt)))
    chosen = []

    while len(chosen) < k:
        remaining = [p for p in available if p not in chosen]
        if rng.random() < guidance_prob:
            weights = [pos_score.get(p+1, 1e-4) for p in remaining]
            pos = weighted_choice(remaining, weights, rng)
        else:
            pos = rng.choice(remaining)
        chosen.append(pos)

    ind = []
    for pos in chosen:
        aas = [aa for aa in AA20 if aa != wt[pos]]
        if rng.random() < guidance_prob:
            weights = [aa_score.get(pos, {}).get(aa, 1e-4) for aa in aas]
            aa = weighted_choice(aas, weights, rng)
        else:
            aa = rng.choice(aas)
        ind.append((pos, aa))
    return normalize_individual(ind)


def crossover(wt, p1, p2, k, pos_score, aa_score, guidance_prob, rng):
    # 每个位点可能来自任意父代；冲突时随机选择一个 replacement
    choices = defaultdict(list)
    for pos, aa in list(p1) + list(p2):
        if aa not in choices[pos]:
            choices[pos].append(aa)

    candidate_positions = list(choices.keys())
    child = []

    if len(candidate_positions) > k:
        # 保留更有潜力的位置
        candidate_positions = sorted(
            candidate_positions,
            key=lambda p: pos_score.get(p+1, 0.0),
            reverse=True,
        )[:k]

    for pos in candidate_positions:
        options = choices[pos]
        child.append((pos, rng.choice(options)))

    # 不足 K 时补充
    while len(child) < k:
        used = {p for p,_ in child}
        remaining = [p for p in range(len(wt)) if p not in used]
        if rng.random() < guidance_prob:
            weights = [pos_score.get(p+1,1e-4) for p in remaining]
            pos = weighted_choice(remaining, weights, rng)
        else:
            pos = rng.choice(remaining)
        aas = [aa for aa in AA20 if aa != wt[pos]]
        if rng.random() < guidance_prob:
            weights = [aa_score.get(pos,{}).get(aa,1e-4) for aa in aas]
            aa = weighted_choice(aas, weights, rng)
        else:
            aa = rng.choice(aas)
        child.append((pos, aa))

    return normalize_individual(child)


def mutate(wt, ind, k, pos_score, aa_score, guidance_prob, rng):
    ind = list(ind)

    if rng.random() < 0.5:
        # 改一个 replacement AA
        idx = rng.randrange(k)
        pos, old_aa = ind[idx]
        aas = [aa for aa in AA20 if aa != wt[pos] and aa != old_aa]
        if rng.random() < guidance_prob:
            weights = [aa_score.get(pos,{}).get(aa,1e-4) for aa in aas]
            aa = weighted_choice(aas, weights, rng)
        else:
            aa = rng.choice(aas)
        ind[idx] = (pos, aa)
    else:
        # 换一个 mutation position
        idx = rng.randrange(k)
        used = {p for j,(p,_) in enumerate(ind) if j != idx}
        remaining = [p for p in range(len(wt)) if p not in used]
        if rng.random() < guidance_prob:
            weights = [pos_score.get(p+1,1e-4) for p in remaining]
            pos = weighted_choice(remaining, weights, rng)
        else:
            pos = rng.choice(remaining)
        aas = [aa for aa in AA20 if aa != wt[pos]]
        if rng.random() < guidance_prob:
            weights = [aa_score.get(pos,{}).get(aa,1e-4) for aa in aas]
            aa = weighted_choice(aas, weights, rng)
        else:
            aa = rng.choice(aas)
        ind[idx] = (pos, aa)

    return normalize_individual(ind)


def rank_key(row):
    # 越大越好；最后两个项取负表示 phys/AP_std 越小越好
    return (
        int(row["feasible"]),
        float(row["AP_mean"]),
        float(row["P_SA_mean"]),
        -float(row["phys_distance_raw5"]),
        -float(row["AP_std"]),
    )


def evaluate_population(
    wt, population, predictor, cache, wt_phys,
    ap_threshold, p_threshold
):
    missing = []
    seq_by_ind = {}
    for ind in population:
        seq = individual_to_seq(wt, ind)
        seq_by_ind[ind] = seq
        if seq not in cache:
            missing.append(seq)

    # 去重复后批量预测
    missing = list(dict.fromkeys(missing))
    if missing:
        pred = predictor.predict(missing)
        for i, seq in enumerate(missing):
            cache[seq] = {
                "AP_mean": float(pred["AP_mean"][i]),
                "AP_std": float(pred["AP_std"][i]),
                "P_SA_mean": float(pred["P_SA_mean"][i]),
                "P_SA_std": float(pred["P_SA_std"][i]),
            }

    rows = []
    for ind in population:
        seq = seq_by_ind[ind]
        x = dict(cache[seq])
        x.update({
            "individual": ind,
            "sequence": seq,
            "mutations": ";".join(f"{wt[p]}{p+1}{aa}" for p,aa in ind),
            "phys_distance_raw5": float(np.linalg.norm(raw_phys(seq)-wt_phys)),
        })
        x["feasible"] = int(
            x["AP_mean"] > ap_threshold
            and x["P_SA_mean"] > p_threshold
        )
        rows.append(x)
    return rows


def tournament(rows, rng, size=3):
    cand = rng.sample(rows, min(size, len(rows)))
    return max(cand, key=rank_key)


def dedupe_fill(population, wt, k, target_n, pos_score, aa_score, guidance_prob, rng):
    population = list(dict.fromkeys(population))
    seen = set(population)
    attempts = 0
    while len(population) < target_n and attempts < target_n * 50:
        ind = sample_individual(wt,k,pos_score,aa_score,guidance_prob,rng)
        if ind not in seen:
            seen.add(ind)
            population.append(ind)
        attempts += 1
    return population[:target_n]


def run_ga(
    pair_id, wt, predictor, sat_df, k,
    population_size, generations, crossover_rate, mutation_rate,
    elite_n, guidance_prob, seed, ap_threshold, p_threshold,
):
    rng = random.Random(seed)
    pos_score, aa_score = build_guidance(sat_df, pair_id)
    wt_phys = raw_phys(wt)
    cache = {}

    population = [
        sample_individual(wt,k,pos_score,aa_score,guidance_prob,rng)
        for _ in range(population_size)
    ]
    population = dedupe_fill(
        population, wt,k,population_size,pos_score,aa_score,guidance_prob,rng
    )

    history = []
    evaluated_archive = {}
    best_key_seen = None
    stagnant = 0

    for gen in range(generations + 1):
        rows = evaluate_population(
            wt,population,predictor,cache,wt_phys,ap_threshold,p_threshold
        )
        rows_sorted = sorted(rows, key=rank_key, reverse=True)
        best = rows_sorted[0]

        for r in rows:
            evaluated_archive[r["sequence"]] = dict(r)

        history.append({
            "generation": gen,
            "pair_id": pair_id,
            "K": k,
            "best_sequence": best["sequence"],
            "best_mutations": best["mutations"],
            "best_AP": best["AP_mean"],
            "best_P_SA": best["P_SA_mean"],
            "best_feasible": best["feasible"],
            "mean_AP": float(np.mean([r["AP_mean"] for r in rows])),
            "mean_P_SA": float(np.mean([r["P_SA_mean"] for r in rows])),
            "feasible_rate": float(np.mean([r["feasible"] for r in rows])),
            "unique_population": len({r["sequence"] for r in rows}),
        })

        current_key = rank_key(best)
        if best_key_seen is None or current_key > best_key_seen:
            best_key_seen = current_key
            stagnant = 0
        else:
            stagnant += 1

        if gen == generations:
            break
        if stagnant >= 20:
            print(f"[Early stop] {pair_id} K={k}: no best improvement for 20 generations.")
            break

        elites = [r["individual"] for r in rows_sorted[:elite_n]]
        next_pop = list(elites)

        while len(next_pop) < population_size:
            r1 = tournament(rows, rng, 3)
            r2 = tournament(rows, rng, 3)
            p1, p2 = r1["individual"], r2["individual"]

            if rng.random() < crossover_rate:
                child = crossover(
                    wt,p1,p2,k,pos_score,aa_score,guidance_prob,rng
                )
            else:
                child = p1

            if rng.random() < mutation_rate:
                child = mutate(
                    wt,child,k,pos_score,aa_score,guidance_prob,rng
                )

            next_pop.append(child)

        population = dedupe_fill(
            next_pop, wt,k,population_size,pos_score,aa_score,guidance_prob,rng
        )

    hist = pd.DataFrame(history)
    archive = pd.DataFrame(list(evaluated_archive.values()))
    if len(archive):
        archive = archive.sort_values(
            ["feasible","AP_mean","P_SA_mean","phys_distance_raw5"],
            ascending=[False,False,False,True],
        ).reset_index(drop=True)
    return hist, archive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.csv")
    ap.add_argument("--saturation_dir", required=True)
    add_model_arguments(ap)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=[1,2,3])
    ap.add_argument("--population", type=int, default=200)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--crossover_rate", type=float, default=0.6)
    ap.add_argument("--mutation_rate", type=float, default=0.2)
    ap.add_argument("--elite_n", type=int, default=10)
    ap.add_argument("--guidance_prob", type=float, default=0.70)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11,22,33,44,55])
    ap.add_argument("--ap_threshold", type=float, default=1.5)
    ap.add_argument("--p_threshold", type=float, default=0.90)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=512)
    args = ap.parse_args()

    if min(args.population, args.generations, args.elite_n, args.batch_size) < 1 or args.elite_n > args.population:
        ap.error("invalid population/generation/elite/batch size")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)

    pair_df = validate_pairs(args.pairs, args.ks)
    b_df = pair_df[pair_df["role"]=="B"].copy()
    sat_df = pd.read_csv(Path(args.saturation_dir) / "saturation_mutagenesis_long.csv", dtype={"pair_id":str}, keep_default_na=False)
    predictor = build_predictor(args, EnsemblePredictor)
    verified = validate_saturation(args, predictor)
    write_manifest(out, args, predictor, verified)

    best_rows = []

    for _, b in b_df.iterrows():
        pid = b["pair_id"]
        wt = b["sequence"]

        for k in args.ks:
            for seed in args.seeds:
                print(f"\n[GA] {pid} | K={k} | seed={seed}")
                hist, archive = run_ga(
                    pair_id=pid,
                    wt=wt,
                    predictor=predictor,
                    sat_df=sat_df,
                    k=k,
                    population_size=args.population,
                    generations=args.generations,
                    crossover_rate=args.crossover_rate,
                    mutation_rate=args.mutation_rate,
                    elite_n=args.elite_n,
                    guidance_prob=args.guidance_prob,
                    seed=seed,
                    ap_threshold=args.ap_threshold,
                    p_threshold=args.p_threshold,
                )
                prefix = f"{pid}_K{k}_seed{seed}"
                hist.to_csv(out / f"{prefix}_history.csv", index=False)
                archive.to_csv(out / f"{prefix}_archive.csv", index=False)

                if len(archive):
                    best = archive.iloc[0]
                    best_rows.append({
                        "pair_id":pid,
                        "K":k,
                        "seed":seed,
                        "best_sequence":best["sequence"],
                        "mutations":best["mutations"],
                        "AP_mean":best["AP_mean"],
                        "AP_std":best["AP_std"],
                        "P_SA_mean":best["P_SA_mean"],
                        "P_SA_std":best["P_SA_std"],
                        "feasible":best["feasible"],
                        "phys_distance_raw5":best["phys_distance_raw5"],
                    })

    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(out / "ga_best_each_run.csv", index=False)

    if len(best_df):
        consensus = (
            best_df
            .sort_values(
                ["feasible","AP_mean","P_SA_mean","phys_distance_raw5"],
                ascending=[False,False,False,True],
            )
            .groupby(["pair_id","K"], as_index=False)
            .first()
        )
        consensus.to_csv(out / "ga_best_by_pair_K.csv", index=False)

    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
