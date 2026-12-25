#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exhaustively enumerate a fixed peptide length and screen with FULL+Phys.
Both scores are evaluated for every candidate, either by two single-task models or by the legacy joint model. Classification -> regression is logical filter order, not an early-compute shortcut.
"""
from __future__ import annotations
import argparse, csv, itertools, json, math, time
from pathlib import Path
import numpy as np
from tqdm import tqdm
from model_adapter import EnsemblePredictor
from safp.design import add_model_arguments, build_predictor, validate_pairs, validate_saturation, write_manifest

AA = "ACDEFGHIKLMNPQRSTVWY"


def batched_product(length: int, batch_n: int):
    it = itertools.product(AA, repeat=length)
    while True:
        chunk = list(itertools.islice(it, batch_n))
        if not chunk: break
        yield ["".join(x) for x in chunk]


def main():
    p = argparse.ArgumentParser()
    add_model_arguments(p)
    p.add_argument("--length", type=int, default=5)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--p_threshold", type=float, default=0.90)
    p.add_argument("--ap_threshold", type=float, default=1.5)
    p.add_argument("--batch_size", type=int, default=512, help="internal model batch")
    p.add_argument("--generation_batch", type=int, default=4096, help="sequence generation chunk")
    p.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    p.add_argument("--save_stage1", action="store_true", help="save all classification-passed sequences")
    p.add_argument("--background_keep", type=int, default=100000)
    p.add_argument("--max_sequences", type=int, default=0, help="pilot limit; 0 means the full 20^L space")
    args = p.parse_args()

    if args.length < 1 or args.generation_batch < 1 or args.batch_size < 1 or args.max_sequences < 0 or args.background_keep < 0:
        p.error("length/batches must be positive; limits nonnegative")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=False)
    full_total = 20 ** args.length
    total = full_total if args.max_sequences <= 0 else min(full_total, args.max_sequences)
    predictor = build_predictor(args, EnsemblePredictor)
    n_models = len(predictor.models)
    write_manifest(out, args, predictor)

    final_csv = out / f"L{args.length}_joint_candidates_raw.csv"
    stage1_csv = out / f"L{args.length}_classification_pass.csv"
    background_csv = out / f"L{args.length}_background_sample.csv"
    cols = ["sequence","length","AP_mean","AP_std","P_SA_mean","P_SA_std"]
    with open(final_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(cols)
    if args.save_stage1:
        with open(stage1_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(cols)
    with open(background_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(cols)

    n_cls = n_joint = 0
    bg_written = 0
    stride = max(1, total // max(1, args.background_keep))
    global_i = 0
    t0 = time.time()
    bar = tqdm(total=total, desc=f"Exhaustive {args.length}-mer", unit="seq")

    processed = 0
    for seqs in batched_product(args.length, args.generation_batch):
        if processed >= total:
            break
        if processed + len(seqs) > total:
            seqs = seqs[: total - processed]
        pred = predictor.predict(seqs)
        ap = pred["AP_mean"]; aps = pred["AP_std"]
        ps = pred["P_SA_mean"]; pss = pred["P_SA_std"]
        cls_mask = ps >= args.p_threshold
        joint_mask = cls_mask & (ap >= args.ap_threshold)
        n_cls += int(cls_mask.sum()); n_joint += int(joint_mask.sum())

        if args.save_stage1 and cls_mask.any():
            with open(stage1_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for j in np.where(cls_mask)[0]:
                    w.writerow([seqs[j], args.length, float(ap[j]), float(aps[j]), float(ps[j]), float(pss[j])])

        if joint_mask.any():
            with open(final_csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for j in np.where(joint_mask)[0]:
                    w.writerow([seqs[j], args.length, float(ap[j]), float(aps[j]), float(ps[j]), float(pss[j])])

        bg_rows = []
        for j in range(len(seqs)):
            if bg_written < args.background_keep and (global_i + j) % stride == 0:
                bg_rows.append([seqs[j], args.length, float(ap[j]), float(aps[j]), float(ps[j]), float(pss[j])])
                bg_written += 1
        if bg_rows:
            with open(background_csv, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(bg_rows)
        global_i += len(seqs)
        processed += len(seqs)
        bar.update(len(seqs))
    bar.close()

    elapsed = time.time() - t0
    summary = {
        "length": args.length,
        "full_sequence_space": full_total,
        "n_screened": total,
        "n_models": n_models,
        "model_route": predictor.provenance["route"],
        "n_classification_models": 1 if predictor.provenance["route"] == "independent_single_tasks" else n_models,
        "n_regression_models": 1 if predictor.provenance["route"] == "independent_single_tasks" else n_models,
        "classification_cutoff": args.p_threshold,
        "AP_cutoff": args.ap_threshold,
        "n_classification_pass": n_cls,
        "frac_classification_pass": n_cls/total,
        "n_joint_pass": n_joint,
        "frac_joint_pass": n_joint/total,
        "seconds": elapsed,
        "seq_per_second": total/max(elapsed,1e-9),
    }
    with open(out / "screen_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Joint candidate pool:", final_csv)

if __name__ == "__main__":
    main()
