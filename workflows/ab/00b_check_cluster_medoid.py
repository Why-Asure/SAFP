#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
00b_check_cluster_medoid.py

验证 pairs.csv 中选定序列是否真的是各自 LCO cluster 的 medoid（类中心代表序列）。

定义：
    distance(i,j) = 1 - sliding_identity_long_norm(i,j)
    medoid = cluster 中与所有其他成员平均距离最小的真实序列

注意：
- cluster assignment 必须是你最终论文使用的同一套 LCO clustering 结果。
- 这个“medoid”定义是基于当前 sliding identity metric 的代表序列，
  不等于 embedding centroid。
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

AA20=set("ACDEFGHIKLMNPQRSTVWY")


def clean_seq(s):
    return "".join(x for x in str(s).upper().strip() if x in AA20)


def sim(a,b):
    best=0
    for offset in range(-(len(b)-1),len(a)):
        m=0
        for i,x in enumerate(a):
            j=i-offset
            if 0<=j<len(b) and x==b[j]:
                m+=1
        if m>best:
            best=m
    return best/max(len(a),len(b))


def exact_medoid(seqs):
    n=len(seqs)
    if n==1:
        return seqs[0], 0.0
    sums=np.zeros(n,dtype=float)
    for i in range(n):
        for j in range(i+1,n):
            d=1.0-sim(seqs[i],seqs[j])
            sums[i]+=d
            sums[j]+=d
    mean_dist=sums/(n-1)
    idx=int(np.argmin(mean_dist))
    return seqs[idx], float(mean_dist[idx])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True)
    ap.add_argument("--cluster_csv",required=True)
    ap.add_argument("--pairs",default="pairs.csv")
    ap.add_argument("--out_csv",required=True)
    ap.add_argument("--max_exact_cluster_size",type=int,default=5000)
    args=ap.parse_args()

    df=pd.read_csv(args.dataset).rename(columns={"Feature":"sequence","Label":"raw_label"})
    df["sequence"]=df["sequence"].map(clean_seq)
    c=pd.read_csv(args.cluster_csv)
    if not {"sequence","cluster_id"}.issubset(c.columns):
        raise ValueError("cluster_csv must contain sequence,cluster_id")
    c["sequence"]=c["sequence"].map(clean_seq)
    c=c.drop_duplicates("sequence")
    df=df.merge(c[["sequence","cluster_id"]],on="sequence",how="inner")

    pairs=pd.read_csv(args.pairs)
    pairs["sequence"]=pairs["sequence"].map(clean_seq)

    rows=[]
    for _,r in pairs.iterrows():
        seq=r["sequence"]
        hit=df[df["sequence"]==seq]
        if hit.empty:
            rows.append({
                "pair_id":r["pair_id"],"role":r["role"],"sequence":seq,
                "cluster_id":"","cluster_size":0,"medoid_sequence":"",
                "is_medoid":0,"status":"sequence not found in cluster map"
            })
            continue
        cid=str(hit.iloc[0]["cluster_id"])
        members=df[df["cluster_id"].astype(str)==cid]["sequence"].drop_duplicates().tolist()
        if len(members)>args.max_exact_cluster_size:
            rows.append({
                "pair_id":r["pair_id"],"role":r["role"],"sequence":seq,
                "cluster_id":cid,"cluster_size":len(members),"medoid_sequence":"",
                "is_medoid":0,
                "status":f"cluster too large for exact medoid > {args.max_exact_cluster_size}"
            })
            continue
        med,mean_d=exact_medoid(members)
        rows.append({
            "pair_id":r["pair_id"],"role":r["role"],"sequence":seq,
            "cluster_id":cid,"cluster_size":len(members),
            "medoid_sequence":med,
            "medoid_mean_distance":mean_d,
            "is_medoid":int(seq==med),
            "status":"OK"
        })

    out=pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out_csv,index=False)
    print(out.to_string(index=False))


if __name__=="__main__":
    main()
