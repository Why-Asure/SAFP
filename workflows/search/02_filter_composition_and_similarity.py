#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

AA_STR = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_INT = {a:i for i,a in enumerate(AA_STR)}
AROM = set("FWY"); HYD = set("AVILMFWY"); CHARGED = set("DEKR")


def clean_seq(s):
    s = str(s).upper().strip()
    if not s or set(s) - set(AA_STR):
        raise ValueError(f"Nonstandard or empty sequence: {s!r}")
    return s


def comp(seq):
    s=clean_seq(seq); L=len(s); c=Counter(s)
    probs=np.asarray(list(c.values()),dtype=float)/L
    return {
        "unique_aa":len(c),
        "max_residue_count":max(c.values()),
        "max_residue_fraction":max(c.values())/L,
        "aromatic_count":sum(a in AROM for a in s),
        "aromatic_fraction":sum(a in AROM for a in s)/L,
        "hydrophobic_fraction":sum(a in HYD for a in s)/L,
        "charged_fraction":sum(a in CHARGED for a in s)/L,
        "composition_entropy":float(-(probs*np.log2(probs)).sum()),
    }


def encode_group(seqs):
    if not seqs: return np.empty((0,0),dtype=np.int8)
    L=len(seqs[0]); a=np.empty((len(seqs),L),dtype=np.int8)
    for i,s in enumerate(seqs): a[i]=[AA_TO_INT[x] for x in s]
    return a


def build_groups(seqs):
    groups={}; lists={}
    for L in sorted(set(map(len,seqs))):
        x=[s for s in seqs if len(s)==L]
        groups[L]=encode_group(x); lists[L]=x
    return groups,lists


def max_similarity_one(candidate, groups, lists):
    c=np.asarray([AA_TO_INT[a] for a in candidate],dtype=np.int8); lc=len(candidate)
    best=-1.0; best_seq=None; best_matches=0
    lengths=sorted(groups.keys(), key=lambda lt:min(lc,lt)/max(lc,lt), reverse=True)
    for lt in lengths:
        max_possible=min(lc,lt)/max(lc,lt)
        if max_possible <= best: continue
        arr=groups[lt]
        if not len(arr): continue
        denom=max(lc,lt); best_counts=np.zeros(arr.shape[0],dtype=np.int16)
        for offset in range(-(lc-1),lt):
            t0=max(0,offset); t1=min(lt,offset+lc)
            if t1<=t0: continue
            c0=t0-offset; c1=c0+(t1-t0)
            counts=np.sum(arr[:,t0:t1]==c[c0:c1],axis=1)
            best_counts=np.maximum(best_counts,counts)
        idx=int(np.argmax(best_counts)); score=float(best_counts[idx])/denom
        if score>best:
            best=score; best_seq=lists[lt][idx]; best_matches=int(best_counts[idx])
            if best>=1.0: break
    return best,best_seq,best_matches


def load_sequences(path):
    d=pd.read_csv(path,keep_default_na=False)
    col="sequence" if "sequence" in d.columns else "Feature"
    x=[clean_seq(s) for s in d[col].dropna()]
    return sorted(set(s for s in x if s))


def derive_limits(dataset_path, L):
    d=pd.read_csv(dataset_path,keep_default_na=False); col="sequence" if "sequence" in d.columns else "Feature"
    seq=[clean_seq(s) for s in d[col].dropna()]
    seq=[s for s in seq if len(s)==L]
    if not seq: raise ValueError(f"Composition reference has no valid {L}-mers.")
    F=pd.DataFrame([comp(s) for s in seq])
    limits={
        "min_unique_aa":int(math.floor(F["unique_aa"].quantile(0.01))),
        "max_residue_fraction":float(F["max_residue_fraction"].quantile(0.99)),
        "max_aromatic_fraction":float(F["aromatic_fraction"].quantile(0.99)),
        "max_charged_fraction":float(F["charged_fraction"].quantile(0.99)),
    }
    return limits,F


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidates",required=True)
    p.add_argument("--dataset",required=True,help="full/reference dataset used to derive empirical composition envelope")
    p.add_argument("--train_csv",nargs="+",required=True)
    p.add_argument("--experimental_positive_csv",default=None,help="optional experimentally confirmed positive reference; annotation only")
    p.add_argument("--out_dir",required=True)
    p.add_argument("--novelty_threshold",type=float,default=0.65)
    p.add_argument("--max_aromatic_count",type=int,default=-1,help="optional anti-shortcut cap; -1 disables")
    p.add_argument("--audit_limit",type=int,default=20000,help="if empirical-filtered pool is larger, audit top half + random half")
    p.add_argument("--top_diverse",type=int,default=100)
    p.add_argument("--diversity_threshold",type=float,default=0.80)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    cand=pd.read_csv(args.candidates,keep_default_na=False).drop_duplicates("sequence").copy()
    cand["sequence"]=cand["sequence"].map(clean_seq)
    if not len(cand):
        raise ValueError("No candidates passed screening. Retain screen_summary.json; no novelty figure is available.")
    L=int(cand["length"].mode().iloc[0]) if "length" in cand.columns else len(cand.iloc[0]["sequence"])

    if not cand["sequence"].str.len().eq(L).all():
        raise ValueError("Use candidates of one fixed length only.")
    limits,F=derive_limits(args.dataset,L)
    with open(out/"composition_limits.json","w",encoding="utf-8") as f: json.dump(limits,f,indent=2)
    feats=pd.DataFrame([comp(s) for s in cand["sequence"]],index=cand.index)
    cand=pd.concat([cand,feats],axis=1)
    ok=(cand["unique_aa"]>=limits["min_unique_aa"])
    ok&=(cand["max_residue_fraction"]<=limits["max_residue_fraction"]+1e-12)
    ok&=(cand["aromatic_fraction"]<=limits["max_aromatic_fraction"]+1e-12)
    ok&=(cand["charged_fraction"]<=limits["max_charged_fraction"]+1e-12)
    cand["composition_ok_empirical"]=ok
    if args.max_aromatic_count>=0:
        cand["anti_aromatic_ok"]=cand["aromatic_count"]<=args.max_aromatic_count
    else:
        cand["anti_aromatic_ok"]=True
    pool=cand[cand["composition_ok_empirical"] & cand["anti_aromatic_ok"]].copy()

    # To keep exact audit tractable if candidate pool is huge, retain strongest half + random half.
    if args.audit_limit>0 and len(pool)>args.audit_limit:
        n_top=args.audit_limit//2; n_rand=args.audit_limit-n_top
        top=pool.sort_values(["AP_mean","P_SA_mean"],ascending=[False,False]).head(n_top)
        remain=pool.drop(top.index)
        rnd=remain.sample(n=min(n_rand,len(remain)),random_state=args.seed)
        pool=pd.concat([top,rnd]).drop_duplicates("sequence")
        pool["similarity_audit_sampling"]="top_plus_random"
    else:
        pool["similarity_audit_sampling"]="all"

    train=set()
    for x in args.train_csv: train.update(load_sequences(x))
    train=sorted(train)
    if not train: raise ValueError("Training reference is empty.")
    groups,lists=build_groups(train)
    same=[s for s in train if len(s)==L]; same_groups,same_lists=build_groups(same) if same else ({},{})
    # cross-length containment guard: any exact L-mer window observed in training
    train_windows=set()
    for s in train:
        if len(s)>=L:
            train_windows.update(s[i:i+L] for i in range(len(s)-L+1))

    exp_groups=exp_lists=None
    if args.experimental_positive_csv:
        exp=load_sequences(args.experimental_positive_csv); exp_groups,exp_lists=build_groups(exp)

    rows=[]
    for _,r in tqdm(pool.iterrows(),total=len(pool),desc="Exact similarity audit",unit="candidate"):
        s=r["sequence"]
        sim,near,m=max_similarity_one(s,groups,lists)
        if same:
            sim_same,near_same,m_same=max_similarity_one(s,same_groups,same_lists)
        else:
            sim_same,near_same,m_same=np.nan,None,0
        z=r.to_dict(); z.update({
            "MaxSim_train_all":sim,"nearest_train_sequence":near,"best_matches_train":m,
            "MaxSim_train_same_length":sim_same,"nearest_train_same_length":near_same,
            "contained_exactly_in_training":s in train_windows,
        })
        if exp_groups is not None:
            es,en,em=max_similarity_one(s,exp_groups,exp_lists)
            z.update({"MaxSim_experimental_positive":es,"nearest_experimental_positive":en})
        rows.append(z)
    aud=pd.DataFrame(rows)
    if aud.empty:
        aud=pool.copy()
        for col in ["MaxSim_train_all","nearest_train_sequence","best_matches_train","MaxSim_train_same_length","nearest_train_same_length","contained_exactly_in_training"]:
            aud[col]=pd.Series(dtype=bool if col=="contained_exactly_in_training" else float)
        if exp_groups is not None:
            aud["MaxSim_experimental_positive"]=pd.Series(dtype=float)
            aud["nearest_experimental_positive"]=pd.Series(dtype=str)
    aud["novel_to_training"]=(aud["MaxSim_train_all"]<args.novelty_threshold) & (~aud["contained_exactly_in_training"])
    aud.to_csv(out/"audited_candidates.csv",index=False)
    final=aud[aud["novel_to_training"]].copy().sort_values(["AP_mean","P_SA_mean","MaxSim_train_all"],ascending=[False,False,True])
    final.to_csv(out/"final_candidates.csv",index=False)

    # Greedy diversity selection among final candidates.
    chosen=[]
    for _,r in final.iterrows():
        s=r["sequence"]
        keep=True
        for c in chosen:
            # pairwise score using the exact same metric
            g,l=build_groups([c])
            sim,_,_=max_similarity_one(s,g,l)
            if sim>=args.diversity_threshold:
                keep=False; break
        if keep:
            chosen.append(s)
            if len(chosen)>=args.top_diverse: break
    diverse=final[final["sequence"].isin(chosen)].copy()
    rank={s:i+1 for i,s in enumerate(chosen)}
    diverse["diverse_rank"]=diverse["sequence"].map(rank)
    diverse=diverse.sort_values("diverse_rank")
    diverse.to_csv(out/"top_diverse_candidates.csv",index=False)

    summary=pd.DataFrame([{
        "raw_joint_candidates":len(cand),"composition_pass":int(cand["composition_ok_empirical"].sum()),
        "composition_and_anti_aromatic_pass":int((cand["composition_ok_empirical"]&cand["anti_aromatic_ok"]).sum()),
        "similarity_audited":len(aud),"novel_final":len(final),"diverse_selected":len(diverse),
        "novelty_threshold":args.novelty_threshold,"target_length":L
    }])
    summary.to_csv(out/"filter_summary.csv",index=False)
    print(summary.to_string(index=False)); print("Saved to",out)

if __name__=="__main__": main()
