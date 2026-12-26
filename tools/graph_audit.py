"""核查历史 0.65 两版图和分配策略。原始 AP 冲突不参与回归，不自动决定如何合并。"""
import argparse
import hashlib
import importlib.util
import os
import platform
from pathlib import Path
import subprocess
import tempfile
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def compile_checker(binary):
    flags = []
    if platform.machine() == 'x86_64' and Path('/proc/cpuinfo').exists():
        if 'popcnt' in Path('/proc/cpuinfo').read_text():
            flags.append('-mpopcnt')
    subprocess.run(['g++', '-O3', '-std=c++17', '-fopenmp', *flags,
                    str(ROOT/'tools/graph_edges.cpp'), '-o', str(binary)], check=True)


def run(binary, payload, output, threads, *args):
    with output.open('wb') as f:
        subprocess.run([str(binary), *args], check=True, env={**os.environ, 'OMP_NUM_THREADS':str(threads)},
                       input=payload.encode('ascii'), stdout=f)
    return pd.read_csv(output, float_precision='round_trip')


def audit(csv, out, threads=4, seed=42, order="input", reference=None):
    if threads < 1:
        raise ValueError('threads must be positive')
    raw = pd.read_csv(csv, keep_default_na=False)
    if not raw.Feature.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]{1,10}').all():
        raise ValueError('需要 1–10 位标准氨基酸大写序列')
    raw['Label'] = pd.to_numeric(raw.Label,errors='raise')
    if not np.isfinite(raw.Label).all():
        raise ValueError('存在非法 AP')
    raw['class_label'] = (raw.Label > 1.5).astype(int)
    if raw.groupby('Feature').class_label.nunique().max() > 1:
        raise ValueError('存在跨分类阈值冲突，先核实标签')
    df = raw[['Feature','class_label']].rename(columns={'Feature':'sequence'}).drop_duplicates().reset_index(drop=True)
    if order=='lexical':
        df=df.sort_values('sequence',kind='stable').reset_index(drop=True)
    report = dict(order=order,input_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(), seed=seed, threshold=0.65,
                  raw_rows=len(raw), unique=len(df), conflicting_ap=int((raw.groupby('Feature').Label.nunique()>1).sum()))
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/'checker'
        compile_checker(binary)
        edges = run(binary, '\n'.join(df.sequence)+'\n', out/'edges.csv', threads)
        for mode, suffix in [('overhang',''),('contained','_FIXED')]:
            path = ROOT/'workflows/graph'/('01_build_graph_cluster_split'+suffix+'.py')
            spec = importlib.util.spec_from_file_location('partition_'+mode, path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            pairs = edges.loc[edges[mode]==1,['i','j']].to_numpy()
            df['cluster_id'] = m.build_clusters(len(df),pairs)
            sizes = df.cluster_id.value_counts()
            df['cluster_size'] = df.cluster_id.map(sizes)
            part, targets = m.assign_clusters(df,seed=seed)
            if part.split.value_counts().to_dict()!=targets:
                raise RuntimeError('划分未达到预期大小')
            payload = '\n'.join(part.sequence+' '+part.split)+'\n'
            sim = run(binary,payload,Path(tmp)/'scores.csv',threads,mode).set_index('row_id').max_similarity_to_train
            part['max_similarity_to_train'] = sim
            if set(sim.index)!=set(part.index[part.split!='train']) or not sim.between(0,0.65,inclusive='left').all():
                raise RuntimeError('相似度检查失败')
            part.to_csv(out/(mode+'_audit_only.csv'),index=False)
            test = part[part.split=='test']
            s=test.max_similarity_to_train
            masks=[s<=.5,(s>.5)&(s<.6),(s>=.6)&(s<.65)]
            report[mode]=dict(edges=len(pairs),clusters=len(sizes),largest=int(sizes.max()),singletons=int((sizes==1).sum()),
                              split=targets, test_min=float(s.min()), test_max=float(s.max()),
                              exclusive_n=[int(mask.sum()) for mask in masks],
                              exclusive_positive=[int(test.class_label[mask].sum()) for mask in masks],
                              cumulative_n=[int((s<=x).sum()) for x in [.5,5/9,4/7,.6,.625]])
            report[mode]["cumulative_positive"]=[int(test.class_label[s<=x].sum()) for x in [.5,5/9,4/7,.6,.625]]
            if reference:
                table=pd.read_csv(reference)
                counts={}
                for group,n in [('exclusive',3),('cumulative',5)]:
                    sub=table[table.group_type==group]
                    if len(sub)!=n:
                        raise ValueError('参考分组行数错误')
                    for field,col in [('n','n'),('positive','SAFP_n')]:
                        key=group+'_'+field
                        counts[key]=report[mode][key]==sub[col].tolist()
                report[mode]["matches_console_counts"]=counts
                report['reference_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest()
    result=json.dumps(report,ensure_ascii=False,indent=2)
    (out/'graph_check.json').write_text(result+'\n',encoding='utf-8')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,default=Path('local/input/esm2/Sequential_Peptides/collection_of_peptide_data.csv'))
    p.add_argument('--out',type=Path,default=Path('local/graph_audit'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--order',choices=['input','lexical'],default='input')
    p.add_argument('--reference',type=Path,help='历史 3 + 5 行固定顺序的 all_similarity_metrics_from_console.csv')
    audit(**vars(p.parse_args()))
