"""建立新对照。固定 T4000 和原 valid，训练去交叉。冲突处理必须显式选择。"""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np


def create(src,out,policy):
    names=['train','valid','test']
    paths=[src/f'official_t4000_{k}.csv' for k in names]
    tr,va,te=[pd.read_csv(path,keep_default_na=False) for path in paths]
    for df in [tr,va,te]:
        df['Label']=pd.to_numeric(df.Label,errors='raise')
        if not df.Feature.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all() or not np.isfinite(df.Label).all():
            raise ValueError('需要标准大写序列和有限 AP')
    if len(te)!=4000 or len(va)!=4000 or pd.concat([va,te]).Feature.duplicated().any():
        raise ValueError('要求原 valid 和 test 各 4000 条且无重复和交集')
    initial=len(tr)
    cross=tr.Feature.isin(set(va.Feature)|set(te.Feature))
    train=tr.loc[~cross].copy()
    conflicts=train.groupby('Feature').Label.nunique()
    conflicts=conflicts[conflicts>1].index
    if len(conflicts) and policy=='error':
        raise ValueError('训练集内有不同 AP，请先核实来源，或为新对照显式指定 --policy exclude 或 mean')
    if policy=='exclude':
        train=train.loc[~train.Feature.isin(conflicts)].copy()
    elif policy=='mean':
        train['Label']=train.groupby('Feature').Label.transform('mean')
    train=train.drop_duplicates('Feature',keep='first')
    report=dict(protocol='new_t4000_fixed_external_valid',train_conflict_policy=policy,
                train_conflict_sequences=len(conflicts),train_rows_removed_by_overlap=int(cross.sum()),
                original_train_rows=initial, sizes=[len(train),len(va),len(te)],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out.mkdir(parents=True,exist_ok=False)
    for name,df in zip(['train','val','test'],[train,va,te]):
        df[['Feature','Label']].rename(columns={'Feature':'sequence','Label':'ap'}).to_csv(out/(name+'.csv'),index=False)
    (out/'policy.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('local/input/esm2'))
    p.add_argument('--out',type=Path,default=Path('local/strict_new'))
    p.add_argument('--policy',choices=['error','exclude','mean'],default='error')
    a=p.parse_args()
    create(a.input,a.out,a.policy)
