"""复核已有结果表，选择性重绘。不会加载权重或产生新的模型评分。"""
import argparse
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]


def file_digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def compare(new, original):
    a,b=pd.read_csv(new),pd.read_csv(original)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-9)
    return len(a)


def split_counts(train,valid,test):
    splits={'train':train,'valid':valid,'test':test}
    cross={a+'_'+b:len(set(splits[a].Feature)&set(splits[b].Feature)) for a,b in combinations(splits,2)}
    return dict(rows={k:len(df) for k,df in splits.items()},unique={k:df.Feature.nunique() for k,df in splits.items()},
                common_sequences=cross)


def verify_dataset(src, out):
    data=src/'Sequential_Peptides/collection_of_peptide_data.csv'
    raw=pd.read_csv(data,keep_default_na=False)
    raw['Label']=pd.to_numeric(raw.Label,errors='raise')
    if not raw.Feature.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all() or not np.isfinite(raw.Label).all():
        raise ValueError('本次复核要求已清洗的原始表')
    gr=raw.groupby('Feature').Label
    conflicts=gr.nunique()
    raw[raw.Feature.isin(conflicts[conflicts>1].index)].to_csv(out/'check_conflicting_ap.csv',index=False)
    parts=[pd.read_csv(src/f'official_t4000_{key}.csv') for key in ['train','valid','test']]
    def sorted_df(df):
        return df[['Feature','Label']].sort_values(['Feature','Label']).reset_index(drop=True)
    pd.testing.assert_frame_equal(sorted_df(raw),sorted_df(pd.concat(parts)))
    tr,va,te=parts
    pool=pd.concat([x.assign(split=k) for k,x in zip(['train','valid','test'],parts)])
    pool[pool.groupby('Feature').split.transform('nunique')>1].to_csv(out/'check_t4000_overlap.csv',index=False)
    train,val=train_test_split(tr,test_size=.10,stratify=tr.Label>1.5,random_state=42)
    dev,test=train_test_split(raw,test_size=.10,random_state=42)
    rt,rv=train_test_split(dev,test_size=.2222,random_state=42)
    return dict(raw_rows=len(raw), unique=raw.Feature.nunique(), conflicts=int((conflicts>1).sum()),
                binary_conflicts=int(((gr.min()<=1.5)&(gr.max()>1.5)).sum()), equals_threshold=int((raw.Label==1.5).sum()),
                official=split_counts(tr,va,te), reconstructed_cls_defaults=split_counts(train,val,te),
                reconstructed_reg_defaults=split_counts(rt,rv,test))


def check_keys(path):
    df=pd.read_csv(path)
    for col in ['pair_id','role','K']:
        if col in df and not df[col].astype(str).str.fullmatch('[A-Za-z0-9_-]+').all():
            raise ValueError(f'文件名字段异常 {path.name} {col}')


def call(script,*args):
    subprocess.run([sys.executable,str(ROOT/'workflows'/script),*map(str,args)],check=True,
                   env={**os.environ,'MPLBACKEND':'Agg'})


def replay(src,out,plots):
    manifest=json.loads((src/'inputs.json').read_text(encoding='utf-8'))
    for k,entry in manifest.items():
        for name,h in entry['files'].items():
            path=src/k/name
            if not path.resolve().is_relative_to(src.resolve()) or file_digest(path)!=h:
                raise ValueError('输入文件不匹配 '+name)
    out.mkdir(parents=True,exist_ok=False)
    report={'dataset':verify_dataset(src/'esm2',out)}
    a=src/'ab'/'结果'
    p=src/'peptide5'/'结果'
    sat,ex,ga=a/'01_saturation',a/'02_exhaustive',a/'03_ga'
    for path in [src/'ab/pairs.csv',sat/'saturation_mutagenesis_long.csv',sat/'position_summary.csv',*ga.glob('*_history.csv')]:
        check_keys(path)
    call('search/00_audit_length_and_cutoff.py','--dataset',src/'esm2/Sequential_Peptides/collection_of_peptide_data.csv',
         '--out_dir',out/'dataset')
    checks={}
    for f in sorted((p/'00_audit').glob('full_dataset*.csv')):
        checks[f.name]=compare(out/'dataset'/f.name,f)
    info=json.loads((p/'01_screen/screen_summary.json').read_text())
    n=0
    for chunk in pd.read_csv(p/'01_screen/L5_joint_candidates_raw.csv',chunksize=100000):
        if not ((chunk.P_SA_mean>=info['classification_cutoff'])&(chunk.AP_mean>=info['AP_cutoff'])&
                (chunk.sequence.str.len()==info['length'])).all():
            raise ValueError('原始候选中有不满足记录条件的行')
        n+=len(chunk)
    if n!=info['n_joint_pass']:
        raise ValueError('联筛数量和汇总不符')
    report['checked_hit_rows']=n
    report['model_count_in_summary']=info['n_models']
    report['total_in_summary']=info['n_screened']
    report['filters']={}
    for mode in ['primary','anti_aromatic']:
        folder=p/('02_filter_'+mode)
        audited=folder/'audited_candidates.csv'
        final=folder/'final_candidates.csv'
        top=pd.read_csv(folder/'top_diverse_candidates.csv')
        final_table=pd.read_csv(final)
        stats=pd.read_csv(folder/'filter_summary.csv').iloc[0]
        audited_table=pd.read_csv(audited)
        counts=[n,len(audited_table),len(final_table),len(top)]
        if counts!=[stats.raw_joint_candidates,stats.similarity_audited,stats.novel_final,stats.diverse_selected]:
            raise ValueError('筛选汇总有误 '+mode)
        if not set(top.sequence)<=set(final_table.sequence)<=set(audited_table.sequence):
            raise ValueError('筛选记录不一致 '+mode)
        report['filters'][mode]=dict(audited=counts[1],final=counts[2],top=counts[3],
                              top_FWY_counts=top.sequence.str.count('[FWY]').value_counts().to_dict())
        if plots:
            call('search/03_plot_screen_results.py','--audited_csv',audited,'--final_csv',final,'--out_dir',out/mode)
    call('ab/04_epistasis_analysis.py','--pairs',src/'ab/pairs.csv','--saturation_dir',sat,
         '--exhaustive_dir',ex,'--out_dir',out/'epistasis')
    for f in sorted((a/'04_epistasis').glob('*.csv')):
        checks[f.name]=compare(out/'epistasis'/f.name,f)
    call('ab/06_compare_ga_vs_exhaustive.py','--exhaustive_dir',ex,'--ga_dir',ga,'--out_csv',out/'ga_vs_exact.csv')
    checks['ga_vs_exact.csv']=compare(out/'ga_vs_exact.csv',a/'ga_vs_exact.csv')
    if len(checks)!=17:
        raise ValueError('原包应含 17 张可对照表')
    report['matched_csv_rows']=checks
    report['ga_runs']=len(pd.read_csv(ga/'ga_best_each_run.csv'))
    report['ga_exact_sequence_matches']=int(pd.read_csv(out/'ga_vs_exact.csv').found_exact_sequence.sum())
    if plots:
        call('ab/05_make_figures.py','--saturation_dir',sat,'--ga_dir',ga,'--epistasis_dir',out/'epistasis',
             '--out_dir',out/'ab_figures')
        import matplotlib.image as mpimg
        files=list(out.rglob('*.png'))
        if len(files)!=34 or not all(mpimg.imread(f).std()>0 for f in files):
            raise ValueError('核对本批预期的 34 张非空 PNG')
        report['nonblank_png']=len(files)
    result=json.dumps(report,ensure_ascii=False,indent=2)
    (out/'report.json').write_text(result+'\n',encoding='utf-8')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('local/input'))
    p.add_argument('--out',type=Path,default=Path('local/replay'))
    p.add_argument('--plots',action='store_true')
    args=p.parse_args()
    replay(args.input,args.out,args.plots)
