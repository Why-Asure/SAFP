"""将两套新版单任务的预测与同一份 Graph-LCO 划分按序列对齐，交给 08 复算。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def aligned(frame, ref, name):
    if frame.sequence.duplicated().any() or not frame.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all():
        raise ValueError(name+' 非法序列或重复')
    d=frame.set_index('sequence')
    if set(d.index)!=set(ref):
        raise ValueError(name+' 序列集合不一致')
    return d.loc[ref]


def combine(cls,reg,graph):
    if not len(cls) or cls.sequence.duplicated().any():
        raise ValueError('需要唯一的测试序列')
    ref=cls.sequence.tolist()
    c=aligned(cls,ref,'classification')
    r=aligned(reg,ref,'regression')
    g=aligned(graph,ref,'graph')
    if not g.max_similarity_to_train.between(0,.65,inclusive='left').all():
        raise ValueError('缺失或越界的 MaxSim')
    if not c.prob_safp.between(0,1).all() or not (c.predicted_label==(c.prob_safp>.5)).all():
        raise ValueError('分类概率或标签异常')
    if not np.isfinite(r.predicted_ap).all() or not np.isfinite(c.ap).all():
        raise ValueError('AP 非有限')
    for y in [r.ap,g.reg_label_raw]:
        if not np.allclose(c.ap,y,rtol=0,atol=1e-7):
            raise ValueError('真实 AP 不一致')
    for y in [c.label,r.label,g.class_label]:
        if not (y==(c.ap>1.5)).all():
            raise ValueError('真实类别或阈值不一致')
    return pd.DataFrame(dict(class_label=c.label,pred_class=c.predicted_label,pred_class_prob=c.prob_safp,
                             reg_label_raw=r.ap,pred_reg_label=r.predicted_ap,
                             max_similarity_to_train=g.max_similarity_to_train)).reset_index()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cls',type=Path,required=True)
    p.add_argument('--reg',type=Path,required=True)
    p.add_argument('--graph',type=Path,required=True,help='原 graph_cluster_split.csv')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    read=lambda path:pd.read_csv(path,keep_default_na=False)
    g=read(a.graph)
    if set(g.split)!={'train','valid','test'} or g.sequence.duplicated().any() or g.groupby('cluster_id').split.nunique().max()!=1:
        raise ValueError('检查图划分名称、序列和整簇留出')
    if not g.cluster_id.astype(str).str.strip().ne('').all():
        raise ValueError('缺少 cluster_id')
    for split, key in [('train','train'),('val','valid'),('test','test')]:
        target=g[g.split==key]
        for run in [a.cls,a.reg]:
            d=aligned(read(run/'data_splits'/(split+'.csv')),target.sequence.tolist(),split)
            if not np.allclose(d.ap,target.reg_label_raw,rtol=0,atol=1e-7):
                raise ValueError('划分的原始标签不一致')
    output=combine(read(a.cls/'test_predictions.csv'),read(a.reg/'test_predictions.csv'),g[g.split=='test'])
    a.out.parent.mkdir(exist_ok=True,parents=True)
    output.to_csv(a.out,mode='x',index=False)
    print('Matched',len(output),'test rows')


if __name__=='__main__':
    main()
