#!/usr/bin/env python3
"""Replay historical SAFP classification and AP regression without training.

Run on the original server environment. Uses known local files only, checks
SHA256, checks sequence/label order, loads all model tensors strictly, and
compares outputs against saved predictions. Never overwrites source results.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import traceback

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from scipy.stats import pearsonr, spearmanr

HERE = Path(os.environ.get('SAFP_REPLAY_MANIFEST_DIR', Path(__file__).resolve().parent)).expanduser().resolve()
CLS = 'output/ablation_study/version_Full+Phys'
REG = 'output/regression_comparison/layer2_mean/Full+Phys'
ABL = 'output/regression_ablation_study/version_Full+Phys'
PHYS = ['phys_mw','phys_aromaticity','phys_instability','phys_gravy','phys_pi']
RUNS = {
    'classification_best': (CLS+'/best_model/pytorch_model.bin', 'classification'),
    'regression_L2_31500': (REG+'/checkpoints/checkpoint-31500/pytorch_model.bin','regression'),
    'classification_old_678': (CLS+'/checkpoints/checkpoint-678/pytorch_model.bin','classification'),
}
FLOAT = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
VECTOR = re.compile(r'\[\s*'+FLOAT+r'(?:[\s,]+'+FLOAT+r'){4}\s*\]')

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def check_file(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size!=size:
        raise ValueError('Size differs from archived manifest: '+str(path))
    got=sha256(path)
    if got!=digest:
        raise ValueError('SHA256 differs from archived manifest: '+str(path))
    return got

def verify_inputs(root, base, run, trust_scaler=False):
    # The expected digest files are frozen from this user's uploaded evidence.
    idx={x['path']:x for x in json.loads((HERE/'expected_main_hashes.json').read_text())['files']}
    base_idx=json.loads((HERE/'expected_base_hashes.json').read_text())
    for n,digest in base_idx.items():check_file(base/n,digest)
    weight,task=RUNS[run]
    p=CLS if task=='classification' else REG
    files=[weight,p+'/data_splits/test_split.csv',p+'/test_predictions.csv',
           p+'/experiment_info.json',p+'/final_metrics.json']
    if task=='classification':
        files += [p+'/data_splits/train_split.csv',p+'/best_model/vocab.txt',
                  p+'/best_model/special_tokens_map.json',p+'/best_model/tokenizer_config.json']
        if trust_scaler:files += [p+'/physchem_scaler.pkl']
    else:
        files += [p+'/data_splits/train_split.csv']
    results={}
    for n in files:
        e=idx[n];results[n]=check_file(root/n,e['sha256'],e['bytes'])
    return results

def parse_features(series):
    # Historical pandas stores numpy arrays as "[0.1 0.2 ...]", not JSON.
    rows=[]
    for i,x in enumerate(series):
        x=str(x).strip()
        if VECTOR.fullmatch(x) is None:
            raise ValueError('Malformed five-feature vector, row '+str(i))
        v=np.array(re.findall(FLOAT,x),dtype=np.float32)
        if v.shape!=(5,) or not np.isfinite(v).all():
            raise ValueError('Invalid five-feature vector, row '+str(i))
        rows.append(v)
    return np.vstack(rows)

def prepare_tables(root, task, trust_scaler=False):
    p=root/(CLS if task=='classification' else REG)
    train=pd.read_csv(p/'data_splits/train_split.csv')
    test=pd.read_csv(p/'data_splits/test_split.csv')
    saved=pd.read_csv(p/'test_predictions.csv')
    if len(saved)!=len(test) or not np.array_equal(saved.sequence.values,test.sequence.values):
        raise ValueError('Saved prediction rows and test sequence order differ; do not align by guess.')
    if not test.sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all():
        raise ValueError('Unexpected sequence characters in test table')
    if task=='classification':
        if not np.array_equal(saved.true_label.values,test.label.values):
            raise ValueError('Saved classification labels differ from test labels')
        if not np.array_equal(saved.sample_id.values,test.sample_id.values):
            raise ValueError('Saved sample IDs differ from test IDs')
        if not np.allclose(saved.raw_label,test.raw_label,atol=1e-10,rtol=0):
            raise ValueError('AP labels differ')
        if not np.array_equal(test.label.values,(test.raw_label>1.5).astype(int)):
            raise ValueError('Classification labels do not follow AP>1.5')
        xtrain=train[PHYS].to_numpy(dtype=np.float32)
        xtest=test[PHYS].to_numpy(dtype=np.float32)
        if not np.isfinite(xtrain).all() or not np.isfinite(xtest).all():
            raise ValueError('Nonfinite input features')
        reconstructed=StandardScaler().fit(xtrain)
        scaler=reconstructed
        details={'feature_mode':'reconstructed from saved raw TRAIN columns only',
                 'mean':reconstructed.mean_.tolist(),'scale':reconstructed.scale_.tolist()}
        if trust_scaler:
            # Explicit opt-in, own archived pickle only, hash checked before this call.
            import pickle
            with (p/'physchem_scaler.pkl').open('rb') as f: scaler=pickle.load(f)
            if not isinstance(scaler,StandardScaler) or scaler.n_features_in_!=5:
                raise ValueError('Archived object is not expected five-feature StandardScaler')
            details.update(feature_mode='trusted archived scaler; compared against reconstruction',
                           archived_mean=scaler.mean_.tolist(),archived_scale=scaler.scale_.tolist(),
                           reconstructed_matches=bool(np.allclose(scaler.mean_,reconstructed.mean_,rtol=1e-6,atol=1e-7) and
                                                     np.allclose(scaler.scale_,reconstructed.scale_,rtol=1e-6,atol=1e-7)))
        x=scaler.transform(xtest).astype(np.float32)
        target=saved.pred_class_prob.to_numpy(float)
    else:
        if not np.allclose(saved.label,test.label,rtol=0,atol=1e-10):
            raise ValueError('Saved regression target differs from test target')
        # These are already scaled by the original train-only scaler.
        # DO NOT fit or transform them again.
        xtrain=parse_features(train.phys_features)
        x=parse_features(test.phys_features)
        saved_x=parse_features(saved.phys_features)
        if not np.array_equal(x,saved_x):
            raise ValueError('Stored test and prediction feature vectors differ')
        details={'feature_mode':'original saved standardized test features, no re-normalization',
                 'train_feature_mean':xtrain.mean(0,dtype=np.float64).tolist(),
                 'train_feature_std':xtrain.std(0,dtype=np.float64).tolist()}
        target=saved.pred_reg_label.to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(target).all() or not np.isfinite(test.label.to_numpy(float)).all():
        raise ValueError('Nonfinite feature, historical prediction, or target')
    return test,saved,x,target,details

def choose_indices(n,mode,limit):
    if mode=='full':return np.arange(n)
    if limit<1:raise ValueError('Smoke limit must be positive')
    return np.unique(np.linspace(0,n-1,min(n,limit),dtype=int))

def report_metrics(task,y,p,p_class=None):
    if task=='classification':
        tn,fp,fn,tp=metrics.confusion_matrix(y,p_class,labels=[0,1]).ravel()
        return {'accuracy':float(metrics.accuracy_score(y,p_class)),
                'precision':float(metrics.precision_score(y,p_class,zero_division=0)),
                'sensitivity':float(metrics.recall_score(y,p_class,zero_division=0)),
                'specificity':float(tn/(tn+fp)) if tn+fp else None,
                'f1':float(metrics.f1_score(y,p_class,zero_division=0)),
                'mcc':float(metrics.matthews_corrcoef(y,p_class)),
                'auc':float(metrics.roc_auc_score(y,p)) if len(np.unique(y))>1 else None,
                'auprc':float(metrics.average_precision_score(y,p)) if len(np.unique(y))>1 else None,
                'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}
    mse=metrics.mean_squared_error(y,p)
    return {'mae':float(metrics.mean_absolute_error(y,p)),'mse':float(mse),'rmse':math.sqrt(mse),
            'r2':float(metrics.r2_score(y,p)) if len(y)>1 else None,
            'pearson_r':float(pearsonr(y,p)[0]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else None,
            'spearman_rho':float(spearmanr(y,p)[0]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else None}

def compare_metrics(new,ref):
    out={}
    for k,v in new.items():
        if v is not None and 'test_'+k in ref:
            old=ref['test_'+k]
            out[k]={'reference':old,'replay':v,'absolute_difference':abs(v-old),
                    'close':bool(np.isclose(v,old,atol=1e-5,rtol=1e-4))}
    return out

def build_model(base,weight,task,report):
    import torch
    from transformers import EsmForSequenceClassification
    from peft import LoraConfig, get_peft_model, TaskType
    from legacy_architectures import LegacyClassificationESM, LegacyRegressionESM
    # Use the exact candidate definitions and settings from the archived
    # legacy scripts. No network, no Trainer and no optimizer.
    raw=EsmForSequenceClassification.from_pretrained(
        str(base),num_labels=2 if task=='classification' else 1,local_files_only=True)
    args=dict(task_type=TaskType.SEQ_CLS,r=16,lora_alpha=32,lora_dropout=.1,
              target_modules=['query','key','value'])
    if task=='regression':args['modules_to_save']=['classifier']
    peft=get_peft_model(raw,LoraConfig(**args))
    model=(LegacyClassificationESM(peft,mode='Full+Phys',hidden_dim=peft.config.hidden_size,num_labels=2)
           if task=='classification' else
           LegacyRegressionESM(peft,mode='Full+Phys',hidden_dim=peft.config.hidden_size))
    state=torch.load(weight,map_location='cpu',weights_only=True)
    if isinstance(state,dict) and 'state_dict' in state and isinstance(state['state_dict'],dict):
        state=state['state_dict']
    if not isinstance(state,dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError('Checkpoint is not a tensor-only state_dict')
    expected=model.state_dict()
    report['state_dict_check']={
        'checkpoint_keys':len(state),'expected_keys':len(expected),
        'missing_keys':sorted(set(expected)-set(state)),
        'unexpected_keys':sorted(set(state)-set(expected)),
        'shape_mismatches':[{'key':k,'checkpoint':list(state[k].shape),'expected':list(expected[k].shape)}
                            for k in sorted(set(expected)&set(state)) if state[k].shape!=expected[k].shape],
        'checkpoint_lora_keys':sum('lora_' in k for k in state),
    }
    chk=report['state_dict_check']
    if chk['missing_keys'] or chk['unexpected_keys'] or chk['shape_mismatches']:
        raise RuntimeError('Checkpoint structure mismatch. See state_dict_check. No prediction was made.')
    model.load_state_dict(state,strict=True)
    model.eval()
    del state,expected
    report['state_dict_check']['strict_load']=True
    return model

def replay(root,base,run,args,report,out):
    import torch
    from transformers import EsmTokenizer
    weight,task=RUNS[run]
    modelspec={'layer_index':2,'max_seq_len':64 if task=='classification' else 32,
               'lora_r':16,'lora_alpha':32,'lora_dropout':.1,'mode':'Full+Phys'}
    report.update(candidate=run,task=task,checkpoint=weight,config=modelspec,
                  diagnostic_on_current_split=run=='classification_old_678')
    report['verified_sha256']=verify_inputs(root,base,run,args.trust_archived_scaler)
    test,saved,x,target,details=prepare_tables(root,task,args.trust_archived_scaler)
    report['features']=details
    ix=choose_indices(len(test),args.mode,args.limit)
    report['n_total']=len(test);report['n_replayed']=len(ix)
    report['mode']=args.mode
    model=build_model(base,root/weight,task,report).to(args.device)
    tokdir=root/CLS/'best_model' if task=='classification' else base
    tok=EsmTokenizer.from_pretrained(str(tokdir),local_files_only=True)
    outputs=[];classes=[]
    with torch.inference_mode():
        for start in range(0,len(ix),args.batch_size):
            ids=ix[start:start+args.batch_size]
            seq=test.sequence.iloc[ids].tolist()
            # Legacy Dataset uses fixed max_length individually; for standard
            # single-letter sequences, equivalent batch tokenization is used here.
            enc=tok(seq,padding='max_length',truncation=True,max_length=modelspec['max_seq_len'],return_tensors='pt')
            for k in ('input_ids','attention_mask'):
                assert enc[k].shape[1]==modelspec['max_seq_len']
            phys=torch.from_numpy(x[ids]).to(args.device)
            logits=model(input_ids=enc['input_ids'].to(args.device),
                         attention_mask=enc['attention_mask'].to(args.device),
                         phys_features=phys).logits.float().cpu()
            if task=='classification':
                if logits.shape!=(len(ids),2):raise ValueError('Classification output shape invalid')
                outputs.append(torch.softmax(logits,dim=1)[:,1].numpy())
                classes.append(torch.argmax(logits,dim=1).numpy())
            else:
                if logits.numel()!=len(ids):raise ValueError('Regression output shape invalid')
                outputs.append(logits.reshape(-1).numpy())
            if start==0 or (start//args.batch_size+1)%50==0:
                print(run, min(start+len(ids),len(ix)),'/',len(ix),flush=True)
    p=np.concatenate(outputs).astype(float)
    pcls=np.concatenate(classes) if classes else None
    if not np.isfinite(p).all():raise ValueError('Replay contains nonfinite predictions')
    y=test.label.to_numpy()[ix]
    original=target[ix]
    err=abs(p-original)
    report['prediction_comparison']={
        'mean_absolute_difference':float(err.mean()),
        'max_absolute_difference':float(err.max()),
        'rows_within_atol_1e_4':int((err<=1e-4).sum()),
        'all_within_atol_1e_4':bool((err<=1e-4).all()),
        'rows_within_atol_1e_5':int((err<=1e-5).sum())
    }
    saved_cls=saved.pred_class.to_numpy()[ix] if pcls is not None else None
    if pcls is not None:
        report['prediction_comparison']['predicted_class_agreement']=float(np.mean(pcls==saved_cls))
    report['replay_metrics']=report_metrics(task,y,p,pcls)
    report['saved_subset_metrics']=report_metrics(task,y,original,saved_cls)
    if args.mode=='full':
        parent=root/(CLS if task=='classification' else REG)
        report['final_metrics_comparison']=compare_metrics(report['replay_metrics'],json.loads((parent/'final_metrics.json').read_text()))
        info=json.loads((parent/'experiment_info.json').read_text()).get('metrics',{})
        report['experiment_info_metrics_comparison']=compare_metrics(report['replay_metrics'],info)
    csv=pd.DataFrame({'test_row':ix,'sequence':test.sequence.iloc[ix].to_numpy(),'label':y,
                      'saved_prediction':original,'replayed_prediction':p,'absolute_difference':err})
    if pcls is not None:csv['saved_pred_class']=saved_cls;csv['replayed_pred_class']=pcls
    csv.to_csv(out/(run+'_prediction_comparison.csv'),index=False)
    report['status']='replayed_close' if (err<=1e-4).all() and (pcls is None or np.all(pcls==saved_cls)) else 'replayed_different'
    if args.mode=='smoke':report['full_test_confirmed']=False
    else:report['full_test_confirmed']=report['status']=='replayed_close' and run!='classification_old_678'
    del model
    if args.device=='cuda':torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--home',type=Path,default=Path.home())
    ap.add_argument('--base',type=Path,default=None)
    ap.add_argument('--task',choices=['classification','regression','both'],default='both')
    ap.add_argument('--include-old-classifier',action='store_true',help='diagnostic only using current T4000 table')
    ap.add_argument('--mode',choices=['smoke','full'],default='smoke')
    ap.add_argument('--limit',type=int,default=32)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--cpu-threads',type=int,default=2)
    ap.add_argument('--trust-archived-scaler',action='store_true',help='Explicitly allow loading own authenticated historical pickle. Default recreates scaler from raw training features.')
    ap.add_argument('--preflight-only',action='store_true',help='hashes and tables only; no model loading')
    ap.add_argument('--out',type=Path,required=True,help='new output directory')
    args=ap.parse_args()
    if args.batch_size<1 or args.cpu_threads<1:ap.error('batch-size and cpu-threads must be positive')
    root=args.home.resolve(); base=(args.base or root/'esm2_8m_local').resolve()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    runs=[]
    if args.task in ('classification','both'):
        runs.append('classification_best')
        if args.include_old_classifier:runs.append('classification_old_678')
    if args.task in ('regression','both'):runs.append('regression_L2_31500')
    env={}
    report={'mode':args.mode,'requested_device':args.device,'runs':{}}
    error=False
    if not args.preflight_only:
        try:
            import torch,transformers,peft
            torch.set_num_threads(args.cpu_threads)
            if args.device=='cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA requested but not visible; use an allocated GPU node.')
            env={'torch':torch.__version__,'transformers':transformers.__version__,
                 'peft':peft.__version__,'cuda_available':torch.cuda.is_available()}
            if args.device=='cuda':env['gpu']=torch.cuda.get_device_name(0)
        except Exception as exc:
            report['environment_error']=str(exc)
            (out/'reload_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
            raise
    report['environment']=env
    for run in runs:
        r={};report['runs'][run]=r
        try:
            if args.preflight_only:
                r['verified_sha256']=verify_inputs(root,base,run,args.trust_archived_scaler)
                t,_,_,_,d=prepare_tables(root,RUNS[run][1],args.trust_archived_scaler)
                r.update(status='preflight_ok',test_rows=len(t),features=d)
            else:replay(root,base,run,args,r,out)
        except Exception as exc:
            r.update(status='error',error=str(exc),traceback=traceback.format_exc())
            error=True
            print(run,'ERROR',exc,flush=True)
        else:print(run,r['status'],flush=True)
        (out/'reload_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print('Report:',(out/'reload_report.json').resolve())
    if error:raise SystemExit(1)

if __name__=='__main__':main()
