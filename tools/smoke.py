"""在 CPU 上用随机初始化的两层微型 ESM 和人工数据验证三项任务。只做工程检查。"""
from pathlib import Path
import argparse
import os
import sys
import runpy
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('local/smoke'))
    p.add_argument('--figures',action='store_true',help='另安装 requirements-figures.txt 后试画五图')
    p.add_argument('--design',action='store_true',help='pilot enumeration and K=1 mutation/GA using two separate tiny runs')
    opt=p.parse_args()
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1',MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1',MKL_NUM_THREADS='1')
    out=opt.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    sys.path.insert(0,str(ROOT))
    fixture=runpy.run_path(str(ROOT/'tests/test_integration.py'))
    model=fixture['make_tiny_esm'](out/'tiny_random_esm')

    def call(*args):
        subprocess.run([sys.executable,*map(str,args)],check=True)

    call('prepare_data.py','--mode','random','--data-csv','examples/toy.csv','--output-dir',out/'data','--test-fraction','.3')
    for task in ['classification','regression','multitask']:
        cfg=fixture['tiny_config'](model,task)
        cfg['data_dir']=str(out/'data')
        cfg['run_name']=task
        cfg['output_root']=str(out/'runs')
        cfg['model']['layer_index']=2
        config=out/(task+'.json')
        config.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
        call('train_'+task+'.py','--config',config)
    c=out/'runs/classification'
    r=out/'runs/regression'
    call('tools/audit.py','--runs',c,r)
    for run in [c,r]:
        call('verify_metrics.py',run)
    call('verify_reload.py',c,r,'--device','cpu')
    call('predict.py','--run-dir',r,'--input-csv','examples/query.csv','--output-csv',out/'demo_query.csv',
         '--device','cpu','--attention-json',out/'demo_weights.json')
    if opt.design:
        common=['--classification_run',c,'--regression_run',r,'--device','cpu','--batch_size','16']
        call('workflows/search/01_exhaustive_screen_fixed_length.py',*common,
             '--out_dir',out/'screen','--length','5','--max_sequences','64',
             '--p_threshold','0','--ap_threshold','-100')
        pairs='examples/pairs.csv'
        sat=out/'saturation'
        call('workflows/ab/00_validate_pairs.py','--dataset','examples/toy.csv',
             '--pairs',pairs,'--out_dir',out/'pairs_audit')
        call('workflows/ab/01_saturation_mutagenesis.py',*common,'--pairs',pairs,
             '--out_dir',sat)
        call('workflows/ab/02_exhaustive_minimal_edits.py',*common,'--pairs',pairs,
             '--saturation_dir',sat,'--out_dir',out/'exact','--ks','1')
        call('workflows/ab/03_mutation_guided_ga.py',*common,'--pairs',pairs,
             '--saturation_dir',sat,'--out_dir',out/'ga','--ks','1','--seeds','11',
             '--population','12','--elite_n','2','--generations','3')
        call('workflows/ab/06_compare_ga_vs_exhaustive.py','--exhaustive_dir',out/'exact',
             '--ga_dir',out/'ga','--out_csv',out/'ga_vs_exact.csv','--require-matched-inputs')
        summary=json.loads((out/'screen/screen_summary.json').read_text())
        assert summary['n_screened']==64 and summary['n_joint_pass']==64
        import pandas as pd
        assert pd.read_csv(sat/'saturation_mutagenesis_long.csv').shape[0]==240
        assert pd.read_csv(out/'exact/exhaustive_summary.csv').iloc[0].n_total==114
        # Verify a nonempty filter/plot path with a separate synthetic reference of the same length.
        raw = pd.read_csv(out/'screen/L5_joint_candidates_raw.csv', keep_default_na=False)
        ref = out/'synthetic_reference.csv'
        raw.iloc[[0, 23, 63]][["sequence"]].to_csv(ref, index=False)
        filt = out/'filter'
        call('workflows/search/02_filter_composition_and_similarity.py',
             '--candidates',out/'screen/L5_joint_candidates_raw.csv',
             '--dataset',ref,'--train_csv',out/'data/train.csv','--out_dir',filt)
        assert not pd.read_csv(filt/'audited_candidates.csv').empty
        call('workflows/search/03_plot_screen_results.py','--audited_csv',filt/'audited_candidates.csv',
             '--final_csv',filt/'final_candidates.csv','--out_dir',out/'search_figures')
        assert (out/'search_figures/MaxSim_train_vs_predicted_AP.png').is_file()
    if opt.figures:
        call('interpretability_single_task.py','--classification-run',c,'--regression-run',r,
             '--output-dir',out/'demo_figures','--device','cpu','--shap-background','8','--shap-explain','12',
             '--permutation-repeats','2','--umap-max-points','18')
        for ext in ['png','pdf']:
            if len(list((out/'demo_figures').glob('*.'+ext)))!=5:
                raise RuntimeError('五张图未全部输出')
    print('PASS | synthetic data and random tiny ESM only | NOT scientific results')


if __name__=='__main__':
    main()
