"""本机只读盘点。仅记录选定目录中关键文件的相对路径、大小、表头及可选哈希。"""
import argparse
import csv
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import os

NAMES={'train_config.json','experiment_info.json','final_metrics.json','data_manifest.json',
       'source_manifest.json','scalers.json','scaler_info.json','trainer_state.json','training_args.bin',
       'config.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','tokenizer.json',
       'train.csv','val.csv','valid.csv','test.csv','train_split.csv','val_split.csv','valid_split.csv',
       'test_split.csv','graph_cluster_split.csv','split_audit.json','test_predictions.csv',
       'val_predictions.csv','validation_predictions.csv','runner.py','environment.json',
       'requirements.txt','environment.yml','pyproject.toml','feature_metadata.json','adapter_config.json'}
EXTENSIONS={'.safetensors','.pt','.pth','.pkl','.ckpt','.bin','.sbatch'}
SKIP={'.git','__pycache__','.venv','node_modules','.cache','site-packages','wandb'}


def collect(root, do_hash):
    if not root.is_dir():
        raise FileNotFoundError(root)
    def fail(error):
        raise error
    files=[]
    for parent,dirs,names in os.walk(root,onerror=fail,followlinks=False):
        dirs[:]=sorted(x for x in dirs if x not in SKIP and not x.startswith('.'))
        for name in sorted(names):
            f=Path(parent)/name
            if name not in NAMES and f.suffix not in EXTENSIONS:
                continue
            if f.is_symlink() or not f.is_file():
                continue
            item={'file':f.relative_to(root).as_posix(),'bytes':f.stat().st_size}
            if f.suffix=='.csv':
                with f.open(encoding='utf-8-sig',errors='replace',newline='') as source:
                    item['header']=next(csv.reader(source),[])
            if do_hash:
                h=hashlib.sha256()
                with f.open('rb') as source:
                    for data in iter(lambda:source.read(1024**2),b''):
                        h.update(data)
                item['sha256']=h.hexdigest()
            files.append(item)
    return files


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--out',type=Path,default=Path('local/server.json'))
    p.add_argument('--hash',action='store_true',help='逐文件读取字节。大型权重文件会花较长时间')
    a=p.parse_args()
    versions={}
    for name in 'torch transformers accelerate peft biopython huggingface-hub tokenizers scikit-learn numpy pandas scipy shap umap-learn numba'.split():
        try:
            versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name]=None
    runs=[collect(path,a.hash) for path in a.roots]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(dict(python=platform.python_version(),packages=versions,roots_in_argument_order=runs),f,
                  indent=2,ensure_ascii=False)
    print('Key files by root:',list(map(len,runs)), 'Review relative paths and CSV headers before sharing.')


if __name__=='__main__':
    main()
