"""从四个原始 ZIP 导入核查所需的 CSV/JSON。忽略可执行文件、演示区及嵌套压缩包。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import zipfile

PACKAGES = {'esm2':'Esm2_lora', 'graph':'graph_lco_current_model_package',
            'peptide5':'peptide5_search_project', 'ab':'ab_mutation_ga_project'}


def checked_path(row, stem):
    raw=row.filename
    if not row.flag_bits & 2048:
        try:
            raw=raw.encode('cp437').decode('gb18030')
        except UnicodeError:
            pass
    parts=PurePosixPath(raw).parts
    if not parts or parts[0]!=stem or '..' in parts or '\\' in raw or ':' in raw:
        raise ValueError(f'路径异常 {raw!r}')
    while parts and parts[0]==stem:
        parts=parts[1:]
    return Path(*parts)


def allowed(key, rel):
    s=rel.as_posix()
    if rel.suffix.lower() not in {'.csv','.json'}:
        return False
    if key=='esm2':
        return s.startswith(('official_t4000_', 'Sequential_Peptides/'))
    if key=='graph':
        return s.startswith('similarity_metrics_recomputed_summary/')
    return s=='pairs.csv' or (s.startswith('结果/') and not s.startswith('结果/test/'))


def ingest(folder,out):
    if out.exists():
        raise FileExistsError(f'输出目录已存在，请改用新目录 {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    info={}
    with TemporaryDirectory(dir=out.parent) as temp:
        work=Path(temp)/'input'
        work.mkdir()
        for key,stem in PACKAGES.items():
            choices=sorted(folder.glob(stem+'*.zip'))
            if len(choices)!=1:
                raise ValueError(f'{stem}*.zip 应有一份，实际 {len(choices)} 份')
            src=choices[0]
            with src.open('rb') as f:
                digest=sha256()
                for block in iter(lambda:f.read(1024**2),b''):
                    digest.update(block)
            hashes={}
            with zipfile.ZipFile(src) as z:
                if sum(i.file_size for i in z.infolist())>2*1024**3:
                    raise ValueError('超过当前四包的导入规模限制')
                for row in z.infolist():
                    if row.is_dir():
                        continue
                    rel=checked_path(row,stem)
                    if not allowed(key,rel):
                        continue
                    path=work/key/rel
                    path.parent.mkdir(parents=True,exist_ok=True)
                    h=sha256()
                    with z.open(row) as r, path.open('xb') as w:
                        for block in iter(lambda:r.read(1024**2),b''):
                            w.write(block)
                            h.update(block)
                    hashes[rel.as_posix()]=h.hexdigest()
            info[key]=dict(archive_sha256=digest.hexdigest(), files=hashes)
            if not hashes:
                raise ValueError(f'未找到可用表格 {key}')
            print(key,len(hashes))
        (work/'inputs.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        work.rename(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path,help='四个 ZIP 所在目录')
    p.add_argument('--out',type=Path,default=Path('local/input'))
    args=p.parse_args()
    ingest(args.input,args.out)
