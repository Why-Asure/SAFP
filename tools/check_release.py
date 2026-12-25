"""检查 Git 暂存区中的文件本身。只适用于本项目首发候选，不修改仓库。"""
from pathlib import Path, PurePosixPath
import subprocess
import re

def git(*args):
    return subprocess.check_output(['git',*args])

def main():
    records=git('ls-files','--stage','-z').decode().split('\0')
    errors=[]
    files=[]
    allowed={'.py','.cpp','.md','.txt','.json','.yml','.toml','.tsv','.lock'}
    for record in records:
        if not record:
            continue
        header,name=record.split('\t',1)
        mode,obj,stage=header.split()
        f=PurePosixPath(name)
        files.append(name)
        if mode not in ('100644','100755') or stage!='0':
            errors.append((name,'非普通文件或冲突'))
            continue
        if not (f.suffix in allowed or name in ('.gitignore','examples/toy.csv','examples/query.csv','examples/pairs.csv')):
            errors.append((name,'需单独核实的文件类型'))
        if f.parts[0] in ('data','local','outputs','private','models','runs','artifacts','results'):
            errors.append((name,'本地材料'))
        if int(git('cat-file','-s',obj))>5*1024*1024:
            errors.append((name,'大于项目自检的 5 MiB 提醒值'))
            continue
        body=git('cat-file','blob',obj)
        if re.search(rb'(?:gh[pousr]_[a-zA-Z0-9]{25,}|github_pat_[a-zA-Z0-9_]{25,}|hf_[a-zA-Z0-9]{25,}|-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|/(?:home|Users)/[\w.-]+/|https?://[^\s/:]+:[^\s/@]+@)',body):
            errors.append((name,'疑似凭据或用户路径'))
    for name in ('safp/runner.py','safp/__init__.py','pyproject.toml','examples/toy.csv','env/requirements-linux-cpu-py312.lock','README.md'):
        if name not in files:
            errors.append((name,'必要文件未暂存'))
    if errors:
        for message in errors:
            print(*message)
        raise SystemExit(1)
    print('OK:',len(files),'tracked files. Review the staged diff and disclosure rights manually.')

if __name__=='__main__':
    main()
