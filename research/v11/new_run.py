"""Create a clean experiment directory. Never alter the published manifests."""
from pathlib import Path
import sys,shutil
root=Path(__file__).resolve().parent
def stage(path):
    # Both a Git checkout and the standalone source archive carry these files.
    path.mkdir(parents=True,exist_ok=False)
    for folder in ('engine','equaltotal','calibrated','levels','curve-audit','second','replication','price','fast','secant','confirmation','norm','phase','inverse','orbit','cost','field','tangent','portable','energy','licenses'):
        source=root/folder
        for p in sorted(source.rglob('*')):
            if not p.is_file()or p.is_symlink()or '__pycache__'in p.parts:continue
            if p.suffix not in ('.sh','.py','.js','.html','.md','.txt','.cpp','.inc','.hpp','.h'):continue
            if folder!='licenses' and p.suffix=='.txt' and p.name not in ('START-HERE.txt','validation.txt','runtime_extension.txt','confirm.txt','requirements.txt','CMakeLists.txt','plan.txt','row_plan.txt',
                'protocol.txt','design.txt','eval_plan.txt','fits_plan.txt','qwen_plan.txt','reversal_plan.txt'):continue
            f=path/p.relative_to(root);f.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,f)
    shutil.copy2(root/'phase/lock.sha256',path/'phase/lock.sha256')
    shutil.copy2(root/'field/cover.json',path/'field/cover.json')
    for part in ['compile.sh','run.sh','engine/previous_maps.json']:
        shutil.copy2(root/part,path/part)
    for rel in ['ledger.csv','frozen.json']:
        f=path/'engine/results'/rel;f.parent.mkdir(exist_ok=True)
        shutil.copy2(root/'archive'/rel,f)
    # The historical curve audit requires its own archived input tables.
    shutil.copytree(root/'curve-audit/data',path/'curve-audit/data',dirs_exist_ok=True)
    for pat in ('*.json','*.csv','*.sha256'):
        for p in (root/'curve-audit').glob(pat):shutil.copy2(p,path/'curve-audit'/p.name)
    for p in (root/'price').glob('*.json'):shutil.copy2(p,path/'price'/p.name)
    print('Fresh run directory',path.resolve())
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('python new_run.py EMPTY_NEW_DIRECTORY')
    stage(Path(sys.argv[1]).expanduser())

