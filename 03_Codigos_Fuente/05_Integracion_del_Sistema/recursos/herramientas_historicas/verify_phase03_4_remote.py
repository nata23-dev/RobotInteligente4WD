from pathlib import Path
import json,hashlib,subprocess
import requests
from app.config import ROOT,load,validate

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT).decode('utf-8').strip()
git('fetch','origin')
sha=git('rev-parse','HEAD');branch=git('branch','--show-current');assert branch=='feat/fase-03-vision'
refs={line.split()[1]:line.split()[0] for line in git('ls-remote','--heads','origin').splitlines()}
assert refs['refs/heads/'+branch]==sha
assert refs['refs/heads/main']=='4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43'
assert git('rev-parse','main')==refs['refs/heads/main']
assert git('rev-list','--count','7c15829..HEAD')=='1'
assert not git('status','--porcelain')
session=requests.Session();session.trust_env=False
r=session.get('https://api.github.com/repos/nata23-dev/RobotInteligente4WD',timeout=20);r.raise_for_status();repo=r.json();assert repo['private'] is False and repo['default_branch']=='main'
matched=[]
for name in ('docs/CALIBRACION_HSV.md','docs/GUIA_DATASET.md','docs/VALIDACION_FASE03_4R.md','ui/color_calibrator.py'):
    r=session.get(f'https://raw.githubusercontent.com/nata23-dev/RobotInteligente4WD/{sha}/{name}',timeout=20);r.raise_for_status();assert r.content==subprocess.check_output(['git','show',sha+':'+name],cwd=ROOT);matched.append(name)
old=validate(json.loads((ROOT/'.tools/backups/config.antes_fase03_4R.local.json').read_text(encoding='utf-8')));current=load()
assert all(current[k]==old[k] for k in old if k not in ('vision','schema_version'))
assert all(current['vision'][k]==old['vision'][k] for k in old['vision'] if k!='rotation')
assert current['vision']['rotation']==270
out=ROOT/'evidencias/fase03_4R';initial=json.loads((out/'preservacion_inicial.json').read_text(encoding='utf-8'))
root=Path(current['dataset_dir']);root=root if root.is_absolute() else ROOT/root
actual={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('images','derived','metadata') for p in (root/folder).rglob('*') if p.is_file()}
assert actual==initial['sha256']
assert not git('diff','7c15829','HEAD','--','firmware')
old_tests=[p for p in git('ls-tree','-r','--name-only','7c15829','tests').splitlines() if p.endswith('.py')]
assert not git('diff','7c15829','HEAD','--',*old_tests)
report={'head':sha,'remote_head':refs['refs/heads/'+branch],'commit_url':f'https://github.com/nata23-dev/RobotInteligente4WD/commit/{sha}','branch':branch,'main':refs['refs/heads/main'],'visibility':'PUBLIC','default_branch':repo['default_branch'],'upstream':git('rev-parse','--abbrev-ref','--symbolic-full-name','@{u}'),'divergence':git('rev-list','--left-right','--count','HEAD...@{u}'),'worktree_clean':True,'files_public_match':matched,'reviewed_commit':'7c158295e1ef7b9576ef5863ccb53cbe4f21aa61','revision_commit_count':1,'private_credentials_and_control_unchanged':True,'private_rotation':270,'all_dataset_hashes_unchanged':True,'firmware_unchanged':True,'existing_test_files_unchanged':True,'modified_files':git('diff-tree','--no-commit-id','--name-only','-r',sha).splitlines()}
(out/'remote_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items() if k!='modified_files'},ensure_ascii=True))
