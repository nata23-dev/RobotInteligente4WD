import json
from pathlib import Path
import subprocess
import requests

ROOT=Path(__file__).resolve().parents[1]
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
git('fetch','origin')
branch='feat/fase-03-vision'
sha=git('rev-parse','HEAD')
remote=dict((line.split()[1],line.split()[0]) for line in git('ls-remote','--heads','origin').splitlines())
assert remote['refs/heads/'+branch]==sha
assert remote['refs/heads/main']=='4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43'
session=requests.Session();session.trust_env=False
repo=session.get('https://api.github.com/repos/nata23-dev/RobotInteligente4WD',timeout=20);repo.raise_for_status();meta=repo.json()
assert meta['private'] is False and meta['default_branch']=='main'
checked=[]
for path in ['README.md','docs/VALIDACION_FASE03.md','docs/recursos/estaciones_aruco.pdf']:
    response=session.get(f'https://raw.githubusercontent.com/nata23-dev/RobotInteligente4WD/{sha}/{path}',timeout=20);response.raise_for_status()
    local=subprocess.check_output(['git','show',sha+':'+path],cwd=ROOT)
    assert response.content==local,path
    checked.append(path)
report={'branch':branch,'head':sha,'remote_head':remote['refs/heads/'+branch],
    'main':remote['refs/heads/main'],'visibility':'PUBLIC','default_branch':'main',
    'upstream':git('rev-parse','--abbrev-ref','--symbolic-full-name','@{u}'),
    'divergence':git('rev-list','--left-right','--count','HEAD...@{u}'),
    'worktree_clean':not bool(git('status','--porcelain')),
    'public_files_match':checked,'private_config_unchanged':(ROOT/'config.local.json').read_bytes()==(ROOT/'.tools/backups/config.antes_fase03.local.json').read_bytes(),
    'commit_count_new':len(git('rev-list','main..HEAD').splitlines()),'refs_published':['refs/heads/'+branch]}
(ROOT/'evidencias/fase03/remote_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True))
