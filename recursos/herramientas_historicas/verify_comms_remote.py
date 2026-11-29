from pathlib import Path
import json
import subprocess
import requests
ROOT=Path(__file__).resolve().parents[1]
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()
git('fetch','origin')
branch='feat/fase-03-vision';sha=git('rev-parse','HEAD')
refs={line.split()[1]:line.split()[0] for line in git('ls-remote','--heads','origin').splitlines()}
assert refs['refs/heads/'+branch]==sha
assert refs['refs/heads/main']=='4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43'
session=requests.Session();session.trust_env=False
r=session.get('https://api.github.com/repos/nata23-dev/RobotInteligente4WD',timeout=20);r.raise_for_status();repo=r.json()
assert repo['private'] is False and repo['default_branch']=='main'
matched=[]
for name in ['docs/VALIDACION_FASE03.md','docs/COMUNICACIONES_Y_RECUPERACION.md','control/command_dispatcher.py']:
    r=session.get(f'https://raw.githubusercontent.com/nata23-dev/RobotInteligente4WD/{sha}/{name}',timeout=20);r.raise_for_status()
    assert r.content==subprocess.check_output(['git','show',sha+':'+name],cwd=ROOT)
    matched.append(name)
report={'head':sha,'remote_head':refs['refs/heads/'+branch],'branch':branch,'main':refs['refs/heads/main'],'visibility':'PUBLIC','default_branch':'main','upstream':git('rev-parse','--abbrev-ref','--symbolic-full-name','@{u}'),'divergence':git('rev-list','--left-right','--count','HEAD...@{u}'),'worktree_clean':not bool(git('status','--porcelain')),'files_public_match':matched,'reviewed_commit':'a69eb0334620dae3f18cf0e9fbee0610b2de2960','revision_commit_count':int(git('rev-list','--count','a69eb03..HEAD')),'private_config_unchanged':(ROOT/'config.local.json').read_bytes()==(ROOT/'.tools/backups/config.antes_fase03_3C.local.json').read_bytes()}
(ROOT/'evidencias/fase03_3C/remote_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True))
