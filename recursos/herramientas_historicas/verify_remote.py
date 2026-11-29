from pathlib import Path
import hashlib
import json
import subprocess
import requests
repo='nata23-dev/RobotInteligente4WD'
sha=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
remote=subprocess.check_output(['git','ls-remote','--heads','origin','main']).decode().split()[0]
assert sha==remote
session=requests.Session();session.trust_env=False
meta=session.get('https://api.github.com/repos/'+repo,timeout=30)
meta.raise_for_status(); data=meta.json()
assert data['full_name']==repo and data['private'] is False and data['default_branch']=='main'
raw=session.get(f'https://raw.githubusercontent.com/{repo}/{sha}/README.md',timeout=30)
raw.raise_for_status()
assert raw.content==subprocess.check_output(['git','show',sha+':README.md'])
report={'date_local':'2026-11-24','timezone':'America/Mexico_City','repository':data['html_url'],
    'owner':data['owner']['login'],'visibility':'PUBLIC','default_branch':data['default_branch'],
    'local_sha':sha,'remote_sha':remote,'match':True,'unauthenticated_readme':'OK',
    'published_branches':subprocess.check_output(['git','ls-remote','--heads','origin']).decode().splitlines(),
    'upstream':subprocess.check_output(['git','rev-parse','--abbrev-ref','@{upstream}']).decode().strip()}
Path('evidencias/consolidacion_2026_11_24/remote_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
