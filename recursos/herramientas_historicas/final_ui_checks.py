from pathlib import Path
import json
import os
import subprocess
import sys
import time
root=Path.cwd()
output=root/'evidencias/ui_fase01_1'
output.mkdir(parents=True,exist_ok=True)
env=os.environ.copy(); env['PYTHONIOENCODING']='utf-8'
commands=[('unittest',[sys.executable,'-m','unittest','discover','-s','tests','-v']),
          ('compileall',[sys.executable,'-m','compileall','-q','app','ui','hardware','control','ai','dataset','tests','main.py']),
          ('pip_check',[sys.executable,'-m','pip','check']),
          ('smoke_ui',[sys.executable,'main.py','--smoke-ui']),
          ('ui_original',[sys.executable,'tests/ui_validate.py']),
          ('ui_redesign',[sys.executable,'tests/ui_redesign_validate.py'])]
results=[]
for name,cmd in commands:
    start=time.monotonic()
    result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',env=env)
    text=result.stdout+result.stderr
    (output/(name+'.txt')).write_text(text,encoding='utf-8')
    row={'check':name,'exit_code':result.returncode,'elapsed_s':round(time.monotonic()-start,3)}
    results.append(row)
    print(json.dumps(row),flush=True)
    if result.returncode:
        print(text[-3000:]); break
(output/'resultados_checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
assert len(results)==len(commands) and all(r['exit_code']==0 for r in results)
