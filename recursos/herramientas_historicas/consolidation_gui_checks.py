from pathlib import Path
import json
import os
import subprocess
import sys
import time
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
from app.application import Application
from app.config import defaults
from hardware.bridge import HTTPBridge
from hardware.camera import Camera
from ui.main_window import MainWindow
from tests.test_ui_redesign import pump,layout_problems
out=Path('evidencias/consolidacion_2026_11_24')
with patch('app.application.load',return_value=defaults()),patch.object(HTTPBridge,'request',side_effect=AssertionError('Prohibido hardware físico')),patch.object(Camera,'_open',side_effect=AssertionError('Prohibida cámara física')):
    app=Application(simulation=True); w=MainWindow(app)
    result={'simulation_only':True,'screens':[]}
    try:
        w.state('zoomed');pump(w,.3)
        assert not app.dispatcher.bridge.history
        for i,name in enumerate(('automatico','manual','dataset','configuracion')):
            w.navigate(i);pump(w,.3)
            issues=layout_problems(w)
            assert not issues,(name,issues)
            assert w.stop_button.winfo_ismapped()
            w.screenshot(out/(name+'.png'))
            result['screens'].append({'screen':name,'layout':'OK','stop_visible':True})
        assert not app.dispatcher.bridge.history
        app.command('verify');pump(w,.3)
        w.stop_button.invoke();pump(w,.2)
        assert not app.dispatcher.safety.session
        assert app.dispatcher.safety.status=='Parada confirmada (estado lógico)'
        result['stop']='confirmado solo en simulador'
    finally:
        app.close();w.destroy()
(out/'gui.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
for name,cmd in [('compileall',[sys.executable,'-m','compileall','-q','app','ui','hardware','control','ai','dataset','tests','scripts','main.py']),('pip_check',[sys.executable,'-m','pip','check']),('start_script',['cmd.exe','/c','INICIAR_APLICACION.bat','--smoke-ui'])]:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',env=env)
    (out/(name+'.txt')).write_text(r.stdout+r.stderr,encoding='utf-8')
    print(name, r.returncode)
    assert r.returncode==0
