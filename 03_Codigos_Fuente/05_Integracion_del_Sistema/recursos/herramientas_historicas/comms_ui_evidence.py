import sys,time,tempfile,threading,json
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.application import Application
from app.config import defaults
from app.models import Frame,Command
from hardware.protocol import APIError
from hardware.bridge import HTTPBridge
from hardware.camera import Camera
from tests.test_communications_recovery import FaultBridge
from tests.vision_fixtures import scene
from tests.test_ui_redesign import pump,layout_problems
from ui.main_window import MainWindow
out=ROOT/'evidencias/fase03_3C/interfaz';out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as directory,patch('app.application.load',return_value=dict(defaults(),dataset_dir=directory)),patch.object(HTTPBridge,'request',side_effect=AssertionError('Hardware prohibido')),patch.object(Camera,'_open',side_effect=AssertionError('Cámara prohibida')):
    app=Application(True);w=MainWindow(app);w.geometry('1366x697+0+0');cancel=threading.Event()
    d=app.dispatcher;control=FaultBridge(d.bridge);reader=FaultBridge(d.bridge);d.bridge=control;d.recovery_bridge=reader
    def feed():
        index=0;image=scene()
        while not cancel.wait(.08):
            index+=1
            with app.camera.lock:
                app.camera.latest=Frame(index,time.monotonic(),image,12,'fixture_comms','fixture_prueba');app.camera.status='fixture_prueba'
    feeder=threading.Thread(target=feed,daemon=True);feeder.start()
    try:
        d.submit(Command('verify')).result(1);pump(w,.3);w.screenshot(out/'conectado.png')
        control.failures['state']=1;d.last_poll=0
        limit=time.monotonic()+1
        while d.communication.consecutive==0 and time.monotonic()<limit:pump(w,.03)
        assert d.communication.consecutive==1
        d.next_retry=time.monotonic()+3
        pump(w,.15);w.screenshot(out/'inestable_video_activo.png')
        entered=threading.Event();release=threading.Event();reader.block['health']=(entered,release);d.next_retry=0
        limit=time.monotonic()+1
        while not entered.is_set() and time.monotonic()<limit:pump(w,.03)
        assert entered.is_set();w.screenshot(out/'reconectando.png');release.set()
        limit=time.monotonic()+2
        while not d.safety.connected and time.monotonic()<limit:pump(w,.03)
        assert d.safety.connected and not d.safety.session
        pump(w,.15);w.screenshot(out/'recuperado_desarmado.png')
        w.navigate_config('Mantenimiento');pump(w,.3);w.screenshot(out/'diagnostico_comunicaciones.png')
        assert not layout_problems(w),layout_problems(w)
        report=d.communication_snapshot();report['simulation_only']=True
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Recuperación automática desarmada, video independiente, diagnóstico y STOP visibles: OK')
    finally:
        cancel.set();feeder.join();app.close();w.destroy()
