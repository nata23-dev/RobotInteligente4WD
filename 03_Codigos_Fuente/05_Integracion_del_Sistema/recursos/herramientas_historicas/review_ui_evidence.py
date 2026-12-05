from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.application import Application
from app.config import defaults
from app.models import Frame
from hardware.bridge import HTTPBridge
from hardware.camera import Camera
from ui.main_window import MainWindow
from tests.vision_fixtures import scene
from tests.test_ui_redesign import pump,layout_problems
from dataset.tools import review,set_review

out=ROOT/'evidencias/fase03_1R/validacion';out.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory() as d,patch('app.application.load',return_value=dict(defaults(),dataset_dir=d)),patch.object(socket.socket,'connect',side_effect=AssertionError('Red prohibida')),patch.object(HTTPBridge,'request',side_effect=AssertionError('Hardware prohibido')),patch.object(Camera,'_open',side_effect=AssertionError('Cámara prohibida')):
    app=Application(True);w=MainWindow(app);w.geometry('1366x697+0+0');cancel=threading.Event()
    def feed():
        index=0
        while not cancel.wait(.08):
            index+=1
            app.camera.latest=Frame(index,time.monotonic(),scene(),12,'revision_fixture','fixture_prueba')
    feeder=threading.Thread(target=feed,daemon=True);feeder.start()
    try:
        with patch.object(app.vision.processor,'process',side_effect=RuntimeError('Percepción fallida fixture_prueba')):
            pump(w,.4);assert app.vision.errors>0
            assert w.auto.video.photo is not None
            assert 'Sin observación vigente' in w.auto.context.get()
            w.screenshot(out/'original_con_percepcion_fallida.png')
            w.navigate(2);pump(w,.15);assert w.dataset.video.photo is not None
            w.screenshot(out/'dataset_con_percepcion_fallida.png')
        for i in range(3):
            path,_=app.dataset.save_record(Frame(i,time.monotonic(),scene(),12,'revision_fixture','fixture_prueba'),'cubo','rojo','fixture_revision',app.config)
            if i:set_review(app.dataset.root,path.relative_to(app.dataset.root).as_posix(),'aceptada' if i==1 else 'rechazada')
        w.dataset.tools_dialog();pump(w,.2);w.dataset.show_review(review(app.dataset.root));pump(w,.1)
        dialog=w.dataset.review_text.winfo_toplevel()
        import ctypes
        from PIL import ImageGrab
        hwnd=ctypes.windll.user32.GetAncestor(dialog.winfo_id(),2)
        ImageGrab.grab(window=hwnd).save(out/'revision_persistente.png')
        assert not layout_problems(dialog),layout_problems(dialog)
        dialog.destroy()
        assert app.dataset.counts()==dict.fromkeys(('cubo','cilindro','prisma_triangular'),0)
        assert app.dispatcher.bridge.history==[]
        print('Original independiente, tres estados de revisión, STOP y dataset real cero: OK')
    finally:
        cancel.set();feeder.join();app.close();w.destroy()
