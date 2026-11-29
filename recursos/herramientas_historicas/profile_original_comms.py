import sys,time,tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.config import defaults
from app.application import Application
from app.models import Frame
from tests.vision_fixtures import scene
from tests.test_ui_redesign import pump
from ui.main_window import MainWindow
with tempfile.TemporaryDirectory() as d:
    c=defaults();c['dataset_dir']=d;c['vision']['rotation']=90
    with patch('app.application.load',return_value=c):
        start=time.monotonic();app=Application(True);w=MainWindow(app);print('create',time.monotonic()-start)
        try:
            with patch.object(app.vision.processor,'process',side_effect=RuntimeError('fixture')):
                app.camera.latest=Frame(1,time.monotonic(),scene(),12,'fixture','fixture_prueba')
                for name,fn in [('pump .2',lambda:pump(w,.2)),('update auto',lambda:w.auto.update_video(app.camera.snapshot())),('navigate',lambda:w.navigate(2)),('pump .04',lambda:pump(w,.04)),('update dataset',lambda:w.dataset.update_video(app.camera.snapshot()))]:
                    begin=time.monotonic();fn();print(name,'elapsed',time.monotonic()-begin,'age',app.camera.snapshot()['age_s'],'photo',w.dataset.video.photo is not None,flush=True)
        finally:app.close();w.destroy()
