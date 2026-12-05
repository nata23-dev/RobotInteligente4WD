from pathlib import Path
import ctypes
import sys
import time
root=Path('C:/RobotInteligente4WD')
sys.path.insert(0,str(root/'.tools/baseline_68ebbe0'))
from app.application import Application
from ui.main_window import MainWindow
from PIL import ImageGrab
app=Application(simulation=True)
w=MainWindow(app)
def pump():
    end=time.monotonic()+.2
    while time.monotonic()<end:
        w.update(); time.sleep(.01)
try:
    w.state('zoomed'); pump()
    target=root/'evidencias/ui_fase01_1/antes_68ebbe0'; target.mkdir(parents=True,exist_ok=True)
    for index in range(4):
        w.tabs.select(index); pump()
        handle=ctypes.windll.user32.GetAncestor(w.winfo_id(),2)
        ImageGrab.grab(window=handle).save(target/f'{index}_antes.png')
finally:
    app.close()
    for item in w.tk.call('after','info'):
        w.after_cancel(item)
    w.destroy()
print('Referencia visual del commit 68ebbe0 capturada en simulación')
