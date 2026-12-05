"""Robot Nate - aplicación unificada para Python V7.

Una sola ventana para control, garra/base, cámara, calibraciones, ajustes y
preparación de IA. Requiere firmware ESP32_Puente_Python_V6 en el ESP32.
El robot autonomo todavía no está implementado; NO se simula como funcional.
"""
from __future__ import annotations
import base64
import csv
import json
import queue
import statistics
import threading
import time
import tkinter as tk
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / 'config.json'
MEDICIONES_FILE = ROOT / 'mediciones.csv'
CAPTURAS_DIR = ROOT / 'capturas'
DIRECCIONES = [
    ('Adelante', 'adelante'), ('Atrás', 'atras'),
    ('Izquierda lateral', 'izquierda'), ('Derecha lateral', 'derecha'),
    ('Girar izquierda', 'girar_izquierda'), ('Girar derecha', 'girar_derecha'),
    ('Diagonal ↖', 'diagonal_frente_izquierda'),
    ('Diagonal ↗', 'diagonal_frente_derecha'),
    ('Diagonal ↙', 'diagonal_atras_izquierda'),
    ('Diagonal ↘', 'diagonal_atras_derecha')
]
NOMBRES = dict((k,v) for v,k in DIRECCIONES)


def cargar_config():
    with CONFIG_FILE.open('r', encoding='utf-8') as f:
        conf = json.load(f)
    if len(conf.get('patrones', {})) < 10:
        raise ValueError('Faltan patrones de ruedas en config.json')
    return conf


def guardar_config(conf):
    temp = CONFIG_FILE.with_suffix('.tmp')
    temp.write_text(json.dumps(conf, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp.replace(CONFIG_FILE)


class ErrorESP32(Exception):
    pass


class Puente:
    def __init__(self, conf, simulacion=False):
        self.conf = conf
        self.simulacion = simulacion

    def solicitar(self, ruta, params=None, method='GET', data=None, headers=None, timeout=None):
        cfg = self.conf['esp32']
        url = cfg['url'].rstrip('/') + ruta
        if params:
            url += '?' + urllib.parse.urlencode(params)
        if self.simulacion:
            return {'ok': True, 'simulacion': True, 'ruta': ruta, 'params': params or {}}
        h = {'X-Robot-Key': cfg['api_key']}
        if headers:
            h.update(headers)
        solicitud = urllib.request.Request(url, headers=h, data=data, method=method)
        try:
            with urllib.request.urlopen(solicitud, timeout=timeout or float(cfg['timeout_segundos'])) as r:
                payload = r.read().decode('utf-8', errors='replace')
                return json.loads(payload)
        except urllib.error.HTTPError as e:
            detalle = e.read().decode('utf-8', errors='replace')
            raise ErrorESP32(f'HTTP {e.code}: {detalle}') from e
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise ErrorESP32(str(e)) from e

    def salud(self):
        respuesta = self.solicitar('/api/health')
        if respuesta.get('firmware') != 'PythonBridgeV6':
            raise ErrorESP32('El ESP32 no tiene el puente PythonBridgeV6')
        return respuesta

    def estado(self):
        return self.solicitar('/api/state')

    def detener(self):
        return self.solicitar('/api/stop')

    def ruedas(self, patron, ms):
        if not isinstance(ms, int) or not 50 <= ms <= 700:
            raise ValueError('Duración válida: 50 a 700 ms')
        if len(patron) != 4 or any(type(x) is not int or x not in (-1, 0, 1) for x in patron):
            raise ValueError('Patrón: cuatro valores −1, 0 o +1')
        nombres = ('fl', 'fr', 'rl', 'rr')
        return self.solicitar('/api/drive', dict(zip(nombres, patron)) | {'ms': ms})

    def mover(self, nombre, ms):
        return self.ruedas(self.conf['patrones'][nombre], ms)

    def servo(self, nombre, angulo):
        limites = self.conf['servos'][nombre]
        if not isinstance(angulo, int) or not limites['min'] <= angulo <= limites['max']:
            raise ValueError(f'{nombre}: ángulo entre {limites["min"]}° y {limites["max"]}°')
        return self.solicitar('/api/servo', {'nombre': nombre, 'grado': angulo})

    def liberar(self, nombre):
        if nombre not in ('garra', 'base'):
            raise ValueError('Servo desconocido')
        return self.solicitar('/api/release', {'nombre': nombre})

    def actualizar_ota(self, archivo):
        ruta = Path(archivo)
        if ruta.suffix.lower() != '.bin' or not ruta.is_file() or not 10000 <= ruta.stat().st_size <= 3500000:
            raise ValueError('Selecciona un firmware .bin válido, compilado para ESP32 con particiones OTA')
        boundary = 'Nate' + uuid.uuid4().hex
        inicio = (f'--{boundary}\r\nContent-Disposition: form-data; name="firmware"; filename="{ruta.name}"\r\n'
                  'Content-Type: application/octet-stream\r\n\r\n').encode()
        fin = f'\r\n--{boundary}--\r\n'.encode()
        return self.solicitar('/api/update', method='POST', data=inicio+ruta.read_bytes()+fin,
                              headers={'Content-Type': 'multipart/form-data; boundary='+boundary}, timeout=60)


class HiloCamara:
    def __init__(self):
        self.salida = queue.Queue(maxsize=1)
        self.avisos = queue.Queue()
        self.stop_event = threading.Event()
        self.hilo = None
        self.tiempos = []

    def iniciar(self, url):
        self.detener()
        self.stop_event = threading.Event()
        self.tiempos = []
        while not self.salida.empty():
            try: self.salida.get_nowait()
            except queue.Empty: break
        hilo = threading.Thread(target=self._ejecutar, args=(url, self.stop_event), daemon=True)
        self.hilo = hilo
        hilo.start()

    def detener(self):
        self.stop_event.set()

    def _ejecutar(self, url, detener):
        try:
            import cv2
        except ImportError:
            self.avisos.put('Falta OpenCV. En PowerShell: py -m pip install opencv-python')
            return
        camara = cv2.VideoCapture(url)
        if not camara.isOpened():
            self.avisos.put('La ESP32-CAM no responde. Revisa la URL y que esté en la red accesible.')
            camara.release()
            return
        self.avisos.put('Video conectado')
        try:
            fallos = 0
            while not detener.is_set():
                ok, frame = camara.read()
                if not ok:
                    fallos += 1
                    if fallos >= 5:
                        self.avisos.put('Se interrumpió la transmisión de video')
                        break
                    time.sleep(.05)
                    continue
                fallos = 0
                ahora = time.monotonic()
                self.tiempos.append(ahora)
                if len(self.tiempos) > 31:
                    self.tiempos.pop(0)
                fps = (len(self.tiempos)-1)/(self.tiempos[-1]-self.tiempos[0]) if len(self.tiempos)>1 and self.tiempos[-1]>self.tiempos[0] else 0
                if self.salida.full():
                    try: self.salida.get_nowait()
                    except queue.Empty: pass
                self.salida.put((frame, fps))
        finally:
            camara.release()


def detectar_colores(frame):
    """Segmentación HSV preliminar. No es la CNN de cubo/cilindro/prisma."""
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bloques = {
        'rojo': [((0,100,70),(12,255,255)),((170,100,70),(179,255,255))],
        'verde': [((35,65,65),(85,255,255))],
        'azul': [((95,65,65),(135,255,255))]
    }
    conteos = {}
    for nombre, intervalos in bloques.items():
        mascara = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for bajo, alto in intervalos:
            mascara |= cv2.inRange(hsv, np.array(bajo), np.array(alto))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        encontrados = 0
        for contorno in cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(contorno) < 450:
                continue
            x,y,w,h = cv2.boundingRect(contorno)
            cv2.rectangle(frame, (x,y), (x+w,y+h), (240,240,240), 2)
            cv2.putText(frame, nombre, (x,max(18,y-5)), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
            encontrados += 1
        conteos[nombre] = encontrados
    return conteos


class RobotApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Robot Nate | Control unificado en Python')
        self.geometry('1060x765')
        self.minsize(850,640)
        self.conf = cargar_config()
        self.robot = Puente(self.conf)
        self.operacion_lock = threading.Lock()
        self.emergencia = threading.Event()
        self.parada_seq = 0  # Una parada anula ordenes pendientes de ejecutar.
        self.conectado = False
        self.duracion = tk.IntVar(value=int(self.conf['duracion_impulso_ms']))
        self.var_garra = tk.IntVar(value=60)
        self.var_base = tk.IntVar(value=75)
        self.mensaje = tk.StringVar(value='Sin conexión confirmada. Conecta el robot antes de moverlo.')
        self.cam = HiloCamara()
        self.ultima_captura = None
        self.foto_tk = None
        self.det_color = tk.BooleanVar(value=False)
        self.url_camara = tk.StringVar(value=self.conf['camara']['url_stream'])
        self.direccion_cal = tk.StringVar(value='adelante')
        self.ms_cal = tk.IntVar(value=150)
        self.medida_cal = tk.StringVar()
        self.mediciones_sesion = []
        self.url_robot = tk.StringVar(value=self.conf['esp32']['url'])
        self.clave = tk.StringVar(value=self.conf['esp32']['api_key'])
        self.default_ms = tk.IntVar(value=int(self.conf['duracion_impulso_ms']))
        self.editar_mov = tk.StringVar(value='izquierda')
        self.ruedas_editor = [tk.StringVar(value='0') for _ in range(4)]
        self._crear_interfaz()
        self._mostrar_patron()
        self.after(80, self._actualizar_video)
        self.after(200, self._leer_avisos)
        self.protocol('WM_DELETE_WINDOW',self._salir)

    def _crear_interfaz(self):
        style=ttk.Style(self)
        if 'clam' in style.theme_names():style.theme_use('clam')
        style.configure('TNotebook.Tab',padding=(14,9))
        style.configure('Titulo.TLabel',font=('Segoe UI',16,'bold'))
        style.configure('Subtitulo.TLabel',font=('Segoe UI',11,'bold'))
        superior=ttk.Frame(self,padding=(16,10))
        superior.pack(fill='x')
        ttk.Label(superior,text='ROBOT 4WD  |  CENTRO DE CONTROL PYTHON',style='Titulo.TLabel').pack(side='left')
        ttk.Button(superior,text='Conectar / Verificar ESP32',command=self.verificar).pack(side='right',padx=5)
        self.btn_stop=tk.Button(superior,text='PARADA DE RUEDAS',bg='#B91C1C',fg='white',font=('Segoe UI',10,'bold'),command=self.parar)
        self.btn_stop.pack(side='right',padx=5)
        self.notebook=ttk.Notebook(self)
        self.notebook.pack(fill='both',expand=True,padx=12,pady=4)
        self.tab_mov=ttk.Frame(self.notebook,padding=16)
        self.tab_brazo=ttk.Frame(self.notebook,padding=16)
        self.tab_camara=ttk.Frame(self.notebook,padding=12)
        self.tab_cal=ttk.Frame(self.notebook,padding=16)
        self.tab_ia=ttk.Frame(self.notebook,padding=16)
        self.tab_aj=ttk.Frame(self.notebook,padding=16)
        for frame,name in ((self.tab_mov,'Conducción'),(self.tab_brazo,'Brazo'),(self.tab_camara,'Cámara / OpenCV'),
                           (self.tab_cal,'Calibración'),(self.tab_ia,'IA / Autonomía'),(self.tab_aj,'Configuración / OTA')):
            self.notebook.add(frame,text=name)
        self._tab_conduccion()
        self._tab_brazo()
        self._tab_camara()
        self._tab_calibracion()
        self._tab_ia()
        self._tab_ajustes()
        pie=ttk.Frame(self,padding=(14,5))
        pie.pack(fill='x')
        ttk.Label(pie,textvariable=self.mensaje,wraplength=990).pack(anchor='w')
        self.registro=scrolledtext.ScrolledText(self,height=4,state='disabled',font=('Consolas',9))
        self.registro.pack(fill='x',padx=14,pady=(0,8))
        self.log('Aplicación abierta. Ningún movimiento se ha ejecutado.')

    def _tab_conduccion(self):
        p=self.tab_mov
        ttk.Label(p,text='Control manual de ruedas Mecanum',style='Subtitulo.TLabel').pack(anchor='w')
        ttk.Label(p,text='Impulsos de 50–700 ms. Primera prueba con ruedas levantadas. No hay regulación PWM de velocidad.').pack(anchor='w',pady=6)
        fila=ttk.Frame(p);fila.pack(pady=8,anchor='w')
        ttk.Label(fila,text='Duración del impulso (ms):').pack(side='left',padx=(0,8))
        ttk.Spinbox(fila,from_=50,to=700,increment=25,textvariable=self.duracion,width=8).pack(side='left')
        centro=ttk.Frame(p);centro.pack(pady=10)
        dirs=[('↖','diagonal_frente_izquierda'),('↑','adelante'),('↗','diagonal_frente_derecha'),
              ('←','izquierda'),('■ PARAR','parar'),('→','derecha'),
              ('↙','diagonal_atras_izquierda'),('↓','atras'),('↘','diagonal_atras_derecha')]
        for i,(label,key) in enumerate(dirs):
            if key=='parar':
                tk.Button(centro,text=label,width=14,height=2,bg='#B91C1C',fg='white',command=self.parar).grid(row=i//3,column=i%3,padx=5,pady=5)
            else:
                ttk.Button(centro,text=label,width=15,command=lambda s=key:self.mover(s)).grid(row=i//3,column=i%3,padx=5,pady=5,ipady=8)
        giro=ttk.Frame(p);giro.pack(pady=5)
        ttk.Button(giro,text='↶ Girar izquierda',command=lambda:self.mover('girar_izquierda')).pack(side='left',padx=8)
        ttk.Button(giro,text='Girar derecha ↷',command=lambda:self.mover('girar_derecha')).pack(side='left',padx=8)
        ttk.Label(p,text='Los patrones de las ruedas se cambian en Configuración sin volver a cargar el firmware.',wraplength=700).pack(pady=20)

    def _tab_brazo(self):
        p=self.tab_brazo
        ttk.Label(p,text='Dos servos activos (SG90)',style='Subtitulo.TLabel').pack(anchor='w')
        ttk.Label(p,text='Garra: GPIO21 / 60° abierta / 35° totalmente cerrada. No cerrar completamente si hay pieza.',wraplength=780).pack(anchor='w',pady=8)
        fila=ttk.Frame(p);fila.pack(anchor='w',pady=9)
        ttk.Button(fila,text='Abrir garra 60°',command=lambda:self.servo('garra',60)).pack(side='left',padx=5)
        ttk.Label(fila,text='Ángulo de agarre:').pack(side='left',padx=(20,6))
        ttk.Spinbox(fila,from_=35,to=60,textvariable=self.var_garra,width=7).pack(side='left')
        ttk.Button(fila,text='Sujetar a ese ángulo',command=lambda:self.servo('garra',self.var_garra.get())).pack(side='left',padx=5)
        ttk.Button(fila,text='Liberar garra',command=lambda:self.liberar('garra')).pack(side='left',padx=5)
        ttk.Separator(p,orient='horizontal').pack(fill='x',pady=20)
        ttk.Label(p,text='Base: GPIO18 / centro 75° / límites 35°–115°',wraplength=780).pack(anchor='w')
        fila2=ttk.Frame(p);fila2.pack(anchor='w',pady=12)
        ttk.Button(fila2,text='Centro 75°',command=lambda:self.servo('base',75)).pack(side='left',padx=5)
        ttk.Label(fila2,text='Ángulo:').pack(side='left',padx=(20,6))
        ttk.Spinbox(fila2,from_=35,to=115,textvariable=self.var_base,width=7).pack(side='left')
        ttk.Button(fila2,text='Girar a ese ángulo',command=lambda:self.servo('base',self.var_base.get())).pack(side='left',padx=5)
        ttk.Button(fila2,text='Liberar base',command=lambda:self.liberar('base')).pack(side='left',padx=5)
        ttk.Label(p,text='Las articulaciones de altura y alcance deben estar fijadas mecánicamente y sus servos desconectados.\n'
                         'El SG90 requiere alimentación adecuada de 5 V regulados, no 3.3 V ni batería 2S directa.',wraplength=780).pack(anchor='w',pady=20)

    def _tab_camara(self):
        p=self.tab_camara
        f=ttk.Frame(p);f.pack(fill='x')
        ttk.Label(f,text='URL del video MJPEG:').pack(side='left',padx=4)
        ttk.Entry(f,textvariable=self.url_camara,width=50).pack(side='left',fill='x',expand=True,padx=4)
        ttk.Button(f,text='Conectar cámara',command=self.iniciar_camara).pack(side='left',padx=3)
        ttk.Button(f,text='Desconectar',command=self.detener_camara).pack(side='left',padx=3)
        fila=ttk.Frame(p);fila.pack(fill='x',pady=7)
        ttk.Checkbutton(fila,text='Mostrar contornos HSV por color (prueba, no CNN)',variable=self.det_color).pack(side='left')
        ttk.Button(fila,text='Guardar captura',command=self.guardar_captura).pack(side='left',padx=18)
        self.cam_estado=tk.StringVar(value='Video desconectado. La dirección predeterminada es solo un ejemplo.')
        ttk.Label(fila,textvariable=self.cam_estado).pack(side='left',padx=8)
        frame=ttk.Frame(p)
        frame.pack(fill='both',expand=True)
        self.cam_preview=ttk.Label(frame,text='Aquí aparecerá el video de la ESP32-CAM',anchor='center',relief='groove')
        self.cam_preview.pack(fill='both',expand=True,pady=5)
        ttk.Label(p,text='Para cambiar la resolución, el firmware de la ESP32-CAM debe permitirlo. Aquí medimos la resolución recibida y los FPS.',wraplength=930).pack(anchor='w')

    def _tab_calibracion(self):
        p=self.tab_cal
        ttk.Label(p,text='Calibración física de desplazamientos',style='Subtitulo.TLabel').pack(anchor='w')
        ttk.Label(p,text='Mide con regla los centímetros o con transportador los grados. No supone que el robot tenga encoders.',wraplength=900).pack(anchor='w',pady=8)
        barra=ttk.Frame(p);barra.pack(anchor='w',pady=10)
        ttk.Label(barra,text='Movimiento:').pack(side='left',padx=5)
        ttk.Combobox(barra,textvariable=self.direccion_cal,values=[k for _,k in DIRECCIONES],state='readonly',width=27).pack(side='left')
        ttk.Label(barra,text='Impulso ms:').pack(side='left',padx=(12,4))
        ttk.Spinbox(barra,from_=50,to=700,textvariable=self.ms_cal,width=8).pack(side='left')
        ttk.Button(barra,text='Realizar impulso de prueba',command=self.impulso_cal).pack(side='left',padx=10)
        f=ttk.Frame(p);f.pack(anchor='w',pady=6)
        ttk.Label(f,text='Medición real (cm o grados):').pack(side='left',padx=5)
        ttk.Entry(f,textvariable=self.medida_cal,width=12).pack(side='left')
        ttk.Button(f,text='Registrar medición',command=self.registrar_medicion).pack(side='left',padx=10)
        self.cal_info=tk.StringVar(value='Todavía no se han registrado mediciones en esta sesión.')
        ttk.Label(p,textvariable=self.cal_info,wraplength=900).pack(anchor='w',pady=10)
        ttk.Label(p,text='Al cambiar de dirección o de duración, se inicia otro conjunto de mediciones. Se guarda el historial en mediciones.csv.').pack(anchor='w',pady=5)
        self.direccion_cal.trace_add('write',lambda *_:self._refrescar_cal())
        self.ms_cal.trace_add('write',lambda *_:self._refrescar_cal())

    def _tab_ia(self):
        p=self.tab_ia
        ttk.Label(p,text='Inteligencia artificial / autonomía',style='Subtitulo.TLabel').pack(anchor='w')
        ttk.Label(p,text='La aplicación está preparada para integrar la IA en esta misma ventana.\n'
                         'La clasificación CNN y el control autónomo completo todavía NO están implementados ni validados.',
                  wraplength=900).pack(anchor='w',pady=12)
        estados=[
            ('Conexión Python–ESP32', 'Requiere prueba con firmware V6'),
            ('Movimiento Mecanum', 'Calibración física pendiente'),
            ('Transmisión ESP32-CAM', 'Pendiente de verificar URL, FPS y resolución'),
            ('Detección OpenCV', 'Segmentación HSV experimental disponible en pestaña Cámara'),
            ('CNN cubo / cilindro / prisma', 'Pendiente de entrenamiento e integración'),
            ('Corrección visual + lógica difusa', 'Pendiente'),
            ('Agarre, transporte y entrega autónomos', 'Pendiente de validar con las figuras')
        ]
        for name,state in estados:
            row=ttk.Frame(p);row.pack(fill='x',pady=7)
            ttk.Label(row,text=name,font=('Segoe UI',10,'bold'),width=43).pack(side='left')
            ttk.Label(row,text=state,wraplength=490).pack(side='left')
        ttk.Separator(p).pack(fill='x',pady=18)
        ttk.Label(p,text='Secuencia final proyectada: escanear → detectar → clasificar forma → alinear → aproximar → agarrar → transportar → soltar.',wraplength=860).pack(anchor='w')
        ttk.Button(p,text='Iniciar clasificación autónoma (no disponible)',state='disabled').pack(anchor='w',pady=18)

    def _tab_ajustes(self):
        p=self.tab_aj
        ttk.Label(p,text='Parámetros enviados desde Python (sin regrabar ESP32)',style='Subtitulo.TLabel').pack(anchor='w')
        servidor=ttk.LabelFrame(p,text='Red y movimientos',padding=10)
        servidor.pack(fill='x',pady=10)
        fila=ttk.Frame(servidor);fila.pack(fill='x',pady=3)
        ttk.Label(fila,text='ESP32 URL:',width=15).pack(side='left')
        ttk.Entry(fila,textvariable=self.url_robot,width=35).pack(side='left')
        ttk.Label(fila,text='API Key:',padding=(16,0,5,0)).pack(side='left')
        ttk.Entry(fila,textvariable=self.clave,width=22,show='•').pack(side='left')
        fila=ttk.Frame(servidor);fila.pack(fill='x',pady=5)
        ttk.Label(fila,text='Impulso inicial:',width=15).pack(side='left')
        ttk.Spinbox(fila,from_=50,to=700,textvariable=self.default_ms,width=8).pack(side='left')
        ttk.Label(fila,text='ms',padding=5).pack(side='left')
        ttk.Button(fila,text='Guardar red y tiempos',command=self.guardar_ajustes).pack(side='left',padx=18)
        patrones=ttk.LabelFrame(p,text='Editar signos de las ruedas (FL, FR, RL, RR)',padding=10)
        patrones.pack(fill='x',pady=9)
        fila=ttk.Frame(patrones);fila.pack(anchor='w',pady=8)
        ttk.Label(fila,text='Movimiento:').pack(side='left')
        ttk.Combobox(fila,values=[k for _,k in DIRECCIONES],textvariable=self.editar_mov,
                     state='readonly',width=28).pack(side='left',padx=6)
        self.editar_mov.trace_add('write',lambda *_:self._mostrar_patron())
        fila=ttk.Frame(patrones);fila.pack(anchor='w')
        for i,nombre in enumerate(('FL (del. izq.)','FR (del. der.)','RL (tras. izq.)','RR (tras. der.)')):
            ttk.Label(fila,text=nombre).grid(row=0,column=i,padx=10)
            ttk.Combobox(fila,values=['-1','0','1'],textvariable=self.ruedas_editor[i],state='readonly',width=6).grid(row=1,column=i,padx=10,pady=6)
        fila=ttk.Frame(patrones);fila.pack(anchor='w',pady=8)
        ttk.Button(fila,text='Guardar patrón',command=self.guardar_patron).pack(side='left',padx=5)
        ttk.Button(fila,text='Intercambiar izquierda ↔ derecha',command=self.intercambiar_laterales).pack(side='left',padx=5)
        ttk.Label(patrones,text='Los signos dependen del cableado y orientación de ruedas. Primera prueba siempre con ruedas levantadas.',wraplength=850).pack(anchor='w',pady=6)
        ota=ttk.LabelFrame(p,text='Firmware OTA (ocasional; no necesario para calibrar)',padding=10)
        ota.pack(fill='x',pady=9)
        ttk.Label(ota,text='Para actualizar el ESP32 por Wi-Fi necesitas un .bin compatible, alimentación estable y particiones OTA.',wraplength=870).pack(anchor='w',pady=5)
        ttk.Button(ota,text='Seleccionar .bin y actualizar por OTA',command=self.ota).pack(anchor='w',pady=5)

    def log(self, msg):
        momento=datetime.now().strftime('%H:%M:%S')
        self.registro.configure(state='normal')
        self.registro.insert('end',f'[{momento}] {msg}\n')
        self.registro.see('end')
        self.registro.configure(state='disabled')
        self.mensaje.set(str(msg))

    def log_async(self,msg):
        self.after(0,lambda:self.log(msg))

    def ejecutar(self,fn,descripcion,limpiar_emergencia=False):
        if not self.conectado:
            self.log('Primero verifica la conexión al firmware PythonBridgeV6.')
            return
        if not self.operacion_lock.acquire(blocking=False):
            self.log('Otra orden está ejecutándose; puedes usar PARADA DE RUEDAS.')
            return
        def tarea():
            try:
                if limpiar_emergencia:
                    self.emergencia.clear()
                resultado=fn()
                self.log_async(descripcion+': '+str(resultado))
            except (ValueError,ErrorESP32,KeyError,OSError) as e:
                self.log_async('ERROR '+descripcion+': '+str(e))
            finally:
                self.operacion_lock.release()
        threading.Thread(target=tarea,daemon=True).start()

    def verificar(self):
        def tarea():
            try:
                s=self.robot.salud()
                estado=self.robot.estado()
                self.conectado=True
                self.log_async('Conectado a '+str(s.get('firmware'))+' | Estado: '+str(estado))
            except (ErrorESP32,ValueError) as e:
                self.conectado=False
                self.log_async('No fue posible conectar: '+str(e))
        threading.Thread(target=tarea,daemon=True).start()

    def mover(self,direccion,ms=None):
        try:duracion=int(ms if ms is not None else self.duracion.get())
        except (ValueError,tk.TclError):self.log('Duración inválida');return
        if not 50 <= duracion <= 700:self.log('Duración fuera del intervalo 50–700 ms');return
        numero_orden = self.parada_seq
        def tarea():
            if numero_orden != self.parada_seq:
                return {'omitido': 'orden cancelada por parada'}
            try:
                resultado=self.robot.mover(direccion,duracion)
                # No enviar STOP inmediatamente: aguardar el impulso.
                fin=time.monotonic()+duracion/1000.0+.07
                while time.monotonic()<fin and not self.emergencia.is_set():
                    time.sleep(.015)
                return resultado
            finally:
                # El ESP32 limita el impulso internamente (maximo 700 ms).
                # Se intenta STOP adicional aun si la peticion falla.
                try: self.robot.detener()
                except ErrorESP32: pass
        self.ejecutar(tarea,f'{direccion} / {duracion} ms',limpiar_emergencia=True)

    def parar(self):
        self.parada_seq += 1
        self.emergencia.set()
        def tarea():
            try:self.log_async('PARADA ejecutada: '+str(self.robot.detener()))
            except (ErrorESP32,ValueError) as e:self.log_async('No se pudo confirmar STOP: '+str(e)+'; cortar alimentación si persiste movimiento.')
        threading.Thread(target=tarea,daemon=True).start()

    def servo(self,nombre,angulo):
        try:valor=int(angulo)
        except (tk.TclError,ValueError):self.log('Ángulo inválido');return
        self.ejecutar(lambda:self.robot.servo(nombre,valor),f'{nombre} → {valor}°')

    def liberar(self,nombre):
        if not messagebox.askyesno('Liberar servo',f'¿Desactivar la señal de {nombre}? Sujeta el brazo antes de liberar.'):
            return
        self.ejecutar(lambda:self.robot.liberar(nombre),f'Liberar {nombre}')

    def iniciar_camara(self):
        url=self.url_camara.get().strip()
        if not url.startswith(('http://','https://')):
            self.log('Introducir URL completa de cámara: http://...:81/stream')
            return
        self.conf['camara']['url_stream']=url
        guardar_config(self.conf)
        self.cam_estado.set('Conectando video...')
        self.cam.iniciar(url)

    def detener_camara(self):
        self.cam.detener()
        while not self.cam.salida.empty():
            try: self.cam.salida.get_nowait()
            except queue.Empty: break
        self.cam_estado.set('Video desconectado')
        self.cam_preview.configure(image='',text='Cámara detenida')
        self.foto_tk=None

    def _leer_avisos(self):
        try:
            while True:
                mensaje=self.cam.avisos.get_nowait()
                self.cam_estado.set(mensaje)
                self.log(mensaje)
        except queue.Empty:pass
        self.after(200,self._leer_avisos)

    def _actualizar_video(self):
        try:
            frame,fps=self.cam.salida.get_nowait()
            if self.cam.stop_event.is_set():
                self.after(80,self._actualizar_video)
                return
        except queue.Empty:
            self.after(80,self._actualizar_video)
            return
        try:
            import cv2
            original=frame.copy()
            self.ultima_captura=original
            h,w=frame.shape[:2]
            conteos={}
            if self.det_color.get():
                conteos=detectar_colores(frame)
            maxw,maxh=790,430
            scale=min(maxw/w,maxh/h,1.0)
            if scale<1:
                frame=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale))))
            ok,blob=cv2.imencode('.png',frame)
            if ok:
                img=tk.PhotoImage(data=base64.b64encode(blob.tobytes()).decode('ascii'),format='png')
                self.cam_preview.configure(image=img,text='')
                self.foto_tk=img
                extra=' | HSV '+str(conteos) if conteos else ''
                self.cam_estado.set(f'Video: {w} × {h} | {fps:.1f} FPS capturados'+extra)
        except (ImportError,ValueError,tk.TclError) as e:
            self.cam_estado.set('Error renderizando video: '+str(e))
        self.after(80,self._actualizar_video)

    def guardar_captura(self):
        if self.ultima_captura is None:
            self.log('No existe todavía ningún fotograma recibido.');return
        try:
            import cv2
            CAPTURAS_DIR.mkdir(exist_ok=True)
            ruta=CAPTURAS_DIR/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jpg')
            if cv2.imwrite(str(ruta),self.ultima_captura):
                self.log('Captura guardada: '+str(ruta))
            else:self.log('No se pudo guardar el archivo de imagen')
        except ImportError:self.log('Instala OpenCV antes de guardar capturas')

    def impulso_cal(self):
        direc=self.direccion_cal.get()
        try:ms=self.ms_cal.get()
        except tk.TclError:self.log('Impulso inválido');return
        if not messagebox.askyesno('Prueba física',
               f'Movimiento: {direc}\nDuración: {ms} ms\n\n¿Robot despejado y listo?\n'
               'Primero verifica dirección con las cuatro ruedas elevadas.'):
            return
        self.mover(direc,ms)

    def _refrescar_cal(self):
        self.mediciones_sesion=[]
        self.cal_info.set('Nuevo conjunto de mediciones. Mide desde la misma posición inicial.')

    def registrar_medicion(self):
        try:
            medida=float(self.medida_cal.get().replace(',','.'))
            ms=self.ms_cal.get()
            if not (0 <= medida < 10000 and 50 <= ms <= 700):raise ValueError
        except (ValueError,tk.TclError):self.log('Introduce una medición no negativa y un impulso entre 50–700 ms.');return
        direc=self.direccion_cal.get()
        unidad='grados' if direc.startswith('girar') else 'cm'
        fila=[datetime.now().isoformat(timespec='seconds'),direc,ms,len(self.mediciones_sesion)+1,medida,unidad]
        nuevo=not MEDICIONES_FILE.exists()
        with MEDICIONES_FILE.open('a',newline='',encoding='utf-8') as f:
            wr=csv.writer(f)
            if nuevo:wr.writerow(['fecha','movimiento','duracion_ms','repeticion','medicion','unidad'])
            wr.writerow(fila)
        self.mediciones_sesion.append(medida)
        prom=statistics.mean(self.mediciones_sesion)
        stdev=statistics.stdev(self.mediciones_sesion) if len(self.mediciones_sesion)>1 else 0
        self.conf.setdefault('calibracion',{})[f'{direc}:{ms}']={
            'promedio':round(prom,3),'desviacion':round(stdev,3),
            'unidad':unidad,'n':len(self.mediciones_sesion),
            'muestras':self.mediciones_sesion.copy()}
        guardar_config(self.conf)
        self.cal_info.set(f'{direc}: n={len(self.mediciones_sesion)} | promedio {prom:.2f} {unidad} | desvío típico {stdev:.2f} {unidad}')
        self.medida_cal.set('')
        self.log('Medición guardada en CSV y configuración.')

    def _mostrar_patron(self):
        modo=self.editar_mov.get()
        if modo not in self.conf['patrones']:return
        for v,x in zip(self.ruedas_editor,self.conf['patrones'][modo]):v.set(str(x))

    def guardar_patron(self):
        try:valores=[int(x.get()) for x in self.ruedas_editor]
        except ValueError:self.log('Patrones válidos: −1, 0, +1');return
        if any(v not in (-1,0,1) for v in valores):self.log('Patrones válidos: −1, 0, +1');return
        self.conf['patrones'][self.editar_mov.get()]=valores
        guardar_config(self.conf)
        self.log('Patrón guardado: '+self.editar_mov.get()+' → '+str(valores))

    def intercambiar_laterales(self):
        if not messagebox.askyesno('Intercambiar laterales','¿Intercambiar los patrones de IZQUIERDA y DERECHA?\nPrimera prueba con ruedas levantadas.'):
            return
        cfg=self.conf['patrones']
        cfg['izquierda'],cfg['derecha']=cfg['derecha'],cfg['izquierda']
        guardar_config(self.conf)
        self._mostrar_patron()
        self.log('Patrones izquierda / derecha intercambiados.')

    def guardar_ajustes(self):
        try:
            ms=int(self.default_ms.get())
            if not 50 <= ms <= 700:raise ValueError('Impulso debe ser 50..700 ms')
            url=self.url_robot.get().strip().rstrip('/')
            if not url.startswith(('http://','https://')):raise ValueError('URL ESP32 inválida')
            clave=self.clave.get().strip()
            if not clave:raise ValueError('Clave API vacía')
        except (ValueError,tk.TclError) as e:
            self.log('Ajustes inválidos: '+str(e));return
        self.conf['esp32']['url']=url
        self.conf['esp32']['api_key']=clave
        self.conf['duracion_impulso_ms']=ms
        self.duracion.set(ms)
        guardar_config(self.conf)
        self.conectado=False
        self.log('Ajustes guardados. Verifica de nuevo la conexión al ESP32.')

    def ota(self):
        if not self.conectado:
            self.log('Verifica el ESP32 antes de actualizar OTA.');return
        archivo=filedialog.askopenfilename(title='Firmware ESP32 compilado',filetypes=[('Binario ESP32','*.bin')])
        if not archivo:return
        if not messagebox.askyesno('Actualización OTA',
            'Esta operación reemplaza el firmware del ESP32 y reinicia la placa.\n'
            'Solo es segura con un .bin compatible, particiones OTA y alimentación estable.\n'
            'Asegúrate de que el robot esté detenido y sin carga.\n\n¿Continuar?'):
            return
        self.parar()
        self.ejecutar(lambda:self.robot.actualizar_ota(archivo),'Actualización OTA (ESP32 reiniciará)')

    def _salir(self):
        self.cam.detener()
        self.emergencia.set()
        if self.conectado:
            threading.Thread(target=lambda:self._stop_salir(),daemon=True).start()
        self.destroy()

    def _stop_salir(self):
        try:self.robot.detener()
        except Exception:pass


if __name__=='__main__':
    try:
        RobotApp().mainloop()
    except (OSError,ValueError,KeyError) as e:
        print('No se pudo iniciar la aplicación:',e)
        raise
