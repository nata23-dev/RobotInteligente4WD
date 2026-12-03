"""Composición y tareas de disco/ciclo de vida fuera del hilo de Tkinter."""

import collections
import copy
import csv
import json
from datetime import datetime
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
import queue
import threading
import time
from app.config import ROOT, LOCAL, load, save, validate, integer
from app import autonomy_config
from ai.fuzzy import FuzzyController
from ai.heuristics import HeuristicMachine
from control.arm_sequence import ArmSequencer, ArmSettings
from ai.percept import PerceptBuilder
from app.autonomy_integration import (
    GATES_CHECKED_AT_START,
    P0_FLAG_PATH,
    AutonomySession,
    NoModelShapes,
    VisionObservationPort,
    load_p0_flag,
    load_autonomy_with_measurements,
    make_runtime_probe,
    simulation_autonomy_config,
    simulation_grip_overrides,
    summarize_record,
)
from app.live_simulation import WorldCoupledSimulator, build_live_scenario
from app.models import Command
from app.pulse_table import PulseTable
from control.autonomy import MOTION_MODES, JsonlTelemetry
from control.command_dispatcher import Dispatcher
from control.controller import AutonomyBlocked, Controller
from hardware.bridge import HTTPBridge
from hardware.camera import Camera
from dataset.capture import DatasetCapture
from ai.vision import VisionWorker
from dataset.burst import Burst


def setup_logging():
    (ROOT / "logs").mkdir(exist_ok=True)
    records = queue.Queue(maxsize=2000)
    handler = RotatingFileHandler(
        ROOT / "logs" / "robot.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(QueueHandler(records))
    listener = QueueListener(records, handler, respect_handler_level=True)
    listener.start()
    return listener


# Modos de autonomía que la interfaz ofrece en esta fase (M6): ``hardware`` NO.
UI_AUTONOMY_MODES = ("off", "sombra", "simulacion", "propuesta")
# Fuentes de observación: cámara real (VisionWorker) o mundo simulado (M4).
SOURCE_CAMERA, SOURCE_WORLD = "camara", "mundo_simulado"


class Application:
    def __init__(self, simulation=None, *, config=None, autonomy_path=None,
                 telemetry_path=None, p0_path=None, model_root=None):
        self.config = copy.deepcopy(config) if config is not None else load()
        if simulation is not None:
            self.config["simulation"] = simulation
        # M6: rutas inyectables (las pruebas usan directorios temporales).
        self.autonomy_path = autonomy_config.LOCAL if autonomy_path is None else Path(autonomy_path)
        self.p0_path = P0_FLAG_PATH if p0_path is None else Path(p0_path)
        self.autonomy_telemetry = JsonlTelemetry(telemetry_path) if telemetry_path else JsonlTelemetry()
        self.autonomy_lock = threading.RLock()
        self.autonomy_records = collections.deque(maxlen=300)
        self.autonomy_session = None
        self.autonomy_starting = False
        # Enganche de la CNN (M2): proveedor de formas para la cámara real. Hasta
        # que M2 exista, ``NoModelShapes`` (todo ``sin_modelo``; no se inventa nada).
        self.shape_provider = NoModelShapes()
        # M2 (E3): raíz contra la que se resuelve ``classifier.model_dir`` (inyectable).
        self.model_root = ROOT if model_root is None else Path(model_root)
        self.shape_provider_note = "Sin modelo CNN"
        self.events = queue.Queue(maxsize=100)
        self.jobs = queue.Queue(maxsize=8)
        self.closing = threading.Event()
        self.operation_lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.reconfiguring = False
        self.closed = False
        self.close_error = None
        self.lifecycle_failed = False
        self.calibration_workers = set()
        self._compose()
        self.worker = threading.Thread(
            target=self._jobs, name="archivos-y-ciclo", daemon=True
        )
        self.worker.start()

    def _compose(self):
        c = copy.deepcopy(self.config)
        # M6: al recomponer (cambio de configuración) se cierra la sesión simulada
        # anterior; su Runner ya se canceló en Dispatcher.close (close_hooks de M5).
        self._close_session()
        self.firmware_simulator = None
        if c["simulation"]:
            # Mismo firmware simulado de siempre; además puede reflejar en el mundo
            # simulado de M4 las órdenes ACEPTADAS (solo durante una sesión simulada).
            bridge = stop_bridge = self.firmware_simulator = WorldCoupledSimulator()
            recovery_bridge = heartbeat_bridge = bridge
        else:
            bridge, stop_bridge = HTTPBridge(c), HTTPBridge(c, purpose="stop")
            recovery_bridge = HTTPBridge(c, purpose="recovery")
            heartbeat_bridge = HTTPBridge(c, purpose="heartbeat")
        self.dispatcher = Dispatcher(
            bridge, stop_bridge, c, recovery_bridge, heartbeat_bridge
        )
        self.dispatcher.capture_gate = self.capture_lock
        self.controller = Controller(self.dispatcher)
        self._configure_autonomy(c)
        self._load_shape_provider()
        self.camera = Camera(c)
        self.vision = VisionWorker(self.camera, c)
        self.vision.start()
        destination = Path(c["dataset_dir"])
        self.dataset = DatasetCapture(
            destination if destination.is_absolute() else ROOT / destination
        )
        self.burst = Burst(
            self.camera.snapshot, self._capture_now, self.capture_guard, self.event
        )
        self.dispatcher.start()

    def event(self, kind, payload):
        try:
            self.events.put_nowait((kind, payload))
        except queue.Full:
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            self.events.put_nowait((kind, payload))

    def job(self, fn, internal=False):
        if self.closing.is_set() or (self.reconfiguring and not internal):
            self.event("info", "Tarea descartada durante cierre o configuración")
            return False
        try:
            self.jobs.put_nowait(fn)
            return True
        except queue.Full:
            self.event("error", "Hay demasiadas tareas pendientes")
            return False

    def _jobs(self):
        while not self.closing.is_set():
            try:
                fn = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                with self.operation_lock:
                    if not self.closing.is_set():
                        fn()
            except Exception as exc:
                self.event("error", str(exc))

    def command(self, action, params=None):
        if self.reconfiguring or self.closing.is_set() or self.lifecycle_failed:
            self.event("error", "Aplicación cambiando configuración o cerrando")
            return
        if action == "arm" and self.burst.running:
            self.burst.cancel.set()
        if self.capture_lock.locked():
            self.event(
                "error", "Espere a que termine la captura antes de enviar órdenes"
            )
            return
        future = self.dispatcher.submit(Command(action, params or {}))

        def done(f):
            if f.cancelled():
                self.event("info", "Orden cancelada por seguridad")
                return
            try:
                f.result()
                self.event("info", action + ": completado (respuesta lógica)")
            except Exception as exc:
                self.event("error", str(exc))

        future.add_done_callback(done)

    def update_config(self, config):
        if self.calibration_workers:
            raise PermissionError(
                "Cierre el calibrador antes de cambiar la conexión general"
            )
        if self.lifecycle_failed:
            raise PermissionError(
                "Ciclo de vida incompleto; reinicie antes de reconfigurar"
            )
        new = validate(config)
        with self.dispatcher.safety.lock:
            if self.dispatcher.safety.session or self.dispatcher.state.get("armed"):
                raise PermissionError(
                    "Detenga el robot y confirme estado desarmado antes de configurar"
                )
            if (
                self.dispatcher.active
                or not self.dispatcher.queue.empty()
                or self.reconfiguring
            ):
                raise PermissionError("Espere a que terminen las tareas pendientes")
            self.reconfiguring = True
            self.dispatcher.safety.invalidate("Cambio de configuración")
            self.dispatcher.suspend_recovery()

        def apply():
            previous = self.config
            try:
                self.burst.stop()
                self.vision.stop()
                self.camera.stop()
                self.dispatcher.close()
                if self.dispatcher.safety.status.startswith("Parada no confirmada"):
                    raise PermissionError(
                        "Confirme la parada con el equipo anterior antes de cambiar configuración"
                    )
                save(new)
                self.config = new
                self._compose()
                self.event(
                    "configured",
                    "Configuración guardada. Conexión y armado explícitos requeridos.",
                )
            except Exception:
                threads = (
                    self.burst.thread,
                    self.vision.thread,
                    self.camera.thread,
                    self.dispatcher.worker,
                    self.dispatcher.supervisor,
                    self.dispatcher.stop_thread,
                )
                stopped = all(t is None or not t.is_alive() for t in threads)
                if stopped:
                    self.config = previous
                    self._compose()
                else:
                    self.lifecycle_failed = True
                    self.dispatcher.safety.invalidate(
                        "Ciclo de vida incompleto; reinicie la aplicación"
                    )
                raise
            finally:
                self.reconfiguring = False

        if not self.job(apply, internal=True):
            self.reconfiguring = False
            self.dispatcher.resume_recovery()
            raise RuntimeError(
                "No se pudo programar la configuración; vuelva a intentar"
            )

    def capture(self, shape, color, session, metadata=None):
        camera = self.camera
        self.job(
            lambda: self._capture_now(
                shape,
                color,
                session,
                expected_camera=camera,
                metadata=copy.deepcopy(metadata or {}),
            )
        )

    def vision_guard(self):
        if self.closing.is_set() or self.reconfiguring or self.lifecycle_failed:
            raise PermissionError("Aplicación no disponible para calibrar")
        if self.camera.snapshot()["fresh"]:
            self.capture_guard()
        elif (
            self.dispatcher.safety.session
            or self.dispatcher.state.get("armed")
            or self.dispatcher.state.get("motor_activo")
            or self.dispatcher.state.get("brazo_ocupado")
            or self.dispatcher.state.get("maintenance")
            or self.dispatcher.active
            or not self.dispatcher.queue.empty()
        ):
            raise PermissionError("Calibrar con robot desarmado y en reposo")

    def update_vision(self, profile):
        new = copy.deepcopy(self.config)
        new["vision"] = copy.deepcopy(profile)
        new = validate(new)
        self.vision_guard()

        def task():
            if not self.capture_lock.acquire(blocking=False):
                raise PermissionError(
                    "Captura en curso; espere para aplicar calibración"
                )
            try:
                if self.burst.running:
                    raise PermissionError(
                        "Cancele la ráfaga antes de aplicar calibración"
                    )
                self.vision_guard()
                save(new)
                self.config = new
                self.camera.config = copy.deepcopy(new)
                self.vision.config = copy.deepcopy(new)
                self.vision.reconfigure(profile)
                self.event(
                    "vision_configured",
                    "Perfil visual guardado; cámara y comunicaciones conservadas",
                )
            finally:
                self.capture_lock.release()

        if not self.job(task):
            raise RuntimeError("No se pudo guardar perfil visual")

    def capture_guard(self):
        if self.closing.is_set() or self.reconfiguring or self.lifecycle_failed:
            raise PermissionError("Captura cancelada por cierre o reconfiguración")
        if not self.config["simulation"]:
            with self.dispatcher.safety.lock:
                state = self.dispatcher.state
                age = time.monotonic() - self.dispatcher.state_confirmed_at
                if (
                    not self.dispatcher.safety.connected
                    or self.dispatcher.closed.is_set()
                    or not self.dispatcher.worker.is_alive()
                    or not 0 <= age <= 0.75
                    or not isinstance(state, dict)
                    or any(
                        state.get(k) is not False
                        for k in (
                            "armed",
                            "motor_activo",
                            "brazo_ocupado",
                            "maintenance",
                        )
                    )
                ):
                    self.burst.cancel.set()
                    reasons = []
                    if not self.dispatcher.safety.connected:
                        reasons.append("sin conexión verificada al ESP32")
                    if self.dispatcher.closed.is_set() or not self.dispatcher.worker.is_alive():
                        reasons.append("trabajador de control detenido")
                    if not 0 <= age <= 0.75:
                        reasons.append("estado remoto caducado (máximo 0,75 s)")
                    if not isinstance(state, dict):
                        reasons.append("estado remoto desconocido")
                    else:
                        reasons.extend(f"{k} no confirmado en False" for k in (
                            "armed", "motor_activo", "brazo_ocupado", "maintenance"
                        ) if state.get(k) is not False)
                    raise PermissionError(
                        "Hardware integrado: " + "; ".join(reasons)
                    )
        state = self.dispatcher.state or {}
        if (
            state.get("armed")
            or state.get("motor_activo")
            or state.get("brazo_ocupado")
            or self.dispatcher.safety.session
            or self.dispatcher.active
            or not self.dispatcher.queue.empty()
        ):
            self.burst.cancel.set()
            raise PermissionError(
                "Capturar con el robot desarmado y actuadores en reposo"
            )

    def _capture_now(
        self, shape, color, session, frame=None, expected_camera=None, metadata=None
    ):
        if not self.capture_lock.acquire(blocking=False):
            raise RuntimeError("Ya hay una captura en curso")
        try:
            return self._write_capture(
                shape, color, session, frame, expected_camera, metadata
            )
        except Exception as exc:
            # PermissionError con errno es un fallo del sistema de archivos,
            # no el interlock (que lanza PermissionError sin errno).
            category = ('seguridad' if isinstance(exc, PermissionError) and exc.errno is None
                        else 'calidad' if str(exc) == 'Duplicado exacto' else 'técnico')
            self.dataset.diagnostics.reject(
                category, str(exc)
            )
            raise
        finally:
            self.capture_lock.release()

    def capture_status(self):
        """Causa de admisión visible; no reemplaza las guardas transaccionales."""
        try:
            self.capture_guard()
        except PermissionError as exc:
            return False, "Bloqueo de seguridad: " + str(exc)
        snap = self.camera.snapshot()
        if not snap['fresh']:
            age = snap.get('age_s')
            detail = (f"edad {age:.3f} s; máximo {self.config['frame_max_age_s']:.3f} s"
                      if age is not None else "sin fotograma recibido")
            return False, f"Bloqueo de video: {snap['status']} ({detail})"
        if self.capture_lock.locked():
            return False, "Captura en curso; espere a que termine"
        return True, "Captura disponible; las advertencias de calidad se muestran al guardar"

    def _write_capture(
        self, shape, color, session, frame, expected_camera, metadata=None
    ):
        if expected_camera is not None and expected_camera is not self.camera:
            raise ValueError("La cámara cambió")
        self.capture_guard()
        snap = self.camera.snapshot()
        if not snap["fresh"]:
            raise ValueError("No hay fotograma fresco")
        frame = frame or snap["frame"]
        if frame.generation != snap["frame"].generation:
            raise ValueError("La sesión de cámara cambió")
        camera = self.camera
        is_burst = (
            self.burst.running and threading.current_thread() is self.burst.thread
        )

        def guard():
            self.capture_guard()
            current = camera.snapshot()
            if (
                camera is not self.camera
                or not current["fresh"]
                or current["frame"].generation != frame.generation
            ):
                raise PermissionError("Captura cancelada: cámara perdida o sustituida")
            if is_burst and self.burst.cancel.is_set():
                raise InterruptedError("Ráfaga cancelada durante almacenamiento")

        path, record = self.dataset.save_record(
            frame,
            shape,
            color,
            session,
            self.config,
            guard,
            metadata=metadata
            or (getattr(self, "burst_context", {}) if is_burst else {}),
        )
        self.event("quality", record["quality"])
        # La UI solicita su resumen aparte; no recorrer todos los originales
        # aquí mientras se mantiene el interlock de captura.
        self.event("capture", (path, None))

    def start_burst(
        self, shape, color, session, count=None, interval=None, metadata=None
    ):
        if self.burst.running:
            raise RuntimeError("Ya existe una ráfaga activa")
        self.burst_context = copy.deepcopy(metadata or {})
        options = self.config["dataset_options"]
        self.burst.start(
            shape,
            color,
            session,
            count if count is not None else options["burst_count"],
            interval if interval is not None else options["burst_interval_s"],
        )

    def record_calibration(self, movement, ms, measurement, unit):
        if movement not in self.config["patterns"]:
            raise ValueError("Movimiento inválido")
        integer(ms, self.config["pulse_min_ms"], self.config["pulse_max_ms"], "ms")
        import math

        if (
            not math.isfinite(measurement)
            or not 0 <= measurement < 10000
            or unit not in ("cm", "grados")
        ):
            raise ValueError("Medición o unidad inválida")

        def task():
            path = ROOT / "calibration" / "mediciones.csv"
            path.parent.mkdir(exist_ok=True)
            new = not path.exists()
            with path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                if new:
                    writer.writerow(
                        [
                            "fecha",
                            "movimiento",
                            "pulso_ms",
                            "medicion_humana",
                            "unidad",
                            "modo",
                        ]
                    )
                writer.writerow(
                    [
                        datetime.now().astimezone().isoformat(),
                        movement,
                        ms,
                        measurement,
                        unit,
                        "simulacion" if self.config["simulation"] else "real",
                    ]
                )
            self.event(
                "info", "Medición humana registrada en calibration/mediciones.csv"
            )

        self.job(task)

    def export_logs(self):
        def task():
            import shutil

            target = (
                ROOT
                / "evidencias"
                / ("registros_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            )
            target.mkdir(parents=True, exist_ok=True)
            for source in (ROOT / "logs").glob("robot.log*"):
                shutil.copy2(source, target / source.name)
            (target / "comunicaciones.json").write_text(
                json.dumps(
                    self.dispatcher.communication_snapshot(),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            diagnostics = {}
            for name, owner in (('camera', self.camera), ('vision', self.vision),
                                ('perception', self.vision.processor),
                                ('dataset', self.dataset), ('cnn', self.shape_provider)):
                metrics = getattr(owner, 'diagnostics', None)
                if metrics is not None:
                    diagnostics[name] = metrics.snapshot()
            cam = self.camera.snapshot()
            result = self.vision.snapshot()['result']
            diagnostics['current'] = dict(
                received_pc_age_s=cam['age_s'], camera_status=cam['status'],
                processed_age_s=(time.monotonic()-result.frame.received_at if result else None),
                camera_frame_id=(cam['frame'].id if cam['frame'] else None),
                queues=dict(camera_backlog=0, vision_backlog=0,
                            jobs=self.jobs.qsize(), commands=self.dispatcher.queue.qsize()))
            (target / 'video.json').write_text(
                json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8'
            )
            self.event("info", "Registros exportados a " + str(target))

        self.job(task)

    # ------------------------------------------------------------------
    # Autonomía (M6): configuración, ciclo de vida y estado para la UI.
    # Nada de esto arma sin confirmación explícita ni debilita compuertas.
    # ------------------------------------------------------------------

    def _autonomy_note(self, kind, text):
        self.autonomy_notes.append(text)
        self.event(kind, text)

    def _configure_autonomy(self, c):
        """Carga la autonomía en el Controller recién creado. Un fallo degrada a
        ``off`` con un evento claro; nunca impide abrir la aplicación ni relaja nada."""
        self.autonomy_notes = []
        self.p0_contained, self.p0_note = load_p0_flag(self.p0_path)
        try:
            base = load_autonomy_with_measurements(self.autonomy_path, app_simulation=c["simulation"])
        except (OSError, ValueError) as exc:
            base = autonomy_config.defaults()
            self._autonomy_note(
                "error", f"Configuración de autonomía inválida; autonomía en 'off' ({exc})"
            )
        self.autonomy_base = base
        self.pulse_table = self._load_pulse_table(c, base)
        self.autonomy_selection = (base["mode"], self.default_autonomy_source(base["mode"]))
        self.runtime_probe = make_runtime_probe(self)
        try:
            self.controller.configure_autonomy(
                base, self.pulse_table, self.runtime_probe, self._on_cycle_record
            )
        except Exception as exc:  # degradar a off; jamás relajar
            self.autonomy_base = autonomy_config.defaults()
            self.autonomy_selection = ("off", SOURCE_CAMERA)
            self.controller.configure_autonomy(
                None, self.pulse_table, self.runtime_probe, self._on_cycle_record
            )
            self._autonomy_note("error", f"Autonomía degradada a 'off' ({exc})")

    def _active_vision_config(self):
        """Configuración de visión del detector activo (M2d, segunda opinión HSV)."""
        processor = getattr(getattr(self, "vision", None), "processor", None)
        config = getattr(processor, "config", None)
        return config if config is not None else self.config["vision"]

    def _load_shape_provider(self):
        """M2 (E3): ``CNNShapeProvider`` si hay un modelo VÁLIDO en
        ``classifier.model_dir``; en cualquier otro caso (sin modelo, hash inválido,
        metadatos incoherentes, error al cargar) ``NoModelShapes``. Un fallo nunca
        impide abrir la aplicación ni cambia el estado de la autonomía."""
        try:
            from ai.cnn_provider import load_shape_provider

            # M2d: la segunda opinión HSV usa la configuración de visión EN USO por
            # el detector (perfil activo), leída en el momento de clasificar.
            provider, note = load_shape_provider(
                self.autonomy_base, self.model_root, vision_config=self._active_vision_config)
        except Exception as exc:  # degradar a sin modelo; jamás inventar
            provider, note = NoModelShapes(), f"Modelo CNN no cargado: {exc}"
        self.shape_provider, self.shape_provider_note = provider, note
        if provider.source == "cnn":
            self.event("info", note)
        elif not note.startswith("Sin modelo CNN"):
            self.event("error", note)

    def _load_pulse_table(self, c, base):
        """Tabla medida si existe y es válida; ``placeholder`` SOLO en simulación;
        en otro caso ``None`` (sin tabla medida no hay movimiento autónomo real)."""
        path = Path(base["pulse_table_path"])
        path = path if path.is_absolute() else ROOT / path
        if path.exists():
            try:
                return PulseTable.load(path)
            except (OSError, ValueError) as exc:
                self._autonomy_note("error", f"Tabla de pulsos inválida, ignorada ({exc})")
        return PulseTable.placeholder() if c["simulation"] is True else None

    def default_autonomy_source(self, mode):
        """Con la app en simulación, ``simulacion``/``propuesta`` usan el mundo
        simulado; ``sombra`` observa la cámara (o el mundo, si se pide)."""
        if self.config["simulation"] and mode in ("simulacion", "propuesta"):
            return SOURCE_WORLD
        return SOURCE_CAMERA

    def _check_selection(self, mode, source):
        if mode == "hardware":
            raise AutonomyBlocked(
                "El modo hardware no se ofrece en la interfaz en esta fase "
                "(se activa por archivo, con compuertas físicas cerradas)"
            )
        if mode not in UI_AUTONOMY_MODES:
            raise AutonomyBlocked(f"Modo de autonomía desconocido: {mode!r}")
        if source not in (SOURCE_CAMERA, SOURCE_WORLD):
            raise AutonomyBlocked(f"Fuente de observación desconocida: {source!r}")
        if source == SOURCE_WORLD and not self.config["simulation"]:
            raise AutonomyBlocked("El mundo simulado solo con la aplicación en modo simulación")
        if mode == "simulacion" and source != SOURCE_WORLD:
            raise AutonomyBlocked("El modo simulación solo opera sobre el mundo simulado")

    def autonomy_config_for(self, mode, source, overrides=None):
        """Configuración validada para ``mode``. Sobre el mundo simulado se usan los
        EJEMPLOS de simulación (nunca con ``camara_real``); con cámara, la base."""
        self._check_selection(mode, source)
        if source == SOURCE_WORLD and mode != "off":
            return simulation_autonomy_config(mode, simulation_grip_overrides(self.autonomy_base, overrides))
        cfg = copy.deepcopy(self.autonomy_base)
        cfg["mode"] = mode
        return autonomy_config.validate(cfg, app_simulation=self.config["simulation"])

    def select_autonomy_mode(self, mode, source=None):
        """Selección desde la UI: detiene antes la autonomía activa y reconfigura el
        Controller (las compuertas mostradas corresponden al modo elegido)."""
        source = source or self.default_autonomy_source(mode)
        self._check_selection(mode, source)
        with self.autonomy_lock:
            if self.autonomy_starting:
                raise AutonomyBlocked("Inicio de autonomía en curso; espere")
        self.stop_autonomy("Cambio de modo de autonomía", wait=True)
        cfg = self.autonomy_config_for(mode, source)
        self.controller.configure_autonomy(
            cfg, self.pulse_table, self.runtime_probe, self._on_cycle_record
        )
        self.autonomy_selection = (mode, source)
        return cfg

    def start_autonomy(self, mode_request, *, confirmed=False, source=None,
                       scenario="ciclo_feliz", shape="cubo", color="rojo", seed=0,
                       overrides=None):
        """Inicia un ciclo autónomo (la UI lo llama desde un hilo propio).

        ``sombra``: solo lectura (cero ``submit``/``stop``). ``simulacion`` y
        ``propuesta``: exigen ``confirmed=True`` (confirmación explícita del
        operador), verifican si hace falta, emiten la autorización de un solo uso y
        arman como ``autonomo`` antes de arrancar el Runner. ``hardware`` ⇒
        ``AutonomyBlocked``. Ante cualquier fallo del arranque: STOP de la sesión
        autónoma propia.
        """
        if mode_request not in UI_AUTONOMY_MODES[1:]:
            self._check_selection(mode_request, SOURCE_CAMERA)
            raise AutonomyBlocked("Elija sombra, simulación o propuesta para iniciar")
        if self.closing.is_set() or self.reconfiguring or self.lifecycle_failed:
            raise AutonomyBlocked("Aplicación cerrando o reconfigurándose")
        if mode_request in MOTION_MODES and confirmed is not True:
            raise AutonomyBlocked("Se requiere confirmación explícita del operador")
        source = source or self.default_autonomy_source(mode_request)
        self._check_selection(mode_request, source)
        with self.autonomy_lock:
            runner = self.controller.runner
            if self.autonomy_starting:
                raise AutonomyBlocked("Inicio de autonomía ya en curso")
            if runner is not None and not runner.terminal:
                raise AutonomyBlocked("Ya hay un ciclo autónomo activo")
            self.autonomy_starting = True
        session = None
        try:
            self._close_session()
            live = setup = None
            if source == SOURCE_WORLD:
                live, setup, scenario_over = build_live_scenario(
                    scenario, shape=shape, color=color, seed=seed,
                    patterns=self.config["patterns"],
                )
                # Runner y mundo deben consultar la MISMA tabla antes de iniciar hilos.
                # Evita simular efectos placeholder con mínimos de una tabla medida.
                live.world.table = self.pulse_table
                scenario_over.update(simulation_grip_overrides(self.autonomy_base, overrides))
                cfg = simulation_autonomy_config(mode_request, scenario_over)
                observation = live
            else:
                cfg = self.autonomy_config_for(mode_request, source, overrides)
                x_target = cfg["grip"]["x_target"]
                builder = PerceptBuilder(
                    x_target=0.5 if x_target is None else x_target,
                    grip_roi=tuple(self.config["vision"]["grip_roi"]),
                )
                observation = VisionObservationPort(self.vision, builder, self.shape_provider)
            self.controller.configure_autonomy(
                cfg, self.pulse_table, self.runtime_probe, self._on_cycle_record
            )
            self.autonomy_selection = (mode_request, source)
            # M10: la heurística va envuelta en la secuencia del brazo (base en
            # detección → agarre; cierre solo con forma confirmada y su ángulo).
            decide = ArmSequencer(HeuristicMachine(cfg), ArmSettings.from_configs(cfg, self.config))
            fuzzy = FuzzyController(cfg["fuzzy"])
            session = AutonomySession(
                mode_request, source, cfg, observation, live, setup, decide,
                scenario if live else None, shape if live else None,
                color if live else None, seed if live else None,
            )
            self.autonomy_session = session
            if live is not None:
                if self.firmware_simulator is None:
                    raise AutonomyBlocked("Sin firmware simulado para el mundo simulado")
                self.firmware_simulator.attach(live)
                live.start()
            if mode_request in MOTION_MODES:
                gates = self.autonomy_gate_view()
                if gates["blockers"]:
                    # Se rechaza ANTES de verificar o armar: nada sale hacia el robot.
                    raise AutonomyBlocked("Compuertas bloqueadas: " + ", ".join(gates["blockers"]))
                try:
                    if not self.dispatcher.safety.connected:
                        self.dispatcher.submit(Command("verify")).result(3)
                    auth = self.controller.authorize_autonomous_arm(True)
                    self.controller.arm_autonomous(auth).result(3)
                except PermissionError as exc:
                    raise AutonomyBlocked(str(exc)) from None
            session.runner = self.controller.start_autonomous(decide, fuzzy, observation)
            self.event("info", f"Autonomía iniciada: modo {mode_request}"
                       + (" (SIMULACIÓN, no es evidencia física)" if live else ""))
            return session
        except BaseException as exc:
            if session is not None:
                session.error = str(exc) or type(exc).__name__
            self._abort_start()
            raise
        finally:
            with self.autonomy_lock:
                self.autonomy_starting = False

    def _abort_start(self):
        """Arranque fallido: STOP solo si quedó una sesión autónoma propia."""
        safety = self.dispatcher.safety
        with safety.lock:
            own = safety.session_owner == "autonomo"
        self.controller.stop_autonomous("Inicio de autonomía fallido")
        if own:
            self.dispatcher.stop("Inicio de autonomía fallido")
        self._close_session(keep=True)

    def _close_session(self, keep=False):
        session = self.autonomy_session
        if session is None:
            return
        if session.live is not None:
            if self.firmware_simulator is not None:
                self.firmware_simulator.detach(session.live)
            session.live.close()
        if not keep:
            self.autonomy_session = None

    def stop_autonomy(self, reason="Autonomía detenida por el operador", wait=False):
        """Cancela el Runner y detiene solo una sesión autónoma propia (M5)."""
        self.controller.stop_autonomous(reason)
        runner = self.controller.runner
        if wait and runner is not None and runner.alive:
            runner.join(1.0)
        self._close_session(keep=True)

    def emergency_stop(self, reason="STOP del operador"):
        """STOP global: cancela el Runner y envía STOP siempre (no bloquea)."""
        try:
            self.controller.stop_autonomous(reason)
        finally:
            self.dispatcher.stop(reason)

    def _on_cycle_record(self, record):
        """Telemetría del Runner: memoria (UI/evidencias), JSONL y evento."""
        self.autonomy_records.append(record)
        self.autonomy_telemetry(record)
        session = self.autonomy_session
        if session is not None:
            session.on_record(record)
        self.event("autonomy", record.stage.value)

    def autonomy_gate_view(self):
        """Compuertas del modo seleccionado con los hechos que la app ya conoce.
        Las claves que solo existen al armar se listan aparte (no se suponen)."""
        d = self.dispatcher
        try:
            runtime = {k: v is True for k, v in self.runtime_probe().items()}
        except Exception:
            runtime = {}
        stop_pending = bool(d.stop_thread and d.stop_thread.is_alive()) or (
            d.communication.stop_state == "Pendiente de confirmación"
        )
        runtime["sin_stop_pendiente"] = not stop_pending
        report = self.controller.gate_report(runtime)
        at_start = tuple(c for c in report.blockers if c in GATES_CHECKED_AT_START)
        blockers = tuple(c for c in report.blockers if c not in GATES_CHECKED_AT_START)
        return {"blockers": blockers, "at_start": at_start, "warnings": report.warnings,
                "allowed_now": not blockers}

    def autonomy_status(self):
        """Estado para la interfaz, construido solo con hechos (sin inventar)."""
        snap = self.controller.autonomy_snapshot()
        session = self.autonomy_session
        mode, source = self.autonomy_selection
        status = {
            "mode": snap["mode"],
            "selection": mode,
            "source": session.source if session else source,
            "runner": snap["runner"],
            "starting": self.autonomy_starting,
            "authorization_pending": snap["authorization_pending"],
            "gates": self.autonomy_gate_view(),
            "pulse_table": None if self.pulse_table is None else self.pulse_table.source,
            "p0": (self.p0_contained, self.p0_note),
            "session": None,
            "last": None,
            "target": None,
            "world": None,
        }
        records = list(self.autonomy_records)[-1:]
        if records:
            status["last"] = summarize_record(records[0])
        if session is not None:
            status["session"] = {
                "mode": session.mode, "source": session.source, "scenario": session.scenario,
                "shape": session.shape, "color": session.color, "error": session.error,
                "shape_source": session.shape_source,
                "provenance": "simulacion" if session.live else "camara_real",
            }
            if session.live is not None:
                status["world"] = session.live.snapshot()
            status["target"] = session.target_view(status["last"])
        return status

    def close(self):
        if self.closed:
            return
        self.closing.set()
        # M6: el Runner se cancela también en Dispatcher.close (close_hooks de M5);
        # aquí además se detiene el mundo simulado sin bloquear el cierre.
        try:
            self.controller.stop_autonomous("Cierre de aplicación")
        except Exception:
            pass
        self._close_session(keep=True)
        if self.dispatcher.safety.connected or self.dispatcher.safety.session:
            self.dispatcher.stop("Cierre de aplicación")
        self.dispatcher.suspend_recovery()
        self.burst.cancel.set()
        try:
            try:
                for worker in list(self.calibration_workers):
                    worker.stop()
            finally:
                with self.operation_lock:
                    try:
                        self.dispatcher.close()
                    finally:
                        try:
                            self.burst.stop()
                        finally:
                            try:
                                self.vision.stop()
                            finally:
                                self.camera.stop()
        finally:
            if threading.current_thread() is not self.worker:
                self.worker.join(5)
            self.closed = True
