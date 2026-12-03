"""Mundo simulado en tiempo real acoplado al firmware simulado (módulo M6).

**Todo lo que produce es evidencia de SIMULACIÓN, nunca física.**

Qué es real y qué es simulado en el lazo integrado (ver
``docs/INTEGRACION_AUTONOMIA.md`` §2):

* Real (código de producción): ``Controller`` + ``Dispatcher`` (único despachador y
  contador de secuencias, propietario de sesión, compuertas, heartbeat, lease) +
  ``AutonomyRunner`` + ``HeuristicMachine`` + ``FuzzyController`` +
  ``PerceptBuilder``.
* Simulado: el firmware (``hardware.simulator.Simulator``), el mundo 2D, la cámara
  pinhole y el clasificador de forma (``SimulatedShapeSource``, doble de prueba que
  no es la CNN) de M4. Application inyecta la misma tabla de pulsos que usa el
  Runner: medida si está disponible, o ``placeholder`` ficticia en sus fixtures.
  Una tabla medida no convierte este mundo en evidencia física.

``SimulatedPorts`` de M4 avanza un reloj simulado de forma síncrona dentro de cada
``submit``; el Runner real, en cambio, espera ACK, asentamiento y fotogramas en
tiempo real. Por eso aquí el mundo de M4 se ejecuta con un **reloj que sigue a**
``time.monotonic`` (hilo de bombeo) y el movimiento llega por el camino real:
Runner → ``DispatcherMotionPort`` → ``Dispatcher`` → ``WorldCoupledSimulator``
(firmware simulado), que refleja en el mundo **solo** las órdenes que el firmware
simulado aceptó.
"""

from __future__ import annotations

import copy
import logging
import math
import threading
import time

from ai.percept import PerceptBuilder
from app.autonomy_integration import ShapeInputs, SimulationShapes
from app.contracts import ObservationIdentity
from hardware.simulator import Simulator

log = logging.getLogger(__name__)

FRAME_PERIOD_S = 0.05  # 20 fotogramas/s simulados
PUMP_PERIOD_S = 0.005


class WorldCoupledSimulator(Simulator):
    """Firmware simulado (``hardware.simulator.Simulator`` sin cambios) que además
    notifica a un mundo simulado las órdenes **aceptadas**.

    Sin mundo enlazado se comporta exactamente como ``Simulator``. Una orden
    rechazada por el firmware simulado (``actuators_busy``, sesión inválida…)
    nunca llega al mundo. Los fallos del mundo se registran y no afectan al
    firmware simulado ni al despachador.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.world_link = None

    def _tick(self):
        """Igual que ``Simulator._tick`` salvo una línea (marcada): el reloj de pasos
        de servo avanza en múltiplos EXACTOS de 65 ms.

        ``Simulator._tick`` hace ``last_step = now`` y pierde la fracción de paso en
        cada consulta; como solo se evalúa al recibir peticiones (heartbeat cada
        0,25 s), un giro de 22° tarda hasta ≈ 1,25 s en vez de los 0,915 s del
        contrato (``docs/CONTRATO_API.md``: 2° cada 65 ms + 200 ms). El Runner (M5)
        espera según el contrato y su siguiente ``drive`` recibe ``actuators_busy``.
        Discrepancia reproducida en ``tests/test_integration_cycle.py`` y reportada
        con propuesta para ``hardware/simulator.py`` (archivo fuera de M6).
        """
        now = self.clock()
        if self.motor_until and now >= self.motor_until:
            self.motor_stopped = self.motor_until
            self.motor_until = 0
            self.directions = [0] * 4
        if self.armed and now - self.heartbeat_at >= 1.2:
            self._stop("heartbeat_timeout")
        if self.armed and not self.motor_until:
            steps = int((now - self.last_step + 1e-9) / .065)
            if steps:
                first = self.last_step + .065
                for name in self.angle:
                    eligible = max(first, self.settle_until[name])
                    count = max(0, int((now - eligible + 1e-9) / .065) + 1)
                    delta = self.target[name] - self.angle[name]
                    if self.attached[name] and delta and count:
                        needed = math.ceil(abs(delta) / 2)
                        self.angle[name] += (1 if delta > 0 else -1) * min(abs(delta), count * 2)
                        if count >= needed:
                            self.settle_until[name] = eligible + (needed - 1) * .065 + .2
                self.last_step += steps * .065  # M6: antes "self.last_step = now"

    def attach(self, link):
        self.world_link = link

    def detach(self, link=None):
        if link is None or self.world_link is link:
            self.world_link = None

    def request(self, action, params=None, key=None):
        result = super().request(action, params, key)
        link = self.world_link
        if link is not None and action in ("drive", "servo", "enable", "stop"):
            try:
                link.on_firmware(action, dict(params or {}))
            except Exception as exc:  # el mundo nunca rompe el firmware simulado
                log.warning("Mundo simulado: orden no reflejada (%s)", type(exc).__name__)
        return result


class LiveSimWorld:
    """Mundo, cámara y clasificador de M4 con reloj en tiempo real.

    Implementa ``ObservationPort`` (``latest_percept``/``now``). ``now`` es
    ``time.monotonic`` y el reloj simulado lo sigue (``received_at`` ≤ ``now``).
    Los ``drive`` aceptados se aplican al mundo al terminar el pulso (``ms``); un
    STOP antes de ese instante lo anula (simplificación: sin movimiento parcial).
    Servos: la activación y el ángulo se aplican al ACK del firmware simulado.
    """

    provenance = "simulacion"

    def __init__(self, world, camera, shapes, patterns, x_target=0.5, grip_roi=None,
                 frame_period_s=FRAME_PERIOD_S, clock=time.monotonic):
        from simulation.camera import SIM_GRIP_ROI
        from simulation.world import SimClock

        self.world, self.camera = world, camera
        self.shapes = shapes if callable(shapes) and hasattr(shapes, "source") else SimulationShapes(shapes)
        self.builder = PerceptBuilder(x_target=x_target, grip_roi=grip_roi or SIM_GRIP_ROI)
        self.names = {tuple(v): k for k, v in patterns.items()}
        self.frame_period_s = float(frame_period_s)
        self._clock_fn = clock
        self.clock = SimClock(start=max(0.0, clock()))
        self.lock = threading.RLock()
        self._percept = None
        self._observation = None  # última Observation simulada (esquema para la UI)
        self._next_frame = self.clock.now()
        self._pending = []  # (instante, patrón, ms)
        self._stop = threading.Event()
        self._thread = None
        self.frames = 0
        self.stops = 0
        self.orders = []  # (instante, acción, detalle) reflejadas en el mundo
        # Edad del último Percept publicado cuando el firmware simulado ACEPTÓ cada
        # orden de actuación (comprobación de I1 en la frontera del firmware).
        self.actuation_percept_ages = []
        self.listeners = []

    # -- ObservationPort -------------------------------------------------------

    def latest_percept(self):
        with self.lock:
            return self._percept

    def latest_view(self):
        """``(Observation, Percept, x_target, grip_roi)`` del último fotograma
        simulado entregado, para dibujar un ESQUEMA en la UI (no hay imagen)."""
        with self.lock:
            return (self._observation, self._percept, self.builder.x_target,
                    self.builder.grip_roi)

    def now(self) -> float:
        return float(self._clock_fn())

    # -- ciclo de vida -----------------------------------------------------------

    def start(self):
        if self._thread is not None:
            raise RuntimeError("El mundo simulado ya está en marcha")
        self._thread = threading.Thread(target=self._pump, name="mundo-simulado", daemon=True)
        self._thread.start()
        return self

    def close(self, timeout=1.0):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def run_locked(self, action):
        """Ejecuta ``action(self)`` con el mundo bloqueado (eventos de escenario)."""
        with self.lock:
            return action(self)

    # -- bombeo --------------------------------------------------------------------

    def _pump(self):
        while not self._stop.wait(PUMP_PERIOD_S):
            try:
                with self.lock:
                    self._advance_to(self._clock_fn())
            except Exception as exc:  # un fallo deja de publicar fotogramas: el Runner aborta
                log.error("Mundo simulado detenido por fallo (%s)", type(exc).__name__)
                with self.lock:
                    self._percept = None
                return

    def _advance_to(self, target):
        while self._next_frame <= target + 1e-12:
            self.clock.advance(max(0.0, self._next_frame - self.clock.now()))
            self._apply_due()
            self._capture()
            self._next_frame += self.frame_period_s
        self.clock.advance(max(0.0, target - self.clock.now()))
        self._apply_due()

    def _apply_due(self):
        now = self.clock.now()
        due = [p for p in self._pending if p[0] <= now]
        if not due:
            return
        self._pending = [p for p in self._pending if p[0] > now]
        for _, pattern, ms in due:
            effect = self.world.apply_drive(pattern, ms)
            self.orders.append((now, "drive_aplicado", f"{pattern} {ms} ms movido={effect.moved}"))

    def _capture(self):
        frame = self.camera.capture(self.clock.now())
        if frame is None:
            return
        self.frames += 1
        obs = frame.observation
        identity = ObservationIdentity(obs.generation, obs.frame_id, obs.vision_revision,
                                       obs.received_at, "simulacion", frame.content_digest)
        shapes = self.shapes(ShapeInputs(identity, obs, None, None, frame.track_to_object))
        self._percept = self.builder.build(obs, "simulacion", shapes, frame.content_digest)
        self._observation = obs

    # -- enlace con el firmware simulado ----------------------------------------------

    def on_firmware(self, action, params):
        with self.lock:
            now = self._clock_fn()
            if action in ("drive", "servo", "enable"):
                age = None if self._percept is None else now - self._percept.identity.received_at
                self.actuation_percept_ages.append((action, age))
            if action == "drive":
                directions = tuple(params[k] for k in ("fl", "fr", "rl", "rr"))
                pattern = self.names.get(directions)
                if pattern is None:
                    self.orders.append((now, "drive_sin_patron", str(directions)))
                    return
                self._pending.append((now + params["ms"] / 1000.0, pattern, int(params["ms"])))
                self.orders.append((now, "drive", f"{pattern} {params['ms']} ms"))
            elif action == "enable":
                self.world.enable_servo(params["nombre"])
                self.orders.append((now, "enable", params["nombre"]))
            elif action == "servo":
                if self.world.servos.get(params["nombre"]) is None:
                    self.world.enable_servo(params["nombre"])
                self.world.set_servo(params["nombre"], int(params["grado"]))
                self.orders.append((now, "servo", f"{params['nombre']} {params['grado']}°"))
            elif action == "stop":
                cancelled = len(self._pending)
                self._pending.clear()
                self.stops += 1
                self.orders.append((now, "stop", f"pulsos_anulados={cancelled}"))

    # -- vista para la interfaz ----------------------------------------------------------

    def snapshot(self) -> dict:
        """Estado del mundo para la vista cenital (verdad terreno SIMULADA)."""
        with self.lock:
            w = self.world
            return {
                "pose": (w.pose.x, w.pose.y, w.pose.theta_deg),
                "objects": tuple(
                    (o.oid, o.shape, o.color, o.x, o.y, o.state, o.hidden) for o in w.objects
                ),
                "stations": tuple((s.marker_id, s.name, s.x, s.y) for s in w.stations),
                "deliveries": dict(w.deliveries()),
                "gripper": w.servos.get("garra"),
                "frames": self.frames,
            }


def scenario_overrides(setup) -> dict:
    """Ajustes de un escenario de M4 respecto a su configuración base, como
    ``"seccion.clave" → valor`` para ``simulation_autonomy_config``."""
    from simulation.scenarios import sim_autonomy_config

    base = sim_autonomy_config()
    overrides = {}
    for key, value in setup.config["heuristic"].items():
        overrides[f"heuristic.{key}"] = copy.deepcopy(value)
    for key, value in setup.config["limits"].items():
        if base["limits"][key] != value:
            overrides[f"limits.{key}"] = value
    if setup.config["classifier"]["min_crop_px"] is not None:
        overrides["classifier.min_crop_px"] = setup.config["classifier"]["min_crop_px"]
    return overrides


def build_live_scenario(name="ciclo_feliz", shape="cubo", color="rojo", seed=0,
                        patterns=None, x_target=0.5, **kwargs):
    """Escenario de M4 (``simulation.scenarios.build_scenario``) en tiempo real.

    Devuelve ``(live, setup, overrides)``. ``setup.ports`` (``SimulatedPorts``) no
    se usa para mover: el movimiento pasa por el despachador real.
    """
    from app.config import defaults
    from simulation.scenarios import build_scenario

    setup = build_scenario(name, seed=seed, shape=shape, color=color, **kwargs)
    live = LiveSimWorld(setup.world, setup.camera, SimulationShapes(setup.shapes),
                        patterns or defaults()["patterns"], x_target=x_target)
    return live, setup, scenario_overrides(setup)
