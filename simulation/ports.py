"""Puertos simulados: ``ObservationPort`` + ``MotionPort`` de ``app/contracts.py``.

``submit_drive``/``submit_servo``/``enable_servo`` aplican la orden al mundo,
avanzan el reloj simulado lo que dura la orden (capturando los fotogramas de
ese intervalo) y devuelven un ``Future`` **ya completado** con un ``SimAck``.
El ACK no prueba movimiento (como en el robot real); el efecto simulado va
aparte, rotulado con el origen de la tabla (``placeholder``). ``stop`` deja el
puerto detenido: toda orden posterior se rechaza hasta ``clear_stop()``.

No es un Runner (M5): no decide, no construye ``ActuationOutcome`` ni espera
retroalimentación visual. M6 puede conectar el Runner real a estos puertos.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass

from ai.percept import PerceptBuilder
from app.contracts import (
    CORE_PATTERNS,
    PULSE_MS_MAX,
    PULSE_MS_MIN,
    SERVO_NAMES,
    ObservationIdentity,
)
from simulation.camera import SIM_GRIP_ROI

# Rango por defecto: garra 35–60; base según referencias físicas. El Runner valida
# además contra config["servos"]; aquí el doble del firmware rechaza lo ilegal.
from app.config import BASE_ANGLE_RIGHT_LIMIT, BASE_ANGLE_LEFT_LIMIT
SERVO_RANGE = {"garra": (35, 60), "base": (BASE_ANGLE_RIGHT_LIMIT, BASE_ANGLE_LEFT_LIMIT)}
SERVO_ENABLE_S = 0.8  # activación (firmware): 800 ms
SERVO_STEP_S = 0.065  # ≤ 2° por 65 ms
SERVO_FINAL_S = 0.2


@dataclass(frozen=True)
class SimAck:
    kind: str  # 'drive' | 'servo' | 'enable'
    accepted: bool
    submitted_at: float
    ack_at: float
    detail: str
    pattern: str | None = None
    ms: int | None = None
    servo: tuple | None = None  # (nombre, grados)
    effect: object = None  # MotionEffect simulado (no es una medición)
    source: str = "simulacion"


class SimulatedPorts:
    """Implementa estructuralmente ``ObservationPort`` y ``MotionPort``."""

    def __init__(self, world, camera, shapes, clock, builder=None, frame_period_s=0.1,
                 events=()):
        self.world, self.camera, self.shapes, self.clock = world, camera, shapes, clock
        self.builder = builder or PerceptBuilder(x_target=0.5, grip_roi=SIM_GRIP_ROI)
        self.frame_period_s = float(frame_period_s)
        self.events = sorted(events, key=lambda e: e[0])  # (instante, callable(setup_ports))
        self._next_frame = clock.now()
        self._percept = None
        self.stopped = None  # motivo del STOP vigente
        self.orders = []  # registro de órdenes recibidas
        self.frames = 0
        self.advance(0.0)

    # -- ObservationPort ---------------------------------------------------------

    def latest_percept(self):
        return self._percept

    def now(self) -> float:
        return self.clock.now()

    # -- Tiempo ------------------------------------------------------------------

    def advance(self, dt: float) -> None:
        """Avanza el reloj y captura los fotogramas que tocan (sin dormir)."""
        target = self.clock.now() + float(dt)
        while self._next_frame <= target + 1e-12:
            self.clock.advance(max(0.0, self._next_frame - self.clock.now()))
            self._run_events()
            self._capture()
            self._next_frame += self.frame_period_s
        self.clock.advance(max(0.0, target - self.clock.now()))
        self._run_events()

    def _run_events(self):
        while self.events and self.events[0][0] <= self.clock.now():
            _, action = self.events.pop(0)
            action(self)

    def _capture(self):
        frame = self.camera.capture(self.clock.now())
        if frame is None:
            return
        self.frames += 1
        obs = frame.observation
        identity = ObservationIdentity(obs.generation, obs.frame_id, obs.vision_revision,
                                       obs.received_at, "simulacion", frame.content_digest)
        shapes = self.shapes.update(identity, obs, frame.track_to_object)
        self._percept = self.builder.build(obs, "simulacion", shapes, frame.content_digest)

    # -- MotionPort ----------------------------------------------------------------

    def _done(self, ack):
        future = Future()
        future.set_result(ack)
        self.orders.append(ack)
        return future

    def _refused(self, kind, detail, **extra):
        now = self.clock.now()
        return self._done(SimAck(kind, False, now, now, detail, **extra))

    def submit_drive(self, pattern: str, ms: int) -> Future:
        if pattern not in CORE_PATTERNS:
            return self._refused("drive", f"patron_no_admitido: {pattern!r}")
        if type(ms) is not int or not PULSE_MS_MIN <= ms <= PULSE_MS_MAX:
            return self._refused("drive", "ms_fuera_de_rango", pattern=pattern)
        if self.stopped is not None:
            return self._refused("drive", f"detenido: {self.stopped}", pattern=pattern, ms=ms)
        submitted = self.clock.now()
        effect = self.world.apply_drive(pattern, ms)
        self.advance(ms / 1000.0)
        return self._done(SimAck("drive", True, submitted, self.clock.now(), "ack_simulado",
                                 pattern=pattern, ms=ms, effect=effect,
                                 source=f"simulacion/{effect.source}"))

    def submit_servo(self, name: str, degrees: int) -> Future:
        if name not in SERVO_NAMES or type(degrees) is not int:
            return self._refused("servo", "servo_no_admitido")
        low, high = SERVO_RANGE[name]
        if not low <= degrees <= high:
            return self._refused("servo", "angulo_fuera_de_rango", servo=(name, degrees))
        if self.stopped is not None:
            return self._refused("servo", f"detenido: {self.stopped}", servo=(name, degrees))
        if self.world.servos[name] is None:
            return self._refused("servo", "servo_no_activado", servo=(name, degrees))
        submitted = self.clock.now()
        previous = self.world.servos[name]
        self.world.set_servo(name, degrees)
        steps = abs(degrees - previous) / 2.0
        self.advance(steps * SERVO_STEP_S + SERVO_FINAL_S)
        return self._done(SimAck("servo", True, submitted, self.clock.now(), "ack_simulado",
                                 servo=(name, degrees)))

    def enable_servo(self, name: str) -> Future:
        if name not in SERVO_NAMES:
            return self._refused("enable", "servo_no_admitido")
        if self.stopped is not None:
            return self._refused("enable", f"detenido: {self.stopped}", servo=(name, None))
        submitted = self.clock.now()
        home = self.world.enable_servo(name)
        self.advance(SERVO_ENABLE_S)
        return self._done(SimAck("enable", True, submitted, self.clock.now(), "ack_simulado",
                                 servo=(name, home)))

    def stop(self, reason: str) -> None:
        """STOP: no hay pulsos en curso (las órdenes se completan síncronas)."""
        self.stopped = str(reason) or "stop"
        self.orders.append(SimAck("stop", True, self.clock.now(), self.clock.now(),
                                  self.stopped))

    def clear_stop(self) -> None:
        """Solo para pruebas: el operador libera el STOP explícitamente."""
        self.stopped = None
