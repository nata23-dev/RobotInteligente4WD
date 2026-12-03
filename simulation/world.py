"""Mundo 2D numérico: pose del robot, objetos, estaciones, garra y pulsos.

Unidades: centímetros y grados; el robot mira a lo largo de +x con θ = 0 y +y
queda a su izquierda. El efecto de un pulso sale **solo** de
``PulseTable.predict`` (tabla ``placeholder`` por defecto: valores ficticios),
dentro del rango medido y sin extrapolar; por debajo del mínimo efectivo no hay
movimiento. Se añade ruido gaussiano con semilla fija. Sin colisiones ni
oclusiones (limitación documentada).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

from app.contracts import CORE_PATTERNS, COLORS, SHAPES
from app.pulse_table import PulseTable

OBJECT_STATES = ("suelo", "garra", "depositado")
DISTRACTOR = "distractor"
# Geometría simulada de la garra (ficticia, coherente con simulation/camera.py).
GRIP_ZONE_FORWARD = (10.0, 19.0)  # cm delante de la cámara
GRIP_ZONE_LATERAL = 3.5  # cm a cada lado
HELD_FORWARD = 14.0  # donde queda una figura sujeta
from app.physical_measurements import load as load_physical_measurements
# Contactos: ángulos ordenados medidos; zona y geometría de sujeción siguen FICTICIAS.
GRIP_CONTACT_DEG = load_physical_measurements()["grip_contact_deg"]
GRIP_OPEN_FROM = 50  # grados: desde aquí, abierta
DEPOSIT_RADIUS = 12.0  # cm alrededor del marcador que cuentan como "en la estación"
SERVO_HOME = {"garra": 60, "base": 75}  # HOME del firmware (app/config.py)


class SimClock:
    """Reloj simulado inyectable (monotónico). Nunca usa ``time.sleep``."""

    def __init__(self, start: float = 1000.0):
        if not math.isfinite(start) or start < 0:
            raise ValueError("SimClock: inicio finito ≥ 0")
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, dt: float) -> float:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("SimClock.advance: dt finito ≥ 0")
        self._now += float(dt)
        return self._now


@dataclass
class SimObject:
    oid: int
    shape: str  # forma de SHAPES o "distractor" (la CNN debería rechazarlo)
    color: str  # informativo; nunca decide el destino
    x: float
    y: float
    size_cm: float = 5.0
    state: str = "suelo"
    station: str | None = None  # estación donde quedó depositado (si aplica)
    hidden: bool = False  # retirado de la escena (escenario de objetivo perdido)

    def __post_init__(self):
        if self.shape not in SHAPES + (DISTRACTOR,):
            raise ValueError(f"SimObject: forma desconocida {self.shape!r}")
        if self.color not in COLORS:
            raise ValueError(f"SimObject: color desconocido {self.color!r}")
        if self.state not in OBJECT_STATES:
            raise ValueError(f"SimObject: estado desconocido {self.state!r}")


@dataclass(frozen=True)
class Station:
    marker_id: int
    name: str
    x: float
    y: float
    size_cm: float = 10.0


@dataclass(frozen=True)
class MotionEffect:
    """Efecto simulado de un pulso (rotulado con el origen de la tabla)."""

    pattern: str
    ms: int
    moved: bool
    forward_cm: float
    left_cm: float
    turn_deg: float
    source: str  # 'placeholder' | 'measured'
    note: str = ""


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    theta_deg: float = 0.0


@dataclass
class World:
    objects: list
    stations: list
    seed: int = 0
    pose: Pose = field(default_factory=Pose)
    table: PulseTable = field(default_factory=PulseTable.placeholder)
    noise_frac: float = 0.05  # σ relativo del desplazamiento (además del std de la tabla)
    stuck: bool = False  # robot atascado: los pulsos no mueven (sin_efecto)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.servos = {"garra": None, "base": None}  # None = no activado
        self.history: list = []
        ids = [o.oid for o in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("World: identificadores de objeto repetidos")

    # -- Geometría -------------------------------------------------------------

    def relative(self, x: float, y: float) -> tuple:
        """(adelante, izquierda) en cm en el marco del robot."""
        t = math.radians(self.pose.theta_deg)
        dx, dy = x - self.pose.x, y - self.pose.y
        return dx * math.cos(t) + dy * math.sin(t), -dx * math.sin(t) + dy * math.cos(t)

    def to_world(self, forward: float, left: float) -> tuple:
        t = math.radians(self.pose.theta_deg)
        return (
            self.pose.x + forward * math.cos(t) - left * math.sin(t),
            self.pose.y + forward * math.sin(t) + left * math.cos(t),
        )

    def held(self):
        return next((o for o in self.objects if o.state == "garra"), None)

    def object(self, oid):
        return next(o for o in self.objects if o.oid == oid)

    # -- Pulsos ------------------------------------------------------------------

    def apply_drive(self, pattern: str, ms: int) -> MotionEffect:
        if pattern not in CORE_PATTERNS:
            raise ValueError(f"Patrón no simulado: {pattern!r}")
        if type(ms) is not int:
            raise TypeError("ms: entero")
        source = self.table.source
        prediction = self.table.predict(pattern, ms)
        if prediction is None:
            effect = MotionEffect(pattern, ms, False, 0.0, 0.0, 0.0, source,
                                  "fuera_de_rango_medido: no se extrapola")
        elif not prediction.effective:
            effect = MotionEffect(pattern, ms, False, 0.0, 0.0, 0.0, source,
                                  "por_debajo_del_minimo_efectivo")
        elif self.stuck:
            effect = MotionEffect(pattern, ms, False, 0.0, 0.0, 0.0, source, "robot_atascado")
        else:
            mean = prediction.mean + self.rng.gauss(
                0.0, prediction.std + self.noise_frac * abs(prediction.mean))
            # Ausencia de medición: cero solo para integrar la pose simulada,
            # nunca como dato medido ni como ruido inventado.
            unknown_drift = prediction.drift_mean is None
            drift = (0.0 if unknown_drift else prediction.drift_mean
                     + self.rng.gauss(0.0, prediction.drift_std + 0.05))
            forward = left = turn = 0.0
            if pattern == "adelante":
                forward, left = mean, drift
            elif pattern == "atras":
                forward, left = -mean, -drift
            elif pattern == "izquierda":
                left, forward = mean, drift
            elif pattern == "derecha":
                left, forward = -mean, drift
            elif pattern == "girar_izquierda":
                turn, left = mean, drift * 0.1
            else:
                turn, left = -mean, drift * 0.1
            self._move(forward, left, turn)
            effect = MotionEffect(pattern, ms, True, forward, left, turn, source,
                                  "deriva_no_medida" if unknown_drift else "")
        self.history.append(("drive", effect))
        return effect

    def _move(self, forward, left, turn):
        x, y = self.to_world(forward, left)
        self.pose = Pose(x, y, (self.pose.theta_deg + turn) % 360.0)

    # -- Servos ------------------------------------------------------------------

    def enable_servo(self, name: str) -> int:
        """La activación lleva el servo a HOME (como el firmware)."""
        self.servos[name] = SERVO_HOME[name]
        if name == "garra":
            self._gripper_changed()
        self.history.append(("enable", name, SERVO_HOME[name]))
        return SERVO_HOME[name]

    def set_servo(self, name: str, degrees: int) -> None:
        if self.servos[name] is None:
            raise RuntimeError(f"servo {name} no activado")
        self.servos[name] = degrees
        if name == "garra":
            self._gripper_changed()
        self.history.append(("servo", name, degrees))

    def _gripper_changed(self):
        angle = self.servos["garra"]
        held = self.held()
        if held is None:
            low, high = GRIP_ZONE_FORWARD
            inside = []
            for o in self.objects:
                if o.state == "garra" or o.hidden:
                    continue
                forward, left = self.relative(o.x, o.y)
                if (o.shape in GRIP_CONTACT_DEG and angle <= GRIP_CONTACT_DEG[o.shape]
                        and low <= forward <= high and abs(left) <= GRIP_ZONE_LATERAL):
                    inside.append((forward, o.oid, o))
            if inside:
                obj = min(inside)[2]
                obj.state, obj.station = "garra", None
        elif angle >= GRIP_OPEN_FROM and held is not None:
            held.x, held.y = self.to_world(HELD_FORWARD, 0.0)
            near = [
                (math.hypot(held.x - s.x, held.y - s.y), s.name) for s in self.stations
            ]
            distance, name = min(near) if near else (math.inf, None)
            if distance <= DEPOSIT_RADIUS:
                held.state, held.station = "depositado", name
            else:
                held.state, held.station = "suelo", None

    # -- Verdad terreno ----------------------------------------------------------

    def deliveries(self) -> dict:
        """oid → estación donde quedó depositado (solo objetos depositados)."""
        return {o.oid: o.station for o in self.objects if o.state == "depositado"}
