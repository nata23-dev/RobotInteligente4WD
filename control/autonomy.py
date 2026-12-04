"""Runner de autonomía (módulo M5): único componente autónomo con E/S.

Ciclo por pulso (plan v2 §2 y §3.5): Observar → Decidir → **un pulso** →
Detener → imagen nueva válida → Corregir.

* La E/S se hace **solo** a través de ``MotionPort`` y ``ObservationPort``
  (``app/contracts.py``). El Runner no recibe el despachador, ``Safety`` ni el
  ``Controller``: no puede armar, verificar, liberar ni emitir autorizaciones.
* La heurística (M4) y la difusa (M3) se **inyectan** (``decide`` y ``fuzzy``);
  este módulo no importa ``ai.heuristics`` ni ``ai.fuzzy``.
* Un pulso solo se considera observado si un fotograma posterior cumple las
  cuatro condiciones de retroalimentación visual (tiempo, identidad, no
  congelado y reposo visual). Sin ellas no se ordena otro movimiento.
* No hay reenvío automático: una orden rechazada, cancelada o sin respuesta
  produce su ``ActuationOutcome`` y nunca se repite. Todo aborto es terminal.
* Un ACK no prueba movimiento; un ángulo solicitado no es una posición medida;
  cerrar la garra no confirma agarre. Las estimaciones visuales se rotulan
  como estimaciones, no como mediciones físicas.
* Contrato v2 (M24b): ``ActionKind.PULSE`` es un «pulso fijo» cuyo patrón y
  duración decide el comportamiento (giro de búsqueda, retroceso de
  verificación o tras soltar, acercamiento corto). El Runner lo valida otra vez
  (defensa en profundidad): solo ``PULSE_PATTERNS`` (nunca laterales), tabla
  medida sin extrapolar, ``≤ global_max_ms``, ``≥ min_effective_ms``, mismos
  presupuestos, aprobación en «Paso a paso» y compuertas/sesión revalidadas justo
  antes de enviar. Tras el pulso exige la misma evidencia temporal (fotograma
  posterior válido, no congelado) antes de decidir otra vez.
"""

from __future__ import annotations

from concurrent.futures import CancelledError, Future, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from enum import Enum
import logging
import math
from pathlib import Path
import secrets
import threading
import time
import types
from typing import Callable, Mapping, Protocol

from app.autonomy_config import (
    UNCALIBRATED_FEEDBACK_NOTE,
    GateReport,
    needs_uncalibrated_note,
)
from app.config import pattern as validate_pattern, servo_limits
from app.motion_policy import AUTONOMOUS_FORBIDDEN_PATTERNS
from app.models import Command
from app.contracts import (
    AUTONOMY_MODES,
    CORE_PATTERNS,
    PULSE_MS_MAX,
    PULSE_MS_MIN,
    PULSE_PATTERNS,
    ActionKind,
    ActuationOutcome,
    BehaviorStage,
    CycleRecord,
    Decision,
    FuzzyInput,
    FuzzyOutput,
    LastMotion,
    ObservationPort,
    MotionPort,
    Percept,
    ServoIntent,
)

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TELEMETRY_PATH = ROOT / "logs" / "autonomia_ciclos.jsonl"

MOTION_MODES = ("propuesta", "hardware")
# Salud del Runner: el Controller deja de renovar el lease si el Runner no
# informa actividad en este plazo; el Runner informa cada ≤ 100 ms.
RUNNER_ACTIVITY_MAX_AGE_S = 1.0
WAIT_SLICE_S = 0.02  # ≤ 100 ms entre informes de actividad
# Plazo máximo para el ACK de una orden; sin respuesta ⇒ timeout y aborto.
ACK_TIMEOUT_S = 1.0
# Plazo, tras el instante mínimo de observación, para hallar un fotograma
# válido en reposo. Sin él ⇒ timeout y aborto (nunca otro pulso a ciegas).
OBSERVATION_TIMEOUT_S = 2.0
# Tiempos del firmware Robot4WD 1.0.0 (docs/CONTRATO_API.md).
SERVO_STEP_DEG = 2
SERVO_STEP_S = 0.065
SERVO_FINAL_SETTLE_S = 0.2
SERVO_ENABLE_SETTLE_S = 0.8
SERVO_MARGIN_S = 0.05

NOTE_VISUAL_ESTIMATE = "delta_visual_estimado_no_es_medicion_fisica"
NOTE_NO_POSITION = "sin_retroalimentacion_de_posicion"
NOTE_ANGLE_NOT_MEASURED = "angulo_solicitado_no_medido"
NOTE_GRIP_NOT_CONFIRMED = "agarre_no_confirmado"
NOTE_WORST_CASE_SETTLE = "asentamiento_peor_caso_sin_referencia"
# v2: el Runner no clasifica el efecto de un pulso fijo (no hay objetivo que
# seguir); solo garantiza un fotograma posterior válido. La estimación visual
# del efecto, si hace falta, la hace el comportamiento y la rotula como tal.
NOTE_FIXED_PULSE = "pulso_fijo_efecto_no_clasificado_por_el_runner"


# ---------------------------------------------------------------------------
# Puertos inyectados (M4 heurística, M3 difusa)
# ---------------------------------------------------------------------------


class DecidePort(Protocol):
    """Heurística de M4 (``HeuristicMachine.__call__``).

    Cada ``ActuationOutcome`` se entrega **una sola vez**, en la primera
    llamada posterior a la actuación; el resto de llamadas reciben ``None``.
    """

    def __call__(
        self, percept: Percept | None, last_outcome: ActuationOutcome | None, now: float
    ) -> Decision: ...


class NotExecutedListener(Protocol):
    """Gancho **opcional** de la heurística: si el objeto ``decide`` define
    ``on_not_executed``, el Runner lo llama cuando una ``Decision`` de
    actuación no se ejecutó (difusa sin movimiento, modo sombra, propuesta
    rechazada o caducada, objetivo ausente, percepción obsoleta). No se
    fabrica un ``ActuationOutcome``: el contrato exige patrón y ms en drive."""

    def on_not_executed(self, decision: Decision, reason: str, now: float) -> None: ...


class FuzzyPort(Protocol):
    """Difusa de M3 (``FuzzyController.__call__``): pura y determinista."""

    def __call__(self, fuzzy_input: FuzzyInput) -> FuzzyOutput: ...


GateFn = Callable[[Mapping], GateReport]


class RunnerState(str, Enum):
    CREADO = "creado"
    EJECUTANDO = "ejecutando"
    ESPERANDO_APROBACION = "esperando_aprobacion"
    COMPLETADO = "completado"
    ABORTADO = "abortado"
    CANCELADO = "cancelado"


TERMINAL_STATES = (RunnerState.COMPLETADO, RunnerState.ABORTADO, RunnerState.CANCELADO)


# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunnerSettings:
    """Límites del Runner, tomados de ``autonomy.local.json`` validado y de
    ``config`` de la aplicación. Ningún valor es una medición física."""

    mode: str
    global_max_ms: int
    max_pulses_per_stage: int
    max_ms_per_stage: int
    cycle_timeout_s: float
    max_no_effect: int
    max_consecutive_rejections: int
    max_lost_frames: int
    max_percept_age_s: float
    approval_ttl_s: float
    settle_ms: int
    camera_latency_ms: int
    rest_epsilon: float
    frozen_frames: int
    feedback_calibrated: bool
    pulse_min_ms: int
    pulse_max_ms: int
    patterns: Mapping = field(repr=False)
    servos: Mapping = field(repr=False)
    size_norm_far: float | None = None
    size_norm_grip: float | None = None
    # M6 (E1): extremos de la proximidad de los marcadores, tomados de la sección
    # ``heuristic`` (``marker_size_norm_far`` / ``marker_size_norm_deposit``).
    # Nulos ⇒ proximidad desconocida (la difusa responde ``sin_datos``).
    marker_size_norm_far: float | None = None
    marker_size_norm_deposit: float | None = None

    @classmethod
    def from_configs(cls, autonomy: Mapping, app_config: Mapping) -> "RunnerSettings":
        limits, visual, grip = autonomy["limits"], autonomy["visual_feedback"], autonomy["grip"]
        heuristic = autonomy.get("heuristic") or {}
        patterns = {}
        for name in CORE_PATTERNS:  # v1: solo los seis patrones básicos
            directions = list(app_config["patterns"][name])
            validate_pattern(directions)
            patterns[name] = tuple(directions)
        # M10: rango EFECTIVO (configuración ∩ rango lógico 35–90° base / 35–60° garra).
        servos = {}
        for name in app_config["servos"]:
            low, high = servo_limits(app_config, name)
            servos[name] = types.MappingProxyType({"min": int(low), "max": int(high)})
        return cls(
            mode=autonomy["mode"],
            global_max_ms=limits["global_max_ms"],
            max_pulses_per_stage=limits["max_pulses_per_stage"],
            max_ms_per_stage=limits["max_ms_per_stage"],
            cycle_timeout_s=float(limits["cycle_timeout_s"]),
            max_no_effect=limits["max_no_effect"],
            max_consecutive_rejections=limits["max_consecutive_rejections"],
            max_lost_frames=limits["max_lost_frames"],
            max_percept_age_s=float(limits["max_percept_age_s"]),
            approval_ttl_s=float(limits["approval_ttl_s"]),
            settle_ms=visual["settle_ms"],
            camera_latency_ms=visual["camera_latency_ms"],
            rest_epsilon=float(visual["rest_epsilon"]),
            frozen_frames=visual["frozen_frames"],
            feedback_calibrated=bool(
                visual["settle_calibrated"]
                and visual["camera_latency_calibrated"]
                and visual["rest_calibrated"]
            ),
            pulse_min_ms=app_config["pulse_min_ms"],
            pulse_max_ms=app_config["pulse_max_ms"],
            patterns=types.MappingProxyType(patterns),
            servos=types.MappingProxyType(servos),
            size_norm_far=grip["size_norm_far"],
            size_norm_grip=grip["size_norm_grip"],
            marker_size_norm_far=_optional_size(heuristic.get("marker_size_norm_far")),
            marker_size_norm_deposit=_optional_size(heuristic.get("marker_size_norm_deposit")),
        )

    @property
    def max_pulse_ms(self) -> int:
        """Tope absoluto de un pulso: el menor de todos los límites."""
        return min(self.global_max_ms, self.pulse_max_ms, PULSE_MS_MAX)


# ---------------------------------------------------------------------------
# Puertos restringidos
# ---------------------------------------------------------------------------


def _optional_size(value) -> float | None:
    """M6 (E1): número finito positivo de la sección opaca ``heuristic`` o ``None``.
    Un valor no numérico se trata como ausente (proximidad desconocida)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _failed(exc) -> Future:
    future = Future()
    future.set_exception(exc)
    return future


class ReadOnlyObservation:
    """``ObservationPort`` de solo lectura (modo sombra): no expone nada más."""

    __slots__ = ("_latest", "_now")

    def __init__(self, port):
        self._latest = port.latest_percept
        self._now = port.now

    def latest_percept(self):
        return self._latest()

    def now(self):
        return self._now()


class DispatcherMotionPort:
    """``MotionPort`` sobre el despachador único, ligado a UNA sesión autónoma.

    Solo ``submit_drive``, ``submit_servo``, ``enable_servo`` y ``stop``.
    **No existen** ``arm``, ``verify`` ni ``release``. Todas las órdenes salen
    con ``owner="autonomo"`` y pasan por ``Safety.require``. El patrón se
    resuelve **por nombre** desde ``config["patterns"]`` (única fuente de
    verdad). ``stop`` solo actúa si la sesión vigente sigue siendo la suya.
    """

    __slots__ = ("_dispatcher", "_settings", "_generation")

    def __init__(self, dispatcher, settings: RunnerSettings, generation: int):
        self._dispatcher = dispatcher
        self._settings = settings
        self._generation = generation

    def _owns_session(self) -> bool:
        safety = self._dispatcher.safety
        with safety.lock:
            return bool(
                safety.session
                and safety.session_owner == "autonomo"
                and safety.generation == self._generation
                and not self._dispatcher.closed.is_set()
            )

    def _submit(self, action, params):
        if not self._owns_session():
            return _failed(PermissionError("Sesión autónoma no vigente"))
        return self._dispatcher.submit(Command(action, params, owner="autonomo"))

    def submit_drive(self, pattern: str, ms: int) -> Future:
        s = self._settings
        if pattern not in CORE_PATTERNS or pattern not in s.patterns:
            return _failed(ValueError(f"Patrón no admitido: {pattern!r}"))
        if type(ms) is not int or not max(PULSE_MS_MIN, s.pulse_min_ms) <= ms <= s.max_pulse_ms:
            return _failed(ValueError("Duración fuera de los límites"))
        params = dict(zip(("fl", "fr", "rl", "rr"), s.patterns[pattern]))
        params["ms"] = ms
        return self._submit("drive", params)

    def submit_servo(self, name: str, degrees: int) -> Future:
        spec = self._settings.servos.get(name)
        if spec is None or type(degrees) is not int or not spec["min"] <= degrees <= spec["max"]:
            return _failed(ValueError("Servo o ángulo fuera de límites"))
        return self._submit("servo", {"nombre": name, "grado": degrees})

    def enable_servo(self, name: str) -> Future:
        if name not in self._settings.servos:
            return _failed(ValueError("Servo desconocido"))
        return self._submit("enable", {"nombre": name})

    def stop(self, reason: str) -> None:
        safety = self._dispatcher.safety
        # Bajo el cerrojo: nadie puede sustituir la sesión entre la comprobación
        # y el STOP. Un aborto jamás actúa sobre una sesión ajena.
        with safety.lock:
            if self._owns_session():
                self._dispatcher.stop(reason)
                return
        log.info("STOP del Runner omitido: la sesión vigente no le pertenece")


# ---------------------------------------------------------------------------
# Propuestas (modo propuesta: un pulso por confirmación humana)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """Acción concreta pendiente de aprobación humana (no autoriza otra)."""

    id: str
    created_at: float
    expires_at: float
    stage: BehaviorStage
    kind: str  # 'drive' | 'servo' | 'enable'
    pattern: str | None
    ms: int | None
    servo: ServoIntent | None
    reason: str
    frame_id: int
    # M24b (Etapa 3): «Alternativa index+1 de total» (0 = la propuesta principal).
    index: int = 0
    total: int = 1


class ProposalBox:
    """Buzón de una sola propuesta. La aprobación es de un solo uso, ligada
    al ``id`` de la propuesta y caduca en ``approval_ttl_s``."""

    def __init__(self, clock=time.monotonic):
        self._lock = threading.Lock()
        self._clock = clock
        self._proposal = None
        self._approved_until = None
        self._rejected = False

    def publish(self, proposal: Proposal):
        with self._lock:
            self._proposal = proposal
            self._approved_until = None
            self._rejected = False

    def pending(self) -> Proposal | None:
        with self._lock:
            return self._proposal

    def approve(self, proposal_id: str, ttl_s: float) -> bool:
        """Aprueba la propuesta vigente. Falso si no coincide, caducó o ya
        estaba aprobada/rechazada (doble confirmación ⇒ sin efecto)."""
        with self._lock:
            p = self._proposal
            now = self._clock()
            if (
                p is None
                or not isinstance(proposal_id, str)
                or not secrets.compare_digest(proposal_id, p.id)
                or now > p.expires_at
                or self._approved_until is not None
                or self._rejected
            ):
                return False
            self._approved_until = now + ttl_s
            return True

    def reject(self, proposal_id: str) -> bool:
        with self._lock:
            p = self._proposal
            if p is None or not isinstance(proposal_id, str) or not secrets.compare_digest(
                proposal_id, p.id
            ):
                return False
            self._rejected = True
            return True

    def take(self, proposal_id: str) -> str:
        """Consume: 'aprobada' | 'rechazada' | 'caducada' | 'pendiente'."""
        with self._lock:
            p = self._proposal
            now = self._clock()
            if p is None or p.id != proposal_id:
                return "caducada"
            if self._rejected:
                self._proposal = None
                return "rechazada"
            if self._approved_until is not None:
                valid = now <= self._approved_until
                self._proposal, self._approved_until = None, None
                return "aprobada" if valid else "caducada"
            if now > p.expires_at:
                self._proposal = None
                return "caducada"
            return "pendiente"

    def clear(self):
        with self._lock:
            self._proposal, self._approved_until, self._rejected = None, None, False


# ---------------------------------------------------------------------------
# Telemetría JSONL
# ---------------------------------------------------------------------------


class JsonlTelemetry:
    """Escribe ``CycleRecord`` en JSONL (sin credenciales ni imágenes:
    ``CycleRecord.to_json_line`` resume arrays y omite claves sensibles).
    Un fallo de escritura se registra y nunca afecta a la seguridad."""

    def __init__(self, path=DEFAULT_TELEMETRY_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._warned = False

    def __call__(self, record: CycleRecord):
        line = record.to_json_line()
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError as exc:
                if not self._warned:
                    log.warning("No se pudo escribir telemetría (%s)", type(exc).__name__)
                    self._warned = True


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class _Finish(Exception):
    """Desenrolla el ciclo hacia un estado terminal."""

    def __init__(self, state: RunnerState, reason: str):
        super().__init__(reason)
        self.state, self.reason = state, reason


@dataclass(frozen=True)
class _Plan:
    """Acción concreta preparada (aún sin enviar)."""

    decision: Decision
    kind: str  # 'drive' | 'servo' | 'enable'
    pattern: str | None
    ms: int | None
    servo: ServoIntent | None
    target: "_Target | None"
    fuzzy: FuzzyOutput | None


@dataclass
class _Target:
    key: tuple  # ('track', id) | ('marker', id)
    ex: float
    size_norm: float
    proximity: float | None


class AutonomyRunner:
    """Un hilo, cancelable. Ver el docstring del módulo y
    ``docs/AUTONOMIA_RUNNER.md``. Se ejecuta una sola vez: un Runner terminal
    no se reanuda (I5/I6)."""

    def __init__(
        self,
        *,
        settings: RunnerSettings,
        decide: DecidePort,
        fuzzy: FuzzyPort,
        observation: ObservationPort,
        pulse_table,
        motion: MotionPort | None = None,
        gate: GateFn | None = None,
        session_ok: Callable[[], bool] | None = None,
        report_activity: Callable[[], None] | None = None,
        proposals: ProposalBox | None = None,
        telemetry: Callable[[CycleRecord], None] | None = None,
    ):
        if settings.mode not in AUTONOMY_MODES or settings.mode == "off":
            raise ValueError("El Runner no se crea en modo 'off'")
        if not callable(decide) or not callable(fuzzy):
            raise TypeError("decide y fuzzy deben ser invocables (puertos inyectados)")
        self.settings = settings
        self.mode = settings.mode
        self._decide = decide
        self._fuzzy = fuzzy
        self._pulse_table = pulse_table
        self._telemetry = telemetry
        if motion is None or gate is None or session_ok is None:
            raise ValueError("Modo con movimiento: requiere MotionPort, compuertas y sesión")
        if self.mode == "propuesta" and proposals is None:
            raise ValueError("Modo propuesta: requiere buzón de propuestas")
        self._observation = observation
        self._motion = motion
        self._gate = gate
        self._session_ok = session_ok
        self._report = report_activity
        self.proposals = proposals
        self._cancel = threading.Event()
        self._cancel_reason = "cancelado"
        self._lock = threading.Lock()
        self._thread = None
        self.state = RunnerState.CREADO
        self.finish_reason = None
        self.notes = []  # notas del Runner (sombra: "habria_abortado:…")
        self.last_activity = 0.0
        # Estado del ciclo
        self._started_at = 0.0
        self._scope = None
        self._last_frame_id = -1
        self._cycle = 0
        self._stage = BehaviorStage.INACTIVO
        self._pending_outcome = None
        self._last_motion = None
        self._last_target_key = None
        self._stage_pulses = {}
        self._stage_ms = {}
        self._lost = 0
        self._rejections = 0
        self._no_effect = 0
        self._servo_ref = {}
        self.submissions = 0

    # -- ciclo de vida -------------------------------------------------------

    def start(self):
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("Un Runner se ejecuta una sola vez; cree otro")
            self._thread = threading.Thread(target=self._run, name="runner-autonomia", daemon=True)
            self.state = RunnerState.EJECUTANDO
            self._activity()
            self._thread.start()
        return self

    def cancel(self, reason="cancelado"):
        self._cancel_reason = reason
        self._cancel.set()

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def snapshot(self) -> dict:
        return {
            "mode": self.mode,
            "state": self.state.value,
            "stage": self._stage.value,
            "finish_reason": self.finish_reason,
            "cycle": self._cycle,
            "submissions": self.submissions,
            "stage_pulses": {k.value: v for k, v in self._stage_pulses.items()},
            "stage_ms": {k.value: v for k, v in self._stage_ms.items()},
            "notes": tuple(self.notes),
            "pending_proposal": self.proposals.pending() if self.proposals else None,
        }

    # -- utilidades ----------------------------------------------------------

    def _now(self) -> float:
        return float(self._observation.now())

    def _activity(self):
        self.last_activity = time.monotonic()
        if self._report is not None:
            try:
                self._report()
            except Exception:
                pass  # sin informe ⇒ el lease caduca: falla segura

    def _check(self):
        if self._cancel.is_set():
            raise _Finish(RunnerState.CANCELADO, self._cancel_reason)
        if self._session_ok is not None:
            try:
                ok = self._session_ok()
            except Exception:
                ok = False
            if not ok:
                raise _Finish(RunnerState.ABORTADO, "sesion_perdida_o_stop")
        if self._now() - self._started_at > self.settings.cycle_timeout_s:
            raise _Finish(RunnerState.ABORTADO, "tiempo_de_ciclo_agotado")

    def _pause(self, seconds):
        """Espera cancelable que informa actividad cada ≤ 100 ms."""
        end = time.monotonic() + max(0.0, seconds)
        while True:
            self._check()
            self._activity()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            self._cancel.wait(min(WAIT_SLICE_S, remaining))

    def _abort(self, reason):
        raise _Finish(RunnerState.ABORTADO, reason)

    def _latest(self):
        try:
            percept = self._observation.latest_percept()
        except Exception as exc:
            self._abort(f"fallo_de_observacion:{type(exc).__name__}")
        if percept is not None and not isinstance(percept, Percept):
            self._abort("percepcion_invalida")
        if percept is not None:
            self._check_scope(percept)
        return percept

    def _check_scope(self, percept):
        """I6: el ámbito (generación, revisión visual, procedencia) queda fijado
        con el primer fotograma; cualquier cambio aborta y nunca se reanuda."""
        scope = percept.identity.scope
        if self._scope is None:
            return
        if scope[0] != self._scope[0]:
            self._abort("cambio_de_generacion")
        if scope[1] != self._scope[1]:
            self._abort("cambio_de_revision_visual")
        if scope[2] != self._scope[2]:
            self._abort("cambio_de_procedencia")

    def _fresh(self, percept, now) -> bool:
        return percept.identity.age(now) <= self.settings.max_percept_age_s

    def _next_percept(self):
        """Fotograma nuevo (``frame_id`` mayor) y fresco. Cada intervalo de
        ``max_percept_age_s`` sin uno cuenta como fotograma perdido."""
        lost_deadline = time.monotonic() + self.settings.max_percept_age_s
        while True:
            self._check()
            self._activity()
            percept = self._latest()
            now = self._now()
            if (
                percept is not None
                and percept.identity.frame_id > self._last_frame_id
                and self._fresh(percept, now)
            ):
                if self._scope is None:
                    self._bind_scope(percept)
                self._last_frame_id = percept.identity.frame_id
                return percept, now
            if time.monotonic() >= lost_deadline:
                self._lost_frame("percepcion_perdida")
                lost_deadline = time.monotonic() + self.settings.max_percept_age_s
            self._cancel.wait(WAIT_SLICE_S)

    def _bind_scope(self, percept):
        provenance = percept.identity.provenance
        if self.mode in MOTION_MODES and provenance != "camara_real":
            self._abort("procedencia_no_admitida_con_robot_real")
        if provenance == "fixture_prueba" and self.mode in ("propuesta", "hardware"):
            self._abort("procedencia_fixture_no_admitida")
        self._scope = percept.identity.scope

    def _lost_frame(self, reason):
        self._lost += 1
        if self._lost >= self.settings.max_lost_frames:
            self._abort(reason)

    def _target(self, percept, decision) -> _Target | None:
        key = (
            ("track", decision.track_id)
            if decision.track_id is not None
            else ("marker", decision.marker_id)
        )
        return self._find(percept, key)

    def _find(self, percept, key) -> _Target | None:
        """Reasociación explícita del objetivo por su clave (track o marcador)."""
        kind, ident = key
        if kind == "track":
            t = percept.target(ident)
            if t is None:
                return None
            return _Target(key, t.ex, t.size_norm, self._proximity(t.size_norm))
        marker = next((m for m in percept.markers if m.id == ident and m.valid), None)
        if marker is None:
            return None
        # M6 (E1): proximidad del marcador solo con su rango configurado; si no, None.
        return _Target(key, marker.ex, marker.size_norm, self._marker_proximity(marker.size_norm))

    def _proximity(self, size_norm):
        """Proximidad [0, 1] SOLO con geometría de agarre configurada; si no,
        ``None`` (desconocida). Nunca se inventa."""
        far, grip = self.settings.size_norm_far, self.settings.size_norm_grip
        if far is None or grip is None or grip <= far:
            return None
        return min(1.0, max(0.0, (size_norm - far) / (grip - far)))

    def _marker_proximity(self, size_norm):
        """M6 (E1): ``clamp((size_norm − far) / (deposit − far), 0, 1)`` con
        ``heuristic.marker_size_norm_far`` y ``heuristic.marker_size_norm_deposit``.
        Cualquiera nulo o ``far ≥ deposit`` ⇒ ``None`` (desconocida, sin calibrar):
        la difusa responde ``sin_datos`` y no hay movimiento hacia el marcador."""
        far = self.settings.marker_size_norm_far
        deposit = self.settings.marker_size_norm_deposit
        if far is None or deposit is None or far >= deposit:
            return None
        return min(1.0, max(0.0, (size_norm - far) / (deposit - far)))

    def _record(self, started, decision=None, fuzzy=None, outcome=None, notes=(), stage=None):
        if self._telemetry is None or self._scope is None:
            return
        try:
            record = CycleRecord(
                mode=self.mode,
                provenance=self._scope[2],
                stage=stage or (decision.stage if decision is not None else self._stage),
                cycle=self._cycle,
                started_at=max(0.0, started),
                finished_at=max(started, self._now()),
                decision=decision,
                fuzzy=fuzzy,
                outcome=outcome,
                notes=tuple(notes),
            )
            self._telemetry(record)
        except Exception as exc:  # la telemetría nunca bloquea ni aborta
            log.warning("Registro de ciclo omitido (%s)", type(exc).__name__)

    def _not_executed(self, decision, reason, now):
        hook = getattr(self._decide, "on_not_executed", None)
        if hook is None:
            return
        try:
            hook(decision, reason, now)
        except Exception as exc:
            self._abort(f"excepcion_en_decide:{type(exc).__name__}")

    # -- hilo ----------------------------------------------------------------

    def _run(self):
        try:
            self._started_at = self._now()
            while True:
                self._cycle_once()
        except _Finish as finish:
            self._finish(finish.state, finish.reason)
        except Exception as exc:  # defensa: cualquier fallo interno aborta
            log.error("Fallo interno del Runner (%s)", type(exc).__name__)
            self._finish(RunnerState.ABORTADO, f"fallo_interno:{type(exc).__name__}")

    def _finish(self, state, reason):
        # El estado terminal se publica al FINAL: hasta que el STOP propio se
        # haya solicitado, el Controller sigue viendo este Runner como activo.
        if self.proposals is not None:
            self.proposals.clear()
        if self._motion is not None:
            # Toda terminación detiene SU sesión (el puerto ignora una ajena).
            try:
                self._motion.stop(f"Runner autónomo {state.value}: {reason}")
            except Exception as exc:
                log.error("STOP del Runner falló (%s)", type(exc).__name__)
        try:
            now = self._now()
        except Exception:
            now = self._started_at
        stage = BehaviorStage.ABORTADO if state is RunnerState.ABORTADO else (
            BehaviorStage.COMPLETADO if state is RunnerState.COMPLETADO else self._stage
        )
        self._record(now, stage=stage, notes=(f"{state.value}:{reason}",) + tuple(self.notes))
        self.finish_reason = reason
        self.state = state
        log.info("Runner %s: %s", state.value, reason)

    def _cycle_once(self):
        percept, now = self._next_percept()
        started = now
        outcome_in, self._pending_outcome = self._pending_outcome, None
        try:
            decision = self._decide(percept, outcome_in, now)
        except Exception as exc:
            self._abort(f"excepcion_en_decide:{type(exc).__name__}")
        if not isinstance(decision, Decision):
            self._abort("decision_invalida")
        self._cycle += 1
        self._stage = decision.stage
        kind = decision.kind
        if kind is ActionKind.ABORT:
            self._record(started, decision)
            self._abort(f"heuristica:{decision.abort_reason}")
        if kind is ActionKind.DONE:
            self._record(started, decision)
            raise _Finish(RunnerState.COMPLETADO, "heuristica_completada")
        if kind is ActionKind.WAIT:
            self._record(started, decision)
            return
        self._actuate(percept, decision, started)

    # -- actuación: preparar → (aprobar) → ejecutar ---------------------------

    def _actuate(self, percept, decision, started):
        """Prepara la acción concreta de ``decision``; en «Paso a paso» la propone
        (y, si la operadora la rechaza, sus alternativas en orden); la ejecuta."""
        plan = self._prepare(percept, decision, started, primary=True)
        if plan is None:
            return
        if self.mode == "propuesta":
            percept, plan = self._approve(percept, decision, plan, started)
            if plan is None:
                return
        self._execute(percept, plan, started)

    def _prepare(self, percept, decision, started, primary):
        if decision.kind is ActionKind.MOVE:
            return self._prepare_move(percept, decision, started, primary)
        if decision.kind is ActionKind.PULSE:
            return self._prepare_pulse(decision)
        return self._prepare_servo(decision)

    def _execute(self, percept, plan, started):
        if plan.kind == "drive" and plan.decision.kind is ActionKind.MOVE:
            self._execute_move(percept, plan, started)
        elif plan.kind == "drive":
            self._execute_pulse(percept, plan, started)
        else:
            self._execute_servo(percept, plan, started)

    # -- movimiento ----------------------------------------------------------

    def _prepare_move(self, percept, decision, started, primary):
        """Objetivo + difusa + validación + presupuesto. ``None`` si no hay pulso.

        Para la decisión principal, un objetivo ausente o una difusa que no mueve
        se registran e informan a la heurística (como siempre). Para una
        alternativa simplemente no se propone."""
        target = self._target(percept, decision)
        if target is None:
            if primary:
                self._record(started, decision, notes=("objetivo_ausente_en_percepcion",))
                self._not_executed(decision, "objetivo_ausente_en_percepcion", started)
                self._lost_frame("objetivo_perdido_repetidamente")
            return None
        if primary:
            self._lost = 0
            if target.key != self._last_target_key:
                self._last_motion = None  # la histéresis no se arrastra entre objetivos
                self._last_target_key = target.key
            last = self._last_motion
        else:
            last = self._last_motion if target.key == self._last_target_key else None
        usable = self._pulse_table.usable_patterns() if self._pulse_table is not None else ()
        try:
            fuzzy_input = FuzzyInput(
                profile=decision.profile,
                ex=target.ex,
                proximity=target.proximity,
                caps=decision.caps,
                min_effective_ms={p: self._pulse_table.min_effective_ms(p) for p in usable},
                last=last,
            )
        except (TypeError, ValueError):
            self._abort("entrada_difusa_invalida")
        try:
            out = self._fuzzy(fuzzy_input)
        except Exception as exc:
            self._abort(f"excepcion_en_difusa:{type(exc).__name__}")
        if not isinstance(out, FuzzyOutput):
            self._abort("salida_difusa_invalida")
        if out.status != "mover":
            # zona_muerta / en_rango / precision_insuficiente / sin_datos ⇒ no se mueve.
            if primary:
                self._record(started, decision, out, notes=(f"difusa:{out.status}",))
                self._not_executed(decision, f"difusa:{out.status}", self._now())
            return None
        pattern, ms = out.motion.pattern, out.motion.ms
        self._validate_motion(decision, pattern, ms, usable)
        self._check_budget(decision.stage, ms)
        return _Plan(decision, "drive", pattern, ms, None, target, out)

    def _execute_move(self, percept, plan, started):
        s = self.settings
        decision, out, pattern, ms = plan.decision, plan.fuzzy, plan.pattern, plan.ms
        target = plan.target
        if target.key != self._last_target_key:  # alternativa aprobada con otro objetivo
            self._last_motion = None
            self._last_target_key = target.key
        note = self._presend(percept)
        before = (percept, target)
        submitted_at = self._now()
        self._count(decision.stage, ms)
        future = self._motion.submit_drive(pattern, ms)
        ack, error = self._await_ack(future)
        notes = (UNCALIBRATED_FEEDBACK_NOTE,) if note else ()
        if error is not None:
            outcome = self._failed_outcome(
                "drive", error, submitted_at, notes, pattern=pattern, ms=ms
            )
            self._after_failure(started, decision, out, outcome, error)
            return
        self._rejections = 0
        outcome, observed = self._observe_drive(before, pattern, ms, submitted_at, ack, notes)
        self._deliver(started, decision, out, outcome)
        if outcome.status == "timeout":
            self._abort("sin_retroalimentacion_visual_valida")
        if outcome.status in ("video_congelado", "frame_invalido"):
            self._abort(outcome.status)
        ex_after = None
        prox_after = None
        if observed is not None and observed[1] is not None:
            ex_after, prox_after = observed[1].ex, observed[1].proximity
            # El fotograma observado puede reutilizarse para la siguiente decisión.
            self._last_frame_id = observed[0].identity.frame_id - 1
        self._last_motion = LastMotion(
            pattern, ms, target.ex, ex_after, target.proximity, prox_after
        )
        if outcome.status == "sin_efecto":
            self._no_effect += 1
            if self._no_effect >= s.max_no_effect:
                self._abort("sin_efecto_repetido")
        else:
            self._no_effect = 0

    def _validate_motion(self, decision, pattern, ms, usable):
        """La salida difusa debe respetar el contrato; si no, aborto (nunca se
        recorta ni se corrige en silencio)."""
        s = self.settings
        caps = decision.caps
        if (
            pattern not in CORE_PATTERNS
            or pattern not in s.patterns
            or pattern not in caps.allowed_patterns
            or pattern not in usable
        ):
            self._abort("patron_no_permitido")
        if pattern in AUTONOMOUS_FORBIDDEN_PATTERNS:
            # M10: los laterales (asimétricos, con deriva y giro medidos) no se usan en
            # automático; quedan solo para el modo manual. Defensa en profundidad: la
            # configuración ya los retira de los perfiles de la heurística.
            self._abort("patron_lateral_prohibido_en_automatico")
        minimum = self._pulse_table.min_effective_ms(pattern)
        if (
            ms > caps.max_ms
            or ms > s.max_pulse_ms
            or ms < max(PULSE_MS_MIN, s.pulse_min_ms)
            or minimum is None
            or ms < minimum
        ):
            self._abort("duracion_fuera_de_tope")

    # -- pulso fijo (contrato v2) ---------------------------------------------

    def _validate_pulse(self, decision, pattern, ms):
        """Defensa en profundidad del pulso fijo: nunca se recorta ni se corrige."""
        s = self.settings
        if pattern in AUTONOMOUS_FORBIDDEN_PATTERNS:
            self._abort("patron_lateral_prohibido_en_automatico")
        table = self._pulse_table
        if (
            pattern not in PULSE_PATTERNS
            or pattern not in s.patterns
            or pattern not in decision.caps.allowed_patterns
            or table is None
            or pattern not in table.usable_patterns()
        ):
            self._abort("patron_no_permitido")
        minimum = table.min_effective_ms(pattern)
        if (
            type(ms) is not int
            or ms > decision.caps.max_ms
            or ms > s.max_pulse_ms
            or ms < max(PULSE_MS_MIN, s.pulse_min_ms)
            or minimum is None
            or ms < minimum
        ):
            self._abort("duracion_fuera_de_tope")
        if table.predict(pattern, ms) is None:
            # Fuera de los puntos medidos: nunca se extrapola.
            self._abort("pulso_fuera_del_rango_medido")

    def _prepare_pulse(self, decision):
        pattern, ms = decision.motion.pattern, decision.motion.ms
        self._validate_pulse(decision, pattern, ms)
        self._check_budget(decision.stage, ms)
        return _Plan(decision, "drive", pattern, ms, None, None, None)

    def _execute_pulse(self, percept, plan, started):
        decision, pattern, ms = plan.decision, plan.pattern, plan.ms
        note = self._presend(percept)
        submitted_at = self._now()
        self._count(decision.stage, ms)
        future = self._motion.submit_drive(pattern, ms)
        ack, error = self._await_ack(future)
        notes = ((UNCALIBRATED_FEEDBACK_NOTE,) if note else ()) + (NOTE_FIXED_PULSE,)
        if error is not None:
            outcome = self._failed_outcome(
                "drive", error, submitted_at, notes, pattern=pattern, ms=ms
            )
            self._after_failure(started, decision, None, outcome, error)
            return
        self._rejections = 0
        outcome = self._observe_pulse(percept, pattern, ms, submitted_at, notes)
        self._deliver(started, decision, None, outcome)
        if outcome.status == "timeout":
            self._abort("sin_retroalimentacion_visual_valida")
        if outcome.status in ("video_congelado", "frame_invalido"):
            self._abort(outcome.status)
        # Tras un pulso fijo la histéresis de la difusa no se arrastra.
        self._last_motion = None
        self._last_target_key = None
        # El fotograma observado puede reutilizarse para la siguiente decisión.
        self._last_frame_id = outcome.observed.frame_id - 1

    def _observe_pulse(self, percept0, pattern, ms, submitted_at, notes):
        """Evidencia temporal tras un pulso fijo: dos fotogramas válidos (mismo
        ámbito, no congelados, frescos) recibidos después de ACK + duración +
        asentamiento + latencia. Sin ellos ⇒ timeout (y aborto)."""
        s = self.settings
        ack_at = max(submitted_at, self._now())
        threshold = ack_at + (ms + s.settle_ms + s.camera_latency_ms) / 1000.0
        deadline = threshold + OBSERVATION_TIMEOUT_S
        scope = percept0.identity.scope
        last_id = percept0.identity.frame_id
        previous_digest = percept0.identity.content_digest
        identical = 1
        valid_frames = 0

        def outcome(status, evidence, observed=None):
            return ActuationOutcome(
                kind="drive", accepted=True, status=status, evidence=evidence,
                pattern=pattern, ms=ms, servo=None, submitted_at=submitted_at,
                ack_at=ack_at, observed=observed, ex_delta=None, proximity_delta=None,
                notes=tuple(notes),
            )

        while True:
            self._check()
            self._activity()
            if self._now() > deadline:
                return outcome("timeout", "solo_tiempo")
            p = self._latest()
            if p is None or p.identity.frame_id <= last_id:
                self._cancel.wait(WAIT_SLICE_S)
                continue
            last_id = p.identity.frame_id
            ident = p.identity
            if ident.scope != scope or ident.content_digest is None:
                return outcome("frame_invalido", "ninguna")
            if ident.content_digest == previous_digest:
                identical += 1
                if identical >= s.frozen_frames:
                    return outcome("video_congelado", "ninguna")
                continue
            identical = 1
            previous_digest = ident.content_digest
            if ident.received_at < threshold or not self._fresh(p, self._now()):
                valid_frames = 0
                continue
            valid_frames += 1
            if valid_frames >= 2:
                # Evidencia de TIEMPO con fotograma posterior: no prueba el efecto.
                return outcome("ok", "solo_tiempo", ident)

    def _check_budget(self, stage, ms):
        s = self.settings
        if self._stage_pulses.get(stage, 0) + 1 > s.max_pulses_per_stage:
            self._abort("presupuesto_de_pulsos_agotado")
        if self._stage_ms.get(stage, 0) + (ms or 0) > s.max_ms_per_stage:
            self._abort("presupuesto_de_ms_agotado")

    def _count(self, stage, ms):
        self._stage_pulses[stage] = self._stage_pulses.get(stage, 0) + 1
        self._stage_ms[stage] = self._stage_ms.get(stage, 0) + (ms or 0)
        self.submissions += 1

    def _presend(self, percept) -> bool:
        """Revalidación inmediatamente antes de enviar: sesión propia, STOP,
        compuertas reevaluadas y frescura/ámbito de la percepción (I1).
        Devuelve si debe añadirse la nota de retroalimentación no calibrada."""
        self._check()
        latest = self._latest()  # aborta si cambió el ámbito
        now = self._now()
        if latest is None or not self._fresh(percept, now):
            self._abort("percepcion_obsoleta_al_enviar")
        facts = {
            "video_fresco_camara_real": percept.identity.provenance == "camara_real"
            and self._fresh(percept, now),
        }
        if self.mode == "propuesta":
            facts["confirmacion_ui"] = True  # aprobación humana recién consumida
        try:
            report = self._gate(facts)
        except Exception as exc:
            self._abort(f"compuertas_no_evaluables:{type(exc).__name__}")
        if not isinstance(report, GateReport):
            self._abort("compuertas_no_evaluables")
        if not report.allowed:
            self._abort("compuertas_bloqueadas:" + ",".join(report.blockers))
        return needs_uncalibrated_note(report) or not self.settings.feedback_calibrated

    def _await_ack(self, future):
        """Espera el ACK sin reintentos. (resultado, None) o (None, error)."""
        deadline = time.monotonic() + ACK_TIMEOUT_S
        while True:
            try:
                return future.result(timeout=WAIT_SLICE_S), None
            except FutureTimeout:
                pass
            except CancelledError:
                return None, "cancelada"
            except Exception as exc:
                return None, exc
            self._activity()
            if self._cancel.is_set():
                future.cancel()
                return None, "cancelada"
            if time.monotonic() >= deadline:
                future.cancel()
                return None, "timeout"

    def _failed_outcome(self, kind, error, submitted_at, notes, pattern=None, ms=None, servo=None):
        if error == "timeout":
            status = "timeout"
        elif error == "cancelada":
            status = "cancelada"
        else:
            status = "rechazada"
        detail = error if isinstance(error, str) else getattr(error, "error", type(error).__name__)
        return ActuationOutcome(
            kind=kind,
            accepted=False,
            status=status,
            evidence="ninguna",
            pattern=pattern,
            ms=ms,
            servo=servo,
            submitted_at=submitted_at,
            ack_at=None,
            observed=None,
            ex_delta=None,
            proximity_delta=None,
            notes=tuple(notes) + (f"motivo:{str(detail)[:60]}",),
        )

    def _after_failure(self, started, decision, fuzzy, outcome, error):
        """Sin reenvío. Timeout/cancelación ⇒ aborto; pérdida de sesión ⇒
        aborto; rechazo del firmware ⇒ contador (2 consecutivos abortan)."""
        self._deliver(started, decision, fuzzy, outcome)
        # Cancelación del operador ⇒ CANCELADO; sesión perdida (STOP, enlace)
        # ⇒ aborto terminal. Se evalúa antes que el estado de la orden.
        self._check()
        if outcome.status in ("timeout", "cancelada"):
            self._abort(f"orden_{outcome.status}")
        self._rejections += 1
        if isinstance(error, PermissionError):
            self._abort("orden_rechazada_por_seguridad")
        if self._rejections >= self.settings.max_consecutive_rejections:
            self._abort("rechazos_consecutivos")

    def _deliver(self, started, decision, fuzzy, outcome):
        """El resultado se entrega a la heurística una sola vez (I2)."""
        self._pending_outcome = outcome
        self._record(started, decision, fuzzy, outcome)

    # -- retroalimentación visual (plan v2 §3.5) ----------------------------

    def _observe_drive(self, before, pattern, ms, submitted_at, ack, notes):
        s = self.settings
        percept0, target0 = before
        ack_at = max(submitted_at, self._now())
        # 1. Tiempo: ACK + duración + asentamiento + latencia de cámara.
        threshold = ack_at + (ms + s.settle_ms + s.camera_latency_ms) / 1000.0
        deadline = threshold + OBSERVATION_TIMEOUT_S
        scope = percept0.identity.scope
        last_id = percept0.identity.frame_id
        previous_digest = percept0.identity.content_digest
        identical = 1
        candidate = None
        base_notes = tuple(notes)

        def outcome(status, evidence, observed=None, target=None):
            ex_delta = prox_delta = None
            extra = ()
            if target is not None:
                ex_delta = max(-4.0, min(4.0, target.ex - target0.ex))
                if target.proximity is not None and target0.proximity is not None:
                    prox_delta = max(-1.0, min(1.0, target.proximity - target0.proximity))
                extra = (NOTE_VISUAL_ESTIMATE,)
            return ActuationOutcome(
                kind="drive",
                accepted=True,
                status=status,
                evidence=evidence,
                pattern=pattern,
                ms=ms,
                servo=None,
                submitted_at=submitted_at,
                ack_at=ack_at,
                observed=observed,
                ex_delta=ex_delta,
                proximity_delta=prox_delta,
                notes=base_notes + extra,
            )

        while True:
            self._check()
            self._activity()
            if self._now() > deadline:
                return outcome("timeout", "solo_tiempo"), None
            p = self._latest()  # 2. Identidad: un cambio de ámbito aborta aquí
            if p is None or p.identity.frame_id <= last_id:
                self._cancel.wait(WAIT_SLICE_S)
                continue
            last_id = p.identity.frame_id
            ident = p.identity
            if ident.scope != scope:
                return outcome("frame_invalido", "ninguna"), None
            # 3. No congelado: hace falta un resumen de contenido.
            if ident.content_digest is None:
                return outcome("frame_invalido", "ninguna"), None
            if ident.content_digest == previous_digest:
                identical += 1
                if identical >= s.frozen_frames:
                    return outcome("video_congelado", "ninguna"), None
                continue
            identical = 1
            previous_digest = ident.content_digest
            now = self._now()
            if ident.received_at < threshold or not self._fresh(p, now):
                candidate = None  # anterior al asentamiento o atrasado: no cuenta
                continue
            target = self._find(p, target0.key)
            if target is None:
                return outcome("objetivo_perdido", "visual", ident), (p, None)
            # 4. Reposo visual: dos fotogramas válidos consecutivos quietos.
            if candidate is not None:
                moved = max(
                    abs(target.ex - candidate.ex), abs(target.size_norm - candidate.size_norm)
                )
                if moved < s.rest_epsilon:
                    status = self._classify(target0, target)
                    return outcome(status, "visual", ident, target), (p, target)
            candidate = target

    def _classify(self, before, after):
        eps = self.settings.rest_epsilon
        if abs(after.ex - before.ex) < eps and abs(after.size_norm - before.size_norm) < eps:
            return "sin_efecto"  # ACK sin desplazamiento visible
        if before.ex * after.ex < 0 and abs(after.ex) >= eps:
            return "sobrepaso"  # el error horizontal cambió de signo
        return "ok"

    # -- servos (sin retroalimentación de posición) --------------------------

    def _prepare_servo(self, decision):
        intent = decision.servo
        spec = self.settings.servos.get(intent.name)
        kind = "enable" if decision.kind is ActionKind.ENABLE_SERVO else "servo"
        if spec is None:
            self._abort("servo_desconocido")
        if kind == "servo" and not spec["min"] <= intent.degrees <= spec["max"]:
            # El rango calibrado lo valida el Runner; nunca se recorta.
            self._abort("angulo_fuera_de_limites")
        self._check_budget(decision.stage, 0)
        return _Plan(decision, kind, None, None, intent, None, None)

    def _execute_servo(self, percept, plan, started):
        decision, intent, kind = plan.decision, plan.servo, plan.kind
        spec = self.settings.servos[intent.name]
        note = self._presend(percept)
        notes = [NOTE_NO_POSITION, NOTE_ANGLE_NOT_MEASURED]
        if intent.name == "garra":
            notes.append(NOTE_GRIP_NOT_CONFIRMED)
        if note:
            notes.insert(0, UNCALIBRATED_FEEDBACK_NOTE)
        settle = SERVO_ENABLE_SETTLE_S
        if kind == "servo":
            reference = self._servo_ref.get(intent.name)
            if reference is None:
                # Sin referencia aceptada: peor caso sobre todo el rango.
                delta = spec["max"] - spec["min"]
                notes.append(NOTE_WORST_CASE_SETTLE)
            else:
                delta = abs(intent.degrees - reference)
            steps = math.ceil(delta / SERVO_STEP_DEG)
            settle = steps * SERVO_STEP_S + SERVO_FINAL_SETTLE_S
        submitted_at = self._now()
        self._count(decision.stage, 0)
        future = (
            self._motion.enable_servo(intent.name)
            if kind == "enable"
            else self._motion.submit_servo(intent.name, intent.degrees)
        )
        ack, error = self._await_ack(future)
        if error is not None:
            outcome = self._failed_outcome(kind, error, submitted_at, notes, servo=intent)
            self._after_failure(started, decision, None, outcome, error)
            return
        self._rejections = 0
        ack_at = max(submitted_at, self._now())
        if kind == "servo":
            self._servo_ref[intent.name] = intent.degrees  # objetivo aceptado, no medido
        # Asentamiento lógico del firmware: solo tiempo, nunca posición.
        self._pause(settle + SERVO_MARGIN_S)
        outcome = ActuationOutcome(
            kind=kind,
            accepted=True,
            status="ok",
            evidence="solo_tiempo",
            pattern=None,
            ms=None,
            servo=intent,
            submitted_at=submitted_at,
            ack_at=ack_at,
            observed=None,
            ex_delta=None,
            proximity_delta=None,
            notes=tuple(notes),
        )
        self._deliver(started, decision, None, outcome)

    # -- propuesta («Paso a paso») ---------------------------------------------

    def _approve(self, percept, decision, plan, started):
        """Propone la principal y, tras cada rechazo, la siguiente alternativa
        preparable. Devuelve ``(fotograma revalidado, plan aprobado)`` o
        ``(None, None)``. Rechazar o caducar NUNCA aborta ni cuenta como fallo
        de movimiento: se informa como no ejecutada y la heurística vuelve a
        decidir con una imagen nueva. La aprobación es de un solo uso."""
        hook = getattr(self._decide, "on_alternative", None)
        alternatives = tuple(decision.alternatives) if hook is not None else ()
        total = 1 + len(alternatives)
        index, current, shown = 0, plan, percept
        while True:
            verdict, proposal = self._propose(shown, current, index, total)
            if verdict == "aprobada":
                break
            if verdict == "caducada":
                self._not_executed(decision, "propuesta_caducada", self._now())
                self._record(started, decision, notes=("propuesta_no_ejecutada",
                                                       "propuesta_caducada"))
                return None, None
            # Rechazada: siguiente alternativa preparable (con la imagen más reciente).
            current = None
            while index + 1 < total and current is None:
                index += 1
                latest = self._latest()
                if latest is not None and self._fresh(latest, self._now()):
                    shown = latest
                current = self._prepare(shown, alternatives[index - 1], started, primary=False)
            if current is None:
                self._not_executed(decision, "propuesta_rechazada", self._now())
                self._record(started, decision, notes=("propuesta_no_ejecutada",
                                                       "propuesta_rechazada"))
                return None, None
        latest = self._revalidate(current, proposal)
        if latest is None:
            self._not_executed(decision, "propuesta_invalidada_por_revalidacion", self._now())
            self._record(started, decision, notes=("propuesta_no_ejecutada",))
            return None, None
        if index > 0:
            try:
                adopted = hook(current.decision, self._now())
            except Exception as exc:
                self._abort(f"excepcion_en_decide:{type(exc).__name__}")
            if adopted is False:
                self._abort("alternativa_no_reconocida_por_la_heuristica")
        if current.target is not None:
            found = self._target(latest, current.decision)
            current = _Plan(current.decision, current.kind, current.pattern, current.ms,
                            current.servo, found, current.fuzzy)
        return latest, current

    def _propose(self, percept, plan, index, total):
        """Publica UNA propuesta y espera la decisión humana (latido y actividad
        siguen; STOP/cancelación la cortan al instante)."""
        s = self.settings
        now = self._now()
        proposal = Proposal(
            id=secrets.token_hex(12),
            created_at=now,
            expires_at=now + s.approval_ttl_s,
            stage=plan.decision.stage,
            kind=plan.kind,
            pattern=plan.pattern,
            ms=plan.ms,
            servo=plan.servo,
            reason=plan.decision.reason,
            frame_id=percept.identity.frame_id,
            index=index,
            total=total,
        )
        self.proposals.publish(proposal)
        self.state = RunnerState.ESPERANDO_APROBACION
        try:
            while True:
                self._check()
                self._activity()
                verdict = self.proposals.take(proposal.id)
                if verdict != "pendiente":
                    return verdict, proposal
                self._cancel.wait(WAIT_SLICE_S)
        finally:
            self.proposals.clear()
            if self.state is RunnerState.ESPERANDO_APROBACION:
                self.state = RunnerState.EJECUTANDO

    def _revalidate(self, plan, proposal):
        """Tras aprobar, la escena debe seguir igual (fotograma fresco no anterior
        a la propuesta y, si hay objetivo, en la misma posición). ``None`` si no."""
        s = self.settings
        latest = self._latest()
        now = self._now()
        valid = (
            latest is not None
            and self._fresh(latest, now)
            and latest.identity.frame_id >= proposal.frame_id
        )
        target = plan.target
        if valid and target is not None:
            current = self._target(latest, plan.decision)
            valid = (
                current is not None
                and abs(current.ex - target.ex) < s.rest_epsilon
                and abs(current.size_norm - target.size_norm) < s.rest_epsilon
            )
        if not valid:
            return None
        self._last_frame_id = max(self._last_frame_id, latest.identity.frame_id)
        return latest
