"""Comportamiento físico acordado con la operadora (módulo M24b, Anexo A).

``BehaviorMachine`` es el ``DecidePort`` del Runner (M5) para la aplicación
física: ``__call__(percept, last_outcome, now) -> Decision``. Es **pura**: no hace
E/S, no lee el reloj (usa ``now`` y los instantes de los contratos), no usa
``random`` y no recibe el despachador. Se envuelve con ``ArmSequencer`` (M10),
que sigue siendo el único dueño de la base del brazo.

Ciclo (``docs/app_fisica/COMPORTAMIENTO_FISICO.md``):

1. **Inicio:** activar la garra y abrirla a 60° (la base a 35° la ordena
   ``ArmSequencer`` antes de que este módulo observe).
2. **Observar:** ``observe_frames`` cuadros nuevos con el robot quieto. Figura
   reconocida (consenso CNN) no descartada ⇒ la más cercana (mayor ``size_norm``,
   desempate menor ``|ex|``). Figura sin confirmar ⇒ hasta 3 ``PULSE adelante``
   cortos; si sigue sin confirmar, se descarta. Nada ⇒ ``PULSE girar_derecha``
   de 45° (interpolación inversa de la tabla medida); 8 giros ⇒ fin ``sin_figuras``.
3. **Acercarse:** difusa (``MOVE``; nunca laterales). La base vuelve a 75° antes
   del perfil ``final`` (``ArmSequencer``).
4. **Agarrar (máx. 3 intentos):** cerrar al ángulo de la forma ⇒ cuadro «antes» ⇒
   ``PULSE atras`` corto ⇒ cuadros «después» ⇒ ``sujeta`` / ``no_sujeta_cerca`` /
   ``no_sujeta_lejos`` (**estimación visual con umbrales sin calibrar**: cerrar la
   garra no confirma agarre). 3 fallos ⇒ abrir, descartar y seguir buscando.
5. **Buscar estación** (base a 35° con la pieza): ArUco de la forma (cubo 0,
   cilindro 1, prisma 2). Sin él ⇒ giro de 45°; 8 giros ⇒ fin
   ``estacion_no_encontrada`` **sin abrir la garra**.
6. **Acercarse a la estación** (difusa, perfil ``marcador``) hasta
   ``marker_size_norm_deposit``.
7. **Soltar:** base a 75° ⇒ abrir 60° ⇒ ``PULSE atras`` corto ⇒ fin ``completado``.

Reglas: un parámetro necesario sin calibrar produce ``WAIT`` con «Falta calibrar:
…» (no aborta). Una orden rechazada por el firmware, sin respuesta o cancelada
termina el ciclo (nunca se reenvía). Rechazos o caducidades de propuestas en
«Paso a paso» no cuentan como fallo: solo liberan la orden y se vuelve a decidir
con una imagen nueva. Las piezas descartadas se recuerdan dentro del ciclo con
una memoria angular ligera (rumbo acumulado por los giros + posición en imagen
+ color + tamaño), porque el ``track_id`` cambia al girar.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field, replace
import math
import threading

from ai import heuristics
from app import motion_policy
from app.contract_adapters import destination_for_shape
from app.contracts import (
    ACTUATION_KINDS,
    PULSE_MS_MIN,
    SHAPES,
    ActionKind,
    ActuationOutcome,
    BehaviorStage,
    Decision,
    MotionCaps,
    MotionRequest,
    Percept,
    ServoIntent,
)

S = BehaviorStage
GRIPPER = "garra"
GRIPPER_OPEN_DEG = 60  # garra abierta (Anexo A)
TERMINAL_RESULTS = ("completado", "sin_figuras", "estacion_no_encontrada", "abortado")
LATERALS = motion_policy.AUTONOMOUS_FORBIDDEN_PATTERNS
VISUAL_NOTE = "estimación visual, no medición física"
_SOLO_FIN = ("modo solo agarre: pieza sujeta según la verificación visual; robot detenido con "
             "la garra cerrada (no se buscan estaciones)")

# ---------------------------------------------------------------------------
# Configuración (sección opcional ``comportamiento`` de autonomy.local.json)
# ---------------------------------------------------------------------------


def default_config() -> dict:
    """Valores iniciales de diseño, **no calibrados** (no son mediciones)."""
    return {
        # Umbrales de la verificación de agarre sin calibrar: en «Paso a paso» la
        # operadora puede corregir la clasificación visual.
        "calibrated": False,
        # M24d · Modo «solo agarre» (demostración): reconocer, acercarse, cerrar,
        # retroceder para verificar y TERMINAR con la pieza sujeta. No exige ni usa
        # las estaciones ArUco. Desactivado por defecto: el ciclo completo no cambia.
        "solo_agarre": False,
        "observe_frames": 3,
        "pending_wait_frames": 8,
        "search_turn_deg": 45.0,
        "max_search_turns": 8,
        "recognition_max_approaches": 3,
        "recognition_pulse_ms": 100,
        "grip_max_attempts": 3,
        "verify_back_ms": 100,
        "verify_frames": 2,
        "verify_size_ratio_tol": 0.12,
        "verify_ex_tol": 0.15,
        "verify_near_ratio": 0.9,
        "release_back_ms": 100,
        "max_discarded_per_cycle": 6,
        "discard_angle_tol_deg": 20.0,
        "discard_angle_tol_no_hfov_deg": 40.0,
        "discard_size_ratio_min": 0.5,
        "discard_size_ratio_max": 2.0,
        "max_wait_frames": 60,
        "outcome_timeout_s": 10.0,
    }


_INT = {
    "observe_frames": (1, 30),
    "pending_wait_frames": (0, 100),
    "max_search_turns": (1, 16),
    "recognition_max_approaches": (0, 10),
    "recognition_pulse_ms": (50, 700),
    "grip_max_attempts": (1, 10),
    "verify_back_ms": (50, 700),
    "verify_frames": (1, 30),
    "release_back_ms": (50, 700),
    "max_discarded_per_cycle": (1, 50),
    "max_wait_frames": (5, 1000),
}
_NUM = {
    "search_turn_deg": (5.0, 90.0),
    "verify_size_ratio_tol": (0.01, 1.0),
    "verify_ex_tol": (0.01, 2.0),
    "verify_near_ratio": (0.1, 2.0),
    "discard_angle_tol_deg": (1.0, 180.0),
    "discard_angle_tol_no_hfov_deg": (1.0, 180.0),
    "discard_size_ratio_min": (0.05, 1.0),
    "discard_size_ratio_max": (1.0, 20.0),
    "outcome_timeout_s": (0.5, 600.0),
}


def validate_config(section) -> dict:
    """Valida la sección ``comportamiento`` (ausente o vacía ⇒ valores por defecto).

    Claves desconocidas, tipos incorrectos o fuera de rango ⇒ ``ValueError``.
    Devuelve una copia completa; nunca corrige en silencio.
    """
    reference = default_config()
    section = {} if section is None else section
    if not isinstance(section, Mapping):
        raise ValueError("comportamiento: se esperaba un objeto")
    unknown = sorted(set(section) - set(reference))
    if unknown:
        raise ValueError(f"comportamiento: claves desconocidas {unknown}")
    c = copy.deepcopy(reference)
    c.update(copy.deepcopy(dict(section)))
    for key in ("calibrated", "solo_agarre"):
        if type(c[key]) is not bool:
            raise ValueError(f"comportamiento.{key}: booleano")
    for key, (low, high) in _INT.items():
        if type(c[key]) is not int or not low <= c[key] <= high:
            raise ValueError(f"comportamiento.{key}: entero entre {low} y {high}")
    for key, (low, high) in _NUM.items():
        value = c[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"comportamiento.{key}: número entre {low} y {high}")
        c[key] = float(value)
    if c["discard_size_ratio_min"] >= c["discard_size_ratio_max"]:
        raise ValueError("comportamiento: discard_size_ratio_min debe ser menor que el máximo")
    return c


# ---------------------------------------------------------------------------
# Tabla de pulsos: duración para un efecto (interpolación inversa, sin extrapolar)
# ---------------------------------------------------------------------------


def ms_for_effect(table, pattern, effect) -> int | None:
    """Duración (ms) cuya media medida es ``effect`` por interpolación lineal
    inversa entre puntos medidos. ``None`` si el patrón no es utilizable, el
    efecto cae fuera de lo medido, queda por debajo del mínimo efectivo o
    ``predict`` no lo cubre. Nunca extrapola."""
    if table is None or pattern not in table.usable_patterns():
        return None
    points = [(p["ms"], p["mean"]) for p in table.to_jsonable()["patterns"][pattern]["points"]]
    ms = None
    for m0, e0 in points:
        if math.isclose(e0, effect, abs_tol=1e-9):
            ms = m0
            break
    if ms is None:
        for (m0, e0), (m1, e1) in zip(points, points[1:]):
            if e1 != e0 and min(e0, e1) <= effect <= max(e0, e1):
                ms = int(round(m0 + (effect - e0) * (m1 - m0) / (e1 - e0)))
                break
    if ms is None or ms < table.min_effective_ms(pattern):
        return None
    return ms if table.predict(pattern, ms) is not None else None


def turn_plan(table, degrees, global_max_ms) -> tuple | None:
    """Pulsos ``girar_derecha`` para girar ``degrees``: uno si cabe en
    ``global_max_ms``; si no, dos de ``degrees/2`` (nunca se sube el tope)."""
    ms = ms_for_effect(table, "girar_derecha", degrees)
    if ms is not None and ms <= global_max_ms:
        return (ms,)
    half = ms_for_effect(table, "girar_derecha", degrees / 2.0)
    if half is not None and half <= global_max_ms:
        return (half, half)
    return None


def heading_delta(table, pattern, ms) -> float:
    """Giro estimado (grados, horario positivo) de un pulso, según la tabla.
    Es una estimación (sin encoders), no una medición del giro real."""
    if table is None or pattern not in ("girar_derecha", "girar_izquierda"):
        return 0.0
    try:
        prediction = table.predict(pattern, ms)
    except (TypeError, ValueError):
        return 0.0
    if prediction is None:
        return 0.0
    return abs(prediction.mean) * (1.0 if pattern == "girar_derecha" else -1.0)


def angle_diff(a, b) -> float:
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


# ---------------------------------------------------------------------------
# Estado (inmutable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Discarded:
    """Pieza descartada en este ciclo (memoria angular ligera, estimada)."""

    heading_deg: float  # rumbo acumulado estimado del robot al descartar
    abs_bearing_deg: float | None  # rumbo + ángulo en imagen (solo con HFOV medido)
    color: str
    size_norm: float
    reason: str
    attempts: int


@dataclass(frozen=True)
class Option:
    """Una acción propuesta y lo que significa cuando termina (``tag``)."""

    decision: Decision
    tag: str
    data: tuple = ()  # pares (clave, valor) inmutables

    def get(self, key, default=None):
        return dict(self.data).get(key, default)


@dataclass(frozen=True)
class Pending:
    option: Option
    issued_at: float

    @property
    def kind(self) -> str:
        k = self.option.decision.kind
        if k in (ActionKind.MOVE, ActionKind.PULSE):
            return "drive"
        return "enable" if k is ActionKind.ENABLE_SERVO else "servo"


@dataclass(frozen=True)
class BehaviorState:
    stage: BehaviorStage = S.INACTIVO
    phase: str = "inicio"
    pending: Pending | None = None
    scope: tuple | None = None
    last_frame_id: int = -1
    ready_at: float = 0.0  # instante desde el que un cuadro cuenta como «en reposo»
    frames: int = 0  # cuadros nuevos en reposo desde la última actuación
    wait_frames: int = 0  # cuadros esperando en la fase actual (cota anti-bloqueo)
    heading_deg: float = 0.0
    turns: int = 0  # giros completos de búsqueda de figura sin encontrar nada
    turn_step: int = 0  # sub-pulso del giro en curso (si se divide en dos)
    station_turns: int = 0
    target_track: int | None = None
    target_label: str | None = None
    target_model: object = None
    target_color: str | None = None
    target_ex: float | None = None
    target_size: float | None = None
    target_marker: int | None = None
    unsure_track: int | None = None
    unsure_frames: int = 0
    approaches: int = 0
    grip_attempts: int = 0
    before: tuple | None = None  # (ex, size_norm, color, in_grip_roi) antes de retroceder
    lost: int = 0
    no_motion: int = 0
    settled: bool = False  # la difusa no movió por zona muerta / en rango
    discarded: tuple = ()
    result: str | None = None
    result_reason: str | None = None
    missing: tuple = ()  # calibraciones que faltan (última espera)
    notes: tuple = field(default=(), compare=False)


# ---------------------------------------------------------------------------
# Parámetros efectivos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BehaviorParams:
    h: heuristics.HeuristicParams
    c: Mapping
    table: object
    hfov_deg: float | None
    marker_far: float | None
    marker_deposit: float | None
    grip_close: Mapping  # forma → ángulo de cierre (contacto − apriete)


def params_from_config(config: Mapping, pulse_table, model=None) -> BehaviorParams:
    """``config``: configuración de autonomía COMPLETA (con ``schema_version``)."""
    if not isinstance(config, Mapping) or "schema_version" not in config:
        raise TypeError("config: configuración de autonomía completa")
    h = heuristics.params_from_config(config, model)
    c = validate_config(config.get("comportamiento"))
    hfov = (config.get("motion_policy") or {}).get("camera_hfov_deg")
    squeeze = h.h("grip_squeeze_deg") or 0
    contacts = h.h("grip_contact_deg") or {}
    closes = {shape: int(angle) - int(squeeze) for shape, angle in contacts.items()
              if shape in SHAPES}
    return BehaviorParams(
        h=h, c=c, table=pulse_table,
        hfov_deg=float(hfov) if isinstance(hfov, (int, float)) and not isinstance(hfov, bool)
        else None,
        marker_far=h.h("marker_size_norm_far"),
        marker_deposit=h.h("marker_size_norm_deposit"),
        grip_close=closes,
    )


# ---------------------------------------------------------------------------
# Máquina
# ---------------------------------------------------------------------------


def _text(reason) -> str:
    reason = str(reason).strip() or "sin_motivo"
    return reason if len(reason) <= 200 else reason[:197] + "..."


class _Next:
    """Transición encadenada sin actuación."""

    __slots__ = ("state",)

    def __init__(self, state):
        self.state = state


class BehaviorMachine:
    """``DecidePort`` + ``NotExecutedListener`` + ``on_alternative`` del Anexo A."""

    MAX_EVENTS = 400
    MAX_NOTES = 30

    def __init__(self, config: Mapping, pulse_table, *, model=None):
        self.params = params_from_config(config, pulse_table, model)
        self._lock = threading.RLock()
        self.reset()

    # -- interfaz pasiva -----------------------------------------------------

    def reset(self) -> None:
        with getattr(self, "_lock", threading.RLock()):
            self.state = BehaviorState()
            self.last_decision = None
            self._options = ()
            self._alt_options = ()
            self.events = []
            self._started_at = None
            self._stage_enter = None
            self.stage_times = {}

    @property
    def stage(self) -> BehaviorStage:
        return self.state.stage

    @property
    def result(self) -> str | None:
        return self.state.result

    def summary(self) -> dict:
        """Resumen del ciclo para el registro (sin imágenes ni secretos)."""
        st = self.state
        return {
            "resultado": st.result,
            "motivo": st.result_reason,
            "etapa": st.stage.value,
            "forma": st.target_label,
            "giros_busqueda": st.turns,
            "giros_estacion": st.station_turns,
            "acercamientos_reconocimiento": st.approaches,
            "intentos_agarre": st.grip_attempts,
            "descartadas": [
                {"motivo": d.reason, "color": d.color, "intentos": d.attempts,
                 "rumbo_estimado_deg": round(d.heading_deg, 1)}
                for d in st.discarded
            ],
            "rumbo_estimado_deg": round(st.heading_deg, 1),
            "tiempos_por_etapa_s": {k: round(v, 3) for k, v in self.stage_times.items()},
            "eventos": list(self.events),
            "verificacion_calibrada": bool(self.params.c["calibrated"]),
        }

    # -- registro ------------------------------------------------------------

    def _event(self, now, kind, **data):
        if len(self.events) < self.MAX_EVENTS:
            entry = {"t": round(float(now), 3), "evento": kind}
            entry.update(data)
            self.events.append(entry)

    def _track_stage(self, previous, state, now):
        if self._started_at is None:
            self._started_at = now
            self._stage_enter = now
        if previous.stage is not state.stage:
            key = previous.stage.value
            self.stage_times[key] = self.stage_times.get(key, 0.0) + max(
                0.0, now - (self._stage_enter or now))
            self._stage_enter = now
            self._event(now, "etapa", de=previous.stage.value, a=state.stage.value)

    # -- puertos --------------------------------------------------------------

    def __call__(self, percept, last_outcome, now) -> Decision:
        with self._lock:
            previous = self.state
            try:
                state, decision = self._step(self.state, percept, last_outcome, float(now))
            except Exception as exc:  # noqa: BLE001 - frontera de seguridad
                state, decision = self._abort(self.state, now,
                                              f"error_interno: {type(exc).__name__}: {exc}")
            self.state = state
            self._track_stage(previous, state, float(now))
            self.last_decision = decision
            if state.pending is not None and state.pending.option.decision is decision:
                # Opciones vigentes (principal + alternativas) para ``on_alternative``.
                self._options = (state.pending.option,) + tuple(self._alt_options)
            elif decision.kind not in ACTUATION_KINDS:
                self._options = ()
            self._alt_options = ()
            return decision

    def on_not_executed(self, decision, reason, now) -> None:
        """El Runner (o el secuenciador del brazo) no ejecutó ``decision``.

        Rechazo o caducidad de una propuesta, reposicionamiento de la base u
        objetivo ausente ⇒ se libera la orden sin contar fallo y se decide de
        nuevo con una imagen nueva. Difusa sin movimiento ⇒ «ya alineado» o un
        intento sin pulso (cuenta en ``max_no_motion``)."""
        with self._lock:
            st = self.state
            pending = st.pending
            if pending is None or not self._matches(pending, decision):
                self.state = replace(st, notes=self._note(st, f"no_ejecutada_ignorada:{reason}"))
                return
            st = replace(st, pending=None, frames=0, ready_at=float(now))
            reason = str(reason)
            self._event(now, "no_ejecutada", motivo=reason[:80])
            if reason.startswith("difusa:"):
                # Zona muerta / en rango: la difusa considera que ya está (la etapa
                # avanza). Repetirlo sin avanzar, o «sin datos»/«precisión
                # insuficiente», cuenta como intento sin pulso (cota anti-bucle).
                settled = reason in ("difusa:zona_muerta", "difusa:en_rango")
                no_motion = st.no_motion + (0 if settled and not st.settled else 1)
                st = replace(st, settled=settled or st.settled, no_motion=no_motion)
                if no_motion > self.params.h.h("max_no_motion"):
                    st = self._abort(st, now, f"difusa_sin_movimiento_repetido: {no_motion} "
                                              f"veces (último: {reason})")[0]
            self.state = st

    def on_alternative(self, decision, now) -> bool:
        """«Paso a paso»: la operadora aprobó una ALTERNATIVA en lugar de la
        principal. Se adopta como orden pendiente (su resultado llegará igual)."""
        with self._lock:
            for option in self._options:
                if option.decision is decision or option.decision == decision:
                    self.state = replace(self.state, pending=Pending(option, float(now)))
                    self._event(now, "alternativa_aprobada", tag=option.tag,
                                motivo=decision.reason[:80])
                    return True
            return False

    @staticmethod
    def _matches(pending, decision):
        d = pending.option.decision
        return decision is d or decision == d

    def _note(self, st, text):
        return (st.notes + (_text(text),))[-self.MAX_NOTES:]

    # -- constructores ---------------------------------------------------------

    def _wait(self, st, reason, missing=()):
        st = replace(st, missing=tuple(missing))
        return st, Decision(st.stage, ActionKind.WAIT, None, None, None, None, None, _text(reason))

    def _abort(self, st, now, reason):
        reason = _text(reason)
        if st.result is None:
            st = replace(st, result="abortado", result_reason=reason, pending=None)
            self._event(now, "fin", resultado="abortado", motivo=reason[:120])
        reason = st.result_reason or reason
        return st, Decision(S.ABORTADO, ActionKind.ABORT, None, None, None, None, None,
                            _text(f"abortado (terminal): {reason}"), abort_reason=reason)

    def _finish(self, st, now, result, reason):
        st = replace(st, result=result, result_reason=_text(reason), pending=None,
                     stage=S.COMPLETADO)
        self._event(now, "fin", resultado=result, motivo=reason[:120])
        return st, self._done(st)

    @staticmethod
    def _done(st):
        return Decision(S.COMPLETADO, ActionKind.DONE, None, None, None, None, None,
                        _text(f"fin ({st.result}): {st.result_reason}"))

    def _emit(self, st, now, option, alternatives=(), **changes):
        """Emite ``option`` (con sus alternativas para «Paso a paso»)."""
        alts = tuple(a for a in alternatives if a is not None)
        decision = option.decision
        if alts:
            decision = replace(decision, alternatives=tuple(a.decision for a in alts))
            option = replace(option, decision=decision)
        self._alt_options = alts
        st = replace(st, pending=Pending(option, now), wait_frames=0, **changes)
        self._event(now, "decision", etapa=decision.stage.value, tipo=decision.kind.value,
                    tag=option.tag, motivo=decision.reason[:120],
                    alternativas=len(alts))
        return st, decision

    def _servo(self, stage, degrees, reason, tag, enable=False, **data):
        kind = ActionKind.ENABLE_SERVO if enable else ActionKind.SERVO
        decision = Decision(stage, kind, None, None, None, None, ServoIntent(GRIPPER, degrees),
                            _text(reason))
        return Option(decision, tag, tuple(sorted(data.items())))

    def _pulse(self, stage, pattern, ms, reason, tag, track=None, **data):
        decision = Decision(stage, ActionKind.PULSE, None, track, None,
                            MotionCaps(ms, (pattern,)), None, _text(reason),
                            motion=MotionRequest(pattern, ms))
        return Option(decision, tag, tuple(sorted(data.items())))

    def _move(self, stage, profile, reason, tag, track=None, marker=None, cap=None, **data):
        p = self.params
        patterns = [x for x in p.h.h("profiles")[profile]["patterns"] if x not in LATERALS]
        if not patterns:
            return None
        max_ms = min(p.h.h("profiles")[profile]["max_ms"], p.h.global_max_ms)
        if cap is not None:
            max_ms = min(max_ms, cap)
        if max_ms < PULSE_MS_MIN:
            return None
        decision = Decision(stage, ActionKind.MOVE, profile, track, marker,
                            MotionCaps(max_ms, tuple(patterns)), None, _text(reason))
        return Option(decision, tag, tuple(sorted(data.items())))

    def _short_cap(self, profile):
        """Tope «pulso más corto» para la alternativa de un MOVE: el mayor mínimo
        efectivo medido de sus patrones (la difusa no puede bajar de él)."""
        table = self.params.table
        if table is None:
            return None
        patterns = [x for x in self.params.h.h("profiles")[profile]["patterns"]
                    if x not in LATERALS and x in table.usable_patterns()]
        if not patterns:
            return None
        return max(max(table.min_effective_ms(x) for x in patterns), PULSE_MS_MIN)

    def _turn_option(self, st, stage, reason, tag, **data):
        """Sub-pulso del giro de búsqueda de 45° (o ``None`` si no hay tabla)."""
        p = self.params
        plan = turn_plan(p.table, p.c["search_turn_deg"], p.h.global_max_ms)
        if plan is None:
            return None, plan
        step = st.turn_step if st.turn_step < len(plan) else 0
        ms = plan[step]
        part = "" if len(plan) == 1 else f" (parte {step + 1} de {len(plan)})"
        return self._pulse(stage, "girar_derecha", ms,
                           f"{reason}: girar {p.c['search_turn_deg']:g}° horario{part} "
                           f"({ms} ms, tabla medida)", tag, parts=len(plan), **data), plan

    # -- paso -------------------------------------------------------------------

    def _step(self, st, percept, outcome, now):
        if st.result is not None:
            if st.result == "abortado":
                return self._abort(st, now, st.result_reason or "abortado")
            return st, self._done(st)
        if percept is not None and not isinstance(percept, Percept):
            return self._abort(st, now, "entrada_invalida: percept")
        if outcome is not None and not isinstance(outcome, ActuationOutcome):
            return self._abort(st, now, "entrada_invalida: outcome")
        if st.stage is S.INACTIVO:
            st = replace(st, stage=S.BUSCAR, phase="inicio")
        # 1) Resultado de la orden anterior.
        if outcome is not None:
            result = self._consume(st, percept, outcome, now)
            if isinstance(result, tuple):
                return result
            st = result
            if st.result is not None:  # p. ej. «solo agarre» terminado al confirmar
                return st, self._done(st)
        if st.pending is not None:
            pending = st.pending
            if now - pending.issued_at > self.params.c["outcome_timeout_s"]:
                return self._abort(st, now, "sin_resultado_de_actuacion")
            return self._wait(st, f"esperando el resultado de la orden {pending.kind} anterior")
        # 2) Percepción: ámbito y cuadros nuevos en reposo.
        if percept is None:
            return self._wait(st, "sin imagen de la cámara")
        ident = percept.identity
        if st.scope is None:
            st = replace(st, scope=ident.scope)
        elif ident.scope != st.scope:
            return self._abort(st, now, "cambio_de_ambito_de_camara: el ciclo no se reanuda")
        if ident.frame_id > st.last_frame_id:
            fresh = ident.received_at >= st.ready_at
            st = replace(st, last_frame_id=ident.frame_id,
                         frames=st.frames + (1 if fresh else 0),
                         wait_frames=st.wait_frames + 1)
        # 3) Etapa (transiciones encadenadas sin actuación).
        for _ in range(16):
            out = self._handle(st, percept, now)
            if isinstance(out, _Next):
                st = out.state
                if st.result is not None:
                    return (self._abort(st, now, st.result_reason) if st.result == "abortado"
                            else (st, self._done(st)))
                continue
            return out
        return self._abort(st, now, "error_interno: demasiadas transiciones encadenadas")

    def _handle(self, st, percept, now):
        handlers = {
            S.BUSCAR: self._buscar, S.RECONOCER: self._buscar, S.ALINEAR: self._acercar,
            S.APROXIMAR: self._acercar, S.RECOGER: self._recoger,
            S.BUSCAR_ESTACION: self._buscar_estacion, S.TRANSPORTAR: self._transportar,
            S.DEPOSITAR: self._depositar,
        }
        handler = handlers.get(st.stage)
        if handler is None:
            return self._abort(st, now, f"etapa_no_soportada: {st.stage.value}")
        return handler(st, percept, now)

    def _goto(self, st, stage, phase, now, why, **changes):
        base = dict(stage=stage, phase=phase, wait_frames=0, lost=0, settled=False)
        base.update(changes)
        new = replace(st, **base)
        if (stage, phase) != (st.stage, st.phase):
            self._event(now, "transicion", a=f"{stage.value}/{phase}", motivo=why[:100])
        return _Next(new)

    # -- resultados ------------------------------------------------------------

    def _consume(self, st, percept, outcome, now):
        pending = st.pending
        if pending is None:
            return self._abort(st, now, "resultado_sin_orden_pendiente")
        if outcome.submitted_at < pending.issued_at:
            return st  # resultado atrasado de otra orden: se ignora
        if outcome.kind != pending.kind:
            return self._abort(st, now, f"resultado_inconsistente: {pending.kind} ≠ {outcome.kind}")
        option = pending.option
        d = option.decision
        if pending.kind in ("servo", "enable") and outcome.servo != d.servo:
            return self._abort(st, now, "resultado_inconsistente: servo distinto al ordenado")
        if d.kind is ActionKind.PULSE and (outcome.pattern, outcome.ms) != (
                d.motion.pattern, d.motion.ms):
            return self._abort(st, now, "resultado_inconsistente: pulso distinto al ordenado")
        if d.kind is ActionKind.MOVE and (outcome.pattern not in d.caps.allowed_patterns
                                          or (outcome.ms or 0) > d.caps.max_ms):
            return self._abort(st, now, "resultado_inconsistente: el pulso no respeta los topes")
        self._event(now, "resultado", tag=option.tag, estado=outcome.status,
                    patron=outcome.pattern, ms=outcome.ms)
        if not outcome.accepted or outcome.status in ("rechazada", "timeout", "cancelada",
                                                       "video_congelado", "frame_invalido"):
            return self._abort(st, now, f"resultado_{outcome.status}: la orden no se reenvía")
        ready = outcome.ack_at if outcome.ack_at is not None else outcome.submitted_at
        if outcome.observed is not None:
            ready = outcome.observed.received_at
        st = replace(st, pending=None, ready_at=ready, frames=0, wait_frames=0, no_motion=0,
                     settled=False)
        if outcome.kind == "drive":
            st = replace(st, heading_deg=(st.heading_deg + heading_delta(
                self.params.table, outcome.pattern, outcome.ms)) % 360.0)
            if outcome.status == "objetivo_perdido":
                return self._lost_target(st, now)
        return self._after(st, option, outcome, now)

    def _lost_target(self, st, now):
        if st.stage is S.TRANSPORTAR:
            return replace(st, stage=S.BUSCAR_ESTACION, phase="observar", target_marker=None)
        if st.stage in (S.ALINEAR, S.APROXIMAR):
            return replace(st, stage=S.BUSCAR, phase="observar", target_track=None)
        return st

    def _after(self, st, option, outcome, now):
        """Efecto lógico de una orden terminada según su ``tag``."""
        tag = option.tag
        if tag == "garra_activar":
            return replace(st, phase="garra_abrir")
        if tag == "garra_abrir_inicio":
            return replace(st, phase="observar")
        if tag in ("giro", "giro_estacion"):
            parts = option.get("parts", 1)
            step = st.turn_step + 1
            if step < parts:
                return replace(st, turn_step=step)
            st = replace(st, turn_step=0, unsure_track=None, unsure_frames=0, approaches=0)
            if option.get("leave_target"):
                st = replace(st, stage=S.BUSCAR, phase="observar", target_track=None,
                             target_label=None, target_model=None)
            if tag == "giro":
                return replace(st, turns=st.turns + 1)
            return replace(st, station_turns=st.station_turns + 1)
        if tag == "acercar_reconocer":
            return st
        if tag == "mover":
            switch = option.get("switch")
            if switch is not None:
                track, label, color = switch
                st = replace(st, target_track=track, target_label=label, target_color=color)
            return st
        if tag == "cerrar":
            return replace(st, phase="antes")
        if tag == "retro_verificar":
            return replace(st, phase="verificar")
        if tag == "confirmar_sujeta":
            self._event(now, "agarre", clasificacion="sujeta", intento=st.grip_attempts)
            if self.params.c["solo_agarre"]:
                self._event(now, "fin", resultado="agarre_completado", motivo=_SOLO_FIN[:120])
                return replace(st, result="agarre_completado", result_reason=_text(_SOLO_FIN),
                               pending=None, stage=S.COMPLETADO, before=None)
            return replace(st, stage=S.BUSCAR_ESTACION, phase="observar", station_turns=0,
                           turn_step=0, before=None)
        if tag == "abrir_cerca":
            self._event(now, "agarre", clasificacion="no_sujeta_cerca", intento=st.grip_attempts)
            return replace(st, phase="cerrar", before=None)
        if tag == "abrir_lejos":
            self._event(now, "agarre", clasificacion="no_sujeta_lejos", intento=st.grip_attempts)
            return replace(st, stage=S.ALINEAR, phase="acercar", before=None, lost=0)
        if tag == "abrir_descartar":
            st = self._discard(st, now, "agarre_agotado", st.grip_attempts)
            # target_size=None: tras descartar, la base vuelve a 35° (especificación),
            # aunque la pieza descartada siga cerca.
            return replace(st, stage=S.BUSCAR, phase="observar", turns=0, turn_step=0,
                           target_track=None, target_label=None, target_model=None,
                           target_size=None, grip_attempts=0, before=None)
        if tag == "abrir_soltar":
            return replace(st, phase="retroceder")
        if tag == "retro_soltar":
            return replace(st, phase="fin")
        return self._abort(st, now, f"etiqueta_desconocida: {tag}")[0]

    # -- descarte (memoria angular ligera) ---------------------------------------

    def _bearing(self, ex):
        hfov = self.params.hfov_deg
        if hfov is None or ex is None:
            return None
        return motion_policy.ex_to_deg(max(-1.0, min(1.0, ex)), hfov)

    def _discard(self, st, now, reason, attempts):
        color = st.target_color or "rojo"
        size = st.target_size or 0.0
        bearing = self._bearing(st.target_ex)
        absolute = None if bearing is None else (st.heading_deg + bearing) % 360.0
        item = Discarded(st.heading_deg, absolute, color, size, reason, attempts)
        self._event(now, "descarte", motivo=reason, color=color, intentos=attempts,
                    memoria=("rumbo+posicion+color+tamano" if absolute is not None
                             else "rumbo+color+tamano (sin HFOV medido)"))
        return replace(st, discarded=st.discarded + (item,), unsure_track=None,
                       unsure_frames=0, approaches=0)

    def _is_discarded(self, st, target) -> bool:
        c = self.params.c
        bearing = self._bearing(target.ex)
        for item in st.discarded:
            if item.color != target.color:
                continue
            if item.size_norm > 0:
                ratio = target.size_norm / item.size_norm
                if not c["discard_size_ratio_min"] <= ratio <= c["discard_size_ratio_max"]:
                    continue
            if item.abs_bearing_deg is not None and bearing is not None:
                here = (st.heading_deg + bearing) % 360.0
                if angle_diff(here, item.abs_bearing_deg) <= c["discard_angle_tol_deg"]:
                    return True
            elif angle_diff(st.heading_deg, item.heading_deg) <= \
                    c["discard_angle_tol_no_hfov_deg"]:
                return True
        return False

    # -- comprobaciones ----------------------------------------------------------

    def _shape_ok(self, st, percept, target, now):
        h = self.params.h
        model = h.expected_model or st.target_model or target.shape.model
        valid, _ = target.shape.is_valid_for(percept.identity, target.track_id, model, now,
                                             h.classifier_max_age_s)
        return target.shape.state == "confirmada" and target.shape.label in SHAPES and valid

    def _missing_grip(self):
        h = self.params.h
        missing = []
        if h.size_norm_far is None:
            missing.append("grip.size_norm_far")
        if h.size_norm_grip is None:
            missing.append("grip.size_norm_grip")
        if not h.grip_calibrated:
            missing.append("grip.calibrated")
        return missing

    def _missing_station(self):
        p = self.params
        missing = []
        if p.marker_far is None:
            missing.append("heuristic.marker_size_norm_far")
        if p.marker_deposit is None:
            missing.append("heuristic.marker_size_norm_deposit")
        return missing

    def _missing_turn(self):
        p = self.params
        if p.table is None:
            return ["tabla de pulsos medida"]
        if turn_plan(p.table, p.c["search_turn_deg"], p.h.global_max_ms) is None:
            return [f"giro de {p.c['search_turn_deg']:g}° (girar_derecha) dentro de la tabla"]
        return []

    def _missing_pulse(self, pattern, ms):
        table = self.params.table
        if table is None:
            return ["tabla de pulsos medida"]
        if pattern not in table.usable_patterns() or ms < table.min_effective_ms(pattern) \
                or table.predict(pattern, ms) is None or ms > self.params.h.global_max_ms:
            return [f"pulso {pattern} de {ms} ms dentro de la tabla medida"]
        return []

    def _wait_missing(self, st, missing):
        return self._wait(st, "Falta calibrar: " + ", ".join(missing), missing)

    def _need_frames(self, st, n, what):
        if st.frames >= n:
            return None
        return self._wait(st, f"{what}: {st.frames} de {n} cuadros nuevos con el robot quieto")

    # -- 1-2. Inicio y observar --------------------------------------------------

    def _buscar(self, st, percept, now):
        if st.phase == "inicio":
            return self._emit(st, now, self._servo(
                S.BUSCAR, GRIPPER_OPEN_DEG, "inicio: activar la garra (HOME 60°, abierta)",
                "garra_activar", enable=True))
        if st.phase == "garra_abrir":
            return self._emit(st, now, self._servo(
                S.BUSCAR, GRIPPER_OPEN_DEG, "inicio: garra abierta a 60° (ángulo ordenado)",
                "garra_abrir_inicio"))
        return self._observar(st, percept, now)

    def _candidates(self, st, percept):
        return [t for t in percept.targets
                if t.confirmed_frames >= 1 and t.shape.state != "rechazada"
                and not self._is_discarded(st, t)]

    @staticmethod
    def _best(targets):
        return min(targets, key=lambda t: (-t.size_norm, abs(t.ex), t.track_id))

    def _observar(self, st, percept, now):
        c = self.params.c
        if st.turn_step:  # giro dividido en curso: terminarlo antes de observar
            return self._turn(st, now, "completar el giro de búsqueda")
        waiting = self._need_frames(st, c["observe_frames"], "Observando")
        if waiting is not None:
            return waiting
        candidates = self._candidates(st, percept)
        recognized = [t for t in candidates if self._shape_ok(st, percept, t, now)]
        if recognized:
            best = self._best(recognized)
            self._event(now, "figura_reconocida", track=best.track_id, forma=best.shape.label,
                        color=best.color, size_norm=round(best.size_norm, 3))
            others = tuple(sorted((t for t in recognized if t.track_id != best.track_id),
                                  key=lambda t: (-t.size_norm, abs(t.ex), t.track_id)))
            return self._goto(
                st, S.ALINEAR, "acercar", now, "figura reconocida",
                target_track=best.track_id, target_label=best.shape.label,
                target_model=self.params.h.expected_model or best.shape.model,
                target_color=best.color, target_ex=best.ex, target_size=best.size_norm,
                unsure_track=None, unsure_frames=0, approaches=0, grip_attempts=0,
                notes=self._note(st, "otras_reconocidas:" + ",".join(
                    str(t.track_id) for t in others[:3])),
            )
        if candidates:
            return self._unsure(st, percept, candidates, now)
        return self._no_figure(st, now)

    def _no_figure(self, st, now):
        c = self.params.c
        if st.turns >= c["max_search_turns"]:
            return self._finish(st, now, "sin_figuras",
                                f"{st.turns} giros de {c['search_turn_deg']:g}° (≈360°) sin "
                                "encontrar figuras no descartadas; robot detenido")
        return self._turn(st, now, f"sin figuras a la vista (giro {st.turns + 1} de "
                                   f"{c['max_search_turns']})")

    def _turn(self, st, now, reason, stage=S.BUSCAR, tag="giro"):
        missing = self._missing_turn()
        if missing:
            return self._wait_missing(st, missing)
        option, _ = self._turn_option(st, stage, reason, tag)
        return self._emit(st, now, option, stage=stage)

    def _unsure(self, st, percept, candidates, now):
        c = self.params.c
        if all(t.shape.state == "sin_modelo" for t in candidates):
            return self._wait(st, "Falta el modelo CNN: hay figura a la vista pero no se puede "
                                  "reconocer su forma", ("modelo CNN",))
        best = self._best(candidates)
        unsure_frames = st.unsure_frames + 1 if st.unsure_track is not None else 1
        st = replace(st, unsure_track=best.track_id, unsure_frames=unsure_frames,
                     target_color=best.color, target_ex=best.ex, target_size=best.size_norm)
        if best.shape.state == "pendiente" and unsure_frames <= c["pending_wait_frames"]:
            return self._wait(st, f"figura a la vista; esperando el consenso de la CNN "
                                  f"({unsure_frames} de {c['pending_wait_frames']} cuadros)")
        if st.approaches >= c["recognition_max_approaches"]:
            st = self._discard(st, now, "reconocimiento_agotado", st.approaches)
            if len(st.discarded) >= c["max_discarded_per_cycle"]:
                return _Next(self._finish(st, now, "sin_figuras",
                                          f"tope de {c['max_discarded_per_cycle']} piezas "
                                          "descartadas en el ciclo")[0])
            return _Next(st)  # se vuelve a evaluar el mismo cuadro sin esa pieza
        ms = c["recognition_pulse_ms"]
        missing = self._missing_pulse("adelante", ms)
        if missing:
            return self._wait_missing(st, missing)
        option = self._pulse(
            S.RECONOCER, "adelante", ms,
            f"la CNN no confirma la forma ({best.shape.state}): acercamiento corto "
            f"{st.approaches + 1} de {c['recognition_max_approaches']} ({ms} ms, tabla medida)",
            "acercar_reconocer", track=best.track_id)
        turn, _ = self._turn_option(st, S.RECONOCER, "alternativa: buscar otra figura", "giro")
        return self._emit(st, now, option, (turn,), approaches=st.approaches + 1,
                          stage=S.RECONOCER)

    # -- 3. Acercarse ---------------------------------------------------------------

    def _target(self, st, percept):
        return percept.target(st.target_track) if st.target_track is not None else None

    # Límites del reenganche (M24d): misma pieza si el color coincide, el error
    # horizontal cambió poco y el tamaño no cambió más del doble.
    REACQUIRE_EX_TOL = 0.6
    REACQUIRE_SIZE_RATIO = (0.5, 2.0)

    def _reacquire(self, st, percept, now):
        """Objetivo actual o, si su ``track_id`` desapareció, la pieza del mismo color
        más parecida a la última estimación (el rastreador cambia el id cuando la pieza
        salta en la imagen: giro, base del brazo, oclusión de la garra).

        Devuelve ``(st, target)``; ``target`` es ``None`` si no hay una candidata clara.
        """
        target = self._target(st, percept)
        if target is not None or st.target_color is None or not st.target_size:
            return st, target
        ex0, size0 = st.target_ex or 0.0, st.target_size
        low, high = self.REACQUIRE_SIZE_RATIO
        candidates = []
        for t in percept.targets:
            if t.color != st.target_color or t.size_norm <= 0:
                continue
            if abs(t.ex - ex0) > self.REACQUIRE_EX_TOL or not low <= t.size_norm / size0 <= high:
                continue
            if t.shape.state == "rechazada":
                continue
            if t.shape.state == "confirmada" and st.target_label is not None \
                    and t.shape.label != st.target_label:
                continue
            candidates.append(t)
        if not candidates:
            return st, None
        best = min(candidates, key=lambda t: (abs(t.ex - ex0) + abs(t.size_norm - size0) / size0,
                                              t.track_id))
        self._event(now, "reenganche", de=st.target_track, a=best.track_id,
                    size_norm=round(best.size_norm, 3))
        return replace(st, target_track=best.track_id), best

    def _lost(self, st, now, back_stage=S.BUSCAR):
        lost = st.lost + 1
        if lost <= self.params.h.max_lost_frames:
            return self._wait(replace(st, lost=lost), f"objetivo no visible ({lost} cuadros)")
        if back_stage is S.BUSCAR_ESTACION:
            return self._goto(st, S.BUSCAR_ESTACION, "observar", now, "marcador perdido",
                              target_marker=None)
        return self._goto(st, S.BUSCAR, "observar", now, "objetivo perdido", target_track=None,
                          target_label=None, target_model=None)

    def _acercar(self, st, percept, now):
        h = self.params.h
        missing = self._missing_grip()
        if missing:
            return self._wait_missing(st, missing)
        st, target = self._reacquire(st, percept, now)
        if target is None:
            return self._lost(st, now)
        st = replace(st, lost=0, target_ex=target.ex, target_size=target.size_norm,
                     target_color=target.color)
        shape = target.shape
        if shape.state == "confirmada" and st.target_label is not None \
                and shape.label != st.target_label:
            return self._goto(st, S.BUSCAR, "observar", now, "forma distinta a la elegida",
                              target_track=None, target_label=None, target_model=None)
        if shape.state == "rechazada":
            return self._goto(st, S.BUSCAR, "observar", now, "la CNN la rechazó (no objetivo)",
                              target_track=None, target_label=None, target_model=None)
        if st.frames < 1:
            return self._wait(st, "esperando una imagen nueva tras la última actuación")
        if st.wait_frames > self.params.c["max_wait_frames"]:
            st = self._discard(st, now, "acercamiento_sin_progreso", st.grip_attempts)
            return self._goto(st, S.BUSCAR, "observar", now, "acercamiento sin progreso",
                              target_track=None, target_label=None, target_model=None)
        tolerance = h.h("ex_tolerance") * (h.h("no_motion_ex_factor") if st.settled else 1.0)
        if st.stage is S.ALINEAR:
            if abs(target.ex) <= tolerance or st.settled:
                # «settled»: la difusa no puede mejorar |ex| con un pulso (zona muerta).
                return self._goto(st, S.APROXIMAR, "acercar", now, "alineada")
            return self._emit_move(st, now, S.ALINEAR, "alineacion", target, percept,
                                   f"acercarse: alinear con giros (|ex|={abs(target.ex):.2f})")
        far, grip = h.size_norm_far, h.size_norm_grip
        if abs(target.ex) > h.h("realign_ex"):
            return self._goto(st, S.ALINEAR, "acercar", now, "desalineada al aproximar")
        if target.size_norm >= grip:
            if abs(target.ex) > h.h("grip_ex_tolerance"):
                return self._goto(st, S.ALINEAR, "acercar", now, "desalineada en rango")
            if target.in_grip_roi:
                return self._goto(st, S.RECOGER, "cerrar", now, "en rango de agarre")
            return self._wait(st, "en rango pero fuera de la zona de agarre de la imagen")
        profile = "aproximacion" if target.size_norm < far else "final"
        return self._emit_move(st, now, S.APROXIMAR, profile, target, percept,
                               f"acercarse ({profile}): tamaño {target.size_norm:.3f} de "
                               f"{grip:.3f}")

    def _emit_move(self, st, now, stage, profile, target, percept, reason):
        option = self._move(stage, profile, reason, "mover", track=target.track_id)
        if option is None:
            return self._wait(st, f"perfil {profile} sin patrones permitidos (sin laterales)")
        alts = []
        short = self._short_cap(profile)
        if short is not None and short < option.decision.caps.max_ms:
            alts.append(self._move(stage, profile, f"alternativa: pulso más corto ({short} ms "
                                                   "máx.)", "mover", track=target.track_id,
                                   cap=short))
        others = [t for t in percept.targets
                  if t.track_id != target.track_id and self._shape_ok(st, percept, t, now)
                  and not self._is_discarded(st, t)]
        if others and stage is S.ALINEAR:
            other = self._best(others)
            alts.append(self._move(stage, "alineacion",
                                   f"alternativa: ir a otra figura ({other.shape.label})",
                                   "mover", track=other.track_id,
                                   switch=(other.track_id, other.shape.label, other.color)))
        if stage is S.ALINEAR:
            turn, _ = self._turn_option(st, S.BUSCAR, "alternativa: buscar otra figura", "giro",
                                        leave_target=True)
            alts.append(turn)
        return self._emit(st, now, option, alts, settled=False)

    # -- 4. Agarrar -------------------------------------------------------------------

    def _recoger(self, st, percept, now):
        if st.phase == "cerrar":
            return self._cerrar(st, percept, now)
        if st.phase == "antes":
            return self._antes(st, percept, now)
        if st.phase == "verificar":
            return self._verificar(st, percept, now)
        return self._abort(st, now, f"fase_desconocida: recoger/{st.phase}")

    def _close_angle(self, st):
        return self.params.grip_close.get(st.target_label)

    def _cerrar(self, st, percept, now):
        c = self.params.c
        solo = c["solo_agarre"]
        # Modo «solo agarre»: el ciclo termina con la pieza sujeta, así que no se exigen
        # las calibraciones de estación, de soltar ni de giro de búsqueda de estación.
        missing = [] if solo else self._missing_station()
        angle = self._close_angle(st)
        if angle is None:
            missing.append(f"ángulo de cierre de {st.target_label}")
        missing += self._missing_pulse("atras", c["verify_back_ms"])
        if not solo:
            missing += self._missing_pulse("atras", c["release_back_ms"])
            missing += self._missing_turn()
        if missing:
            # Se espera ANTES de cerrar: nunca se sujeta una pieza sin poder depositarla
            # (en modo «solo agarre» basta con poder cerrar y verificar).
            return self._wait_missing(st, missing)
        st, target = self._reacquire(st, percept, now)
        ready, why = heuristics.grip_ready(st, percept, target, now, self.params.h)
        if not ready:
            if st.wait_frames > c["max_wait_frames"] // 4:
                return self._goto(st, S.ALINEAR, "acercar", now, f"agarre no listo: {why}")
            return self._wait(st, f"agarre no autorizado todavía: {why}")
        if st.frames < 1:
            return self._wait(st, "esperando una imagen nueva antes de cerrar")
        attempt = st.grip_attempts + 1
        option = self._servo(S.RECOGER, angle,
                             f"agarrar (intento {attempt} de {c['grip_max_attempts']}): cerrar "
                             f"a {angle}° ({st.target_label}); cerrar no confirma agarre",
                             "cerrar")
        return self._emit(st, now, option, grip_attempts=attempt,
                          target_ex=target.ex, target_size=target.size_norm,
                          target_color=target.color)

    def _match(self, st, percept, ex, size, color):
        same = [t for t in percept.targets if t.color == color]
        if not same:
            return None
        return min(same, key=lambda t: (abs(t.ex - ex) + abs(t.size_norm - size), t.track_id))

    def _antes(self, st, percept, now):
        c = self.params.c
        waiting = self._need_frames(st, 1, "Cuadro «antes» de la verificación")
        if waiting is not None:
            return waiting
        target = self._target(st, percept) or self._match(
            st, percept, st.target_ex or 0.0, st.target_size or 0.0, st.target_color)
        if target is not None:
            before = (target.ex, target.size_norm, target.color, target.in_grip_roi)
        else:  # la garra puede ocultarla: se usa la última estimación
            before = (st.target_ex or 0.0, st.target_size or 0.0, st.target_color, True)
        ms = c["verify_back_ms"]
        option = self._pulse(S.RECOGER, "atras", ms,
                             f"verificación visual del agarre: retroceder {ms} ms (tabla "
                             "medida) y comparar", "retro_verificar")
        return self._emit(st, now, option, before=before)

    def classify(self, st, percept):
        """Clasificación visual tras retroceder (estimación; umbrales sin calibrar).

        Devuelve ``(clase, detalle)`` con clase ``sujeta`` / ``no_sujeta_cerca`` /
        ``no_sujeta_lejos``.
        """
        c, h = self.params.c, self.params.h
        ex0, size0, color, _ = st.before
        after = self._match(st, percept, ex0, size0, color)
        if after is None:
            return "no_sujeta_lejos", "pieza no visible tras retroceder"
        ratio = after.size_norm / size0 if size0 > 0 else float("inf")
        if abs(ratio - 1.0) <= c["verify_size_ratio_tol"] and \
                abs(after.ex - ex0) <= c["verify_ex_tol"]:
            return "sujeta", (f"tamaño {after.size_norm:.3f}≈{size0:.3f} y posición estable: "
                              "se movió con la garra")
        near = (h.size_norm_grip is not None
                and after.size_norm >= c["verify_near_ratio"] * h.size_norm_grip
                and after.in_grip_roi and abs(after.ex) <= h.h("grip_ex_tolerance"))
        if near:
            return "no_sujeta_cerca", f"quedó al alcance (tamaño {after.size_norm:.3f})"
        return "no_sujeta_lejos", f"quedó atrás (tamaño {after.size_norm:.3f} < {size0:.3f})"

    def _verificar(self, st, percept, now):
        c = self.params.c
        waiting = self._need_frames(st, c["verify_frames"], "Verificando el agarre")
        if waiting is not None:
            return waiting
        klass, detail = self.classify(st, percept)
        uncal = "" if c["calibrated"] else ", umbrales sin calibrar"
        prefix = f"Verificación visual ({VISUAL_NOTE}{uncal}): "
        self._event(now, "verificacion", clasificacion=klass, detalle=detail[:100],
                    intento=st.grip_attempts)
        angle = self._close_angle(st)
        exhausted = st.grip_attempts >= c["grip_max_attempts"]
        if c["solo_agarre"]:
            held_text = f"SUJETA → mantener cerrada y terminar (modo solo agarre); {detail}"
        else:
            held_text = f"SUJETA ({detail}) → mantener cerrada y buscar la estación"
        held = self._servo(S.RECOGER, angle, prefix + held_text, "confirmar_sujeta")
        near = self._servo(S.RECOGER, GRIPPER_OPEN_DEG, prefix + "NO sujeta, cerca → abrir y "
                           "volver a cerrar", "abrir_cerca")
        far = self._servo(S.RECOGER, GRIPPER_OPEN_DEG, prefix + "NO sujeta, lejos → abrir y "
                          "acercarse con pulsos cortos", "abrir_lejos")
        drop = self._servo(S.RECOGER, GRIPPER_OPEN_DEG, prefix + f"NO sujeta tras "
                           f"{st.grip_attempts} intentos → abrir y descartar la pieza",
                           "abrir_descartar")
        if klass == "sujeta":
            if c["calibrated"]:
                self._event(now, "agarre", clasificacion="sujeta", intento=st.grip_attempts)
                if c["solo_agarre"]:
                    return self._finish(st, now, "agarre_completado", _SOLO_FIN)
                return self._goto(st, S.BUSCAR_ESTACION, "observar", now, "pieza sujeta",
                                  station_turns=0, turn_step=0, before=None)
            # Sin calibrar: la clasificación se propone (orden inocua: mismo ángulo).
            return self._emit(st, now, held, (drop,) if exhausted else (near, far))
        if exhausted:
            return self._emit(st, now, drop, (held,))
        primary, other = (near, far) if klass == "no_sujeta_cerca" else (far, near)
        return self._emit(st, now, primary, (other, held))

    # -- 5-6. Estación -----------------------------------------------------------------

    def _station_markers(self, st, percept):
        station = destination_for_shape(st.target_label)
        markers = [m for m in percept.markers if m.valid and m.station == station]
        return station, sorted(markers, key=lambda m: (-m.size_norm, m.id))

    def _buscar_estacion(self, st, percept, now):
        c = self.params.c
        missing = self._missing_station()
        if missing:
            return self._wait_missing(st, missing)
        if st.turn_step:
            return self._turn(st, now, "completar el giro de búsqueda de la estación",
                              S.BUSCAR_ESTACION, "giro_estacion")
        waiting = self._need_frames(st, c["observe_frames"], "Buscando la estación")
        if waiting is not None:
            return waiting
        station, markers = self._station_markers(st, percept)
        if markers:
            marker = markers[0]
            self._event(now, "estacion_vista", estacion=station, marcador=marker.id)
            return self._goto(st, S.TRANSPORTAR, "acercar", now, "estación a la vista",
                              target_marker=marker.id)
        if st.station_turns >= c["max_search_turns"]:
            return self._finish(st, now, "estacion_no_encontrada",
                                f"{st.station_turns} giros (≈360°) sin ver la estación "
                                f"{station}; detenido SUJETANDO la pieza (no se abre la garra)")
        return self._turn(st, now, f"estación {station} no visible (giro "
                                   f"{st.station_turns + 1} de {c['max_search_turns']})",
                          S.BUSCAR_ESTACION, "giro_estacion")

    def _transportar(self, st, percept, now):
        h, p = self.params.h, self.params
        missing = self._missing_station()
        if missing:
            return self._wait_missing(st, missing)
        marker = next((m for m in percept.markers if m.id == st.target_marker and m.valid), None)
        if marker is None:
            return self._lost(st, now, S.BUSCAR_ESTACION)
        st = replace(st, lost=0)
        if st.frames < 1:
            return self._wait(st, "esperando una imagen nueva tras la última actuación")
        tolerance = h.h("ex_tolerance") * (h.h("no_motion_ex_factor") if st.settled else 1.0)
        if marker.size_norm >= p.marker_deposit and (abs(marker.ex) <= tolerance or st.settled):
            return self._goto(st, S.DEPOSITAR, "abrir", now, "en rango de depósito")
        option = self._move(S.TRANSPORTAR, "marcador",
                            f"acercarse a la estación {marker.station}: tamaño "
                            f"{marker.size_norm:.3f} de {p.marker_deposit:.3f}", "mover",
                            marker=marker.id)
        if option is None:
            return self._wait(st, "perfil marcador sin patrones permitidos (sin laterales)")
        short = self._short_cap("marcador")
        alts = []
        if short is not None and short < option.decision.caps.max_ms:
            alts.append(self._move(S.TRANSPORTAR, "marcador", f"alternativa: pulso más corto "
                                   f"({short} ms máx.)", "mover", marker=marker.id, cap=short))
        return self._emit(st, now, option, alts, settled=False)

    # -- 7. Soltar -------------------------------------------------------------------------

    def _depositar(self, st, percept, now):
        c = self.params.c
        if st.phase == "abrir":
            return self._emit(st, now, self._servo(
                S.DEPOSITAR, GRIPPER_OPEN_DEG, "soltar: abrir la garra a 60° en la estación",
                "abrir_soltar"))
        if st.phase == "retroceder":
            if st.frames < 1:
                return self._wait(st, "esperando una imagen nueva tras abrir la garra")
            ms = c["release_back_ms"]
            return self._emit(st, now, self._pulse(
                S.DEPOSITAR, "atras", ms, f"soltar: retroceder {ms} ms (tabla medida)",
                "retro_soltar"))
        if st.phase == "fin":
            return self._finish(st, now, "completado",
                                "pieza soltada en la estación y retroceso hecho; robot "
                                "detenido (depósito no verificado físicamente)")
        return self._abort(st, now, f"fase_desconocida: depositar/{st.phase}")


__all__ = [
    "ACTUATION_KINDS", "BehaviorMachine", "BehaviorParams", "BehaviorState", "Discarded",
    "default_config", "ms_for_effect", "params_from_config", "turn_plan", "validate_config",
]
