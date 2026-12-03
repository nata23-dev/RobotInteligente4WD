"""Heurística (módulo M4): máquina de estados pura que decide la ETAPA.

``step(state, percept, last_outcome, now, params) -> (state, Decision)`` es una
función pura: mismo estado y entradas ⇒ misma salida; no lee el reloj, no hace
E/S, no usa ``random`` y no muta sus entradas (el estado es inmutable). No
define duraciones de pulso: emite ``MotionCaps`` (topes) y la difusa (M3) elige
patrón y duración. Solo el Runner (M5) ejecuta.

Reglas de oro (defensa en profundidad, ver ``docs/HEURISTICA_Y_SIMULACION.md``):

* Nunca se recoge una figura cuya forma no esté confirmada (I3).
* Nunca se ordena una segunda actuación sin el ``ActuationOutcome`` de la
  anterior (I2). Una orden que el Runner NO ejecutó (difusa sin movimiento,
  modo sombra, propuesta rechazada…) se informa con
  ``HeuristicMachine.on_not_executed`` (gancho del Protocol de M5): libera la
  orden y registra que no hubo pulso. Solo como respaldo, si el gancho no se
  llama, un ``MOVE`` se da por no ejecutado al llegar un ``Percept`` posterior
  sin resultado; ambos cuentan en ``max_no_motion`` y el respaldo nunca aplica
  a servos.
* Todo aborto es terminal hasta ``reset()`` (I5); un cambio de generación,
  procedencia o revisión visual nunca reanuda un ciclo (I6). ``PAUSADO``
  (cambio de ámbito antes de actuar) emite ``ABORT`` con
  ``pausa_por_cambio_de_ambito`` para que el Runner termine de inmediato.
* VERIFICAR es puramente visual y sin movimiento: no confirma un depósito
  físico; si no se confirma, termina con ``ABORT
  verificacion_visual_no_confirmada`` (nunca se inventa éxito).
* El destino depende solo de la forma (I8): ``destination_for_shape(label)``.
* Con ``camara_real`` (o ``fixture_prueba``) los parámetros sin calibrar dan
  ``WAIT`` explícito; los valores de ejemplo solo existen con ``simulacion``.

``ai.heuristics.Stage`` (marcador de la fase 01) se conserva porque lo consume
``tests/test_contracts.py`` (módulo M1); la heurística usa ``BehaviorStage``.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass, field, replace
from enum import Enum
import math
import numbers
import threading
import types

from app import autonomy_config
from app.contract_adapters import destination_for_shape
from app.contracts import (
    CORE_PATTERNS,
    PULSE_MS_MAX,
    PULSE_MS_MIN,
    SHAPES,
    ActionKind,
    ActuationOutcome,
    BehaviorStage,
    Decision,
    ModelIdentity,
    MotionCaps,
    Percept,
    ServoIntent,
)


class Stage(str, Enum):
    """Marcador heredado de la fase 01 (no lo usa la heurística; ver docstring)."""

    UNAVAILABLE = 'Pendiente de implementación y validación'
    IDLE = 'Inactivo'
    FAULT = 'Falla'


S = BehaviorStage
TERMINAL = (S.ABORTADO, S.COMPLETADO, S.PAUSADO)
# Etapas de movimiento y el perfil que usan (BUSCAR no mueve: sin barrido ciego).
MOVE_PROFILES = ("reconocimiento", "alineacion", "aproximacion", "final", "marcador")
# Rango físico de la garra (firmware): el Runner vuelve a validar con config["servos"].
GRIPPER_RANGE = (35, 60)
NO_SIM = "simulacion"

# EJEMPLOS DE SIMULACIÓN: NO son mediciones. Solo se usan con procedencia
# "simulacion" cuando el parámetro real es nulo, y la Decision lo rotula con
# "[ejemplo_simulacion]". Con cámara real ⇒ WAIT explícito.
SIMULATION_EXAMPLES = types.MappingProxyType(
    {
        "size_norm_far": 0.16,
        "size_norm_grip": 0.30,
        "marker_size_norm_deposit": 0.40,
        "grip_plan": types.MappingProxyType({"abrir": 60, "cerrar": 38}),
        "deposit_plan": types.MappingProxyType({"abrir": 60}),
    }
)
EXAMPLE_TAG = " [ejemplo_simulacion]"

# ---------------------------------------------------------------------------
# Configuración (sección opaca "heuristic" de autonomy.local.json)
# ---------------------------------------------------------------------------


def default_config() -> dict:
    """Valores iniciales de diseño, **sin calibrar** (no son mediciones)."""
    return {
        "calibrated": False,
        "cycles": 1,
        "min_confirmed_frames": 3,
        "search_timeout_s": 30.0,
        "recognition_timeout_s": 20.0,
        "stage_timeout_s": 60.0,
        "outcome_timeout_s": 10.0,
        "max_target_losses": 2,
        "max_no_effect": 2,
        "max_no_motion": 4,
        "max_realign": 3,
        "max_invalid_frames": 2,
        "ex_tolerance": 0.15,
        "no_motion_ex_factor": 2.0,
        "realign_ex": 0.45,
        "grip_ex_tolerance": 0.25,
        "ambiguity_ratio": 0.85,
        "uncertain_stable_frames": 5,
        "on_recognition_exhausted": "abortar",
        "recognition_approach": {"enabled": True, "max_pulses": 4, "max_ms_total": 480},
        "profiles": {
            "reconocimiento": {"max_ms": 120, "patterns": ["adelante"]},
            "alineacion": {
                "max_ms": 150,
                "patterns": ["girar_izquierda", "girar_derecha", "izquierda", "derecha"],
            },
            "aproximacion": {
                "max_ms": 200,
                "patterns": ["adelante", "girar_izquierda", "girar_derecha", "izquierda", "derecha"],
            },
            "final": {"max_ms": 100, "patterns": ["adelante", "izquierda", "derecha"]},
            "marcador": {
                "max_ms": 200,
                "patterns": ["adelante", "girar_izquierda", "girar_derecha", "izquierda", "derecha"],
            },
        },
        "marker_size_norm_deposit": None,
        # M6 (E2): tamaño del marcador "lejos" para la proximidad del Runner (sin calibrar).
        "marker_size_norm_far": None,
        "grip_plan": None,
        "grip_contact_deg": None,
        # Margen de apriete no validado físicamente; 0 no añade presión supuesta.
        "grip_squeeze_deg": 0,
        "deposit_plan": None,
        "transport_drop_frames": 5,
        "verify_frames": 2,
        "verify_max_frames": 8,
        "verify_timeout_s": 10.0,
        "verify_ex_tolerance": 0.35,
    }


_INT_KEYS = {
    "cycles": (1, 20),
    "min_confirmed_frames": (1, 30),
    "max_target_losses": (0, 20),
    "max_no_effect": (1, 20),
    "max_no_motion": (1, 50),
    "max_realign": (0, 20),
    "max_invalid_frames": (0, 20),
    "uncertain_stable_frames": (1, 100),
    "transport_drop_frames": (1, 100),
    "verify_frames": (1, 30),
    "verify_max_frames": (1, 200),
}
_NUM_KEYS = {
    "search_timeout_s": (0.1, 3600.0),
    "recognition_timeout_s": (0.1, 3600.0),
    "stage_timeout_s": (0.1, 3600.0),
    "outcome_timeout_s": (0.1, 600.0),
    "ex_tolerance": (0.01, 1.0),
    "no_motion_ex_factor": (1.0, 5.0),
    "realign_ex": (0.02, 2.0),
    "grip_ex_tolerance": (0.01, 1.0),
    "ambiguity_ratio": (0.1, 1.0),
    "verify_timeout_s": (0.1, 600.0),
    "verify_ex_tolerance": (0.01, 2.0),
}


def _cfg_int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"heuristic.{name}: entero entre {low} y {high}")
    return value


def _cfg_num(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"heuristic.{name}: número")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"heuristic.{name}: número finito entre {low} y {high}")
    return float(value)


def _merge(section, reference, name):
    if not isinstance(section, Mapping):
        raise ValueError(f"{name}: se esperaba un objeto")
    unknown = sorted(set(section) - set(reference))
    if unknown:
        raise ValueError(f"{name}: claves desconocidas {unknown}")
    out = copy.deepcopy(reference)
    for key, value in section.items():
        out[key] = copy.deepcopy(value)
    return out


def _plan(value, keys, name):
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != set(keys):
        raise ValueError(f"heuristic.{name}: objeto con exactamente {sorted(keys)} o null")
    low, high = GRIPPER_RANGE
    return {k: _cfg_int(value[k], low, high, f"{name}.{k}") for k in keys}


def validate_config(cfg) -> dict:
    """Valida la sección ``heuristic`` (vacía ⇒ valores por defecto).

    Las claves ausentes toman su valor por defecto; las desconocidas, los
    tipos incorrectos y los valores fuera de rango dan ``ValueError``. Devuelve
    una copia completa; nunca corrige en silencio.
    """
    reference = default_config()
    c = _merge({} if cfg is None else cfg, reference, "heuristic")
    if type(c["calibrated"]) is not bool:
        raise ValueError("heuristic.calibrated: booleano")
    for key, (low, high) in _INT_KEYS.items():
        _cfg_int(c[key], low, high, key)
    for key, (low, high) in _NUM_KEYS.items():
        c[key] = _cfg_num(c[key], low, high, key)
    if c["on_recognition_exhausted"] not in ("abortar", "lista_negra"):
        raise ValueError("heuristic.on_recognition_exhausted: 'abortar' o 'lista_negra'")
    if c["grip_ex_tolerance"] < c["ex_tolerance"]:
        raise ValueError("heuristic.grip_ex_tolerance no puede ser menor que ex_tolerance")
    if c["realign_ex"] <= c["grip_ex_tolerance"]:
        raise ValueError("heuristic.realign_ex debe superar grip_ex_tolerance")
    if c["verify_max_frames"] < c["verify_frames"]:
        raise ValueError("heuristic.verify_max_frames no puede ser menor que verify_frames")
    approach = _merge(c["recognition_approach"], reference["recognition_approach"],
                      "heuristic.recognition_approach")
    if type(approach["enabled"]) is not bool:
        raise ValueError("heuristic.recognition_approach.enabled: booleano")
    _cfg_int(approach["max_pulses"], 0, 20, "recognition_approach.max_pulses")
    _cfg_int(approach["max_ms_total"], 0, 5000, "recognition_approach.max_ms_total")
    c["recognition_approach"] = approach
    profiles = _merge(c["profiles"], reference["profiles"], "heuristic.profiles")
    for name in MOVE_PROFILES:
        entry = _merge(profiles[name], reference["profiles"][name], f"heuristic.profiles.{name}")
        _cfg_int(entry["max_ms"], PULSE_MS_MIN, PULSE_MS_MAX, f"profiles.{name}.max_ms")
        patterns = entry["patterns"]
        if (
            not isinstance(patterns, (list, tuple))
            or not patterns
            or any(p not in CORE_PATTERNS for p in patterns)
            or len(set(patterns)) != len(patterns)
        ):
            raise ValueError(
                f"heuristic.profiles.{name}.patterns: lista no vacía, sin repetidos, "
                f"de {CORE_PATTERNS}"
            )
        entry["patterns"] = list(patterns)
        profiles[name] = entry
    if profiles["reconocimiento"]["patterns"] != ["adelante"]:
        raise ValueError("heuristic.profiles.reconocimiento.patterns: solo ['adelante'] (avance corto)")
    # Más conservador al acercarse: el tope final no supera el de aproximación.
    if profiles["final"]["max_ms"] > profiles["aproximacion"]["max_ms"]:
        raise ValueError("heuristic.profiles: final.max_ms no puede superar aproximacion.max_ms")
    c["profiles"] = profiles
    if c["marker_size_norm_deposit"] is not None:
        value = _cfg_num(c["marker_size_norm_deposit"], 0.01, 1.5, "marker_size_norm_deposit")
        c["marker_size_norm_deposit"] = value
    if c["marker_size_norm_far"] is not None:
        # M6 (E2): extremo "lejos" de la proximidad del marcador (la usa el Runner, E1).
        far = _cfg_num(c["marker_size_norm_far"], 0.01, 1.5, "marker_size_norm_far")
        c["marker_size_norm_far"] = far
        deposit = c["marker_size_norm_deposit"]
        if deposit is not None and far >= deposit:
            raise ValueError("heuristic.marker_size_norm_far debe ser menor que "
                             "marker_size_norm_deposit")
    c["grip_plan"] = _plan(c["grip_plan"], ("abrir", "cerrar"), "grip_plan")
    _cfg_int(c["grip_squeeze_deg"], 0, 5, "grip_squeeze_deg")
    contacts = c["grip_contact_deg"]
    if contacts is not None:
        if not isinstance(contacts, Mapping) or set(contacts) - set(SHAPES):
            raise ValueError("heuristic.grip_contact_deg: mapa de figuras conocidas o null")
        for shape, angle in contacts.items():
            _cfg_int(angle, 35, 60, f"grip_contact_deg.{shape}")
            close = angle - c["grip_squeeze_deg"]
            _cfg_int(close, 35, 60, f"grip_contact_deg.{shape} - grip_squeeze_deg")
            if c["grip_plan"] is not None and close >= c["grip_plan"]["abrir"]:
                raise ValueError(f"heuristic.grip_contact_deg.{shape}: cerrar debe ser menor que abrir")
        c["grip_contact_deg"] = dict(contacts)
    c["deposit_plan"] = _plan(c["deposit_plan"], ("abrir",), "deposit_plan")
    if c["grip_plan"] is not None and c["grip_plan"]["cerrar"] >= c["grip_plan"]["abrir"]:
        raise ValueError("heuristic.grip_plan: 'cerrar' debe ser menor que 'abrir'")
    return c


def _freeze(value):
    if isinstance(value, Mapping):
        return types.MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True)
class HeuristicParams:
    """Parámetros efectivos (sección ``heuristic`` + límites de autonomía)."""

    heuristic: Mapping
    max_percept_age_s: float
    cycle_timeout_s: float
    global_max_ms: int
    max_pulses_per_stage: int
    max_ms_per_stage: int
    max_lost_frames: int
    frozen_frames: int
    min_crop_px: int | None
    classifier_max_age_s: float
    size_norm_far: float | None
    size_norm_grip: float | None
    grip_calibrated: bool
    expected_model: ModelIdentity | None = None

    def h(self, key):
        return self.heuristic[key]


def params_from_config(config: Mapping | None = None, model: ModelIdentity | None = None):
    """Construye ``HeuristicParams``.

    ``config`` puede ser: ``None`` (valores por defecto de autonomía), la
    configuración de autonomía completa (con ``schema_version``; se valida con
    ``app.autonomy_config.validate``) o solo la sección ``heuristic``.
    ``model``: identidad del modelo cargado (opcional). Si es nula, la
    heurística fija el modelo del primer consenso confirmado del objetivo y
    exige ese mismo modelo hasta el final del ciclo.
    """
    if model is not None and not isinstance(model, ModelIdentity):
        raise TypeError("model: ModelIdentity o None")
    full = autonomy_config.defaults()
    if config is not None:
        if not isinstance(config, Mapping):
            raise TypeError("config: mapeo de configuración")
        if "schema_version" in config:
            full = copy.deepcopy(dict(config))
        else:
            full["heuristic"] = copy.deepcopy(dict(config))
    full = autonomy_config.validate(full)
    heuristic = validate_config(full["heuristic"])
    limits, grip, classifier = full["limits"], full["grip"], full["classifier"]
    return HeuristicParams(
        heuristic=_freeze(heuristic),
        max_percept_age_s=float(limits["max_percept_age_s"]),
        cycle_timeout_s=float(limits["cycle_timeout_s"]),
        global_max_ms=limits["global_max_ms"],
        max_pulses_per_stage=limits["max_pulses_per_stage"],
        max_ms_per_stage=limits["max_ms_per_stage"],
        max_lost_frames=limits["max_lost_frames"],
        frozen_frames=full["visual_feedback"]["frozen_frames"],
        min_crop_px=classifier["min_crop_px"],
        classifier_max_age_s=float(classifier["max_age_s"]),
        size_norm_far=grip["size_norm_far"],
        size_norm_grip=grip["size_norm_grip"],
        grip_calibrated=grip["calibrated"],
        expected_model=model,
    )


# ---------------------------------------------------------------------------
# Estado (inmutable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pending:
    """Actuación emitida que espera su ``ActuationOutcome``."""

    kind: str  # 'drive' | 'servo' | 'enable' (como ActuationOutcome.kind)
    issued_at: float
    stage: BehaviorStage
    caps: MotionCaps | None = None
    servo: ServoIntent | None = None


@dataclass(frozen=True)
class HeuristicState:
    stage: BehaviorStage = S.INACTIVO
    cycle: int = 0  # ciclos completados
    actions: int = 0  # actuaciones emitidas desde el último reset
    cycle_started_at: float | None = None
    stage_started_at: float | None = None
    last_now: float | None = None
    scope: tuple | None = None  # (generation, vision_revision, provenance) del ciclo
    target_track: int | None = None
    target_label: str | None = None
    target_model: ModelIdentity | None = None
    target_marker: int | None = None
    blacklist: frozenset = frozenset()
    pending: Pending | None = None
    last_decision_key: tuple | None = None  # Decision de actuación que creó ``pending``
    last_outcome_key: tuple | None = None
    last_action_at: float | None = None
    last_frame_id: int | None = None
    last_digest: str | None = None
    frozen_count: int = 0
    budgets: tuple = ()  # ((etapa, pulsos, ms_ordenados), ...)
    approach_pulses: int = 0
    approach_ms: int = 0
    uncertain_streak: int = 0
    lost_frames: int = 0
    losses: int = 0
    no_effect: int = 0
    no_motion: int = 0
    realigns: int = 0
    invalid_frames: int = 0
    allow_back: bool = False
    released: bool = False  # la última orden no se ejecutó (no hubo pulso)
    not_executed_reason: str | None = None  # motivo de esa no ejecución (gancho o respaldo)
    not_executed_count: int = 0  # órdenes no ejecutadas informadas en el ciclo (registro)
    servo_step: int = 0
    verify_ok: int = 0
    verify_frames_seen: int = 0
    verify_out_of_roi: int = 0
    verify_last_frame: int | None = None
    transport_missing: int = 0
    abort_reason: str | None = None
    abort_stage: BehaviorStage | None = None
    notes: tuple = field(default=(), compare=False)

    def budget(self, stage: BehaviorStage) -> tuple:
        for name, pulses, ms in self.budgets:
            if name == stage.value:
                return pulses, ms
        return 0, 0


def initial_state(config: Mapping | None = None) -> HeuristicState:
    """Estado inicial (INACTIVO). ``config`` solo se valida."""
    if config is not None:
        params_from_config(config)
    return HeuristicState()


# ---------------------------------------------------------------------------
# Constructores de Decision
# ---------------------------------------------------------------------------


def _text(reason: str) -> str:
    reason = str(reason).strip() or "sin_motivo"
    return reason if len(reason) <= 200 else reason[:197] + "..."


def _wait(state, reason):
    return Decision(state.stage, ActionKind.WAIT, None, None, None, None, None, _text(reason))


def _abort(state, reason, now=None):
    reason = _text(reason)
    if not isinstance(state, HeuristicState):
        state = HeuristicState()
    if state.stage is S.ABORTADO:
        reason = state.abort_reason or reason
    else:
        state = replace(
            state, stage=S.ABORTADO, abort_reason=reason, abort_stage=state.stage, pending=None,
            last_now=now if isinstance(now, float) else state.last_now,
        )
    decision = Decision(
        S.ABORTADO, ActionKind.ABORT, None, None, None, None, None,
        _text(f"abortado (terminal hasta reset): {reason}"), abort_reason=reason,
    )
    return state, decision


PAUSE_REASON = "pausa_por_cambio_de_ambito"


def _pause(state, scope_reason, now):
    """Cambio de ámbito antes de actuar: PAUSADO terminal que emite ABORT explícito.

    El Runner (M5) trata ``WAIT`` como "seguir observando", así que una pausa
    con ``WAIT`` lo dejaría en bucle; con ``ABORT`` termina de inmediato. La
    etapa sigue siendo ``PAUSADO`` (nada se actuó) y solo ``reset()`` la deja.
    """
    if state.stage is not S.PAUSADO:
        state = replace(
            state, stage=S.PAUSADO, pending=None, abort_stage=state.stage,
            abort_reason=_text(f"{PAUSE_REASON}: {scope_reason} antes de actuar; requiere reset()"),
            last_now=now if isinstance(now, float) else state.last_now,
        )
    reason = state.abort_reason or PAUSE_REASON
    return state, Decision(
        S.PAUSADO, ActionKind.ABORT, None, None, None, None, None,
        _text(f"pausado (terminal hasta reset): {reason}"), abort_reason=reason,
    )


class _Goto:
    """Transición sin actuación; el bucle de ``step`` evalúa la nueva etapa."""

    __slots__ = ("state", "why")

    def __init__(self, state, why):
        self.state, self.why = state, why


def _goto(state, stage, now, why, **changes):
    reset = dict(
        stage=stage, stage_started_at=now, lost_frames=0, uncertain_streak=0, servo_step=0,
        verify_ok=0, verify_frames_seen=0, verify_out_of_roi=0, verify_last_frame=None,
        transport_missing=0, released=False, not_executed_reason=None,
    )
    reset.update(changes)  # los cambios explícitos prevalecen sobre los reinicios
    return _Goto(replace(state, **reset), why)


# ---------------------------------------------------------------------------
# Paso puro
# ---------------------------------------------------------------------------


def step(state, percept, last_outcome, now, params):
    """Un paso de la máquina. Cualquier excepción ⇒ ABORT seguro, sin reintento."""
    try:
        return _step(state, percept, last_outcome, now, params)
    except Exception as exc:  # noqa: BLE001 - frontera de seguridad: abortar, nunca reintentar
        return _abort(state, f"error_interno: {type(exc).__name__}: {exc}", None)


def _valid_now(now):
    return (
        not isinstance(now, bool)
        and isinstance(now, numbers.Real)
        and math.isfinite(float(now))
        and float(now) >= 0
    )


def _step(state, percept, last_outcome, now, params):
    if not isinstance(state, HeuristicState):
        return _abort(None, "entrada_invalida: estado de otro tipo")
    if not isinstance(params, HeuristicParams):
        return _abort(state, "entrada_invalida: params debe ser HeuristicParams")
    if not _valid_now(now):
        return _abort(state, "entrada_invalida: now no es un instante finito ≥ 0")
    now = float(now)
    if percept is not None and not isinstance(percept, Percept):
        return _abort(state, "entrada_invalida: percept debe ser Percept o None", now)
    if last_outcome is not None and not isinstance(last_outcome, ActuationOutcome):
        return _abort(state, "entrada_invalida: last_outcome debe ser ActuationOutcome o None", now)

    # Etapas terminales: nunca se reanudan solas (I5, I6).
    if state.stage is S.ABORTADO:
        return _abort(state, state.abort_reason or "abortado")
    if state.stage is S.COMPLETADO:
        return state, Decision(
            S.COMPLETADO, ActionKind.DONE, None, None, None, None, None,
            _text(f"{_done_text(state)}; requiere reset() para otro inicio"),
        )
    if state.stage is S.PAUSADO:
        return _pause(state, "cambio_de_ambito", None)
    if state.last_now is not None and now < state.last_now:
        return _abort(state, "reloj_no_monotonico", now)
    if state.stage is S.INACTIVO:
        state = replace(state, stage=S.BUSCAR, cycle_started_at=now, stage_started_at=now)
    state = replace(state, last_now=now)
    if now - state.cycle_started_at > params.cycle_timeout_s:
        return _abort(state, "ciclo_agotado: se superó limits.cycle_timeout_s", now)

    # 1) Resultado de la actuación anterior (I2).
    result = _consume_outcome(state, percept, last_outcome, now, params)
    if isinstance(result, tuple):
        return result
    state = result

    # 2) Compuerta de percepción (I1, I6, video congelado/atrasado).
    gate = _gate(state, percept, now, params)
    if isinstance(gate, tuple) and isinstance(gate[1], Decision):
        return gate
    state = gate

    # 3) Etapa (con transiciones encadenadas sin actuación).
    handlers = {
        S.BUSCAR: _buscar, S.RECONOCER: _reconocer, S.ALINEAR: _alinear,
        S.APROXIMAR: _aproximar, S.RECOGER: _recoger, S.TRANSPORTAR: _transportar,
        S.DEPOSITAR: _depositar, S.VERIFICAR: _verificar,
    }
    for _ in range(12):
        if state.stage in (S.ABORTADO, S.COMPLETADO):
            break
        out = handlers[state.stage](state, percept, now, params)
        if isinstance(out, _Goto):
            state = out.state
            continue
        return out
    if state.stage is S.COMPLETADO:
        return state, Decision(
            S.COMPLETADO, ActionKind.DONE, None, None, None, None, None, _text(_done_text(state)),
        )
    if state.stage is S.ABORTADO:
        return _abort(state, state.abort_reason or "abortado")
    return _abort(state, "error_interno: demasiadas transiciones encadenadas", now)


# ---------------------------------------------------------------------------
# Resultados de actuación
# ---------------------------------------------------------------------------

# Tabla de resultados de conducción (drive). Siempre ABORT: rechazada,
# video_congelado, timeout, cancelada. Nada se reenvía nunca.
ALWAYS_ABORT = ("rechazada", "video_congelado", "timeout", "cancelada")


def _outcome_key(o: ActuationOutcome) -> tuple:
    return (
        o.kind, o.status, o.accepted, o.pattern, o.ms,
        None if o.servo is None else (o.servo.name, o.servo.degrees),
        o.submitted_at, o.ack_at,
        None if o.observed is None else (o.observed.generation, o.observed.frame_id),
    )


def _consume_outcome(state, percept, outcome, now, params):
    key = None if outcome is None else _outcome_key(outcome)
    if key is not None and key == state.last_outcome_key:
        outcome = None  # ya consumido: el Runner lo repite, no es nuevo
    pending = state.pending
    if outcome is not None:
        if pending is None:
            return _abort(state, "resultado_sin_orden_pendiente: llegó un resultado que no "
                                 "corresponde a ninguna orden de la heurística", now)
        if outcome.submitted_at < pending.issued_at:
            outcome = None  # resultado atrasado de una orden anterior: se ignora
    if outcome is None:
        if pending is None:
            return state
        if (
            pending.kind == "drive"
            and percept is not None
            and percept.identity.scope == state.scope
            and percept.identity.received_at > pending.issued_at
        ):
            # RESPALDO (el Runner no llamó a on_not_executed): volvió a observar sin
            # informar pulso => se infiere que el MOVE no se ejecutó (difusa sin movimiento).
            no_motion = state.no_motion + 1
            if no_motion > params.h("max_no_motion"):
                return _abort(state, "difusa_sin_movimiento_repetido: el MOVE no se ejecutó "
                                     f"{no_motion} veces seguidas", now)
            return replace(state, pending=None, no_motion=no_motion, released=True,
                           not_executed_reason=INFERRED_NOT_EXECUTED,
                           not_executed_count=state.not_executed_count + 1,
                           notes=_note(state, f"no_ejecutada:{INFERRED_NOT_EXECUTED}"))
        if now - pending.issued_at > params.h("outcome_timeout_s"):
            return _abort(state, "sin_resultado_de_actuacion: venció outcome_timeout_s", now)
        return state, _wait(state, f"esperando_resultado: falta el ActuationOutcome de la orden "
                                   f"{pending.kind} anterior (I2)")

    # Resultado nuevo de la orden pendiente: comprobación de coherencia.
    if outcome.kind != pending.kind:
        return _abort(state, f"resultado_inconsistente: se esperaba {pending.kind}, "
                             f"llegó {outcome.kind}", now)
    if pending.kind == "drive":
        caps = pending.caps
        if outcome.pattern not in caps.allowed_patterns or outcome.ms > caps.max_ms:
            return _abort(state, "resultado_inconsistente: el pulso ejecutado no respeta los "
                                 "topes de la Decision", now)
    elif outcome.servo != pending.servo:
        return _abort(state, "resultado_inconsistente: servo distinto al ordenado", now)
    state = replace(state, pending=None, last_outcome_key=key, no_motion=0, released=False,
                    not_executed_reason=None)
    status = outcome.status
    if pending.kind in ("servo", "enable"):
        if status != "ok" or not outcome.accepted:
            return _abort(state, f"resultado_servo_{status}: sin reintento", now)
        return replace(state, servo_step=state.servo_step + 1)
    if status in ALWAYS_ABORT or not outcome.accepted:
        return _abort(state, f"resultado_{status}: la orden no se reenvía", now)
    if status == "ok":
        return replace(state, no_effect=0, allow_back=False)
    if status == "sin_efecto":
        no_effect = state.no_effect + 1
        if no_effect > params.h("max_no_effect"):
            return _abort(state, f"sin_efecto_repetido: {no_effect} pulsos sin efecto", now)
        return replace(state, no_effect=no_effect)
    if status == "sobrepaso":
        return replace(state, allow_back=True)
    if status == "frame_invalido":
        invalid = state.invalid_frames + 1
        if invalid > params.h("max_invalid_frames"):
            return _abort(state, f"frame_invalido_repetido: {invalid}", now)
        return replace(state, invalid_frames=invalid)
    if status == "objetivo_perdido":
        losses = state.losses + 1
        if losses > params.h("max_target_losses"):
            return _abort(state, f"objetivo_perdido_repetido: {losses} pérdidas", now)
        if state.stage in (S.RECONOCER, S.ALINEAR, S.APROXIMAR):
            return _goto(state, S.BUSCAR, now, "objetivo_perdido", losses=losses,
                         target_track=None, target_label=None, target_model=None).state
        return replace(state, losses=losses)
    return _abort(state, f"resultado_desconocido: {status}", now)


# ---------------------------------------------------------------------------
# Compuerta de percepción
# ---------------------------------------------------------------------------


def _scope_change_reason(old, new):
    if old[0] != new[0]:
        return "cambio_de_generacion"
    if old[1] != new[1]:
        return "cambio_de_revision_visual"
    return "cambio_de_procedencia"


def _gate(state, percept, now, params):
    if percept is None:
        return state, _wait(state, "sin_percepcion: no hay Percept disponible")
    identity = percept.identity
    if state.scope is None:
        state = replace(state, scope=identity.scope)
    elif identity.scope != state.scope:
        reason = _scope_change_reason(state.scope, identity.scope)
        if state.actions == 0 and state.cycle == 0:
            # Nada se ha actuado: pausa terminal (ABORT explícito; requiere reset()).
            return _pause(state, reason, now)
        return _abort(state, f"{reason}: la reconexión no reanuda el ciclo (I6)", now)
    if identity.age(now) > params.max_percept_age_s:
        return state, _wait(state, "percepcion_obsoleta: edad mayor que max_percept_age_s (I1)")
    if state.last_frame_id is not None and identity.frame_id < state.last_frame_id:
        return state, _wait(state, "percepcion_atrasada: frame_id anterior al último visto")
    digest = identity.content_digest
    if (
        digest is not None
        and digest == state.last_digest
        and state.last_frame_id is not None
        and identity.frame_id > state.last_frame_id
    ):
        frozen = state.frozen_count + 1
        if frozen + 1 >= params.frozen_frames:
            return _abort(state, f"video_congelado: {frozen + 1} fotogramas con el mismo "
                                 "content_digest", now)
        state = replace(state, frozen_count=frozen, last_frame_id=identity.frame_id)
        return state, _wait(state, "posible_video_congelado: contenido idéntico al anterior")
    if digest != state.last_digest:
        state = replace(state, frozen_count=0)
    return replace(state, last_frame_id=identity.frame_id, last_digest=digest)


def _fresh_for_action(state, percept):
    """Ciclo Observar→Decidir→pulso→imagen nueva: no actuar con imágenes previas."""
    return state.last_action_at is None or percept.identity.received_at > state.last_action_at


def _is_sim(percept):
    return percept.identity.provenance == NO_SIM


# ---------------------------------------------------------------------------
# Emisión de actuaciones (I2, I7)
# ---------------------------------------------------------------------------


def _stage_cap(state, params, profile, stage, extra_limit=None):
    """Tope de la orden: min(perfil, global, restante de la etapa[, extra])."""
    pulses, used = state.budget(stage)
    if pulses >= params.max_pulses_per_stage:
        return None
    cap = min(
        params.h("profiles")[profile]["max_ms"],
        params.global_max_ms,
        params.max_ms_per_stage - used,
    )
    if extra_limit is not None:
        cap = min(cap, extra_limit)
    return cap if cap >= PULSE_MS_MIN else None


def _charge(state, stage, ms):
    budgets = dict((name, (p, m)) for name, p, m in state.budgets)
    pulses, used = budgets.get(stage.value, (0, 0))
    budgets[stage.value] = (pulses + 1, used + ms)
    return tuple(sorted((name, p, m) for name, (p, m) in budgets.items()))


def _emit_move(state, now, profile, cap, patterns, reason, track_id=None, marker_id=None):
    caps = MotionCaps(cap, tuple(patterns))
    decision = Decision(state.stage, ActionKind.MOVE, profile, track_id, marker_id, caps, None,
                        _text(reason))
    state = replace(
        state,
        pending=Pending("drive", now, state.stage, caps=caps),
        last_decision_key=_decision_key(decision),
        budgets=_charge(state, state.stage, cap),
        actions=state.actions + 1,
        last_action_at=now,
        allow_back=False,
        released=False,
        not_executed_reason=None,
    )
    return state, decision


def _emit_servo(state, now, kind, intent, reason):
    decision = Decision(state.stage, kind, None, None, None, None, intent, _text(reason))
    pending_kind = "enable" if kind is ActionKind.ENABLE_SERVO else "servo"
    state = replace(
        state,
        pending=Pending(pending_kind, now, state.stage, servo=intent),
        last_decision_key=_decision_key(decision),
        actions=state.actions + 1,
        last_action_at=now,
        released=False,
        not_executed_reason=None,
    )
    return state, decision


def _patterns(params, profile, allow_back=False):
    patterns = list(params.h("profiles")[profile]["patterns"])
    if allow_back and "atras" not in patterns:
        patterns.append("atras")  # tras un 'sobrepaso' se permite retroceder
    return patterns


def _budget_abort(state, now):
    return _abort(state, f"presupuesto_de_etapa_agotado: {state.stage.value} (I7)", now)


# ---------------------------------------------------------------------------
# Utilidades de objetivo
# ---------------------------------------------------------------------------


def _timeout(state, now, seconds):
    return now - state.stage_started_at > seconds


def _candidates(percept, blacklist):
    return [
        t for t in percept.targets
        if t.confirmed_frames >= 1 and t.track_id not in blacklist
        and t.shape.state != "rechazada"
    ]


def _best(targets):
    return min(targets, key=lambda t: (-t.size_norm, abs(t.ex), t.track_id))


def _target_missing(state, now, params):
    lost = state.lost_frames + 1
    if lost <= params.max_lost_frames:
        return replace(state, lost_frames=lost), _wait(
            replace(state, lost_frames=lost), f"objetivo_no_visible: {lost} percepciones seguidas"
        )
    losses = state.losses + 1
    if losses > params.h("max_target_losses"):
        return _abort(state, f"objetivo_perdido_repetido: {losses} pérdidas", now)
    return _goto(state, S.BUSCAR, now, "objetivo_perdido", losses=losses, target_track=None,
                 target_label=None, target_model=None)


def _shape_valid(state, percept, target, now, params):
    model = params.expected_model or state.target_model or target.shape.model
    return target.shape.is_valid_for(
        percept.identity, target.track_id, model, now, params.classifier_max_age_s
    )


def _shape_problem(state, target, now):
    """Rechazo (lista negra) o contradicción de forma (ABORT) durante el ciclo."""
    shape = target.shape
    if shape.state == "rechazada":
        return _goto(state, S.BUSCAR, now, "rechazada", target_track=None, target_label=None,
                     target_model=None, blacklist=state.blacklist | {target.track_id})
    if (
        shape.state == "confirmada"
        and state.target_label is not None
        and shape.label != state.target_label
    ):
        return _abort(state, f"forma_inconsistente: {state.target_label} → {shape.label}", now)
    return None


def _realign(state, now, params, why):
    realigns = state.realigns + 1
    if realigns > params.h("max_realign"):
        return _abort(state, f"realineacion_excesiva: {realigns}", now)
    return _goto(state, S.ALINEAR, now, why, realigns=realigns)


# ---------------------------------------------------------------------------
# Etapas
# ---------------------------------------------------------------------------


def _buscar(state, percept, now, params):
    rejected = {t.track_id for t in percept.targets if t.shape.state == "rechazada"}
    if rejected - state.blacklist:
        state = replace(state, blacklist=state.blacklist | rejected)
    candidates = _candidates(percept, state.blacklist)
    if not candidates:
        if _timeout(state, now, params.h("search_timeout_s")):
            return _abort(state, "busqueda_agotada: sin candidatos (v1 no admite barrido a "
                                 "ciegas)", now)
        return state, _wait(state, "sin_candidatos: esperando un track confirmado (sin barrido "
                                   "a ciegas en contratos v1)")
    best = _best(candidates)
    return _goto(state, S.RECONOCER, now, "candidato", target_track=best.track_id,
                 target_label=None, target_model=None, approach_pulses=0, approach_ms=0)


def _recognition_exhausted(state, now, params, why):
    """I4: presupuesto/cancelación de reconocimiento ⇒ abandono documentado."""
    if params.h("on_recognition_exhausted") == "lista_negra":
        return _goto(state, S.BUSCAR, now, why, target_track=None, target_label=None,
                     target_model=None, blacklist=state.blacklist | {state.target_track})
    return _abort(state, f"reconocimiento_abandonado: {why} (I4)", now)


def _reconocer(state, percept, now, params):
    target = percept.target(state.target_track)
    if target is None:
        return _target_missing(state, now, params)
    state = replace(state, lost_frames=0)
    problem = _shape_problem(state, target, now)
    if problem is not None:
        return problem
    if _timeout(state, now, params.h("recognition_timeout_s")):
        return _recognition_exhausted(state, now, params, "tiempo_de_reconocimiento_agotado")
    if target.confirmed_frames < params.h("min_confirmed_frames"):
        return state, _wait(state, f"confirmando_candidato: {target.confirmed_frames} de "
                                   f"{params.h('min_confirmed_frames')} fotogramas")
    shape = target.shape
    if shape.state == "confirmada":
        valid, code = _shape_valid(state, percept, target, now, params)
        if valid:
            return _goto(state, S.ALINEAR, now, "forma_confirmada", target_label=shape.label,
                         target_model=params.expected_model or shape.model)
        return state, _wait(state, f"consenso_no_valido: {code}")
    streak = state.uncertain_streak + 1 if shape.state == "incierta" else 0
    state = replace(state, uncertain_streak=streak)
    if streak >= params.h("uncertain_stable_frames"):
        return _recognition_exhausted(state, now, params, "incierta_estable")
    if shape.state == "sin_modelo":
        return state, _wait(state, "figura_pendiente_de_clasificacion_cnn: sin modelo")
    # Acercamiento de reconocimiento: solo en simulación y con recorte pequeño.
    if not _is_sim(percept):
        return state, _wait(state, "esperando_consenso: acercamiento de reconocimiento "
                                   "deshabilitado con cámara real")
    approach = params.h("recognition_approach")
    if not approach["enabled"] or params.min_crop_px is None:
        return state, _wait(state, "esperando_consenso: sin acercamiento (min_crop_px nulo o "
                                   "deshabilitado)")
    crop = shape.crop_px if shape.crop_px > 0 else min(target.box[2], target.box[3])
    if crop >= params.min_crop_px:
        return state, _wait(state, "esperando_consenso: el recorte ya alcanza min_crop_px")
    others = [t for t in _candidates(percept, state.blacklist) if t.track_id != target.track_id]
    if any(t.size_norm >= params.h("ambiguity_ratio") * target.size_norm for t in others):
        return state, _wait(state, "ambiguedad_entre_tracks: acercamiento cancelado")
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    remaining = approach["max_ms_total"] - state.approach_ms
    if state.approach_pulses >= approach["max_pulses"] or remaining < PULSE_MS_MIN:
        return _recognition_exhausted(state, now, params, "presupuesto_de_reconocimiento_agotado")
    cap = _stage_cap(state, params, "reconocimiento", S.RECONOCER, remaining)
    if cap is None:
        return _recognition_exhausted(state, now, params, "presupuesto_de_reconocimiento_agotado")
    state = replace(state, approach_pulses=state.approach_pulses + 1,
                    approach_ms=state.approach_ms + cap)
    return _emit_move(state, now, "reconocimiento", cap, _patterns(params, "reconocimiento"),
                      "acercamiento_de_reconocimiento (simulación; no autoriza RECOGER)",
                      track_id=target.track_id)


def _alinear(state, percept, now, params):
    target = percept.target(state.target_track)
    if target is None:
        return _target_missing(state, now, params)
    state = replace(state, lost_frames=0)
    problem = _shape_problem(state, target, now)
    if problem is not None:
        return problem
    tolerance = params.h("ex_tolerance")
    if state.released and state.not_executed_reason in SETTLED_REASONS:
        # La difusa no movió porque ya está alineada (zona_muerta/en_rango, informado por
        # on_not_executed) o, como respaldo, se infirió sin motivo: banda algo mayor.
        tolerance *= params.h("no_motion_ex_factor")
    if abs(target.ex) <= tolerance:
        return _goto(state, S.APROXIMAR, now, "alineado")
    if _timeout(state, now, params.h("stage_timeout_s")):
        return _abort(state, "tiempo_de_etapa_agotado: alinear", now)
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    cap = _stage_cap(state, params, "alineacion", S.ALINEAR)
    if cap is None:
        return _budget_abort(state, now)
    return _emit_move(state, now, "alineacion", cap,
                      _patterns(params, "alineacion", state.allow_back),
                      f"alinear: |ex|={abs(target.ex):.3f} > {tolerance:.3f}",
                      track_id=target.track_id)


def _grip_geometry(percept, params):
    far, grip = params.size_norm_far, params.size_norm_grip
    if _is_sim(percept):
        tag = ""
        if far is None:
            far, tag = SIMULATION_EXAMPLES["size_norm_far"], EXAMPLE_TAG
        if grip is None:
            grip, tag = SIMULATION_EXAMPLES["size_norm_grip"], EXAMPLE_TAG
        if far >= grip:
            return None
        return far, grip, tag
    if far is None or grip is None or not params.grip_calibrated:
        return None
    return far, grip, ""


def _aproximar(state, percept, now, params):
    geometry = _grip_geometry(percept, params)
    if geometry is None:
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "geometria_de_agarre_sin_calibrar", now)
        return state, _wait(state, "geometria_de_agarre_sin_calibrar: size_norm_far/grip nulos "
                                   "o grip.calibrated falso")
    far, grip, tag = geometry
    target = percept.target(state.target_track)
    if target is None:
        return _target_missing(state, now, params)
    state = replace(state, lost_frames=0)
    problem = _shape_problem(state, target, now)
    if problem is not None:
        return problem
    if abs(target.ex) > params.h("realign_ex"):
        return _realign(state, now, params, "desalineado_al_aproximar")
    if target.size_norm >= grip:
        if abs(target.ex) > params.h("grip_ex_tolerance"):
            return _realign(state, now, params, "desalineado_en_rango")
        if target.in_grip_roi:
            return _goto(state, S.RECOGER, now, "en_rango_de_agarre")
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "objetivo_fuera_de_roi_de_agarre", now)
        return state, _wait(state, "objetivo_fuera_de_roi_de_agarre" + tag)
    if _timeout(state, now, params.h("stage_timeout_s")):
        return _abort(state, "tiempo_de_etapa_agotado: aproximar", now)
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    profile = "aproximacion" if target.size_norm < far else "final"
    cap = _stage_cap(state, params, profile, S.APROXIMAR)
    if cap is None:
        return _budget_abort(state, now)
    return _emit_move(state, now, profile, cap, _patterns(params, profile, state.allow_back),
                      f"aproximar ({profile}): size_norm={target.size_norm:.3f}" + tag,
                      track_id=target.track_id)


def _servo_plan(percept, params, key):
    plan = params.h(key)
    if plan is not None:
        return plan, ""
    if _is_sim(percept):
        return SIMULATION_EXAMPLES[key], EXAMPLE_TAG
    return None, ""


def grip_ready(state, percept, target, now, params) -> tuple[bool, str]:
    """Condiciones I3 para RECOGER; devuelve (permitido, motivo del primer fallo)."""
    if target is None:
        return False, "objetivo_no_visible"
    if target.track_id != state.target_track:
        return False, "track_distinto"
    shape = target.shape
    if shape.state != "confirmada":
        return False, f"forma_no_confirmada: {shape.state}"
    if shape.label not in SHAPES or shape.label != state.target_label:
        return False, "etiqueta_no_coincide_con_el_objetivo"
    valid, code = _shape_valid(state, percept, target, now, params)
    if not valid:
        return False, f"consenso_no_valido: {code}"
    if not target.in_grip_roi:
        return False, "fuera_de_roi_de_agarre"
    if abs(target.ex) > params.h("grip_ex_tolerance"):
        return False, "alineacion_fuera_de_tolerancia"
    return True, "ok"


def _recoger(state, percept, now, params):
    plan, tag = _servo_plan(percept, params, "grip_plan")
    if plan is None:
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "plan_de_garra_sin_calibrar", now)
        return state, _wait(state, "plan_de_garra_sin_calibrar: heuristic.grip_plan nulo")
    contacts = params.h("grip_contact_deg")
    if contacts is not None and state.target_label in contacts:
        close = contacts[state.target_label] - params.h("grip_squeeze_deg")
        if close >= plan["abrir"]:
            raise ValueError(f"heuristic.grip_contact_deg.{state.target_label}: cerrar debe ser menor que abrir")
        plan = dict(plan, cerrar=close)
    steps = (
        (ActionKind.ENABLE_SERVO, ServoIntent("garra", plan["abrir"]), "activar_garra"),
        (ActionKind.SERVO, ServoIntent("garra", plan["abrir"]), "abrir_garra"),
        (ActionKind.SERVO, ServoIntent("garra", plan["cerrar"]), "cerrar_garra"),
    )
    if state.servo_step >= len(steps):
        # Cerrar la garra NO confirma agarre: paso lógico; VERIFICAR es visual.
        return _goto(state, S.TRANSPORTAR, now, "garra_cerrada_sin_confirmar_agarre")
    target = percept.target(state.target_track)
    ready, why = grip_ready(state, percept, target, now, params)
    if not ready:
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, f"recoger_no_autorizado: {why} (I3)", now)
        return state, _wait(state, f"recoger_no_autorizado: {why} (I3)")
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    kind, intent, name = steps[state.servo_step]
    return _emit_servo(state, now, kind, intent,
                       f"{name} {intent.degrees}° (forma {state.target_label} confirmada)" + tag)


def _destination_markers(state, percept):
    station = destination_for_shape(state.target_label)  # I8: solo por forma
    markers = [m for m in percept.markers if m.valid and m.station == station]
    return station, sorted(markers, key=lambda m: (-m.size_norm, m.id))


def _deposit_range(percept, params):
    value = params.h("marker_size_norm_deposit")
    if value is not None:
        return value, ""
    if _is_sim(percept):
        return SIMULATION_EXAMPLES["marker_size_norm_deposit"], EXAMPLE_TAG
    return None, ""


def _transportar(state, percept, now, params):
    if any(t.in_grip_roi for t in percept.targets):
        state = replace(state, transport_missing=0)
    else:
        missing = state.transport_missing + 1
        if missing > params.h("transport_drop_frames"):
            return _abort(state, "objeto_no_visible_en_garra durante el transporte "
                                 "(estimación visual)", now)
        state = replace(state, transport_missing=missing)
    station, markers = _destination_markers(state, percept)
    threshold, tag = _deposit_range(percept, params)
    if threshold is None:
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "rango_de_deposito_sin_calibrar", now)
        return state, _wait(state, "rango_de_deposito_sin_calibrar: marker_size_norm_deposit nulo")
    if _timeout(state, now, params.h("stage_timeout_s")):
        return _abort(state, "tiempo_de_etapa_agotado: transportar", now)
    if not markers:
        return state, _wait(state, f"marcador_destino_no_visible: estación {station} (sin "
                                   "barrido a ciegas)")
    marker = markers[0]
    if marker.size_norm >= threshold and abs(marker.ex) <= params.h("ex_tolerance"):
        return _goto(state, S.DEPOSITAR, now, "en_rango_de_deposito", target_marker=marker.id)
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    cap = _stage_cap(state, params, "marcador", S.TRANSPORTAR)
    if cap is None:
        return _budget_abort(state, now)
    return _emit_move(state, now, "marcador", cap, _patterns(params, "marcador", state.allow_back),
                      f"transportar a {station} (marcador {marker.id}, por forma "
                      f"{state.target_label})" + tag, marker_id=marker.id)


def _depositar(state, percept, now, params):
    plan, tag = _servo_plan(percept, params, "deposit_plan")
    if plan is None:
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "plan_de_deposito_sin_calibrar", now)
        return state, _wait(state, "plan_de_deposito_sin_calibrar: heuristic.deposit_plan nulo")
    if state.servo_step >= 1:
        return _goto(state, S.VERIFICAR, now, "garra_abierta_en_estacion")
    station, markers = _destination_markers(state, percept)
    if not any(m.id == state.target_marker for m in markers):
        if _timeout(state, now, params.h("stage_timeout_s")):
            return _abort(state, "marcador_destino_no_visible al depositar", now)
        return state, _wait(state, f"marcador_destino_no_visible: {station}")
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras la última actuación")
    intent = ServoIntent("garra", plan["abrir"])
    return _emit_servo(state, now, ActionKind.SERVO, intent,
                       f"depositar en {station}: abrir_garra {intent.degrees}°" + tag)


def _verificar(state, percept, now, params):
    """Verificación visual EN EL SITIO, sin ninguna orden de movimiento.

    Tras abrir la garra se cuentan fotogramas nuevos (cada uno una sola vez).
    Un fotograma confirma si el marcador de destino es visible y hay una figura
    compatible en la zona de la estación (``|ex - ex_marcador| <=
    verify_ex_tolerance``); además se registra si esa figura queda fuera de la
    ROI de agarre. ``verify_frames`` confirmaciones seguidas => éxito VISUAL;
    agotar ``verify_max_frames`` o ``verify_timeout_s`` => ABORT
    ``verificacion_visual_no_confirmada``. Sin moverse, una figura soltada justo
    delante y una aún sujeta pueden verse igual: no prueba un depósito físico.
    """
    station, markers = _destination_markers(state, percept)
    marker = next((m for m in markers if m.id == state.target_marker), None)
    if _timeout(state, now, params.h("verify_timeout_s")):
        return _abort(state, f"{VERIFY_FAIL}: venció verify_timeout_s sin "
                             f"{params.h('verify_frames')} confirmaciones visuales", now)
    if not _fresh_for_action(state, percept):
        return state, _wait(state, "esperando_imagen_nueva tras abrir la garra")
    frame_id = percept.identity.frame_id
    if state.verify_last_frame is not None and frame_id <= state.verify_last_frame:
        return state, _wait(state, "verificando: el fotograma ya se evaluó")
    in_zone = []
    if marker is not None:
        tolerance = params.h("verify_ex_tolerance")
        in_zone = [
            t for t in percept.targets
            if abs(t.ex - marker.ex) <= tolerance
            and not (t.shape.state == "confirmada" and t.shape.label != state.target_label)
        ]
    seen = state.verify_frames_seen + 1
    ok = state.verify_ok + 1 if in_zone else 0
    if not in_zone:
        out_of_roi = 0
    elif any(not t.in_grip_roi for t in in_zone):
        out_of_roi = state.verify_out_of_roi + 1
    else:
        out_of_roi = state.verify_out_of_roi
    state = replace(state, verify_ok=ok, verify_frames_seen=seen, verify_out_of_roi=out_of_roi,
                    verify_last_frame=frame_id)
    if ok >= params.h("verify_frames"):
        cycle = state.cycle + 1
        if cycle >= params.h("cycles"):
            return _goto(state, S.COMPLETADO, now, "verificacion_visual", cycle=cycle,
                         verify_ok=ok, verify_out_of_roi=out_of_roi)
        return _goto(
            state, S.BUSCAR, now, "nuevo_ciclo", cycle=cycle, cycle_started_at=now,
            blacklist=state.blacklist | {state.target_track}, target_track=None,
            target_label=None, target_model=None, target_marker=None, budgets=(),
            approach_pulses=0, approach_ms=0, losses=0, no_effect=0, realigns=0,
            invalid_frames=0, not_executed_count=0,
        )
    if seen >= params.h("verify_max_frames"):
        what = (f"marcador {station} no visible" if marker is None
                else "ninguna figura compatible en la zona de la estación")
        return _abort(state, f"{VERIFY_FAIL}: {what}; {ok} de {params.h('verify_frames')} "
                             f"seguidos tras {seen} fotogramas (sin movimiento)", now)
    return state, _wait(state, f"verificando en el sitio (visual, no física, sin movimiento): "
                               f"{ok} de {params.h('verify_frames')} seguidos; fotograma {seen} "
                               f"de {params.h('verify_max_frames')}")


def _done_text(state):
    roi = "sí" if state.verify_out_of_roi > 0 else "no observado"
    return ("completado: verificación visual en el sitio (no física, sin movimiento): figura en "
            f"la zona de la estación; fuera de la ROI de agarre: {roi}")


# ---------------------------------------------------------------------------
# Órdenes no ejecutadas (gancho on_not_executed del Runner)
# ---------------------------------------------------------------------------

VERIFY_FAIL = "verificacion_visual_no_confirmada"
INFERRED_NOT_EXECUTED = "inferida:percepcion_posterior_sin_resultado"
# Motivos que significan "la difusa considera que ya está": habilitan la banda
# ampliada de ALINEAR. El respaldo inferido conserva el comportamiento previo.
SETTLED_REASONS = ("difusa:zona_muerta", "difusa:en_rango", INFERRED_NOT_EXECUTED)
_MAX_NOTES = 20
_PENDING_KIND = {ActionKind.MOVE: "drive", ActionKind.SERVO: "servo",
                 ActionKind.ENABLE_SERVO: "enable"}


def _note(state, text):
    return (state.notes + (_text(text),))[-_MAX_NOTES:]


def not_executed(state, decision, reason, now, params):
    """Registra que una ``Decision`` de actuación NO se ejecutó (no hubo pulso).

    Pura: devuelve el nuevo estado. Solo libera la orden pendiente si
    ``decision`` coincide con ella (etapa, tipo, topes/servo y objetivo); una
    notificación ajena, repetida o sin orden pendiente se ignora y queda en
    ``notes``. ``sombra_sin_envio`` no cuenta como fallo; el resto cuenta en
    ``max_no_motion`` y al superarlo la máquina queda ABORTADA (el ``ABORT`` se
    emite en el siguiente ``decide``). Nunca reenvía nada ni lee el reloj.
    """
    if not isinstance(state, HeuristicState):
        raise TypeError("not_executed: estado de otro tipo")
    if not isinstance(params, HeuristicParams):
        return _abort(state, "entrada_invalida: params debe ser HeuristicParams")[0]
    if not isinstance(decision, Decision) or decision.kind not in _PENDING_KIND:
        return _abort(state, "entrada_invalida: on_not_executed requiere una Decision de "
                             "actuación")[0]
    if not isinstance(reason, str) or not reason.strip() or not _valid_now(now):
        return _abort(state, "entrada_invalida: on_not_executed requiere motivo y now finito")[0]
    now, reason = float(now), _text(reason)
    if state.stage in TERMINAL:
        return replace(state, notes=_note(state, f"no_ejecutada_ignorada(terminal):{reason}"))
    pending = state.pending
    matches = (
        pending is not None
        and state.last_decision_key == _decision_key(decision)
        and pending.kind == _PENDING_KIND[decision.kind]
        and now >= pending.issued_at
    )
    if not matches:
        return replace(state, notes=_note(state, f"no_ejecutada_ignorada(sin_orden):{reason}"))
    no_motion = state.no_motion if reason.startswith("sombra") else state.no_motion + 1
    state = replace(
        state, pending=None, released=True, not_executed_reason=reason, no_motion=no_motion,
        not_executed_count=state.not_executed_count + 1,
        notes=_note(state, f"no_ejecutada:{reason}"),
    )
    if no_motion > params.h("max_no_motion"):
        what = ("difusa_sin_movimiento_repetido" if reason.startswith("difusa:")
                else "orden_no_ejecutada_repetida")
        return _abort(state, f"{what}: {no_motion} órdenes seguidas sin pulso "
                             f"(último motivo: {reason})", now)[0]
    return state


def _decision_key(d):
    return (d.stage, d.kind, d.profile, d.track_id, d.marker_id, d.caps, d.servo)


# ---------------------------------------------------------------------------
# Envoltorio con estado para el Runner (M5)
# ---------------------------------------------------------------------------


class HeuristicMachine:
    """``decide(Percept | None, ActuationOutcome | None, float) -> Decision``.

    Envuelve ``step`` con el estado actual. ``reset()`` es la única forma de
    salir de ``ABORTADO``/``COMPLETADO``/``PAUSADO``.
    """

    def __init__(self, config: Mapping | None = None, *, model: ModelIdentity | None = None):
        self.params = params_from_config(config, model)
        self._lock = threading.Lock()
        self.state = HeuristicState()
        self.last_decision: Decision | None = None

    def __call__(self, percept, last_outcome, now) -> Decision:
        with self._lock:
            self.state, decision = step(self.state, percept, last_outcome, now, self.params)
            self.last_decision = decision
            return decision

    def on_not_executed(self, decision: Decision, reason: str, now: float) -> None:
        """Gancho ``NotExecutedListener`` de M5: la ``Decision`` no se ejecutó.

        Registra que no hubo pulso y libera la orden pendiente (ver
        ``not_executed``). No lanza por datos inválidos: deja la máquina
        ABORTADA y el siguiente ``decide`` devuelve ``ABORT``.
        """
        with self._lock:
            try:
                self.state = not_executed(self.state, decision, reason, now, self.params)
            except Exception as exc:  # noqa: BLE001 - frontera de seguridad
                self.state = _abort(self.state, "error_interno: on_not_executed: "
                                                f"{type(exc).__name__}")[0]

    @property
    def stage(self) -> BehaviorStage:
        return self.state.stage

    def reset(self) -> None:
        with self._lock:
            self.state = HeuristicState()
            self.last_decision = None
