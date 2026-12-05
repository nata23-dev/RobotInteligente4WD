"""Secuencia del brazo en autonomía (módulo M10): base en detección → agarre.

``ArmSequencer`` envuelve a la heurística (M4, ``HeuristicMachine``) con la
MISMA interfaz que espera el Runner (M5): ``__call__(percept, outcome, now) ->
Decision`` y ``on_not_executed(decision, reason, now)``. Es lógica pura: no hace
E/S, no lee el reloj (usa ``now`` y los instantes de los contratos) y no recibe
el despachador. ``ai/`` no se modifica: la heurística nunca ordena la base, así
que cualquier resultado de la base pertenece a este envoltorio.

Secuencia (datos de la operadora, 03/12/2026):

1. **Detección** con la base en ``arm.base_detect_deg`` (35°: la garra deja de
   verse en la cámara). Antes de dejar observar a la heurística: activar la base
   (el firmware la lleva a HOME 75°) y ordenar 35°.
2. **Agarre** con la base en ``arm.base_grasp_deg`` (75°, centro). Se vuelve a
   75° antes de la aproximación final (``MOVE`` con perfil ``final``) y antes de
   cualquier orden de garra en ``RECOGER``; se mantiene durante depósito y
   verificación. Un nuevo ciclo (``BUSCAR``) vuelve a detección.
2b. **M24b (Anexo A, 04/12/2026):** con la pieza sujeta, la búsqueda de la
   estación (``BUSCAR_ESTACION``) y el acercamiento a ella (``TRANSPORTAR``) van
   con la base en DETECCIÓN (35°: la pieza se desplaza a un lado y la cámara
   queda libre). La base vuelve a 75° en ``DEPOSITAR`` antes de abrir la garra.
3. **Sin movimiento nuevo sin evidencia de que el anterior terminó:** tras el
   ACK de la base se exige un fotograma recibido después de ``ACK + tiempo de
   asentamiento del firmware (2°/65 ms + 200 ms; 800 ms al activar) + latencia de
   cámara``. Es evidencia de TIEMPO, no de posición: un ángulo ordenado nunca es
   una posición medida.

Reglas de seguridad añadidas (defensa en profundidad, además de I3 de M4):

* Una orden de **cierre** de garra exige etapa ``RECOGER``, forma confirmada
  (``target_label`` de la heurística) y, si hay ángulo de cierre para esa forma
  (``heuristic.grip_contact_deg`` − ``grip_squeeze_deg``), exactamente ese
  ángulo. Con cámara real, sin ángulo para la forma ⇒ ``ABORT`` (nunca se usa el
  cierre total de 35° ni un plan genérico sobre una pieza).
* Nunca se reintenta: un resultado de base rechazado, cancelado o sin ACK ⇒
  ``ABORT`` terminal. **M24b (Etapa 3):** una orden de base que la operadora
  rechaza o deja caducar en «Paso a paso» NO se envió: no aborta; se vuelve a
  proponer con una imagen nueva (no es un reenvío). Cualquier otra orden de base
  no ejecutada ⇒ ``ABORT``.
* «Paso a paso» con alternativas: las alternativas de la heurística solo se
  conservan si NO exigen mover la base y, si cierran la garra, cumplen las
  mismas reglas de cierre; ``on_alternative`` se reenvía a la heurística.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
import math
import threading

from app.config import ARM_DEFAULTS, check_servo_target
from app.contracts import SHAPES, ActionKind, ActuationOutcome, BehaviorStage, Decision, ServoIntent
from control.autonomy import (
    SERVO_ENABLE_SETTLE_S,
    SERVO_FINAL_SETTLE_S,
    SERVO_MARGIN_S,
    SERVO_STEP_DEG,
    SERVO_STEP_S,
)

S = BehaviorStage
BASE = "base"
GRIPPER = "garra"
BASE_HOME_DEG = 75  # HOME del firmware al activar (app/config.py lo exige)
GRIPPER_HOME_DEG = 60  # garra abierta/HOME al activar
GRIPPER_FULL_CLOSE_DEG = 35  # cierre total: nunca sobre una pieza en automático
# Etapas en las que la base debe estar en la posición de agarre.
GRASP_STAGES = (S.RECOGER, S.DEPOSITAR, S.VERIFICAR)
# Etapas en las que la base vuelve a detección: inicio, nuevo ciclo u objetivo
# nuevo (RECONOCER solo se alcanza desde BUSCAR, con la garra vacía y abierta) y,
# desde M24b, la búsqueda de la estación y el acercamiento a ella con la pieza
# sujeta (la cámara debe quedar libre).
DETECT_STAGES = (S.INACTIVO, S.BUSCAR, S.RECONOCER, S.BUSCAR_ESTACION, S.TRANSPORTAR)
TERMINAL_STAGES = (S.ABORTADO, S.COMPLETADO, S.PAUSADO)
# M24d: etapas de detección en las que la base NO vuelve a 35° si la pieza estaba cerca
# (búsqueda y estación no cambian: con la pieza sujeta se sigue liberando la cámara).
NEAR_KEEP_STAGES = (S.BUSCAR, S.RECONOCER)
# Plazo para recibir el resultado de una orden propia (el Runner lo entrega en
# la llamada siguiente; si no llega, algo va mal: se aborta sin reintentar).
OUTCOME_TIMEOUT_S = 10.0
NOT_EXECUTED_REASON = "brazo:reposicionando_base"


def base_settle_s(previous_deg, target_deg) -> float:
    """Asentamiento del firmware para mover la base de ``previous`` a ``target``.

    Mismas constantes que el Runner (``control/autonomy.py``). Sin referencia
    previa ⇒ peor caso sobre el rango lógico 35–90°.
    """
    delta = 90 - 35 if previous_deg is None else abs(target_deg - previous_deg)
    return math.ceil(delta / SERVO_STEP_DEG) * SERVO_STEP_S + SERVO_FINAL_SETTLE_S


@dataclass(frozen=True)
class ArmSettings:
    """Parámetros de la secuencia (ángulos ORDENADOS, no posiciones medidas)."""

    detect_deg: int
    grasp_deg: int
    camera_latency_s: float
    grip_close_by_shape: Mapping  # forma → ángulo de cierre (contacto − apriete)

    @classmethod
    def from_configs(cls, autonomy: Mapping, app_config: Mapping) -> "ArmSettings":
        arm = app_config.get("arm") or ARM_DEFAULTS
        detect = check_servo_target(app_config, BASE, arm["base_detect_deg"])
        grasp = check_servo_target(app_config, BASE, arm["base_grasp_deg"])
        return cls(
            detect_deg=detect,
            grasp_deg=grasp,
            camera_latency_s=autonomy["visual_feedback"]["camera_latency_ms"] / 1000.0,
            grip_close_by_shape=grip_close_angles(autonomy.get("heuristic") or {}),
        )


def grip_close_angles(heuristic: Mapping) -> dict:
    """Ángulo de cierre por forma = ``grip_contact_deg`` − ``grip_squeeze_deg``.

    Mapa vacío si la configuración no los define (nunca se inventan). Son
    órdenes de PWM: cerrar la garra no confirma agarre.
    """
    contacts = heuristic.get("grip_contact_deg") or {}
    squeeze = heuristic.get("grip_squeeze_deg", 0) or 0
    return {shape: int(angle) - int(squeeze) for shape, angle in contacts.items()
            if shape in SHAPES}


@dataclass(frozen=True)
class _Order:
    kind: ActionKind
    servo: ServoIntent
    issued_at: float
    decision: Decision


class ArmSequencer:
    """``DecidePort`` + ``NotExecutedListener`` que añade la secuencia del brazo."""

    def __init__(self, machine, settings: ArmSettings):
        if not callable(machine):
            raise TypeError("ArmSequencer: la heurística debe ser invocable")
        if not isinstance(settings, ArmSettings):
            raise TypeError("ArmSequencer: settings debe ser ArmSettings")
        self._machine = machine
        self.settings = settings
        self._lock = threading.RLock()
        self._reset_state()

    def _reset_state(self):
        self._enabled = False
        self._commanded = None  # último objetivo de base ACEPTADO (no medido)
        self._gripper = None  # último objetivo de garra ACEPTADO (no medido)
        self._pending = None  # _Order propia sin resultado
        self._ready_at = None  # instante mínimo de recepción del siguiente fotograma
        self._committed = False  # base comprometida con la posición de agarre
        self._abort_reason = None
        self._started = False  # la heurística ya ha observado al menos una vez
        self.last_decision = None
        self.notes = []

    # -- interfaz pasiva (compatibilidad con HeuristicMachine) ----------------

    @property
    def machine(self):
        return self._machine

    @property
    def stage(self) -> BehaviorStage:
        return getattr(self._machine, "stage", S.INACTIVO)

    @property
    def state(self):
        return getattr(self._machine, "state", None)

    @property
    def params(self):
        return getattr(self._machine, "params", None)

    @property
    def commanded_base_deg(self):
        """Último objetivo de base aceptado por el firmware (ordenado, NO medido)."""
        return self._commanded

    def reset(self) -> None:
        with self._lock:
            reset = getattr(self._machine, "reset", None)
            if reset is not None:
                reset()
            self._reset_state()

    # -- decisiones -----------------------------------------------------------

    def _decision(self, stage, kind, reason, servo=None, abort_reason=None):
        return Decision(stage, kind, None, None, None, None, servo, reason[:200],
                        abort_reason=abort_reason)

    def _abort(self, reason):
        self._abort_reason = self._abort_reason or reason
        reason = self._abort_reason
        decision = self._decision(S.ABORTADO, ActionKind.ABORT,
                                  f"abortado (brazo, terminal hasta reset): {reason}",
                                  abort_reason=reason)
        self.last_decision = decision
        return decision

    def _wait(self, stage, reason):
        decision = self._decision(stage, ActionKind.WAIT, reason)
        self.last_decision = decision
        return decision

    def _emit_base(self, stage, target, now):
        if not self._enabled:
            kind, intent = ActionKind.ENABLE_SERVO, ServoIntent(BASE, BASE_HOME_DEG)
            text = (f"brazo: activar base (el firmware la lleva a HOME {BASE_HOME_DEG}°) "
                    f"antes de llevarla a {target}°")
        else:
            kind, intent = ActionKind.SERVO, ServoIntent(BASE, target)
            role = "detección" if target == self.settings.detect_deg else "agarre"
            text = (f"brazo: base a {target}° (posición de {role}; ángulo ordenado, "
                    "no medido)")
        decision = self._decision(stage, kind, text, servo=intent)
        self._pending = _Order(kind, intent, float(now), decision)
        self.last_decision = decision
        return decision

    def _piece_near(self) -> bool:
        """M24d: la última pieza perseguida estaba cerca (tamaño ≥ ``size_norm_far``).

        Con la pieza tan cerca, girar la base a detección (35°) haría que el brazo la
        golpeara y la arrastrara, así que la base se queda en agarre."""
        size = getattr(self.state, "target_size", None)
        far = getattr(getattr(self.params, "h", None), "size_norm_far", None)
        return (isinstance(size, (int, float)) and isinstance(far, (int, float))
                and far > 0 and size >= far)

    def _keep_grasp(self, stage) -> bool:
        return stage in NEAR_KEEP_STAGES and self._piece_near()

    def _desired(self, stage) -> int:
        if stage in DETECT_STAGES and not (self._committed and self._keep_grasp(stage)):
            self._committed = False
        if stage in GRASP_STAGES:
            self._committed = True
        return self.settings.grasp_deg if self._committed else self.settings.detect_deg

    def _needs_grasp(self, decision) -> bool:
        """La decisión de la heurística requiere la base en agarre."""
        if decision.kind is ActionKind.MOVE and decision.profile == "final":
            return True
        return (decision.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO)
                and decision.servo is not None and decision.servo.name == GRIPPER)

    def _consume(self, outcome, now):
        """Resultado de una orden propia de base. Devuelve ``None`` o un ABORT."""
        order = self._pending
        if order is None or outcome.servo != order.servo:
            return self._abort("resultado_de_base_sin_orden: no corresponde a ninguna orden "
                               "de la secuencia del brazo")
        expected = "enable" if order.kind is ActionKind.ENABLE_SERVO else "servo"
        if outcome.kind != expected:
            return self._abort(f"resultado_de_base_inconsistente: {outcome.kind}")
        self._pending = None
        if not outcome.accepted or outcome.status != "ok":
            return self._abort(f"base_{outcome.status}: la orden de base no se reenvía")
        previous = self._commanded
        if expected == "enable":
            self._enabled = True
            self._commanded = BASE_HOME_DEG
            settle = SERVO_ENABLE_SETTLE_S
        else:
            self._commanded = order.servo.degrees
            settle = base_settle_s(previous, order.servo.degrees)
        ack = outcome.ack_at if outcome.ack_at is not None else outcome.submitted_at
        self._ready_at = ack + settle + SERVO_MARGIN_S + self.settings.camera_latency_s
        return None

    def _close_problem(self, decision):
        """Motivo por el que ``decision`` no puede cerrar la garra (o ``None``).

        Un cierre es una orden de garra MENOR que el último objetivo de garra
        aceptado (tras activar, HOME 60°). Abrir (depositar, soltar) nunca se bloquea.
        """
        if decision.kind is not ActionKind.SERVO or decision.servo is None \
                or decision.servo.name != GRIPPER:
            return None
        degrees = decision.servo.degrees
        reference = self._gripper if self._gripper is not None else GRIPPER_HOME_DEG
        if degrees >= reference:
            return None
        label = getattr(self.state, "target_label", None)
        if decision.stage is not S.RECOGER or label not in SHAPES:
            return "cierre_sin_forma_confirmada: la garra no se cierra sin forma confirmada"
        if degrees <= GRIPPER_FULL_CLOSE_DEG:
            return (f"cierre_total_prohibido: {degrees}° es el cierre total; nunca se ordena "
                    "sobre una pieza en automático")
        closes = self.settings.grip_close_by_shape
        if label in closes:
            if degrees != closes[label]:
                return (f"cierre_inconsistente: {label} exige {closes[label]}°, se pidió "
                        f"{degrees}°")
            return None
        return (f"cierre_sin_angulo_por_figura: {label} sin ángulo de cierre configurado (no "
                "se usa un plan genérico sobre una pieza)")

    def _close_guard(self, decision, percept):
        """Cierre de garra solo con forma confirmada y su ángulo (I3 + M10)."""
        problem = self._close_problem(decision)
        return None if problem is None else self._abort(problem)

    def _required_base(self, decision) -> int:
        """Posición de base que exigiría ``decision`` (sin cambiar el estado)."""
        committed = self._committed or self._needs_grasp(decision)
        if decision.stage in DETECT_STAGES and not (committed and self._keep_grasp(decision.stage)):
            committed = False
        if decision.stage in GRASP_STAGES:
            committed = True
        return self.settings.grasp_deg if committed else self.settings.detect_deg

    def _safe_alternatives(self, decision):
        """Solo alternativas que no muevan la base ni violen las reglas de cierre."""
        if not decision.alternatives:
            return decision
        kept = tuple(
            alt for alt in decision.alternatives
            if self._required_base(alt) == self._commanded and self._close_problem(alt) is None
        )
        if len(kept) == len(decision.alternatives):
            return decision
        self.notes.append(f"alternativas_filtradas:{len(decision.alternatives) - len(kept)}")
        return dataclasses.replace(decision, alternatives=kept)

    def __call__(self, percept, last_outcome, now) -> Decision:
        with self._lock:
            if self._abort_reason is not None:
                return self._abort(self._abort_reason)
            # Antes de que la heurística observe, la etapa es la detección (BUSCAR).
            stage = self.stage if self._started else S.BUSCAR
            outcome = last_outcome
            if isinstance(outcome, ActuationOutcome) and outcome.servo is not None \
                    and outcome.servo.name == BASE:
                aborted = self._consume(outcome, now)
                if aborted is not None:
                    return aborted
                outcome = None  # la heurística nunca ordena la base: no es suyo
            elif isinstance(outcome, ActuationOutcome) and outcome.servo is not None                     and outcome.accepted and outcome.status == "ok":
                # Garra (orden de la heurística): se recuerda el objetivo ACEPTADO.
                self._gripper = (GRIPPER_HOME_DEG if outcome.kind == "enable"
                                 else outcome.servo.degrees)
            if self._pending is not None:
                if now - self._pending.issued_at > OUTCOME_TIMEOUT_S:
                    return self._abort("sin_resultado_de_base: venció el plazo")
                return self._wait(stage, "esperando_resultado_de_base")
            if self._ready_at is not None:
                if percept is None or percept.identity.received_at < self._ready_at:
                    return self._wait(stage, "esperando_asentamiento_de_base: fotograma "
                                             "posterior al tiempo de asentamiento + latencia")
                self._ready_at = None
            if not self._started:
                # Detección con la base en su posición ANTES de que la heurística observe.
                if self._commanded != self.settings.detect_deg:
                    return self._emit_base(S.BUSCAR, self.settings.detect_deg, now)
                self._started = True
            decision = self._machine(percept, outcome, now)
            if decision.kind in (ActionKind.ABORT, ActionKind.DONE):
                self.last_decision = decision
                return decision
            stage = self.stage
            if stage in TERMINAL_STAGES:
                self.last_decision = decision
                return decision
            if decision.kind is not ActionKind.WAIT and self._needs_grasp(decision):
                self._committed = True
            desired = self._desired(stage)
            if self._commanded != desired:
                actuation = decision.kind is not ActionKind.WAIT
                pending = getattr(self.state, "pending", None)
                if actuation or pending is None:
                    if actuation:
                        # La orden de la heurística NO se ejecuta: se informa (sin pulso).
                        self._machine.on_not_executed(decision, NOT_EXECUTED_REASON, now)
                    return self._emit_base(decision.stage, desired, now)
            guard = self._close_guard(decision, percept)
            if guard is not None:
                hook = getattr(self._machine, "on_not_executed", None)
                if hook is not None:
                    hook(decision, "brazo:cierre_bloqueado", now)
                return guard
            decision = self._safe_alternatives(decision)
            self.last_decision = decision
            return decision

    def on_not_executed(self, decision, reason, now) -> None:
        """Gancho del Runner. Una orden de base rechazada o caducada en «Paso a
        paso» no se envió: se volverá a proponer con una imagen nueva. Cualquier
        otra orden propia no ejecutada termina la secuencia (sin reintento)."""
        with self._lock:
            order = self._pending
            if order is not None and (decision is order.decision or decision == order.decision):
                self._pending = None
                if str(reason).startswith("propuesta_"):
                    self.notes.append(f"base_no_aprobada:{reason}")
                    return
                self._abort_reason = self._abort_reason or (
                    f"orden_de_base_no_ejecutada: {reason} (sin reintento)")
                return
            hook = getattr(self._machine, "on_not_executed", None)
            if hook is not None:
                hook(decision, reason, now)

    def on_alternative(self, decision, now) -> bool:
        """«Paso a paso»: la operadora aprobó una alternativa de la heurística."""
        with self._lock:
            if self._abort_reason is not None:
                return False
            hook = getattr(self._machine, "on_alternative", None)
            if hook is None or self._required_base(decision) != self._commanded \
                    or self._close_problem(decision) is not None:
                return False
            return bool(hook(decision, now))
