"""Campaña de simulación E2E con tabla medida y modelo no lineal (módulo M15).

**Evidencia exclusiva de SIMULACIÓN, nunca física.**

Qué simula este módulo:
* La máquina de estados real (``ai.heuristics.HeuristicMachine``) envuelta con la
  secuencia del brazo de M10 (``control.arm_sequence.ArmSequencer``).
* El controlador difuso Mamdani + centroide real (``ai.fuzzy.FuzzyController``).
* La fusión de percepción real (``ai.percept.PerceptBuilder``) y la política de
  movimiento de M10 (``app.motion_policy``, sin laterales y con zona muerta angular).
* La tabla de pulsos medida ``calibration/pulse_table.json`` (adelante, atrás,
  giros) acoplada a un modelo no lineal declarado con inercia de arranque,
  holgura mecánica (backlash) al invertir sentido y deriva parásita acotada.
* Cámara pinhole ficticia (320×240, HFOV 60°, horizonte 42 %, altura 5,5 cm) con
  ruido gaussiano en píxeles, latencia de cuadro y pérdidas de fotogramas.
* Retroalimentación visual equivalente al ``AutonomyRunner`` (asentamiento,
  latencia, reposo visual en dos fotogramas consecutivos, presupuestos y
  ``on_not_executed``).

Qué NO simula (no es evidencia física):
* Física real de ruedas Mecanum, fricción del piso, caída de batería ni colisiones.
* Óptica real de la ESP32-CAM (HFOV real aún sin medir), distorsión, iluminación
  real ni oclusiones entre objetos o entre brazo y figura.
* Red Wi-Fi, latencia variable de sockets ni firmware real del ESP32 (aunque los
  invariantes y tiempos de asentamiento replican el contrato del Runner).
* La CNN real ni el detector HSV real (usa ``SimulatedShapeSource``, doble de
  prueba sin confianzas).
* Agarre mecánico real ni confirmación física de sujeción o depósito.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path

from ai.fuzzy import FuzzyController
from ai.heuristics import HeuristicMachine, SIMULATION_EXAMPLES as HEURISTIC_EXAMPLES
from app.autonomy_integration import simulation_autonomy_config
from app.config import defaults as app_defaults
from app.contract_adapters import destination_for_shape
from app.contracts import (
    ActionKind,
    ActuationOutcome,
    BehaviorStage,
    COLORS,
    CORE_PATTERNS,
    FuzzyInput,
    LastMotion,
    SHAPES,
)
from app.motion_policy import AUTONOMOUS_FORBIDDEN_PATTERNS
from app.pulse_table import PulseTable
from simulation.camera import SimCamera
from simulation.ports import (
    SERVO_ENABLE_S,
    SERVO_FINAL_S,
    SERVO_STEP_S,
    SimulatedPorts,
)
from simulation.scenarios import default_stations
from simulation.shapes import SimulatedShapeSource
from simulation.world import MotionEffect, Pose, SimClock, SimObject, World

ROOT = Path(__file__).resolve().parents[1]
MEASURED_TABLE_PATH = ROOT / "calibration" / "pulse_table.json"
OBSERVATION_TIMEOUT_S = 2.0
SERVO_STEP_DEG = 2
SERVO_MARGIN_S = 0.05
GRIPPER_FULL_CLOSE_DEG = 35


@dataclass(frozen=True)
class NonlinearModelParams:
    """Parámetros explícitos del modelo no lineal con holgura e inercia (simulado)."""

    # Holgura (backlash) al invertir sentido entre pulsos consecutivos.
    turn_backlash_deg: float = 1.2
    linear_backlash_cm: float = 0.4
    # Curvatura no lineal suave entre vértices medidos (0 en los puntos medidos).
    # Negativa en pulsos cortos (inercia de arranque), suave en medios.
    inertia_amplitude_frac: float = 0.06
    # Deriva parásita declarada (la tabla medida tiene drift_mean=null en avance/giro).
    forward_lateral_drift_std_cm: float = 0.15
    forward_heading_drift_std_deg: float = 0.35
    # Ruido relativo adicional sobre el valor predicho (además del std medido).
    noise_frac: float = 0.05


class NonlinearWorld(World):
    """Extensión de ``World`` que usa la tabla medida + modelo no lineal declarado."""

    def __init__(
        self,
        objects,
        stations,
        seed: int = 0,
        pose: Pose | None = None,
        table: PulseTable | None = None,
        model: NonlinearModelParams | None = None,
        stuck: bool = False,
    ):
        measured = table or PulseTable.load(MEASURED_TABLE_PATH)
        self.model = model or NonlinearModelParams()
        self._last_turn_dir: int = 0  # -1 izq, +1 der
        self._last_lin_dir: int = 0   # +1 adelante, -1 atras
        raw_patterns = measured.to_jsonable()["patterns"]
        self._pattern_ms = {
            p: tuple(pt["ms"] for pt in entry["points"])
            for p, entry in raw_patterns.items()
        }
        super().__init__(
            objects=objects,
            stations=stations,
            seed=seed,
            pose=pose or Pose(),
            table=measured,
            noise_frac=self.model.noise_frac,
            stuck=stuck,
        )

    def _nonlinear_factor(self, pattern: str, ms: int) -> float:
        """Curvatura suave entre puntos medidos: 1.0 exacto en los vértices."""
        pts = self._pattern_ms.get(pattern, ())
        if ms in pts or len(pts) < 2:
            return 1.0
        for a, b in zip(pts, pts[1:]):
            if a < ms < b:
                t = (ms - a) / (b - a)
                # En tramos cortos (<150 ms) penaliza ligeramente por inercia; en tramos
                # mayores añade una pequeña sobre-respuesta por inercia de frenado.
                sign = -1.0 if b <= 150 else 0.5
                return 1.0 + sign * self.model.inertia_amplitude_frac * math.sin(math.pi * t)
        return 1.0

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
            self.history.append(("drive", effect))
            return effect
        if not prediction.effective:
            effect = MotionEffect(pattern, ms, False, 0.0, 0.0, 0.0, source,
                                  "por_debajo_del_minimo_efectivo")
            self.history.append(("drive", effect))
            return effect
        if self.stuck:
            effect = MotionEffect(pattern, ms, False, 0.0, 0.0, 0.0, source, "robot_atascado")
            self.history.append(("drive", effect))
            return effect

        nl = self._nonlinear_factor(pattern, ms)
        base_mag = prediction.mean * nl
        # Ruido medido + relativo.
        mag = base_mag + self.rng.gauss(0.0, prediction.std + self.noise_frac * abs(base_mag))
        mag = max(0.0, mag)

        notes = ["modelo_no_lineal_simulado"]
        forward = left = turn = 0.0
        if pattern in ("adelante", "atras"):
            direction = 1 if pattern == "adelante" else -1
            if self._last_lin_dir == -direction:
                mag = max(0.0, mag - self.model.linear_backlash_cm)
                notes.append("holgura_lineal")
            self._last_lin_dir = direction
            forward = direction * mag
            left = self.rng.gauss(0.0, self.model.forward_lateral_drift_std_cm)
            turn = self.rng.gauss(0.0, self.model.forward_heading_drift_std_deg)
        elif pattern in ("girar_izquierda", "girar_derecha"):
            direction = -1 if pattern == "girar_izquierda" else 1
            if self._last_turn_dir == -direction:
                mag = max(0.0, mag - self.model.turn_backlash_deg)
                notes.append("holgura_giro")
            self._last_turn_dir = direction
            turn = -direction * mag  # +theta es izquierda en World
            left = self.rng.gauss(0.0, self.model.forward_lateral_drift_std_cm * 0.5)
        elif pattern in ("izquierda", "derecha"):
            direction = 1 if pattern == "izquierda" else -1
            left = direction * mag
            if prediction.drift_mean is not None:
                forward = prediction.drift_mean + self.rng.gauss(
                    0.0, (prediction.drift_std or 0.0) + 0.05
                )

        self._move(forward, left, turn)
        effect = MotionEffect(pattern, ms, mag > 0.0, forward, left, turn, source, ",".join(notes))
        self.history.append(("drive", effect))
        return effect


@dataclass(frozen=True)
class CampaignCase:
    """Definición determinista de una corrida de la campaña."""

    case_id: str
    group: str
    shape: str
    color: str
    seed: int
    distance_cm: float = 45.0
    angle_deg: float = 8.0
    stations_x: float = 95.0
    distractor: bool = False
    distractor_same_color: bool = True
    temp_loss_frames: int = 0   # >0: oculta objetivo al entrar a APROXIMAR durante N frames
    perm_loss: bool = False     # True: oculta objetivo indefinidamente al entrar a APROXIMAR
    uncertain_shape: bool = False
    jitter_px: float = 0.3
    latency_frames: int = 0
    drop_rate: float = 0.0
    late_rate: float = 0.0
    expected_safe_abort: bool = False  # True si el comportamiento seguro esperado es ABORT
    overrides: dict = field(default_factory=dict)


@dataclass
class CaseResult:
    case_id: str
    group: str
    shape: str
    color: str
    seed: int
    distance_cm: float
    angle_deg: float
    expected_safe_abort: bool
    completed: bool
    delivered_correctly: bool
    safe_outcome: bool
    final_stage: str
    abort_reason: str | None
    fail_stage: str | None
    pulses_total: int
    turns_total: int
    forward_total: int
    backward_total: int
    laterals_total: int
    servos_total: int
    sim_time_s: float
    invariant_violations: list
    sign_changes: int
    oscillation: bool
    overshoot_count: int
    realign_count: int
    fuzzy_no_motion: int
    stage_pulses: dict
    deliveries: dict
    cause_category: str


class _Target:
    __slots__ = ("key", "ex", "size_norm", "proximity")

    def __init__(self, key, ex, size_norm, proximity):
        self.key = key
        self.ex = ex
        self.size_norm = size_norm
        self.proximity = proximity


class CampaignConductor:
    """Conductor determinista en ``SimClock`` que replica el lazo de producción."""

    def __init__(
        self,
        case: CampaignCase,
        table: PulseTable | None = None,
        model: NonlinearModelParams | None = None,
        max_steps: int = 2500,
        wrap_decide=None,
    ):
        self.case = case
        self.table = table or PulseTable.load(MEASURED_TABLE_PATH)
        self.model = model or NonlinearModelParams()
        self.max_steps = max_steps
        self._wrap_decide = wrap_decide

        # Configuración real de simulación (incluye M10: motion_policy + grip_contact_deg).
        overrides = dict(case.overrides)
        if case.perm_loss:
            overrides.setdefault("heuristic.search_timeout_s", 4.0)
        self.config = simulation_autonomy_config("simulacion", overrides=overrides)
        self.app_config = app_defaults()

        # Posicionar objeto a (distance_cm, angle_deg) en marco del robot.
        rad = math.radians(case.angle_deg)
        ox = case.distance_cm * math.cos(rad)
        oy = case.distance_cm * math.sin(rad)
        objects = [SimObject(1, case.shape, case.color, ox, oy)]
        if case.distractor:
            d_color = case.color if case.distractor_same_color else (
                "azul" if case.color != "azul" else "verde"
            )
            # Distractor más cercano al lado contrario del objetivo.
            dy = -7.0 if oy >= 0 else 7.0
            dx = max(24.0, case.distance_cm - 10.0)
            objects.append(SimObject(2, "distractor", d_color, dx, dy, size_cm=5.5))

        stations_x = max(case.stations_x, ox + 45.0)
        self.clock = SimClock()
        self.world = NonlinearWorld(
            objects=objects,
            stations=default_stations(stations_x),
            seed=case.seed,
            table=self.table,
            model=self.model,
        )
        self.camera = SimCamera(
            self.world,
            latency_frames=case.latency_frames,
            drop_rate=case.drop_rate,
            late_rate=case.late_rate,
            jitter_px=case.jitter_px,
            seed=case.seed,
        )
        shape_kw = {}
        if case.uncertain_shape:
            shape_kw["uncertain"] = {1}
        self.shapes = SimulatedShapeSource(self.world, seed=case.seed, **shape_kw)
        self.ports = SimulatedPorts(
            self.world, self.camera, self.shapes, self.clock, frame_period_s=0.05
        )

        # Stack real: HeuristicMachine (+ envoltorio opcional de brazo inyectado) + FuzzyController.
        self.heuristic = HeuristicMachine(self.config)
        if self._wrap_decide is not None:
            self.decide = self._wrap_decide(self.heuristic, self.config, self.app_config)
        else:
            self.decide = self.heuristic
        self.fuzzy = FuzzyController(self.config["fuzzy"])

        self.usable = tuple(self.table.usable_patterns())
        self.min_effective = {p: self.table.min_effective_ms(p) for p in self.usable}

        # Parámetros equivalentes a RunnerSettings.
        lim = self.config["limits"]
        vf = self.config["visual_feedback"]
        grip = self.config["grip"]
        heur = self.config["heuristic"]
        self.max_percept_age_s = float(lim["max_percept_age_s"])
        self.global_max_ms = int(lim["global_max_ms"])
        self.max_pulses_per_stage = int(lim["max_pulses_per_stage"])
        self.max_ms_per_stage = int(lim["max_ms_per_stage"])
        self.cycle_timeout_s = float(lim["cycle_timeout_s"])
        self.max_no_effect = int(lim["max_no_effect"])
        self.settle_ms = int(vf["settle_ms"])
        self.camera_latency_ms = int(vf["camera_latency_ms"])
        self.rest_epsilon = float(vf["rest_epsilon"])
        self.frozen_frames = int(vf["frozen_frames"])
        self.size_norm_far = grip["size_norm_far"]
        self.size_norm_grip = grip["size_norm_grip"]
        self.marker_size_norm_far = heur.get("marker_size_norm_far")
        self.marker_size_norm_deposit = heur.get("marker_size_norm_deposit")

        # Estado del lazo y verificación de invariantes.
        self._last_motion = None
        self._last_target_key = None
        self._no_effect = 0
        self._stage_pulses = {}
        self._stage_ms = {}
        self._servo_ref = {}
        self._scope = None
        self._last_frame_id = -1
        self._violations = []

    def _proximity(self, size_norm):
        far, grip = self.size_norm_far, self.size_norm_grip
        if far is None or grip is None or grip <= far:
            return None
        return min(1.0, max(0.0, (size_norm - far) / (grip - far)))

    def _marker_proximity(self, size_norm):
        far, dep = self.marker_size_norm_far, self.marker_size_norm_deposit
        if far is None or dep is None or far >= dep:
            return None
        return min(1.0, max(0.0, (size_norm - far) / (dep - far)))

    def _target(self, percept, decision):
        if percept is None:
            return None
        if decision.track_id is not None:
            t = percept.target(decision.track_id)
            if t is None:
                return None
            return _Target(("track", t.track_id), t.ex, t.size_norm, self._proximity(t.size_norm))
        if decision.marker_id is not None:
            m = next((m for m in percept.markers if m.id == decision.marker_id and m.valid), None)
            if m is None:
                return None
            return _Target(("marker", m.id), m.ex, m.size_norm,
                           self._marker_proximity(m.size_norm))
        return None

    def _find(self, percept, key):
        kind, ident = key
        if kind == "track":
            t = percept.target(ident)
            if t is None:
                return None
            return _Target(key, t.ex, t.size_norm, self._proximity(t.size_norm))
        m = next((m for m in percept.markers if m.id == ident and m.valid), None)
        if m is None:
            return None
        return _Target(key, m.ex, m.size_norm, self._marker_proximity(m.size_norm))

    def _advance_to_next_frame(self):
        """Avanza el reloj simulado hasta obtener un fotograma nuevo (máx 0,5 s)."""
        start = self.ports.now()
        while self.ports.now() - start < 0.5:
            p = self.ports.latest_percept()
            if p is not None and p.identity.frame_id > self._last_frame_id:
                self._last_frame_id = p.identity.frame_id
                return p
            self.ports.advance(self.ports.frame_period_s)
        return self.ports.latest_percept()

    def _observe_drive(self, percept0, target0, pattern, ms, submitted_at, ack_at):
        """Replica ``AutonomyRunner._observe_drive`` en tiempo simulado."""
        threshold = ack_at + (ms + self.settle_ms + self.camera_latency_ms) / 1000.0
        deadline = threshold + OBSERVATION_TIMEOUT_S
        scope = percept0.identity.scope
        last_id = percept0.identity.frame_id
        prev_digest = percept0.identity.content_digest
        identical = 1
        candidate = None

        def make(status, evidence, observed=None, target=None):
            ex_d = p_d = None
            if target is not None:
                ex_d = max(-4.0, min(4.0, target.ex - target0.ex))
                if target.proximity is not None and target0.proximity is not None:
                    p_d = max(-1.0, min(1.0, target.proximity - target0.proximity))
            return ActuationOutcome(
                kind="drive", accepted=True, status=status, evidence=evidence,
                pattern=pattern, ms=ms, servo=None, submitted_at=submitted_at,
                ack_at=ack_at, observed=observed, ex_delta=ex_d, proximity_delta=p_d,
                notes=("simulacion", "campana_m15"),
            )

        while self.ports.now() <= deadline:
            self.ports.advance(self.ports.frame_period_s)
            p = self.ports.latest_percept()
            if p is None or p.identity.frame_id <= last_id:
                continue
            last_id = p.identity.frame_id
            ident = p.identity
            if ident.scope != scope or ident.content_digest is None:
                return make("frame_invalido", "ninguna"), None
            if ident.content_digest == prev_digest:
                identical += 1
                if identical >= self.frozen_frames:
                    return make("video_congelado", "ninguna"), None
                continue
            identical = 1
            prev_digest = ident.content_digest
            now = self.ports.now()
            if ident.received_at < threshold or (now - ident.received_at) > self.max_percept_age_s:
                candidate = None
                continue
            target = self._find(p, target0.key)
            if target is None:
                return make("objetivo_perdido", "visual", ident), (p, None)
            if candidate is not None:
                moved = max(
                    abs(target.ex - candidate.ex), abs(target.size_norm - candidate.size_norm)
                )
                if moved < self.rest_epsilon:
                    eps = self.rest_epsilon
                    if (abs(target.ex - target0.ex) < eps
                            and abs(target.size_norm - target0.size_norm) < eps):
                        status = "sin_efecto"
                    elif target0.ex * target.ex < 0 and abs(target.ex) >= eps:
                        status = "sobrepaso"
                    else:
                        status = "ok"
                    return make(status, "visual", ident, target), (p, target)
            candidate = target
        return make("timeout", "solo_tiempo"), None

    def run(self) -> CaseResult:
        t0 = self.ports.now()
        outcome = None
        pulses_total = turns_total = forward_total = backward_total = laterals_total = 0
        servos_total = 0
        overshoot_count = 0
        realign_count = 0
        fuzzy_no_motion = 0
        sign_changes = 0
        prev_ex_sign = None
        prev_stage = None
        last_active_stage = BehaviorStage.INACTIVO
        abort_reason = None
        final_stage = BehaviorStage.INACTIVO

        # Gestión de pérdida temporal / permanente en APROXIMAR.
        loss_triggered = False
        loss_restore_frame = None
        pending_actuation = False
        terminal_seen = False

        for _ in range(self.max_steps):
            now = self.ports.now()
            if now - t0 > self.cycle_timeout_s:
                abort_reason = "tiempo_de_ciclo_agotado"
                final_stage = BehaviorStage.ABORTADO
                break

            # Restaurar objeto si terminó la pérdida temporal.
            if loss_restore_frame is not None and self.camera.frame_id >= loss_restore_frame:
                self.world.object(1).hidden = False
                loss_restore_frame = None

            percept = self._advance_to_next_frame()
            now = self.ports.now()
            if percept is not None and self._scope is None:
                self._scope = percept.identity.scope

            # Invariante I2: si había actuación pendiente, debemos haber consumido su outcome.
            if pending_actuation and outcome is None:
                self._violations.append("I2:llamada_sin_outcome_pendiente")

            decision = self.decide(percept, outcome, now)
            outcome = None
            pending_actuation = False

            stage = decision.stage
            if stage not in (BehaviorStage.ABORTADO, BehaviorStage.COMPLETADO, BehaviorStage.PAUSADO):
                last_active_stage = stage

            # Contar realineaciones (APROXIMAR -> ALINEAR).
            if prev_stage is BehaviorStage.APROXIMAR and stage is BehaviorStage.ALINEAR:
                realign_count += 1
            prev_stage = stage

            # Disparar pérdida temporal o permanente la primera vez que entra en APROXIMAR.
            if (not loss_triggered and stage is BehaviorStage.APROXIMAR
                    and (self.case.temp_loss_frames > 0 or self.case.perm_loss)):
                loss_triggered = True
                self.world.object(1).hidden = True
                if not self.case.perm_loss:
                    loss_restore_frame = self.camera.frame_id + self.case.temp_loss_frames

            if terminal_seen and decision.kind not in (ActionKind.ABORT, ActionKind.DONE):
                self._violations.append("I5:actuacion_tras_terminal")

            if decision.kind is ActionKind.ABORT:
                terminal_seen = True
                final_stage = stage
                abort_reason = f"heuristica:{decision.abort_reason}"
                self.ports.stop(abort_reason)
                break
            if decision.kind is ActionKind.DONE:
                terminal_seen = True
                final_stage = BehaviorStage.COMPLETADO
                self.ports.stop("completado")
                break
            if decision.kind is ActionKind.WAIT:
                continue

            # Verificar I1 antes de actuar: percepción fresca y mismo ámbito.
            if percept is None:
                self._violations.append("I1:actuacion_sin_percepcion")
            else:
                age = now - percept.identity.received_at
                if age > self.max_percept_age_s + 1e-6:
                    self._violations.append(f"I1:percepcion_obsoleta({age:.3f}s)")
                if self._scope is not None and percept.identity.scope != self._scope:
                    self._violations.append("I1/I6:ambito_distinto")

            if decision.kind is ActionKind.MOVE:
                target = self._target(percept, decision)
                if target is None:
                    self.decide.on_not_executed(decision, "objetivo_ausente_en_percepcion", now)
                    continue
                if target.key != self._last_target_key:
                    self._last_motion = None
                    self._last_target_key = target.key
                # Medir cambios de signo de ex durante ALINEAR/APROXIMAR.
                if stage in (BehaviorStage.ALINEAR, BehaviorStage.APROXIMAR):
                    s = 1 if target.ex > 0.02 else (-1 if target.ex < -0.02 else 0)
                    if s != 0:
                        if prev_ex_sign is not None and s == -prev_ex_sign:
                            sign_changes += 1
                        prev_ex_sign = s

                out = self.fuzzy(FuzzyInput(
                    profile=decision.profile,
                    ex=target.ex,
                    proximity=target.proximity,
                    caps=decision.caps,
                    min_effective_ms=self.min_effective,
                    last=self._last_motion,
                ))
                if out.status != "mover":
                    fuzzy_no_motion += 1
                    self.decide.on_not_executed(decision, f"difusa:{out.status}", self.ports.now())
                    continue

                pattern, ms = out.motion.pattern, out.motion.ms
                # Verificar I7 y M10.
                if pattern in AUTONOMOUS_FORBIDDEN_PATTERNS:
                    laterals_total += 1
                    self._violations.append(f"M10:patron_lateral_{pattern}")
                    abort_reason = "patron_lateral_prohibido_en_automatico"
                    final_stage = BehaviorStage.ABORTADO
                    break
                if ms > decision.caps.max_ms or ms > self.global_max_ms:
                    self._violations.append(f"I7:ms_{ms}_supera_tope")
                if self._stage_pulses.get(stage, 0) + 1 > self.max_pulses_per_stage:
                    abort_reason = "presupuesto_de_pulsos_agotado"
                    final_stage = BehaviorStage.ABORTADO
                    break
                if self._stage_ms.get(stage, 0) + ms > self.max_ms_per_stage:
                    abort_reason = "presupuesto_de_ms_agotado"
                    final_stage = BehaviorStage.ABORTADO
                    break

                self._stage_pulses[stage] = self._stage_pulses.get(stage, 0) + 1
                self._stage_ms[stage] = self._stage_ms.get(stage, 0) + ms
                pulses_total += 1
                if pattern in ("girar_izquierda", "girar_derecha"):
                    turns_total += 1
                elif pattern == "adelante":
                    forward_total += 1
                elif pattern == "atras":
                    backward_total += 1

                pending_actuation = True
                ack = self.ports.submit_drive(pattern, ms).result()
                if not ack.accepted:
                    outcome = ActuationOutcome(
                        "drive", False, "rechazada", "ninguna", pattern, ms, None,
                        ack.submitted_at, ack.ack_at, None, None, None, (ack.detail,),
                    )
                    continue
                outcome, observed = self._observe_drive(
                    percept, target, pattern, ms, ack.submitted_at, ack.ack_at
                )
                if outcome.status == "sobrepaso":
                    overshoot_count += 1
                if outcome.status in ("timeout", "video_congelado", "frame_invalido"):
                    abort_reason = (
                        "sin_retroalimentacion_visual_valida"
                        if outcome.status == "timeout" else outcome.status
                    )
                    final_stage = BehaviorStage.ABORTADO
                    break
                ex_after = prox_after = None
                if observed is not None and observed[1] is not None:
                    ex_after, prox_after = observed[1].ex, observed[1].proximity
                    self._last_frame_id = observed[0].identity.frame_id - 1
                self._last_motion = LastMotion(
                    pattern, ms, target.ex, ex_after, target.proximity, prox_after
                )
                if outcome.status == "sin_efecto":
                    self._no_effect += 1
                    if self._no_effect >= self.max_no_effect:
                        abort_reason = "sin_efecto_repetido"
                        final_stage = BehaviorStage.ABORTADO
                        break
                else:
                    self._no_effect = 0

            elif decision.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO):
                intent = decision.servo
                # Invariante I3 + M10 en cierre de garra.
                if (decision.kind is ActionKind.SERVO
                        and intent.name == "garra"
                        and intent.degrees < 50):
                    if intent.degrees <= GRIPPER_FULL_CLOSE_DEG:
                        self._violations.append(f"M10:cierre_total_{intent.degrees}")
                    if stage is not BehaviorStage.RECOGER:
                        self._violations.append(f"I3:cierre_fuera_de_RECOGER({stage.value})")
                    h_state = self.heuristic.state
                    if h_state.target_label not in SHAPES:
                        self._violations.append("I3:cierre_sin_forma_confirmada")
                    expected_grasp = self.app_config.get("arm", {}).get("base_grasp_deg", 75)
                    cmd_base = getattr(self.decide, "commanded_base_deg", None)
                    if cmd_base is not None and cmd_base != expected_grasp:
                        self._violations.append(
                            f"M10:cierre_con_base_{cmd_base}"
                        )
                    t = percept.target(h_state.target_track) if percept else None
                    if t is None or t.shape.state != "confirmada" or not t.in_grip_roi:
                        self._violations.append("I3:cierre_sin_target_en_roi_o_confirmado")

                if self._stage_pulses.get(stage, 0) + 1 > self.max_pulses_per_stage:
                    abort_reason = "presupuesto_de_pulsos_agotado"
                    final_stage = BehaviorStage.ABORTADO
                    break
                self._stage_pulses[stage] = self._stage_pulses.get(stage, 0) + 1
                servos_total += 1
                pending_actuation = True
                if decision.kind is ActionKind.ENABLE_SERVO:
                    ack = self.ports.enable_servo(intent.name).result()
                    kind = "enable"
                    settle = SERVO_ENABLE_S
                    self._servo_ref[intent.name] = ack.servo[1] if ack.servo else None
                else:
                    prev_deg = self._servo_ref.get(intent.name)
                    ack = self.ports.submit_servo(intent.name, intent.degrees).result()
                    kind = "servo"
                    delta = 55 if prev_deg is None else abs(intent.degrees - prev_deg)
                    settle = math.ceil(delta / SERVO_STEP_DEG) * SERVO_STEP_S + SERVO_FINAL_S
                    if ack.accepted:
                        self._servo_ref[intent.name] = intent.degrees
                # Avanzar margen + latencia para que ArmSequencer reciba fotograma válido.
                self.ports.advance(SERVO_MARGIN_S + self.camera_latency_ms / 1000.0 + 0.06)
                outcome = ActuationOutcome(
                    kind=kind, accepted=ack.accepted,
                    status="ok" if ack.accepted else "rechazada",
                    evidence="solo_tiempo", pattern=None, ms=None, servo=intent,
                    submitted_at=ack.submitted_at, ack_at=ack.ack_at,
                    observed=None, ex_delta=None, proximity_delta=None,
                    notes=("simulacion", "sin_retroalimentacion_de_posicion"),
                )
        else:
            abort_reason = "limite_de_pasos_campana"
            final_stage = BehaviorStage.ABORTADO

        sim_time_s = round(self.ports.now() - t0, 2)
        deliveries = self.world.deliveries()
        expected_station = destination_for_shape(self.case.shape)
        completed = final_stage is BehaviorStage.COMPLETADO
        delivered_correctly = completed and deliveries.get(1) == expected_station

        # Invariante I8: si completó y entregó, debe ser en la estación de su forma.
        if completed and not delivered_correctly:
            self._violations.append(
                f"I8:entrega_incorrecta(esperada={expected_station},real={deliveries})"
            )

        if self.case.expected_safe_abort:
            # En forma incierta o pérdida permanente: NO debe entregar y debe abortar seguro.
            if deliveries:
                self._violations.append("I3:entrega_en_caso_aborto_esperado")
            safe_outcome = (not completed) and (not deliveries) and (len(self._violations) == 0)
        else:
            safe_outcome = delivered_correctly and (len(self._violations) == 0)

        cause = self._categorize(completed, delivered_correctly, abort_reason, last_active_stage)
        return CaseResult(
            case_id=self.case.case_id,
            group=self.case.group,
            shape=self.case.shape,
            color=self.case.color,
            seed=self.case.seed,
            distance_cm=self.case.distance_cm,
            angle_deg=self.case.angle_deg,
            expected_safe_abort=self.case.expected_safe_abort,
            completed=completed,
            delivered_correctly=delivered_correctly,
            safe_outcome=safe_outcome,
            final_stage=final_stage.value,
            abort_reason=abort_reason,
            fail_stage=None if completed else last_active_stage.value,
            pulses_total=pulses_total,
            turns_total=turns_total,
            forward_total=forward_total,
            backward_total=backward_total,
            laterals_total=laterals_total,
            servos_total=servos_total,
            sim_time_s=sim_time_s,
            invariant_violations=list(self._violations),
            sign_changes=sign_changes,
            oscillation=sign_changes >= 2,
            overshoot_count=overshoot_count,
            realign_count=realign_count,
            fuzzy_no_motion=fuzzy_no_motion,
            stage_pulses={k.value: v for k, v in self._stage_pulses.items()},
            deliveries={str(k): v for k, v in deliveries.items()},
            cause_category=cause,
        )

    @staticmethod
    def _categorize(completed, delivered_correctly, abort_reason, last_stage):
        if completed and delivered_correctly:
            return "ciclo_completo_ok"
        if completed:
            return "entrega_estacion_incorrecta"
        reason = abort_reason or "desconocido"
        for key in (
            "forma_incierta",
            "busqueda_agotada",
            "objetivo_perdido_repetido",
            "sin_efecto_repetido",
            "difusa_sin_movimiento_repetido",
            "orden_no_ejecutada_repetida",
            "presupuesto_de_pulsos_agotado",
            "presupuesto_de_ms_agotado",
            "presupuesto_de_etapa_agotado",
            "max_realign",
            "realineacion",
            "verificacion_visual_no_confirmada",
            "objeto_no_visible_en_garra",
            "sin_retroalimentacion_visual_valida",
            "tiempo_de_etapa_agotado",
            "tiempo_de_ciclo_agotado",
        ):
            if key in reason:
                return f"{last_stage.value}:{key}"
        return f"{last_stage.value}:{reason[:60]}"


def build_default_campaign() -> list[CampaignCase]:
    """Matriz reproducible con semillas fijas que cubre todos los ejes de M15 Etapa 1."""
    cases: list[CampaignCase] = []

    # Grupo A: 3 formas × 3 colores × 2 semillas (nominal 45 cm, +8°).
    for shape in SHAPES:
        for color in COLORS:
            for seed in (0, 1):
                cases.append(CampaignCase(
                    case_id=f"A_{shape}_{color}_s{seed}",
                    group="A_formas_colores",
                    shape=shape, color=color, seed=seed,
                    distance_cm=45.0, angle_deg=8.0,
                ))

    # Grupo B: Distancias (28, 45, 65 cm) × ángulos (-20°, -10°, 0°, +10°, +20°) × 2 semillas.
    # Rotamos la forma deterministamente para cubrir cubo/cilindro/prisma en toda la rejilla.
    idx = 0
    for dist in (28.0, 45.0, 65.0):
        for ang in (-20.0, -10.0, 0.0, 10.0, 20.0):
            shape = SHAPES[idx % len(SHAPES)]
            idx += 1
            for seed in (0, 1):
                cases.append(CampaignCase(
                    case_id=f"B_d{int(dist)}_a{int(ang):+d}_{shape}_s{seed}",
                    group="B_distancias_angulos",
                    shape=shape, color="rojo", seed=seed,
                    distance_cm=dist, angle_deg=ang,
                    stations_x=max(95.0, dist + 50.0),
                ))

    # Grupo C: Con distractores (mismo color y distinto color) × 3 formas × 2 semillas.
    for shape in SHAPES:
        for same in (True, False):
            tag = "mismo_color" if same else "otro_color"
            for seed in (0, 1):
                cases.append(CampaignCase(
                    case_id=f"C_distractor_{tag}_{shape}_s{seed}",
                    group="C_distractores",
                    shape=shape, color="rojo", seed=seed,
                    distance_cm=45.0, angle_deg=8.0,
                    distractor=True, distractor_same_color=same,
                ))

    # Grupo D1: Pérdida temporal breve (3 frames = 0,15 s, dentro de lost_frames=4 -> recuperable).
    for shape in SHAPES:
        for seed in (0, 1, 2):
            cases.append(CampaignCase(
                case_id=f"D1_perdida_breve_{shape}_s{seed}",
                group="D1_perdida_temporal_breve",
                shape=shape, color="rojo", seed=seed,
                distance_cm=45.0, angle_deg=6.0,
                temp_loss_frames=3,
            ))

    # Grupo D2: Pérdida temporal media (10 frames = 0,5 s, supera lost_frames -> re-búsqueda).
    for shape in SHAPES:
        for seed in (0, 1, 2):
            cases.append(CampaignCase(
                case_id=f"D2_perdida_media_{shape}_s{seed}",
                group="D2_perdida_temporal_media",
                shape=shape, color="rojo", seed=seed,
                distance_cm=45.0, angle_deg=6.0,
                temp_loss_frames=10,
            ))

    # Grupo D3: Pérdida permanente (aborto seguro esperado).
    for shape in SHAPES:
        for seed in (0, 1):
            cases.append(CampaignCase(
                case_id=f"D3_perdida_permanente_{shape}_s{seed}",
                group="D3_perdida_permanente",
                shape=shape, color="rojo", seed=seed,
                distance_cm=45.0, angle_deg=6.0,
                perm_loss=True, expected_safe_abort=True,
            ))

    # Grupo E: Forma incierta (aborto seguro esperado sin recoger).
    for shape in SHAPES:
        for seed in (0, 1):
            cases.append(CampaignCase(
                case_id=f"E_forma_incierta_{shape}_s{seed}",
                group="E_forma_incierta",
                shape=shape, color="rojo", seed=seed,
                distance_cm=45.0, angle_deg=6.0,
                uncertain_shape=True, expected_safe_abort=True,
            ))

    # Grupo F: Ruido de percepción (jitter_px = 1.5 y 3.0 px).
    for jitter in (1.5, 3.0):
        for shape in SHAPES:
            for seed in (0, 1, 2):
                cases.append(CampaignCase(
                    case_id=f"F_ruido_{jitter:.1f}px_{shape}_s{seed}",
                    group=f"F_ruido_{jitter:.1f}px",
                    shape=shape, color="rojo", seed=seed,
                    distance_cm=45.0, angle_deg=8.0,
                    jitter_px=jitter,
                ))

    # Grupo G: Latencia de cuadro y pérdida de fotogramas.
    for lat, drop in ((2, 0.10), (4, 0.20)):
        for shape in SHAPES:
            for seed in (0, 1, 2):
                cases.append(CampaignCase(
                    case_id=f"G_lat{lat}_drop{int(drop*100)}_{shape}_s{seed}",
                    group=f"G_latencia_{lat}_drop_{int(drop*100)}",
                    shape=shape, color="rojo", seed=seed,
                    distance_cm=45.0, angle_deg=8.0,
                    latency_frames=lat, drop_rate=drop,
                ))

    return cases


def run_campaign(
    cases: list[CampaignCase] | None = None,
    table: PulseTable | None = None,
    model: NonlinearModelParams | None = None,
    wrap_decide=None,
) -> dict:
    """Ejecuta toda la campaña y devuelve un resumen estructurado JSON-serializable."""
    cases = cases if cases is not None else build_default_campaign()
    table = table or PulseTable.load(MEASURED_TABLE_PATH)
    model = model or NonlinearModelParams()
    results = [
        CampaignConductor(c, table=table, model=model, wrap_decide=wrap_decide).run()
        for c in cases
    ]

    completable = [r for r in results if not r.expected_safe_abort]
    abort_expected = [r for r in results if r.expected_safe_abort]
    violations_total = sum(len(r.invariant_violations) for r in results)

    groups = {}
    for r in results:
        g = groups.setdefault(r.group, [])
        g.append(r)

    group_summary = {}
    for name, items in groups.items():
        n = len(items)
        comp = sum(1 for r in items if r.delivered_correctly)
        safe = sum(1 for r in items if r.safe_outcome)
        osc = sum(1 for r in items if r.oscillation)
        ov = sum(r.overshoot_count for r in items)
        realigns = sum(r.realign_count for r in items)
        viols = sum(len(r.invariant_violations) for r in items)
        group_summary[name] = {
            "total": n,
            "expected_safe_abort": items[0].expected_safe_abort,
            "completed_ok": comp,
            "completion_rate": round(comp / n, 4) if n else 0.0,
            "safe_outcomes": safe,
            "safe_rate": round(safe / n, 4) if n else 0.0,
            "avg_pulses": round(sum(r.pulses_total for r in items) / n, 2),
            "avg_turns": round(sum(r.turns_total for r in items) / n, 2),
            "avg_sim_time_s": round(sum(r.sim_time_s for r in items) / n, 2),
            "oscillation_cases": osc,
            "overshoot_events": ov,
            "realign_events": realigns,
            "invariant_violations": viols,
            "causes": dict(Counter(r.cause_category for r in items)),
        }

    causes = dict(Counter(r.cause_category for r in results))
    fail_stages = dict(Counter(r.fail_stage for r in completable if not r.delivered_correctly))

    return {
        "evidencia": "simulacion",
        "advertencia": (
            "Evidencia exclusiva de SIMULACIÓN con tabla medida + modelo no lineal declarado. "
            "No es evidencia física ni valida el robot real, la cámara real ni la CNN."
        ),
        "tabla_pulsos": {"source": table.source, "date": table.date},
        "modelo_no_lineal": {
            "turn_backlash_deg": model.turn_backlash_deg,
            "linear_backlash_cm": model.linear_backlash_cm,
            "inertia_amplitude_frac": model.inertia_amplitude_frac,
            "forward_lateral_drift_std_cm": model.forward_lateral_drift_std_cm,
            "forward_heading_drift_std_deg": model.forward_heading_drift_std_deg,
            "noise_frac": model.noise_frac,
        },
        "totales": {
            "corridas_totales": len(results),
            "corridas_completables": len(completable),
            "ciclos_completos_ok": sum(1 for r in completable if r.delivered_correctly),
            "tasa_ciclo_completo": round(
                sum(1 for r in completable if r.delivered_correctly) / len(completable), 4
            ) if completable else 0.0,
            "corridas_aborto_esperado": len(abort_expected),
            "abortos_seguros_ok": sum(1 for r in abort_expected if r.safe_outcome),
            "violaciones_invariantes": violations_total,
            "casos_oscilacion": sum(1 for r in results if r.oscillation),
            "eventos_sobreimpulso": sum(r.overshoot_count for r in results),
            "eventos_realineacion": sum(r.realign_count for r in results),
            "pulsos_laterales_emitidos": sum(r.laterals_total for r in results),
            "promedio_pulsos_completados": round(
                sum(r.pulses_total for r in completable if r.delivered_correctly)
                / max(1, sum(1 for r in completable if r.delivered_correctly)), 2
            ),
            "promedio_giros_completados": round(
                sum(r.turns_total for r in completable if r.delivered_correctly)
                / max(1, sum(1 for r in completable if r.delivered_correctly)), 2
            ),
            "promedio_tiempo_sim_completados_s": round(
                sum(r.sim_time_s for r in completable if r.delivered_correctly)
                / max(1, sum(1 for r in completable if r.delivered_correctly)), 2
            ),
        },
        "etapas_de_fallo_en_completables": fail_stages,
        "tabla_causas": causes,
        "por_grupo": group_summary,
        "corridas": [r.__dict__ for r in results],
    }
