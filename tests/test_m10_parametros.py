"""M10: parámetros físicos de garra/brazo, movimiento fino y zona muerta de giro.

Todo es SINTÉTICO (fixtures en memoria o directorios temporales) o SIMULADO. No
lee ``config.local.json`` ni ``autonomy.local.json``, no abre la cámara y no usa
la red. Evidencia: *probado con fixtures* / *probado en simulación* (no física).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ai.fuzzy import FuzzyController
from ai.heuristics import HeuristicMachine
from app import autonomy_config, motion_policy
from app.autonomy_integration import (load_autonomy_with_measurements,
                                      simulation_autonomy_config)
from app.config import (ARM_DEFAULTS, BASE_LOGICAL_RANGE, ROOT, check_servo_target, defaults,
                        load, save, servo_limits, validate)
from app.contracts import (ActionKind, ActuationOutcome, BehaviorStage, Decision, FuzzyOutput,
                           MotionCaps, MotionRequest, ServoIntent)
from app.pulse_table import PulseTable
from control.arm_sequence import (NOT_EXECUTED_REASON, ArmSequencer, ArmSettings,
                                  base_settle_s, grip_close_angles)
from control.autonomy import RunnerSettings, RunnerState
from simulation.alignment import summarize, sweep
from tests.test_autonomy_runner_support import (TRACE, AlignDecide, FakeWorld,
                                                ProportionalFuzzy, SpyMotion, autonomy_cfg,
                                                build_runner, move)
from tests.test_heuristics import ident, pct, recoger_state, tgt

S = BehaviorStage
MEASURED_TABLE = ROOT / "calibration" / "pulse_table.json"
CLOSES = {"cubo": 45, "cilindro": 48, "prisma_triangular": 47}


# ---------------------------------------------------------------------------
# 1. Límites de base y garra (aceptación y rechazo)
# ---------------------------------------------------------------------------


class ServoLimitsTest(unittest.TestCase):
    def test_base_logical_range_accepts_35_to_90_and_rejects_outside(self):
        c = defaults()
        self.assertEqual(BASE_LOGICAL_RANGE, (35, 90))
        for degree in (35, 75, 90):
            self.assertEqual(check_servo_target(c, "base", degree), degree)
        for degree in (34, 91, 100, 115):
            with self.subTest(degree=degree), self.assertRaisesRegex(ValueError, "35–90"):
                check_servo_target(c, "base", degree)

    def test_gripper_keeps_35_to_60(self):
        c = defaults()
        for degree in (35, 45, 60):
            self.assertEqual(check_servo_target(c, "garra", degree), degree)
        for degree in (34, 61, 90):
            with self.subTest(degree=degree), self.assertRaisesRegex(ValueError, "35–60"):
                check_servo_target(c, "garra", degree)

    def test_types_and_unknown_servo_are_rejected(self):
        c = defaults()
        for name, degree in (("base", 75.0), ("base", True), ("base", "75"), ("muñeca", 50)):
            with self.subTest(name=name, degree=degree), self.assertRaises(ValueError):
                check_servo_target(c, name, degree)

    def test_custom_max_above_90_is_kept_but_never_widens_the_range(self):
        c = defaults()
        c["servos"]["base"]["max"] = 100  # el firmware lo admite; se conserva en el archivo
        c = validate(c)
        self.assertEqual(c["servos"]["base"]["max"], 100)
        self.assertEqual(servo_limits(c, "base"), (35, 90))
        with self.assertRaisesRegex(ValueError, "tope mecánico izquierdo"):
            check_servo_target(c, "base", 95)
        c["servos"]["base"]["max"] = 85  # un límite configurado MENOR sí restringe
        self.assertEqual(servo_limits(c, "base"), (35, 85))
        with self.assertRaisesRegex(ValueError, "límites configurados 35–85"):
            check_servo_target(c, "base", 88)

    def test_runner_settings_use_the_effective_range(self):
        app = defaults()
        app["servos"]["base"]["max"] = 110
        s = RunnerSettings.from_configs(autonomy_cfg(), app)
        self.assertEqual(dict(s.servos["base"]), {"min": 35, "max": 90})
        self.assertEqual(dict(s.servos["garra"]), {"min": 35, "max": 60})

    def test_dispatcher_rejects_base_outside_range_from_any_path(self):
        from control.command_dispatcher import Dispatcher
        from control.controller import Controller
        from app.models import Command
        from hardware.simulator import Simulator

        sim = Simulator()
        config = defaults()
        config["servos"]["base"]["max"] = 110  # personalizado: no amplía el rango
        d = Dispatcher(sim, sim, validate(config))
        ctrl = Controller(d)
        ctrl.change_mode("manual")
        d.start()
        self.addCleanup(d.close)
        for degree in (91, 100, 34):
            # Un rechazo de validación invalida la sesión (falla segura previa a M10):
            # cada intento parte de una verificación y un armado explícitos.
            ctrl.tick()
            for action in ("verify", "arm"):
                ctrl.tick()
                d.submit(Command(action, {})).result(2)
            before = len(sim.history)
            with self.subTest(degree=degree), self.assertRaisesRegex(ValueError, "grado"):
                ctrl.tick()
                d.submit(Command("servo", {"nombre": "base", "grado": degree})).result(2)
            self.assertFalse([a for a, _ in sim.history[before:] if a == "servo"])

    def test_manual_tab_uses_the_same_check_before_sending(self):
        from ui.tabs.manual import ManualTab

        sent = []
        fake = SimpleNamespace(app=SimpleNamespace(config=defaults(),
                                                   command=lambda *a: sent.append(a)))
        for degree in (91, 115, 34):
            with self.subTest(degree=degree), self.assertRaisesRegex(ValueError, "35–90"):
                ManualTab.servo(fake, "base", degree)
        self.assertEqual(sent, [])


# ---------------------------------------------------------------------------
# 2. Configuración: posiciones de base y migración de config.local.json
# ---------------------------------------------------------------------------


class ArmConfigMigrationTest(unittest.TestCase):
    def write(self, directory, config):
        path = Path(directory) / "config.local.json"
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return path

    def test_defaults_are_the_measured_positions(self):
        self.assertEqual(defaults()["arm"], {"base_detect_deg": 35, "base_grasp_deg": 75})
        self.assertEqual(ARM_DEFAULTS, defaults()["arm"])

    def test_old_file_without_arm_loads_with_warning_and_is_not_written(self):
        old = defaults()
        del old["arm"]
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, old)
            before = path.read_bytes()
            with self.assertLogs("app.config", level="WARNING") as logs:
                c = load(path)
            self.assertIn("arm.base_detect_deg/base_grasp_deg ausentes", "".join(logs.output))
            self.assertEqual(c["arm"], {"base_detect_deg": 35, "base_grasp_deg": 75})
            self.assertEqual(path.read_bytes(), before)  # load nunca escribe
            save(c, path)
            with self.assertNoLogs("app.config", level="WARNING"):
                self.assertEqual(load(path), c)

    def test_custom_values_are_kept_and_partial_section_completed(self):
        custom = defaults()
        custom["arm"] = {"base_detect_deg": 40, "base_grasp_deg": 70}
        partial = defaults()
        partial["arm"] = {"base_detect_deg": 38}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertNoLogs("app.config", level="WARNING"):
                self.assertEqual(load(self.write(directory, custom))["arm"],
                                 {"base_detect_deg": 40, "base_grasp_deg": 70})
            with self.assertLogs("app.config", level="WARNING"):
                self.assertEqual(load(self.write(directory, partial))["arm"],
                                 {"base_detect_deg": 38, "base_grasp_deg": 75})

    def test_invalid_positions_are_rejected(self):
        for arm in ({"base_detect_deg": 34, "base_grasp_deg": 75},
                    {"base_detect_deg": 35, "base_grasp_deg": 91},
                    {"base_detect_deg": 35.0, "base_grasp_deg": 75},
                    {"base_detect_deg": 35, "base_grasp_deg": 75, "extra": 1},
                    "35/75"):
            c = defaults()
            c["arm"] = arm
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                validate(c)

    def test_public_examples_carry_the_section(self):
        for name in ("config.example.json", "calibration/config.compartida.json"):
            c = json.loads((ROOT / name).read_text(encoding="utf-8-sig"))
            self.assertEqual(c["arm"], ARM_DEFAULTS, name)
            self.assertEqual(validate(c)["arm"], ARM_DEFAULTS)

    def test_arm_settings_validate_against_the_logical_range(self):
        app = defaults()
        s = ArmSettings.from_configs(simulation_autonomy_config(), app)
        self.assertEqual((s.detect_deg, s.grasp_deg), (35, 75))
        self.assertEqual(dict(s.grip_close_by_shape), CLOSES)
        app["servos"]["base"]["max"] = 110
        app["arm"]["base_grasp_deg"] = 100  # el archivo lo admitiría (max 110)…
        with self.assertRaisesRegex(ValueError, "35–90"):  # …pero Python no
            ArmSettings.from_configs(simulation_autonomy_config(), app)


# ---------------------------------------------------------------------------
# 3. Secuencia del brazo (detección → agarre) y reglas de cierre
# ---------------------------------------------------------------------------


def decision(stage, kind, servo=None, profile=None, caps=None, track=None, reason="prueba"):
    return Decision(stage, kind, profile, track, None, caps, servo, reason)


def outcome_for(d, at, status="ok", accepted=True):
    kind = "enable" if d.kind is ActionKind.ENABLE_SERVO else "servo"
    return ActuationOutcome(kind, accepted, status, "solo_tiempo", None, None, d.servo, at,
                            at + 0.01 if accepted else None, None, None, None, ())


class FakeMachine:
    """Doble de la heurística con estado mínimo (etapa, forma, orden pendiente)."""

    def __init__(self, decisions=(), label=None):
        self.decisions = list(decisions)
        self.calls = []
        self.not_executed = []
        self.state = SimpleNamespace(stage=S.INACTIVO, target_label=label, pending=None)

    @property
    def stage(self):
        return self.state.stage

    def __call__(self, percept, outcome, now):
        self.calls.append(outcome)
        d = self.decisions.pop(0) if self.decisions else decision(
            self.state.stage if self.state.stage is not S.INACTIVO else S.BUSCAR,
            ActionKind.WAIT)
        if d.stage not in (S.ABORTADO, S.COMPLETADO):
            self.state.stage = d.stage
        return d

    def on_not_executed(self, d, reason, now):
        self.not_executed.append(reason)


class SpyMachine:
    """Cuenta las consultas a una heurística real sin alterar su comportamiento."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __call__(self, percept, outcome, now):
        self.calls.append(outcome)
        return self.inner(percept, outcome, now)

    stage = property(lambda self: self.inner.stage)
    state = property(lambda self: self.inner.state)

    def on_not_executed(self, d, reason, now):
        self.inner.on_not_executed(d, reason, now)


def settings(latency_s=0.5, closes=None):
    return ArmSettings(35, 75, latency_s, dict(CLOSES if closes is None else closes))


class Driver:
    """Alimenta el secuenciador con fotogramas nuevos y resultados ``ok``."""

    def __init__(self, seq, prov="simulacion"):
        self.seq, self.t, self.fid, self.prov = seq, 100.0, 0, prov
        self.outcome = None
        self.log = []

    def step(self, dt=0.1, targets=()):
        self.t += dt
        self.fid += 1
        d = self.seq(pct(ident(self.fid, self.t, prov=self.prov), targets), self.outcome, self.t)
        self.outcome = None
        self.log.append(d)
        if d.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO) and d.servo.name == "base":
            self.outcome = outcome_for(d, self.t)
        return d

    def until_heuristic(self, machine, limit=60, dt=0.1):
        calls = len(machine.calls)
        for _ in range(limit):
            d = self.step(dt)
            if len(machine.calls) > calls:
                return d
        raise AssertionError("la heurística nunca fue consultada")

    def base_orders(self):
        return [(d.kind.value, d.servo.degrees) for d in self.log
                if d.servo is not None and d.servo.name == "base"]


class ArmSequenceTest(unittest.TestCase):
    def test_detect_position_before_the_heuristic_observes(self):
        machine = FakeMachine()
        drv = Driver(ArmSequencer(machine, settings()))
        first = drv.step()
        self.assertEqual((first.kind, first.servo, first.stage),
                         (ActionKind.ENABLE_SERVO, ServoIntent("base", 75), S.BUSCAR))
        drv.until_heuristic(machine)
        self.assertEqual(drv.base_orders(), [("enable_servo", 75), ("servo", 35)])
        # La heurística nunca recibe resultados de la base (no son suyos).
        self.assertTrue(all(o is None for o in machine.calls))
        self.assertEqual(drv.seq.commanded_base_deg, 35)

    def test_no_new_order_until_settle_plus_latency_has_elapsed(self):
        machine = FakeMachine()
        seq = ArmSequencer(machine, settings(latency_s=0.5))
        d1 = seq(pct(ident(1, 100.0)), None, 100.0)  # activar
        d2 = seq(pct(ident(2, 101.0)), outcome_for(d1, 100.0), 101.0)
        self.assertIs(d2.kind, ActionKind.WAIT)  # 0,8 s de activación + margen + latencia
        self.assertIn("asentamiento", d2.reason)
        d3 = seq(pct(ident(3, 101.4)), None, 101.4)
        self.assertEqual((d3.kind, d3.servo.degrees), (ActionKind.SERVO, 35))
        ready = 101.41 + base_settle_s(75, 35) + 0.05 + 0.5
        early = seq(pct(ident(4, ready - 0.05)), outcome_for(d3, 101.4), ready - 0.05)
        self.assertIs(early.kind, ActionKind.WAIT)
        self.assertEqual(machine.calls, [])
        seq(pct(ident(5, ready + 0.01)), None, ready + 0.01)
        self.assertEqual(len(machine.calls), 1)

    def test_returns_to_grasp_before_final_approach_and_reports_not_executed(self):
        final = decision(S.APROXIMAR, ActionKind.MOVE, profile="final", track=1,
                         caps=MotionCaps(100, ("adelante",)))
        far = decision(S.APROXIMAR, ActionKind.MOVE, profile="aproximacion", track=1,
                       caps=MotionCaps(200, ("adelante",)))
        machine = FakeMachine([decision(S.ALINEAR, ActionKind.WAIT), far, final, final])
        drv = Driver(ArmSequencer(machine, settings()))
        drv.until_heuristic(machine)
        self.assertIs(drv.step().kind, ActionKind.MOVE)  # lejos: la base sigue en detección
        d = drv.step()
        self.assertEqual((d.kind, d.servo), (ActionKind.SERVO, ServoIntent("base", 75)))
        self.assertEqual(machine.not_executed, [NOT_EXECUTED_REASON])
        later = drv.until_heuristic(machine)
        self.assertEqual((later.kind, later.profile), (ActionKind.MOVE, "final"))
        self.assertEqual(drv.base_orders(), [("enable_servo", 75), ("servo", 35), ("servo", 75)])

    def test_gripper_orders_wait_for_the_grasp_position(self):
        enable = decision(S.RECOGER, ActionKind.ENABLE_SERVO, servo=ServoIntent("garra", 60))
        machine = FakeMachine([decision(S.ALINEAR, ActionKind.WAIT), enable, enable], "cubo")
        drv = Driver(ArmSequencer(machine, settings()))
        drv.until_heuristic(machine)
        d = drv.step()
        self.assertEqual(d.servo, ServoIntent("base", 75))
        self.assertEqual(drv.until_heuristic(machine).servo, ServoIntent("garra", 60))

    def test_new_cycle_goes_back_to_detection(self):
        machine = FakeMachine([decision(S.TRANSPORTAR, ActionKind.WAIT),
                               decision(S.BUSCAR, ActionKind.WAIT)], "cubo")
        drv = Driver(ArmSequencer(machine, settings()))
        first = drv.until_heuristic(machine)  # detección; la heurística ya está en TRANSPORTAR
        self.assertEqual(first.servo, ServoIntent("base", 75))
        d = drv.until_heuristic(machine)  # BUSCAR (nuevo ciclo) ⇒ detección
        self.assertEqual(d.servo, ServoIntent("base", 35))
        self.assertEqual([deg for _, deg in drv.base_orders()], [75, 35, 75, 35])

    def test_base_failure_aborts_without_retry(self):
        for status, accepted in (("rechazada", False), ("timeout", False), ("cancelada", False)):
            with self.subTest(status=status):
                seq = ArmSequencer(FakeMachine(), settings())
                d1 = seq(pct(ident(1, 100.0)), None, 100.0)
                d2 = seq(pct(ident(2, 100.5)), outcome_for(d1, 100.0, status, accepted), 100.5)
                self.assertIs(d2.kind, ActionKind.ABORT)
                self.assertIn(f"base_{status}", d2.abort_reason)
                for i in range(3):  # terminal: nunca vuelve a pedir la base
                    d = seq(pct(ident(3 + i, 101.0 + i)), None, 101.0 + i)
                    self.assertIs(d.kind, ActionKind.ABORT)

    def test_unexpected_base_outcome_aborts(self):
        seq = ArmSequencer(FakeMachine(), settings())
        stray = outcome_for(decision(S.BUSCAR, ActionKind.SERVO, servo=ServoIntent("base", 60)),
                            99.0)
        self.assertIs(seq(pct(ident(1, 100.0)), stray, 100.0).kind, ActionKind.ABORT)

    def test_not_executed_base_order_aborts_but_shadow_continues(self):
        seq = ArmSequencer(FakeMachine(), settings())
        d1 = seq(pct(ident(1, 100.0)), None, 100.0)
        seq.on_not_executed(d1, "propuesta_rechazada", 100.1)
        self.assertIs(seq(pct(ident(2, 100.2)), None, 100.2).kind, ActionKind.ABORT)
        machine = FakeMachine()
        shadow = ArmSequencer(machine, settings())
        t = 100.0
        for i in range(4):
            d = shadow(pct(ident(i + 1, t)), None, t)
            if d.servo is not None:
                shadow.on_not_executed(d, "sombra_sin_envio", t)
            t += 0.1
        self.assertTrue(machine.calls)  # la sombra sigue observando
        self.assertEqual(shadow.notes, ["base_no_enviada_en_sombra:75",
                                        "base_no_enviada_en_sombra:35"])

    def test_heuristic_not_executed_is_forwarded(self):
        machine = FakeMachine()
        seq = ArmSequencer(machine, settings())
        foreign = move()
        seq.on_not_executed(foreign, "difusa:zona_muerta", 1.0)
        self.assertEqual(machine.not_executed, ["difusa:zona_muerta"])

    def test_reset_clears_the_sequence(self):
        seq = ArmSequencer(FakeMachine(), settings())
        Driver(seq).until_heuristic(seq.machine)
        seq.reset()
        self.assertIsNone(seq.commanded_base_deg)


class GripCloseRulesTest(unittest.TestCase):
    """Cierre solo con forma confirmada, con SU ángulo, nunca 35° sobre una pieza."""

    def run_close(self, degrees, label="cubo", stage=S.RECOGER, prov="simulacion",
                  closes=None):
        close = decision(stage, ActionKind.SERVO, servo=ServoIntent("garra", degrees))
        enable = decision(S.RECOGER, ActionKind.ENABLE_SERVO, servo=ServoIntent("garra", 60))
        machine = FakeMachine([decision(S.RECOGER, ActionKind.WAIT), enable, close], label)
        drv = Driver(ArmSequencer(machine, settings(closes=closes)), prov=prov)
        # 1.ª consulta (RECOGER) tras la detección ⇒ la base va a agarre (75°).
        self.assertEqual(drv.until_heuristic(machine).servo, ServoIntent("base", 75))
        # 2.ª consulta: activar la garra (HOME 60°) ya con la base en agarre.
        self.assertEqual(drv.until_heuristic(machine).servo, ServoIntent("garra", 60))
        drv.outcome = outcome_for(enable, drv.t)
        return drv.step(), machine

    def test_each_shape_closes_at_its_measured_angle(self):
        for shape, degrees in CLOSES.items():
            with self.subTest(shape=shape):
                d, _ = self.run_close(degrees, label=shape, prov="camara_real")
                self.assertEqual((d.kind, d.servo), (ActionKind.SERVO, ServoIntent("garra", degrees)))

    def test_wrong_angle_for_the_shape_aborts(self):
        d, machine = self.run_close(48, label="cubo")
        self.assertIs(d.kind, ActionKind.ABORT)
        self.assertIn("cierre_inconsistente", d.abort_reason)
        self.assertIn("brazo:cierre_bloqueado", machine.not_executed)

    def test_no_close_without_confirmed_shape(self):
        for label, stage in ((None, S.RECOGER), ("desconocida", S.RECOGER), ("cubo", S.ALINEAR)):
            with self.subTest(label=label, stage=stage):
                d, _ = self.run_close(45, label=label, stage=stage)
                self.assertIs(d.kind, ActionKind.ABORT)
                self.assertIn("cierre_sin_forma_confirmada", d.abort_reason)

    def test_full_close_is_never_ordered_on_a_piece(self):
        d, _ = self.run_close(35, label="cubo", closes={})
        self.assertIs(d.kind, ActionKind.ABORT)
        self.assertIn("cierre_total_prohibido", d.abort_reason)

    def test_real_camera_without_shape_angle_aborts_simulation_example_allowed(self):
        d, _ = self.run_close(38, label="cubo", prov="camara_real", closes={})
        self.assertIs(d.kind, ActionKind.ABORT)
        self.assertIn("cierre_sin_angulo_por_figura", d.abort_reason)
        d, _ = self.run_close(38, label="cubo", prov="simulacion", closes={})
        self.assertEqual(d.servo, ServoIntent("garra", 38))  # ejemplo rotulado de simulación

    def test_close_angles_come_from_contact_minus_squeeze(self):
        self.assertEqual(grip_close_angles({"grip_contact_deg": CLOSES}), CLOSES)
        self.assertEqual(grip_close_angles({"grip_contact_deg": CLOSES, "grip_squeeze_deg": 2}),
                         {k: v - 2 for k, v in CLOSES.items()})
        self.assertEqual(grip_close_angles({"grip_contact_deg": None}), {})

    def test_real_heuristic_never_closes_an_unconfirmed_shape(self):
        cfg = simulation_autonomy_config()
        machine = SpyMachine(HeuristicMachine(cfg))
        drv = Driver(ArmSequencer(machine, ArmSettings.from_configs(cfg, defaults())))
        drv.until_heuristic(machine)
        idn = ident(drv.fid, drv.t)
        machine.inner.state = recoger_state(idn, label="cubo", last_now=drv.t,
                                            cycle_started_at=drv.t - 1, last_action_at=None)
        for state in ("incierta", "pendiente", "sin_modelo"):
            for _ in range(15):
                drv.step(targets=(tgt(ident(drv.fid + 1, drv.t + 0.1), ex=0.0, size=0.35,
                                      roi=True, state=state),))
        garra = [d for d in drv.log if d.servo is not None and d.servo.name == "garra"]
        self.assertEqual(garra, [])
        self.assertEqual(drv.base_orders()[-1], ("servo", 75))


# ---------------------------------------------------------------------------
# 4. Política de movimiento: sin laterales en automático y zona muerta
# ---------------------------------------------------------------------------


class MotionPolicyTest(unittest.TestCase):
    def test_no_lateral_pattern_in_any_automatic_profile(self):
        configs = [simulation_autonomy_config(),
                   load_autonomy_with_measurements(Path("no_existe.json"), True)]
        for cfg in configs:
            for name, entry in cfg["heuristic"]["profiles"].items():
                with self.subTest(profile=name):
                    self.assertFalse(set(entry["patterns"]) & {"izquierda", "derecha"})
            self.assertEqual(cfg["heuristic"]["profiles"]["alineacion"]["patterns"],
                             ["girar_izquierda", "girar_derecha"])

    def test_explicit_private_laterals_are_removed_and_noted(self):
        with tempfile.TemporaryDirectory() as directory:
            private = autonomy_config.defaults()
            private["heuristic"] = {"profiles": {"final": {"patterns": ["adelante", "izquierda"]}}}
            path = Path(directory) / "autonomy.json"
            path.write_text(json.dumps(private), encoding="utf-8")
            with self.assertLogs("app.autonomy_integration", level="INFO") as logs:
                cfg = load_autonomy_with_measurements(path, True)
            self.assertEqual(cfg["heuristic"]["profiles"]["final"]["patterns"], ["adelante"])
            self.assertIn("laterales retirados", "".join(logs.output))
        only = autonomy_config.defaults()
        only["heuristic"] = {"profiles": {"alineacion": {"patterns": ["izquierda", "derecha"]}}}
        with self.assertRaisesRegex(ValueError, "sin laterales"):
            motion_policy.apply(only)

    def test_runner_aborts_if_a_lateral_ever_reaches_it(self):
        caps = MotionCaps(200, ("izquierda", "derecha", "girar_izquierda"))
        for pattern in ("izquierda", "derecha"):
            with self.subTest(pattern=pattern):
                w = FakeWorld().start()
                self.addCleanup(w.close)
                m = SpyMotion(world=w)
                f = ProportionalFuzzy(override=[FuzzyOutput("mover", MotionRequest(pattern, 150),
                                                            TRACE)])
                r = build_runner(world=w, motion=m, fuzzy=f, decide=AlignDecide(
                    decisions=[move(caps=caps)]))
                r.start()
                r.join(10)
                self.assertIs(r.state, RunnerState.ABORTADO)
                self.assertEqual(r.finish_reason, "patron_lateral_prohibido_en_automatico")
                self.assertEqual(m.drives(), [])

    def test_default_dead_zone_is_at_least_half_the_measured_min_step(self):
        table = PulseTable.load(MEASURED_TABLE)
        step = motion_policy.rotation_min_step_deg(table)
        self.assertEqual(step, 10.0)  # girar_derecha 50 ms (girar_izquierda 9°)
        policy = motion_policy.defaults()
        self.assertGreaterEqual(policy["dead_zone_deg"], step / 2)
        self.assertEqual(motion_policy.check_against_table(policy, table), ())
        small = dict(policy, dead_zone_deg=4.0)
        self.assertIn("menor que la mitad", motion_policy.check_against_table(small, table)[0])

    def test_dead_zone_conversion_and_precedence(self):
        self.assertAlmostEqual(motion_policy.deg_to_ex(5.5, 60.0),
                               math.tan(math.radians(5.5)) / math.tan(math.radians(30)))
        self.assertAlmostEqual(motion_policy.ex_to_deg(motion_policy.deg_to_ex(7, 66), 66), 7)
        # Sin HFOV medido no se inventa la conversión: se conserva fuzzy.dead_zone.
        cfg, notes = motion_policy.apply(autonomy_config.defaults())
        self.assertNotIn("dead_zone", cfg["fuzzy"])
        self.assertTrue(any("zona_muerta_angular_inactiva" in n for n in notes))
        sim = simulation_autonomy_config()
        enter = round(motion_policy.deg_to_ex(5.5, 60.0), 4)
        self.assertEqual(sim["fuzzy"]["dead_zone"]["enter"], enter)
        self.assertEqual(sim["heuristic"]["ex_tolerance"], enter)
        explicit = simulation_autonomy_config(overrides={"fuzzy.dead_zone":
                                                         {"enter": 0.3, "exit": 0.35}})
        self.assertEqual(explicit["fuzzy"]["dead_zone"], {"enter": 0.3, "exit": 0.35})

    def test_policy_section_validation_and_old_files(self):
        old = autonomy_config.defaults()
        del old["motion_policy"]
        self.assertEqual(autonomy_config.validate(old)["motion_policy"], motion_policy.defaults())
        self.assertNotIn("motion_policy", old)  # validate no muta la entrada
        for bad in ({"dead_zone_deg": 0.5}, {"dead_zone_deg": "5"}, {"camera_hfov_deg": 10},
                    {"hysteresis_deg": math.nan}, {"extra": 1}):
            c = autonomy_config.defaults()
            c["motion_policy"] = dict(c["motion_policy"], **bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                autonomy_config.validate(c)

    def test_final_profile_misalignment_goes_back_to_rotation(self):
        cfg = simulation_autonomy_config()
        h = cfg["heuristic"]
        centred = cfg["fuzzy"]["ex_terms"]["centrado"][3]
        self.assertLessEqual(h["realign_ex"], centred)
        self.assertLess(h["grip_ex_tolerance"], h["realign_ex"])
        self.assertLessEqual(h["ex_tolerance"], h["grip_ex_tolerance"])


class AlignmentSimulationTest(unittest.TestCase):
    """Convergencia sin oscilación con la tabla MEDIDA (simulación, no física)."""

    @classmethod
    def setUpClass(cls):
        cls.table = PulseTable.load(MEASURED_TABLE)
        cls.thetas = tuple(t for t in range(-60, 61, 4) if t != 0)

    def run_sweep(self, dz):
        cfg = simulation_autonomy_config(overrides={"motion_policy.dead_zone_deg": dz})
        return sweep(self.thetas, range(4), table=self.table,
                     fuzzy=FuzzyController(cfg["fuzzy"]),
                     ex_tolerance=cfg["heuristic"]["ex_tolerance"], max_ms=200)

    def test_default_dead_zone_converges_without_limit_cycles(self):
        runs = self.run_sweep(motion_policy.DEFAULT_DEAD_ZONE_DEG)
        summary = summarize(runs)
        self.assertEqual(summary["convergen"], summary["corridas"], summary)
        self.assertLessEqual(summary["max_cambios_de_signo"], 2)  # a lo sumo un sobrepaso
        self.assertLessEqual(summary["max_pulsos"], 5)
        self.assertLessEqual(summary["con_oscilacion_(>=2_cambios_de_signo)"],
                             0.02 * summary["corridas"])
        for run in runs:  # todas las órdenes fueron giros
            self.assertTrue(all(p in ("girar_izquierda", "girar_derecha")
                                for _, p, _, _ in run.trace))

    def test_without_angular_dead_zone_it_oscillates(self):
        cfg = simulation_autonomy_config()
        reference = dict(cfg["fuzzy"], dead_zone={"enter": 0.02, "exit": 0.04})
        runs = sweep(self.thetas, range(4), table=self.table,
                     fuzzy=FuzzyController(reference), ex_tolerance=0.02, max_ms=200)
        summary = summarize(runs)
        default = summarize(self.run_sweep(motion_policy.DEFAULT_DEAD_ZONE_DEG))
        self.assertGreater(summary["con_oscilacion_(>=2_cambios_de_signo)"],
                           5 * max(1, default["con_oscilacion_(>=2_cambios_de_signo)"]))
        self.assertLess(summary["convergen"], summary["corridas"])


# ---------------------------------------------------------------------------
# 4b. Distancia de agarre desde la geometría (propuesta desde capturas sintéticas)
# ---------------------------------------------------------------------------


def capture(shape, cx, cy, w=80, h=70, area=None, W=320, H=240, **extra):
    record = {"figura": shape, "W": W, "H": H, "bbox": [cx - w / 2, cy - h / 2, w, h]}
    if area is not None:
        record["area_ratio"] = area
    record.update(extra)
    return record


class GripGeometryTest(unittest.TestCase):
    def captures(self, area=True):
        out = []
        for shape, dx, ratio in (("cubo", 0, 0.040), ("cilindro", 2, 0.036),
                                 ("prisma_triangular", -2, 0.025)):
            for k in (-1, 0, 1):
                out.append(capture(shape, 168 + dx + k, 180 + k,
                                   area=ratio if area else None))
        return out

    def test_proposal_from_nine_captures(self):
        from app.grip_geometry import propose

        p = propose(self.captures(), margin=0.03)
        self.assertAlmostEqual(p["x_target"], 168 / 320, places=4)
        x, y, w, h = p["grip_roi"]
        self.assertAlmostEqual(x, 165 / 320 - 0.03, places=4)
        self.assertAlmostEqual(x + w, 171 / 320 + 0.03, places=4)
        self.assertAlmostEqual(y, 179 / 240 - 0.03, places=4)
        self.assertAlmostEqual(p["size_norm_grip"], round(math.sqrt(0.025), 4))  # prisma
        self.assertIsNone(p["geometria"]["conversion_pixel_cm"])  # nunca se inventa
        self.assertEqual(p["geometria"]["camara_a_garra_cm"], 10.0)
        self.assertEqual(p["advertencias"], [])

    def test_without_contour_area_size_is_not_proposed(self):
        from app.grip_geometry import propose

        p = propose(self.captures(area=False))
        self.assertIsNone(p["size_norm_grip"])
        self.assertTrue(any("area_ratio" in w for w in p["advertencias"]))

    def test_rejects_incomplete_or_inconsistent_captures(self):
        from app.grip_geometry import propose

        full = self.captures()
        bad_cases = {
            "faltan": full[:-1],
            "base": full[:-1] + [capture("prisma_triangular", 168, 180, base_deg=35)],
            "fuera": full[:-1] + [capture("prisma_triangular", 310, 180)],
            "area": full[:-1] + [capture("prisma_triangular", 168, 180, area=0.5)],
            "figura": full + [capture("esfera", 168, 180)],
        }
        for name, captures in bad_cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                propose(captures)

    def test_script_prints_proposal_and_writes_nothing(self):
        import contextlib
        import io
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "proponer", ROOT / "scripts" / "proponer_agarre_desde_capturas.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capturas.json"
            path.write_text(json.dumps({"capturas": self.captures()}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                module.main([str(path)])
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["capturas.json"])
        self.assertIn("x_target", json.loads(out.getvalue()))


# ---------------------------------------------------------------------------
# 5. Extremo a extremo en simulación con la tabla medida y los cierres medidos
# ---------------------------------------------------------------------------


class MeasuredEndToEndTest(unittest.TestCase):
    """Aplicación real en simulación (firmware simulado): base 35 → 75 antes de
    la garra, cierre por figura y ningún lateral. Evidencia: SIMULACIÓN."""

    def test_three_shapes_with_measured_table_and_closes(self):
        from tests.test_integration_support import Harness

        def one(shape):
            h = Harness()
            try:
                h.app.autonomy_base["heuristic"].pop("grip_contact_deg", None)  # ⇒ medidos
                h.app.pulse_table = PulseTable.load(MEASURED_TABLE)
                session = h.start("simulacion", shape=shape)
                h.wait_terminal(session, 120)
                return (session.runner.state.value, session.runner.finish_reason,
                        session.live.world.deliveries(), list(h.firmware.history),
                        list(session.records))
            finally:
                h.close()

        lateral = ([1, 1, -1, -1], [-1, -1, 1, 1])
        # Ejecución secuencial: tres Application en tiempo real a la vez compiten por
        # el GIL bajo la carga de la suite completa (sin debilitar ninguna aserción).
        results = [one(s) for s in CLOSES]
        for (shape, close), (state, reason, deliveries, history, records) in zip(
                CLOSES.items(), results):
            with self.subTest(shape=shape):
                self.assertEqual(state, "completado", reason)
                self.assertEqual(len(deliveries), 1)
                servos = [(a, p.get("nombre"), p.get("grado")) for a, p in history
                          if a in ("servo", "enable")]
                self.assertEqual(servos[:3], [("enable", "base", None), ("servo", "base", 35),
                                              ("servo", "base", 75)])
                self.assertIn(("servo", "garra", close), servos)
                self.assertFalse([p for a, p in history if a == "servo"
                                  and p.get("nombre") == "garra" and p.get("grado") < close])
                drives = [[p[k] for k in ("fl", "fr", "rl", "rr")] for a, p in history
                          if a == "drive"]
                self.assertTrue(drives)
                self.assertFalse([d for d in drives if d in lateral])
                # Toda aproximación final EJECUTADA ocurre con la base ya en 75°.
                grasp_at = next(i for i, r in enumerate(records) if r.outcome
                                and r.outcome.servo == ServoIntent("base", 75))
                finals = [i for i, r in enumerate(records) if r.decision is not None
                          and r.decision.profile == "final" and r.outcome is not None]
                self.assertTrue(all(i > grasp_at for i in finals), (grasp_at, finals))


if __name__ == "__main__":
    unittest.main()
