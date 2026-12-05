"""M24b · Etapa 1: contrato v2 (``ActionKind.PULSE``) y pulso fijo en el Runner.

Evidencia: *probado con dobles sintéticos* (``FakeWorld``/``SpyMotion``) y *con el
simulador de firmware* (``hardware.simulator``) inyectado en las pruebas. La tabla
de pulsos real (``calibration/pulse_table.json``) solo se LEE; las tablas
``measured`` construidas aquí son fixtures sintéticos, no mediciones.
"""

import copy
import dataclasses
import json
import time
import unittest
from pathlib import Path

from app import contracts as C
from app.config import defaults as app_defaults
from app.contracts import (
    ActionKind,
    BehaviorStage,
    CycleRecord,
    Decision,
    MotionCaps,
    MotionRequest,
    ServoIntent,
    read_telemetry_line,
)
from app.pulse_table import PATTERN_UNITS, PulseTable
from control.autonomy import (
    NOTE_FIXED_PULSE,
    AutonomyRunner,
    ProposalBox,
    RunnerSettings,
    RunnerState,
)
from tests.test_autonomy_runner_support import (
    AlignDecide,
    FakeWorld,
    ProportionalFuzzy,
    SpyMotion,
    autonomy_cfg,
    done,
    gate_ok,
    move,
    wait,
    wait_until,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_TABLE = ROOT / "calibration" / "pulse_table.json"
PULSE_CAPS = MotionCaps(200, ("girar_derecha", "atras", "adelante"))


def pulse(pattern="girar_derecha", ms=200, caps=PULSE_CAPS, stage=BehaviorStage.BUSCAR, **kw):
    return Decision(stage, ActionKind.PULSE, None, None, None, caps, None,
                    f"pulso {pattern} {ms} ms", motion=MotionRequest(pattern, ms), **kw)


def table_fixture(points_ms=(50, 100, 200), minimum=50, usable=None):
    """Tabla ``measured`` SINTÉTICA (no medida) para límites del Runner."""
    points = [{"ms": ms, "n": 3, "mean": ms / 5, "std": 0.1, "drift_mean": None,
               "drift_std": None} for ms in points_ms]
    patterns = {}
    for name, unit in PATTERN_UNITS.items():
        ok = usable is None or name in usable
        patterns[name] = {"unit": unit, "min_effective_ms": minimum if ok else None,
                          "points": copy.deepcopy(points)}
    return PulseTable({
        "schema_version": 2, "source": "measured", "date": "2026-12-04",
        "operator": None, "surface": None, "battery_note": "FIXTURE SINTÉTICO",
        "effect_threshold": {"cm": 0.5, "deg": 2.0},
        "measurement_resolution": {"cm": 0.5, "deg": 1.0},
        "patterns": patterns,
    })


# ---------------------------------------------------------------------------
# Contrato v2
# ---------------------------------------------------------------------------


class ContractV2Tests(unittest.TestCase):
    def test_version_and_new_members(self):
        self.assertEqual(C.CONTRACT_VERSION, 2)
        self.assertEqual(C.READABLE_CONTRACT_VERSIONS, (1, 2))
        self.assertEqual(ActionKind.PULSE.value, "pulse")
        self.assertEqual(BehaviorStage.BUSCAR_ESTACION.value, "buscar_estacion")
        self.assertEqual(C.PULSE_PATTERNS, ("girar_derecha", "atras", "adelante"))
        for lateral in ("izquierda", "derecha"):
            self.assertNotIn(lateral, C.PULSE_PATTERNS)

    def test_valid_pulse(self):
        d = pulse()
        self.assertIsNone(d.profile)
        self.assertEqual(d.motion, MotionRequest("girar_derecha", 200))
        self.assertEqual(d.options, (d,))

    def test_pulse_requires_caps_and_motion_and_no_profile(self):
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.BUSCAR, ActionKind.PULSE, None, None, None, None, None, "x",
                     motion=MotionRequest("atras", 100))
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.BUSCAR, ActionKind.PULSE, None, None, None, PULSE_CAPS, None,
                     "x")
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.BUSCAR, ActionKind.PULSE, "busqueda", None, None, PULSE_CAPS,
                     None, "x", motion=MotionRequest("atras", 100))

    def test_pulse_never_lateral_nor_left_turn(self):
        caps = MotionCaps(200, ("izquierda", "derecha", "girar_izquierda"))
        for pattern in ("izquierda", "derecha", "girar_izquierda"):
            with self.assertRaises(ValueError):
                pulse(pattern, 100, caps=caps)

    def test_pulse_pattern_and_ms_within_caps(self):
        with self.assertRaises(ValueError):
            pulse("atras", 100, caps=MotionCaps(200, ("girar_derecha",)))
        with self.assertRaises(ValueError):
            pulse("girar_derecha", 250, caps=MotionCaps(200, ("girar_derecha",)))

    def test_motion_only_in_pulse(self):
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.ALINEAR, ActionKind.MOVE, "alineacion", 3, None, PULSE_CAPS,
                     None, "x", motion=MotionRequest("adelante", 100))
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.BUSCAR, ActionKind.WAIT, None, None, None, None, None, "x",
                     motion=MotionRequest("adelante", 100))

    def test_move_is_unchanged(self):
        d = Decision(BehaviorStage.ALINEAR, ActionKind.MOVE, "alineacion", 3, None,
                     MotionCaps(150, ("girar_derecha",)), None, "alinear")
        self.assertIsNone(d.motion)
        self.assertEqual(d.alternatives, ())
        with self.assertRaises(ValueError):
            Decision(BehaviorStage.ALINEAR, ActionKind.MOVE, "alineacion", None, None,
                     MotionCaps(150, ("girar_derecha",)), None, "sin objetivo")

    def test_v1_positional_construction_still_works(self):
        d = Decision(BehaviorStage.ABORTADO, ActionKind.ABORT, None, None, None, None, None,
                     "abortar", "motivo")
        self.assertEqual(d.abort_reason, "motivo")
        names = [f.name for f in dataclasses.fields(Decision)]
        self.assertEqual(names[-2:], ["motion", "alternatives"])

    def test_alternatives_validation(self):
        alt = pulse()
        servo = Decision(BehaviorStage.RECOGER, ActionKind.SERVO, None, None, None, None,
                         ServoIntent("garra", 60), "abrir", alternatives=[alt])
        self.assertEqual(servo.alternatives, (alt,))  # lista → tupla
        self.assertEqual(servo.options, (servo, alt))
        with self.assertRaises(ValueError):  # una espera no lleva alternativas
            Decision(BehaviorStage.BUSCAR, ActionKind.WAIT, None, None, None, None, None, "x",
                     alternatives=(alt,))
        with self.assertRaises(ValueError):  # alternativa que no es actuación
            pulse(alternatives=(wait(),))
        with self.assertRaises(ValueError):  # sin anidamiento
            pulse(alternatives=(servo,))
        with self.assertRaises(ValueError):
            pulse(alternatives=(alt,) * (C.MAX_ALTERNATIVES + 1))
        with self.assertRaises(TypeError):
            pulse(alternatives=("girar",))

    def test_cycle_record_v2_serializes_pulse(self):
        rec = CycleRecord("propuesta", "camara_real", BehaviorStage.BUSCAR, 1, 1.0, 1.2,
                          pulse(alternatives=(pulse("atras", 100),)))
        data = read_telemetry_line(rec.to_json_line())
        self.assertEqual(data["contract_version"], 2)
        self.assertEqual(data["decision"]["kind"], "pulse")
        self.assertEqual(data["decision"]["motion"], {"pattern": "girar_derecha", "ms": 200})
        self.assertEqual(data["decision"]["alternatives"][0]["motion"]["pattern"], "atras")

    def test_v1_telemetry_is_still_readable(self):
        v1 = {"contract_version": 1, "mode": "propuesta", "stage": "alinear",
              "decision": {"kind": "move", "profile": "alineacion", "track_id": 7}}
        data = read_telemetry_line(json.dumps(v1))
        self.assertEqual(data["decision"]["motion"], None)
        self.assertEqual(data["decision"]["alternatives"], [])
        self.assertIsNone(read_telemetry_line(json.dumps({"contract_version": 1}))
                          .get("decision"))
        for bad in ({"contract_version": 3}, {"contract_version": True}, {}, []):
            with self.assertRaises(ValueError):
                read_telemetry_line(json.dumps(bad))
        with self.assertRaises(ValueError):
            read_telemetry_line("{no json")


# ---------------------------------------------------------------------------
# Runner con dobles sintéticos
# ---------------------------------------------------------------------------


class PulseRunnerTests(unittest.TestCase):
    def setUp(self):
        self.worlds, self.runners = [], []

    def tearDown(self):
        for r in self.runners:
            r.cancel("fin de prueba")
            r.join(3)
        for w in self.worlds:
            w.close()

    def build(self, decisions, mode="hardware", table=None, cfg=None, gate=None, session=None,
              motion_script=None):
        w = FakeWorld().start()
        self.worlds.append(w)
        m = SpyMotion(world=w, script=motion_script)
        d = AlignDecide(decisions=decisions)
        cfg = cfg or autonomy_cfg(mode)
        s = RunnerSettings.from_configs(cfg, app_defaults())
        session = session if session is not None else {"ok": True}
        r = AutonomyRunner(
            settings=s, decide=d, fuzzy=ProportionalFuzzy(), observation=w,
            pulse_table=table if table is not None else PulseTable.load(REAL_TABLE),
            motion=m, gate=gate or gate_ok(), session_ok=lambda: session["ok"],
            proposals=ProposalBox() if mode == "propuesta" else None,
        )
        self.runners.append(r)
        return w, m, d, r

    def run_to_end(self, r, timeout=10):
        r.start()
        r.join(timeout)
        self.assertFalse(r.alive)
        return r

    def test_real_table_45_degree_turn_is_sent_once_with_time_evidence(self):
        # 200 ms es un punto MEDIDO de girar_derecha (45°): predict no extrapola.
        table = PulseTable.load(REAL_TABLE)
        self.assertIsNotNone(table.predict("girar_derecha", 200))
        _, m, d, r = self.build([pulse(), done()])
        self.run_to_end(r)
        self.assertIs(r.state, RunnerState.COMPLETADO)
        self.assertEqual([c[2] for c in m.drives()], [("girar_derecha", 200)])
        outcome = d.outcomes()[0]
        self.assertEqual((outcome.kind, outcome.status, outcome.evidence),
                         ("drive", "ok", "solo_tiempo"))
        self.assertIsNotNone(outcome.observed)  # hubo un fotograma posterior válido
        self.assertIn(NOTE_FIXED_PULSE, outcome.notes)
        self.assertIsNone(outcome.ex_delta)  # el Runner no inventa el efecto

    def test_lateral_or_unlisted_pattern_aborts_without_sending(self):
        for pattern, reason in (("izquierda", "patron_lateral_prohibido_en_automatico"),
                                ("girar_izquierda", "patron_no_permitido")):
            d = pulse()
            # Defensa en profundidad: una Decision manipulada tras validarse.
            object.__setattr__(d, "motion", object.__new__(MotionRequest))
            object.__setattr__(d.motion, "pattern", pattern)
            object.__setattr__(d.motion, "ms", 100)
            _, m, _, r = self.build([d])
            self.run_to_end(r)
            self.assertEqual(r.finish_reason, reason)
            self.assertEqual(m.calls, [])

    def test_ms_above_global_max_aborts_without_sending(self):
        cfg = autonomy_cfg("hardware", limits={"global_max_ms": 150})
        _, m, _, r = self.build([pulse("girar_derecha", 200)], cfg=cfg)
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "duracion_fuera_de_tope")
        self.assertEqual(m.calls, [])

    def test_ms_outside_measured_range_is_never_extrapolated(self):
        cfg = autonomy_cfg("hardware", limits={"global_max_ms": 300})
        caps = MotionCaps(300, ("atras",))
        _, m, _, r = self.build([pulse("atras", 250, caps=caps)], cfg=cfg,
                                table=table_fixture((50, 100, 200)))
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "pulso_fuera_del_rango_medido")
        self.assertEqual(m.calls, [])

    def test_ms_below_min_effective_aborts(self):
        _, m, _, r = self.build([pulse("adelante", 50)], table=table_fixture(minimum=100))
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "duracion_fuera_de_tope")
        self.assertEqual(m.calls, [])

    def test_pattern_not_usable_in_table_or_no_table_aborts(self):
        _, m, _, r = self.build([pulse("atras", 100)],
                                table=table_fixture(usable=("girar_derecha",)))
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "patron_no_permitido")
        self.assertEqual(m.calls, [])

    def test_stage_budget_applies_to_pulses(self):
        cfg = autonomy_cfg("hardware", limits={"max_pulses_per_stage": 2})
        _, m, _, r = self.build([pulse(), pulse(), pulse()], cfg=cfg)
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "presupuesto_de_pulsos_agotado")
        self.assertEqual(len(m.drives()), 2)
        cfg = autonomy_cfg("hardware", limits={"max_ms_per_stage": 300})
        _, m, _, r = self.build([pulse(), pulse()], cfg=cfg)
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "presupuesto_de_ms_agotado")
        self.assertEqual(len(m.drives()), 1)

    def test_gates_are_revalidated_just_before_sending(self):
        from app.autonomy_config import GateReport
        calls = []

        def gate(facts):
            calls.append(dict(facts))
            return GateReport(("stop_pendiente",), False)

        _, m, _, r = self.build([pulse()], gate=gate)
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "compuertas_bloqueadas:stop_pendiente")
        self.assertEqual(m.calls, [])
        self.assertTrue(calls[0]["video_fresco_camara_real"])

    def test_session_loss_aborts_without_sending(self):
        session = {"ok": True}

        def lose(percept, outcome, now):
            session["ok"] = False
            return pulse()

        _, m, _, r = self.build([lose], session=session)
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "sesion_perdida_o_stop")
        self.assertEqual(m.calls, [])

    def test_rejected_pulse_is_never_resent(self):
        _, m, d, r = self.build([pulse(), pulse()], motion_script=["busy", "busy"])
        self.run_to_end(r)
        self.assertEqual(r.finish_reason, "rechazos_consecutivos")
        self.assertEqual(len(m.drives()), 2)  # dos decisiones distintas, ninguna reenviada
        # El primer rechazo se entrega al comportamiento; el segundo termina el ciclo.
        self.assertEqual([o.status for o in d.outcomes()], ["rechazada"])

    def test_paso_a_paso_requires_single_use_approval(self):
        _, m, d, r = self.build([pulse()] + [wait()] * 10000, mode="propuesta",
                                cfg=autonomy_cfg("propuesta"))
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        p = r.proposals.pending()
        time.sleep(0.2)
        self.assertEqual(m.calls, [])  # nada sin aprobación
        self.assertEqual((p.kind, p.pattern, p.ms), ("drive", "girar_derecha", 200))
        self.assertTrue(r.proposals.approve(p.id, 5.0))
        self.assertFalse(r.proposals.approve(p.id, 5.0))
        wait_until(lambda: len(m.drives()) == 1)
        wait_until(lambda: len(d.outcomes()) == 1)
        self.assertEqual(d.outcomes()[0].pattern, "girar_derecha")


# ---------------------------------------------------------------------------
# Runner sobre el despachador real con el simulador de firmware
# ---------------------------------------------------------------------------

from tests.test_autonomy_runner_session import SessionTestCase  # noqa: E402


class PulseFirmwareSimulatorTests(SessionTestCase):
    mode = "hardware"

    def test_pulse_goes_through_dispatcher_with_autonomous_owner(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[pulse(), pulse("atras", 100)]
                                               + [wait()] * 10000))
        wait_until(lambda: len(self.history("drive")) == 2, timeout=6)
        drives = self.history("drive")
        right = {k: v for k, v in zip(("fl", "fr", "rl", "rr"), self.app["patterns"]["girar_derecha"])}
        back = {k: v for k, v in zip(("fl", "fr", "rl", "rr"), self.app["patterns"]["atras"])}
        self.assertEqual({k: drives[0][k] for k in right}, right)
        self.assertEqual(drives[0]["ms"], 200)
        self.assertEqual({k: drives[1][k] for k in back}, back)
        self.assertEqual(drives[1]["ms"], 100)
        owners = {o for _, a, o in self.executed if a in ("drive", "heartbeat")}
        self.assertEqual(owners, {"autonomo"})
        # El latido sigue saliendo durante la espera posterior (0,25 s).
        time.sleep(0.6)
        self.assertGreaterEqual(len([1 for _, a, _ in self.executed if a == "heartbeat"]), 2)
        runner.cancel()
        runner.join(2)
        self.assertTrue(runner.terminal)

    def test_stop_cancels_pulse_cycle_immediately(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[pulse()] + [wait()] * 10000))
        wait_until(lambda: len(self.history("drive")) == 1, timeout=6)
        self.d.stop("STOP de prueba")
        runner.join(2)
        self.assertTrue(runner.terminal)
        wait_until(lambda: not self.sim.request("state")["armed"])
        self.assertEqual(len(self.history("drive")), 1)  # nada después del STOP

    def test_safety_timings_are_unchanged(self):
        from control.communication import HEARTBEAT_CONFIRMATION_LIMIT_S, STATE_MAX_AGE_S
        self.assertEqual(self.app["heartbeat_s"], 0.25)
        self.assertEqual(self.app["controller_lease_s"], 0.65)
        self.assertEqual(HEARTBEAT_CONFIRMATION_LIMIT_S, 0.75)
        self.assertEqual(STATE_MAX_AGE_S, 0.75)
        self.verify()
        self.arm_autonomous()
        # Caducidad del firmware (simulado): 1 200 ms sin latido ⇒ desarme.
        remaining = self.sim.request("state")["heartbeat_remaining_ms"]
        self.assertTrue(0 < remaining <= 1200)


if __name__ == "__main__":
    unittest.main()
