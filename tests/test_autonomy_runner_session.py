"""Propietario exclusivo de sesión, autorización de un solo uso y Runner sobre
el despachador real con el simulador de firmware (M5).

Evidencia: *probado con simulador de firmware* (``hardware.simulator``). Las
tablas "measured" de estas pruebas son FIXTURES sintéticos, no mediciones.
"""

from concurrent.futures import ThreadPoolExecutor
import copy
import threading
import time
import unittest
from types import SimpleNamespace

from app.application import Application
from app.autonomy_integration import make_runtime_probe

from app.config import defaults
from app.contracts import CORE_PATTERNS
from app.models import Command
from app.pulse_table import PATTERN_UNITS, PulseTable
from control.autonomy import DispatcherMotionPort, RunnerState
from control.command_dispatcher import Dispatcher
from control.controller import AutonomyBlocked, Controller
from control.safety import ArmAuthorization
from hardware.simulator import Simulator
from tests.test_autonomy_runner_support import (
    AlignDecide,
    FakeWorld,
    ProportionalFuzzy,
    abort,
    autonomy_cfg,
    move,
    wait,
    wait_until,
)

DRIVE = {"fl": 1, "fr": 1, "rl": 1, "rr": 1, "ms": 150}
ALL_TRUE_PROBE = lambda: {  # noqa: E731
    "video_fresco_camara_real": True, "sin_captura_dataset": True, "p0_contenido": True,
}


def measured_fixture_table():
    """Tabla con ``source: measured`` SINTÉTICA (fixture de prueba, no medida)."""
    points = [{"ms": ms, "n": 3, "mean": ms / 50, "std": 0.1, "drift_mean": 0.0,
               "drift_std": 0.0} for ms in (100, 150, 200)]
    return PulseTable({
        "schema_version": 1, "source": "measured", "date": "2026-11-29",
        "operator": None, "surface": None, "battery_note": "FIXTURE SINTÉTICO",
        "effect_threshold": {"cm": 0.5, "deg": 2.0},
        "measurement_resolution": {"cm": 0.5, "deg": 1.0},
        "patterns": {p: {"unit": PATTERN_UNITS[p], "min_effective_ms": 100,
                         "points": copy.deepcopy(points)} for p in CORE_PATTERNS},
    })


class WorldBridge:
    """Puente al simulador de firmware que además mueve el mundo sintético
    cuando el firmware simulado acepta un ``drive``."""

    def __init__(self, sim, world, patterns):
        self.sim, self.world = sim, world
        self.names = {tuple(v): k for k, v in patterns.items()}

    def request(self, action, params=None):
        result = self.sim.request(action, params)
        if action == "drive" and self.world is not None:
            directions = tuple(params[k] for k in ("fl", "fr", "rl", "rr"))
            self.world.apply(self.names[directions], params["ms"])
        return result

    def close(self):
        pass


class SessionTestCase(unittest.TestCase):
    mode = "simulacion"
    simulation = True

    def setUp(self):
        self.make()

    def make(self, mode=None, simulation=None, probe=None, table=None, provenance=None,
             **sections):
        mode = mode or self.mode
        simulation = self.simulation if simulation is None else simulation
        app = defaults()
        app["simulation"] = simulation
        self.app = app
        self.sim = Simulator()
        self.world = FakeWorld(provenance=provenance or ("simulacion" if simulation else "camara_real"))
        self.world.start()
        self.d = Dispatcher(WorldBridge(self.sim, self.world, app["patterns"]), self.sim, app)
        self.records = []
        if mode == "hardware":
            sections.setdefault("hardware_allowed", True)
        if "hardware_allowed" in sections:
            allowed = sections.pop("hardware_allowed")
            cfg = autonomy_cfg("off", **sections)
            cfg["mode"], cfg["hardware_allowed"] = mode, allowed
        else:
            cfg = autonomy_cfg(mode, **sections)
        self.ctrl = Controller(
            self.d, autonomy=cfg,
            pulse_table=table if table is not None else PulseTable.placeholder(),
            runtime_probe=probe, telemetry=self.records.append,
        )
        self.executed = []
        original = self.d._execute

        def spy(gen, command):
            self.executed.append((time.monotonic(), command.action, command.owner))
            return original(gen, command)

        self.d._execute = spy
        self.ctrl.tick()
        self.d.start()
        self.ticking = threading.Event()
        self.ticker = threading.Thread(target=self._tick, daemon=True)
        self.ticker.start()

    def _tick(self):  # emula el bucle de la UI (cada 50 ms)
        while True:
            self.ctrl.tick()
            if self.ticking.wait(0.05):
                return

    def tearDown(self):
        self.ticking.set()
        self.ticker.join(1)
        try:
            self.d.close()
        finally:
            self.world.close()

    def submit(self, action, params=None, owner="manual", timeout=2):
        return self.d.submit(Command(action, params or {}, owner=owner)).result(timeout)

    def verify(self):
        self.submit("verify")

    def arm_autonomous(self):
        auth = self.ctrl.authorize_autonomous_arm(True)
        return self.ctrl.arm_autonomous(auth).result(2), auth

    def history(self, action):
        return [p for a, p in self.sim.history if a == action]

    def start(self, decide=None, fuzzy=None, **kw):
        return self.ctrl.start_autonomous(decide or AlignDecide(), fuzzy or ProportionalFuzzy(),
                                          self.world, **kw)


class CaptureGateTests(SessionTestCase):
    def setUp(self):
        self.make(mode="propuesta", simulation=False, hardware_allowed=True,
                  table=measured_fixture_table())
        camera = SimpleNamespace(snapshot=lambda: {
            "frame": SimpleNamespace(source="camara_real"), "fresh": True, "age_s": 0.0,
        })
        self.application = SimpleNamespace(
            camera=camera, config=self.app, dispatcher=self.d,
            capture_lock=self.d.capture_gate, p0_contained=True,
        )
        self.ctrl.runtime_probe = make_runtime_probe(self.application)

    def test_dispatcher_holding_capture_gate_can_arm(self):
        self.verify()
        with self.d.capture_gate:
            pass  # espera a que termine la verificación
        result, _ = self.arm_autonomous()
        self.assertIn("session", result)
        self.assertEqual(len(self.history("arm")), 1)

    def test_dataset_holding_capture_gate_blocks_arm(self):
        self.verify()
        entered = threading.Event()
        release = threading.Event()

        def write_capture(*args):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("No se liberó la captura de prueba")

        self.application._write_capture = write_capture
        with ThreadPoolExecutor(max_workers=1) as executor:
            capture = executor.submit(
                Application._capture_now, self.application, "cubo", "rojo", "fixture"
            )
            try:
                self.assertTrue(entered.wait(2))
                report = self.ctrl._arm_gate({"estado_remoto_fresco": True})
                self.assertEqual(report.blockers, ("captura_de_dataset_activa",))
                authorization = self.ctrl.authorize_autonomous_arm(True)
                with self.assertRaisesRegex(PermissionError, "durante captura"):
                    self.ctrl.arm_autonomous(authorization).result(2)
            finally:
                release.set()
            capture.result(2)
        self.assertEqual(self.history("arm"), [])


class ArmingTests(SessionTestCase):
    def test_manual_arm_identical_to_before(self):
        self.ctrl.change_mode("manual")
        self.verify()
        self.submit("arm")
        self.assertEqual(self.d.safety.session_owner, "manual")
        self.assertEqual(self.d.safety.status, "Armado manual explícitamente")
        self.submit("drive", DRIVE)
        self.assertEqual(len(self.history("drive")), 1)
        with self.assertRaises(PermissionError):
            self.submit("drive", DRIVE, owner="autonomo")

    def test_manual_arm_rejected_in_automatic_mode(self):
        self.verify()
        with self.assertRaises(PermissionError):
            self.submit("arm")
        self.assertEqual(self.history("arm"), [])

    def test_autonomous_arm_with_authorization(self):
        self.verify()
        result, _ = self.arm_autonomous()
        self.assertIn("session", result)
        self.assertEqual(self.d.safety.session_owner, "autonomo")
        self.assertEqual(self.d.safety.status, "Armado autónomo autorizado por el operador")
        self.assertFalse(self.d.safety.has_pending_authorization())

    def test_autonomous_arm_without_or_with_forged_authorization(self):
        self.verify()
        with self.assertRaises(PermissionError):
            self.submit("arm", owner="autonomo")
        real = self.ctrl.authorize_autonomous_arm(True)
        forged = ArmAuthorization("0" * 32, real.generation, real.issued_at, real.expires_at)
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(forged).result(2)
        # El intento falsificado consumió la pendiente: la real ya no sirve.
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(real).result(2)
        self.assertEqual(self.history("arm"), [])

    def test_expired_authorization(self):
        self.tearDown()
        self.make(limits={"arm_authorization_ttl_s": 0.5})
        self.verify()
        auth = self.ctrl.authorize_autonomous_arm(True)
        time.sleep(0.6)
        with self.assertRaisesRegex(PermissionError, "caducada"):
            self.ctrl.arm_autonomous(auth).result(2)
        self.assertEqual(self.history("arm"), [])

    def test_reused_authorization(self):
        self.verify()
        _, auth = self.arm_autonomous()
        self.d.stop("prueba")
        wait_until(lambda: not self.d.stop_thread.is_alive())
        self.verify()
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(auth).result(2)
        self.assertEqual(len(self.history("arm")), 1)

    def test_authorization_from_other_generation(self):
        self.verify()
        auth = self.ctrl.authorize_autonomous_arm(True)
        self.d.stop("prueba")  # invalida: nueva generación
        wait_until(lambda: not self.d.stop_thread.is_alive())
        self.verify()
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(auth).result(2)
        self.assertEqual(self.history("arm"), [])

    def test_failed_attempt_consumes_authorization(self):
        auth = self.ctrl.authorize_autonomous_arm(True)  # aún sin verificar
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(auth).result(2)
        self.verify()
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(auth).result(2)
        self.assertEqual(self.history("arm"), [])

    def test_incompatible_mode(self):
        self.verify()
        auth = self.ctrl.authorize_autonomous_arm(True)
        self.ctrl.change_mode("manual")
        self.assertFalse(self.d.safety.has_pending_authorization())
        self.verify()
        with self.assertRaises(PermissionError):
            self.ctrl.arm_autonomous(auth).result(2)
        with self.assertRaises(AutonomyBlocked):
            self.ctrl.authorize_autonomous_arm(True)  # solo en Automático
        self.assertEqual(self.history("arm"), [])

    def test_confirmation_is_required(self):
        for value in (False, None, 1, "si"):
            with self.assertRaises(AutonomyBlocked):
                self.ctrl.authorize_autonomous_arm(value)

    def test_shadow_and_off_never_arm(self):
        for mode in ("sombra", "off"):
            self.tearDown()
            self.make(mode=mode)
            self.verify()
            with self.assertRaises(AutonomyBlocked):
                self.ctrl.authorize_autonomous_arm(True)
            # Aun con un testigo emitido por debajo, la compuerta lo bloquea.
            auth = self.d.safety.issue_arm_authorization(5)
            with self.assertRaisesRegex(PermissionError, "modo_autonomia_no_arma"):
                self.ctrl.arm_autonomous(auth).result(2)
            self.assertEqual(self.history("arm"), [])

    def test_real_robot_gate_blocks_without_hardware_allowed(self):
        self.tearDown()
        self.make(mode="propuesta", simulation=False, probe=ALL_TRUE_PROBE,
                  table=measured_fixture_table(), hardware_allowed=False)
        self.verify()
        with self.assertRaisesRegex(PermissionError, "hardware_no_permitido"):
            self.arm_autonomous()
        self.assertEqual(self.history("arm"), [])

    def test_real_robot_gate_fails_closed_without_probe_facts(self):
        self.tearDown()
        self.make(mode="propuesta", simulation=False, probe=None,
                  table=measured_fixture_table(), hardware_allowed=True)
        self.verify()
        with self.assertRaises(PermissionError) as ctx:
            self.arm_autonomous()
        for code in ("p0_no_resuelto_ni_contenido", "captura_de_dataset_activa",
                     "video_no_fresco_o_no_camara_real"):
            self.assertIn(code, str(ctx.exception))
        self.assertEqual(self.history("arm"), [])

    def test_real_robot_gate_rejects_placeholder_table(self):
        self.tearDown()
        self.make(mode="propuesta", simulation=False, probe=ALL_TRUE_PROBE,
                  hardware_allowed=True)
        self.verify()
        with self.assertRaisesRegex(PermissionError, "tabla_pulsos_placeholder_con_hardware_real"):
            self.arm_autonomous()

    def test_hardware_mode_blocked_while_uncalibrated(self):
        self.tearDown()
        self.make(mode="hardware", simulation=False, probe=ALL_TRUE_PROBE,
                  table=measured_fixture_table())
        self.verify()
        with self.assertRaisesRegex(PermissionError, "settle_sin_calibrar"):
            self.arm_autonomous()
        self.assertEqual(self.history("arm"), [])

    def test_simulation_mode_requires_app_simulation(self):
        with self.assertRaises(ValueError):
            self.ctrl.__class__(Dispatcher(Simulator(), Simulator(), dict(defaults(), simulation=False)),
                                autonomy=autonomy_cfg("simulacion"))

    def test_default_controller_is_off(self):
        d = Dispatcher(Simulator(), Simulator(), defaults())
        ctrl = Controller(d)
        self.assertEqual(ctrl.autonomy["mode"], "off")
        self.assertFalse(ctrl.autonomy["hardware_allowed"])
        with self.assertRaises(AutonomyBlocked):
            ctrl.start_autonomous(AlignDecide(), ProportionalFuzzy(), FakeWorld())
        with self.assertRaises(AutonomyBlocked):
            ctrl.authorize_autonomous_arm(True)


class OwnershipTests(SessionTestCase):
    def test_runner_cannot_arm_verify_or_release(self):
        port = DispatcherMotionPort(self.d, None, 0)
        for name in ("arm", "verify", "release", "arm_autonomous", "authorize_autonomous_arm"):
            self.assertFalse(hasattr(port, name))
        self.verify()
        self.arm_autonomous()
        before = len(self.executed)  # índice: el reloj de Windows tiene ~15 ms de resolución
        runner = self.start()
        runner.join(10)
        self.assertIs(runner.state, RunnerState.COMPLETADO)
        after = [(a, o) for _, a, o in self.executed[before:]]
        self.assertTrue(any(a == "drive" for a, _ in after))
        self.assertFalse([a for a, _ in after if a in ("arm", "verify", "release")])
        self.assertTrue(all(o == "autonomo" for a, o in after if a in ("drive", "heartbeat")))
        # Al completar, el Runner detuvo su propia sesión.
        wait_until(lambda: not self.sim.request("state")["armed"])
        self.assertIsNone(self.d.safety.session_owner)
        self.assertTrue(self.records)

    def test_heartbeat_owner_and_single_sequence(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[move()] * 2 + [wait()] * 10000))
        wait_until(lambda: len(self.history("drive")) == 2, timeout=5)
        time.sleep(0.6)
        heartbeats = [o for _, a, o in self.executed if a == "heartbeat"]
        self.assertGreaterEqual(len(heartbeats), 2)
        self.assertEqual(set(heartbeats), {"autonomo"})
        seqs = [p["seq"] for a, p in self.sim.history if a in ("heartbeat", "drive")]
        self.assertEqual(seqs, sorted(set(seqs)))  # estrictamente creciente, sin reinicio
        self.assertTrue(self.sim.request("state")["armed"])
        runner.cancel()

    def test_manual_excluded_during_autonomous_session_and_stop_operational(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000))
        with self.assertRaises(PermissionError):
            self.submit("drive", DRIVE)  # propietario manual
        with self.assertRaises(PermissionError):
            self.submit("enable", {"nombre": "base"})
        self.assertEqual(self.history("drive"), [])
        self.d.stop("STOP del operador")
        wait_until(lambda: runner.terminal)
        wait_until(lambda: not self.sim.request("state")["armed"])
        self.assertEqual(runner.finish_reason, "sesion_perdida_o_stop")
        self.assertIsNone(self.d.safety.session_owner)

    def test_autonomous_excluded_during_manual_session(self):
        self.ctrl.change_mode("manual")
        self.verify()
        self.submit("arm")
        with self.assertRaises(PermissionError):
            self.submit("drive", DRIVE, owner="autonomo")
        with self.assertRaises(AutonomyBlocked):
            self.start()
        # stop_autonomous nunca detiene una sesión ajena.
        self.ctrl.stop_autonomous()
        self.assertEqual(self.d.safety.session_owner, "manual")
        self.assertTrue(self.sim.request("state")["armed"])

    def test_mode_change_cancels_runner_and_session(self):
        self.verify()
        auth = self.ctrl.authorize_autonomous_arm(True)
        self.ctrl.arm_autonomous(auth).result(2)
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000))
        self.ctrl.change_mode("manual")
        self.assertIsNone(self.d.safety.session_owner)
        self.assertFalse(self.d.safety.session)
        runner.join(1)
        self.assertFalse(runner.alive)
        self.assertIs(runner.state, RunnerState.CANCELADO)
        wait_until(lambda: not self.sim.request("state")["armed"])

    def test_mode_change_invalidates_pending_authorization(self):
        self.verify()
        self.ctrl.authorize_autonomous_arm(True)
        self.assertTrue(self.d.safety.has_pending_authorization())
        self.ctrl.change_mode("dataset")
        self.assertFalse(self.d.safety.has_pending_authorization())

    def test_no_rearm_after_link_loss(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000))
        self.sim.online = False
        wait_until(lambda: runner.terminal)
        self.assertFalse(self.d.safety.session)
        self.sim.online = True
        wait_until(lambda: self.d.safety.connected, timeout=6)  # recuperación 03.3-C
        time.sleep(0.4)
        self.assertFalse(self.d.safety.session)
        self.assertIsNone(self.d.safety.session_owner)
        self.assertFalse(self.sim.request("state")["armed"])
        self.assertEqual(len(self.history("arm")), 1)
        self.assertTrue(runner.terminal)
        with self.assertRaises(RuntimeError):
            runner.start()

    def test_hung_runner_lets_lease_expire(self):
        self.verify()
        self.arm_autonomous()
        hang = threading.Event()

        def stuck(percept, outcome, now):
            hang.wait(10)
            return wait()

        runner = self.start(decide=AlignDecide(decisions=[stuck]))
        try:
            t0 = time.monotonic()
            wait_until(lambda: not self.d.safety.session, timeout=4)
            # ≤ 1 s sin actividad + lease 0,65 s + margen del supervisor.
            self.assertLess(time.monotonic() - t0, 2.5)
            wait_until(lambda: not self.sim.request("state")["armed"])
        finally:
            hang.set()
        runner.join(2)
        self.assertTrue(runner.terminal)
        self.assertEqual(self.history("drive"), [])

    def test_stop_while_runner_waits_for_feedback(self):
        self.verify()
        self.arm_autonomous()

        def pause_then_move(percept, outcome, now):
            self.world.paused = True  # sin fotogramas: el Runner queda esperando
            return move()

        runner = self.start(decide=AlignDecide(decisions=[pause_then_move]))
        wait_until(lambda: len(self.history("drive")) == 1)
        time.sleep(0.2)
        self.d.stop("STOP durante la espera")
        self.world.paused = False
        wait_until(lambda: runner.terminal)
        time.sleep(0.3)
        self.assertEqual(len(self.history("drive")), 1)  # ninguna orden posterior
        self.assertEqual(runner.finish_reason, "sesion_perdida_o_stop")

    def test_close_with_active_runner(self):
        self.verify()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000))
        t0 = time.monotonic()
        self.d.close()
        self.assertLess(time.monotonic() - t0, 3)
        runner.join(1)
        self.assertFalse(runner.alive)
        self.assertTrue(runner.terminal)
        self.assertFalse(self.sim.armed)

    def test_start_requires_autonomous_session(self):
        self.verify()
        with self.assertRaisesRegex(AutonomyBlocked, "Arme primero"):
            self.start()
        self.arm_autonomous()
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000))
        with self.assertRaisesRegex(AutonomyBlocked, "Runner activo"):
            self.start()
        runner.cancel()


class ModeTests(SessionTestCase):
    def test_shadow_with_foreign_manual_session(self):
        self.tearDown()
        self.make(mode="sombra")
        self.ctrl.change_mode("manual")
        self.verify()
        self.submit("arm")
        before = len(self.executed)
        runner = self.start(decide=AlignDecide(decisions=[move(), move(), abort("prueba")]))
        runner.join(5)
        self.assertIs(runner.state, RunnerState.ABORTADO)
        self.assertIn("habria_abortado:heuristica:prueba", runner.notes)
        own = [x for x in self.executed[before:] if x[2] == "autonomo" or x[1] != "heartbeat"]
        self.assertEqual(own, [])  # cero órdenes del Runner
        self.assertEqual(self.history("drive"), [])
        self.assertEqual(self.d.safety.session_owner, "manual")  # sesión ajena intacta
        self.assertTrue(self.sim.request("state")["armed"])
        self.assertIsNone(runner._report)  # no toca controller_at

    def test_propuesta_through_controller(self):
        self.tearDown()
        self.make(mode="propuesta")
        self.verify()
        self.arm_autonomous()
        decide = AlignDecide()
        runner = self.start(decide=decide)
        wait_until(lambda: self.ctrl.pending_proposal() is not None)
        time.sleep(0.2)
        self.assertEqual(self.history("drive"), [])
        proposal = self.ctrl.pending_proposal()
        self.assertTrue(self.ctrl.approve_proposal(proposal.id))
        self.assertFalse(self.ctrl.approve_proposal(proposal.id))
        wait_until(lambda: len(self.history("drive")) == 1)
        wait_until(lambda: self.ctrl.pending_proposal() is not None
                   and self.ctrl.pending_proposal().id != proposal.id)
        self.assertEqual(len(self.history("drive")), 1)
        self.assertTrue(self.ctrl.reject_proposal(self.ctrl.pending_proposal().id))
        runner.cancel()

    def test_real_robot_propuesta_with_probe(self):
        self.tearDown()
        self.make(mode="propuesta", simulation=False, probe=ALL_TRUE_PROBE,
                  table=measured_fixture_table(), hardware_allowed=True)
        self.verify()
        self.arm_autonomous()
        decide = AlignDecide()
        runner = self.start(decide=decide)
        wait_until(lambda: self.ctrl.pending_proposal() is not None)
        self.assertTrue(self.ctrl.approve_proposal(self.ctrl.pending_proposal().id))
        wait_until(lambda: decide.outcomes())
        outcome = decide.outcomes()[0]
        self.assertIn("retroalimentacion_no_calibrada", outcome.notes)
        self.assertEqual(len(self.history("drive")), 1)
        runner.cancel()

    def test_real_robot_runner_rejects_non_camera_provenance(self):
        self.tearDown()
        self.make(mode="propuesta", simulation=False, probe=ALL_TRUE_PROBE,
                  table=measured_fixture_table(), hardware_allowed=True,
                  provenance="simulacion")
        self.verify()
        self.arm_autonomous()
        runner = self.start()
        runner.join(3)
        self.assertEqual(runner.finish_reason, "procedencia_no_admitida_con_robot_real")
        self.assertEqual(self.history("drive"), [])

    def test_hardware_requires_explicit_start_confirmation(self):
        self.tearDown()
        self.make(mode="hardware", simulation=False, probe=ALL_TRUE_PROBE,
                  table=measured_fixture_table(),
                  visual_feedback={"settle_calibrated": True, "camera_latency_calibrated": True,
                                   "rest_calibrated": True},
                  grip={"x_target": 0.5, "size_norm_far": 0.2, "size_norm_grip": 0.6,
                        "calibrated": True},
                  classifier={"min_crop_px": 32})
        self.verify()
        self.arm_autonomous()  # compuertas completas (con fixtures) abiertas
        with self.assertRaisesRegex(AutonomyBlocked, "confirmación"):
            self.start()
        runner = self.start(decide=AlignDecide(decisions=[wait()] * 10000), confirmed=True)
        self.assertFalse(runner.terminal)
        runner.cancel()


if __name__ == "__main__":
    unittest.main()
