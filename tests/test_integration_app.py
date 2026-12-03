"""Cableado de la autonomía en ``Application`` (M6 §4), sin ciclos completos.

Evidencia: *probado con fixtures* (aplicación en simulación, temporales).
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from app.application import Application
from app import autonomy_config
from app.config import defaults
from control.controller import AutonomyBlocked
from hardware.protocol import APIError
from tests.test_integration_support import ACTUATIONS, Harness


class ConfigLoadingTest(unittest.TestCase):
    def make(self, autonomy_text=None, simulation=True, missing=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        config = defaults()
        config["dataset_dir"] = str(work / "dataset")
        autonomy = work / "autonomy.local.json"
        if autonomy_text is None and not missing:
            fixture = autonomy_config.defaults()
            fixture["pulse_table_path"] = "calibration/fixture_tabla_ausente.json"
            autonomy_text = json.dumps(fixture)
        if autonomy_text is not None:
            autonomy.write_text(autonomy_text, encoding="utf-8")
        app = Application(simulation=simulation, config=config, autonomy_path=autonomy,
                          telemetry_path=work / "t.jsonl", p0_path=work / "p0.json")
        self.addCleanup(app.close)
        return app

    def events(self, app):
        out = []
        while not app.events.empty():
            out.append(app.events.get_nowait())
        return out

    def test_missing_file_means_off(self):
        app = self.make(missing=True)
        self.assertFalse(Path(app.autonomy_path).exists())
        self.assertEqual(app.controller.autonomy["mode"], "off")
        self.assertEqual(app.autonomy_selection[0], "off")
        self.assertIn("modo_off", app.autonomy_gate_view()["blockers"])
        self.assertFalse(app.p0_contained)

    def test_measured_table_is_shared_by_runner_and_world(self):
        from app.pulse_table import PulseTable
        from app.config import ROOT
        h = Harness()
        self.addCleanup(h.close)
        h.app.pulse_table = PulseTable.load(ROOT/'calibration/pulse_table.json')
        session = h.start('simulacion')
        try:
            self.assertIs(session.live.world.table, h.app.pulse_table)
            self.assertIs(session.setup.world.table, h.app.pulse_table)
            self.assertEqual(session.live.world.table.source, 'measured')
        finally:
            h.app.stop_autonomy('fin de prueba de tabla compartida', wait=True)

    def test_invalid_file_degrades_to_off_with_event_and_app_opens(self):
        for text in ("{no json", json.dumps({"mode": "hardware", "extra": 1}),
                     json.dumps({"mode": "simulacion", "limits": {"cycle_timeout_s": -4}})):
            with self.subTest(text=text):
                app = self.make(text)
                self.assertEqual(app.controller.autonomy["mode"], "off")
                kinds = [kind for kind, _ in self.events(app)]
                self.assertIn("error", kinds)
                self.assertTrue(app.autonomy_notes)
                self.assertFalse(app.lifecycle_failed)

    def test_pulse_table_placeholder_only_in_simulation(self):
        app = self.make()
        self.assertEqual(app.pulse_table.source, "placeholder")
        c = dict(app.config, simulation=False)
        self.assertIsNone(app._load_pulse_table(c, app.autonomy_base))

    def test_invalid_pulse_table_file_is_ignored_with_event(self):
        app = self.make()
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "pulse_table.json"
            bad.write_text("{}", encoding="utf-8")
            base = dict(app.autonomy_base, pulse_table_path=str(bad))
            table = app._load_pulse_table(dict(app.config, simulation=False), base)
        self.assertIsNone(table)
        self.assertTrue(any("Tabla de pulsos" in note for note in app.autonomy_notes))

    def test_runtime_probe_keys_and_values(self):
        app = self.make()
        probe = app.runtime_probe()
        self.assertEqual(set(probe), {"video_fresco_camara_real", "sin_captura_dataset",
                                      "p0_contenido"})
        self.assertFalse(probe["video_fresco_camara_real"])  # sin cámara real
        self.assertTrue(probe["sin_captura_dataset"])
        self.assertFalse(probe["p0_contenido"])  # P0 abierto: siempre False sin bandera
        with app.capture_lock:
            self.assertFalse(app.runtime_probe()["sin_captura_dataset"])

    def test_selection_rules(self):
        app = self.make()
        for mode in ("hardware", "manual", None):
            with self.assertRaises(AutonomyBlocked):
                app.select_autonomy_mode(mode)
        with self.assertRaises(AutonomyBlocked):
            app.select_autonomy_mode("simulacion", "camara")
        cfg = app.select_autonomy_mode("simulacion")
        self.assertEqual(app.autonomy_selection, ("simulacion", "mundo_simulado"))
        self.assertEqual(cfg["mode"], "simulacion")
        app.select_autonomy_mode("off")
        self.assertEqual(app.controller.autonomy["mode"], "off")


class RealCameraWithoutCalibrationTest(unittest.TestCase):
    """Fuente ``camara`` (procedencia ``camara_real``) con la configuración por
    defecto (valores ``None``): no hay movimiento y la causa queda explicada."""

    def test_proposal_with_real_app_is_refused_with_reasons_and_nothing_is_sent(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        config = defaults()
        config["dataset_dir"] = str(work / "dataset")
        sent = []

        def offline(_bridge, action, params=None, key=None):
            sent.append(action)
            raise APIError("network", None)

        with mock.patch("app.application.HTTPBridge.request", offline):
            fixture = autonomy_config.defaults()
            fixture["pulse_table_path"] = "calibration/fixture_tabla_ausente.json"
            (work / "ausente.json").write_text(json.dumps(fixture), encoding="utf-8")
            app = Application(simulation=False, config=config,
                              autonomy_path=work / "ausente.json",
                              telemetry_path=work / "t.jsonl", p0_path=work / "p0.json")
            try:
                self.assertIsNone(app.pulse_table)  # sin tabla medida, sin placeholder
                app.select_autonomy_mode("propuesta")
                gates = app.autonomy_gate_view()
                for code in ("tabla_pulsos_ausente", "hardware_no_permitido",
                             "video_no_fresco_o_no_camara_real", "p0_no_resuelto_ni_contenido"):
                    self.assertIn(code, gates["blockers"])
                for code in ("x_objetivo_nulo", "agarre_sin_calibrar", "settle_sin_calibrar"):
                    self.assertIn(code, gates["warnings"])
                with self.assertRaises(AutonomyBlocked) as caught:
                    app.start_autonomy("propuesta", confirmed=True)
                self.assertIn("tabla_pulsos_ausente", str(caught.exception))
                for action in ("verify", "arm", "drive", "servo", "enable"):
                    self.assertNotIn(action, sent)
                with self.assertRaises(AutonomyBlocked):
                    app.start_autonomy("simulacion", confirmed=True)
                with self.assertRaises(AutonomyBlocked):
                    app.select_autonomy_mode("simulacion")
            finally:
                app.close()

    def test_shadow_on_camera_without_frames_only_waits(self):
        h = Harness()
        try:
            session = h.start("sombra", source="camara")
            time.sleep(0.6)
            self.assertFalse(session.runner.terminal)
            h.app.stop_autonomy("fin", wait=True)
            self.assertTrue(session.runner.terminal)
            history = h.history()
            for action in ACTUATIONS + ("arm", "stop"):
                self.assertNotIn(action, history)
            status = h.app.autonomy_status()
            self.assertEqual(status["session"]["provenance"], "camara_real")
            self.assertEqual(status["session"]["shape_source"], "sin_modelo")
        finally:
            h.close()


class LifecycleEdgeTest(unittest.TestCase):
    def setUp(self):
        self.h = Harness()

    def tearDown(self):
        self.h.close()

    def test_start_failure_after_arming_stops_own_session(self):
        with mock.patch.object(self.h.app.controller, "start_autonomous",
                               side_effect=RuntimeError("fallo inyectado")):
            with self.assertRaises(RuntimeError):
                self.h.start("simulacion")
        self.assertTrue(self.h.wait_for(
            lambda: "stop" in self.h.history()[self.h.history().index("arm"):], 3))
        self.assertEqual([a for a in self.h.history() if a in ACTUATIONS], [])
        self.assertFalse(self.h.app.dispatcher.safety.session)
        self.assertFalse(self.h.app.autonomy_starting)
        self.assertFalse(self.h.app.autonomy_session.live.alive)

    def test_start_refused_while_closing(self):
        self.h.app.closing.set()
        with self.assertRaises(AutonomyBlocked):
            self.h.start("simulacion")
        self.assertEqual(self.h.history(), [])

    def pending(self):
        return self.h.app.controller.pending_proposal()

    def actuations(self):
        return [a for a in self.h.history() if a in ACTUATIONS]

    def test_stop_concurrent_with_proposal_approval(self):
        session = self.h.start("propuesta")
        self.assertTrue(self.h.wait_for(lambda: self.pending() is not None, 10))
        proposal = self.pending()
        self.h.app.emergency_stop("STOP del operador")
        self.assertTrue(self.h.wait_terminal(session, 5))
        # Aprobar después del STOP no ejecuta nada.
        self.h.app.controller.approve_proposal(proposal.id)
        time.sleep(0.4)
        self.assertEqual(self.actuations(), [])

    def test_proposal_is_one_pulse_per_approval(self):
        session = self.h.start("propuesta")
        self.assertTrue(self.h.wait_for(lambda: self.pending() is not None, 10))
        first = self.pending()
        self.assertEqual(self.actuations(), [])
        self.assertTrue(self.h.app.controller.approve_proposal(first.id))
        self.assertFalse(self.h.app.controller.approve_proposal(first.id))  # doble clic
        self.assertTrue(self.h.wait_for(lambda: len(self.actuations()) == 1, 5))
        self.assertTrue(self.h.wait_for(
            lambda: self.pending() is not None and self.pending().id != first.id, 10))
        time.sleep(0.3)
        self.assertEqual(len(self.actuations()), 1)
        self.assertTrue(self.h.app.controller.reject_proposal(self.pending().id))
        self.h.app.emergency_stop("fin de prueba")
        self.assertTrue(self.h.wait_terminal(session, 5))
        self.assertEqual(len(self.actuations()), 1)

if __name__ == "__main__":
    unittest.main()
