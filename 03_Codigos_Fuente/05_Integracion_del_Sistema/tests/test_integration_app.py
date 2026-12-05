"""Cableado de la autonomía en ``Application`` física (M6 §4), sin red física.

Evidencia: *probado con simulador de firmware inyectado y fixtures temporales*.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from app.application import Application
from app import autonomy_config
from app.config import defaults
from app.models import Frame, Observation
from control.controller import AutonomyBlocked
from hardware.protocol import APIError
from hardware.simulator import Simulator
from tests.test_integration_support import ACTUATIONS, Harness


def _sim_bridges(_cfg):
    sim = Simulator()
    return sim, sim, sim, sim


def _attach_fresh_camera(app):
    """Inyecta fotogramas frescos de ``camara_real`` para ejercitar propuestas sin cámara física."""
    seq = {"n": 0}
    image = np.zeros((240, 320, 3), np.uint8)

    def cam_snapshot():
        seq["n"] += 1
        now = time.monotonic()
        frame = Frame(seq["n"], now, image, 15.0, "g1", "camara_real")
        return {"frame": frame, "fresh": True, "age_s": 0.0, "status": "Conectada"}

    def vision_snapshot():
        seq["n"] += 1
        now = time.monotonic()
        frame = Frame(seq["n"], now, image, 15.0, "g1", "camara_real")
        obs = Observation(
            frame_id=seq["n"], received_at=now, generation="g1", vision_revision=0,
            dimensions=(320, 240), objects=(), markers=(), tracking_state="sin_objetivo",
            track_id=None, target=None, processing_ms=1.0,
        )
        res = SimpleNamespace(frame=frame, observation=obs, normalized=image)
        return {"result": res, "fps": 15.0, "errors": 0}

    app.camera.snapshot = cam_snapshot
    app.vision.snapshot = vision_snapshot


class ConfigLoadingTest(unittest.TestCase):
    def make(self, autonomy_text=None, missing=False):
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
        app = Application(
            config=config, autonomy_path=autonomy,
            telemetry_path=work / "t.jsonl", p0_path=work / "p0.json",
            bridge_factory=_sim_bridges,
        )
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

    def test_invalid_file_degrades_to_off_with_event_and_app_opens(self):
        for text in ("{no json", json.dumps({"mode": "hardware", "extra": 1}),
                     json.dumps({"mode": "simulacion"}),
                     json.dumps({"mode": "sombra"}),
                     json.dumps({"mode": "propuesta", "limits": {"cycle_timeout_s": -4}})):
            with self.subTest(text=text):
                app = self.make(text)
                self.assertEqual(app.controller.autonomy["mode"], "off")
                kinds = [kind for kind, _ in self.events(app)]
                self.assertIn("error", kinds)
                self.assertTrue(app.autonomy_notes)
                self.assertFalse(app.lifecycle_failed)

    def test_never_loads_placeholder_pulse_table(self):
        app = self.make()
        self.assertIsNone(app.pulse_table)

    def test_invalid_pulse_table_file_is_ignored_with_event(self):
        app = self.make()
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "pulse_table.json"
            bad.write_text("{}", encoding="utf-8")
            base = dict(app.autonomy_base, pulse_table_path=str(bad))
            table = app._load_pulse_table(app.config, base)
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
        for mode in ("simulacion", "sombra", "manual", None):
            with self.assertRaises(AutonomyBlocked):
                app.select_autonomy_mode(mode)
        with self.assertRaises(AutonomyBlocked):
            app.select_autonomy_mode("propuesta", "mundo_simulado")
        cfg = app.select_autonomy_mode("propuesta")
        self.assertEqual(app.autonomy_selection, ("propuesta", "camara"))
        self.assertEqual(cfg["mode"], "propuesta")
        app.select_autonomy_mode("hardware")
        self.assertEqual(app.autonomy_selection, ("hardware", "camara"))
        self.assertIn("hardware_no_permitido", app.autonomy_gate_view()["blockers"])
        app.select_autonomy_mode("off")
        self.assertEqual(app.controller.autonomy["mode"], "off")


class RealCameraWithoutCalibrationTest(unittest.TestCase):
    """Aplicación física sin robot conectado: abre desarmada y nada se envía."""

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
            app = Application(config=config,
                              autonomy_path=work / "ausente.json",
                              telemetry_path=work / "t.jsonl", p0_path=work / "p0.json")
            try:
                self.assertIsNone(app.pulse_table)  # sin tabla medida, sin placeholder
                self.assertFalse(app.dispatcher.safety.session)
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


class LifecycleEdgeTest(unittest.TestCase):
    def setUp(self):
        self.h = Harness(
            p0=json.dumps({"p0_contenido": True, "nota": "fixture de prueba"}),
            autonomy_overrides={"hardware_allowed": True},
        )
        _attach_fresh_camera(self.h.app)

    def tearDown(self):
        self.h.close()

    def test_start_failure_after_arming_stops_own_session(self):
        with mock.patch.object(self.h.app.controller, "start_autonomous",
                               side_effect=RuntimeError("fallo inyectado")):
            with self.assertRaises(RuntimeError):
                self.h.start("propuesta")
        self.assertTrue(self.h.wait_for(
            lambda: "stop" in self.h.history()[self.h.history().index("arm"):], 3))
        self.assertEqual([a for a in self.h.history() if a in ACTUATIONS], [])
        self.assertFalse(self.h.app.dispatcher.safety.session)
        self.assertFalse(self.h.app.autonomy_starting)

    def test_start_refused_while_closing(self):
        self.h.app.closing.set()
        with self.assertRaises(AutonomyBlocked):
            self.h.start("propuesta")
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
