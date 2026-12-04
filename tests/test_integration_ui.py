"""Pestaña Automático integrada (aplicación física) con Tk real y red física bloqueada.

El simulador de firmware se inyecta únicamente dentro de la prueba mediante
``bridge_factory``; nunca existe modo simulación en la aplicación ni en la UI.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from app.application import Application
from app import autonomy_config
from app.autonomy_integration import describe_shape
from app.config import defaults
from hardware.bridge import HTTPBridge
from hardware.simulator import Simulator
from tests.test_integration_app import _attach_fresh_camera
from tests.test_integration_support import ACTUATIONS
from ui.main_window import MainWindow
from ui.tabs.automatico import MODE_LABELS, PAUSE_TOOLTIP


def pump(window, seconds=0.15):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        window.update()
        time.sleep(0.005)


def pump_until(window, predicate, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        window.update()
        if predicate():
            return True
        time.sleep(0.01)
    return False


class AutomaticTabIntegrationTest(unittest.TestCase):
    def setUp(self):
        gc.collect()
        self.temp = tempfile.TemporaryDirectory()
        work = Path(self.temp.name)
        config = defaults()
        config["dataset_dir"] = str(work / "dataset")
        fixture = autonomy_config.defaults()
        fixture["hardware_allowed"] = True
        fixture["pulse_table_path"] = "calibration/pulse_table.json"
        (work / "autonomy.json").write_text(json.dumps(fixture), encoding="utf-8")
        (work / "p0.json").write_text(
            json.dumps({"p0_contenido": True, "nota": "fixture de prueba"}), encoding="utf-8"
        )
        self.loading = patch("app.application.load", return_value=config)
        self.loading.start()
        self.network = patch.object(
            HTTPBridge, "request",
            side_effect=AssertionError("Hardware real prohibido en prueba UI"),
        )
        self.network.start()
        self.sim = Simulator()
        self.app = Application(
            autonomy_path=work / "autonomy.json",
            telemetry_path=work / "t.jsonl",
            p0_path=work / "p0.json",
            bridge_factory=lambda _c: (self.sim, self.sim, self.sim, self.sim),
        )
        _attach_fresh_camera(self.app)
        self.window = MainWindow(self.app)
        self.auto = self.window.auto
        pump(self.window)

    def tearDown(self):
        self.app.close()
        self.window.destroy()
        self.loading.stop()
        self.network.stop()
        self.temp.cleanup()

    # -- utilidades --------------------------------------------------------------

    def history(self):
        return [a for a, _ in list(self.sim.history)]

    def choose(self, mode):
        self.auto.mode_var.set(MODE_LABELS[mode])
        self.auto.select_mode()
        self.assertTrue(pump_until(self.window, lambda: not self.auto.busy))
        self.auto.refresh_autonomy(force=True)

    def start_with_confirmation(self, mode, answer=True):
        self.choose(mode)
        with patch("ui.tabs.automatico.confirm", return_value=answer) as asked:
            self.auto.start.invoke()
            self.assertTrue(pump_until(self.window, lambda: not self.auto.busy))
        return asked

    def runner(self):
        return self.app.controller.runner

    # -- pruebas ---------------------------------------------------------------

    def test_only_paso_a_paso_and_automatico_modes_and_no_simulation_controls(self):
        values = [str(v) for v in self.auto.mode_select.cget("values")]
        self.assertEqual(values, ["Paso a paso", "Automático"])
        self.assertFalse(hasattr(self.auto, "sim_options"))
        self.assertFalse(hasattr(self.auto, "top_view"))
        self.assertIn("disabled", self.auto.pause.state())  # sin pausa segura
        self.assertIn("disabled", self.auto.approve.state())
        self.assertIn("disabled", self.auto.reject.state())
        self.assertIn("Sin pausa segura", PAUSE_TOOLTIP)
        self.assertEqual(self.window.connection.cget("text"), "Sin conexión con el robot")
        self.assertEqual(self.history(), [])

    def test_automatico_blocked_while_uncalibrated_and_paso_a_paso_allowed(self):
        self.choose("hardware")
        self.assertIn("disabled", self.auto.start.state())
        self.assertIn("calibrar", self.auto.gates_var.get().lower())
        self.choose("propuesta")
        self.assertEqual(self.app.controller.autonomy["mode"], "propuesta")
        self.assertNotIn("disabled", self.auto.start.state())
        self.assertEqual(self.history(), [])

    def test_start_requires_explicit_confirmation(self):
        asked = self.start_with_confirmation("propuesta", answer=False)
        asked.assert_called_once()
        self.assertIsNone(self.runner())
        self.assertEqual(self.history(), [])

    def test_global_stop_button_cancels_runner(self):
        self.start_with_confirmation("propuesta")
        self.assertTrue(pump_until(self.window, lambda: self.app.controller.pending_proposal() is not None))
        self.window.stop_button.invoke()
        self.assertTrue(pump_until(self.window, lambda: self.runner().terminal, 5))
        self.assertIn(self.runner().state.value, ("cancelado", "abortado"))

    def test_tab_change_cancels_runner(self):
        self.start_with_confirmation("propuesta")
        self.assertTrue(pump_until(self.window, lambda: self.app.controller.pending_proposal() is not None))
        self.window.navigate(1)
        self.assertTrue(pump_until(self.window, lambda: self.runner().terminal, 5))
        self.assertEqual(self.runner().state.value, "cancelado")

    def test_window_close_stops_runner(self):
        self.start_with_confirmation("propuesta")
        self.assertTrue(pump_until(self.window, lambda: self.app.controller.pending_proposal() is not None))
        runner = self.runner()
        self.window.close()
        self.assertTrue(pump_until(self.window, lambda: self.app.closed, 6))
        self.assertTrue(runner.terminal)

    def test_proposal_buttons_one_pulse_per_approval(self):
        self.start_with_confirmation("propuesta")
        controller = self.app.controller
        self.assertTrue(pump_until(self.window, lambda: controller.pending_proposal() is not None))
        self.auto.refresh_autonomy(force=True)
        self.assertNotIn("disabled", self.auto.approve.state())
        self.assertIn("Propuesta", self.auto.proposal_var.get())
        self.assertEqual([a for a in self.history() if a in ACTUATIONS], [])
        self.auto.approve.invoke()
        self.assertIn("disabled", self.auto.approve.state())  # un solo uso
        self.assertTrue(pump_until(
            self.window, lambda: len([a for a in self.history() if a in ACTUATIONS]) == 1, 5))
        pump(self.window, 0.3)
        self.assertEqual(len([a for a in self.history() if a in ACTUATIONS]), 1)
        self.auto.stop.invoke()
        self.assertTrue(pump_until(self.window, lambda: self.runner().terminal, 5))

    def test_target_without_model_says_sin_modelo_cnn(self):
        real = self.app.autonomy_status

        def status(selected_mode=None):
            out = real(selected_mode=selected_mode)
            out["session"] = {"mode": "propuesta", "source": "camara", "error": None,
                              "shape_source": "sin_modelo", "provenance": "camara_real"}
            out["target"] = {"provenance": "camara_real", "frame_id": 3, "targets": 1,
                             "markers": 0, "track_id": 4, "color": "rojo", "ex": 0.1,
                             "size_norm": 0.2, "in_grip_roi": False,
                             "shape_text": describe_shape(None)}
            return out

        with patch.object(self.app, "autonomy_status", status):
            self.auto.refresh_autonomy(force=True)
        self.assertIn("Sin modelo CNN", self.auto.context.get())
        self.assertNotIn("%", self.auto.context.get())

    def test_status_failure_never_breaks_the_ui(self):
        with patch.object(self.app, "autonomy_status", side_effect=RuntimeError("x")):
            self.auto.refresh_autonomy(force=True)
            pump(self.window, 0.2)
        self.assertIn("no disponible", self.auto.status_var.get())
        self.assertIn("disabled", self.auto.start.state())


if __name__ == "__main__":
    unittest.main()
