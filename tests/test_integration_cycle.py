"""Compuertas y modos de autonomía en ``Application`` física (M6).

Evidencia: *probado con simulador de firmware inyectado en pruebas*.
Los ciclos sobre el mundo simulado eliminado se retiraron en Etapa 2 (ver
``docs/app_fisica/INVENTARIO_SIMULACION.md``).
"""

from __future__ import annotations

import json
import unittest

from control.controller import AutonomyBlocked
from tests.test_integration_app import _attach_fresh_camera
from tests.test_integration_support import Harness


class GateAndModeTest(unittest.TestCase):
    def setUp(self):
        self.h = Harness(
            p0=json.dumps({"p0_contenido": True, "nota": "fixture de prueba"}),
            autonomy_overrides={"hardware_allowed": True},
        )
        _attach_fresh_camera(self.h.app)

    def tearDown(self):
        self.h.close()

    def test_hardware_blocked_without_calibrations(self):
        self.h.app.select_autonomy_mode("hardware")
        gates = self.h.app.autonomy_gate_view()
        self.assertFalse(gates["allowed_now"])
        self.assertIn("agarre_sin_calibrar", gates["blockers"])
        with self.assertRaises(AutonomyBlocked):
            self.h.app.start_autonomy("hardware", confirmed=True)
        self.assertNotIn("arm", self.h.history())

    def test_off_mode_blocks_controller_start(self):
        self.h.app.select_autonomy_mode("off")
        self.assertEqual(self.h.app.controller.autonomy["mode"], "off")
        self.assertIn("modo_off", self.h.app.autonomy_gate_view()["blockers"])
        with self.assertRaises(AutonomyBlocked):
            self.h.app.controller.start_autonomous(object(), object(), object())

    def test_motion_requires_explicit_confirmation(self):
        for value in (False, None, 1, "si"):
            with self.assertRaises(AutonomyBlocked):
                self.h.app.start_autonomy("propuesta", confirmed=value)
        self.assertEqual(self.h.history(), [])

    def test_missing_pulse_table_blocks_before_anything_is_sent(self):
        self.h.app.pulse_table = None
        with self.assertRaises(AutonomyBlocked) as caught:
            self.h.start("propuesta")
        self.assertIn("tabla_pulsos_ausente", str(caught.exception))
        self.assertEqual(self.h.history(), [])
        self.assertFalse(self.h.app.dispatcher.safety.session)

    def test_double_start_is_rejected(self):
        session = self.h.start("propuesta")
        with self.assertRaises(AutonomyBlocked):
            self.h.start("propuesta")
        self.h.app.emergency_stop("fin de prueba")
        self.assertTrue(self.h.wait_terminal(session, 5))
        self.assertEqual(self.h.history().count("arm"), 1)

    def test_removed_modes_are_blocked(self):
        for mode in ("simulacion", "sombra"):
            with self.assertRaises(AutonomyBlocked):
                self.h.app.select_autonomy_mode(mode)
            with self.assertRaises(AutonomyBlocked):
                self.h.app.start_autonomy(mode, confirmed=True)
        self.assertEqual(self.h.history(), [])


if __name__ == "__main__":
    unittest.main()
