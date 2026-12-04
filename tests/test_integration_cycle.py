"""Ciclo autónomo de extremo a extremo en SIMULACIÓN con los componentes reales (M6).

Componentes reales: ``Application`` → ``Controller`` + ``Dispatcher`` (despachador
único, propietario de sesión, autorización de un solo uso, compuertas, heartbeat)
+ ``AutonomyRunner`` + ``HeuristicMachine`` + ``FuzzyController`` +
``PerceptBuilder``. Simulados: firmware (``WorldCoupledSimulator``), mundo, cámara y
clasificador (``SimulatedShapeSource``, doble de prueba, NO es la CNN) de M4, tabla
de pulsos ``placeholder``. **Evidencia: probado en simulación (no física).**
"""

from __future__ import annotations

import time
import unittest

from ai.perception import STATIONS
from app.contracts import SHAPES
from app.contract_adapters import destination_for_shape
from control.controller import AutonomyBlocked
from hardware.protocol import APIError
from tests.test_integration_support import ACTUATIONS, Harness, own_stops, run_parallel

STAGES_OF_A_FULL_CYCLE = ("reconocer", "alinear", "aproximar", "recoger", "transportar",
                          "depositar", "verificar", "completado")


def full_cycle(shape, color, scenario="ciclo_feliz", seed=0):
    h = Harness()
    try:
        session = h.start("simulacion", shape=shape, color=color, scenario=scenario, seed=seed)
        finished = h.wait_terminal(session, 90)
        history = h.history()
        return {
            "finished": finished,
            "state": session.runner.state.value,
            "reason": session.runner.finish_reason,
            "deliveries": session.live.world.deliveries(),
            "stages": h.stages(session),
            "history": history,
            "stops_world": session.live.stops,
            "stop_calls": list(h.stop_calls),
            "ages": list(session.live.actuation_percept_ages),
            "max_age": session.config["limits"]["max_percept_age_s"],
            "records": list(session.records),
            "submissions": session.runner.submissions,
        }
    finally:
        h.close()


def station_for(shape):
    return STATIONS[{"cubo": 0, "cilindro": 1, "prisma_triangular": 2}[shape]]


class HappyCycleTest(unittest.TestCase):
    """Ciclo feliz para las tres formas (rojo) y verificación de color."""

    def check_cycle(self, result, shape):
        self.assertTrue(result["finished"], result["stages"][-5:])
        self.assertEqual(result["state"], "completado", result["reason"])
        self.assertEqual(result["reason"], "heuristica_completada")
        # El destino lo decide la FORMA (I8) y la figura acabó en esa estación (simulada).
        self.assertEqual(destination_for_shape(shape), station_for(shape))
        self.assertEqual(result["deliveries"], {1: station_for(shape)})
        visited = [s for i, s in enumerate(result["stages"]) if s not in result["stages"][:i]]
        # M10: el ciclo empieza llevando la base a la posición de detección (BUSCAR)
        # antes de que la heurística observe; después, el orden de etapas no cambia.
        self.assertEqual(visited[0], "buscar")
        # ``reconocer`` puede no registrarse si el consenso ya existe en la 1.ª decisión.
        self.assertEqual(tuple(s for s in visited[1:] if s != "reconocer"),
                         STAGES_OF_A_FULL_CYCLE[1:])
        # STOP propio ÚNICO al terminar (una llamada a Dispatcher.stop; el hilo STOP
        # puede reenviarlo al firmware si la generación cambia mientras confirma), y
        # ninguna actuación ni armado después del primer STOP recibido.
        history = result["history"]
        self.assertEqual(len(own_stops(result["stop_calls"])), 1, result["stop_calls"])
        self.assertGreaterEqual(result["stops_world"], 1)
        after = history[history.index("stop"):]
        self.assertFalse([a for a in after if a in ACTUATIONS + ("arm",)])
        self.assertEqual(history.count("arm"), 1)
        # Ninguna orden aceptada con percepción obsoleta (I1 en la frontera del firmware).
        ages = [age for _, age in result["ages"]]
        self.assertTrue(ages and all(a is not None and a <= result["max_age"] for a in ages))
        # Evidencia: todo rotulado como simulación; drives con evidencia visual; la garra
        # nunca declara agarre.
        records = result["records"]
        self.assertTrue(all(r.provenance == "simulacion" for r in records))
        drives = [r.outcome for r in records if r.outcome and r.outcome.kind == "drive"]
        self.assertTrue(drives)
        self.assertTrue(all(o.evidence == "visual" for o in drives if o.status != "timeout"))
        grips = [r.outcome for r in records
                 if r.outcome and r.outcome.kind == "servo" and r.outcome.servo.name == "garra"]
        self.assertTrue(grips and all("agarre_no_confirmado" in o.notes for o in grips))
        self.assertTrue(all("retroalimentacion_no_calibrada" in r.outcome.notes
                            for r in records if r.outcome))
        self.assertEqual(result["submissions"], history.count("drive")
                         + history.count("servo") + history.count("enable"))

    def test_three_shapes_red_complete_and_go_to_their_station(self):
        results = run_parallel([lambda s=s: full_cycle(s, "rojo") for s in SHAPES])
        for shape, result in zip(SHAPES, results):
            with self.subTest(shape=shape):
                self.check_cycle(result, shape)

    def test_color_does_not_change_destination_and_misclassification_consequence(self):
        verde, azul, error = run_parallel([
            lambda: full_cycle("cubo", "verde", seed=3),
            lambda: full_cycle("cubo", "azul", seed=4),
            lambda: full_cycle("cubo", "rojo", scenario="error_clasificacion"),
        ])
        self.check_cycle(verde, "cubo")
        self.check_cycle(azul, "cubo")
        # Clasificación errónea inyectada (cubo → cilindro): el sistema sigue sus reglas
        # y lo deposita en Cilindros. La heurística no puede corregir un error
        # consistente del clasificador (consecuencia documentada).
        self.assertEqual(error["state"], "completado")
        self.assertEqual(error["deliveries"], {1: STATIONS[1]})


class FailureScenarioTest(unittest.TestCase):
    """Escenarios de fallo con el Runner real; todos terminan con UN STOP propio."""

    def setUp(self):
        self.h = Harness()

    def tearDown(self):
        self.h.close()

    def run_scenario(self, scenario, timeout=40, **kwargs):
        session = self.h.start("simulacion", scenario=scenario, **kwargs)
        self.assertTrue(self.h.wait_terminal(session, timeout), self.h.stages(session)[-5:])
        return session

    def assert_single_stop_and_nothing_after(self):
        self.assertTrue(self.h.wait_for(lambda: "stop" in self.h.history(), 3))
        history = self.h.history()
        self.assertEqual(len(own_stops(self.h.stop_calls)), 1, (self.h.stop_calls, history))
        self.assertTrue(own_stops(self.h.stop_calls)[0].startswith("Runner autónomo"))
        after = history[history.index("stop"):]
        self.assertFalse([a for a in after if a in ACTUATIONS + ("arm",)], after)

    def test_lost_target_aborts_without_blind_search(self):
        session = self.run_scenario("objetivo_perdido")
        self.assertEqual(session.runner.state.value, "abortado")
        self.assertIn("busqueda_agotada", session.runner.finish_reason)
        self.assertEqual(session.live.world.deliveries(), {})
        self.assert_single_stop_and_nothing_after()

    def test_uncertain_shape_is_never_picked(self):
        session = self.run_scenario("forma_incierta")
        self.assertEqual(session.runner.state.value, "abortado")
        self.assertIn("incierta", session.runner.finish_reason)
        # M10: la ÚNICA actuación de servo admitida es la base hacia la posición de
        # detección (activar → HOME 75°, después 35°). La garra nunca se activa ni se
        # mueve con una forma incierta, y la base nunca va a la posición de agarre.
        orders = [(a, dict(p or {})) for a, p in list(self.h.firmware.history)
                  if a in ("servo", "enable")]
        self.assertFalse([o for o in orders if o[1].get("nombre") != "base"], orders)
        self.assertEqual([o[1].get("grado") for o in orders if o[0] == "servo"], [35])
        self.assert_single_stop_and_nothing_after()

    def test_generation_change_aborts_without_resuming(self):
        session = self.run_scenario("cambio_de_generacion")
        self.assertEqual(session.runner.state.value, "abortado")
        self.assertEqual(session.runner.finish_reason, "cambio_de_generacion")
        self.assert_single_stop_and_nothing_after()
        # La heurística tampoco reanuda: el Runner es terminal y no se reinicia solo.
        with self.assertRaises(RuntimeError):
            session.runner.start()
        drives = self.h.history().count("drive")
        time.sleep(0.5)
        self.assertEqual(self.h.history().count("drive"), drives)

    def test_frozen_video_aborts(self):
        session = self.run_scenario("video_congelado")
        self.assertEqual(session.runner.state.value, "abortado")
        self.assertIn("video_congelado", session.runner.finish_reason)
        self.assert_single_stop_and_nothing_after()

    def test_budget_exhausted_aborts(self):
        session = self.run_scenario("presupuesto_agotado")
        self.assertEqual(session.runner.state.value, "abortado")
        self.assertIn("presupuesto", session.runner.finish_reason)
        self.assert_single_stop_and_nothing_after()

    def test_vision_revision_change_mid_cycle_aborts(self):
        session = self.h.start("simulacion")
        self.assertTrue(self.h.wait_for(lambda: "aproximar" in self.h.stages(session)))
        session.live.run_locked(lambda w: setattr(w.camera, "vision_revision", 1))
        self.assertTrue(self.h.wait_terminal(session, 10))
        self.assertEqual(session.runner.finish_reason, "cambio_de_revision_visual")
        self.assert_single_stop_and_nothing_after()

    def test_operator_stop_mid_cycle_no_orders_afterwards(self):
        session = self.h.start("simulacion")
        self.assertTrue(self.h.wait_for(lambda: "aproximar" in self.h.stages(session)))
        self.h.app.emergency_stop("STOP del operador (prueba)")
        self.assertTrue(self.h.wait_terminal(session, 5))
        self.assertIn(session.runner.state.value, ("cancelado", "abortado"))
        count = len(self.h.history())
        time.sleep(0.6)
        later = self.h.history()[count:]
        self.assertFalse([a for a in later if a in ACTUATIONS + ("arm",)], later)
        self.assertFalse(self.h.app.dispatcher.safety.session)

    def test_firmware_rejection_is_not_resent(self):
        firmware = self.h.firmware
        original = firmware.request
        rejected = []

        def busy(action, params=None, key=None):
            if action == "drive":
                rejected.append(params)
                raise APIError("actuators_busy", 409)
            return original(action, params, key)

        firmware.request = busy
        session = self.run_scenario("ciclo_feliz")
        self.assertEqual(session.runner.state.value, "abortado")
        # La heurística aborta con el PRIMER rechazo (más estricta que los 2 del Runner):
        # una sola orden llegó al firmware y nunca se reenvió.
        self.assertEqual(len(rejected), 1)
        self.assertIn("rechazada", session.runner.finish_reason)
        self.assertEqual(session.live.world.deliveries(), {})

    def test_mode_change_during_cycle_cancels_runner(self):
        session = self.h.start("simulacion")
        self.assertTrue(self.h.wait_for(lambda: "alinear" in self.h.stages(session)))
        self.h.app.controller.change_mode("manual")  # lo que hace la UI al cambiar de pestaña
        self.assertTrue(self.h.wait_terminal(session, 5))
        self.assertEqual(session.runner.state.value, "cancelado")
        count = len(self.h.history())
        time.sleep(0.5)
        self.assertFalse([a for a in self.h.history()[count:] if a in ACTUATIONS])

    def test_close_with_active_runner_does_not_block(self):
        session = self.h.start("simulacion")
        self.assertTrue(self.h.wait_for(lambda: "alinear" in self.h.stages(session)))
        started = time.monotonic()
        self.h.app.close()
        self.assertLess(time.monotonic() - started, 4.0)
        self.assertTrue(session.runner.terminal)
        self.assertFalse(session.live.alive)
        self.assertTrue(self.h.app.closed)


class GateAndModeTest(unittest.TestCase):
    def setUp(self):
        self.h = Harness()

    def tearDown(self):
        self.h.close()

    def test_hardware_is_never_started_from_the_app(self):
        with self.assertRaises(AutonomyBlocked):
            self.h.app.start_autonomy("hardware", confirmed=True)
        with self.assertRaises(AutonomyBlocked):
            self.h.app.select_autonomy_mode("hardware")
        self.assertNotIn("arm", self.h.history())

    def test_off_mode_blocks_controller_start(self):
        self.h.app.select_autonomy_mode("off")
        self.assertEqual(self.h.app.controller.autonomy["mode"], "off")
        self.assertFalse(self.h.app.controller.autonomy["hardware_allowed"])
        self.assertIn("modo_off", self.h.app.autonomy_gate_view()["blockers"])
        with self.assertRaises(AutonomyBlocked):
            self.h.app.controller.start_autonomous(object(), object(), object())

    def test_motion_requires_explicit_confirmation(self):
        for value in (False, None, 1, "si"):
            with self.assertRaises(AutonomyBlocked):
                self.h.app.start_autonomy("simulacion", confirmed=value)
        self.assertEqual(self.h.history(), [])

    def test_missing_pulse_table_blocks_before_anything_is_sent(self):
        self.h.app.pulse_table = None
        with self.assertRaises(AutonomyBlocked) as caught:
            self.h.start("simulacion")
        self.assertIn("tabla_pulsos_ausente", str(caught.exception))
        self.assertEqual(self.h.history(), [])
        self.assertFalse(self.h.app.dispatcher.safety.session)

    def test_double_start_is_rejected(self):
        session = self.h.start("simulacion")
        with self.assertRaises(AutonomyBlocked):
            self.h.start("simulacion")
        self.h.app.emergency_stop("fin de prueba")
        self.assertTrue(self.h.wait_terminal(session, 5))
        self.assertEqual(self.h.history().count("arm"), 1)

    def test_shadow_on_simulated_camera_sends_nothing(self):
        session = self.h.start("sombra", source="mundo_simulado")
        self.assertIsNone(self.h.app.controller.proposals)
        self.assertTrue(self.h.wait_for(
            lambda: any("sombra_sin_envio" in n for n in self.h.reasons(session)), 15))
        self.h.app.stop_autonomy("fin de prueba", wait=True)
        self.assertTrue(session.runner.terminal)
        history = self.h.history()
        for action in ACTUATIONS + ("arm", "stop", "verify"):
            self.assertNotIn(action, history)
        self.assertEqual(session.runner.submissions, 0)
        self.assertEqual(session.live.stops, 0)


class NotExecutedHookTest(unittest.TestCase):
    """3.3: una difusa que no mueve no deja el ciclo en espera indefinida."""

    def test_dead_zone_does_not_stall_the_cycle(self):
        h = Harness()
        try:
            # Zona muerta ancha SOLO en esta prueba: |ex|≈0,23 en ALINEAR ⇒ zona_muerta.
            session = h.start("simulacion", overrides={
                "fuzzy.dead_zone": {"enter": 0.3, "exit": 0.35}})
            self.assertTrue(h.wait_for(lambda: "aproximar" in h.stages(session), 10))
            notes = [n for r in session.records for n in r.notes]
            self.assertIn("difusa:zona_muerta", notes)
            # El gancho on_not_executed liberó la orden: la heurística avanzó de etapa
            # (banda ampliada 0,30) sin esperar indefinidamente ni pedir otro pulso igual.
            first = notes.index("difusa:zona_muerta")
            self.assertTrue(any(r.stage.value == "aproximar"
                                for r in list(session.records)[first:]))
        finally:
            h.app.emergency_stop("fin de prueba")
            h.close()


if __name__ == "__main__":
    unittest.main()
