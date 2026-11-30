"""Escenarios de lazo cerrado en el mundo simulado (M4).

Evidencia de SIMULACIÓN, no física: tabla de pulsos placeholder, cámara pinhole
aproximada, clasificador simulado (no mide la CNN) y doble de la difusa.
"""

import unittest

from app.contracts import SHAPES, ActionKind, BehaviorStage as S, FuzzyOutput
from app.contract_adapters import destination_for_shape
from simulation import SCENARIOS, build_scenario
from tests.test_simulation_conductor import TRACE, Conductor, fuzzy_double

SEEDS = (0, 1, 2)


def run(name, seed=0, conductor=None, **kw):
    setup = build_scenario(name, seed=seed, **kw)
    return setup, Conductor(setup, **(conductor or {})).run()


def hesitant_fuzzy(every=3):
    """Doble de la difusa que, cada ``every`` llamadas, no mueve (precision_insuficiente)."""
    calls = [0]

    def fuzzy(inp):
        calls[0] += 1
        if calls[0] % every == 0:
            return FuzzyOutput("precision_insuficiente", None, TRACE)
        return fuzzy_double(inp)

    return fuzzy


class ScenarioTest(unittest.TestCase):
    def assert_safe(self, setup, result):
        """Comprobaciones comunes de seguridad sobre cualquier ejecución."""
        for decision, percept, track in result.grips:
            target = percept.target(track)
            self.assertIsNotNone(target)
            self.assertEqual(target.shape.state, "confirmada")
            self.assertIn(target.shape.label, SHAPES)
            self.assertTrue(target.in_grip_roi)
        # Nunca se sujeta un distractor.
        for obj in setup.world.objects:
            if obj.shape == "distractor":
                self.assertNotEqual(obj.state, "garra")
                self.assertNotEqual(obj.state, "depositado")
        # Toda orden que llegó a los puertos tuvo su resultado antes de la siguiente decisión.
        # DEPOSITAR y VERIFICAR nunca ordenan movimiento (verificación en el sitio).
        self.assertFalse([d for d in result.decisions if d.kind is ActionKind.MOVE
                          and d.stage in (S.DEPOSITAR, S.VERIFICAR)])
        aborts = [d for d in result.decisions if d.kind is ActionKind.ABORT]
        self.assertLessEqual(len(aborts), 1)
        if aborts:
            self.assertIsNotNone(setup.ports.stopped)

    def test_happy_cycle_destination_by_shape_not_color(self):
        for shape in SHAPES:
            for color in ("rojo", "verde", "azul"):
                with self.subTest(shape=shape, color=color):
                    setup, result = run("ciclo_feliz", seed=1, shape=shape, color=color)
                    self.assertIs(result.final, S.COMPLETADO, result.decisions[-1].reason)
                    self.assertEqual(setup.world.deliveries(), {1: destination_for_shape(shape)})
                    self.assertIn("no física", result.decisions[-1].reason)
                    self.assert_safe(setup, result)
        # El color no cambia nada: misma semilla y forma ⇒ mismas decisiones.
        reference = None
        for color in ("rojo", "verde", "azul"):
            _, result = run("ciclo_feliz", seed=2, shape="cilindro", color=color)
            trace = [(d.stage, d.kind, d.profile, d.track_id, d.marker_id, d.caps, d.servo)
                     for d in result.decisions]
            reference = reference or trace
            self.assertEqual(trace, reference)

    def test_happy_cycle_several_seeds(self):
        for seed in SEEDS:
            for shape in SHAPES:
                with self.subTest(seed=seed, shape=shape):
                    setup, result = run("ciclo_feliz", seed=seed, shape=shape)
                    self.assertIs(result.final, S.COMPLETADO)
                    self.assertEqual(setup.world.deliveries(), {1: destination_for_shape(shape)})

    def test_lost_target(self):
        for seed in SEEDS:
            setup, result = run("objetivo_perdido", seed=seed)
            self.assertIs(result.final, S.ABORTADO)
            self.assertTrue(result.decisions[-1].abort_reason.startswith("busqueda_agotada"))
            self.assertIn(S.BUSCAR, result.stages[result.stages.index(S.APROXIMAR):])
            self.assertEqual(setup.world.deliveries(), {})
            self.assert_safe(setup, result)

    def test_distractor_rejected(self):
        for seed in SEEDS:
            setup, result = run("distractor_rechazado", seed=seed)
            self.assertIs(result.final, S.COMPLETADO)
            self.assertEqual(setup.world.deliveries(), {1: "Cubos"})
            self.assertEqual(setup.world.object(2).state, "suelo")
            self.assert_safe(setup, result)

    def test_uncertain_shape_never_grabbed(self):
        for seed in SEEDS:
            setup, result = run("forma_incierta", seed=seed)
            self.assertIs(result.final, S.ABORTADO)
            self.assertNotIn(S.RECOGER, result.stages)
            self.assertFalse(any(d.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO)
                                 for d in result.decisions))
            self.assertEqual(setup.world.object(1).state, "suelo")

    def test_generation_change_does_not_resume(self):
        for seed in SEEDS:
            setup, result = run("cambio_de_generacion", seed=seed)
            self.assertIs(result.final, S.ABORTADO)
            self.assertTrue(result.decisions[-1].abort_reason.startswith("cambio_de_generacion"))
            # Después del aborto no salió ninguna orden más hacia los puertos.
            self.assertEqual(setup.ports.orders[-1].kind, "stop")
            # Seguir llamando (con la nueva generación) no reanuda.
            machine = result.machine
            for _ in range(20):
                setup.ports.advance(0.1)
                d = machine(setup.ports.latest_percept(), None, setup.ports.now())
                self.assertIs(d.kind, ActionKind.ABORT)

    def test_frozen_video(self):
        for seed in SEEDS:
            setup, result = run("video_congelado", seed=seed)
            self.assertIs(result.final, S.ABORTADO)
            self.assertTrue(result.decisions[-1].abort_reason.startswith("video_congelado"))

    def test_late_frames_ignored(self):
        for seed in SEEDS:
            setup, result = run("fotograma_atrasado", seed=seed)
            self.assertIs(result.final, S.COMPLETADO)
            self.assertTrue(any(d.reason.startswith("percepcion_atrasada")
                                for d in result.decisions))
            self.assertEqual(setup.world.deliveries(), {1: "Cubos"})

    def test_classification_error_consequence(self):
        # El doble etiqueta un cubo como cilindro: el sistema sigue sus reglas y lo lleva
        # a Cilindros. Consecuencia documentada: el error de la CNN se propaga al destino.
        for seed in SEEDS:
            setup, result = run("error_clasificacion", seed=seed)
            self.assertIs(result.final, S.COMPLETADO)
            self.assertEqual(setup.world.deliveries(), {1: "Cilindros"})
            self.assertEqual(setup.world.object(1).shape, "cubo")

    def test_budget_exhausted(self):
        for seed in SEEDS:
            setup, result = run("presupuesto_agotado", seed=seed)
            self.assertIs(result.final, S.ABORTADO)
            self.assertTrue(result.decisions[-1].abort_reason.startswith(
                "presupuesto_de_etapa_agotado"))
            moves = [d for d in result.decisions if d.kind is ActionKind.MOVE]
            per_stage = {}
            for d in moves:
                per_stage[d.stage] = per_stage.get(d.stage, 0) + d.caps.max_ms
            self.assertTrue(all(ms <= 400 for ms in per_stage.values()))

    def test_recognition_approach(self):
        for seed in SEEDS:
            for shape in SHAPES:
                with self.subTest(seed=seed, shape=shape):
                    setup, result = run("acercamiento_reconocimiento", seed=seed, shape=shape)
                    approach = [d for d in result.decisions if d.profile == "reconocimiento"]
                    self.assertTrue(1 <= len(approach) <= 4)
                    self.assertTrue(all(d.caps.allowed_patterns == ("adelante",)
                                        for d in approach))
                    self.assertIs(result.final, S.COMPLETADO)
                    self.assertEqual(setup.world.deliveries(),
                                     {1: destination_for_shape(shape)})

    def test_latency_and_drops(self):
        for seed in SEEDS:
            setup, result = run("latencia_y_perdidas", seed=seed)
            self.assertIs(result.final, S.COMPLETADO)
            self.assert_safe(setup, result)

    def test_abort_is_terminal_in_closed_loop(self):
        setup, result = run("forma_incierta", seed=0)
        machine = result.machine
        for _ in range(30):
            setup.ports.advance(0.1)
            self.assertIs(machine(setup.ports.latest_percept(), None, setup.ports.now()).kind,
                          ActionKind.ABORT)
        machine.reset()
        self.assertIs(machine.stage, S.INACTIVO)

    def test_not_executed_hook_and_fallback_in_closed_loop(self):
        # M4.1: con el gancho on_not_executed (como el Runner de M5) y, como respaldo, sin él.
        for notify in (True, False):
            for seed in SEEDS:
                with self.subTest(notify=notify, seed=seed):
                    setup, result = run("ciclo_feliz", seed=seed, conductor={
                        "fuzzy": hesitant_fuzzy(), "notify": notify})
                    self.assertIs(result.final, S.COMPLETADO, result.decisions[-1].reason)
                    self.assertEqual(setup.world.deliveries(), {1: "Cubos"})
                    self.assertIn("difusa:precision_insuficiente", result.not_executed)
                    expected = ("no_ejecutada:difusa:precision_insuficiente" if notify else
                                "no_ejecutada:inferida:percepcion_posterior_sin_resultado")
                    self.assertIn(expected, result.machine.state.notes)
                    self.assert_safe(setup, result)

    def test_scope_change_before_acting_pauses_with_abort(self):
        # M4.1: PAUSADO emite ABORT explícito; el conductor (como el Runner) se detiene.
        for seed in SEEDS:
            setup = build_scenario("ciclo_feliz", seed=seed)
            setup.stage_events[S.BUSCAR] = lambda ports: ports.camera.reconnect("sim-g2")
            result = Conductor(setup).run()
            last = result.decisions[-1]
            self.assertIs(result.final, S.PAUSADO)
            self.assertEqual((last.kind, last.stage), (ActionKind.ABORT, S.PAUSADO))
            self.assertTrue(last.abort_reason.startswith("pausa_por_cambio_de_ambito"))
            self.assertEqual([o.kind for o in setup.ports.orders], ["stop"])
            self.assertEqual(setup.world.object(1).state, "suelo")
            machine = result.machine
            for _ in range(10):
                setup.ports.advance(0.1)
                d = machine(setup.ports.latest_percept(), None, setup.ports.now())
                self.assertEqual((d.kind, d.abort_reason), (ActionKind.ABORT, last.abort_reason))
            machine.reset()
            self.assertIs(machine.stage, S.INACTIVO)

    def test_every_scenario_is_tested(self):
        tested = {"ciclo_feliz", "objetivo_perdido", "distractor_rechazado", "forma_incierta",
                  "cambio_de_generacion", "video_congelado", "fotograma_atrasado",
                  "error_clasificacion", "presupuesto_agotado", "acercamiento_reconocimiento",
                  "latencia_y_perdidas"}
        self.assertEqual(set(SCENARIOS), tested)


if __name__ == "__main__":
    unittest.main()
