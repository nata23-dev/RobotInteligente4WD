"""Pruebas M9: coherencia de giro extremo a extremo y tabla medida de ``atras``.

No accede a hardware ni a red; utiliza lógica pura, el mundo/cámara simulados
y la tabla de pulsos versionada ``calibration/pulse_table.json``.
"""

from __future__ import annotations

import json
import math
import statistics
import unittest

from ai import fuzzy_rules as fr
from ai import heuristics
from ai.fuzzy import FuzzyController
from ai.percept import PerceptBuilder
from app import config
from app.contracts import (
    CORE_PATTERNS,
    ActionKind,
    BehaviorStage,
    FuzzyInput,
    LastMotion,
    ModelIdentity,
    MotionCaps,
    ObservationIdentity,
    TrackShape,
)
from app.live_simulation import LiveSimWorld
from app.pulse_table import PulseTable
from simulation.camera import SimCamera
from simulation.world import Pose, SimObject, Station, World


PULSE_TABLE_PATH = config.ROOT / "calibration" / "pulse_table.json"


class TurnSignAndPatternTests(unittest.TestCase):
    """(a) Los patrones producen el signo cinemático esperado para cada nombre."""

    def test_patterns_produce_expected_wheel_and_yaw_signs(self):
        # Orden de ruedas: [FL, FR, RL, RR].
        # Polaridad de avance medida físicamente: adelante = [-1, +1, -1, +1],
        # es decir, izquierdas (FL, RL) avanzan con -1 y derechas (FR, RR) con +1.
        forward_polarity = tuple(config.PATTERNS["adelante"])
        self.assertEqual(forward_polarity, (-1, 1, -1, 1))
        self.assertEqual(tuple(config.PATTERNS["atras"]), (1, -1, 1, -1))
        self.assertEqual(tuple(config.PATTERNS["girar_izquierda"]), (1, 1, 1, 1))
        self.assertEqual(tuple(config.PATTERNS["girar_derecha"]), (-1, -1, -1, -1))

        def wheel_forward_signs(name: str) -> tuple[int, ...]:
            return tuple(w * p for w, p in zip(config.PATTERNS[name], forward_polarity))

        # +1 = rueda empuja hacia adelante, -1 = rueda empuja hacia atrás.
        self.assertEqual(wheel_forward_signs("adelante"), (1, 1, 1, 1))
        self.assertEqual(wheel_forward_signs("atras"), (-1, -1, -1, -1))
        # Giro izquierdo (antihorario visto desde arriba): izquierdas atrás (-1), derechas adelante (+1).
        fl, fr_, rl, rr = wheel_forward_signs("girar_izquierda")
        self.assertEqual((fl, rl), (-1, -1))
        self.assertEqual((fr_, rr), (1, 1))
        # Giro derecho (horario visto desde arriba): izquierdas adelante (+1), derechas atrás (-1).
        fl, fr_, rl, rr = wheel_forward_signs("girar_derecha")
        self.assertEqual((fl, rl), (1, 1))
        self.assertEqual((fr_, rr), (-1, -1))

    def test_public_configs_and_live_sim_mapping_match_patterns(self):
        for rel in ("config.example.json", "calibration/config.compartida.json"):
            data = json.loads((config.ROOT / rel).read_text(encoding="utf-8-sig"))
            for name in ("adelante", "atras", "girar_izquierda", "girar_derecha"):
                with self.subTest(file=rel, pattern=name):
                    self.assertEqual(data["patterns"][name], config.PATTERNS[name])

        world = World([], [], seed=0)
        camera = SimCamera(world, seed=0)
        live = LiveSimWorld(world, camera, lambda _inputs: {}, config.defaults()["patterns"])
        for name in CORE_PATTERNS:
            self.assertEqual(live.names[tuple(config.PATTERNS[name])], name)

    def test_runner_settings_preserves_turn_and_atras_wheel_vectors(self):
        from app import autonomy_config
        from control.autonomy import RunnerSettings

        app_cfg = config.defaults()
        settings = RunnerSettings.from_configs(autonomy_config.defaults(), app_cfg)
        self.assertEqual(settings.patterns["girar_izquierda"], (1, 1, 1, 1))
        self.assertEqual(settings.patterns["girar_derecha"], (-1, -1, -1, -1))
        self.assertEqual(settings.patterns["atras"], (1, -1, 1, -1))
        self.assertEqual(settings.patterns["adelante"], (-1, 1, -1, 1))


class EndToEndTurnCoherenceTests(unittest.TestCase):
    """(b) Coherencia de extremo a extremo: ex -> heurística -> difusa -> patrón -> mundo."""

    def setUp(self):
        self.table = PulseTable.load(PULSE_TABLE_PATH)
        self.min_eff = {
            p: self.table.min_effective_ms(p) for p in self.table.usable_patterns()
        }
        self.fuzzy = FuzzyController()

    def _percept_from_world(self, world: World, now: float, shape_label: str = "cubo"):
        camera = SimCamera(world, jitter_px=0.0, confirm_frames=1, seed=0)
        frame = camera.capture(now)
        self.assertIsNotNone(frame)
        obs = frame.observation
        identity = ObservationIdentity(
            obs.generation, obs.frame_id, obs.vision_revision,
            obs.received_at, "simulacion", frame.content_digest,
        )
        model = ModelIdentity("sim-test", "0" * 64, "sim-prep")
        shapes = {}
        for det in obs.objects:
            shapes[det.track_id] = TrackShape(
                track_id=det.track_id,
                generation=identity.generation,
                vision_revision=identity.vision_revision,
                provenance=identity.provenance,
                model=model,
                state="confirmada",
                label=shape_label,
                confidence=0.95,
                frames_agree=3,
                frames_seen=3,
                crop_px=40,
                sources=(identity,),
            )
        builder = PerceptBuilder(x_target=0.5)
        return builder.build(obs, "simulacion", shapes, frame.content_digest)

    def test_error_sign_to_fuzzy_turn_pattern_and_wheel_polarity(self):
        # ex < 0 (objeto a la izquierda) -> girar_izquierda -> [1, 1, 1, 1]
        # ex > 0 (objeto a la derecha)   -> girar_derecha   -> [-1, -1, -1, -1]
        cases = [
            (-1.2, "girar_izquierda", [1, 1, 1, 1]),
            (+1.2, "girar_derecha", [-1, -1, -1, -1]),
        ]
        turn_caps = MotionCaps(200, ("girar_izquierda", "girar_derecha"))
        for ex, expected_pattern, expected_wheels in cases:
            with self.subTest(ex=ex):
                fi = FuzzyInput("alineacion", ex, None, turn_caps, self.min_eff, None)
                out = self.fuzzy(fi)
                self.assertEqual(out.status, "mover")
                self.assertIsNotNone(out.motion)
                self.assertEqual(out.motion.pattern, expected_pattern)
                self.assertEqual(config.PATTERNS[out.motion.pattern], expected_wheels)
                # Verifica también la tabla única SIGN_TO_PATTERN sin compensación oculta.
                side = "izq" if ex < 0 else "der"
                self.assertEqual(fr.SIGN_TO_PATTERN[side]["giro"], expected_pattern)

    def test_heuristic_fuzzy_pattern_world_reduces_horizontal_error_both_sides(self):
        # Objeto a la izquierda (y > 0) ⇒ ex < 0 ⇒ girar_izquierda ⇒ theta aumenta ⇒ |ex| baja.
        # Objeto a la derecha   (y < 0) ⇒ ex > 0 ⇒ girar_derecha   ⇒ theta baja    ⇒ |ex| baja.
        params = heuristics.params_from_config(None)
        cases = [
            ("izquierda", +22.0, -1, "girar_izquierda", [1, 1, 1, 1], +1),
            ("derecha", -22.0, +1, "girar_derecha", [-1, -1, -1, -1], -1),
        ]
        for label, obj_y, expected_ex_sign, expected_pattern, expected_wheels, expected_turn_sign in cases:
            with self.subTest(side=label):
                world = World(
                    objects=[SimObject(1, "cubo", "rojo", 55.0, obj_y)],
                    stations=[Station(0, "Cubos", 120.0, 0.0)],
                    pose=Pose(0.0, 0.0, 0.0),
                    table=self.table,
                    noise_frac=0.0,
                    seed=0,
                )
                percept_before = self._percept_from_world(world, now=10.0)
                self.assertEqual(len(percept_before.targets), 1)
                target_before = percept_before.targets[0]
                self.assertGreater(target_before.ex * expected_ex_sign, 0.4)

                # Heurística en ALINEAR: emite MOVE con perfil alineacion y giros permitidos.
                state = heuristics.replace(
                    heuristics.initial_state(),
                    stage=BehaviorStage.ALINEAR,
                    cycle_started_at=9.0,
                    stage_started_at=9.0,
                    scope=percept_before.identity.scope,
                    target_track=target_before.track_id,
                    target_label="cubo",
                )
                _, decision = heuristics.step(state, percept_before, None, 10.0, params)
                self.assertEqual(decision.kind, ActionKind.MOVE)
                self.assertEqual(decision.profile, "alineacion")
                self.assertIn(expected_pattern, decision.caps.allowed_patterns)

                # Difusa con las caps de la heurística (restringidas a giros o con el error grande):
                fi = FuzzyInput(
                    decision.profile,
                    target_before.ex,
                    None,
                    decision.caps,
                    self.min_eff,
                    None,
                )
                out = self.fuzzy(fi)
                self.assertEqual(out.status, "mover")
                self.assertEqual(out.motion.pattern, expected_pattern)
                self.assertEqual(config.PATTERNS[out.motion.pattern], expected_wheels)

                # Aplicar en el mundo simulado con la tabla medida y reobservar:
                effect = world.apply_drive(out.motion.pattern, out.motion.ms)
                self.assertTrue(effect.moved)
                self.assertGreater(effect.turn_deg * expected_turn_sign, 0.0)

                percept_after = self._percept_from_world(world, now=11.0)
                self.assertEqual(len(percept_after.targets), 1)
                target_after = percept_after.targets[0]
                self.assertLess(abs(target_after.ex), abs(target_before.ex))

    def test_heuristic_transport_marker_turn_coherence_both_sides(self):
        params = heuristics.params_from_config(None)
        cases = [
            ("marcador_izq", +35.0, -1, "girar_izquierda", [1, 1, 1, 1]),
            ("marcador_der", -35.0, +1, "girar_derecha", [-1, -1, -1, -1]),
        ]
        for label, station_y, ex_sign, expected_pattern, expected_wheels in cases:
            with self.subTest(side=label):
                held_obj = SimObject(1, "cubo", "rojo", 14.0, 0.0, state="garra")
                world = World(
                    objects=[held_obj],
                    stations=[Station(0, "Cubos", 85.0, station_y)],
                    pose=Pose(0.0, 0.0, 0.0),
                    table=self.table,
                    noise_frac=0.0,
                    seed=0,
                )
                percept = self._percept_from_world(world, now=20.0)
                self.assertEqual(len(percept.markers), 1)
                marker = percept.markers[0]
                self.assertGreater(marker.ex * ex_sign, 0.4)

                state = heuristics.replace(
                    heuristics.initial_state(),
                    stage=BehaviorStage.TRANSPORTAR,
                    cycle_started_at=19.0,
                    stage_started_at=19.0,
                    scope=percept.identity.scope,
                    target_track=percept.targets[0].track_id,
                    target_label="cubo",
                )
                _, decision = heuristics.step(state, percept, None, 20.0, params)
                self.assertEqual(decision.kind, ActionKind.MOVE)
                self.assertEqual(decision.profile, "marcador")
                self.assertIn(expected_pattern, decision.caps.allowed_patterns)

                fi = FuzzyInput(decision.profile, marker.ex, 0.2, decision.caps, self.min_eff, None)
                out = self.fuzzy(fi)
                self.assertEqual(out.status, "mover")
                self.assertEqual(out.motion.pattern, expected_pattern)
                self.assertEqual(config.PATTERNS[out.motion.pattern], expected_wheels)


class AtrasPulseTableTests(unittest.TestCase):
    """(c) Tabla de pulsos medida para ``atras``: carga, monotonía y no extrapolación."""

    def setUp(self):
        self.table = PulseTable.load(PULSE_TABLE_PATH)
        self.raw = json.loads(PULSE_TABLE_PATH.read_text(encoding="utf-8-sig"))

    def test_atras_measured_points_stats_and_metadata(self):
        self.assertEqual(self.table.source, "measured")
        self.assertEqual(self.table.date, "2026-12-03")
        self.assertTrue(self.table.allowed_for(False))
        self.assertIn("atras", self.table.usable_patterns())
        self.assertEqual(self.table.unit("atras"), "cm")
        self.assertEqual(self.table.min_effective_ms("atras"), 50)
        self.assertEqual(self.table.measured_range("atras"), (50, 350))

        expected_samples = {
            50: [1.0, 1.5, 1.3],
            100: [4.8, 5.0, 5.3, 4.2],
            200: [12.5, 12.3, 12.6],
            350: [22.4, 22.4, 22.4],
        }
        points = self.raw["patterns"]["atras"]["points"]
        self.assertEqual([p["ms"] for p in points], [50, 100, 200, 350])
        for point in points:
            samples = expected_samples[point["ms"]]
            self.assertEqual(point["n"], len(samples))
            self.assertAlmostEqual(point["mean"], statistics.mean(samples))
            self.assertAlmostEqual(point["std"], statistics.stdev(samples))
            self.assertIsNone(point["drift_mean"])
            self.assertIsNone(point["drift_std"])
            pred = self.table.predict("atras", point["ms"])
            self.assertIsNotNone(pred)
            self.assertTrue(pred.exact)
            self.assertTrue(pred.effective)
            self.assertAlmostEqual(pred.mean, statistics.mean(samples))

        notes_joined = "\n".join(self.raw.get("notes", []))
        self.assertIn("medido_fisicamente", notes_joined)
        self.assertIn("2026-12-03", notes_joined)
        self.assertIn("operadora", notes_joined)
        self.assertIn("1.0..1.5", notes_joined)
        self.assertIn("4.2..5.3", notes_joined)
        self.assertIn("12.3..12.6", notes_joined)
        self.assertIn("22.4..22.4", notes_joined)

    def test_atras_monotone_interpolation_and_nonlinearity(self):
        means = []
        for ms in range(50, 351):
            pred = self.table.predict("atras", ms)
            self.assertIsNotNone(pred, f"se esperaba predicción dentro de 50-350 ms ({ms})")
            self.assertTrue(pred.effective)
            self.assertIsNone(pred.drift_mean)
            self.assertIsNone(pred.drift_std)
            self.assertTrue(math.isfinite(pred.mean))
            means.append(pred.mean)
        for prev, curr in zip(means, means[1:]):
            self.assertLess(prev, curr)

        # Verificación puntual de interpolación lineal entre puntos medidos:
        p75 = self.table.predict("atras", 75)
        self.assertFalse(p75.exact)
        self.assertAlmostEqual(p75.mean, (3.8 / 3 + 4.825) / 2)
        p150 = self.table.predict("atras", 150)
        self.assertAlmostEqual(p150.mean, (4.825 + 37.4 / 3) / 2)

        # No linealidad (arranque/inercia en pulsos cortos): la pendiente 50->100 ms
        # supera ampliamente la tasa media 0->50 ms.
        p50 = self.table.predict("atras", 50).mean
        p100 = self.table.predict("atras", 100).mean
        self.assertGreater((p100 - p50) / 50.0, p50 / 50.0)

    def test_atras_rejects_extrapolation_outside_measured_range(self):
        for ms in (0, 25, 49, 351, 380, 400, 700, 1000):
            with self.subTest(ms=ms):
                self.assertIsNone(self.table.predict("atras", ms))

    def test_atras_usable_for_overshoot_recovery_in_fuzzy_and_world(self):
        min_eff = {p: self.table.min_effective_ms(p) for p in self.table.usable_patterns()}
        self.assertEqual(min_eff["atras"], 50)
        fc = FuzzyController()
        prev = LastMotion("adelante", 150, 0.0, 0.0, 0.95, 0.85)
        fi = FuzzyInput(
            "aproximacion",
            0.0,
            0.85,
            MotionCaps(250, ("adelante", "atras", "izquierda", "derecha")),
            min_eff,
            prev,
        )
        out = fc(fi)
        self.assertEqual(out.status, "mover")
        self.assertEqual(out.motion.pattern, "atras")
        self.assertGreaterEqual(out.motion.ms, 50)
        self.assertLessEqual(out.motion.ms, 250)

        world = World([], [], pose=Pose(50.0, 0.0, 0.0), table=self.table, noise_frac=0.0, seed=0)
        effect = world.apply_drive("atras", out.motion.ms)
        self.assertTrue(effect.moved)
        self.assertLess(effect.forward_cm, 0.0)
        self.assertEqual(effect.note, "deriva_no_medida")
        self.assertLess(world.pose.x, 50.0)


if __name__ == "__main__":
    unittest.main()
