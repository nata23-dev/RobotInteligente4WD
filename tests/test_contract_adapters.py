"""Pruebas de app/contract_adapters.py (M1). Datos sintéticos en memoria."""

import unittest

from ai.perception import STATIONS
from app import config
from app.contract_adapters import destination_for_shape, observation_with_classification
from app.contracts import SHAPES, ModelIdentity, ObservationIdentity, TrackShape
from app.models import Observation

MODEL = ModelIdentity("v1", "c" * 64, "pp1-0011223344556677")


def obs(**kw):
    base = dict(frame_id=10, color="rojo", generation="g1", vision_revision=2, track_id=7,
                shape="valor_previo", confidence=0.123, predicted_class="previo",
                destination="previo", classification_state="previo")
    base.update(kw)
    return Observation(**base)


def ts(state="confirmada", label="cubo", **kw):
    source = ObservationIdentity("g1", 10, 2, 100.0, "fixture_prueba")
    base = dict(track_id=7, generation="g1", vision_revision=2, provenance="fixture_prueba",
                model=MODEL, state=state, label=label, confidence=0.91, frames_agree=3,
                frames_seen=4, crop_px=64, sources=(source,))
    if state == "sin_modelo":
        base.update(model=None, label=None, confidence=None, frames_agree=0, sources=())
    base.update(kw)
    return TrackShape(**base)


def assert_cleared(test, result, state):
    test.assertIsNone(result.shape)
    test.assertIsNone(result.confidence)
    test.assertIsNone(result.predicted_class)
    test.assertIsNone(result.destination)
    test.assertEqual(result.classification_state, state)


class AdapterTest(unittest.TestCase):
    def test_without_model_clears_everything(self):
        assert_cleared(self, observation_with_classification(obs(), None, False), "sin_modelo")
        assert_cleared(self, observation_with_classification(obs(), None, True), "sin_modelo")
        assert_cleared(self, observation_with_classification(obs(), ts("sin_modelo"), True),
                       "sin_modelo")

    def test_invalid_consensus_with_model_is_pending(self):
        # M1.1: hay modelo pero el consenso no es reutilizable ⇒ "pendiente", sin datos.
        for state, label in (("confirmada", "cubo"), ("incierta", None),
                             ("rechazada", "no_objetivo")):
            with self.subTest(state=state):
                result = observation_with_classification(obs(), ts(state, label), False)
                assert_cleared(self, result, "pendiente")

    def test_stale_consensus_is_pending(self):
        shape = ts()
        ok, code = shape.is_valid_for(ObservationIdentity("g1", 11, 2, 101.0, "fixture_prueba"),
                                      7, MODEL, now=105.0, max_age_s=0.8)
        self.assertEqual((ok, code), (False, "obsoleta"))
        result = observation_with_classification(obs(), shape, ok)
        assert_cleared(self, result, "pendiente")
        self.assertEqual(result.color, "rojo")

    def test_foreign_scope_is_rejected_even_if_caller_says_valid(self):
        for observation in (obs(generation="g2"), obs(vision_revision=3), obs(track_id=8),
                            obs(track_id=None)):
            with self.subTest(observation=observation):
                # M1.1: con modelo, un ámbito ajeno es consenso inválido ⇒ "pendiente".
                result = observation_with_classification(observation, ts(), True)
                assert_cleared(self, result, "pendiente")

    def test_valid_but_not_confirmed_keeps_state(self):
        for state in ("pendiente", "insuficiente", "incierta"):
            with self.subTest(state=state):
                result = observation_with_classification(obs(), ts(state, None), True)
                assert_cleared(self, result, state)
        rejected = observation_with_classification(obs(), ts("rechazada", "no_objetivo"), True)
        assert_cleared(self, rejected, "rechazada")

    def test_confirmed_fills_shape_confidence_destination(self):
        result = observation_with_classification(obs(), ts(label="cilindro"), True)
        self.assertEqual(result.shape, "cilindro")
        self.assertEqual(result.predicted_class, "cilindro")
        self.assertEqual(result.confidence, 0.91)
        self.assertEqual(result.classification_state, "confirmada")
        self.assertEqual(result.destination, "Cilindros")

    def test_destination_only_depends_on_shape(self):
        for color in ("rojo", "verde", "azul", None):
            for shape in SHAPES:
                with self.subTest(color=color, shape=shape):
                    result = observation_with_classification(obs(color=color), ts(label=shape),
                                                             True)
                    expected = STATIONS[config.defaults()["aruco"][shape]]
                    self.assertEqual(result.destination, expected)
                    self.assertEqual(result.color, color)  # el color HSV no se altera

    def test_destination_table_is_not_duplicated(self):
        self.assertEqual(destination_for_shape("cubo"), STATIONS[0])
        self.assertEqual(destination_for_shape("prisma_triangular"), STATIONS[2])
        with self.assertRaises(ValueError):
            destination_for_shape("no_objetivo")

    def test_original_observation_untouched_and_other_fields_kept(self):
        original = obs(alignment_error=0.25, processing_ms=4.0)
        result = observation_with_classification(original, ts(), True)
        self.assertIsNot(result, original)
        self.assertEqual(original.shape, "valor_previo")
        self.assertEqual(result.alignment_error, 0.25)
        self.assertEqual(result.processing_ms, 4.0)
        self.assertEqual(result.frame_id, 10)

    def test_argument_types(self):
        with self.assertRaises(TypeError):
            observation_with_classification({}, None, False)
        with self.assertRaises(TypeError):
            observation_with_classification(obs(), "cubo", True)
        with self.assertRaises(TypeError):
            observation_with_classification(obs(), ts(), 1)


if __name__ == "__main__":
    unittest.main()
