"""Pruebas de ai/cnn_provider.py (M2): proveedor, carga desde configuración e
integración con la heurística REAL (sin modificarla). Fixture sintético."""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ai import heuristics as hz
from ai.cnn_classifier import CNNClassifier
from ai.cnn_provider import CNNShapeProvider, build_provider, load_shape_provider
from ai.shape_consensus import ShapeConsensus
from app import autonomy_config
from app.autonomy_integration import NoModelShapes, ShapeInputs
from app.contracts import (
    BehaviorStage,
    ObservationIdentity,
    Percept,
    TargetEstimate,
    TrackShape,
)
from training.synthetic import synthetic_image

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cnn_fixture"


def scene(label="cubo", seed=0):
    return synthetic_image(label, np.random.default_rng(seed))


def detection(box, track_id=1, valid=True):
    return SimpleNamespace(box=box, track_id=track_id, valid=valid, area=float(box[2] * box[3]))


def inputs(image, objects, fid=1, t=10.0, prov="fixture_prueba", gen="g1"):
    identity = ObservationIdentity(gen, fid, 0, t, prov)
    return ShapeInputs(identity, SimpleNamespace(objects=tuple(objects)), None, image)


def provider(clock_values=None, **kwargs):
    clf = CNNClassifier.load(FIXTURE)
    consensus = ShapeConsensus(clf.identity, 3, 5, 16, 0.8)
    times = iter(clock_values) if clock_values else None
    clock = (lambda: next(times)) if times else (lambda: 10.0)
    return CNNShapeProvider(clf, consensus, clock=clock, **kwargs)


def classifier_cfg(**changes):
    cfg = autonomy_config.defaults()
    cfg["classifier"].update(changes)
    return cfg


class ProviderTest(unittest.TestCase):
    def test_protocol_shape(self):
        p = provider()
        self.assertEqual(p.source, "cnn")
        self.assertTrue(callable(p))
        self.assertTrue(p.exploratory)
        self.assertIn("modelo exploratorio", p.describe())

    def test_confirms_after_consensus(self):
        image, box = scene("cubo")
        p = provider()
        states = []
        for fid in range(1, 4):
            out = p(inputs(image, [detection(box)], fid=fid, t=10.0))
            states.append(out[1].state)
        shape = out[1]
        self.assertEqual(states[-1], "confirmada", states)
        self.assertEqual(shape.label, "cubo")
        self.assertEqual(shape.scope, ("g1", 0, "fixture_prueba"))
        self.assertTrue(shape.model.same_as(p.model))
        self.assertGreater(shape.confidence, 0.6)

    def test_crop_uses_model_margin(self):
        from ai.preprocess import crop_from_box

        image, box = scene("cilindro", 2)
        p = provider()
        seen = []
        real = p.classifier.classify
        p.classifier.classify = lambda req: (seen.append(req), real(req))[1]
        p(inputs(image, [detection(box)]))
        expected, _ = crop_from_box(image, box, p.classifier.crop_margin)
        np.testing.assert_array_equal(seen[0].crop, expected)
        self.assertEqual(seen[0].crop_px, min(expected.shape[:2]))

    def test_small_crop_is_insufficient_and_not_classified(self):
        image, _ = scene("cubo")
        p = provider()
        p.classifier.classify = lambda req: self.fail("no debe clasificarse")
        out = p(inputs(image, [detection((10, 10, 8, 8))]))
        self.assertEqual(out[1].state, "insuficiente")

    def test_inference_error_returns_empty_without_raising(self):
        image, box = scene("cubo")
        p = provider()

        def boom(_):
            raise RuntimeError("fallo simulado")

        p.classifier.classify = boom
        self.assertEqual(p(inputs(image, [detection(box)])), {})
        self.assertIn("fallo simulado", p.last_error)
        self.assertEqual(p.events[-1][0], "error")

    def test_no_image_returns_empty(self):
        image, box = scene("cubo")
        p = provider()
        self.assertEqual(p(inputs(None, [detection(box)])), {})

    def test_invalid_or_untracked_objects_skipped(self):
        image, box = scene("cubo")
        p = provider()
        out = p(inputs(image, [detection(box, valid=False), detection(box, track_id=None)]))
        self.assertEqual(out, {})

    def test_track_limit_keeps_largest(self):
        image, _ = scene("cubo")
        objects = [detection((10 + 30 * i, 10, 20 + 4 * i, 20 + 4 * i), track_id=i + 1)
                   for i in range(5)]
        p = provider(max_tracks=3)
        out = p(inputs(image, objects))
        self.assertEqual(sorted(out), [3, 4, 5])
        self.assertEqual(p.last_stats["tracks"], 3)

    def test_time_budget_skips_remaining_tracks(self):
        image, _ = scene("cubo")
        objects = [detection((10 + 40 * i, 10, 30, 30), track_id=i + 1) for i in range(3)]
        ticks = iter([0.0] + [i * 1.0 for i in range(1, 50)])  # 1 s por consulta
        clf = CNNClassifier.load(FIXTURE)
        p = CNNShapeProvider(clf, ShapeConsensus(clf.identity, 3, 5, 16, 0.8),
                             budget_ms=1500, clock=lambda: 10.0, perf_clock=lambda: next(ticks))
        out = p(inputs(image, objects))
        self.assertLess(len(out), 3)
        self.assertGreater(p.last_stats["skipped"], 0)
        self.assertEqual(p.events[-1][0], "aviso")

    def test_listener_failure_does_not_break(self):
        image, box = scene("cubo")
        p = provider(on_event=lambda *a: (_ for _ in ()).throw(RuntimeError("oyente")))
        p.classifier.classify = lambda req: (_ for _ in ()).throw(RuntimeError("x"))
        self.assertEqual(p(inputs(image, [detection(box)])), {})


class LoadFromConfigTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def install(self):
        # M24c: donde apunta el valor por defecto de classifier.model_dir.
        target = self.root / autonomy_config.defaults()["classifier"]["model_dir"]
        shutil.copytree(FIXTURE, target)
        return target

    def test_without_model(self):
        p, note = load_shape_provider(classifier_cfg(), self.root)
        self.assertIsInstance(p, NoModelShapes)
        self.assertIn("Sin modelo CNN", note)

    def test_valid_model(self):
        self.install()
        p, note = load_shape_provider(classifier_cfg(), self.root)
        self.assertIsInstance(p, CNNShapeProvider)
        self.assertIn("Modelo cargado", note)
        # Valores None en la configuración ⇒ recomendados del modelo.
        self.assertEqual(p.consensus.min_crop_px, 16)
        self.assertEqual(p.classifier.confidence_threshold, 0.6)

    def test_config_values_override_recommendations(self):
        self.install()
        p, _ = load_shape_provider(classifier_cfg(min_crop_px=24, confidence_threshold=0.8,
                                                  margin_threshold=0.3, consensus_n=2,
                                                  consensus_m=4), self.root)
        self.assertEqual((p.consensus.min_crop_px, p.consensus.consensus_n,
                          p.consensus.consensus_m), (24, 2, 4))
        self.assertEqual((p.classifier.confidence_threshold, p.classifier.margin_threshold),
                         (0.8, 0.3))

    def test_corrupt_model_falls_back(self):
        target = self.install()
        meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        meta["artifact"]["sha256"] = "f" * 64
        (target / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        p, note = load_shape_provider(classifier_cfg(), self.root)
        self.assertIsInstance(p, NoModelShapes)
        self.assertIn("rechazado", note)

    def test_broken_config_falls_back(self):
        p, note = load_shape_provider({"classifier": {}}, self.root)
        self.assertIsInstance(p, NoModelShapes)

    def test_build_provider_raises_for_direct_use(self):
        with self.assertRaises(Exception):
            build_provider(self.root / "nada", classifier_cfg()["classifier"])


class HeuristicGateIntegrationTest(unittest.TestCase):
    """Con el fixture: forma confirmada ⇒ pasa la compuerta de RECOGER (``grip_ready``
    real de M4, sin tocarla); ``rechazada``/``incierta``/``insuficiente`` ⇒ no."""

    def shape_after(self, frames):
        p = provider()
        image, box = scene("cubo")
        shape = None
        for fid, (img, b) in enumerate(frames(image, box), start=1):
            out = p(inputs(img, [detection(b)], fid=fid, t=10.0))
            shape = out.get(1)
        return p, shape, ObservationIdentity("g1", fid, 0, 10.0, "fixture_prueba")

    def gate(self, shape, identity, model, label="cubo"):
        target = TargetEstimate(1, "rojo", (150, 100, 30, 30), 0.02, 0.32, 0.9, True, 5, shape)
        percept = Percept(identity, (target,), (), 1.0)
        state = hz.HeuristicState(stage=BehaviorStage.RECOGER, cycle_started_at=9.0,
                                  stage_started_at=9.5, last_now=9.9, scope=identity.scope,
                                  target_track=1, target_label=label, target_model=model,
                                  actions=3, last_action_at=9.7)
        return hz.grip_ready(state, percept, target, 10.05, hz.params_from_config(None))

    def test_confirmed_passes(self):
        p, shape, idn = self.shape_after(lambda img, box: [(img, box)] * 3)
        self.assertEqual(shape.state, "confirmada")
        self.assertEqual(self.gate(shape, idn, p.model), (True, "ok"))

    def test_rejected_uncertain_insufficient_blocked(self):
        p = provider()
        idn = ObservationIdentity("g1", 3, 0, 10.0, "fixture_prueba")
        src = (idn,)
        cases = {
            "rechazada": TrackShape(1, "g1", 0, "fixture_prueba", p.model, "rechazada",
                                    "no_objetivo", 0.9, 3, 3, 40, src),
            "incierta": TrackShape(1, "g1", 0, "fixture_prueba", p.model, "incierta", None,
                                   None, 2, 5, 40, src),
            "insuficiente": TrackShape(1, "g1", 0, "fixture_prueba", p.model, "insuficiente",
                                       None, None, 0, 0, 8, ()),
        }
        for name, shape in cases.items():
            with self.subTest(name=name):
                ok, reason = self.gate(shape, idn, p.model)
                self.assertFalse(ok)
                self.assertIn("forma_no_confirmada", reason)

    def test_negative_scene_never_passes(self):
        image, box = scene("no_objetivo", 5)
        p = provider()
        for fid in range(1, 6):
            out = p(inputs(image, [detection(box)], fid=fid, t=10.0))
        shape = out[1]
        self.assertNotEqual(shape.state, "confirmada")
        idn = ObservationIdentity("g1", 5, 0, 10.0, "fixture_prueba")
        self.assertFalse(self.gate(shape, idn, p.model)[0])


if __name__ == "__main__":
    unittest.main()
