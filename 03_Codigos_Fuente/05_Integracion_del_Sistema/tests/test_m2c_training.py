"""Pruebas de M2c que NO necesitan TensorFlow: caché, aumentos, regla de selección, informe.

Siempre con datasets SINTÉTICOS en directorios temporales: ninguna prueba lee
ni escribe el dataset real.
"""

import hashlib
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

from ai.perception import Perception
from ai.preprocess import PreprocessSpec, classifier_input, crop_from_box, finish_input
from app.models import Frame
from app.vision_config import defaults as vision_defaults
from training import augment as A
from training.crop_cache import (CONTEXT_MARGIN, cached_build, load_cache, source_fingerprint,
                                 with_spec)
from training.data import build_samples
from training.synthetic import write_synthetic_dataset
from training.variants import (ENSEMBLE_SEEDS, SPEC_V1, SPEC_V2, choose_v3_base, final_choice,
                               fixed_variants, macro_accuracy, select, v3_from, v4_from)


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


def quiet(*_):
    pass


class Workspace:
    def __init__(self, case, **kwargs):
        self.temp = tempfile.TemporaryDirectory()
        case.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.root = write_synthetic_dataset(self.dir / "dataset", **kwargs)
        self.cache = self.dir / "cache"


class CropCacheTest(unittest.TestCase):
    def test_cache_round_trip_read_only_and_reuse(self):
        ws = Workspace(self, per_class=3, sessions=("sesion_01", "sesion_02"))
        before = snapshot(ws.root)
        build, info = cached_build(ws.root, ws.cache, log=quiet)
        self.assertTrue(info["rebuilt"])
        self.assertEqual(before, snapshot(ws.root))  # solo lectura
        reference = build_samples(ws.root)  # camino de M2 (imagen completa)
        self.assertEqual([s.key for s in build.samples], [s.key for s in reference.samples])
        again, info2 = cached_build(ws.root, ws.cache, log=quiet)
        self.assertFalse(info2["rebuilt"])
        for a, b, ref in zip(build.samples, again.samples, reference.samples):
            np.testing.assert_array_equal(a.crop, b.crop)
            np.testing.assert_array_equal(a.context, b.context)
            np.testing.assert_array_equal(b.x, ref.x)  # misma entrada que M2
            self.assertEqual((b.box, b.label, b.group, b.crop_px), (ref.box, ref.label,
                                                                    ref.group, ref.crop_px))
            self.assertIsNone(b.normalized)
        self.assertEqual(again.summary()["by_class_session"], reference.summary()["by_class_session"])

    def test_cached_crop_is_the_live_crop(self):
        """No-skew: el recorte guardado es el que la app recorta en vivo (y con margen 0,30)."""
        ws = Workspace(self, per_class=2, sessions=("sesion_01",))
        build, _ = cached_build(ws.root, ws.cache, log=quiet)
        for s in build.samples:
            image = cv2.imread(str(ws.root / s.original))
            result = Perception(vision_defaults()).process(
                Frame(1, time.monotonic(), image, 0.0, "g", "camara_real"))
            crop, _ = crop_from_box(result.normalized, s.box, s.crop_margin)
            np.testing.assert_array_equal(crop, s.crop)
            context, (x1, y1, _, _) = crop_from_box(result.normalized, s.box, CONTEXT_MARGIN)
            np.testing.assert_array_equal(context, s.context)
            self.assertEqual(s.context_origin, (x1, y1))
            self.assertEqual(s.image_shape, result.normalized.shape[:2])
            for spec in (PreprocessSpec(), SPEC_V1, SPEC_V2):
                view = with_spec([s], spec)[0]
                np.testing.assert_array_equal(view.x, classifier_input(crop, spec))

    def test_fingerprint_changes_with_dataset_metadata(self):
        ws = Workspace(self, per_class=1, sessions=("sesion_01",))
        first = source_fingerprint(ws.root)
        self.assertEqual(first, source_fingerprint(ws.root))
        sidecar = ws.root / "metadata" / "vision_v2.jsonl"
        sidecar.write_text(sidecar.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self.assertNotEqual(first, source_fingerprint(ws.root))

    def test_stale_cache_not_loaded(self):
        ws = Workspace(self, per_class=1, sessions=("sesion_01",))
        _, info = cached_build(ws.root, ws.cache, log=quiet)
        self.assertIsNone(load_cache(info["cache"], "0" * 64))
        self.assertIsNotNone(load_cache(info["cache"], info["fingerprint"]))


class CachedAugmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = write_synthetic_dataset(Path(cls.temp.name) / "dataset", per_class=4,
                                       sessions=("sesion_01",))
        cls.full = build_samples(root).samples  # con imagen normalizada completa
        cls.cached, _ = cached_build(root, Path(cls.temp.name) / "cache", log=quiet)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_identical_to_full_image_augmentation(self):
        """V0 desde la caché = aumentos de M2 sobre la imagen completa (misma semilla)."""
        exact = 0
        for full, cached in zip(self.full, self.cached.samples):
            for seed in range(5):
                stats = {}
                a = A.augment_sample(full, np.random.default_rng(seed))
                b = A.augment_cached(cached, np.random.default_rng(seed), stats=stats)
                if stats.get("clipped", 0) == 0:
                    np.testing.assert_array_equal(a, b)
                    exact += 1
        self.assertGreater(exact, 0.9 * 5 * len(self.full))

    def test_final_stage_is_the_app_function(self):
        """Con V1/V2 el aumento termina en ai.preprocess.finish_input (mismo código que la app)."""
        for cached in self.cached.samples[:6]:
            unit = A.augment_cached(cached, np.random.default_rng(1))
            for spec in (SPEC_V1, SPEC_V2):
                out = A.augment_cached(cached, np.random.default_rng(1), spec)
                np.testing.assert_array_equal(out, finish_input(unit, spec))
                self.assertEqual(out.shape, (64, 64, spec.num_channels))

    def test_strong_params_deterministic_and_bounded(self):
        stats = {}
        s = self.cached.samples[0]
        a = A.augment_cached(s, np.random.default_rng(3), SPEC_V2, A.STRONG_PARAMS, stats)
        b = A.augment_cached(s, np.random.default_rng(3), SPEC_V2, A.STRONG_PARAMS)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertEqual(stats["crops"], 1)
        for seed in range(50):
            box = A.jitter_box(s.box, s.image_shape, np.random.default_rng(seed), A.STRONG_PARAMS)
            self.assertGreaterEqual(min(box[:2]), 0)
            self.assertLessEqual(box[0] + box[2], s.image_shape[1])
            self.assertLessEqual(box[1] + box[3], s.image_shape[0])
        batch = A.augment_cached_batch(self.cached.samples[:3], np.random.default_rng(0), SPEC_V1)
        self.assertEqual(batch.shape, (3, 64, 64, 1))

    def test_base_params_unchanged(self):
        self.assertEqual(A.PARAMS["box_shift"], 0.08)
        self.assertEqual(A.PARAMS["box_scale"], (0.90, 1.15))
        self.assertEqual(A.PARAMS["gamma"], (0.7, 1.5))
        self.assertNotIn("blur_kernel", A.PARAMS)


def summary(macro, params, sessions=None):
    return {"macro_accuracy": macro, "params": params,
            "by_session": sessions or {"s1": {"accuracy_argmax": macro}}}


class SelectionRuleTest(unittest.TestCase):
    def test_macro_accuracy_weights_sessions_equally(self):
        by = {"a": {"accuracy_argmax": 0.2, "n": 100}, "b": {"accuracy_argmax": 0.8, "n": 10}}
        self.assertAlmostEqual(macro_accuracy(by), 0.5)

    def test_best_wins_and_tie_prefers_fewer_params(self):
        sums = {"V0": summary(0.50, 24000), "V1": summary(0.60, 24000), "V2": summary(0.58, 25000)}
        self.assertEqual(select(sums, ("V0", "V1", "V2")), "V1")
        tie = {"V1": summary(0.6001, 24000), "V2": summary(0.6004, 23000)}
        self.assertEqual(select(tie, ("V1", "V2")), "V2")  # iguales a 0,1 puntos ⇒ menos parámetros
        self.assertEqual(choose_v3_base({"V1": summary(0.6, 1), "V2": summary(0.61, 2)}), "V2")

    def test_v4_rule(self):
        base = {"V0": summary(0.50, 24000), "V1": summary(0.55, 24000),
                "V2": summary(0.56, 24300), "V3": summary(0.60, 24300)}
        small = final_choice(dict(base, V4=summary(0.62, 72900)), v4_packagable=True)
        self.assertEqual(small["chosen"], "V3")
        self.assertFalse(small["v4_adopted"])
        big = final_choice(dict(base, V4=summary(0.64, 72900)), v4_packagable=True)
        self.assertEqual(big["chosen"], "V4")
        blocked = final_choice(dict(base, V4=summary(0.64, 72900)), v4_packagable=False)
        self.assertEqual(blocked["chosen"], "V3")
        self.assertIn("empaquetarse", blocked["v4_reason"])
        not_best = final_choice(dict(base, V1=summary(0.70, 24000), V4=summary(0.64, 72900)),
                                v4_packagable=True)
        self.assertEqual(not_best["chosen"], "V1")

    def test_variant_definitions_are_fixed(self):
        fixed = fixed_variants()
        self.assertEqual(sorted(fixed), ["V0", "V1", "V2"])
        self.assertEqual(fixed["V0"].spec, PreprocessSpec())
        self.assertEqual(fixed["V1"].spec.normalization, "per_crop")
        self.assertEqual(fixed["V2"].spec.num_channels, 3)
        v3 = v3_from(fixed["V2"])
        self.assertEqual((v3.spec, v3.augment), (SPEC_V2, "fuerte"))
        v4 = v4_from(v3)
        self.assertEqual(v4.seeds, ENSEMBLE_SEEDS)
        self.assertEqual(v4.seeds[0], 42)


class ReportRenderTest(unittest.TestCase):
    def test_render_declares_limits_and_optimism(self):
        from training import metrics as M
        from training.m2c_report import render

        rng = np.random.default_rng(0)
        y = rng.integers(0, 4, 60)
        probs = rng.dirichlet(np.ones(4), 60)
        sessions = [f"sesion_0{i % 3 + 1}" for i in range(60)]
        sel = M.select_thresholds(y, probs)
        c, m = sel["confidence"], sel["margin"]

        def fake(name, params):
            return {"variant": name, "description": name, "nets": 1, "params": params,
                    "macro_accuracy": 0.3, "pooled_accuracy": 0.3,
                    "by_session": M.breakdown(sessions, y, probs, 0, 0),
                    "argmax": M.evaluate(y, probs), "thresholds_selection": sel,
                    "at_thresholds": M.evaluate(y, probs, c, m),
                    "by_brightness": M.breakdown(["60-99"] * 60, y, probs, c, m),
                    "by_crop_px": M.breakdown(["32-47"] * 60, y, probs, c, m),
                    "by_box_source": M.breakdown(["percepcion"] * 60, y, probs, c, m),
                    "min_crop_selection": M.select_min_crop(y, probs, [40] * 60, c, m),
                    "consensus_simulation": M.simulate_consensus(sessions, list(range(60)), y,
                                                                 probs, c, m, 3, 5),
                    "augment_crops_outside_context": {"clipped": 0, "crops": 10},
                    "fold_best_epochs": [20, 30, 40]}

        sums = {n: fake(n, 24000) for n in ("V0", "V1", "V2", "V3", "V4")}
        text = "\n".join(render({
            "run": "prueba", "created_utc": "x", "summaries": sums,
            "choice": final_choice(sums, False), "v3_base": "V1", "base_reference": None,
            "export": None, "n_samples": 60, "n_originals": 60, "data_digest": "0" * 64,
            "corrections_digest": None, "cache": {"cache": "c", "fingerprint": "f" * 64}}))
        for needle in ("optimista", "Qué NO se probó", "Niveles de evidencia", "min_crop_px",
                       "Consenso 3/5", "preentrenados"):
            self.assertIn(needle, text)
        # V4 no ejecutada: se declara así y no aparece ninguna cifra suya.
        without = {n: s for n, s in sums.items() if n != "V4"}
        choice = final_choice(without, False)
        self.assertEqual(choice["v4_reason"], "V4 sin resultados")
        text = "\n".join(render({
            "run": "prueba", "created_utc": "x", "summaries": without, "choice": choice,
            "not_executed": {"V4": "memoria/hora"}, "v3_base": "V1", "base_reference": None,
            "export": None, "n_samples": 60, "n_originals": 60, "data_digest": "0" * 64,
            "corrections_digest": None, "cache": {"cache": "c", "fingerprint": "f" * 64}}))
        v4_rows = [line for line in text.splitlines() if line.startswith("| V4") or
                   line.startswith("| **V4")]
        self.assertEqual(len(v4_rows), 1)
        self.assertIn("no ejecutada por límite de recursos", v4_rows[0])
        self.assertNotIn("%", v4_rows[0])


if __name__ == "__main__":
    unittest.main()
