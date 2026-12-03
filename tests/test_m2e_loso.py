"""M2e: LOSO sin fugas, aumentos nuevos y métricas (sin TensorFlow, datos SINTÉTICOS).

Nunca se usa el dataset real: las muestras se fabrican con ``training.synthetic``.
"""

from dataclasses import replace
import tempfile
import unittest

import numpy as np

from ai import preprocess as P
from app.contracts import CLASS_LABELS, COLORS
from training import augment as A
from training import fc_loso as L
from training.data import Sample
from training.synthetic import synthetic_image

CONTEXT = 0.30


def make_sample(label, color, session, k, group=None, sha=None, seed=0):
    """Muestra con recorte (margen 0,12) y contexto (0,30) como la caché real."""
    image, box = synthetic_image(label, np.random.default_rng(seed + k), color=color)
    crop, _ = P.crop_from_box(image, box, 0.12)
    ctx, (x1, y1, _, _) = P.crop_from_box(image, box, CONTEXT)
    return Sample(original=f"images/{label}/{session}/{k:04d}.png", session=session, label=label,
                  color=color, box=tuple(int(v) for v in box), box_source="percepcion",
                  crop_margin=0.12, crop_px=int(min(crop.shape[:2])), brightness=100.0,
                  sha256=sha or f"{session}-{label}-{color}-{k}", captured_utc=None,
                  review_state="aceptada", flags=(), index_in_photo=0,
                  group=group or session, crop=crop, context=ctx, context_origin=(x1, y1),
                  image_shape=image.shape[:2], x=P.classifier_input(crop, L.BASE.spec()))


def toy_set():
    out = []
    for si, session in enumerate(("sesion_01", "sesion_02", "sesion_03", "sesion_10")):
        for k, (label, color) in enumerate((("cubo", "rojo"), ("cilindro", "azul"),
                                            ("prisma_triangular", "verde"),
                                            ("no_objetivo", "rojo"))):
            out.append(make_sample(label, color, session, 10 * si + k, seed=si))
    return out


class LosoFoldsTest(unittest.TestCase):
    def test_one_fold_per_session_without_excluded(self):
        samples = toy_set()
        folds = L.loso_folds(samples)
        self.assertEqual([f.name for f in folds], ["sesion_01", "sesion_02", "sesion_03"])
        for f in folds:
            self.assertEqual({samples[i].session for i in f.test}, {f.name})
            self.assertNotIn(f.name, {samples[i].session for i in f.train})
            for i in f.train + f.test:  # la sesión 10 (prueba consumida) no entra nunca
                self.assertNotEqual(samples[i].session, "sesion_10")
            self.assertEqual(len(f.train) + len(f.test), 12)

    def test_duplicate_sha_across_sessions_is_a_leak(self):
        samples = toy_set()
        samples[0] = replace(samples[0], sha256="IGUAL")
        samples[5] = replace(samples[5], sha256="IGUAL")  # otra sesión, mismo contenido
        with self.assertRaises(L.LeakError):
            L.loso_folds(samples)

    def test_groups_joined_by_duplicates_leave_together(self):
        samples = toy_set()
        # build_samples une en un grupo las sesiones con duplicados exactos.
        samples = [replace(s, group="sesion_01") if s.session in ("sesion_01", "sesion_02")
                   else s for s in samples]
        folds = L.loso_folds(samples)
        self.assertEqual([f.name for f in folds], ["sesion_01", "sesion_03"])
        self.assertEqual(folds[0].sessions, ("sesion_01", "sesion_02"))

    def test_check_no_leak_on_original(self):
        samples = toy_set()
        with self.assertRaises(L.LeakError):
            L.check_no_leak(samples, [0, 1], [1, 2])

    def test_digest_stable(self):
        samples = toy_set()
        a = L.folds_digest(samples, L.loso_folds(samples))
        self.assertEqual(a, L.folds_digest(samples, L.loso_folds(list(samples))))


class ConfigTest(unittest.TestCase):
    def test_base_reproduces_m2d_input(self):
        s = toy_set()[0]
        self.assertEqual(L.BASE.spec().preprocessing_id, "pp1-8394c7980a18f567")  # M2d
        np.testing.assert_array_equal(L.make_input(s, L.BASE), s.x)

    def test_registered_factors_differ_from_base_in_one_thing(self):
        base = L.BASE.to_jsonable()
        for name, cfg in L.CONFIGS.items():
            if name == "base":
                continue
            diff = {k for k, v in cfg.to_jsonable().items()
                    if k not in ("name", "preprocessing_id", "aumentos_params") and base.get(k) != v}
            with self.subTest(name=name):
                self.assertTrue(diff)
                self.assertNotEqual(cfg.key, L.BASE.key)

    def test_invalid_config(self):
        for kwargs in ({"entrada": "gris"}, {"crop_margin": 0.4}, {"checkpoints": (10,)},
                       {"muestreo": "x"}, {"aumentos": "x"}, {"label_smoothing": 0.6}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(L.BASE, **kwargs)

    def test_input_shapes(self):
        s = toy_set()[1]
        rng = np.random.default_rng(0)
        for cfg in L.CONFIGS.values():
            spec = cfg.spec()
            expect = (spec.size, spec.size, spec.num_channels)
            with self.subTest(cfg=cfg.name):
                self.assertEqual(L.make_input(s, cfg).shape, expect)
                self.assertEqual(L.augment_input(s, rng, cfg).shape, expect)

    def test_margin_from_context(self):
        s = toy_set()[2]
        wide = L.crop_for(s, 0.20)
        self.assertGreater(wide.shape[0] * wide.shape[1], s.crop.shape[0] * s.crop.shape[1])
        np.testing.assert_array_equal(L.crop_for(s, 0.12), s.crop)
        # El recorte con margen 0,20 desde el contexto = recorte directo de la escena.
        image, box = synthetic_image("prisma_triangular", np.random.default_rng(0 + 2),
                                     color="verde")
        direct, _ = P.crop_from_box(image, box, 0.20)
        np.testing.assert_array_equal(wide, direct)


class AugmentTest(unittest.TestCase):
    def test_amplio_has_no_hue_keys(self):
        A.check_no_hue(L.AMPLIO_PARAMS)
        for key in L.AMPLIO_PARAMS:
            self.assertNotIn("hue", key.lower())

    def test_shape_gain_only_touches_shape_branch(self):
        s = toy_set()[0]
        spec = L.BASE.spec()
        unit = P.unit_input(s.crop, spec.unit_spec)
        plain = P.finish_input(unit, spec)
        np.testing.assert_array_equal(L.finish_with_shape_gain(unit, spec, None), plain)
        np.testing.assert_allclose(L.finish_with_shape_gain(unit, spec, (1, 1, 1)), plain,
                                   atol=1e-6)
        gained = L.finish_with_shape_gain(unit, spec, (1.25, 0.8, 0.9))
        np.testing.assert_array_equal(gained[:, :, :3], plain[:, :, :3])  # RGB intacto
        self.assertGreater(float(np.abs(gained[:, :, 3:] - plain[:, :, 3:]).max()), 1e-3)

    def test_gain_ignored_without_shape_branch(self):
        s = toy_set()[0]
        spec = L.CONFIGS["a_rgb3"].spec()
        unit = P.unit_input(s.crop, spec.unit_spec)
        np.testing.assert_array_equal(L.finish_with_shape_gain(unit, spec, (1.2, 0.8, 1.0)),
                                      P.finish_input(unit, spec))

    def test_random_erase_fills_with_mean_and_is_small(self):
        rng = np.random.default_rng(3)
        unit = np.random.default_rng(1).random((64, 64, 3)).astype(np.float32)
        out = L.random_erase(unit, rng, (0.02, 0.10))
        changed = np.any(out != unit, axis=2)
        self.assertLessEqual(changed.mean(), 0.12)
        if changed.any():
            np.testing.assert_allclose(out[changed][0], unit.reshape(-1, 3).mean(0), atol=1e-6)

    def test_clahe_keeps_gray_gray_and_shape(self):
        gray = np.repeat(np.linspace(0.2, 0.6, 64 * 64, dtype=np.float32)
                         .reshape(64, 64, 1), 3, axis=2)
        out = L.clahe_l(gray)
        self.assertEqual(out.shape, gray.shape)
        self.assertLessEqual(float(np.abs(out[:, :, 0] - out[:, :, 2]).max()), 2 / 255)

    def test_augment_deterministic_with_seed(self):
        s = toy_set()[3]
        cfg = L.CONFIGS["b_aumentos"]
        a = L.augment_input(s, np.random.default_rng(5), cfg)
        b = L.augment_input(s, np.random.default_rng(5), cfg)
        np.testing.assert_array_equal(a, b)

    def test_balanced_sampling(self):
        samples = toy_set()[:4] + [toy_set()[0]] * 20
        cfg = L.CONFIGS["e_equilibrado"]
        idx = L.epoch_indices(samples, cfg, np.random.default_rng(0))
        self.assertEqual(len(idx), len(samples))
        combos = [samples[i].label for i in idx]
        # Sin equilibrar, «cubo» sería 21/24; equilibrado, ~1/4.
        self.assertLess(combos.count("cubo") / len(combos), 0.6)
        np.testing.assert_array_equal(L.epoch_indices(samples, L.BASE, None),
                                      np.arange(len(samples)))
        w_shape, w_color, _ = L.fit_weights(samples, cfg)
        self.assertTrue(np.all(w_shape == 1))
        self.assertEqual(float(w_color[3]), 0.0)  # no_objetivo: cabeza de color enmascarada


class RecortadaTest(unittest.TestCase):
    """Etapa 2 recortada (03/12): iluminación + balance de blancos, RGB normalizado, parada."""

    def test_base_key_unchanged_by_new_fields(self):
        # Los campos nuevos con su valor por defecto no cambian la clave del base:
        # el almacén LOSO del base ya entrenado sigue siendo válido.
        self.assertEqual(L.BASE.key[:10], "8fd99271c6")
        self.assertNotIn("balance_blancos", L.BASE.to_jsonable())

    def test_registered_before_training(self):
        self.assertEqual(list(L.RECORTADA), ["i_iluminacion_bb", "r_rgb3n",
                                             "c_iluminacion_bb_rgb3n"])
        for cfg in L.RECORTADA.values():
            self.assertEqual((cfg.parada, cfg.parada_min, cfg.epochs), (8, 20, 60))

    def test_rgb3n_is_per_crop_normalized_rgb(self):
        s = toy_set()[0]
        x = L.make_input(s, L.CONFIGS["r_rgb3n"])
        self.assertEqual(x.shape, (64, 64, 3))
        self.assertAlmostEqual(float(x.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(x.std()), 1.0, places=3)
        # La normalización es común a los tres canales: el canal rojo sigue dominando.
        unit = L.make_input(s, L.CONFIGS["a_rgb3"])
        self.assertEqual(int(np.argmax(unit.reshape(-1, 3).mean(0))),
                         int(np.argmax(x.reshape(-1, 3).mean(0))))

    def test_gradient_keeps_gray_gray(self):
        rng = np.random.default_rng(1)
        gray = np.full((32, 32, 3), 0.5, np.float32)
        out = L.illumination_gradient(gray, rng, (0.6, 1.4))
        np.testing.assert_allclose(out[:, :, 0], out[:, :, 2], atol=1e-6)
        self.assertGreater(float(out.max() - out.min()), 0.2)

    def test_white_balance_bounded_and_mean_one(self):
        rng = np.random.default_rng(2)
        unit = np.full((8, 8, 3), 0.5, np.float32)
        for _ in range(50):
            out = L.white_balance_gain(unit, rng, (0.80, 1.25))
            gains = out[0, 0] / 0.5
            self.assertAlmostEqual(float(gains.mean()), 1.0, places=5)
            self.assertLessEqual(float(gains.max() / gains.min()), 1.25 / 0.80 + 1e-5)

    def test_white_balance_is_explicit_config_not_hidden_augment(self):
        # Sigue prohibido como clave de aumento (guardia de M2d); solo existe como campo
        # explícito y declarado de la configuración.
        with self.assertRaises(ValueError):
            A.check_no_hue({"balance_blancos": (0.8, 1.2)})
        for bad in ((0.3, 1.2), (1.2, 1.1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(L.BASE, balance_blancos=bad)
        with self.assertRaises(ValueError):
            replace(L.BASE, parada=-1)

    def test_red_stays_red_under_white_balance(self):
        from ai.color_check import ColorVetoPolicy, make_veto_estimator
        import cv2

        est = make_veto_estimator()
        rng = np.random.default_rng(5)
        s = toy_set()[0]  # cubo rojo sintético
        unit = P.unit_input(s.crop, L.BASE.spec().unit_spec)
        for _ in range(10):
            out = L.white_balance_gain(unit, rng, (0.80, 1.25))
            bgr = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            color, _, _ = est(bgr, None, ColorVetoPolicy())
            self.assertEqual(color, "rojo")


class MetricsTest(unittest.TestCase):
    def test_macro_f1(self):
        self.assertEqual(L.macro_f1([0, 1, 2], [0, 1, 2]), 1.0)
        self.assertAlmostEqual(L.macro_f1([0, 0, 1, 1], [0, 1, 1, 1]), (2 / 3 + 0.8) / 2)
        self.assertIsNone(L.macro_f1([3, 3, 3], [3, 0, 3]))  # una sola clase
        # Predecir una clase ausente penaliza a la verdadera, no puntúa la ausente.
        self.assertAlmostEqual(L.macro_f1([0, 1], [0, 2]), 0.5)

    def _probs(self, preds, k):
        return np.eye(k)[preds]

    def test_fold_metrics_and_summary(self):
        samples = toy_set()[:4]
        ps = self._probs([0, 0, 2, 3], len(CLASS_LABELS))
        pc = self._probs([0, 1, 1, 0], len(COLORS))  # cilindro azul → verde (error)
        m = L.fold_metrics(samples, ps, pc)
        self.assertEqual(m["n"], 4)
        self.assertTrue(m["no_fiable"])
        self.assertAlmostEqual(m["exactitud_forma"], 0.75)
        self.assertAlmostEqual(m["color_positivos"], 2 / 3)
        per = {("a", 1): dict(m, macro_f1_forma=0.5, no_fiable=False),
               ("a", 2): dict(m, macro_f1_forma=0.7, no_fiable=False),
               ("b", 1): dict(m, macro_f1_forma=0.2),
               ("b", 2): dict(m, macro_f1_forma=0.4)}
        summary = L.summarize(per, ["a", "b"])
        self.assertAlmostEqual(summary["por_pliegue"]["a"]["macro_f1_forma"], 0.6)
        self.assertAlmostEqual(summary["macro_f1_media"], 0.45)
        self.assertAlmostEqual(summary["macro_f1_media_fiables"], 0.6)
        self.assertEqual(summary["pliegues_fiables"], 1)
        better = L.summarize({k: dict(v, macro_f1_forma=v["macro_f1_forma"] + 0.3)
                              for k, v in per.items()}, ["a", "b"])
        cmp = L.compare(summary, better)
        self.assertAlmostEqual(cmp["delta"], 0.3)
        self.assertTrue(cmp["convincente"])  # 0,3 > sd entre pliegues (≈ 0,21)
        self.assertEqual(cmp["pliegues_mejor"], 2)

    def test_store_roundtrip_and_incoherent_key(self):
        cfg = L.BASE
        with tempfile.TemporaryDirectory() as tmp:
            store = L.LosoStore(tmp, cfg, "datos1")
            probs = {e: (np.full((2, 4), 0.25), np.full((2, 3), 1 / 3)) for e in cfg.checkpoints}
            store.save(42, "sesion_01", ["a#0", "b#0"], probs, {"seconds": 1})
            keys, loaded, info = store.load(42, "sesion_01")
            self.assertEqual(keys, ["a#0", "b#0"])
            np.testing.assert_array_equal(loaded[60][0], probs[60][0])
            self.assertIsNone(store.load(7, "sesion_01"))
            with self.assertRaises(RuntimeError):
                L.LosoStore(tmp, cfg, "otros_datos")


if __name__ == "__main__":
    unittest.main()
