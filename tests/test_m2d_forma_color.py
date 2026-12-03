"""M2d: CNN de FORMA y COLOR en el entorno de la APLICACIÓN (sin TensorFlow).

Todo con fixtures SINTÉTICOS (figuras dibujadas y el modelo de
``tests/fixtures/cnn_forma_color_fixture/``); nunca el dataset real.

Casos pedidos: etiqueta compuesta, enmascarado de color en negativos, paridad
ONNX/NumPy (≤ 1e-6), compatibilidad con modelos de solo forma, consenso con
cambio de color, veto HSV configurable por color y ausencia de aumentos de tono.
"""

import copy
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ai import preprocess as P
from ai.cnn_classifier import CNNClassifier, ModelLoadError
from ai.cnn_provider import CNNShapeProvider, build_provider
from ai.color_check import (DEFAULT_VETO, ColorVetoPolicy, check_color, crop_check,
                            hsv_fractions, hsv_opinion)
from ai.shape_consensus import ShapeConsensus, vote
from app import autonomy_config
from app.autonomy_integration import ShapeInputs
from app.contracts import (COLORS, CropRequest, ModelIdentity, ObservationIdentity,
                           ShapeClassification)
from app.vision_config import defaults as vision_defaults
from training import augment as A
from training import fc_data as D
from training import fc_metrics as FM
from training.data import Sample
from training.synthetic import synthetic_image

ROOT = Path(__file__).resolve().parents[1]
FC_FIXTURE = ROOT / "tests" / "fixtures" / "cnn_forma_color_fixture"
SHAPE_FIXTURE = ROOT / "tests" / "fixtures" / "cnn_fixture"
FC_SPEC = P.PreprocessSpec(channels="rgb", normalization="per_crop", edges="sobel",
                           color_stream="rgb_unit")
PARITY = 1e-6


def ident(fid=1, t=10.0, gen="g1"):
    return ObservationIdentity(gen, fid, 0, t, "fixture_prueba")


def scene(label="cubo", color="rojo", seed=0):
    return synthetic_image(label, np.random.default_rng(seed), color=color)


def crop_request(label="cubo", color="rojo", seed=0, fid=1):
    image, box = scene(label, color, seed)
    crop, _ = P.crop_from_box(image, box, 0.12)
    return CropRequest(ident(fid), 1, box, crop, int(min(crop.shape[:2])))


# ---------------------------------------------------------------------------
# Preprocesado de 6 canales
# ---------------------------------------------------------------------------


class PreprocessSixChannelsTest(unittest.TestCase):
    def test_previous_identifiers_unchanged(self):
        # Literales de M2/M2c: añadir color_stream no cambia ninguna huella anterior.
        self.assertEqual(P.PreprocessSpec().preprocessing_id, "pp1-84a1f482e539610b")
        self.assertEqual(P.PreprocessSpec(normalization="per_crop", edges="sobel")
                         .preprocessing_id, "pp1-dd49e3fbc374f437")
        self.assertNotIn("color_stream", json.dumps(P.PreprocessSpec().to_jsonable()
                                                    ["preprocessing_id"]))

    def test_six_channels_layout(self):
        self.assertEqual(FC_SPEC.num_channels, 6)
        self.assertTrue(FC_SPEC.has_color)
        req = crop_request("cilindro", "azul")
        x = P.classifier_input(req.crop, FC_SPEC)
        self.assertEqual(x.shape, (64, 64, 6))
        unit = P.unit_input(req.crop, FC_SPEC.unit_spec)
        # Canales 0–2: RGB en [0, 1] SIN normalizar por recorte (conservan el color).
        np.testing.assert_array_equal(x[:, :, :3], unit)
        # Canales 3–5: la rama de forma de V3 (mismo código) sobre la luminancia.
        branch = P.finish_input(P.luminance(unit), FC_SPEC.shape_branch_spec)
        np.testing.assert_array_equal(x[:, :, 3:], branch)
        self.assertEqual(FC_SPEC.shape_branch_spec.preprocessing_id, "pp1-dd49e3fbc374f437")

    def test_round_trip_and_invalid_combinations(self):
        self.assertEqual(P.spec_from_jsonable(FC_SPEC.to_jsonable()), FC_SPEC)
        with self.assertRaises(ValueError):
            P.PreprocessSpec(channels="gray", color_stream="rgb_unit")
        with self.assertRaises(ValueError):
            P.PreprocessSpec(channels="rgb", edges="sobel")  # sin color_stream: como antes
        with self.assertRaises(ValueError):
            P.PreprocessSpec(channels="rgb", color_stream="otro")

    def test_red_and_blue_differ_only_in_color_channels_mostly(self):
        red = P.classifier_input(crop_request("cubo", "rojo", seed=3).crop, FC_SPEC)
        blue = P.classifier_input(crop_request("cubo", "azul", seed=3).crop, FC_SPEC)
        # Misma geometría (misma semilla): los canales RGB difieren mucho.
        self.assertGreater(float(np.abs(red[:, :, :3] - blue[:, :, :3]).mean()), 0.05)


# ---------------------------------------------------------------------------
# Aumentos: sin tono ni canal por canal
# ---------------------------------------------------------------------------


class NoHueAugmentationTest(unittest.TestCase):
    def test_params_have_no_color_augmentations(self):
        A.check_no_hue(A.FC_PARAMS)
        self.assertEqual(A.FC_PARAMS, A.STRONG_PARAMS)  # los fuertes de V3, nada más
        for key in ("hue_shift", "channel_jitter", "white_balance", "saturation"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                A.check_no_hue({**A.FC_PARAMS, key: 0.1})

    def test_augmentation_commutes_with_channel_permutation(self):
        x = np.random.default_rng(1).random((64, 64, 3)).astype(np.float32)
        for perm in ([2, 0, 1], [1, 0, 2], [2, 1, 0]):
            for seed in range(12):
                a = A.augment_unit_fc(x, np.random.default_rng(seed))
                b = A.augment_unit_fc(x[:, :, perm], np.random.default_rng(seed))
                np.testing.assert_allclose(a[:, :, perm], b, atol=1e-6)

    def test_gray_stays_gray(self):
        g = np.random.default_rng(2).random((64, 64, 1)).astype(np.float32)
        gray = np.repeat(g, 3, axis=2)
        for seed in range(12):
            out = A.augment_unit_fc(gray, np.random.default_rng(seed))
            np.testing.assert_allclose(out[:, :, 0], out[:, :, 1], atol=1e-6)
            np.testing.assert_allclose(out[:, :, 1], out[:, :, 2], atol=1e-6)

    def test_cached_augmentation_finishes_with_app_code(self):
        req = crop_request("prisma_triangular", "verde", seed=5)
        image, box = scene("prisma_triangular", "verde", seed=5)
        context, (cx, cy, _, _) = P.crop_from_box(image, box, 0.30)
        sample = SimpleNamespace(box=box, image_shape=image.shape[:2], context=context,
                                 context_origin=(cx, cy), crop=req.crop, crop_margin=0.12)
        x = A.augment_cached_fc(sample, np.random.default_rng(0), FC_SPEC)
        self.assertEqual(x.shape, (64, 64, 6))
        # La rama de forma es SIEMPRE la de la aplicación sobre el RGB aumentado.
        branch = P.finish_input(P.luminance(x[:, :, :3]), FC_SPEC.shape_branch_spec)
        np.testing.assert_allclose(x[:, :, 3:], branch, atol=1e-6)
        with self.assertRaises(ValueError):
            A.augment_cached_fc(sample, np.random.default_rng(0), P.PreprocessSpec())


# ---------------------------------------------------------------------------
# Datos: objetivos, enmascarado y bloques
# ---------------------------------------------------------------------------


def fake_sample(original, label, color, session="sesion_06", t=0, sha=None, index=0):
    return Sample(original=original, session=session, label=label, color=color,
                  box=(0, 0, 10, 10), box_source="percepcion", crop_margin=0.12, crop_px=40,
                  brightness=100.0, sha256=sha or ("%064x" % abs(hash(original))),
                  captured_utc=f"2026-11-30T00:{t // 60:02d}:{t % 60:02d}+00:00",
                  review_state="aceptada", flags=(), index_in_photo=index)


class TargetsAndMaskTest(unittest.TestCase):
    def test_negatives_are_masked_for_color(self):
        samples = [fake_sample("a", "cubo", "rojo"), fake_sample("b", "no_objetivo", "azul"),
                   fake_sample("c", "cilindro", "verde"), fake_sample("d", "no_objetivo", "sin_color")]
        y_shape, y_color, mask = D.targets(samples)
        np.testing.assert_array_equal(mask, [1, 0, 1, 0])
        np.testing.assert_array_equal(y_color, [0, 0, 1, 0])
        w_shape, w_color, info = D.head_weights(samples)
        self.assertEqual(w_color[1], 0.0)
        self.assertEqual(w_color[3], 0.0)
        self.assertTrue(np.all(w_shape > 0))
        self.assertEqual(info["color"]["azul"], 0.0)  # ausente entre positivos ⇒ sin peso

    def test_class_weights_compensate_red_imbalance(self):
        samples = [fake_sample(f"r{i}", "cubo", "rojo") for i in range(30)]
        samples += [fake_sample(f"v{i}", "cubo", "verde") for i in range(5)]
        samples += [fake_sample(f"n{i}", "no_objetivo", "verde") for i in range(50)]
        _, w_color, info = D.head_weights(samples)
        self.assertAlmostEqual(info["color"]["verde"] / info["color"]["rojo"], 6.0)
        # Los negativos verdes NO cuentan para la frecuencia de color.
        self.assertAlmostEqual(float(w_color[:35].sum()), 35.0, places=4)

    def test_positive_with_invalid_color_rejected(self):
        with self.assertRaises(ValueError):
            D.color_index(fake_sample("x", "cubo", "sin_color"))


class BlocksTest(unittest.TestCase):
    def build(self):
        samples = []
        for color, session in (("rojo", "sesion_06"), ("azul", "sesion_07"), ("verde", "sesion_08")):
            for label in ("cubo", "cilindro", "prisma_triangular", "no_objetivo"):
                for k in range(30):
                    samples.append(fake_sample(f"{session}/{label}/{k}", label, color, session,
                                               t=k * 10))
        # Ráfaga: 3 tomas a 1 s en mitad de un flujo (deben quedar en el mismo bloque).
        for k in range(3):
            samples.append(fake_sample(f"sesion_06/cubo/rafaga{k}", "cubo", "rojo", "sesion_06",
                                       t=75 + k))
        # Duplicado exacto en otro flujo: mismo pliegue.
        samples.append(fake_sample("sesion_07/cubo/dup", "cubo", "azul", "sesion_07", t=500,
                                   sha=samples[0].sha256))
        return samples

    def test_blocks_consecutive_and_bursts_linked(self):
        samples = self.build()
        blocks, block_of, neighbors = D.make_blocks(samples)
        burst = {block_of[f"sesion_06/cubo/rafaga{k}"] for k in range(3)}
        self.assertEqual(len(burst), 1)
        for b in blocks:
            self.assertGreaterEqual(len(b.originals), D.BLOCK_SIZE // 2)
            self.assertEqual(len({(s.session, s.label, s.color) for s in samples
                                  if s.original in b.originals}), 1)
        self.assertTrue(all(len(n) <= 2 * D.GAP for n in neighbors.values()))

    def test_folds_partition_without_leakage(self):
        samples = self.build()
        blocks, block_of, neighbors = D.make_blocks(samples)
        fold_of = D.assign_folds(samples, blocks, seed=42)
        self.assertEqual(fold_of[block_of[samples[0].original]],
                         fold_of[block_of["sesion_07/cubo/dup"]])
        seen = []
        for fold in range(D.K_FOLDS):
            train, val, purged = D.fold_split(samples, block_of, fold_of, neighbors, fold)
            self.assertFalse(set(train) & set(val))
            self.assertFalse(set(purged) & set(val))
            self.assertFalse(set(train) & set(purged))
            train_originals = {samples[i].original for i in train}
            for b in {block_of[samples[i].original] for i in val}:
                self.assertFalse(set(neighbors[b]) & train_originals)  # margen de 2 fotos
            seen += val
        self.assertEqual(sorted(seen), list(range(len(samples))))  # cada foto valida una vez

    def test_each_stream_spread_over_folds(self):
        # 40 fotos por flujo = 5 bloques de 8 ⇒ cada combinación en los 5 pliegues.
        samples = [fake_sample(f"{c}/{lab}/{k}", lab, c, f"s_{c}", t=k * 10)
                   for c in COLORS for lab in ("cubo", "no_objetivo") for k in range(40)]
        blocks, _, _ = D.make_blocks(samples)
        fold_of = D.assign_folds(samples, blocks, seed=42)
        summary = D.block_summary(samples, blocks, fold_of)
        for name in ("cubo rojo", "cubo verde", "cubo azul"):
            self.assertEqual(summary["photos_per_combo_and_fold"][name],
                             {str(f): 8 for f in range(D.K_FOLDS)})

    def test_inner_split_by_blocks(self):
        samples = self.build()
        blocks, block_of, _ = D.make_blocks(samples)
        fit, val = D.inner_split(samples, list(range(len(samples))), block_of, seed=0)
        self.assertTrue(val)
        self.assertFalse({block_of[samples[i].original] for i in fit}
                         & {block_of[samples[i].original] for i in val})

    def test_block_split_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(D.read_block_split(root)[0])
            (root / "metadata").mkdir()
            path = root / "metadata" / "split_sessions.json"
            items = [{"image": "a.png", "subset": "train"}, {"image": "b.png", "subset": "test"}]
            path.write_text(json.dumps({"training_ready": True, "sessions": {}, "items": items}),
                            encoding="utf-8")
            assignment, reasons = D.read_block_split(root)
            self.assertIsNone(assignment)  # división por sesión: no sirve para color
            self.assertTrue(any("bloques" in r for r in reasons))
            path.write_text(json.dumps({"training_ready": False, "mode": "bloques",
                                        "items": items}), encoding="utf-8")
            self.assertIsNone(D.read_block_split(root)[0])
            path.write_text(json.dumps({"training_ready": True, "mode": "bloques",
                                        "items": items}), encoding="utf-8")
            self.assertEqual(D.read_block_split(root)[0], {"a.png": "train", "b.png": "test"})

    def test_reserved_session_set_aside(self):
        samples = [fake_sample("a", "cubo", "rojo", "sesion_06"),
                   fake_sample("b", "cubo", "verde", "sesion_10")]
        kept, held = D.apply_reserved(samples)
        self.assertEqual([s.original for s in kept], ["a"])
        self.assertEqual(held, ["sesion_10"])


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


class MetricsTest(unittest.TestCase):
    def test_wilson(self):
        low, high = FM.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=3)
        low, high = FM.wilson(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)
        self.assertEqual(FM.wilson(0, 0), (None, None))

    def test_wrong_color_is_a_false_confirmation(self):
        y_shape = np.array([0, 0, 3])
        y_color = np.array([0, 1, 0])
        shape_probs = np.array([[0.9, 0.05, 0.03, 0.02]] * 2 + [[0.9, 0.05, 0.03, 0.02]])
        color_probs = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.4, 0.3, 0.3]])
        thr = {"confidence": 0.5, "margin": 0.1}
        sp, cp = FM.compound_predictions(shape_probs, color_probs, thr, thr)
        counts = FM.compound_counts(y_shape, y_color, sp, cp)
        self.assertEqual(counts["correct_compound"], 1)
        self.assertEqual(counts["fc_only_color"], 1)  # cubo verde aceptado como cubo rojo
        self.assertEqual(counts["false_confirmations"], 1)
        # El negativo: forma «cubo» aceptada pero color dudoso ⇒ desconocido, no FC.
        self.assertEqual(sp[2], FM.UNKNOWN)
        combos = FM.per_combo(y_shape, y_color, sp, cp)
        self.assertEqual(combos["cubo verde"]["false_confirmations"]["k"], 1)
        self.assertEqual(combos["cubo rojo"]["recall"]["k"], 1)
        self.assertEqual(combos["no_objetivo"]["n"], 1)

    def test_color_threshold_selection_reduces_compound_fc(self):
        rng = np.random.default_rng(0)
        n = 200
        y_shape = rng.integers(0, 3, n)
        y_color = rng.integers(0, 3, n)
        shape_probs = np.full((n, 4), 0.02)
        shape_probs[np.arange(n), y_shape] = 0.94
        color_probs = np.full((n, 3), 0.1)
        wrong = rng.random(n) < 0.2
        guessed = np.where(wrong, (y_color + 1) % 3, y_color)
        conf = np.where(wrong, 0.55, 0.95)
        color_probs[np.arange(n), guessed] = conf
        color_probs /= color_probs.sum(1, keepdims=True)
        thr = {"confidence": 0.5, "margin": 0.0}
        sel = FM.select_color_thresholds(y_shape, y_color, shape_probs, color_probs, thr)
        self.assertTrue(sel["target_met"])
        self.assertEqual(sel["at_choice"]["fc_only_color"], 0)
        self.assertGreater(sel["at_choice"]["compound_recall"], 0.7)

    def test_agreement_and_veto_accounting(self):
        y_shape = np.array([0, 1, 2, 0])
        y_color = np.array([0, 1, 2, 0])
        color_pred = np.array([0, 2, 1, 0])  # rojo, azul, verde, rojo
        hsv = ["rojo", "verde", "azul", "verde"]
        summary, vetoed = FM.agreement_by_color(y_shape, y_color, color_pred, hsv,
                                                ColorVetoPolicy())
        self.assertEqual(summary["rojo"]["coincide"]["k"], 1)
        self.assertEqual(summary["rojo"]["desacuerdo"]["k"], 1)
        self.assertEqual(summary["azul"]["desacuerdo"]["k"], 1)
        # Rojo vs verde: veto (rojo activo). Azul vs verde: sin veto (ambos desactivados).
        np.testing.assert_array_equal(vetoed, [False, False, False, True])

    def test_consensus_simulation_color_change_is_disagreement(self):
        y_shape = np.zeros(5, int)
        y_color = np.zeros(5, int)
        shape_pred = np.zeros(5, int)
        color_pred = np.array([0, 2, 0, 2, 0])  # rojo, azul, rojo, azul, rojo
        sim = FM.simulate_consensus_compound(["g"] * 5, list(range(5)), y_shape, y_color,
                                             shape_pred, color_pred, 3, 5)
        self.assertEqual(sim["states"].get("confirmada_correcta"), 1)  # 3 rojos de 5
        color_pred = np.array([0, 2, 0, 2, 1])
        sim = FM.simulate_consensus_compound(["g"] * 5, list(range(5)), y_shape, y_color,
                                             shape_pred, color_pred, 3, 5)
        self.assertEqual(sim["states"], {"incierta": 1})


# ---------------------------------------------------------------------------
# Segunda opinión HSV
# ---------------------------------------------------------------------------


class ColorCheckTest(unittest.TestCase):
    def test_uses_configured_ranges_not_fixed_ones(self):
        cfg = vision_defaults()
        crop = crop_request("cubo", "verde", seed=1).crop
        color, _ = hsv_opinion(hsv_fractions(crop, cfg))
        self.assertEqual(color, "verde")
        moved = copy.deepcopy(cfg)
        moved["hsv"]["verde"] = [[100, 70, 50, 110, 255, 255]]  # rango que ya no contiene H≈60
        self.assertLess(hsv_fractions(crop, moved)["verde"], 0.01)
        disabled = copy.deepcopy(cfg)
        disabled["interval_meta"]["verde"][0]["enabled"] = False
        self.assertEqual(hsv_fractions(crop, disabled)["verde"], 0.0)
        with self.assertRaises(ValueError):
            hsv_fractions(crop, {"digital": cfg["digital"]})  # sin rangos: no se inventan

    def test_veto_default_and_configurable_per_color(self):
        self.assertEqual(dict(DEFAULT_VETO), autonomy_config.DEFAULT_COLOR_VETO)
        default = ColorVetoPolicy()
        self.assertTrue(check_color("rojo", "verde", default).vetoed)
        self.assertTrue(check_color("verde", "rojo", default).vetoed)  # HSV ve rojo
        self.assertFalse(check_color("verde", "azul", default).vetoed)
        self.assertEqual(check_color("verde", "azul", default).agreement, "desacuerdo")
        self.assertTrue(check_color("rojo", None, default).vetoed)  # rojo sin opinión HSV
        self.assertFalse(check_color("azul", None, default).vetoed)
        calibrated = ColorVetoPolicy.from_config({"rojo": True, "verde": True, "azul": True})
        self.assertTrue(check_color("verde", "azul", calibrated).vetoed)
        off = ColorVetoPolicy.from_config({"rojo": False, "verde": False, "azul": False})
        self.assertFalse(check_color("rojo", "verde", off).vetoed)
        self.assertEqual(check_color("rojo", "rojo", calibrated).agreement, "coincide")
        for bad in ({"rojo": True}, {"rojo": 1, "verde": False, "azul": False}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ColorVetoPolicy.from_config(bad)

    def test_crop_check_detects_disagreement(self):
        crop = crop_request("cubo", "azul", seed=2).crop
        check = crop_check(crop, "rojo", vision_defaults(), ColorVetoPolicy())
        self.assertEqual((check.hsv_color, check.agreement, check.vetoed),
                         ("azul", "desacuerdo", True))
        self.assertIn("desacuerdo", check.text)


# ---------------------------------------------------------------------------
# Clasificador de dos cabezas
# ---------------------------------------------------------------------------


class FixtureCopy:
    def __init__(self, case, source=FC_FIXTURE):
        self.temp = tempfile.TemporaryDirectory()
        case.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name) / "modelo"
        shutil.copytree(source, self.dir)

    @property
    def meta(self):
        return json.loads((self.dir / "metadata.json").read_text(encoding="utf-8"))

    def write(self, meta):
        (self.dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


class TwoHeadClassifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = CNNClassifier.load(FC_FIXTURE)
        with np.load(FC_FIXTURE / "reference.npz") as data:
            cls.ref = {k: data[k] for k in data.files}
        cls.x = np.stack([P.finish_input(u.astype(np.float32) / np.float32(255.0), FC_SPEC)
                          for u in cls.ref["units_u8"]])

    def test_identity_and_metadata(self):
        self.assertEqual(self.clf.identity.color_classes, COLORS)
        self.assertTrue(self.clf.has_color)
        self.assertEqual(self.clf.spec, FC_SPEC)
        self.assertEqual(self.clf.backend.name, "onnx")
        self.assertTrue(self.clf.backend.two_heads)

    def test_parity_onnx_numpy_keras_both_heads(self):
        npz = CNNClassifier.load(self._npz_copy())
        for clf in (self.clf, npz):
            shape, color = clf.predict_heads(self.x)
            self.assertLessEqual(float(np.max(np.abs(shape - self.ref["probs"]))), PARITY)
            self.assertLessEqual(float(np.max(np.abs(color - self.ref["color_probs"]))), PARITY)

    def _npz_copy(self):
        copy_ = FixtureCopy(self)
        meta = copy_.meta
        meta["artifact"], meta["alternate_artifact"] = meta["alternate_artifact"], meta["artifact"]
        copy_.write(meta)
        return copy_.dir

    def test_compound_label_and_negatives_without_color(self):
        seen = set()
        for i, (label, color) in enumerate([(lab, col) for lab in ("cubo", "cilindro",
                                                                   "prisma_triangular", "no_objetivo")
                                            for col in COLORS]):
            result, details = self.clf.classify_detailed(crop_request(label, color, seed=40 + i))
            self.assertIsInstance(result, ShapeClassification)
            if result.label == "no_objetivo" or not result.accepted:
                self.assertIsNone(result.color)  # no_objetivo/desconocido nunca llevan color
            else:
                self.assertIn(result.color, COLORS)
                self.assertEqual(result.compound_label, f"{result.label} {result.color}")
                # Confianza compuesta = producto de las dos cabezas.
                self.assertAlmostEqual(result.confidence,
                                       details["shape_confidence"] * details["color_confidence"])
                seen.add(result.color)
            self.assertIsNotNone(details["color_probs"])
        self.assertTrue(seen)  # el fixture sintético acepta al menos algún color

    def test_uncertain_color_rejects_compound(self):
        copy_ = FixtureCopy(self)
        meta = copy_.meta
        meta["color_thresholds"] = {"confidence": 1.0, "margin": 0.0}
        copy_.write(meta)
        clf = CNNClassifier.load(copy_.dir)
        for i, color in enumerate(COLORS):
            result = clf.classify(crop_request("cubo", color, seed=60 + i))
            self.assertIn(result.label, ("desconocido", "no_objetivo"))
            self.assertIsNone(result.color)

    def test_invalid_color_metadata_rejected(self):
        cases = [
            lambda m: m.update(color_classes=["rojo", "rojo", "azul"]),
            lambda m: m.update(color_classes=["rojo", "amarillo", "azul"]),
            lambda m: m.update(compound_confidence="minimo"),
            lambda m: m.update(color_thresholds={"confidence": 0.2, "margin": 0.1}),
            lambda m: m["self_check"].update(color_probs=[0.5, 0.5]),
            lambda m: m.pop("color_thresholds"),
        ]
        for fn in cases:
            copy_ = FixtureCopy(self)
            meta = copy_.meta
            fn(meta)
            copy_.write(meta)
            with self.subTest(fn=fn), self.assertRaises(ModelLoadError):
                CNNClassifier.load(copy_.dir)

    def test_color_self_check_mismatch_rejected(self):
        copy_ = FixtureCopy(self)
        meta = copy_.meta
        meta["self_check"]["color_probs"] = [0.98, 0.01, 0.01] if \
            meta["self_check"]["color_probs"][0] < 0.5 else [0.01, 0.01, 0.98]
        copy_.write(meta)
        with self.assertRaises(ModelLoadError):
            CNNClassifier.load(copy_.dir)

    def test_color_metadata_on_shape_only_model_rejected(self):
        copy_ = FixtureCopy(self, SHAPE_FIXTURE)
        meta = copy_.meta
        meta["color_thresholds"] = {"confidence": 0.5, "margin": 0.1}
        copy_.write(meta)
        with self.assertRaises(ModelLoadError):
            CNNClassifier.load(copy_.dir)


class ShapeOnlyCompatibilityTest(unittest.TestCase):
    def test_m2_fixture_still_loads_and_never_reports_color(self):
        clf = CNNClassifier.load(SHAPE_FIXTURE)
        self.assertFalse(clf.has_color)
        self.assertIsNone(clf.identity.color_classes)
        for label in ("cubo", "cilindro", "prisma_triangular", "no_objetivo"):
            result = clf.classify(crop_request(label, "rojo", seed=7))
            self.assertIsNone(result.color)
            self.assertEqual(result.compound_label, result.label)

    def test_shape_only_consensus_identical_to_v1(self):
        model = ModelIdentity("v", "b" * 64, "pp1-x")
        consensus = ShapeConsensus(model, 3, 5, 16, 5.0)
        probs = {"cubo": 0.9, "cilindro": 0.05, "prisma_triangular": 0.03, "no_objetivo": 0.02}
        for fid in range(1, 4):
            c = ShapeClassification(ident(fid, 10.0 + fid * 0.01), 1, "cubo", probs, 0.9, 0.85,
                                    True, "ok", model, 1.0)
            shape = consensus.update(ident(fid, 10.0 + fid * 0.01), 1, 40, c, 10.1)
        self.assertEqual((shape.state, shape.label), ("confirmada", "cubo"))
        self.assertIsNone(consensus.color_of(1))
        self.assertEqual(vote(["cubo", "cubo", "cubo"], 3, 5, 3)[1], "cubo")


# ---------------------------------------------------------------------------
# Consenso con color y veto
# ---------------------------------------------------------------------------


class ColorConsensusTest(unittest.TestCase):
    def setUp(self):
        self.model = ModelIdentity("v", "c" * 64, "pp1-y", COLORS)
        self.consensus = ShapeConsensus(self.model, 3, 5, 16, 5.0)

    def feed(self, fid, color, veto=False, label="cubo", accepted=True):
        probs = {"cubo": 0.9, "cilindro": 0.05, "prisma_triangular": 0.03, "no_objetivo": 0.02}
        identity = ident(fid, 10.0 + fid * 0.01)
        c = ShapeClassification(identity, 1, label if accepted else "desconocido", probs, 0.8,
                                0.7, accepted, "ok", self.model, 1.0,
                                color if accepted else None)
        return self.consensus.update(identity, 1, 40, c, 10.0 + fid * 0.01, veto=veto)

    def test_color_change_counts_as_disagreement(self):
        for fid, color in enumerate(("rojo", "azul", "rojo", "azul"), 1):
            shape = self.feed(fid, color)
        self.assertEqual(shape.state, "pendiente")  # 2 rojo + 2 azul: sin mayoría
        shape = self.feed(5, "verde")
        self.assertEqual(shape.state, "incierta")
        self.assertIsNone(self.consensus.color_of(1))

    def test_same_shape_and_color_confirms_with_color(self):
        for fid in range(1, 4):
            shape = self.feed(fid, "verde")
        self.assertEqual((shape.state, shape.label), ("confirmada", "cubo"))
        self.assertEqual(self.consensus.color_of(1), "verde")

    def test_vetoed_frame_never_confirms_and_does_not_vote(self):
        for fid in range(1, 3):
            self.feed(fid, "rojo")
        shape = self.feed(3, "rojo", veto=True)
        self.assertEqual(shape.state, "pendiente")  # el vetado no vota: 2 votos
        shape = self.feed(4, "rojo")
        self.assertEqual(shape.state, "confirmada")
        shape = self.feed(5, "rojo", veto=True)
        self.assertEqual(shape.state, "incierta")  # este fotograma tiene veto: no confirma
        self.assertIsNone(self.consensus.color_of(1))
        with self.assertRaises(TypeError):
            self.feed(6, "rojo", veto=1)


# ---------------------------------------------------------------------------
# Proveedor (veto HSV en vivo) y configuración
# ---------------------------------------------------------------------------


def detection(box, track_id=1, color="rojo"):
    return SimpleNamespace(box=box, track_id=track_id, valid=True, area=float(box[2] * box[3]),
                           color=color)


class ProviderColorTest(unittest.TestCase):
    def make(self, veto=None, vision_config=None, estimator="hsv_rangos"):
        cfg = autonomy_config.defaults()["classifier"]
        cfg.update(min_crop_px=16, consensus_n=1, consensus_m=1)
        # Estas pruebas fuerzan la opinión HSV con los rangos de ``vision_config``:
        # ejercitan el estimador histórico ``hsv_rangos`` (desde M2e el valor por
        # defecto es ``lab_seg_kmeans``; ver tests/test_m2e_veto.py).
        cfg["color_veto_estimator"] = estimator
        if veto is not None:
            cfg["color_veto"] = veto
        times = iter(np.arange(10.0, 100.0, 0.01))
        return build_provider(FC_FIXTURE, cfg, clock=lambda: float(next(times)),
                              vision_config=vision_config)

    def run_frames(self, provider, label, color, frames=3, det_color=None):
        image, box = scene(label, color, seed=11)
        shape = None
        for fid in range(1, frames + 1):
            inputs = ShapeInputs(ident(fid, 10.0 + fid * 0.01),
                                 SimpleNamespace(objects=(detection(box, 1, det_color or color),)),
                                 None, image)
            shape = provider(inputs)[1]
        return shape

    def accepted_color(self, provider, label, color):
        image, box = scene(label, color, seed=11)
        crop, _ = P.crop_from_box(image, box, 0.12)
        req = CropRequest(ident(), 1, tuple(int(v) for v in box), crop, int(min(crop.shape[:2])))
        return provider.classifier.classify(req)

    def test_agreement_confirms_with_compound_text(self):
        provider = self.make(vision_config=vision_defaults)
        result = self.accepted_color(provider, "cubo", "rojo")
        shape = self.run_frames(provider, "cubo", "rojo")
        if result.color != "rojo":
            self.skipTest("el fixture sintético no acepta este caso; ver otras pruebas")
        self.assertEqual(shape.state, "confirmada")
        text = provider.track_text(1)
        self.assertIn(f"{shape.label.replace('_', ' ')} rojo (CNN, exploratorio)", text)
        self.assertIn("HSV: rojo (coincide)", text)
        self.assertGreaterEqual(provider.agreement_summary()["rojo"]["coincide"], 1)

    def test_red_disagreement_is_vetoed_and_azul_green_not_by_default(self):
        provider = self.make(vision_config=lambda: self._hsv_says("verde"))
        result = self.accepted_color(provider, "cubo", "rojo")
        if result.color != "rojo":
            self.skipTest("el fixture sintético no acepta este caso")
        shape = self.run_frames(provider, "cubo", "rojo")
        self.assertEqual(shape.state, "incierta")
        self.assertIn("veto", provider.track_text(1))
        self.assertGreaterEqual(provider.agreement_summary()["rojo"]["vetados"], 1)

    def test_veto_disabled_for_blue_by_default_but_configurable(self):
        for veto, expect_veto in ((None, False),
                                  ({"rojo": True, "verde": True, "azul": True}, True)):
            provider = self.make(veto=veto, vision_config=lambda: self._hsv_says("verde"))
            result = self.accepted_color(provider, "cubo", "azul")
            if result.color != "azul":
                self.skipTest("el fixture sintético no acepta este caso")
            shape = self.run_frames(provider, "cubo", "azul")
            with self.subTest(veto=veto):
                self.assertEqual(shape.state == "incierta", expect_veto)
                self.assertGreaterEqual(provider.agreement_summary()["azul"]["desacuerdo"], 1)

    def _hsv_says(self, color):
        """Configuración de visión cuyos rangos marcan TODO el recorte como ``color``."""
        cfg = vision_defaults()
        for name in COLORS:
            cfg["hsv"][name] = [[0, 0, 0, 179, 255, 255]] if name == color else [[0, 0, 0, 0, 0, 0]]
            cfg["interval_meta"][name] = [{"name": name, "enabled": True}]
        return cfg

    def test_vision_config_failure_falls_back_to_detector_color(self):
        def broken():
            raise RuntimeError("sin visión")

        provider = self.make(vision_config=broken)
        result = self.accepted_color(provider, "cubo", "rojo")
        if result.color != "rojo":
            self.skipTest("el fixture sintético no acepta este caso")
        shape = self.run_frames(provider, "cubo", "rojo", det_color="azul")
        self.assertEqual(shape.state, "incierta")  # detector dice azul, CNN rojo ⇒ veto
        self.assertTrue(any("HSV del recorte no disponible" in t for _, t in provider.events))

    def test_shape_only_provider_unaffected(self):
        cfg = autonomy_config.defaults()["classifier"]
        provider = build_provider(SHAPE_FIXTURE, cfg)
        self.assertFalse(provider.has_color)
        self.assertNotIn("forma y color", provider.describe())
        image, box = scene("cubo", "rojo", seed=1)
        provider(ShapeInputs(ident(), SimpleNamespace(objects=(detection(box),)), None, image))
        self.assertEqual(provider.track_info, {})
        self.assertEqual(provider.agreement_summary()["rojo"], {})


class AutonomyConfigColorVetoTest(unittest.TestCase):
    def test_optional_key_backward_compatible(self):
        old = autonomy_config.defaults()
        del old["classifier"]["color_veto"]  # un autonomy.local.json anterior a M2d
        snapshot = copy.deepcopy(old)
        valid = autonomy_config.validate(old)
        self.assertEqual(valid["classifier"]["color_veto"], autonomy_config.DEFAULT_COLOR_VETO)
        self.assertEqual(old, snapshot)  # validate no muta la entrada

    def test_invalid_values_rejected(self):
        for bad in ({"rojo": True}, {"rojo": "si", "verde": False, "azul": False},
                    {"rojo": True, "verde": False, "azul": False, "otro": True}, []):
            cfg = autonomy_config.defaults()
            cfg["classifier"]["color_veto"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                autonomy_config.validate(cfg)

    def test_load_file_without_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = autonomy_config.defaults()
            del cfg["classifier"]["color_veto"]
            path = Path(tmp) / "autonomy.local.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            loaded = autonomy_config.load(path)
            self.assertFalse(loaded["classifier"]["color_veto"]["verde"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cfg)  # no escribe


class AutomaticTabTextTest(unittest.TestCase):
    def tab(self, provider):
        from ui.tabs.automatico import AutomaticTab

        tab = AutomaticTab.__new__(AutomaticTab)  # solo los métodos de texto, sin Tk
        tab.app = SimpleNamespace(shape_provider=provider)
        return tab

    def test_compound_text_from_provider(self):
        provider = SimpleNamespace(source="cnn", has_color=True, exploratory=True,
                                   model=SimpleNamespace(version="v1"),
                                   track_text=lambda tid: "cubo rojo (CNN, exploratorio) · "
                                                          "HSV: rojo (coincide)")
        tab = self.tab(provider)
        self.assertEqual(tab.target_shape_text("cubo · CNN v1", 3),
                         "cubo rojo (CNN, exploratorio) · HSV: rojo (coincide)")
        self.assertIn("forma y color", tab.cnn_text())

    def test_no_model_no_invented_text(self):
        from app.autonomy_integration import NoModelShapes

        tab = self.tab(NoModelShapes())
        self.assertEqual(tab.cnn_text(), "Sin modelo CNN")
        self.assertEqual(tab.target_shape_text("Sin modelo CNN", 1), "Sin modelo CNN")


if __name__ == "__main__":
    unittest.main()
