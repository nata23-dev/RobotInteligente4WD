"""Pruebas de M2c (excepción E5): nuevos modos de ``ai/preprocess.py`` y su carga en la app.

* El ``preprocessing_id`` y la salida de las especificaciones EXISTENTES no cambian.
* ``normalization="per_crop"`` y ``edges="sobel"`` hacen lo declarado.
* Paridad entrenamiento ↔ aplicación: la misma función (``classifier_input`` =
  ``finish_input(unit_input(·))``) y un modelo empaquetado con el nuevo
  preprocesado se valida y clasifica en el cargador de la aplicación.

Todo sintético y en memoria o en directorios temporales.
"""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from ai.cnn_classifier import (CNNClassifier, ModelLoadError, NumpyBackend, self_check_input,
                               sha256_file, spec_for_metadata, validate_metadata)
from ai.preprocess import (STD_FLOOR, PreprocessSpec, classifier_input, finish_input,
                           spec_from_jsonable, unit_input)
from app.contracts import CLASS_LABELS, CropRequest, ObservationIdentity

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cnn_fixture"
V1 = PreprocessSpec(normalization="per_crop")
V2 = PreprocessSpec(normalization="per_crop", edges="sobel")

# Identificadores ANTERIORES a M2c, fijados literalmente: no pueden cambiar.
LEGACY_IDS = {
    PreprocessSpec(): "pp1-84a1f482e539610b",
    PreprocessSpec(channels="rgb"): "pp1-17737ea6aa135fb1",
    PreprocessSpec(size=96): "pp1-059a30d7bdcf2ae3",
    PreprocessSpec(pad="replicate"): "pp1-c348afb208ba7cb8",
    PreprocessSpec(interpolation="linear"): "pp1-a0982759c9f0e57f",
}


def legacy_classifier_input(crop, size=64):
    """Implementación pp1 original (antes de M2c), copiada para comparar bit a bit."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    if side != h or side != w:
        gray = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left,
                                  cv2.BORDER_CONSTANT, value=0)
    out = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)[:, :, None]
    return np.ascontiguousarray(out, dtype=np.float32) / np.float32(255.0)


def random_crops(n=12, seed=0):
    rng = np.random.default_rng(seed)
    crops = []
    for _ in range(n):
        h, w = int(rng.integers(5, 90)), int(rng.integers(5, 90))
        crops.append(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    return crops


class LegacyCompatibilityTest(unittest.TestCase):
    def test_legacy_ids_unchanged(self):
        for spec, expected in LEGACY_IDS.items():
            with self.subTest(spec=spec):
                self.assertEqual(spec.preprocessing_id, expected)

    def test_default_output_identical_to_pp1(self):
        for crop in random_crops():
            np.testing.assert_array_equal(classifier_input(crop), legacy_classifier_input(crop))

    def test_packaged_fixture_still_validates(self):
        clf = CNNClassifier.load(FIXTURE)
        self.assertEqual(clf.spec, PreprocessSpec())
        self.assertEqual(clf.identity.preprocessing_id, LEGACY_IDS[PreprocessSpec()])

    def test_new_ids_distinct(self):
        ids = {s.preprocessing_id for s in LEGACY_IDS} | {V1.preprocessing_id, V2.preprocessing_id}
        self.assertEqual(len(ids), len(LEGACY_IDS) + 2)


class NewModesTest(unittest.TestCase):
    def test_per_crop_standardizes(self):
        for crop in random_crops():
            x = classifier_input(crop, V1)
            self.assertEqual(x.shape, (64, 64, 1))
            self.assertAlmostEqual(float(x.mean()), 0.0, places=4)
            self.assertAlmostEqual(float(x.std()), 1.0, places=3)

    def test_per_crop_uniform_crop_is_finite(self):
        x = classifier_input(np.full((20, 20, 3), 77, np.uint8), V1)
        self.assertTrue(np.all(np.isfinite(x)))
        np.testing.assert_allclose(x, 0.0, atol=1e-6)
        self.assertGreater(STD_FLOOR, 0)

    def test_per_crop_invariant_to_brightness_and_contrast(self):
        rng = np.random.default_rng(3)
        base = rng.integers(10, 100, (40, 40, 3)).astype(np.uint8)
        # Gris uniforme por canal para que la conversión a gris sea exacta.
        base[:] = base[:, :, :1]
        brighter = (base.astype(int) * 2 + 20).astype(np.uint8)  # sin saturar (≤ 218)
        # Solo el redondeo a uint8 del reescalado (≤ 1 nivel de gris ≈ 0,04 en unidades
        # de desviación aquí) separa ambas entradas estandarizadas.
        np.testing.assert_allclose(classifier_input(base, V1), classifier_input(brighter, V1),
                                   atol=0.05)
        self.assertFalse(np.allclose(classifier_input(base), classifier_input(brighter)))

    def test_sobel_channels(self):
        crop = np.zeros((64, 64, 3), np.uint8)
        crop[:, 32:] = 200  # escalón vertical: borde en x, ninguno en y
        x = classifier_input(crop, V2)
        self.assertEqual(x.shape, (64, 64, 3))
        self.assertEqual(V2.num_channels, 3)
        np.testing.assert_array_equal(x[:, :, 0], classifier_input(crop, V1)[:, :, 0])
        gx, gy = x[:, :, 1], x[:, :, 2]
        self.assertGreater(float(gx[32, 31:33].max()), 0.5)
        np.testing.assert_allclose(gy[2:-2], 0.0, atol=1e-5)
        np.testing.assert_allclose(gx[:, :28], 0.0, atol=1e-5)

    def test_sobel_requires_gray_and_values_validated(self):
        for kwargs in ({"edges": "sobel", "channels": "rgb"}, {"normalization": "z"},
                       {"edges": "laplace"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PreprocessSpec(**kwargs)

    def test_two_stages_equal_single_call(self):
        for spec in (PreprocessSpec(), V1, V2, PreprocessSpec(channels="rgb",
                                                             normalization="per_crop")):
            for crop in random_crops(4, seed=9):
                with self.subTest(spec=spec):
                    np.testing.assert_array_equal(
                        finish_input(unit_input(crop, spec.unit_spec), spec),
                        classifier_input(crop, spec))
        with self.assertRaises(ValueError):
            finish_input(np.zeros((32, 32, 1), np.float32), V1)

    def test_deterministic(self):
        crop = random_crops(1, seed=5)[0]
        np.testing.assert_array_equal(classifier_input(crop, V2), classifier_input(crop, V2))


class SpecRoundTripTest(unittest.TestCase):
    def test_round_trip(self):
        for spec in list(LEGACY_IDS) + [V1, V2]:
            self.assertEqual(spec_from_jsonable(spec.to_jsonable()), spec)

    def test_legacy_metadata_without_new_fields(self):
        data = {"size": 64, "channels": "gray", "pad": "constant", "interpolation": "area",
                "preprocessing_id": LEGACY_IDS[PreprocessSpec()]}
        self.assertEqual(spec_from_jsonable(data), PreprocessSpec())

    def test_rejects_tampering(self):
        tampered = dict(V2.to_jsonable(), preprocessing_id=PreprocessSpec().preprocessing_id)
        unknown = dict(V1.to_jsonable(), extra=1)
        for data in (tampered, unknown, ["no"], {"size": "64"}):
            with self.subTest(data=data), self.assertRaises((ValueError, TypeError)):
                spec_from_jsonable(data)


def write_npz_model(folder, spec, seed=0):
    """Paquete SINTÉTICO con pesos aleatorios y el preprocesado ``spec`` (vía NumPy)."""
    folder = Path(folder)
    shutil.copytree(FIXTURE, folder)
    (folder / "model.onnx").unlink()
    rng = np.random.default_rng(seed)
    c = spec.num_channels
    weights = {
        "conv0_kernel": rng.normal(0, 0.3, (3, 3, c, 8)).astype(np.float32),
        "conv0_bias": rng.normal(0, 0.1, 8).astype(np.float32),
        "conv1_kernel": rng.normal(0, 0.3, (3, 3, 8, 8)).astype(np.float32),
        "conv1_bias": rng.normal(0, 0.1, 8).astype(np.float32),
        "dense_kernel": rng.normal(0, 0.5, (8, 4)).astype(np.float32),
        "dense_bias": rng.normal(0, 0.1, 4).astype(np.float32),
    }
    np.savez(folder / "weights.npz", **weights)
    probs = NumpyBackend(folder / "weights.npz").predict(
        self_check_input(spec.size, c)[None])[0]
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    meta.update(preprocessing=spec.to_jsonable(), input_shape=[spec.size, spec.size, c],
                artifact={"format": "npz", "file": "weights.npz",
                          "sha256": sha256_file(folder / "weights.npz")},
                self_check={"input": "sintético", "probs": (probs / probs.sum()).tolist()})
    meta.pop("alternate_artifact", None)
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


class AppLoadsNewPreprocessingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def test_load_and_parity_with_training_input(self):
        crop = random_crops(1, seed=11)[0]
        for name, spec in (("v1", V1), ("v2", V2)):
            with self.subTest(spec=spec):
                folder = write_npz_model(self.work / name, spec)
                clf = CNNClassifier.load(folder)
                self.assertEqual(clf.spec, spec)
                self.assertEqual(clf.identity.preprocessing_id, spec.preprocessing_id)
                ident = ObservationIdentity("g", 1, 0, 1.0, "fixture_prueba")
                out = clf.classify(CropRequest(ident, 1, (0, 0, 5, 5), crop, 5))
                # Entrenamiento: misma función de preprocesado → mismas probabilidades.
                expected = NumpyBackend(folder / "weights.npz").predict(
                    classifier_input(crop, spec)[None])[0]
                expected = expected / expected.sum()
                np.testing.assert_allclose([out.probs[c] for c in CLASS_LABELS], expected,
                                           atol=1e-9)

    def test_incoherent_declarations_rejected(self):
        folder = write_npz_model(self.work / "m", V2)
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        cases = {
            "id de pp1 con campos de V2": dict(meta, preprocessing=dict(
                meta["preprocessing"], preprocessing_id=PreprocessSpec().preprocessing_id)),
            "input_shape de 1 canal": dict(meta, input_shape=[64, 64, 1]),
            "campos de V1 con pesos de 3 canales": dict(meta, preprocessing=V1.to_jsonable(),
                                                         input_shape=[64, 64, 1]),
        }
        for label, bad in cases.items():
            with self.subTest(label):
                (folder / "metadata.json").write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ModelLoadError):
                    CNNClassifier.load(folder)

    def test_validate_metadata_uses_declared_spec(self):
        meta = json.loads((FIXTURE / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(spec_for_metadata(meta), PreprocessSpec())
        validate_metadata(meta)  # el fixture pp1 sigue siendo válido
        with self.assertRaises(ModelLoadError):
            validate_metadata(meta, V1)  # la app pide otro preprocesado ⇒ rechazo


if __name__ == "__main__":
    unittest.main()
