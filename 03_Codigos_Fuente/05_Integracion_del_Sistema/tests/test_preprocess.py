"""Pruebas de ai/preprocess.py (M1): paridad con la derivación del dataset.

Las imágenes son sintéticas (tests/vision_fixtures.py) y viven en memoria.
"""

import time
import unittest

import cv2
import numpy as np

from ai.perception import Perception
from ai.preprocess import PreprocessSpec, classifier_input, crop_from_box, pad_to_square
from ai.transforms import crop_bounds
from app.config import defaults
from app.models import Frame
from tests.vision_fixtures import scene


def capture_style_crop(normalized, box, dimensions, margin):
    """Reproduce, sin importarlo, el cálculo de dataset/capture.py."""
    x1, y1, x2, y2 = crop_bounds(box, dimensions, margin)
    return normalized[y1:y2, x1:x2], (x1, y1, x2, y2)


class CropParityTest(unittest.TestCase):
    def test_parity_with_dataset_derivation_on_fixture(self):
        config = defaults()
        result = Perception(config["vision"]).process(
            Frame(1, time.monotonic(), scene(), 12, "g1", "fixture_prueba"))
        self.assertTrue(result.observation.objects, "el fixture debe producir detecciones")
        margin = config["vision"]["crop_margin"]
        for target in result.observation.objects:
            with self.subTest(track=target.track_id, color=target.color):
                expected, bounds = capture_style_crop(
                    result.normalized, target.box, result.observation.dimensions, margin)
                crop, got_bounds = crop_from_box(result.normalized, target.box, margin)
                self.assertEqual(got_bounds, bounds)
                np.testing.assert_array_equal(crop, expected)
                self.assertFalse(np.shares_memory(crop, result.normalized))

    def test_dimensions_order_is_width_height(self):
        image = np.zeros((100, 200, 3), np.uint8)  # alto 100, ancho 200
        _, bounds = crop_from_box(image, (150, 10, 60, 20), 0.0)
        self.assertEqual(bounds, (150, 10, 200, 31))  # x2 recortado al ancho (200)

    def test_margin_and_clipping(self):
        image = np.zeros((50, 50, 3), np.uint8)
        self.assertEqual(crop_from_box(image, (0, 0, 10, 10), 0.5)[1], (0, 0, 16, 16))
        self.assertEqual(crop_from_box(image, (45, 45, 10, 10), 0.12)[1], (43, 43, 50, 50))

    def test_tiny_and_empty_crops(self):
        image = np.full((20, 20, 3), 9, np.uint8)
        crop, bounds = crop_from_box(image, (5, 5, 1, 1), 0.0)
        self.assertEqual(crop.shape, (2, 2, 3))
        with self.assertRaises(ValueError):
            crop_from_box(image, (30, 30, 4, 4), 0.0)  # fuera de la imagen
        with self.assertRaises(ValueError):
            crop_from_box(np.zeros((0, 5, 3), np.uint8), (0, 0, 1, 1), 0.0)

    def test_argument_validation(self):
        image = np.zeros((20, 20, 3), np.uint8)
        for args in ((image[:, :, 0], (0, 0, 2, 2), 0.1), (image, (0, 0, 2), 0.1),
                     (image, (0, 0, 2, 2), -0.1), (image, (0, 0, 2, 2), float("nan")),
                     (image.astype(np.float32), (0, 0, 2, 2), 0.1),
                     (image, (0, 0, True, 2), 0.1)):
            with self.assertRaises((ValueError, TypeError)):
                crop_from_box(*args)


class SpecTest(unittest.TestCase):
    def test_defaults(self):
        spec = PreprocessSpec()
        self.assertEqual((spec.size, spec.channels, spec.pad, spec.interpolation),
                         (64, "gray", "constant", "area"))
        self.assertEqual(spec.num_channels, 1)

    def test_preprocessing_id_stable_and_sensitive(self):
        base = PreprocessSpec()
        self.assertEqual(base.preprocessing_id, PreprocessSpec().preprocessing_id)
        self.assertRegex(base.preprocessing_id, r"^pp1-[0-9a-f]{16}$")
        variants = [PreprocessSpec(size=96), PreprocessSpec(channels="rgb"),
                    PreprocessSpec(pad="replicate"), PreprocessSpec(interpolation="linear")]
        ids = {base.preprocessing_id} | {v.preprocessing_id for v in variants}
        self.assertEqual(len(ids), 5)

    def test_validation(self):
        for kw in (dict(size=8), dict(size=64.0), dict(channels="bgr"), dict(pad="reflect"),
                   dict(interpolation="cubic")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                PreprocessSpec(**kw)

    def test_frozen(self):
        with self.assertRaises(Exception):
            PreprocessSpec().size = 32


class ClassifierInputTest(unittest.TestCase):
    def crop(self, h=30, w=60, seed=3):
        return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)

    def test_shape_dtype_range(self):
        for channels, c in (("gray", 1), ("rgb", 3)):
            for size in (32, 64):
                spec = PreprocessSpec(size=size, channels=channels)
                out = classifier_input(self.crop(), spec)
                with self.subTest(channels=channels, size=size):
                    self.assertEqual(out.shape, (size, size, c))
                    self.assertEqual(out.dtype, np.float32)
                    self.assertGreaterEqual(float(out.min()), 0.0)
                    self.assertLessEqual(float(out.max()), 1.0)

    def test_deterministic_and_input_untouched(self):
        crop = self.crop()
        copy = crop.copy()
        a = classifier_input(crop, PreprocessSpec(channels="rgb"))
        b = classifier_input(crop, PreprocessSpec(channels="rgb"))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(crop, copy)

    def test_aspect_ratio_preserved(self):
        crop = np.full((20, 40, 3), 255, np.uint8)  # banda blanca 1:2 sobre fondo negro de relleno
        out = classifier_input(crop, PreprocessSpec(size=64, interpolation="nearest"))[:, :, 0]
        rows = np.where(out.max(axis=1) > 0.5)[0]
        cols = np.where(out.max(axis=0) > 0.5)[0]
        self.assertEqual(len(cols), 64)
        self.assertEqual(len(rows), 32)
        self.assertEqual((rows[0], rows[-1]), (16, 47))  # centrada verticalmente

    def test_channel_order_rgb(self):
        crop = np.zeros((4, 4, 3), np.uint8)
        crop[:, :, 2] = 255  # rojo en BGR
        out = classifier_input(crop, PreprocessSpec(size=16, channels="rgb"))
        self.assertAlmostEqual(float(out[8, 8, 0]), 1.0)
        self.assertAlmostEqual(float(out[8, 8, 2]), 0.0)

    def test_gray_matches_opencv(self):
        crop = self.crop(32, 32)
        out = classifier_input(crop, PreprocessSpec(size=32, channels="gray"))
        expected = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        np.testing.assert_allclose(out[:, :, 0], expected, atol=1e-6)

    def test_tiny_crop(self):
        out = classifier_input(np.full((1, 1, 3), 128, np.uint8), PreprocessSpec(size=16))
        self.assertEqual(out.shape, (16, 16, 1))
        self.assertAlmostEqual(float(out.mean()), 128 / 255, places=5)

    def test_invalid_inputs(self):
        for bad in (np.zeros((0, 3, 3), np.uint8), np.zeros((4, 4), np.uint8),
                    np.zeros((4, 4, 3), np.float32), [[1, 2, 3]]):
            with self.assertRaises((ValueError, TypeError)):
                classifier_input(bad)
        with self.assertRaises(TypeError):
            classifier_input(self.crop(), {"size": 64})

    def test_pad_replicate(self):
        crop = np.zeros((2, 4, 3), np.uint8)
        crop[0] = 200
        square = pad_to_square(crop, "replicate")
        self.assertEqual(square.shape, (4, 4, 3))
        self.assertTrue((square[0] == 200).all())
        with self.assertRaises(ValueError):
            pad_to_square(crop, "reflect")


if __name__ == "__main__":
    unittest.main()
