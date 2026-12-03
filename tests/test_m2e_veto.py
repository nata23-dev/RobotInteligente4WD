"""M2e, Etapa 0: estimador del veto CNN–color configurable (por defecto ``lab_seg_kmeans``).

Fixtures SINTÉTICOS (figuras dibujadas y el modelo de
``tests/fixtures/cnn_forma_color_fixture/``); nunca el dataset real.
"""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ai import color_check as CC
from ai import preprocess as P
from ai.cnn_provider import build_provider
from app import autonomy_config
from app.autonomy_integration import ShapeInputs
from app.contracts import COLORS, CropRequest, ObservationIdentity
from app.vision_config import defaults as vision_defaults
from training.synthetic import synthetic_image

ROOT = Path(__file__).resolve().parents[1]
FC_FIXTURE = ROOT / "tests" / "fixtures" / "cnn_forma_color_fixture"


def ident(fid=1, t=10.0):
    return ObservationIdentity("g1", fid, 0, t, "fixture_prueba")


def red_crop(seed=11):
    image, box = synthetic_image("cubo", np.random.default_rng(seed), color="rojo")
    crop, _ = P.crop_from_box(image, box, 0.12)
    return image, box, crop


def cool_light(crop):
    """Rojo bajo luz azulada: más azul y menos rojo (lo que confundía al HSV en s03–s05)."""
    out = crop.astype(np.float32)
    out[:, :, 0] = out[:, :, 0] * 1.6 + 40  # B
    out[:, :, 2] = out[:, :, 2] * 0.75      # R
    return np.clip(out, 0, 255).astype(np.uint8)


def hsv_says(color):
    """Configuración de visión cuyos rangos marcan TODO el recorte como ``color``."""
    cfg = vision_defaults()
    for name in COLORS:
        cfg["hsv"][name] = [[0, 0, 0, 179, 255, 255]] if name == color else [[0, 0, 0, 0, 0, 0]]
        cfg["interval_meta"][name] = [{"name": name, "enabled": True}]
    return cfg


class PolicyTest(unittest.TestCase):
    def test_defaults(self):
        policy = CC.ColorVetoPolicy()
        self.assertEqual(policy.estimator, "lab_seg_kmeans")
        self.assertEqual(dict(policy.veto), {"rojo": True, "verde": False, "azul": False})
        self.assertEqual(dict(CC.DEFAULT_VETO), {"rojo": True, "verde": False, "azul": False})
        self.assertEqual(CC.ColorVetoPolicy.from_config().estimator, "lab_seg_kmeans")
        self.assertEqual(CC.ColorVetoPolicy.from_config(None, "hsv_rangos").estimator,
                         "hsv_rangos")

    def test_invalid_estimator(self):
        for bad in ("lab", "", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CC.ColorVetoPolicy(estimator=bad)
        with self.assertRaises(ValueError):
            CC.make_veto_estimator("otro")

    def test_make_estimator(self):
        self.assertIsNone(CC.make_veto_estimator("hsv_rangos"))
        est = CC.make_veto_estimator()
        _, _, crop = red_crop()
        color, reason, scores = est(crop, None, CC.ColorVetoPolicy())
        self.assertEqual(color, "rojo")
        self.assertEqual(set(scores), set(COLORS))
        self.assertIsInstance(reason, str)

    def test_crop_check_default_stays_historic(self):
        # Sin ``estimator`` explícito, crop_check usa SIEMPRE los rangos HSV (compatibilidad).
        _, _, crop = red_crop()
        check = CC.crop_check(crop, "rojo", hsv_says("azul"), CC.ColorVetoPolicy())
        self.assertEqual((check.hsv_color, check.vetoed), ("azul", True))

    def test_lab_ignores_hsv_ranges_and_keeps_red_under_cool_light(self):
        _, _, crop = red_crop()
        crop = cool_light(crop)
        policy = CC.ColorVetoPolicy()
        legacy = CC.crop_check(crop, "rojo", hsv_says("azul"), policy)
        robust = CC.crop_check(crop, "rojo", hsv_says("azul"), policy,
                               estimator=CC.make_veto_estimator(policy.estimator))
        self.assertTrue(legacy.vetoed)  # el histórico bloquearía el rojo correcto
        self.assertEqual((robust.hsv_color, robust.agreement, robust.vetoed),
                         ("rojo", "coincide", False))

    def test_lab_still_vetoes_real_disagreement(self):
        image, box = synthetic_image("cubo", np.random.default_rng(3), color="azul")
        crop, _ = P.crop_from_box(image, box, 0.12)
        est = CC.make_veto_estimator()
        check = CC.crop_check(crop, "rojo", None, CC.ColorVetoPolicy(), estimator=est)
        self.assertEqual(check.hsv_color, "azul")
        self.assertTrue(check.vetoed)  # CNN dice rojo, el recorte es azul: veto del rojo


class ProviderTest(unittest.TestCase):
    def make(self, estimator=None, vision_config=None):
        cfg = autonomy_config.defaults()["classifier"]
        cfg.update(min_crop_px=16, consensus_n=1, consensus_m=1)
        if estimator is not None:
            cfg["color_veto_estimator"] = estimator
        times = iter(np.arange(10.0, 100.0, 0.01))
        return build_provider(FC_FIXTURE, cfg, clock=lambda: float(next(times)),
                              vision_config=vision_config)

    def run_frames(self, provider, image, box, det_color="rojo", frames=3):
        shape = None
        for fid in range(1, frames + 1):
            det = SimpleNamespace(box=box, track_id=1, valid=True,
                                  area=float(box[2] * box[3]), color=det_color)
            shape = provider(ShapeInputs(ident(fid, 10.0 + fid * 0.01),
                                         SimpleNamespace(objects=(det,)), None, image))[1]
        return shape

    def cnn_color(self, provider, image, box):
        crop, _ = P.crop_from_box(image, box, 0.12)
        req = CropRequest(ident(), 1, tuple(int(v) for v in box), crop,
                          int(min(crop.shape[:2])))
        return provider.classifier.classify(req).color

    def test_default_provider_uses_lab(self):
        provider = self.make()
        self.assertEqual(provider.color_policy.estimator, "lab_seg_kmeans")
        self.assertIsNotNone(provider._veto_estimator)
        legacy = self.make(estimator="hsv_rangos")
        self.assertIsNone(legacy._veto_estimator)

    def test_default_does_not_veto_red_when_hsv_ranges_say_blue(self):
        image, box, _ = red_crop()
        provider = self.make(vision_config=lambda: hsv_says("azul"))
        if self.cnn_color(provider, image, box) != "rojo":
            self.skipTest("el fixture sintético no acepta este caso")
        self.run_frames(provider, image, box)
        summary = provider.agreement_summary()["rojo"]
        self.assertGreaterEqual(summary.get("coincide", 0), 1)
        self.assertEqual(summary.get("vetados", 0), 0)
        self.assertIn("Lab: rojo (coincide)", provider.track_text(1))
        # Con el estimador histórico y los mismos rangos, el rojo SÍ se veta.
        legacy = self.make(estimator="hsv_rangos", vision_config=lambda: hsv_says("azul"))
        self.run_frames(legacy, image, box)
        self.assertGreaterEqual(legacy.agreement_summary()["rojo"].get("vetados", 0), 1)

    def test_estimator_failure_falls_back_to_detector(self):
        image, box, _ = red_crop()
        provider = self.make()
        if self.cnn_color(provider, image, box) != "rojo":
            self.skipTest("el fixture sintético no acepta este caso")

        def broken(*_):
            raise RuntimeError("fallo simulado")

        provider._veto_estimator = broken
        shape = self.run_frames(provider, image, box, det_color="azul")
        self.assertEqual(shape.state, "incierta")  # detector azul ≠ CNN rojo ⇒ veto del rojo
        self.assertTrue(any("estimador de color" in t for _, t in provider.events))


class AutonomyConfigTest(unittest.TestCase):
    def test_same_values_as_color_check(self):
        self.assertEqual(tuple(autonomy_config.COLOR_VETO_ESTIMATORS), CC.VETO_ESTIMATORS)
        self.assertEqual(autonomy_config.DEFAULT_COLOR_VETO_ESTIMATOR, CC.DEFAULT_VETO_ESTIMATOR)
        self.assertEqual(autonomy_config.defaults()["classifier"]["color_veto_estimator"],
                         "lab_seg_kmeans")

    def test_old_files_without_key_still_load(self):
        for missing in (("color_veto_estimator",), ("color_veto", "color_veto_estimator")):
            old = autonomy_config.defaults()
            for key in missing:
                del old["classifier"][key]
            snapshot = copy.deepcopy(old)
            with self.subTest(missing=missing):
                valid = autonomy_config.validate(old)
                self.assertEqual(valid["classifier"]["color_veto_estimator"], "lab_seg_kmeans")
                self.assertEqual(valid["classifier"]["color_veto"],
                                 autonomy_config.DEFAULT_COLOR_VETO)
                self.assertEqual(old, snapshot)  # validate no muta la entrada

    def test_explicit_legacy_value_kept(self):
        cfg = autonomy_config.defaults()
        cfg["classifier"]["color_veto_estimator"] = "hsv_rangos"
        self.assertEqual(autonomy_config.validate(cfg)["classifier"]["color_veto_estimator"],
                         "hsv_rangos")

    def test_invalid_value_rejected(self):
        for bad in ("lab", "", None, 1, ["lab_seg_kmeans"]):
            cfg = autonomy_config.defaults()
            cfg["classifier"]["color_veto_estimator"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                autonomy_config.validate(cfg)

    def test_load_file_without_key_does_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = autonomy_config.defaults()
            del cfg["classifier"]["color_veto_estimator"]
            path = Path(tmp) / "autonomy.local.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            loaded = autonomy_config.load(path)
            self.assertEqual(loaded["classifier"]["color_veto_estimator"], "lab_seg_kmeans")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cfg)


if __name__ == "__main__":
    unittest.main()
