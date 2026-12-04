"""Pruebas de vision.enabled_colors (M14 Etapa 1)."""

import copy
import time
import unittest
import cv2
import numpy as np

from app.config import defaults, validate
from app.models import Frame
from app import vision_config
from ai.perception import Perception
from tests.vision_fixtures import scene


def _frame(image=None, identity=1, generation="enabled_colors_fixture"):
    return Frame(
        identity,
        time.monotonic(),
        scene() if image is None else image,
        12,
        generation,
        "fixture_prueba",
    )


class EnabledColorsConfigTests(unittest.TestCase):
    def test_default_enables_all_three_colors(self):
        cfg = defaults()
        self.assertEqual(cfg["vision"]["enabled_colors"], ["rojo", "verde", "azul"])
        validated = validate(cfg)
        self.assertEqual(validated["vision"]["enabled_colors"], ["rojo", "verde", "azul"])

    def test_valid_subsets_accepted(self):
        for subset in (["rojo"], ["verde"], ["azul"], ["rojo", "verde"], ["azul", "rojo"]):
            cfg = defaults()
            cfg["vision"]["enabled_colors"] = list(subset)
            out = validate(cfg)
            self.assertEqual(out["vision"]["enabled_colors"], subset)

    def test_invalid_values_rejected(self):
        bad_values = [
            [],
            ["amarillo"],
            ["rojo", "rojo"],
            "rojo",
            None,
            [1],
            ["rojo", "verde", "azul", "extra"],
        ]
        for bad in bad_values:
            cfg = defaults()
            cfg["vision"]["enabled_colors"] = bad
            with self.assertRaises(ValueError, msg=f"Debió rechazar {bad!r}"):
                validate(cfg)

    def test_migrate_schema3_without_enabled_colors(self):
        cfg = defaults()
        del cfg["vision"]["enabled_colors"]
        raw_before = copy.deepcopy(cfg)
        migrated = validate(cfg)
        self.assertEqual(migrated["schema_version"], 3)
        self.assertEqual(migrated["vision"]["enabled_colors"], ["rojo", "verde", "azul"])
        # No muta la entrada
        self.assertEqual(cfg, raw_before)

    def test_migrate_schema3_broken_config_still_rejected(self):
        cfg = defaults()
        del cfg["vision"]["enabled_colors"]
        del cfg["vision"]["rotation"]
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_migrate_schema2_includes_enabled_colors(self):
        cfg = defaults()
        cfg["schema_version"] = 2
        for k in (
            "interval_meta",
            "search_roi",
            "filters",
            "tracking",
            "profile_name",
            "enabled_colors",
        ):
            del cfg["vision"][k]
        for k in ("search", "discarded", "regions"):
            del cfg["vision"]["overlays"][k]
        migrated = validate(cfg)
        self.assertEqual(migrated["schema_version"], 3)
        self.assertEqual(migrated["vision"]["enabled_colors"], ["rojo", "verde", "azul"])


class EnabledColorsPerceptionTests(unittest.TestCase):
    def test_red_only_eliminates_blue_and_green_completely(self):
        v = defaults()["vision"]
        v["enabled_colors"] = ["rojo"]
        r = Perception(v).process(_frame())
        self.assertEqual(cv2.countNonZero(r.masks["verde"]), 0)
        self.assertEqual(cv2.countNonZero(r.masks["azul"]), 0)
        self.assertGreater(cv2.countNonZero(r.masks["rojo"]), 0)
        np.testing.assert_array_equal(r.masks["combinada"], r.masks["rojo"])
        self.assertEqual([o.color for o in r.observation.objects], ["rojo"])
        self.assertTrue(all(o.color == "rojo" for o in r.regions))
        self.assertTrue(all(o.color == "rojo" for o in r.rejected))
        self.assertIsNotNone(r.observation.target)
        self.assertEqual(r.observation.target.color, "rojo")

    def test_dark_bluish_background_produces_zero_candidates_with_red_only(self):
        # Región azulada oscura (~35 % del cuadro) que dispara falsos positivos azules con HSV por defecto
        hsv = np.full((240, 320, 3), (0, 10, 40), dtype=np.uint8)
        hsv[30:190, 40:240] = (112, 110, 85)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        v_all = defaults()["vision"]
        r_all = Perception(v_all).process(_frame(bgr))
        self.assertTrue(any(o.color == "azul" for o in r_all.observation.objects))

        v_red = defaults()["vision"]
        v_red["enabled_colors"] = ["rojo"]
        r_red = Perception(v_red).process(_frame(bgr))
        self.assertEqual(r_red.observation.objects, ())
        self.assertEqual(r_red.regions, ())
        self.assertIsNone(r_red.observation.target)
        self.assertEqual(cv2.countNonZero(r_red.masks["azul"]), 0)
        self.assertEqual(cv2.countNonZero(r_red.masks["combinada"]), 0)

    def test_single_green_and_single_blue_subsets(self):
        for col in ("verde", "azul"):
            v = defaults()["vision"]
            v["enabled_colors"] = [col]
            r = Perception(v).process(_frame())
            self.assertEqual([o.color for o in r.observation.objects], [col])
            for other in ("rojo", "verde", "azul"):
                if other != col:
                    self.assertEqual(cv2.countNonZero(r.masks[other]), 0)


class EnabledColorsUITests(unittest.TestCase):
    def test_config_tab_sync_and_apply_enabled_colors(self):
        import tkinter as tk
        from ui.tabs.configuracion import ConfigTab

        class FakeCamera:
            def snapshot(self):
                return {"fresh": False, "frame": None}

        class FakeApp:
            def __init__(self):
                self.config = defaults()
                self.camera = FakeCamera()
                self.applied_vision = None

            def update_vision(self, profile):
                self.applied_vision = copy.deepcopy(profile)
                self.config["vision"] = copy.deepcopy(profile)

            def job(self, fn):
                return False

            def export_logs(self):
                pass

        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"Tk no disponible: {exc}")

        tab = None
        vp = None
        try:
            app = FakeApp()
            tab = ConfigTab(root, app, lambda fn: fn())
            vp = tab.vision_panel
            self.assertTrue(vp.enabled_color_vars["rojo"].get())
            self.assertTrue(vp.enabled_color_vars["verde"].get())
            self.assertTrue(vp.enabled_color_vars["azul"].get())

            vp.enabled_color_vars["verde"].set(False)
            vp.enabled_color_vars["azul"].set(False)
            read_cfg = tab.read()
            self.assertEqual(read_cfg["vision"]["enabled_colors"], ["rojo"])

            vp.apply_enabled_colors()
            self.assertIsNotNone(app.applied_vision)
            self.assertEqual(app.applied_vision["enabled_colors"], ["rojo"])

            # Desmarcar todos los colores falla validación
            vp.enabled_color_vars["rojo"].set(False)
            with self.assertRaises(ValueError):
                vp.read_enabled_colors()
        finally:
            if tab is not None:
                tab.destroy()
            vp = None
            tab = None
            root.destroy()
            root = None
            import gc
            gc.collect()


if __name__ == "__main__":
    unittest.main()
