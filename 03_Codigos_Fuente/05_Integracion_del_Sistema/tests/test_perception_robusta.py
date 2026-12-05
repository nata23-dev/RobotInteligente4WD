"""Pruebas de PerceptionRobusta, filtros de rechazo (§2.3), crop_refine (§2.4) y paridad (M14 Etapa 2)."""

import copy
from pathlib import Path
import time
import unittest
import cv2
import numpy as np

from app.config import defaults, validate
from app.models import Frame
from ai.perception import Perception, PerceptionRobusta, RobustDetectorParams, create_perception
from training.data import locate
from tests.vision_fixtures import scene


def _frame(image, identity=1, generation="robusta_fixture"):
    return Frame(
        identity,
        time.monotonic(),
        image,
        12,
        generation,
        "fixture_prueba",
    )


def _synth_figure_scene(
    bg_bgr=(195, 195, 195),
    figures=(),
    size=(480, 640),
    tint=(1.0, 1.0, 1.0),
    specular_spots=(),
):
    """Genera escena sintética BGR con figuras rectangulares y opcional tinte/reflejos."""
    h, w = size
    img = np.full((h, w, 3), bg_bgr, dtype=np.float32)
    for (x0, y0, x1, y1, bgr) in figures:
        img[y0:y1, x0:x1] = bgr
    for (cx, cy, r) in specular_spots:
        cv2.circle(img, (cx, cy), r, (252.0, 252.0, 252.0), -1)
    img[:, :, 0] *= tint[0]
    img[:, :, 1] *= tint[1]
    img[:, :, 2] *= tint[2]
    return np.clip(img, 0, 255).astype(np.uint8)


class ConfigDetectorAndFiltersTests(unittest.TestCase):
    def test_defaults_keep_hsv_rangos_and_flags_disabled(self):
        cfg = defaults()
        v = cfg["vision"]
        self.assertEqual(v["detector"], "hsv_rangos")
        self.assertFalse(v["reject"]["enabled"])
        self.assertFalse(v["crop_refine"]["enabled"])
        self.assertIsInstance(create_perception(v), Perception)
        self.assertNotIsInstance(create_perception(v), PerceptionRobusta)

    def test_detector_validation(self):
        cfg = defaults()
        cfg["vision"]["detector"] = "robusto"
        out = validate(cfg)
        self.assertIsInstance(create_perception(out["vision"]), PerceptionRobusta)

        cfg["vision"]["detector"] = "desconocido"
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_reject_and_crop_refine_validation(self):
        cfg = defaults()
        cfg["vision"]["reject"]["enabled"] = True
        cfg["vision"]["reject"]["min_delta_e"] = 18.5
        cfg["vision"]["crop_refine"]["enabled"] = True
        cfg["vision"]["crop_refine"]["pad_ratio"] = 0.1
        validate(cfg)

        bad = copy.deepcopy(cfg)
        bad["vision"]["reject"]["min_delta_e"] = -1.0
        with self.assertRaises(ValueError):
            validate(bad)

        bad2 = copy.deepcopy(cfg)
        bad2["vision"]["crop_refine"]["pad_ratio"] = 0.9
        with self.assertRaises(ValueError):
            validate(bad2)

    def test_migrate_schema3_without_m14_keys(self):
        cfg = defaults()
        for k in ("enabled_colors", "detector", "reject", "crop_refine"):
            del cfg["vision"][k]
        out = validate(cfg)
        self.assertEqual(out["vision"]["detector"], "hsv_rangos")
        self.assertFalse(out["vision"]["reject"]["enabled"])
        self.assertFalse(out["vision"]["crop_refine"]["enabled"])


class PerceptionRobustaFixturesTests(unittest.TestCase):
    def _robusto(self, **overrides):
        v = defaults()["vision"]
        v["detector"] = "robusto"
        v.update(overrides)
        return PerceptionRobusta(v)

    def test_single_figures_normal_low_and_cold_light(self):
        # Rojo, verde y azul bajo luz normal, luz baja y luz fría (tinte azulado)
        colors_bgr = {
            "rojo": (35, 35, 210),
            "verde": (55, 175, 50),
            "azul": (210, 105, 35),
        }
        lightings = {
            "normal": (1.0, 1.0, 1.0),
            "baja": (0.48, 0.48, 0.48),
            "fria": (1.15, 1.0, 0.85),
        }
        for cname, bgr in colors_bgr.items():
            for lname, tint in lightings.items():
                img = _synth_figure_scene(
                    bg_bgr=(180, 180, 180),
                    figures=[(220, 150, 380, 310, bgr)],
                    tint=tint,
                )
                r = self._robusto().process(_frame(img))
                valid = [o for o in r.observation.objects if o.valid]
                self.assertEqual(
                    len(valid),
                    1,
                    f"Esperaba 1 candidato para {cname} en luz {lname}, obtuve {valid} (rechazados={r.rejected})",
                )
                self.assertEqual(valid[0].color, cname, f"{cname} en luz {lname}")
                self.assertGreater(cv2.countNonZero(r.masks[cname]), 0)

    def test_multiple_figures_and_aruco_contract(self):
        r = self._robusto().process(_frame(scene()))
        self.assertEqual({o.color for o in r.observation.objects}, {"rojo", "verde", "azul"})
        self.assertEqual({m.id for m in r.observation.markers}, {0, 1, 2})
        self.assertIsNotNone(r.observation.target)
        self.assertFalse(np.array_equal(r.overlay, r.normalized))

    def test_enabled_colors_in_robusto(self):
        r = self._robusto(enabled_colors=["rojo"]).process(_frame(scene()))
        self.assertEqual([o.color for o in r.observation.objects], ["rojo"])
        self.assertEqual(cv2.countNonZero(r.masks["verde"]), 0)
        self.assertEqual(cv2.countNonZero(r.masks["azul"]), 0)
        self.assertTrue(all(o.color == "rojo" for o in r.regions))

    def test_negative_scenes_light_wall_reflective_floor_empty(self):
        light_wall = _synth_figure_scene(bg_bgr=(220, 222, 225))
        reflective_floor = _synth_figure_scene(
            bg_bgr=(115, 118, 120),
            specular_spots=[(180, 200, 35), (420, 260, 45)],
        )
        empty_dark = _synth_figure_scene(bg_bgr=(35, 35, 35))
        for name, img in (
            ("pared_clara", light_wall),
            ("piso_reflejos", reflective_floor),
            ("vacio_oscuro", empty_dark),
        ):
            r = self._robusto().process(_frame(img))
            self.assertEqual(
                r.observation.objects,
                (),
                f"Falso positivo en {name}: {r.observation.objects}",
            )

    def test_dark_bluish_background_rejected_by_sv_and_contrast(self):
        # Fondo oscuro con gran mancha azulada tenue (S=88, V=62)
        hsv = np.full((320, 420, 3), (110, 45, 52), dtype=np.uint8)
        hsv[60:240, 80:320] = (112, 88, 62)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Sin filtros: hsv_rangos produce candidato azul falso
        v_old = defaults()["vision"]
        r_old = Perception(v_old).process(_frame(img))
        self.assertTrue(any(o.color == "azul" for o in r_old.observation.objects))

        # Con piso S/V activado: se rechaza con motivo trazable
        v_sv = copy.deepcopy(v_old)
        v_sv["reject"]["enabled"] = True
        v_sv["reject"]["sv_floor_enabled"] = True
        r_sv = Perception(v_sv).process(_frame(img))
        self.assertEqual(r_sv.observation.objects, ())
        self.assertTrue(any("Piso S/V" in o.reason for o in r_sv.rejected))

        # Con contraste local activado: se rechaza por bajo ΔE
        v_lc = copy.deepcopy(v_old)
        v_lc["reject"]["enabled"] = True
        v_lc["reject"]["local_contrast_enabled"] = True
        v_lc["reject"]["min_delta_e"] = 18.0
        r_lc = Perception(v_lc).process(_frame(img))
        self.assertEqual(r_lc.observation.objects, ())
        self.assertTrue(any("Contraste local" in o.reason for o in r_lc.rejected))


class RejectFiltersAblationTests(unittest.TestCase):
    def test_border_and_oversize_rejection(self):
        # Figura roja tocando el borde izquierdo
        img = _synth_figure_scene(figures=[(0, 120, 120, 260, (30, 30, 220))])
        v = defaults()["vision"]
        v["reject"]["enabled"] = True
        v["reject"]["border_or_oversize_enabled"] = True
        for det in ("hsv_rangos", "robusto"):
            v["detector"] = det
            r = create_perception(v).process(_frame(img))
            self.assertEqual(r.observation.objects, (), det)
            self.assertTrue(any("Contacto con borde" in o.reason for o in r.rejected), det)

    def test_exclude_roi_rejects_robot_claw_zone(self):
        # Figura roja en la franja inferior (zona excluida [0, 0.80, 1.0, 0.20])
        img = _synth_figure_scene(figures=[(260, 400, 380, 470, (30, 30, 220))])
        v = defaults()["vision"]
        v["reject"]["enabled"] = True
        v["reject"]["exclude_roi_enabled"] = True
        v["reject"]["exclude_roi"] = [0.0, 0.80, 1.0, 0.20]

        r_hsv = Perception(v).process(_frame(img))
        self.assertEqual(r_hsv.observation.objects, ())
        self.assertTrue(any("Zona excluida" in o.reason for o in r_hsv.rejected))

        v["detector"] = "robusto"
        r_rob = PerceptionRobusta(v).process(_frame(img))
        self.assertEqual(r_rob.observation.objects, ())

    def test_temporal_blue_requires_more_frames_without_affecting_red(self):
        img = scene()
        v = defaults()["vision"]
        v["reject"]["enabled"] = True
        v["reject"]["temporal_blue_enabled"] = True
        v["reject"]["blue_confirm_frames"] = 3
        p = Perception(v)

        r1 = p.process(_frame(img, identity=1))
        red1 = next(o for o in r1.observation.objects if o.color == "rojo")
        blue1 = next(o for o in r1.observation.objects if o.color == "azul")
        self.assertTrue(red1.confirmed)
        self.assertFalse(blue1.confirmed)

        r2 = p.process(_frame(img, identity=2))
        blue2 = next(o for o in r2.observation.objects if o.color == "azul")
        self.assertFalse(blue2.confirmed)

        r3 = p.process(_frame(img, identity=3))
        blue3 = next(o for o in r3.observation.objects if o.color == "azul")
        self.assertTrue(blue3.confirmed)


class CropRefineAndLocateTests(unittest.TestCase):
    def test_crop_refine_expands_fragmented_figure(self):
        # Figura roja dividida en dos franjas cercanas (simulando sombra/reflejo)
        img = _synth_figure_scene(
            figures=[
                (200, 160, 270, 280, (30, 30, 220)),
                (278, 160, 340, 280, (30, 30, 220)),
            ]
        )
        v_off = defaults()["vision"]
        r_off = Perception(v_off).process(_frame(img))
        self.assertEqual(len(r_off.observation.objects), 2)

        v_on = copy.deepcopy(v_off)
        v_on["crop_refine"]["enabled"] = True
        v_on["crop_refine"]["pad_ratio"] = 0.05
        v_on["crop_refine"]["expand_connected"] = True
        r_on = Perception(v_on).process(_frame(img))
        widths = [o.box[2] for o in r_on.observation.objects]
        self.assertTrue(any(w >= 140 for w in widths), f"Esperaba caja fusionada >=140 px, obtuve {widths}")

    def test_locate_optional_detector_parameter(self):
        img = _synth_figure_scene(figures=[(220, 150, 360, 290, (55, 175, 50))])
        _, boxes_def, _ = locate(img, {}, "cubo", "verde")
        _, boxes_rob, _ = locate(img, {}, "cubo", "verde", detector="robusto")
        self.assertEqual(len(boxes_def), 1)
        self.assertEqual(len(boxes_rob), 1)


class OldDetectorParityTests(unittest.TestCase):
    def test_parity_on_fixture_and_real_dataset_sample(self):
        v = defaults()["vision"]
        f = _frame(scene())
        r1 = Perception(v).process(f)
        r2 = create_perception(v).process(f)
        self.assertEqual(r1.observation.objects, r2.observation.objects)
        self.assertEqual(r1.rejected, r2.rejected)
        self.assertEqual(r1.regions, r2.regions)
        for k in ("rojo", "verde", "azul", "combinada"):
            np.testing.assert_array_equal(r1.masks[k], r2.masks[k])

        # Muestra del dataset real (solo lectura) si está disponible
        ds = Path(r"C:\RobotInteligente4WD_wt\Datos\dataset\images\originals")
        if ds.is_dir():
            sample_imgs = sorted(ds.rglob("*.jpg"))[:5]
            for pth in sample_imgs:
                img = cv2.imdecode(np.frombuffer(pth.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                fr = _frame(img)
                a = Perception(v).process(fr)
                b = create_perception(v).process(fr)
                self.assertEqual(a.observation.objects, b.observation.objects)
                self.assertEqual(a.rejected, b.rejected)
                np.testing.assert_array_equal(a.masks["combinada"], b.masks["combinada"])


class FlagCombinationsSafetyAndContractTests(unittest.TestCase):
    def test_observation_contract_and_freshness_across_flag_combinations(self):
        from dataclasses import MISSING, fields
        from app.models import Observation
        from ai.vision import VisionWorker
        from hardware.camera import Camera
        from tests.test_dispatcher import until

        # Observation no agrega campos obligatorios nuevos
        required_obs_fields = [
            f.name for f in fields(Observation) if f.default is MISSING and f.default_factory is MISSING
        ]
        self.assertEqual(required_obs_fields, [])

        combos = [
            ("hsv_rangos", ["rojo", "verde", "azul"], False, False),
            ("hsv_rangos", ["rojo"], False, False),
            ("hsv_rangos", ["rojo"], True, True),
            ("robusto", ["rojo", "verde", "azul"], False, False),
            ("robusto", ["rojo"], True, False),
            ("robusto", ["rojo", "verde", "azul"], True, True),
        ]
        for det, cols, rej_on, ref_on in combos:
            cfg = defaults()
            cfg["vision"]["detector"] = det
            cfg["vision"]["enabled_colors"] = list(cols)
            cfg["vision"]["reject"]["enabled"] = rej_on
            cfg["vision"]["reject"]["sv_floor_enabled"] = rej_on
            cfg["vision"]["reject"]["border_or_oversize_enabled"] = rej_on
            cfg["vision"]["crop_refine"]["enabled"] = ref_on
            validate(cfg)

            cam = Camera(cfg)
            worker = VisionWorker(cam, cfg)
            cam.latest = _frame(scene(), identity=1, generation="gen_a")
            worker.start()
            try:
                until(lambda: worker.snapshot()["result"] is not None)
                res = worker.snapshot()["result"]
                self.assertEqual(res.observation.generation, "gen_a")
                self.assertTrue(all(o.color in cols for o in res.observation.objects))
                # Cuadro caducado -> snapshot descarta resultado (frescura intacta)
                cam.latest = Frame(
                    2, time.monotonic() - 5.0, scene(), 0, "gen_a", "fixture_prueba"
                )
                self.assertIsNone(worker.snapshot()["result"])
                # Cambio de generación -> reinicia tracker limpiamente
                cam.latest = _frame(scene(), identity=3, generation="gen_b")
                until(
                    lambda: worker.snapshot()["result"] is not None
                    and worker.snapshot()["result"].observation.generation == "gen_b"
                )
            finally:
                worker.stop()
            self.assertFalse(worker.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
