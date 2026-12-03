"""Pruebas unitarias e integración sintética para M8 (ai/color_robusto.py y auditoría HSV).

Todas las imágenes son SINTÉTICAS generadas en memoria o en directorios temporales;
nunca se toca ni se escribe sobre el dataset real del repositorio.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from ai import color_check as CC
from ai import color_robusto as CR
from app.config import defaults as app_defaults
from app.contracts import COLORS
from app.models import Frame
from app.vision_config import defaults as vision_defaults
import time
from dataset.capture import DatasetCapture
from dataset.labels import SUSPECT_COLUMNS, read_suspects
from dataset.tools import set_review
from scripts.audit_hsv_dataset import run_audit
from scripts.calibrar_hsv_dataset import run_calibration


def _solid_hsv_bgr(h: int, s: int, v: int, size=(80, 80)) -> np.ndarray:
    hsv = np.full((size[0], size[1], 3), (h, s, v), dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _figure_on_background(
    fig_hsv: tuple[int, int, int],
    bg_hsv: tuple[int, int, int] = (105, 50, 140),
    size=(90, 90),
    border: int = 16,
) -> np.ndarray:
    """Genera un recorte sintético con figura centrada y fondo coloreado/frío."""
    hsv = np.full((size[0], size[1], 3), bg_hsv, dtype=np.uint8)
    hsv[border : size[0] - border, border : size[1] - border] = fig_hsv
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _dir_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel = p.relative_to(root).as_posix()
        h.update(f"{rel}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode("utf-8"))
    return h.hexdigest()


class CircularStatsTest(unittest.TestCase):
    def test_red_crossing_zero_179(self):
        # Tono rojo cruzando 0/179: la media lineal daría ~90 (azul/cian), la circular ~0/179.
        hues = np.array([178, 179, 0, 1, 2, 177], dtype=np.float64)
        mean, r = CR.circular_weighted_mean(hues, period=180.0)
        self.assertGreater(r, 0.95)
        self.assertLess(CR.circular_distance(mean, 179.5, 180.0), 1.5)
        med, p_lo, p_hi, iqr = CR.circular_median_and_percentiles(hues, period=180.0)
        self.assertLess(CR.circular_distance(med, 179.5, 180.0), 1.5)
        self.assertLess(p_hi - p_lo, 6.0)
        self.assertLess(iqr, 5.0)

    def test_weighted_circular_mean_prefers_high_saturation(self):
        hues = np.array([178, 179, 100], dtype=np.float64)
        weights = np.array([200, 200, 10], dtype=np.float64)
        mean, _ = CR.circular_weighted_mean(hues, weights=weights, period=180.0)
        self.assertLess(CR.circular_distance(mean, 178.5, 180.0), 3.0)


class RobustEstimatorSyntheticTest(unittest.TestCase):
    def setUp(self):
        self.cal = CR.default_prior_calibration()

    def test_rgb_colors_under_varied_lighting_and_cool_background(self):
        cases = [
            # Rojo cálido (H=3), rojo cruzando 0/179 (H=178), rojo luz fría (H=165) sobre fondo azulado
            ("rojo", _figure_on_background((3, 190, 160), bg_hsv=(105, 65, 150))),
            ("rojo", _figure_on_background((178, 180, 140), bg_hsv=(105, 65, 150))),
            ("rojo", _figure_on_background((165, 140, 120), bg_hsv=(105, 70, 140))),
            # Verde neutro y verde con luz fría
            ("verde", _figure_on_background((60, 180, 150), bg_hsv=(0, 10, 170))),
            ("verde", _figure_on_background((82, 140, 120), bg_hsv=(105, 55, 145))),
            # Azul oscuro y azul claro
            ("azul", _figure_on_background((110, 180, 150), bg_hsv=(0, 10, 170))),
            ("azul", _figure_on_background((104, 140, 190), bg_hsv=(0, 10, 200))),
        ]
        cfg = CR.RobustColorConfig(space="lab", seg_mode="lab_kmeans")
        for expected, crop in cases:
            with self.subTest(expected=expected):
                res = CR.estimate_color(crop, calibration=self.cal, config=cfg)
                self.assertEqual(res.color, expected, msg=res.reason)
                self.assertIsNone(res.abstention_reason)
                self.assertGreater(res.margin, cfg.min_margin)
                self.assertGreater(res.valid_fraction, 0.0)

    def test_red_split_crossing_0_179_in_single_crop(self):
        hsv = np.full((60, 60, 3), (179, 190, 170), dtype=np.uint8)
        hsv[:30, :, 0] = 1
        crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        for space in CR.SPACES:
            res = CR.estimate_color(
                crop, calibration=self.cal, config=CR.RobustColorConfig(space=space)
            )
            self.assertEqual(res.color, "rojo", msg=f"{space}: {res.reason}")
            self.assertLess(CR.circular_distance(res.hue_median, 0.0, 180.0), 3.0)

    def test_abstains_on_low_saturation_overexposed_dark_and_empty(self):
        low_sat = _solid_hsv_bgr(10, 15, 140)
        overexposed = _solid_hsv_bgr(10, 20, 252)
        dark = _solid_hsv_bgr(10, 180, 10)
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        for name, crop in (
            ("baja_saturacion", low_sat),
            ("sobreexpuesto", overexposed),
            ("muy_oscuro", dark),
            ("vacio", empty),
        ):
            with self.subTest(case=name):
                res = CR.estimate_color(crop, calibration=self.cal)
                self.assertIsNone(res.color)
                self.assertEqual(res.abstention_reason, "pocos píxeles válidos")

    def test_abstains_on_ambiguous_hue_between_green_and_blue(self):
        # 1) Punto medio exacto en CIELAB entre prototipo verde (155°) y azul (255°) -> 205°
        angle = np.deg2rad(205.0)
        lab = np.zeros((60, 60, 3), dtype=np.uint8)
        lab[:, :, 0] = 150
        lab[:, :, 1] = int(round(128 + 25 * np.cos(angle)))
        lab[:, :, 2] = int(round(128 + 25 * np.sin(angle)))
        mid_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        res_mid = CR.estimate_color(
            mid_bgr,
            calibration=self.cal,
            config=CR.RobustColorConfig(space="lab", seg_mode="none"),
        )
        self.assertIsNone(res_mid.color, msg=res_mid.reason)
        self.assertEqual(res_mid.abstention_reason, "ambiguo")

        # 2) Naranja-amarillo (Lab 82°) alejado de rojo (10°), verde (155°) y azul (255°) -> ambiguo
        angle_far = np.deg2rad(82.0)
        lab_far = np.zeros((60, 60, 3), dtype=np.uint8)
        lab_far[:, :, 0] = 170
        lab_far[:, :, 1] = int(round(128 + 30 * np.cos(angle_far)))
        lab_far[:, :, 2] = int(round(128 + 30 * np.sin(angle_far)))
        far_bgr = cv2.cvtColor(lab_far, cv2.COLOR_LAB2BGR)
        res_y = CR.estimate_color(
            far_bgr,
            calibration=self.cal,
            config=CR.RobustColorConfig(space="lab", seg_mode="none"),
        )
        self.assertIsNone(res_y.color, msg=res_y.reason)
        self.assertEqual(res_y.abstention_reason, "ambiguo")

    def test_lighting_shift_changes_hue_and_scores_as_expected(self):
        # Al enfriar fuertemente la luz (subir B y bajar R) sobre un parche verde,
        # el ángulo Lab se desplaza hacia azul y el puntaje relativo cambia de forma coherente.
        neutral = _solid_hsv_bgr(70, 160, 150)
        cooled = neutral.astype(np.float32)
        cooled[:, :, 0] = np.clip(cooled[:, :, 0] * 1.6 + 25.0, 0, 255)  # más azul
        cooled[:, :, 2] = np.clip(cooled[:, :, 2] * 0.65, 0, 255)  # menos rojo
        cooled_u8 = cooled.astype(np.uint8)
        cfg = CR.RobustColorConfig(space="lab", seg_mode="none")
        r_neutral = CR.estimate_color(neutral, calibration=self.cal, config=cfg)
        r_cool = CR.estimate_color(cooled_u8, calibration=self.cal, config=cfg)
        self.assertIsNotNone(r_neutral.lab_angle)
        self.assertIsNotNone(r_cool.lab_angle)
        # El ángulo Lab debe moverse hacia la región azul (~255°)
        self.assertGreater(r_cool.lab_angle, r_neutral.lab_angle)
        self.assertGreater(r_cool.scores["azul"], r_neutral.scores["azul"])

    def test_white_balance_and_clahe_only_v_preserves_hs_shape(self):
        crop = _figure_on_background((60, 160, 90))
        for wb in CR.WB_MODES:
            out = CR.apply_white_balance(crop, mode=wb)
            self.assertEqual(out.shape, crop.shape)
            self.assertEqual(out.dtype, np.uint8)
        before_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        after = CR.apply_clahe_v(crop)
        after_hsv = cv2.cvtColor(after, cv2.COLOR_BGR2HSV)
        # CLAHE solo toca V; el tono mediano en la figura se mantiene prácticamente igual.
        h_before = float(np.median(before_hsv[20:70, 20:70, 0]))
        h_after = float(np.median(after_hsv[20:70, 20:70, 0]))
        self.assertLessEqual(CR.circular_distance(h_before, h_after, 180.0), 2.0)

    def test_fit_calibration_and_overlap_report(self):
        crops = {
            "rojo": [_figure_on_background((178, 180, 160)), _figure_on_background((2, 170, 150))],
            "verde": [_figure_on_background((82, 160, 140)), _figure_on_background((85, 150, 130))],
            "azul": [_figure_on_background((104, 150, 170)), _figure_on_background((108, 160, 160))],
        }
        cal = CR.fit_calibration(crops, seg_mode="lab_kmeans")
        # Rojo debe generar 2 intervalos al cruzar 0/179
        self.assertEqual(len(cal.prototypes["rojo"].hsv_ranges), 2)
        rep = CR.overlap_report(cal)
        self.assertFalse(rep["has_overlap"])
        self.assertGreater(rep["verde_azul"]["center_distance_lab_deg"], 40.0)
        # Round-trip JSON
        restored = CR.ColorCalibration.from_jsonable(cal.to_jsonable())
        self.assertEqual(restored.to_jsonable(), cal.to_jsonable())


class ColorCheckCompatibilityTest(unittest.TestCase):
    def test_default_api_and_veto_unchanged(self):
        self.assertEqual(dict(CC.DEFAULT_VETO), {"rojo": True, "verde": False, "azul": False})
        self.assertEqual(CC.DEFAULT_MIN_FRACTION, 0.10)
        self.assertEqual(CC.DEFAULT_AMBIGUITY, 0.5)
        cfg = vision_defaults()
        policy = CC.ColorVetoPolicy()
        red_crop = _solid_hsv_bgr(3, 200, 180)
        fr = CC.hsv_fractions(red_crop, cfg)
        self.assertGreater(fr["rojo"], 0.9)
        col, _ = CC.hsv_opinion(fr)
        self.assertEqual(col, "rojo")
        chk = CC.crop_check(red_crop, "rojo", cfg, policy)
        self.assertEqual(chk.agreement, "coincide")
        self.assertFalse(chk.vetoed)

    def test_opt_in_estimator_in_crop_check(self):
        cfg = vision_defaults()
        policy = CC.ColorVetoPolicy()
        # Rojo desplazado a H=162 sobre fondo azulado: el HSV base falla, el robusto acierta.
        cool_red = _figure_on_background((162, 160, 140), bg_hsv=(105, 120, 160), border=26)
        base_chk = CC.crop_check(cool_red, "rojo", cfg, policy)
        self.assertNotEqual(base_chk.hsv_color, "rojo")

        est = CR.make_color_check_estimator(
            calibration=CR.default_prior_calibration(),
            config=CR.RobustColorConfig(space="lab", seg_mode="lab_kmeans"),
        )
        rob_chk = CC.crop_check(cool_red, "rojo", cfg, policy, estimator=est)
        self.assertEqual(rob_chk.hsv_color, "rojo")
        self.assertEqual(rob_chk.agreement, "coincide")
        self.assertFalse(rob_chk.vetoed)

        with self.assertRaises(TypeError):
            CC.crop_check(cool_red, "rojo", cfg, policy, estimator="no_invocable")


class AuditReadOnlyAndSuspectsCsvTest(unittest.TestCase):
    def _build_temp_dataset(self, root: Path) -> None:
        cap = DatasetCapture(root)
        cfg = app_defaults()
        specs = [
            # Sesiones 1 y 2 con figuras válidas + una discrepancia deliberada (rojo con fondo azulado)
            ("sesion_01", "cubo", "rojo", (3, 200, 180)),
            ("sesion_01", "cubo", "rojo", (4, 195, 175)),
            ("sesion_01", "cilindro", "verde", (60, 190, 170)),
            ("sesion_01", "cilindro", "verde", (62, 185, 165)),
            ("sesion_01", "prisma_triangular", "azul", (110, 190, 170)),
            ("sesion_02", "cubo", "rojo", (155, 180, 150)),  # rojo desplazado (captura wide_red, HSV base discrepa)
            ("sesion_02", "cilindro", "verde", (58, 190, 170)),
            ("sesion_02", "prisma_triangular", "azul", (112, 190, 170)),
            ("sesion_10", "cubo", "rojo", (2, 200, 180)),
            ("sesion_10", "cilindro", "verde", (60, 190, 170)),
            ("sesion_10", "prisma_triangular", "azul", (110, 190, 170)),
        ]
        for idx, (sess, shape, color, fig_hsv) in enumerate(specs, 1):
            img = np.full((180, 240, 3), (180, 180, 180), dtype=np.uint8)
            patch = _solid_hsv_bgr(*fig_hsv, size=(70, 70))
            img[55:125, 85:155] = patch
            frame = Frame(idx, time.monotonic(), img, 0.0, "synthetic", "camara_real")
            _, rec = cap.save_record(frame, shape, color, sess, cfg)
            set_review(root, rec["original"], "aceptada")

    def test_audit_and_calibration_do_not_modify_dataset_and_pass_read_suspects(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_root = tmp_path / "dataset"
            out_audit = tmp_path / "out_audit"
            out_cal = tmp_path / "out_cal"
            self._build_temp_dataset(ds_root)
            before_hash = _dir_hash(ds_root)

            # Debe rechazar escribir dentro del dataset
            with self.assertRaises(ValueError):
                run_audit(ds_root, ds_root / "sub", make_contact_sheets=False)

            # Auditoría base
            summary = run_audit(ds_root, out_audit, make_contact_sheets=True)
            after_audit_hash = _dir_hash(ds_root)
            self.assertEqual(before_hash, after_audit_hash)

            csv_path = out_audit / "sospechosas_hsv.csv"
            self.assertTrue(csv_path.is_file())
            header = tuple(csv_path.read_text(encoding="utf-8").splitlines()[0].split(","))
            self.assertEqual(header, SUSPECT_COLUMNS)
            self.assertEqual(summary["read_suspects"]["findings"], [])
            parsed = read_suspects(csv_path)
            self.assertEqual(parsed["findings"], ())
            self.assertTrue((out_audit / "hoja_contacto_top40.png").is_file())
            self.assertTrue((out_audit / "hoja_contacto_sesion10.png").is_file())

            # Calibración + histogramas
            report = run_calibration(ds_root, out_cal)
            after_cal_hash = _dir_hash(ds_root)
            self.assertEqual(before_hash, after_cal_hash)
            self.assertIn("selected_method", report)
            self.assertTrue((out_cal / "perfil_propuesto.json").is_file())
            self.assertTrue((out_cal / "histogramas_tono_hsv.png").is_file())


if __name__ == "__main__":
    unittest.main()
