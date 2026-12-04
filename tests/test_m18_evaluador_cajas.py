"""Pruebas automatizadas del evaluador de cajas con fixtures sintéticas (M18)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from scripts.evaluar_cajas_vs_anotaciones import (
    bootstrap_mean_ci,
    box_completeness,
    box_iou,
    evaluate_annotations,
    format_markdown,
    resolve_detector,
    touches_border,
    wilson_ci,
)
from tools.anotador_cajas.modelo import AnnotationStore
from tools.anotador_cajas.muestra import directory_sha256, write_manifest_atomic


class TestM18EvaluadorCajas(unittest.TestCase):
    def test_geometry_and_confidence_intervals(self):
        # Caja idéntica -> IoU = 1, completitud = 1
        b = (0.2, 0.2, 0.4, 0.4)
        self.assertAlmostEqual(box_iou(b, b), 1.0)
        self.assertAlmostEqual(box_completeness(b, b), 1.0)

        # Predicción cubre la mitad derecha de GT (mismo alto, mitad de ancho)
        half = (0.4, 0.2, 0.2, 0.4)
        self.assertAlmostEqual(box_iou(b, half), 0.5)
        self.assertAlmostEqual(box_completeness(b, half), 0.5)

        # Cajas disjuntas -> 0
        far = (0.8, 0.8, 0.1, 0.1)
        self.assertEqual(box_iou(b, far), 0.0)
        self.assertEqual(box_completeness(b, far), 0.0)

        # Borde
        self.assertTrue(touches_border((0.0, 0.3, 0.2, 0.2)))
        self.assertTrue(touches_border((0.7, 0.8, 0.3, 0.2)))
        self.assertFalse(touches_border((0.2, 0.2, 0.3, 0.3)))

        # Wilson CI y bootstrap CI
        w_lo, w_hi = wilson_ci(8, 10)
        self.assertLess(w_lo, 0.8)
        self.assertGreater(w_hi, 0.8)
        b_lo, b_hi = bootstrap_mean_ci([0.6, 0.7, 0.8, 0.9], seed=42)
        self.assertLessEqual(b_lo, 0.75)
        self.assertGreaterEqual(b_hi, 0.75)

    def test_evaluate_with_synthetic_boxes_and_perception(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "dataset"
            (ds / "images" / "cubo" / "sesion_01").mkdir(parents=True)
            (ds / "images" / "cilindro" / "sesion_11").mkdir(parents=True)
            (ds / "images" / "no_objetivo" / "sesion_01").mkdir(parents=True)

            # 1) Positivo rojo centrado (320x240) -> Perception debe detectarlo con IoU alto
            img_pos = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.rectangle(img_pos, (100, 70), (200, 170), (20, 20, 220), -1)  # BGR rojo vivo
            p1 = "images/cubo/sesion_01/pos_rojo.png"
            cv2.imwrite(str(ds / p1), img_pos)

            # 2) Positivo sin color detectable (gris) -> foto perdida (sin candidato)
            img_miss = np.full((240, 320, 3), 110, dtype=np.uint8)
            p2 = "images/cubo/sesion_01/pos_perdida.png"
            cv2.imwrite(str(ds / p2), img_miss)

            # 3) Positivo verde pegado al borde en sesion_11 (prueba externa)
            img_ext = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.rectangle(img_ext, (0, 60), (90, 160), (30, 200, 30), -1)  # BGR verde vivo en x=0
            p3 = "images/cilindro/sesion_11/ext_verde_borde.png"
            cv2.imwrite(str(ds / p3), img_ext)

            # 4) Negativo limpio (fondo gris) -> 0 falsos positivos
            img_neg_clean = np.full((240, 320, 3), 130, dtype=np.uint8)
            p4 = "images/no_objetivo/sesion_01/neg_limpio.png"
            cv2.imwrite(str(ds / p4), img_neg_clean)

            # 5) Negativo con mancha azul -> genera 1 recorte falso positivo en negativo
            img_neg_fp = np.full((240, 320, 3), 120, dtype=np.uint8)
            cv2.rectangle(img_neg_fp, (120, 80), (180, 140), (220, 40, 20), -1)  # BGR azul vivo
            p5 = "images/no_objetivo/sesion_01/neg_fp.png"
            cv2.imwrite(str(ds / p5), img_neg_fp)

            # 6) Foto marcada como dudosa -> se cuenta aparte y no entra en IoU ni negativos
            p6 = "images/cubo/sesion_01/dudosa.png"
            cv2.imwrite(str(ds / p6), img_pos)

            before_hash = directory_sha256(ds)

            manifest = {
                "schema_version": 1,
                "items": [
                    {
                        "id": p1,
                        "original": p1,
                        "original_sha256": "1" * 64,
                        "shape": "cubo",
                        "color": "rojo",
                        "session": "sesion_01",
                        "rol": "desarrollo",
                        "es_prueba_externa": False,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                    {
                        "id": p2,
                        "original": p2,
                        "original_sha256": "2" * 64,
                        "shape": "cubo",
                        "color": "rojo",
                        "session": "sesion_01",
                        "rol": "desarrollo",
                        "es_prueba_externa": False,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                    {
                        "id": p3,
                        "original": p3,
                        "original_sha256": "3" * 64,
                        "shape": "cilindro",
                        "color": "verde",
                        "session": "sesion_11",
                        "rol": "prueba_externa",
                        "es_prueba_externa": True,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                    {
                        "id": p4,
                        "original": p4,
                        "original_sha256": "4" * 64,
                        "shape": "no_objetivo",
                        "color": "sin_color",
                        "session": "sesion_01",
                        "rol": "desarrollo",
                        "es_prueba_externa": False,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                    {
                        "id": p5,
                        "original": p5,
                        "original_sha256": "5" * 64,
                        "shape": "no_objetivo",
                        "color": "azul",
                        "session": "sesion_01",
                        "rol": "desarrollo",
                        "es_prueba_externa": False,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                    {
                        "id": p6,
                        "original": p6,
                        "original_sha256": "6" * 64,
                        "shape": "cubo",
                        "color": "rojo",
                        "session": "sesion_01",
                        "rol": "desarrollo",
                        "es_prueba_externa": False,
                        "brightness_bin": "media_alta",
                        "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
                    },
                ],
            }
            manifest_path = root / "evidencias" / "muestra.json"
            write_manifest_atomic(manifest, manifest_path)

            ann_path = root / "evidencias" / "anotaciones.jsonl"
            store = AnnotationStore(ann_path, dataset_root=ds)
            store.put(
                manifest["items"][0],
                estado="caja",
                caja_norm=(100 / 320, 70 / 240, 100 / 320, 100 / 240),
                imagen_orientada_px=(320, 240),
            )
            store.put(
                manifest["items"][1],
                estado="caja",
                caja_norm=(0.3, 0.3, 0.3, 0.3),
                imagen_orientada_px=(320, 240),
            )
            store.put(
                manifest["items"][2],
                estado="caja",
                caja_norm=(0.0, 60 / 240, 90 / 320, 100 / 240),
                imagen_orientada_px=(320, 240),
            )
            store.put(manifest["items"][3], estado="sin_figura", caja_norm=None, imagen_orientada_px=(320, 240))
            store.put(manifest["items"][4], estado="sin_figura", caja_norm=None, imagen_orientada_px=(320, 240))
            store.put(manifest["items"][5], estado="dudosa", caja_norm=None, imagen_orientada_px=(320, 240))

            report = evaluate_annotations(
                ann_path,
                ds,
                manifest_path=manifest_path,
                detector_name="perception",
            )
            after_hash = directory_sha256(ds)
            self.assertEqual(before_hash, after_hash)

            # Desarrollo (sin sesion_11): 2 positivos (1 detectado con IoU > 0.9, 1 perdido), 2 negativos (1 FP), 1 dudosa
            dev = report["desarrollo"]["global"]
            self.assertEqual(dev["n_positivos"], 2)
            self.assertEqual(dev["positivos"]["detectadas"], 1)
            self.assertEqual(dev["positivos"]["perdidas"], 1)
            self.assertGreater(dev["positivos"]["iou_media_detectadas"], 0.90)
            self.assertGreater(dev["positivos"]["completitud_media_detectadas"], 0.90)
            self.assertEqual(dev["n_negativos"], 2)
            self.assertEqual(dev["negativos"]["fotos_con_falso_positivo"], 1)
            self.assertEqual(dev["negativos"]["recortes_totales_generados"], 1)
            self.assertEqual(dev["n_dudosas"], 1)

            # Prueba externa (sesion_11): 1 positivo detectado tocando el borde
            ext = report["prueba_externa"]["global"]
            self.assertEqual(ext["n_positivos"], 1)
            self.assertEqual(ext["positivos"]["detectadas"], 1)
            self.assertEqual(ext["positivos"]["toca_borde_pred"], 1)
            self.assertGreater(ext["positivos"]["iou_media_detectadas"], 0.90)

            # El informe Markdown se renderiza sin errores e incluye IC declarados
            md = format_markdown(report)
            self.assertIn("Wilson", md)
            self.assertIn("Bootstrap", md)
            self.assertIn("sesion_11", md)

    def test_resolve_unknown_detector_raises(self):
        with self.assertRaises(ValueError):
            resolve_detector("detector_inexistente_xyz")


if __name__ == "__main__":
    unittest.main()
