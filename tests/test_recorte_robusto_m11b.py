"""Pruebas unitarias M11b con fixtures sintéticos temporales (cero datos reales)."""
from __future__ import annotations

import ast
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from app.contracts import CLASS_LABELS
from app.vision_config import defaults as vision_defaults
from training.colab_export import (
    ORIGIN_ORIGINAL,
    ORIGIN_ROBUST,
    audit_split,
    export,
    external_folder_name,
    fingerprint,
    quality,
    split_groups,
)
from training.colab_runtime import (
    augment,
    break_color_transform,
    breakdown,
    evaluate_at_threshold,
    load_data,
    load_external_data,
)
from training.data import Sample
from training.recorte_robusto import (
    build_contact_sheet,
    locate_robust,
)


def _synth_scene(shape=(320, 240, 3), bg=(110, 118, 126)):
    """Fondo sintético neutro (suelo/pared) sin figuras."""
    img = np.zeros(shape, dtype=np.uint8)
    img[:, :] = bg
    return img


def _draw_rect(img, box, bgr):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), bgr, -1)


def _make_samples(n_per_class=60, session="sesion_fixture", color="verde", origin=ORIGIN_ORIGINAL, seed=17):
    rng = np.random.default_rng(seed)
    samples = []
    for label in CLASS_LABELS:
        for i in range(n_per_class):
            image = rng.integers(15, 235, (44, 44, 3), dtype=np.uint8)
            samples.append(
                Sample(
                    original=f"images/{session}/{label}/{i:03d}.png",
                    session=session,
                    label=label,
                    color=color if label != "no_objetivo" else "rojo",
                    box=(30, 150, 36, 36),
                    box_source=origin if origin == ORIGIN_ROBUST else "percepcion",
                    crop_margin=0.12,
                    crop_px=44,
                    brightness=float(image.mean()),
                    sha256=f"{session}_{label}_{i:03d}",
                    captured_utc=(datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(seconds=i * 12)).isoformat(),
                    review_state="aceptada",
                    flags=(),
                    crop=image,
                    image_shape=(320, 240),
                )
            )
    return samples


class RobustCropTests(unittest.TestCase):
    def setUp(self):
        self.cfg = vision_defaults()

    def test_recovers_green_blue_red_on_floor_and_marks_origin(self):
        # Colores BGR vivos pero realistas sobre el suelo (y=170..230 en imagen 320x240)
        palette = {
            "verde": (65, 130, 55),
            "azul": (175, 70, 35),
            "rojo": (45, 45, 185),
        }
        for color, bgr in palette.items():
            with self.subTest(color=color):
                img = _synth_scene()
                # Distractor en techo (arriba del ROI y=0..90) del mismo color: debe ignorarse
                _draw_rect(img, (80, 20, 60, 50), bgr)
                # Garra oscura en borde izquierdo: debe ignorarse
                _draw_rect(img, (0, 175, 30, 45), (18, 18, 22))
                # Figura real en zona de suelo
                _draw_rect(img, (95, 175, 56, 54), bgr)
                res = locate_robust(img, self.cfg, color)
                self.assertIsNotNone(res.box, f"No recuperó {color}: {res.reason}")
                self.assertEqual(res.box_source, ORIGIN_ROBUST)
                self.assertEqual(res.color_check.color, color)
                bx, by, bw, bh = res.box
                self.assertGreaterEqual(by, 150)
                self.assertGreaterEqual(bw, 40)
                self.assertGreaterEqual(bh, 40)

    def test_ambiguous_two_equal_candidates_returns_sin_recorte(self):
        img = _synth_scene()
        green = (65, 130, 55)
        # Dos figuras verdes iguales en el suelo → empate / ambigüedad → NO inventar
        _draw_rect(img, (45, 180, 48, 48), green)
        _draw_rect(img, (145, 180, 48, 48), green)
        res = locate_robust(img, self.cfg, "verde")
        self.assertIsNone(res.box)
        self.assertEqual(res.reason, "varios_candidatos_ambiguos")
        self.assertGreaterEqual(res.n_candidates, 2)

    def test_neutral_background_or_wrong_label_color_does_not_invent(self):
        # Escena sin figuras
        empty = _synth_scene()
        res_empty = locate_robust(empty, self.cfg, "verde")
        self.assertIsNone(res_empty.box)
        self.assertEqual(res_empty.reason, "sin_candidato_robusto")

        # Figura azul en suelo, pero etiqueta humana pide verde → rechazar
        blue_only = _synth_scene()
        _draw_rect(blue_only, (90, 175, 55, 55), (185, 65, 30))
        res_wrong = locate_robust(blue_only, self.cfg, "verde")
        self.assertIsNone(res_wrong.box)

    def test_border_box_rejected_by_robust_and_quality(self):
        # Figura pegada al borde derecho (toca x+w == width) → descartada
        img = _synth_scene()
        _draw_rect(img, (190, 180, 50, 50), (65, 130, 55))
        res = locate_robust(img, self.cfg, "verde")
        self.assertIsNone(res.box)

        # Calidad M11 rechaza borde, aspecto y relleno exactamente igual
        s = _make_samples(1)[0]
        self.assertEqual(quality(s), "")
        s.box = (0, 150, 36, 36)
        self.assertEqual(quality(s), "caja_toca_borde")
        s.box = (30, 150, 10, 60)
        self.assertEqual(quality(s), "aspecto_invalido")

    def test_contact_sheet_respects_minimums_and_seed(self):
        greens = _make_samples(12, session="s12", color="verde", origin=ORIGIN_ROBUST)[:40]
        blues = _make_samples(12, session="s13", color="azul", origin=ORIGIN_ROBUST)[:40]
        reds = _make_samples(5, session="s10", color="rojo", origin=ORIGIN_ROBUST)[:15]
        for idx, item in enumerate(greens + blues + reds):
            item.original = f"img/{idx}.png"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hoja.png"
            info = build_contact_sheet(greens + blues + reds, out, seed=42, total=80, min_green=30, min_blue=30)
            self.assertTrue(out.is_file())
            self.assertEqual(info["total"], 80)
            self.assertGreaterEqual(info["by_color"]["verde"], 30)
            self.assertGreaterEqual(info["by_color"]["azul"], 30)
            self.assertLess(info["bytes"], 3_000_000)


class ExportM11bTests(unittest.TestCase):
    def test_external_session_isolated_origins_tracked_and_dataset_untouched(self):
        pool = _make_samples(80, session="sesion_12", color="verde", origin=ORIGIN_ORIGINAL)
        # Marcar una parte como recuperado_robusto para comprobar conteo separado
        for s in pool[:20]:
            s.box_source = ORIGIN_ROBUST
        ext = [
            s for s in _make_samples(10, session="sesion_11", color="rojo", origin=ORIGIN_ORIGINAL, seed=99)
            if s.label != "no_objetivo"
        ]
        # Añadir algunos recuperados en s11
        for s in ext[:5]:
            s.box_source = ORIGIN_ROBUST
            s.color = "verde"

        all_s = pool + ext
        build = SimpleNamespace(
            samples=all_s,
            excluded={
                "rechazada": ["rechazada_1.png"],
                "no_aceptada:sin_revisar": ["pendiente_1.png"],
            },
        )
        fake_records = SimpleNamespace(
            records=[
                {"original": s.original, "session": s.session, "shape": s.label, "color": s.color,
                 "source": "camara_real", "review_state": "aceptada"}
                for s in all_s
            ] + [
                {"original": "rechazada_1.png", "session": "sesion_12", "shape": "cubo", "color": "rojo",
                 "source": "camara_real", "review_state": "rechazada"},
                {"original": "pendiente_1.png", "session": "sesion_12", "shape": "cubo", "color": "verde",
                 "source": "camara_real", "review_state": "sin_revisar"},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            (root / "intacto.bin").write_bytes(b"NO_MODIFICAR_ORIGINAL")
            before = fingerprint(root)
            salida = Path(tmp) / "salida"
            evid = Path(tmp) / "evid"
            with patch("training.colab_export.build_samples", return_value=build), \
                 patch("dataset.labels.resolve", return_value=fake_records):
                summary = export(
                    root, salida, evid,
                    recover_robust=False,
                    external_session="sesion_11",
                )
            # 1. Dataset intacto
            self.assertEqual(fingerprint(root), before)
            self.assertEqual(summary["dataset_before"], summary["dataset_after"])
            # 2. Paridad <= 1e-6 en 50 recortes
            self.assertEqual(summary["parity"], {"n": 50, "max_abs_delta": 0.0})
            # 3. externa_s11 totalmente aislada de entrenamiento y validación
            self.assertEqual(external_folder_name("sesion_11"), "externa_s11")
            self.assertEqual(summary["audit"]["external_overlap"], 0)
            self.assertNotIn("sesion_11", summary["counts"]["entrenamiento"]["sesion"])
            self.assertNotIn("sesion_11", summary["counts"]["validacion"]["sesion"])
            self.assertEqual(summary["counts"]["externa_s11"]["sesion"]["sesion_11"], len(ext))
            self.assertTrue(summary["external_test"]["cannot_evaluate_blue"])
            self.assertTrue(summary["external_test"]["cannot_evaluate_false_positives"])
            # 4. Conteo separado por origen_recorte y exclusión de sin_revisar/rechazada
            data = salida / "Data"
            with (data / "manifiesto.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            active_rows = [r for r in rows if r["archivo"] and not r["motivo_exclusion"]]
            self.assertTrue(any(r["origen_recorte"] == ORIGIN_ROBUST for r in active_rows))
            self.assertTrue(any(r["origen_recorte"] == ORIGIN_ORIGINAL for r in active_rows))
            for r in active_rows:
                self.assertNotIn(r["foto_original"], ("rechazada_1.png", "pendiente_1.png"))
                if r["sesion"] == "sesion_11":
                    self.assertEqual(r["subconjunto"], "externa_s11")
                    self.assertTrue(r["archivo"].startswith("externa_s11/"))
                else:
                    self.assertIn(r["subconjunto"], ("entrenamiento", "validacion"))
            # 5. load_data nunca carga externa_s11; load_external_data sí
            sys.path.insert(0, str(data))
            try:
                tv_rows, _, _, _, _ = load_data(data)
                ext_rows, _, ext_x, _ = load_external_data(data)
            finally:
                sys.path.remove(str(data))
            self.assertTrue(all(r["sesion"] != "sesion_11" for r in tv_rows))
            self.assertEqual(len(ext_rows), len(ext))
            self.assertEqual(ext_x.shape[0], len(ext))

    def test_audit_split_rejects_external_leakage(self):
        pool = _make_samples(25, session="sesion_12")
        assignment, block_of, _ = split_groups(pool)
        # Inyectar un duplicado SHA-256 de entrenamiento en external_samples → debe fallar
        leaked = Sample(**{**pool[0].__dict__, "session": "sesion_11", "original": "images/s11/dup.png"})
        with self.assertRaises(ValueError):
            audit_split(pool, assignment, block_of, external_samples=[leaked])

    def test_runtime_color_break_breakdown_and_notebook_syntax(self):
        rng = np.random.default_rng(9)
        img = np.full((48, 48, 3), (30, 150, 40), dtype=np.uint8)
        transformed = [break_color_transform(img, rng) for _ in range(12)]
        self.assertTrue(all(t.shape == img.shape and t.dtype == np.uint8 for t in transformed))
        # Al menos una transformación cambia los canales respecto al original
        self.assertTrue(any(not np.array_equal(t, img) for t in transformed))
        aug = augment(img, rng, break_color=True)
        self.assertEqual(aug.shape, img.shape)
        self.assertEqual(aug.dtype, np.uint8)

        # Breakdown incluye origen_recorte
        rows = [
            {"sesion": "s12", "color": "verde", "tamano": "60", "origen_recorte": ORIGIN_ORIGINAL},
            {"sesion": "s12", "color": "verde", "tamano": "60", "origen_recorte": ORIGIN_ROBUST},
        ]
        bd = breakdown(rows, np.array([0, 1]), np.array([[0.9, 0.1, 0.0, 0.0], [0.1, 0.8, 0.1, 0.0]]))
        self.assertIn("origen_recorte", bd)
        self.assertIn(ORIGIN_ORIGINAL, bd["origen_recorte"])
        self.assertIn(ORIGIN_ROBUST, bd["origen_recorte"])

        ev = evaluate_at_threshold(np.array([0, 1]), np.array([[0.95, 0.05, 0, 0], [0.05, 0.95, 0, 0]]), 0.8, 0.2)
        self.assertEqual(ev["confirmed"], 2)
        self.assertEqual(ev["false_confirmations"], 0)

        # Verificar que el cuaderno generado tiene sintaxis válida y sin salidas precargadas
        nb_path = Path(__file__).resolve().parents[1] / "colab" / "entrenar_cnn_forma_color.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for cell in code_cells:
            self.assertEqual(cell["outputs"], [])
            ast.parse("".join(cell["source"]))

    def test_proposed_hsv_profile_inactive_valid_and_no_overlap(self):
        from ai.color_robusto import default_prior_calibration, overlap_report
        from app.vision_config import dataset_defaults, defaults as v_defaults, validate as v_validate
        from scripts.proponer_perfil_hsv_m11b import build_detector_hsv_from_calibration

        hsv_dict, live_cal = build_detector_hsv_from_calibration(default_prior_calibration())
        self.assertFalse(overlap_report(live_cal)["has_overlap"])
        self.assertGreaterEqual(hsv_dict["azul"][0][1], 95)

        profile_path = Path(__file__).resolve().parents[1] / "evidencias" / "fase13b_recorte" / "perfil_hsv_propuesto.json"
        if profile_path.is_file():
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            self.assertIs(data["active"], False)
            self.assertFalse(data["overlap_export"]["has_overlap"])
            cfg = v_defaults()
            for k, v in data["profile_entry"]["tuning"].items():
                if k in cfg:
                    cfg[k] = v
            v_validate(cfg, dataset_defaults())


try:
    import keras
    HAS_KERAS = True
except ImportError:
    HAS_KERAS = False


@unittest.skipUnless(HAS_KERAS, "Solo .venv-train: Keras/ONNX")
class ColabNoHoldoutImportTests(unittest.TestCase):
    def test_fit_one_no_val_and_import_no_holdout_metadata(self):
        from ai import preprocess
        from ai.cnn_classifier import CNNClassifier, sha256_file
        from training.colab_import import import_model
        from training.colab_runtime import fit_one
        from training.fc_model import build_fc_model
        from training.forma_color import FC_SPEC

        images = [np.random.default_rng(i).integers(0, 256, (40, 40, 3), dtype=np.uint8) for i in range(8)]
        rows = [{"forma": CLASS_LABELS[i % 4], "color": "verde"} for i in range(8)]
        x = np.stack([preprocess.classifier_input(im, FC_SPEC) for im in images])
        with patch.dict(sys.modules, {"preproceso_compartido": preprocess}):
            model, history, score, p = fit_one(
                images, x, rows, FC_SPEC, np.arange(8), None,
                epochs=2, with_color=True, augmentation=True,
            )
        self.assertEqual(len(history), 2)
        self.assertIsNone(score)
        self.assertIsNone(p)

        # Importar paquete rotulado como entrenamiento_final_sin_datos_retenidos
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "resultado_final"
            source.mkdir()
            toy = build_fc_model(filters=(2, 4, 8))
            toy.save(source / "modelo.keras")
            (source / "classes.json").write_text(json.dumps(list(CLASS_LABELS)), encoding="utf-8")
            zip_path = Path(tmp) / "Data_colab.zip"
            zip_path.write_bytes(b"fixture_m11b_no_holdout")
            report = {
                "source": "Google Colab",
                "training_mode": "entrenamiento_final_sin_datos_retenidos",
                "no_holdout": True,
                "seed": 42,
                "data_zip_sha256": sha256_file(zip_path),
                "config": {"with_color": True, "capacity": 1, "epochs": 20, "augmentation": True},
                "splits": "SIN DATOS RETENIDOS: entrenamiento+validacion+externa_s11",
                "included_sessions": ["sesion_10", "sesion_11", "sesion_12", "sesion_13"],
                "export_config": {
                    "preprocessing": FC_SPEC.to_jsonable(),
                    "crop_margin": 0.12,
                    "min_crop_px": 24,
                    "counts": {
                        "entrenamiento": {"sesion": {"sesion_12": 40}},
                        "validacion": {"sesion": {"sesion_13": 20}},
                    },
                },
                "thresholds": {"confidence": 0.85, "margin": 0.2},
                "color_thresholds": {"confidence": 0.85, "margin": 0.2},
            }
            (source / "metricas.json").write_text(json.dumps(report), encoding="utf-8")
            np.savez(source / "paridad.npz", x=np.random.default_rng(5).random((50, 64, 64, 6), dtype=np.float32))
            models = Path(tmp) / "models"
            res = import_model(source, models, "fixture_final_sin_ret", zip_path)
            self.assertTrue(res["metadata"]["no_holdout"])
            self.assertEqual(res["metadata"]["training_mode"], "entrenamiento_final_sin_datos_retenidos")
            self.assertIn("sesion_11", res["metadata"]["sesiones_entrenamiento"])
            self.assertTrue(any("SIN DATOS RETENIDOS" in lim for lim in res["metadata"]["limits"]))
            loaded = CNNClassifier.load(models / "current")
            self.assertTrue(loaded.has_color)
