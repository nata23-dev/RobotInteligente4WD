"""Pruebas sintéticas del Experimento M22 (exportador, transformaciones y cuaderno Colab)."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exportar_experimento_entrada import (
    audit_zero_leakage,
    export_experiment_dataset,
    tree_sha256,
)
from training.experimento_entrada.transformaciones import (
    augment_with_noise,
    extract_context_window,
    orient_image_like_app,
    pad_to_square_with_box,
)

NB_PATH = ROOT / "training" / "experimento_entrada" / "experimento_entrada.ipynb"
CFG_PATH = ROOT / "training" / "experimento_entrada" / "config_experimento.json"


def _make_synthetic_dataset(root: Path) -> Path:
    """Crea un mini-dataset sintético con formato manifest.csv + vision_v2.jsonl + reviews.json."""
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    vision_lines = []
    reviews = {}

    specs = [
        ("sesion_01", "cubo", "rojo", (30, 30, 220), 270),
        ("sesion_01", "cilindro", "verde", (40, 210, 40), 270),
        ("sesion_02", "prisma_triangular", "azul", (220, 60, 30), 270),
        ("sesion_02", "no_objetivo", "rojo", (30, 30, 220), 0),
        ("sesion_11", "cubo", "rojo", (30, 30, 220), 270),
        ("sesion_11", "cilindro", "verde", (40, 210, 40), 270),
    ]

    for idx, (sess, shape, color, bgr, rot) in enumerate(specs):
        rel = f"images/{shape}/{sess}/foto_{idx:02d}.png"
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        img = np.full((240, 320, 3), 200 - idx, dtype=np.uint8)
        # Dibujar figura centrada y bien saturada para que el detector HSV/M14 la encuentre
        cv2.rectangle(img, (120, 80), (200, 160), bgr, -1)
        cv2.imwrite(str(p), img)

        manifest_rows.append(
            {
                "image": rel,
                "shape": shape,
                "color": color,
                "session": sess,
                "captured_utc": f"2026-12-01T10:{idx:02d}:00+00:00",
                "frame_id": str(100 + idx),
                "received_monotonic": str(1000.0 + idx * 10.0),
                "age_at_save_s": "0.05",
                "width": "320",
                "height": "240",
                "source": "camara_real",
            }
        )
        vision_lines.append(
            json.dumps(
                {
                    "schema_version": 2,
                    "id": f"foto_{idx:02d}",
                    "original": rel,
                    "source": "camara_real",
                    "shape": shape,
                    "color": color,
                    "session": sess,
                    "transform": {
                        "rotation": rot,
                        "flip_horizontal": False,
                        "flip_vertical": False,
                        "digital": {
                            "brightness": 0.0,
                            "contrast": 1.0,
                            "saturation": 1.0,
                            "gamma": 1.0,
                            "sharpness": 0.0,
                        },
                        "crop_margin": 0.12,
                    },
                }
            )
        )
        reviews[rel] = {"state": "aceptada", "updated_utc": "2026-12-01T10:00:00+00:00"}

    # Añadir una foto rechazada que NO debe entrar
    rej_rel = "images/cubo/sesion_01/rechazada.png"
    rej_p = root / rej_rel
    cv2.imwrite(str(rej_p), np.zeros((240, 320, 3), dtype=np.uint8))
    manifest_rows.append(
        {
            "image": rej_rel,
            "shape": "cubo",
            "color": "rojo",
            "session": "sesion_01",
            "captured_utc": "2026-12-01T10:59:00+00:00",
            "frame_id": "999",
            "received_monotonic": "9999.0",
            "age_at_save_s": "0.05",
            "width": "320",
            "height": "240",
            "source": "camara_real",
        }
    )
    reviews[rej_rel] = {"state": "rechazada", "updated_utc": "2026-12-01T11:00:00+00:00"}

    with (root / "metadata" / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    (root / "metadata" / "vision_v2.jsonl").write_text("\n".join(vision_lines) + "\n", encoding="utf-8")
    (root / "metadata" / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")
    return root


class TestTransformacionesM22(unittest.TestCase):
    def test_orient_image_like_app_rotation_270(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[0:20, 0:40] = (0, 0, 255)  # esquina superior izquierda
        oriented = orient_image_like_app(img, {"rotation": 270, "flip_horizontal": False, "flip_vertical": False})
        self.assertEqual(oriented.shape, (320, 240, 3))
        # Tras rotar 270° antihorario, la esquina superior izquierda pasa a inferior izquierda
        self.assertGreater(int(oriented[310, 10, 2]), 200)

    def test_pad_to_square_without_distortion_and_box_mapping(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        box = (100, 60, 80, 120)
        sq, bnorm = pad_to_square_with_box(img, box, size=64, pad="constant")
        self.assertEqual(sq.shape, (64, 64, 3))
        self.assertIsNotNone(bnorm)
        # side=320, top=(320-240)//2=40, left=0
        self.assertAlmostEqual(bnorm[0], 100 / 320, places=4)
        self.assertAlmostEqual(bnorm[1], (60 + 40) / 320, places=4)
        self.assertAlmostEqual(bnorm[2], 180 / 320, places=4)
        self.assertAlmostEqual(bnorm[3], (180 + 40) / 320, places=4)

    def test_context_window_centered_and_edge_safe(self):
        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        # Caja cerca del borde izquierdo para probar relleno sin deformar
        box = (10, 100, 40, 40)
        win, bnorm = extract_context_window(img, box, k=2.0, size=64, pad="constant")
        self.assertEqual(win.shape, (64, 64, 3))
        # Con k=2.0, la figura debe ocupar [0.25, 0.75] en X e Y (centrada)
        self.assertAlmostEqual(bnorm[0], 0.25, places=2)
        self.assertAlmostEqual(bnorm[1], 0.25, places=2)
        self.assertAlmostEqual(bnorm[2], 0.75, places=2)
        self.assertAlmostEqual(bnorm[3], 0.75, places=2)

    def test_augment_with_noise_keeps_figure_unclipped(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[20:44, 20:44] = (20, 20, 230)
        box_norm = (20 / 64, 20 / 64, 44 / 64, 44 / 64)
        rng = np.random.default_rng(123)
        for _ in range(15):
            aug = augment_with_noise(img, rng, box_norm_xyxy=box_norm)
            self.assertEqual(aug.shape, (64, 64, 3))
            self.assertEqual(aug.dtype, np.uint8)
            # La figura roja sigue presente (no recortada fuera del cuadro)
            self.assertGreater(int((aug[:, :, 2] > 100).sum()), 200)


class TestAuditoriaYExportadorM22(unittest.TestCase):
    def test_audit_zero_leakage_detects_all_leaks(self):
        base_dev = {
            "subset": "desarrollo",
            "original": "a.png",
            "original_sha256": "sha_a",
            "block_id": "blk_1",
            "session": "sesion_01",
        }
        base_ext = {
            "subset": "externa_s11",
            "original": "b.png",
            "original_sha256": "sha_b",
            "block_id": "blk_2",
            "session": "sesion_11",
        }
        res = audit_zero_leakage([base_dev, base_ext], external_session="sesion_11")
        self.assertEqual(res["original_overlap"], 0)

        # Fuga de bloque
        bad_blk = dict(base_ext, block_id="blk_1")
        with self.assertRaises(ValueError):
            audit_zero_leakage([base_dev, bad_blk], external_session="sesion_11")

        # Fuga de SHA-256
        bad_sha = dict(base_ext, original_sha256="sha_a")
        with self.assertRaises(ValueError):
            audit_zero_leakage([base_dev, bad_sha], external_session="sesion_11")

        # Fuga de sesión externa en desarrollo
        bad_sess = dict(base_dev, session="sesion_11")
        with self.assertRaises(ValueError):
            audit_zero_leakage([bad_sess, base_ext], external_session="sesion_11")

    def test_exporter_end_to_end_synthetic_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ds = _make_synthetic_dataset(tmp_p / "dataset")
            before = tree_sha256(ds)
            summary = export_experiment_dataset(
                dataset_root=ds,
                out_dir=tmp_p / "out",
                evidence_dir=tmp_p / "evidencia",
                m18_annotations_path=None,
                config_path=CFG_PATH,
            )
            after = tree_sha256(ds)
            self.assertEqual(before, after)
            self.assertTrue(summary["readonly_verified"])
            self.assertEqual(summary["total_accepted_camara_real"], 6)
            self.assertEqual(summary["total_desarrollo"], 4)
            self.assertEqual(summary["total_externa_s11"], 2)
            self.assertEqual(summary["coverage_by_variant"]["C_completa_64"]["total"], 6)
            self.assertEqual(summary["coverage_by_variant"]["D_completa_128"]["total"], 6)
            self.assertGreaterEqual(summary["coverage_by_variant"]["A_recorte_actual"]["total"], 4)
            self.assertTrue(Path(summary["zip_path"]).is_file())
            with zipfile.ZipFile(summary["zip_path"], "r") as zf:
                names = set(zf.namelist())
                self.assertIn("manifiesto_experimento.csv", names)
                self.assertIn("config_experimento.json", names)
                self.assertIn("cobertura_experimento.json", names)
                self.assertIn("preproceso_compartido.py", names)


class TestNotebookM22StaticAndPureCPU(unittest.TestCase):
    def test_notebook_nbformat_and_ast_syntax(self):
        self.assertTrue(NB_PATH.is_file(), f"No existe {NB_PATH}")
        nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(nb["nbformat_minor"], 5)
        self.assertGreaterEqual(len(nb["cells"]), 9)
        seen_ids = set()
        for cell in nb["cells"]:
            cid = cell.get("id")
            self.assertTrue(cid and cid not in seen_ids, f"ID de celda inválido o duplicado: {cid}")
            seen_ids.add(cid)
            src = "".join(cell["source"])
            if cell["cell_type"] == "code":
                ast.parse(src, filename=f"{NB_PATH.name}:{cid}")

    def test_notebook_pure_logic_cells_execute_on_cpu_with_synthetic_data(self):
        nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        ns: dict = {}
        pure_count = 0
        for cell in nb["cells"]:
            tags = (cell.get("metadata") or {}).get("tags") or []
            if cell["cell_type"] == "code" and "pure_logic" in tags:
                exec("".join(cell["source"]), ns)
                pure_count += 1
        self.assertEqual(pure_count, 3)

        # 1. Probar LOSO sin fugas
        sessions = ["s1", "s1", "s1", "s2", "s2", "s2", "s3", "s3", "s3"]
        blocks = ["b1", "b1", "b2", "b3", "b3", "b4", "b5", "b5", "b6"]
        folds = ns["build_loso_folds_with_inner_val"](sessions, blocks, seed=42, val_frac=0.3)
        self.assertEqual(len(folds), 3)
        for f in folds:
            self.assertEqual(set(f["train_indices"]) & set(f["test_indices"]), set())
            self.assertEqual(set(f["inner_val_indices"]) & set(f["test_indices"]), set())

        # 2. Probar métricas + bootstrap + prueba pareada
        rng = np.random.default_rng(7)
        y = np.array([0, 1, 2, 3] * 15)
        p_a = np.eye(4)[y] * 0.6 + 0.1
        p_b = np.eye(4)[y] * 0.85 + 0.0375
        m_a = ns["compute_full_metrics"](y, p_a)
        self.assertAlmostEqual(m_a["accuracy"], 1.0)
        ci = ns["bootstrap_macro_f1_ci"](y, p_a, n_resamples=100)
        self.assertLessEqual(ci["ci_low"], ci["ci_high"])
        pb = ns["paired_bootstrap_delta_macro_f1"](y, p_a, p_b, n_resamples=100)
        self.assertIn("p_value_one_sided", pb)

        # 3. Probar ExternalTestGuard (una sola vez)
        guard = ns["ExternalTestGuard"]("sesion_11")
        out = guard.evaluate_once(lambda: {"ok": True})
        self.assertTrue(out["ok"])
        with self.assertRaises(RuntimeError):
            guard.evaluate_once(lambda: {"ok": False})

        # 4. Probar verify_m11b_reproduction
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        ok_rep = ns["verify_m11b_reproduction"](
            {"val_accuracy": 0.745, "val_macro_f1": 0.713, "ext_s11_accuracy": 0.786},
            cfg["reproduction_m11b"],
        )
        self.assertTrue(ok_rep["passed"])
        with self.assertRaises(RuntimeError):
            ns["verify_m11b_reproduction"](
                {"val_accuracy": 0.600, "val_macro_f1": 0.713, "ext_s11_accuracy": 0.786},
                cfg["reproduction_m11b"],
            )

        # 5. Probar gradcam_energy_in_box
        hm_fig = np.zeros((64, 64), dtype=np.float32)
        hm_fig[16:48, 16:48] = 1.0
        st_fig = ns["gradcam_energy_in_box"](hm_fig, (0.25, 0.25, 0.75, 0.75))
        self.assertAlmostEqual(st_fig["energy_in_box"], 1.0, places=4)
        hm_bg = np.zeros((64, 64), dtype=np.float32)
        hm_bg[0:8, 0:8] = 1.0
        st_bg = ns["gradcam_energy_in_box"](hm_bg, (0.25, 0.25, 0.75, 0.75))
        self.assertAlmostEqual(st_bg["energy_in_box"], 0.0, places=4)

        # 6. Probar regla de decisión §6: rechaza alta exactitud que mira al fondo
        mock_summaries = {
            "A_recorte_actual_sin_aug": {
                "loso_macro_f1_mean": 0.60,
                "loso_macro_f1_std": 0.02,
                "loso_macro_f1_ci_low": 0.56,
                "loso_macro_f1_ci_high": 0.64,
                "cyl_cube_confusion_rate": 0.20,
                "no_objetivo_false_conf_rate": 0.15,
                "gradcam_energy_in_box_mean": 0.70,
                "gradcam_concentration_ratio_mean": 1.4,
            },
            "C_mira_fondo": {
                "loso_macro_f1_mean": 0.78,
                "loso_macro_f1_std": 0.01,
                "loso_macro_f1_ci_low": 0.74,
                "loso_macro_f1_ci_high": 0.82,
                "cyl_cube_confusion_rate": 0.10,
                "no_objetivo_false_conf_rate": 0.10,
                "gradcam_energy_in_box_mean": 0.10,
                "gradcam_concentration_ratio_mean": 0.5,
            },
            "E_valida": {
                "loso_macro_f1_mean": 0.72,
                "loso_macro_f1_std": 0.015,
                "loso_macro_f1_ci_low": 0.68,
                "loso_macro_f1_ci_high": 0.76,
                "cyl_cube_confusion_rate": 0.12,
                "no_objetivo_false_conf_rate": 0.10,
                "gradcam_energy_in_box_mean": 0.68,
                "gradcam_concentration_ratio_mean": 2.1,
            },
        }
        dec = ns["evaluate_section6_decision"](mock_summaries, cfg["decision_criteria"])
        self.assertFalse(dec["evaluations"]["C_mira_fondo"]["passes_all"])
        self.assertTrue(dec["evaluations"]["E_valida"]["passes_all"])
        self.assertEqual(dec["recommended_variant"], "E_valida")


if __name__ == "__main__":
    unittest.main()
