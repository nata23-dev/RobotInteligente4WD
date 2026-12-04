"""Pruebas unitarias y estáticas de M20 (calibración, umbrales y cuaderno Colab v2).

No requieren TensorFlow ni GPU y no escriben nunca en el worktree de datos.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from scripts.calibrar_umbrales_confirmacion import (
    build_real_bursts,
    decide_frame,
    simulate_operating_point,
    sweep_grid,
)
from scripts.evaluar_calibracion_cnn import (
    apply_temperature,
    bootstrap_metrics,
    brier_score,
    classification_metrics,
    fit_temperature,
    nll_score,
    probs_to_log_probs,
    reliability_diagram,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "training/colab_v2/entrenamiento_v2.ipynb"


class CalibrationMathTests(unittest.TestCase):
    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(0, 100)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertGreater(hi, 0.02)
        self.assertLess(hi, 0.05)
        lo0, hi0 = wilson_ci(0, 0)
        self.assertEqual((lo0, hi0), (0.0, 1.0))

    def test_classification_metrics_and_confusion(self):
        y_true = np.array([0, 0, 1, 1, 2, 3])
        y_pred = np.array([0, 1, 1, 1, 2, 3])
        m = classification_metrics(y_true, y_pred)
        self.assertEqual(m["n"], 6)
        self.assertAlmostEqual(m["accuracy"], 5.0 / 6.0, places=6)
        self.assertEqual(m["confusion"][0][1], 1)
        self.assertAlmostEqual(m["per_class"]["prisma_triangular"]["f1"], 1.0)

    def test_temperature_scaling_reduces_nll_and_ece_on_overconfident_logits(self):
        rng = np.random.default_rng(7)
        n = 300
        y_true = rng.integers(0, 4, size=n)
        # Logits artificialmente sobreconfiados (escala x5 con ruido)
        logits = rng.normal(0.0, 2.0, size=(n, 4))
        logits[np.arange(n), y_true] += 3.0
        logits *= 3.0
        probs_raw = apply_temperature(logits, 1.0)
        fit = fit_temperature(logits, y_true)
        t_star = fit["temperature"]
        self.assertGreater(t_star, 1.5)
        self.assertLess(fit["nll_after"], fit["nll_before"])
        probs_cal = apply_temperature(logits, t_star)
        ece_raw = reliability_diagram(y_true, probs_raw)["ece"]
        ece_cal = reliability_diagram(y_true, probs_cal)["ece"]
        self.assertLess(ece_cal, ece_raw)
        self.assertLess(brier_score(y_true, probs_cal), brier_score(y_true, probs_raw))

    def test_bootstrap_is_deterministic_with_seed(self):
        rng = np.random.default_rng(11)
        y_true = rng.integers(0, 4, size=60)
        logits = rng.normal(0.0, 1.0, size=(60, 4))
        logits[np.arange(60), y_true] += 1.5
        probs = apply_temperature(logits, 1.0)
        b1 = bootstrap_metrics(y_true, probs, n_boot=80, seed=42)
        b2 = bootstrap_metrics(y_true, probs, n_boot=80, seed=42)
        self.assertEqual(b1, b2)
        lo, hi = b1["accuracy"]["ci95"]
        self.assertLessEqual(lo, hi)
        # log_probs equivale a logits salvo constante por fila
        lp = probs_to_log_probs(probs)
        np.testing.assert_allclose(apply_temperature(lp, 1.0), probs, atol=1e-6)
        self.assertGreater(nll_score(y_true, probs), 0.0)


class _DummySample:
    def __init__(self, session, label, color, captured_utc, original, index_in_photo=0):
        self.session = session
        self.label = label
        self.color = color
        self.captured_utc = captured_utc
        self.original = original
        self.index_in_photo = index_in_photo


class ThresholdSimulationTests(unittest.TestCase):
    def test_burst_grouping_and_consensus_false_confirmations(self):
        # Ráfaga 1: cubo correcto (5 cuadros)
        # Ráfaga 2: cilindro confundido sistemáticamente con cubo (5 cuadros -> cyl<->cub)
        # Ráfaga 3: no_objetivo confundido con prisma (5 cuadros -> neg->figura)
        samples = []
        probs = []
        for i in range(5):
            samples.append(_DummySample("s99", "cubo", "rojo", f"2026-12-04T00:00:0{i}Z", f"c{i}.png"))
            probs.append([0.92, 0.04, 0.02, 0.02])
        for i in range(5):
            samples.append(_DummySample("s99", "cilindro", "rojo", f"2026-12-04T00:01:0{i}Z", f"l{i}.png"))
            probs.append([0.90, 0.05, 0.03, 0.02])
        for i in range(5):
            samples.append(_DummySample("s99", "no_objetivo", "rojo", f"2026-12-04T00:02:0{i}Z", f"n{i}.png"))
            probs.append([0.02, 0.03, 0.93, 0.02])

        bursts = build_real_bursts(samples, np.asarray(probs, dtype=np.float64), burst_gap_s=5.0)
        self.assertEqual(len(bursts), 3)

        pt = simulate_operating_point(bursts, conf_thr=0.60, margin_thr=0.20, consensus_n=3, consensus_m=5)
        tr = pt["tracks"]
        self.assertEqual(tr["total"], 3)
        self.assertEqual(tr["confirmed"], 3)
        self.assertEqual(tr["correct_confirmations"], 1)
        self.assertEqual(tr["false_confirmations"], 2)
        self.assertEqual(tr["fc_cilindro_cubo"], 1)
        self.assertEqual(tr["fc_negative_as_shape"], 1)
        self.assertFalse(tr["meets_2pct_wilson95_upper_over_confirmed"])

        # Umbral alto 0.95 -> abstención total
        lbl, _c, _m, acc = decide_frame(np.array([0.90, 0.05, 0.03, 0.02]), 0.95, 0.20)
        self.assertFalse(acc)
        self.assertEqual(lbl, "desconocido")

        sw = sweep_grid(bursts, conf_grid=(0.60, 0.95), margin_grid=(0.20,), consensus_grid=((3, 5),))
        self.assertEqual(sw["grid_size"], 2)


class ColabV2StaticAndPureLogicTests(unittest.TestCase):
    def _load_nb(self) -> dict:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Falta el cuaderno {NOTEBOOK_PATH}")
        return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    def test_nbformat_schema_and_ast_syntax_all_code_cells(self):
        nb = self._load_nb()
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(nb.get("nbformat_minor", 0), 5)
        self.assertIn("metadata", nb)
        self.assertIsInstance(nb.get("cells"), list)
        self.assertGreaterEqual(len(nb["cells"]), 8)

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 7)
        for c in code_cells:
            src = "".join(c.get("source", []))
            # Valida sintaxis Python de TODAS las celdas, incluidas las de TensorFlow
            ast.parse(src)

    def test_execute_pure_logic_cells_on_synthetic_data_cpu(self):
        nb = self._load_nb()
        ns: dict = {}
        executed = 0
        for c in nb["cells"]:
            if c.get("cell_type") != "code":
                continue
            tags = c.get("metadata", {}).get("tags", [])
            if "config" in tags or "pure_logic" in tags:
                exec("".join(c["source"]), ns)
                executed += 1
        self.assertGreaterEqual(executed, 5)
        # Modo final sin datos retenidos debe estar desactivado por defecto
        self.assertFalse(ns["ENABLE_FINAL_NO_HOLDOUT"])

        # 1. ZIP sintético válido y detección de fuga
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            good_zip = tmp_p / "good.zip"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("Data/entrenamiento/cubo/a.png", b"x")
                zf.writestr("Data/validacion/cubo/b.png", b"y")
                zf.writestr("Data/externa_s14/cubo/c.png", b"z")
                zf.writestr(
                    "Data/manifiesto.csv",
                    "subset,session,archivo\nentrenamiento,sesion_01,entrenamiento/cubo/a.png\n"
                    "validacion,sesion_02,validacion/cubo/b.png\nexterna_s14,sesion_14,externa_s14/cubo/c.png\n",
                )
                zf.writestr("Data/config_exportacion.json", json.dumps({"ok": True}))
            info = ns["inspect_and_extract_zip"](good_zip, tmp_p / "out_good")
            self.assertEqual(info["dev_sessions"], ["sesion_01", "sesion_02"])
            self.assertEqual(info["external_sessions"], ["sesion_14"])

            # ZIP con fuga (sesion_14 también en entrenamiento) -> debe lanzar ValueError
            bad_zip = tmp_p / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("Data/entrenamiento/cubo/a.png", b"x")
                zf.writestr("Data/validacion/cubo/b.png", b"y")
                zf.writestr("Data/externa_s14/cubo/c.png", b"z")
                zf.writestr(
                    "Data/manifiesto.csv",
                    "subset,session,archivo\nentrenamiento,sesion_14,entrenamiento/cubo/a.png\n"
                    "validacion,sesion_02,validacion/cubo/b.png\nexterna_s14,sesion_14,externa_s14/cubo/c.png\n",
                )
            with self.assertRaises(ValueError):
                ns["inspect_and_extract_zip"](bad_zip, tmp_p / "out_bad")

        # 2. LOSO excluye estrictamente sesiones externas y pesos por clase
        folds = ns["build_loso_folds"](
            ["s1", "s1", "s2", "s2", "s3", "s14"],
            excluded_sessions={"s14"},
        )
        self.assertEqual([f["held_out_session"] for f in folds], ["s1", "s2", "s3"])
        for f in folds:
            self.assertNotIn(5, f["train_indices"])
            self.assertNotIn(5, f["val_indices"])

        cw = ns["compute_class_weights"](np.array([0, 0, 0, 1, 2, 3]), num_classes=4)
        self.assertGreater(cw[1], cw[0])

        agg = ns["aggregate_seed_metrics"]([
            {"accuracy": 0.70, "macro_f1": 0.68, "ece": 0.10, "nll": 0.90},
            {"accuracy": 0.74, "macro_f1": 0.72, "ece": 0.08, "nll": 0.85},
        ])
        self.assertAlmostEqual(agg["accuracy"]["mean"], 0.72, places=6)
        self.assertGreater(agg["accuracy"]["std"], 0.0)

        # 3. Temperatura, umbrales honestos y ExternalTestGuard (una sola vez)
        rng = np.random.default_rng(123)
        y_val = rng.integers(0, 4, size=80)
        logits = rng.normal(0.0, 2.0, size=(80, 4))
        logits[np.arange(80), y_val] += 1.0
        t_star = ns["fit_temperature_np"](logits * 3.0, y_val)
        self.assertGreater(t_star, 1.0)

        thr = ns["select_thresholds_honest"](ns["softmax_np"](logits), y_val, target_fc=0.02)
        self.assertFalse(thr["target_met"])
        self.assertEqual((thr["confidence"], thr["margin"]), (1.0, 1.0))

        guard = ns["ExternalTestGuard"]("externa_s14")
        res = guard.evaluate_once(lambda: {"acc": 0.8})
        self.assertEqual(res["acc"], 0.8)
        with self.assertRaises(RuntimeError):
            guard.evaluate_once(lambda: {"acc": 0.9})

        # 4. Ejecutor ligero NumPy y verificación de paridad
        k0 = rng.normal(0, 0.1, size=(3, 3, 6, 4)).astype(np.float32)
        fk, fb = ns["fold_bn_into_conv"](
            k0, np.ones(4, np.float32), np.zeros(4, np.float32),
            np.zeros(4, np.float32), np.ones(4, np.float32),
        )
        w = {
            "conv0_kernel": fk,
            "conv0_bias": fb,
            "dense_kernel": rng.normal(0, 0.1, size=(4, 4)).astype(np.float32),
            "dense_bias": np.zeros(4, np.float32),
        }
        x_syn = rng.uniform(0, 1, size=(3, 8, 8, 6)).astype(np.float32)
        p_light = ns["lightweight_predict_probs"](x_syn, w)
        self.assertEqual(p_light.shape, (3, 4))
        par = ns["verify_parity"](p_light, p_light, tolerance=1e-3)
        self.assertTrue(par["within_tolerance"])
        with self.assertRaises(RuntimeError):
            ns["verify_parity"](p_light, np.roll(p_light, 1, axis=1), tolerance=1e-6)


if __name__ == "__main__":
    unittest.main()
