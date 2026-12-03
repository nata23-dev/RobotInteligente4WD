"""M2d fase 2: figuras con OpenCV, límite de hilos y generador del informe.

Entorno de la aplicación (sin TensorFlow). Datos SINTÉTICOS en directorios
temporales; nunca toca el dataset ni ``models/``.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from training import fc_plots as P
from training import resources as R


def history(n=12):
    rows = []
    for e in range(1, n + 1):
        rows.append({"epoch": e, "loss": 2.0 / e, "forma_loss": 1.2 / e, "color_loss": 0.8 / e,
                     "val_loss": 2.2 / e + 0.01 * e, "val_forma_loss": 1.3 / e,
                     "val_color_loss": 0.9 / e, "acc_forma_train": min(1.0, 0.3 + 0.05 * e),
                     "acc_color_train": min(1.0, 0.5 + 0.04 * e),
                     "acc_forma_val": min(1.0, 0.25 + 0.04 * e),
                     "acc_color_val": None if e == 1 else min(1.0, 0.45 + 0.04 * e)})
    return rows


class PlotsTest(unittest.TestCase):
    def test_curves_confusion_and_architecture_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            curves = P.plot_training_curves(history(), tmp / "c.png", "Prueba λ·ñ", 7)
            conf = P.plot_confusion([[5, 1, 0, 0, 2], [0, 4, 1, 0, 0], [1, 0, 6, 0, 0],
                                     [0, 0, 0, 3, 1]],
                                    ["cubo", "cilindro", "prisma_triangular", "no_objetivo"],
                                    ["cubo", "cilindro", "prisma", "no_obj", "desconocido"],
                                    tmp / "m.png", "Matriz")
            layers = [("entrada", "InputLayer", "(N, 64, 64, 6)", 0),
                      ("conv0", "Conv2D", "(N, 64, 64, 16)", 864),
                      ("gap", "GlobalAveragePooling2D", "(N, 64)", 0),
                      ("dense", "Dense", "(N, 4)", 260), ("color_dense", "Dense", "(N, 3)", 195)]
            arch = P.plot_architecture(layers, tmp / "a.png", "Arquitectura", 1319, 1287)
            for path in (curves, conf, arch):
                image = cv2.imread(str(path))
                self.assertIsNotNone(image, path)
                self.assertGreater(float(np.std(image)), 1.0)  # no es una imagen vacía

    def test_empty_history_does_not_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = P.plot_training_curves([{"epoch": 1}], Path(tmp) / "c.png", "vacía")
            self.assertTrue(path.is_file())

    def test_ascii_text(self):
        self.assertEqual(P._ascii("época λ"), "epoca L")


class LimitThreadsTest(unittest.TestCase):
    def test_sets_environment_and_opencv(self):
        keys = ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")
        saved = {k: os.environ.get(k) for k in keys}
        before = cv2.getNumThreads()
        try:
            info = R.limit_threads(2)
            for key in keys:
                self.assertEqual(os.environ[key], "2")
            self.assertEqual(info["solicitados"], 2)
            self.assertLessEqual(cv2.getNumThreads(), 2)
            with self.assertRaises(ValueError):
                R.limit_threads(0)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            cv2.setNumThreads(before)


class ReportTest(unittest.TestCase):
    def test_report_without_runs_only_has_header(self):
        from training.fc_fase2_report import write_report

        with tempfile.TemporaryDirectory() as tmp:
            path = write_report(Path(tmp))
            text = path.read_text(encoding="utf-8")
            self.assertIn("M2d fase 2", text)
            self.assertNotIn("Experimento A", text)

    def test_composition_section_flags_few_training_photos(self):
        from training.fc_fase2_report import write_report

        comp = {"por_combinacion_y_subconjunto": {
                    "cilindro verde": {"train": {"fotos": 9, "fotos_con_recorte": 4,
                                                 "recortes": 4, "sin_recorte": 5}}},
                "totales_por_subconjunto": {}, "sesion_11": {}, "sesion_11_nota": "nota",
                "combinaciones_con_pocas_fotos_de_entrenamiento": [
                    {"combinacion": "cilindro verde", "fotos_entrenamiento_con_recorte": 4}],
                "exclusiones_del_dataset_completo": {}, "muestras_fuera_de_la_division": [],
                "sesiones_excluidas_por_revision_incompleta": [], "division": {}}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "composicion.json").write_text(json.dumps(comp), encoding="utf-8")
            text = write_report(Path(tmp)).read_text(encoding="utf-8")
            self.assertIn("pocas fotos de entrenamiento", text)
            self.assertIn("| cilindro verde | 9 | 4 (4) | 5 |", text)


if __name__ == "__main__":
    unittest.main()
