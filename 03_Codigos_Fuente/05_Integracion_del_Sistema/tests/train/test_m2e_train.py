"""M2e con datos SINTÉTICOS (solo .venv-train): LOSO reanudable, modelo final y exportación.

Todo en directorios temporales; nunca toca el dataset ni ``models/`` del repositorio.

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe -m unittest tests.train.test_m2e_train
"""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

HAS_TF = importlib.util.find_spec("tensorflow") is not None


def quiet(*_):
    pass


@unittest.skipUnless(HAS_TF, "TensorFlow no disponible (entorno de la aplicación)")
class M2eTrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_m2e_report import dataset

        cls.samples = dataset(("sesion_01", "sesion_02"), per_combo=4)

    def test_loso_store_and_resume(self):
        from training import fc_loso as L

        cfg = replace(L.BASE, name="base", epochs=2, checkpoints=(1, 2))
        folds = L.loso_folds(self.samples)
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            store = L.run_loso(self.samples, cfg, (3,), tmp, "d", folds=folds,
                               log=lambda m: calls.append(m))
            for f in folds:
                keys, probs, info = store.load(3, f.name)
                self.assertEqual(keys, [self.samples[i].key for i in f.test])
                self.assertEqual(set(probs), {1, 2})
                self.assertEqual(probs[2][0].shape, (len(f.test), 4))
                np.testing.assert_allclose(probs[2][0].sum(1), 1.0, atol=1e-5)
                self.assertEqual(info["test"], len(f.test))
            trained = sum("entrenamiento" in m for m in calls)
            again = []
            L.run_loso(self.samples, cfg, (3,), tmp, "d", folds=folds,
                       log=lambda m: again.append(m))
            self.assertEqual(trained, len(folds))
            self.assertFalse(any("entrenamiento" in m for m in again))  # reanudado

    def test_variants_train(self):
        from training import fc_loso as L

        for name in ("a_rgb3", "e_equilibrado", "f_regularizacion", "g_margen20",
                     "i_iluminacion_bb", "r_rgb3n", "c_iluminacion_bb_rgb3n"):
            cfg = replace(L.CONFIGS[name], epochs=1, checkpoints=(1,))
            x = np.stack([L.make_input(s, cfg) for s in self.samples[:4]]).astype(np.float32)
            with self.subTest(name=name):
                model, probs, info = L.train_model(self.samples, cfg, 1, eval_x=x)
                self.assertEqual(probs[1][0].shape, (4, 4))
                self.assertEqual(info["train"], len(self.samples))

    def test_early_stopping_fills_checkpoints(self):
        from training import fc_loso as L

        # parada=1 y parada_min=2: con la pérdida casi plana se detiene pronto.
        cfg = replace(L.CONFIGS["r_rgb3n"], epochs=12, checkpoints=(6, 12), parada=1,
                      parada_min=2)
        x = np.stack([L.make_input(s, cfg) for s in self.samples[:3]]).astype(np.float32)
        _, probs, info = L.train_model(self.samples, cfg, 2, eval_x=x)
        self.assertEqual(set(probs), {6, 12})
        stop = info["parada_epoca"]
        if stop is None:
            self.assertEqual(len(info["history"]), 12)
        else:
            self.assertEqual(len(info["history"]), stop)
            self.assertLess(stop, 12)
            np.testing.assert_array_equal(probs[12][0], probs[max(stop, 6)][0]
                                          if stop >= 6 else probs[6][0])

    def test_export_and_backup(self):
        from ai.cnn_classifier import CNNClassifier
        from training import fc_loso as L
        from training import m2e_final as MF

        cfg = replace(L.BASE, epochs=2, checkpoints=(2,))
        model, _, info = L.train_model(self.samples, cfg, 5, monitor=True)
        self.assertIn("acc_forma_train", info["history"][-1])
        thr = {"shape": {"confidence": 0.6, "margin": 0.2},
               "color": {"confidence": 0.6, "margin": 0.2}}
        samples = self.samples * 4  # la paridad exige ≥ 50 recortes
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            current = models / "current"
            current.mkdir()
            (current / "metadata.json").write_text(json.dumps({"version": "anterior"}),
                                                   encoding="utf-8")
            out = MF.export(model, cfg, samples, models, "m2e-prueba", thr, {"min_crop_px": 16},
                            5, info["history"], {"sha256": "x"}, None,
                            {"thresholds_source": "prueba", "sesiones_entrenamiento": ["s"]},
                            log=quiet)
            folder = models / "m2e-prueba"
            for name in ("model.onnx", "weights.npz", "modelo.keras", "pesos.weights.h5",
                         "classes.json", "arquitectura.txt", "curvas_entrenamiento.png",
                         "README.md", "metadata.json"):
                self.assertTrue((folder / name).is_file(), name)
            self.assertLessEqual(out["parity"]["npz"]["max_abs_delta"], 1e-6)
            self.assertLessEqual(out["parity"]["onnx"]["max_abs_delta"], 1e-5)
            clf = CNNClassifier.load(folder)
            self.assertTrue(clf.has_color)
            meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            self.assertIn("sin datos retenidos", meta["rotulo"])
            self.assertIsNone(meta["metrics_of_this_model"])
            self.assertEqual(meta["color_check"]["estimator_default"], "lab_seg_kmeans")
            with self.assertRaises(FileExistsError):
                MF.export(model, cfg, samples, models, "m2e-prueba", thr, {"min_crop_px": 16},
                          5, info["history"], {"sha256": "x"}, None, {}, log=quiet)
            first = MF.backup_current(models, log=quiet)
            self.assertTrue(first["copiado"])
            (current / "metadata.json").write_text(json.dumps({"version": "otra"}),
                                                   encoding="utf-8")
            second = MF.backup_current(models, log=quiet)
            self.assertFalse(second["copiado"])  # la copia previa nunca se pisa
            prev = json.loads((models / MF.PREV_NAME / "metadata.json").read_text("utf-8"))
            self.assertEqual(prev["version"], "anterior")


if __name__ == "__main__":
    unittest.main()
