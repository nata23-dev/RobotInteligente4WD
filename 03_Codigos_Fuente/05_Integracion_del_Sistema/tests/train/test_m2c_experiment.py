"""Ejecutor de variantes de M2c extremo a extremo con datos SINTÉTICOS (solo .venv-train).

Se omite en el entorno de la aplicación (sin TensorFlow). Todo en directorios
temporales; nunca toca el dataset ni ``models/`` del repositorio.

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe -m unittest tests.train.test_m2c_experiment
"""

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
class M2cExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.crop_cache import cached_build
        from training.synthetic import write_synthetic_dataset

        cls.temp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.temp.name)
        root = write_synthetic_dataset(cls.work / "dataset", per_class=5)
        cls.build, _ = cached_build(root, cls.work / "cache", log=quiet)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_variants_choice_and_export(self):
        from ai.cnn_classifier import CNNClassifier
        from ai.preprocess import classifier_input
        from training import experiment as E
        from training.variants import final_choice

        run_dir, store = self.work / "ev" / "corrida", self.work / "models" / "_reanudacion"
        with self.assertRaises(RuntimeError):
            E.run_variant("V3", self.build, run_dir, store, max_epochs=2, log=quiet)
        sums = {}
        for name in E.VARIANT_ORDER:
            sums[name] = E.run_variant(name, self.build, run_dir, store, max_epochs=2, log=quiet)
            self.assertTrue((run_dir / name / "resumen.json").is_file())
            self.assertEqual(sorted(f["held_out"] for f in sums[name]["members"][0]["folds"]),
                             ["sesion_01", "sesion_02", "sesion_03"])
            self.assertLessEqual(sums[name]["params_per_net"], 100_000)
        self.assertEqual(sums["V2"]["spec"]["edges"], "sobel")
        self.assertEqual(sums["V4"]["nets"], 3)
        self.assertEqual(sums["V4"]["params"], 3 * sums["V3"]["params"])
        # El miembro de semilla 42 de V4 ES V3: se reutiliza, no se reentrena.
        self.assertEqual(sorted(sums["V4"]["members"][0]["resumed"]),
                         ["sesion_01", "sesion_02", "sesion_03"])
        v3 = np.loadtxt(run_dir / "V3" / "predicciones_fuera_de_pliegue.csv", delimiter=",",
                        skiprows=1, usecols=(7, 8, 9, 10))
        self.assertEqual(v3.shape, (len(self.build.samples), 4))
        choice = final_choice(sums, v4_packagable=False)
        self.assertIn(choice["chosen"], ("V0", "V1", "V2", "V3"))
        # Exportación de V2 (3 canales): la app la carga y reproduce el entrenamiento.
        out = E.export_choice("V2", self.build, run_dir, store, self.work / "models",
                              version="m2c-prueba-v2", log=quiet)
        meta = json.loads((self.work / "models/m2c-prueba-v2/metadata.json").read_text("utf-8"))
        self.assertEqual(meta["input_shape"], [64, 64, 3])
        self.assertEqual((meta["exploratory"], meta["final"], meta["test_used"]),
                         (True, False, False))
        self.assertLessEqual(out["parity"]["onnx"]["max_abs_delta"], 1e-3)
        self.assertLessEqual(out["parity"]["npz"]["max_abs_delta"], 1e-3)
        clf = CNNClassifier.load(self.work / "models/current")
        self.assertEqual(clf.spec.edges, "sobel")
        s = self.build.samples[0]
        probs = clf.predict_inputs(classifier_input(s.crop, clf.spec)[None])[0]
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
        self.assertGreater(out["inference_timing"]["n"], 0)

    def test_resume_after_interruption(self):
        from training import experiment as E

        run_dir, store = self.work / "ev2" / "c", self.work / "m2" / "_reanudacion"

        class Interrupted(Exception):
            pass

        def crash(message):
            if "pliegue sin" in message:
                raise Interrupted()

        with self.assertRaises(Interrupted):
            E.run_variant("V1", self.build, run_dir, store, max_epochs=2, log=crash)
        self.assertEqual(len(list(store.rglob("pliegue_*.npz"))), 1)
        messages = []
        summary = E.run_variant("V1", self.build, run_dir, store, max_epochs=2,
                                log=messages.append)
        self.assertIn("reanudado", messages[0])
        self.assertEqual(summary["members"][0]["resumed"], ["sesion_01"])


if __name__ == "__main__":
    unittest.main()
