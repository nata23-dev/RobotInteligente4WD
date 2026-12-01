"""Tubería de entrenamiento extremo a extremo con datos SINTÉTICOS (solo .venv-train).

Se omite automáticamente en el entorno de la aplicación (sin TensorFlow). Todo
en directorios temporales; nunca toca el dataset ni ``models/`` del repositorio.

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe -m unittest discover -s tests/train -t .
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
class TrainingPipelineTest(unittest.TestCase):
    SPLIT = {"sesion_01": "train", "sesion_02": "validation", "sesion_03": "test"}

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def dataset(self, **kwargs):
        from training.synthetic import write_synthetic_dataset

        return write_synthetic_dataset(self.work / "dataset", per_class=6, **kwargs)

    def test_exploratory_end_to_end_with_parity(self):
        from ai.cnn_classifier import CNNClassifier
        from training.pipeline import run_exploratory

        root = self.dataset()
        before = sorted(p.name for p in root.rglob("*"))
        result = run_exploratory(root, self.work / "models", self.work / "ev", max_epochs=4,
                                 version="explo-prueba", log=quiet)
        self.assertEqual(before, sorted(p.name for p in root.rglob("*")))  # solo lectura
        meta = json.loads((self.work / "models/explo-prueba/metadata.json").read_text("utf-8"))
        self.assertEqual((meta["exploratory"], meta["final"], meta["test_used"]),
                         (True, False, False))
        self.assertEqual(meta["profile"], "inicial_rojo")
        self.assertTrue((self.work / "models/current/metadata.json").is_file())
        clf = CNNClassifier.load(self.work / "models/current")
        self.assertEqual(clf.identity.version, "explo-prueba")
        par = result["parity"]
        self.assertGreaterEqual(par["n_crops"], 50)
        self.assertLessEqual(par["onnx"]["max_abs_delta"], 1e-3)
        self.assertLessEqual(par["npz"]["max_abs_delta"], 1e-3)
        # Pliegues por sesión sin fugas: cada sesión se predice una vez y fuera del entrenamiento.
        self.assertEqual(sorted(f["held_out"] for f in result["folds"]),
                         ["sesion_01", "sesion_02", "sesion_03"])
        for fold in result["folds"]:
            self.assertEqual(fold["train"] + fold["inner_val"] + fold["held"], 72)
        self.assertTrue((self.work / "ev/explo-prueba/informe.md").is_file())
        self.assertFalse(any(p.suffix in (".png", ".jpg") for p in
                             (self.work / "models/explo-prueba").iterdir()))

    def test_exploratory_resumes_after_interruption(self):
        from training.pipeline import run_exploratory

        root = self.dataset()

        class Interrupted(Exception):
            pass

        def crash_after_first_fold(message):
            if message.startswith("pliegue sin"):
                raise Interrupted()

        with self.assertRaises(Interrupted):
            run_exploratory(root, self.work / "models", self.work / "ev", max_epochs=3,
                            version="explo-r", log=crash_after_first_fold)
        saved = list((self.work / "models/_reanudacion").rglob("pliegue_*.npz"))
        self.assertEqual(len(saved), 1)  # el pliegue terminado quedó en disco
        messages = []
        result = run_exploratory(root, self.work / "models", self.work / "ev", max_epochs=3,
                                 version="explo-r", log=messages.append)
        self.assertIn("reanudado desde disco", messages[0])
        self.assertEqual(result["training"]["resumed_from_disk"], ["sesion_01"])
        self.assertEqual(len(result["folds"]), 3)
        self.assertFalse((self.work / "models/_reanudacion").exists()
                         and any((self.work / "models/_reanudacion").iterdir()))

    def test_final_refuses_without_ready_split(self):
        from training.pipeline import FinalNotReady, run_final

        for kwargs in ({}, {"split": self.SPLIT, "training_ready": False}):
            with self.subTest(kwargs=kwargs):
                root = self.dataset(**kwargs)
                with self.assertRaises(FinalNotReady) as ctx:
                    run_final(root, self.work / "models", self.work / "ev",
                              ledger_path=self.work / "ledger.jsonl", log=quiet)
                self.assertTrue(ctx.exception.reasons)
                self.assertFalse((self.work / "models").exists())
                import shutil
                shutil.rmtree(root)

    def test_final_uses_test_once(self):
        from training.pipeline import TestAlreadyUsed, run_final

        root = self.dataset(split=self.SPLIT)
        ledger = self.work / "ledger.jsonl"
        result = run_final(root, self.work / "models", self.work / "ev", ledger_path=ledger,
                           max_epochs=3, version="final-1", log=quiet)
        meta = result["model"]
        self.assertEqual((meta["exploratory"], meta["final"], meta["test_used"]),
                         (False, True, True))
        self.assertFalse(result["test_reused"])
        with self.assertRaises(TestAlreadyUsed):
            run_final(root, self.work / "models", self.work / "ev", ledger_path=ledger,
                      max_epochs=3, version="final-2", log=quiet)
        again = run_final(root, self.work / "models", self.work / "ev", ledger_path=ledger,
                          max_epochs=3, version="final-3", allow_test_reuse=True, log=quiet)
        self.assertTrue(again["test_reused"])
        self.assertFalse(again["model"]["test_valid_as_holdout"])
        entries = [json.loads(l) for l in ledger.read_text("utf-8").splitlines()]
        self.assertEqual([e["reuse_flag"] for e in entries], [False, True])

    def test_folded_export_matches_keras(self):
        from ai.cnn_classifier import NumpyBackend, OnnxBackend
        from training.model import (build_model, folded_weights, predict, save_npz, save_onnx,
                                    seed_everything)
        from training.synthetic import synthetic_inputs

        seed_everything(1)
        x, y = synthetic_inputs(16, seed=3)
        model = build_model()
        model.fit(x, y, epochs=2, verbose=0)
        w = folded_weights(model)
        save_npz(w, self.work / "w.npz")
        save_onnx(w, self.work / "m.onnx")
        ref = predict(model, x)
        self.assertGreaterEqual(len(x), 50)
        for backend in (NumpyBackend(self.work / "w.npz"), OnnxBackend(self.work / "m.onnx")):
            self.assertLessEqual(float(np.max(np.abs(backend.predict(x) - ref))), 1e-3)
        self.assertLessEqual(model.count_params(), 100_000)


if __name__ == "__main__":
    unittest.main()
