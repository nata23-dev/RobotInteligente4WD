"""M2d: entrenamiento de la CNN de forma y color con datos SINTÉTICOS (solo .venv-train).

Se omite en el entorno de la aplicación (sin TensorFlow). Todo en directorios
temporales; nunca toca el dataset ni ``models/`` del repositorio.

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe -m unittest tests.train.test_m2d_training
"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

HAS_TF = importlib.util.find_spec("tensorflow") is not None
COLORS_BY_SESSION = {"sesion_06": ("rojo",), "sesion_07": ("azul",), "sesion_08": ("verde",),
                     "sesion_10": ("rojo", "verde", "azul")}


def quiet(*_):
    pass


@unittest.skipUnless(HAS_TF, "TensorFlow no disponible (entorno de la aplicación)")
class FormaColorModelTest(unittest.TestCase):
    def test_architecture_budget_and_two_outputs(self):
        from training.fc_model import MAX_PARAMS, build_fc_model
        from training.model import seed_everything

        seed_everything(0)
        model = build_fc_model()
        self.assertLessEqual(model.count_params(), MAX_PARAMS)
        self.assertEqual(sorted(model.output_names), ["color", "forma"])
        self.assertEqual(model.input_shape, (None, 64, 64, 6))

    def test_color_head_gets_no_gradient_from_negatives(self):
        from training.fc_model import build_fc_model
        from training.model import seed_everything

        seed_everything(1)
        model = build_fc_model()
        rng = np.random.default_rng(0)
        x = rng.random((16, 64, 64, 6)).astype(np.float32)
        y = {"forma": np.full(16, 3), "color": rng.integers(0, 3, 16)}  # todo no_objetivo
        w = {"forma": np.ones(16, np.float32), "color": np.zeros(16, np.float32)}
        color_before = [v.copy() for v in model.get_layer("color_dense").get_weights()]
        shape_before = model.get_layer("dense").get_weights()[0].copy()
        model.fit(x, y, sample_weight=w, epochs=2, batch_size=16, verbose=0)
        for a, b in zip(color_before, model.get_layer("color_dense").get_weights()):
            np.testing.assert_array_equal(a, b)  # peso 0 ⇒ gradiente nulo en la cabeza de color
        # La cabeza de forma sí entrena con esos mismos negativos.
        self.assertFalse(np.array_equal(shape_before, model.get_layer("dense").get_weights()[0]))

    def test_export_parity_two_heads(self):
        from ai.cnn_classifier import NumpyBackend, OnnxBackend
        from training.fc_model import (build_fc_model, folded_weights_fc, parity_fc, predict_fc,
                                       save_onnx_fc)
        from training.model import save_npz, seed_everything

        seed_everything(2)
        model = build_fc_model()
        rng = np.random.default_rng(1)
        x = rng.random((32, 64, 64, 6)).astype(np.float32)
        model.fit(x, {"forma": rng.integers(0, 4, 32), "color": rng.integers(0, 3, 32)},
                  epochs=1, batch_size=16, verbose=0)
        with tempfile.TemporaryDirectory() as tmp:
            weights = folded_weights_fc(model)
            save_npz(weights, Path(tmp) / "w.npz")
            save_onnx_fc(weights, Path(tmp) / "m.onnx")
            ref = predict_fc(model, x)
            onnx = OnnxBackend(Path(tmp) / "m.onnx")
            self.assertTrue(onnx.two_heads)
            self.assertLessEqual(parity_fc(ref, onnx.predict_heads(x))["max_abs_delta"], 1e-6)
            self.assertLessEqual(parity_fc(ref, NumpyBackend(Path(tmp) / "w.npz")
                                           .predict_heads(x))["max_abs_delta"], 1e-6)


@unittest.skipUnless(HAS_TF, "TensorFlow no disponible (entorno de la aplicación)")
class FormaColorPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.synthetic import write_synthetic_dataset

        cls.temp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.temp.name)
        cls.root = write_synthetic_dataset(cls.work / "dataset", sessions=tuple(COLORS_BY_SESSION),
                                           per_class=9, colors=COLORS_BY_SESSION)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_cross_validation_export_and_report(self):
        from ai.cnn_classifier import CNNClassifier
        from training.forma_color import run_forma_color

        result = run_forma_color(self.root, self.work / "models", self.work / "ev", seeds=(42,),
                                 max_epochs=2, version="sint-cv", log=quiet, synthetic=True)
        self.assertEqual(result["protocol"], "cv_bloques_exploratoria")
        self.assertEqual(result["data"]["reserved_found_and_untouched"], ["sesion_10"])
        self.assertNotIn("sesion_10", result["data"]["by_session"])
        self.assertLessEqual(result["params"], 100_000)
        self.assertTrue(result["parity"]["target_met"]["onnx"])
        self.assertTrue(result["parity"]["target_met"]["npz"])
        folder = self.work / "ev" / "sint-cv"
        report = (folder / "informe.md").read_text(encoding="utf-8")
        self.assertIn("SINTÉTICOS", report)
        self.assertIn("cubo verde", report)
        self.assertTrue((folder / "predicciones_fuera_de_pliegue.csv").is_file())
        self.assertTrue((folder / "informe.json").is_file())
        clf = CNNClassifier.load(self.work / "models" / "sint-cv")
        self.assertTrue(clf.has_color)
        self.assertTrue(clf.exploratory)
        self.assertFalse((self.work / "models" / "current").exists())  # sin --current
        per_combo = result["evaluation"]["report"]["compound_at_thresholds"]["per_combo"]
        self.assertEqual(set(per_combo), {f"{s} {c}" for s in ("cubo", "cilindro",
                                                              "prisma_triangular")
                                          for c in ("rojo", "verde", "azul")} | {"no_objetivo"})
        for value in per_combo.values():
            self.assertIn("ic95", value["recall"])

    def test_folds_are_resumed(self):
        from training.crop_cache import cached_build, with_spec
        from training.forma_color import FC_SPEC, PROFILE, run_cv

        build, _ = cached_build(self.root, self.work / "cache", PROFILE, log=quiet)
        samples = [s for s in with_spec(build.samples, FC_SPEC) if s.session != "sesion_10"]
        store = self.work / "reanudacion"
        first = run_cv(samples, 7, store, max_epochs=1, log=quiet)
        second = run_cv(samples, 7, store, max_epochs=1, log=quiet)
        self.assertEqual(first["resumed"], [])
        self.assertEqual(second["resumed"], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(first["oof_shape"], second["oof_shape"])
        np.testing.assert_array_equal(first["oof_color"], second["oof_color"])

    def test_m0d_block_split_uses_test_once(self):
        from training.crop_cache import cached_build
        from training.forma_color import PROFILE, run_forma_color

        build, _ = cached_build(self.root, self.work / "cache", PROFILE, log=quiet)
        items = []
        for s in build.samples:
            subset = ("test" if s.session == "sesion_10" else
                      "validation" if s.original.endswith(("007.png", "008.png")) else "train")
            items.append({"image": s.original, "subset": subset})
        split = self.root / "metadata" / "split_sessions.json"
        split.write_text(json.dumps({"training_ready": True, "mode": "bloques", "items": items}),
                         encoding="utf-8")
        try:
            ledger = self.work / "ledger.jsonl"
            result = run_forma_color(self.root, self.work / "models_m0d", self.work / "ev_m0d",
                                     max_epochs=2, version="sint-m0d", ledger_path=ledger,
                                     log=quiet, synthetic=True)
            self.assertEqual(result["protocol"], "bloques_m0d")
            self.assertTrue(result["model"]["final"])
            self.assertEqual(len(ledger.read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("test_evaluation", result)
            with self.assertRaises(RuntimeError):
                run_forma_color(self.root, self.work / "models_m0d", self.work / "ev_m0d",
                                max_epochs=2, version="sint-m0d-2", ledger_path=ledger, log=quiet)
        finally:
            split.unlink()


if __name__ == "__main__":
    unittest.main()
