"""M2d fase 2 con datos SINTÉTICOS (solo .venv-train): A → B → C y D.

Todo en directorios temporales; nunca toca el dataset ni ``models/`` del
repositorio. Comprueba el protocolo (prueba una vez con registro previo,
reutilización declarada en D), el rotulado del modelo final, los formatos de
exportación y que la aplicación carga el paquete.

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe -m unittest tests.train.test_m2d_fase2
"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HAS_TF = importlib.util.find_spec("tensorflow") is not None
COLORS_BY_SESSION = {"sesion_06": ("rojo",), "sesion_07": ("azul",), "sesion_08": ("verde",),
                     "sesion_10": ("rojo", "verde", "azul")}


def quiet(*_):
    pass


@unittest.skipUnless(HAS_TF, "TensorFlow no disponible (entorno de la aplicación)")
class FormaColorFase2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.crop_cache import cached_build
        from training.forma_color import PROFILE
        from training.synthetic import write_synthetic_dataset

        cls.temp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.temp.name)
        cls.root = write_synthetic_dataset(cls.work / "dataset", sessions=tuple(COLORS_BY_SESSION),
                                           per_class=9, colors=COLORS_BY_SESSION)
        build, _ = cached_build(cls.root, cls.work / "cache", PROFILE, log=quiet)
        items, seen = [], set()
        for s in build.samples:
            if s.original in seen:
                continue
            seen.add(s.original)
            subset = ("test" if s.session == "sesion_10" else
                      "validation" if s.original.endswith(("007.png", "008.png")) else "train")
            items.append({"original": s.original, "session": s.session, "shape": s.label,
                          "color": s.color, "subset": subset})
        split = {"training_ready": True, "mode": "bloques", "items": items,
                 "excluded_margin": [], "reserved_test": ["sesion_10"]}
        (cls.root / "metadata" / "split_sessions.json").write_text(json.dumps(split),
                                                                   encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_a_b_c_d_pipeline(self):
        from ai.cnn_classifier import CNNClassifier
        from training import fc_fase2 as F2

        ctx = F2.load_context(self.root, self.work / "cache", log=quiet)
        comp = F2.composition(ctx)
        self.assertIn("cubo verde", comp["por_combinacion_y_subconjunto"])
        self.assertEqual(comp["muestras_fuera_de_la_division"], [])
        ledger = self.work / "ev" / "ledger.jsonl"
        fp = F2.dataset_fingerprint(self.root)

        # A: la prueba se registra ANTES de evaluarse y no admite una segunda mirada.
        model, result, predictions = F2.run_evaluation(ctx, 42, ledger, max_epochs=2, log=quiet)
        entries = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["valid_as_holdout"])
        self.assertTrue(result["test_valid_as_holdout"])
        self.assertEqual(result["test"]["thresholds"], result["validation"]["thresholds"])
        self.assertIn("lab_seg_kmeans", result["test"]["hsv"])
        self.assertIn("ic95", result["test"]["accuracies"]["forma"])
        self.assertIn("acc_color_val", result["history"][0])
        with self.assertRaises(RuntimeError):
            F2.run_evaluation(ctx, 42, ledger, max_epochs=1, log=quiet)
        figures = F2.evaluation_figures(result, self.work / "ev", "A")
        self.assertTrue(all(Path(p).stat().st_size > 0 for p in figures))
        # Acuerdo CNN–HSV en todos los positivos: el complemento posterior (desde las
        # probabilidades guardadas, sin inferir de nuevo) reproduce el cálculo en vivo.
        live = json.loads(json.dumps(result["test"]["hsv"], default=str))
        self.assertIn("acuerdo_argmax", live["lab_seg_kmeans"])
        F2.write_predictions(predictions, self.work / "pred")
        stored = json.loads(json.dumps(result, default=str))
        F2.complement_agreement(ctx, stored, self.work / "pred")
        for name in ("actual", "lab_seg_kmeans"):
            self.assertEqual(json.loads(json.dumps(stored["test"]["hsv"][name]["acuerdo_argmax"])),
                             live[name]["acuerdo_argmax"])

        # B + C: modelo final con todas las muestras, rotulado y cargable por la aplicación.
        models = self.work / "models"
        (models / "current").mkdir(parents=True)
        (models / "current" / "previo.txt").write_text("modelo anterior", encoding="utf-8")
        final_model, final = F2.run_final(ctx, json.loads(json.dumps(result, default=str)),
                                          log=quiet)
        self.assertEqual(final["epochs"], result["best_epoch"])
        self.assertEqual(final["samples"], len(ctx["samples"]))
        self.assertEqual(len(final["history"]), result["best_epoch"])
        export = F2.export_package(
            final_model, ctx["samples"], models, "sint-final-forma-color", kind="final",
            thresholds=final["thresholds"], min_crop=final["min_crop"], seed=42,
            history=final["history"], best_epoch=None, fingerprint=fp,
            split_digest=ctx["split_digest"], build=ctx["build"], extra_meta={},
            make_current=True, log=quiet)
        folder = models / "sint-final-forma-color"
        for name in ("model.onnx", "weights.npz", "metadata.json", "classes.json",
                     "modelo.keras", "pesos.weights.h5", "arquitectura.txt", "arquitectura.png",
                     "curvas_entrenamiento.png"):
            self.assertTrue((folder / name).is_file(), name)
        self.assertTrue(export["parity"]["target_met"]["onnx"])
        self.assertLessEqual(export["keras_formats"]["modelo.keras"]["max_abs_delta_recarga"],
                             1e-6)
        self.assertLessEqual(
            export["keras_formats"]["pesos.weights.h5"]["max_abs_delta_recarga"], 1e-6)
        classes = json.loads((folder / "classes.json").read_text(encoding="utf-8"))
        self.assertEqual(classes["entrada"]["canales"], 6)
        self.assertIn("sin datos retenidos", classes["rotulo"])
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["modelo_tipo"], "final_sin_datos_retenidos")
        self.assertIn("Total params", (folder / "arquitectura.txt").read_text(encoding="utf-8"))
        # La copia operativa anterior se renombra, no se borra.
        self.assertIsNotNone(export["current_backup"])
        self.assertTrue((Path(export["current_backup"]) / "previo.txt").is_file())
        clf = CNNClassifier.load(models / "current")
        self.assertTrue(clf.has_color)
        self.assertFalse(clf.exploratory)
        check = F2.verify_app_loads(models)
        self.assertEqual(check["provider"], "CNNShapeProvider")

        # D: otra semilla solo como reutilización DECLARADA (queda en el libro).
        _, extra, _ = F2.run_evaluation(ctx, 0, ledger, max_epochs=1, log=quiet,
                                        reuse_reason="variabilidad")
        self.assertFalse(extra["test_valid_as_holdout"])
        entries = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["reuse_flag"] for e in entries], [False, True])
        self.assertEqual(F2.dataset_fingerprint(self.root)["sha256"], fp["sha256"])


if __name__ == "__main__":
    unittest.main()
