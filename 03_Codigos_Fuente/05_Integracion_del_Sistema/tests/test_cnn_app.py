"""E3/E4 de M2: la aplicación carga la CNN si hay un modelo válido y, si no,
sigue con ``NoModelShapes``; la pestaña Automático lo rotula sin inventar nada.

Modelos en directorios temporales (copias del fixture sintético); simulación
activa: sin red ni cámara física.
"""

import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

from ai.cnn_provider import CNNShapeProvider
from app.application import Application
from app.autonomy_config import defaults as autonomy_defaults
from app.autonomy_integration import NoModelShapes, describe_shape
from app.config import defaults
from app.contracts import ObservationIdentity, TrackShape
from ui.tabs.automatico import AutomaticTab

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cnn_fixture"


class ApplicationModelLoadingTest(unittest.TestCase):
    def make(self, model=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name)
        if model is not None:
            # M24c: donde apunta el valor por defecto de classifier.model_dir.
            target = work / autonomy_defaults()["classifier"]["model_dir"]
            shutil.copytree(FIXTURE, target)
            model(target)
        config = defaults()
        config["dataset_dir"] = str(work / "dataset")
        from hardware.simulator import Simulator
        app = Application(config=config, autonomy_path=work / "ausente.json",
                          bridge_factory=lambda _c: (s := Simulator(), s, s, s),
                          telemetry_path=work / "t.jsonl", p0_path=work / "p0.json",
                          model_root=work)
        self.addCleanup(app.close)
        return app

    def events(self, app):
        out = []
        while not app.events.empty():
            out.append(app.events.get_nowait())
        return out

    def test_without_model(self):
        app = self.make()
        self.assertIsInstance(app.shape_provider, NoModelShapes)
        self.assertIn("Sin modelo CNN", app.shape_provider_note)
        self.assertNotIn("error", [k for k, _ in self.events(app)])
        self.assertEqual(app.controller.autonomy["mode"], "off")

    def test_with_valid_model(self):
        app = self.make(lambda target: None)
        self.assertIsInstance(app.shape_provider, CNNShapeProvider)
        self.assertTrue(any(k == "info" and "Modelo cargado" in t for k, t in self.events(app)))
        self.assertEqual(app.controller.autonomy["mode"], "off")  # cargar no activa nada

    def test_with_corrupt_model_falls_back(self):
        def corrupt(target):
            meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
            meta["preprocessing"]["preprocessing_id"] = "pp1-otro"
            (target / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        app = self.make(corrupt)
        self.assertIsInstance(app.shape_provider, NoModelShapes)
        self.assertIn("rechazado", app.shape_provider_note)
        self.assertIn("error", [k for k, _ in self.events(app)])
        self.assertFalse(app.lifecycle_failed)
        self.assertEqual(app.controller.autonomy["mode"], "off")

    def test_with_missing_artifact_falls_back(self):
        app = self.make(lambda target: (target / "model.onnx").unlink())
        self.assertIsInstance(app.shape_provider, NoModelShapes)


class AutomaticTabTextTest(unittest.TestCase):
    """Métodos de texto de E4 sin crear ventanas (solo usan ``self.app``)."""

    def tab(self, provider):
        return SimpleNamespace(app=SimpleNamespace(shape_provider=provider))

    def test_without_model(self):
        tab = self.tab(NoModelShapes())
        self.assertEqual(AutomaticTab.cnn_text(tab), "Sin modelo CNN")
        self.assertEqual(AutomaticTab.target_shape_text(tab, describe_shape(None)), "Sin modelo CNN")

    def test_exploratory_model_is_labelled(self):
        from ai.cnn_classifier import CNNClassifier
        from ai.shape_consensus import ShapeConsensus

        clf = CNNClassifier.load(FIXTURE)
        provider = CNNShapeProvider(clf, ShapeConsensus(clf.identity, 3, 5, 16, 0.8))
        tab = self.tab(provider)
        self.assertIn("modelo exploratorio", AutomaticTab.cnn_text(tab))
        idn = ObservationIdentity("g1", 3, 0, 10.0, "camara_real")
        confirmed = TrackShape(1, "g1", 0, "camara_real", clf.identity, "confirmada", "cubo",
                               0.87, 3, 3, 40, (idn,))
        text = AutomaticTab.target_shape_text(tab, describe_shape(confirmed))
        self.assertIn("cubo", text)
        self.assertIn("87%", text)  # confianza real del consenso, no inventada
        self.assertTrue(text.endswith("modelo exploratorio"))
        pending = TrackShape(1, "g1", 0, "camara_real", clf.identity, "pendiente", None, None,
                             0, 1, 40, (idn,))
        text = AutomaticTab.target_shape_text(tab, describe_shape(pending))
        self.assertIn("Forma sin confirmar (pendiente)", text)
        self.assertNotIn("%", text)

    def test_simulated_classifier_not_labelled_as_model(self):
        tab = self.tab(NoModelShapes())
        sim = "cubo · confianza no disponible · clasificador simulado (no es la CNN)"
        self.assertEqual(AutomaticTab.target_shape_text(tab, sim), sim)


if __name__ == "__main__":
    unittest.main()
