"""Pruebas de ai/cnn_classifier.py (M2) en el entorno de la APLICACIÓN (sin TensorFlow).

Usan el fixture SINTÉTICO ``tests/fixtures/cnn_fixture`` (generado por
``scripts/train_env_probe.py --make-fixture``): no es un modelo del proyecto.
Cada variante incoherente se construye en un directorio temporal.
"""

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from ai.cnn_classifier import (
    CNNClassifier,
    ModelLoadError,
    NumpyBackend,
    OnnxBackend,
    conv2d_same,
    sha256_file,
    validate_metadata,
)
from ai.preprocess import PreprocessSpec
from app.contracts import (
    CLASS_LABELS,
    UNKNOWN_LABEL,
    CropRequest,
    ObservationIdentity,
    ShapeClassification,
)
from training.synthetic import synthetic_image

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "cnn_fixture"
TOLERANCE = 1e-3


def identity(frame_id=1, t=10.0):
    return ObservationIdentity("g1", frame_id, 0, t, "fixture_prueba")


def request(label="cubo", seed=0, frame_id=1):
    from ai.preprocess import crop_from_box

    image, box = synthetic_image(label, np.random.default_rng(seed))
    crop, _ = crop_from_box(image, box, 0.12)
    return CropRequest(identity(frame_id), 1, box, crop, int(min(crop.shape[:2])))


class FixtureCopy:
    """Copia temporal del fixture para alterarlo sin tocar el original."""

    def __init__(self, case):
        self.temp = tempfile.TemporaryDirectory()
        case.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name) / "modelo"
        shutil.copytree(FIXTURE, self.dir)

    @property
    def meta(self):
        return json.loads((self.dir / "metadata.json").read_text(encoding="utf-8"))

    def write(self, meta):
        (self.dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


class LoadTest(unittest.TestCase):
    def test_fixture_loads_with_onnx_and_identity(self):
        clf = CNNClassifier.load(FIXTURE)
        self.assertEqual(clf.backend.name, "onnx")
        self.assertEqual(clf.identity.sha256, sha256_file(FIXTURE / "model.onnx"))
        self.assertEqual(clf.identity.preprocessing_id, PreprocessSpec().preprocessing_id)
        self.assertEqual(clf.identity.version, clf.metadata["version"])
        self.assertTrue(clf.exploratory)
        self.assertEqual(clf.crop_margin, 0.12)
        self.assertEqual(clf.recommended_min_crop_px, 16)

    def test_npz_variant_loads(self):
        copy = FixtureCopy(self)
        meta = copy.meta
        meta["artifact"] = {"format": "npz", "file": "weights.npz",
                            "sha256": sha256_file(copy.dir / "weights.npz")}
        copy.write(meta)
        clf = CNNClassifier.load(copy.dir)
        self.assertEqual(clf.backend.name, "npz")

    def test_missing_dir_or_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ModelLoadError, "Sin modelo"):
                CNNClassifier.load(Path(temp) / "nada")

    def test_wrong_hash_rejected(self):
        copy = FixtureCopy(self)
        meta = copy.meta
        meta["artifact"]["sha256"] = "0" * 64
        copy.write(meta)
        with self.assertRaisesRegex(ModelLoadError, "SHA-256"):
            CNNClassifier.load(copy.dir)

    def test_tampered_artifact_rejected(self):
        copy = FixtureCopy(self)
        data = bytearray((copy.dir / "model.onnx").read_bytes())
        data[-10] ^= 0xFF
        (copy.dir / "model.onnx").write_bytes(bytes(data))
        with self.assertRaisesRegex(ModelLoadError, "SHA-256"):
            CNNClassifier.load(copy.dir)

    def test_corrupt_artifact_with_matching_hash_rejected(self):
        copy = FixtureCopy(self)
        (copy.dir / "model.onnx").write_bytes(b"no es un onnx")
        meta = copy.meta
        meta["artifact"]["sha256"] = sha256_file(copy.dir / "model.onnx")
        copy.write(meta)
        with self.assertRaises(ModelLoadError):
            CNNClassifier.load(copy.dir)

    def test_missing_artifact(self):
        copy = FixtureCopy(self)
        (copy.dir / "model.onnx").unlink()
        with self.assertRaisesRegex(ModelLoadError, "Falta el artefacto"):
            CNNClassifier.load(copy.dir)

    def test_self_check_mismatch_rejected(self):
        copy = FixtureCopy(self)
        meta = copy.meta
        meta["self_check"]["probs"] = [0.25, 0.25, 0.25, 0.25]
        copy.write(meta)
        with self.assertRaisesRegex(ModelLoadError, "Autoverificación"):
            CNNClassifier.load(copy.dir)

    def test_unreadable_metadata(self):
        copy = FixtureCopy(self)
        (copy.dir / "metadata.json").write_text("{roto", encoding="utf-8")
        with self.assertRaisesRegex(ModelLoadError, "ilegible"):
            CNNClassifier.load(copy.dir)

    def test_threshold_override_validated(self):
        with self.assertRaises(ModelLoadError):
            CNNClassifier.load(FIXTURE, confidence_threshold=1.5)
        clf = CNNClassifier.load(FIXTURE, confidence_threshold=0.9, margin_threshold=0.5)
        self.assertEqual((clf.confidence_threshold, clf.margin_threshold), (0.9, 0.5))


class MetadataValidationTest(unittest.TestCase):
    def setUp(self):
        self.meta = json.loads((FIXTURE / "metadata.json").read_text(encoding="utf-8"))

    def bad(self, pattern, **changes):
        meta = dict(self.meta, **changes)
        with self.assertRaisesRegex(ModelLoadError, pattern):
            validate_metadata(meta)

    def test_valid(self):
        out = validate_metadata(self.meta)
        self.assertEqual(out["classes"], list(CLASS_LABELS))

    def test_each_missing_field(self):
        for key in list(self.meta):
            if key in ("created_utc", "alternate_artifact", "nota", "train_accuracy_synthetic",
                       "reference_accuracy_synthetic"):
                continue
            with self.subTest(key=key):
                meta = dict(self.meta)
                del meta[key]
                with self.assertRaisesRegex(ModelLoadError, "faltan campos"):
                    validate_metadata(meta)

    def test_incoherent_values(self):
        self.bad("schema_version", schema_version=2)
        self.bad("clases", classes=["cubo", "cilindro", "prisma_triangular"])
        self.bad("clases", classes=["cilindro", "cubo", "prisma_triangular", "no_objetivo"])
        self.bad("preprocessing_id", preprocessing={"preprocessing_id": "pp1-otro"})
        self.bad("input_shape", input_shape=[64, 64, 3])
        self.bad("crop_margin", crop_margin=0.9)
        self.bad("artifact", artifact={"format": "h5", "file": "m.h5", "sha256": "a" * 64})
        self.bad("thresholds.confidence", thresholds={"confidence": 1.2, "margin": 0.1})
        self.bad("azar", thresholds={"confidence": 0.1, "margin": 0.1})
        self.bad("thresholds.margin", thresholds={"confidence": 0.6})
        self.bad("min_crop_px", min_crop_px=2)
        self.bad("profile", profile="otro")
        self.bad("exploratorio o final", exploratory=True, final=True)
        self.bad("exploratorio o final", exploratory=False, final=False)
        self.bad("test_used = true", exploratory=False, final=True, test_used=False)
        self.bad("no puede haber usado test", exploratory=True, final=False, test_used=True)
        self.bad("version", version="")
        self.bad("self_check", self_check={"probs": [1.0]})
        with self.assertRaisesRegex(ModelLoadError, "objeto JSON"):
            validate_metadata(["no", "mapa"])


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = CNNClassifier.load(FIXTURE)
        ref = np.load(FIXTURE / "reference.npz")
        cls.ref_x = ref["inputs_u8"].astype(np.float32) / np.float32(255.0)
        cls.ref_probs = ref["probs"]

    def test_contract_output(self):
        out = self.clf.classify(request())
        self.assertIsInstance(out, ShapeClassification)
        self.assertAlmostEqual(sum(out.probs.values()), 1.0, places=6)
        self.assertEqual(set(out.probs), set(CLASS_LABELS))
        self.assertIn(out.label, CLASS_LABELS + (UNKNOWN_LABEL,))
        self.assertTrue(out.model.same_as(self.clf.identity))
        self.assertGreaterEqual(out.inference_ms, 0.0)
        self.assertEqual(out.confidence, max(out.probs.values()))

    def test_zero_probability_mass_is_reported_before_normalization(self):
        zero = np.zeros((1, len(CLASS_LABELS)))
        one = np.full((1, len(CLASS_LABELS)), 1 / len(CLASS_LABELS))
        for shape, color, head in ((zero, None, "forma"),
                                   (one, np.zeros((1, 3)), "color")):
            with self.subTest(head=head), patch.object(
                self.clf, "predict_heads", return_value=(shape, color)
            ), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                with self.assertRaisesRegex(RuntimeError, f"Salida de {head} sin masa"):
                    self.clf.classify(request())

    def test_deterministic(self):
        a, b = self.clf.classify(request(seed=3)), self.clf.classify(request(seed=3))
        self.assertEqual(dict(a.probs), dict(b.probs))
        self.assertEqual((a.label, a.accepted), (b.label, b.accepted))

    def test_thresholds_decide_acceptance(self):
        strict = CNNClassifier.load(FIXTURE, confidence_threshold=1.0, margin_threshold=1.0)
        out = strict.classify(request())
        self.assertFalse(out.accepted)
        self.assertEqual(out.label, UNKNOWN_LABEL)
        lax = CNNClassifier.load(FIXTURE, confidence_threshold=0.25, margin_threshold=0.0)
        out = lax.classify(request())
        self.assertTrue(out.accepted)
        self.assertEqual(out.label, CLASS_LABELS[int(np.argmax([out.probs[c] for c in CLASS_LABELS]))])

    def test_margin_rule(self):
        label, conf, margin, accepted, reason = self.clf.decide([0.45, 0.40, 0.1, 0.05])
        self.assertFalse(accepted)
        self.assertEqual(label, UNKNOWN_LABEL)
        clf = CNNClassifier.load(FIXTURE, confidence_threshold=0.4, margin_threshold=0.1)
        self.assertIn("margen", clf.decide([0.45, 0.40, 0.1, 0.05])[4])
        self.assertTrue(clf.decide([0.7, 0.1, 0.1, 0.1])[3])

    def test_parity_with_precomputed_keras_onnx_and_numpy(self):
        self.assertGreaterEqual(len(self.ref_x), 50)
        onnx = OnnxBackend(FIXTURE / "model.onnx").predict(self.ref_x)
        npz = NumpyBackend(FIXTURE / "weights.npz").predict(self.ref_x)
        self.assertLessEqual(float(np.max(np.abs(onnx - self.ref_probs))), TOLERANCE)
        self.assertLessEqual(float(np.max(np.abs(npz - self.ref_probs))), TOLERANCE)

    def test_fixture_learned_synthetic_shapes(self):
        # El fixture distingue figuras dibujadas (sirve a la prueba de integración).
        ref = np.load(FIXTURE / "reference.npz")
        acc = float(np.mean(np.argmax(self.ref_probs, 1) == ref["labels"]))
        self.assertGreater(acc, 0.8)

    def test_inference_time_measured(self):
        times = [self.clf.classify(request(seed=i)).inference_ms for i in range(10)]
        self.assertLess(sorted(times)[5], 200.0)  # holgado: CI lento; el informe mide de verdad

    def test_conv_matches_naive(self):
        rng = np.random.default_rng(0)
        x = rng.random((1, 5, 6, 2)).astype(np.float32)
        k = rng.random((3, 3, 2, 3)).astype(np.float32)
        b = rng.random(3).astype(np.float32)
        fast = conv2d_same(x, k, b)
        pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        naive = np.zeros_like(fast)
        for i in range(5):
            for j in range(6):
                for o in range(3):
                    naive[0, i, j, o] = np.sum(pad[0, i:i + 3, j:j + 3, :] * k[:, :, :, o]) + b[o]
        np.testing.assert_allclose(fast, naive, rtol=1e-5, atol=1e-5)

    def test_rejects_non_request(self):
        with self.assertRaises(TypeError):
            self.clf.classify("recorte")


class IndependenceTest(unittest.TestCase):
    FORBIDDEN = ("tensorflow", "keras", "hardware", "control", "ui", "tf2onnx", "torch")

    def imports(self, path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        return names

    def test_no_forbidden_imports(self):
        for name in ("ai/cnn_classifier.py", "ai/shape_consensus.py", "ai/cnn_provider.py"):
            with self.subTest(name=name):
                self.assertFalse(self.imports(ROOT / name) & set(self.FORBIDDEN))

    def test_loading_does_not_import_tensorflow(self):
        code = ("import sys; from ai.cnn_provider import build_provider; "
                "from ai.cnn_classifier import CNNClassifier; "
                f"CNNClassifier.load(r'{FIXTURE}'); "
                "print(any(m.split('.')[0] in ('tensorflow', 'keras') for m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
