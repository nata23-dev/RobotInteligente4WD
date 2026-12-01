"""Pruebas de la tubería de datos y métricas de M2 que NO necesitan TensorFlow.

Siempre con datasets SINTÉTICOS en directorios temporales: ninguna prueba lee
ni escribe el dataset real del repositorio.
"""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest

import cv2
import numpy as np

from ai.perception import Perception
from ai.preprocess import classifier_input, crop_from_box
from app.contracts import CLASS_LABELS
from app.models import Frame
from app.vision_config import defaults as vision_defaults
from training import metrics as M
from training.data import build_samples, class_groups
from training.pipeline import final_readiness, read_split, split_digest
from training.synthetic import synthetic_image, write_synthetic_dataset


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()}


class TempDataset:
    def __init__(self, case, **kwargs):
        self.temp = tempfile.TemporaryDirectory()
        case.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        write_synthetic_dataset(self.root, **kwargs)


class NoSkewTest(unittest.TestCase):
    """El recorte de entrenamiento es EXACTAMENTE el de la inferencia en vivo."""

    def test_same_input_pixels(self):
        ds = TempDataset(self, per_class=2, sessions=("sesion_01",))
        build = build_samples(ds.root)
        self.assertEqual(len(build.samples), 8)
        for sample in build.samples:
            image = cv2.imread(str(ds.root / sample.original))
            # Camino en vivo: VisionWorker → Perception → caja del detector →
            # ai.cnn_provider: crop_from_box(normalized, box, crop_margin del modelo).
            result = Perception(vision_defaults()).process(
                Frame(1, time.monotonic(), image, 0.0, "g", "camara_real"))
            boxes = [o.box for o in result.observation.objects if o.color == "rojo"]
            self.assertIn(sample.box, boxes)
            crop, _ = crop_from_box(result.normalized, sample.box, 0.12)
            np.testing.assert_array_equal(classifier_input(crop), sample.x)
            self.assertEqual(sample.crop_px, min(crop.shape[:2]))
            self.assertEqual(sample.crop_margin, vision_defaults()["crop_margin"])


class ReadOnlyAndSelectionTest(unittest.TestCase):
    def test_build_never_writes(self):
        ds = TempDataset(self, per_class=2, corrections=True)
        before = snapshot(ds.root)
        build_samples(ds.root)
        final_readiness(build_samples(ds.root), read_split(ds.root))
        self.assertEqual(before, snapshot(ds.root))

    def test_effective_label_rejected_and_out_of_profile(self):
        ds = TempDataset(self, per_class=2, sessions=("sesion_01", "sesion_02"))
        root = ds.root
        reviews = json.loads((root / "metadata/reviews.json").read_text(encoding="utf-8"))
        names = sorted(reviews)
        rejected = next(n for n in names if "/cubo/" in n)
        reviews[rejected]["state"] = "rechazada"
        (root / "metadata/reviews.json").write_text(json.dumps(reviews), encoding="utf-8")
        # Un cubo AZUL (fuera del perfil inicial_rojo): se informa, no se entrena.
        lines = (root / "metadata/vision_v2.jsonl").read_text(encoding="utf-8").splitlines()
        items = [json.loads(l) for l in lines]
        blue = next(i for i in items if "/cubo/" in i["original"] and i["original"] != rejected)
        blue["color"] = "azul"
        image, _ = synthetic_image("cubo", np.random.default_rng(9))
        cv2.imwrite(str(root / blue["original"]), cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        (root / "metadata/vision_v2.jsonl").write_text(
            "".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        manifest = (root / "metadata/manifest.csv").read_text(encoding="utf-8")
        manifest = manifest.replace(f"{blue['original']},cubo,rojo", f"{blue['original']},cubo,azul")
        (root / "metadata/manifest.csv").write_text(manifest, encoding="utf-8")
        build = build_samples(root)
        originals = {s.original for s in build.samples}
        self.assertNotIn(rejected, originals)
        self.assertNotIn(blue["original"], originals)
        self.assertIn(rejected, build.excluded["rechazada"])
        self.assertIn(blue["original"], build.excluded["fuera_de_perfil"])
        self.assertTrue(all(s.color == "rojo" for s in build.samples))

    def test_only_accepted_and_unreviewed_session_excluded(self):
        ds = TempDataset(self, per_class=2, sessions=("sesion_01", "sesion_02"))
        path = ds.root / "metadata/reviews.json"
        reviews = json.loads(path.read_text(encoding="utf-8"))
        s2 = sorted(n for n in reviews if "sesion_02" in n)
        reviews[s2[0]]["state"] = "sin_revisar"  # sesión con revisión incompleta
        path.write_text(json.dumps(reviews), encoding="utf-8")
        build = build_samples(ds.root)
        self.assertEqual({s.session for s in build.samples}, {"sesion_01"})
        self.assertEqual(build.unreviewed_sessions, ("sesion_02",))
        self.assertEqual(len(build.excluded["sesion_con_revision_incompleta"]), len(s2))
        self.assertEqual(build.summary()["sessions_excluded_unreviewed"], ["sesion_02"])
        # Sin excluir la sesión entera, la foto sin revisar sigue fuera (solo aceptadas).
        build = build_samples(ds.root, exclude_unreviewed_sessions=False)
        self.assertNotIn(s2[0], {s.original for s in build.samples})
        self.assertIn(s2[0], build.excluded["no_aceptada:sin_revisar"])
        self.assertIn("sesion_02", {s.session for s in build.samples})

    def test_duplicates_join_sessions(self):
        ds = TempDataset(self, per_class=2, sessions=("sesion_01", "sesion_02", "sesion_03"))
        root = ds.root
        build = build_samples(root)
        self.assertEqual(len(set(build.groups.values())), 3)
        a = next(s for s in build.samples if s.session == "sesion_01")
        b = next(s for s in build.samples if s.session == "sesion_02" and s.label == a.label)
        shutil.copyfile(root / a.original, root / b.original)  # duplicado exacto entre sesiones
        build = build_samples(root)
        self.assertEqual(build.groups["sesion_01"], build.groups["sesion_02"])
        self.assertEqual(len(build.duplicates), 1)
        groups = class_groups(build.samples)
        self.assertTrue(all(len(g) == 2 for g in groups.values()))


class FinalReadinessTest(unittest.TestCase):
    SPLIT = {"sesion_01": "train", "sesion_02": "validation", "sesion_03": "test"}

    def reasons(self, **kwargs):
        ds = TempDataset(self, per_class=2, **kwargs)
        return final_readiness(build_samples(ds.root), read_split(ds.root))

    def test_ready(self):
        self.assertEqual(self.reasons(split=self.SPLIT, corrections=True), [])

    def test_without_split(self):
        self.assertIn("No existe metadata/split_sessions.json", self.reasons()[0])

    def test_not_training_ready(self):
        reasons = self.reasons(split=self.SPLIT, training_ready=False)
        self.assertTrue(any("training_ready = false" in r for r in reasons))

    def test_corrections_digest_mismatch(self):
        ds = TempDataset(self, per_class=2, split=self.SPLIT, corrections=True)
        (ds.root / "metadata/label_corrections.jsonl").write_bytes(b"\n")
        reasons = final_readiness(build_samples(ds.root), read_split(ds.root))
        self.assertTrue(any("corrections_digest" in r for r in reasons))

    def test_too_few_groups_and_missing_subset(self):
        reasons = self.reasons(sessions=("sesion_01", "sesion_02"),
                               split={"sesion_01": "train", "sesion_02": "test"})
        self.assertTrue(any("no tiene muestras en validation" in r for r in reasons))
        self.assertTrue(any("se exigen ≥ 3" in r for r in reasons))

    def test_split_digest_changes_with_assignment(self):
        a = split_digest({"sessions": self.SPLIT}, "d", "inicial_rojo")
        b = split_digest({"sessions": dict(self.SPLIT, sesion_01="test")}, "d", "inicial_rojo")
        self.assertNotEqual(a, b)


class MetricsTest(unittest.TestCase):
    def probs(self, rows):
        return np.asarray(rows, dtype=float)

    def test_false_confirmation_definitions(self):
        y = [0, 1, 3, 3, 2]
        pred = [1, 1, 0, 3, -1]  # forma equivocada, correcta, negativo→forma, rechazo, desconocido
        s = M.safety_counts(y, pred)
        self.assertEqual((s["wrong_shape_accepted"], s["negative_accepted_as_shape"]), (1, 1))
        self.assertEqual(s["false_confirmations"], 2)
        self.assertAlmostEqual(s["fc_rate"], 2 / 5)
        self.assertAlmostEqual(s["shape_recall"], 1 / 3)
        self.assertEqual(s["negatives_rejected"], 1)
        # Una forma aceptada como no_objetivo NO es falsa confirmación (falla segura).
        self.assertEqual(M.safety_counts([0], [3])["false_confirmations"], 0)

    def test_decide_applies_both_thresholds(self):
        p = self.probs([[0.5, 0.45, 0.05, 0.0], [0.9, 0.05, 0.05, 0.0]])
        self.assertEqual(M.decide(p, 0.4, 0.1).tolist(), [-1, 0])
        self.assertEqual(M.decide(p, 0.95, 0.0).tolist(), [-1, -1])

    def test_select_thresholds_rule(self):
        # Dos errores con confianza 0,7 y aciertos con 0,9: la regla debe subir la
        # confianza por encima de 0,7 (FC 0) sin perder los aciertos.
        y = [0] * 8 + [1, 3]
        rows = [[0.9, 0.05, 0.03, 0.02]] * 8 + [[0.7, 0.2, 0.05, 0.05], [0.7, 0.1, 0.1, 0.1]]
        sel = M.select_thresholds(y, self.probs(rows))
        self.assertTrue(sel["target_met"])
        self.assertEqual(sel["at_choice"]["false_confirmations"], 0)
        self.assertEqual(sel["at_choice"]["correct_shape_accepted"], 8)
        self.assertGreater(sel["confidence"], 0.7)
        self.assertEqual(sel["baseline_argmax"]["false_confirmations"], 2)

    def test_select_thresholds_unreachable_target(self):
        y = [1] * 5
        rows = [[0.99, 0.01, 0.0, 0.0]] * 5  # siempre errónea y muy segura
        sel = M.select_thresholds(y, self.probs(rows), target=0.0)
        self.assertFalse(sel["target_met"])
        self.assertLessEqual(sel["at_choice"]["fc_rate"], sel["baseline_argmax"]["fc_rate"])

    def test_min_crop_does_not_extrapolate_below_observed(self):
        y = [0] * 40
        rows = [[0.9, 0.05, 0.03, 0.02]] * 40
        crop = list(range(40, 80))
        out = M.select_min_crop(y, self.probs(rows), crop, 0.5, 0.1)
        self.assertGreaterEqual(out["min_crop_px"], 40)
        self.assertEqual(out["floor_no_extrapolation"], 40)

    def test_min_crop_skips_small_bad_crops(self):
        y = [0] * 60
        rows = [[0.1, 0.9, 0.0, 0.0]] * 20 + [[0.9, 0.05, 0.03, 0.02]] * 40
        crop = [10] * 20 + [50] * 40
        out = M.select_min_crop(y, self.probs(rows), crop, 0.5, 0.1)
        self.assertGreater(out["min_crop_px"], 10)

    def test_consensus_simulation_never_mixes_groups(self):
        # Grupo A: 3 aciertos; grupo B: 2 errores. Sin mezclar no hay ventana errónea.
        y = [0, 0, 0, 0, 0]
        rows = [[0.9, 0.05, 0.03, 0.02]] * 3 + [[0.05, 0.9, 0.03, 0.02]] * 2
        out = M.simulate_consensus(["A", "A", "A", "B", "B"], [1, 2, 3, 1, 2], y,
                                   self.probs(rows), 0.5, 0.1, 3, 3)
        self.assertEqual(out["windows"], 1)
        self.assertEqual(out["states"].get("confirmada_correcta"), 1)
        self.assertEqual(out["track_fc_rate"], 0.0)

    def test_report_declares_hsv_mismatch(self):
        from training.report import hsv_mismatch_note

        self.assertEqual(hsv_mismatch_note({"by_box_source": {"percepcion": 5}}), [])
        text = "\n".join(hsv_mismatch_note({"by_box_source": {"percepcion": 1,
                                                               "hsv_ampliado": 3}}))
        self.assertIn("3 de 4 recortes", text)
        self.assertIn("150–165", text)
        self.assertIn("hasta que el usuario calibre", text)

    def test_evaluate_and_breakdown(self):
        y = [0, 1, 2, 3]
        rows = np.eye(4) * 0.9 + 0.025
        ev = M.evaluate(y, rows, 0.5, 0.1)
        self.assertEqual(np.trace(np.asarray(ev["confusion"])[:, :4]), 4)
        self.assertEqual(ev["confusion_labels"][-1], "desconocido")
        by = M.breakdown(["a", "a", "b", "b"], y, rows, 0.5, 0.1)
        self.assertEqual(by["a"]["n"], 2)
        self.assertEqual(len(ev["per_class"]), len(CLASS_LABELS))


if __name__ == "__main__":
    unittest.main()
