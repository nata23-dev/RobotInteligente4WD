"""M2e: resumen LOSO, umbrales fuera de muestra, diagnóstico y evaluador externo.

Sin TensorFlow y con datos SINTÉTICOS en directorios temporales (nunca el dataset).
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from app.contracts import CLASS_LABELS, COLORS
from training import fc_data as D
from training import fc_loso as L
from training import m2e_diag as G
from training import m2e_external as X
from training import m2e_report as RP
from tests.test_m2e_loso import make_sample

ROOT = Path(__file__).resolve().parents[1]
FC_FIXTURE = ROOT / "tests" / "fixtures" / "cnn_forma_color_fixture"
COMBOS = (("cubo", "rojo"), ("cilindro", "rojo"), ("prisma_triangular", "rojo"),
          ("no_objetivo", "rojo"))


def dataset(sessions=("sesion_01", "sesion_02", "sesion_03"), per_combo=3):
    out, k = [], 0
    for si, session in enumerate(sessions):
        for label, color in COMBOS:
            for _ in range(per_combo):
                out.append(make_sample(label, color, session, k, seed=si))
                k += 1
    return out


def fill_store(root, cfg, samples, folds, seeds, quality, wrong_every=0):
    """Almacén con probabilidades fabricadas: ``quality`` = probabilidad en la clase
    predicha; con ``wrong_every`` = k, una de cada k filas predice otra clase."""
    store = L.LosoStore(root, cfg, "datos")
    rng = np.random.default_rng(0)
    for seed in seeds:
        for f in folds:
            sub = [samples[i] for i in f.test]
            ys, yc, _ = D.targets(sub)
            probs = {}
            for e in cfg.checkpoints:
                pred = ys.copy()
                if wrong_every:
                    pred[::wrong_every] = (ys[::wrong_every] + 1) % len(CLASS_LABELS)
                ps = np.full((len(sub), len(CLASS_LABELS)), (1 - quality) / 3)
                ps[np.arange(len(sub)), pred] = quality
                ps += rng.uniform(0, 1e-3, ps.shape)
                pc = np.full((len(sub), len(COLORS)), 0.01)
                pc[np.arange(len(sub)), yc] = 0.98
                probs[e] = (ps / ps.sum(1, keepdims=True), pc / pc.sum(1, keepdims=True))
            store.save(seed, f.name, [s.key for s in sub], probs, {"seconds": 1.0})
    return store


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.samples = dataset()
        self.folds = L.loso_folds(self.samples)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary_choice_and_partial(self):
        fill_store(self.root, L.BASE, self.samples, self.folds, (42, 7), quality=0.6,
                   wrong_every=2)
        fill_store(self.root, L.CONFIGS["b_aumentos"], self.samples, self.folds, (42, 7),
                   quality=0.9)
        partial = L.CONFIGS["a_rgb3"]
        fill_store(self.root, partial, self.samples, self.folds[:1], (42,), quality=0.9)
        out = RP.loso_summary(self.samples, self.folds, self.root, "datos", (42, 7),
                              log=lambda *_: None)
        self.assertEqual(out["eleccion"], "b_aumentos")
        self.assertIn("faltan", out["configuraciones"]["a_rgb3"])
        self.assertNotIn("por_epoca", out["configuraciones"]["a_rgb3"])
        b = out["configuraciones"]["b_aumentos"]
        self.assertTrue(b["frente_a_base"]["convincente"])
        self.assertIn("sin_sesion_07", b["por_epoca"][60])

    def test_no_convincing_keeps_base(self):
        fill_store(self.root, L.BASE, self.samples, self.folds, (42, 7), quality=0.6,
                   wrong_every=2)
        # Mismo rendimiento que base: Δ = 0, que no supera la desviación entre pliegues.
        fill_store(self.root, L.CONFIGS["c_96"], self.samples, self.folds, (42, 7),
                   quality=0.6, wrong_every=2)
        out = RP.loso_summary(self.samples, self.folds, self.root, "datos", (42, 7),
                              log=lambda *_: None)
        self.assertEqual(out["eleccion"], "base")
        self.assertEqual(out["convincentes"], [])

    def test_thresholds_from_oof(self):
        fill_store(self.root, L.BASE, self.samples, self.folds, (42, 7), quality=0.9)
        out = RP.thresholds_from_oof(self.samples, self.folds, self.root, "datos", (42, 7),
                                     "base")
        self.assertEqual(out["epoch"], 60)
        # Con n = 36 por semilla, ni 0 FC baja el extremo de Wilson del 2 % (≈ 9,6 %):
        # la conservadora no es factible y se declara el uso de la regla de M2d.
        self.assertFalse(out["conservadora"]["factible"])
        self.assertIn("regla de M2d", out["origen"])
        for detail in out["detalle_por_semilla"]:
            self.assertEqual(detail["compuesta"]["false_confirmations"], 0)
            self.assertEqual(detail["recobrado_ic95"]["p"], 1.0)
        self.assertIn("min_crop_px", out["min_crop"])

    def test_conservative_feasible_with_enough_samples(self):
        ys = np.array([0, 1, 2, 3] * 60)
        yc = np.zeros(240, int)
        ps = np.eye(4)[ys] * 0.97 + 0.01
        pc = np.eye(3)[yc] * 0.97 + 0.01
        out = RP.conservative_thresholds([(ys, yc, ps, pc), (ys, yc, ps, pc)])
        self.assertTrue(out["factible"])
        self.assertEqual(out["recobrado_compuesto_medio"], 1.0)
        for counts in out["por_semilla"]:
            self.assertEqual(counts["false_confirmations"], 0)

    def test_conservative_infeasible_when_wrong(self):
        ys = np.array([0, 1, 2] * 10)
        ps = np.eye(4)[(ys + 1) % 3]  # siempre otra forma, con total confianza
        pc = np.eye(3)[np.zeros(30, int)]
        out = RP.conservative_thresholds([(ys, np.zeros(30, int), ps, pc)])
        self.assertFalse(out["factible"])


class DiagTest(unittest.TestCase):
    def test_features(self):
        s = make_sample("cubo", "rojo", "sesion_01", 1)
        sil = G.silhouette(s.crop)
        self.assertGreater(sil["fill"], 0.1)
        self.assertIsNotNone(sil["solidity"])
        blurred = cv2.GaussianBlur(s.crop, (9, 9), 3)
        self.assertLess(G.sharpness(blurred), G.sharpness(s.crop))
        self.assertFalse(G.touches_border(s))
        self.assertTrue(G.touches_border(replace(s, box=(0, 10, 20, 20))))

    def test_auc_and_bins(self):
        self.assertEqual(G.auc([2, 3], [0, 1]), 1.0)
        self.assertEqual(G.auc([1], [1]), 0.5)
        self.assertIsNone(G.auc([], [1]))
        self.assertEqual(G.bin_of(40, (0, 32, 48)), "[32,48)")
        acc = G.accuracy_by(["a", "a", "b"], [True, False, True])
        self.assertEqual((acc["a"]["k"], acc["a"]["n"]), (1, 2))

    def test_gallery_png(self):
        s = make_sample("prisma_triangular", "rojo", "sesion_01", 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "g.png"
            G.gallery([("prisma", [(s.crop, (0, 255, 0))] * 3)], path, "prueba")
            image = cv2.imread(str(path))
            self.assertIsNotNone(image)
            self.assertEqual(image.shape[1], 150 + G.GALLERY_PER_CLASS * G.TILE)


class ExternalTest(unittest.TestCase):
    def test_independence(self):
        meta = {"sesiones_entrenamiento": ["sesion_01"], "sesiones_seleccion": ["sesion_02"],
                "sesiones_consumidas": ["sesion_10"]}
        self.assertTrue(X.independence(meta, "sesion_12")["externa"])
        for used in ("sesion_01", "sesion_02", "sesion_10"):
            self.assertFalse(X.independence(meta, used)["externa"])
        old = X.independence({}, "sesion_12")
        self.assertFalse(old["verificable"])
        self.assertIsNone(old["externa"])

    def _meta_dir(self, tmp, sessions):
        meta = json.loads((FC_FIXTURE / "metadata.json").read_text(encoding="utf-8"))
        meta["sesiones_entrenamiento"] = sessions
        meta["sesiones_seleccion"] = sessions
        folder = Path(tmp) / "modelo"
        folder.mkdir()
        for p in FC_FIXTURE.iterdir():
            folder.joinpath(p.name).write_bytes(p.read_bytes())
        (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        return folder

    def test_refuses_training_session_and_labels_override(self):
        samples = dataset(("sesion_01",), per_combo=2)
        fake_fp = mock.Mock(return_value={"sha256": "x"})
        with tempfile.TemporaryDirectory() as tmp:
            model = self._meta_dir(tmp, ["sesion_01"])
            with mock.patch.object(X, "session_samples",
                                   return_value=(samples, mock.Mock(unreviewed_sessions=(), excluded={}))):
                with self.assertRaises(X.NotExternalError):
                    X.run(tmp, tmp, "sesion_01", model, fingerprint=fake_fp)
                report = X.run(tmp, tmp, "sesion_01", model, permitir_no_externa=True,
                               fingerprint=fake_fp)
        self.assertEqual(report["rotulo_no_prueba"], X.NOT_A_TEST)
        self.assertIn("NO ES UNA PRUEBA", X.markdown(report))

    def test_external_session_report(self):
        samples = dataset(("sesion_12",), per_combo=2)
        fake_fp = mock.Mock(return_value={"sha256": "x"})
        with tempfile.TemporaryDirectory() as tmp:
            model = self._meta_dir(tmp, ["sesion_01"])
            with mock.patch.object(X, "session_samples",
                                   return_value=(samples, mock.Mock(unreviewed_sessions=(), excluded={}))):
                report = X.run(tmp, tmp, "sesion_12", model, fingerprint=fake_fp)
        self.assertIsNone(report["rotulo_no_prueba"])
        res = report["resultado"]
        self.assertEqual(res["n"], len(samples))
        self.assertEqual(sum(res["n_por_combinacion"].values()), len(samples))
        self.assertEqual(res["a_umbrales"]["veto"]["estimador"], "lab_seg_kmeans")
        self.assertEqual(np.array(res["forma_argmax"]["matriz"]).sum(), len(samples))
        text = X.markdown(report)
        for part in ("Falsas confirmaciones compuestas", "n por combinación", "Matriz de forma"):
            self.assertIn(part, text)

    def test_unreviewed_session_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._meta_dir(tmp, ["sesion_01"])
            build = mock.Mock(unreviewed_sessions=("sesion_12",), excluded={})
            with mock.patch.object(X, "session_samples", return_value=([], build)), \
                    self.assertRaises(SystemExit) as ctx:
                X.run(tmp, tmp, "sesion_12", model,
                      fingerprint=mock.Mock(return_value={"sha256": "x"}))
            self.assertIn("revisión incompleta", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
