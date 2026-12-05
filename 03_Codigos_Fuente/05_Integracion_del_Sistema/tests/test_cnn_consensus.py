"""Pruebas de ai/shape_consensus.py (M2): consenso N/M puro, con reloj explícito."""

import unittest

from ai.shape_consensus import ShapeConsensus, vote
from app.contracts import (
    CLASS_LABELS,
    TRACK_STATES,
    UNKNOWN_LABEL,
    ModelIdentity,
    ObservationIdentity,
    ShapeClassification,
    TrackShape,
)

MODEL = ModelIdentity("m1", "a" * 64, "pp1-0011223344556677")
OTHER = ModelIdentity("m2", "b" * 64, "pp1-0011223344556677")


def ident(fid, t, gen="g1", rev=0, prov="fixture_prueba"):
    return ObservationIdentity(gen, fid, rev, t, prov)


def clf(idn, label, accepted=True, conf=0.9, track=1, model=MODEL):
    probs = {c: 0.0 for c in CLASS_LABELS}
    top = label if label in CLASS_LABELS else "cubo"
    probs[top] = conf
    rest = [c for c in CLASS_LABELS if c != top]
    for c in rest:
        probs[c] = (1 - conf) / len(rest)
    return ShapeClassification(idn, track, label if accepted else UNKNOWN_LABEL, probs, conf,
                               0.5, accepted, "prueba", model, 1.0)


class Feed:
    def __init__(self, n=3, m=5, min_crop=16, max_age=0.8):
        self.c = ShapeConsensus(MODEL, n, m, min_crop, max_age)
        self.t = 100.0
        self.fid = 0

    def step(self, label, accepted=True, crop=40, conf=0.9, track=1, dt=0.1, **scope):
        self.t += dt
        self.fid += 1
        idn = ident(self.fid, self.t, **scope)
        c = clf(idn, label, accepted, conf, track) if crop >= self.c.min_crop_px else None
        return self.c.update(idn, track, crop, c, self.t), idn


class VoteTest(unittest.TestCase):
    def test_table(self):
        cases = [
            (["cubo"] * 3, 3, "confirmada", "cubo"),
            (["no_objetivo"] * 3, 5, "rechazada", "no_objetivo"),
            (["cubo", "cubo"], 2, "pendiente", None),
            (["cubo", "cubo", "cilindro", "cilindro"], 5, "incierta", None),
            ([], 5, "incierta", None),
            ([], 1, "pendiente", None),
        ]
        for labels, window, state, label in cases:
            with self.subTest(labels=labels, window=window):
                self.assertEqual(vote(labels, 3, 5, window)[:2], (state, label))

    def test_tie_never_confirms(self):
        # N=2 de M=5: dos formas con 2 votos cada una ⇒ sin mayoría única.
        self.assertEqual(vote(["cubo", "cubo", "cilindro", "cilindro"], 2, 5, 5)[0], "incierta")


class ConsensusTest(unittest.TestCase):
    def test_pendiente_then_confirmada(self):
        f = Feed()
        states = [f.step("cubo")[0].state for _ in range(3)]
        self.assertEqual(states, ["pendiente", "pendiente", "confirmada"])
        shape, idn = f.step("cubo")
        self.assertEqual((shape.state, shape.label, shape.frames_agree), ("confirmada", "cubo", 4))
        self.assertAlmostEqual(shape.confidence, 0.9)
        self.assertEqual(shape.is_valid_for(idn, 1, MODEL, f.t, 0.8), (True, "ok"))

    def test_rejected_for_no_objetivo(self):
        f = Feed()
        for _ in range(3):
            shape, _ = f.step("no_objetivo")
        self.assertEqual((shape.state, shape.label), ("rechazada", "no_objetivo"))

    def test_incierta_without_majority(self):
        f = Feed()
        for label in ("cubo", "cilindro", "prisma_triangular", "cubo", "cilindro"):
            shape, _ = f.step(label)
        self.assertEqual((shape.state, shape.label), ("incierta", None))
        self.assertIsNone(shape.confidence)

    def test_unaccepted_frames_dilute_votes(self):
        f = Feed()
        f.step("cubo"), f.step("cubo")
        for _ in range(3):
            shape, _ = f.step("cubo", accepted=False)
        self.assertEqual(shape.state, "incierta")  # 2 votos aceptados en 5 fotogramas

    def test_insufficient_crop(self):
        f = Feed()
        shape, idn = f.step("cubo", crop=10)
        self.assertEqual((shape.state, shape.crop_px), ("insuficiente", 10))
        valid, code = shape.is_valid_for(idn, 1, MODEL, f.t, 0.8)
        self.assertFalse(valid)
        self.assertEqual(code, "sin_fuentes")
        for _ in range(3):
            f.step("cubo")
        shape, _ = f.step("cubo", crop=10)
        self.assertEqual(shape.state, "insuficiente")  # un recorte pequeño nunca confirma

    def test_expiry(self):
        f = Feed()
        for _ in range(3):
            f.step("cubo")
        shape, _ = f.step("cubo", dt=2.0)  # los votos anteriores caducan (max_age 0,8 s)
        self.assertEqual(shape.state, "pendiente")
        self.assertEqual(shape.frames_seen, 1)

    def test_scope_change_resets(self):
        f = Feed()
        for _ in range(3):
            f.step("cubo")
        for scope in ({"gen": "g2"}, {"gen": "g2", "rev": 1}, {"gen": "g2", "rev": 1, "prov": "camara_real"}):
            with self.subTest(scope=scope):
                shape, _ = f.step("cubo", **scope)
                self.assertEqual((shape.state, shape.frames_seen), ("pendiente", 1))
                self.assertEqual(shape.scope, (scope.get("gen", "g1"), scope.get("rev", 0),
                                               scope.get("prov", "fixture_prueba")))

    def test_lost_track_forgotten(self):
        f = Feed()
        for _ in range(3):
            f.step("cubo")
        f.c.forget_missing(("g1", 0, "fixture_prueba"), [2])
        shape, _ = f.step("cubo")
        self.assertEqual(shape.state, "pendiente")

    def test_tracks_are_independent(self):
        f = Feed()
        for _ in range(3):
            a, _ = f.step("cubo", track=1)
            b, _ = f.step("cilindro", track=2, dt=0.0)
        self.assertEqual((a.label, b.label), ("cubo", "cilindro"))

    def test_same_frame_votes_once(self):
        f = Feed()
        idn = ident(1, 100.0)
        for _ in range(4):
            shape = f.c.update(idn, 1, 40, clf(idn, "cubo"), 100.0)
        self.assertEqual((shape.state, shape.frames_seen), ("pendiente", 1))

    def test_other_model_or_frame_rejected(self):
        f = Feed()
        idn = ident(1, 100.0)
        with self.assertRaises(ValueError):
            f.c.update(idn, 1, 40, clf(idn, "cubo", model=OTHER), 100.0)
        with self.assertRaises(ValueError):
            f.c.update(idn, 1, 40, clf(ident(2, 100.0), "cubo"), 100.0)
        with self.assertRaises(TypeError):
            f.c.update(idn, 1, 40, None, 100.0)

    def test_sources_share_scope_and_validity_codes(self):
        f = Feed()
        for _ in range(3):
            shape, idn = f.step("cubo")
        self.assertTrue(all(s.scope == shape.scope for s in shape.sources))
        cases = {
            "track_distinto": (idn, 2, MODEL, f.t),
            "generacion_distinta": (ident(9, f.t, gen="g9"), 1, MODEL, f.t),
            "revision_visual_distinta": (ident(9, f.t, rev=3), 1, MODEL, f.t),
            "procedencia_distinta": (ident(9, f.t, prov="camara_real"), 1, MODEL, f.t),
            "modelo_distinto": (idn, 1, OTHER, f.t),
            "obsoleta": (idn, 1, MODEL, f.t + 5.0),
        }
        for code, (i, track, model, now) in cases.items():
            with self.subTest(code=code):
                self.assertEqual(shape.is_valid_for(i, track, model, now, 0.8), (False, code))

    def test_every_produced_state_is_a_valid_contract(self):
        f = Feed()
        seen = set()
        for label, accepted, crop in [("cubo", True, 40), ("cubo", True, 8), ("cilindro", True, 40),
                                      ("no_objetivo", True, 40), ("cubo", False, 40)] * 4:
            shape, _ = f.step(label, accepted, crop)
            self.assertIsInstance(shape, TrackShape)
            seen.add(shape.state)
        self.assertLessEqual(seen, set(TRACK_STATES) - {"sin_modelo"})

    def test_parameters_validated(self):
        with self.assertRaises(ValueError):
            ShapeConsensus(MODEL, 4, 3, 16, 0.8)
        with self.assertRaises(ValueError):
            ShapeConsensus(MODEL, 3, 5, 0, 0.8)
        with self.assertRaises(ValueError):
            ShapeConsensus(MODEL, 3, 5, 16, 0)
        with self.assertRaises(TypeError):
            ShapeConsensus("m", 3, 5, 16, 0.8)


if __name__ == "__main__":
    unittest.main()
