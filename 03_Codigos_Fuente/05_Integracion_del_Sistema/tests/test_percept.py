"""Pruebas de ai/percept.py (M4) con datos sintéticos (sin imágenes)."""

import ast
import math
from pathlib import Path
import unittest

from ai.perception import Marker, ObjectDetection
from ai.percept import PerceptBuilder, horizontal_error
from app.contract_adapters import destination_for_shape
from app.contracts import ModelIdentity, ObservationIdentity, Percept, TrackShape
from app.models import Observation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ModelIdentity("v1", "a" * 64, "pp1-0011223344556677")


def det(track_id=1, cx=160.0, cy=120.0, w=40, h=40, area_ratio=None, color="rojo",
        confirmed=True, valid=True):
    # Caja (x, y, ancho, alto) dentro de la imagen; con NaN se usa una caja fija.
    finite = math.isfinite(cx) and math.isfinite(cy)
    x, y = (max(0, int(cx - w / 2)), max(0, int(cy - h / 2))) if finite else (0, 0)
    ratio = (w * h) / (320 * 240) if area_ratio is None else area_ratio
    return ObjectDetection(color, (x, y, w, h), (cx, cy), w * h, ratio, (cx / 319, cy / 239),
                           0.0, math.sqrt(abs(ratio)), 1.0, track_id=track_id, confirmed=confirmed,
                           stable_centroid=(cx, cy), valid=valid)


def marker(mid=0, cx=160.0, side=40.0, station="Cubos", valid=True):
    corners = ((cx - 20, 100.0), (cx + 20, 100.0), (cx + 20, 140.0), (cx - 20, 140.0))
    return Marker(mid, corners, (cx, 120.0), side, (cx / 319, 0.5), 0.0, station, valid)


def obs(objects=(), markers=(), frame_id=1, generation="g1", revision=0, received_at=100.0,
        dims=(320, 240), processing_ms=4.0):
    return Observation(frame_id=frame_id, generation=generation, received_at=received_at,
                       dimensions=dims, processing_ms=processing_ms, objects=tuple(objects),
                       markers=tuple(markers), vision_revision=revision)


def confirmed_shape(identity, track_id=1, label="cubo"):
    return TrackShape(track_id, identity.generation, identity.vision_revision,
                      identity.provenance, MODEL, "confirmada", label, 0.9, 3, 3, 40, (identity,))


class FormulaTest(unittest.TestCase):
    def setUp(self):
        self.builder = PerceptBuilder()

    def test_ex_size_bottom_roi(self):
        p = self.builder.build(obs([det(cx=240.0, cy=200.0, w=40, h=20)]), "fixture_prueba", {})
        self.assertIsInstance(p, Percept)
        t = p.targets[0]
        self.assertAlmostEqual(t.ex, (240 - 160) / 160)
        self.assertAlmostEqual(t.size_norm, math.sqrt(800 / 76800))
        self.assertAlmostEqual(t.bottom_y, (190 + 20) / 240)
        self.assertFalse(t.in_grip_roi)  # x = 0,75 fuera de [0,35, 0,65]
        p = PerceptBuilder().build(obs([det(cx=160.0, cy=200.0)]), "fixture_prueba", {})
        self.assertTrue(p.targets[0].in_grip_roi)
        self.assertEqual(p.perception_ms, 4.0)

    def test_edges_and_clipping(self):
        p = self.builder.build(obs([det(cx=0.0, cy=0.0, w=2, h=2)]), "fixture_prueba", {})
        self.assertAlmostEqual(p.targets[0].ex, -1.0)
        p = PerceptBuilder(x_target=1.0).build(obs([det(cx=0.0)]), "fixture_prueba", {})
        self.assertEqual(p.targets[0].ex, -2.0)  # (0 − 320)/160 = −2
        p = PerceptBuilder(x_target=0.0).build(obs([det(cx=320.0)]), "fixture_prueba", {})
        self.assertEqual(p.targets[0].ex, 2.0)
        self.assertEqual(horizontal_error(1000.0, 320, 0.0), 2.0)  # recorte
        p = PerceptBuilder().build(obs([det(area_ratio=4.0, cy=230.0, h=40)]), "fixture_prueba", {})
        self.assertEqual(p.targets[0].size_norm, 1.5)
        self.assertEqual(p.targets[0].bottom_y, 1.0)

    def test_minimal_image(self):
        o = obs([ObjectDetection("rojo", (0, 0, 1, 1), (0.5, 0.5), 1, 1.0, (0.5, 0.5), 0.0, 1.0,
                                 1.0, track_id=3, confirmed=True)], dims=(1, 1))
        t = PerceptBuilder().build(o, "fixture_prueba", {}).targets[0]
        self.assertEqual((t.ex, t.size_norm, t.bottom_y), (0.0, 1.0, 1.0))
        self.assertFalse(t.in_grip_roi)

    def test_x_target_other_than_center(self):
        p = PerceptBuilder(x_target=0.6).build(obs([det(cx=192.0)]), "fixture_prueba", {})
        self.assertAlmostEqual(p.targets[0].ex, 0.0)
        p = PerceptBuilder(x_target=0.25).build(obs([det(cx=160.0)]), "fixture_prueba", {})
        self.assertAlmostEqual(p.targets[0].ex, 0.5)

    def test_roi_borders_inclusive(self):
        b = PerceptBuilder(grip_roi=(0.25, 0.5, 0.5, 0.5))
        p = b.build(obs([det(1, cx=80.0, cy=120.0), det(2, cx=79.0, cy=120.0)]),
                    "fixture_prueba", {})
        self.assertTrue(p.target(1).in_grip_roi)
        self.assertFalse(p.target(2).in_grip_roi)

    def test_markers(self):
        p = self.builder.build(obs(markers=[marker(1, cx=80.0, side=96.0, station="Cilindros"),
                                            marker(7, station=None, valid=False)]),
                               "fixture_prueba", {})
        m = p.markers[0]
        self.assertEqual((m.id, m.station, m.valid), (1, "Cilindros", True))
        self.assertAlmostEqual(m.ex, -0.5)
        self.assertAlmostEqual(m.size_norm, 96 / math.sqrt(320 * 240))
        self.assertFalse(p.markers[1].valid)
        p = self.builder.build(obs(markers=[marker(side=5000.0)], frame_id=2), "fixture_prueba", {})
        self.assertEqual(p.markers[0].size_norm, 1.5)

    def test_skips_untracked_and_invalid(self):
        p = self.builder.build(obs([det(None), det(2, valid=False), det(3)]), "fixture_prueba", {})
        self.assertEqual([t.track_id for t in p.targets], [3])


class IdentityAndShapeTest(unittest.TestCase):
    def test_identity_uses_reception_time_and_provenance(self):
        p = PerceptBuilder().build(obs(received_at=55.5, frame_id=9, revision=2), "camara_real",
                                   {}, content_digest="ab12")
        self.assertEqual(p.identity, ObservationIdentity("g1", 9, 2, 55.5, "camara_real", "ab12"))

    def test_default_sin_modelo_never_invents(self):
        t = PerceptBuilder().build(obs([det()]), "fixture_prueba", {}).targets[0]
        self.assertEqual(t.shape.state, "sin_modelo")
        self.assertIsNone(t.shape.model)
        self.assertIsNone(t.shape.label)
        self.assertIsNone(t.shape.confidence)
        self.assertEqual((t.shape.sources, t.shape.frames_seen), ((), 0))

    def test_valid_shape_is_used(self):
        o = obs([det()])
        ident = ObservationIdentity("g1", 1, 0, 100.0, "fixture_prueba")
        shape = confirmed_shape(ident)
        t = PerceptBuilder().build(o, "fixture_prueba", {1: shape}).targets[0]
        self.assertIs(t.shape, shape)

    def test_foreign_shape_is_discarded(self):
        ident_other = ObservationIdentity("g0", 1, 0, 100.0, "fixture_prueba")
        ident = ObservationIdentity("g1", 1, 0, 100.0, "fixture_prueba")
        cases = {
            "otra_generacion": {1: confirmed_shape(ident_other)},
            "otro_track": {1: confirmed_shape(ident, track_id=2)},
            "otra_revision": {1: confirmed_shape(ObservationIdentity("g1", 1, 5, 100.0,
                                                                      "fixture_prueba"))},
            "otra_procedencia": {1: confirmed_shape(ObservationIdentity("g1", 1, 0, 100.0,
                                                                         "camara_real"))},
        }
        for name, shapes in cases.items():
            with self.subTest(name):
                b = PerceptBuilder()
                p, diag = b.build_with_diagnostics(obs([det()]), "fixture_prueba", shapes)
                self.assertEqual(p.targets[0].shape.state, "sin_modelo")
                self.assertTrue(any("descartado" in d for d in diag))
                self.assertEqual(b.last_diagnostics, diag)

    def test_shape_wrong_type(self):
        with self.assertRaises(TypeError):
            PerceptBuilder().build(obs([det()]), "fixture_prueba", {1: "cubo"})


class ConfirmedFramesTest(unittest.TestCase):
    def test_counts_consecutive_and_resets(self):
        b = PerceptBuilder()
        counts = [b.build(obs([det()], frame_id=i), "fixture_prueba", {}).targets[0].confirmed_frames
                  for i in range(1, 4)]
        self.assertEqual(counts, [1, 2, 3])
        # Fotograma repetido o atrasado: no suma.
        self.assertEqual(b.build(obs([det()], frame_id=3), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 3)
        self.assertEqual(b.build(obs([det()], frame_id=2), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 3)
        # Perder el track lo reinicia.
        b.build(obs([], frame_id=4), "fixture_prueba", {})
        self.assertEqual(b.build(obs([det()], frame_id=5), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 1)
        # Sin confirmar por el seguimiento: 0 y reinicia.
        self.assertEqual(b.build(obs([det(confirmed=False)], frame_id=6), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 0)
        self.assertEqual(b.build(obs([det()], frame_id=7), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 1)

    def test_scope_change_resets(self):
        for change in ({"generation": "g2"}, {"revision": 1}):
            with self.subTest(change):
                b = PerceptBuilder()
                for i in (1, 2):
                    b.build(obs([det()], frame_id=i), "fixture_prueba", {})
                p = b.build(obs([det()], frame_id=3, **change), "fixture_prueba", {})
                self.assertEqual(p.targets[0].confirmed_frames, 1)
        b = PerceptBuilder()
        b.build(obs([det()], frame_id=1), "fixture_prueba", {})
        b.build(obs([det()], frame_id=2), "fixture_prueba", {})
        self.assertEqual(b.build(obs([det()], frame_id=3), "camara_real", {})
                         .targets[0].confirmed_frames, 1)
        b.reset()
        self.assertEqual(b.build(obs([det()], frame_id=4), "camara_real", {})
                         .targets[0].confirmed_frames, 1)

    def test_min_confirmed_filter(self):
        b = PerceptBuilder(min_confirmed_frames=2)
        p, diag = b.build_with_diagnostics(obs([det()], frame_id=1), "fixture_prueba", {})
        self.assertEqual(p.targets, ())
        self.assertTrue(diag)
        self.assertEqual(len(b.build(obs([det()], frame_id=2), "fixture_prueba", {}).targets), 1)


class InvalidInputTest(unittest.TestCase):
    def test_invalid_inputs_raise(self):
        b = PerceptBuilder()
        bad = [
            (obs(dims=()), ValueError),
            (obs(dims=(0, 240)), ValueError),
            (obs(dims=(320.0, 240)), TypeError),
            (obs([det(cx=float("nan"))]), ValueError),
            (obs([det(area_ratio=float("inf"))]), ValueError),
            (obs([det(area_ratio=-0.1)]), ValueError),
            (obs([det(color="incierto")]), ValueError),
            (obs(generation=""), ValueError),
            (obs(frame_id=None), ValueError),
            (obs(processing_ms=float("nan")), ValueError),
            (obs(markers=[marker(side=float("nan"))]), ValueError),
            (obs(received_at=float("nan")), ValueError),
        ]
        for o, error in bad:
            with self.subTest(o=o), self.assertRaises(error):
                b.build(o, "fixture_prueba", {})
        with self.assertRaises(ValueError):
            b.build(obs(), "otra_cosa", {})
        with self.assertRaises(TypeError):
            b.build(obs(), "fixture_prueba", [])
        for kwargs in ({"x_target": 1.5}, {"x_target": float("nan")},
                       {"grip_roi": (0.9, 0.9, 0.5, 0.5)}, {"grip_roi": (0, 0, 0, 1)},
                       {"min_confirmed_frames": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                PerceptBuilder(**kwargs)

    def test_failed_build_does_not_change_counters(self):
        b = PerceptBuilder()
        b.build(obs([det()], frame_id=1), "fixture_prueba", {})
        with self.assertRaises(ValueError):
            b.build(obs([det(), det(2, cx=float("nan"))], frame_id=2), "fixture_prueba", {})
        self.assertEqual(b.build(obs([det()], frame_id=2), "fixture_prueba", {})
                         .targets[0].confirmed_frames, 2)


class ColorIndependenceTest(unittest.TestCase):
    def test_color_never_changes_geometry_or_destination(self):
        results = []
        for color in ("rojo", "verde", "azul"):
            ident = ObservationIdentity("g1", 1, 0, 100.0, "fixture_prueba")
            t = PerceptBuilder().build(obs([det(color=color, cx=200.0, cy=180.0)]),
                                       "fixture_prueba", {1: confirmed_shape(ident)}).targets[0]
            self.assertEqual(t.color, color)
            results.append((t.ex, t.size_norm, t.bottom_y, t.in_grip_roi, t.confirmed_frames,
                            destination_for_shape(t.shape.label)))
        self.assertEqual(len(set(results)), 1)


class IndependenceTest(unittest.TestCase):
    def test_static_imports(self):
        tree = ast.parse((ROOT / "ai/percept.py").read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots.add(node.module or "")
        forbidden = ("hardware", "control", "ui", "ai.fuzzy", "cv2", "ai.perception", "time",
                     "random")
        for name in roots:
            for bad in forbidden:
                self.assertFalse(name == bad or name.startswith(bad + "."), name)


if __name__ == "__main__":
    unittest.main()
