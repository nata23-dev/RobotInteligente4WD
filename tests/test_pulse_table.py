"""Pruebas de app/pulse_table.py (M1). Tablas sintéticas en directorios temporales."""

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from app.contracts import CORE_PATTERNS
from app.pulse_table import PATTERN_UNITS, PulseTable, validate


def point(ms, n=3, mean=None, std=0.2, drift_mean=0.1, drift_std=0.05):
    return {"ms": ms, "n": n, "mean": ms / 50.0 if mean is None else mean, "std": std,
            "drift_mean": drift_mean, "drift_std": drift_std}


def table(source="measured"):
    return {
        "schema_version": 1, "source": source, "date": "2026-11-29",
        "operator": "operador_sintetico", "surface": "sintetica", "battery_note": None,
        "effect_threshold": {"cm": 0.5, "deg": 2.0},
        "measurement_resolution": {"cm": 0.5, "deg": 1.0},
        "patterns": {
            name: {"unit": PATTERN_UNITS[name], "min_effective_ms": 100,
                   "points": [point(80), point(100), point(200), point(300)]}
            for name in CORE_PATTERNS
        },
    }


class ValidationTest(unittest.TestCase):
    def test_valid_measured(self):
        t = PulseTable(table())
        self.assertEqual(t.source, "measured")
        self.assertEqual(t.usable_patterns(), CORE_PATTERNS)
        self.assertEqual(t.measured_range("adelante"), (80, 300))

    def test_six_patterns_required_and_independent(self):
        for name in CORE_PATTERNS:
            data = table()
            del data["patterns"][name]
            with self.subTest(missing=name), self.assertRaises(ValueError):
                validate(data)
        data = table()
        data["patterns"]["diagonal_frente_izquierda"] = data["patterns"]["adelante"]
        with self.assertRaises(ValueError):
            validate(data)
        # Independencia: cambiar un patrón no afecta a los demás.
        data = table()
        data["patterns"]["girar_derecha"]["min_effective_ms"] = 300
        t = PulseTable(data)
        self.assertEqual(t.min_effective_ms("girar_derecha"), 300)
        self.assertEqual(t.min_effective_ms("girar_izquierda"), 100)

    def test_measured_requires_three_repetitions(self):
        data = table()
        data["patterns"]["atras"]["points"][1]["n"] = 2
        with self.assertRaises(ValueError):
            validate(data)
        data["source"] = "placeholder"
        validate(data)
        data["patterns"]["atras"]["points"][1]["n"] = 0
        with self.assertRaises(ValueError):
            validate(data)

    def test_ms_strictly_increasing_and_in_range(self):
        for points in ([point(100), point(100)], [point(200), point(100)], [point(40)],
                       [point(710)], [dict(point(100), ms=100.0)]):
            data = table()
            data["patterns"]["derecha"]["points"] = points
            data["patterns"]["derecha"]["min_effective_ms"] = None
            with self.subTest(points=[p["ms"] for p in points]), self.assertRaises(ValueError):
                validate(data)

    def test_field_errors(self):
        cases = [
            lambda d: d.update(schema_version=3),
            lambda d: d.update(source="estimada"),
            lambda d: d.update(date="29/11/2026"),
            lambda d: d.update(extra=1),
            lambda d: d.pop("operator"),
            lambda d: d.update(operator=5),
            lambda d: d.update(effect_threshold={"cm": 0.5}),
            lambda d: d.update(measurement_resolution={"cm": 0, "deg": 1.0}),
            lambda d: d["patterns"]["adelante"].update(unit="deg"),
            lambda d: d["patterns"]["girar_izquierda"].update(unit="cm"),
            lambda d: d["patterns"]["adelante"].update(extra=1),
            lambda d: d["patterns"]["adelante"]["points"][0].update(std=-0.1),
            lambda d: d["patterns"]["adelante"]["points"][0].update(drift_std=-1),
            lambda d: d["patterns"]["adelante"]["points"][0].update(mean=math.nan),
            lambda d: d["patterns"]["adelante"]["points"][0].pop("drift_mean"),
            lambda d: d["patterns"]["adelante"].update(min_effective_ms=40),
            lambda d: d["patterns"]["adelante"].update(min_effective_ms=400),  # fuera del rango
            lambda d: d["patterns"]["adelante"].update(min_effective_ms=100.0),
            lambda d: d["patterns"]["adelante"].update(points=[]),
            lambda d: d.update(patterns=[]),
        ]
        for i, fn in enumerate(cases):
            data = table()
            fn(data)
            with self.subTest(case=i), self.assertRaises(ValueError):
                validate(data)

    def test_unusable_pattern(self):
        data = table()
        data["patterns"]["izquierda"]["min_effective_ms"] = None
        data["patterns"]["derecha"] = {"unit": "cm", "min_effective_ms": None, "points": []}
        t = PulseTable(data)
        self.assertNotIn("izquierda", t.usable_patterns())
        self.assertNotIn("derecha", t.usable_patterns())
        self.assertIsNone(t.min_effective_ms("izquierda"))
        self.assertIsNone(t.predict("izquierda", 100))
        self.assertIsNone(t.measured_range("derecha"))

    def test_unknown_pattern_query(self):
        with self.assertRaises(ValueError):
            PulseTable(table()).predict("diagonal_atras_derecha", 100)


class PredictTest(unittest.TestCase):
    def setUp(self):
        data = table()
        data["patterns"]["adelante"]["points"] = [
            point(80, mean=1.0, std=0.2), point(100, mean=2.0, std=0.4),
            point(200, mean=6.0, std=0.4, drift_mean=0.5)]
        self.t = PulseTable(data)

    def test_exact_point(self):
        p = self.t.predict("adelante", 100)
        self.assertTrue(p.exact)
        self.assertEqual((p.mean, p.std, p.unit, p.source), (2.0, 0.4, "cm", "measured"))
        self.assertTrue(p.effective)

    def test_linear_interpolation_inside_range(self):
        p = self.t.predict("adelante", 150)
        self.assertFalse(p.exact)
        self.assertAlmostEqual(p.mean, 4.0)
        self.assertAlmostEqual(p.drift_mean, 0.3)
        p = self.t.predict("adelante", 90)
        self.assertAlmostEqual(p.mean, 1.5)
        self.assertAlmostEqual(p.std, 0.3)
        self.assertFalse(p.effective)  # 90 < min_effective_ms = 100

    def test_never_extrapolates(self):
        for ms in (50, 79, 201, 700):
            with self.subTest(ms=ms):
                self.assertIsNone(self.t.predict("adelante", ms))
        self.assertEqual(self.t.predict("adelante", 80).mean, 1.0)
        self.assertEqual(self.t.predict("adelante", 200).mean, 6.0)

    def test_ms_type(self):
        with self.assertRaises(TypeError):
            self.t.predict("adelante", 100.0)

    def test_read_only(self):
        with self.assertRaises(AttributeError):
            self.t.source = "measured"
        with self.assertRaises(TypeError):
            self.t._data["source"] = "x"
        with self.assertRaises(TypeError):
            self.t._data["patterns"]["adelante"]["points"][0]["ms"] = 1


class PlaceholderTest(unittest.TestCase):
    def test_placeholder_only_in_simulation(self):
        t = PulseTable.placeholder()
        self.assertEqual(t.source, "placeholder")
        self.assertIn("FICTICIA", t.to_jsonable()["battery_note"])
        self.assertTrue(t.allowed_for(True))
        self.assertFalse(t.allowed_for(False))
        self.assertEqual(t.usable_patterns(), CORE_PATTERNS)
        with self.assertRaises(TypeError):
            t.allowed_for(None)

    def test_measured_allowed_everywhere(self):
        t = PulseTable(table())
        self.assertTrue(t.allowed_for(True))
        self.assertTrue(t.allowed_for(False))


class LoadTest(unittest.TestCase):
    def test_load_roundtrip_and_no_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pulse_table.json"
            path.write_text(json.dumps(table()), encoding="utf-8")
            before = path.read_bytes()
            t = PulseTable.load(path)
            self.assertEqual(t.to_jsonable(), validate(table()))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["pulse_table.json"])

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                PulseTable.load(Path(temp) / "no_existe.json")
            self.assertEqual(list(Path(temp).iterdir()), [])
            bad = Path(temp) / "mala.json"
            bad.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                PulseTable.load(bad)

    def test_source_data_not_aliased(self):
        data = table()
        t = PulseTable(data)
        original = copy.deepcopy(t.to_jsonable())
        data["patterns"]["adelante"]["points"][0]["mean"] = 999
        self.assertEqual(t.to_jsonable(), original)


if __name__ == "__main__":
    unittest.main()
