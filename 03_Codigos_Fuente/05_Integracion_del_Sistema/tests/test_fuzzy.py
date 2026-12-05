"""Pruebas del controlador difuso Mamdani (M3): ai/fuzzy.py y ai/fuzzy_rules.py.

Lógica pura con datos sintéticos en memoria; el script de curvas escribe solo en
un directorio temporal. Ninguna prueba toca hardware, red, dataset ni
configuración local. Las rejillas son deterministas (sin ``random``).
"""

import ast
import copy
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from ai import fuzzy as fz
from ai import fuzzy_rules as fr
from ai.fuzzy import FuzzyController, default_config, validate_config
from app.contracts import (
    CORE_PATTERNS,
    FUZZY_STATUSES,
    PROFILES,
    PULSE_MS_MAX,
    PULSE_MS_MIN,
    FuzzyInput,
    FuzzyOutput,
    LastMotion,
    MotionCaps,
)

ROOT = Path(__file__).resolve().parents[1]
ALL = CORE_PATTERNS
UNIFORM = {p: 50 for p in ALL}


def caps(max_ms=700, allowed=ALL):
    return MotionCaps(max_ms=max_ms, allowed_patterns=tuple(allowed))


def fin(profile="aproximacion", ex=0.0, proximity=0.3, max_ms=700, allowed=ALL,
        me=None, last=None):
    return FuzzyInput(profile=profile, ex=ex, proximity=proximity, caps=caps(max_ms, allowed),
                      min_effective_ms=UNIFORM if me is None else me, last=last)


def last(pattern="izquierda", ms=100, ex_before=-0.3, ex_after=-0.2,
         proximity_before=0.3, proximity_after=0.3):
    return LastMotion(pattern=pattern, ms=ms, ex_before=ex_before, ex_after=ex_after,
                      proximity_before=proximity_before, proximity_after=proximity_after)


FC = FuzzyController()

# Rejilla de propiedades (determinista).
_HALF = (0.04, 0.08, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8, 1.2, 2.0)
GRID_EX = tuple(sorted({-x for x in _HALF} | {0.0} | set(_HALF)))
GRID_PROX = tuple(float(p) for p in np.round(np.linspace(0.0, 1.0, 11), 6)) + (None,)
GRID_CAPS = tuple(
    (m, a)
    for m in (60, 200, 700)
    for a in (
        ALL,
        ("adelante", "girar_izquierda", "girar_derecha"),
        ("izquierda", "derecha", "adelante"),
        ("izquierda", "derecha", "girar_izquierda", "girar_derecha"),
    )
)
GRID_ME = (
    UNIFORM,
    {"adelante": 80, "izquierda": 150, "derecha": 150, "girar_izquierda": 60,
     "girar_derecha": 60, "atras": 90},
    {"adelante": 70, "girar_izquierda": 90},  # tabla parcial: patrones sin medición
)


def grid():
    for profile, ex, p, (m, a), me in itertools.product(
        PROFILES, GRID_EX, GRID_PROX, GRID_CAPS, GRID_ME
    ):
        fi = FuzzyInput(profile=profile, ex=ex, proximity=p, caps=caps(m, a),
                        min_effective_ms=me, last=None)
        yield fi, FC(fi)


_GRID_CACHE = []


def cached_grid():
    if not _GRID_CACHE:
        _GRID_CACHE.extend(grid())
    return _GRID_CACHE


# ---------------------------------------------------------------------------
# 1. Pertenencias
# ---------------------------------------------------------------------------


class MembershipTests(unittest.TestCase):
    def setUp(self):
        self.cfg = default_config()

    def _check_terms(self, params, names, lo, hi):
        xs = np.linspace(lo, hi, 4001)
        degrees = np.vstack([fr.trapezoid(xs, *params[t]) for t in names])
        self.assertTrue(np.all(degrees >= 0.0) and np.all(degrees <= 1.0))
        self.assertTrue(np.all(degrees.max(axis=0) > 0.0), "cobertura completa")
        self.assertTrue(np.all(degrees.sum(axis=0) > 0.0), "suma de grados > 0")
        for i in range(len(names) - 1):
            overlap = np.minimum(degrees[i], degrees[i + 1]).max()
            self.assertGreaterEqual(overlap, fr.MIN_OVERLAP, f"{names[i]}/{names[i + 1]}")

    def test_coverage_overlap_and_range(self):
        self._check_terms(self.cfg["ex_terms"], fr.EX_TERMS, *fr.EX_UNIVERSE)
        self._check_terms(self.cfg["proximity_terms"], fr.PROXIMITY_TERMS,
                          *fr.PROXIMITY_UNIVERSE)
        self._check_terms(self.cfg["duration_terms"], fr.DURATION_TERMS, *fr.DURATION_UNIVERSE)

    def test_ex_symmetry(self):
        xs = np.linspace(0.0, 2.0, 801)
        t = self.cfg["ex_terms"]
        for left, right in (("izq_lejos", "der_lejos"), ("izq_cerca", "der_cerca")):
            np.testing.assert_allclose(fr.trapezoid(-xs, *t[left]), fr.trapezoid(xs, *t[right]))
        np.testing.assert_allclose(fr.trapezoid(-xs, *t["centrado"]),
                                   fr.trapezoid(xs, *t["centrado"]))

    def test_side_terms_never_cross_zero(self):
        for name, points in self.cfg["ex_terms"].items():
            if name.startswith("izq_"):
                self.assertLessEqual(points[3], 0.0)
            if name.startswith("der_"):
                self.assertGreaterEqual(points[0], 0.0)

    def test_scalar_and_vector_trapezoid_agree(self):
        xs = np.linspace(-2.0, 2.0, 1601)
        for params in default_config()["ex_terms"].values():
            np.testing.assert_allclose(fr.trapezoid(xs, *params),
                                       [fr.trapezoid_scalar(float(x), *params) for x in xs])

    def test_trapezoid_scalar_and_shoulders(self):
        self.assertEqual(float(fr.trapezoid(-2.0, -2, -2, -0.8, -0.35)), 1.0)
        self.assertEqual(float(fr.trapezoid(0.5, 0, 0.5, 0.5, 1)), 1.0)
        self.assertAlmostEqual(float(fr.trapezoid(0.25, 0, 0.5, 0.5, 1)), 0.5)
        self.assertEqual(float(fr.trapezoid(1.5, 0, 0.5, 0.5, 1)), 0.0)

    def test_trace_memberships_cover_all_variables(self):
        out = FC(fin(ex=-0.3, proximity=0.5))
        m = out.trace.memberships
        self.assertEqual(set(m[fr.VAR_EX]), set(fr.EX_TERMS))
        self.assertEqual(set(m[fr.VAR_PROXIMITY]), set(fr.PROXIMITY_TERMS))
        self.assertEqual(set(m[fr.VAR_OVERSHOOT]), set(fr.OVERSHOOT_TERMS))
        self.assertEqual(set(m[fr.VAR_SIGN]), set(fr.SIGN_TERMS))
        self.assertEqual(set(m[fr.VAR_PROFILE]), set(PROFILES))


# ---------------------------------------------------------------------------
# 2. Reglas
# ---------------------------------------------------------------------------

EXPECTED_RULES = {
    "avance_cerca": ({"ex/centrado", "proximidad/cerca", "sobrepaso/no"}, "adelante/muy_corta"),
    "avance_lejos": ({"ex/centrado", "proximidad/lejos", "sobrepaso/no"}, "adelante/larga"),
    "avance_media": ({"ex/centrado", "proximidad/media", "sobrepaso/no"}, "adelante/corta"),
    "giro_der_lejos": ({"ex/der_lejos"}, "girar_derecha/larga"),
    "giro_der_lejos_en_rango": ({"ex/der_lejos", "proximidad/en_rango"},
                                "girar_derecha/muy_corta"),
    "giro_der_respaldo": ({"ex/der_cerca"}, "girar_derecha/muy_corta"),
    "giro_der_transicion": ({"ex/der_lejos", "ex/der_cerca"}, "girar_derecha/corta"),
    "giro_izq_lejos": ({"ex/izq_lejos"}, "girar_izquierda/larga"),
    "giro_izq_lejos_en_rango": ({"ex/izq_lejos", "proximidad/en_rango"},
                                "girar_izquierda/muy_corta"),
    "giro_izq_respaldo": ({"ex/izq_cerca"}, "girar_izquierda/muy_corta"),
    "giro_izq_transicion": ({"ex/izq_lejos", "ex/izq_cerca"}, "girar_izquierda/corta"),
    "lateral_der_cerca": ({"ex/der_cerca"}, "derecha/corta"),
    "lateral_der_en_rango": ({"ex/der_cerca", "proximidad/en_rango"}, "derecha/muy_corta"),
    "lateral_der_fino": ({"signo/der", "ex/centrado"}, "derecha/muy_corta"),
    "lateral_der_respaldo": ({"ex/der_lejos"}, "derecha/media"),
    "lateral_izq_cerca": ({"ex/izq_cerca"}, "izquierda/corta"),
    "lateral_izq_en_rango": ({"ex/izq_cerca", "proximidad/en_rango"}, "izquierda/muy_corta"),
    "lateral_izq_fino": ({"signo/izq", "ex/centrado"}, "izquierda/muy_corta"),
    "lateral_izq_respaldo": ({"ex/izq_lejos"}, "izquierda/media"),
    "retroceso_sobrepaso_cerca": ({"sobrepaso/si", "proximidad/cerca"}, "atras/muy_corta"),
    "retroceso_sobrepaso_en_rango": ({"sobrepaso/si", "proximidad/en_rango"}, "atras/corta"),
    "retroceso_sobrepaso_media": ({"sobrepaso/si", "proximidad/media"}, "atras/muy_corta"),
}


class RuleBaseTests(unittest.TestCase):
    def test_ids_unique_and_short(self):
        ids = [r.rule_id for r in fr.RULES]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(0 < len(i) <= 64 for i in ids))
        self.assertGreaterEqual(len(ids), 20)
        self.assertEqual(ids, sorted(ids))

    def test_structure_is_consistent(self):
        fr.check_rules()
        bad = fr.Rule("x", (("ex", "inexistente"),), "adelante", "larga", 1.0,
                      fr.KIND_ADVANCE, "d")
        with self.assertRaisesRegex(ValueError, "término inexistente"):
            fr.check_rules((bad,))
        crossed = fr.Rule("y", (("ex", "izq_cerca"),), "derecha", "corta", 1.0,
                          fr.KIND_CORRECTION, "d")
        with self.assertRaisesRegex(ValueError, "patrón derecho"):
            fr.check_rules((crossed,))
        dup = fr.RULES[0]
        with self.assertRaisesRegex(ValueError, "repetido"):
            fr.check_rules((dup, dup))

    def test_expected_rule_table(self):
        actual = {r.rule_id: ({f"{v}/{t}" for v, t in r.antecedents}, r.consequent)
                  for r in fr.RULES}
        self.assertEqual(actual, EXPECTED_RULES)

    def test_sign_table_is_the_only_mapping(self):
        self.assertEqual(dict(fr.SIGN_TO_PATTERN["izq"]),
                         {"lateral": "izquierda", "giro": "girar_izquierda"})
        self.assertEqual(dict(fr.SIGN_TO_PATTERN["der"]),
                         {"lateral": "derecha", "giro": "girar_derecha"})
        for rule in fr.RULES:
            if rule.pattern in fr.LEFT_PATTERNS:
                self.assertIn("_izq_", f"_{rule.rule_id}_")
            if rule.pattern in fr.RIGHT_PATTERNS:
                self.assertIn("_der_", f"_{rule.rule_id}_")

    def _fired(self, out):
        return {f.rule_id for f in out.trace.fired_rules}

    def test_key_rule_cases(self):
        cases = [
            (fin("alineacion", ex=-1.5, proximity=None), "giro_izq_lejos", "girar_izquierda"),
            (fin("alineacion", ex=1.5, proximity=None), "giro_der_lejos", "girar_derecha"),
            (fin("alineacion", ex=-0.15, proximity=None), "lateral_izq_fino", "izquierda"),
            (fin("alineacion", ex=0.35, proximity=None), "lateral_der_cerca", "derecha"),
            (fin("aproximacion", ex=0.0, proximity=0.1), "avance_lejos", "adelante"),
            (fin("aproximacion", ex=0.0, proximity=0.45), "avance_media", "adelante"),
            (fin("aproximacion", ex=0.0, proximity=0.72), "avance_cerca", "adelante"),
            (fin("final", ex=-1.5, proximity=0.3), "lateral_izq_respaldo", "izquierda"),
            (fin("alineacion", ex=-0.3, proximity=None, allowed=("girar_izquierda",)),
             "giro_izq_respaldo", "girar_izquierda"),
            (fin("aproximacion", ex=-0.3, proximity=1.0), "lateral_izq_en_rango", "izquierda"),
            (fin("aproximacion", ex=-1.5, proximity=1.0), "giro_izq_lejos_en_rango",
             "girar_izquierda"),
            (fin("alineacion", ex=-0.6, proximity=None), "giro_izq_transicion", None),
        ]
        for fi, rule_id, pattern in cases:
            with self.subTest(rule=rule_id):
                out = FC(fi)
                self.assertIn(rule_id, self._fired(out))
                if pattern is not None:
                    self.assertEqual(out.status, "mover")
                    self.assertEqual(out.motion.pattern, pattern)

    def test_recovery_rules_need_overshoot(self):
        ov = last("adelante", 100, 0.0, 0.0, 0.9, 0.8)
        out = FC(fin("aproximacion", ex=0.0, proximity=0.8, last=ov))
        self.assertIn("retroceso_sobrepaso_cerca", self._fired(out))
        self.assertEqual(out.motion.pattern, "atras")
        out = FC(fin("aproximacion", ex=0.0, proximity=0.8))
        self.assertFalse({r for r in self._fired(out) if r.startswith("retroceso")})
        self.assertNotEqual(out.motion.pattern, "atras")


# ---------------------------------------------------------------------------
# 3. Propiedades sobre rejilla
# ---------------------------------------------------------------------------


class GridPropertyTests(unittest.TestCase):
    def test_grid_size(self):
        self.assertGreaterEqual(len(cached_grid()), 5000)

    def test_status_contract_and_bounds(self):
        for fi, out in cached_grid():
            self.assertIsInstance(out, FuzzyOutput)
            self.assertIn(out.status, FUZZY_STATUSES)
            if out.status != "mover":
                self.assertIsNone(out.motion)
                continue
            m = out.motion
            usable = set(fi.caps.allowed_patterns) & set(fi.min_effective_ms)
            self.assertIn(m.pattern, usable)
            self.assertIn(m.pattern, fr.PROFILE_PATTERNS[fi.profile])
            top = out.trace.aggregated_summary["tope_efectivo_ms"]
            self.assertGreaterEqual(m.ms, fi.min_effective_ms[m.pattern])
            self.assertLessEqual(m.ms, top + 1e-9)
            self.assertLessEqual(m.ms, fi.caps.max_ms)
            self.assertGreaterEqual(m.ms, PULSE_MS_MIN)
            self.assertLessEqual(m.ms, PULSE_MS_MAX)
            self.assertNotEqual(m.ms, 0)

    def test_sign_is_never_inverted(self):
        for fi, out in cached_grid():
            if out.motion is None:
                continue
            if fi.ex < 0:
                self.assertNotIn(out.motion.pattern, fr.RIGHT_PATTERNS, fi)
            elif fi.ex > 0:
                self.assertNotIn(out.motion.pattern, fr.LEFT_PATTERNS, fi)
            else:
                self.assertNotIn(out.motion.pattern, fr.LEFT_PATTERNS | fr.RIGHT_PATTERNS)

    def _by_proximity(self, outputs):
        groups = {}
        for fi, out in outputs:
            if fi.proximity is None or out.motion is None:
                continue
            key = (fi.profile, fi.ex, fi.caps, tuple(sorted(fi.min_effective_ms.items())))
            groups.setdefault(key, []).append((fi.proximity, out.motion))
        return groups

    def test_duration_does_not_grow_with_proximity_same_pattern(self):
        for key, seq in self._by_proximity(cached_grid()).items():
            seq.sort(key=lambda s: s[0])
            for (p1, m1), (p2, m2) in itertools.combinations(seq, 2):
                if m1.pattern == m2.pattern:
                    self.assertLessEqual(m2.ms, m1.ms + 1, (key, p1, m1, p2, m2))

    def test_duration_does_not_grow_with_proximity_any_pattern(self):
        """Más estricta: aunque cambie el patrón, con correcciones laterales
        disponibles y mínimos efectivos uniformes (ver LOGICA_DIFUSA.md §6)."""
        lateral_sets = {a for _, a in GRID_CAPS if {"izquierda", "derecha"} <= set(a)}
        uniform = [me for me in GRID_ME if set(me) == set(ALL) and len(set(me.values())) == 1]
        outs = [(fi, o) for fi, o in cached_grid()
                if fi.caps.allowed_patterns in lateral_sets and fi.min_effective_ms in uniform]
        for key, seq in self._by_proximity(outs).items():
            seq.sort(key=lambda s: s[0])
            for (p1, m1), (p2, m2) in itertools.combinations(seq, 2):
                self.assertLessEqual(m2.ms, m1.ms + 1, (key, p1, m1, p2, m2))

    def test_duration_is_continuous_along_ex(self):
        xs = np.linspace(-2.0, 2.0, 801)
        for profile in PROFILES:
            for p in (0.0, 0.5, 0.9):
                with self.subTest(profile=profile, proximity=p):
                    seq = []
                    for x in xs:
                        out = FC(fin(profile, ex=float(x), proximity=p))
                        top = out.trace.aggregated_summary["tope_universo_ms"]
                        seq.append((float(x), out.status,
                                    out.motion.pattern if out.motion else None,
                                    out.motion.ms if out.motion else None, top))
                    values = {s[3] for s in seq if s[3] is not None}
                    self.assertGreater(len(values), 3)
                    salto_max = 0.04 * seq[0][4] + 1  # 4 % del tope por paso de 0,005
                    runs, current = [], [seq[0]]
                    for prev, cur in zip(seq, seq[1:]):
                        same = (prev[1], prev[2], prev[0] < 0) == (cur[1], cur[2], cur[0] < 0)
                        if same:
                            current.append(cur)
                        else:
                            runs.append(current)
                            current = [cur]
                    runs.append(current)
                    for run in runs:
                        ms = [s[3] for s in run if s[3] is not None]
                        # Sin saltos mayores que salto_max dentro de un tramo.
                        for a, b in zip(ms, ms[1:]):
                            self.assertLessEqual(abs(b - a), salto_max, run[0][:3])
                        # Monótona en el tramo: la duración crece con |ex|.
                        by_abs = [s[3] for s in sorted(run, key=lambda s: abs(s[0]))
                                  if s[3] is not None]
                        for a, b in zip(by_abs, by_abs[1:]):
                            self.assertGreaterEqual(b, a - 1, run[0][:3])

    def test_deterministic_and_input_not_mutated(self):
        fi = fin("aproximacion", ex=-0.37, proximity=0.41,
                 last=last("izquierda", 120, -0.5, -0.37, 0.4, 0.41))
        before = fi.to_jsonable()
        a, b = FC(fi), FC(fi)
        self.assertEqual(a, b)
        self.assertEqual(json.dumps(a.to_jsonable(), sort_keys=True),
                         json.dumps(b.to_jsonable(), sort_keys=True))
        self.assertEqual(fi.to_jsonable(), before)
        self.assertEqual(FuzzyController()(fi), a)  # otra instancia, misma salida

    def test_performance_median(self):
        fi = fin("aproximacion", ex=-0.6, proximity=0.4,
                 last=last("girar_izquierda", 200, -0.8, -0.6, 0.4, 0.4))
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            FC(fi)
            times.append(time.perf_counter() - t0)
        self.assertLess(statistics.median(times), 0.005)


# ---------------------------------------------------------------------------
# 4. Estados
# ---------------------------------------------------------------------------


class StatusTests(unittest.TestCase):
    def test_zona_muerta(self):
        out = FC(fin("alineacion", ex=0.03, proximity=None))
        self.assertEqual(out.status, "zona_muerta")
        self.assertIsNone(out.motion)
        self.assertEqual(out.trace.fired_rules, ())

    def test_zona_muerta_by_negligible_magnitude(self):
        # Mínimo efectivo grande frente al centroide minúsculo ⇒ despreciable.
        cfg = default_config()
        cfg["negligible_fraction"] = 0.9
        out = FuzzyController(cfg)(fin("alineacion", ex=-0.07, proximity=None, max_ms=700,
                                       me={p: 600 for p in ALL}))
        self.assertEqual(out.status, "zona_muerta")
        self.assertIn(fz.ADJ_NEGLIGIBLE, out.trace.adjustments)
        self.assertIsNotNone(out.trace.centroid_ms)

    def test_en_rango(self):
        for profile in ("aproximacion", "final", "marcador"):
            out = FC(fin(profile, ex=0.02, proximity=0.97))
            self.assertEqual(out.status, "en_rango", profile)
        # alineacion no tiene en_rango: centrado ⇒ zona muerta.
        self.assertEqual(FC(fin("alineacion", ex=0.02, proximity=0.97)).status, "zona_muerta")
        # Fuera de tolerancia de ex: corrige.
        out = FC(fin("final", ex=-0.3, proximity=0.97))
        self.assertEqual(out.status, "mover")
        self.assertEqual(out.motion.pattern, "izquierda")

    def test_precision_insuficiente(self):
        out = FC(fin("final", ex=0.0, proximity=0.1, max_ms=200, me={"adelante": 250}))
        self.assertEqual(out.status, "precision_insuficiente")
        self.assertIsNone(out.motion)
        self.assertIn(fz.ADJ_INSUFFICIENT, out.trace.adjustments)
        # Nunca se infla la duración sobre el tope.
        self.assertLess(out.trace.aggregated_summary["tope_efectivo_ms"], 250)

    def test_sin_datos_without_required_proximity(self):
        for profile in ("busqueda", "aproximacion", "final", "marcador"):
            out = FC(fin(profile, ex=-0.5, proximity=None))
            self.assertEqual(out.status, "sin_datos", profile)
            self.assertIn(fz.ADJ_NO_PROXIMITY, out.trace.adjustments)
        for profile in ("reconocimiento", "alineacion"):
            self.assertEqual(FC(fin(profile, ex=-0.5, proximity=None)).status, "mover")

    def test_sin_datos_without_usable_pattern(self):
        out = FC(fin("alineacion", ex=-0.5, proximity=0.2, allowed=("adelante",)))
        self.assertEqual(out.status, "sin_datos")
        self.assertIn(fz.ADJ_NO_PATTERN, out.trace.adjustments)
        out = FC(fin("alineacion", ex=-0.5, proximity=0.2, me={"adelante": 80}))
        self.assertEqual(out.status, "sin_datos")
        # Hay reglas disparadas pero su patrón no tiene medición.
        out = FC(fin("aproximacion", ex=-1.5, proximity=0.2, me={"adelante": 80}))
        self.assertEqual(out.status, "sin_datos")
        self.assertIn(fz.ADJ_NO_PATTERN, out.trace.adjustments)
        self.assertGreater(len(out.trace.fired_rules), 0)

    def test_type_error(self):
        with self.assertRaises(TypeError):
            FC({"ex": 0.1})


# ---------------------------------------------------------------------------
# 5. Ajustes
# ---------------------------------------------------------------------------


class AdjustmentTests(unittest.TestCase):
    def test_elevado_a_minimo_efectivo(self):
        out = FC(fin("alineacion", ex=-0.2, proximity=None, me={p: 150 for p in ALL}))
        self.assertEqual(out.status, "mover")
        self.assertEqual(out.motion.ms, 150)
        self.assertLess(out.trace.centroid_ms, 150)
        self.assertIn(fz.ADJ_RAISED, out.trace.adjustments)

    def test_limitado_por_tope(self):
        # Refuerzo tras un pulso sin efecto de 300 ms × 1,5 supera el tope de 200.
        prev = last("girar_izquierda", 300, -1.0, -0.99, None, None)
        out = FC(fin("alineacion", ex=-1.0, proximity=None, max_ms=200, last=prev))
        self.assertEqual(out.status, "mover")
        self.assertIn(fz.ADJ_REINFORCE, out.trace.adjustments)
        self.assertIn(fz.ADJ_LIMITED, out.trace.adjustments)
        self.assertEqual(out.motion.ms,
                         math.floor(out.trace.aggregated_summary["tope_efectivo_ms"]))

    def test_anti_oscilacion(self):
        base = FC(fin("alineacion", ex=-1.0, proximity=0.2))
        flipped = FC(fin("alineacion", ex=-1.0, proximity=0.2,
                         last=last("girar_derecha", 200, 0.6, -1.0, 0.2, 0.2)))
        self.assertIn(fz.ADJ_ANTI_OSC, flipped.trace.adjustments)
        self.assertNotIn(fz.ADJ_ANTI_OSC, base.trace.adjustments)
        s0, s1 = base.trace.aggregated_summary, flipped.trace.aggregated_summary
        factor = default_config()["anti_oscillation_factor"]
        self.assertAlmostEqual(s1["tope_efectivo_ms"],
                               min(s0["tope_efectivo_ms"], max(200 * factor, 50)))
        self.assertLess(s1["tope_efectivo_ms"], s0["tope_efectivo_ms"])
        self.assertLess(flipped.motion.ms, base.motion.ms)
        self.assertLessEqual(flipped.motion.ms, s1["tope_efectivo_ms"])

    def test_refuerzo_sin_efecto(self):
        fi = fin("alineacion", ex=-0.3, proximity=0.2)
        base = FC(fi)
        prev = last(base.motion.pattern, base.motion.ms, -0.3, -0.29, 0.2, 0.2)
        out = FC(fin("alineacion", ex=-0.3, proximity=0.2, last=prev))
        self.assertIn(fz.ADJ_REINFORCE, out.trace.adjustments)
        self.assertGreater(out.motion.ms, base.motion.ms)
        self.assertLessEqual(out.motion.ms, out.trace.aggregated_summary["tope_efectivo_ms"])
        # Con efecto apreciable no hay refuerzo.
        moved = last(base.motion.pattern, base.motion.ms, -0.5, -0.3, 0.2, 0.2)
        out2 = FC(fin("alineacion", ex=-0.3, proximity=0.2, last=moved))
        self.assertNotIn(fz.ADJ_REINFORCE, out2.trace.adjustments)
        # Otro patrón en el pulso anterior ⇒ no aplica.
        other = last("adelante", 400, -0.3, -0.3, 0.2, 0.2)
        self.assertNotIn(fz.ADJ_REINFORCE,
                         FC(fin("alineacion", ex=-0.3, proximity=0.2, last=other))
                         .trace.adjustments)

    def test_refuerzo_never_exceeds_cap_repeatedly(self):
        ms = 60
        for _ in range(10):
            prev = last("girar_izquierda", ms, -1.0, -1.0, 0.3, 0.3)
            out = FC(fin("busqueda", ex=-1.0, proximity=0.3, max_ms=300, last=prev))
            top = out.trace.aggregated_summary["tope_efectivo_ms"]
            self.assertLessEqual(out.motion.ms, top)
            ms = out.motion.ms
        self.assertEqual(ms, math.floor(top))

    def test_overshoot_forward_recovery(self):
        prev = last("adelante", 120, 0.0, 0.01, 0.95, 0.85)
        out = FC(fin("aproximacion", ex=0.01, proximity=0.85, last=prev))
        self.assertIn(fz.ADJ_OVERSHOOT, out.trace.adjustments)
        self.assertEqual(out.motion.pattern, "atras")


# ---------------------------------------------------------------------------
# 6. Histéresis y convergencia
# ---------------------------------------------------------------------------


class HysteresisTests(unittest.TestCase):
    def test_enter_lower_than_exit(self):
        dz = default_config()["dead_zone"]
        self.assertLess(dz["enter"], dz["exit"])

    def test_hysteresis_band(self):
        ex = -0.09  # entre el umbral de entrada (0,06) y el de salida (0,12)
        fresh = FC(fin("alineacion", ex=ex, proximity=None))
        self.assertEqual(fresh.status, "mover")
        settled = last("izquierda", 60, -0.2, -0.04, None, None)  # llegó a zona muerta
        held = FC(fin("alineacion", ex=ex, proximity=None, last=settled))
        self.assertEqual(held.status, "zona_muerta")
        self.assertIn(fz.ADJ_HYSTERESIS, held.trace.adjustments)
        self.assertEqual(held.trace.aggregated_summary["umbral_zona_muerta"], 0.12)
        out = FC(fin("alineacion", ex=-0.15, proximity=None, last=settled))
        self.assertEqual(out.status, "mover")

    def _simulate(self, gain_per_ms, ex0, steps=30):
        """Modelo numérico trivial de la prueba (no físico): cada pulso cambia ex
        en ``gain × ms`` hacia el lado del patrón, sin ruido."""
        ex, prev, flips, statuses = ex0, None, 0, []
        effect = {"izquierda": +1, "girar_izquierda": +1, "derecha": -1, "girar_derecha": -1}
        for _ in range(steps):
            out = FC(fin("alineacion", ex=ex, proximity=None, last=prev))
            statuses.append(out.status)
            if out.motion is None:
                break
            gain = gain_per_ms[out.motion.pattern]
            new = max(-2.0, min(2.0, ex + effect[out.motion.pattern] * gain * out.motion.ms))
            if new * ex < 0:
                flips += 1
            prev = LastMotion(pattern=out.motion.pattern, ms=out.motion.ms, ex_before=ex,
                              ex_after=new, proximity_before=None, proximity_after=None)
            ex = new
        return ex, flips, statuses

    def test_simulated_sequence_converges(self):
        gains = {"izquierda": 0.002, "derecha": 0.002,
                 "girar_izquierda": 0.006, "girar_derecha": 0.006}
        for ex0 in (-1.8, -0.9, -0.3, 0.2, 0.7, 1.6):
            with self.subTest(ex0=ex0):
                ex, flips, statuses = self._simulate(gains, ex0)
                self.assertEqual(statuses[-1], "zona_muerta")
                self.assertLess(abs(ex), default_config()["dead_zone"]["exit"])
                self.assertLessEqual(flips, 2)

    def test_aggressive_plant_is_damped_by_anti_oscillation(self):
        # El pulso mínimo (50 ms) mueve ex 0,2 (lateral) o 1,5 (giro): más que
        # la banda muerta. Sin anti-oscilación y resolución habría ciclo límite.
        gains = {"izquierda": 0.004, "derecha": 0.004,
                 "girar_izquierda": 0.03, "girar_derecha": 0.03}
        for ex0 in (-1.8, -1.5, -0.9, -0.3, 1.2, 1.8):
            ex, flips, statuses = self._simulate(gains, ex0, steps=40)
            self.assertEqual(statuses[-1], "zona_muerta", (ex0, statuses))
            self.assertLessEqual(flips, 4)


# ---------------------------------------------------------------------------
# 7. Traza
# ---------------------------------------------------------------------------


class TraceTests(unittest.TestCase):
    def test_complete_reproducible_and_serializable(self):
        fi = fin("aproximacion", ex=-0.45, proximity=0.55,
                 last=last("izquierda", 90, -0.6, -0.45, 0.5, 0.55))
        out = FC(fi)
        t = out.trace
        self.assertTrue(t.fired_rules)
        self.assertEqual([f.rule_id for f in t.fired_rules],
                         sorted(f.rule_id for f in t.fired_rules))
        self.assertTrue(all(f.strength > 0 for f in t.fired_rules))
        for f in t.fired_rules:
            rule = next(r for r in fr.RULES if r.rule_id == f.rule_id)
            self.assertEqual(f.consequent, rule.consequent)
            self.assertAlmostEqual(f.strength, rule.weight * min(f.antecedents.values()))
        scores = {}
        for f in t.fired_rules:
            pattern = f.consequent.split("/")[0]
            scores[pattern] = scores.get(pattern, 0.0) + f.strength
        self.assertEqual(set(scores), set(t.pattern_scores))
        for p, s in scores.items():
            self.assertAlmostEqual(t.pattern_scores[p], s)
        self.assertIsNotNone(t.centroid_ms)
        for key in ("area", "pico", "soporte_min_ms", "soporte_max_ms",
                    "tope_universo_ms", "tope_efectivo_ms", "umbral_zona_muerta",
                    "puntos_universo"):
            self.assertIn(key, t.aggregated_summary)
        self.assertTrue(set(t.adjustments) <= set(fz.ADJUSTMENTS))
        text = json.dumps(out.to_jsonable(), ensure_ascii=False, sort_keys=True)
        self.assertEqual(text, json.dumps(FC(fi).to_jsonable(), ensure_ascii=False,
                                          sort_keys=True))
        self.assertNotRegex(text.lower(), r"password|passwd|api_?key|secret|token|ssid")

    def test_centroid_matches_manual_mamdani(self):
        """Recalcula a mano el centroide del patrón ganador desde la traza."""
        fi = fin("alineacion", ex=-0.6, proximity=None)
        out = FC(fi)
        top = out.trace.aggregated_summary["tope_universo_ms"]
        u = np.linspace(0, 1, default_config()["universe_points"]) * top
        agg = np.zeros_like(u)
        terms = default_config()["duration_terms"]
        for f in out.trace.fired_rules:
            pattern, duration = f.consequent.split("/")
            if pattern == out.motion.pattern:
                agg = np.maximum(agg, np.minimum(f.strength,
                                                 fr.trapezoid(u / top, *terms[duration])))
        self.assertAlmostEqual(out.trace.centroid_ms, float((u * agg).sum() / agg.sum()))

    def test_duration_is_not_a_fixed_choice(self):
        values = {FC(fin("alineacion", ex=-x, proximity=None)).motion.ms
                  for x in np.linspace(0.2, 1.2, 60)}
        self.assertGreater(len(values), 10)


# ---------------------------------------------------------------------------
# 8. Configuración
# ---------------------------------------------------------------------------


class ConfigTests(unittest.TestCase):
    def test_default_is_valid_and_uncalibrated(self):
        cfg = default_config()
        self.assertIs(cfg["calibrated"], False)
        self.assertEqual(validate_config(cfg), cfg)
        self.assertEqual(validate_config(None), cfg)
        self.assertEqual(validate_config({}), cfg)
        self.assertEqual(FuzzyController({}).config["calibrated"], False)
        json.dumps(cfg)  # JSON puro

    def test_is_valid_opaque_autonomy_section(self):
        from app import autonomy_config
        c = autonomy_config.defaults()
        c["fuzzy"] = default_config()
        autonomy_config.validate(c)

    def test_partial_top_level_uses_defaults(self):
        out = validate_config({"anti_oscillation_factor": 0.4})
        self.assertEqual(out["anti_oscillation_factor"], 0.4)
        self.assertEqual(out["dead_zone"], default_config()["dead_zone"])

    def test_invalid_configs_name_the_key(self):
        def mut(fn):
            cfg = default_config()
            fn(cfg)
            return cfg

        cases = [
            (mut(lambda c: c["ex_terms"]["centrado"].__setitem__(1, math.nan)),
             r"fuzzy\.ex_terms\.centrado\[1\]"),
            (mut(lambda c: c["ex_terms"].__setitem__("centrado", [0.1, -0.1, 0.0, 0.2])),
             r"fuzzy\.ex_terms\.centrado"),
            (mut(lambda c: c["proximity_terms"].pop("media")), r"fuzzy\.proximity_terms"),
            (mut(lambda c: c["proximity_terms"].__setitem__("lejos", [0.0, 0.0, 0.1, 0.15])),
             r"fuzzy\.proximity_terms"),
            (mut(lambda c: c["duration_terms"].__setitem__("muy_corta", [0.05, 0.05, 0.1, 0.3])),
             r"fuzzy\.duration_terms.*cobertura"),
            (mut(lambda c: c["dead_zone"].update(enter=0.2, exit=0.1)), r"fuzzy\.dead_zone"),
            (mut(lambda c: c["profiles"]["final"].update(max_ms=900)),
             r"fuzzy\.profiles\.final\.max_ms"),
            (mut(lambda c: c["profiles"]["final"].update(max_ms=True)),
             r"fuzzy\.profiles\.final\.max_ms"),
            (mut(lambda c: c["profiles"].pop("marcador")), r"fuzzy\.profiles"),
            (mut(lambda c: c.update(negligible_fraction=math.inf)), r"fuzzy\.negligible_fraction"),
            (mut(lambda c: c.update(universe_points=100)), r"fuzzy\.universe_points"),
            (mut(lambda c: c.update(calibrated="no")), r"fuzzy\.calibrated"),
            (mut(lambda c: c.update(desconocida=1)), r"fuzzy: claves desconocidas"),
            (mut(lambda c: c["ex_terms"].__setitem__("izq_cerca", [-0.8, -0.45, -0.25, 0.1])),
             r"fuzzy\.ex_terms\.izq_cerca"),
            (mut(lambda c: c["min_progress"].update(ex=0.0)), r"fuzzy\.min_progress\.ex"),
            (mut(lambda c: c["en_rango"].pop("min_degree")), r"fuzzy\.en_rango"),
            (mut(lambda c: c.update(schema=2)), r"fuzzy\.schema"),
            ([1, 2], r"fuzzy: se esperaba un objeto"),
        ]
        for cfg, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_config(cfg)
                if isinstance(cfg, dict):
                    with self.assertRaises(ValueError):
                        FuzzyController(cfg)

    def test_validate_does_not_mutate_input(self):
        cfg = default_config()
        snapshot = copy.deepcopy(cfg)
        out = validate_config(cfg)
        out["ex_terms"]["centrado"][0] = -9
        self.assertEqual(cfg, snapshot)

    def test_controller_is_immutable(self):
        with self.assertRaises(AttributeError):
            FC.x = 1
        with self.assertRaises(TypeError):
            FC.config["dead_zone"]["enter"] = 0.5


# ---------------------------------------------------------------------------
# 9. Independencia
# ---------------------------------------------------------------------------

FORBIDDEN = ("cv2", "hardware", "control", "ui", "ai.heuristics", "ai.percept",
             "app.autonomy_config", "time", "random", "threading", "socket", "os",
             "subprocess")


class IndependenceTests(unittest.TestCase):
    def _imports(self, path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "__import__":
                names.add("__import__")
        return names

    def test_module_imports(self):
        for rel in ("ai/fuzzy.py", "ai/fuzzy_rules.py"):
            names = self._imports(ROOT / rel)
            self.assertNotIn("__import__", names)
            for name in names:
                for bad in FORBIDDEN:
                    self.assertFalse(name == bad or name.startswith(bad + "."), (rel, name))

    def test_runtime_does_not_load_forbidden_modules(self):
        code = ("import sys; import ai.fuzzy; "
                "bad=[m for m in ('cv2','hardware','control','ui','ai.heuristics',"
                "'ai.percept','app.autonomy_config') if m in sys.modules]; print(bad)")
        res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                             text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.strip(), "[]")

    def test_old_protocol_removed(self):
        self.assertFalse(hasattr(fz, "FuzzyControl"))


# ---------------------------------------------------------------------------
# Script de curvas
# ---------------------------------------------------------------------------


class ExportCurvesTests(unittest.TestCase):
    def test_export_is_reproducible_and_contained(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import export_fuzzy_curves as exp
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            a, b = base / "a", base / "b"
            wa = exp.export(a)
            wb = exp.export(b)
            self.assertEqual(wa, wb)
            self.assertEqual(sorted(p.name for p in base.iterdir()), ["a", "b"])
            names = {p.name for p in a.iterdir()}
            for variable in ("ex", "proximidad", "duracion"):
                self.assertIn(f"pertenencias_{variable}.csv", names)
                self.assertIn(f"pertenencias_{variable}.svg", names)
            for profile in PROFILES:
                self.assertIn(f"superficie_{profile}.csv", names)
                self.assertIn(f"superficie_{profile}.svg", names)
            self.assertIn("superficie.json", names)
            self.assertIn("manifiesto.json", names)
            for p in a.glob("*.svg"):
                ET.parse(p)  # SVG bien formado
            data = json.loads((a / "superficie.json").read_text(encoding="utf-8"))
            self.assertFalse(data["config"]["calibrated"])
            rows = data["superficies"]["aproximacion"]
            self.assertEqual(len(rows), len(exp.EX_GRID) * len(exp.PROXIMITY_GRID))
            ms = data["columnas"].index("ms")
            self.assertTrue(all(r[ms] is None or 50 <= r[ms] <= 700 for r in rows))
            self.assertTrue(any(r[ms] is not None for r in rows))
            with self.assertRaises(ValueError):
                exp._write(a, "../fuera.txt", "x", {})
            self.assertFalse((base / "fuera.txt").exists())
            with self.assertRaises(ValueError):
                exp._load_config(Path("config.local.json"))


if __name__ == "__main__":
    unittest.main()
