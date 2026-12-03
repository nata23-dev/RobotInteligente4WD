"""split_sessions: búsqueda de cobertura de negativos y advertencias precisas.

Solo datos sintéticos en directorios temporales; nunca toca el dataset real.
"""

import csv
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from dataset.capture import FIELDS
from dataset.tools import MIN_EVAL_NEGATIVES, MIN_TRAIN_NEGATIVES, split_sessions

SUBSETS = ("train", "validation", "test")
POSITIVES = ("cubo", "cilindro", "prisma_triangular")
GENERIC = "Porcentajes aproximados por grupos completos; revisar balance y diversidad."
UNREVIEWED = (
    "Hay muestras sin revisar: esta división NO está habilitada para entrenamiento"
)
COVERAGE = (
    "Negativos sin cobertura en los tres conjuntos; ampliar sesiones independientes"
)
NORMALIZATIONS = "Nuevas normalizaciones pendientes de revisión individual"
FEW = "Pocos negativos para evaluar"
FEW_TRAIN = "Pocos negativos en entrenamiento"


def build(root, negatives, unreviewed=()):
    """Dataset sintético: cada sesión tiene una imagen por forma positiva y
    ``negatives[sesion]`` imágenes no_objetivo. Todas aceptadas salvo
    ``unreviewed``. Imágenes aleatorias distintas (sin duplicados)."""
    root = Path(root)
    (root / "metadata").mkdir()
    (root / "images").mkdir()
    rows, counter = [], 0
    for session, count in negatives.items():
        labels = [(s, "rojo") for s in POSITIVES]
        labels += [("no_objetivo", "sin_color")] * count
        for i, (shape, color) in enumerate(labels):
            name = f"images/{session}_{shape}_{i}.png"
            rng = np.random.default_rng(1000 + counter)
            counter += 1
            cv2.imwrite(str(root / name), rng.integers(0, 255, (24, 32, 3), np.uint8))
            rows.append(
                {
                    "image": name,
                    "shape": shape,
                    "color": color,
                    "session": session,
                    "source": "camara_real",
                }
            )
    with (root / "metadata/manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    states = {
        r["image"]: {
            "state": "sin_revisar" if r["image"] in unreviewed else "aceptada",
            "updated_utc": "2026-11-30T00:00:00+00:00",
        }
        for r in rows
    }
    (root / "metadata/reviews.json").write_text(
        json.dumps(states, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def first_assignment(sessions, seed=42):
    """Asignación que elegía la versión anterior cuando cada sesión (grupo
    independiente) contiene las tres formas: el primer barajado."""
    candidate = [[s] for s in sorted(sessions)]
    random.Random(seed).shuffle(candidate)
    ntest = max(1, round(len(candidate) * 0.15))
    nval = max(1, round(len(candidate) * 0.15))
    return {
        g[0]: "test" if i < ntest else "validation" if i < ntest + nval else "train"
        for i, g in enumerate(candidate)
    }


def optimum(counts):
    """Óptimo exhaustivo (grupos = sesiones, 1 sesión en test y 1 en validation,
    válido para 5-6 sesiones): máximo lexicográfico de
    (mínimo de los tres conjuntos, min(validation, test)) con cobertura."""
    sessions = list(counts)
    total = sum(counts.values())
    return max(
        (min(counts[t], counts[v], total - counts[t] - counts[v]),
         min(counts[t], counts[v]))
        for t in sessions
        for v in sessions
        if t != v
        and min(counts[t], counts[v], total - counts[t] - counts[v]) >= 1
    )


def negatives_per_subset(result):
    return {s: result["summary"][s]["shapes"]["no_objetivo"] for s in SUBSETS}


class SplitNegativeCoverageTests(unittest.TestCase):
    def test_search_finds_coverage_when_first_shuffle_lacks_it(self):
        sessions = [f"s{i}" for i in range(6)]
        first = first_assignment(sessions)
        val_session = next(s for s, v in first.items() if v == "validation")
        others = [s for s in sessions if s != val_session]
        counts = dict(zip(others, (12, 3, 15, 11, 2)))
        counts[val_session] = 0
        # Precondición: la versión anterior dejaba validation sin negativos.
        self.assertEqual(
            sum(counts[s] for s, v in first.items() if v == "validation"), 0
        )
        with tempfile.TemporaryDirectory() as d:
            build(d, {s: counts[s] for s in sessions})
            result = split_sessions(d)
        neg = negatives_per_subset(result)
        self.assertTrue(all(neg[s] >= 1 for s in SUBSETS), neg)
        self.assertTrue(result["training_ready"])
        self.assertNotIn(COVERAGE, result["warnings"])
        self.assertNotIn(UNREVIEWED, result["warnings"])
        # Óptimo exhaustivo lexicográfico: train=16, validation/test={15, 12}.
        best = optimum(counts)
        self.assertEqual(
            (min(neg.values()), min(neg["validation"], neg["test"])), best
        )
        self.assertEqual(best, (12, 12))
        self.assertGreaterEqual(neg["train"], MIN_TRAIN_NEGATIVES)
        self.assertFalse(any(w.startswith(FEW) for w in result["warnings"]))
        # Esquema y campos existentes sin cambios.
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(
            set(result),
            {
                "schema_version", "valid", "training_ready", "seed",
                "ratios_proposed", "sessions", "items", "summary", "warnings",
            },
        )

    def test_only_two_groups_with_negatives_keeps_previous_behaviour(self):
        sessions = [f"s{i}" for i in range(5)]
        counts = {s: 0 for s in sessions}
        counts["s1"], counts["s3"] = 4, 6
        with tempfile.TemporaryDirectory() as d:
            build(d, counts)
            result = split_sessions(d)
        self.assertFalse(result["training_ready"])
        self.assertIn(COVERAGE, result["warnings"])
        # Todo aceptado: la causa no es la revisión.
        self.assertNotIn(UNREVIEWED, result["warnings"])
        self.assertEqual(result["sessions"], first_assignment(sessions))

    def test_without_negatives_output_matches_previous(self):
        sessions = [f"s{i}" for i in range(7)]
        with tempfile.TemporaryDirectory() as d:
            build(d, {s: 0 for s in sessions})
            result = split_sessions(d)
            stored = (Path(d) / "metadata/split_sessions.json").read_bytes()
        self.assertEqual(result["sessions"], first_assignment(sessions))
        self.assertEqual(result["warnings"], [GENERIC])
        self.assertTrue(result["training_ready"])
        self.assertEqual(
            stored,
            json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        # Con una muestra sin revisar: mismas advertencias que antes.
        with tempfile.TemporaryDirectory() as d:
            build(d, {s: 0 for s in sessions}, unreviewed={"images/s0_cubo_0.png"})
            result = split_sessions(d)
        self.assertEqual(result["sessions"], first_assignment(sessions))
        self.assertEqual(result["warnings"], [GENERIC, UNREVIEWED])
        self.assertFalse(result["training_ready"])

    def test_unreviewed_warning_only_for_real_unreviewed_samples(self):
        sessions = [f"s{i}" for i in range(5)]
        counts = {s: 4 for s in sessions}  # train = 3 sesiones = 12
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, counts)
            result = split_sessions(d)
        self.assertTrue(result["training_ready"])
        self.assertNotIn(UNREVIEWED, result["warnings"])
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, counts, unreviewed={rows[0]["image"]})
            result = split_sessions(d)
        self.assertFalse(result["training_ready"])
        self.assertIn(UNREVIEWED, result["warnings"])
        self.assertNotIn(COVERAGE, result["warnings"])

    def test_pending_normalization_is_not_reported_as_unreviewed(self):
        from app.config import defaults
        from dataset.normalize import derive

        sessions = [f"s{i}" for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, {s: 0 for s in sessions})
            derive(d, rows[0]["image"], defaults(), 90)  # queda sin_revisar
            result = split_sessions(d)
        self.assertFalse(result["training_ready"])
        self.assertTrue(any(w.startswith(NORMALIZATIONS) for w in result["warnings"]))
        self.assertNotIn(UNREVIEWED, result["warnings"])

    def test_deterministic_with_seed(self):
        sessions = [f"s{i}" for i in range(6)]
        counts = dict(zip(sessions, (0, 5, 9, 1, 14, 7)))
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            build(a, counts)
            first = split_sessions(a, seed=7)
            first_bytes = (Path(a) / "metadata/split_sessions.json").read_bytes()
            self.assertEqual(split_sessions(a, seed=7), first)
            self.assertEqual(
                (Path(a) / "metadata/split_sessions.json").read_bytes(), first_bytes
            )
            copy = Path(b) / "copia"
            shutil.copytree(a, copy)
            self.assertEqual(split_sessions(copy, seed=7), first)
            for seed in (1, 42, 123):
                neg = negatives_per_subset(split_sessions(a, seed=seed))
                self.assertTrue(all(neg[s] >= 1 for s in SUBSETS), (seed, neg))

    def test_few_eval_negatives_is_informative_only(self):
        sessions = [f"s{i}" for i in range(5)]
        with tempfile.TemporaryDirectory() as d:
            build(d, {s: 5 for s in sessions})  # train 15, validation 5, test 5
            result = split_sessions(d)
        neg = negatives_per_subset(result)
        self.assertGreaterEqual(neg["train"], MIN_TRAIN_NEGATIVES)
        self.assertLess(min(neg["validation"], neg["test"]), MIN_EVAL_NEGATIVES)
        few = [w for w in result["warnings"] if w.startswith(FEW)]
        self.assertEqual(len(few), 1)
        self.assertIn(f"validation={neg['validation']}", few[0])
        self.assertTrue(result["training_ready"])
        self.assertNotIn(UNREVIEWED, result["warnings"])
        self.assertNotIn(COVERAGE, result["warnings"])
        self.assertFalse(any(w.startswith(FEW_TRAIN) for w in result["warnings"]))

    def test_few_train_negatives_blocks(self):
        # Negativos 1/30/20 en 5 sesiones: toda asignación con cobertura deja
        # el mínimo en 1; el desempate lleva 30 y 20 a validation/test y deja
        # train con 1 negativo => bloqueante.
        counts = {"s0": 1, "s1": 30, "s2": 20, "s3": 0, "s4": 0}
        with tempfile.TemporaryDirectory() as d:
            build(d, counts)
            result = split_sessions(d)
            self.assertEqual(split_sessions(d), result)  # determinismo
        neg = negatives_per_subset(result)
        self.assertEqual(neg["train"], 1)
        self.assertEqual({neg["validation"], neg["test"]}, {20, 30})
        self.assertEqual((1, 20), optimum(counts))
        self.assertFalse(result["training_ready"])
        train = [w for w in result["warnings"] if w.startswith(FEW_TRAIN)]
        self.assertEqual(len(train), 1)
        self.assertIn("train=1", train[0])
        self.assertIn(f">= {MIN_TRAIN_NEGATIVES}", train[0])
        self.assertNotIn(COVERAGE, result["warnings"])
        self.assertNotIn(UNREVIEWED, result["warnings"])

    def test_sixth_session_with_negatives_enables_training(self):
        counts = {"s0": 1, "s1": 30, "s2": 20, "s3": 0, "s4": 0, "s5": 30}
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as b:
            build(d, counts)
            result = split_sessions(d)
            copy = Path(b) / "copia"
            shutil.copytree(d, copy)
            self.assertEqual(split_sessions(copy), result)  # determinismo
        neg = negatives_per_subset(result)
        self.assertTrue(result["training_ready"])
        self.assertGreaterEqual(neg["train"], 20)
        # Óptimo lexicográfico: validation/test = 30/30, train = 21.
        self.assertEqual(
            (min(neg.values()), min(neg["validation"], neg["test"])),
            optimum(counts),
        )
        self.assertEqual(neg, {"train": 21, "validation": 30, "test": 30})
        self.assertEqual(result["warnings"], [GENERIC])


if __name__ == "__main__":
    unittest.main()
