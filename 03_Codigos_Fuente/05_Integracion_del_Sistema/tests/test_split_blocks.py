"""split_sessions(mode="bloques"): bloques de tiempo con cobertura de color (M0d).

Solo datos sintéticos en directorios temporales; nunca toca el dataset real.
"""

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from dataset.capture import FIELDS
from dataset.inventory import read_split_info
from dataset.tools import (
    BLOCK_SCOPE,
    BLOQUE_FOTOS,
    MARGEN_FOTOS,
    NO_RESERVED_TEST,
    describe_split,
    split_sessions,
)

SUBSETS = ("train", "validation", "test")
POSITIVES = ("cubo", "cilindro", "prisma_triangular")
COLORS = ("rojo", "verde", "azul")
T0 = datetime(2026, 11, 1, tzinfo=timezone.utc)


def build(root, spec, gap_s=10.0, unreviewed=(), times=None):
    """Dataset sintético con captured_utc.

    ``spec``: ``{sesion: [(forma, color, n), ...]}``. Cada sesión empieza en un
    día distinto (en orden de inserción: la última es la más reciente) y sus
    fotos van separadas ``gap_s`` segundos. ``times`` permite fijar a mano los
    desfases (s) de un flujo: ``{(sesion, forma, color): [t0, t1, ...]}``.
    Imágenes aleatorias distintas (sin duplicados salvo que la prueba copie).
    """
    root = Path(root)
    (root / "metadata").mkdir()
    (root / "images").mkdir()
    rows, counter = [], 0
    for day, (session, streams) in enumerate(spec.items()):
        clock = T0 + timedelta(days=day)
        for shape, color, count in streams:
            offsets = (times or {}).get((session, shape, color))
            start = clock
            for i in range(count):
                moment = (
                    start + timedelta(seconds=offsets[i])
                    if offsets
                    else clock + timedelta(seconds=gap_s * i)
                )
                name = f"images/{session}_{shape}_{color}_{i:03d}.png"
                rng = np.random.default_rng(5000 + counter)
                counter += 1
                cv2.imwrite(
                    str(root / name), rng.integers(0, 255, (24, 32, 3), np.uint8)
                )
                rows.append(
                    {
                        "image": name,
                        "shape": shape,
                        "color": color,
                        "session": session,
                        "captured_utc": moment.isoformat(),
                        "source": "camara_real",
                    }
                )
            clock = moment + timedelta(minutes=5)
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


def realistic(n=24, mixed=4, negatives=24):
    """Como el dataset real: 06 rojo, 07 azul, 08 verde, 09 negativos y una
    sesión mixta reciente (10) con las 3 formas x 3 colores y negativos."""
    return {
        "s06": [(s, "rojo", n) for s in POSITIVES],
        "s07": [(s, "azul", n) for s in POSITIVES],
        "s08": [(s, "verde", n) for s in POSITIVES],
        "s09": [("no_objetivo", "sin_color", negatives)],
        "s10": [(s, c, mixed) for s in POSITIVES for c in COLORS]
        + [("no_objetivo", "sin_color", 4)],
    }


def subset_of(result):
    """Subconjunto de cada original (incluidos los excluidos por margen)."""
    out = {r["original"]: r["subset"] for r in result["items"]}
    out.update(
        {r["original"]: r["subset_without_margin"] for r in result["excluded_margin"]}
    )
    return out


def stream_order(rows, session, shape, color):
    return [
        r["image"]
        for r in sorted(rows, key=lambda r: r["captured_utc"])
        if (r["session"], r["shape"], r["color"]) == (session, shape, color)
    ]


class SplitBlocksTests(unittest.TestCase):
    def split(self, spec, **kwargs):
        build_kwargs = {
            k: kwargs.pop(k) for k in ("gap_s", "unreviewed", "times") if k in kwargs
        }
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, spec, **build_kwargs)
            result = split_sessions(d, mode="bloques", **kwargs)
            stored = json.loads(
                (Path(d) / "metadata/split_sessions.json").read_text(encoding="utf-8")
            )
        self.assertEqual(stored, result)
        return rows, result

    def test_realistic_layout_is_ready(self):
        rows, result = self.split(realistic())
        self.assertTrue(result["training_ready"], result["warnings"])
        self.assertEqual(result["mode"], "bloques")
        self.assertEqual(result["schema_version"], 3)
        self.assertEqual(result["reserved_test"], ["s10"])
        self.assertTrue(result["parameters"]["reserved_test_auto"])
        self.assertEqual(result["warnings"][0], BLOCK_SCOPE)
        self.assertEqual(result["scope"], BLOCK_SCOPE)
        for subset in SUBSETS:
            for color in COLORS:
                self.assertGreater(
                    result["summary"][subset]["positive_colors"][color], 0
                )
        # Toda foto está en items o en excluded_margin, nunca en ambos.
        listed = [r["original"] for r in result["items"]]
        excluded = [r["original"] for r in result["excluded_margin"]]
        self.assertEqual(sorted(listed + excluded), sorted(r["image"] for r in rows))
        self.assertFalse(set(listed) & set(excluded))
        # Las sesiones de un solo color se reparten entre train y validation.
        self.assertEqual(result["session_subsets"]["s06"], ["train", "validation"])
        self.assertEqual(result["session_subsets"]["s10"], ["test"])
        self.assertEqual(result["sessions"], {})

    def test_blocks_are_indivisible(self):
        spec = realistic(n=19)  # 19 = 8 + 8 + 3 -> el último se une: 8 + 11
        rows, result = self.split(spec)
        subsets = subset_of(result)
        by_block = {}
        for r in result["items"] + result["excluded_margin"]:
            by_block.setdefault(r["block"], []).append(r["original"])
        for block, members in by_block.items():
            self.assertEqual(len({subsets[m] for m in members}), 1, block)
        sizes = sorted(
            len(m) for b, m in by_block.items() if b.startswith("s06|cubo|rojo|")
        )
        self.assertEqual(sizes, [BLOQUE_FOTOS, 11])
        # Bloques consecutivos en el tiempo dentro de su flujo.
        order = stream_order(rows, "s06", "cubo", "rojo")
        self.assertEqual(sorted(by_block["s06|cubo|rojo|b000"]), sorted(order[:8]))
        # Cada grupo declara sus bloques y todos comparten subconjunto.
        for group in result["groups"]:
            self.assertEqual(
                group["photos"], sum(b["photos"] for b in group["blocks"])
            )

    def test_every_class_with_two_blocks_has_validation(self):
        _, result = self.split(realistic())
        blocks = {}
        for g in result["groups"]:
            if g["subset"] == "test":
                continue
            entry = blocks.setdefault((g["shape"], g["color"]), {"n": 0, "val": 0})
            entry["n"] += len(g["blocks"])
            entry["val"] += len(g["blocks"]) * (g["subset"] == "validation")
        self.assertTrue(blocks)
        for cls, entry in blocks.items():
            if entry["n"] >= 2:
                self.assertGreaterEqual(entry["val"], 1, cls)
                self.assertLess(entry["val"], entry["n"], cls)

    def test_burst_is_never_split(self):
        # En s06|cubo|rojo las fotos 5..10 son una ráfaga (1 s), cruzando la
        # frontera entre los bloques b000 (0-7) y b001 (8-15).
        offsets = [0, 20, 40, 60, 80, 100, 101, 102, 103, 104, 105]
        offsets += [200 + 20 * i for i in range(13)]
        rows, result = self.split(
            realistic(), times={("s06", "cubo", "rojo"): offsets}
        )
        order = stream_order(rows, "s06", "cubo", "rojo")
        subsets = subset_of(result)
        self.assertEqual(len({subsets[m] for m in order[5:11]}), 1)
        groups = {r["original"]: r["group"] for r in result["items"]}
        groups.update({r["original"]: r["group"] for r in result["excluded_margin"]})
        self.assertEqual(groups[order[0]], groups[order[15]])
        merged = next(g for g in result["groups"] if g["id"] == groups[order[0]])
        self.assertIn("rafaga", merged["linked_by"])
        self.assertEqual(
            [b["id"] for b in merged["blocks"]],
            ["s06|cubo|rojo|b000", "s06|cubo|rojo|b001"],
        )
        # Con ventana 0 la ráfaga ya no une los bloques (parámetro explícito).
        _, loose = self.split(
            realistic(), times={("s06", "cubo", "rojo"): offsets}, burst_window_s=0
        )
        self.assertEqual(loose["parameters"]["rafaga_ventana_s"], 0.0)
        self.assertFalse(any("rafaga" in g["linked_by"] for g in loose["groups"]))

    def test_exact_duplicates_join_blocks_and_follow_reserved_test(self):
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, realistic())
            source = stream_order(rows, "s10", "cubo", "rojo")[0]
            target = stream_order(rows, "s06", "cubo", "rojo")[0]
            shutil.copyfile(Path(d) / source, Path(d) / target)
            result = split_sessions(d, mode="bloques")
        subsets = subset_of(result)
        block = [
            r["original"]
            for r in result["items"] + result["excluded_margin"]
            if r["block"] == "s06|cubo|rojo|b000"
        ]
        self.assertEqual({subsets[m] for m in block}, {"test"})
        self.assertTrue(any("pasan a test por duplicado" in w for w in result["warnings"]))
        group = next(
            g for g in result["groups"] if "s06|cubo|rojo|b000" in [b["id"] for b in g["blocks"]]
        )
        self.assertIn("duplicado", group["linked_by"])
        self.assertEqual(group["sessions"], ["s06", "s10"])

    def test_margin_is_excluded_and_listed(self):
        rows, result = self.split(realistic())
        subsets = subset_of(result)
        excluded = {r["original"]: r for r in result["excluded_margin"]}
        self.assertTrue(excluded)
        self.assertTrue(any(w.startswith("Margen temporal:") for w in result["warnings"]))
        frontiers = 0
        for session, streams in realistic().items():
            for shape, color, _ in streams:
                order = stream_order(rows, session, shape, color)
                for pos in range(len(order) - 1):
                    a, b = order[pos], order[pos + 1]
                    if subsets[a] == subsets[b]:
                        continue
                    frontiers += 1
                    self.assertEqual(
                        {subsets[a], subsets[b]}, {"train", "validation"}
                    )
                    window = order[max(0, pos - MARGEN_FOTOS + 1) : pos + 1 + MARGEN_FOTOS]
                    self.assertEqual(len(window), 2 * MARGEN_FOTOS)
                    for name in window:
                        self.assertIn(name, excluded)
        self.assertGreater(frontiers, 0)
        # Solo se excluyen fotos de frontera; ninguna excluida queda en items.
        items = {r["original"] for r in result["items"]}
        self.assertFalse(items & set(excluded))
        for entry in excluded.values():
            self.assertIn(entry["frontier"], ("train|validation", "validation|train"))
        # Los conteos del resumen no incluyen las excluidas.
        self.assertEqual(
            sum(result["summary"][s]["total"] for s in SUBSETS), len(items)
        )

    def test_reserved_session_goes_whole_to_test(self):
        rows, result = self.split(realistic())
        reserved = [r["image"] for r in rows if r["session"] == "s10"]
        items = {r["original"]: r["subset"] for r in result["items"]}
        for name in reserved:
            self.assertEqual(items.get(name), "test", name)
        self.assertEqual(
            {r["session"] for r in result["items"] if r["subset"] == "test"}, {"s10"}
        )
        # Reserva explícita (lista o texto) y sesión inexistente.
        spec = realistic()
        spec["s11"] = [(s, c, 4) for s in POSITIVES for c in COLORS]
        _, auto = self.split(spec)
        self.assertEqual(auto["reserved_test"], ["s11"])  # la más reciente
        _, explicit = self.split(spec, reserved_test=["s10"])
        self.assertEqual(explicit["reserved_test"], ["s10"])
        self.assertFalse(explicit["parameters"]["reserved_test_auto"])
        self.assertEqual(
            {r["session"] for r in explicit["items"] if r["subset"] == "test"},
            {"s10"},
        )
        _, both = self.split(spec, reserved_test=["s11", "s10"])
        self.assertEqual(both["reserved_test"], ["s10", "s11"])
        with self.assertRaises(ValueError):
            self.split(spec, reserved_test=["s99"])

    def test_missing_color_in_a_subset_is_not_ready(self):
        # Verde solo existe en la sesión reservada: sin verde en train/validation.
        spec = realistic()
        del spec["s08"]
        _, result = self.split(spec)
        self.assertFalse(result["training_ready"])
        for subset in ("train", "validation"):
            self.assertIn(
                f"Color verde sin positivos en {subset} ({subset}=0): "
                "división NO habilitada para entrenamiento",
                result["warnings"],
            )
        self.assertFalse(any("Color rojo sin positivos" in w for w in result["warnings"]))

    def test_without_mixed_session_not_ready(self):
        spec = realistic()
        del spec["s10"]
        _, result = self.split(spec)
        self.assertFalse(result["training_ready"])
        self.assertEqual(result["reserved_test"], [])
        self.assertIn(NO_RESERVED_TEST, result["warnings"])
        self.assertEqual(result["summary"]["test"]["total"], 0)
        self.assertIn("Sesión reservada para prueba: ninguna", describe_split(result))
        # Una sesión con las 3 formas pero solo 2 colores tampoco es reservable.
        spec["s10"] = [(s, c, 4) for s in POSITIVES for c in ("rojo", "azul")]
        _, partial = self.split(spec)
        self.assertEqual(partial["reserved_test"], [])
        self.assertIn(NO_RESERVED_TEST, partial["warnings"])

    def test_negatives_never_count_as_color(self):
        # s10 aporta verde solo como negativo rojo/verde/sin_color: la sesión
        # mixta (positivos) es s11; en train/validation el verde positivo falta.
        spec = {
            "s06": [(s, "rojo", 24) for s in POSITIVES],
            "s07": [(s, "azul", 24) for s in POSITIVES],
            "s08": [("no_objetivo", "verde", 24), ("no_objetivo", "sin_color", 24)],
            "s11": [(s, c, 4) for s in POSITIVES for c in COLORS],
        }
        _, result = self.split(spec)
        self.assertFalse(result["training_ready"])
        train = result["summary"]["train"]
        self.assertGreater(train["colors"]["verde"], 0)  # negativos verdes
        self.assertEqual(train["positive_colors"]["verde"], 0)
        self.assertGreater(train["colors"]["sin_color"], 0)
        self.assertNotIn("sin_color", train["positive_colors"])
        self.assertIn(
            "Color verde sin positivos en train (train=0): "
            "división NO habilitada para entrenamiento",
            result["warnings"],
        )
        # Los negativos se estratifican por color: clases distintas.
        classes = {(g["shape"], g["color"]) for g in result["groups"]}
        self.assertIn(("no_objetivo", "verde"), classes)
        self.assertIn(("no_objetivo", "sin_color"), classes)

    def test_informative_and_blocking_counts(self):
        # Pocos positivos (n=12 por forma) y pocos negativos en train.
        spec = realistic(n=12, mixed=2, negatives=8)
        _, result = self.split(spec)
        warnings = result["warnings"]
        self.assertFalse(result["training_ready"])
        neg = result["summary"]["train"]["shapes"]["no_objetivo"]
        self.assertIn(
            f"Pocos negativos en entrenamiento (train={neg}; se requieren >= 10): "
            "división NO habilitada para entrenamiento",
            warnings,
        )
        for color in COLORS:
            for subset in SUBSETS:
                count = result["summary"][subset]["positive_colors"][color]
                minimum = 30 if subset == "train" else 10
                self.assertGreater(count, 0)
                if count < minimum:
                    expected = (
                        f"Pocos positivos de color {color} en {subset} "
                        f"({subset}={count}; se recomiendan >= {minimum}). "
                        "Aviso informativo, no bloquea"
                    )
                    self.assertIn(expected, warnings)
        # Solo los avisos de pocos positivos no bloquean.
        _, ok = self.split(realistic(n=24, mixed=2))
        self.assertTrue(ok["training_ready"], ok["warnings"])
        self.assertTrue(any(w.startswith("Pocos positivos de color") for w in ok["warnings"]))

    def test_reserved_session_without_negatives_is_informative(self):
        spec = realistic()
        spec["s10"] = [(s, c, 4) for s in POSITIVES for c in COLORS]
        _, result = self.split(spec)
        self.assertTrue(result["training_ready"], result["warnings"])
        self.assertTrue(
            any(
                w.startswith("La sesión reservada para prueba (s10) no aporta negativos")
                for w in result["warnings"]
            )
        )

    def test_unreviewed_and_missing_time_block_training(self):
        spec = realistic()
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, spec, unreviewed={"images/s06_cubo_rojo_000.png"})
            result = split_sessions(d, mode="bloques")
        self.assertFalse(result["training_ready"])
        self.assertIn(
            "Hay muestras sin revisar: esta división NO está habilitada para entrenamiento",
            result["warnings"],
        )
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, spec)
            manifest = Path(d) / "metadata/manifest.csv"
            text = manifest.read_text(encoding="utf-8")
            manifest.write_text(
                text.replace(rows[0]["captured_utc"], "", 1), encoding="utf-8"
            )
            result = split_sessions(d, mode="bloques")
        self.assertFalse(result["training_ready"])
        self.assertTrue(
            any("sin captured_utc válido" in w for w in result["warnings"])
        )

    def test_deterministic_with_seed(self):
        spec = realistic()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            build(a, spec)
            first = split_sessions(a, mode="bloques", seed=7)
            first_bytes = (Path(a) / "metadata/split_sessions.json").read_bytes()
            self.assertEqual(split_sessions(a, mode="bloques", seed=7), first)
            self.assertEqual(
                (Path(a) / "metadata/split_sessions.json").read_bytes(), first_bytes
            )
            copy = Path(b) / "copia"
            shutil.copytree(a, copy)
            split_sessions(copy, mode="bloques", seed=7)
            self.assertEqual(
                (copy / "metadata/split_sessions.json").read_bytes(), first_bytes
            )
            other = [
                split_sessions(a, mode="bloques", seed=s) for s in (1, 2, 3, 4, 5)
            ]
        self.assertEqual(first["seed"], 7)
        # La semilla cambia la elección de bloques (al menos en alguna).
        self.assertTrue(
            any(o["groups"] != first["groups"] for o in other)
        )
        self.assertTrue(all(o["training_ready"] for o in other))

    def test_invalid_mode_and_options(self):
        with tempfile.TemporaryDirectory() as d:
            build(d, realistic())
            with self.assertRaises(ValueError):
                split_sessions(d, mode="otro")
            with self.assertRaises(ValueError):
                split_sessions(d, reserved_test=["s10"])  # modo sesiones
            with self.assertRaises(ValueError):
                split_sessions(d, mode="bloques", burst_window_s=-1)
            self.assertFalse((Path(d) / "metadata/split_sessions.json").exists())


class SplitCompatibilityTests(unittest.TestCase):
    def test_session_mode_unchanged_and_both_schemas_readable(self):
        spec = {f"s{i}": [(s, "rojo", 2) for s in POSITIVES] for i in range(5)}
        with tempfile.TemporaryDirectory() as d:
            build(d, spec)
            old = split_sessions(d)  # por defecto: modo sesiones
            self.assertEqual(old["schema_version"], 2)
            self.assertNotIn("mode", old)
            self.assertEqual(
                set(old),
                {
                    "schema_version", "valid", "training_ready", "seed",
                    "ratios_proposed", "sessions", "items", "summary", "warnings",
                },
            )
            info_old = read_split_info(d)
            text_old = describe_split(
                json.loads((Path(d) / "metadata/split_sessions.json").read_text("utf-8"))
            )
            new = split_sessions(d, mode="bloques", reserved_test=["s4"])
            info_new = read_split_info(d)
        self.assertTrue(text_old.startswith("División por sesiones · semilla 42"))
        # Mismo texto que mostraba show_split antes de M0d para el modo sesiones.
        previous = (
            f'División por sesiones · semilla {old["seed"]}\n'
            f'Habilitada para entrenamiento: {old["training_ready"]}\n\n'
            + "".join(
                f'{k}: {v["total"]} originales\nFormas: {v["shapes"]}\n'
                f'Colores: {v["colors"]}\n\n'
                for k, v in old["summary"].items()
            )
            + "\n".join(old["warnings"])
        )
        self.assertEqual(text_old, previous)
        self.assertTrue(info_old["existe"] and info_old["valid"])
        self.assertTrue(info_new["existe"] and info_new["valid"])
        self.assertEqual(info_new["training_ready"], new["training_ready"])
        text_new = describe_split(new)
        self.assertTrue(text_new.startswith("División por bloques de tiempo"))
        self.assertIn(BLOCK_SCOPE, text_new)
        self.assertIn("Sesión reservada para prueba: s4", text_new)
        # Un archivo antiguo mínimo (sin mode ni campos nuevos) se describe igual.
        legacy = {
            "schema_version": 2, "valid": True, "training_ready": False, "seed": 1,
            "sessions": {"a": "train"}, "items": [], "warnings": ["x"],
            "summary": {"train": {"total": 0, "shapes": {}, "colors": {}}},
        }
        self.assertIn("División por sesiones · semilla 1", describe_split(legacy))
        self.assertTrue(describe_split(legacy).endswith("x"))

    def test_schema2_session_reader_fails_safe_on_block_file(self):
        """Un lector que asigna por ``sessions`` (como el de entrenamiento del
        esquema 2) no puede asignar ninguna muestra con un archivo de bloques:
        todas sus sesiones faltan y debe rechazarlo, nunca mezclar subconjuntos."""
        with tempfile.TemporaryDirectory() as d:
            rows = build(d, realistic())
            data = split_sessions(d, mode="bloques")
        sessions = data.get("sessions") or {}
        missing = sorted({r["session"] for r in rows} - set(sessions))
        self.assertEqual(missing, sorted({r["session"] for r in rows}))
        self.assertFalse(any(sessions.get(r["session"]) for r in rows))

    def test_label_correction_invalidates_block_split(self):
        from dataset.review_tool import apply_label

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as backup:
            rows = build(d, realistic())
            result = split_sessions(d, mode="bloques")
            self.assertNotIn("corrections_digest", result)
            apply_label(
                d, rows[0]["image"], "cilindro", "rojo", reason="prueba",
                backup_dir=backup,
            )
            stored = json.loads(
                (Path(d) / "metadata/split_sessions.json").read_text(encoding="utf-8")
            )
            self.assertIs(stored["valid"], False)
            self.assertTrue(describe_split(stored).startswith("División no válida"))
            self.assertIs(read_split_info(d)["valid"], False)
            # Al regenerar se usa la etiqueta efectiva y se guarda el digest.
            again = split_sessions(d, mode="bloques")
        self.assertIn("corrections_digest", again)
        item = next(
            r for r in again["items"] + again["excluded_margin"]
            if r["original"] == rows[0]["image"]
        )
        self.assertEqual(item["shape"], "cilindro")


class SplitDialogTests(unittest.TestCase):
    def test_prepare_split_defaults_to_blocks_and_shows_warnings(self):
        """«Preparar división» usa el modo bloques por defecto y muestra el
        alcance y los avisos por color sin pasos extra. Hardware y cámara
        bloqueados; dataset sintético temporal."""
        import gc
        import time
        from tkinter import ttk
        from unittest.mock import patch

        from app.application import Application
        from app.config import defaults
        from hardware.bridge import HTTPBridge
        from hardware.camera import Camera
        from tests.test_ui_redesign import pump
        from ui.main_window import MainWindow

        def widgets(parent):
            for child in parent.winfo_children():
                yield child
                yield from widgets(child)

        gc.collect()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "dataset"
            root.mkdir()
            spec = realistic()
            del spec["s08"]  # verde ausente en train/validation
            build(root, spec)
            config = defaults()
            config["dataset_dir"] = str(root)
            with patch("app.application.load", return_value=config), patch.object(
                HTTPBridge, "request", side_effect=AssertionError("Hardware prohibido")
            ), patch.object(Camera, "_open", side_effect=AssertionError("Cámara prohibida")):
                from hardware.simulator import Simulator
                app = Application(bridge_factory=lambda _c: (s := Simulator(), s, s, s))
                window = MainWindow(app)
                try:
                    pump(window, 0.1)
                    tab = window.dataset
                    tab.tools_dialog()
                    pump(window, 0.05)
                    self.assertEqual(tab.split_mode.get(), "bloques")
                    prepare = next(
                        w
                        for w in widgets(window)
                        if isinstance(w, ttk.Button)
                        and w.cget("text") == "Preparar división"
                    )
                    prepare.invoke()
                    end = time.monotonic() + 30
                    while "bloques" not in tab.review_text.get("1.0", "end"):
                        self.assertLess(time.monotonic(), end, "sin resultado")
                        pump(window, 0.05)
                    text = tab.review_text.get("1.0", "end")
                    stored = json.loads(
                        (root / "metadata/split_sessions.json").read_text("utf-8")
                    )
                finally:
                    app.close()
                    window.destroy()
                    gc.collect()
        self.assertEqual(stored["mode"], "bloques")
        self.assertEqual(stored["reserved_test"], ["s10"])
        self.assertIn(BLOCK_SCOPE, text)
        self.assertIn("Sesión reservada para prueba: s10", text)
        self.assertIn("Habilitada para entrenamiento: False", text)
        self.assertIn("Color verde sin positivos en train (train=0)", text)


if __name__ == "__main__":
    unittest.main()
