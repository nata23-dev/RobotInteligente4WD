"""Pruebas del módulo M0 (inventario y respaldo de solo lectura).

Todos los datasets son SINTÉTICOS y se crean en directorios temporales; nunca se
lee ni escribe el dataset del repositorio.
"""

import ast
import builtins
import csv
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

from app.vision_config import dataset_defaults
from dataset import inventory as inv
from dataset.quality import measure
from dataset.tools import image_digest
from scripts import dataset_inventory as tool

REPO = Path(__file__).resolve().parents[1]
BASE_TIME = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
COLOR_BGR = {"rojo": (30, 30, 220), "verde": (40, 200, 40), "azul": (220, 60, 30)}
FAKE_KEY = "clave-falsa-" + "9f8e7d6c5b4a"
FAKE_URL = "http://192.0.2.77/robot-falso"
FAKE_SSID = "RedFalsaM0"


def write_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(data.tobytes())


def synthetic(seed, color="rojo", brightness=120, size=(320, 240), square=70):
    """Fondo gris con ruido (dHash aleatorio) y un cuadrado del color pedido."""
    rng = np.random.default_rng(seed)
    w, h = size
    lo, hi = max(0, brightness - 20), min(255, brightness + 20)
    gray = rng.integers(lo, hi + 1, (h, w), dtype=np.uint8)
    image = cv2.merge([gray, gray, gray])
    x = int(rng.integers(10, w - square - 10))
    y = int(rng.integers(10, h - square - 10))
    if color:
        image[y : y + square, x : x + square] = COLOR_BGR[color]
    return image, [x - 4, y - 4, x + square + 4, y + square + 4]


def tree_state(root):
    """Contenido, lista y mtime_ns de TODO el árbol (para probar solo lectura)."""
    state = {}
    for current, _, names in os.walk(root):
        for name in names:
            path = Path(current) / name
            data = path.read_bytes()
            state[path.relative_to(root).as_posix()] = (
                hashlib.sha256(data).hexdigest(),
                len(data),
                path.stat().st_mtime_ns,
            )
    return state


class Synthetic:
    """Generador de datasets sintéticos con el mismo formato que la aplicación."""

    def __init__(self, root):
        self.root = Path(root)
        self.rows, self.side, self.images = [], [], {}
        self.n = 0
        self.reviews = {}

    def add(self, shape, color, session, *, brightness=120, image=None, crop=True,
            roi=True, source="camara_real", negative_kind=None, context=None,
            paint="auto", review=None):
        self.n += 1
        box = None
        if image is None:
            tint = (color if color in COLOR_BGR else None) if paint == "auto" else paint
            image, box = synthetic(self.n * 7919, tint, brightness)
        ident = f"{self.n:032x}"
        rel = f"images/{shape}/{session}/{ident}.png"
        write_png(self.root / rel, image)
        self.images[rel] = image
        h, w = image.shape[:2]
        self.rows.append({
            "image": rel, "shape": shape, "color": color, "session": session,
            "captured_utc": (BASE_TIME + timedelta(seconds=30 * self.n)).isoformat(),
            "frame_id": str(self.n), "received_monotonic": "1.0",
            "age_at_save_s": "0.01", "width": str(w), "height": str(h),
            "source": source,
        })
        record = {
            "schema_version": 2, "id": ident, "original": rel, "source": source,
            "shape": shape, "color": color, "session": session,
            "transform": {"rotation": 0, "flip_horizontal": False, "flip_vertical": False},
            "quality": {"sha256": inv.pixel_digest(image)},
            "review": "sin_revisar", "crop": None, "roi": None,
            "capture_context": context or {},
            "negative_kind": negative_kind,
        }
        if box and roi:
            record["roi"] = box
        if box and crop:
            x1, y1, x2, y2 = box
            cp = f"derived/{shape}/{session}/{ident}.png"
            write_png(self.root / cp, image[y1:y2, x1:x2])
            record["crop"] = cp
        self.side.append(record)
        if review:
            self.reviews[rel] = {"state": review, "updated_utc": BASE_TIME.isoformat()}
        return rel

    def write(self):
        meta = self.root / "metadata"
        meta.mkdir(parents=True, exist_ok=True)
        with (meta / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=inv.MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        (meta / "vision_v2.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.side),
            encoding="utf-8",
        )
        if self.reviews:
            (meta / "reviews.json").write_text(json.dumps(self.reviews), encoding="utf-8")
        return self


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = tool.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


def git(root, *args):
    return subprocess.run(
        ["git", "-c", "core.hooksPath=hooks-no-existentes", "-c", "commit.gpgsign=false",
         "-c", "core.autocrlf=false", *args],
        cwd=root, capture_output=True, check=True,
    )


def git_available():
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class Base(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name) / "proyecto"
        self.dataset = self.project / "dataset"
        self.dataset.mkdir(parents=True)
        (self.dataset / "__init__.py").write_text("", encoding="utf-8")
        self.out = Path(self.temp.name) / "salidas"

    def tearDown(self):
        for current, dirs, names in os.walk(self.temp.name):
            for name in dirs + names:
                try:
                    os.chmod(os.path.join(current, name), stat.S_IWRITE | stat.S_IREAD)
                except OSError:
                    pass
        self.temp.cleanup()

    def info(self, root=None):
        return inv.resolve_root(self.project, root or self.dataset)

    def run_inventory(self, name="inv", **kwargs):
        kwargs.setdefault("use_git", False)
        return inv.run_inventory(self.info(), output=self.out / name, **kwargs)

    def basic(self, sessions=("s1", "s2", "s3"), reviews=None):
        ds = Synthetic(self.dataset)
        for s in sessions:
            for shape in inv.SHAPES:
                ds.add(shape, "rojo", s, review=reviews)
        return ds.write()


class ReadOnlyTests(Base):
    def test_inventory_backup_verify_leave_tree_identical(self):
        ds = self.basic()
        ds.add("cubo", "azul", "s1")
        ds.write()
        (self.dataset / "metadata/transactions").mkdir()
        (self.dataset / "metadata/transactions/abc.json").write_text("{}", encoding="utf-8")
        before = tree_state(self.dataset)
        self.run_inventory(contacts=True)
        result = inv.backup(self.info())
        self.assertEqual(result["estado"], "correcto", result.get("causa"))
        inv.verify_backup(result["destino"], self.info())
        self.assertEqual(before, tree_state(self.dataset))

    def test_no_write_operation_targets_the_dataset(self):
        """Guardia dinámica: intercepta open/rename/unlink/makedirs durante todo."""
        self.basic()
        root = os.path.normcase(os.path.realpath(self.dataset))
        violations = []
        real_open = builtins.open

        def inside(path):
            text = inv._plain(os.fspath(path)) if isinstance(path, (str, os.PathLike)) else ""
            return text and os.path.normcase(os.path.realpath(text)).startswith(root)

        def guarded_open(file, mode="r", *args, **kwargs):
            if any(c in mode for c in "wax+") and inside(file):
                violations.append(("open", file, mode))
            return real_open(file, mode, *args, **kwargs)

        def recorder(name, real):
            def wrapper(*args, **kwargs):
                if any(inside(a) for a in args[:2]):
                    violations.append((name, args))
                return real(*args, **kwargs)
            return wrapper

        with patch("builtins.open", guarded_open), \
             patch("os.rename", recorder("rename", os.rename)), \
             patch("os.replace", recorder("replace", os.replace)), \
             patch("os.unlink", recorder("unlink", os.unlink)), \
             patch("os.remove", recorder("remove", os.remove)), \
             patch("os.makedirs", recorder("makedirs", os.makedirs)), \
             patch("os.chmod", recorder("chmod", os.chmod)), \
             patch("os.utime", recorder("utime", os.utime)):
            self.run_inventory()
            result = inv.backup(self.info())
            inv.verify_backup(result["destino"], self.info())
        self.assertEqual(violations, [])

    def test_read_only_files(self):
        self.basic()
        before = tree_state(self.dataset)
        for current, _, names in os.walk(self.dataset):
            for name in names:
                os.chmod(os.path.join(current, name), stat.S_IREAD)
        result = self.run_inventory()
        self.assertEqual(result["report"]["conteos"]["originales_reales"], 9)
        self.assertEqual(inv.backup(self.info())["estado"], "correcto")
        self.assertEqual(before, tree_state(self.dataset))


class StaticGuardTests(unittest.TestCase):
    FORBIDDEN = {
        "consistent", "recover", "commit", "atomic_bytes", "split_sessions",
        "originals", "review", "set_review", "DatasetCapture", "Burst", "derive",
        "set_derivative_review", "save_record",
    }
    FORBIDDEN_MODULES = {
        "dataset.storage", "dataset.tools", "dataset.capture", "dataset.burst",
        "dataset.normalize",
    }
    MUTATORS = {
        "unlink", "remove", "rename", "rmdir", "removedirs", "truncate", "chmod",
        "utime", "write_text", "write_bytes", "mkdir", "makedirs", "link",
        "symlink", "rmtree", "imwrite", "touch",
    }
    WRITERS = {"_open_exclusive", "_write_exclusive", "_make_dir", "_rename_outside"}
    FILES = (REPO / "dataset/inventory.py", REPO / "scripts/dataset_inventory.py")

    def walk_with_function(self, tree):
        def visit(node, function):
            for child in ast.iter_child_nodes(node):
                name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
                yield child, name
                yield from visit(child, name)
        yield from visit(tree, None)

    def test_no_forbidden_imports_or_calls(self):
        for path in self.FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node, _ in self.walk_with_function(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, self.FORBIDDEN_MODULES, path)
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, self.FORBIDDEN_MODULES, path)
                    for alias in node.names:
                        self.assertNotIn(alias.name, self.FORBIDDEN, path)
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, self.FORBIDDEN, f"{path}: {node.id}")
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, self.FORBIDDEN, f"{path}: {node.attr}")

    def test_writes_only_through_guarded_helpers(self):
        for path in self.FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node, function in self.walk_with_function(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                where = f"{path.name}:{node.lineno} ({function})"
                if name == "open":
                    mode = node.args[1] if len(node.args) > 1 else next(
                        (k.value for k in node.keywords if k.arg == "mode"), None)
                    zip_entry = (isinstance(func, ast.Attribute)
                                 and getattr(func.value, "id", "") == "archive")
                    if isinstance(mode, ast.Constant) and any(c in mode.value for c in "wax+"):
                        if zip_entry:
                            # Entrada dentro del ZIP propio (abierto con _open_exclusive).
                            self.assertEqual(function, "backup", where)
                        else:
                            self.assertIn(function, self.WRITERS, where)
                    elif mode is not None and not isinstance(mode, ast.Constant):
                        self.fail(f"modo de open no literal: {where}")
                elif name in self.MUTATORS:
                    self.assertIn(function, self.WRITERS, where)
                elif name == "replace" and len(node.args) == 1:
                    self.fail(f"Path.replace no permitido: {where}")
                elif name == "ZipFile" and len(node.args) > 1:
                    self.assertIsInstance(node.args[0], ast.Name, where)  # flujo propio
                elif name == "run" and isinstance(func, ast.Attribute) and getattr(func.value, "id", "") == "subprocess":
                    self.assertEqual(function, "_git", where)
            if path.name == "dataset_inventory.py":
                self.assertNotIn("open(", path.read_text(encoding="utf-8"))

    def test_each_writer_checks_destination_first(self):
        tree = ast.parse(self.FILES[0].read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in self.WRITERS:
                calls = [n.func.id for n in ast.walk(node)
                         if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
                self.assertIn("_assert_outside", calls, node.name)
                found.add(node.name)
        self.assertEqual(found, self.WRITERS)

    def test_git_whitelist(self):
        self.assertEqual(set(inv.GIT_ALLOWED),
                         {"rev-parse", "ls-files", "status", "check-ignore", "diff"})
        with self.assertRaises(ValueError):
            inv._git(["checkout", "x"], REPO)
        with self.assertRaises(ValueError):
            inv._git(["commit", "-m", "x"], REPO)


class JournalTests(Base):
    def test_pending_journals_are_intact_and_flagged(self):
        self.basic()
        tx = self.dataset / "metadata/transactions"
        (tx / "abc").mkdir(parents=True)
        (tx / "abc.json").write_bytes(b'{"metadata": {}, "created": ["images/x.png"]}')
        (tx / "abc/backup_0").write_bytes(b"\x00\x01datos")
        (self.dataset / "metadata/manifest.csv.tmp").write_bytes(b"parcial")
        before = tree_state(tx)
        report = self.run_inventory()["report"]
        self.assertEqual(report["estado_transaccional"]["consistencia"],
                         "incierta (transacción pendiente)")
        self.assertFalse(report["estado_transaccional"]["recuperacion_ejecutada"])
        self.assertEqual(report["estado_transaccional"]["journals"],
                         ["metadata/transactions/abc.json"])
        self.assertTrue(report["perfiles"]["inicial_rojo"]["provisional"])
        self.assertTrue(any("PROVISIONALES" in w for w in report["advertencias"]))
        self.assertEqual(before, tree_state(tx))
        result = inv.backup(self.info())
        with zipfile.ZipFile(result["destino"]) as archive:
            self.assertEqual(archive.read("dataset/metadata/transactions/abc/backup_0"),
                             b"\x00\x01datos")
            self.assertIn("dataset/metadata/manifest.csv.tmp", archive.namelist())
        self.assertEqual(before, tree_state(tx))


class PathResolutionTests(Base):
    def config(self, value):
        path = self.project / "config.local.json"
        path.write_text(json.dumps({
            "api_key": FAKE_KEY, "robot_url": FAKE_URL, "wifi_ssid": FAKE_SSID,
            "dataset_dir": value,
        }), encoding="utf-8")
        return path

    def assert_no_secrets(self, *texts, folder=None):
        blobs = list(texts)
        if folder:
            for current, _, names in os.walk(folder):
                for name in names:
                    blobs.append((Path(current) / name).read_bytes().decode("utf-8", "replace"))
        for blob in blobs:
            for secret in (FAKE_KEY, FAKE_URL, FAKE_SSID, "192.0.2.77"):
                self.assertNotIn(secret, blob)

    def test_dataset_root_argument_has_priority(self):
        self.basic()
        self.config("otro_inexistente")
        info = inv.resolve_root(self.project, self.dataset)
        self.assertEqual(info["origin"], "--dataset-root")

    def test_relative_config_value_and_no_leaks(self):
        alt = self.project / "datos alternos ñ"
        ds = Synthetic(alt)
        ds.add("cubo", "rojo", "s1")
        ds.write()
        self.config("datos alternos ñ")
        info = inv.resolve_root(self.project)
        self.assertEqual(info["origin"], "config.local.json")
        self.assertEqual(Path(info["path"]), alt)
        code, out, err = cli("inventory", "--project-root", self.project, "--output",
                             self.out / "a", "--sin-git")
        self.assertEqual(code, 0, err)
        self.assert_no_secrets(out, err, folder=self.out / "a")

    def test_absolute_config_value_with_spaces_and_non_ascii(self):
        alt = Path(self.temp.name) / "otra carpeta áé" / "dataset real"
        ds = Synthetic(alt)
        ds.add("cubo", "rojo", "s1")
        ds.write()
        self.config(str(alt))
        code, out, err = cli("inventory", "--project-root", self.project, "--output",
                             self.out / "b", "--sin-git")
        self.assertEqual(code, 0, err)
        self.assertIn("procedencia: config.local.json", err)
        report = json.loads((self.out / "b/inventario.json").read_text(encoding="utf-8"))
        self.assertEqual(report["conteos"]["originales_reales"], 1)
        self.assert_no_secrets(out, err, folder=self.out / "b")
        code, out, err = cli("backup", "--project-root", self.project)
        self.assertEqual(code, 0, err)
        self.assert_no_secrets(out, err, folder=self.project / ".tools")

    def test_missing_config_uses_default_with_warning(self):
        self.basic()
        info = inv.resolve_root(self.project)
        self.assertEqual(info["origin"], "valor por defecto")
        self.assertTrue(info["warnings"])
        self.assertEqual(Path(info["path"]), self.dataset)

    def test_invalid_config_does_not_print_content(self):
        self.basic()
        (self.project / "config.local.json").write_text(
            "{" + FAKE_KEY + " no json", encoding="utf-8")
        code, out, err = cli("inventory", "--project-root", self.project,
                             "--output", self.out / "c", "--sin-git")
        self.assertEqual(code, 0, err)
        self.assertIn("no es JSON legible", err)
        self.assert_no_secrets(out, err, folder=self.out / "c")

    def test_nonexistent_root_or_file_is_rejected(self):
        code, _, err = cli("inventory", "--project-root", self.project,
                           "--dataset-root", self.project / "no_existe")
        self.assertEqual(code, 2)
        self.assertIn("no existe", err)
        (self.project / "archivo").write_text("x", encoding="utf-8")
        code, _, err = cli("inventory", "--project-root", self.project,
                           "--dataset-root", self.project / "archivo")
        self.assertEqual(code, 2)

    def test_output_inside_dataset_is_rejected(self):
        self.basic()
        before = tree_state(self.dataset)
        code, _, err = cli("inventory", "--project-root", self.project, "--dataset-root",
                           self.dataset, "--output", self.dataset / "informe", "--sin-git")
        self.assertEqual(code, 2)
        self.assertIn("dentro de la raíz del dataset", err)
        self.assertEqual(before, tree_state(self.dataset))

    def test_unrecognized_root_items_are_listed(self):
        self.basic()
        (self.dataset / "notas.txt").write_text("x", encoding="utf-8")
        (self.dataset / "__pycache__").mkdir()
        report = self.run_inventory()["report"]
        self.assertEqual(report["raiz"]["elementos_no_reconocidos"], ["notas.txt"])

    @unittest.skipUnless(os.name == "nt", "rutas largas de Windows")
    def test_windows_long_paths(self):
        top = Path(self.temp.name) / ("carpeta_larga_" * 8)
        deep = Path(inv._long(top / ("sub_" * 30) / "dataset"))
        ds = Synthetic(Path(self.temp.name) / "tmpgen")
        ds.add("cubo", "rojo", "s1")
        ds.write()
        try:
            shutil.copytree(inv._long(Path(self.temp.name) / "tmpgen"), str(deep))
            self.assertGreater(len(inv._plain(str(deep))), 260)
            info = inv.resolve_root(self.project, inv._plain(str(deep)))
            before = inv.snapshot(info["path"])["files"]
            result = inv.run_inventory(info, output=self.out / "largo", use_git=False)
            self.assertEqual(result["report"]["conteos"]["originales_reales"], 1)
            self.assertEqual(before, inv.snapshot(info["path"])["files"])
        finally:
            shutil.rmtree(inv._long(top), ignore_errors=True)


class CountsAndCoherenceTests(Base):
    def test_counts_by_shape_color_session_review_and_negatives(self):
        ds = Synthetic(self.dataset)
        ds.add("cubo", "rojo", "s1", review="aceptada")
        ds.add("cubo", "rojo", "s1", review="rechazada")
        ds.add("cubo", "azul", "s2")
        ds.add("cilindro", "rojo", "s2", context={"distance": "cerca", "lighting": "lateral"})
        ds.add("no_objetivo", "rojo", "s1", negative_kind="candidato_coloreado")
        ds.add("no_objetivo", "sin_color", "s2", negative_kind="fotografia_sin_candidato",
               paint=None)
        ds.add("cubo", "rojo", "s1", source="fixture_prueba")
        ds.write()
        report = self.run_inventory()["report"]
        c = report["conteos"]
        self.assertEqual(c["originales_reales"], 6)
        self.assertEqual(c["por_forma_color"]["cubo·rojo"], 2)
        self.assertEqual(c["por_sesion"]["s2"], {"cilindro·rojo": 1, "cubo·azul": 1,
                                                 "no_objetivo·sin_color": 1})
        self.assertEqual(c["por_revision"], {"sin_revisar": 4, "aceptada": 1,
                                             "rechazada": 1, "estado_invalido": 0})
        self.assertEqual(c["negativos"]["por_negative_kind"],
                         {"candidato_coloreado": 1, "fotografia_sin_candidato": 1})
        self.assertEqual(c["negativos"]["por_color"], {"rojo": 1, "sin_color": 1})
        self.assertEqual(report["coherencia"]["fuentes_no_reales"], {"fixture_prueba": 1})
        self.assertEqual(report["diversidad"]["contexto"]["distance"],
                         {"cerca": 1, "sin dato": 5})

    def test_missing_rows_orphans_corrupt_and_malformed(self):
        ds = self.basic()
        missing = ds.rows[0]["image"]
        (self.dataset / missing).unlink()
        write_png(self.dataset / "images/cubo/s1/huerfano.png", synthetic(5)[0])
        (self.dataset / "images/.gitkeep").write_bytes(b"")  # marcador, no huérfano
        (self.dataset / ds.rows[1]["image"]).write_bytes(b"\x89PNG corrupto")
        (self.dataset / ds.rows[2]["image"]).write_bytes(b"")
        with (self.dataset / "metadata/vision_v2.jsonl").open("a", encoding="utf-8") as s:
            s.write("{esto no es json\n")
            s.write("[1, 2]\n")  # no es un objeto
            s.write(json.dumps({"original": ds.rows[3]["image"], "quality": [1],
                                "transform": "x", "roi": "x", "crop": 5,
                                "capture_context": [1], "negative_kind": [1]}) + "\n")
        (self.dataset / "metadata/reviews.json").write_text("[no válido", encoding="utf-8")
        report = self.run_inventory()["report"]
        h = report["coherencia"]
        self.assertEqual([m["ruta"] for m in h["filas_sin_archivo"]], [missing])
        self.assertEqual(h["huerfanos_originales"], ["images/cubo/s1/huerfano.png"])
        reasons = {u["ruta"]: u["motivo"] for u in h["ilegibles"]}
        self.assertEqual(reasons[ds.rows[1]["image"]], "PNG corrupto o ilegible")
        self.assertEqual(reasons[ds.rows[2]["image"]], "archivo de 0 bytes")
        self.assertTrue(report["metadatos"]["vision_v2"]["hallazgos"])
        self.assertTrue(report["metadatos"]["reviews"]["hallazgos"])
        p = report["perfiles"]["inicial_rojo"]
        self.assertTrue(any("registrada(s) sin archivo" in x for x in p["incumple_C2"]))
        self.assertTrue(any("ilegible" in x for x in p["incumple_C2"]))

    def test_manifest_with_unexpected_columns_and_encoding(self):
        ds = self.basic()
        path = self.dataset / "metadata/manifest.csv"
        text = path.read_text(encoding="utf-8").splitlines()
        text[0] += ",extra"
        text.append(text[1] + ",x,y")  # fila duplicada con columnas de más
        path.write_bytes(("\n".join(text) + "\n").encode("utf-8") + "sesión".encode("latin-1"))
        report = self.run_inventory()["report"]
        problems = [h["problema"] for h in report["metadatos"]["manifest"]["hallazgos"]]
        self.assertIn("encabezado inesperado", problems)
        self.assertTrue(any("codificación" in p for p in problems))
        self.assertEqual(report["conteos"]["originales_reales"], 9)

    def test_empty_and_no_manifest(self):
        report = self.run_inventory("vacio")["report"]
        self.assertEqual(report["conteos"]["originales_reales"], 0)
        self.assertTrue(any("manifest.csv" in w for w in report["advertencias"]))
        self.assertEqual(report["perfiles"]["inicial_rojo"]["nivel"], "C1")


class ParityTests(unittest.TestCase):
    def test_pixel_hash_and_dhash_match_project_algorithms(self):
        with tempfile.TemporaryDirectory() as d:
            for seed in range(6):
                image, _ = synthetic(seed, ("rojo", "verde", "azul", None)[seed % 4],
                                     40 + 30 * seed)
                path = Path(d) / f"{seed}.png"
                write_png(path, image)
                loaded = inv.decode_image(path.read_bytes())
                self.assertEqual(inv.pixel_digest(loaded), image_digest(path))
                q = measure(image, dataset_defaults())
                metrics = inv.image_metrics(loaded)
                self.assertEqual(metrics["dhash"], q["dhash"])
                self.assertEqual(inv.pixel_digest(loaded), q["sha256"])
                self.assertAlmostEqual(metrics["brightness_mean"], q["brightness_mean"])
                self.assertAlmostEqual(metrics["sharpness_laplacian"], q["sharpness_laplacian"])
            gray = np.full((50, 60), 77, np.uint8)
            path = Path(d) / "gris.png"
            write_png(path, gray)
            self.assertEqual(inv.pixel_digest(inv.decode_image(path.read_bytes())),
                             image_digest(path))


class DuplicateAndSplitTests(Base):
    def test_exact_duplicates_within_and_across_sessions(self):
        ds = Synthetic(self.dataset)
        a = ds.add("cubo", "rojo", "s1")
        ds.add("cubo", "rojo", "s1", image=ds.images[a].copy())   # ráfaga
        b = ds.add("cilindro", "rojo", "s2")
        ds.add("cilindro", "rojo", "s3", image=ds.images[b].copy())  # entre sesiones
        ds.add("prisma_triangular", "rojo", "s4")
        ds.write()
        report = self.run_inventory()["report"]
        d = report["duplicados"]
        self.assertEqual(d["pares_exactos"], 2)
        self.assertEqual(d["pares_misma_sesion"], 1)
        self.assertEqual(d["pares_entre_sesiones"], 1)
        groups = report["division_en_seco"]["grupos_tras_unir_duplicados"]
        self.assertEqual(sorted(map(sorted, groups.values())), [["s1"], ["s2", "s3"], ["s4"]])
        self.assertEqual(report["division_en_seco"]["sesiones_independientes"], 4)
        self.assertTrue(report["division_en_seco"]["requisito_tres_grupos"])
        e = report["perfiles"]["inicial_rojo"]["efectivas"]["cubo·rojo"]
        self.assertEqual((e["crudas"], e["efectivas"]), (2, 1))

    def test_similar_dhash_requires_same_position_for_burst(self):
        ds = Synthetic(self.dataset)
        a = ds.add("cubo", "rojo", "s1")
        near = ds.images[a].copy()
        near[0:2, 0:2] = 0  # cambio mínimo: mismo dHash, misma ROI
        ds.add("cubo", "rojo", "s1", image=near)
        ds.side[-1]["roi"] = ds.side[0]["roi"]
        ds.write()
        report = self.run_inventory()["report"]
        self.assertEqual(report["duplicados"]["pares_similares"], 1)
        self.assertEqual(report["perfiles"]["inicial_rojo"]["efectivas"]["cubo·rojo"]["efectivas"], 1)
        ds.side[-1]["roi"] = [0, 0, 20, 20]  # el candidato se movió: no es ráfaga
        (self.dataset / "metadata/vision_v2.jsonl").unlink()
        ds.write()
        report = self.run_inventory("otra")["report"]
        self.assertEqual(report["perfiles"]["inicial_rojo"]["efectivas"]["cubo·rojo"]["efectivas"], 2)

    def test_fewer_than_three_sessions(self):
        self.basic(sessions=("s1", "s2"))
        report = self.run_inventory()["report"]
        self.assertFalse(report["division_en_seco"]["requisito_tres_grupos"])
        p = report["perfiles"]["inicial_rojo"]
        self.assertIn("solo 2 grupo(s) independiente(s) en total; se requieren 3",
                      p["incumple_C2"])
        self.assertFalse(p["division_en_seco"]["factible"])

    def test_dry_split_reports_unrepresented_class(self):
        result = inv.dry_split({"a", "b", "c", "d"}, {"x": {"a", "b", "c"}, "y": {"a"}})
        self.assertFalse(result["factible"])
        missing = result["faltantes_por_conjunto"]
        self.assertEqual(len(missing), 2)
        self.assertTrue(all(v == ["y"] for v in missing.values()))
        ok = inv.dry_split({"a", "b", "c"}, {"x": {"a", "b", "c"}})
        self.assertTrue(ok["factible"])

    def test_existing_split_file_is_only_read(self):
        self.basic()
        split = self.dataset / "metadata/split_sessions.json"
        split.write_text(json.dumps({"valid": True, "training_ready": False}), encoding="utf-8")
        before = split.read_bytes(), split.stat().st_mtime_ns
        report = self.run_inventory()["report"]
        info = report["division_en_seco"]["split_sessions_existente"]
        self.assertEqual((info["existe"], info["training_ready"]), (True, False))
        self.assertEqual(before, (split.read_bytes(), split.stat().st_mtime_ns))


class SnapshotTests(Base):
    def test_compare_detects_changes_and_critical_original(self):
        ds = self.basic()
        snap = self.out / "previa.json"
        self.run_inventory(snapshot_path=snap)
        (self.dataset / "metadata/nuevo.txt").write_text("x", encoding="utf-8")
        (self.dataset / ds.side[0]["crop"]).unlink()
        write_png(self.dataset / ds.rows[1]["image"], synthetic(999)[0])
        old = inv.load_snapshot(snap)
        new = inv.snapshot(self.dataset)
        cmp_ = inv.compare_snapshots(old, new)
        self.assertEqual(cmp_["añadidos"], ["metadata/nuevo.txt"])
        self.assertEqual(cmp_["ausentes"], [ds.side[0]["crop"]])
        self.assertEqual(cmp_["modificados"], [ds.rows[1]["image"]])
        self.assertEqual(cmp_["criticas"], [{"tipo": "original_modificado",
                                             "ruta": ds.rows[1]["image"]}])
        code, _, err = cli("inventory", "--project-root", self.project, "--dataset-root",
                           self.dataset, "--output", self.out / "cmp", "--compare", snap,
                           "--sin-git")
        self.assertEqual(code, 1)
        self.assertIn("ALERTA CRÍTICA", err)

    def test_existing_output_is_never_overwritten(self):
        self.basic()
        self.run_inventory("fijo")
        before = (self.out / "fijo/inventario.json").read_bytes()
        code, _, err = cli("inventory", "--project-root", self.project, "--dataset-root",
                           self.dataset, "--output", self.out / "fijo", "--sin-git")
        self.assertEqual(code, 2)
        self.assertEqual(before, (self.out / "fijo/inventario.json").read_bytes())


class BackupTests(Base):
    def setUp(self):
        super().setUp()
        self.basic()
        (self.dataset / "images/__pycache__").mkdir()
        (self.dataset / "images/__pycache__/x.pyc").write_bytes(b"\x00")
        (self.dataset / "images/codigo.py").write_text("x = 1\n", encoding="utf-8")

    def test_backup_contents_manifests_and_exclusive_names(self):
        now = datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc)
        first = inv.backup(self.info(), now=now)
        second = inv.backup(self.info(), now=now)
        self.assertEqual(first["estado"], "correcto")
        self.assertEqual(Path(first["destino"]).name, "dataset_20261129T100000Z.zip")
        self.assertEqual(Path(second["destino"]).name, "dataset_20261129T100000Z_1.zip")
        self.assertTrue(is_under(first["destino"], self.project / ".tools/backups"))
        with zipfile.ZipFile(first["destino"]) as archive:
            names = archive.namelist()
            manifest = json.loads(archive.read("BACKUP_MANIFEST.json"))
        self.assertFalse(any(n.endswith((".py", ".pyc")) or "__pycache__" in n for n in names))
        self.assertTrue(all(n.startswith("dataset/") for n in names if n != "BACKUP_MANIFEST.json"))
        self.assertEqual(len(manifest["files"]), len(names) - 1)
        self.assertNotIn("__init__.py", " ".join(names))
        external = json.loads(Path(str(first["destino"]) + ".manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(external["zip_sha256"], first["zip_sha256"])
        self.assertTrue(inv.verify_backup(first["destino"])["ok"])

    def test_source_change_during_copy_is_detected_and_kept_as_failed(self):
        before = tree_state(self.dataset)
        target = self.dataset / "metadata/manifest.csv"
        calls = []

        def hook(rel):
            if not calls:
                calls.append(rel)
                with target.open("ab") as stream:  # escritor concurrente simulado
                    stream.write(b"\n")

        result = inv.backup(self.info(), on_file=hook)
        self.assertEqual(result["estado"], "fallido")
        self.assertIn("cambió", result["causa"])
        self.assertTrue(Path(result["conservado_como"]).name.endswith(".fallido"))
        self.assertTrue(Path(result["conservado_como"]).exists())
        self.assertFalse(Path(result["destino"]).exists())
        after = tree_state(self.dataset)
        after.pop("metadata/manifest.csv")
        before.pop("metadata/manifest.csv")
        self.assertEqual(before, after)

    def test_keyboard_interrupt_keeps_partial_marked(self):
        before = tree_state(self.dataset)

        def hook(rel):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            inv.backup(self.info(), on_file=hook)
        failed = list((self.project / ".tools/backups").glob("*.fallido"))
        self.assertEqual(len(failed), 1)
        self.assertEqual(list((self.project / ".tools/backups").glob("*.partial")), [])
        self.assertEqual(before, tree_state(self.dataset))

    def test_destination_inside_dataset_rejected(self):
        before = tree_state(self.dataset)
        with self.assertRaises(inv.UnsafeDestination):
            inv.backup(self.info(), self.dataset / "copia.zip")
        self.assertEqual(before, tree_state(self.dataset))

    def test_destination_outside_tools_without_git_requires_confirmation(self):
        dest = Path(self.temp.name) / "externo" / "copia.zip"
        with self.assertRaises(inv.UnsafeDestination):
            inv.backup(self.info(), dest)
        self.assertFalse(dest.parent.exists())
        result = inv.backup(self.info(), dest, confirmed=True)
        self.assertEqual(result["estado"], "correcto")

    @unittest.skipUnless(git_available(), "Git no disponible")
    def test_destination_not_ignored_by_git_rejected(self):
        git(self.project, "init", "--quiet")
        (self.project / ".gitignore").write_text(".tools/\n", encoding="utf-8")
        (self.project / "README.md").write_text("x\n", encoding="utf-8")
        git(self.project, "add", ".gitignore", "README.md")
        with self.assertRaises(inv.UnsafeDestination):
            inv.backup(self.info(), self.project / "publico" / "copia.zip")
        self.assertFalse((self.project / "publico").exists())
        with self.assertRaises(inv.UnsafeDestination):
            inv.backup(self.info(), self.project / "copia.zip")  # carpeta versionada
        self.assertEqual(inv.backup(self.info())["estado"], "correcto")


def is_under(path, parent):
    return inv.is_inside(path, parent)


class VerifyTests(Base):
    def setUp(self):
        super().setUp()
        self.ds = self.basic()
        self.zip = Path(inv.backup(self.info())["destino"])

    def test_intact_backup(self):
        code, out, _ = cli("verify", self.zip)
        self.assertEqual(code, 0)
        self.assertIn("correcta", out)

    def test_tampered_entry(self):
        tampered = self.zip.with_name("manipulado.zip")
        with zipfile.ZipFile(self.zip) as src, zipfile.ZipFile(tampered, "w") as dst:
            for item in src.infolist():
                data = src.read(item)
                if item.filename.endswith(".png") and "images/" in item.filename:
                    data = data[:-1] + bytes([data[-1] ^ 1])
                    victim = item.filename
                dst.writestr(item, data)
        result = inv.verify_backup(tampered)
        self.assertFalse(result["ok"])
        self.assertTrue(any(victim[len("dataset/"):] == b["ruta"] for b in result["alterados"]))
        code, _, _ = cli("verify", tampered)
        self.assertEqual(code, 1)

    def test_missing_entry_and_external_manifest_mismatch(self):
        broken = self.zip.with_name("incompleto.zip")
        with zipfile.ZipFile(self.zip) as src, zipfile.ZipFile(broken, "w") as dst:
            for item in src.infolist()[1:]:
                dst.writestr(item, src.read(item))
        result = inv.verify_backup(broken)
        self.assertEqual(len(result["faltantes"]), 1)
        shutil.copyfile(str(self.zip) + ".manifest.json", str(broken) + ".manifest.json")
        result = inv.verify_backup(broken)
        self.assertFalse(result["manifiesto_externo"]["coincide_zip"])

    def test_against_live_with_modified_original(self):
        write_png(self.dataset / self.ds.rows[0]["image"], synthetic(4242)[0])
        code, out, err = cli("verify", self.zip, "--against-live", "--project-root",
                             self.project, "--dataset-root", self.dataset)
        self.assertEqual(code, 1)
        self.assertIn("ALERTA CRÍTICA: original_modificado", err)
        self.assertIn("modificados 1", out)


class ProfileTests(Base):
    def red_dataset(self, sessions_per_class, negatives_sessions=(), per=1,
                    review=None, blue=True):
        ds = Synthetic(self.dataset)
        for shape, sessions in sessions_per_class.items():
            for s in sessions:
                for _ in range(per):
                    ds.add(shape, "rojo", s, review=review)
        for s in negatives_sessions:
            for _ in range(per):
                ds.add("no_objetivo", "rojo", s, negative_kind="candidato_coloreado",
                       review=review)
        if blue:
            ds.add("cubo", "azul", "s1", review=review)
            ds.add("cubo", "verde", "s1", review=review)
        return ds.write()

    def profile_file(self, meta):
        path = Path(self.temp.name) / "perfiles.json"
        path.write_text(json.dumps({"inicial_rojo": {"meta_por_clase": meta,
                                                     "negativos": {"meta_orientativa": 2}}}),
                        encoding="utf-8")
        return path

    def test_c1_with_prism_in_one_session_and_out_of_profile(self):
        self.red_dataset({"cubo": ["s1", "s2", "s3"], "cilindro": ["s1", "s2", "s3"],
                          "prisma_triangular": ["s2"]}, ("s1", "s2", "s3"))
        p = self.run_inventory(selected=["inicial_rojo"])["report"]["perfiles"]["inicial_rojo"]
        self.assertEqual(p["nivel"], "C1")
        self.assertIn("prisma_triangular·rojo: 1 grupo independiente, faltan 2", p["incumple_C2"])
        self.assertEqual(set(p["fuera_de_perfil"]), {"cubo·azul", "cubo·verde"})
        self.assertEqual(p["fuera_de_perfil"]["cubo·azul"]["etiqueta"],
                         "reservado para el perfil final")
        self.assertFalse(any("azul" in x or "verde" in x for x in p["incumple_C2"] + p["incumple_C3"]))
        self.assertNotIn("cubo·azul", p["plan_de_captura"])
        self.assertEqual(p["confusion_forma_sesion"]["prisma_triangular"]["alerta"],
                         "depende de una sola sesión")
        self.assertEqual(p["plan_de_captura"]["prisma_triangular·rojo"]["sesiones_faltantes_hasta_C2"], 2)

    def test_c2_and_c3(self):
        sessions = ["s1", "s2", "s3"]
        self.red_dataset({s: sessions for s in inv.SHAPES}, sessions, per=2,
                         review="aceptada")
        profiles = inv.load_profiles(self.profile_file(meta=10))
        p = self.run_inventory(profiles=profiles, selected=["inicial_rojo"])["report"]["perfiles"]["inicial_rojo"]
        self.assertEqual(p["nivel"], "C2", p["incumple_C2"])
        self.assertIn("cubo·rojo: 6 efectivas aceptadas, faltan 4 para la meta inicial de 10",
                      p["incumple_C3"])
        profiles = inv.load_profiles(self.profile_file(meta=6))
        p = self.run_inventory("c3", profiles=profiles, selected=["inicial_rojo"])["report"]["perfiles"]["inicial_rojo"]
        self.assertEqual(p["nivel"], "C3", p["incumple_C3"])
        self.assertTrue(p["division_en_seco"]["factible"])

    def test_unreviewed_blocks_c2(self):
        sessions = ["s1", "s2", "s3"]
        self.red_dataset({s: sessions for s in inv.SHAPES}, sessions)
        p = self.run_inventory(selected=["inicial_rojo"])["report"]["perfiles"]["inicial_rojo"]
        self.assertEqual(p["nivel"], "C1")
        self.assertTrue(p["captura_completa"])
        self.assertTrue(any("sin revisar" in x for x in p["incumple_C2"]))

    def test_burst_reduces_effective_count(self):
        ds = Synthetic(self.dataset)
        a = ds.add("cubo", "rojo", "s1")
        for _ in range(3):
            ds.add("cubo", "rojo", "s1", image=ds.images[a].copy())
        ds.write()
        result = self.run_inventory()
        e = result["report"]["perfiles"]["inicial_rojo"]["efectivas"]["cubo·rojo"]
        self.assertLess(e["efectivas"], e["crudas"])
        self.assertEqual((e["crudas"], e["efectivas"]), (4, 1))
        reasons = [s["reason"] for s in result["suspects"]]
        self.assertEqual(reasons.count("duplicado_ráfaga"), 3)

    def test_color_discrepancy_suggestions(self):
        ds = Synthetic(self.dataset)
        blue_as_red = ds.add("cubo", "rojo", "s1", paint="azul")
        green_as_blue = ds.add("cubo", "azul", "s1", paint="verde")
        ok = ds.add("cubo", "rojo", "s1")
        no_data = ds.add("cilindro", "rojo", "s1", crop=False, roi=False)
        roi_only = ds.add("cilindro", "verde", "s1", crop=False, paint="azul")
        ds.write()
        result = self.run_inventory()
        by = {(s["original"], s["reason"]): s for s in result["suspects"]}
        self.assertEqual(by[(blue_as_red, "color_discrepante")]["severity"], "alta")
        self.assertIn("dominante azul", by[(blue_as_red, "color_discrepante")]["detail"])
        self.assertIn("dominante verde", by[(green_as_blue, "color_discrepante")]["detail"])
        self.assertIn("roi_sidecar", by[(roi_only, "color_discrepante")]["detail"])
        self.assertNotIn((ok, "color_discrepante"), by)
        records = {r["original"]: r for r in result["report"]["originales"]}
        self.assertEqual(records[no_data]["color_dominante"]["resultado"], "sin dato")
        self.assertNotIn((no_data, "color_discrepante"), by)  # el rojo sí aparece

    def test_lighting_atypical_session(self):
        ds = Synthetic(self.dataset)
        for _ in range(4):
            ds.add("cubo", "rojo", "oscura", brightness=20)
            ds.add("cubo", "rojo", "clara", brightness=160)
            ds.add("cubo", "rojo", "media", brightness=110)
        ds.write()
        result = self.run_inventory()
        light = result["report"]["iluminacion"]
        self.assertTrue(light["por_sesion"]["oscura"]["atipica"])
        self.assertGreater(light["diferencia_maxima_entre_sesiones"], 100)
        dark = [s for s in result["suspects"] if s["reason"] == "iluminacion_atipica"]
        self.assertEqual({s["session"] for s in dark}, {"oscura"})

    def test_profile_file_overrides_and_invalid_json(self):
        profiles = inv.load_profiles(self.profile_file(meta=7))
        self.assertEqual(profiles["inicial_rojo"]["meta_por_clase"], 7)
        self.assertEqual(profiles["inicial_rojo"]["negativos"]["sesiones_minimas"], 3)
        self.assertEqual(profiles["final_nueve"]["meta_por_clase"], 50)
        bad = Path(self.temp.name) / "malo.json"
        bad.write_text("{no es json", encoding="utf-8")
        with self.assertRaises(inv.InventoryError):
            inv.load_profiles(bad)
        bad.write_text(json.dumps({"inicial_rojo": {"meta_por_clase": "50"}}), encoding="utf-8")
        with self.assertRaises(inv.InventoryError):
            inv.load_profiles(bad)
        self.basic()
        code, _, err = cli("inventory", "--project-root", self.project, "--dataset-root",
                           self.dataset, "--profile-file", bad, "--sin-git")
        self.assertEqual(code, 2)
        self.assertIn("meta_por_clase", err)

    def test_final_profile_counts_all_colors(self):
        self.red_dataset({"cubo": ["s1"]}, ())
        p = self.run_inventory(selected=["final_nueve"])["report"]["perfiles"]["final_nueve"]
        self.assertEqual(len(p["clases"]), 10)
        self.assertEqual(p["fuera_de_perfil"], {})
        self.assertEqual(p["matriz_cobertura"]["cubo·azul"]["sin_revisar"], 1)

    def test_suspects_csv_format(self):
        ds = Synthetic(self.dataset)
        a = ds.add("cubo", "rojo", "s1")
        ds.add("cubo", "rojo", "s1", image=ds.images[a].copy())
        ds.write()
        result = self.run_inventory()
        raw = (result["output"] / "sospechosas.csv").read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(rows[0], ["original", "reason", "detail", "severity", "session",
                                   "shape", "color", "review_state"])
        self.assertTrue(all(r[1] in inv.SUSPECT_REASONS for r in rows[1:]))
        self.assertIn("duplicado_ráfaga", {r[1] for r in rows[1:]})


@unittest.skipUnless(git_available(), "Git no disponible")
class GitStateTests(Base):
    def test_versioned_and_modified_original_is_critical(self):
        ds = self.basic()
        git(self.project, "init", "--quiet")
        git(self.project, "config", "user.name", "Fixture M0")
        git(self.project, "config", "user.email", "fixture@example.invalid")
        git(self.project, "add", "dataset")
        git(self.project, "commit", "--quiet", "-m", "base sintetica")
        extra = ds.add("cubo", "rojo", "s9")  # nuevo, sin versionar: no es crítico
        ds.write()
        report = inv.run_inventory(self.info(), output=self.out / "g1")["report"]
        self.assertEqual(report["criticas"], [])
        records = {r["original"]: r for r in report["originales"]}
        self.assertTrue(records[ds.rows[0]["image"]]["versionado"])
        self.assertFalse(records[extra]["versionado"])
        write_png(self.dataset / ds.rows[0]["image"], synthetic(31337)[0])
        code, _, err = cli("inventory", "--project-root", self.project, "--dataset-root",
                           self.dataset, "--output", self.out / "g2")
        self.assertEqual(code, 1)
        self.assertIn("original_versionado_modificado", err)

    def test_without_git_only_warns(self):
        self.basic()
        report = inv.run_inventory(self.info(), output=self.out / "g3")["report"]
        self.assertFalse(report["git"]["disponible"])
        self.assertTrue(any("Git no disponible" in w for w in report["advertencias"]))
        self.assertEqual(report["criticas"], [])


class ReportTests(Base):
    def test_markdown_and_outputs(self):
        self.basic()
        result = self.run_inventory(contacts=True)
        md = (result["output"] / "inventario.md").read_text(encoding="utf-8")
        self.assertIn("no es una división ni una validación de entrenamiento", md)
        self.assertIn("Perfil `inicial_rojo`", md)
        self.assertNotIn("suficiente", md.lower().replace("insuficiente", ""))
        report = json.loads((result["output"] / "inventario.json").read_text(encoding="utf-8"))
        self.assertEqual(report["schema_version"], 1)
        self.assertNotIn(Path(self.temp.name).name, json.dumps(report, ensure_ascii=False))
        sheets = list((result["output"] / "contactos").glob("*.png"))
        self.assertEqual(len(sheets), 9)
        self.assertTrue((result["output"] / "contactos/indice.csv").exists())


if __name__ == "__main__":
    unittest.main()
