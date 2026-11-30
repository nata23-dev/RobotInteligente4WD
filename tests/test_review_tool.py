"""Pruebas de escritura no destructiva, lotes, división, atomicidad y CLI (M0b).

Solo datos SINTÉTICOS en directorios temporales; nunca el dataset del repositorio.
"""

import ast
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dataset import labels
from dataset import review_tool as rt
from dataset import storage
from dataset.tools import review, set_review, split_sessions
from scripts.dataset_review import main as cli
from tests.test_labels import make_dataset, png

PROJECT = Path(__file__).resolve().parents[1]
PROTECTED = ("images", "derived")
PROTECTED_FILES = ("metadata/manifest.csv", "metadata/vision_v2.jsonl")


def snapshot(root):
    """Hash y mtime_ns de originales, recortes, manifiesto y sidecar."""
    root = Path(root)
    found = {}
    for folder in PROTECTED:
        for path in sorted((root / folder).rglob("*")):
            if path.is_file():
                found[path.relative_to(root).as_posix()] = (
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    path.stat().st_mtime_ns,
                )
    for name in PROTECTED_FILES:
        path = root / name
        if path.exists():
            found[name] = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    return found


def run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli(list(args))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    sessions = 6

    def setUp(self):
        rt.reset_backup_session()
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root, self.names = make_dataset(self.base, sessions=self.sessions)
        self.backup = self.base / "backups"
        self.name = self.names[0]

    def tearDown(self):
        rt.reset_backup_session()
        self.temp.cleanup()

    def record(self, name=None):
        return labels.resolve(self.root).by_original()[name or self.name]

    def lines(self):
        path = self.root / labels.CORRECTIONS
        return path.read_bytes().splitlines() if path.exists() else []


class NonDestructiveTests(Base):
    def test_full_sequence_leaves_originals_intact(self):
        before = snapshot(self.root)
        split_sessions(self.root)
        b = self.backup
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=b)
        rt.set_flags(self.root, self.name, ["iluminacion_deficiente"], backup_dir=b)
        rt.set_review_state(self.root, self.name, "aceptada", backup_dir=b)
        rt.undo_last(self.root, original=self.name, backup_dir=b)
        events = labels.resolve(self.root).events
        rt.revert(self.root, events[0]["event_id"], backup_dir=b)
        rows = rt.template_rows(labels.resolve(self.root))
        for row in rows[:3]:
            row.update(new_shape="no_objetivo", negative_kind="fondo", review="rechazada")
        parsed = rt.parse_template(rt.render_template(rows))
        rt.apply_batch(self.root, parsed, dry_run=True, backup_dir=b)
        rt.apply_batch(self.root, parsed, dry_run=False, backup_dir=b)
        split_sessions(self.root)
        self.assertEqual(before, snapshot(self.root))
        changed = {p.name for p in (self.root / "metadata").iterdir()}
        self.assertLessEqual(
            changed,
            {
                "manifest.csv",
                "vision_v2.jsonl",
                "label_corrections.jsonl",
                "reviews.json",
                "split_sessions.json",
                "transactions",
            },
        )
        self.assertEqual(list((self.root / "metadata/transactions").iterdir()), [])

    def test_previous_lines_kept_intact_and_in_order(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        first = self.lines()
        rt.apply_label(self.root, self.name, "prisma_triangular", "rojo", backup_dir=self.backup)
        rt.undo_last(self.root, original=self.name, backup_dir=self.backup)
        self.assertEqual(self.lines()[: len(first)], first)
        self.assertEqual(len(self.lines()), 3)
        self.assertEqual(self.record()["shape"], "cilindro")


class WriteValidationTests(Base):
    def assert_nothing_written(self, fn):
        before = {p: p.read_bytes() for p in (self.root / "metadata").glob("*") if p.is_file()}
        with self.assertRaises(rt.ReviewError):
            fn()
        after = {p: p.read_bytes() for p in (self.root / "metadata").glob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_rejections(self):
        b = self.backup
        cases = [
            lambda: rt.apply_label(self.root, "images/no/existe.png", "cubo", "rojo", backup_dir=b),
            lambda: rt.apply_label(self.root, "../fuera.png", "cubo", "rojo", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "esfera", "rojo", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "cubo", "morado", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "no_objetivo", "rojo", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "cubo", "rojo", "fondo", backup_dir=b),
            lambda: rt.set_flags(self.root, self.name, ["brillante"], backup_dir=b),
            lambda: rt.set_flags(self.root, self.name, ["sobreexpuesta"], ["sobreexpuesta"], backup_dir=b),
            lambda: rt.set_review_state(self.root, self.name, "dudosa", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "cilindro", "rojo", reviewer="mal\x07", backup_dir=b),
            lambda: rt.apply_label(self.root, self.name, "cilindro", "rojo", reason="x" * 201, backup_dir=b),
            lambda: rt.revert(self.root, "a" * 32, backup_dir=b),
            lambda: rt.undo_last(self.root, backup_dir=b),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assert_nothing_written(case)
        self.assertFalse(self.backup.exists())

    def test_registered_but_missing_file(self):
        (self.root / self.name).unlink()
        self.assert_nothing_written(
            lambda: rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        )

    def test_revert_twice_and_stale_revert_rejected(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        target = labels.resolve(self.root).events[0]["event_id"]
        rt.revert(self.root, target, backup_dir=self.backup)
        with self.assertRaises(rt.ReviewError):
            rt.revert(self.root, target, backup_dir=self.backup)

    def test_idempotent_by_content(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        result = rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        self.assertFalse(result["applied"])
        self.assertEqual(len(self.lines()), 1)

    def test_non_ascii_and_spaces_in_paths(self):
        rt.reset_backup_session()
        root, names = make_dataset(
            self.base / "otro",
            sessions=1,
            extra=[("images/cubo/sesión 1/ñandú foto.png", "cubo", "rojo", "sesión 1", png(5))],
        )
        name = names[-1]
        rt.apply_label(root, name, "no_objetivo", "rojo", "mano_o_persona", reason="mano en la toma", backup_dir=self.backup)
        record = labels.resolve(root).by_original()[name]
        self.assertEqual((record["shape"], record["negative_kind"]), ("no_objetivo", "mano_o_persona"))


class ReviewSyncTests(Base):
    def test_review_event_mirrors_set_review_format(self):
        rt.set_review_state(self.root, self.name, "aceptada", backup_dir=self.backup)
        decisions = json.loads((self.root / "metadata/reviews.json").read_text(encoding="utf-8"))
        self.assertEqual(set(decisions[self.name]), {"state", "updated_utc"})
        self.assertEqual({r["original"]: r for r in review(self.root)}[self.name]["review"], "aceptada")
        self.assertEqual(self.record()["review_state"], "aceptada")
        event = labels.resolve(self.root).events[-1]
        self.assertEqual((event["kind"], event["from"]), ("review", "sin_revisar"))

    def test_undo_review_restores_previous_state(self):
        set_review(self.root, self.name, "rechazada")  # cambio previo con la UI existente
        rt.set_review_state(self.root, self.name, "aceptada", backup_dir=self.backup)
        rt.undo_last(self.root, original=self.name, backup_dir=self.backup)
        self.assertEqual(self.record()["review_state"], "rechazada")
        # Revertir el revert vuelve a aceptada.
        revert_id = labels.resolve(self.root).events[-1]["event_id"]
        rt.revert(self.root, revert_id, backup_dir=self.backup)
        self.assertEqual(self.record()["review_state"], "aceptada")

    def test_external_change_is_reported_and_reviews_json_rules(self):
        rt.set_review_state(self.root, self.name, "aceptada", backup_dir=self.backup)
        set_review(self.root, self.name, "rechazada")
        resolution = labels.resolve(self.root)
        self.assertEqual(resolution.by_original()[self.name]["review_state"], "rechazada")
        self.assertTrue(any("fuera de la herramienta" in f for f in resolution.findings))


class SplitIntegrationTests(Base):
    def split_file(self):
        return json.loads((self.root / "metadata/split_sessions.json").read_text(encoding="utf-8"))

    def test_without_corrections_does_not_touch_new_code(self):
        with patch("dataset.labels.resolve", side_effect=AssertionError("no debe llamarse")):
            first = split_sessions(self.root)
        self.assertNotIn("corrections_digest", first)
        data = (self.root / "metadata/split_sessions.json").read_bytes()
        self.assertEqual(data, json.dumps(first, ensure_ascii=False, indent=2).encode("utf-8"))
        split_sessions(self.root)
        self.assertEqual(data, (self.root / "metadata/split_sessions.json").read_bytes())

    def test_each_change_invalidates_split(self):
        b = self.backup
        operations = [
            (lambda: rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=b), rt.SPLIT_REASON_LABELS),
            (lambda: rt.set_flags(self.root, self.name, ["desenfocada"], backup_dir=b), rt.SPLIT_REASON_LABELS),
            (lambda: rt.set_review_state(self.root, self.name, "aceptada", backup_dir=b), rt.SPLIT_REASON_REVIEW),
            (lambda: rt.undo_last(self.root, backup_dir=b), rt.SPLIT_REASON_LABELS),
        ]
        for operation, reason in operations:
            split_sessions(self.root)
            self.assertTrue(self.split_file()["valid"])
            operation()
            self.assertEqual(self.split_file(), {"valid": False, "reason": reason})

    def test_already_invalidated_or_absent_split(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        self.assertFalse((self.root / "metadata/split_sessions.json").exists())
        (self.root / "metadata/split_sessions.json").write_text('{"valid": false, "reason": "x"}')
        rt.apply_label(self.root, self.name, "prisma_triangular", "rojo", backup_dir=self.backup)
        self.assertEqual(self.split_file()["reason"], rt.SPLIT_REASON_LABELS)

    def test_relabelled_image_moves_class_and_rejected_leave(self):
        other = self.names[1]
        rt.apply_label(self.root, self.name, "no_objetivo", "rojo", "objeto_rojo_ajeno", backup_dir=self.backup)
        rt.set_review_state(self.root, other, "rechazada", backup_dir=self.backup)
        result = split_sessions(self.root)
        items = {i["original"]: i for i in result["items"]}
        self.assertEqual(items[self.name]["shape"], "no_objetivo")
        self.assertEqual(items[self.name]["session"], "s0")  # la sesión no cambia
        self.assertNotIn(other, items)
        digest = hashlib.sha256((self.root / labels.CORRECTIONS).read_bytes()).hexdigest()
        self.assertEqual(result["corrections_digest"], digest)
        self.assertEqual(self.split_file()["corrections_digest"], digest)
        total = sum(s["shapes"]["no_objetivo"] for s in result["summary"].values())
        self.assertEqual(total, 1)

    def test_lighting_flags_do_not_exclude(self):
        rt.set_flags(self.root, self.name, ["iluminacion_deficiente", "sobreexpuesta"], backup_dir=self.backup)
        result = split_sessions(self.root)
        self.assertIn(self.name, {i["original"] for i in result["items"]})


class BatchTests(Base):
    def template(self, edits):
        rows = rt.template_rows(labels.resolve(self.root))
        for row in rows:
            row.update(edits.get(row["original"], {}))
        return rt.parse_template(rt.render_template(rows))

    def metadata_bytes(self):
        return {p.name: p.read_bytes() for p in (self.root / "metadata").glob("*") if p.is_file()}

    def test_dry_run_writes_nothing(self):
        before = self.metadata_bytes()
        result = rt.apply_batch(self.root, self.template({self.name: {"new_shape": "cilindro"}}), backup_dir=self.backup)
        self.assertFalse(result["applied"])
        self.assertEqual(len(result["events"]), 1)
        self.assertEqual(before, self.metadata_bytes())
        self.assertFalse(self.backup.exists())

    def test_all_or_nothing(self):
        rows = self.template(
            {
                self.names[0]: {"new_shape": "cilindro"},
                self.names[1]: {"new_shape": "no_objetivo"},  # sin negative_kind
                self.names[2]: {"review": "aceptada"},
            }
        )
        before = self.metadata_bytes()
        with self.assertRaises(rt.ReviewError) as ctx:
            rt.apply_batch(self.root, rows, dry_run=False, backup_dir=self.backup)
        self.assertRegex(str(ctx.exception), r"fila [0-9]+: no_objetivo exige negative_kind")
        self.assertEqual(before, self.metadata_bytes())

    def test_reapply_same_template_is_idempotent(self):
        rows = self.template(
            {
                self.names[0]: {"new_shape": "cilindro", "flags_set": "iluminacion_deficiente;desenfocada"},
                self.names[1]: {"review": "rechazada", "reason": "borrosa"},
                self.names[2]: {"new_shape": "no_objetivo", "new_color": "sin_color", "negative_kind": "fondo"},
            }
        )
        first = rt.apply_batch(self.root, rows, dry_run=False, backup_dir=self.backup)
        self.assertEqual(len(first["events"]), 4)
        count = len(self.lines())
        again = rt.apply_batch(self.root, rows, dry_run=False, backup_dir=self.backup)
        self.assertFalse(again["applied"])
        self.assertEqual(count, len(self.lines()))
        self.assertTrue(again["warnings"])  # shape_actual desactualizado, solo aviso
        self.assertEqual(len({json.loads(l)["group_id"] for l in self.lines()}), 1)

    def test_template_header_bom_crlf_and_duplicates(self):
        data = rt.render_template(rt.template_rows(labels.resolve(self.root)))
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
        self.assertIn(b"\r\n", data)
        with self.assertRaises(rt.ReviewError):
            rt.parse_template("original,shape\r\nx,y\r\n".encode("utf-8"))
        rows = self.template({})
        rows = [dict(rows[0], review="aceptada"), dict(rows[0], review="aceptada", line=99)]
        with self.assertRaises(rt.ReviewError):
            rt.apply_batch(self.root, rows, dry_run=False, backup_dir=self.backup)


class AtomicityTests(Base):
    def test_failure_mid_commit_keeps_previous_file(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        previous = (self.root / labels.CORRECTIONS).read_bytes()
        original = storage.atomic_bytes

        def failing(path, data):
            if Path(path).name == "label_corrections.jsonl" and data != previous:
                Path(path).write_bytes(data[: len(data) // 2])  # escritura a medias
                raise OSError("fallo simulado")
            return original(path, data)

        with patch("dataset.storage.atomic_bytes", failing):
            with self.assertRaises(OSError):
                rt.apply_label(self.root, self.name, "prisma_triangular", "rojo", backup_dir=self.backup)
        self.assertEqual(previous, (self.root / labels.CORRECTIONS).read_bytes())
        self.assertEqual(self.record()["shape"], "cilindro")

    def test_crash_leaves_journal_and_recover_restores(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        previous = (self.root / labels.CORRECTIONS).read_bytes()
        original = storage.atomic_bytes

        class Crash(BaseException):
            pass

        def crashing(path, data):
            if Path(path).name == "label_corrections.jsonl" and data != previous:
                Path(path).write_bytes(data[:10])
                raise Crash()
            return original(path, data)

        with patch("dataset.storage.atomic_bytes", crashing), patch(
            "dataset.storage.recover", lambda root: None
        ):
            with self.assertRaises(Crash):
                rt.apply_label(self.root, self.name, "prisma_triangular", "rojo", backup_dir=self.backup)
        self.assertNotEqual(previous, (self.root / labels.CORRECTIONS).read_bytes())
        # Lectura sin escribir: muestra el estado previo y avisa.
        resolution = labels.resolve(self.root)
        self.assertTrue(resolution.pending_transaction)
        self.assertEqual(resolution.by_original()[self.name]["shape"], "cilindro")
        # La próxima operación de escritura recupera sin pérdida.
        rt.set_review_state(self.root, self.name, "aceptada", backup_dir=self.backup)
        lines = (self.root / labels.CORRECTIONS).read_bytes()
        self.assertTrue(lines.startswith(previous))
        self.assertEqual(self.record()["shape"], "cilindro")
        self.assertFalse(labels.resolve(self.root).pending_transaction)


class BackupTests(Base):
    def test_backup_before_first_write_once_per_session(self):
        rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        folders = list(self.backup.iterdir())
        self.assertEqual(len(folders), 1)
        copied = folders[0]
        self.assertEqual(
            (copied / "manifest.csv").read_bytes(), (self.root / "metadata/manifest.csv").read_bytes()
        )
        self.assertFalse((copied / "label_corrections.jsonl").exists())  # copia PREVIA
        index = json.loads((copied / "_respaldo.json").read_text(encoding="utf-8"))
        self.assertIn("manifest.csv", index["files"])
        rt.apply_label(self.root, self.name, "prisma_triangular", "rojo", backup_dir=self.backup)
        self.assertEqual(list(self.backup.iterdir()), folders)
        rt.reset_backup_session()
        rt.apply_label(self.root, self.name, "cubo", "rojo", backup_dir=self.backup)
        later = sorted(self.backup.iterdir())
        self.assertEqual(len(later), 2)
        self.assertEqual((copied / "manifest.csv").read_bytes(), (self.root / "metadata/manifest.csv").read_bytes())
        self.assertTrue((later[-1] / "label_corrections.jsonl").exists())

    def test_backup_failure_aborts_without_writing(self):
        with patch("dataset.review_tool._write_backup_file", side_effect=OSError("disco lleno")):
            with self.assertRaises(rt.ReviewError):
                rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.backup)
        self.assertFalse((self.root / labels.CORRECTIONS).exists())

    def test_backup_inside_dataset_rejected(self):
        with self.assertRaises(rt.ReviewError):
            rt.apply_label(self.root, self.name, "cilindro", "rojo", backup_dir=self.root / "bk")
        self.assertFalse((self.root / labels.CORRECTIONS).exists())

    def test_default_backup_dir_is_project_tools(self):
        self.assertEqual(rt.default_backup_dir(PROJECT / "dataset"), PROJECT / ".tools" / "backups")


class CliTests(Base):
    def common(self):
        return ["--project-root", str(self.base), "--dataset-root", str(self.root)]

    def test_summary_export_apply_history_revert(self):
        code, out, _ = run_cli(*self.common(), "summary")
        self.assertEqual(code, 0)
        self.assertIn("Originales: 18", out)
        template = self.base / "plantilla.csv"
        code, out, _ = run_cli(*self.common(), "export-template", "--output", str(template), "--session", "s0")
        self.assertEqual(code, 0)
        with template.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        # Exclusiva: no sobrescribe una plantilla existente sin --overwrite.
        self.assertEqual(run_cli(*self.common(), "export-template", "--output", str(template))[0], 1)
        rows[0]["new_shape"] = "cilindro"
        with template.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rt.TEMPLATE_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        before = snapshot(self.root)
        code, out, _ = run_cli(*self.common(), "apply", str(template))
        self.assertEqual(code, 0)
        self.assertIn("SIMULACIÓN", out)
        self.assertFalse((self.root / labels.CORRECTIONS).exists())
        self.assertEqual(run_cli(*self.common(), "apply", str(template), "--dry-run", "--yes")[0], 2)
        code, out, _ = run_cli(*self.common(), "apply", str(template), "--yes")
        self.assertEqual(code, 0)
        self.assertEqual(self.record(rows[0]["original"])["shape"], "cilindro")
        self.assertTrue((self.base / ".tools" / "backups").is_dir())
        code, out, _ = run_cli(*self.common(), "history")
        event_id = labels.resolve(self.root).events[0]["event_id"]
        self.assertIn(event_id, out)
        code, out, _ = run_cli(*self.common(), "revert", event_id)
        self.assertEqual(code, 0)
        self.assertEqual(self.record(rows[0]["original"])["shape"], "cilindro")
        code, out, _ = run_cli(*self.common(), "revert", event_id, "--yes")
        self.assertEqual(code, 0)
        self.assertEqual(self.record(rows[0]["original"])["shape"], "cubo")
        self.assertEqual(run_cli(*self.common(), "revert", event_id, "--yes")[0], 1)
        self.assertEqual(before, snapshot(self.root))

    def test_invalid_template_exit_1_and_usage_exit_2(self):
        template = self.base / "mal.csv"
        rows = rt.template_rows(labels.resolve(self.root))
        rows[0]["new_shape"] = "esfera"
        template.write_bytes(rt.render_template(rows))
        code, _, err = run_cli(*self.common(), "apply", str(template), "--yes")
        self.assertEqual(code, 1)
        self.assertIn("NO se aplic", err)
        self.assertFalse((self.root / labels.CORRECTIONS).exists())
        self.assertEqual(run_cli(*self.common(), "inexistente")[0], 2)
        self.assertEqual(run_cli("--dataset-root", str(self.base / "nada"), "summary")[0], 1)
        inside = self.root / "plantilla.csv"
        self.assertEqual(run_cli(*self.common(), "export-template", "--output", str(inside))[0], 1)
        self.assertFalse(inside.exists())

    def test_suspects_import_and_only_suspects_template(self):
        a, b, c = self.names[0], self.names[1], self.names[3]  # s0 cubo, s0 cilindro, s1 cubo
        csv_path = self.base / "sospechosas.csv"
        csv_path.write_text(
            ",".join(labels.SUSPECT_COLUMNS)
            + "\r\n"
            + f'{c},color_discrepante,"dominante azul",alta,s1,cubo,rojo,sin_revisar\r\n'
            + f'{b},duplicado_ráfaga,"misma toma que {a} (grupo de 2; exacto)",baja,s0,cilindro,rojo,sin_revisar\r\n'
            + f'{c},forma_confundida_con_sesion,"cubo: 80% de sus imágenes en s1",media,s1,cubo,rojo,sin_revisar\r\n',
            encoding="utf-8-sig",
        )
        code, out, _ = run_cli(*self.common(), "suspects", str(csv_path))
        self.assertEqual(code, 0)
        self.assertIn("AVISO GLOBAL", out)
        template = self.base / "sosp.csv"
        code, _, _ = run_cli(*self.common(), "export-template", "--output", str(template), "--only-suspects", str(csv_path))
        self.assertEqual(code, 0)
        with template.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["original"] for r in rows], sorted([a, b]) + [c])
        self.assertTrue(rows[0]["reason"].startswith("M0: " + labels.PAIR_CUBE_CYLINDER))
        bad = self.base / "malo.csv"
        bad.write_text("original,motivo\r\nx,y\r\n", encoding="utf-8")
        code, _, err = run_cli(*self.common(), "suspects", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("Encabezado", err)

    def test_config_only_dataset_dir_and_no_secret_leaks(self):
        secret = "ClaveSuperSecreta123"
        url = "http://192.168.4.1/control"
        (self.base / "config.local.json").write_text(
            json.dumps({"dataset_dir": "dataset", "robot_url": url, "wifi_password": secret, "api_token": secret}),
            encoding="utf-8",
        )
        outputs = []
        for args in (("summary",), ("summary", "--json"), ("history",)):
            code, out, err = run_cli("--project-root", str(self.base), *args)
            self.assertEqual(code, 0)
            outputs.append(out + err)
        (self.base / "config.local.json").write_text("{roto " + secret, encoding="utf-8")
        code, out, err = run_cli("--project-root", str(self.base), "--dataset-root", str(self.root), "summary")
        outputs.append(out + err)
        code, out, err = run_cli("--project-root", str(self.base), "summary")
        outputs.append(out + err)
        for text in outputs:
            self.assertNotIn(secret, text)
            self.assertNotIn("192.168.4.1", text)
            self.assertNotIn("robot_url", text)


class StaticGuardTests(unittest.TestCase):
    FILES = ("dataset/labels.py", "dataset/review_tool.py", "scripts/dataset_review.py", "ui/dataset_review.py")
    WRITE_FUNCTIONS = {"_write_backup_file", "_write_output"}

    def test_new_files_never_write_originals_nor_use_capture(self):
        for name in self.FILES:
            tree = ast.parse((PROJECT / name).read_text(encoding="utf-8"))
            parents = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imported = {a.name for a in node.names}
                    self.assertFalse(imported & {"DatasetCapture", "Burst"}, name)
                    self.assertNotIn(getattr(node, "module", None), ("dataset.burst",), name)
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, ("DatasetCapture", "Burst"), name)
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                attr = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                self.assertNotIn(
                    attr,
                    ("unlink", "rename", "rmtree", "remove", "move", "write_text", "write_bytes", "atomic_bytes", "imwrite"),
                    f"{name}: llamada prohibida {attr}",
                )
                if attr == "replace" and isinstance(func, ast.Attribute):
                    self.fail(f"{name}: .replace() prohibido (renombrado de archivos)")
                if attr == "open":
                    given = list(node.args) + [k.value for k in node.keywords if k.arg == "mode"]
                    read_only = all(
                        isinstance(a, ast.Constant)
                        and isinstance(a.value, str)
                        and not set(a.value) & set("wax+")
                        for a in given
                    )
                    if not read_only:
                        scope = node
                        while scope in parents and not isinstance(scope, ast.FunctionDef):
                            scope = parents[scope]
                        self.assertIn(getattr(scope, "name", None), self.WRITE_FUNCTIONS, name)
                for arg in ast.walk(node):
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and attr in ("commit",):
                        self.assertNotIn("images/", arg.value)
                        self.assertNotIn("derived/", arg.value)
                        self.assertNotIn("manifest.csv", arg.value)

    def test_commit_targets_are_only_metadata_layer(self):
        source = (PROJECT / "dataset/review_tool.py").read_text(encoding="utf-8")
        self.assertIn('REVIEWS_FILE = "metadata/reviews.json"', source)
        self.assertIn('SPLIT_FILE = "metadata/split_sessions.json"', source)
        with tempfile.TemporaryDirectory() as d:
            rt.reset_backup_session()
            root, names = make_dataset(d, sessions=1)
            (root / "metadata/split_sessions.json").write_text("{}")
            captured = []
            real = storage.commit

            def spy(root_, files, guard=lambda: None):
                captured.append(set(files))
                return real(root_, files, guard)

            with patch("dataset.review_tool.commit", spy):
                rt.apply_label(root, names[0], "cilindro", "rojo", backup_dir=Path(d) / "bk")
                rt.set_review_state(root, names[0], "aceptada", backup_dir=Path(d) / "bk")
                rt.undo_last(root, backup_dir=Path(d) / "bk")
            allowed = {labels.CORRECTIONS, rt.REVIEWS_FILE, rt.SPLIT_FILE}
            for files in captured:
                self.assertLessEqual(files, allowed)
            rt.reset_backup_session()


if __name__ == "__main__":
    unittest.main()
