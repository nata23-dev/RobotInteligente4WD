"""Pruebas de la resolución pura de etiquetas (M0b) con datasets SINTÉTICOS temporales."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import uuid

import cv2
import numpy as np

from dataset import labels
from dataset.capture import FIELDS
from dataset.tools import review

SHAPES3 = ("cubo", "cilindro", "prisma_triangular")


def png(seed, size=(24, 32)):
    """PNG sintético distinto por semilla (evita duplicados exactos)."""
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def make_dataset(base, sessions=6, shapes=SHAPES3, sidecar=True, extra=()):
    """Crea <base>/dataset con originales, recortes, manifiesto y sidecar sintéticos.

    ``extra``: tuplas (ruta, forma, color, sesión, bytes) añadidas al manifiesto.
    Devuelve (raíz, lista de originales en orden del manifiesto).
    """
    root = Path(base) / "dataset"
    (root / "metadata").mkdir(parents=True)
    rows, records, seed = [], [], 0
    for s in range(sessions):
        for shape in shapes:
            seed += 1
            name = f"images/{shape}/s{s}/{uuid.UUID(int=seed).hex}.png"
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png(seed))
            rows.append(
                dict.fromkeys(FIELDS, "")
                | dict(
                    image=name,
                    shape=shape,
                    color="rojo",
                    session=f"s{s}",
                    captured_utc=f"2026-11-0{1 + s % 9}T10:00:{seed % 60:02d}+00:00",
                    width=32,
                    height=24,
                    source="camara_real",
                )
            )
            if sidecar and seed % 2:
                crop = f"derived/{shape}/s{s}/{uuid.UUID(int=seed).hex}.png"
                (root / crop).parent.mkdir(parents=True, exist_ok=True)
                (root / crop).write_bytes(png(seed + 10_000, (8, 8)))
                records.append(
                    {
                        "schema_version": 2,
                        "original": name,
                        "source": "camara_real",
                        "shape": shape,
                        "color": "rojo",
                        "session": f"s{s}",
                        "quality": {
                            "brightness_mean": 100.0 + seed,
                            "sharpness_laplacian": 50.0,
                            "warnings": [],
                        },
                        "transform": {
                            "rotation": 0,
                            "flip_horizontal": False,
                            "flip_vertical": False,
                        },
                        "review": "sin_revisar",
                        "crop": crop,
                        "roi": [0, 0, 8, 8],
                        "negative_kind": None,
                    }
                )
    for name, shape, color, session, data in extra:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append(
            dict.fromkeys(FIELDS, "")
            | dict(
                image=name,
                shape=shape,
                color=color,
                session=session,
                captured_utc="2026-11-20T10:00:00+00:00",
                source="camara_real",
            )
        )
    with (root / "metadata/manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if records:
        (root / "metadata/vision_v2.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
    return root, [r["image"] for r in rows]


def event(root, original, kind, **fields):
    """Evento escrito a mano (para probar el lector independiente del escritor)."""
    digest = hashlib.sha256((Path(root) / original).read_bytes()).hexdigest()
    base = {
        "event_id": uuid.uuid4().hex,
        "utc": "2026-11-29T00:00:00+00:00",
        "original": original,
        "original_sha256": digest,
        "kind": kind,
        "reviewer": "operador",
        "tool_version": labels.TOOL_VERSION,
    }
    base.update(fields)
    return base


def write_events(root, events, raw_lines=()):
    path = Path(root) / labels.CORRECTIONS
    text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    text += "".join(line + "\n" for line in raw_lines)
    path.write_text(text, encoding="utf-8")


class EquivalenceTests(unittest.TestCase):
    def test_without_corrections_matches_existing_review(self):
        with tempfile.TemporaryDirectory() as d:
            root, names = make_dataset(d)
            (root / "metadata/reviews.json").write_text(
                json.dumps({names[0]: {"state": "aceptada", "updated_utc": "x"}}),
                encoding="utf-8",
            )
            current = review(root)
            effective = labels.effective_records(root)
            self.assertEqual(
                [r["original"] for r in current], [r["original"] for r in effective]
            )
            for old, new in zip(current, effective):
                for key in ("shape", "color", "session", "source"):
                    self.assertEqual(old[key], new[key])
                self.assertEqual(old["review"], new["review_state"])
                self.assertEqual(old.get("crop"), new["derived"])
                self.assertFalse(new["corrected"])
                self.assertEqual(new["flags"], ())
                self.assertEqual(new["history_len"], 0)
            self.assertFalse(labels.resolve(root).corrections_present)

    def test_records_are_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            root, _ = make_dataset(d, sessions=1)
            record = labels.effective_records(root)[0]
            with self.assertRaises(TypeError):
                record["shape"] = "cilindro"
            self.assertIsInstance(labels.effective_records(root), tuple)

    def test_label_never_derived_from_path(self):
        with tempfile.TemporaryDirectory() as d:
            root, _ = make_dataset(
                d, sessions=1, extra=[("images/cubo/x/en_carpeta_cubo.png", "cilindro", "rojo", "x", png(99))]
            )
            record = labels.resolve(root).by_original()["images/cubo/x/en_carpeta_cubo.png"]
            self.assertEqual(record["shape"], "cilindro")

    def test_read_does_not_write_or_recover(self):
        with tempfile.TemporaryDirectory() as d:
            root, names = make_dataset(d, sessions=1)
            folder = root / "metadata/transactions"
            folder.mkdir()
            tx = folder / "abc"
            tx.mkdir()
            backup = tx / "backup_0"
            backup.write_bytes(b"")  # manifiesto previo vacío ⇒ sin originales
            (folder / "abc.json").write_text(
                json.dumps({"metadata": {"metadata/manifest.csv": "metadata/transactions/abc/backup_0"}, "created": []}),
                encoding="utf-8",
            )
            (root / "metadata/vision_v2.jsonl").unlink()
            before = sorted((p, p.stat().st_mtime_ns) for p in root.rglob("*"))
            resolution = labels.resolve(root)
            self.assertTrue(resolution.pending_transaction)
            self.assertEqual(resolution.records, ())
            self.assertEqual(before, sorted((p, p.stat().st_mtime_ns) for p in root.rglob("*")))


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root, self.names = make_dataset(self.temp.name, sessions=2)
        self.name = self.names[0]

    def tearDown(self):
        self.temp.cleanup()

    def get(self):
        return labels.resolve(self.root).by_original()[self.name]

    def test_last_event_wins_and_order_is_file_order_not_clock(self):
        first = event(self.root, self.name, "label", shape="cilindro", color="rojo", utc="2030-01-01T00:00:00+00:00")
        second = event(self.root, self.name, "label", shape="prisma_triangular", color="azul", utc="2001-01-01T00:00:00+00:00")
        write_events(self.root, [first, second])
        record = self.get()
        self.assertEqual((record["shape"], record["color"]), ("prisma_triangular", "azul"))
        self.assertTrue(record["corrected"])
        self.assertEqual(record["history_len"], 2)
        self.assertEqual(dict(record["original_label"]), {"shape": "cubo", "color": "rojo"})

    def test_flags_set_and_clear(self):
        write_events(
            self.root,
            [
                event(self.root, self.name, "flags", set=["iluminacion_deficiente", "desenfocada"], clear=[]),
                event(self.root, self.name, "flags", set=[], clear=["desenfocada"]),
            ],
        )
        self.assertEqual(self.get()["flags"], ("iluminacion_deficiente",))
        self.assertFalse(self.get()["corrected"])

    def test_revert_simple_and_chained(self):
        label = event(self.root, self.name, "label", shape="cilindro", color="rojo")
        undo = event(self.root, self.name, "revert", target_event_id=label["event_id"])
        write_events(self.root, [label, undo])
        self.assertEqual(self.get()["shape"], "cubo")
        redo = event(self.root, self.name, "revert", target_event_id=undo["event_id"])
        write_events(self.root, [label, undo, redo])
        self.assertEqual(self.get()["shape"], "cilindro")
        undo_redo = event(self.root, self.name, "revert", target_event_id=redo["event_id"])
        write_events(self.root, [label, undo, redo, undo_redo])
        self.assertEqual(self.get()["shape"], "cubo")
        statuses = [e["status"] for e in labels.resolve(self.root).events]
        self.assertEqual(statuses, ["revertido", "aplicado", "revertido", "aplicado"])

    def test_revert_of_middle_event_restores_previous_value(self):
        a = event(self.root, self.name, "label", shape="cilindro", color="rojo")
        b = event(self.root, self.name, "label", shape="prisma_triangular", color="rojo")
        write_events(self.root, [a, b, event(self.root, self.name, "revert", target_event_id=b["event_id"])])
        self.assertEqual(self.get()["shape"], "cilindro")

    def test_stale_event_not_applied_and_reported(self):
        stale = event(self.root, self.name, "label", shape="cilindro", color="rojo")
        stale["original_sha256"] = "0" * 64
        write_events(self.root, [stale])
        resolution = labels.resolve(self.root)
        self.assertEqual(resolution.by_original()[self.name]["shape"], "cubo")
        self.assertEqual(resolution.stale, (stale["event_id"],))
        self.assertEqual(resolution.events[0]["status"], "desfasado")
        self.assertTrue(any("desfasado" in f for f in resolution.findings))

    def test_invalid_lines_empty_file_and_bad_revert_are_findings(self):
        (self.root / labels.CORRECTIONS).write_bytes(b"")
        resolution = labels.resolve(self.root)
        self.assertTrue(resolution.corrections_present)
        self.assertEqual(resolution.findings, ())
        good = event(self.root, self.name, "label", shape="cilindro", color="rojo")
        ghost = event(self.root, self.name, "revert", target_event_id="f" * 32)
        bad_vocab = event(self.root, self.name, "label", shape="esfera", color="rojo")
        write_events(self.root, [good, ghost, bad_vocab, good], raw_lines=["{no json", "[]"])
        resolution = labels.resolve(self.root)
        self.assertEqual(resolution.by_original()[self.name]["shape"], "cilindro")
        self.assertEqual(len(resolution.events), 1)
        self.assertEqual(len(resolution.findings), 5)

    def test_unregistered_original_event_is_reported(self):
        e = event(self.root, self.name, "label", shape="cilindro", color="rojo")
        e["original"] = "images/no/existe.png"
        write_events(self.root, [e])
        resolution = labels.resolve(self.root)
        self.assertIn(e["event_id"], resolution.stale)
        self.assertTrue(any("no registrado" in f for f in resolution.findings))

    def test_no_objetivo_negative_kind_and_positive_clears_it(self):
        write_events(
            self.root,
            [event(self.root, self.name, "label", shape="no_objetivo", color="rojo", negative_kind="objeto_rojo_ajeno")],
        )
        self.assertEqual(self.get()["negative_kind"], "objeto_rojo_ajeno")

    def test_summary_counts(self):
        write_events(
            self.root,
            [
                event(self.root, self.name, "label", shape="cilindro", color="rojo"),
                event(self.root, self.name, "flags", set=["sobreexpuesta"], clear=[]),
            ],
        )
        data = labels.summarize(labels.resolve(self.root))
        self.assertEqual(data["total"], 6)
        self.assertEqual(data["por_forma"]["cilindro"], 3)
        self.assertEqual(data["corregidas"], 1)
        self.assertEqual(data["marcas"]["sobreexpuesta"], 1)


class ValidationTests(unittest.TestCase):
    def test_label_rules(self):
        self.assertIsNone(labels.label_problem("cubo", "rojo", None))
        self.assertIsNone(labels.label_problem("no_objetivo", "sin_color", "fondo"))
        self.assertIn("Forma", labels.label_problem("esfera", "rojo", None))
        self.assertIn("negative_kind", labels.label_problem("no_objetivo", "rojo", None))
        self.assertIn("negative_kind", labels.label_problem("no_objetivo", "rojo", "candidato_coloreado"))
        self.assertIn("positiva", labels.label_problem("cubo", "rojo", "fondo"))
        self.assertIn("Color", labels.label_problem("cubo", "sin_color", None))
        self.assertIn("Color", labels.label_problem("cubo", "morado", None))
        self.assertIn("desconocida", labels.flags_problem(["brillante"]))


SUSPECT_HEADER = ",".join(labels.SUSPECT_COLUMNS)


def suspect_csv(rows, header=SUSPECT_HEADER, bom=True, crlf=True):
    end = "\r\n" if crlf else "\n"
    text = header + end + "".join(",".join(r) + end for r in rows)
    return (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")


def row(original, reason, detail="d", severity="media", session="s0", shape="cubo", color="rojo"):
    return [original, reason, f'"{detail}"', severity, session, shape, color, "sin_revisar"]


class SuspectTests(unittest.TestCase):
    def test_priority_pairs_and_color_first_global_warning_not_queued(self):
        data = suspect_csv(
            [
                row("a.png", "iluminacion_atipica", severity="media"),
                row("b.png", "forma_confundida_con_sesion", "prisma_triangular: 100% de sus imágenes en s2 (1 sesión(es)); riesgo"),
                row("c.png", "forma_confundida_con_sesion", "prisma_triangular: 100% de sus imágenes en s2 (1 sesión(es)); riesgo"),
                row("d.png", "color_discrepante", severity="baja"),
                row("e.png", "color_discrepante", severity="alta"),
                row("f.png", "duplicado_ráfaga", "misma toma que g.png (grupo de 2; exacto)", "baja", shape="cilindro"),
                row("h.png", "duplicado_ráfaga", "misma toma que i.png (grupo de 2; exacto)", "baja"),
            ]
        )
        shapes = {"a.png": "cubo", "b.png": "prisma_triangular", "c.png": "prisma_triangular", "d.png": "cubo",
                  "e.png": "cubo", "f.png": "cilindro", "g.png": "cubo", "h.png": "cubo", "i.png": "cubo"}
        result = labels.read_suspects(data, labels=shapes)
        order = [i["original"] for i in result["queue"]]
        self.assertEqual(order[:2], ["f.png", "g.png"])  # par cubo↔cilindro, juntos
        self.assertEqual(order[2:4], ["e.png", "d.png"])  # color: alta antes que baja
        self.assertEqual(order[4:], ["a.png", "h.png"])
        self.assertNotIn("b.png", order)
        self.assertNotIn("c.png", order)
        self.assertEqual(len(result["global_warnings"]), 1)
        self.assertIn("2 imágenes", result["global_warnings"][0])
        self.assertEqual(result["queue"][0]["reasons"], (labels.PAIR_CUBE_CYLINDER,))
        self.assertEqual(result["queue"][0]["pair_with"], ("g.png",))

    def test_effective_label_resolves_pair(self):
        data = suspect_csv([row("f.png", "duplicado_ráfaga", "misma toma que g.png (grupo de 2)", "baja")])
        result = labels.read_suspects(data, labels={"f.png": "cubo", "g.png": "cubo"})
        self.assertEqual([i["reasons"] for i in result["queue"]], [("duplicado_ráfaga",)])
        other = labels.read_suspects(data, labels={"f.png": "cubo", "g.png": "prisma_triangular"})
        self.assertEqual(other["queue"][0]["reasons"], (labels.PAIR_OTHER,))

    def test_legacy_detail_format_and_plain_utf8_lf(self):
        data = suspect_csv(
            [row("f.png", "duplicado_ráfaga", "grupo de ráfaga de 2 imágenes; representante g.png", "baja")],
            bom=False,
            crlf=False,
        )
        result = labels.read_suspects(data, labels={"f.png": "cubo", "g.png": "cilindro"})
        self.assertEqual(result["queue"][0]["reasons"], (labels.PAIR_CUBE_CYLINDER,))

    def test_wrong_header_is_clear_error(self):
        with self.assertRaises(labels.SuspectFormatError) as ctx:
            labels.read_suspects(suspect_csv([], header="original,reason,detail"))
        self.assertIn("se esperaba", str(ctx.exception).lower())
        with self.assertRaises(labels.SuspectFormatError):
            labels.read_suspects(b"")

    def test_unknown_reason_severity_and_unregistered_are_findings(self):
        data = suspect_csv(
            [row("a.png", "nuevo_motivo", severity="rara"), row("zz.png", "color_discrepante")]
        )
        result = labels.read_suspects(data, labels={"a.png": "cubo"})
        self.assertEqual([i["original"] for i in result["queue"]], ["a.png"])
        self.assertEqual(result["queue"][0]["tier"], labels.UNKNOWN_TIER)
        self.assertEqual(len(result["findings"]), 3)


if __name__ == "__main__":
    unittest.main()
