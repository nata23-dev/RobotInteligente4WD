"""Pruebas automatizadas para el muestreador y el anotador de cajas (M18)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from tools.anotador_cajas.modelo import (
    AnnotationStore,
    Viewport,
    box_norm_to_pixels,
    clamp_box_norm,
    ensure_outside_dataset,
    load_oriented_bgr,
    move_box_norm,
    pixels_to_box_norm,
    resize_box_norm,
)
from tools.anotador_cajas.muestra import (
    brightness_bin,
    build_stratified_sample,
    directory_sha256,
    load_manifest,
    write_manifest_atomic,
)


def _make_fake_dataset(root: Path) -> Path:
    """Crea un dataset sintético mínimo compatible con dataset.labels.resolve."""
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    manifest_path = root / "metadata" / "manifest.csv"
    vision_path = root / "metadata" / "vision_v2.jsonl"
    reviews = {}
    rows = []
    vision_lines = []

    specs = [
        ("cubo", "rojo", "sesion_01", 270, 50),
        ("cubo", "verde", "sesion_02", 270, 80),
        ("cubo", "azul", "sesion_11", 270, 120),
        ("cilindro", "rojo", "sesion_01", 270, 155),
        ("cilindro", "verde", "sesion_02", 0, 75),
        ("cilindro", "azul", "sesion_11", 270, 130),
        ("prisma_triangular", "rojo", "sesion_01", 270, 110),
        ("prisma_triangular", "verde", "sesion_02", 270, 145),
        ("prisma_triangular", "azul", "sesion_11", 270, 95),
        ("no_objetivo", "sin_color", "sesion_01", 270, 65),
        ("no_objetivo", "rojo", "sesion_11", 270, 125),
    ]

    idx = 0
    for shape, color, session, rot, lum in specs:
        for rep in range(3):
            idx += 1
            rel = f"images/{shape}/{session}/img_{idx:03d}.png"
            img_path = root / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img = np.full((60, 80, 3), lum, dtype=np.uint8)
            cv2.imwrite(str(img_path), img)
            reviews[rel] = {"state": "aceptada", "updated_utc": "2026-12-01T10:00:00+00:00"}
            rows.append(
                {
                    "image": rel,
                    "shape": shape,
                    "color": color,
                    "session": session,
                    "captured_utc": f"2026-12-01T10:00:{idx:02d}+00:00",
                    "frame_id": str(idx),
                    "received_monotonic": str(float(idx)),
                    "age_at_save_s": "0.05",
                    "width": "80",
                    "height": "60",
                    "source": "camara_real",
                }
            )
            vision_lines.append(
                json.dumps(
                    {
                        "original": rel,
                        "source": "camara_real",
                        "shape": shape,
                        "color": color,
                        "session": session,
                        "negative_kind": "fondo" if shape == "no_objetivo" else None,
                        "quality": {
                            "brightness_mean": float(lum),
                            "sharpness_laplacian": 100.0,
                        },
                        "transform": {
                            "rotation": rot,
                            "flip_horizontal": False,
                            "flip_vertical": False,
                        },
                    }
                )
            )

    # Añadir una foto rechazada que NO debe entrar en la muestra
    rej_rel = "images/cubo/sesion_01/rechazada.png"
    (root / rej_rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / rej_rel), np.full((60, 80, 3), 100, dtype=np.uint8))
    reviews[rej_rel] = {"state": "rechazada", "updated_utc": "2026-12-01T10:59:00+00:00"}
    rows.append(
        {
            "image": rej_rel,
            "shape": "cubo",
            "color": "rojo",
            "session": "sesion_01",
            "captured_utc": "2026-12-01T10:59:00+00:00",
            "frame_id": "999",
            "received_monotonic": "999.0",
            "age_at_save_s": "0.05",
            "width": "80",
            "height": "60",
            "source": "camara_real",
        }
    )

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (root / "metadata" / "reviews.json").write_text(
        json.dumps(reviews, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    vision_path.write_text("\n".join(vision_lines) + "\n", encoding="utf-8")
    return root


class TestM18MuestraYAnotador(unittest.TestCase):
    def test_sample_stratified_reproducible_and_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            ds = _make_fake_dataset(Path(td) / "dataset")
            before_hash = directory_sha256(ds)

            m1 = build_stratified_sample(
                ds, positives_target=18, negatives_target=4, seed=42
            )
            m2 = build_stratified_sample(
                ds, positives_target=18, negatives_target=4, seed=42
            )
            after_hash = directory_sha256(ds)

            # Dataset intacto (huella idéntica)
            self.assertEqual(before_hash, after_hash)
            # Reproducibilidad exacta con semilla fija
            self.assertEqual(
                [i["id"] for i in m1["items"]], [i["id"] for i in m2["items"]]
            )
            self.assertEqual(m1["summary"]["positives"], 18)
            self.assertEqual(m1["summary"]["negatives"], 4)
            # Ninguna foto rechazada entra
            self.assertTrue(all("rechazada" not in i["id"] for i in m1["items"]))
            # sesion_11 marcada como prueba_externa
            ext_items = [i for i in m1["items"] if i["session"] == "sesion_11"]
            self.assertGreater(len(ext_items), 0)
            self.assertTrue(all(i["rol"] == "prueba_externa" for i in ext_items))
            self.assertTrue(all(i["es_prueba_externa"] for i in ext_items))
            dev_items = [i for i in m1["items"] if i["session"] != "sesion_11"]
            self.assertTrue(all(i["rol"] == "desarrollo" for i in dev_items))

            # Escritura y lectura atómica del manifiesto
            out_manifest = Path(td) / "evidencias" / "muestra.json"
            write_manifest_atomic(m1, out_manifest)
            loaded = load_manifest(out_manifest)
            self.assertEqual(len(loaded["items"]), 22)

    def test_coordinate_conversions_and_box_edits(self):
        vp = Viewport.fit(img_w=640, img_h=480, canvas_w=800, canvas_h=600, pad=10)
        orig = (0.2, 0.25, 0.3, 0.4)
        x0, y0, x1, y1 = vp.norm_to_canvas(orig)
        roundtrip = vp.canvas_rect_to_norm(x0, y0, x1, y1)
        self.assertIsNotNone(roundtrip)
        for a, b in zip(orig, roundtrip):
            self.assertAlmostEqual(a, b, places=4)

        # Conversión píxeles <-> normalizado
        px = box_norm_to_pixels(orig, 640, 480)
        self.assertEqual(px, (128, 120, 192, 192))
        back = pixels_to_box_norm(px, 640, 480)
        for a, b in zip(orig, back):
            self.assertAlmostEqual(a, b, places=5)

        # Mover y recortar dentro de [0, 1]
        moved = move_box_norm((0.8, 0.8, 0.2, 0.2), 0.5, 0.5)
        self.assertEqual(moved, (0.8, 0.8, 0.2, 0.2))
        resized = resize_box_norm((0.2, 0.2, 0.4, 0.4), "se", 0.9, 0.8)
        self.assertAlmostEqual(resized[0], 0.2, places=5)
        self.assertAlmostEqual(resized[2], 0.7, places=5)
        self.assertAlmostEqual(resized[3], 0.6, places=5)

        # Clamp extremos
        self.assertEqual(clamp_box_norm((-0.5, -0.2, 2.0, 2.0)), (0.0, 0.0, 1.0, 1.0))

    def test_oriented_image_loading_matches_cnn_rotation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.png"
            # Imagen 60 alto x 80 ancho
            img = np.zeros((60, 80, 3), dtype=np.uint8)
            cv2.imwrite(str(p), img)
            rot270 = load_oriented_bgr(p, {"rotation": 270, "flip_horizontal": False, "flip_vertical": False})
            # Al rotar 270°, alto y ancho se intercambian (80 x 60)
            self.assertEqual(rot270.shape[:2], (80, 60))

    def test_atomic_store_resume_and_crash_tolerance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "dataset"
            ds.mkdir()
            out = root / "evidencias" / "fase18_anotaciones" / "anotaciones.jsonl"

            # Guardrail: prohibido escribir dentro del dataset
            with self.assertRaises(ValueError):
                ensure_outside_dataset(ds / "metadata" / "anotaciones.jsonl", ds)
            with self.assertRaises(ValueError):
                AnnotationStore(ds / "anotaciones.jsonl", dataset_root=ds)

            items = [
                {
                    "id": f"images/cubo/sesion_01/f{i}.png",
                    "original": f"images/cubo/sesion_01/f{i}.png",
                    "original_sha256": "a" * 64,
                    "session": "sesion_01",
                    "es_prueba_externa": False,
                    "transform": {"rotation": 270, "flip_horizontal": False, "flip_vertical": False},
                }
                for i in range(3)
            ]

            store = AnnotationStore(out, dataset_root=ds)
            self.assertEqual(store.first_pending_index(items), 0)
            store.put(items[0], estado="caja", caja_norm=(0.1, 0.2, 0.3, 0.4), imagen_orientada_px=(480, 640))
            store.put(items[1], estado="sin_figura", caja_norm=None, imagen_orientada_px=(480, 640))

            # Simular cierre brusco con línea JSON truncada al final
            with out.open("a", encoding="utf-8") as f:
                f.write('{"id": "truncada", "estado": "ca\n')

            # Al reanudar, tolera la línea corrupta y salta al índice 2 (primero pendiente)
            reloaded = AnnotationStore(out, dataset_root=ds)
            self.assertEqual(reloaded.corrupt_lines, 1)
            self.assertEqual(reloaded.count_annotated(items), 2)
            self.assertEqual(reloaded.first_pending_index(items), 2)
            self.assertEqual(reloaded.get(items[0]["id"])["caja_norm"], [0.1, 0.2, 0.3, 0.4])
            self.assertIsNone(reloaded.get(items[1]["id"])["caja_norm"])

            # Al guardar de nuevo, limpia la línea corrupta atómicamente
            reloaded.save()
            clean = AnnotationStore(out, dataset_root=ds)
            self.assertEqual(clean.corrupt_lines, 0)
            self.assertEqual(clean.count_annotated(items), 2)

    def test_brightness_bins(self):
        self.assertEqual(brightness_bin(30.0), "oscura")
        self.assertEqual(brightness_bin(75.0), "media_baja")
        self.assertEqual(brightness_bin(120.0), "media_alta")
        self.assertEqual(brightness_bin(180.0), "alta")
        self.assertEqual(brightness_bin(None), "desconocida")


if __name__ == "__main__":
    unittest.main()
