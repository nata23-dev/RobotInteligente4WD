"""Pruebas automatizadas para la matriz de cobertura (M18)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts.matriz_cobertura_actual import (
    analyze_coverage,
    distance_bin_from_box,
    format_markdown,
)
from tests.test_m18_anotador_cajas import _make_fake_dataset
from tools.anotador_cajas.muestra import directory_sha256


class TestM18MatrizCobertura(unittest.TestCase):
    def test_distance_bin_thresholds(self):
        self.assertEqual(distance_bin_from_box(None), ("sin_caja", None))
        self.assertEqual(distance_bin_from_box((10, 10, 40, 50)), ("lejos_pequeno", 50))
        self.assertEqual(distance_bin_from_box((10, 10, 90, 70)), ("media", 90))
        self.assertEqual(distance_bin_from_box((10, 10, 140, 120)), ("cerca_grande", 140))

    def test_analyze_coverage_read_only_and_reports_empty_cells(self):
        with tempfile.TemporaryDirectory() as td:
            ds = _make_fake_dataset(Path(td) / "dataset")
            before_hash = directory_sha256(ds)
            report = analyze_coverage(ds, poor_threshold=5)
            after_hash = directory_sha256(ds)

            self.assertEqual(before_hash, after_hash)
            self.assertEqual(report["totals"]["positives"], 27)
            self.assertEqual(report["totals"]["negatives"], 6)
            self.assertGreater(len(report["empty_cells_4d"]), 0)
            md = format_markdown(report)
            self.assertIn("Matriz de cobertura", md)
            self.assertIn("Forma × Color", md)


if __name__ == "__main__":
    unittest.main()
