"""Regresión de mediciones versionadas y errores con CSV sintético temporal."""
import copy
import json
import os
from pathlib import Path
import tempfile
import stat
import unittest
from unittest.mock import patch

from app import autonomy_config
from app.pulse_table import PulseTable
from scripts import pulse_calibration as pc
from simulation.world import World


def csv_text(name="adelante", ms=100, values=(2, 3, 4), drift=""):
    return ",".join(pc.COLUMNS) + "\n" + "".join(
        f"{name},{ms},{i},{v},{drift},,\n" for i, v in enumerate(values, 1))


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.data, self.ignored, self.warnings = pc.build_table(pc.CSV_PATH.read_text(encoding="utf-8"))

    def test_versioned_integrity_and_regression(self):
        self.assertEqual(pc.OUTPUT_PATH.read_bytes(), pc.serialize(self.data).encode("utf-8"))
        table = PulseTable.load(pc.OUTPUT_PATH)
        self.assertEqual(table.source, "measured")
        self.assertTrue(table.allowed_for(False))
        expected = {
            "adelante": ([2.1333333333333333, 6.333333333333333, 13.5, 23.566666666666666], 50),
            "izquierda": ([5/6, 5.2/3, 12.5/3, 24.5/3], 100),
            "derecha": ([0.5, 1.4, 5, 11], 100),
            "girar_izquierda": ([10, 22.5, 45, 90], 50),
            "girar_derecha": ([9, 22.5, 45, 90], 50),
            "atras": ([], None),
        }
        for name, (means, minimum) in expected.items():
            entry = self.data["patterns"][name]
            self.assertEqual(entry["min_effective_ms"], minimum)
            self.assertEqual(len(entry["points"]), len(means))
            for p, mean in zip(entry["points"], means):
                self.assertAlmostEqual(p["mean"], mean)
        self.assertEqual([p["drift_mean"] for p in self.data["patterns"]["izquierda"]["points"]],
                         [1, 2, 5, 7.5])
        self.assertEqual(len(self.warnings), 2)
        self.assertEqual(len(self.ignored), 6)  # cuatro filas y dos puntos sin cifras

    def test_signs_against_apply_drive(self):
        for name, expected in (("adelante", -2), ("atras", -2),
                               ("izquierda", 2), ("derecha", 2)):
            with self.subTest(name=name):
                data, _, _ = pc.build_table(csv_text(name=name, drift="2"))
                world = World([], [], table=PulseTable(data), noise_frac=0)
                with patch.object(world.rng, "gauss", return_value=0):
                    effect = world.apply_drive(name, 100)
                actual = effect.left_cm if name in ("adelante", "atras") else effect.forward_cm
                self.assertEqual(actual, expected)

    def test_count_uncertainty_and_lower_bound(self):
        p = self.data["patterns"]["girar_izquierda"]["points"]
        self.assertAlmostEqual(p[0]["std"], (90/8.5 - 90/9.5)/2)
        self.assertAlmostEqual(p[2]["std"], (90/1.5 - 90/2.5)/2)
        self.assertEqual(p[3]["std"], 2)
        self.assertTrue(any("cota inferior" in n for n in self.data["notes"]))

    def test_bad_csv_fields(self):
        good = csv_text()
        bad = ["", "movimiento,ms\n", ",".join(pc.COLUMNS)+"\n",
               good.replace(",100,", ",49,"), good.replace(",100,", ",701,"),
               good.replace(",100,", ",100.0,"), good.replace(",1,2,", ",0,2,"),
               good.replace("adelante", "diagonal_frente_izquierda"),
               good.replace(",2,,,", ",nan,,,"), good.replace(",2,,,", ',"2,4",,,'),
               good.replace(",2,,,", ',"2,4.5",,,'),  # mezcla explícita de coma y punto
               good.replace(",2,,,", ",2,4,,,"), good.replace(",2,,,", ",,2,,"),
               good.replace(",2,,,", ",2,,2,"),
               good.replace(",2,,,", ",-2,,,"),
               good + good.splitlines()[1] + "\n"]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                pc.build_table(value)
        for n in ("0", "-1", "2.5"):
            turn = ",".join(pc.COLUMNS)+f"\ngirar_izquierda,100,1,,,{n},\n"
            with self.subTest(count=n), self.assertRaisesRegex(ValueError, "pulsos_para_90"):
                pc.build_table(turn)
        # Misma duración, unidad incompatible con el patrón.
        with self.assertRaisesRegex(ValueError, "medida/desvio"):
            pc.build_table(good.replace("adelante", "girar_derecha"))

    def test_omissions_partial_drift_and_nonmonotone_minimum(self):
        data, ignored, _ = pc.build_table(csv_text(values=(2, 3)))
        self.assertEqual(data["patterns"]["adelante"]["points"], [])
        self.assertTrue(ignored)
        data, _, warnings = pc.build_table(csv_text(drift="1").replace(",2,3,1,", ",2,3,,"))
        self.assertIsNone(data["patterns"]["adelante"]["points"][0]["drift_mean"])
        self.assertTrue(warnings)
        self.assertEqual(pc.minimum_effective([
            {"ms": 50, "mean": 2}, {"ms": 100, "mean": .5}, {"ms": 200, "mean": 2}], 1), 200)
        self.assertIsNone(pc.minimum_effective([{"ms": 50, "mean": .5}], 1))

    def test_atomic_overwrite_and_failure_preserves_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)/"pulse_table.json"
            pc.write_table(self.data, dest)
            original = dest.read_bytes()
            with self.assertRaises(FileExistsError):
                pc.write_table(self.data, dest)
            with patch.object(Path, "replace", side_effect=PermissionError("solo lectura")):
                with self.assertRaises(PermissionError):
                    pc.write_table(self.data, dest, force=True)
            self.assertEqual(dest.read_bytes(), original)
            self.assertEqual(list(Path(temp).iterdir()), [dest])
            pc.write_table(self.data, dest, force=True)
            self.assertEqual(dest.read_bytes(), original)
            with patch("sys.stdout"), patch.object(pc, "write_table") as write:
                self.assertEqual(pc.main(["--dry-run", "--output", str(dest)]), 0)
                write.assert_not_called()

    def test_measured_table_does_not_open_hardware_gates(self):
        cfg = autonomy_config.defaults()
        cfg["mode"] = "hardware"
        cfg["hardware_allowed"] = True  # modo hardware exige permiso explícito al validar
        report = autonomy_config.gate_report(cfg, {"simulation": False}, PulseTable(self.data))
        self.assertFalse(report.allowed)
        for code in ("settle_sin_calibrar", "latencia_camara_sin_calibrar",
                     "reposo_visual_sin_calibrar", "agarre_sin_calibrar", "x_objetivo_nulo"):
            self.assertIn(code, report.blockers)
        cfg.update(mode="propuesta", hardware_allowed=False)
        self.assertIn("hardware_no_permitido", autonomy_config.gate_report(
            cfg, {"simulation": False}, PulseTable(self.data)).blockers)

    @unittest.skipUnless(os.name == "nt", "atributo de solo lectura de Windows")
    def test_actual_readonly_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)/"pulse_table.json"
            pc.write_table(self.data, dest)
            before = dest.read_bytes()
            dest.chmod(stat.S_IREAD)
            try:
                with self.assertRaises(PermissionError):
                    pc.write_table(self.data, dest, force=True)
                self.assertEqual(dest.read_bytes(), before)
                self.assertEqual(list(Path(temp).iterdir()), [dest])
            finally:
                dest.chmod(stat.S_IREAD | stat.S_IWRITE)

    def test_v2_null_pair_interpolation_notes_and_v1_compatibility(self):
        data = PulseTable.placeholder().to_jsonable()
        self.assertEqual(data["schema_version"], 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"v1.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(PulseTable.load(path).source, "placeholder")
        data["schema_version"] = 2
        point = data["patterns"]["adelante"]["points"][1]
        point.update(drift_mean=None, drift_std=None)
        t = PulseTable(data)
        self.assertIsNone(t.predict("adelante", 150).drift_mean)
        self.assertIsNone(t.predict("adelante", 100).drift_std)
        w = World([], [], table=t)
        effect = w.apply_drive("adelante", 100)
        self.assertTrue(effect.moved)
        self.assertEqual(effect.left_cm, 0)
        self.assertEqual(effect.note, "deriva_no_medida")
        for change in ({"drift_mean": 0}, {"drift_std": 0}):
            broken = copy.deepcopy(data)
            broken["patterns"]["adelante"]["points"][1].update(change)
            with self.assertRaises(ValueError):
                PulseTable(broken)
        for notes in (None, [1], ["x"*201], ["x"]*21):
            with self.subTest(notes=notes), self.assertRaisesRegex(ValueError, "notes"):
                PulseTable(dict(data, notes=notes))
        data["schema_version"] = 1
        with self.assertRaises(ValueError):
            PulseTable(data)
        with self.assertRaises(ValueError):
            PulseTable(dict(PulseTable.placeholder().to_jsonable(), notes=[]))
