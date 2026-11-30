"""Pruebas de app/autonomy_config.py (M1). Solo directorios temporales."""

import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from app import autonomy_config as ac
from app.pulse_table import PulseTable

ALL_RUNTIME = {k: True for k in ac.RUNTIME_CHECKS}
CAL = ac.CALIBRATION_WARNINGS


def measured_table():
    data = PulseTable.placeholder().to_jsonable()
    data["source"] = "measured"
    for entry in data["patterns"].values():
        for point in entry["points"]:
            point["n"] = 3
    return PulseTable(data)


def calibrated(mode="hardware"):
    c = ac.defaults()
    c.update(mode=mode, hardware_allowed=True)
    c["visual_feedback"].update(settle_calibrated=True, camera_latency_calibrated=True,
                                rest_calibrated=True)
    c["grip"].update(x_target=0.5, size_norm_far=0.1, size_norm_grip=0.4, calibrated=True)
    c["classifier"]["min_crop_px"] = 48
    return c


class DefaultsAndLoadTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.dir = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_defaults_are_safe(self):
        d = ac.defaults()
        self.assertEqual(d["schema_version"], 1)
        self.assertEqual(d["mode"], "off")
        self.assertIs(d["hardware_allowed"], False)
        self.assertFalse(d["visual_feedback"]["settle_calibrated"])
        self.assertFalse(d["grip"]["calibrated"])
        self.assertIsNone(d["classifier"]["min_crop_px"])
        self.assertEqual(ac.validate(d), d)

    def test_local_path_is_project_root(self):
        self.assertEqual(ac.LOCAL.name, "autonomy.local.json")
        self.assertEqual(ac.LOCAL.parent, Path(ac.__file__).resolve().parents[1])

    def test_missing_file_gives_defaults_and_creates_nothing(self):
        path = self.dir / "autonomy.local.json"
        for sim in (None, True, False):
            self.assertEqual(ac.load(path, app_simulation=sim), ac.defaults())
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_load_never_writes(self):
        path = self.dir / "autonomy.local.json"
        path.write_text(json.dumps(ac.defaults()), encoding="utf-8")
        before = (path.read_bytes(), path.stat().st_mtime_ns)
        with mock.patch.object(Path, "write_text", side_effect=AssertionError("escritura")), \
                mock.patch.object(Path, "replace", side_effect=AssertionError("reemplazo")):
            ac.load(path)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["autonomy.local.json"])

    def test_load_rejects_invalid_json_and_bom_tolerated(self):
        path = self.dir / "autonomy.local.json"
        path.write_text("{no json", encoding="utf-8")
        with self.assertRaises(ValueError):
            ac.load(path)
        path.write_text(json.dumps(ac.defaults()), encoding="utf-8-sig")
        self.assertEqual(ac.load(path)["mode"], "off")

    def test_never_reads_or_writes_config_local(self):
        canary = self.dir / "config.local.json"
        canary.write_text('{"canario": true}', encoding="utf-8")
        before = (canary.read_bytes(), canary.stat().st_mtime_ns)
        with self.assertRaises(ValueError):
            ac.load(canary)
        with self.assertRaises(ValueError):
            ac.save(ac.defaults(), canary)
        ac.save(ac.defaults(), self.dir / "autonomy.local.json")
        ac.load(self.dir / "autonomy.local.json")
        self.assertEqual((canary.read_bytes(), canary.stat().st_mtime_ns), before)


class ValidationTest(unittest.TestCase):
    def mutate(self, fn):
        c = ac.defaults()
        fn(c)
        return c

    def test_unknown_and_missing_keys(self):
        cases = [
            lambda c: c.update(extra=1),
            lambda c: c.pop("grip"),
            lambda c: c["limits"].update(otro=1),
            lambda c: c["visual_feedback"].pop("settle_ms"),
            lambda c: c["classifier"].update(color="rojo"),
            lambda c: c["grip"].update(y_target=0.5),
        ]
        for fn in cases:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                ac.validate(self.mutate(fn))

    def test_types_and_ranges(self):
        cases = [
            lambda c: c.update(schema_version=2),
            lambda c: c.update(schema_version=True),
            lambda c: c.update(mode="autonomo"),
            lambda c: c.update(hardware_allowed="false"),
            lambda c: c.update(hardware_allowed=0),
            lambda c: c.update(pulse_table_path="C:/datos/tabla.json"),
            lambda c: c.update(pulse_table_path="../fuera.json"),
            lambda c: c.update(pulse_table_path="/abs.json"),
            lambda c: c.update(pulse_table_path=""),
            lambda c: c["limits"].update(global_max_ms=49),
            lambda c: c["limits"].update(global_max_ms=701),
            lambda c: c["limits"].update(global_max_ms=200.0),
            lambda c: c["limits"].update(max_ms_per_stage=100),
            lambda c: c["limits"].update(max_pulses_per_stage=0),
            lambda c: c["limits"].update(max_percept_age_s=math.nan),
            lambda c: c["limits"].update(cycle_timeout_s=True),
            lambda c: c["limits"].update(approval_ttl_s=0),
            lambda c: c["visual_feedback"].update(settle_ms=-1),
            lambda c: c["visual_feedback"].update(rest_epsilon=0),
            lambda c: c["visual_feedback"].update(settle_calibrated=1),
            lambda c: c["visual_feedback"].update(frozen_frames=1),
            lambda c: c["classifier"].update(min_crop_px=4),
            lambda c: c["classifier"].update(min_crop_px=32.0),
            lambda c: c["classifier"].update(consensus_n=6),
            lambda c: c["classifier"].update(confidence_threshold=1.5),
            lambda c: c["classifier"].update(model_dir="..\\modelos"),
            lambda c: c["grip"].update(x_target=1.2),
            lambda c: c["grip"].update(size_norm_far=0.5, size_norm_grip=0.4),
            lambda c: c["grip"].update(calibrated=True),
            lambda c: c.update(fuzzy=[]),
            lambda c: c.update(heuristic={"api_key": "x"}),
            lambda c: c.update(fuzzy={"a": {"token": "x"}}),
            lambda c: c.update(fuzzy={"a": math.inf}),
            lambda c: c.update(fuzzy={"a": {1, 2}}),
        ]
        for i, fn in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                ac.validate(self.mutate(fn))

    def test_valid_customization(self):
        c = self.mutate(lambda c: c.update(mode="sombra",
                                           fuzzy={"ex": {"centro": [-0.1, 0, 0.1]}}))
        c["classifier"].update(min_crop_px=40, confidence_threshold=0.7, margin_threshold=0.2)
        out = ac.validate(c)
        self.assertEqual(out, c)
        out["fuzzy"]["ex"]["centro"].append(9)
        self.assertEqual(len(c["fuzzy"]["ex"]["centro"]), 3)  # copia profunda


class ModeRulesTest(unittest.TestCase):
    def cfg(self, mode, allowed=False):
        c = ac.defaults()
        c.update(mode=mode, hardware_allowed=allowed)
        return c

    def test_simulacion_requires_app_simulation(self):
        self.assertEqual(ac.validate(self.cfg("simulacion"), app_simulation=True)["mode"],
                         "simulacion")
        with self.assertRaises(ValueError):
            ac.validate(self.cfg("simulacion"), app_simulation=False)

    def test_hardware_requires_real_app_and_permission(self):
        with self.assertRaises(ValueError):
            ac.validate(self.cfg("hardware", allowed=False))
        with self.assertRaises(ValueError):
            ac.validate(self.cfg("hardware", allowed=True), app_simulation=True)
        ac.validate(self.cfg("hardware", allowed=True), app_simulation=False)

    def test_propuesta_valid_in_both(self):
        for sim in (True, False, None):
            ac.validate(self.cfg("propuesta"), app_simulation=sim)

    def test_load_applies_mode_rules(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "autonomy.local.json"
            ac.save(self.cfg("simulacion"), path)
            self.assertEqual(ac.load(path, app_simulation=True)["mode"], "simulacion")
            with self.assertRaises(ValueError):
                ac.load(path, app_simulation=False)

    def test_bad_app_simulation_type(self):
        with self.assertRaises(ValueError):
            ac.validate(ac.defaults(), app_simulation="si")


class SaveTest(unittest.TestCase):
    def test_atomic_save_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "autonomy.local.json"
            c = calibrated("propuesta")
            ac.save(c, path)
            self.assertEqual(ac.load(path), c)
            self.assertEqual(sorted(p.name for p in Path(temp).iterdir()),
                             ["autonomy.local.json"])

    def test_invalid_save_leaves_previous_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "autonomy.local.json"
            ac.save(ac.defaults(), path)
            before = path.read_bytes()
            bad = ac.defaults()
            bad["mode"] = "turbo"
            with self.assertRaises(ValueError):
                ac.save(bad, path)
            self.assertEqual(path.read_bytes(), before)

    def test_failed_replace_cleans_temp_and_keeps_original(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "autonomy.local.json"
            ac.save(ac.defaults(), path)
            before = path.read_bytes()
            with mock.patch.object(Path, "replace", side_effect=OSError("disco")):
                with self.assertRaises(OSError):
                    ac.save(calibrated(), path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(temp).iterdir()),
                             ["autonomy.local.json"])


class GateReportTest(unittest.TestCase):
    def test_off_blocks(self):
        report = ac.gate_report(ac.defaults(), {"simulation": True}, PulseTable.placeholder())
        self.assertEqual(report, ac.GateReport(("modo_off",), False))

    def test_propuesta_real_defaults_list_all_blockers_and_warnings(self):
        c = ac.defaults()
        c["mode"] = "propuesta"
        report = ac.gate_report(c, {"simulation": False}, PulseTable.placeholder())
        self.assertFalse(report.allowed)
        self.assertEqual(report.blockers, ("tabla_pulsos_placeholder_con_hardware_real",
                                           "hardware_no_permitido",
                                           "estado_de_ejecucion_no_evaluado"))
        self.assertEqual(report.warnings, CAL)

    def test_hardware_defaults_list_all_blockers(self):
        c = ac.defaults()
        c.update(mode="hardware", hardware_allowed=True)
        report = ac.gate_report(c, {"simulation": False}, PulseTable.placeholder())
        self.assertFalse(report.allowed)
        self.assertEqual(report.warnings, ())
        for code in ("tabla_pulsos_placeholder_con_hardware_real", *CAL,
                     "estado_de_ejecucion_no_evaluado"):
            self.assertIn(code, report.blockers)

    def test_mode_incompatible_with_simulation(self):
        c = ac.defaults()
        c["mode"] = "simulacion"
        report = ac.gate_report(c, {"simulation": False}, PulseTable.placeholder())
        self.assertIn("modo_simulacion_con_aplicacion_real", report.blockers)
        report = ac.gate_report(calibrated("hardware"), {"simulation": True}, measured_table(),
                                ALL_RUNTIME)
        self.assertIn("modo_hardware_con_simulacion_activa", report.blockers)

    def test_relaxed_in_simulation(self):
        for mode in ("simulacion", "propuesta"):
            c = ac.defaults()
            c["mode"] = mode
            report = ac.gate_report(c, {"simulation": True}, PulseTable.placeholder())
            self.assertEqual(report, ac.GateReport((), True), mode)

    def test_simulation_still_needs_a_table(self):
        c = ac.defaults()
        c["mode"] = "simulacion"
        report = ac.gate_report(c, {"simulation": True}, None)
        self.assertEqual(report.blockers, ("tabla_pulsos_ausente",))

    def test_sombra_needs_no_motion_calibration(self):
        c = ac.defaults()
        c["mode"] = "sombra"
        self.assertTrue(ac.gate_report(c, {"simulation": False}, None).allowed)

    def test_fully_calibrated_hardware_allowed_only_with_runtime(self):
        cfg, app, table = calibrated("hardware"), {"simulation": False}, measured_table()
        self.assertEqual(ac.gate_report(cfg, app, table, ALL_RUNTIME), ac.GateReport((), True))
        self.assertEqual(ac.gate_report(cfg, app, table).blockers,
                         ("estado_de_ejecucion_no_evaluado",))
        for key in ALL_RUNTIME:
            runtime = dict(ALL_RUNTIME, **{key: False})
            with self.subTest(key=key):
                self.assertFalse(ac.gate_report(cfg, app, table, runtime).allowed)
        missing_p0 = {k: True for k in ac.RUNTIME_CHECKS if k != "p0_contenido"}
        self.assertEqual(ac.gate_report(cfg, app, table, missing_p0).blockers,
                         ("p0_no_resuelto_ni_contenido",))
        self.assertIn("estado_de_ejecucion_con_claves_desconocidas",
                      ac.gate_report(cfg, app, table, dict(ALL_RUNTIME, otro=True)).blockers)
        self.assertIn("sesion_no_armada",
                      ac.gate_report(cfg, app, table, dict(ALL_RUNTIME, sesion_armada=1)).blockers)

    def test_propuesta_real_requires_p0_flag(self):
        cfg, app, table = calibrated("propuesta"), {"simulation": False}, measured_table()
        self.assertEqual(ac.gate_report(cfg, app, table, ALL_RUNTIME), ac.GateReport((), True))
        for runtime in ({k: True for k in ac.RUNTIME_CHECKS if k != "p0_contenido"},
                        dict(ALL_RUNTIME, p0_contenido=False),
                        dict(ALL_RUNTIME, p0_contenido=1)):
            with self.subTest(runtime=runtime.get("p0_contenido")):
                report = ac.gate_report(cfg, app, table, runtime)
                self.assertEqual(report.blockers, ("p0_no_resuelto_ni_contenido",))
                self.assertFalse(report.allowed)

    def test_propuesta_real_uncalibrated_warns_but_does_not_block(self):
        cfg = ac.defaults()
        cfg.update(mode="propuesta", hardware_allowed=True)
        report = ac.gate_report(cfg, {"simulation": False}, measured_table(), ALL_RUNTIME)
        self.assertEqual(report, ac.GateReport((), True, CAL))
        self.assertTrue(ac.needs_uncalibrated_note(report))
        self.assertEqual(ac.UNCALIBRATED_FEEDBACK_NOTE, "retroalimentacion_no_calibrada")
        # Cada calibración pendiente aparece sola en warnings, nunca en blockers.
        cases = (
            ("settle_sin_calibrar",
             lambda c: c["visual_feedback"].update(settle_calibrated=False)),
            ("latencia_camara_sin_calibrar",
             lambda c: c["visual_feedback"].update(camera_latency_calibrated=False)),
            ("reposo_visual_sin_calibrar",
             lambda c: c["visual_feedback"].update(rest_calibrated=False)),
            ("min_crop_px_nulo", lambda c: c["classifier"].update(min_crop_px=None)),
            ("agarre_sin_calibrar", lambda c: c["grip"].update(calibrated=False)),
        )
        for code, fix in cases:
            c = calibrated("propuesta")
            fix(c)
            with self.subTest(code=code):
                r = ac.gate_report(c, {"simulation": False}, measured_table(), ALL_RUNTIME)
                self.assertEqual((r.blockers, r.allowed, r.warnings), ((), True, (code,)))
        c = calibrated("propuesta")
        c["grip"].update(x_target=None, calibrated=False)
        r = ac.gate_report(c, {"simulation": False}, measured_table(), ALL_RUNTIME)
        self.assertEqual(r.warnings, ("x_objetivo_nulo", "agarre_sin_calibrar"))
        self.assertTrue(r.allowed)
        self.assertFalse(ac.needs_uncalibrated_note(
            ac.gate_report(calibrated("propuesta"), {"simulation": False}, measured_table(),
                           ALL_RUNTIME)))

    def test_propuesta_real_still_blocks_on_hard_requirements(self):
        cfg = ac.defaults()
        cfg["mode"] = "propuesta"  # hardware_allowed False
        app = {"simulation": False}
        self.assertIn("hardware_no_permitido",
                      ac.gate_report(cfg, app, measured_table(), ALL_RUNTIME).blockers)
        cfg["hardware_allowed"] = True
        self.assertIn("tabla_pulsos_placeholder_con_hardware_real",
                      ac.gate_report(cfg, app, PulseTable.placeholder(), ALL_RUNTIME).blockers)
        self.assertIn("tabla_pulsos_ausente",
                      ac.gate_report(cfg, app, None, ALL_RUNTIME).blockers)
        self.assertIn("estado_de_ejecucion_no_evaluado",
                      ac.gate_report(cfg, app, measured_table()).blockers)
        for key, code in ac.RUNTIME_CHECKS.items():
            with self.subTest(key=key):
                r = ac.gate_report(cfg, app, measured_table(), dict(ALL_RUNTIME, **{key: False}))
                self.assertIn(code, r.blockers)
                self.assertFalse(r.allowed)

    def test_hardware_still_blocks_each_calibration(self):
        fixes = {
            "settle_sin_calibrar":
                lambda c: c["visual_feedback"].update(settle_calibrated=False),
            "latencia_camara_sin_calibrar":
                lambda c: c["visual_feedback"].update(camera_latency_calibrated=False),
            "reposo_visual_sin_calibrar":
                lambda c: c["visual_feedback"].update(rest_calibrated=False),
            "agarre_sin_calibrar": lambda c: c["grip"].update(calibrated=False),
            "min_crop_px_nulo": lambda c: c["classifier"].update(min_crop_px=None),
        }
        for code, fix in fixes.items():
            c = calibrated("hardware")
            fix(c)
            with self.subTest(code=code):
                r = ac.gate_report(c, {"simulation": False}, measured_table(), ALL_RUNTIME)
                self.assertEqual((r.blockers, r.allowed, r.warnings), ((code,), False, ()))
        c = calibrated("hardware")
        c["grip"].update(x_target=None, calibrated=False)
        r = ac.gate_report(c, {"simulation": False}, measured_table(), ALL_RUNTIME)
        self.assertEqual(r.blockers, ("x_objetivo_nulo", "agarre_sin_calibrar"))
        self.assertFalse(ac.needs_uncalibrated_note(r))

    def test_other_modes_have_no_warnings(self):
        for mode, sim in (("off", True), ("sombra", False), ("simulacion", True),
                          ("propuesta", True)):
            c = ac.defaults()
            c["mode"] = mode
            with self.subTest(mode=mode, sim=sim):
                r = ac.gate_report(c, {"simulation": sim}, PulseTable.placeholder())
                self.assertEqual(r.warnings, ())

    def test_unusable_table_blocks(self):
        data = measured_table().to_jsonable()
        for entry in data["patterns"].values():
            entry["min_effective_ms"] = None
        report = ac.gate_report(calibrated(), {"simulation": False}, PulseTable(data), ALL_RUNTIME)
        self.assertEqual(report.blockers, ("tabla_pulsos_sin_patrones_utilizables",))

    def test_invalid_inputs_fail_closed(self):
        bad = ac.defaults()
        bad["mode"] = "x"
        self.assertEqual(ac.gate_report(bad, {"simulation": True}, None).blockers,
                         ("configuracion_autonomia_invalida",))
        self.assertEqual(ac.gate_report(ac.defaults(), {}, None).blockers,
                         ("configuracion_aplicacion_sin_simulation",))
        self.assertEqual(ac.gate_report(ac.defaults(), {"simulation": 1}, None).blockers,
                         ("configuracion_aplicacion_sin_simulation",))

    def test_pure(self):
        cfg = calibrated()
        snapshot = copy.deepcopy(cfg)
        with mock.patch.object(Path, "read_text", side_effect=AssertionError("lectura")):
            ac.gate_report(cfg, {"simulation": False}, measured_table(), ALL_RUNTIME)
        self.assertEqual(cfg, snapshot)

    def test_report_invariant(self):
        with self.assertRaises(ValueError):
            ac.GateReport(("x",), True)
        with self.assertRaises(ValueError):
            ac.GateReport((), False)
        with self.assertRaises(ValueError):
            ac.GateReport((), True, (1,))
        self.assertEqual(ac.GateReport((), True).warnings, ())
        self.assertEqual(ac.GateReport([], True, ["w"]).warnings, ("w",))
        with self.assertRaises(TypeError):
            ac.needs_uncalibrated_note(("settle_sin_calibrar",))


if __name__ == "__main__":
    unittest.main()
