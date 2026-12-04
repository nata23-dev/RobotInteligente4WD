"""M24b · Etapa 4: registro por ciclo y ``scripts/resumen_ciclos.py``.

Datos sintéticos en directorios temporales; nunca se escribe en ``logs/`` del
repositorio ni en configuración.
"""

from datetime import datetime
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from app.contracts import (
    ActionKind,
    ActuationOutcome,
    BehaviorStage as S,
    CycleRecord,
    Decision,
    MotionCaps,
    MotionRequest,
)
from app.registro_ciclos import (
    SUMMARY_NAME,
    CycleLog,
    is_terminal,
    load_cycles,
    metrics,
    suggestions,
)
from scripts import resumen_ciclos
from tests.test_m24b_comportamiento import Driver, SceneWorld, cube

ROOT = Path(__file__).resolve().parents[1]


def turn():
    return Decision(S.BUSCAR, ActionKind.PULSE, None, None, None,
                    MotionCaps(200, ("girar_derecha",)), None, "giro",
                    motion=MotionRequest("girar_derecha", 200))


def drive_outcome(t):
    return ActuationOutcome("drive", True, "ok", "solo_tiempo", "girar_derecha", 200, None, t,
                            t + 0.01, None, None, None, ())


def record(t, decision=None, outcome=None, notes=(), stage=S.BUSCAR):
    return CycleRecord("propuesta", "camara_real", stage, 1, t, t + 0.1, decision, None,
                       outcome, tuple(notes))


class CycleLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "ciclos"
        self.clock = lambda: datetime(2026, 12, 4, 10, 0, 0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_terminal_detection(self):
        self.assertTrue(is_terminal(record(1, notes=("completado:heuristica_completada",))))
        self.assertTrue(is_terminal(record(1, notes=("abortado:presupuesto_de_ms_agotado",))))
        self.assertFalse(is_terminal(record(1, turn(), notes=("propuesta_rechazada",))))
        self.assertFalse(is_terminal(record(1, notes=("difusa:zona_muerta",))))

    def test_one_json_per_run_and_cumulative_summary(self):
        cl = CycleLog(self.dir, clock=self.clock)
        self.assertIsNone(cl.on_record(record(10.0, turn(), drive_outcome(10.0))))
        self.assertIsNone(cl.on_record(record(11.0, turn(), notes=("propuesta_rechazada",))))
        path = cl.on_record(record(12.0, notes=("abortado:presupuesto_de_ms_agotado",),
                                   stage=S.ABORTADO))
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((data["resultado"], data["motivo"]),
                         ("abortado", "presupuesto_de_ms_agotado"))
        self.assertEqual(data["pulsos"], {"girar_derecha": 1})
        self.assertEqual(data["pulsos_ms"], {"girar_derecha": 200})
        self.assertEqual(data["propuestas"], {"propuesta_rechazada": 1})
        self.assertAlmostEqual(data["duracion_s"], 2.1)
        # Segunda ejecución: archivo nuevo (nunca sobrescribe) y resumen recalculado.
        second = cl.on_record(record(20.0, notes=("completado:heuristica_completada",),
                                     stage=S.COMPLETADO))
        self.assertNotEqual(path, second)
        summary = json.loads((self.dir / SUMMARY_NAME).read_text(encoding="utf-8"))
        self.assertEqual(summary["ciclos"], 2)
        self.assertEqual(summary["por_resultado"], {"abortado": 1, "completado": 1})

    def test_real_machine_cycle_is_logged_with_behavior_details(self):
        drv = Driver(SceneWorld([cube(bearing=8.0, size=0.18)],
                                stations=((0, 90.0, 0.12),)), arm=True)
        drv.run()
        cl = CycleLog(self.dir, clock=self.clock)
        path = cl.on_record(record(30.0, notes=("completado:heuristica_completada",),
                                   stage=S.COMPLETADO), drv.machine)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((data["resultado"], data["forma"]), ("completado", "cubo"))
        self.assertEqual(data["intentos_agarre"], 1)
        self.assertEqual(data["verificaciones"], ["sujeta"])
        self.assertIn("buscar_estacion", data["tiempos_por_etapa_s"])
        self.assertFalse(data["verificacion_calibrada"])
        self.assertIn("medición física", data["nota"])

    def test_disk_errors_never_raise(self):
        blocker = Path(self.tmp.name) / "archivo"
        blocker.write_text("x", encoding="utf-8")
        cl = CycleLog(blocker / "ciclos", clock=self.clock)
        self.assertIsNone(cl.on_record(record(1.0, notes=("cancelado:stop",))))

    def test_unreadable_files_are_reported_not_fatal(self):
        self.dir.mkdir(parents=True)
        (self.dir / "ciclo_roto.json").write_text("{no json", encoding="utf-8")
        cycles, bad = load_cycles(self.dir)
        self.assertEqual((cycles, len(bad)), ([], 1))


class SummaryScriptTest(unittest.TestCase):
    def sample(self, **kw):
        base = {"resultado": "completado", "duracion_s": 40.0, "verificaciones": ["sujeta"],
                "correcciones_verificacion": 0, "descartadas": [], "intentos_agarre": 1,
                "giros_busqueda": 2, "propuestas": {}, "pulsos": {"girar_derecha": 2},
                "tiempos_por_etapa_s": {"buscar": 5.0}}
        base.update(kw)
        return base

    def test_metrics(self):
        m = metrics([self.sample(), self.sample(resultado="sin_figuras", duracion_s=20.0)])
        self.assertEqual(m["ciclos"], 2)
        self.assertEqual(m["tasa_completado"], 0.5)
        self.assertEqual(m["duracion_media_s"], 30.0)
        self.assertEqual(m["pulsos_por_patron"], {"girar_derecha": 4})

    def test_suggestions_are_text_only(self):
        cycles = [self.sample(verificaciones=["sujeta", "no_sujeta_lejos"],
                              correcciones_verificacion=2),
                  self.sample(resultado="abortado", motivo="presupuesto_de_pulsos_agotado"),
                  self.sample(resultado="estacion_no_encontrada")]
        text = " ".join(suggestions(metrics(cycles)))
        self.assertIn("verify_size_ratio_tol", text)
        self.assertIn("max_pulses_per_stage", text)
        self.assertIn("ArUco", text)
        self.assertEqual(suggestions(metrics([])),
                         ["Sin ciclos registrados todavía: haga un primer ciclo en «Paso a paso»."])

    def test_script_reads_only_and_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "ciclo_a.json").write_text(json.dumps(dict(self.sample(), schema=1)),
                                                    encoding="utf-8")
            before = sorted(p.name for p in directory.iterdir())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(resumen_ciclos.main(["--dir", str(directory)]), 0)
            self.assertIn("Ciclos registrados: 1", out.getvalue())
            self.assertIn("Sugerencias", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                resumen_ciclos.main(["--dir", str(directory), "--json"])
            self.assertEqual(json.loads(out.getvalue())["metricas"]["ciclos"], 1)
            self.assertEqual(sorted(p.name for p in directory.iterdir()), before)
        source = (ROOT / "scripts" / "resumen_ciclos.py").read_text(encoding="utf-8")
        for forbidden in ("write_text", "open(", "autonomy_config", "update_summary"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
