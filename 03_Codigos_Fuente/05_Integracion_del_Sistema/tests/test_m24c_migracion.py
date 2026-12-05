"""M24c: MOVER_ARCHIVOS_LOCALES mueve sin sobrescribir, sin borrar y sin mostrar secretos.

Todo ocurre en un árbol SINTÉTICO dentro de un directorio temporal: nunca toca el
repositorio, el dataset ni archivos privados reales.
"""

import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from tools.migracion import mover_archivos_locales as mig

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
SECRETO = "CLAVE-SINTETICA-NO-IMPRIMIR-7781"
APP = mig.APP_REL


class MigracionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.raiz = Path(self.temp.name) / "entrega con espacios ñ"
        self.app = self.raiz / APP
        (self.app / "logs").mkdir(parents=True)
        (self.app / "main.py").write_text("# app sintética\n", encoding="utf-8")
        (self.app / "logs" / ".gitkeep").write_bytes(b"")
        # Archivos privados de la raíz antigua (contenido sintético con un "secreto").
        self.write("config.local.json", {"api_key": SECRETO, "dataset_dir": "dataset"})
        self.write("autonomy.local.json", {"classifier": {"model_dir": "models/current"},
                                           "nota": SECRETO})
        self.write("autonomy.local.json.bak", {"nota": SECRETO})
        self.write("autonomy.local.p0.json", {"origen": "raiz", "nota": SECRETO})
        self.write("vision_profiles.local.json", {"perfil": SECRETO})
        # Destino YA existente: debe omitirse y ninguno de los dos archivos cambia.
        (self.app / "autonomy.local.p0.json").write_text('{"origen": "app"}', encoding="utf-8")
        (self.raiz / "logs" / "ciclos").mkdir(parents=True)
        (self.raiz / "logs" / "robot.log").write_text("linea " + SECRETO, encoding="utf-8")
        (self.raiz / "logs" / "ciclos" / "c1.json").write_text("{}", encoding="utf-8")
        (self.raiz / "logs" / ".gitkeep").write_bytes(b"")
        # Copias antiguas de modelo y dataset: solo se informa; quedan intactas.
        (self.raiz / "models" / "current").mkdir(parents=True)
        (self.raiz / "models" / "current" / "metadata.json").write_text("{}", encoding="utf-8")
        (self.raiz / "dataset" / "images").mkdir(parents=True)
        (self.raiz / "dataset" / "images" / "a.png").write_bytes(b"\x89PNG")
        # Un archivo NO privado de la raíz no se mueve.
        (self.raiz / "notas.txt").write_text("no es privado", encoding="utf-8")
        self.before = self.snapshot()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, data):
        (self.raiz / name).write_text(json.dumps(data), encoding="utf-8")

    def snapshot(self):
        return {p.relative_to(self.raiz).as_posix(): p.read_bytes()
                for p in self.raiz.rglob("*") if p.is_file()}

    def run_tool(self, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            code = mig.ejecutar(self.raiz, **kwargs)
        return code, out.getvalue()

    def test_moves_only_when_destination_missing(self):
        code, out = self.run_tool()
        self.assertEqual(code, 0, out)
        after = self.snapshot()
        app = APP.as_posix()
        for name in ("config.local.json", "autonomy.local.json", "autonomy.local.json.bak",
                     "vision_profiles.local.json"):
            with self.subTest(name=name):
                self.assertNotIn(name, after)
                self.assertEqual(after[f"{app}/{name}"], self.before[name])  # mismos bytes
        for name in ("robot.log", "ciclos/c1.json"):
            self.assertEqual(after[f"{app}/logs/{name}"], self.before[f"logs/{name}"])
            self.assertNotIn(f"logs/{name}", after)
        # Destino existente: se omite y NINGUNO de los dos cambia.
        self.assertEqual(after["autonomy.local.p0.json"], self.before["autonomy.local.p0.json"])
        self.assertEqual(after[f"{app}/autonomy.local.p0.json"], b'{"origen": "app"}')
        self.assertIn("OMITIDO:  autonomy.local.p0.json", out)
        # Nada se borra: los mismos bytes siguen existiendo (en su sitio o movidos).
        self.assertEqual(sorted(after.values()), sorted(self.before.values()))
        # Modelo, dataset, .gitkeep y archivos no privados quedan intactos.
        for name in ("models/current/metadata.json", "dataset/images/a.png", "notas.txt",
                     "logs/.gitkeep", f"{app}/logs/.gitkeep"):
            self.assertEqual(after[name], self.before[name])

    def test_never_prints_private_content(self):
        code, out = self.run_tool()
        self.assertNotIn(SECRETO, out)
        self.assertNotIn("api_key", out)

    def test_reports_old_model_dir_without_rewriting(self):
        code, out = self.run_tool()
        self.assertIn("«models/current» (ruta ANTIGUA)", out)
        self.assertIn(mig.MODELO_NUEVO, out)
        moved = self.app / "autonomy.local.json"
        self.assertEqual(moved.read_bytes(), self.before["autonomy.local.json"])
        self.assertIn("models/ (raíz antigua)", out)
        self.assertIn("dataset/ (raíz antigua)", out)
        self.assertIn(mig.DATASET_NUEVO, out)

    def test_second_run_moves_nothing(self):
        self.run_tool()
        middle = self.snapshot()
        code, out = self.run_tool()
        self.assertEqual(code, 0)
        self.assertEqual(self.snapshot(), middle)
        self.assertIn("0 movidos", out)

    def test_simulation_changes_nothing(self):
        code, out = self.run_tool(simular=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.snapshot(), self.before)
        self.assertIn("MOVERÍA:", out)

    def test_refuses_wrong_root(self):
        otra = Path(self.temp.name) / "otra"
        otra.mkdir()
        (otra / "config.local.json").write_text("{}", encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            code = mig.ejecutar(otra)
        self.assertEqual(code, 2)
        self.assertTrue((otra / "config.local.json").is_file())

    def test_race_never_overwrites(self):
        """Si el destino aparece entre el plan y el movimiento, se informa error y no se pisa."""
        original = mig.planificar

        def plan_y_competir(raiz):
            acciones = original(raiz)
            (self.app / "config.local.json").write_text("ganó otro", encoding="utf-8")
            return acciones

        mig.planificar = plan_y_competir
        try:
            code, out = self.run_tool()
        finally:
            mig.planificar = original
        self.assertEqual(code, 1)
        self.assertEqual((self.app / "config.local.json").read_text(encoding="utf-8"), "ganó otro")
        self.assertEqual((self.raiz / "config.local.json").read_bytes(),
                         self.before["config.local.json"])

    def test_launcher_exists_at_delivery_root(self):
        bat = REPO_ROOT / "MOVER_ARCHIVOS_LOCALES.bat"
        if not bat.is_file():
            self.skipTest("fuera de la estructura de entrega")
        text = bat.read_text(encoding="ascii")
        self.assertIn(r"tools\migracion\mover_archivos_locales.py", text)
        # Ninguna línea ejecuta Git (solo se menciona en textos «echo»/«rem»).
        commands = [line.strip().lower() for line in text.splitlines()]
        self.assertFalse([c for c in commands if c.startswith("git ") or " git " in c
                          and not c.startswith(("echo", "rem"))])


if __name__ == "__main__":
    unittest.main()
