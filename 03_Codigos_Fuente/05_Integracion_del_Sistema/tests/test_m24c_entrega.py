"""M24c: la estructura de entrega cumple la rúbrica y sus LEEME no mienten.

Solo lee archivos del repositorio (nunca escribe). Comprueba:

* la raíz tiene solo las 6 carpetas, README.txt, los .bat y archivos de Git/agentes;
* cada LEEME existe, cabe en su límite de palabras y las rutas que cita existen
  (salvo en su sección «Falta», que lista justo lo que todavía no está);
* ningún archivo ``*.local*`` está versionado en ninguna carpeta.

Palabras = secuencias de letras (los números y símbolos de Markdown no cuentan).
"""

from pathlib import Path
import re
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
APP_REL = "03_Codigos_Fuente/05_Integracion_del_Sistema"
CARPETAS = ("01_Documentacion", "02_Diagramas_y_Esquematicos", "03_Codigos_Fuente",
            "04_Dataset_y_Modelo_Entrenado", "05_Evidencias", "06_Presentacion")
RAIZ_PERMITIDA = set(CARPETAS) | {
    "README.txt", "INSTALAR.bat", "INICIAR_APLICACION.bat", "MOVER_ARCHIVOS_LOCALES.bat",
    ".gitignore", ".gitattributes", "AGENTS.md", "CLAUDE.md"}
TEMAS = ("01_Heuristica", "02_Procesamiento_de_Imagenes", "03_Redes_Neuronales",
         "04_Logica_Difusa")
LEEME_TEMAS = [f"03_Codigos_Fuente/{t}/LEEME.md" for t in TEMAS]
LEEME_CARPETAS = [f"{c}/LEEME.md" for c in CARPETAS if c != "03_Codigos_Fuente"]
PALABRA = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
EXTENSIONES = (".py", ".md", ".json", ".jsonl", ".csv", ".zip", ".svg", ".mmd", ".pdf",
               ".txt", ".keras", ".onnx", ".npz", ".png", ".log", ".bat")


def palabras(texto):
    return len(PALABRA.findall(texto))


def rutas_citadas(texto):
    """Rutas entre comillas invertidas fuera de la sección «Falta»."""
    rutas, en_falta = [], False
    for linea in texto.splitlines():
        if linea.startswith("#"):
            en_falta = "falta" in linea.lower()
            continue
        if en_falta:
            continue
        for token in re.findall(r"`([^`]+)`", linea):
            token = token.strip().split("::", 1)[0]  # «archivo.py::función» → archivo
            if (any(c in token for c in "{}*<> =\"") or token.startswith("..")
                    or token.startswith("origin/")):  # nombres de rama, no rutas
                continue
            if "/" in token or token.lower().endswith(EXTENSIONES):
                rutas.append(token.rstrip("/"))
    return rutas


def existe(token, leeme):
    base = leeme.parent
    candidatos = [REPO_ROOT / token, base / token, ROOT / token,
                  base.parent / "05_Integracion_del_Sistema" / token]
    if any(c.exists() for c in candidatos):
        return True
    # Ruta relativa a una subcarpeta del LEEME (p. ej. «metadata/manifest.csv» dentro de
    # dataset/) o nombre suelto («modelo.keras»): se busca bajo la carpeta del LEEME.
    return any(base.rglob(token)) or any((REPO_ROOT / "04_Dataset_y_Modelo_Entrenado").rglob(token))


@unittest.skipUnless((REPO_ROOT / "README.txt").is_file()
                     and (REPO_ROOT / APP_REL).resolve() == ROOT.resolve(),
                     "fuera de la estructura de entrega")
class EstructuraEntregaTest(unittest.TestCase):
    def test_raiz_solo_tiene_lo_permitido(self):
        if not shutil.which("git"):
            self.skipTest("requiere git")
        nombres = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True,
                                 text=True, encoding="utf-8", check=True).stdout.splitlines()
        raiz = {n.split("/", 1)[0] for n in nombres}
        self.assertEqual(raiz - RAIZ_PERMITIDA, set())
        for carpeta in CARPETAS + tuple(f"03_Codigos_Fuente/{t}" for t in TEMAS):
            self.assertTrue((REPO_ROOT / carpeta).is_dir(), carpeta)

    def test_ningun_local_versionado(self):
        if not shutil.which("git"):
            self.skipTest("requiere git")
        nombres = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True,
                                 text=True, encoding="utf-8", check=True).stdout.splitlines()
        privados = [n for n in nombres
                    if re.search(r"(^|/)[^/]*\.local(\.|$)", n) or n.endswith("/.env")]
        self.assertEqual(privados, [])

    def test_leeme_existen_y_respetan_limites(self):
        for ruta, limite in [(r, 300) for r in LEEME_TEMAS] + [(r, 150) for r in LEEME_CARPETAS]:
            with self.subTest(leeme=ruta):
                texto = (REPO_ROOT / ruta).read_text(encoding="utf-8")
                self.assertLessEqual(palabras(texto), limite)
                if limite == 300:
                    self.assertGreaterEqual(palabras(texto), 150)

    def test_rutas_citadas_existen(self):
        for ruta in LEEME_TEMAS + LEEME_CARPETAS:
            leeme = REPO_ROOT / ruta
            for token in rutas_citadas(leeme.read_text(encoding="utf-8")):
                with self.subTest(leeme=ruta, ruta_citada=token):
                    self.assertTrue(existe(token, leeme))

    def test_readme_txt_cita_lo_que_existe(self):
        texto = (REPO_ROOT / "README.txt").read_text(encoding="utf-8-sig")
        for token in re.findall(r"(?:0[1-6]_[\w\\.]+|calibration\\[\w.]+|tools\\[\w\\.]+)", texto):
            if token.endswith("..."):  # «01... a 04...»: texto, no ruta
                continue
            token = token.replace("\\", "/").rstrip("/.")
            bases = (REPO_ROOT, ROOT, REPO_ROOT / "03_Codigos_Fuente")
            with self.subTest(ruta=token):
                self.assertTrue(any((b / token).exists() for b in bases), token)
        for nombre in ("INSTALAR.bat", "INICIAR_APLICACION.bat", "MOVER_ARCHIVOS_LOCALES.bat"):
            self.assertTrue((REPO_ROOT / nombre).is_file())


if __name__ == "__main__":
    unittest.main()
