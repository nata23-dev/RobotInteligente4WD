"""M24c · Mueve los archivos PRIVADOS de una laptop a la nueva carpeta de la aplicación.

Con la estructura de entrega, la aplicación pasó de la raíz del repositorio a
``03_Codigos_Fuente/05_Integracion_del_Sistema``. Un ``git pull`` mueve el código, pero
NO mueve los archivos ignorados que cada laptop tiene en la raíz antigua
(``config.local.json``, ``autonomy.local*.json`` y sus respaldos, ``logs/``…).

Uso normal: doble clic en ``MOVER_ARCHIVOS_LOCALES.bat`` (raíz de la entrega).
También: ``python mover_archivos_locales.py --raiz <carpeta raíz> [--simular]``.

Reglas (no negociables):

* mueve cada archivo **solo si el destino no existe**: nunca sobrescribe;
* no borra nada (mover = el archivo sale de la carpeta antigua y aparece en la nueva);
* imprime qué movió, qué omitió y por qué;
* **no lee ni imprime el contenido** de los archivos privados (pueden tener claves).
  Única excepción: de ``autonomy.local.json`` se lee SOLO ``classifier.model_dir``
  (una ruta, no un secreto: el validador de la autonomía rechaza secretos) para avisar
  si apunta a la ruta antigua. El archivo nunca se reescribe;
* el modelo (``models/current``) y el dataset (``dataset/``) ahora están versionados en
  ``04_Dataset_y_Modelo_Entrenado``: sus copias locales antiguas NO se copian encima;
  solo se informa que ya no hacen falta y se dejan intactas;
* no ejecuta Git ni agrega nada a Git.

Solo usa la biblioteca estándar (funciona aunque falte el ``.venv``).
"""

import argparse
import json
import os
from pathlib import Path
import sys

APP_REL = Path("03_Codigos_Fuente") / "05_Integracion_del_Sistema"
# Valores nuevos que la operadora debe usar (rutas de la estructura M24c).
MODELO_NUEVO = "04_Dataset_y_Modelo_Entrenado/modelo_en_uso"  # relativo a la raíz del repo
DATASET_NUEVO = "../../04_Dataset_y_Modelo_Entrenado/dataset"  # relativo a la carpeta de la app
# Archivos privados de la raíz antigua: el nombre empieza así (incluye respaldos como
# ``autonomy.local.json.bak`` o ``autonomy.local.p0.json``).
PREFIJOS_PRIVADOS = ("config.local", "ui.local", "vision_profiles.local", "autonomy.local")


class Accion:
    """Una línea del plan: ``mover``, ``omitir`` o ``aviso``."""

    def __init__(self, tipo, texto, origen=None, destino=None):
        self.tipo, self.texto, self.origen, self.destino = tipo, texto, origen, destino


def _rel(path, raiz):
    try:
        return Path(path).relative_to(raiz).as_posix()
    except ValueError:
        return str(path)


def es_privado(nombre):
    return nombre.startswith(PREFIJOS_PRIVADOS)


def planificar(raiz):
    """Calcula qué hacer, sin tocar nada. Devuelve una lista de ``Accion``."""
    raiz = Path(raiz)
    app = raiz / APP_REL
    acciones = []

    # 1) Archivos privados sueltos en la raíz antigua → carpeta de la app.
    for origen in sorted(raiz.iterdir(), key=lambda p: p.name.lower()):
        if origen.is_file() and not origen.is_symlink() and es_privado(origen.name):
            destino = app / origen.name
            acciones.append(_mover_u_omitir(origen, destino, raiz))

    # 2) Registros: logs/ de la raíz → logs/ de la app, archivo por archivo.
    logs = raiz / "logs"
    if logs.is_dir():
        for origen in sorted(p for p in logs.rglob("*") if p.is_file()):
            if origen.name == ".gitkeep":
                continue
            destino = app / "logs" / origen.relative_to(logs)
            acciones.append(_mover_u_omitir(origen, destino, raiz))

    # 3) Copias locales antiguas del modelo y del dataset: solo se informa.
    if _tiene_datos(raiz / "models"):
        acciones.append(Accion(
            "aviso",
            "models/ (raíz antigua): copia local antigua; YA NO HACE FALTA. El modelo en uso "
            f"está versionado en {MODELO_NUEVO}. No se tocó; puede archivarla o borrarla usted."))
    if _tiene_datos(raiz / "dataset"):
        acciones.append(Accion(
            "aviso",
            "dataset/ (raíz antigua): copia local antigua; YA NO HACE FALTA. El dataset está "
            "versionado en 04_Dataset_y_Modelo_Entrenado/dataset. No se tocó. Si tenía fotos "
            "nuevas que no estaban en Git, revíselas antes de borrar nada."))

    # 4) classifier.model_dir de autonomy.local.json (donde quede tras mover).
    acciones.extend(_revisar_model_dir(raiz, app, acciones))

    # 5) config.local.json no se lee (tiene claves): aviso general sobre dataset_dir.
    if (raiz / "config.local.json").is_file() or (app / "config.local.json").is_file():
        acciones.append(Accion(
            "aviso",
            "config.local.json: NO se leyó (puede tener claves). Abra la app, pestaña Configuración y "
            "compruebe «Directorio del dataset». Si dice «dataset» (ruta antigua), cámbielo a "
            f"«{DATASET_NUEVO}»."))
    return acciones


def _tiene_datos(carpeta):
    """¿Quedan archivos (fuera de __pycache__) en una carpeta antigua? Solo mira nombres."""
    if not carpeta.is_dir():
        return False
    return any(p.is_file() and "__pycache__" not in p.parts for p in carpeta.rglob("*"))


def _mover_u_omitir(origen, destino, raiz):
    if destino.exists() or destino.is_symlink():
        return Accion("omitir", f"{_rel(origen, raiz)}: ya existe {_rel(destino, raiz)}; "
                                "no se sobrescribe (revise usted cuál conservar)",
                      origen, destino)
    return Accion("mover", f"{_rel(origen, raiz)} -> {_rel(destino, raiz)}", origen, destino)


def _revisar_model_dir(raiz, app, acciones):
    """Lee SOLO ``classifier.model_dir`` de autonomy.local.json y avisa si es antiguo."""
    candidato = app / "autonomy.local.json"
    for accion in acciones:  # si se va a mover, se revisa el archivo de la raíz antigua
        if accion.tipo == "mover" and accion.destino == candidato:
            candidato = accion.origen
    if not candidato.is_file():
        return []
    try:
        datos = json.loads(candidato.read_bytes().decode("utf-8-sig"))
        valor = datos.get("classifier", {}).get("model_dir") if isinstance(datos, dict) else None
    except (OSError, UnicodeDecodeError, ValueError, AttributeError):
        return [Accion("aviso", "autonomy.local.json: no se pudo leer classifier.model_dir "
                                "(no se muestra su contenido); revíselo a mano")]
    if valor is None:
        return [Accion("aviso", "autonomy.local.json: no define classifier.model_dir; la app "
                                f"usará el valor por defecto «{MODELO_NUEVO}». Correcto.")]
    if not isinstance(valor, str):
        return [Accion("aviso", "autonomy.local.json: classifier.model_dir no es texto; "
                                "revíselo a mano")]
    if valor.replace("\\", "/").strip("/") == MODELO_NUEVO:
        return [Accion("aviso", "autonomy.local.json: classifier.model_dir ya es "
                                f"«{MODELO_NUEVO}». Correcto.")]
    return [Accion(
        "aviso",
        f"autonomy.local.json: classifier.model_dir = «{valor}» (ruta ANTIGUA). Valor nuevo: "
        f"«{MODELO_NUEVO}». El archivo NO se modificó: cambie esa línea a mano. Mientras "
        "tanto, la app buscará el modelo en la ruta antigua (relativa a la raíz del "
        "repositorio) y, si no lo encuentra, abrirá sin CNN.")]


def ejecutar(raiz, simular=False, salida=print):
    """Aplica el plan. Devuelve 0 si todo fue bien, 1 si algún movimiento falló."""
    raiz = Path(raiz).resolve()
    if not (raiz / APP_REL / "main.py").is_file():
        salida(f"ERROR: {raiz} no parece la raíz de la entrega (falta {APP_REL.as_posix()}/main.py). "
               "No se hizo nada.")
        return 2
    acciones = planificar(raiz)
    movidos = omitidos = errores = 0
    titulo = "SIMULACIÓN (no se mueve nada)" if simular else "Mover archivos locales"
    salida(f"== {titulo} · raíz: {raiz}")
    for accion in acciones:
        if accion.tipo == "mover":
            if simular:
                salida(f"MOVERÍA:  {accion.texto}")
                continue
            try:
                # Comprobación inmediata: nunca sobrescribir (en Windows, os.rename
                # también falla si el destino ya existe).
                if accion.destino.exists():
                    raise FileExistsError(str(accion.destino))
                accion.destino.parent.mkdir(parents=True, exist_ok=True)
                os.rename(accion.origen, accion.destino)
                movidos += 1
                salida(f"MOVIDO:   {accion.texto}")
            except OSError as exc:
                errores += 1
                salida(f"ERROR:    {accion.texto} ({type(exc).__name__}); no se movió")
        elif accion.tipo == "omitir":
            omitidos += 1
            salida(f"OMITIDO:  {accion.texto}")
        else:
            salida(f"AVISO:    {accion.texto}")
    if not any(a.tipo in ("mover", "omitir") for a in acciones):
        salida("Nada que mover: no hay archivos privados ni registros en la raíz antigua.")
    salida(f"Resumen: {movidos} movidos, {omitidos} omitidos, {errores} con error. "
           "No se borró nada y nada se agregó a Git.")
    return 1 if errores else 0


def main(argv=None):
    # La consola de Windows redirigida usa cp1252: nunca fallar por un carácter.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raiz", type=Path, default=Path(__file__).resolve().parents[4],
                        help="carpeta raíz de la entrega (por defecto, la de este archivo)")
    parser.add_argument("--simular", action="store_true", help="solo mostrar el plan")
    args = parser.parse_args(argv)
    return ejecutar(args.raiz, simular=args.simular)


if __name__ == "__main__":
    sys.exit(main())
