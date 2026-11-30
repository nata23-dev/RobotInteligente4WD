"""Inventario, instantánea y respaldo de SOLO LECTURA del dataset real (módulo M0).

Regla de oro: ninguna función de este módulo escribe, renombra, elimina,
recupera ni "repara" nada dentro de la raíz del dataset. Las únicas escrituras
(informe, instantánea, respaldo) pasan por los ayudantes ``_open_exclusive``,
``_write_exclusive``, ``_make_dir`` y ``_rename_outside``, que comprueban antes
que el destino queda FUERA de la raíz del dataset y nunca sobrescriben.

Este módulo no importa ``dataset.storage``, ``dataset.tools``,
``dataset.capture``, ``dataset.burst`` ni ``dataset.normalize``: esas rutas
ejecutan ``consistent()``/``recover()``/``commit()``, que escriben. Los
algoritmos de huella (``image_digest`` y dHash de ``quality.measure``) se
reproducen aquí de forma independiente; las pruebas comprueban la paridad.

Lo que produce es un inventario de datos, no una división ni una validación de
entrenamiento. Las metas de los perfiles son objetivos de captura decididos por
el usuario, no garantía estadística.
"""

from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import zipfile

import cv2
import numpy as np

from app.vision_config import dataset_defaults

TOOL_NAME = "dataset_inventory"
TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = 1
PROVENANCE = (
    "Inventario de solo lectura de datos reales; no es una división ni una "
    "validación de entrenamiento."
)

# Subárboles de datos; el resto de la raíz es código o "elemento no reconocido".
DATA_DIRS = ("images", "derived", "metadata")
CODE_SUFFIXES = (".py", ".pyc", ".pyo")
CODE_DIRS = ("__pycache__",)

# Catálogo del proyecto (copiado de dataset/capture.py sin importarlo: ese
# módulo importa storage, que escribe).
SHAPES = ("cubo", "cilindro", "prisma_triangular")
NEGATIVE = "no_objetivo"
COLORS = ("rojo", "verde", "azul")
NO_COLOR = "sin_color"
REVIEW_STATES = ("sin_revisar", "aceptada", "rechazada")
INVALID_STATE = "estado_invalido"
REAL_SOURCE = "camara_real"
MANIFEST_FIELDS = (
    "image",
    "shape",
    "color",
    "session",
    "captured_utc",
    "frame_id",
    "received_monotonic",
    "age_at_save_s",
    "width",
    "height",
    "source",
)
CONTEXT_KEYS = ("distance", "perspective", "lighting", "shade")
NO_DATA = "sin dato"

# Formato de intercambio con M0b: NO cambiar sin avisar.
SUSPECT_COLUMNS = (
    "original",
    "reason",
    "detail",
    "severity",
    "session",
    "shape",
    "color",
    "review_state",
)
SUSPECT_REASONS = (
    "color_discrepante",
    "iluminacion_atipica",
    "duplicado_ráfaga",
    "forma_confundida_con_sesion",
)

# Rangos HSV fijos (OpenCV: H 0–179) para la sugerencia de color dominante.
# Coinciden con los valores por defecto de app/vision_config.py y NO usan
# perfiles privados. Cada tupla: (H_min, S_min, V_min, H_max, S_max, V_max).
# Los píxeles de baja saturación/valor quedan fuera por los mínimos de S y V.
HSV_RANGES = {
    "rojo": ((0, 90, 60, 10, 255, 255), (170, 90, 60, 179, 255, 255)),
    "verde": ((35, 70, 50, 85, 255, 255),),
    "azul": ((90, 80, 50, 135, 255, 255),),
}
# Fracción mínima de píxeles para declarar un color dominante.
COLOR_MIN_FRACTION = 0.05
# Por debajo de esta fracción del color etiquetado la discrepancia es "alta".
COLOR_LABEL_ABSENT = 0.02
# Sin recorte ni ROI: si el color etiquetado ocupa menos de esta fracción de la
# imagen completa se sugiere revisar (severidad baja; el fondo domina).
COLOR_ABSENT_WHOLE = 0.005
# Razón mediana_sesión / mediana_global fuera de este intervalo ⇒ sesión atípica.
SESSION_BRIGHTNESS_RATIO = (0.75, 1 / 0.75)
# Razón brillo_imagen / mediana_de_su_sesión fuera de este intervalo ⇒ atípica.
IMAGE_SESSION_RATIO = (0.6, 1 / 0.6)
# Si una forma tiene ≥ esta fracción de imágenes en una sesión, se confunde con ella.
SHAPE_SESSION_DOMINANCE = 0.9
# Mismas proporciones mínimas que dataset/tools.py::split_sessions.
SPLIT_FRACTION = 0.15
SPLIT_SUBSETS = ("train", "validation", "test")
SPLIT_EXHAUSTIVE_LIMIT = 20000
SPLIT_RANDOM_TRIES = 4096
PAIR_LIST_LIMIT = 300
# Ráfaga = misma toma: además del dHash, misma posición del candidato o captura
# consecutiva (Burst usa 1 s entre disparos por defecto).
BURST_ROI_IOU = 0.8
BURST_WINDOW_S = 3.0

# Perfiles de cobertura por defecto (datos, sobrescribibles con --profile-file).
CARTESIAN = "producto_cartesiano"
DEFAULT_PROFILES = {
    "inicial_rojo": {
        "positivos": [
            ["cubo", "rojo"],
            ["cilindro", "rojo"],
            ["prisma_triangular", "rojo"],
        ],
        "meta_por_clase": 50,
        "negativos": {
            "clase": NEGATIVE,
            "colores_admitidos": ["rojo", NO_COLOR],
            "meta_orientativa": 45,
            "sesiones_minimas": 3,
        },
        "grupos_independientes_minimos": 3,
    },
    "final_nueve": {
        "positivos": CARTESIAN,
        "meta_por_clase": 50,
        "negativos": {
            "clase": NEGATIVE,
            "colores_admitidos": ["rojo", "verde", "azul", NO_COLOR],
            "meta_orientativa": 100,
            "sesiones_minimas": 3,
        },
        "grupos_independientes_minimos": 3,
    },
}
LEVEL_NAMES = {
    "C1": "captura_incompleta",
    "C2": "entrenable",
    "C3": "meta_inicial_cumplida",
}
GIT_ALLOWED = ("rev-parse", "ls-files", "status", "check-ignore", "diff")


class InventoryError(Exception):
    """Error de uso o de configuración (código de salida 2)."""


class UnsafeDestination(InventoryError):
    """Destino de escritura dentro del dataset o publicable."""


# ---------------------------------------------------------------------------
# Rutas y E/S segura
# ---------------------------------------------------------------------------


def _long(path) -> str:
    """Ruta absoluta apta para Windows con rutas largas (prefijo ``\\\\?\\``)."""
    text = os.path.abspath(str(path))
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        if text.startswith("\\\\"):
            return "\\\\?\\UNC\\" + text[2:]
        return "\\\\?\\" + text
    return text


def _plain(path) -> str:
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    if text.startswith("\\\\?\\"):
        return text[4:]
    return text


def _real(path) -> str:
    try:
        return _plain(os.path.realpath(_long(path)))
    except OSError:
        return os.path.abspath(str(path))


def is_inside(child, parent) -> bool:
    """True si ``child`` es ``parent`` o está dentro (sin distinguir mayúsculas en Windows)."""
    c = os.path.normcase(_real(child))
    p = os.path.normcase(_real(parent))
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:  # unidades distintas
        return False


def _assert_outside(path, dataset_root) -> None:
    if is_inside(path, dataset_root):
        raise UnsafeDestination(
            f"Destino rechazado: {path} está dentro de la raíz del dataset; "
            "la herramienta nunca escribe en el dataset."
        )


def _open_exclusive(path, dataset_root):
    """Abre para escritura exclusiva ('xb'): falla si el archivo ya existe."""
    _assert_outside(path, dataset_root)
    return open(_long(path), "xb")


def _write_exclusive(path, data: bytes, dataset_root) -> None:
    _assert_outside(path, dataset_root)
    with open(_long(path), "xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _make_dir(path, dataset_root) -> None:
    _assert_outside(path, dataset_root)
    os.makedirs(_long(path), exist_ok=True)


def _rename_outside(source, target, dataset_root) -> None:
    """Renombra un artefacto propio sin sobrescribir jamás el destino."""
    _assert_outside(source, dataset_root)
    _assert_outside(target, dataset_root)
    if os.path.lexists(_long(target)):
        raise FileExistsError(f"No se sobrescribe: {target}")
    if os.name == "nt":
        os.rename(_long(source), _long(target))  # en Windows falla si existe
    else:
        os.link(_long(source), _long(target))  # falla si existe
        os.unlink(_long(source))


def _exists(path) -> bool:
    return os.path.lexists(_long(path))


def _read_bytes(path) -> bytes:
    with open(_long(path), "rb") as stream:
        return stream.read()


def _hash_file(path):
    digest = hashlib.sha256()
    size = 0
    with open(_long(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _safe_rel(relative):
    """Normaliza una ruta relativa de metadatos; None si es absoluta o escapa."""
    if not isinstance(relative, str) or not relative.strip():
        return None
    text = relative.strip().replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        return None
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def utc_stamp(now=None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def display_path(path, project_root, hide=False) -> str:
    """Ruta para informes: relativa al proyecto si cabe; si no, absoluta u oculta."""
    if is_inside(path, project_root):
        rel = os.path.relpath(_real(path), _real(project_root)).replace(os.sep, "/")
        return "<project-root>" if rel == "." else "<project-root>/" + rel
    return "<ruta externa omitida>" if hide else os.path.abspath(str(path))


# ---------------------------------------------------------------------------
# Resolución de la raíz del dataset
# ---------------------------------------------------------------------------


def resolve_root(project_root, dataset_root=None, config=None) -> dict:
    """Resuelve la raíz del dataset igual que app/application.py.

    Del archivo de configuración solo se extrae la clave ``dataset_dir``; nunca
    se imprime, registra ni copia ninguna otra clave.
    """
    project_root = Path(os.path.abspath(str(project_root)))
    warnings = []
    if dataset_root is not None:
        path = Path(os.path.abspath(str(dataset_root)))
        origin = "--dataset-root"
    else:
        config_path = (
            Path(config) if config is not None else project_root / "config.local.json"
        )
        value = None
        if not _exists(config_path):
            warnings.append(
                f"No existe {config_path.name}; se usa el valor por defecto 'dataset'."
            )
        else:
            try:
                data = json.loads(_read_bytes(config_path).decode("utf-8-sig"))
            except (OSError, UnicodeDecodeError, ValueError):
                data = None
                warnings.append(
                    f"{config_path.name} no es JSON legible; se usa el valor por "
                    "defecto 'dataset' (no se muestra su contenido)."
                )
            if isinstance(data, dict):
                raw = data.get("dataset_dir")
                if isinstance(raw, str) and raw.strip():
                    value = raw
                else:
                    warnings.append(
                        f"{config_path.name} no define 'dataset_dir' válido; se usa "
                        "el valor por defecto 'dataset'."
                    )
        if value is None:
            value, origin = "dataset", "valor por defecto"
        else:
            origin = config_path.name
        candidate = Path(value)
        path = Path(
            os.path.abspath(
                str(candidate if candidate.is_absolute() else project_root / candidate)
            )
        )
    if not os.path.exists(_long(path)):
        raise InventoryError(f"La raíz del dataset no existe: {path}")
    if not os.path.isdir(_long(path)):
        raise InventoryError(f"La raíz del dataset no es un directorio: {path}")
    return {
        "path": path,
        "origin": origin,
        "warnings": warnings,
        "project_root": project_root,
    }


# ---------------------------------------------------------------------------
# Recorrido del árbol e instantáneas
# ---------------------------------------------------------------------------


def _is_code(name: str) -> bool:
    return name in CODE_DIRS or name.endswith(CODE_SUFFIXES)


def classify(rel: str) -> str:
    parts = rel.split("/")
    if parts[-1] == ".gitkeep":
        return "marcador_git"  # carpeta vacía versionada; no es una muestra
    if parts[0] == "images":
        return "original"
    if parts[0] == "derived":
        if len(parts) > 1 and parts[1] == "normalized":
            if rel.endswith("_crop.png"):
                return "recorte_normalizado"
            return "derivado_normalizado"
        return "recorte_candidato"
    if parts[0] == "metadata":
        if len(parts) > 1 and parts[1] == "transactions":
            return "transaccion"
        if rel.endswith(".tmp"):
            return "temporal"
        return "metadato"
    return "otro"


def scan_tree(root) -> dict:
    """Lista los archivos de datos (sin código) y los elementos no reconocidos."""
    root = Path(root)
    files, excluded, errors = [], [], []
    for top in DATA_DIRS:
        base = root / top
        if not os.path.isdir(_long(base)):
            continue

        def failed(error, top=top):
            errors.append(f"No se pudo listar {top}: {error.strerror or error}")

        long_root = _long(root)
        for current, dirs, names in os.walk(_long(base), onerror=failed):
            dirs[:] = sorted(d for d in dirs if d not in CODE_DIRS)
            for name in sorted(names):
                rel = os.path.relpath(os.path.join(current, name), long_root)
                rel = rel.replace(os.sep, "/")
                (excluded if _is_code(name) else files).append(rel)
    unrecognized = []
    try:
        with os.scandir(_long(root)) as entries:
            for entry in entries:
                if entry.name in DATA_DIRS or _is_code(entry.name):
                    continue
                unrecognized.append(entry.name)
    except OSError as error:
        errors.append(f"No se pudo listar la raíz: {error.strerror or error}")
    return {
        "files": files,
        "excluded_code": excluded,
        "unrecognized": sorted(unrecognized),
        "errors": errors,
    }


def snapshot(root, files=None, progress=None) -> dict:
    """SHA-256, tamaño y mtime_ns de cada archivo de datos (solo lectura)."""
    root = Path(root)
    if files is None:
        files = scan_tree(root)["files"]
    entries, errors = {}, []
    for index, rel in enumerate(files, 1):
        path = root / rel
        try:
            stat = os.stat(_long(path))
            size, digest = _hash_file(path)
        except OSError as error:
            errors.append({"ruta": rel, "error": error.strerror or str(error)})
            continue
        entries[rel] = {"size": size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
        if progress and index % 500 == 0:
            progress(f"  instantánea: {index}/{len(files)} archivos")
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": entries,
        "errors": errors,
    }


def load_snapshot(path) -> dict:
    try:
        data = json.loads(_read_bytes(path).decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise InventoryError(f"Instantánea ilegible: {path} ({error})") from error
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise InventoryError(f"Instantánea sin lista de archivos: {path}")
    return data


def compare_snapshots(old: dict, new: dict) -> dict:
    """Añadidos, ausentes y modificados; original ausente/modificado ⇒ crítico."""
    a, b = old.get("files", {}), new.get("files", {})
    added = sorted(set(b) - set(a))
    missing = sorted(set(a) - set(b))
    modified, touched = [], []
    for rel in sorted(set(a) & set(b)):
        x, y = a[rel], b[rel]
        if x.get("sha256") != y.get("sha256") or x.get("size") != y.get("size"):
            modified.append(rel)
        elif x.get("mtime_ns") != y.get("mtime_ns"):
            touched.append(rel)
    critical = [
        {"tipo": "original_ausente", "ruta": r}
        for r in missing
        if classify(r) == "original"
    ] + [
        {"tipo": "original_modificado", "ruta": r}
        for r in modified
        if classify(r) == "original"
    ]
    return {
        "añadidos": added,
        "ausentes": missing,
        "modificados": modified,
        "solo_mtime": touched,
        "criticas": critical,
        "identicas": not (added or missing or modified or touched),
    }


# ---------------------------------------------------------------------------
# Git en solo lectura
# ---------------------------------------------------------------------------


def _git(args, cwd):
    """Ejecuta solo subórdenes de lectura de Git; None si Git no está disponible."""
    if not args or args[0] not in GIT_ALLOWED:
        raise ValueError("Orden Git no permitida en modo de solo lectura")
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    try:
        return subprocess.run(
            ["git", *args],
            cwd=_plain(_long(cwd)),
            capture_output=True,
            env=env,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(root) -> dict:
    """Por original: versionado y modificado respecto a HEAD."""
    root = Path(root)
    top = _git(["rev-parse", "--show-toplevel"], root)
    if top is None or top.returncode != 0:
        return {
            "disponible": False,
            "advertencia": "Git no disponible o la raíz no está en un repositorio; "
            "estado de versionado omitido.",
        }
    prefix = _git(["rev-parse", "--show-prefix"], root)
    prefix = prefix.stdout.decode("utf-8", "replace").strip() if prefix else ""
    listed = _git(["ls-files", "-z", "--", "images"], root)
    status = _git(
        [
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--ignored=no",
            "--",
            "images",
        ],
        root,
    )
    if listed is None or listed.returncode != 0 or status is None or status.returncode:
        return {
            "disponible": False,
            "advertencia": "No se pudo consultar Git en solo lectura; estado omitido.",
        }
    tracked = {
        p for p in listed.stdout.decode("utf-8", "replace").split("\0") if p
    }
    changed = {}
    chunks = status.stdout.decode("utf-8", "replace").split("\0")
    index = 0
    while index < len(chunks):
        item = chunks[index]
        index += 1
        if len(item) < 4:
            continue
        code, path = item[:2], item[3:]
        if "R" in code or "C" in code:
            index += 1  # ruta de origen del renombrado
        if code == "??":
            continue
        if prefix and path.startswith(prefix):
            path = path[len(prefix) :]
        changed[path] = code
    return {
        "disponible": True,
        "prefijo_en_repositorio": prefix,
        "versionados": tracked,
        "modificados": changed,
    }


def git_ignored(path, cwd):
    """True/False según ``git check-ignore``; None si no hay Git o repositorio."""
    result = _git(["check-ignore", "-q", "--", _plain(_long(path))], cwd)
    if result is None or result.returncode not in (0, 1):
        return None
    return result.returncode == 0


def git_tracked_inside(directory) -> bool | None:
    result = _git(["ls-files", "--", "."], directory)
    if result is None or result.returncode != 0:
        return None
    return bool(result.stdout.strip())


# ---------------------------------------------------------------------------
# Lectura tolerante de metadatos
# ---------------------------------------------------------------------------


def _decode_text(data: bytes, name: str, findings: list) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        findings.append(
            {
                "archivo": name,
                "problema": "codificación no UTF-8; se leyó con reemplazo de caracteres",
            }
        )
        return data.decode("utf-8", errors="replace")


def read_manifest(root) -> dict:
    path = Path(root) / "metadata" / "manifest.csv"
    result = {"existe": False, "filas": [], "hallazgos": [], "encabezado": None}
    if not _exists(path):
        return result
    result["existe"] = True
    findings = result["hallazgos"]
    try:
        text = _decode_text(_read_bytes(path), "metadata/manifest.csv", findings)
    except OSError as error:
        findings.append({"archivo": "metadata/manifest.csv", "problema": str(error)})
        return result
    reader = csv.DictReader(io.StringIO(text, newline=""))
    try:
        header = tuple(reader.fieldnames or ())
    except csv.Error as error:
        findings.append({"archivo": "metadata/manifest.csv", "problema": str(error)})
        return result
    result["encabezado"] = list(header)
    if header != MANIFEST_FIELDS:
        missing = [f for f in MANIFEST_FIELDS if f not in header]
        extra = [f for f in header if f not in MANIFEST_FIELDS]
        findings.append(
            {
                "archivo": "metadata/manifest.csv",
                "problema": "encabezado inesperado",
                "faltan": missing,
                "sobran": extra,
            }
        )
    seen = set()
    try:
        for row in reader:
            line = reader.line_num
            if None in row:
                findings.append(
                    {"archivo": "metadata/manifest.csv", "linea": line,
                     "problema": "columnas de más en la fila"}
                )
                row.pop(None, None)
            rel = _safe_rel(row.get("image"))
            if rel is None:
                findings.append(
                    {"archivo": "metadata/manifest.csv", "linea": line,
                     "problema": "ruta de imagen vacía, absoluta o fuera del dataset"}
                )
                continue
            if rel in seen:
                findings.append(
                    {"archivo": "metadata/manifest.csv", "linea": line,
                     "problema": "fila duplicada (se conserva la primera)", "ruta": rel}
                )
                continue
            seen.add(rel)
            row = {k: (v if v is not None else "") for k, v in row.items()}
            row["image"] = rel
            row["_line"] = line
            result["filas"].append(row)
    except csv.Error as error:
        findings.append({"archivo": "metadata/manifest.csv", "problema": str(error)})
    return result


def read_jsonl(root, relative) -> dict:
    path = Path(root) / relative
    result = {"existe": False, "registros": [], "hallazgos": []}
    if not _exists(path):
        return result
    result["existe"] = True
    try:
        text = _decode_text(_read_bytes(path), relative, result["hallazgos"])
    except OSError as error:
        result["hallazgos"].append({"archivo": relative, "problema": str(error)})
        return result
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            result["hallazgos"].append(
                {"archivo": relative, "linea": number, "problema": "JSON inválido"}
            )
            continue
        if not isinstance(item, dict):
            result["hallazgos"].append(
                {"archivo": relative, "linea": number, "problema": "no es un objeto"}
            )
            continue
        result["registros"].append(item)
    return result


def read_sidecar(root) -> dict:
    data = read_jsonl(root, "metadata/vision_v2.jsonl")
    by_original = {}
    for item in data["registros"]:
        rel = _safe_rel(item.get("original"))
        if rel is None:
            data["hallazgos"].append(
                {"archivo": "metadata/vision_v2.jsonl",
                 "problema": "registro sin 'original' válido"}
            )
            continue
        by_original[rel] = item  # el último registro prevalece, como tools.review
    data["por_original"] = by_original
    return data


def read_reviews(root) -> dict:
    path = Path(root) / "metadata" / "reviews.json"
    result = {"existe": False, "estados": {}, "hallazgos": []}
    if not _exists(path):
        return result
    result["existe"] = True
    try:
        data = json.loads(
            _decode_text(_read_bytes(path), "metadata/reviews.json", result["hallazgos"])
        )
    except (OSError, ValueError) as error:
        result["hallazgos"].append(
            {"archivo": "metadata/reviews.json", "problema": f"ilegible: {error}"}
        )
        return result
    if not isinstance(data, dict):
        result["hallazgos"].append(
            {"archivo": "metadata/reviews.json", "problema": "no es un objeto JSON"}
        )
        return result
    for name, value in data.items():
        state = value.get("state") if isinstance(value, dict) else None
        rel = _safe_rel(name) or name
        if state not in REVIEW_STATES:
            result["hallazgos"].append(
                {"archivo": "metadata/reviews.json", "ruta": name,
                 "problema": "estado de revisión desconocido"}
            )
            state = INVALID_STATE
        result["estados"][rel] = state
    return result


def read_split_info(root) -> dict:
    path = Path(root) / "metadata" / "split_sessions.json"
    if not _exists(path):
        return {"existe": False}
    info = {"existe": True}
    try:
        info["modificado_utc"] = datetime.fromtimestamp(
            os.stat(_long(path)).st_mtime, timezone.utc
        ).isoformat()
        data = json.loads(_read_bytes(path).decode("utf-8-sig"))
        info["valid"] = data.get("valid") if isinstance(data, dict) else None
        info["training_ready"] = (
            data.get("training_ready") if isinstance(data, dict) else None
        )
    except (OSError, ValueError) as error:
        info["error"] = f"ilegible: {error}"
    return info


# ---------------------------------------------------------------------------
# Imagen: huellas, calidad y color (algoritmos reproducidos)
# ---------------------------------------------------------------------------


def decode_image(data: bytes):
    """Decodifica como cv2.imread(..., IMREAD_UNCHANGED); None si no se puede."""
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None


def pixel_digest(image) -> str:
    """Idéntico a dataset/tools.py::image_digest y a quality.measure()['sha256']."""
    return hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()


def _gray(image):
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def dhash(gray) -> str:
    """Idéntico al dHash de dataset/quality.py::measure (16 hex)."""
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = int("".join("1" if b else "0" for b in bits), 2)
    return f"{value:016x}"


def image_metrics(image) -> dict:
    gray = _gray(image)
    height, width = gray.shape[:2]
    return {
        "width": int(width),
        "height": int(height),
        "brightness_mean": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "sharpness_laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "dhash": dhash(gray),
    }


def _bgr(image):
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        return None
    if image.dtype != np.uint8:
        return None
    return image[:, :, :3]


def color_fractions(bgr) -> dict:
    hsv = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2HSV)
    total = max(1, hsv.shape[0] * hsv.shape[1])
    result = {}
    for color, ranges in HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for r in ranges:
            mask |= cv2.inRange(hsv, np.array(r[:3], np.uint8), np.array(r[3:], np.uint8))
        result[color] = round(float(np.count_nonzero(mask)) / total, 4)
    return result


def dominant_color(fractions: dict):
    color = max(fractions, key=fractions.get)
    return color if fractions[color] >= COLOR_MIN_FRACTION else None


def _stats(values) -> dict | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "min": round(float(min(values)), 3),
        "mediana": round(float(statistics.median(values)), 3),
        "max": round(float(max(values)), 3),
    }


class _UnionFind:
    def __init__(self, items=()):
        self.parent = {i: i for i in items}

    def add(self, item):
        self.parent.setdefault(item, item)

    def find(self, item):
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self):
        out = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        return {k: sorted(v) for k, v in out.items()}


def similar_pairs(hashes, limit):
    """Pares (i, j, distancia) con distancia de Hamming ≤ limit (NumPy por bloques)."""
    n = len(hashes)
    if n < 2:
        return []
    values = np.array([int(h, 16) for h in hashes], dtype=np.uint64)
    pairs = []
    for start in range(0, n, 256):
        block = values[start : start + 256]
        xor = np.ascontiguousarray(block[:, None] ^ values[None, :])
        bits = np.unpackbits(
            xor.view(np.uint8).reshape(xor.shape[0], n, 8), axis=2
        ).sum(axis=2)
        rows, cols = np.nonzero(bits <= limit)
        for a, b in zip(rows.tolist(), cols.tolist()):
            i = start + a
            if b > i:
                pairs.append((i, b, int(bits[a, b])))
    return pairs


# ---------------------------------------------------------------------------
# Perfiles de cobertura
# ---------------------------------------------------------------------------


def _check_int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise InventoryError(f"Perfil: '{name}' debe ser un entero ≥ {minimum}")


def validate_profile(name, profile) -> dict:
    if not isinstance(profile, dict):
        raise InventoryError(f"Perfil {name}: debe ser un objeto JSON")
    for key in ("positivos", "meta_por_clase", "grupos_independientes_minimos"):
        if key not in profile:
            raise InventoryError(f"Perfil {name}: falta la clave '{key}'")
    positives = profile["positivos"]
    if isinstance(positives, str):
        if positives != CARTESIAN and "producto cartesiano" not in positives:
            raise InventoryError(
                f"Perfil {name}: 'positivos' debe ser una lista de [forma, color] "
                f"o '{CARTESIAN}'"
            )
    elif isinstance(positives, list) and positives:
        for pair in positives:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or pair[0] not in SHAPES
                or pair[1] not in COLORS
            ):
                raise InventoryError(
                    f"Perfil {name}: positivo inválido {pair!r}; formas {SHAPES}, "
                    f"colores {COLORS}"
                )
    else:
        raise InventoryError(f"Perfil {name}: 'positivos' vacío o inválido")
    _check_int(profile["meta_por_clase"], f"{name}.meta_por_clase")
    _check_int(
        profile["grupos_independientes_minimos"],
        f"{name}.grupos_independientes_minimos",
        1,
    )
    negatives = profile.get("negativos")
    if negatives is not None:
        if not isinstance(negatives, dict):
            raise InventoryError(f"Perfil {name}: 'negativos' debe ser un objeto o null")
        if negatives.get("clase", NEGATIVE) != NEGATIVE:
            raise InventoryError(f"Perfil {name}: la clase negativa es '{NEGATIVE}'")
        admitted = negatives.get("colores_admitidos")
        if (
            not isinstance(admitted, list)
            or not admitted
            or any(c not in COLORS + (NO_COLOR,) for c in admitted)
        ):
            raise InventoryError(
                f"Perfil {name}: 'colores_admitidos' debe ser lista de "
                f"{COLORS + (NO_COLOR,)}"
            )
        _check_int(negatives.get("meta_orientativa"), f"{name}.meta_orientativa")
        _check_int(negatives.get("sesiones_minimas"), f"{name}.sesiones_minimas")
    return profile


def load_profiles(profile_file=None) -> dict:
    """Perfiles por defecto, actualizados con un JSON opcional del usuario."""
    profiles = copy.deepcopy(DEFAULT_PROFILES)
    if profile_file is not None:
        try:
            data = json.loads(_read_bytes(profile_file).decode("utf-8-sig"))
        except OSError as error:
            raise InventoryError(f"No se pudo leer --profile-file: {error}") from error
        except (UnicodeDecodeError, ValueError) as error:
            raise InventoryError(
                f"--profile-file no es JSON válido: {profile_file} ({error})"
            ) from error
        if not isinstance(data, dict) or not data:
            raise InventoryError("--profile-file debe ser un objeto {nombre: perfil}")
        for name, override in data.items():
            if not isinstance(override, dict):
                raise InventoryError(f"Perfil {name}: debe ser un objeto JSON")
            merged = copy.deepcopy(profiles.get(name, {}))
            for key, value in override.items():
                if (
                    key == "negativos"
                    and isinstance(value, dict)
                    and isinstance(merged.get(key), dict)
                ):
                    merged[key].update(value)
                else:
                    merged[key] = value
            profiles[name] = merged
    for name, profile in profiles.items():
        validate_profile(name, profile)
    return profiles


def profile_pairs(profile):
    if isinstance(profile["positivos"], str):
        return [(s, c) for s in SHAPES for c in COLORS]
    return [tuple(p) for p in profile["positivos"]]


def label_of(shape, color) -> str:
    return f"{shape}·{color}"


def _groups_text(n: int, minimum: int) -> str:
    noun = "grupo independiente" if n == 1 else "grupos independientes"
    missing = minimum - n
    verb = "falta" if missing == 1 else "faltan"
    return f"{n} {noun}, {verb} {missing}"


# ---------------------------------------------------------------------------
# Análisis
# ---------------------------------------------------------------------------


def _split_counts(n):
    ntest = max(1, round(n * SPLIT_FRACTION))
    nval = max(1, round(n * SPLIT_FRACTION))
    return ntest, nval


def dry_split(group_ids, class_groups, seed=42) -> dict:
    """Diagnóstico en seco (NO es la división): ¿existe una asignación de grupos
    completos a train/validation/test, con las proporciones de split_sessions,
    donde cada clase del perfil esté en los tres conjuntos?"""
    group_ids = sorted(group_ids)
    n = len(group_ids)
    ntest, nval = _split_counts(n)
    result = {
        "grupos": n,
        "grupos_por_conjunto": {"test": ntest, "validation": nval,
                                "train": max(0, n - ntest - nval)},
        "factible": False,
        "metodo": None,
        "faltantes_por_conjunto": {},
    }
    if n < ntest + nval + 1:
        result["metodo"] = "imposible: no hay grupos suficientes para tres conjuntos"
        result["faltantes_por_conjunto"] = {
            s: sorted(class_groups) for s in SPLIT_SUBSETS
        }
        return result

    def score(test, val):
        missing = {}
        for subset in SPLIT_SUBSETS:
            chosen = (
                test if subset == "test"
                else val if subset == "validation"
                else set(group_ids) - test - val
            )
            missing[subset] = sorted(
                c for c, gs in class_groups.items() if not (gs & chosen)
            )
        return sum(len(v) for v in missing.values()), missing

    combos = math.comb(n, ntest) * math.comb(n - ntest, nval)
    best = None
    if combos <= SPLIT_EXHAUSTIVE_LIMIT:
        result["metodo"] = f"exhaustivo ({combos} asignaciones)"
        candidates = (
            (set(t), set(v))
            for t in itertools.combinations(group_ids, ntest)
            for v in itertools.combinations([g for g in group_ids if g not in t], nval)
        )
    else:
        result["metodo"] = f"aleatorio ({SPLIT_RANDOM_TRIES} intentos, semilla {seed})"
        rng = random.Random(seed)

        def sampled():
            for _ in range(SPLIT_RANDOM_TRIES):
                order = list(group_ids)
                rng.shuffle(order)
                yield set(order[:ntest]), set(order[ntest : ntest + nval])

        candidates = sampled()
    for test, val in candidates:
        value, missing = score(test, val)
        if best is None or value < best[0]:
            best = (value, missing)
        if value == 0:
            break
    result["factible"] = best[0] == 0
    result["faltantes_por_conjunto"] = {k: v for k, v in best[1].items() if v}
    return result


def _valid_roi(roi):
    return (
        isinstance(roi, list) and len(roi) == 4 and all(type(v) is int for v in roi)
        and roi[2] > roi[0] and roi[3] > roi[1]
    )


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _parse_utc(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return None


def _same_shot(a, b, distance) -> bool:
    """¿Dos originales de la misma sesión son, en la práctica, la misma toma?

    Exacto ⇒ sí. Si no, se exige dHash ≤ distancia (algoritmo de quality.measure)
    Y, además, la misma posición del candidato (IoU de ROI ≥ BURST_ROI_IOU) o, sin
    ROI, captura consecutiva (≤ BURST_WINDOW_S). Sin ROI ni hora basta el dHash
    (criterio conservador: reduce las efectivas, nunca las aumenta).
    """
    if not (a.get("decodable") and b.get("decodable")):
        return False
    if a["digest"] == b["digest"]:
        return True
    if (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() > distance:
        return False
    if _valid_roi(a.get("roi")) and _valid_roi(b.get("roi")):
        return _iou(a["roi"], b["roi"]) >= BURST_ROI_IOU
    ta, tb = _parse_utc(a.get("captured_utc")), _parse_utc(b.get("captured_utc"))
    if ta is not None and tb is not None:
        return abs(ta - tb) <= BURST_WINDOW_S
    return True


def _burst_clusters(present, distance):
    """Agrupa ráfagas por sesión contra un representante (sin cadenas transitivas).

    Se recorre en orden de captura; cada original se une al primer representante
    con el que es "la misma toma"; si no hay ninguno, inicia un grupo nuevo.
    """
    clusters, cluster_of = {}, {}
    sessions = {}
    for r in present:
        sessions.setdefault(r["session"], []).append(r)
    for items in sessions.values():
        representatives = []
        for r in sorted(items, key=lambda x: (x.get("captured_utc") or "", x["original"])):
            leader = next(
                (rep for rep in representatives if _same_shot(rep, r, distance)), None
            )
            if leader is None:
                representatives.append(r)
                leader = r
            cluster_of[r["original"]] = leader["original"]
            clusters.setdefault(leader["original"], []).append(r["original"])
    return clusters, cluster_of


def _dict(value) -> dict:
    """Campo de metadatos que debería ser objeto; cualquier otro tipo → {}."""
    return value if isinstance(value, dict) else {}


def _text(value):
    return None if value is None else str(value)


def _context_of(record):
    return {k: _text(v) for k, v in _dict((record or {}).get("capture_context")).items()}


def analyze(root, *, profiles=None, selected=None, progress=None, use_git=True,
            options=None) -> dict:
    """Analiza el dataset en solo lectura. Devuelve informe, sospechosas y extras."""
    root = Path(root)
    say = progress or (lambda message: None)
    options = options or dataset_defaults()
    profiles = profiles if profiles is not None else load_profiles()
    selected = list(selected or profiles)
    tree = scan_tree(root)
    file_set = set(tree["files"])
    warnings, alerts, critical = [], [], []

    # --- Estado transaccional y temporales (sin recuperar nada) ---
    journals = sorted(
        r for r in tree["files"]
        if r.startswith("metadata/transactions/") and r.count("/") == 2
        and r.endswith(".json")
    )
    temporary = sorted(r for r in tree["files"] if r.endswith(".tmp"))
    if journals:
        warnings.append(
            f"Hay {len(journals)} journal(s) en metadata/transactions/: transacción "
            "pendiente. Las cifras son PROVISIONALES. No se ejecutó recuperación; la "
            "aplicación la hará al arrancar: ábrala solo después de respaldar y decidir."
        )
    if temporary:
        warnings.append(
            f"Hay {len(temporary)} archivo(s) *.tmp: posible escritura interrumpida. "
            "Respalde antes de abrir la aplicación."
        )

    manifest = read_manifest(root)
    sidecar = read_sidecar(root)
    reviews = read_reviews(root)
    normalizations = read_jsonl(root, "metadata/normalizations.jsonl")
    split_info = read_split_info(root)
    if not manifest["existe"]:
        warnings.append("No existe metadata/manifest.csv: no hay originales registrados.")
    git = git_state(root) if use_git else {
        "disponible": False, "advertencia": "Consulta Git desactivada (--sin-git)."
    }
    if not git["disponible"]:
        warnings.append(git["advertencia"])

    # --- Filas del manifiesto ---
    real_rows, other_sources, missing_rows, dim_mismatch = [], {}, [], []
    manifest_images = set()
    for row in manifest["filas"]:
        rel = row["image"]
        manifest_images.add(rel)
        source = row.get("source", "")
        exists = rel in file_set or os.path.isfile(_long(root / rel))
        if not exists:
            missing_rows.append({"ruta": rel, "source": source})
        if source != REAL_SOURCE:
            other_sources[source or "(vacío)"] = other_sources.get(source or "(vacío)", 0) + 1
            continue
        real_rows.append((row, exists))

    # --- Análisis de cada original real presente ---
    records, unreadable = [], []
    for index, (row, exists) in enumerate(real_rows, 1):
        rel = row["image"]
        side = sidecar["por_original"].get(rel)
        state = reviews["estados"].get(rel)
        if state is None:
            raw = (side or {}).get("review", "sin_revisar")
            state = raw if raw in REVIEW_STATES else INVALID_STATE
        shape, color, session = row.get("shape", ""), row.get("color", ""), row.get("session", "")
        rec = {
            "original": rel,
            "shape": shape,
            "color": color,
            "session": session,
            "label": label_of(shape, color),
            "review_state": state,
            "exists": exists,
            "decodable": False,
            "captured_utc": row.get("captured_utc", ""),
            "negative_kind": _text((side or {}).get("negative_kind")) if shape == NEGATIVE else None,
            "context": {k: _context_of(side).get(k) for k in CONTEXT_KEYS},
            "crop": _safe_rel((side or {}).get("crop")),
            "roi": (side or {}).get("roi"),
            "sidecar": side is not None,
        }
        if shape not in SHAPES + (NEGATIVE,) or color not in COLORS + (NO_COLOR,):
            alerts.append(f"Etiqueta fuera del catálogo: {rel} ({shape}, {color})")
        if exists:
            try:
                data = _read_bytes(root / rel)
            except OSError as error:
                data = b""
                unreadable.append({"ruta": rel, "motivo": error.strerror or str(error)})
            image = decode_image(data)
            if image is None:
                if data:
                    unreadable.append({"ruta": rel, "motivo": "PNG corrupto o ilegible"})
                elif not any(u["ruta"] == rel for u in unreadable):
                    unreadable.append({"ruta": rel, "motivo": "archivo de 0 bytes"})
            else:
                rec["decodable"] = True
                rec["file_sha256"] = hashlib.sha256(data).hexdigest()
                rec["digest"] = pixel_digest(image)
                rec.update(image_metrics(image))
                try:
                    w_m, h_m = int(row.get("width", "")), int(row.get("height", ""))
                except ValueError:
                    w_m = h_m = None
                if (w_m, h_m) != (rec["width"], rec["height"]):
                    dim_mismatch.append(
                        {"ruta": rel, "manifiesto": [row.get("width"), row.get("height")],
                         "real": [rec["width"], rec["height"]]}
                    )
                side_sha = _dict((side or {}).get("quality")).get("sha256")
                if side_sha and side_sha != rec["digest"]:
                    alerts.append(
                        f"Huella de píxeles distinta a la del sidecar (¿original "
                        f"modificado tras la captura?): {rel}"
                    )
                rec["color_analysis"] = _color_analysis(root, rec, side, image, file_set)
        roi = rec["roi"]
        if isinstance(roi, list) and len(roi) == 4 and all(type(v) is int for v in roi):
            rec["candidate_width"] = roi[2] - roi[0]
            rec["candidate_height"] = roi[3] - roi[1]
        records.append(rec)
        if index % 100 == 0:
            say(f"  originales analizados: {index}/{len(real_rows)}")
    present = [r for r in records if r["exists"]]
    decodable = [r for r in present if r["decodable"]]
    by_original = {r["original"]: r for r in records}

    # --- Huérfanos y derivados ---
    orphans = sorted(
        r for r in file_set
        if classify(r) == "original" and r not in manifest_images
    )
    referenced_crops = {
        _safe_rel(item.get("crop")) for item in sidecar["por_original"].values()
    } - {None}
    crop_files = sorted(r for r in file_set if classify(r) == "recorte_candidato")
    normalized_files = sorted(r for r in file_set if classify(r) == "derivado_normalizado")
    normalized_crops = sorted(r for r in file_set if classify(r) == "recorte_normalizado")
    normalized_refs = set()
    normalized_alerts = []
    linked = {}
    for item in normalizations["registros"]:
        original = _safe_rel(item.get("original"))
        for key in ("normalized", "crop"):
            rel = _safe_rel(item.get(key))
            if rel:
                normalized_refs.add(rel)
                if rel not in file_set:
                    normalized_alerts.append(f"Derivado normalizado registrado sin archivo: {rel}")
        if original:
            linked.setdefault(original, []).append(item)
            rec = by_original.get(original)
            if rec and rec.get("decodable") and item.get("original_sha256") not in (
                None, rec.get("file_sha256")
            ):
                normalized_alerts.append(
                    f"Original modificado después de normalizar: {original}"
                )
    alerts.extend(normalized_alerts)
    orphan_crops = sorted(r for r in crop_files if r not in referenced_crops)
    orphan_normalized = sorted(
        r for r in normalized_files + normalized_crops if r not in normalized_refs
    )
    missing_crops = sorted(
        r["crop"] for r in present if r["crop"] and r["crop"] not in file_set
    )

    # --- Duplicados de originales ---
    exact_groups = {}
    for r in decodable:
        exact_groups.setdefault(r["digest"], []).append(r["original"])
    pairs = []
    for members in exact_groups.values():
        for a, b in itertools.combinations(sorted(members), 2):
            pairs.append((a, b, "exacto", 0))
    distance = options["similarity_distance"]
    for i, j, dist in similar_pairs([r["dhash"] for r in decodable], distance):
        a, b = decodable[i], decodable[j]
        if a["digest"] != b["digest"]:
            pairs.append((a["original"], b["original"], "similar", dist))
    pair_rows = []
    for a, b, kind, dist in pairs:
        ra, rb = by_original[a], by_original[b]
        same = ra["session"] == rb["session"]
        conflict = (ra["shape"], ra["color"]) != (rb["shape"], rb["color"])
        shot = kind == "exacto" or (same and _same_shot(ra, rb, distance))
        pair_rows.append({"a": a, "b": b, "tipo": kind, "distancia": dist,
                          "misma_sesion": same, "misma_toma": shot,
                          "etiquetas_distintas": conflict})
        if conflict and shot:
            alerts.append(f"Duplicado {kind} con etiquetas distintas: {a} ↔ {b}")
    cross_similar = [p for p in pair_rows if not p["misma_sesion"] and p["tipo"] == "similar"]
    if cross_similar:
        alerts.append(
            f"{len(cross_similar)} par(es) similares por dHash entre sesiones distintas: "
            "posible fuga entre conjuntos si se dividen por sesión."
        )
    loose = sum(1 for p in pair_rows if p["tipo"] == "similar" and p["misma_sesion"])
    if decodable and loose > len(decodable):
        alerts.append(
            f"El dHash global (≤ {distance} bits) marca {loose} pares en la misma sesión: "
            "el fondo domina la huella. Para las ráfagas se exige además la misma "
            "posición del candidato o captura consecutiva."
        )
    clusters, cluster_of = _burst_clusters(present, distance)

    # --- Grupos de sesiones (unión por duplicados exactos, como split_sessions) ---
    active = [r for r in present if r["review_state"] != "rechazada"]
    sessions_uf = _UnionFind(sorted({r["session"] for r in active}))
    seen_digest = {}

    def join_sessions(digest, session):
        if digest is None:
            return
        if digest in seen_digest:
            sessions_uf.union(session, seen_digest[digest])
        else:
            seen_digest[digest] = session

    derived_digests = {}
    for r in active:
        join_sessions(r.get("digest"), r["session"])
        derived = []
        if r["crop"] and r["crop"] in file_set:
            derived.append(r["crop"])
        for item in linked.get(r["original"], []):
            if reviews["estados"].get(_safe_rel(item.get("normalized")) or "") == "rechazada":
                continue
            derived += [p for p in (_safe_rel(item.get("normalized")),
                                    _safe_rel(item.get("crop"))) if p and p in file_set]
        for rel in derived:
            if rel not in derived_digests:
                try:
                    image = decode_image(_read_bytes(root / rel))
                except OSError:
                    image = None
                derived_digests[rel] = pixel_digest(image) if image is not None else None
            join_sessions(derived_digests[rel], r["session"])
    session_groups = sessions_uf.groups()
    group_of = {s: g for g, ss in session_groups.items() for s in ss}
    for r in records:
        r["group"] = group_of.get(r["session"])
        r["burst_cluster"] = cluster_of.get(r["original"])

    # --- Iluminación por sesión y por forma ---
    def lighting_table(key):
        table = {}
        for name in sorted({r[key] for r in decodable}):
            items = [r for r in decodable if r[key] == name]
            table[name] = {
                "imagenes": len(items),
                "brillo": _stats(r["brightness_mean"] for r in items),
                "contraste_mediana": _stats(r["contrast_std"] for r in items)["mediana"],
                "nitidez_mediana": _stats(r["sharpness_laplacian"] for r in items)["mediana"],
            }
        return table

    by_session_light = lighting_table("session")
    global_median = (
        statistics.median(r["brightness_mean"] for r in decodable) if decodable else None
    )
    session_medians = {s: v["brillo"]["mediana"] for s, v in by_session_light.items()}
    for name, row in by_session_light.items():
        ratio = row["brillo"]["mediana"] / global_median if global_median else None
        row["razon_mediana_global"] = round(ratio, 3) if ratio is not None else None
        row["atipica"] = bool(
            ratio is not None
            and not SESSION_BRIGHTNESS_RATIO[0] <= ratio <= SESSION_BRIGHTNESS_RATIO[1]
        )
        if row["atipica"]:
            alerts.append(
                f"Iluminación atípica de sesión {name}: brillo mediano "
                f"{row['brillo']['mediana']:.1f} = {ratio:.2f}× la mediana global "
                f"{global_median:.1f}"
            )
    lighting = {
        "por_sesion": by_session_light,
        "por_forma": lighting_table("shape"),
        "mediana_global_brillo": round(global_median, 3) if global_median else None,
        "diferencia_maxima_entre_sesiones": (
            round(max(session_medians.values()) - min(session_medians.values()), 3)
            if session_medians else None
        ),
    }

    # --- Sospechosas ---
    suspects = []

    def suspect(rec, reason, detail, severity):
        suspects.append({
            "original": rec["original"], "reason": reason, "detail": detail,
            "severity": severity, "session": rec["session"], "shape": rec["shape"],
            "color": rec["color"], "review_state": rec["review_state"],
        })

    shape_sessions = {}
    for r in present:
        shape_sessions.setdefault(r["shape"], {}).setdefault(r["session"], 0)
        shape_sessions[r["shape"]][r["session"]] += 1
    confused_shapes = {}
    for shape, counts in shape_sessions.items():
        total = sum(counts.values())
        main = max(counts, key=counts.get)
        fraction = counts[main] / total
        if len(counts) == 1 or fraction >= SHAPE_SESSION_DOMINANCE:
            confused_shapes[shape] = (main, fraction, len(counts))
    for r in present:
        analysis = r.get("color_analysis")
        whole = (analysis or {}).get("fracciones_imagen_completa")
        if (
            analysis and analysis["resultado"] == NO_DATA and whole
            and r["color"] in COLORS and whole.get(r["color"], 0) < COLOR_ABSENT_WHOLE
        ):
            suspect(
                r, "color_discrepante",
                f"sin recorte ni ROI (color del candidato: sin dato); el color "
                f"etiquetado {r['color']} ocupa {whole[r['color']]:.2%} de la imagen "
                "completa: comprobar si la figura es visible y su color",
                "baja",
            )
        if analysis and analysis["resultado"] == "discrepante":
            fr = analysis["fracciones"]
            suspect(
                r, "color_discrepante",
                f"dominante {analysis['dominante']} ({fr[analysis['dominante']]:.2f}) "
                f"frente a etiqueta {r['color']} ({fr.get(r['color'], 0):.2f}); "
                f"fuente: {analysis['fuente']}; sugerencia, no verdad",
                "alta" if fr.get(r["color"], 0) < COLOR_LABEL_ABSENT else "media",
            )
        if r["decodable"]:
            b = r["brightness_mean"]
            if b < options["dark_mean"] or b > options["bright_mean"]:
                suspect(
                    r, "iluminacion_atipica",
                    f"brillo medio {b:.1f} fuera de [{options['dark_mean']}, "
                    f"{options['bright_mean']}] (umbral provisional)",
                    "media",
                )
            else:
                median = session_medians.get(r["session"])
                ratio = b / median if median else 1.0
                if not IMAGE_SESSION_RATIO[0] <= ratio <= IMAGE_SESSION_RATIO[1]:
                    suspect(
                        r, "iluminacion_atipica",
                        f"brillo medio {b:.1f} = {ratio:.2f}× la mediana de su sesión "
                        f"({median:.1f})",
                        "baja",
                    )
        leader = r["burst_cluster"]
        if leader and leader != r["original"]:
            suspect(
                r, "duplicado_ráfaga",
                f"misma toma que {leader} (grupo de {len(clusters[leader])}; exacto o "
                f"dHash ≤ {distance} con misma posición/captura consecutiva)",
                "baja",
            )
        if r["shape"] in confused_shapes:
            main, fraction, count = confused_shapes[r["shape"]]
            suspect(
                r, "forma_confundida_con_sesion",
                f"{r['shape']}: {fraction:.0%} de sus imágenes en {main} "
                f"({count} sesión(es)); riesgo de aprender el fondo/la luz",
                "media",
            )
    suspicious_originals = {s["original"] for s in suspects}

    # --- Conteos ---
    counts = _counts(present, file_set, crop_files, normalized_files, normalized_crops)

    # --- Diversidad ---
    diversity = {
        "contexto": {
            key: _counter(r["context"].get(key) or NO_DATA for r in present)
            for key in CONTEXT_KEYS
        },
        "alertas": [],
        "posicion_candidato_mediana": {},
    }
    session_shapes, session_colors, label_sessions = {}, {}, {}
    for r in present:
        session_shapes.setdefault(r["session"], set()).add(r["shape"])
        session_colors.setdefault(r["session"], set()).add(r["color"])
        label_sessions.setdefault(r["label"], set()).add(r["session"])
    for session in sorted(session_shapes):
        if len(session_shapes[session]) == 1:
            diversity["alertas"].append(
                f"Sesión {session} con una sola forma ({next(iter(session_shapes[session]))})"
            )
        if len(session_colors[session]) == 1:
            diversity["alertas"].append(
                f"Sesión {session} con un solo color ({next(iter(session_colors[session]))})"
            )
    for label, sessions in sorted(label_sessions.items()):
        if len(sessions) == 1:
            diversity["alertas"].append(
                f"sesion_unica_para_clase: {label} solo en {next(iter(sessions))}"
            )
    for shape, (main, fraction, count) in sorted(confused_shapes.items()):
        diversity["alertas"].append(
            f"forma_confundida_con_sesion: {shape} tiene {fraction:.0%} de sus "
            f"imágenes en {main} ({count} sesión(es))"
        )
    for label in sorted(label_sessions):
        centers = [
            ((r["roi"][0] + r["roi"][2]) / 2, (r["roi"][1] + r["roi"][3]) / 2)
            for r in present
            if r["label"] == label and r.get("candidate_width") is not None
        ]
        if centers:
            diversity["posicion_candidato_mediana"][label] = [
                round(statistics.median(c[0] for c in centers), 1),
                round(statistics.median(c[1] for c in centers), 1),
            ]
    diversity["nota_fondo"] = (
        "El contexto de captura no registra fondo ni posición; solo se informa la "
        "posición mediana del candidato (ROI) por clase."
    )

    # --- Calidad por clase ---
    quality = {}
    for label in sorted({r["label"] for r in decodable}):
        items = [r for r in decodable if r["label"] == label]
        quality[label] = {
            "imagenes": len(items),
            "ancho": _stats(r["width"] for r in items),
            "alto": _stats(r["height"] for r in items),
            "brillo_medio": _stats(r["brightness_mean"] for r in items),
            "contraste": _stats(r["contrast_std"] for r in items),
            "nitidez_laplaciano": _stats(r["sharpness_laplacian"] for r in items),
            "candidato_ancho": _stats(r.get("candidate_width") for r in items),
            "candidato_alto": _stats(r.get("candidate_height") for r in items),
            "superan_umbral": {
                "resolucion": sum(
                    r["width"] >= options["min_width"] and r["height"] >= options["min_height"]
                    for r in items
                ),
                "brillo_en_rango": sum(
                    options["dark_mean"] <= r["brightness_mean"] <= options["bright_mean"]
                    for r in items
                ),
                "nitidez": sum(
                    r["sharpness_laplacian"] >= options["min_sharpness"] for r in items
                ),
            },
        }

    # --- Git por original ---
    git_report = {"disponible": git["disponible"]}
    if git["disponible"]:
        modified = git["modificados"]
        versioned_count = modified_count = 0
        for r in records:
            r["versionado"] = r["original"] in git["versionados"]
            r["modificado_respecto_a_HEAD"] = r["original"] in modified
            versioned_count += r["versionado"]
            modified_count += r["modificado_respecto_a_HEAD"]
            if r["versionado"] and r["modificado_respecto_a_HEAD"]:
                critical.append({
                    "tipo": "original_versionado_modificado",
                    "ruta": r["original"],
                    "detalle": f"estado Git {modified[r['original']]!r} respecto a HEAD",
                })
        for rel in orphans:
            if rel in git["versionados"] and rel in modified:
                critical.append({
                    "tipo": "original_versionado_modificado", "ruta": rel,
                    "detalle": f"huérfano; estado Git {modified[rel]!r}",
                })
        git_report.update(
            originales_versionados=versioned_count,
            originales_modificados_respecto_a_HEAD=modified_count,
            prefijo=git["prefijo_en_repositorio"],
        )
    else:
        git_report["advertencia"] = git["advertencia"]

    # --- Perfiles ---
    profile_reports = {}
    for name in selected:
        if name not in profiles:
            raise InventoryError(f"Perfil desconocido: {name}")
        profile_reports[name] = _evaluate_profile(
            name, profiles[name], records, present, set(session_groups),
            suspicious_originals, missing_rows, unreadable, clusters, bool(journals),
        )

    # --- Diagnóstico global de la división en seco (todas las formas reales) ---
    global_classes = {}
    for r in active:
        global_classes.setdefault(r["shape"], set()).add(r["group"])
    dry_global = dry_split(set(session_groups), global_classes)

    report = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "procedencia": PROVENANCE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "umbrales_provisionales": options,
        "estado_transaccional": {
            "journals": journals,
            "temporales": temporary,
            "consistencia": (
                "incierta (transacción pendiente)" if journals else "sin transacciones pendientes"
            ),
            "recuperacion_ejecutada": False,
        },
        "raiz": {
            "elementos_no_reconocidos": tree["unrecognized"],
            "codigo_excluido_en_datos": tree["excluded_code"],
            "errores_de_listado": tree["errors"],
        },
        "metadatos": {
            "manifest": {"existe": manifest["existe"], "filas": len(manifest["filas"]),
                         "encabezado": manifest["encabezado"],
                         "hallazgos": manifest["hallazgos"]},
            "vision_v2": {"existe": sidecar["existe"],
                          "registros": len(sidecar["por_original"]),
                          "hallazgos": sidecar["hallazgos"]},
            "reviews": {"existe": reviews["existe"], "entradas": len(reviews["estados"]),
                        "hallazgos": reviews["hallazgos"]},
            "normalizations": {"existe": normalizations["existe"],
                               "registros": len(normalizations["registros"]),
                               "hallazgos": normalizations["hallazgos"]},
            "split_sessions": split_info,
        },
        "conteos": counts,
        "coherencia": {
            "filas_sin_archivo": missing_rows,
            "huerfanos_originales": orphans,
            "recortes_huerfanos": orphan_crops,
            "recortes_registrados_sin_archivo": missing_crops,
            "normalizados_huerfanos": orphan_normalized,
            "ilegibles": unreadable,
            "fuentes_no_reales": other_sources,
            "dimensiones_discrepantes": dim_mismatch,
            "sidecar_sin_fila_en_manifiesto": sorted(
                set(sidecar["por_original"]) - manifest_images
            ),
        },
        "calidad_por_clase": quality,
        "iluminacion": lighting,
        "duplicados": {
            "distancia_dhash": distance,
            "grupos_exactos": sum(1 for m in exact_groups.values() if len(m) > 1),
            "pares_exactos": sum(1 for p in pair_rows if p["tipo"] == "exacto"),
            "pares_similares": sum(1 for p in pair_rows if p["tipo"] == "similar"),
            "pares_misma_sesion": sum(1 for p in pair_rows if p["misma_sesion"]),
            "pares_entre_sesiones": sum(1 for p in pair_rows if not p["misma_sesion"]),
            "grupos_rafaga": sum(1 for m in clusters.values() if len(m) > 1),
            "pares": pair_rows[:PAIR_LIST_LIMIT],
            "pares_truncados": len(pair_rows) > PAIR_LIST_LIMIT,
            "relacion_derivados": {
                "originales_con_recorte": sum(1 for r in present if r["crop"]),
                "originales_con_normalizado": sum(1 for r in present if r["original"] in linked),
            },
        },
        "diversidad": diversity,
        "division_en_seco": {
            "nota": "Diagnóstico; no llama a split_sessions ni escribe split_sessions.json.",
            "sesiones_independientes": len({r["session"] for r in active}),
            "grupos_tras_unir_duplicados": {g: ss for g, ss in sorted(session_groups.items())},
            "requisito_tres_grupos": len(session_groups) >= 3,
            "matriz_forma_grupo": {
                shape: {g: sum(1 for r in active if r["shape"] == shape and r["group"] == g)
                        for g in sorted(session_groups)}
                for shape in sorted(global_classes)
            },
            "formas_reales": dry_global,
            "split_sessions_existente": split_info,
        },
        "perfiles": profile_reports,
        "sospechosas": {
            "total": len(suspects),
            "por_razon": _counter(s["reason"] for s in suspects),
            "originales_afectados": len(suspicious_originals),
        },
        "color_dominante": _counter(
            (r.get("color_analysis") or {}).get("resultado", NO_DATA) for r in present
        ),
        "git": git_report,
        "advertencias": warnings,
        "alertas": alerts + diversity["alertas"],
        "criticas": critical,
        "originales": [_public_record(r) for r in records],
    }
    return {"report": report, "suspects": suspects, "tree": tree, "records": records}


def _counter(values) -> dict:
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def _counts(present, file_set, crop_files, normalized_files, normalized_crops):
    by_label, by_session, by_review = {}, {}, {}
    for r in present:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
        session = by_session.setdefault(r["session"], {})
        session[r["label"]] = session.get(r["label"], 0) + 1
        by_review[r["review_state"]] = by_review.get(r["review_state"], 0) + 1
    negatives = [r for r in present if r["shape"] == NEGATIVE]
    return {
        "originales_reales": len(present),
        "por_forma_color": dict(sorted(by_label.items())),
        "por_sesion": {k: dict(sorted(v.items())) for k, v in sorted(by_session.items())},
        "por_revision": {s: by_review.get(s, 0) for s in REVIEW_STATES + (INVALID_STATE,)},
        "recortes_candidato": len(crop_files),
        "derivados_normalizados": len(normalized_files),
        "recortes_normalizados": len(normalized_crops),
        "negativos": {
            "total": len(negatives),
            "por_negative_kind": _counter(r["negative_kind"] or NO_DATA for r in negatives),
            "por_color": _counter(r["color"] for r in negatives),
        },
        "archivos_de_datos": len(file_set),
    }


def _color_analysis(root, rec, side, image, file_set):
    """Color dominante del candidato: recorte derivado → ROI del sidecar → sin dato."""
    region, source = None, None
    crop = rec["crop"]
    if crop and crop in file_set:
        try:
            region = _bgr(decode_image(_read_bytes(root / crop)))
        except OSError:
            region = None
        source = "recorte_derivado" if region is not None else None
    if region is None:
        roi = (side or {}).get("roi")
        transform = _dict((side or {}).get("transform"))
        plain = (
            transform.get("rotation", 0) == 0
            and not transform.get("flip_horizontal")
            and not transform.get("flip_vertical")
        )
        bgr = _bgr(image)
        if (
            plain and bgr is not None and isinstance(roi, list) and len(roi) == 4
            and all(type(v) is int for v in roi)
        ):
            x1, y1, x2, y2 = roi
            h, w = bgr.shape[:2]
            if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
                region, source = bgr[y1:y2, x1:x2], "roi_sidecar"
    if region is None or region.size == 0:
        # Sin recorte ni ROI: "sin dato". Las fracciones de la imagen completa se
        # guardan solo como información (el fondo domina; no generan sospechas).
        bgr = _bgr(image)
        whole = color_fractions(bgr) if bgr is not None else None
        return {"resultado": NO_DATA, "fuente": None, "fracciones_imagen_completa": whole}
    fractions = color_fractions(region)
    dominant = dominant_color(fractions)
    if rec["color"] not in COLORS:
        outcome = "no_aplica"
    elif dominant is None:
        outcome = "indeterminado"
    else:
        outcome = "coincide" if dominant == rec["color"] else "discrepante"
    return {"resultado": outcome, "fuente": source, "dominante": dominant,
            "fracciones": fractions}


def _public_record(r) -> dict:
    keys = (
        "original", "shape", "color", "session", "review_state", "exists",
        "decodable", "width", "height", "brightness_mean", "contrast_std",
        "sharpness_laplacian", "dhash", "digest", "candidate_width",
        "candidate_height", "crop", "negative_kind", "context", "group",
        "burst_cluster", "versionado", "modificado_respecto_a_HEAD",
    )
    out = {k: r[k] for k in keys if k in r}
    for k in ("brightness_mean", "contrast_std", "sharpness_laplacian"):
        if k in out:
            out[k] = round(out[k], 3)
    if r.get("color_analysis"):
        out["color_dominante"] = r["color_analysis"]
    return out


def _evaluate_profile(name, profile, records, present, all_groups, suspicious,
                      missing_rows, unreadable, clusters, uncertain):
    pairs = profile_pairs(profile)
    negatives = profile.get("negativos")
    minimum = profile["grupos_independientes_minimos"]
    meta = profile["meta_por_clase"]
    classes = [label_of(s, c) for s, c in pairs] + ([NEGATIVE] if negatives else [])

    def member(r):
        if r["shape"] == NEGATIVE:
            if negatives and r["color"] in negatives["colores_admitidos"]:
                return NEGATIVE
            return None
        return r["label"] if (r["shape"], r["color"]) in pairs else None

    unreadable_set = {u["ruta"] for u in unreadable}
    matrix, details, out_of_profile = {}, {}, {}
    class_groups = {}
    for r in present:
        if member(r) is None:
            key = r["label"]
            entry = out_of_profile.setdefault(key, {"imagenes": 0, "etiqueta": (
                "reservado para el perfil final"
                if (r["shape"] in SHAPES and r["color"] in COLORS)
                or (r["shape"] == NEGATIVE and r["color"] in COLORS + (NO_COLOR,))
                else "etiqueta fuera del catálogo del proyecto"
            )})
            entry["imagenes"] += 1
    for cls in classes:
        items = [r for r in present if member(r) == cls]
        active = [r for r in items if r["review_state"] != "rechazada"]
        accepted = [r for r in items if r["review_state"] == "aceptada"]
        per_session = {}
        for r in items:
            row = per_session.setdefault(r["session"], {
                "aceptadas": 0, "sin_revisar": 0, "rechazadas": 0,
                INVALID_STATE: 0, "sospechosas": 0,
            })
            row[_state_key(r["review_state"])] += 1
            row["sospechosas"] += r["original"] in suspicious
        totals = {k: sum(v[k] for v in per_session.values())
                  for k in ("aceptadas", "sin_revisar", "rechazadas", INVALID_STATE,
                            "sospechosas")}
        pending = sum(
            1 for r in items
            if r["original"] in suspicious and r["review_state"] in ("sin_revisar", INVALID_STATE)
        )
        groups = {r["group"] for r in active}
        class_groups[cls] = groups
        missing_files = sum(
            1 for m in missing_rows
            if any(r["original"] == m["ruta"] and member(r) == cls for r in records)
        )
        broken = sum(1 for r in active if r["original"] in unreadable_set)
        matrix[cls] = dict(totals, por_sesion=dict(sorted(per_session.items())))
        details[cls] = {
            "crudas": len(active),
            "efectivas": len({r["burst_cluster"] for r in active}),
            "crudas_aceptadas": len(accepted),
            "efectivas_aceptadas": len({r["burst_cluster"] for r in accepted}),
            "sesiones": sorted({r["session"] for r in active}),
            "grupos_independientes": len(groups),
            "sospechosas_pendientes": pending,
            "registradas_sin_archivo": missing_files,
            "ilegibles": broken,
        }
    dry = dry_split(all_groups, class_groups)

    c2_fail, c3_fail, capture_fail = [], [], []
    per_class_level = {}
    for cls in classes:
        d = details[cls]
        fails2, fails3 = [], []
        n = d["grupos_independientes"]
        if n < minimum:
            text = (
                f"{cls}: clase ausente ({_groups_text(n, minimum)})" if d["crudas"] == 0
                else f"{cls}: {_groups_text(n, minimum)}"
            )
            fails2.append(text)
            capture_fail.append(text)
        absent = [s for s, missing in dry["faltantes_por_conjunto"].items() if cls in missing]
        if absent:
            fails2.append(
                f"{cls}: sin representación en {', '.join(absent)} (diagnóstico en seco)"
            )
        unreviewed = matrix[cls]["sin_revisar"] + matrix[cls][INVALID_STATE]
        if unreviewed:
            fails2.append(f"{cls}: {unreviewed} original(es) sin revisar")
        if d["sospechosas_pendientes"]:
            fails2.append(f"{cls}: {d['sospechosas_pendientes']} sospechosa(s) pendiente(s)")
        if d["registradas_sin_archivo"]:
            fails2.append(f"{cls}: {d['registradas_sin_archivo']} registrada(s) sin archivo")
        if d["ilegibles"]:
            fails2.append(f"{cls}: {d['ilegibles']} original(es) ilegible(s)")
        if cls == NEGATIVE:
            need = negatives["sesiones_minimas"]
            have = len(d["sesiones"])
            if have < need:
                fails3.append(
                    f"{NEGATIVE}: {have} sesión(es), {'falta' if need - have == 1 else 'faltan'} "
                    f"{need - have} para {need}"
                )
        elif d["efectivas_aceptadas"] < meta:
            fails3.append(
                f"{cls}: {d['efectivas_aceptadas']} efectivas aceptadas, faltan "
                f"{meta - d['efectivas_aceptadas']} para la meta inicial de {meta}"
            )
        per_class_level[cls] = {
            "nivel": "C1" if fails2 else ("C2" if fails3 else "C3"),
            "incumple": fails2 + fails3,
        }
        c2_fail += fails2
        c3_fail += fails3
    if len(all_groups) < minimum:
        text = (
            f"solo {len(all_groups)} grupo(s) independiente(s) en total; se requieren "
            f"{minimum}"
        )
        c2_fail.insert(0, text)
        capture_fail.insert(0, text)
    if not dry["factible"] and not dry["faltantes_por_conjunto"]:
        c2_fail.append("diagnóstico en seco: no hay asignación válida")
    level = "C1" if c2_fail else ("C2" if c3_fail else "C3")
    plan = {}
    for cls in classes:
        d = details[cls]
        entry = {
            "sesiones_faltantes_hasta_C2": max(0, minimum - d["grupos_independientes"]),
        }
        if cls == NEGATIVE:
            entry.update(
                sesiones_faltantes_meta=max(0, negatives["sesiones_minimas"] - len(d["sesiones"])),
                fotos_faltantes_orientativas=max(0, negatives["meta_orientativa"] - d["efectivas_aceptadas"]),
                meta_orientativa=negatives["meta_orientativa"],
            )
        else:
            entry.update(
                fotos_faltantes_hasta_meta=max(0, meta - d["efectivas_aceptadas"]),
                fotos_faltantes_sin_contar_revision=max(0, meta - d["efectivas"]),
                meta_por_clase=meta,
            )
        plan[cls] = entry
    shapes = {}
    for cls in classes:
        items = [r for r in present if member(r) == cls]
        shape = cls.split("·")[0]
        bucket = shapes.setdefault(shape, {})
        for r in items:
            bucket[r["session"]] = bucket.get(r["session"], 0) + 1
    confusion = {}
    for shape, counts in shapes.items():
        total = sum(counts.values())
        if not total:
            confusion[shape] = {"sesiones": 0, "fraccion_sesion_principal": None,
                                "alerta": "sin imágenes"}
            continue
        main = max(counts, key=counts.get)
        fraction = counts[main] / total
        confusion[shape] = {
            "sesiones": len(counts), "sesion_principal": main,
            "fraccion_sesion_principal": round(fraction, 3),
            "alerta": (
                "depende de una sola sesión" if len(counts) == 1
                else "concentrada en una sesión" if fraction >= SHAPE_SESSION_DOMINANCE
                else None
            ),
        }
    single_shape_sessions = []
    by_session = {}
    for r in present:
        if member(r) is not None:
            by_session.setdefault(r["session"], set()).add(r["shape"])
    for session, found in sorted(by_session.items()):
        if len(found) == 1:
            single_shape_sessions.append(f"{session} contiene una sola forma ({next(iter(found))})")
    return {
        "definicion": profile,
        "clases": classes,
        "nivel": level,
        "nivel_nombre": LEVEL_NAMES[level],
        "captura_completa": not capture_fail,
        "provisional": uncertain,
        "incumple_C2": c2_fail,
        "incumple_C3": c3_fail,
        "nivel_por_clase": per_class_level,
        "matriz_cobertura": matrix,
        "efectivas": details,
        "division_en_seco": dry,
        "fuera_de_perfil": dict(sorted(out_of_profile.items())),
        "nota_fuera_de_perfil": (
            "No cuenta como brecha ni como exceso; jamás se propone eliminarlo."
        ),
        "confusion_forma_sesion": confusion,
        "sesiones_con_una_forma": single_shape_sessions,
        "plan_de_captura": plan,
        "nota": (
            "Metas definidas por el usuario como objetivos de captura; no son "
            "garantía de suficiencia estadística."
        ),
    }


def _state_key(state):
    return {"aceptada": "aceptadas", "sin_revisar": "sin_revisar",
            "rechazada": "rechazadas"}.get(state, INVALID_STATE)


# ---------------------------------------------------------------------------
# Salidas del inventario
# ---------------------------------------------------------------------------


def suspects_csv(suspects) -> bytes:
    """CSV UTF-8 con BOM, separador coma, columnas exactas (contrato con M0b)."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\r\n")
    writer.writerow(SUSPECT_COLUMNS)
    for s in suspects:
        writer.writerow([s[c] for c in SUSPECT_COLUMNS])
    return stream.getvalue().encode("utf-8-sig")


def contact_sheets(root, records, columns=8, thumb=120):
    """Hojas de contactos por sesión×forma: {nombre: bytes PNG}, índice CSV."""
    sheets, index = {}, [("hoja", "posicion", "original")]
    groups = {}
    for r in records:
        if r.get("decodable"):
            groups.setdefault((r["session"], r["shape"]), []).append(r)
    for (session, shape), items in sorted(groups.items()):
        rows = (len(items) + columns - 1) // columns
        canvas = np.full((rows * (thumb + 4) + 4, columns * (thumb + 4) + 4, 3), 245, np.uint8)
        name = f"{_slug(session)}__{_slug(shape)}.png"
        for i, r in enumerate(sorted(items, key=lambda x: x["original"])):
            try:
                image = decode_image(_read_bytes(Path(root) / r["original"]))
            except OSError:
                image = None
            if image is None:
                continue
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            image = image[:, :, :3]
            if image.dtype != np.uint8:
                image = cv2.convertScaleAbs(image, alpha=255.0 / max(1, int(image.max())))
            h, w = image.shape[:2]
            scale = min(thumb / w, thumb / h, 1.0)
            small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
            y = 4 + (i // columns) * (thumb + 4)
            x = 4 + (i % columns) * (thumb + 4)
            canvas[y : y + small.shape[0], x : x + small.shape[1]] = small
            cv2.putText(canvas, str(i + 1), (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(i + 1), (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1, cv2.LINE_AA)
            index.append((name, i + 1, r["original"]))
        ok, data = cv2.imencode(".png", canvas)
        if ok:
            sheets[name] = data.tobytes()
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\r\n").writerows(index)
    return sheets, stream.getvalue().encode("utf-8-sig")


def _slug(text):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text)) or "_"


def run_inventory(root_info, *, output=None, snapshot_path=None, compare_path=None,
                  profiles=None, selected=None, contacts=False, hide_paths=False,
                  use_git=True, progress=None, now=None) -> dict:
    """Ejecuta el inventario completo y escribe sus salidas FUERA del dataset."""
    root = root_info["path"]
    project = root_info["project_root"]
    say = progress or (lambda message: None)
    out = Path(output) if output else project / ".tools" / "inventarios" / f"inventario_{utc_stamp(now)}"
    _assert_outside(out, root)
    for extra in (snapshot_path,):
        if extra is not None:
            _assert_outside(extra, root)
    previous = load_snapshot(compare_path) if compare_path else None
    say("Instantánea inicial (SHA-256 de cada archivo de datos)…")
    tree = scan_tree(root)
    snap_a = snapshot(root, tree["files"], progress)
    say("Analizando originales, derivados y metadatos…")
    result = analyze(root, profiles=profiles, selected=selected, progress=progress,
                     use_git=use_git)
    report = result["report"]
    say("Instantánea final para detectar cambios concurrentes…")
    snap_b = snapshot(root, scan_tree(root)["files"], progress)
    stability = compare_snapshots(snap_a, snap_b)
    report["integridad"] = {
        "archivos_en_instantanea": len(snap_a["files"]),
        "errores_de_lectura": snap_a["errors"],
        "estable_durante_inventario": stability["identicas"],
    }
    if not stability["identicas"]:
        report["advertencias"].append(
            "El dataset cambió DURANTE el inventario (¿aplicación abierta?). "
            "Repita con la aplicación cerrada."
        )
        report["criticas"].extend(stability["criticas"])
    if previous is not None:
        comparison = compare_snapshots(previous, snap_a)
        report["integridad"]["comparacion"] = {
            k: comparison[k] for k in ("añadidos", "ausentes", "modificados", "solo_mtime")
        }
        report["integridad"]["comparacion"]["instantanea_anterior"] = display_path(
            compare_path, project, hide_paths
        )
        report["criticas"].extend(comparison["criticas"])
    report["raiz"].update(
        dataset=display_path(root, project, hide_paths),
        procedencia=root_info["origin"],
        advertencias_resolucion=root_info["warnings"],
    )
    for message in root_info["warnings"]:
        report["advertencias"].insert(0, message)
    snap_a["dataset_root"] = report["raiz"]["dataset"]
    _make_dir(out, root)
    files = {
        "inventario.json": json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        "inventario.md": render_markdown(report).encode("utf-8"),
        "instantanea.json": json.dumps(snap_a, ensure_ascii=False, indent=1).encode("utf-8"),
        "sospechosas.csv": suspects_csv(result["suspects"]),
    }
    for name, data in files.items():
        _write_exclusive(out / name, data, root)
    if snapshot_path is not None:
        _make_dir(Path(snapshot_path).parent, root)
        _write_exclusive(Path(snapshot_path), files["instantanea.json"], root)
    if contacts:
        sheets, index = contact_sheets(root, result["records"])
        folder = out / "contactos"
        _make_dir(folder, root)
        for name, data in sheets.items():
            _write_exclusive(folder / name, data, root)
        _write_exclusive(folder / "indice.csv", index, root)
    return {"output": out, "report": report, "suspects": result["suspects"],
            "snapshot": snap_a}


def _md_table(header, rows) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def render_markdown(report) -> str:
    """Resumen legible en español del informe JSON."""
    L = [
        "# Inventario del dataset (solo lectura)",
        "",
        f"> {report['procedencia']}",
        "",
        f"- Fecha UTC: {report['created_utc']}",
        f"- Herramienta: {report['tool']} {report['tool_version']} (schema {report['schema_version']})",
        f"- Raíz: `{report['raiz'].get('dataset', '?')}` (procedencia: {report['raiz'].get('procedencia', '?')})",
        f"- Consistencia transaccional: {report['estado_transaccional']['consistencia']}",
        "",
    ]
    if report["criticas"]:
        L += ["## ALERTAS CRÍTICAS", ""]
        L += [f"- **{c['tipo']}**: `{c['ruta']}` {c.get('detalle', '')}" for c in report["criticas"]]
        L.append("")
    if report["advertencias"]:
        L += ["## Advertencias", ""] + [f"- {w}" for w in report["advertencias"]] + [""]
    c = report["conteos"]
    L += ["## Conteos", "", f"Originales reales presentes: **{c['originales_reales']}**; "
          f"recortes del candidato: {c['recortes_candidato']}; derivados normalizados: "
          f"{c['derivados_normalizados']} (+{c['recortes_normalizados']} recortes); "
          f"negativos: {c['negativos']['total']}.", ""]
    sessions = sorted(c["por_sesion"])
    labels = sorted(c["por_forma_color"])
    L += _md_table(["clase"] + sessions + ["total"], [
        [lab] + [c["por_sesion"][s].get(lab, 0) for s in sessions] + [c["por_forma_color"][lab]]
        for lab in labels
    ])
    L += ["", "Revisión: " + ", ".join(f"{k}={v}" for k, v in c["por_revision"].items()), ""]
    if c["negativos"]["total"]:
        L += [f"Negativos por tipo: {c['negativos']['por_negative_kind']}; por color: "
              f"{c['negativos']['por_color']}", ""]
    h = report["coherencia"]
    L += ["## Coherencia disco ↔ metadatos", ""]
    L += [
        f"- Filas del manifiesto sin archivo: {len(h['filas_sin_archivo'])}",
        f"- Originales huérfanos (sin fila): {len(h['huerfanos_originales'])}",
        f"- Recortes huérfanos: {len(h['recortes_huerfanos'])}; registrados sin archivo: "
        f"{len(h['recortes_registrados_sin_archivo'])}",
        f"- Normalizados huérfanos: {len(h['normalizados_huerfanos'])}",
        f"- Ilegibles/corruptos: {len(h['ilegibles'])}",
        f"- Fuentes no reales (excluidas de positivos): {h['fuentes_no_reales'] or 'ninguna'}",
        f"- Dimensiones discrepantes: {len(h['dimensiones_discrepantes'])}",
        f"- Registros del sidecar sin fila: {len(h['sidecar_sin_fila_en_manifiesto'])}",
    ]
    found = [x for m in report["metadatos"].values() if isinstance(m, dict) for x in m.get("hallazgos", [])]
    L += [f"- Hallazgos en metadatos: {len(found)}", ""]
    L += ["## Calidad por clase (mín / mediana / máx)", ""]
    def fmt(s):
        return "—" if not s else f"{s['min']:.0f} / {s['mediana']:.1f} / {s['max']:.0f}"
    L += _md_table(["clase", "n", "brillo", "contraste", "nitidez", "candidato (ancho)",
                    "resolución ok", "brillo ok", "nitidez ok"], [
        [lab, q["imagenes"], fmt(q["brillo_medio"]), fmt(q["contraste"]),
         fmt(q["nitidez_laplaciano"]), fmt(q["candidato_ancho"]),
         q["superan_umbral"]["resolucion"], q["superan_umbral"]["brillo_en_rango"],
         q["superan_umbral"]["nitidez"]]
        for lab, q in report["calidad_por_clase"].items()
    ])
    il = report["iluminacion"]
    L += ["", "## Iluminación por sesión", "",
          f"Mediana global de brillo: {il['mediana_global_brillo']}; diferencia máxima "
          f"entre medianas de sesión: {il['diferencia_maxima_entre_sesiones']}.", ""]
    L += _md_table(["sesión", "n", "brillo", "razón vs global", "contraste (med.)",
                    "nitidez (med.)", "atípica"], [
        [s, v["imagenes"], fmt(v["brillo"]), v["razon_mediana_global"],
         v["contraste_mediana"], v["nitidez_mediana"], "sí" if v["atipica"] else "no"]
        for s, v in il["por_sesion"].items()
    ])
    L += ["", "Por forma:", ""]
    L += _md_table(["forma", "n", "brillo", "contraste (med.)", "nitidez (med.)"], [
        [s, v["imagenes"], fmt(v["brillo"]), v["contraste_mediana"], v["nitidez_mediana"]]
        for s, v in il["por_forma"].items()
    ])
    d = report["duplicados"]
    L += ["", "## Duplicados", "",
          f"- Pares exactos: {d['pares_exactos']}; similares (dHash ≤ {d['distancia_dhash']}): "
          f"{d['pares_similares']}",
          f"- Misma sesión (ráfagas): {d['pares_misma_sesion']}; entre sesiones: "
          f"{d['pares_entre_sesiones']}; grupos de ráfaga: {d['grupos_rafaga']}", ""]
    s = report["division_en_seco"]
    L += ["## Diagnóstico en seco de la división (no es la división)", "",
          f"- Sesiones independientes: {s['sesiones_independientes']}; grupos tras unir "
          f"duplicados: {len(s['grupos_tras_unir_duplicados'])}; requisito ≥ 3: "
          f"{'cumple' if s['requisito_tres_grupos'] else 'NO cumple'}",
          f"- Formas reales en train/validación/prueba: "
          f"{'factible' if s['formas_reales']['factible'] else 'NO factible'} "
          f"({s['formas_reales']['metodo']})",
          f"- split_sessions.json existente: {s['split_sessions_existente']}", ""]
    for name, p in report["perfiles"].items():
        L += [f"## Perfil `{name}` — nivel **{p['nivel']} {p['nivel_nombre']}**"
              + (" (provisional)" if p["provisional"] else ""), "", f"> {p['nota']}", ""]
        if p["incumple_C2"]:
            L += ["Condiciones incumplidas para C2:", ""] + [f"- {x}" for x in p["incumple_C2"]] + [""]
        if p["incumple_C3"]:
            L += ["Condiciones incumplidas para C3:", ""] + [f"- {x}" for x in p["incumple_C3"]] + [""]
        L += _md_table(["clase", "aceptadas", "sin revisar", "rechazadas", "sospechosas",
                        "crudas", "efectivas", "efectivas aceptadas", "sesiones", "grupos", "nivel"], [
            [cls, m["aceptadas"], m["sin_revisar"] + m[INVALID_STATE], m["rechazadas"],
             m["sospechosas"], p["efectivas"][cls]["crudas"], p["efectivas"][cls]["efectivas"],
             p["efectivas"][cls]["efectivas_aceptadas"], len(p["efectivas"][cls]["sesiones"]),
             p["efectivas"][cls]["grupos_independientes"], p["nivel_por_clase"][cls]["nivel"]]
            for cls, m in p["matriz_cobertura"].items()
        ])
        if p["fuera_de_perfil"]:
            L += ["", "Fuera de perfil (" + p["nota_fuera_de_perfil"] + "):", ""]
            L += [f"- {k}: {v['imagenes']} — {v['etiqueta']}" for k, v in p["fuera_de_perfil"].items()]
        L += ["", "Confusión forma ↔ sesión:", ""]
        L += [f"- {k}: {v['sesiones']} sesión(es), fracción en la principal "
              f"{v['fraccion_sesion_principal']}" + (f" — **{v['alerta']}**" if v["alerta"] else "")
              for k, v in p["confusion_forma_sesion"].items()]
        L += [f"- {x}" for x in p["sesiones_con_una_forma"]]
        L += ["", "Plan de captura derivado (informativo):", ""]
        for cls, e in p["plan_de_captura"].items():
            if cls == NEGATIVE:
                L.append(f"- {cls}: sesiones hasta C2 {e['sesiones_faltantes_hasta_C2']}; "
                         f"sesiones hasta la meta {e['sesiones_faltantes_meta']}; fotos "
                         f"orientativas faltantes {e['fotos_faltantes_orientativas']} "
                         f"(meta orientativa {e['meta_orientativa']})")
            else:
                L.append(f"- {cls}: sesiones hasta C2 {e['sesiones_faltantes_hasta_C2']}; "
                         f"fotos efectivas aceptadas faltantes {e['fotos_faltantes_hasta_meta']} "
                         f"(meta {e['meta_por_clase']}; sin contar revisión: "
                         f"{e['fotos_faltantes_sin_contar_revision']})")
        L.append("")
    sp = report["sospechosas"]
    L += ["## Sospechosas (sugerencias; nunca se aplican cambios)", "",
          f"Total filas: {sp['total']}; originales afectados: {sp['originales_afectados']}; "
          f"por razón: {sp['por_razon']}. Color dominante: {report['color_dominante']}.", ""]
    g = report["git"]
    L += ["## Git (solo lectura)", ""]
    if g["disponible"]:
        L += [f"- Originales versionados: {g['originales_versionados']}; modificados "
              f"respecto a HEAD: {g['originales_modificados_respecto_a_HEAD']}", ""]
    else:
        L += [f"- {g['advertencia']}", ""]
    integ = report.get("integridad", {})
    if integ:
        L += ["## Integridad", "",
              f"- Archivos en la instantánea: {integ['archivos_en_instantanea']}; estable "
              f"durante el inventario: {'sí' if integ['estable_durante_inventario'] else 'NO'}"]
        if "comparacion" in integ:
            cmpd = integ["comparacion"]
            L.append(f"- Comparación con {cmpd['instantanea_anterior']}: añadidos "
                     f"{len(cmpd['añadidos'])}, ausentes {len(cmpd['ausentes'])}, modificados "
                     f"{len(cmpd['modificados'])}, solo mtime {len(cmpd['solo_mtime'])}")
        L.append("")
    if report["alertas"]:
        L += ["## Alertas", ""] + [f"- {a}" for a in report["alertas"]] + [""]
    nr = report["raiz"]["elementos_no_reconocidos"]
    if nr:
        L += ["## Elementos no reconocidos en la raíz (no se tocan)", ""] + [f"- `{x}`" for x in nr] + [""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Respaldo y verificación
# ---------------------------------------------------------------------------

BACKUP_PREFIX = "dataset/"
BACKUP_MANIFEST = "BACKUP_MANIFEST.json"


class _BackupFailure(Exception):
    pass


def _listing(root) -> dict:
    """Pasada de hash del origen (sin código): {ruta: {size, mtime_ns, sha256}}."""
    snap = snapshot(root)
    if snap["errors"]:
        raise _BackupFailure(f"No se pudieron leer {len(snap['errors'])} archivo(s) del origen")
    return snap["files"]


def _companions(path: Path):
    text = str(path)
    return [Path(text), Path(text + ".partial"), Path(text + ".fallido"),
            Path(text + ".manifest.json")]


def _unique_zip(path: Path) -> Path:
    """Nunca reutiliza un nombre existente (ni sus compañeros .partial/.fallido)."""
    candidate, n = path, 0
    while any(_exists(p) for p in _companions(candidate)):
        n += 1
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
    return candidate


def _unique_failed(path: Path) -> Path:
    candidate, n = Path(str(path) + ".fallido"), 0
    while _exists(candidate):
        n += 1
        candidate = Path(f"{path}.fallido_{n}")
    return candidate


def check_private_destination(dest: Path, project_root: Path, confirmed=False) -> dict:
    """Exige que el respaldo quede en un lugar no publicable."""
    under_tools = is_inside(dest, Path(project_root) / ".tools")
    parent = dest.parent
    probe = parent
    while not os.path.isdir(_long(probe)) and probe.parent != probe:
        probe = probe.parent
    top = _git(["rev-parse", "--show-toplevel"], probe)
    if top is not None and top.returncode == 0:
        # Solo la carpeta destino inmediata: .tools/ vive dentro del repositorio
        # pero está ignorada; los compañeros se comprueban con check-ignore.
        tracked = git_tracked_inside(parent) if os.path.isdir(_long(parent)) else False
        if tracked:
            raise UnsafeDestination(
                f"Destino rechazado: {parent} contiene archivos versionados en Git."
            )
        for item in _companions(dest):
            ignored = git_ignored(item, probe)
            if ignored is False:
                raise UnsafeDestination(
                    f"Destino rechazado: {item.name} no está ignorado por Git y podría "
                    "publicarse. Use .tools/backups/ (ignorado)."
                )
        return {"metodo": "git check-ignore", "bajo_tools": under_tools}
    if not (under_tools or confirmed):
        raise UnsafeDestination(
            "Sin Git para comprobar el destino: use <project-root>/.tools/backups/ o "
            "pase --confirmo-destino-privado."
        )
    return {"metodo": "bajo .tools" if under_tools else "confirmado por el usuario",
            "bajo_tools": under_tools}


def _zip_date(mtime_ns):
    stamp = datetime.fromtimestamp(mtime_ns / 1e9)
    if stamp.year < 1980:
        return (1980, 1, 1, 0, 0, 0)
    return stamp.timetuple()[:6]


def _kind_counts(files) -> dict:
    return _counter(classify(rel) for rel in files)


def backup(root_info, destination=None, *, confirmed=False, now=None, on_file=None,
           progress=None, hide_paths=False) -> dict:
    """Respaldo ZIP exclusivo, verificado por hash y con detección de cambios."""
    root = root_info["path"]
    project = root_info["project_root"]
    say = progress or (lambda message: None)
    stamp = utc_stamp(now)
    default_name = f"dataset_{stamp}.zip"
    if destination is None:
        dest = project / ".tools" / "backups" / default_name
    else:
        dest = Path(os.path.abspath(str(destination)))
        if os.path.isdir(_long(dest)) or str(destination).endswith(("/", "\\")):
            dest = dest / default_name
    _assert_outside(dest, root)
    dest = _unique_zip(dest)
    # Primero se comprueba que el destino no sea publicable; solo después se crean
    # carpetas (un destino rechazado no deja rastro).
    privacy = check_private_destination(dest, project, confirmed)
    _make_dir(dest.parent, root)
    partial = Path(str(dest) + ".partial")
    say("Pasada A: hash del origen…")
    pass_a = _listing(root)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": display_path(root, project, hide_paths),
        "dataset_root_absoluta": None if hide_paths else str(root),
        "procedencia_ruta": root_info["origin"],
        "prefijo": BACKUP_PREFIX,
        "recuentos": _kind_counts(pass_a),
        "files": [dict(path=rel, **pass_a[rel]) for rel in sorted(pass_a)],
        "aviso": "Respaldo privado: no publicar ni añadir a Git.",
    }
    result = {"estado": "fallido", "destino": dest, "archivos": len(pass_a),
              "privacidad": privacy}
    try:
        say(f"Escribiendo {partial.name}…")
        with _open_exclusive(partial, root) as raw:
            with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED,
                                 allowZip64=True) as archive:
                for index, rel in enumerate(sorted(pass_a), 1):
                    info = zipfile.ZipInfo(BACKUP_PREFIX + rel, _zip_date(pass_a[rel]["mtime_ns"]))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    digest, size = hashlib.sha256(), 0
                    with open(_long(root / rel), "rb") as source, archive.open(
                        info, "w", force_zip64=True
                    ) as target:
                        for chunk in iter(lambda: source.read(1 << 20), b""):
                            digest.update(chunk)
                            size += len(chunk)
                            target.write(chunk)
                    if digest.hexdigest() != pass_a[rel]["sha256"] or size != pass_a[rel]["size"]:
                        raise _BackupFailure(f"El origen cambió durante la copia: {rel}")
                    if on_file:
                        on_file(rel)
                    if index % 500 == 0:
                        say(f"  copiados {index}/{len(pass_a)}")
                archive.writestr(
                    BACKUP_MANIFEST,
                    json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8"),
                )
            raw.flush()
            os.fsync(raw.fileno())
        say("Releyendo el ZIP y comparando hashes…")
        check = verify_zip(partial)
        if not check["ok"]:
            raise _BackupFailure("La relectura del ZIP no coincide: " + "; ".join(check["problemas"][:5]))
        say("Pasada B: hash del origen tras la copia…")
        pass_b = _listing(root)
        if pass_b != pass_a:
            changes = compare_snapshots({"files": pass_a}, {"files": pass_b})
            raise _BackupFailure(
                "El origen cambió durante el respaldo (¿aplicación abierta?): "
                f"añadidos {len(changes['añadidos'])}, ausentes {len(changes['ausentes'])}, "
                f"modificados {len(changes['modificados'])}, solo mtime {len(changes['solo_mtime'])}"
            )
        _rename_outside(partial, dest, root)
        size, zip_sha = _hash_file(dest)
        external = dict(manifest, zip=dest.name, zip_size=size, zip_sha256=zip_sha)
        _write_exclusive(Path(str(dest) + ".manifest.json"),
                         json.dumps(external, ensure_ascii=False, indent=1).encode("utf-8"), root)
        result.update(estado="correcto", zip_sha256=zip_sha, zip_size=size,
                      manifiesto_externo=Path(str(dest) + ".manifest.json"))
        return result
    except BaseException as error:
        result["causa"] = (
            "interrumpido por el usuario (Ctrl+C)" if isinstance(error, KeyboardInterrupt)
            else str(error) or type(error).__name__
        )
        if _exists(partial):
            failed = _unique_failed(dest)
            _rename_outside(partial, failed, root)
            result["conservado_como"] = failed
        if isinstance(error, (_BackupFailure, OSError, zipfile.BadZipFile)):
            return result
        raise


def _read_manifest_from(archive):
    try:
        data = json.loads(archive.read(BACKUP_MANIFEST).decode("utf-8"))
    except KeyError:
        return None, "falta BACKUP_MANIFEST.json"
    except (ValueError, zipfile.BadZipFile) as error:
        return None, f"BACKUP_MANIFEST.json ilegible: {error}"
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        return None, "BACKUP_MANIFEST.json sin lista de archivos"
    return data, None


def verify_zip(zip_path) -> dict:
    """Relee el ZIP y comprueba CRC y SHA-256 contra el manifiesto interno."""
    problems, missing, extra, bad = [], [], [], []
    manifest = None
    try:
        with open(_long(zip_path), "rb") as raw, zipfile.ZipFile(raw) as archive:
            manifest, error = _read_manifest_from(archive)
            if error:
                return {"ok": False, "problemas": [error], "faltantes": [], "sobrantes": [],
                        "alterados": [], "manifest": None}
            names = set(archive.namelist())
            expected = {}
            for item in manifest["files"]:
                expected[manifest.get("prefijo", BACKUP_PREFIX) + item["path"]] = item
            for arc, item in sorted(expected.items()):
                if arc not in names:
                    missing.append(item["path"])
                    continue
                digest, size = hashlib.sha256(), 0
                try:
                    with archive.open(arc) as stream:
                        for chunk in iter(lambda: stream.read(1 << 20), b""):
                            digest.update(chunk)
                            size += len(chunk)
                except (zipfile.BadZipFile, OSError) as error:
                    bad.append({"ruta": item["path"], "motivo": f"CRC/lectura: {error}"})
                    continue
                if digest.hexdigest() != item.get("sha256") or size != item.get("size"):
                    bad.append({"ruta": item["path"], "motivo": "SHA-256 o tamaño distinto"})
            for arc in sorted(names - set(expected) - {BACKUP_MANIFEST}):
                extra.append(arc)
    except (OSError, zipfile.BadZipFile) as error:
        return {"ok": False, "problemas": [f"ZIP ilegible: {error}"], "faltantes": [],
                "sobrantes": [], "alterados": [], "manifest": None}
    problems += [f"falta {m}" for m in missing]
    problems += [f"alterado {b['ruta']} ({b['motivo']})" for b in bad]
    problems += [f"sobrante {e}" for e in extra]
    return {"ok": not problems, "problemas": problems, "faltantes": missing,
            "sobrantes": extra, "alterados": bad, "manifest": manifest}


def verify_backup(zip_path, root_info=None) -> dict:
    """verify: integridad del ZIP y, opcionalmente, comparación con el dataset vivo."""
    zip_path = Path(zip_path)
    if not os.path.isfile(_long(zip_path)):
        raise InventoryError(f"No existe el respaldo: {zip_path}")
    result = verify_zip(zip_path)
    result["criticas"] = []
    external = Path(str(zip_path) + ".manifest.json")
    if _exists(external):
        try:
            data = json.loads(_read_bytes(external).decode("utf-8"))
            size, digest = _hash_file(zip_path)
            result["manifiesto_externo"] = {
                "coincide_zip": data.get("zip_sha256") == digest and data.get("zip_size") == size,
            }
            if not result["manifiesto_externo"]["coincide_zip"]:
                result["ok"] = False
                result["problemas"].append("el ZIP no coincide con su manifiesto externo")
        except (OSError, ValueError) as error:
            result["manifiesto_externo"] = {"error": str(error)}
    else:
        result["manifiesto_externo"] = {"existe": False}
    if root_info is not None and result["manifest"] is not None:
        live = snapshot(root_info["path"])
        saved = {"files": {i["path"]: i for i in result["manifest"]["files"]}}
        comparison = compare_snapshots(saved, live)
        result["contra_vivo"] = {k: comparison[k] for k in
                                 ("añadidos", "ausentes", "modificados", "solo_mtime")}
        result["criticas"] = comparison["criticas"]
    manifest = result.pop("manifest", None)
    result["archivos_en_manifiesto"] = len(manifest["files"]) if manifest else 0
    result["creado_utc"] = manifest.get("created_utc") if manifest else None
    return result
