"""Empaquetador reproducible del ZIP final del proyecto Robot Inteligente 4WD.

Construye ``RobotInteligente4WD.zip`` con la estructura exacta exigida por la
rúbrica oficial del curso, en modo estrictamente de solo lectura sobre el
código, el dataset y los modelos.

Características principales:
- Toma los archivos de código únicamente desde Git (``git ls-files``).
- Separa ``--code-root``, ``--dataset-root`` y ``--modelo-dir`` (con
  ``--data-root`` como atajo opcional que deriva dataset y modelo).
- Usa un mapa editable (``entrega/mapa_entrega.json``) tolerando archivos
  opcionales ausentes con advertencia.
- Verifica que ``01_Heuristica``..``04_Logica_Difusa`` sean copias idénticas
  (SHA-256) de sus homólogos en ``05_Integracion_del_Sistema``.
- Aplica seguridad a prueba de fallos (fail-closed): excluye archivos privados,
  sanea credenciales/SSID en copias del firmware (sin tocar el repositorio),
  comprueba ``config.example.json`` y escanea texto antes y después de
  comprimir sin imprimir jamás valores de secretos.
- Reabre el ZIP para validar integridad (``testzip``), estructura exacta de
  rúbrica, compilación de todos los ``.py`` (``py_compile``), enlaces del
  ``README.txt`` y determinismo (marcas de tiempo fijas y orden estable).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

# Marca de tiempo determinista para todas las entradas del ZIP (año >= 1980).
FIXED_ZIP_TIME = (2026, 12, 3, 0, 0, 0)

RUBRIC_TOP_DIRS = (
    "01_Documentacion",
    "02_Diagramas_y_Esquematicos",
    "03_Codigos_Fuente",
    "04_Dataset_y_Modelo_Entrenado",
    "05_Evidencias",
    "06_Presentacion",
)

RUBRIC_CODE_SUBDIRS = (
    "01_Heuristica",
    "02_Procesamiento_de_Imagenes",
    "03_Redes_Neuronales",
    "04_Logica_Difusa",
    "05_Integracion_del_Sistema",
)

ALWAYS_EXCLUDED_NAMES = {
    "config.local.json",
    "autonomy.local.json",
    "autonomy.local.p0.json",
    "vision_profiles.local.json",
    "ui.local.json",
    "secrets.h",
    "arduino_secrets.h",
}

ALWAYS_EXCLUDED_PARTS = {
    ".venv",
    ".venv-train",
    ".runtime",
    ".tools",
    "logs",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "referencias_locales",
    "_cache_recortes",
}

ALWAYS_EXCLUDED_SUFFIXES = {
    ".zip",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".bin",
    ".elf",
    ".pyc",
}

TEXT_EXTENSIONS = {
    ".py",
    ".json",
    ".jsonl",
    ".txt",
    ".md",
    ".csv",
    ".ino",
    ".h",
    ".hpp",
    ".c",
    ".cpp",
    ".bat",
    ".ps1",
    ".sh",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
    ".ipynb",
    ".svg",
    ".html",
    ".xml",
    ".log",
}

_PLACEHOLDER_USERS = {
    "<usuario>",
    "<nombre>",
    "<user>",
    "usuario",
    "user",
    "tu_usuario",
    "tu-usuario",
    "nombre",
    "...",
}

_PLACEHOLDER_MARKERS = ("<<", ">>", "<clave", "<api", "<token", "<pass", "<ssid", "{")

# Patrones de detección de secretos (nunca se imprimen los valores capturados).
_RE_API_KEY_JSON = re.compile(
    r"""["']api_?key["']\s*[:=]\s*["']([^"'\r\n]{8,})["']""",
    re.IGNORECASE,
)
_RE_X_ROBOT_KEY = re.compile(
    r"""X-Robot-Key["']?\s*[:=]\s*["']?([^\s"',;}\)\]]{8,})""",
    re.IGNORECASE,
)
_RE_AUTH_HEADER = re.compile(
    r"""Authorization\s*:\s*(?:Bearer|Basic)\s+([^\s"'\r\n]{8,})""",
    re.IGNORECASE,
)
_RE_URL_CREDS = re.compile(
    r"""https?://([^/\s:@"'<>]+):([^/\s:@"'<>]+)@[^\s"'<>]+""",
    re.IGNORECASE,
)
_RE_WIN_USER_PATH = re.compile(
    r"""[A-Za-z]:[\\/]+Users[\\/]+([^\\/\s"'<>|`,;]+)""",
    re.IGNORECASE,
)
_RE_INO_CRED_CONST = re.compile(
    r"""(const\s+char\s*\*\s*(\w*(?:SSID|PASSWORD|PASSWD|API_KEY|SECRET|TOKEN)\w*)\s*=\s*")([^"\r\n]+)(")""",
    re.IGNORECASE,
)
_RE_INO_CRED_DEFINE = re.compile(
    r"""(#define\s+(\w*(?:SSID|PASSWORD|PASSWD|API_KEY|SECRET|TOKEN)\w*)\s+")([^"\r\n]+)(")""",
    re.IGNORECASE,
)
_RE_GENERIC_SECRET_JSON = re.compile(
    r"""["'](wifi_?password|camera_?password|diag_?password|ota_?password|secret_?key|access_?token)["']\s*[:=]\s*["']([^"'\r\n]{6,})["']""",
    re.IGNORECASE,
)


class DeliveryError(RuntimeError):
    """Error fatal durante la construcción o verificación de la entrega."""


class SecurityRejectionError(DeliveryError):
    """El escáner de seguridad encontró secretos o rutas prohibidas."""

    def __init__(self, findings: list[dict], rejected_path: Path | None = None):
        self.findings = findings
        self.rejected_path = rejected_path
        super().__init__(
            f"Entrega rechazada por seguridad: {len(findings)} hallazgo(s) detectado(s)."
        )


@dataclass
class ZipEntry:
    arcname: str
    data: bytes
    rubric_folder: str
    provenance: str  # git | dataset | modelo | aporte | generado
    source_rel: str = ""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    @property
    def size(self) -> int:
        return len(self.data)


@dataclass
class BuildResult:
    zip_path: Path
    zip_sha256: str
    report_path: Path
    total_files: int
    total_bytes: int
    per_folder_bytes: dict[str, int]
    per_folder_files: dict[str, int]
    warnings: list[str]
    missing_extras: list[str]
    firmware_sanitized: list[dict]
    security_findings: list[dict]
    dataset_counts: dict
    entries_manifest: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utilidades de rutas, patrones y exclusiones
# ---------------------------------------------------------------------------


def norm_rel(path: str | Path) -> str:
    return str(path).replace("\\", "/").lstrip("./")


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convierte un patrón estilo glob (con ``**``) en expresión regular."""
    pat = norm_rel(pattern)
    out = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def match_pattern(rel_path: str, pattern: str) -> bool:
    return bool(glob_to_regex(pattern).match(norm_rel(rel_path)))


def is_excluded_path(rel_path: str, extra_patterns: list[str] | tuple[str, ...] = ()) -> bool:
    """Comprueba si una ruta relativa está prohibida por política de seguridad."""
    rel = norm_rel(rel_path)
    parts = [p for p in rel.split("/") if p]
    if not parts:
        return True
    name = parts[-1]
    lower_name = name.lower()

    if any(p in ALWAYS_EXCLUDED_PARTS for p in parts):
        return True
    if any(p.startswith(".venv") for p in parts):
        return True
    if any("-explo-" in p.lower() for p in parts):
        return True
    if lower_name in ALWAYS_EXCLUDED_NAMES:
        return True
    if ".local." in lower_name:
        return True
    if lower_name.startswith("autonomy.local."):
        return True
    if lower_name.startswith(".env") and lower_name not in (".env.example", ".env.template"):
        return True
    if Path(lower_name).suffix in ALWAYS_EXCLUDED_SUFFIXES:
        return True
    for pat in extra_patterns:
        if match_pattern(rel, pat):
            return True
    return False


def _is_placeholder(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    if v.startswith("<") and v.endswith(">"):
        return True
    if any(tok in v for tok in _PLACEHOLDER_MARKERS):
        return True
    if v.lower() in ("none", "null", "true", "false", "api_key", "self.api_key", "x-robot-key"):
        return True
    return False


# ---------------------------------------------------------------------------
# Escáner de seguridad y saneamiento de firmware
# ---------------------------------------------------------------------------


def sanitize_firmware_source(text: str, rel_path: str) -> tuple[str, list[dict]]:
    """Reemplaza valores no vacíos de SSID/password/API_KEY en copias .ino.

    No modifica el repositorio en disco; devuelve el texto saneado y la lista
    de sustituciones (solo archivo, línea y nombre de variable, nunca el valor).
    """
    sanitized_lines: list[str] = []
    changes: list[dict] = []

    for lineno, line in enumerate(text.splitlines(keepends=True), 1):
        new_line = line
        for regex in (_RE_INO_CRED_CONST, _RE_INO_CRED_DEFINE):
            def _repl(match: re.Match[str]) -> str:
                prefix, var_name, val, suffix = match.groups()
                if val.startswith("<<PON_AQUI_TU_") and val.endswith(">>"):
                    return match.group(0)
                changes.append(
                    {
                        "file": rel_path,
                        "line": lineno,
                        "variable": var_name,
                        "type": "firmware_credencial_o_ssid_saneado",
                    }
                )
                return f"{prefix}<<PON_AQUI_TU_{var_name.upper()}>>{suffix}"

            new_line = regex.sub(_repl, new_line)
        sanitized_lines.append(new_line)

    return "".join(sanitized_lines), changes


def scan_text_for_secrets(
    text: str,
    rel_path: str,
    known_secrets: set[bytes] | None = None,
) -> list[dict]:
    """Escanea texto en busca de secretos, credenciales y rutas de usuario.

    Nunca incluye el valor encontrado en el resultado: solo archivo, línea y tipo.
    """
    findings: list[dict] = []
    suffix = Path(rel_path).suffix.lower()
    is_firmware = suffix in (".ino", ".h", ".hpp", ".c", ".cpp")

    for lineno, line in enumerate(text.splitlines(), 1):
        for m in _RE_API_KEY_JSON.finditer(line):
            val = m.group(1)
            if not _is_placeholder(val):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "api_key_no_vacia"}
                )

        for m in _RE_X_ROBOT_KEY.finditer(line):
            val = m.group(1)
            if not _is_placeholder(val) and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", val):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "cabecera_x_robot_key"}
                )

        for m in _RE_AUTH_HEADER.finditer(line):
            val = m.group(1)
            if not _is_placeholder(val):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "cabecera_authorization"}
                )

        for m in _RE_URL_CREDS.finditer(line):
            u, p = m.group(1).lower(), m.group(2).lower()
            is_test_file = "/tests/" in f"/{norm_rel(rel_path)}"
            if is_test_file and (u, p) == ("user", "pass"):
                continue
            findings.append(
                {"file": rel_path, "line": lineno, "type": "url_con_credenciales"}
            )

        for m in _RE_WIN_USER_PATH.finditer(line):
            user = m.group(1).strip().lower()
            if user not in _PLACEHOLDER_USERS and not user.startswith("<"):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "ruta_usuario_windows"}
                )

        for m in _RE_GENERIC_SECRET_JSON.finditer(line):
            val = m.group(2)
            if not _is_placeholder(val):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "secreto_o_password_no_vacio"}
                )

        if is_firmware:
            for regex in (_RE_INO_CRED_CONST, _RE_INO_CRED_DEFINE):
                for m in regex.finditer(line):
                    val = m.group(3)
                    if not (val.startswith("<<PON_AQUI_TU_") and val.endswith(">>")):
                        findings.append(
                            {
                                "file": rel_path,
                                "line": lineno,
                                "type": "firmware_ssid_o_credencial",
                            }
                        )

        if known_secrets:
            raw_line = line.encode("utf-8", errors="ignore")
            if any(sec in raw_line for sec in known_secrets):
                findings.append(
                    {"file": rel_path, "line": lineno, "type": "credencial_local_conocida"}
                )

    return findings


def scan_bytes_for_secrets(
    data: bytes,
    rel_path: str,
    known_secrets: set[bytes] | None = None,
) -> list[dict]:
    """Escanea bytes si el archivo es textual (por extensión o ausencia de NUL)."""
    suffix = Path(rel_path).suffix.lower()
    if suffix not in TEXT_EXTENSIONS:
        if b"\x00" in data[:4096]:
            return []
        if suffix in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".onnx", ".keras", ".h5", ".npz", ".pdf", ".pptx", ".docx", ".xlsx"):
            return []
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("latin-1")
        except UnicodeDecodeError:
            return []
    return scan_text_for_secrets(text, rel_path, known_secrets=known_secrets)


def load_audit_publication_module(code_root: Path):
    """Carga ``scripts/audit_publication.py`` sin modificarlo, si existe."""
    audit_path = code_root / "scripts" / "audit_publication.py"
    if not audit_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_audit_publication_dyn", audit_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_config_example(code_root: Path) -> None:
    """Verifica que ``config.example.json`` tenga ``api_key`` vacía."""
    cfg_path = code_root / "config.example.json"
    if not cfg_path.is_file():
        raise DeliveryError("No se encontró config.example.json en --code-root.")
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise DeliveryError(f"config.example.json ilegible: {exc}") from exc
    api_key = data.get("api_key", "")
    if isinstance(api_key, str) and api_key.strip() != "":
        raise SecurityRejectionError(
            [{"file": "config.example.json", "line": 1, "type": "config_example_api_key_no_vacia"}]
        )


# ---------------------------------------------------------------------------
# Git y lectura de dataset / modelos (estrictamente solo lectura)
# ---------------------------------------------------------------------------


def git_ls_files(code_root: Path) -> list[str]:
    """Devuelve únicamente los archivos versionados en Git del repositorio."""
    try:
        check = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=code_root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DeliveryError("No se encontró el ejecutable 'git' en PATH.") from exc
    if check.returncode != 0 or check.stdout.strip().lower() != "true":
        raise DeliveryError(f"--code-root no es un repositorio Git válido: {code_root}")

    res = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=code_root,
        capture_output=True,
        check=True,
    )
    raw = res.stdout.decode("utf-8")
    files = sorted(norm_rel(f) for f in raw.split("\0") if f)
    return files


def resolve_map_patterns(
    tracked_files: list[str],
    patterns: list[str],
    exclude_patterns: list[str],
    warnings: list[str],
    section_label: str,
) -> list[str]:
    """Resuelve patrones del mapa sobre ``tracked_files``, tolerando ausentes."""
    matched: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        pat_hits = [
            f
            for f in tracked_files
            if match_pattern(f, pat) and not is_excluded_path(f, exclude_patterns)
        ]
        if not pat_hits:
            warnings.append(
                f"[{section_label}] Patrón sin archivos en el repositorio (omitido): {pat}"
            )
            continue
        for f in pat_hits:
            if f not in seen:
                seen.add(f)
                matched.append(f)
    return sorted(matched)


def _import_effective_records(code_root: Path):
    """Importa ``dataset.labels.effective_records`` sin contaminar ``sys.modules``."""
    tool_root = str(Path(__file__).resolve().parents[1])
    if tool_root not in sys.path:
        sys.path.insert(0, tool_root)
    try:
        from dataset.labels import effective_records

        return effective_records
    except ImportError:
        root_str = str(code_root.resolve())
        inserted = False
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            inserted = True
        try:
            from dataset.labels import effective_records

            return effective_records
        finally:
            if inserted and root_str in sys.path:
                sys.path.remove(root_str)


def _load_split_map(dataset_root: Path) -> tuple[dict[str, str], dict[str, str], str]:
    """Lee ``metadata/split_sessions.json`` en solo lectura si existe.

    Devuelve ``(by_image, by_session, status_note)``. No falla si falta o está
    desactualizado respecto a sesiones nuevas.
    """
    path = dataset_root / "metadata" / "split_sessions.json"
    if not path.is_file():
        return {}, {}, "no existe metadata/split_sessions.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return {}, {}, f"metadata/split_sessions.json ilegible ({exc})"
    if not isinstance(data, dict):
        return {}, {}, "metadata/split_sessions.json no es un objeto JSON"

    by_image: dict[str, str] = {}
    for item in data.get("items") or []:
        if isinstance(item, dict):
            img = item.get("image") or item.get("original")
            sub = item.get("subset") or item.get("conjunto")
            if isinstance(img, str) and isinstance(sub, str):
                by_image[norm_rel(img)] = sub

    by_session: dict[str, str] = {}
    sessions = data.get("sessions")
    if isinstance(sessions, dict):
        for sess, sub in sessions.items():
            if isinstance(sess, str) and isinstance(sub, str):
                by_session[sess] = sub

    mode = data.get("mode", data.get("modo", "desconocido"))
    ready = data.get("training_ready")
    note = f"presente (modo={mode}, training_ready={ready})"
    return by_image, by_session, note


def collect_dataset_entries(
    code_root: Path,
    dataset_root: Path,
    exclude_patterns: list[str],
    warnings: list[str],
) -> tuple[list[ZipEntry], dict]:
    """Recolecta originales aceptados ``camara_real``, CSV efectivo y README_DATASET."""
    if not dataset_root.is_dir():
        raise DeliveryError(f"--dataset-root no existe o no es directorio: {dataset_root}")

    effective_records = _import_effective_records(code_root)
    records = effective_records(dataset_root)
    by_image, by_session, split_note = _load_split_map(dataset_root)

    accepted = [
        r
        for r in records
        if r.get("source") == "camara_real" and r.get("review_state") == "aceptada"
    ]
    accepted.sort(key=lambda r: (str(r.get("session") or ""), norm_rel(r.get("original") or "")))

    entries: list[ZipEntry] = []
    used_arcnames: set[str] = set()
    csv_rows: list[dict[str, str]] = []
    by_combo: Counter[str] = Counter()
    by_session_count: Counter[str] = Counter()
    unmapped_sessions: set[str] = set()
    missing_files = 0

    for rec in accepted:
        orig_rel = norm_rel(rec["original"])
        src_path = dataset_root / Path(orig_rel)
        if not src_path.is_file():
            missing_files += 1
            warnings.append(f"[04_Dataset] Original aceptado no encontrado en disco: {orig_rel}")
            continue

        shape = str(rec.get("shape") or "desconocida")
        color = str(rec.get("color") or "sin_color")
        session = str(rec.get("session") or "sin_sesion")
        neg_kind = str(rec.get("negative_kind") or "").strip()

        if shape == "no_objetivo":
            sub_dir = f"dataset_originales/no_objetivo/{neg_kind or color or 'otros'}"
            combo_key = f"no_objetivo/{neg_kind or color}"
        else:
            sub_dir = f"dataset_originales/forma_color/{shape}_{color}"
            combo_key = f"{shape}_{color}"

        base_name = f"{session}__{src_path.name}"
        rel_in_04 = f"{sub_dir}/{base_name}"
        arcname = f"04_Dataset_y_Modelo_Entrenado/{rel_in_04}"
        if arcname in used_arcnames:
            digest8 = hashlib.sha256(orig_rel.encode("utf-8")).hexdigest()[:8]
            rel_in_04 = f"{sub_dir}/{session}__{src_path.stem}_{digest8}{src_path.suffix}"
            arcname = f"04_Dataset_y_Modelo_Entrenado/{rel_in_04}"
        used_arcnames.add(arcname)

        data = src_path.read_bytes()
        entries.append(
            ZipEntry(
                arcname=arcname,
                data=data,
                rubric_folder="04_Dataset_y_Modelo_Entrenado",
                provenance="dataset",
                source_rel=orig_rel,
            )
        )

        subset = by_image.get(orig_rel) or by_session.get(session) or ""
        if not subset:
            unmapped_sessions.add(session)

        csv_rows.append(
            {
                "forma": shape,
                "color": color,
                "sesion": session,
                "subconjunto_division": subset,
                "ruta": rel_in_04,
            }
        )
        by_combo[combo_key] += 1
        by_session_count[session] += 1

    # Generar etiquetas_efectivas.csv
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf,
        fieldnames=["forma", "color", "sesion", "subconjunto_division", "ruta"],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(csv_rows)
    entries.append(
        ZipEntry(
            arcname="04_Dataset_y_Modelo_Entrenado/etiquetas_efectivas.csv",
            data=buf.getvalue().encode("utf-8"),
            rubric_folder="04_Dataset_y_Modelo_Entrenado",
            provenance="generado",
        )
    )

    # Generar README_DATASET.txt
    readme_lines = [
        "DATASET DE ORIGINALES ACEPTADOS — ROBOT INTELIGENTE 4WD",
        "=======================================================",
        "",
        "1. Criterio de inclusión y trazabilidad",
        "- Fuente única: dataset.labels.effective_records (lectura pura, sin modificar originales).",
        "- Filtro aplicado: source == 'camara_real' y review_state == 'aceptada'.",
        "- Excluidos: imágenes rechazadas, sin revisar, recortes derivados y cachés.",
        f"- Total de fotografías originales incluidas: {len(csv_rows)}",
        f"- Archivos aceptados ausentes en disco: {missing_files}",
        "",
        "2. Composición por combinación (forma / color)",
    ]
    if by_combo:
        for combo, count in sorted(by_combo.items()):
            readme_lines.append(f"  - {combo}: {count}")
    else:
        readme_lines.append("  - (sin registros aceptados)")

    readme_lines += [
        "",
        "3. Composición por sesión",
    ]
    if by_session_count:
        for sess, count in sorted(by_session_count.items()):
            readme_lines.append(f"  - {sess}: {count}")
    else:
        readme_lines.append("  - (sin sesiones)")

    readme_lines += [
        "",
        "4. División de datos y estado de sesiones de prueba",
        f"- Estado de metadata/split_sessions.json: {split_note}.",
        "- La sesión 11 (sesion_11) corresponde a la prueba externa: nunca entrenó el modelo de validación.",
        "- La sesión 10 (sesion_10) quedó consumida como prueba en la evaluación de M2d (ver docs/CNN_FORMA_COLOR.md).",
    ]
    if unmapped_sessions:
        readme_lines.append(
            "- Sesiones sin asignación en split_sessions.json (columna 'subconjunto_division' "
            f"dejada vacía en etiquetas_efectivas.csv): {', '.join(sorted(unmapped_sessions))}."
        )
        warnings.append(
            "[04_Dataset] split_sessions.json no cubre todas las sesiones "
            f"({', '.join(sorted(unmapped_sessions))}); columna 'subconjunto_division' vacía."
        )

    readme_lines += [
        "",
        "5. Limitaciones conocidas del dataset y del modelo",
        "- La clasificación de forma con la CNN es todavía débil; consulte las cifras exactas en",
        "  01_Documentacion/docs/CNN_FORMA_COLOR.md y en el informe incluido en 04_Dataset_y_Modelo_Entrenado/modelo/.",
        "- Las clases azul y verde cuentan con menos muestras y no disponen de prueba externa independiente.",
        "- La evidencia de entrenamiento con datos reales no equivale a validación en vídeo en vivo ni en robot físico.",
        "",
    ]
    entries.append(
        ZipEntry(
            arcname="04_Dataset_y_Modelo_Entrenado/README_DATASET.txt",
            data="\n".join(readme_lines).encode("utf-8"),
            rubric_folder="04_Dataset_y_Modelo_Entrenado",
            provenance="generado",
        )
    )

    counts = {
        "total_aceptadas": len(csv_rows),
        "ausentes_en_disco": missing_files,
        "por_combinacion": dict(sorted(by_combo.items())),
        "por_sesion": dict(sorted(by_session_count.items())),
        "sesiones_sin_division": sorted(unmapped_sessions),
    }
    return entries, counts


def collect_model_entries(
    modelo_dir: Path,
    exclude_patterns: list[str],
) -> list[ZipEntry]:
    """Recolecta archivos del modelo y exige presencia de ``.keras`` y ``.h5``."""
    if not modelo_dir.is_dir():
        raise DeliveryError(
            f"--modelo-dir no existe o no es un directorio: {modelo_dir}. "
            "La rúbrica exige incluir el modelo entrenado (.keras y .h5)."
        )

    model_files: list[Path] = []
    for path in sorted(modelo_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = norm_rel(path.relative_to(modelo_dir))
        if is_excluded_path(rel, exclude_patterns):
            continue
        model_files.append(path)

    has_keras = any(p.suffix.lower() == ".keras" for p in model_files)
    has_h5 = any(p.suffix.lower() == ".h5" for p in model_files)
    if not has_keras or not has_h5:
        missing = []
        if not has_keras:
            missing.append(".keras")
        if not has_h5:
            missing.append(".h5")
        raise DeliveryError(
            f"Faltan archivos obligatorios del modelo en {modelo_dir}: {', '.join(missing)}. "
            "La rúbrica exige incluir tanto el archivo .keras como el archivo de pesos .h5."
        )

    entries: list[ZipEntry] = []
    for path in model_files:
        rel = norm_rel(path.relative_to(modelo_dir))
        entries.append(
            ZipEntry(
                arcname=f"04_Dataset_y_Modelo_Entrenado/modelo/{rel}",
                data=path.read_bytes(),
                rubric_folder="04_Dataset_y_Modelo_Entrenado",
                provenance="modelo",
                source_rel=rel,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Textos auxiliares (LEEME_PARCIAL, LEEME_EVIDENCIAS, LEEME_FIRMWARE, README)
# ---------------------------------------------------------------------------


def _leeme_parcial_text(subdir: str, files: list[str]) -> str:
    descriptions = {
        "01_Heuristica": (
            "PARCIAL 1 — HEURÍSTICA, MÁQUINA DE ESTADOS Y SIMULACIÓN",
            "Implementa la planificación por etapas del ciclo autónomo (BUSCAR, RECONOCER, "
            "ALINEAR, APROXIMAR, RECOGER, TRANSPORTAR, DEPOSITAR, VERIFICAR), el constructor "
            "de perceptos, el corredor seguro (AutonomyRunner), la política de movimiento sin "
            "desplazamientos laterales, la secuencia de brazo y el entorno de simulación E2E.",
            "Se integra en la aplicación principal desde app/autonomy_integration.py y "
            "control/autonomy.py, ejecutándose dentro de 03_Codigos_Fuente/05_Integracion_del_Sistema/main.py.",
        ),
        "02_Procesamiento_de_Imagenes": (
            "PARCIAL 2 — PROCESAMIENTO DE IMÁGENES Y VISIÓN ARTIFICIAL",
            "Implementa la detección de figuras por color HSV (con perfiles configurables y "
            "verificación robusta de color), detección de marcadores ArUco (estaciones), "
            "transformaciones de cámara, preprocesamiento de recortes y captura de dataset.",
            "Se integra en tiempo real mediante ai/perception.py y app/application.py dentro "
            "de 03_Codigos_Fuente/05_Integracion_del_Sistema/main.py.",
        ),
        "03_Redes_Neuronales": (
            "PARCIAL 3 — REDES NEURONALES CONVOLUCIONALES (CNN)",
            "Implementa la arquitectura CNN de doble cabeza (forma y color) entrenada desde cero, "
            "la tubería de entrenamiento/evaluación/exportación (.keras, .h5, .onnx), los cuadernos "
            "de Colab, la inferencia en la aplicación (OpenCV DNN / NumPy) y el consenso temporal.",
            "Se integra en el ciclo de decisión mediante ai/cnn_provider.py y ai/shape_consensus.py "
            "dentro de 03_Codigos_Fuente/05_Integracion_del_Sistema/main.py.",
        ),
        "04_Logica_Difusa": (
            "PARCIAL 4 — LÓGICA DIFUSA (MAMDANI + CENTROIDE)",
            "Implementa el controlador difuso Mamdani con defuzzificación por centroide continuo "
            "para traducir el error visual (ex, área/distancia y etapa) en dirección y duración "
            "continua de pulso motriz acotado por los límites de seguridad.",
            "Se integra en control/autonomy.py y ai/heuristics.py dentro de "
            "03_Codigos_Fuente/05_Integracion_del_Sistema/main.py.",
        ),
    }
    title, what, where = descriptions[subdir]
    lines = [
        title,
        "=" * len(title),
        "",
        "Descripción:",
        what,
        "",
        "Integración en el sistema completo:",
        where,
        "",
        "Nota de integridad:",
        "Todos los archivos de esta carpeta son copias bit-a-bit idénticas (verificadas por SHA-256)",
        "de sus homólogos en 03_Codigos_Fuente/05_Integracion_del_Sistema/.",
        "",
        f"Archivos incluidos ({len(files)}):",
    ]
    for f in files:
        lines.append(f"  - {f}")
    lines.append("")
    return "\n".join(lines)


def _leeme_evidencias_text(
    git_evidencias: list[str],
    skipped_oversize: list[tuple[str, int]],
    has_physical_extras: bool,
) -> str:
    lines = [
        "CLASIFICACIÓN DE EVIDENCIAS — ROBOT INTELIGENTE 4WD",
        "===================================================",
        "",
        "IMPORTANTE: Simulado ≠ físico. Esta carpeta separa explícitamente el origen",
        "de cada evidencia para evitar confusiones en la evaluación.",
        "",
        "1. EVIDENCIA FÍSICA (robot real, cámara real, mediciones en banco)",
        "   - evidencias_fisicas_y_aportes/: fotografías y capturas aportadas por el equipo"
        + (" (incluidas)." if has_physical_extras else " (PENDIENTE: ver FALTA_EVIDENCIAS_FISICAS.txt)."),
        "   - LINK_VIDEO.txt: enlace al video demostrativo alojado en Google Drive.",
        "   - 01_Documentacion/docs/CALIBRACION_FISICA_2026_12_02.md: mediciones físicas de pulsos y hardware.",
        "   - 04_Dataset_y_Modelo_Entrenado/dataset_originales/: fotografías originales de cámara real.",
        "",
        "2. EVIDENCIA DE SIMULACIÓN (mundo simulado, sin hardware físico)",
        "   - fase15_M15/: SIMULACIÓN — campaña E2E de 126 corridas y demo reproducible por etapas (PNG + resumen).",
        "   - fase08a_M6/ y fase08b_M7a/: SIMULACIÓN — ciclos autónomos simulados y pruebas de integración.",
        "   - fase07a_M4/ y fase07b_M5/: SIMULACIÓN — máquina heurística y corredor seguro sobre reloj simulado.",
        "   - fase06_M3/: SIMULACIÓN / CÁLCULO — curvas y superficies de respuesta del controlador difuso.",
        "",
        "3. FIXTURES, DATASET Y PRUEBAS DE SOFTWARE",
        "   - fase05d/: resultados de entrenamiento/evaluación de la CNN sobre el dataset real (sin fotos crudas).",
        "   - fase10_hsv/, fase11_giro/, fase12_parametros/, fase13*/: auditorías HSV, calibración y resúmenes.",
        "   - ui_fase01_1/: capturas de la interfaz gráfica en modo simulación / desconectado.",
        "",
        f"Total de archivos versionados seleccionados desde evidencias/: {len(git_evidencias)}",
    ]
    if skipped_oversize:
        lines.append("")
        lines.append(
            f"Archivos omitidos por superar el tope de tamaño configurable ({len(skipped_oversize)}):"
        )
        for rel, size in skipped_oversize:
            lines.append(f"  - {rel} ({size // 1024} KB)")
    lines.append("")
    return "\n".join(lines)


def _leeme_firmware_text(changes: list[dict]) -> str:
    vars_list = sorted({c["variable"] for c in changes})
    lines = [
        "INSTRUCCIONES DE CONFIGURACIÓN DEL FIRMWARE (COPIA SANEADA)",
        "===========================================================",
        "",
        "Por seguridad, en el paquete de entrega se sustituyeron valores por defecto",
        "de red/credenciales en Robot4WD_Firmware_V1.ino por marcadores <<PON_AQUI_TU_...>>.",
        "El repositorio original no fue modificado.",
        "",
        "Variables saneadas que debe rellenar localmente antes de compilar y cargar al ESP32:",
    ]
    for v in vars_list:
        lines.append(f"  - {v}  ->  reemplazar <<PON_AQUI_TU_{v.upper()}>>")
    lines += [
        "",
        "Recomendaciones:",
        "- Use una API_KEY aleatoria de 16 a 64 caracteres y coloque la misma en config.local.json.",
        "- No comparta ni publique sus contraseñas ni claves reales.",
        "- MEDIDA DE SEGURIDAD P0: mantenga las ruedas del robot en el aire al encenderlo.",
        "",
    ]
    return "\n".join(lines)


def render_readme_txt(code_root: Path, template_path: Path, dataset_counts: dict) -> str:
    """Renderiza ``README.txt`` desde ``entrega/README_plantilla.txt``."""
    if not template_path.is_file():
        raise DeliveryError(f"No se encontró la plantilla de README: {template_path}")
    template = template_path.read_text(encoding="utf-8-sig")

    lock_path = code_root / "requirements-lock.txt"
    if lock_path.is_file():
        lock_lines = [
            f"  - {ln.strip()}"
            for ln in lock_path.read_text(encoding="utf-8-sig").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        lock_block = "\n".join(lock_lines)
    else:
        lock_block = "  - (ver requirements.txt y requirements-lock.txt en 03_Codigos_Fuente/05_Integracion_del_Sistema/)"

    replacements = {
        "{{REQUIREMENTS_LOCK}}": lock_block,
        "{{DATASET_TOTAL}}": str(dataset_counts.get("total_aceptadas", 0)),
    }
    rendered = template
    for k, v in replacements.items():
        rendered = rendered.replace(k, v)
    return rendered


# ---------------------------------------------------------------------------
# Recolección de aportes externos (--extras-dir)
# ---------------------------------------------------------------------------


def collect_extras_entries(
    extras_dir: Path,
    exclude_patterns: list[str],
    missing_extras: list[str],
    warnings: list[str],
) -> tuple[list[ZipEntry], bool]:
    """Recolecta aportes externos; si faltan, crea marcadores FALTA_*.txt."""
    entries: list[ZipEntry] = []

    def _copy_dir(src_sub: Path, zip_prefix: str, rubric_folder: str) -> int:
        if not src_sub.is_dir():
            return 0
        count = 0
        for path in sorted(src_sub.rglob("*")):
            if not path.is_file():
                continue
            rel = norm_rel(path.relative_to(src_sub))
            if is_excluded_path(rel, exclude_patterns):
                warnings.append(f"[aportes] Archivo excluido por seguridad: {src_sub.name}/{rel}")
                continue
            entries.append(
                ZipEntry(
                    arcname=f"{zip_prefix}/{rel}",
                    data=path.read_bytes(),
                    rubric_folder=rubric_folder,
                    provenance="aporte",
                    source_rel=f"{src_sub.name}/{rel}",
                )
            )
            count += 1
        return count

    def _add_missing(arcname: str, rubric_folder: str, label: str, instructions: str) -> None:
        missing_extras.append(f"{rubric_folder}: {label}")
        warnings.append(f"[FALTA] {rubric_folder}: {label}")
        content = (
            f"FALTA APORTE EXTERNO: {label}\n"
            + "=" * (22 + len(label))
            + "\n\n"
            + instructions
            + "\n"
        )
        entries.append(
            ZipEntry(
                arcname=arcname,
                data=content.encode("utf-8"),
                rubric_folder=rubric_folder,
                provenance="generado",
            )
        )

    # 1. Documentación (PDF final y apéndices)
    doc_count = _copy_dir(
        extras_dir / "documentacion",
        "01_Documentacion/aportes",
        "01_Documentacion",
    )
    if doc_count == 0:
        _add_missing(
            "01_Documentacion/FALTA_DOCUMENTACION_PDF.txt",
            "01_Documentacion",
            "Documentación final (PDF y apéndices)",
            "Coloque el informe final en PDF y apéndices en <extras-dir>/documentacion/ y regenere el ZIP.",
        )

    # 2. Diagramas (editable + imagen/PDF)
    diag_count = _copy_dir(
        extras_dir / "diagramas",
        "02_Diagramas_y_Esquematicos/aportes",
        "02_Diagramas_y_Esquematicos",
    )
    if diag_count == 0:
        _add_missing(
            "02_Diagramas_y_Esquematicos/FALTA_DIAGRAMAS.txt",
            "02_Diagramas_y_Esquematicos",
            "Diagramas de conexión (formato editable e imagen/PDF)",
            "Coloque los diagramas editables y su exportación en imagen/PDF en <extras-dir>/diagramas/ y regenere el ZIP.",
        )

    # 3. Presentación
    pres_count = _copy_dir(
        extras_dir / "presentacion",
        "06_Presentacion",
        "06_Presentacion",
    )
    if pres_count == 0:
        _add_missing(
            "06_Presentacion/FALTA_PRESENTACION.txt",
            "06_Presentacion",
            "Presentación final",
            "Coloque la presentación final (.pptx / .pdf) en <extras-dir>/presentacion/ y regenere el ZIP.",
        )

    # 4. Evidencias físicas
    ev_count = _copy_dir(
        extras_dir / "evidencias",
        "05_Evidencias/evidencias_fisicas_y_aportes",
        "05_Evidencias",
    )
    has_physical = ev_count > 0
    if not has_physical:
        _add_missing(
            "05_Evidencias/FALTA_EVIDENCIAS_FISICAS.txt",
            "05_Evidencias",
            "Evidencias fotográficas y capturas físicas",
            "Coloque fotos/capturas físicas y tablas de resultados en <extras-dir>/evidencias/ y regenere el ZIP.",
        )

    # 5. LINK_VIDEO.txt
    link_file = extras_dir / "LINK_VIDEO.txt"
    if link_file.is_file() and link_file.read_text(encoding="utf-8-sig").strip():
        entries.append(
            ZipEntry(
                arcname="05_Evidencias/LINK_VIDEO.txt",
                data=link_file.read_bytes(),
                rubric_folder="05_Evidencias",
                provenance="aporte",
                source_rel="LINK_VIDEO.txt",
            )
        )
    else:
        template_link = (
            "ENLACE AL VIDEO DEMOSTRATIVO (GOOGLE DRIVE)\n"
            "===========================================\n\n"
            "URL: <<PENDIENTE_PEGA_AQUI_EL_ENLACE_DE_GOOGLE_DRIVE>>\n\n"
            "Instrucciones: coloque su archivo LINK_VIDEO.txt con la URL pública o compartida\n"
            "en <extras-dir>/LINK_VIDEO.txt y vuelva a ejecutar scripts/build_delivery.py.\n"
        )
        entries.append(
            ZipEntry(
                arcname="05_Evidencias/LINK_VIDEO.txt",
                data=template_link.encode("utf-8"),
                rubric_folder="05_Evidencias",
                provenance="generado",
            )
        )
        _add_missing(
            "05_Evidencias/FALTA_LINK_VIDEO.txt",
            "05_Evidencias",
            "Enlace al video en Google Drive (LINK_VIDEO.txt)",
            "Cree <extras-dir>/LINK_VIDEO.txt con la URL del video en Google Drive y regenere el ZIP.",
        )

    return entries, has_physical


# ---------------------------------------------------------------------------
# Verificación posterior sobre el ZIP construido
# ---------------------------------------------------------------------------


def verify_zip(
    zip_path: Path,
    known_secrets: set[bytes] | None = None,
) -> list[dict]:
    """Reabre el ZIP y verifica integridad, estructura, SHA-256, py_compile, README y seguridad."""
    findings: list[dict] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise DeliveryError(f"ZIP corrupto en la entrada: {bad}")

        names = zf.namelist()
        name_set = set(names)

        # 1. Estructura exacta de carpetas de primer nivel
        top_dirs = sorted({n.split("/", 1)[0] for n in names if "/" in n})
        if tuple(top_dirs) != RUBRIC_TOP_DIRS:
            raise DeliveryError(
                f"Estructura de carpetas raíz no coincide con la rúbrica. "
                f"Esperado: {list(RUBRIC_TOP_DIRS)} · Obtenido: {top_dirs}"
            )

        # 2. Subcarpetas exactas de 03_Codigos_Fuente
        code_subs = sorted(
            {
                n.split("/", 2)[1]
                for n in names
                if n.startswith("03_Codigos_Fuente/") and len(n.split("/")) >= 3
            }
        )
        if tuple(code_subs) != RUBRIC_CODE_SUBDIRS:
            raise DeliveryError(
                f"Subcarpetas de 03_Codigos_Fuente no coinciden con la rúbrica. "
                f"Esperado: {list(RUBRIC_CODE_SUBDIRS)} · Obtenido: {code_subs}"
            )

        # 3. README.txt, MANIFEST_ENTREGA.json y SHA256SUMS.txt en raíz
        for req_root in ("README.txt", "MANIFEST_ENTREGA.json", "SHA256SUMS.txt"):
            if req_root not in name_set:
                raise DeliveryError(f"Falta archivo obligatorio en la raíz del ZIP: {req_root}")

        # 4. Copias 01..04 idénticas por SHA-256 a 05_Integracion_del_Sistema
        sha_map: dict[str, str] = {}
        for name in names:
            data = zf.read(name)
            sha_map[name] = hashlib.sha256(data).hexdigest()

            # Escáner de seguridad sobre el ZIP ya construido
            findings.extend(scan_bytes_for_secrets(data, name, known_secrets=known_secrets))

        prefix_05 = "03_Codigos_Fuente/05_Integracion_del_Sistema/"
        for sub in RUBRIC_CODE_SUBDIRS[:4]:
            sub_prefix = f"03_Codigos_Fuente/{sub}/"
            for name in names:
                if not name.startswith(sub_prefix):
                    continue
                rel = name[len(sub_prefix):]
                if rel == "LEEME_PARCIAL.txt":
                    continue
                target_05 = prefix_05 + rel
                if target_05 not in sha_map:
                    raise DeliveryError(
                        f"Copia parcial sin original en 05_Integracion_del_Sistema: {name} -> {target_05}"
                    )
                if sha_map[name] != sha_map[target_05]:
                    raise DeliveryError(
                        f"SHA-256 divergente entre {name} y {target_05}"
                    )

        # 5. Compilación de todos los .py (py_compile)
        with tempfile.TemporaryDirectory(prefix="verify_delivery_py_") as tmp:
            tmp_root = Path(tmp)
            for name in names:
                if not name.endswith(".py"):
                    continue
                dest = tmp_root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))
                try:
                    py_compile.compile(str(dest), doraise=True)
                except py_compile.PyCompileError as exc:
                    raise DeliveryError(f"Error de sintaxis en {name}: {exc}") from exc

        # 6. Verificar rutas del ZIP citadas en README.txt
        readme_text = zf.read("README.txt").decode("utf-8")
        cited_paths = re.findall(
            r"(?:0[1-6]_[A-Za-z0-9_]+(?:/[A-Za-z0-9_.\-]+)+)",
            readme_text,
        )
        for cited in sorted(set(cited_paths)):
            cited_clean = cited.rstrip(".,;:)")
            if cited_clean in name_set:
                continue
            if any(n.startswith(cited_clean + "/") for n in names):
                continue
            raise DeliveryError(
                f"Ruta citada en README.txt no existe dentro del ZIP: {cited_clean}"
            )

    return findings


# ---------------------------------------------------------------------------
# Orquestación principal
# ---------------------------------------------------------------------------


def build_delivery(
    *,
    code_root: Path,
    dataset_root: Path,
    modelo_dir: Path,
    extras_dir: Path,
    out_path: Path,
    mapa_path: Path,
    report_path: Path | None = None,
) -> BuildResult:
    code_root = code_root.resolve()
    dataset_root = dataset_root.resolve()
    modelo_dir = modelo_dir.resolve()
    extras_dir = extras_dir.resolve()
    out_path = out_path.resolve()
    mapa_path = mapa_path.resolve()

    if not mapa_path.is_file():
        raise DeliveryError(f"No se encontró el archivo de mapa: {mapa_path}")
    mapa = json.loads(mapa_path.read_text(encoding="utf-8-sig"))

    # 1. Validación previa de config.example.json y auditoría local
    check_config_example(code_root)
    audit_mod = load_audit_publication_module(code_root)
    known_secrets: set[bytes] = set()
    if audit_mod is not None and hasattr(audit_mod, "known_local_values"):
        orig_root = getattr(audit_mod, "ROOT", None)
        try:
            audit_mod.ROOT = code_root
            known_secrets = set(audit_mod.known_local_values())
        except OSError:
            known_secrets = set()
        finally:
            if orig_root is not None:
                audit_mod.ROOT = orig_root

    exclude_patterns = list(mapa.get("exclude_patterns") or [])
    tracked_files = git_ls_files(code_root)

    warnings: list[str] = []
    missing_extras: list[str] = []
    firmware_sanitized: list[dict] = []
    entries_by_arcname: dict[str, ZipEntry] = {}

    def _add_entry(entry: ZipEntry) -> None:
        if entry.arcname in entries_by_arcname:
            return
        entries_by_arcname[entry.arcname] = entry

    def _read_git_file(rel: str) -> bytes:
        src = code_root / Path(rel)
        if not src.is_file():
            raise DeliveryError(f"Archivo versionado no existe en disco: {rel}")
        return src.read_bytes()

    # 2. 03_Codigos_Fuente / 05_Integracion_del_Sistema
    code_map = mapa.get("03_Codigos_Fuente") or {}
    files_05 = resolve_map_patterns(
        tracked_files,
        list(code_map.get("05_Integracion_del_Sistema") or []),
        exclude_patterns,
        warnings,
        "05_Integracion_del_Sistema",
    )

    # Asegurar que todo archivo de 01..04 también exista en 05
    partial_files: dict[str, list[str]] = {}
    files_05_set = set(files_05)
    for sub in RUBRIC_CODE_SUBDIRS[:4]:
        matched = resolve_map_patterns(
            tracked_files,
            list(code_map.get(sub) or []),
            exclude_patterns,
            warnings,
            sub,
        )
        partial_files[sub] = matched
        for rel in matched:
            if rel not in files_05_set:
                files_05_set.add(rel)
                files_05.append(rel)
    files_05.sort()

    # Leer y sanear copias de firmware si corresponde
    processed_git_bytes: dict[str, bytes] = {}
    for rel in files_05:
        raw = _read_git_file(rel)
        if rel.startswith("firmware/Robot4WD_Firmware_V1/") and rel.endswith(".ino"):
            text = raw.decode("utf-8-sig")
            clean_text, changes = sanitize_firmware_source(text, rel)
            if changes:
                firmware_sanitized.extend(changes)
                raw = clean_text.encode("utf-8")
        processed_git_bytes[rel] = raw
        _add_entry(
            ZipEntry(
                arcname=f"03_Codigos_Fuente/05_Integracion_del_Sistema/{rel}",
                data=raw,
                rubric_folder="03_Codigos_Fuente",
                provenance="git",
                source_rel=rel,
            )
        )

    if firmware_sanitized:
        leeme_fw = _leeme_firmware_text(firmware_sanitized)
        _add_entry(
            ZipEntry(
                arcname="03_Codigos_Fuente/05_Integracion_del_Sistema/firmware/Robot4WD_Firmware_V1/LEEME_FIRMWARE.txt",
                data=leeme_fw.encode("utf-8"),
                rubric_folder="03_Codigos_Fuente",
                provenance="generado",
            )
        )

    # 3. 03_Codigos_Fuente / 01..04 (copias idénticas a 05 + LEEME_PARCIAL.txt)
    for sub in RUBRIC_CODE_SUBDIRS[:4]:
        for rel in partial_files[sub]:
            _add_entry(
                ZipEntry(
                    arcname=f"03_Codigos_Fuente/{sub}/{rel}",
                    data=processed_git_bytes[rel],
                    rubric_folder="03_Codigos_Fuente",
                    provenance="git",
                    source_rel=rel,
                )
            )
        _add_entry(
            ZipEntry(
                arcname=f"03_Codigos_Fuente/{sub}/LEEME_PARCIAL.txt",
                data=_leeme_parcial_text(sub, partial_files[sub]).encode("utf-8"),
                rubric_folder="03_Codigos_Fuente",
                provenance="generado",
            )
        )

    # 4. 01_Documentacion (archivos técnicos del repo)
    doc_git = resolve_map_patterns(
        tracked_files,
        list((mapa.get("01_Documentacion") or {}).get("git_files") or []),
        exclude_patterns,
        warnings,
        "01_Documentacion",
    )
    for rel in doc_git:
        _add_entry(
            ZipEntry(
                arcname=f"01_Documentacion/{rel}",
                data=_read_git_file(rel),
                rubric_folder="01_Documentacion",
                provenance="git",
                source_rel=rel,
            )
        )

    # 5. 02_Diagramas_y_Esquematicos (referencia de pines/hardware del repo)
    diag_git = resolve_map_patterns(
        tracked_files,
        list((mapa.get("02_Diagramas_y_Esquematicos") or {}).get("git_files") or []),
        exclude_patterns,
        warnings,
        "02_Diagramas_y_Esquematicos",
    )
    for rel in diag_git:
        _add_entry(
            ZipEntry(
                arcname=f"02_Diagramas_y_Esquematicos/{rel}",
                data=_read_git_file(rel),
                rubric_folder="02_Diagramas_y_Esquematicos",
                provenance="git",
                source_rel=rel,
            )
        )

    # 6. 04_Dataset_y_Modelo_Entrenado
    ds_entries, dataset_counts = collect_dataset_entries(
        code_root, dataset_root, exclude_patterns, warnings
    )
    for e in ds_entries:
        _add_entry(e)

    model_entries = collect_model_entries(modelo_dir, exclude_patterns)
    for e in model_entries:
        _add_entry(e)

    # 7. 05_Evidencias (git seleccionados con tope de tamaño)
    ev_cfg = mapa.get("05_Evidencias") or {}
    ev_excludes = exclude_patterns + list(ev_cfg.get("exclude_patterns") or [])
    max_ev_bytes = int(mapa.get("evidencias_max_file_bytes", 524288))
    ev_candidates = resolve_map_patterns(
        tracked_files,
        list(ev_cfg.get("git_files") or []),
        ev_excludes,
        warnings,
        "05_Evidencias",
    )
    ev_included: list[str] = []
    ev_oversize: list[tuple[str, int]] = []
    for rel in ev_candidates:
        raw = _read_git_file(rel)
        if len(raw) > max_ev_bytes:
            ev_oversize.append((rel, len(raw)))
            warnings.append(
                f"[05_Evidencias] Omitido por superar tope ({len(raw)} > {max_ev_bytes} B): {rel}"
            )
            continue
        ev_included.append(rel)
        sub_rel = rel[len("evidencias/"):] if rel.startswith("evidencias/") else rel
        _add_entry(
            ZipEntry(
                arcname=f"05_Evidencias/{sub_rel}",
                data=raw,
                rubric_folder="05_Evidencias",
                provenance="git",
                source_rel=rel,
            )
        )

    # 8. Aportes externos (--extras-dir)
    extras_entries, has_physical_extras = collect_extras_entries(
        extras_dir, exclude_patterns, missing_extras, warnings
    )
    for e in extras_entries:
        _add_entry(e)

    _add_entry(
        ZipEntry(
            arcname="05_Evidencias/LEEME_EVIDENCIAS.txt",
            data=_leeme_evidencias_text(ev_included, ev_oversize, has_physical_extras).encode("utf-8"),
            rubric_folder="05_Evidencias",
            provenance="generado",
        )
    )

    # 9. README.txt en raíz
    template_path = code_root / "entrega" / "README_plantilla.txt"
    if not template_path.is_file():
        template_path = Path(__file__).resolve().parents[1] / "entrega" / "README_plantilla.txt"
    readme_txt = render_readme_txt(code_root, template_path, dataset_counts)
    _add_entry(
        ZipEntry(
            arcname="README.txt",
            data=readme_txt.encode("utf-8"),
            rubric_folder="RAIZ",
            provenance="generado",
        )
    )

    # 10. Escáner de seguridad ANTES de comprimir (falla cerrada)
    sorted_entries = [entries_by_arcname[k] for k in sorted(entries_by_arcname)]
    pre_findings: list[dict] = []
    for entry in sorted_entries:
        pre_findings.extend(
            scan_bytes_for_secrets(entry.data, entry.arcname, known_secrets=known_secrets)
        )
    if pre_findings:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()
        rejected_path = out_path.with_name(out_path.name + ".RECHAZADO")
        rejected_path.write_text(
            json.dumps(
                {
                    "estado": "RECHAZADO_POR_SEGURIDAD",
                    "total_hallazgos": len(pre_findings),
                    "hallazgos": pre_findings,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        raise SecurityRejectionError(pre_findings, rejected_path=rejected_path)

    # 11. MANIFEST_ENTREGA.json y SHA256SUMS.txt (deterministas, sin marcas de reloj)
    manifest_records = [
        {
            "archivo": e.arcname,
            "tamano": e.size,
            "sha256": e.sha256,
            "carpeta_rubrica": e.rubric_folder,
            "procedencia": e.provenance,
        }
        for e in sorted_entries
    ]
    manifest_bytes = (
        json.dumps(
            {
                "schema_version": 1,
                "zip_name": out_path.name,
                "total_archivos": len(manifest_records),
                "archivos": manifest_records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")

    sha_lines = [f"{e.sha256}  {e.arcname}" for e in sorted_entries]
    sha_lines.append(f"{hashlib.sha256(manifest_bytes).hexdigest()}  MANIFEST_ENTREGA.json")
    sha_bytes = ("\n".join(sha_lines) + "\n").encode("utf-8")

    all_entries = list(sorted_entries) + [
        ZipEntry(
            arcname="MANIFEST_ENTREGA.json",
            data=manifest_bytes,
            rubric_folder="RAIZ",
            provenance="generado",
        ),
        ZipEntry(
            arcname="SHA256SUMS.txt",
            data=sha_bytes,
            rubric_folder="RAIZ",
            provenance="generado",
        ),
    ]
    all_entries.sort(key=lambda e: e.arcname)

    # 12. Escritura determinista del ZIP
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_path.with_name(out_path.name + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for entry in all_entries:
            zi = zipfile.ZipInfo(filename=entry.arcname, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, entry.data)

    # 13. Verificación completa reabriendo el ZIP (incluye segundo escaneo de secretos)
    post_findings = verify_zip(tmp_zip, known_secrets=known_secrets)
    if post_findings:
        rejected_path = out_path.with_name(out_path.name + ".RECHAZADO")
        if rejected_path.exists():
            rejected_path.unlink()
        shutil.move(str(tmp_zip), str(rejected_path))
        if out_path.exists():
            out_path.unlink()
        raise SecurityRejectionError(post_findings, rejected_path=rejected_path)

    if out_path.exists():
        out_path.unlink()
    shutil.move(str(tmp_zip), str(out_path))

    zip_sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    # 14. Resumen e informe externo fuera del ZIP
    per_folder_bytes: dict[str, int] = {}
    per_folder_files: dict[str, int] = {}
    for e in all_entries:
        per_folder_bytes[e.rubric_folder] = per_folder_bytes.get(e.rubric_folder, 0) + e.size
        per_folder_files[e.rubric_folder] = per_folder_files.get(e.rubric_folder, 0) + 1

    if report_path is None:
        report_path = out_path.with_name(out_path.stem + "_informe.txt")
    else:
        report_path = report_path.resolve()

    result = BuildResult(
        zip_path=out_path,
        zip_sha256=zip_sha256,
        report_path=report_path,
        total_files=len(all_entries),
        total_bytes=out_path.stat().st_size,
        per_folder_bytes=dict(sorted(per_folder_bytes.items())),
        per_folder_files=dict(sorted(per_folder_files.items())),
        warnings=warnings,
        missing_extras=missing_extras,
        firmware_sanitized=firmware_sanitized,
        security_findings=[],
        dataset_counts=dataset_counts,
        entries_manifest=manifest_records,
    )
    report_text = format_report(result)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    return result


def format_report(result: BuildResult) -> str:
    lines = [
        "INFORME DE EMPAQUETADO — ROBOT INTELIGENTE 4WD",
        "==============================================",
        f"Archivo ZIP: {result.zip_path}",
        f"Tamaño del ZIP: {result.total_bytes:,} bytes ({result.total_bytes / (1024 * 1024):.2f} MB)",
        f"SHA-256 del ZIP: {result.zip_sha256}",
        f"Total de archivos dentro del ZIP: {result.total_files}",
        f"Escáner de secretos: LIMPIO (0 hallazgos; pre-compresión y post-compresión verificados)",
        "",
        "Desglose por carpeta de rúbrica:",
    ]
    for folder, n_files in result.per_folder_files.items():
        n_bytes = result.per_folder_bytes.get(folder, 0)
        lines.append(f"  - {folder}: {n_files} archivo(s), {n_bytes:,} bytes ({n_bytes / 1024:.1f} KB)")

    lines += [
        "",
        "Dataset incluido (originales aceptados camara_real):",
        f"  - Total: {result.dataset_counts.get('total_aceptadas', 0)}",
    ]
    for combo, count in (result.dataset_counts.get("por_combinacion") or {}).items():
        lines.append(f"    * {combo}: {count}")

    if result.firmware_sanitized:
        lines += ["", "Firmware saneado (copia en ZIP; repositorio sin cambios):"]
        for item in result.firmware_sanitized:
            lines.append(f"  - {item['file']}:{item['line']} ({item['variable']})")

    if result.missing_extras:
        lines += ["", "!!! ADVERTENCIAS ROJAS — APORTES FALTANTES ANTES DE ENTREGAR !!!"]
        for item in result.missing_extras:
            lines.append(f"  [FALTA] {item}")

    if result.warnings:
        lines += ["", f"Todas las advertencias ({len(result.warnings)}):"]
        for w in result.warnings:
            lines.append(f"  - {w}")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Empaquetador reproducible del ZIP final RobotInteligente4WD.zip"
    )
    parser.add_argument(
        "--code-root",
        type=Path,
        required=True,
        help="Checkout Git del código a empaquetar (solo lectura; usa git ls-files).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Raíz de producción opcional que deriva --dataset-root (<data-root>/dataset) y --modelo-dir (<data-root>/models/current).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Carpeta dataset/ real (solo lectura). Anula <data-root>/dataset.",
    )
    parser.add_argument(
        "--modelo-dir",
        type=Path,
        default=None,
        help="Directorio del modelo entrenado con .keras y .h5 (solo lectura). Anula <data-root>/models/current.",
    )
    parser.add_argument(
        "--extras-dir",
        type=Path,
        default=None,
        help="Carpeta con aportes externos (documentacion, diagramas, presentacion, evidencias, LINK_VIDEO.txt). Defecto: <code-root>/entrega/aportes.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Ruta del ZIP de salida. Defecto: <data-root>/.tools/entrega/RobotInteligente4WD.zip.",
    )
    parser.add_argument(
        "--mapa",
        type=Path,
        default=None,
        help="Ruta al mapa JSON editable. Defecto: <code-root>/entrega/mapa_entrega.json.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Ruta del informe de texto generado fuera del ZIP.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    code_root = args.code_root.resolve()

    dataset_root = args.dataset_root
    if dataset_root is None and args.data_root is not None:
        dataset_root = args.data_root / "dataset"

    modelo_dir = args.modelo_dir
    if modelo_dir is None and args.data_root is not None:
        modelo_dir = args.data_root / "models" / "current"

    if dataset_root is None or modelo_dir is None:
        print(
            "ERROR: Debe indicar --data-root, o bien ambos --dataset-root y --modelo-dir.",
            file=sys.stderr,
        )
        return 1

    extras_dir = args.extras_dir or (code_root / "entrega" / "aportes")
    if args.out is not None:
        out_path = args.out
    elif args.data_root is not None:
        out_path = args.data_root / ".tools" / "entrega" / "RobotInteligente4WD.zip"
    else:
        out_path = code_root / ".tools" / "entrega" / "RobotInteligente4WD.zip"

    mapa_path = args.mapa or (code_root / "entrega" / "mapa_entrega.json")
    if not mapa_path.is_file():
        mapa_path = Path(__file__).resolve().parents[1] / "entrega" / "mapa_entrega.json"

    try:
        result = build_delivery(
            code_root=code_root,
            dataset_root=dataset_root,
            modelo_dir=modelo_dir,
            extras_dir=extras_dir,
            out_path=out_path,
            mapa_path=mapa_path,
            report_path=args.report,
        )
    except SecurityRejectionError as exc:
        print("ERROR DE SEGURIDAD: entrega rechazada (no se generó el ZIP).", file=sys.stderr)
        for f in exc.findings:
            print(f"  - {f['file']}:{f['line']} [{f['type']}]", file=sys.stderr)
        if exc.rejected_path:
            print(f"Detalle sin valores guardado en: {exc.rejected_path}", file=sys.stderr)
        return 2
    except DeliveryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_report(result))
    print(f"Informe guardado en: {result.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
