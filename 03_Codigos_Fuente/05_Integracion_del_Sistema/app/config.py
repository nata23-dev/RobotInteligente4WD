"""Configuración privada, persistencia atómica y límites conservadores."""

import copy
import json
import math
import logging
from pathlib import Path
from urllib.parse import urlsplit
from app import vision_config

ROOT = Path(__file__).resolve().parents[1]
# M24c: la aplicación vive en 03_Codigos_Fuente/05_Integracion_del_Sistema. La raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles arriba; ahí están el dataset y
# el modelo (04_Dataset_y_Modelo_Entrenado) y las evidencias (05_Evidencias).
REPO_ROOT = ROOT.parents[1]
EVIDENCIAS_DIR = REPO_ROOT / "05_Evidencias"
LOCAL = ROOT / "config.local.json"
log = logging.getLogger(__name__)
# Ángulos ordenados observados por el operador el 02/12/2026.
# Al aumentar el ángulo la base se desplaza hacia la izquierda.
from app.physical_measurements import load as load_physical_measurements
_BASE_REFERENCES = load_physical_measurements()["base"]
BASE_ANGLE_CENTER = _BASE_REFERENCES["center_deg"]
BASE_ANGLE_RIGHT_LIMIT = _BASE_REFERENCES["right_limit_deg"]
BASE_ANGLE_LEFT_LIMIT = _BASE_REFERENCES["left_limit_deg"]
BASE_FIRMWARE_MAX = 115  # Capacidad del firmware, no límite mecánico del montaje.
# M10 (03/12/2026): rangos LÓGICOS que la capa de seguridad de Python impone a
# cualquier objetivo, con independencia de lo que admita el firmware o de un
# ``servos.*.max`` personalizado. Base: 35° (extremo derecho, garra fuera de la
# cámara) a 90° (tope mecánico izquierdo observado). Garra: 35° (cierre total)
# a 60° (abierta/HOME). Un ángulo ordenado nunca es una posición medida.
BASE_LOGICAL_RANGE = (BASE_ANGLE_RIGHT_LIMIT, BASE_ANGLE_LEFT_LIMIT)
GRIPPER_LOGICAL_RANGE = (35, 60)
LOGICAL_RANGES = {"garra": GRIPPER_LOGICAL_RANGE, "base": BASE_LOGICAL_RANGE}
# M10: posiciones de la base para la secuencia autónoma (medidas por la operadora
# el 03/12/2026): detectar con la garra fuera de la vista (35°) y agarrar al centro
# (75°, coincide con HOME). Son ángulos ordenados, no posiciones medidas.
ARM_DEFAULTS = {"base_detect_deg": BASE_ANGLE_RIGHT_LIMIT, "base_grasp_deg": BASE_ANGLE_CENTER}
PATTERNS = {
    "adelante": [-1, 1, -1, 1],
    "atras": [1, -1, 1, -1],
    "izquierda": [1, 1, -1, -1],
    "derecha": [-1, -1, 1, 1],
    # Corregidos tras observación física del operador (02/12/2026).
    "girar_izquierda": [1, 1, 1, 1],
    "girar_derecha": [-1, -1, -1, -1],
    "diagonal_frente_izquierda": [-1, 0, 0, 1],
    "diagonal_frente_derecha": [0, 1, -1, 0],
    "diagonal_atras_izquierda": [0, -1, 1, 0],
    "diagonal_atras_derecha": [1, 0, 0, -1],
}


def defaults():
    return {
        "robot_url": "",
        "camera_url": "",
        "api_key": "",
        "timeout_s": 0.18,
        "heartbeat_s": 0.25,
        "controller_lease_s": 0.65,
        "camera_retry_s": 1.5,
        "camera_timeout_ms": 1500,
        "frame_max_age_s": 0.8,
        "pulse_ms": 150,
        "pulse_min_ms": 50,
        "pulse_max_ms": 700,
        "patterns": copy.deepcopy(PATTERNS),
        "servos": {
            "garra": {"min": 35, "max": 60, "home": 60, "closed": 35},
            "base": {"min": BASE_ANGLE_RIGHT_LIMIT, "max": BASE_ANGLE_LEFT_LIMIT,
                     "home": BASE_ANGLE_CENTER},
        },
        "arm": dict(ARM_DEFAULTS),
        "aruco": {
            "dictionary": "DICT_4X4_50",
            "cubo": 0,
            "cilindro": 1,
            "prisma_triangular": 2,
        },
        # M24c: relativo a la carpeta de la app (como siempre); apunta al dataset versionado.
        "dataset_dir": "../../04_Dataset_y_Modelo_Entrenado/dataset",
        "schema_version": 3,
        "vision": vision_config.defaults(),
        "dataset_options": vision_config.dataset_defaults(),
    }


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}: entero entre {low} y {high}")


def pattern(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Patrón: FL, FR, RL, RR")
    for direction in value:
        integer(direction, -1, 1, "Dirección")
    if not any(value):
        raise ValueError("Patrón sin movimiento; para detener use STOP")


def url(value, name, optional=True):
    if not isinstance(value, str):
        raise ValueError(f"{name}: texto requerido")
    if not value and optional:
        return
    p = urlsplit(value)
    if (
        p.scheme != "http"
        or not p.hostname
        or p.username
        or p.password
        or p.query
        or p.fragment
    ):
        raise ValueError(f"{name}: URL http:// sin credenciales, consulta ni fragmento")
    try:
        p.port
    except ValueError as exc:
        raise ValueError(f"{name}: puerto inválido") from exc


def migrate_arm(c):
    """Copia con la sección ``arm`` (M10) completada si falta.

    Los ``config.local.json`` anteriores al 03/12/2026 no la tienen: se añaden
    los valores por defecto **solo en la copia** (nunca se escribe en disco).
    Un valor presente, aunque sea personalizado, se conserva tal cual y lo
    valida ``validate``. Una sección que no sea objeto no se toca (la
    validación la rechazará con un mensaje claro).
    """
    if not isinstance(c, dict):
        return c
    arm = c.get("arm")
    if arm is None:
        c = copy.deepcopy(c)
        c["arm"] = dict(ARM_DEFAULTS)
    elif isinstance(arm, dict) and set(ARM_DEFAULTS) - set(arm):
        c = copy.deepcopy(c)
        for key, value in ARM_DEFAULTS.items():
            c["arm"].setdefault(key, value)
    return c


def servo_limits(c, name):
    """Rango EFECTIVO ``(mínimo, máximo)`` para ``name``: la intersección del
    rango configurado (``servos.<name>``) con el rango lógico de Python
    (``LOGICAL_RANGES``). Un ``servos.base.max`` personalizado mayor que 90 se
    conserva en el archivo, pero nunca amplía el rango efectivo."""
    if name not in LOGICAL_RANGES:
        raise ValueError(f"Servo desconocido: {name!r}")
    spec = c["servos"][name]
    low, high = LOGICAL_RANGES[name]
    return max(spec["min"], low), min(spec["max"], high)


def check_servo_target(c, name, degree):
    """Rechaza con un mensaje claro cualquier objetivo fuera del rango efectivo.

    Es la comprobación única que usan el despachador (todas las órdenes, también
    las de la interfaz manual), el Runner y la interfaz. No recorta: un valor
    fuera de rango es un error, nunca se ajusta en silencio.
    """
    if name not in LOGICAL_RANGES:
        raise ValueError(f"Servo desconocido: {name!r}")
    if type(degree) is not int:
        raise ValueError(f"{name}: grado debe ser un entero")
    low, high = LOGICAL_RANGES[name]
    if not low <= degree <= high:
        if name == "base":
            raise ValueError(
                f"Base: grado {degree}° fuera del rango lógico {low}–{high}° de Python "
                f"({low}° extremo derecho; {high}° tope mecánico izquierdo). El firmware "
                f"admite hasta {BASE_FIRMWARE_MAX}°, pero la aplicación no lo usa."
            )
        raise ValueError(
            f"Garra: grado {degree}° fuera del rango {low}–{high}° "
            f"({high}° abierta/HOME; {low}° cierre total)."
        )
    spec_low, spec_high = servo_limits(c, name)
    if not spec_low <= degree <= spec_high:
        raise ValueError(
            f"{name.capitalize()}: grado {degree}° fuera de los límites configurados "
            f"{spec_low}–{spec_high}°."
        )
    return degree


def validate(c):
    c = migrate_arm(vision_config.migrate(c))
    if "simulation" in c:
        if type(c["simulation"]) is not bool:
            raise ValueError("simulation debe ser booleano")
        c = copy.deepcopy(c)
        c.pop("simulation", None)
    if set(c) != set(defaults()):
        raise ValueError("Faltan campos o hay campos desconocidos en configuración")
    url(c["robot_url"], "ESP32")
    if c["robot_url"] and urlsplit(c["robot_url"]).path not in ("", "/"):
        raise ValueError("ESP32: indicar solamente origen HTTP")
    url(c["camera_url"], "Cámara")
    if not isinstance(c["api_key"], str) or (
        c["api_key"] and not 16 <= len(c["api_key"]) <= 64
    ):
        raise ValueError("Clave API: vacía para configurar o de 16 a 64 caracteres")
    for key, low, high in [
        ("timeout_s", 0.05, 0.3),
        ("heartbeat_s", 0.15, 0.3),
        ("controller_lease_s", 0.4, 0.8),
        ("camera_retry_s", 0.2, 30),
        ("frame_max_age_s", 0.1, 5),
    ]:
        v = c[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError(f"{key}: valor entre {low} y {high}")
    integer(c["camera_timeout_ms"], 300, 3000, "Timeout de cámara")
    integer(c["pulse_min_ms"], 50, 700, "Pulso mínimo")
    integer(c["pulse_max_ms"], c["pulse_min_ms"], 700, "Pulso máximo")
    integer(c["pulse_ms"], c["pulse_min_ms"], c["pulse_max_ms"], "Pulso inicial")
    if set(c["patterns"]) != set(PATTERNS):
        raise ValueError("Se requieren los diez patrones V7")
    for p in c["patterns"].values():
        pattern(p)
    if set(c["servos"]) != {"garra", "base"}:
        raise ValueError("Se requieren garra y base")
    for name, hardmax in [("garra", 60), ("base", BASE_FIRMWARE_MAX)]:
        s = c["servos"][name]
        if set(s) != (
            {"min", "max", "home", "closed"}
            if name == "garra"
            else {"min", "max", "home"}
        ):
            raise ValueError("Campos de servo inválidos")
        integer(s["min"], 35, hardmax, name)
        integer(s["max"], s["min"], hardmax, name)
        integer(s["home"], s["min"], s["max"], name)
        # La activación siempre ordena HOME del firmware; no puede ocultarse con límites menores.
        if s["home"] != (60 if name == "garra" else 75):
            raise ValueError("HOME debe coincidir con el firmware: garra 60°, base 75°")
        if name == "garra":
            integer(s["closed"], s["min"], s["max"], name)
    arm = c["arm"]
    if not isinstance(arm, dict) or set(arm) != set(ARM_DEFAULTS):
        raise ValueError(f"arm: claves exactas {sorted(ARM_DEFAULTS)}")
    low, high = servo_limits(c, "base")
    for key, label in (("base_detect_deg", "Base · detección"),
                       ("base_grasp_deg", "Base · agarre")):
        integer(arm[key], low, high, label)
    if c["aruco"] != defaults()["aruco"]:
        raise ValueError("Destinos fase 01: DICT_4X4_50 / cubo 0, cilindro 1, prisma 2")
    if not isinstance(c["dataset_dir"], str) or not c["dataset_dir"].strip():
        raise ValueError("Directorio de dataset requerido")
    if type(c["schema_version"]) is not int or c["schema_version"] != 3:
        raise ValueError("Versión de configuración no soportada")
    vision_config.validate(c["vision"], c["dataset_options"])
    return copy.deepcopy(c)


def load(path=LOCAL):
    if not Path(path).exists():
        return defaults()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    missing_arm = isinstance(raw, dict) and (
        not isinstance(raw.get("arm"), dict) or bool(set(ARM_DEFAULTS) - set(raw["arm"]))
    )
    c = validate(raw)
    if missing_arm:
        log.warning("arm.base_detect_deg/base_grasp_deg ausentes: se usan %s°/%s° en memoria "
                    "(medidas del 03/12/2026); los valores presentes se conservan. "
                    "El archivo solo cambiará al guardar",
                    c["arm"]["base_detect_deg"], c["arm"]["base_grasp_deg"])
    patterns = c["patterns"]
    old = (patterns["girar_izquierda"] == [-1, -1, -1, -1]
           and patterns["girar_derecha"] == [1, 1, 1, 1])
    current = all(patterns[name] == PATTERNS[name]
                  for name in ("girar_izquierda", "girar_derecha"))
    if old:
        for name in ("girar_izquierda", "girar_derecha"):
            patterns[name] = list(PATTERNS[name])
        log.warning("patterns.girar_izquierda/girar_derecha: arreglos antiguos invertidos; "
                    "migrados en memoria (02/12/2026). Confirme sentidos con ruedas en el aire; "
                    "el archivo solo cambiará al guardar normalmente")
    elif not current:
        log.warning("patterns.girar_izquierda/girar_derecha: combinación parcial o personalizada; "
                    "no se migra. Revisar ambos giros antes de mover")
    maximum = c["servos"]["base"]["max"]
    if maximum == BASE_FIRMWARE_MAX:
        c["servos"]["base"]["max"] = BASE_ANGLE_LEFT_LIMIT
        log.warning("servos.base.max: antiguo valor por defecto 115 migrado en memoria a 90; "
                    "tope físico observado 02/12/2026. El archivo solo cambiará al guardar")
    elif maximum > BASE_ANGLE_LEFT_LIMIT:
        log.warning("servos.base.max: valor personalizado superior al tope físico observado; "
                    "se conserva sin migrar, pero la capa de seguridad de Python rechaza "
                    "cualquier objetivo de base fuera de 35–90°; revisar antes de mover")
    return c


def save(c, path=LOCAL):
    valid = validate(c)
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(valid, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)
