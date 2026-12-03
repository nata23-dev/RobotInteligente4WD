"""Configuración privada de autonomía (módulo M1): ``autonomy.local.json``.

Va en un archivo propio porque ``app/config.py::validate`` exige el conjunto
exacto de claves del schema 3: añadir claves a ``config.local.json`` rompería su
carga. Este módulo **no lee ni escribe** ``config.local.json``.

Reglas de seguridad:

* Archivo ausente ⇒ ``defaults()`` (``mode: "off"``, ``hardware_allowed:
  false``). ``load`` nunca escribe ni crea el archivo.
* Claves desconocidas, tipos incorrectos o valores fuera de rango ⇒
  ``ValueError`` (falla cerrada, como ``app/config.py``).
* Los valores por defecto son **políticas iniciales no calibradas**, no
  mediciones. Las banderas ``*_calibrated`` solo las pone en ``true`` el
  operador tras medir físicamente.
* ``gate_report`` es pura: enumera TODAS las razones de bloqueo. No arma, no
  autoriza ni mueve nada; el Runner (M5) y la UI (M6) deciden con ella.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

from app import motion_policy
from app.contracts import AUTONOMY_MODES, PULSE_MS_MAX, PULSE_MS_MIN

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "autonomy.local.json"
SCHEMA_VERSION = 1
MODES = AUTONOMY_MODES
# M2d: veto CNN–HSV por color por defecto (ver ai/color_check.py). Rojo con veto;
# verde y azul sin veto hasta que el usuario calibre su HSV (luz fría: tonos cercanos).
DEFAULT_COLOR_VETO = {"rojo": True, "verde": False, "azul": False}
# M2e: estimador de la segunda opinión del veto (ver ai/color_check.py). Por defecto
# ``lab_seg_kmeans`` (CIELAB + k-means, calibración previa sin fotos); ``hsv_rangos``
# es el histórico con los rangos HSV de visión. Mismos valores que
# ``ai.color_check.VETO_ESTIMATORS`` (una prueba lo comprueba).
COLOR_VETO_ESTIMATORS = ("lab_seg_kmeans", "hsv_rangos")
DEFAULT_COLOR_VETO_ESTIMATOR = "lab_seg_kmeans"
# Nombres que esta configuración jamás puede contener (no guarda secretos).
_SECRET_KEY = re.compile(r"password|passwd|api_?key|secret|token|ssid|credential", re.I)
_PROTECTED_NAMES = ("config.local.json", "ui.local.json", "vision_profiles.local.json")

# Comprobaciones de tiempo de ejecución (normativas) que el llamador (Runner/UI)
# aporta a ``gate_report`` para ``propuesta`` y ``hardware`` con robot real
# (plan v2 §4). Clave → código de bloqueo si no es exactamente ``True``.
# M1.1: ``p0_contenido`` es obligatoria en ambos modos (antes solo en hardware).
RUNTIME_CHECKS = {
    "sesion_armada": "sesion_no_armada",
    "estado_remoto_fresco": "estado_remoto_no_fresco_o_en_movimiento",
    "video_fresco_camara_real": "video_no_fresco_o_no_camara_real",
    "sin_captura_dataset": "captura_de_dataset_activa",
    "sin_stop_pendiente": "stop_pendiente",
    "confirmacion_ui": "sin_confirmacion_explicita_en_ui",
    "p0_contenido": "p0_no_resuelto_ni_contenido",
}
# Calibraciones que en ``hardware`` bloquean y en ``propuesta`` con robot real
# son solo advertencias: N5 las mide con ``propuesta`` (un humano aprueba cada
# pulso), así que exigirlas antes sería circular.
CALIBRATION_WARNINGS = (
    "settle_sin_calibrar",
    "latencia_camara_sin_calibrar",
    "reposo_visual_sin_calibrar",
    "x_objetivo_nulo",
    "agarre_sin_calibrar",
    "min_crop_px_nulo",
)
# Nota que M5 añade a TODO ActuationOutcome producido en ``propuesta`` mientras
# alguna calibración siga en ``GateReport.warnings``.
UNCALIBRATED_FEEDBACK_NOTE = "retroalimentacion_no_calibrada"


def defaults() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "off",
        "hardware_allowed": False,
        "pulse_table_path": "calibration/pulse_table.json",
        # Políticas iniciales NO calibradas; no son mediciones.
        "limits": {
            "global_max_ms": 200,
            "max_pulses_per_stage": 20,
            "max_ms_per_stage": 3000,
            "cycle_timeout_s": 300,
            "max_no_effect": 2,
            "max_consecutive_rejections": 2,
            "max_lost_frames": 5,
            "max_percept_age_s": 0.8,
            "approval_ttl_s": 5.0,
            "arm_authorization_ttl_s": 5.0,
        },
        # Valores conservadores marcados como no calibrados.
        "visual_feedback": {
            "settle_ms": 500,
            "settle_calibrated": False,
            "camera_latency_ms": 500,
            "camera_latency_calibrated": False,
            "rest_epsilon": 0.02,
            "rest_calibrated": False,
            "frozen_frames": 3,
        },
        "classifier": {
            "model_dir": "models/current",
            "min_crop_px": None,
            "consensus_n": 3,
            "consensus_m": 5,
            "confidence_threshold": None,
            "margin_threshold": None,
            "max_age_s": 0.8,
            # M2d: veto por desacuerdo CNN–HSV del color, POR COLOR. Opcional en el
            # archivo (ausente ⇒ este valor): rojo sí; verde/azul no hasta calibrar.
            "color_veto": dict(DEFAULT_COLOR_VETO),
            # M2e: estimador del veto. Opcional en el archivo (ausente ⇒ este valor).
            "color_veto_estimator": DEFAULT_COLOR_VETO_ESTIMATOR,
        },
        "grip": {
            "x_target": None,
            "size_norm_far": None,
            "size_norm_grip": None,
            "calibrated": False,
        },
        # M10: política de movimiento fino (giros; zona muerta angular). Opcional en
        # el archivo: ausente ⇒ estos valores. ``camera_hfov_deg`` nulo = sin medir.
        "motion_policy": motion_policy.defaults(),
        # Secciones opacas: las validarán M3 (difusa) y M4 (heurística).
        "fuzzy": {},
        "heuristic": {},
    }


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------


def _keys(section, expected, name):
    if not isinstance(section, dict):
        raise ValueError(f"{name}: se esperaba un objeto")
    if set(section) != set(expected):
        missing = sorted(set(expected) - set(section))
        unknown = sorted(set(section) - set(expected))
        raise ValueError(f"{name}: faltan {missing} / desconocidos {unknown}")


def _int(value, low, high, name, optional=False):
    if value is None and optional:
        return
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name}: entero entre {low} y {high}" + (" o null" if optional else ""))


def _num(value, low, high, name, optional=False, low_open=False):
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: número" + (" o null" if optional else ""))
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito")
    if (value <= low if low_open else value < low) or value > high:
        raise ValueError(f"{name}: entre {low} y {high}")


def _bool(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name}: booleano")


def _relative_path(value, name):
    """Ruta relativa a la raíz del proyecto, sin '..' ni unidad/raíz absoluta."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: ruta relativa requerida")
    if (
        PureWindowsPath(value).is_absolute()
        or PureWindowsPath(value).drive
        or PurePosixPath(value).is_absolute()
        or ".." in re.split(r"[\\/]", value)
    ):
        raise ValueError(f"{name}: debe ser relativa al proyecto, sin '..' ni ruta absoluta")


def _opaque(value, name, depth=0):
    """Mapeo JSON sin secretos; su significado lo valida el módulo propietario."""
    if depth > 8:
        raise ValueError(f"{name}: anidamiento excesivo")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{name}: claves de texto")
            if _SECRET_KEY.search(key):
                raise ValueError(f"{name}: la configuración de autonomía no admite secretos")
            _opaque(item, f"{name}.{key}", depth + 1)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _opaque(item, f"{name}[{i}]", depth + 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name}: valor no finito")
    elif value is not None and not isinstance(value, (bool, int, str)):
        raise ValueError(f"{name}: tipo no admitido")


def _with_optional_keys(c):
    """Copia con las claves OPCIONALES añadidas después del esquema 1 (M2d/M2e/M10).

    ``classifier.color_veto`` (M2d), ``classifier.color_veto_estimator`` (M2e)
    y ``motion_policy`` (M10) no existían en los ``autonomy.local.json``
    anteriores: si faltan se usa el valor por defecto en la copia, así esos
    archivos siguen cargando (``validate`` nunca escribe en disco).
    """
    optional = {"color_veto": lambda: dict(DEFAULT_COLOR_VETO),
                "color_veto_estimator": lambda: DEFAULT_COLOR_VETO_ESTIMATOR}
    if isinstance(c, dict) and isinstance(c.get("classifier"), dict):
        missing = [k for k in optional if k not in c["classifier"]]
        if missing:
            c = copy.deepcopy(c)
            for key in missing:
                c["classifier"][key] = optional[key]()
    # M10: ``motion_policy`` no existía antes del 03/12/2026 (misma regla: solo en la copia).
    if isinstance(c, dict) and "schema_version" in c and "motion_policy" not in c:
        c = copy.deepcopy(c)
        c["motion_policy"] = motion_policy.defaults()
    return c


def validate(c, app_simulation=None) -> dict:
    """Valida y devuelve una copia profunda. ``app_simulation`` (bool o None)
    activa además las reglas de coherencia con ``config["simulation"]``."""
    reference = defaults()
    c = _with_optional_keys(c)
    _keys(c, reference, "Configuración de autonomía")
    if type(c["schema_version"]) is not int or c["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Configuración de autonomía: versión de esquema no soportada")
    if c["mode"] not in MODES:
        raise ValueError(f"mode: uno de {MODES}")
    _bool(c["hardware_allowed"], "hardware_allowed")
    _relative_path(c["pulse_table_path"], "pulse_table_path")

    limits = c["limits"]
    _keys(limits, reference["limits"], "limits")
    _int(limits["global_max_ms"], PULSE_MS_MIN, PULSE_MS_MAX, "limits.global_max_ms")
    _int(limits["max_pulses_per_stage"], 1, 200, "limits.max_pulses_per_stage")
    _int(limits["max_ms_per_stage"], PULSE_MS_MIN, 60000, "limits.max_ms_per_stage")
    if limits["max_ms_per_stage"] < limits["global_max_ms"]:
        raise ValueError("limits.max_ms_per_stage no puede ser menor que global_max_ms")
    _num(limits["cycle_timeout_s"], 1, 3600, "limits.cycle_timeout_s")
    _int(limits["max_no_effect"], 1, 20, "limits.max_no_effect")
    _int(limits["max_consecutive_rejections"], 1, 20, "limits.max_consecutive_rejections")
    _int(limits["max_lost_frames"], 1, 100, "limits.max_lost_frames")
    _num(limits["max_percept_age_s"], 0.05, 5, "limits.max_percept_age_s")
    _num(limits["approval_ttl_s"], 0.5, 60, "limits.approval_ttl_s")
    _num(limits["arm_authorization_ttl_s"], 0.5, 60, "limits.arm_authorization_ttl_s")

    visual = c["visual_feedback"]
    _keys(visual, reference["visual_feedback"], "visual_feedback")
    _int(visual["settle_ms"], 0, 5000, "visual_feedback.settle_ms")
    _int(visual["camera_latency_ms"], 0, 5000, "visual_feedback.camera_latency_ms")
    _num(visual["rest_epsilon"], 0, 0.5, "visual_feedback.rest_epsilon", low_open=True)
    _int(visual["frozen_frames"], 2, 100, "visual_feedback.frozen_frames")
    for flag in ("settle_calibrated", "camera_latency_calibrated", "rest_calibrated"):
        _bool(visual[flag], f"visual_feedback.{flag}")

    classifier = c["classifier"]
    _keys(classifier, reference["classifier"], "classifier")
    _relative_path(classifier["model_dir"], "classifier.model_dir")
    _int(classifier["min_crop_px"], 8, 1024, "classifier.min_crop_px", optional=True)
    _int(classifier["consensus_n"], 1, 50, "classifier.consensus_n")
    _int(classifier["consensus_m"], 1, 50, "classifier.consensus_m")
    if classifier["consensus_n"] > classifier["consensus_m"]:
        raise ValueError("classifier: consensus_n no puede superar consensus_m")
    for name in ("confidence_threshold", "margin_threshold"):
        _num(classifier[name], 0, 1, f"classifier.{name}", optional=True)
    _num(classifier["max_age_s"], 0.05, 5, "classifier.max_age_s")
    veto = classifier["color_veto"]
    if not isinstance(veto, dict) or set(veto) != set(DEFAULT_COLOR_VETO):
        raise ValueError(
            f"classifier.color_veto: un booleano por cada color {sorted(DEFAULT_COLOR_VETO)}")
    for color, value in veto.items():
        _bool(value, f"classifier.color_veto.{color}")
    if classifier["color_veto_estimator"] not in COLOR_VETO_ESTIMATORS:
        raise ValueError(f"classifier.color_veto_estimator: uno de {COLOR_VETO_ESTIMATORS}")

    grip = c["grip"]
    _keys(grip, reference["grip"], "grip")
    _num(grip["x_target"], 0, 1, "grip.x_target", optional=True)
    _num(grip["size_norm_far"], 0, 1.5, "grip.size_norm_far", optional=True, low_open=True)
    _num(grip["size_norm_grip"], 0, 1.5, "grip.size_norm_grip", optional=True, low_open=True)
    _bool(grip["calibrated"], "grip.calibrated")
    if (
        grip["size_norm_far"] is not None
        and grip["size_norm_grip"] is not None
        and grip["size_norm_far"] >= grip["size_norm_grip"]
    ):
        raise ValueError("grip: size_norm_far debe ser menor que size_norm_grip")
    if grip["calibrated"] and None in (
        grip["x_target"], grip["size_norm_far"], grip["size_norm_grip"]
    ):
        raise ValueError("grip.calibrated exige x_target, size_norm_far y size_norm_grip")

    motion_policy.validate(c["motion_policy"])  # no muta la entrada

    for section in ("fuzzy", "heuristic"):
        if not isinstance(c[section], dict):
            raise ValueError(f"{section}: se esperaba un objeto (sección opaca)")
        _opaque(c[section], section)

    mode = c["mode"]
    if mode == "hardware" and not c["hardware_allowed"]:
        raise ValueError("mode 'hardware' exige hardware_allowed: true")
    if app_simulation is not None:
        if type(app_simulation) is not bool:
            raise ValueError("app_simulation: booleano o None")
        if mode == "simulacion" and not app_simulation:
            raise ValueError("mode 'simulacion' solo con la simulación de la aplicación activa")
        if mode == "hardware" and app_simulation:
            raise ValueError("mode 'hardware' solo con la simulación de la aplicación inactiva")
    return copy.deepcopy(c)


def load(path=LOCAL, app_simulation=None) -> dict:
    """Carga y valida. Archivo ausente ⇒ ``defaults()``. Nunca escribe."""
    path = Path(path)
    if path.name in _PROTECTED_NAMES:
        raise ValueError(f"{path.name} no es una configuración de autonomía")
    if not path.exists():
        return validate(defaults(), app_simulation)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuración de autonomía: JSON inválido ({exc.msg})") from None
    return validate(data, app_simulation)


def save(c, path=LOCAL) -> None:
    """Escritura atómica (temporal + reemplazo) SOLO bajo llamada explícita."""
    path = Path(path)
    if path.name in _PROTECTED_NAMES:
        raise ValueError(f"save: se niega a escribir {path.name}")
    valid = validate(c)
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(
            json.dumps(valid, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


# ---------------------------------------------------------------------------
# Compuertas (puras)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateReport:
    """``allowed`` ⇔ sin ``blockers``. ``warnings`` nunca impide operar, pero
    obliga a rotular los resultados (ver ``needs_uncalibrated_note``)."""

    blockers: tuple
    allowed: bool
    warnings: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "blockers", tuple(self.blockers))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        if any(not isinstance(code, str) for code in self.blockers + self.warnings):
            raise ValueError("GateReport: códigos de texto")
        if self.allowed != (not self.blockers):
            raise ValueError("GateReport: allowed ⇔ sin bloqueos")


def needs_uncalibrated_note(report: GateReport) -> bool:
    """True si alguna calibración sigue en ``warnings``: M5 debe añadir
    ``UNCALIBRATED_FEEDBACK_NOTE`` a cada ``ActuationOutcome`` de ``propuesta``."""
    if not isinstance(report, GateReport):
        raise TypeError("report: GateReport")
    return any(code in CALIBRATION_WARNINGS for code in report.warnings)


def gate_report(cfg, app_config, pulse_table, runtime=None) -> GateReport:
    """Enumera todas las razones por las que el modo de ``cfg`` no puede operar.

    ``app_config``: mapeo con al menos ``simulation`` (bool), p. ej. el de
    ``app.config.load()``. ``pulse_table``: ``PulseTable`` o ``None``.
    ``runtime``: mapeo opcional ``RUNTIME_CHECKS`` → bool, aportado por el
    Runner/UI; con robot real, su ausencia o un valor distinto de ``True``
    bloquean (falla cerrada). Las calibraciones de ``CALIBRATION_WARNINGS``
    bloquean en ``hardware`` y son advertencias en ``propuesta`` con robot
    real. Función pura: no lee archivos ni toca hardware.
    """
    blockers = []
    warnings = []

    def block(code):
        if code not in blockers:
            blockers.append(code)

    def report():
        return GateReport(tuple(blockers), not blockers, tuple(warnings))

    try:
        cfg = validate(cfg)
    except ValueError:
        return GateReport(("configuracion_autonomia_invalida",), False)
    if not isinstance(app_config, Mapping) or type(app_config.get("simulation")) is not bool:
        return GateReport(("configuracion_aplicacion_sin_simulation",), False)
    simulation = app_config["simulation"]
    mode = cfg["mode"]

    if mode == "off":
        return GateReport(("modo_off",), False)
    if mode == "simulacion" and not simulation:
        block("modo_simulacion_con_aplicacion_real")
    if mode == "hardware" and simulation:
        block("modo_hardware_con_simulacion_activa")
    if mode == "sombra":
        # Sombra solo observa (ObservationPort): no requiere calibraciones de movimiento.
        return report()

    real = not simulation
    moves_real_robot = real and mode in ("propuesta", "hardware")

    # Tabla de pulsos.
    if pulse_table is None:
        block("tabla_pulsos_ausente")
    else:
        if pulse_table.source == "placeholder" and real:
            block("tabla_pulsos_placeholder_con_hardware_real")
        if not pulse_table.usable_patterns():
            block("tabla_pulsos_sin_patrones_utilizables")

    if moves_real_robot:
        if not cfg["hardware_allowed"]:
            block("hardware_no_permitido")
        visual, grip = cfg["visual_feedback"], cfg["grip"]
        missing = {
            "settle_sin_calibrar": not visual["settle_calibrated"],
            "latencia_camara_sin_calibrar": not visual["camera_latency_calibrated"],
            "reposo_visual_sin_calibrar": not visual["rest_calibrated"],
            "x_objetivo_nulo": grip["x_target"] is None,
            "agarre_sin_calibrar": not grip["calibrated"],
            "min_crop_px_nulo": cfg["classifier"]["min_crop_px"] is None,
        }
        for code in CALIBRATION_WARNINGS:
            if missing[code]:
                # hardware: bloqueo estricto. propuesta: advertencia (N5 las mide).
                (block if mode == "hardware" else warnings.append)(code)
        if runtime is None:
            block("estado_de_ejecucion_no_evaluado")
        elif not isinstance(runtime, Mapping):
            block("estado_de_ejecucion_invalido")
        else:
            if set(runtime) - set(RUNTIME_CHECKS):
                block("estado_de_ejecucion_con_claves_desconocidas")
            for key, code in RUNTIME_CHECKS.items():
                if runtime.get(key) is not True:
                    block(code)
    return report()
