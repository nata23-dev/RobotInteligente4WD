"""Tabla de pulsos (módulo M1): esquema, carga y consulta.

Los motores no tienen PWM de velocidad: el control fino es la duración del
pulso. Esta tabla relaciona duración → efecto MEDIDO por el operador para seis
patrones independientes. Reglas inamovibles:

* Nunca se extrapola: ``predict`` devuelve ``None`` fuera del rango medido.
* ``min_effective_ms`` nulo ⇒ patrón no utilizable; no se inventa un valor.
* ``placeholder`` (valores ficticios) solo se admite con simulación activa.

El archivo de datos ``calibration/pulse_table.json`` lo genera M7a a partir de
mediciones manuales. Este módulo solo lee: no crea ni modifica ese archivo.
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import json
import math
from pathlib import Path
import types

from app.contracts import CORE_PATTERNS, PULSE_MS_MAX, PULSE_MS_MIN

SCHEMA_VERSION = 2
SOURCES = ("placeholder", "measured")
# Traslaciones en cm; giros en grados. La deriva lateral siempre en cm.
PATTERN_UNITS = {
    "adelante": "cm",
    "atras": "cm",
    "izquierda": "cm",
    "derecha": "cm",
    "girar_izquierda": "deg",
    "girar_derecha": "deg",
}
_TOP_KEYS = {
    "schema_version",
    "source",
    "date",
    "operator",
    "surface",
    "battery_note",
    "effect_threshold",
    "measurement_resolution",
    "patterns",
}
_PATTERN_KEYS = {"unit", "min_effective_ms", "points"}
_POINT_KEYS = {"ms", "n", "mean", "std", "drift_mean", "drift_std"}
_UNIT_KEYS = {"cm", "deg"}
MIN_MEASURED_REPETITIONS = 3


def _number(value, name, low=None, high=None, low_open=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: número requerido")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito")
    if low is not None and (value <= low if low_open else value < low):
        raise ValueError(f"{name}: debe ser {'>' if low_open else '≥'} {low}")
    if high is not None and value > high:
        raise ValueError(f"{name}: debe ser ≤ {high}")
    return value


def _ms(value, name):
    if type(value) is not int or not PULSE_MS_MIN <= value <= PULSE_MS_MAX:
        raise ValueError(f"{name}: entero entre {PULSE_MS_MIN} y {PULSE_MS_MAX} ms")
    return value


def _optional_text(value, name):
    if value is not None and (not isinstance(value, str) or len(value) > 200):
        raise ValueError(f"{name}: texto (≤ 200 caracteres) o null")
    return value


def _unit_pair(value, name):
    if not isinstance(value, dict) or set(value) != _UNIT_KEYS:
        raise ValueError(f"{name}: objeto con exactamente 'cm' y 'deg'")
    return {k: _number(value[k], f"{name}.{k}", 0.0, low_open=True) for k in sorted(_UNIT_KEYS)}


def validate(data) -> dict:
    """Valida el JSON de la tabla y devuelve una copia normalizada."""
    if not isinstance(data, dict):
        raise ValueError("Tabla de pulsos: se esperaba un objeto JSON")
    version = data.get("schema_version")
    if type(version) is not int or version not in (1, SCHEMA_VERSION):
        raise ValueError("Tabla de pulsos: versión de esquema no soportada")
    allowed = _TOP_KEYS | ({"notes"} if version == 2 else set())
    if not _TOP_KEYS <= set(data) or not set(data) <= allowed:
        missing = sorted(_TOP_KEYS - set(data))
        unknown = sorted(set(data) - allowed)
        raise ValueError(f"Tabla de pulsos: faltan {missing} / desconocidos {unknown}")
    source = data["source"]
    if source not in SOURCES:
        raise ValueError(f"source: {SOURCES}")
    if not isinstance(data["date"], str):
        raise ValueError("date: texto AAAA-MM-DD")
    try:
        datetime.date.fromisoformat(data["date"])
    except ValueError:
        raise ValueError("date: fecha AAAA-MM-DD válida") from None
    out = {
        "schema_version": version,
        "source": source,
        "date": data["date"],
        "operator": _optional_text(data["operator"], "operator"),
        "surface": _optional_text(data["surface"], "surface"),
        "battery_note": _optional_text(data["battery_note"], "battery_note"),
        "effect_threshold": _unit_pair(data["effect_threshold"], "effect_threshold"),
        "measurement_resolution": _unit_pair(
            data["measurement_resolution"], "measurement_resolution"
        ),
        "patterns": {},
    }
    if "notes" in data:
        notes = data["notes"]
        if (not isinstance(notes, list) or len(notes) > 20
                or any(not isinstance(n, str) or len(n) > 200 for n in notes)):
            raise ValueError("notes: lista de hasta 20 textos de hasta 200 caracteres")
        out["notes"] = list(notes)
    patterns = data["patterns"]
    if not isinstance(patterns, dict):
        raise ValueError("patterns: objeto patrón → mediciones")
    if set(patterns) != set(CORE_PATTERNS):
        missing = sorted(set(CORE_PATTERNS) - set(patterns))
        unknown = sorted(set(patterns) - set(CORE_PATTERNS))
        raise ValueError(
            f"patterns: los seis patrones básicos son obligatorios; faltan {missing}, "
            f"no admitidos {unknown}"
        )
    min_n = MIN_MEASURED_REPETITIONS if source == "measured" else 1
    for name in CORE_PATTERNS:
        entry = patterns[name]
        if not isinstance(entry, dict) or set(entry) != _PATTERN_KEYS:
            raise ValueError(f"patterns.{name}: claves exactas {sorted(_PATTERN_KEYS)}")
        if entry["unit"] != PATTERN_UNITS[name]:
            raise ValueError(f"patterns.{name}.unit debe ser '{PATTERN_UNITS[name]}'")
        if not isinstance(entry["points"], list):
            raise ValueError(f"patterns.{name}.points: lista")
        points = []
        previous = None
        for i, point in enumerate(entry["points"]):
            where = f"patterns.{name}.points[{i}]"
            if not isinstance(point, dict) or set(point) != _POINT_KEYS:
                raise ValueError(f"{where}: claves exactas {sorted(_POINT_KEYS)}")
            ms = _ms(point["ms"], f"{where}.ms")
            if previous is not None and ms <= previous:
                raise ValueError(f"{where}.ms: las duraciones deben ser estrictamente crecientes")
            previous = ms
            if type(point["n"]) is not int or point["n"] < min_n:
                raise ValueError(
                    f"{where}.n: entero ≥ {min_n}"
                    + (" (tabla medida: mínimo 3 repeticiones)" if source == "measured" else "")
                )
            unknown_drift = point["drift_mean"] is None and point["drift_std"] is None
            if version != 2 or not unknown_drift:
                _number(point["drift_mean"], f"{where}.drift_mean")
                _number(point["drift_std"], f"{where}.drift_std", 0.0)
            points.append(
                {
                    "ms": ms,
                    "n": point["n"],
                    "mean": _number(point["mean"], f"{where}.mean"),
                    "std": _number(point["std"], f"{where}.std", 0.0),
                    "drift_mean": None if unknown_drift else float(point["drift_mean"]),
                    "drift_std": None if unknown_drift else float(point["drift_std"]),
                }
            )
        minimum = entry["min_effective_ms"]
        if minimum is not None:
            _ms(minimum, f"patterns.{name}.min_effective_ms")
            if not points:
                raise ValueError(f"patterns.{name}: min_effective_ms sin puntos medidos")
            if not points[0]["ms"] <= minimum <= points[-1]["ms"]:
                raise ValueError(
                    f"patterns.{name}.min_effective_ms: debe estar dentro del rango medido "
                    "(no se extrapola)"
                )
        out["patterns"][name] = {
            "unit": entry["unit"],
            "min_effective_ms": minimum,
            "points": points,
        }
    return out


@dataclass(frozen=True)
class Prediction:
    """Efecto esperado por interpolación lineal entre puntos medidos."""

    pattern: str
    ms: int
    unit: str  # 'cm' | 'deg' (la deriva siempre en cm)
    mean: float
    std: float  # interpolación lineal de las desviaciones (aproximación)
    drift_mean: float | None
    drift_std: float | None
    exact: bool  # True si ms coincide con un punto medido
    effective: bool  # ms ≥ min_effective_ms
    source: str  # 'placeholder' | 'measured'


class PulseTable:
    """Vista de solo lectura de una tabla de pulsos validada."""

    __slots__ = ("_data",)

    def __init__(self, data):
        valid = validate(data)
        for entry in valid["patterns"].values():
            entry["points"] = tuple(types.MappingProxyType(p) for p in entry["points"])
        valid["patterns"] = types.MappingProxyType(
            {k: types.MappingProxyType(v) for k, v in valid["patterns"].items()}
        )
        object.__setattr__(self, "_data", types.MappingProxyType(valid))

    def __setattr__(self, name, value):
        raise AttributeError("PulseTable es de solo lectura")

    @classmethod
    def load(cls, path) -> "PulseTable":
        """Lee y valida ``path``. No escribe nada; archivo ausente ⇒ error."""
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"No existe la tabla de pulsos {path.name}; se genera con M7a a partir "
                "de mediciones manuales"
            ) from None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Tabla de pulsos: JSON inválido ({exc.msg})") from None
        return cls(data)

    @classmethod
    def placeholder(cls) -> "PulseTable":
        """Tabla FICTICIA, solo para simulación y pruebas.

        Las cifras son arbitrarias (no proceden de ninguna medición) y su
        ``source`` es ``placeholder``; ``allowed_for(False)`` es falso.
        """
        def points(scale, drift):
            return [
                {"ms": ms, "n": 1, "mean": round(scale * ms / 100.0, 3), "std": 0.0,
                 "drift_mean": round(drift * ms / 100.0, 3), "drift_std": 0.0}
                for ms in (50, 100, 200, 400, 700)
            ]

        patterns = {}
        for name in CORE_PATTERNS:
            unit = PATTERN_UNITS[name]
            patterns[name] = {
                "unit": unit,
                "min_effective_ms": 100,
                "points": points(2.0 if unit == "cm" else 8.0, 0.2),
            }
        return cls(
            {
                "schema_version": 1,  # El fixture histórico conserva exactamente el esquema v1.
                "source": "placeholder",
                "date": "2026-11-29",
                "operator": None,
                "surface": None,
                "battery_note": "FICTICIA: valores arbitrarios, no medidos",
                "effect_threshold": {"cm": 0.5, "deg": 2.0},
                "measurement_resolution": {"cm": 0.5, "deg": 1.0},
                "patterns": patterns,
            }
        )

    @property
    def source(self) -> str:
        return self._data["source"]

    @property
    def date(self) -> str:
        return self._data["date"]

    @property
    def effect_threshold(self):
        return self._data["effect_threshold"]

    @property
    def measurement_resolution(self):
        return self._data["measurement_resolution"]

    def _pattern(self, pattern):
        if pattern not in CORE_PATTERNS:
            raise ValueError(f"Patrón no admitido en la tabla: {pattern!r}")
        return self._data["patterns"][pattern]

    def unit(self, pattern) -> str:
        return self._pattern(pattern)["unit"]

    def min_effective_ms(self, pattern) -> int | None:
        return self._pattern(pattern)["min_effective_ms"]

    def usable_patterns(self) -> tuple:
        return tuple(p for p in CORE_PATTERNS if self.min_effective_ms(p) is not None)

    def measured_range(self, pattern) -> tuple | None:
        points = self._pattern(pattern)["points"]
        if not points:
            return None
        return (points[0]["ms"], points[-1]["ms"])

    def predict(self, pattern, ms) -> Prediction | None:
        """Interpolación lineal SOLO dentro del rango medido; fuera ⇒ ``None``.

        También ``None`` si el patrón no es utilizable. Nunca extrapola.
        """
        entry = self._pattern(pattern)
        if type(ms) is not int:
            raise TypeError("ms: entero")
        minimum = entry["min_effective_ms"]
        points = entry["points"]
        if minimum is None or not points:
            return None
        if not points[0]["ms"] <= ms <= points[-1]["ms"]:
            return None
        fields = ("mean", "std", "drift_mean", "drift_std")
        for i, point in enumerate(points):
            if point["ms"] == ms:
                values = {f: point[f] for f in fields}
                exact = True
                break
            if point["ms"] > ms:
                low, high = points[i - 1], point
                t = (ms - low["ms"]) / (high["ms"] - low["ms"])
                values = {f: (None if low[f] is None or high[f] is None
                              else low[f] + t * (high[f] - low[f])) for f in fields}
                exact = False
                break
        return Prediction(
            pattern=pattern,
            ms=ms,
            unit=entry["unit"],
            exact=exact,
            effective=ms >= minimum,
            source=self.source,
            **values,
        )

    def allowed_for(self, app_simulation) -> bool:
        """``placeholder`` solo con simulación activa; ``measured`` siempre."""
        if type(app_simulation) is not bool:
            raise TypeError("app_simulation: booleano")
        return self.source == "measured" or app_simulation

    def to_jsonable(self) -> dict:
        def plain(v):
            if isinstance(v, types.MappingProxyType) or isinstance(v, dict):
                return {k: plain(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [plain(x) for x in v]
            return v

        return plain(self._data)
