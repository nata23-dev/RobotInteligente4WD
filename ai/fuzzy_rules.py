"""Base de conocimiento del controlador difuso (módulo M3).

Contiene, como lógica pura y sin E/S:

* las variables lingüísticas y el orden fijo de sus términos;
* la tabla única ``SIGN_TO_PATTERN`` (signo de ``ex`` → patrón);
* los patrones que cada perfil puede disparar (``PROFILE_PATTERNS``);
* la base de reglas Mamdani (``RULES``) con ``rule_id`` estable;
* ``default_config()`` y ``validate_config()`` de la sección opaca ``fuzzy``
  de ``autonomy.local.json``.

Todos los parámetros numéricos son **valores iniciales de diseño, no
mediciones**: ``default_config()["calibrated"] is False``. El sentido físico real
de cada patrón y la relación ms ↔ desplazamiento se verifican en pruebas
físicas posteriores (M7/M7a), nunca aquí.

Normativo: ``docs/LOGICA_DIFUSA.md``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import numbers
import types

import numpy as np

from app.contracts import CORE_PATTERNS, PROFILES, PULSE_MS_MAX, PULSE_MS_MIN

SCHEMA = 1

# ---------------------------------------------------------------------------
# Variables lingüísticas (el orden de los términos es fijo y significativo:
# los adyacentes deben solaparse)
# ---------------------------------------------------------------------------

VAR_EX = "ex"
# Signo nítido de ex (0/1): permite reglas finas cuyo antecedente es "centrado"
# sin que puedan proponer nunca el lado contrario.
VAR_SIGN = "signo"
VAR_PROXIMITY = "proximidad"
VAR_OVERSHOOT = "sobrepaso"
VAR_PROFILE = "perfil"
VAR_DURATION = "duracion"

EX_TERMS = ("izq_lejos", "izq_cerca", "centrado", "der_cerca", "der_lejos")
PROXIMITY_TERMS = ("lejos", "media", "cerca", "en_rango")
DURATION_TERMS = ("muy_corta", "corta", "media", "larga")
OVERSHOOT_TERMS = ("no", "si")
SIGN_TERMS = ("izq", "der")

EX_UNIVERSE = (-2.0, 2.0)
PROXIMITY_UNIVERSE = (0.0, 1.0)
# La duración se define como fracción del tope del universo; el controlador la
# escala a milisegundos en cada decisión ([0, tope] ms).
DURATION_UNIVERSE = (0.0, 1.0)

# Solapamiento mínimo entre términos adyacentes: altura de la intersección
# (máximo de min(μa, μb)) ≥ 0,2.
MIN_OVERLAP = 0.2
# Rejilla con la que se comprueban cobertura y solapamiento al validar.
_CHECK_POINTS = 4001

# ---------------------------------------------------------------------------
# Tabla única signo → patrón
# ---------------------------------------------------------------------------

# ``ex < 0`` significa que el objeto está a la IZQUIERDA del objetivo de la
# garra (contrato TargetEstimate). Se supone que para centrarlo el robot debe
# desplazarse o girar hacia la izquierda.
# PENDIENTE DE VERIFICACIÓN FÍSICA: el sentido real de cada patrón (qué hace
# de verdad "izquierda" o "girar_izquierda" con el montaje definitivo de la
# cámara) solo se comprueba en pruebas físicas. Si resultara invertido, se
# corrige AQUÍ y en ningún otro sitio.
SIGN_TO_PATTERN = types.MappingProxyType({
    "izq": types.MappingProxyType({"lateral": "izquierda", "giro": "girar_izquierda"}),
    "der": types.MappingProxyType({"lateral": "derecha", "giro": "girar_derecha"}),
})
LEFT_PATTERNS = frozenset(SIGN_TO_PATTERN["izq"].values())
RIGHT_PATTERNS = frozenset(SIGN_TO_PATTERN["der"].values())

# ---------------------------------------------------------------------------
# Perfiles (constantes de código; no editables por JSON)
# ---------------------------------------------------------------------------

# Patrones que cada perfil puede llegar a disparar. La intersección real con
# ``caps.allowed_patterns`` y ``min_effective_ms`` se hace en cada decisión.
PROFILE_PATTERNS = types.MappingProxyType({
    "busqueda": ("adelante", "izquierda", "derecha", "girar_izquierda", "girar_derecha"),
    "reconocimiento": ("adelante", "izquierda", "derecha", "girar_izquierda", "girar_derecha"),
    "alineacion": ("izquierda", "derecha", "girar_izquierda", "girar_derecha"),
    "aproximacion": CORE_PATTERNS,
    # En "final" solo avance corto y correcciones finas (sin giros).
    "final": ("adelante", "atras", "izquierda", "derecha"),
    "marcador": CORE_PATTERNS,
})
# Perfiles en los que la proximidad desconocida NO bloquea (solo se usa ``ex``).
PROXIMITY_OPTIONAL = frozenset({"reconocimiento", "alineacion"})
# Perfiles en los que existe el estado ``en_rango``.
EN_RANGO_PROFILES = frozenset({"aproximacion", "final", "marcador"})

# ---------------------------------------------------------------------------
# Reglas
# ---------------------------------------------------------------------------

KIND_CORRECTION = "correccion"  # lateral/giro según ex; se apaga en zona muerta
KIND_ADVANCE = "avance"  # adelante según proximidad
KIND_RECOVERY = "recuperacion"  # atras ante sobrepaso
RULE_KINDS = (KIND_CORRECTION, KIND_ADVANCE, KIND_RECOVERY)


@dataclass(frozen=True)
class Rule:
    """Regla Mamdani: SI a1 Y a2 … ENTONCES patrón con duración ``duration``.

    ``antecedents``: tupla de (variable, término). ``weight`` ∈ (0, 1] multiplica
    la fuerza (regla de respaldo con menos prioridad). La fuerza es
    ``weight × min(grados)``.
    """

    rule_id: str
    antecedents: tuple
    pattern: str
    duration: str
    weight: float
    kind: str
    description: str

    @property
    def consequent(self) -> str:
        return f"{self.pattern}/{self.duration}"


def _side_rules(side: str) -> list:
    """Reglas de corrección de un lado; el patrón sale de ``SIGN_TO_PATTERN``."""
    lateral = SIGN_TO_PATTERN[side]["lateral"]
    giro = SIGN_TO_PATTERN[side]["giro"]
    lejos, cerca = f"{side}_lejos", f"{side}_cerca"
    word = "izquierda" if side == "izq" else "derecha"
    return [
        Rule(f"giro_{side}_lejos", ((VAR_EX, lejos),), giro, "larga", 1.0,
             KIND_CORRECTION, f"Error grande a la {word}: giro largo"),
        Rule(f"giro_{side}_transicion", ((VAR_EX, lejos), (VAR_EX, cerca)), giro, "corta",
             1.0, KIND_CORRECTION, f"Error entre grande y pequeño a la {word}: giro corto"),
        Rule(f"giro_{side}_respaldo", ((VAR_EX, cerca),), giro, "muy_corta", 0.4,
             KIND_CORRECTION,
             f"Respaldo: error pequeño a la {word} sin lateral utilizable: giro muy corto"),
        Rule(f"giro_{side}_lejos_en_rango", ((VAR_EX, lejos), (VAR_PROXIMITY, "en_rango")),
             giro, "muy_corta", 1.0, KIND_CORRECTION,
             f"Error grande a la {word} con el objeto en rango: giro muy corto"),
        Rule(f"lateral_{side}_fino", ((VAR_SIGN, side), (VAR_EX, "centrado")), lateral,
             "muy_corta", 1.0, KIND_CORRECTION,
             f"Error mínimo a la {word}: desplazamiento lateral muy corto"),
        Rule(f"lateral_{side}_cerca", ((VAR_EX, cerca),), lateral, "corta", 1.0,
             KIND_CORRECTION, f"Error pequeño a la {word}: desplazamiento lateral corto"),
        Rule(f"lateral_{side}_respaldo", ((VAR_EX, lejos),), lateral, "media", 0.5,
             KIND_CORRECTION,
             f"Respaldo: error grande a la {word} sin giro permitido: lateral medio"),
        Rule(f"lateral_{side}_en_rango", ((VAR_EX, cerca), (VAR_PROXIMITY, "en_rango")),
             lateral, "muy_corta", 1.0, KIND_CORRECTION,
             f"Error pequeño a la {word} ya en rango de agarre: lateral muy corto"),
    ]


def _build_rules() -> tuple:
    rules = _side_rules("izq") + _side_rules("der") + [
        Rule("avance_lejos", ((VAR_EX, "centrado"), (VAR_PROXIMITY, "lejos"),
                              (VAR_OVERSHOOT, "no")),
             "adelante", "larga", 1.0, KIND_ADVANCE, "Centrado y lejos: avance largo"),
        Rule("avance_media", ((VAR_EX, "centrado"), (VAR_PROXIMITY, "media"),
                              (VAR_OVERSHOOT, "no")),
             "adelante", "corta", 1.0, KIND_ADVANCE, "Centrado y a media distancia: avance corto"),
        Rule("avance_cerca", ((VAR_EX, "centrado"), (VAR_PROXIMITY, "cerca"),
                              (VAR_OVERSHOOT, "no")),
             "adelante", "muy_corta", 1.0, KIND_ADVANCE, "Centrado y cerca: avance muy corto"),
        Rule("retroceso_sobrepaso_en_rango", ((VAR_OVERSHOOT, "si"),
                                              (VAR_PROXIMITY, "en_rango")),
             "atras", "corta", 1.0, KIND_RECOVERY, "Sobrepaso en rango: retroceso corto"),
        Rule("retroceso_sobrepaso_cerca", ((VAR_OVERSHOOT, "si"), (VAR_PROXIMITY, "cerca")),
             "atras", "muy_corta", 1.0, KIND_RECOVERY, "Sobrepaso cerca: retroceso muy corto"),
        Rule("retroceso_sobrepaso_media", ((VAR_OVERSHOOT, "si"), (VAR_PROXIMITY, "media")),
             "atras", "muy_corta", 0.5, KIND_RECOVERY,
             "Sobrepaso con el objeto ya a media distancia: retroceso muy corto (respaldo)"),
    ]
    return tuple(sorted(rules, key=lambda r: r.rule_id))


RULES = _build_rules()

_VARIABLE_TERMS = {
    VAR_EX: EX_TERMS,
    VAR_PROXIMITY: PROXIMITY_TERMS,
    VAR_OVERSHOOT: OVERSHOOT_TERMS,
    VAR_SIGN: SIGN_TERMS,
}


def check_rules(rules=RULES) -> None:
    """Coherencia estructural de la base de reglas (ValueError en español)."""
    seen = set()
    for rule in rules:
        if not rule.rule_id or len(rule.rule_id) > 64:
            raise ValueError(f"regla {rule.rule_id!r}: rule_id vacío o de más de 64 caracteres")
        if rule.rule_id in seen:
            raise ValueError(f"regla {rule.rule_id!r}: rule_id repetido")
        seen.add(rule.rule_id)
        if not rule.antecedents:
            raise ValueError(f"regla {rule.rule_id}: sin antecedentes")
        for variable, term in rule.antecedents:
            if term not in _VARIABLE_TERMS.get(variable, ()):
                raise ValueError(f"regla {rule.rule_id}: término inexistente {variable}/{term}")
        if rule.pattern not in CORE_PATTERNS:
            raise ValueError(f"regla {rule.rule_id}: patrón desconocido {rule.pattern!r}")
        if rule.duration not in DURATION_TERMS:
            raise ValueError(f"regla {rule.rule_id}: duración desconocida {rule.duration!r}")
        if not 0.0 < rule.weight <= 1.0:
            raise ValueError(f"regla {rule.rule_id}: peso fuera de (0, 1]")
        if rule.kind not in RULE_KINDS:
            raise ValueError(f"regla {rule.rule_id}: tipo desconocido {rule.kind!r}")
        # Invariante de signo: una regla con un término izquierdo nunca propone
        # un patrón derecho, y viceversa.
        sides = {t.split("_")[0] for v, t in rule.antecedents if v in (VAR_EX, VAR_SIGN)}
        if "izq" in sides and rule.pattern in RIGHT_PATTERNS:
            raise ValueError(f"regla {rule.rule_id}: antecedente izquierdo con patrón derecho")
        if "der" in sides and rule.pattern in LEFT_PATTERNS:
            raise ValueError(f"regla {rule.rule_id}: antecedente derecho con patrón izquierdo")
        if rule.pattern in LEFT_PATTERNS | RIGHT_PATTERNS:
            if rule.kind != KIND_CORRECTION:
                raise ValueError(f"regla {rule.rule_id}: lateral/giro solo en reglas de corrección")
            # Toda regla lateral/giro debe estar anclada a un lado.
            if not sides & {"izq", "der"}:
                raise ValueError(f"regla {rule.rule_id}: lateral/giro sin antecedente de lado")


check_rules()

# ---------------------------------------------------------------------------
# Funciones de pertenencia
# ---------------------------------------------------------------------------


def trapezoid(x, a, b, c, d):
    """Trapezoide [a, b, c, d] (triángulo si b == c; hombro si a == b o c == d).

    Acepta escalares o arrays de NumPy; devuelve grados en [0, 1].
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    out[(x >= b) & (x <= c)] = 1.0
    if b > a:
        rising = (x > a) & (x < b)
        out[rising] = (x[rising] - a) / (b - a)
    if d > c:
        falling = (x > c) & (x < d)
        out[falling] = (d - x[falling]) / (d - c)
    return out


def trapezoid_scalar(x: float, a: float, b: float, c: float, d: float) -> float:
    """Misma función que ``trapezoid`` para un escalar (Python puro, más rápida)."""
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    if c < x < d:
        return (d - x) / (d - c)
    return 0.0


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

_TOP_KEYS = (
    "schema",
    "calibrated",
    "ex_terms",
    "proximity_terms",
    "duration_terms",
    "dead_zone",
    "negligible_fraction",
    "profiles",
    "anti_oscillation_factor",
    "min_progress",
    "reinforcement_factor",
    "overshoot",
    "en_rango",
    "resolution_fraction",
    "universe_points",
)


def default_config() -> dict:
    """Valores iniciales de diseño (NO mediciones); todo ``calibrated: False``."""
    return {
        "schema": SCHEMA,
        "calibrated": False,
        # Trapezoides [a, b, c, d] sobre ex ∈ [-2, 2]; simétricos respecto a 0.
        "ex_terms": {
            "izq_lejos": [-2.0, -2.0, -0.8, -0.35],
            "izq_cerca": [-0.8, -0.45, -0.25, -0.03],
            "centrado": [-0.25, -0.05, 0.05, 0.25],
            "der_cerca": [0.03, 0.25, 0.45, 0.8],
            "der_lejos": [0.35, 0.8, 2.0, 2.0],
        },
        # Trapezoides sobre proximidad ∈ [0, 1] (0 lejos … 1 en rango).
        "proximity_terms": {
            "lejos": [0.0, 0.0, 0.2, 0.45],
            "media": [0.2, 0.45, 0.45, 0.7],
            "cerca": [0.45, 0.7, 0.75, 0.92],
            "en_rango": [0.75, 0.92, 1.0, 1.0],
        },
        # Trapezoides sobre la FRACCIÓN del tope del universo [0, 1].
        "duration_terms": {
            "muy_corta": [0.0, 0.0, 0.1, 0.3],
            "corta": [0.1, 0.3, 0.3, 0.5],
            "media": [0.3, 0.5, 0.5, 0.75],
            "larga": [0.5, 0.75, 1.0, 1.0],
        },
        # Histéresis de la zona muerta sobre |ex|: entrar < salir.
        "dead_zone": {"enter": 0.06, "exit": 0.12},
        # Centroide < fracción × min_efectivo ⇒ magnitud despreciable (zona muerta).
        "negligible_fraction": 0.25,
        # Tope por perfil (ms) y reducción relativa del tope con la proximidad:
        # tope = min(caps.max_ms, max_ms) × (1 − proximity_reduction × proximidad).
        "profiles": {
            "busqueda": {"max_ms": 450, "proximity_reduction": 0.3},
            "reconocimiento": {"max_ms": 300, "proximity_reduction": 0.4},
            "alineacion": {"max_ms": 300, "proximity_reduction": 0.4},
            "aproximacion": {"max_ms": 350, "proximity_reduction": 0.6},
            "final": {"max_ms": 200, "proximity_reduction": 0.5},
            "marcador": {"max_ms": 300, "proximity_reduction": 0.6},
        },
        # Tras un sobrepaso de signo de ex, el tope siguiente es last.ms × factor
        # (sin bajar del mínimo efectivo del patrón ni subir del tope del universo).
        "anti_oscillation_factor": 0.5,
        # Cambio mínimo para considerar que el pulso anterior tuvo efecto.
        "min_progress": {"ex": 0.03, "proximity": 0.02},
        # Escalón de refuerzo sin efecto: hasta last.ms × factor (nunca sobre el tope).
        "reinforcement_factor": 1.5,
        # Sobrepaso de proximidad: tras "adelante" con proximidad ≥ min_proximity,
        # la proximidad cae al menos min_drop (el objeto pasó bajo la cámara).
        "overshoot": {"min_proximity": 0.75, "min_drop": 0.05},
        # en_rango: grado de en_rango ≥ min_degree y |ex| ≤ ex_tolerance.
        "en_rango": {"ex_tolerance": 0.08, "min_degree": 0.5},
        # Resolución observada: si el pulso anterior fue de duración mínima
        # efectiva, de la misma familia (lateral o giro), y cambió ex en Δ, un
        # error |ex| ≤ resolution_fraction × Δ no se puede mejorar (rebotaría al
        # otro lado) ⇒ zona muerta. Evita ciclos límite sin estado interno.
        "resolution_fraction": 0.5,
        # Puntos del universo discretizado de la duración (≥ 141).
        "universe_points": 201,
    }


def _num(value, key, low=None, high=None, low_open=False, high_open=False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{key}: se esperaba un número")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{key}: valor no finito (NaN o infinito)")
    if low is not None and (value < low or (low_open and value == low)):
        raise ValueError(f"{key}: valor fuera de rango (mínimo {low}): {value}")
    if high is not None and (value > high or (high_open and value == high)):
        raise ValueError(f"{key}: valor fuera de rango (máximo {high}): {value}")
    return value


def _int(value, key, low, high) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{key}: se esperaba un entero")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{key}: entero fuera de rango [{low}, {high}]: {value}")
    return value


def _exact_keys(section, expected, key) -> None:
    if not isinstance(section, dict):
        raise ValueError(f"{key}: se esperaba un objeto")
    missing = [k for k in expected if k not in section]
    unknown = sorted(str(k) for k in section if k not in expected)
    if missing or unknown:
        raise ValueError(f"{key}: faltan {missing} / desconocidos {unknown}")


def _terms(section, names, universe, key) -> dict:
    """Valida un conjunto de términos: forma, orden, universo, cobertura y solapamiento."""
    _exact_keys(section, names, key)
    lo, hi = universe
    out = {}
    for name in names:
        points = section[name]
        term_key = f"{key}.{name}"
        if not isinstance(points, list) or len(points) != 4:
            raise ValueError(f"{term_key}: se esperaba una lista [a, b, c, d]")
        values = [_num(p, f"{term_key}[{i}]", lo, hi) for i, p in enumerate(points)]
        if not values[0] <= values[1] <= values[2] <= values[3]:
            raise ValueError(f"{term_key}: los puntos deben cumplir a ≤ b ≤ c ≤ d")
        if values[0] == values[3]:
            raise ValueError(f"{term_key}: soporte vacío (a == d)")
        out[name] = values
    grid = np.linspace(lo, hi, _CHECK_POINTS)
    degrees = [trapezoid(grid, *out[name]) for name in names]
    total = np.max(np.vstack(degrees), axis=0)
    if np.any(total <= 0.0):
        bad = float(grid[int(np.argmax(total <= 0.0))])
        raise ValueError(f"{key}: cobertura incompleta del universo (sin término en {bad:.4f})")
    for left, right, d_left, d_right in zip(names, names[1:], degrees, degrees[1:]):
        overlap = float(np.max(np.minimum(d_left, d_right)))
        if overlap < MIN_OVERLAP:
            raise ValueError(
                f"{key}.{left}/{right}: solapamiento {overlap:.3f} menor que {MIN_OVERLAP}"
            )
    return out


def validate_config(cfg) -> dict:
    """Valida la sección ``fuzzy`` y devuelve una copia normalizada.

    ``None`` o ``{}`` ⇒ ``default_config()``. Las claves de primer nivel que
    falten toman su valor por defecto; dentro de cada sección presente las
    claves deben ser exactas (un término que falte se rechaza). Nunca se
    corrige un valor inválido en silencio: ``ValueError`` con la clave exacta.
    """
    if cfg is None:
        return default_config()
    if not isinstance(cfg, dict):
        raise ValueError("fuzzy: se esperaba un objeto")
    unknown = sorted(str(k) for k in cfg if k not in _TOP_KEYS)
    if unknown:
        raise ValueError(f"fuzzy: claves desconocidas {unknown}")
    base = default_config()
    base.update(copy.deepcopy(cfg))
    c = base
    out = {}
    out["schema"] = _int(c["schema"], "fuzzy.schema", SCHEMA, SCHEMA)
    if type(c["calibrated"]) is not bool:
        raise ValueError("fuzzy.calibrated: se esperaba booleano")
    out["calibrated"] = c["calibrated"]

    out["ex_terms"] = _terms(c["ex_terms"], EX_TERMS, EX_UNIVERSE, "fuzzy.ex_terms")
    for name, points in out["ex_terms"].items():
        # Invariante de signo: los términos de un lado no invaden el otro.
        if name.startswith("izq_") and points[3] > 0.0:
            raise ValueError(f"fuzzy.ex_terms.{name}: un término izquierdo debe terminar en ex ≤ 0")
        if name.startswith("der_") and points[0] < 0.0:
            raise ValueError(f"fuzzy.ex_terms.{name}: un término derecho debe empezar en ex ≥ 0")
    out["proximity_terms"] = _terms(
        c["proximity_terms"], PROXIMITY_TERMS, PROXIMITY_UNIVERSE, "fuzzy.proximity_terms"
    )
    out["duration_terms"] = _terms(
        c["duration_terms"], DURATION_TERMS, DURATION_UNIVERSE, "fuzzy.duration_terms"
    )

    dz = c["dead_zone"]
    _exact_keys(dz, ("enter", "exit"), "fuzzy.dead_zone")
    enter = _num(dz["enter"], "fuzzy.dead_zone.enter", 0.0, 1.0)
    exit_ = _num(dz["exit"], "fuzzy.dead_zone.exit", 0.0, 1.0)
    if not enter < exit_:
        raise ValueError("fuzzy.dead_zone: el umbral de entrada debe ser menor que el de salida")
    out["dead_zone"] = {"enter": enter, "exit": exit_}

    out["negligible_fraction"] = _num(
        c["negligible_fraction"], "fuzzy.negligible_fraction", 0.0, 1.0, high_open=True
    )

    profiles = c["profiles"]
    _exact_keys(profiles, PROFILES, "fuzzy.profiles")
    out["profiles"] = {}
    for profile in PROFILES:
        key = f"fuzzy.profiles.{profile}"
        entry = profiles[profile]
        _exact_keys(entry, ("max_ms", "proximity_reduction"), key)
        out["profiles"][profile] = {
            "max_ms": _int(entry["max_ms"], f"{key}.max_ms", PULSE_MS_MIN, PULSE_MS_MAX),
            "proximity_reduction": _num(
                entry["proximity_reduction"], f"{key}.proximity_reduction", 0.0, 0.9
            ),
        }

    out["anti_oscillation_factor"] = _num(
        c["anti_oscillation_factor"], "fuzzy.anti_oscillation_factor", 0.1, 1.0
    )
    mp = c["min_progress"]
    _exact_keys(mp, ("ex", "proximity"), "fuzzy.min_progress")
    out["min_progress"] = {
        "ex": _num(mp["ex"], "fuzzy.min_progress.ex", 0.0, 1.0, low_open=True),
        "proximity": _num(mp["proximity"], "fuzzy.min_progress.proximity", 0.0, 1.0,
                          low_open=True),
    }
    out["reinforcement_factor"] = _num(
        c["reinforcement_factor"], "fuzzy.reinforcement_factor", 1.0, 3.0
    )
    ov = c["overshoot"]
    _exact_keys(ov, ("min_proximity", "min_drop"), "fuzzy.overshoot")
    out["overshoot"] = {
        "min_proximity": _num(ov["min_proximity"], "fuzzy.overshoot.min_proximity", 0.0, 1.0),
        "min_drop": _num(ov["min_drop"], "fuzzy.overshoot.min_drop", 0.0, 1.0, low_open=True),
    }
    er = c["en_rango"]
    _exact_keys(er, ("ex_tolerance", "min_degree"), "fuzzy.en_rango")
    out["en_rango"] = {
        "ex_tolerance": _num(er["ex_tolerance"], "fuzzy.en_rango.ex_tolerance", 0.0, 1.0),
        "min_degree": _num(er["min_degree"], "fuzzy.en_rango.min_degree", 0.0, 1.0,
                           low_open=True),
    }
    out["resolution_fraction"] = _num(
        c["resolution_fraction"], "fuzzy.resolution_fraction", 0.0, 1.0, low_open=True
    )
    out["universe_points"] = _int(c["universe_points"], "fuzzy.universe_points", 141, 2001)
    return out
