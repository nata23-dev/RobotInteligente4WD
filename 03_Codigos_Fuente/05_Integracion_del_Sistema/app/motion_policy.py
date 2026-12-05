"""Política de movimiento fino en modo automático (módulo M10). Lógica pura.

Datos de la operadora (03/12/2026, robot real sobre el suelo; ver
``calibration/pulse_table.json``):

* **Giro:** ≈ 0,23–0,24 °/ms (un pulso de 380 ms ≈ 90°). El paso fino mínimo es
  un pulso de 50 ms ≈ 9–10° (``girar_izquierda`` 9°, ``girar_derecha`` 10°).
* **Laterales** (350 ms): izquierda 7–9 cm con 6–9 cm hacia adelante (diagonal);
  derecha 11 cm con 5 cm hacia atrás y algo de giro. Asimétricos y no fiables
  para alinear con precisión.

Decisiones (normativas para la autonomía; el modo manual no cambia):

1. **La alineación angular automática usa solo giros.** ``izquierda`` y
   ``derecha`` se retiran de TODOS los perfiles de la heurística en automático
   (``AUTONOMOUS_FORBIDDEN_PATTERNS``); el Runner además aborta si alguna vez se
   le pide uno (defensa en profundidad). Quedan disponibles en el modo manual.
2. **Zona muerta angular configurable** (``motion_policy.dead_zone_deg``, por
   defecto 5,5°). Con un paso mínimo ``s`` de 9–10°, un error ``|e| < s/2`` no
   se puede mejorar con un pulso (lo dejaría al otro lado con ``|s − e| > |e|``).
   Con ``d ≥ s/2`` cualquier error que la zona muerta deja corregir cumple
   ``|e| ≥ s/2`` y el pulso mínimo nunca empeora ``|e|``; un error entre ``d`` y
   ``1,5·s`` cae dentro de la zona muerta tras un solo pulso mínimo: no hay ciclo
   límite. Como el paso real varía, se usa el paso medio MAYOR más una
   desviación típica medida: ``(10° + 0,56°)/2 ≈ 5,3°`` → 5,5° (resolución de
   0,5°). En simulación con la tabla medida: 4–4,5° oscilan con frecuencia;
   5° deja ≈ 2 % de sobrepasos amortiguados; 5,5° ≈ 0,3 % (ver
   ``docs/PARAMETROS_GARRA_Y_MOVIMIENTO.md``). La histéresis
   (``hysteresis_deg``, 2° ≈ 2 × resolución de la medición de 1°) evita alternar
   entrar/salir por ruido de la visión.
3. **Conversión ángulo ↔ ``ex``** (pinhole, objeto en el eje de giro de la
   cámara): ``ex = tan(θ) / tan(HFOV/2)`` (con ``x_target`` = 0,5). Necesita el
   campo de visión horizontal de la cámara (``camera_hfov_deg``), que **no se
   ha medido** en el robot real: mientras sea ``null`` la zona muerta angular
   no se aplica y la difusa conserva su ``fuzzy.dead_zone`` (en unidades de
   ``ex``) y su regla de resolución observada. Ningún valor se inventa.
   El robot real gira alrededor de su centro y la cámara está adelantada, así
   que la relación es aproximada para objetos cercanos.

Nada aquí lee archivos ni mueve el robot.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math

LATERAL_PATTERNS = ("izquierda", "derecha")
ROTATION_PATTERNS = ("girar_izquierda", "girar_derecha")
# Patrones que la autonomía nunca ordena (solo modo manual).
AUTONOMOUS_FORBIDDEN_PATTERNS = frozenset(LATERAL_PATTERNS)

# Referencias de la operadora (informativas; la fuente medida es la tabla de pulsos).
MEASURED_ROTATION_DEG_PER_MS = 90.0 / 380.0  # ≈ 0,237 °/ms (1 pulso de 380 ms ≈ 90°)
MEASURED_MIN_STEP_DEG = (9.0, 10.0)  # un pulso de 50 ms

# (paso mínimo medio mayor 10° + std medida 0,56°) / 2 ≈ 5,3° → 5,5°.
DEFAULT_DEAD_ZONE_DEG = 5.5
DEFAULT_HYSTERESIS_DEG = 2.0  # ≈ 2 × resolución de la medición (1°)

_KEYS = ("dead_zone_deg", "hysteresis_deg", "camera_hfov_deg")


def defaults() -> dict:
    """Sección ``motion_policy`` de ``autonomy.local.json`` (valores razonados,
    no calibrados en lazo cerrado; el HFOV queda pendiente de medición)."""
    return {
        "dead_zone_deg": DEFAULT_DEAD_ZONE_DEG,
        "hysteresis_deg": DEFAULT_HYSTERESIS_DEG,
        "camera_hfov_deg": None,
    }


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"motion_policy.{name}: número")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"motion_policy.{name}: número finito entre {low} y {high}")
    return float(value)


def validate(section) -> dict:
    """Valida la sección completa (claves exactas). Devuelve una copia."""
    if not isinstance(section, Mapping) or set(section) != set(_KEYS):
        raise ValueError(f"motion_policy: claves exactas {sorted(_KEYS)}")
    out = {
        "dead_zone_deg": _number(section["dead_zone_deg"], 1.0, 30.0, "dead_zone_deg"),
        "hysteresis_deg": _number(section["hysteresis_deg"], 0.5, 15.0, "hysteresis_deg"),
        "camera_hfov_deg": None,
    }
    if section["camera_hfov_deg"] is not None:
        out["camera_hfov_deg"] = _number(section["camera_hfov_deg"], 20.0, 120.0,
                                         "camera_hfov_deg")
    if out["dead_zone_deg"] + out["hysteresis_deg"] >= 45.0:
        raise ValueError("motion_policy: dead_zone_deg + hysteresis_deg debe ser menor que 45°")
    return out


def deg_to_ex(degrees: float, hfov_deg: float) -> float:
    """Error horizontal normalizado de un objeto desplazado ``degrees`` del eje."""
    return math.tan(math.radians(degrees)) / math.tan(math.radians(hfov_deg) / 2.0)


def ex_to_deg(ex: float, hfov_deg: float) -> float:
    return math.degrees(math.atan(ex * math.tan(math.radians(hfov_deg) / 2.0)))


def dead_zone_ex(policy) -> dict | None:
    """``{"enter", "exit"}`` en unidades de ``ex`` o ``None`` sin HFOV medido."""
    policy = validate(policy)
    hfov = policy["camera_hfov_deg"]
    if hfov is None:
        return None
    enter = deg_to_ex(policy["dead_zone_deg"], hfov)
    exit_ = deg_to_ex(policy["dead_zone_deg"] + policy["hysteresis_deg"], hfov)
    return {"enter": round(enter, 4), "exit": round(min(exit_, 1.0), 4)}


def rotation_min_step_deg(table) -> float | None:
    """Mayor giro medio del pulso mínimo efectivo de los dos giros (tabla).

    ``None`` si la tabla no tiene ambos giros utilizables. No extrapola: usa
    ``PulseTable.predict`` en el mínimo efectivo de cada patrón.
    """
    if table is None:
        return None
    steps = []
    for pattern in ROTATION_PATTERNS:
        minimum = table.min_effective_ms(pattern)
        if minimum is None:
            return None
        prediction = table.predict(pattern, minimum)
        if prediction is None:
            return None
        steps.append(abs(prediction.mean))
    return max(steps)


def check_against_table(policy, table) -> tuple:
    """Advertencias (texto) si la zona muerta es menor que medio paso mínimo."""
    policy = validate(policy)
    step = rotation_min_step_deg(table)
    if step is None:
        return ("motion_policy: sin giros utilizables en la tabla; no se comprueba la zona muerta",)
    if policy["dead_zone_deg"] < step / 2.0:
        return (f"motion_policy.dead_zone_deg={policy['dead_zone_deg']:g}° es menor que la mitad "
                f"del paso mínimo de giro medido ({step:g}°): riesgo de oscilación",)
    return ()


def _profiles_without_laterals(heuristic: dict, notes: list) -> dict:
    """Perfiles de la heurística sin laterales; conserva lo demás de cada perfil."""
    from ai import heuristics  # sección opaca: la valida su propietario (M4)

    reference = heuristics.default_config()["profiles"]
    given = heuristic.get("profiles") or {}
    if not isinstance(given, Mapping):
        raise ValueError("heuristic.profiles: se esperaba un objeto")
    profiles = copy.deepcopy(dict(given))
    for name, entry in reference.items():
        current = copy.deepcopy(dict(profiles.get(name) or {}))
        patterns = list(current.get("patterns", entry["patterns"]))
        kept = [p for p in patterns if p not in AUTONOMOUS_FORBIDDEN_PATTERNS]
        if not kept:
            raise ValueError(f"heuristic.profiles.{name}.patterns: sin laterales no queda "
                             "ningún patrón (la autonomía no usa izquierda/derecha)")
        if "patterns" in current and kept != patterns:
            notes.append(f"heuristic.profiles.{name}: laterales retirados (política M10)")
        current["patterns"] = kept
        profiles[name] = current
    return profiles


def apply(config: Mapping, explicit_fuzzy=(), explicit_heuristic=()) -> tuple:
    """Aplica la política a una configuración de autonomía. Devuelve ``(config, notas)``.

    * Retira siempre los laterales de los perfiles de la heurística.
    * Sin rotaciones en el perfil ``final`` (constante de M3) y sin laterales,
      la difusa no puede corregir ``ex`` fuera del término ``centrado``: si no
      son explícitos, ``realign_ex`` pasa al borde de ``centrado`` y
      ``grip_ex_tolerance`` justo por debajo, para que un desvío durante la
      aproximación vuelva a ALINEAR (giros) en lugar de bloquearse.
    * Con ``camera_hfov_deg`` medido: ``fuzzy.dead_zone`` y
      ``heuristic.ex_tolerance`` salen de la zona muerta angular, salvo que se
      hayan fijado explícitamente.

    ``explicit_*``: claves de primer nivel fijadas a mano (archivo privado o
    escenario de prueba) que nunca se sobrescriben.
    """
    from ai import fuzzy_rules, heuristics

    c = copy.deepcopy(dict(config))
    notes = []
    policy = validate(c.get("motion_policy", defaults()))
    heuristic = c.setdefault("heuristic", {})
    fuzzy = c.setdefault("fuzzy", {})
    explicit_fuzzy, explicit_heuristic = set(explicit_fuzzy), set(explicit_heuristic)
    heuristic["profiles"] = _profiles_without_laterals(heuristic, notes)

    reference = heuristics.default_config()
    fuzzy_terms = (fuzzy.get("ex_terms") or fuzzy_rules.default_config()["ex_terms"])
    centred_edge = float(fuzzy_terms["centrado"][3])
    zone = dead_zone_ex(policy)
    if zone is None:
        notes.append("zona_muerta_angular_inactiva: camera_hfov_deg sin medir; se conserva "
                     "fuzzy.dead_zone (unidades de ex) y la regla de resolución observada")
    else:
        if "dead_zone" not in explicit_fuzzy:
            fuzzy["dead_zone"] = dict(zone)
        if "ex_tolerance" not in explicit_heuristic:
            heuristic["ex_tolerance"] = zone["enter"]
    tolerance = float(heuristic.get("ex_tolerance", reference["ex_tolerance"]))
    grip = float(heuristic.get("grip_ex_tolerance", reference["grip_ex_tolerance"]))
    if "grip_ex_tolerance" not in explicit_heuristic:
        grip = max(tolerance, min(float(reference["grip_ex_tolerance"]), centred_edge - 0.05))
        heuristic["grip_ex_tolerance"] = round(grip, 4)
    if "realign_ex" not in explicit_heuristic:
        realign = max(centred_edge, grip + 0.01)
        heuristic["realign_ex"] = round(realign, 4)
        if realign > centred_edge:
            notes.append("realign_ex por encima del borde de 'centrado': en el perfil final un "
                         "desvío intermedio no tiene corrección (revisar tolerancias)")
    return c, tuple(notes)
