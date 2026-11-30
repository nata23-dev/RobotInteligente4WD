"""Controlador difuso Mamdani con duración continua de pulso (módulo M3).

Decide **qué patrón** de movimiento y **cuántos milisegundos** debe durar el
pulso siguiente a partir de ``FuzzyInput`` (contratos v1, ``app/contracts.py``).
Los motores no tienen PWM de velocidad: el control fino es la duración.

Inferencia: AND = mínimo, implicación = mínimo (recorte), agregación = máximo y
defuzzificación por **centroide** sobre el universo discretizado ``[0, tope]``.
El patrón se elige por la activación acumulada (``pattern_scores``) y la
duración es el centroide del consecuente agregado **del patrón ganador**; no se
elige entre duraciones fijas.

Lógica pura: sin E/S, sin reloj, sin azar, sin hilos y sin estado mutable. Todo
el contexto temporal llega en ``FuzzyInput.last``. Misma entrada ⇒ misma salida.

Sustituye al antiguo ``Protocol`` ``FuzzyControl.decide(observation)`` que no
correspondía a los contratos v1 y no tenía usuarios (ver docs/LOGICA_DIFUSA.md).

Parámetros: sección opaca ``fuzzy`` de ``autonomy.local.json``, validada por
``ai.fuzzy_rules.validate_config``. Son valores iniciales de diseño, **no
calibrados**; el sentido físico de cada patrón está pendiente de pruebas físicas.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import types

import numpy as np

from app.contracts import (
    CORE_PATTERNS,
    PULSE_MS_MAX,
    PULSE_MS_MIN,
    FuzzyInput,
    FuzzyOutput,
    FuzzyTrace,
    MotionRequest,
    RuleFiring,
)
from ai import fuzzy_rules as fr
from ai.fuzzy_rules import default_config, validate_config  # noqa: F401  (API pública)

__all__ = [
    "FuzzyController",
    "default_config",
    "validate_config",
    "ADJUSTMENTS",
]

# ---------------------------------------------------------------------------
# Nombres fijos de los ajustes registrados en FuzzyTrace.adjustments
# ---------------------------------------------------------------------------

ADJ_NO_PROXIMITY = "sin_proximidad"
ADJ_NO_PATTERN = "sin_patron_utilizable"
ADJ_HYSTERESIS = "histeresis_salida_zona_muerta"
ADJ_OVERSHOOT = "sobrepaso_detectado"
ADJ_ANTI_OSC = "anti_oscilacion"
ADJ_REINFORCE = "refuerzo_sin_efecto"
ADJ_LIMITED = "limitado_por_tope"
ADJ_NEGLIGIBLE = "magnitud_despreciable"
ADJ_RAISED = "elevado_a_minimo_efectivo"
ADJ_INSUFFICIENT = "minimo_efectivo_supera_tope"
ADJ_UNKNOWN_PROXIMITY_CAP = "tope_con_proximidad_desconocida"
ADJ_RESOLUTION = "error_bajo_resolucion"

ADJUSTMENTS = (
    ADJ_NO_PROXIMITY,
    ADJ_NO_PATTERN,
    ADJ_HYSTERESIS,
    ADJ_OVERSHOOT,
    ADJ_ANTI_OSC,
    ADJ_REINFORCE,
    ADJ_LIMITED,
    ADJ_NEGLIGIBLE,
    ADJ_RAISED,
    ADJ_INSUFFICIENT,
    ADJ_UNKNOWN_PROXIMITY_CAP,
    ADJ_RESOLUTION,
)

# Familias para la resolución observada (los dos lados de un mismo mecanismo).
_FAMILY = {}
for _side in fr.SIGN_TO_PATTERN.values():
    _FAMILY[_side["lateral"]] = "lateral"
    _FAMILY[_side["giro"]] = "giro"
_PATTERN_ORDER = {p: i for i, p in enumerate(CORE_PATTERNS)}


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _round_half_up(value: float) -> int:
    """Redondeo determinista (0,5 hacia arriba) para valores ≥ 0."""
    return int(math.floor(value + 0.5))


class FuzzyController:
    """``FuzzyController(config)(fuzzy_input) -> FuzzyOutput``.

    ``config``: sección ``fuzzy`` de ``autonomy.local.json`` (``None``/``{}`` ⇒
    valores por defecto). Se valida al construir; una configuración inválida
    lanza ``ValueError`` con la clave exacta. La instancia es inmutable.
    """

    __slots__ = ("_cfg", "_terms", "_fraction", "_duration_degrees")

    def __init__(self, config: Mapping | None = None):
        if config is not None and not isinstance(config, Mapping):
            raise ValueError("fuzzy: se esperaba un objeto")
        cfg = validate_config(dict(config) if config is not None else None)
        object.__setattr__(self, "_cfg", _deep_freeze(cfg))
        object.__setattr__(self, "_terms", types.MappingProxyType({
            fr.VAR_EX: tuple((t, tuple(cfg["ex_terms"][t])) for t in fr.EX_TERMS),
            fr.VAR_PROXIMITY: tuple(
                (t, tuple(cfg["proximity_terms"][t])) for t in fr.PROXIMITY_TERMS
            ),
            fr.VAR_DURATION: tuple(
                (t, tuple(cfg["duration_terms"][t])) for t in fr.DURATION_TERMS
            ),
        }))

        # Universo de la duración en fracción del tope y grados de cada término,
        # calculados una vez (arrays de solo lectura). En cada decisión el
        # universo en ms es ``fracción × tope``.
        fraction = np.linspace(0.0, 1.0, cfg["universe_points"])
        fraction.flags.writeable = False
        degrees = {}
        for term, params in self._terms[fr.VAR_DURATION]:
            values = fr.trapezoid(fraction, *params)
            values.flags.writeable = False
            degrees[term] = values
        object.__setattr__(self, "_fraction", fraction)
        object.__setattr__(self, "_duration_degrees", types.MappingProxyType(degrees))

    def __setattr__(self, name, value):
        raise AttributeError("FuzzyController es inmutable")

    @property
    def config(self) -> Mapping:
        """Configuración validada (solo lectura)."""
        return self._cfg

    # ------------------------------------------------------------------
    # Fuzzificación
    # ------------------------------------------------------------------

    def memberships(self, ex: float, proximity: float | None,
                    overshoot: bool = False, profile: str | None = None) -> dict:
        """Grados de pertenencia de todas las variables de entrada."""
        out = {
            fr.VAR_EX: {t: fr.trapezoid_scalar(ex, *p) for t, p in self._terms[fr.VAR_EX]},
            fr.VAR_PROXIMITY: {
                t: (0.0 if proximity is None else fr.trapezoid_scalar(proximity, *p))
                for t, p in self._terms[fr.VAR_PROXIMITY]
            },
            fr.VAR_OVERSHOOT: {"no": 0.0 if overshoot else 1.0, "si": 1.0 if overshoot else 0.0},
            fr.VAR_SIGN: {"izq": 1.0 if ex < 0 else 0.0, "der": 1.0 if ex > 0 else 0.0},
        }
        if profile is not None:
            out[fr.VAR_PROFILE] = {p: (1.0 if p == profile else 0.0) for p in fr.PROFILE_PATTERNS}
        return out

    def duration_terms_ms(self, top_ms: float):
        """(universo en ms, {término: grados}) de la duración escalada a ``[0, top_ms]``."""
        return self._fraction * float(top_ms), self._duration_degrees

    # ------------------------------------------------------------------
    # Contexto derivado de ``last`` (sin estado interno)
    # ------------------------------------------------------------------

    def _overshoot(self, last, ex_enter: float) -> bool:
        """Sobrepaso: la proximidad cayó tras avanzar ya cerca, o ``ex`` cambió
        de signo con proximidad alta."""
        if last is None:
            return False
        ov = self._cfg["overshoot"]
        pb, pa = last.proximity_before, last.proximity_after
        if (last.pattern == "adelante" and pb is not None and pa is not None
                and pb >= ov["min_proximity"] and pb - pa >= ov["min_drop"]):
            return True
        return bool(self._sign_flip(last, ex_enter) and pb is not None
                    and pb >= ov["min_proximity"])

    @staticmethod
    def _sign_flip(last, ex_enter: float) -> bool:
        """``ex`` invirtió su signo tras el pulso anterior (ambos fuera de la banda
        de entrada a zona muerta, para no reaccionar al ruido alrededor de 0)."""
        if last is None or last.ex_after is None:
            return False
        before, after = last.ex_before, last.ex_after
        return (_sign(before) * _sign(after) < 0
                and abs(before) >= ex_enter and abs(after) >= ex_enter)

    def _no_effect(self, last, pattern: str) -> bool:
        """El pulso anterior del MISMO patrón no produjo un cambio apreciable."""
        if last is None or last.pattern != pattern:
            return False
        mp = self._cfg["min_progress"]
        if pattern in ("adelante", "atras"):
            if last.proximity_before is None or last.proximity_after is None:
                return False
            return abs(last.proximity_after - last.proximity_before) < mp["proximity"]
        if last.ex_after is None:
            return False
        return abs(last.ex_after - last.ex_before) < mp["ex"]

    def _below_resolution(self, last, winner: str, ex: float, min_effective_ms) -> bool:
        """El error actual es menor que lo que puede corregir el pulso mínimo.

        Solo con evidencia del propio ``last``: pulso de la misma familia que el
        ganador, de duración ≤ mínimo efectivo de su patrón (no se extrapola a
        otras duraciones) y con ``ex_after`` observado.
        """
        if last is None or last.ex_after is None or winner not in _FAMILY:
            return False
        if _FAMILY.get(last.pattern) != _FAMILY[winner]:
            return False
        minimum = min_effective_ms.get(last.pattern)
        if minimum is None or last.ms > minimum:
            return False
        delta = abs(last.ex_after - last.ex_before)
        return abs(ex) <= self._cfg["resolution_fraction"] * delta

    # ------------------------------------------------------------------
    # Decisión
    # ------------------------------------------------------------------

    def __call__(self, fuzzy_input: FuzzyInput) -> FuzzyOutput:
        if not isinstance(fuzzy_input, FuzzyInput):
            raise TypeError("FuzzyController: se esperaba un FuzzyInput")
        cfg = self._cfg
        fi = fuzzy_input
        profile = fi.profile
        ex = fi.ex
        proximity = fi.proximity
        last = fi.last
        dz_enter = cfg["dead_zone"]["enter"]
        dz_exit = cfg["dead_zone"]["exit"]
        adjustments: list[str] = []

        overshoot = self._overshoot(last, dz_enter)
        mships = self.memberships(ex, proximity, overshoot, profile)

        # Topes (se calculan siempre para que la traza sea completa).
        prof = cfg["profiles"][profile]
        if proximity is None:
            p_cap = 1.0  # conservador: proximidad desconocida ⇒ tope del caso más cercano
        else:
            p_cap = proximity
        universe_top = min(fi.caps.max_ms, prof["max_ms"]) * (
            1.0 - prof["proximity_reduction"] * p_cap
        )
        # El tope efectivo definitivo se fija tras elegir patrón (anti-oscilación).
        effective_top = universe_top
        sign_flip = self._sign_flip(last, dz_enter)
        in_dead_zone_by_last = (last is not None and last.ex_after is not None
                                and abs(last.ex_after) < dz_enter)
        dz_threshold = dz_exit if in_dead_zone_by_last else dz_enter

        summary = {
            "tope_universo_ms": float(universe_top),
            "tope_efectivo_ms": float(effective_top),
            "umbral_zona_muerta": float(dz_threshold),
            "puntos_universo": float(cfg["universe_points"]),
            "area": 0.0,
            "pico": 0.0,
            "soporte_min_ms": 0.0,
            "soporte_max_ms": 0.0,
        }

        def finish(status, motion=None, firings=(), scores=None, centroid=None):
            trace = FuzzyTrace(
                memberships=mships,
                fired_rules=tuple(firings),
                pattern_scores=scores or {},
                centroid_ms=centroid,
                aggregated_summary=summary,
                adjustments=tuple(adjustments),
            )
            return FuzzyOutput(status=status, motion=motion, trace=trace)

        # 1) Entradas suficientes.
        if proximity is None:
            if profile not in fr.PROXIMITY_OPTIONAL:
                adjustments.append(ADJ_NO_PROXIMITY)
                return finish("sin_datos")
            adjustments.append(ADJ_UNKNOWN_PROXIMITY_CAP)
        usable = [p for p in fr.PROFILE_PATTERNS[profile]
                  if p in fi.caps.allowed_patterns and p in fi.min_effective_ms]
        if not usable:
            adjustments.append(ADJ_NO_PATTERN)
            return finish("sin_datos")
        if overshoot:
            adjustments.append(ADJ_OVERSHOOT)
        if sign_flip:
            adjustments.append(ADJ_ANTI_OSC)

        # 2) Objetivo de la etapa cumplido.
        er = cfg["en_rango"]
        if (profile in fr.EN_RANGO_PROFILES and proximity is not None and not overshoot
                and mships[fr.VAR_PROXIMITY]["en_rango"] >= er["min_degree"]
                and abs(ex) <= er["ex_tolerance"]):
            return finish("en_rango")

        # 3) Histéresis de zona muerta (solo apaga las reglas de corrección).
        corrective = abs(ex) >= dz_threshold
        if in_dead_zone_by_last:
            adjustments.append(ADJ_HYSTERESIS)

        # 4) Evaluación de reglas: AND = mín, fuerza = peso × mín.
        allowed_by_profile = fr.PROFILE_PATTERNS[profile]
        firings = []
        strengths = []
        for rule in fr.RULES:
            if rule.pattern not in allowed_by_profile:
                continue
            if rule.kind == fr.KIND_CORRECTION and not corrective:
                continue
            degrees = {f"{v}/{t}": mships[v][t] for v, t in rule.antecedents}
            strength = rule.weight * min(degrees.values())
            if strength <= 0.0:
                continue
            firings.append(RuleFiring(rule_id=rule.rule_id, antecedents=degrees,
                                      strength=strength, consequent=rule.consequent))
            strengths.append((rule, strength))
        scores: dict[str, float] = {}
        for rule, strength in strengths:
            scores[rule.pattern] = scores.get(rule.pattern, 0.0) + strength

        if not strengths:
            return finish("zona_muerta", firings=firings, scores=scores)

        # 5) Patrón ganador entre los utilizables; empate ⇒ orden de CORE_PATTERNS.
        candidates = [p for p in scores if p in usable]
        if not candidates:
            adjustments.append(ADJ_NO_PATTERN)
            return finish("sin_datos", firings=firings, scores=scores)
        winner = min(candidates, key=lambda p: (-scores[p], _PATTERN_ORDER[p]))
        if self._below_resolution(last, winner, ex, fi.min_effective_ms):
            adjustments.append(ADJ_RESOLUTION)
            return finish("zona_muerta", firings=firings, scores=scores)

        # Anti-oscilación: tras un sobrepaso de signo, el tope pasa a ser una
        # fracción del PULSO ANTERIOR (decrece geométricamente entre sobrepasos
        # sucesivos sin estado interno), nunca por debajo del mínimo efectivo
        # del patrón ganador ni por encima del tope del universo.
        minimum = fi.min_effective_ms[winner]
        if sign_flip:
            effective_top = min(universe_top,
                                max(last.ms * cfg["anti_oscillation_factor"], float(minimum)))
            summary["tope_efectivo_ms"] = float(effective_top)
        top_int = int(math.floor(effective_top + 1e-9))

        # 6) Implicación (recorte) + agregación (máx) del patrón ganador y centroide.
        universe, terms = self.duration_terms_ms(universe_top)
        aggregated = np.zeros_like(universe)
        for rule, strength in strengths:
            if rule.pattern == winner:
                np.maximum(aggregated, np.minimum(strength, terms[rule.duration]), out=aggregated)
        mass = float(aggregated.sum())
        if mass <= 0.0:  # no debería ocurrir: cobertura validada
            return finish("zona_muerta", firings=firings, scores=scores)
        centroid = float((universe * aggregated).sum() / mass)
        step = float(universe[1] - universe[0])
        support = universe[aggregated > 0.0]
        summary.update({
            "area": mass * step,
            "pico": float(aggregated.max()),
            "soporte_min_ms": float(support.min()),
            "soporte_max_ms": float(support.max()),
        })

        # 7) Duración efectiva (orden fijo; cada ajuste queda en la traza).
        raw = centroid
        if self._no_effect(last, winner):
            boosted = last.ms * cfg["reinforcement_factor"]
            if boosted > raw:
                raw = boosted
                adjustments.append(ADJ_REINFORCE)
        if raw > effective_top:
            raw = effective_top
            adjustments.append(ADJ_LIMITED)
        if raw < cfg["negligible_fraction"] * minimum:
            adjustments.append(ADJ_NEGLIGIBLE)
            return finish("zona_muerta", firings=firings, scores=scores, centroid=centroid)
        if minimum > top_int:
            adjustments.append(ADJ_INSUFFICIENT)
            return finish("precision_insuficiente", firings=firings, scores=scores,
                          centroid=centroid)
        if raw < minimum:
            raw = float(minimum)
            adjustments.append(ADJ_RAISED)
        ms = min(max(_round_half_up(raw), minimum), top_int)
        # Defensa en profundidad: MotionRequest volverá a validar 50–700.
        if not PULSE_MS_MIN <= ms <= PULSE_MS_MAX:
            adjustments.append(ADJ_INSUFFICIENT)
            return finish("precision_insuficiente", firings=firings, scores=scores,
                          centroid=centroid)
        return finish("mover", MotionRequest(pattern=winner, ms=ms), firings, scores, centroid)


def _deep_freeze(value):
    if isinstance(value, dict):
        return types.MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(v) for v in value)
    return value
