"""Variantes PRE-REGISTRADAS de M2c y regla de selección (lógica pura, sin TensorFlow).

Fijadas el 30/11/2026 ANTES de entrenar ninguna de ellas. No se añaden otras:
cualquier idea nueva se informa como propuesta, no se prueba aquí.

Protocolo común (el de la corrida base ``cnn-inicial_rojo-explo-20261130-1938``):
mismas muestras (caché de recortes del mismo dataset), validación cruzada
dejando una sesión fuera (5 pliegues), semilla 42 (pliegue ``f`` usa
``semilla + f`` para la red, la validación interna y los aumentos), máx. 80
épocas, paciencia 15, mínimo 20, lote 16, Adam 2e‑3, misma arquitectura
(``training.model.build_model``; solo cambian los canales de entrada).

* **V0** control: entrada pp1 (gris [0, 1]) + aumentos base. Debe reproducir la base.
* **V1**: normalización por recorte (``normalization="per_crop"``) + aumentos base.
* **V2**: V1 + canales Sobel‑x/Sobel‑y (``edges="sobel"``, 3 canales) + aumentos base.
* **V3**: la mejor entre V1 y V2 (misma regla de selección) + aumentos FUERTES
  (``training.augment.STRONG_PARAMS``), solo en entrenamiento.
* **V4**: V3 como conjunto de 3 redes (semillas base 42, 142 y 242) con
  promedio de probabilidades, evaluado fuera de pliegue. El miembro de semilla
  42 es exactamente V3 (se reutilizan sus predicciones).

Regla de selección (``select``):

1. Métrica: **exactitud argmax media macro** sobre las 5 sesiones excluidas (media
   de las exactitudes de cada pliegue, cada sesión pesa igual).
2. Mayor métrica gana; **empate** (iguales al redondear a 0,1 puntos) ⇒ menos
   parámetros; si persiste, la variante de menor número (más simple).
3. Candidatas: V0–V3. **V4** solo se adopta si supera a V3 en ≥ 3 puntos, es
   además la mejor por la regla, y puede empaquetarse sin cambiar los contratos
   v1 ni la validación de modelo de la aplicación; si no, se informa como
   resultado offline.
"""

from __future__ import annotations

from dataclasses import dataclass

from ai.preprocess import PreprocessSpec

BASE_SEED = 42
ENSEMBLE_SEEDS = (42, 142, 242)
V4_MIN_GAIN = 0.03
TIE_DECIMALS = 3  # proporciones redondeadas a 0,001 = 0,1 puntos porcentuales
MAX_PARAMS_PER_NET = 100_000

SPEC_V0 = PreprocessSpec()
SPEC_V1 = PreprocessSpec(normalization="per_crop")
SPEC_V2 = PreprocessSpec(normalization="per_crop", edges="sobel")


@dataclass(frozen=True)
class Variant:
    name: str
    spec: PreprocessSpec
    augment: str  # "base" | "fuerte"
    seeds: tuple = (BASE_SEED,)
    description: str = ""

    @property
    def ensemble(self) -> bool:
        return len(self.seeds) > 1


def fixed_variants() -> dict:
    """V0, V1 y V2 (no dependen de resultados)."""
    return {
        "V0": Variant("V0", SPEC_V0, "base", description="control: pp1 gris [0,1] + aumentos base"),
        "V1": Variant("V1", SPEC_V1, "base",
                      description="normalización por recorte + aumentos base"),
        "V2": Variant("V2", SPEC_V2, "base",
                      description="normalización por recorte + Sobel x/y (3 canales) + aumentos base"),
    }


def v3_from(base: Variant) -> Variant:
    return Variant("V3", base.spec, "fuerte",
                   description=f"{base.name} + aumentos fuertes (solo entrenamiento)")


def v4_from(v3: Variant) -> Variant:
    return Variant("V4", v3.spec, v3.augment, seeds=ENSEMBLE_SEEDS,
                   description="V3 × 3 semillas (42, 142, 242), promedio de probabilidades")


def macro_accuracy(by_session: dict) -> float:
    """Media de la exactitud argmax de cada sesión excluida (cada sesión pesa igual)."""
    values = [v["accuracy_argmax"] for v in by_session.values()]
    if not values:
        raise ValueError("sin sesiones")
    return float(sum(values) / len(values))


def _key(name, summary):
    """Orden de preferencia: métrica redondeada (desc), parámetros (asc), nombre (asc)."""
    return (-round(summary["macro_accuracy"], TIE_DECIMALS), summary["params"], name)


def select(summaries: dict, candidates) -> str:
    """Nombre de la mejor variante entre ``candidates`` según la regla del módulo."""
    present = [c for c in candidates if c in summaries]
    if not present:
        raise ValueError("ninguna candidata con resultados")
    return min(present, key=lambda n: _key(n, summaries[n]))


def choose_v3_base(summaries: dict) -> str:
    """V3 parte de la mejor entre V1 y V2 (misma regla)."""
    return select(summaries, ("V1", "V2"))


def final_choice(summaries: dict, v4_packagable: bool) -> dict:
    """Elección final y su justificación. ``summaries`` con V0–V3 (y V4 si existe)."""
    best = select(summaries, ("V0", "V1", "V2", "V3"))
    out = {"best_v0_v3": best, "chosen": best, "v4_adopted": False, "v4_reason": None}
    if "V4" not in summaries or "V3" not in summaries:
        out["v4_reason"] = "V4 sin resultados"
        return out
    gain = summaries["V4"]["macro_accuracy"] - summaries["V3"]["macro_accuracy"]
    out["v4_gain_over_v3"] = gain
    beats_best = round(summaries["V4"]["macro_accuracy"], TIE_DECIMALS) > round(
        summaries[best]["macro_accuracy"], TIE_DECIMALS)
    if gain + 1e-12 < V4_MIN_GAIN:
        out["v4_reason"] = (f"V4 − V3 = {100 * gain:+.1f} puntos (se exigen ≥ "
                            f"+{100 * V4_MIN_GAIN:.0f}): no se adopta, resultado offline")
    elif not beats_best:
        out["v4_reason"] = f"V4 no supera a la mejor de V0–V3 ({best}): resultado offline"
    elif not v4_packagable:
        out["v4_reason"] = ("V4 cumple la ganancia pero no puede empaquetarse sin cambiar "
                            "contratos/validación de la aplicación: resultado offline")
    else:
        out.update(chosen="V4", v4_adopted=True,
                   v4_reason=f"V4 − V3 = {100 * gain:+.1f} puntos (≥ +3) y es empaquetable")
    return out
