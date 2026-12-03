"""Segunda opinión HSV, INDEPENDIENTE de la CNN, sobre el color de un recorte (M2d).

La CNN de forma y color (M2d) dice «cubo rojo»; antes de que ese voto cuente se
compara su color con el color HSV dominante del MISMO recorte:

* ``hsv_fractions`` aplica, sobre el recorte, los ajustes digitales y los rangos
  HSV **calibrados de la configuración de visión** (``vision_cfg["hsv"]``,
  ``interval_meta`` y ``digital``) con la misma semántica que el detector de
  ``ai/perception.py`` (``ai.transforms.digital`` + unión de ``cv2.inRange`` de
  los intervalos habilitados). No hay rangos fijos en este módulo y el detector
  no se reescribe ni se modifica.
* ``hsv_opinion``: el color con mayor fracción si supera ``min_fraction`` y no
  hay otro color con al menos ``ambiguity`` × esa fracción; si no, sin opinión.
* ``check_color`` compara y decide el **veto** con una política POR COLOR
  (``ColorVetoPolicy``). Por la luz fría del dataset, verde (tono ≈ 83–88) y azul
  (≈ 90–106) quedan separados por muy pocas unidades de tono hasta que el
  usuario calibre: por defecto el veto está ACTIVO para rojo y DESACTIVADO para
  verde y azul. El acuerdo/desacuerdo se mide e informa SIEMPRE, vete o no.

Regla de veto (conservadora): hay veto si el color de la CNN o el color HSV tiene
el veto activo y (a) no coinciden o (b) HSV no tiene opinión. Un fotograma
vetado no vota en el consenso y su resultado es «incierta» (no confirma).

Lógica pura salvo OpenCV/NumPy; sin E/S ni estado.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import numbers
import types

import cv2
import numpy as np

from ai.transforms import digital
from app.contracts import COLORS

# Por defecto: rojo con veto (HSV fiable con luz neutra); verde/azul sin veto hasta
# que el usuario calibre su HSV con el montaje definitivo (pendiente físico).
DEFAULT_VETO = types.MappingProxyType({"rojo": True, "verde": False, "azul": False})
# Fracción mínima del recorte (con margen 0,12 la figura ocupa buena parte) y
# proporción a partir de la cual un segundo color hace la opinión ambigua.
DEFAULT_MIN_FRACTION = 0.10
DEFAULT_AMBIGUITY = 0.5
AGREEMENTS = ("coincide", "desacuerdo", "sin_opinion_hsv", "sin_color_cnn")


def _enabled(vision_cfg, color, index) -> bool:
    meta = vision_cfg.get("interval_meta") if isinstance(vision_cfg, Mapping) else None
    try:
        return bool(meta[color][index]["enabled"])
    except (KeyError, IndexError, TypeError):
        return True  # sin metadatos de intervalos: todos habilitados (como los perfiles antiguos)


def hsv_fractions(crop_bgr, vision_cfg) -> dict:
    """Fracción del recorte dentro de los rangos HSV de cada color de ``COLORS``.

    ``vision_cfg``: la configuración de visión EN USO (``config["vision"]`` o la
    del perfil activo del detector). Lanza ``ValueError`` si no trae ``hsv``.
    """
    if not isinstance(crop_bgr, np.ndarray) or crop_bgr.dtype != np.uint8 or crop_bgr.ndim != 3 \
            or crop_bgr.shape[2] != 3 or crop_bgr.size == 0:
        raise ValueError("crop_bgr: BGR uint8 (alto, ancho, 3) no vacío")
    if not isinstance(vision_cfg, Mapping) or not isinstance(vision_cfg.get("hsv"), Mapping):
        raise ValueError("vision_cfg: falta la sección 'hsv' calibrada")
    image = np.ascontiguousarray(crop_bgr)
    if isinstance(vision_cfg.get("digital"), Mapping):
        image = digital(image, vision_cfg["digital"])  # mismos ajustes que antes del HSV en vivo
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    total = float(hsv.shape[0] * hsv.shape[1])
    out = {}
    for color in COLORS:
        ranges = vision_cfg["hsv"].get(color) or ()
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for index, r in enumerate(ranges):
            if not _enabled(vision_cfg, color, index):
                continue
            low = np.array(r[:3], dtype=np.uint8)
            high = np.array(r[3:], dtype=np.uint8)
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
        out[color] = float(np.count_nonzero(mask)) / total
    return out


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) \
            or not 0.0 < float(value) <= 1.0:
        raise ValueError(f"{name}: número en (0, 1]")
    return float(value)


def hsv_opinion(fractions, min_fraction=DEFAULT_MIN_FRACTION, ambiguity=DEFAULT_AMBIGUITY):
    """``(color | None, motivo)``: color HSV dominante o sin opinión (y por qué)."""
    if not fractions:
        return None, "sin fracciones HSV"
    ranked = sorted(((float(v), c) for c, v in fractions.items()), reverse=True)
    best_value, best = ranked[0]
    if best_value < min_fraction:
        return None, f"ningún color HSV llega al {min_fraction:.0%} del recorte"
    if len(ranked) > 1 and ranked[1][0] >= ambiguity * best_value:
        return None, (f"HSV ambiguo: {best} {best_value:.0%} frente a {ranked[1][1]} "
                      f"{ranked[1][0]:.0%}")
    return best, f"HSV {best} {best_value:.0%} del recorte"


@dataclass(frozen=True)
class ColorVetoPolicy:
    """Veto por desacuerdo CNN–HSV, configurable POR COLOR."""

    veto: Mapping = DEFAULT_VETO
    min_fraction: float = DEFAULT_MIN_FRACTION
    ambiguity: float = DEFAULT_AMBIGUITY

    def __post_init__(self):
        if not isinstance(self.veto, Mapping) or set(self.veto) != set(COLORS):
            raise ValueError(f"veto: un booleano por cada color de {COLORS}")
        if any(type(v) is not bool for v in self.veto.values()):
            raise ValueError("veto: valores booleanos")
        object.__setattr__(self, "veto", types.MappingProxyType(dict(self.veto)))
        object.__setattr__(self, "min_fraction", _fraction(self.min_fraction, "min_fraction"))
        object.__setattr__(self, "ambiguity", _fraction(self.ambiguity, "ambiguity"))

    @classmethod
    def from_config(cls, veto=None, **kwargs) -> "ColorVetoPolicy":
        """``veto`` de ``autonomy.local.json → classifier.color_veto`` (``None`` ⇒ por defecto)."""
        return cls(DEFAULT_VETO if veto is None else veto, **kwargs)

    def active_for(self, *colors) -> bool:
        return any(bool(self.veto.get(c, False)) for c in colors if c is not None)


@dataclass(frozen=True)
class ColorCheck:
    """Resultado de comparar el color de la CNN con el HSV del recorte."""

    cnn_color: str | None
    hsv_color: str | None
    agreement: str  # en AGREEMENTS
    vetoed: bool
    reason: str
    fractions: Mapping | None = None

    @property
    def text(self) -> str:
        """Texto breve para la interfaz (sin porcentajes inventados)."""
        if self.agreement == "coincide":
            return f"HSV: {self.hsv_color} (coincide)"
        if self.agreement == "desacuerdo":
            tail = "veto: no confirma" if self.vetoed else "veto desactivado para este color"
            return f"HSV: {self.hsv_color} (desacuerdo · {tail})"
        if self.agreement == "sin_opinion_hsv":
            tail = "veto: no confirma" if self.vetoed else "sin veto"
            return f"HSV: sin opinión ({tail})"
        return "HSV: no aplica"


def check_color(cnn_color, hsv_color, policy: ColorVetoPolicy, fractions=None,
                hsv_reason="") -> ColorCheck:
    """Compara y aplica la regla de veto del docstring del módulo."""
    if not isinstance(policy, ColorVetoPolicy):
        raise TypeError("policy: ColorVetoPolicy")
    for name, value in (("cnn_color", cnn_color), ("hsv_color", hsv_color)):
        if value is not None and value not in COLORS:
            raise ValueError(f"{name}: color de {COLORS} o None")
    frozen = None if fractions is None else types.MappingProxyType(dict(fractions))
    if cnn_color is None:
        return ColorCheck(None, hsv_color, "sin_color_cnn", False,
                          "la CNN no dio color (no_objetivo, desconocido o modelo de solo forma)",
                          frozen)
    if hsv_color is None:
        vetoed = policy.active_for(cnn_color)
        return ColorCheck(cnn_color, None, "sin_opinion_hsv", vetoed,
                          f"HSV sin opinión ({hsv_reason or 'sin datos'})"
                          + ("; veto activo para " + cnn_color if vetoed else ""), frozen)
    if hsv_color == cnn_color:
        return ColorCheck(cnn_color, hsv_color, "coincide", False,
                          f"CNN y HSV coinciden en {cnn_color}", frozen)
    vetoed = policy.active_for(cnn_color, hsv_color)
    return ColorCheck(cnn_color, hsv_color, "desacuerdo", vetoed,
                      f"CNN {cnn_color} ≠ HSV {hsv_color}"
                      + ("; veto activo" if vetoed else "; veto desactivado para ambos colores"),
                      frozen)


def crop_check(crop_bgr, cnn_color, vision_cfg, policy: ColorVetoPolicy, *,
               estimator=None) -> ColorCheck:
    """Atajo: fracciones del recorte → opinión HSV → comparación con la CNN.

    ``estimator`` (opt-in, M8): invocable opcional ``(crop_bgr, vision_cfg, policy)``
    que devuelve ``(color | None, motivo, puntajes)``. Si es ``None`` (por defecto)
    conserva exactamente el comportamiento histórico ``hsv_fractions`` + ``hsv_opinion``.
    """
    if estimator is None:
        fractions = hsv_fractions(crop_bgr, vision_cfg)
        hsv_color, reason = hsv_opinion(fractions, policy.min_fraction, policy.ambiguity)
        return check_color(cnn_color, hsv_color, policy, fractions, reason)
    if not callable(estimator):
        raise TypeError("estimator: invocable (crop_bgr, vision_cfg, policy) o None")
    hsv_color, reason, fractions = estimator(crop_bgr, vision_cfg, policy)
    return check_color(cnn_color, hsv_color, policy, fractions, reason)
