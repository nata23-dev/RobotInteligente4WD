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

M2e — estimador del veto configurable (``ColorVetoPolicy.estimator``):

* ``lab_seg_kmeans`` (POR DEFECTO desde M2e): estimador robusto de M8
  (``ai.color_robusto``: CIELAB, segmentación figura/fondo por k-means de 2
  grupos en (a*, b*), sin balance de blancos ni CLAHE) con la calibración PREVIA
  canónica (``default_prior_calibration``: no usa ninguna foto del dataset).
  Con luz azulada no confunde el rojo con azul (medido en M2d/M2e).
* ``hsv_rangos``: el comportamiento histórico (``hsv_fractions`` +
  ``hsv_opinion`` con los rangos HSV de la configuración de visión en uso).

``crop_check`` con ``estimator=None`` conserva SIEMPRE el comportamiento
histórico; quien aplica el estimador de la política es el proveedor de la CNN
(``ai.cnn_provider``), que construye el invocable con ``make_veto_estimator``.
``DEFAULT_VETO`` (rojo sí, verde no, azul no) no cambia.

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
# M2e: estimadores admitidos para la segunda opinión del veto y el de por defecto.
VETO_ESTIMATORS = ("lab_seg_kmeans", "hsv_rangos")
DEFAULT_VETO_ESTIMATOR = "lab_seg_kmeans"
LEGACY_VETO_ESTIMATOR = "hsv_rangos"
# Configuración exacta de ``lab_seg_kmeans`` medida en M2d fase 2 y en M2e.
LAB_SEG_KMEANS = {"space": "lab", "seg_mode": "lab_kmeans", "white_balance": "none",
                  "clahe_v": False}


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
    estimator: str = DEFAULT_VETO_ESTIMATOR  # M2e: uno de VETO_ESTIMATORS

    def __post_init__(self):
        if not isinstance(self.veto, Mapping) or set(self.veto) != set(COLORS):
            raise ValueError(f"veto: un booleano por cada color de {COLORS}")
        if any(type(v) is not bool for v in self.veto.values()):
            raise ValueError("veto: valores booleanos")
        if self.estimator not in VETO_ESTIMATORS:
            raise ValueError(f"estimator: uno de {VETO_ESTIMATORS}")
        object.__setattr__(self, "veto", types.MappingProxyType(dict(self.veto)))
        object.__setattr__(self, "min_fraction", _fraction(self.min_fraction, "min_fraction"))
        object.__setattr__(self, "ambiguity", _fraction(self.ambiguity, "ambiguity"))

    @classmethod
    def from_config(cls, veto=None, estimator=None, **kwargs) -> "ColorVetoPolicy":
        """``veto`` de ``classifier.color_veto`` y ``estimator`` de
        ``classifier.color_veto_estimator`` (``None`` ⇒ valores por defecto)."""
        return cls(DEFAULT_VETO if veto is None else veto, estimator=(
            DEFAULT_VETO_ESTIMATOR if estimator is None else estimator), **kwargs)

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
    # M2e: fuente de la segunda opinión para el texto de la interfaz («HSV» con los
    # rangos de visión; «Lab» con el estimador robusto ``lab_seg_kmeans``).
    source: str = "HSV"

    @property
    def text(self) -> str:
        """Texto breve para la interfaz (sin porcentajes inventados)."""
        src = self.source
        if self.agreement == "coincide":
            return f"{src}: {self.hsv_color} (coincide)"
        if self.agreement == "desacuerdo":
            tail = "veto: no confirma" if self.vetoed else "veto desactivado para este color"
            return f"{src}: {self.hsv_color} (desacuerdo · {tail})"
        if self.agreement == "sin_opinion_hsv":
            tail = "veto: no confirma" if self.vetoed else "sin veto"
            return f"{src}: sin opinión ({tail})"
        return f"{src}: no aplica"


def check_color(cnn_color, hsv_color, policy: ColorVetoPolicy, fractions=None,
                hsv_reason="", source="HSV") -> ColorCheck:
    """Compara y aplica la regla de veto del docstring del módulo.

    ``source``: etiqueta de la segunda opinión en el texto («HSV» o «Lab»)."""
    if not isinstance(policy, ColorVetoPolicy):
        raise TypeError("policy: ColorVetoPolicy")
    for name, value in (("cnn_color", cnn_color), ("hsv_color", hsv_color)):
        if value is not None and value not in COLORS:
            raise ValueError(f"{name}: color de {COLORS} o None")
    frozen = None if fractions is None else types.MappingProxyType(dict(fractions))
    if cnn_color is None:
        return ColorCheck(None, hsv_color, "sin_color_cnn", False,
                          "la CNN no dio color (no_objetivo, desconocido o modelo de solo forma)",
                          frozen, source)
    if hsv_color is None:
        vetoed = policy.active_for(cnn_color)
        return ColorCheck(cnn_color, None, "sin_opinion_hsv", vetoed,
                          f"{source} sin opinión ({hsv_reason or 'sin datos'})"
                          + ("; veto activo para " + cnn_color if vetoed else ""), frozen, source)
    if hsv_color == cnn_color:
        return ColorCheck(cnn_color, hsv_color, "coincide", False,
                          f"CNN y {source} coinciden en {cnn_color}", frozen, source)
    vetoed = policy.active_for(cnn_color, hsv_color)
    return ColorCheck(cnn_color, hsv_color, "desacuerdo", vetoed,
                      f"CNN {cnn_color} ≠ {source} {hsv_color}"
                      + ("; veto activo" if vetoed else "; veto desactivado para ambos colores"),
                      frozen, source)


def crop_check(crop_bgr, cnn_color, vision_cfg, policy: ColorVetoPolicy, *,
               estimator=None, source=None) -> ColorCheck:
    """Atajo: fracciones del recorte → opinión HSV → comparación con la CNN.

    ``estimator`` (opt-in, M8): invocable opcional ``(crop_bgr, vision_cfg, policy)``
    que devuelve ``(color | None, motivo, puntajes)``. Si es ``None`` (por defecto)
    conserva exactamente el comportamiento histórico ``hsv_fractions`` + ``hsv_opinion``.
    ``source`` (M2e): etiqueta del texto con ``estimator`` (por defecto, la que el
    invocable declare en ``source_label`` o «color»); sin ``estimator`` es «HSV».
    """
    if estimator is None:
        fractions = hsv_fractions(crop_bgr, vision_cfg)
        hsv_color, reason = hsv_opinion(fractions, policy.min_fraction, policy.ambiguity)
        return check_color(cnn_color, hsv_color, policy, fractions, reason)
    if not callable(estimator):
        raise TypeError("estimator: invocable (crop_bgr, vision_cfg, policy) o None")
    hsv_color, reason, fractions = estimator(crop_bgr, vision_cfg, policy)
    label = source or getattr(estimator, "source_label", "color")
    return check_color(cnn_color, hsv_color, policy, fractions, reason, label)


def make_veto_estimator(name=DEFAULT_VETO_ESTIMATOR, calibration=None):
    """Invocable para ``crop_check(..., estimator=…)`` según el nombre (M2e).

    ``hsv_rangos`` ⇒ ``None`` (comportamiento histórico de ``crop_check``).
    ``lab_seg_kmeans`` ⇒ estimador robusto de M8 con ``LAB_SEG_KMEANS`` y la
    calibración dada o, si es ``None``, la PREVIA canónica (sin fotos del dataset).
    El invocable ignora ``vision_cfg``: no depende de los rangos HSV calibrados.
    """
    if name not in VETO_ESTIMATORS:
        raise ValueError(f"estimator: uno de {VETO_ESTIMATORS}")
    if name == LEGACY_VETO_ESTIMATOR:
        return None
    from ai.color_robusto import (RobustColorConfig, default_prior_calibration,
                                  make_color_check_estimator)

    estimator = make_color_check_estimator(calibration or default_prior_calibration(),
                                           RobustColorConfig(**LAB_SEG_KMEANS))
    estimator.source_label = "Lab"  # texto de la interfaz: «Lab: rojo (coincide)»
    return estimator
