"""Recorte y entrada del clasificador compartidos (módulo M1).

Una sola implementación para la captura del dataset, el entrenamiento (M2) y
la inferencia en la aplicación, para que la CNN vea en producción exactamente
lo mismo que vio al entrenar.

* ``crop_from_box`` reproduce la derivación de ``dataset/capture.py``:
  ``normalized[y1:y2, x1:x2]`` con ``ai.transforms.crop_bounds`` y
  ``config["vision"]["crop_margin"]``. ``box`` es ``(x, y, ancho, alto)``
  como ``ObjectDetection.box`` (``cv2.boundingRect``).
* ``classifier_input`` es determinista: relleno a cuadrado conservando la
  proporción, reescalado y normalización a ``[0, 1]``. Sin aleatoriedad ni
  superposiciones; el color solo interviene a través de ``channels``.

Modos añadidos en M2c (excepción E5), **sin** cambiar el ``preprocessing_id`` ni
el resultado de las especificaciones existentes:

* ``normalization="per_crop"``: estandarización por recorte
  ``(x − media) / max(desviación, STD_FLOOR)`` sobre toda la entrada ya
  reescalada (incluido el relleno), en lugar de dejarla en ``[0, 1]``.
* ``edges="sobel"`` (solo con ``channels="gray"``): añade dos canales
  Sobel‑x y Sobel‑y 3×3 calculados sobre el canal ya normalizado y divididos
  por ``SOBEL_SCALE`` (un escalón de 1 da 1): entrada de 3 canales.

Modo añadido en M2d (CNN de forma Y color), también sin tocar los identificadores
anteriores:

* ``color_stream="rgb_unit"`` (solo con ``channels="rgb"``): la entrada conserva
  los 3 canales RGB en ``[0, 1]`` SIN normalizar por recorte (la normalización
  por recorte destruiría la información de color) y les añade la rama de
  forma de V3 calculada sobre la luminancia de esos mismos canales
  (``LUMA_WEIGHTS``, BT.601 como ``cv2.COLOR_RGB2GRAY``): luminancia
  normalizada por recorte + Sobel‑x + Sobel‑y. Con ``normalization="per_crop"``
  y ``edges="sobel"`` son 6 canales ``[R, G, B, Y', Sx, Sy]``. La luminancia sale
  de los canales RGB ya aumentados, así que un aumento de brillo se aplica UNA
  vez y afecta igual a las dos ramas.

La tubería tiene dos etapas públicas para que el entrenamiento aplique sus
aumentos entre ambas con el MISMO código que la aplicación:
``unit_input`` (recorte → cuadrado → tamaño → ``[0, 1]``) y ``finish_input``
(normalización y bordes). ``classifier_input = finish_input(unit_input(·))``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import numbers

import cv2
import numpy as np

from ai.transforms import crop_bounds

PREPROCESS_VERSION = 1
CHANNELS = ("gray", "rgb")
PADS = ("constant", "replicate")
INTERPOLATIONS = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "nearest": cv2.INTER_NEAREST,
}
_BORDERS = {"constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE}
NORMALIZATIONS = ("unit", "per_crop")
EDGES = ("none", "sobel")
COLOR_STREAMS = ("none", "rgb_unit")
# Luminancia BT.601 sobre canales R, G, B (los mismos pesos que cv2.COLOR_RGB2GRAY).
LUMA_WEIGHTS = (0.299, 0.587, 0.114)
# Suelo de la desviación típica en la estandarización por recorte (escala [0, 1]):
# un recorte casi uniforme no amplifica su ruido más de 100×.
STD_FLOOR = 1e-2
# Sobel 3×3 sobre un escalón de altura 1 responde 1 + 2 + 1 = 4.
SOBEL_SCALE = 4.0
# Campos añadidos después de pp1: solo entran en la huella si NO tienen su valor
# por defecto, así el preprocessing_id de todas las especificaciones previas
# (y de los modelos ya empaquetados) no cambia.
_ADDED_FIELDS = {"normalization": "unit", "edges": "none", "color_stream": "none"}


def _check_bgr(image, name):
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{name}: np.ndarray BGR uint8")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name}: BGR uint8 de forma (alto, ancho, 3)")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"{name}: imagen vacía")


def crop_from_box(normalized_bgr, box, margin):
    """Recorte idéntico a la derivación del dataset.

    Devuelve ``(crop, (x1, y1, x2, y2))``; ``crop`` es una COPIA propia (no
    vista) para que nadie altere la imagen normalizada compartida.
    """
    _check_bgr(normalized_bgr, "normalized_bgr")
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(
        isinstance(v, bool) or not isinstance(v, numbers.Real) for v in box
    ):
        raise ValueError("box: (x, y, ancho, alto)")
    if isinstance(margin, bool) or not isinstance(margin, numbers.Real):
        raise ValueError("margin: número")
    if not math.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("margin: entre 0 y 1")
    height, width = normalized_bgr.shape[:2]
    # dimensions = (ancho, alto), igual que Observation.dimensions en ai/perception.py.
    x1, y1, x2, y2 = crop_bounds(box, (width, height), margin)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Recorte vacío: la caja queda fuera de la imagen")
    return normalized_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


@dataclass(frozen=True)
class PreprocessSpec:
    """Especificación congelada de la entrada del clasificador.

    ``channels`` por defecto ``gray`` (estrategia v3: la CNN es independiente
    del color). M2 compara ``gray`` frente a ``rgb`` en validación.
    """

    size: int = 64
    channels: str = "gray"
    pad: str = "constant"
    interpolation: str = "area"
    normalization: str = "unit"
    edges: str = "none"
    color_stream: str = "none"  # M2d: "rgb_unit" = RGB [0, 1] + rama de forma de V3

    def __post_init__(self):
        if type(self.size) is not int or not 16 <= self.size <= 512:
            raise ValueError("size: entero entre 16 y 512")
        if self.channels not in CHANNELS:
            raise ValueError(f"channels: uno de {CHANNELS}")
        if self.pad not in PADS:
            raise ValueError(f"pad: uno de {PADS}")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation: uno de {tuple(INTERPOLATIONS)}")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization: uno de {NORMALIZATIONS}")
        if self.edges not in EDGES:
            raise ValueError(f"edges: uno de {EDGES}")
        if self.color_stream not in COLOR_STREAMS:
            raise ValueError(f"color_stream: uno de {COLOR_STREAMS}")
        if self.color_stream == "rgb_unit" and self.channels != "rgb":
            raise ValueError("color_stream='rgb_unit' solo con channels='rgb'")
        if self.edges == "sobel" and self.channels != "gray" and self.color_stream == "none":
            raise ValueError("edges='sobel' solo con channels='gray' (o con color_stream='rgb_unit')")

    @property
    def base_channels(self) -> int:
        """Canales de ``unit_input`` (antes de añadir bordes)."""
        return 1 if self.channels == "gray" else 3

    @property
    def num_channels(self) -> int:
        if self.color_stream == "rgb_unit":
            # RGB sin normalizar + luminancia (normalizada o no) + bordes opcionales.
            return 3 + 1 + (2 if self.edges == "sobel" else 0)
        return self.base_channels + (2 if self.edges == "sobel" else 0)

    @property
    def has_color(self) -> bool:
        """True si la entrada conserva el color (RGB) para una cabeza de color."""
        return self.channels == "rgb"

    @property
    def preprocessing_id(self) -> str:
        """Huella estable de los campos y de la versión del algoritmo.

        Los campos de ``_ADDED_FIELDS`` con su valor por defecto NO entran: el
        identificador de las especificaciones anteriores a M2c es el mismo.
        """
        fields = asdict(self)
        for name, default in _ADDED_FIELDS.items():
            if fields[name] == default:
                del fields[name]
        payload = json.dumps(
            {"version": PREPROCESS_VERSION, **fields}, sort_keys=True, separators=(",", ":")
        )
        return "pp1-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def unit_spec(self) -> "PreprocessSpec":
        """La misma especificación sin normalización ni bordes (etapa ``unit_input``)."""
        return PreprocessSpec(self.size, self.channels, self.pad, self.interpolation)

    @property
    def shape_branch_spec(self) -> "PreprocessSpec":
        """Especificación GRIS equivalente de la rama de forma (``color_stream``)."""
        return PreprocessSpec(self.size, "gray", self.pad, self.interpolation,
                              self.normalization, self.edges)

    def to_jsonable(self) -> dict:
        return {**asdict(self), "preprocessing_id": self.preprocessing_id}


def spec_from_jsonable(data) -> PreprocessSpec:
    """Reconstruye la especificación guardada en ``metadata.json → preprocessing``.

    Solo admite los campos conocidos; los ausentes toman su valor por defecto
    (los modelos anteriores a M2c no guardan ``normalization`` ni ``edges``).
    Comprueba que el ``preprocessing_id`` guardado sea el recalculado; si no,
    ``ValueError``.
    """
    if not isinstance(data, dict):
        raise ValueError("preprocessing: se esperaba un objeto")
    known = set(PreprocessSpec.__dataclass_fields__)
    unknown = sorted(set(data) - known - {"preprocessing_id"})
    if unknown:
        raise ValueError(f"preprocessing: campos desconocidos {unknown}")
    spec = PreprocessSpec(**{k: v for k, v in data.items() if k in known})
    if data.get("preprocessing_id") != spec.preprocessing_id:
        raise ValueError(
            f"preprocessing_id {data.get('preprocessing_id')!r} no corresponde a los campos "
            f"declarados ({spec.preprocessing_id!r})"
        )
    return spec


def pad_to_square(image, pad="constant"):
    """Rellena a cuadrado centrando la imagen (el sobrante va abajo/derecha)."""
    if pad not in _BORDERS:
        raise ValueError(f"pad: uno de {PADS}")
    height, width = image.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    bottom = side - height - top
    right = side - width - left
    if not (top or bottom or left or right):
        return image
    return cv2.copyMakeBorder(image, top, bottom, left, right, _BORDERS[pad], value=0)


def classifier_input(crop_bgr, spec: PreprocessSpec | None = None) -> np.ndarray:
    """Entrada ``float32`` de forma ``(size, size, C)``.

    Con ``normalization="unit"`` y ``edges="none"`` (por defecto) los valores
    están en ``[0, 1]`` y el resultado es idéntico al de pp1 original.
    """
    spec = PreprocessSpec() if spec is None else spec
    if not isinstance(spec, PreprocessSpec):
        raise TypeError("spec: PreprocessSpec")
    return finish_input(unit_input(crop_bgr, spec), spec)


def finish_input(unit, spec: PreprocessSpec) -> np.ndarray:
    """Segunda etapa: normalización y canales de bordes sobre ``unit_input``.

    ``unit``: ``float32`` ``(size, size, base_channels)`` en ``[0, 1]`` (puede venir
    aumentado en entrenamiento). Con la especificación por defecto devuelve la
    entrada sin tocar (misma identidad numérica que pp1).
    """
    if not isinstance(spec, PreprocessSpec):
        raise TypeError("spec: PreprocessSpec")
    unit = np.asarray(unit)
    expected = (spec.size, spec.size, spec.base_channels)
    if unit.shape != expected:
        raise ValueError(f"unit: forma {unit.shape} ≠ {expected}")
    if spec.color_stream == "rgb_unit":
        return _finish_rgb_unit(unit, spec)
    if spec.normalization == "unit" and spec.edges == "none":
        return unit
    x = np.ascontiguousarray(unit, dtype=np.float32)
    if spec.normalization == "per_crop":
        mean = np.float32(x.mean(dtype=np.float64))
        std = np.float32(max(float(x.std(dtype=np.float64)), STD_FLOOR))
        x = (x - mean) / std
    if spec.edges == "sobel":
        plane = np.ascontiguousarray(x[:, :, 0])
        gx = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3) / np.float32(SOBEL_SCALE)
        gy = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3) / np.float32(SOBEL_SCALE)
        x = np.stack([plane, gx, gy], axis=2)
    return np.ascontiguousarray(x, dtype=np.float32)


def luminance(unit_rgb) -> np.ndarray:
    """Luminancia ``(H, W, 1)`` ``float32`` de una entrada RGB ``[0, 1]`` (``LUMA_WEIGHTS``)."""
    rgb = np.asarray(unit_rgb, dtype=np.float32)
    r, g, b = (np.float32(w) for w in LUMA_WEIGHTS)
    return np.ascontiguousarray(rgb[:, :, 0] * r + rgb[:, :, 1] * g + rgb[:, :, 2] * b,
                                dtype=np.float32)[:, :, None]


def _finish_rgb_unit(unit, spec: PreprocessSpec) -> np.ndarray:
    """``[R, G, B]`` en ``[0, 1]`` intactos + rama de forma de V3 sobre la luminancia.

    La rama de forma reutiliza ``finish_input`` con una especificación GRIS
    equivalente (misma normalización y bordes que V3), de modo que sus 3 canales
    se calculan con exactamente el mismo código que el modelo V3 de M2c.
    """
    rgb = np.ascontiguousarray(unit, dtype=np.float32)
    shape_branch = finish_input(luminance(rgb), spec.shape_branch_spec)
    return np.ascontiguousarray(np.concatenate([rgb, shape_branch], axis=2), dtype=np.float32)


def unit_input(crop_bgr, spec: PreprocessSpec | None = None) -> np.ndarray:
    """Primera etapa: ``float32`` ``(size, size, base_channels)`` en ``[0, 1]``.

    Ignora ``normalization`` y ``edges`` (los aplica ``finish_input``).
    """
    spec = PreprocessSpec() if spec is None else spec
    if not isinstance(spec, PreprocessSpec):
        raise TypeError("spec: PreprocessSpec")
    _check_bgr(crop_bgr, "crop_bgr")
    if spec.channels == "gray":
        image = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    else:
        image = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    square = pad_to_square(image, spec.pad)
    resized = cv2.resize(
        square, (spec.size, spec.size), interpolation=INTERPOLATIONS[spec.interpolation]
    )
    if resized.ndim == 2:
        resized = resized[:, :, None]
    return np.ascontiguousarray(resized, dtype=np.float32) / np.float32(255.0)
