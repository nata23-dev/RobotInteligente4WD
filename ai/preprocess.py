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

    def __post_init__(self):
        if type(self.size) is not int or not 16 <= self.size <= 512:
            raise ValueError("size: entero entre 16 y 512")
        if self.channels not in CHANNELS:
            raise ValueError(f"channels: uno de {CHANNELS}")
        if self.pad not in PADS:
            raise ValueError(f"pad: uno de {PADS}")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation: uno de {tuple(INTERPOLATIONS)}")

    @property
    def num_channels(self) -> int:
        return 1 if self.channels == "gray" else 3

    @property
    def preprocessing_id(self) -> str:
        """Huella estable de todos los campos y de la versión del algoritmo."""
        payload = json.dumps(
            {"version": PREPROCESS_VERSION, **asdict(self)}, sort_keys=True, separators=(",", ":")
        )
        return "pp1-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_jsonable(self) -> dict:
        return {**asdict(self), "preprocessing_id": self.preprocessing_id}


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
    """Entrada ``float32`` de forma ``(size, size, C)`` con valores en ``[0, 1]``."""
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
