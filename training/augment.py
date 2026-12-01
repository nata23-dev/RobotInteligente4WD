"""Aumentos SOLO para entrenamiento (nunca en validación ni prueba).

Los problemas reales del dataset son de iluminación y perspectiva, así que:

* Geométricos: variación de la caja del detector (posición ±8 %, tamaño
  0,90–1,15) y nuevo recorte con ``crop_from_box`` + ``classifier_input`` (la
  misma tubería que en vivo), rotación pequeña (±10°) y volteo horizontal.
* Fotométricos sobre la entrada en grises: brillo (±0,20), contraste
  (0,7–1,4), gamma (0,7–1,5), desenfoque ligero y ruido gaussiano.
* **Sin cambios de tono/color**: la entrada es en grises.

Todo con un ``numpy.random.Generator`` explícito: misma semilla ⇒ mismos aumentos.
"""

from __future__ import annotations

import cv2
import numpy as np

from ai.preprocess import PreprocessSpec, classifier_input, crop_from_box

PARAMS = {
    "box_shift": 0.08,
    "box_scale": (0.90, 1.15),
    "rotation_deg": 10.0,
    "hflip_p": 0.5,
    "brightness": 0.20,
    "contrast": (0.7, 1.4),
    "gamma": (0.7, 1.5),
    "blur_p": 0.3,
    "noise_p": 0.5,
    "noise_sigma": 0.04,
}


def jitter_box(box, shape, rng):
    """Caja perturbada dentro de la imagen ``shape`` (alto, ancho)."""
    x, y, w, h = box
    height, width = shape[:2]
    scale = rng.uniform(*PARAMS["box_scale"])
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    cx = x + w / 2 + rng.uniform(-1, 1) * PARAMS["box_shift"] * w
    cy = y + h / 2 + rng.uniform(-1, 1) * PARAMS["box_shift"] * h
    nx = int(round(min(max(0, cx - nw / 2), max(0, width - nw))))
    ny = int(round(min(max(0, cy - nh / 2), max(0, height - nh))))
    return (nx, ny, min(nw, width - nx), min(nh, height - ny))


def photometric(x, rng):
    """Brillo/contraste/gamma/desenfoque/ruido sobre una entrada (H, W, 1) en [0, 1]."""
    out = x[:, :, 0].astype(np.float32)
    if rng.random() < PARAMS["blur_p"]:
        sigma = rng.uniform(0.3, 1.0)
        out = cv2.GaussianBlur(out, (3, 3), sigma)
    mean = float(out.mean())
    out = (out - mean) * rng.uniform(*PARAMS["contrast"]) + mean
    out = out + rng.uniform(-PARAMS["brightness"], PARAMS["brightness"])
    out = np.clip(out, 0.0, 1.0) ** rng.uniform(*PARAMS["gamma"])
    if rng.random() < PARAMS["noise_p"]:
        out = out + rng.normal(0.0, rng.uniform(0.0, PARAMS["noise_sigma"]), out.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)[:, :, None]


def geometric(x, rng):
    """Rotación pequeña y volteo horizontal de una entrada (H, W, 1)."""
    out = x[:, :, 0]
    size = out.shape[0]
    angle = rng.uniform(-PARAMS["rotation_deg"], PARAMS["rotation_deg"])
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    out = cv2.warpAffine(out, matrix, (size, size), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < PARAMS["hflip_p"]:
        out = out[:, ::-1]
    return np.ascontiguousarray(out, dtype=np.float32)[:, :, None]


def augment_sample(sample, rng, spec=None):
    """Entrada aumentada de una ``training.data.Sample`` (usa su imagen normalizada)."""
    spec = PreprocessSpec() if spec is None else spec
    if sample.normalized is not None:
        box = jitter_box(sample.box, sample.normalized.shape, rng)
        crop, _ = crop_from_box(sample.normalized, box, sample.crop_margin)
        x = classifier_input(crop, spec)
    else:
        x = sample.x
    return photometric(geometric(x, rng), rng)


def augment_batch(samples, rng, spec=None) -> np.ndarray:
    return np.stack([augment_sample(s, rng, spec) for s in samples]).astype(np.float32)
