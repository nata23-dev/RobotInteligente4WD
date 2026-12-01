"""Aumentos SOLO para entrenamiento (nunca en validación ni prueba).

Los problemas reales del dataset son de iluminación y perspectiva, así que:

* Geométricos: variación de la caja del detector (posición ±8 %, tamaño
  0,90–1,15) y nuevo recorte con ``crop_from_box`` + ``classifier_input`` (la
  misma tubería que en vivo), rotación pequeña (±10°) y volteo horizontal.
* Fotométricos sobre la entrada en grises: brillo (±0,20), contraste
  (0,7–1,4), gamma (0,7–1,5), desenfoque ligero y ruido gaussiano.
* **Sin cambios de tono/color**: la entrada es en grises.

Todo con un ``numpy.random.Generator`` explícito: misma semilla ⇒ mismos aumentos.

M2c:

* Los aumentos trabajan sobre la etapa ``ai.preprocess.unit_input`` (gris en
  ``[0, 1]``) y al final se aplica ``ai.preprocess.finish_input`` con la
  especificación del modelo (normalización por recorte, bordes Sobel): el MISMO
  código que la aplicación. Con la especificación por defecto ``finish_input``
  es la identidad, así que el resultado es idéntico al de M2.
* ``STRONG_PARAMS``: aumentos fuertes pre-registrados de la variante V3.
* ``augment_cached``: igual que ``augment_sample`` pero desde la caché de
  recortes con contexto (``training.crop_cache``), sin la imagen completa. Las
  cuentas se hacen en coordenadas de la imagen completa (se guarda su tamaño y
  el origen del contexto), así que mientras el recorte aumentado cae dentro del
  contexto guardado el resultado es **idéntico** al de ``augment_sample``.
"""

from __future__ import annotations

import cv2
import numpy as np

from ai.preprocess import PreprocessSpec, classifier_input, crop_from_box, finish_input, unit_input
from ai.transforms import crop_bounds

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

# V3 (M2c): aumentos FUERTES, fijados ANTES de ver resultados. Caja desplazada
# ±15 % y escalada 0,85–1,15 dentro del contexto de margen 0,30 de la caché;
# fotométricos más amplios y desenfoque más fuerte (núcleo 5×5, σ hasta 1,5).
STRONG_PARAMS = {
    "box_shift": 0.15,
    "box_scale": (0.85, 1.15),
    "rotation_deg": 10.0,
    "hflip_p": 0.5,
    "brightness": 0.25,
    "contrast": (0.5, 1.6),
    "gamma": (0.5, 2.0),
    "blur_p": 0.5,
    "blur_sigma": (0.3, 1.5),
    "blur_kernel": 5,
    "noise_p": 0.5,
    "noise_sigma": 0.08,
}


def jitter_box(box, shape, rng, params=None):
    """Caja perturbada dentro de la imagen ``shape`` (alto, ancho)."""
    params = PARAMS if params is None else params
    x, y, w, h = box
    height, width = shape[:2]
    scale = rng.uniform(*params["box_scale"])
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    cx = x + w / 2 + rng.uniform(-1, 1) * params["box_shift"] * w
    cy = y + h / 2 + rng.uniform(-1, 1) * params["box_shift"] * h
    nx = int(round(min(max(0, cx - nw / 2), max(0, width - nw))))
    ny = int(round(min(max(0, cy - nh / 2), max(0, height - nh))))
    return (nx, ny, min(nw, width - nx), min(nh, height - ny))


def photometric(x, rng, params=None):
    """Brillo/contraste/gamma/desenfoque/ruido sobre una entrada (H, W, 1) en [0, 1]."""
    params = PARAMS if params is None else params
    out = x[:, :, 0].astype(np.float32)
    if rng.random() < params["blur_p"]:
        sigma = rng.uniform(*params.get("blur_sigma", (0.3, 1.0)))
        k = params.get("blur_kernel", 3)
        out = cv2.GaussianBlur(out, (k, k), sigma)
    mean = float(out.mean())
    out = (out - mean) * rng.uniform(*params["contrast"]) + mean
    out = out + rng.uniform(-params["brightness"], params["brightness"])
    out = np.clip(out, 0.0, 1.0) ** rng.uniform(*params["gamma"])
    if rng.random() < params["noise_p"]:
        out = out + rng.normal(0.0, rng.uniform(0.0, params["noise_sigma"]), out.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)[:, :, None]


def geometric(x, rng, params=None):
    """Rotación pequeña y volteo horizontal de una entrada (H, W, 1)."""
    params = PARAMS if params is None else params
    out = x[:, :, 0]
    size = out.shape[0]
    angle = rng.uniform(-params["rotation_deg"], params["rotation_deg"])
    matrix = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    out = cv2.warpAffine(out, matrix, (size, size), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < params["hflip_p"]:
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


# ---------------------------------------------------------------------------
# M2c: aumentos desde la caché de recortes con contexto
# ---------------------------------------------------------------------------


def context_crop(sample, box, margin, stats=None):
    """``crop_from_box`` equivalente sobre el contexto guardado de ``sample``.

    ``box`` está en coordenadas de la imagen completa (``sample.image_shape``).
    Los límites se calculan con ``crop_bounds`` sobre la imagen completa (igual
    que en vivo) y se trasladan al contexto. Si exceden el contexto se recortan
    a él y se cuenta en ``stats["clipped"]`` (el resultado deja de ser idéntico
    al de la imagen completa; el informe lo declara).
    """
    height, width = sample.image_shape[:2]
    x1, y1, x2, y2 = crop_bounds(box, (width, height), margin)
    ox, oy = sample.context_origin
    ch, cw = sample.context.shape[:2]
    cx1, cy1 = max(0, x1 - ox), max(0, y1 - oy)
    cx2, cy2 = min(cw, x2 - ox), min(ch, y2 - oy)
    if stats is not None:
        stats["crops"] = stats.get("crops", 0) + 1
        if (cx1, cy1, cx2, cy2) != (x1 - ox, y1 - oy, x2 - ox, y2 - oy):
            stats["clipped"] = stats.get("clipped", 0) + 1
    if cx2 <= cx1 or cy2 <= cy1:  # imposible con cajas del detector; por robustez
        return sample.crop
    return sample.context[cy1:cy2, cx1:cx2]


def augment_cached(sample, rng, spec=None, params=None, stats=None):
    """Entrada aumentada desde la caché (misma secuencia aleatoria que ``augment_sample``).

    1. Caja perturbada (``jitter_box`` en coordenadas de la imagen completa).
    2. Recorte con el margen del modelo desde el contexto (``context_crop``).
    3. ``unit_input`` → rotación/volteo → fotométricos (en ``[0, 1]``).
    4. ``finish_input`` con la especificación del modelo (código de la aplicación).
    """
    spec = PreprocessSpec() if spec is None else spec
    params = PARAMS if params is None else params
    box = jitter_box(sample.box, sample.image_shape, rng, params)
    crop = context_crop(sample, box, sample.crop_margin, stats)
    unit = unit_input(crop, spec.unit_spec)
    unit = photometric(geometric(unit, rng, params), rng, params)
    return finish_input(unit, spec)


def augment_cached_batch(samples, rng, spec=None, params=None, stats=None) -> np.ndarray:
    return np.stack([augment_cached(s, rng, spec, params, stats)
                     for s in samples]).astype(np.float32)
