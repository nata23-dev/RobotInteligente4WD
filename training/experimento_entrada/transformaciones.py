"""Transformaciones geométricas, relleno sin deformar, ventana de contexto y aumento/ruido (M22).

Módulo puro (NumPy + OpenCV) compartido entre el exportador local, las pruebas
sintéticas y el cuaderno de Colab. No modifica imágenes recibidas in-place.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ai.preprocess import crop_from_box
from ai.transforms import digital, normalize
from training.data import vision_config_for


def orient_image_like_app(img_bgr: np.ndarray, transform_dict: dict | None) -> np.ndarray:
    """Orienta y aplica transformaciones digitales exactamente como la aplicación en vivo.

    Reutiliza ``vision_config_for(transform_dict)``, ``ai.transforms.normalize``
    (rotación 0/90/180/270 y volteos) y ``ai.transforms.digital``.
    """
    if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3:
        raise ValueError("img_bgr debe ser un arreglo BGR 3D válido")
    cfg = vision_config_for(transform_dict or {})
    norm = normalize(img_bgr, cfg)
    return digital(norm, cfg["digital"])


def pad_to_square_with_box(
    img_bgr: np.ndarray,
    box_xywh: tuple[int, int, int, int] | None = None,
    size: int | None = None,
    pad: str = "constant",
) -> tuple[np.ndarray, tuple[float, float, float, float] | None]:
    """Rellena a cuadrado SIN deformar la relación de aspecto y mapea la caja a [0, 1].

    Parameters
    ----------
    img_bgr : np.ndarray
        Imagen BGR (H, W, 3).
    box_xywh : tuple | None
        Caja opcional ``(x, y, w, h)`` en coordenadas de ``img_bgr``.
    size : int | None
        Si se especifica (p. ej. 64 o 128), reescala el cuadrado resultante con ``INTER_AREA``.
    pad : str
        ``"constant"`` (negro) o ``"replicate"``.

    Returns
    -------
    out_bgr : np.ndarray
        Imagen cuadrada (``(side, side, 3)`` o ``(size, size, 3)``).
    box_norm_xyxy : tuple[float, float, float, float] | None
        Caja normalizada ``(x0, y0, x1, y1)`` en ``[0, 1]`` dentro de ``out_bgr``,
        o ``None`` si ``box_xywh`` es ``None``.
    """
    border_map = {"constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE}
    if pad not in border_map:
        raise ValueError(f"pad inválido: {pad!r}")
    h, w = img_bgr.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    left = (side - w) // 2
    bottom = side - h - top
    right = side - w - left

    if top or bottom or left or right:
        square = cv2.copyMakeBorder(
            img_bgr, top, bottom, left, right, border_map[pad], value=(0, 0, 0)
        )
    else:
        square = img_bgr.copy()

    box_norm = None
    if box_xywh is not None:
        bx, by, bw, bh = box_xywh
        x0 = max(0.0, min(1.0, (bx + left) / float(side)))
        y0 = max(0.0, min(1.0, (by + top) / float(side)))
        x1 = max(0.0, min(1.0, (bx + bw + left) / float(side)))
        y1 = max(0.0, min(1.0, (by + bh + top) / float(side)))
        box_norm = (float(x0), float(y0), float(x1), float(y1))

    if size is not None:
        square = cv2.resize(square, (int(size), int(size)), interpolation=cv2.INTER_AREA)

    return square, box_norm


def extract_crop_variant(
    normalized_bgr: np.ndarray,
    box_xywh: tuple[int, int, int, int],
    margin: float = 0.12,
    size: int = 64,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Extrae el recorte (A o B) con ``crop_from_box`` y mapea la caja original a [0, 1].

    Devuelve el recorte BGR (sin reescalar para preservar compatibilidad con
    ``classifier_input`` si ``size is None``, o reescalado cuadrado si se pide
    ``size``) y la caja normalizada ``(x0, y0, x1, y1)`` dentro de la entrada cuadrada
    final (tal como la verá la CNN y Grad-CAM).
    """
    crop_bgr, (x1, y1, _x2, _y2) = crop_from_box(normalized_bgr, box_xywh, margin)
    bx, by, bw, bh = box_xywh
    rel_box = (bx - x1, by - y1, bw, bh)
    _, box_norm = pad_to_square_with_box(crop_bgr, rel_box, size=size, pad="constant")
    return crop_bgr, box_norm


def extract_context_window(
    normalized_bgr: np.ndarray,
    box_xywh: tuple[int, int, int, int],
    k: float = 2.0,
    size: int | None = 64,
    pad: str = "constant",
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Variante E: ventana cuadrada centrada en el centroide del candidato de lado k × max(bw, bh).

    Si la ventana sobresale de los bordes de la imagen, se rellena con borde
    constante (negro) para mantener el centroide centrado y NO deformar la figura.

    Returns
    -------
    window_bgr : np.ndarray
        Ventana cuadrada (``(side, side, 3)`` o ``(size, size, 3)``).
    box_norm_xyxy : tuple[float, float, float, float]
        Caja de la figura en coordenadas normalizadas ``[0, 1]`` dentro de la ventana.
    """
    if k <= 0 or not math.isfinite(k):
        raise ValueError("k debe ser un número finito > 0")
    h, w = normalized_bgr.shape[:2]
    bx, by, bw, bh = [float(v) for v in box_xywh]
    if bw <= 0 or bh <= 0:
        raise ValueError("box_xywh debe tener ancho y alto positivos")

    cx = bx + 0.5 * bw
    cy = by + 0.5 * bh
    side = max(4, int(round(k * max(bw, bh))))

    x0 = int(round(cx - 0.5 * side))
    y0 = int(round(cy - 0.5 * side))
    x1 = x0 + side
    y1 = y0 + side

    # Recorte seguro con relleno si excede los límites de la imagen
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - w)
    pad_bottom = max(0, y1 - h)

    sx0 = max(0, x0)
    sy0 = max(0, y0)
    sx1 = min(w, x1)
    sy1 = min(h, y1)

    patch = normalized_bgr[sy0:sy1, sx0:sx1]
    if patch.size == 0:
        window = np.zeros((side, side, 3), dtype=np.uint8)
    else:
        border_mode = cv2.BORDER_CONSTANT if pad == "constant" else cv2.BORDER_REPLICATE
        window = cv2.copyMakeBorder(
            patch, pad_top, pad_bottom, pad_left, pad_right, border_mode, value=(0, 0, 0)
        )
        if window.shape[0] != side or window.shape[1] != side:
            window = cv2.resize(window, (side, side), interpolation=cv2.INTER_AREA)

    # Coordenadas de la caja original dentro de la ventana cuadrada [0, side]
    nx0 = max(0.0, min(1.0, (bx - x0) / float(side)))
    ny0 = max(0.0, min(1.0, (by - y0) / float(side)))
    nx1 = max(0.0, min(1.0, (bx + bw - x0) / float(side)))
    ny1 = max(0.0, min(1.0, (by + bh - y0) / float(side)))

    if size is not None:
        window = cv2.resize(window, (int(size), int(size)), interpolation=cv2.INTER_AREA)

    return window, (float(nx0), float(ny0), float(nx1), float(ny1))


def augment_with_noise(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    box_norm_xyxy: tuple[float, float, float, float] | None = None,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Aumento de datos y ruido realista SIN recortar la figura.

    Incluye:
    - Geometría: rotación pequeña, zoom y desplazamiento (acotados para que
      ``box_norm_xyxy`` permanezca íntegramente dentro del cuadro si se provee).
    - Fotometría: brillo, contraste, gamma, matiz leve y saturación.
    - Desenfoque gaussiano leve.
    - Ruido gaussiano aditivo y ruido sal y pimienta.
    """
    c = cfg or {}
    h, w = img_bgr.shape[:2]

    rot_lo, rot_hi = c.get("rotation_deg_range", (-12.0, 12.0))
    zoom_lo, zoom_hi = c.get("zoom_range", (0.90, 1.10))
    shift_lo, shift_hi = c.get("shift_frac_range", (-0.06, 0.06))
    keep_unclipped = bool(c.get("keep_figure_unclipped", True))

    angle = float(rng.uniform(rot_lo, rot_hi))
    scale = float(rng.uniform(zoom_lo, zoom_hi))
    dx = float(rng.uniform(shift_lo, shift_hi)) * w
    dy = float(rng.uniform(shift_lo, shift_hi)) * h

    # Garantizar que las 4 esquinas de la caja de la figura no salgan del cuadro
    if keep_unclipped and box_norm_xyxy is not None:
        bx0, by0, bx1, by1 = box_norm_xyxy
        corners = np.array(
            [
                [bx0 * w, by0 * h, 1.0],
                [bx1 * w, by0 * h, 1.0],
                [bx1 * w, by1 * h, 1.0],
                [bx0 * w, by1 * h, 1.0],
            ],
            dtype=np.float64,
        )
        # Si el zoom hace que la figura se salga, reducir escala primero
        for attempt_scale in (scale, min(scale, 1.0), 0.95, 0.90):
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, attempt_scale)
            mat[0, 2] += dx
            mat[1, 2] += dy
            pts = corners @ mat.T
            if (
                pts[:, 0].min() >= 0.0
                and pts[:, 0].max() <= w - 1.0
                and pts[:, 1].min() >= 0.0
                and pts[:, 1].max() <= h - 1.0
            ):
                scale = attempt_scale
                break
        else:
            # Si aún con zoom reducido el desplazamiento la saca, acotar desplazamiento
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, min(scale, 1.0))
            pts = corners @ mat.T
            min_dx = -pts[:, 0].min()
            max_dx = (w - 1.0) - pts[:, 0].max()
            min_dy = -pts[:, 1].min()
            max_dy = (h - 1.0) - pts[:, 1].max()
            if min_dx <= max_dx and min_dy <= max_dy:
                dx = float(np.clip(dx, min_dx, max_dx))
                dy = float(np.clip(dy, min_dy, max_dy))
            else:
                angle, scale, dx, dy = 0.0, 1.0, 0.0, 0.0

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    out = cv2.warpAffine(img_bgr, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    # Matiz leve y saturación en HSV
    hue_lo, hue_hi = c.get("hue_delta_deg_cv_range", (-8, 8))
    sat_lo, sat_hi = c.get("saturation_scale_range", (0.85, 1.15))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(hue_lo, hue_hi))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(sat_lo, sat_hi)), 0.0, 255.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Brillo, contraste y gamma en float32 [0, 1]
    out_f = out.astype(np.float32) / 255.0
    con_lo, con_hi = c.get("contrast_range", (0.80, 1.20))
    bri_lo, bri_hi = c.get("brightness_delta_range", (-0.12, 0.12))
    gam_lo, gam_hi = c.get("gamma_range", (0.80, 1.25))

    contrast = float(rng.uniform(con_lo, con_hi))
    brightness = float(rng.uniform(bri_lo, bri_hi))
    gamma = float(rng.uniform(gam_lo, gam_hi))

    out_f = np.clip((out_f - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    out_f = np.power(out_f, gamma, dtype=np.float32)

    # Desenfoque leve
    blur_prob = float(c.get("blur_prob", 0.30))
    if rng.random() < blur_prob:
        bs_lo, bs_hi = c.get("blur_sigma_range", (0.3, 1.0))
        out_f = cv2.GaussianBlur(out_f, (3, 3), float(rng.uniform(bs_lo, bs_hi)))

    # Ruido gaussiano
    gn_prob = float(c.get("gaussian_noise_prob", 0.50))
    if rng.random() < gn_prob:
        gs_lo, gs_hi = c.get("gaussian_noise_sigma_range", (0.01, 0.05))
        sigma = float(rng.uniform(gs_lo, gs_hi))
        noise = rng.normal(0.0, sigma, size=out_f.shape).astype(np.float32)
        out_f = np.clip(out_f + noise, 0.0, 1.0)

    # Ruido sal y pimienta
    sp_apply = float(c.get("salt_pepper_apply_prob", 0.30))
    if rng.random() < sp_apply:
        sp_lo, sp_hi = c.get("salt_pepper_prob_range", (0.002, 0.015))
        p = float(rng.uniform(sp_lo, sp_hi))
        u = rng.random((h, w))
        out_f[u < (p * 0.5)] = 0.0
        out_f[u > (1.0 - p * 0.5)] = 1.0

    return np.rint(np.clip(out_f, 0.0, 1.0) * 255.0).astype(np.uint8)
