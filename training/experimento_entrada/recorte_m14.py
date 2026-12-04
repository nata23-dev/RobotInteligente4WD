"""Localizador robusto con refinamiento de recorte (Variante B, reutilizado de M14).

Implementación autocontenida para el experimento M22 sin modificar ``ai/perception.py``
ni fusionar la rama ``feat/fase-14-percepcion-robusta``. Reproduce la propuesta
cromática + clasificación CIELAB/k-means (``ai.color_robusto``) y el refinamiento
``crop_refine`` de M14.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import cv2
import numpy as np

from ai.color_robusto import (
    RobustColorConfig,
    chromatic_mask,
    default_prior_calibration,
    estimate_color,
)
from ai.transforms import digital, normalize
from training.data import DOMINANCE, MAX_NEGATIVE_CROPS, vision_config_for

ALL_COLORS = ("rojo", "verde", "azul")


@dataclass(frozen=True)
class M14Params:
    s_min: int = 38
    v_min: int = 28
    v_spec: int = 245
    s_spec: int = 65
    chroma_min: float = 12.0
    score_floor: int = 58
    otsu_weight: float = 0.65
    otsu_cap: int = 125
    color_space: str = "lab"
    color_seg_mode: str = "lab_kmeans"
    color_min_score: float = 0.20
    color_min_margin: float = 0.12
    max_crop_side: int = 96
    crop_pad: float = 0.10
    refine_pad_ratio: float = 0.08
    refine_min_side_px: int = 16


def _refine_box_m14(
    box: tuple[int, int, int, int],
    stencil: np.ndarray,
    color_mask: np.ndarray | None,
    frame_shape: tuple[int, int],
    pad_ratio: float = 0.08,
    min_side: int = 16,
) -> tuple[int, int, int, int]:
    """Refinamiento de caja M14: expansión conectada + margen proporcional + lado mínimo."""
    h, w = frame_shape
    bx, by, bw, bh = box
    rx, ry, rw, rh = bx, by, bw, bh

    if color_mask is not None:
        pad_win = max(24, min(140, int(round(0.60 * max(bw, bh)))))
        wx0, wy0 = max(0, bx - pad_win), max(0, by - pad_win)
        wx1, wy1 = min(w, bx + bw + pad_win), min(h, by + bh + pad_win)
        sub_mask = color_mask[wy0:wy1, wx0:wx1]
        if cv2.countNonZero(sub_mask) > 0:
            seed = np.zeros_like(sub_mask)
            seed[by - wy0 : by - wy0 + bh, bx - wx0 : bx - wx0 + bw] = stencil
            dil_r = max(3, min(15, int(round(0.10 * max(bw, bh)))))
            k = 2 * dil_r + 1
            seed_dil = cv2.dilate(seed, np.ones((k, k), np.uint8))
            n_lbl, labels = cv2.connectedComponents(sub_mask, connectivity=8)
            if n_lbl > 1:
                touching = set(np.unique(labels[seed_dil > 0]).tolist())
                touching.discard(0)
                if touching:
                    merged = np.isin(labels, list(touching))
                    ys, xs = np.nonzero(merged)
                    if xs.size > 0:
                        rx = int(wx0 + xs.min())
                        ry = int(wy0 + ys.min())
                        rw = int(xs.max() - xs.min() + 1)
                        rh = int(ys.max() - ys.min() + 1)

    if pad_ratio > 0.0:
        pad = int(round(pad_ratio * max(rw, rh)))
        x0 = max(0, rx - pad)
        y0 = max(0, ry - pad)
        x1 = min(w, rx + rw + pad)
        y1 = min(h, ry + rh + pad)
        rx, ry, rw, rh = x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    if rw < min_side:
        diff = min_side - rw
        x0 = max(0, rx - diff // 2)
        x1 = min(w, x0 + min_side)
        x0 = max(0, x1 - min_side)
        rx, rw = x0, max(1, x1 - x0)
    if rh < min_side:
        diff = min_side - rh
        y0 = max(0, ry - diff // 2)
        y1 = min(h, y0 + min_side)
        y0 = max(0, y1 - min_side)
        ry, rh = y0, max(1, y1 - y0)

    return (int(rx), int(ry), int(rw), int(rh))


def locate_m14_refined(
    img_bgr: np.ndarray,
    transform_dict: dict | None,
    label: str,
    color: str,
    params: M14Params | None = None,
) -> tuple[np.ndarray, list[tuple[tuple[int, int, int, int], str]], str]:
    """Localiza candidatos con el detector robusto + ``crop_refine`` de M14.

    Devuelve ``(normalized_bgr, [(box_xywh, box_source), ...], reason_if_empty)``.
    """
    p = params or M14Params()
    cfg = copy.deepcopy(vision_config_for(transform_dict or {}))
    normalized = normalize(img_bgr, cfg)
    image = digital(normalized, cfg["digital"])
    h, w = image.shape[:2]

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    search = cfg["search_roi"]
    rect = search["rect"] if search["enabled"] else [0.0, 0.0, 1.0, 1.0]
    sx, sy, sw, sh = rect
    x0, y0 = int(sx * w), int(sy * h)
    x1, y1 = min(w, int((sx + sw) * w)), min(h, int((sy + sh) * h))
    roi_mask = np.zeros((h, w), np.uint8)
    roi_mask[y0:y1, x0:x1] = 255

    valid = chromatic_mask(
        hsv, s_min=p.s_min, v_min=p.v_min, v_spec=p.v_spec, s_spec=p.s_spec
    )
    ab = lab[:, :, 1:3].astype(np.float32) - 128.0
    roi_bool = roi_mask > 0
    roi_ab = ab[::4, ::4][roi_bool[::4, ::4]]
    if roi_ab.size > 0:
        bg_a = float(np.median(roi_ab[:, 0]))
        bg_b = float(np.median(roi_ab[:, 1]))
        chroma = np.hypot(ab[:, :, 0] - bg_a, ab[:, :, 1] - bg_b)
    else:
        chroma = np.hypot(ab[:, :, 0], ab[:, :, 1])

    s_norm = hsv[:, :, 1].astype(np.float32) * (1.0 / 255.0)
    c_norm = np.clip(chroma * (1.0 / 60.0), 0.0, 1.0)
    score = np.clip((0.35 * s_norm + 0.65 * c_norm) * 255.0, 0.0, 255.0).astype(np.uint8)
    roi_scores = score[roi_bool]
    if roi_scores.size > 0 and float(np.std(roi_scores)) >= 5.0:
        otsu_t, _ = cv2.threshold(roi_scores, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        blended = int(round(p.otsu_weight * float(otsu_t) + (1.0 - p.otsu_weight) * p.score_floor))
        thresh = max(p.score_floor, min(p.otsu_cap, blended))
    else:
        thresh = p.score_floor

    proposal = ((score >= thresh) & valid & (chroma >= p.chroma_min) & roi_bool).astype(
        np.uint8
    ) * 255
    for op, ksz in (
        (cv2.MORPH_OPEN, cfg["open_kernel"]),
        (cv2.MORPH_CLOSE, cfg["close_kernel"]),
    ):
        proposal = cv2.morphologyEx(proposal, op, np.ones((ksz, ksz), np.uint8))
    proposal = cv2.bitwise_and(proposal, roi_mask)

    contours, _ = cv2.findContours(proposal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    f = cfg["filters"]
    color_cfg = RobustColorConfig(
        space=p.color_space,
        seg_mode=p.color_seg_mode,
        min_score=p.color_min_score,
        min_margin=p.color_min_margin,
    )
    calibration = default_prior_calibration()

    masks = {col: np.zeros((h, w), np.uint8) for col in ALL_COLORS}
    candidates = []  # (area, color, box, stencil)

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < cfg["min_area"] or area > cfg["max_area_ratio"] * w * h:
            continue
        if area / max(1, w * h) < f["min_area_ratio"]:
            continue
        box = cv2.boundingRect(contour)
        bx, by, bw, bh = box
        if bw < f["min_width"] or bh < f["min_height"]:
            continue
        if not f["aspect_min"] <= bw / max(1, bh) <= f["aspect_max"]:
            continue
        if f["reject_border"] and (bx <= x0 or by <= y0 or bx + bw >= x1 or by + bh >= y1):
            continue

        pad = int(round(p.crop_pad * max(bw, bh)))
        cx0, cy0 = max(0, bx - pad), max(0, by - pad)
        cx1, cy1 = min(w, bx + bw + pad), min(h, by + bh + pad)
        crop = image[cy0:cy1, cx0:cx1]
        ch, cw = crop.shape[:2]
        if max(ch, cw) > p.max_crop_side:
            sc = p.max_crop_side / float(max(ch, cw))
            crop = cv2.resize(
                crop,
                (max(4, int(round(cw * sc))), max(4, int(round(ch * sc)))),
                interpolation=cv2.INTER_AREA,
            )
        cres = estimate_color(crop, calibration=calibration, config=color_cfg)
        if cres.color is None:
            continue
        solidity = min(1.0, area / max(1.0, float(cv2.contourArea(cv2.convexHull(contour)))))
        extent = area / max(1.0, float(bw * bh))
        fill = float(cres.valid_fraction)
        if solidity < f["solidity_min"] or extent < f["extent_min"] or fill < f["fill_min"]:
            continue

        cv2.drawContours(masks[cres.color], [contour], -1, 255, -1)
        stencil = np.zeros((bh, bw), np.uint8)
        local = contour - np.array([[[bx, by]]])
        cv2.drawContours(stencil, [local], -1, 255, -1)
        candidates.append((area, cres.color, box, stencil))

    # Refinar cajas después de construir las máscaras completas por color
    refined_objs = []
    for area, c_col, box, stencil in candidates:
        rbox = _refine_box_m14(
            box,
            stencil,
            masks.get(c_col),
            (h, w),
            pad_ratio=p.refine_pad_ratio,
            min_side=p.refine_min_side_px,
        )
        refined_objs.append((area, c_col, rbox))

    negative = label == "no_objetivo"
    if negative and color == "sin_color":
        same = refined_objs
    else:
        same = [o for o in refined_objs if o[1] == color]

    same.sort(key=lambda x: -x[0])
    if negative and same:
        return normalized, [(b, "m14_robusto_refinado") for _, _, b in same[:MAX_NEGATIVE_CROPS]], ""
    if len(same) == 1:
        return normalized, [(same[0][2], "m14_robusto_refinado")], ""
    if len(same) > 1 and same[0][0] >= DOMINANCE * same[1][0]:
        return normalized, [(same[0][2], "m14_robusto_dominante")], ""
    if same:
        return normalized, [], "varios_candidatos_sin_dominante"
    return normalized, [], "sin_candidato"
