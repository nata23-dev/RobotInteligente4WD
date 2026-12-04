"""Localizador/recuperador robusto de recortes para entrenamiento (M11b).

Módulo opt-in de lógica pura (stdlib, NumPy, OpenCV) que complementa a
``training.data.locate`` exclusivamente cuando el localizador original no
produjo recorte en una foto positiva aceptada.

Principios:
- NO modifica ``training.data.locate``, ``ai/perception.py``, ``ai/preprocess.py``
  ni el firmware.
- Usa la segmentación robusta CIELAB/k-means de ``ai/color_robusto.py``
  (``lab_seg_kmeans``) y el color de la etiqueta humana únicamente como prior
  para construir el dataset de entrenamiento/evaluación offline.
- Restringe la búsqueda a la zona de suelo (ROI), descarta la garra/estructura
  fija y el fondo acromático o de color distinto, aplica morfología, elige un
  componente dominante por área, solidez y cercanía al suelo y se abstiene
  (``sin_recorte``) ante empates o ambigüedad.
- Verifica obligatoriamente que el recorte recuperado conserve el color
  etiquetado según ``ai.color_robusto.estimate_color(..., space="lab",
  seg_mode="lab_kmeans")``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ai.color_robusto import (
    ColorCalibration,
    RobustColorConfig,
    RobustColorResult,
    _kmeans_2_lab,
    chromatic_mask,
    circular_distance,
    default_prior_calibration,
    estimate_color,
)
from ai.preprocess import crop_from_box
from ai.transforms import digital
from app.contracts import COLORS

# Franja de suelo en coordenadas normalizadas (x0, y0, x1, y1).
# El 99% de las figuras válidas sobre la mesa/suelo tienen y0 >= 0.48 y base y1 >= 0.55;
# iniciar en y=0.45 y exigir base >= 0.54 evita techo, repisas, respaldos de sillas y paredes.
DEFAULT_FLOOR_ROI = (0.0, 0.45, 1.0, 0.94)
DEFAULT_MIN_BASE_Y_FRAC = 0.54

# Franja fija lateral izquierda donde aparece la estructura oscura del brazo/garra
# en varias sesiones: se exige mayor croma y luminancia para no confundir reflejos oscuros.
DEFAULT_CLAW_LEFT_FRAC = 0.16

# Umbrales de segmentación y dominancia (conservadores; sin relajar para subir conteos)
DEFAULT_S_MIN = 28
DEFAULT_V_MIN = 22
DEFAULT_MIN_CHROMA = 8.0
# Para azul exigimos mayor saturación y croma para no confundir fondos blancos/grises
# o sombras oscuras azuladas (sillas, mochilas, paredes bajo luz fría).
BLUE_S_MIN = 75
BLUE_V_MIN = 28
BLUE_MIN_CHROMA = 16.0
DEFAULT_CLAW_MIN_CHROMA = 16.0
DEFAULT_CLAW_MIN_V = 45
DEFAULT_MIN_PIXEL_AFFINITY = 0.30
DEFAULT_MIN_PIXEL_MARGIN = 0.06
DEFAULT_MIN_SOLIDITY = 0.48
DEFAULT_MIN_EXTENT = 0.30
DEFAULT_MAX_BOX_AREA_RATIO = 0.35
DEFAULT_DOMINANCE_SCORE = 2.2
DEFAULT_DOMINANCE_AREA = 1.8

ROBUST_ESTIMATOR_CONFIG = RobustColorConfig(
    space="lab",
    seg_mode="lab_kmeans",
    white_balance="none",
    clahe_v=False,
)


@dataclass(frozen=True)
class RobustCandidate:
    box: tuple[int, int, int, int]
    area: float
    solidity: float
    extent: float
    floor_weight: float
    mean_affinity: float
    score: float


@dataclass(frozen=True)
class RobustCropResult:
    box: tuple[int, int, int, int] | None
    reason: str
    box_source: str = "recuperado_robusto"
    color_check: RobustColorResult | None = None
    solidity: float = 0.0
    score: float = 0.0
    n_candidates: int = 0


def _lab_affinity_maps(
    ab: np.ndarray,
    calibration: ColorCalibration,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Calcula la afinidad angular Lab en ``[0, 1]`` para cada color y el mapa de croma."""
    a = ab[:, :, 0].astype(np.float32)
    b = ab[:, :, 1].astype(np.float32)
    chroma = np.hypot(a, b)
    angles = (np.degrees(np.arctan2(b, a)) % 360.0).astype(np.float32)
    affinities: dict[str, np.ndarray] = {}
    for c in COLORS:
        p = calibration.prototypes[c]
        sigma = max(26.0, 1.2 * float(p.lab_half_width))
        dist = circular_distance(angles, float(p.lab_angle), 360.0).astype(np.float32)
        affinities[c] = np.exp(-0.5 * (dist / sigma) ** 2).astype(np.float32)
    return affinities, chroma


def _refine_with_lab_kmeans(
    ab_roi: np.ndarray,
    candidate_mask: np.ndarray,
    target_aff: np.ndarray,
    chroma: np.ndarray,
) -> np.ndarray:
    """Separa figura vs fondo teñido dentro del ROI mediante k-means de 2 clusters en (a*, b*).

    Usa ``ai.color_robusto._kmeans_2_lab`` cuando la máscara inicial ocupa una
    fracción grande del ROI (p. ej. piso o pared azulada que compite con una
    figura azul), reteniendo el cluster con mayor producto afinidad×croma.
    """
    n_pos = int(np.count_nonzero(candidate_mask))
    total = int(candidate_mask.size)
    if n_pos < 40 or total == 0:
        return candidate_mask
    # Si los píxeles candidatos ocupan > 12% del ROI, probable contaminación de fondo teñido:
    # segmentar en 2 clusters en (a*, b*) sobre los píxeles candidatos para aislar la figura.
    if n_pos / float(total) <= 0.12:
        return candidate_mask

    pts = ab_roi[candidate_mask].astype(np.float32)
    aff_vals = target_aff[candidate_mask].astype(np.float32)
    chr_vals = chroma[candidate_mask].astype(np.float32)
    strength = aff_vals * chr_vals
    if float(np.std(strength)) < 2.5:
        return candidate_mask

    # Inicialización determinista (idéntica en espíritu a _kmeans_2_lab): p15 vs p85
    lo_idx = int(np.argmin(np.abs(strength - np.percentile(strength, 15.0))))
    hi_idx = int(np.argmin(np.abs(strength - np.percentile(strength, 85.0))))
    c0 = pts[lo_idx].copy()
    c1 = pts[hi_idx].copy()
    assign = np.zeros(len(pts), dtype=bool)
    for _ in range(8):
        d0 = np.sum((pts - c0) ** 2, axis=1)
        d1 = np.sum((pts - c1) ** 2, axis=1)
        assign = d1 < d0
        if not np.any(assign) or np.all(assign):
            return candidate_mask
        c0 = pts[~assign].mean(axis=0)
        c1 = pts[assign].mean(axis=0)

    # Elegir el cluster con mayor afinidad×croma mediana (la figura frente al fondo pálido)
    s0 = float(np.median(strength[~assign]))
    s1 = float(np.median(strength[assign]))
    keep = assign if s1 >= s0 else ~assign
    # Solo aplicar separación si hay contraste real entre clusters (>= 1.35x)
    hi_s, lo_s = (s1, s0) if s1 >= s0 else (s0, s1)
    if hi_s < 1.35 * max(1.0, lo_s):
        return candidate_mask

    refined = np.zeros_like(candidate_mask, dtype=bool)
    refined[candidate_mask] = keep
    # Respaldo con _kmeans_2_lab a nivel de ROI para coherencia espacial
    interior = np.ones(candidate_mask.shape, dtype=bool)
    km_fg = _kmeans_2_lab(ab_roi, interior)
    inter = refined & km_fg
    if int(np.count_nonzero(inter)) >= 40:
        return inter
    return refined


def _extract_candidates(
    mask_u8: np.ndarray,
    target_aff: np.ndarray,
    rx0: int,
    ry0: int,
    img_w: int,
    img_h: int,
    cfg: dict,
) -> list[RobustCandidate]:
    """Extrae y puntúa componentes conexas candidatas en coordenadas de imagen normalizada."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(cfg.get("min_area", 80))
    max_area = min(
        float(cfg.get("max_area_ratio", 0.85)) * img_w * img_h,
        DEFAULT_MAX_BOX_AREA_RATIO * img_w * img_h,
    )
    candidates: list[RobustCandidate] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not (min_area <= area <= max_area):
            continue
        bx_r, by_r, bw, bh = cv2.boundingRect(contour)
        if bw < 12 or bh < 12:
            continue
        bx = int(bx_r + rx0)
        by = int(by_r + ry0)
        # Rechazar componentes anclados al borde de la imagen (incluye garra/marco fijo)
        if bx <= 0 or by <= 0 or bx + bw >= img_w or by + bh >= img_h:
            continue
        if (bw * bh) / float(max(1, img_w * img_h)) > DEFAULT_MAX_BOX_AREA_RATIO:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        solidity = min(1.0, area / max(1.0, hull_area))
        if solidity < DEFAULT_MIN_SOLIDITY:
            continue
        extent = area / float(max(1, bw * bh))
        if extent < DEFAULT_MIN_EXTENT:
            continue

        # Afinidad cromática media dentro del contorno
        stencil = np.zeros((bh, bw), dtype=np.uint8)
        local = contour - np.array([[[bx_r, by_r]]])
        cv2.drawContours(stencil, [local], -1, 255, -1)
        patch_aff = target_aff[by_r : by_r + bh, bx_r : bx_r + bw]
        mean_aff = float(patch_aff[stencil > 0].mean()) if cv2.countNonZero(stencil) > 0 else 0.0

        # Cercanía a la zona típica de apoyo en suelo (base yb ~ 0.55–0.85)
        yb = (by + bh) / float(max(1, img_h))
        if yb < DEFAULT_MIN_BASE_Y_FRAC:
            continue
        floor_w = 0.50 + 0.50 * math.exp(-0.5 * ((yb - 0.72) / 0.16) ** 2)

        score = area * solidity * floor_w * max(0.25, mean_aff)
        candidates.append(
            RobustCandidate(
                box=(bx, by, int(bw), int(bh)),
                area=area,
                solidity=solidity,
                extent=extent,
                floor_weight=floor_w,
                mean_affinity=mean_aff,
                score=score,
            )
        )
    candidates.sort(key=lambda c: -c.score)
    return candidates


def locate_robust(
    normalized_bgr: np.ndarray,
    cfg: dict,
    color: str,
    *,
    calibration: ColorCalibration | None = None,
    estimator_config: RobustColorConfig | None = None,
    floor_roi: tuple[float, float, float, float] = DEFAULT_FLOOR_ROI,
    claw_left_frac: float = DEFAULT_CLAW_LEFT_FRAC,
    crop_margin: float | None = None,
) -> RobustCropResult:
    """Localiza una figura positiva usando segmentación robusta Lab/k-means y prior de color.

    Si no existe un componente dominante claro o si el recorte resultante no es
    confirmado como ``color`` por ``estimate_color(..., lab_seg_kmeans)``,
    devuelve ``box=None`` con el motivo explícito (nunca inventa cajas).
    """
    if color not in COLORS:
        return RobustCropResult(box=None, reason="color_no_soportado")
    if (
        not isinstance(normalized_bgr, np.ndarray)
        or normalized_bgr.ndim != 3
        or normalized_bgr.shape[2] != 3
        or normalized_bgr.size == 0
    ):
        return RobustCropResult(box=None, reason="imagen_invalida")

    cal = calibration or default_prior_calibration()
    est_cfg = estimator_config or ROBUST_ESTIMATOR_CONFIG
    margin = float(cfg.get("crop_margin", 0.12) if crop_margin is None else crop_margin)

    img_h, img_w = normalized_bgr.shape[:2]
    proc = digital(normalized_bgr, cfg["digital"]) if "digital" in cfg else normalized_bgr

    # 1. Restringir a la zona de suelo (ROI)
    fx0, fy0, fx1, fy1 = floor_roi
    rx0 = max(0, int(round(fx0 * img_w)))
    ry0 = max(0, int(round(fy0 * img_h)))
    rx1 = min(img_w, int(round(fx1 * img_w)))
    ry1 = min(img_h, int(round(fy1 * img_h)))
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return RobustCropResult(box=None, reason="roi_insuficiente")

    roi_bgr = proc[ry0:ry1, rx0:rx1]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:3].astype(np.float32) - 128.0

    # 2. Máscara cromática + exclusión de estructura fija/garra oscura + prior Lab
    s_min = BLUE_S_MIN if color == "azul" else DEFAULT_S_MIN
    v_min = BLUE_V_MIN if color == "azul" else DEFAULT_V_MIN
    min_chroma = BLUE_MIN_CHROMA if color == "azul" else DEFAULT_MIN_CHROMA
    valid = chromatic_mask(hsv, s_min=s_min, v_min=v_min)
    affinities, chroma = _lab_affinity_maps(ab, cal)
    target_aff = affinities[color]
    other_max = np.maximum.reduce([affinities[c] for c in COLORS if c != color])

    cand_mask = (
        valid
        & (chroma >= min_chroma)
        & (target_aff >= DEFAULT_MIN_PIXEL_AFFINITY)
        & ((target_aff - other_max) >= DEFAULT_MIN_PIXEL_MARGIN)
    )

    # En la franja fija izquierda (brazo/garra), exigir mayor croma y luminancia
    claw_w = max(0, int(round(claw_left_frac * img_w)) - rx0)
    if claw_w > 0:
        claw_slice = slice(0, min(claw_w, cand_mask.shape[1]))
        weak_claw = (chroma[:, claw_slice] < DEFAULT_CLAW_MIN_CHROMA) | (
            hsv[:, claw_slice, 2] < DEFAULT_CLAW_MIN_V
        )
        cand_mask[:, claw_slice] &= ~weak_claw

    # 3. Refinamiento figura vs fondo con k-means en (a*, b*) cuando hay fondo teñido
    cand_mask = _refine_with_lab_kmeans(ab, cand_mask, target_aff, chroma)

    # 4. Operaciones morfológicas consistentes con la configuración de visión
    open_k = max(1, int(cfg.get("open_kernel", 3)))
    close_k = max(1, int(cfg.get("close_kernel", 5)))
    mask_u8 = (cand_mask.astype(np.uint8)) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))

    # 5. Selección de componente dominante por área, solidez y cercanía al suelo
    candidates = _extract_candidates(mask_u8, target_aff, rx0, ry0, img_w, img_h, cfg)
    if not candidates:
        return RobustCropResult(box=None, reason="sin_candidato_robusto", n_candidates=0)

    best = candidates[0]
    if len(candidates) > 1:
        second = candidates[1]
        if (
            best.score < DEFAULT_DOMINANCE_SCORE * second.score
            or best.area < DEFAULT_DOMINANCE_AREA * second.area
        ):
            return RobustCropResult(
                box=None,
                reason="varios_candidatos_ambiguos",
                n_candidates=len(candidates),
            )

    # 6. Verificación obligatoria: el recorte recuperado debe mantener el color
    # etiquetado según el estimador robusto (lab_seg_kmeans).
    crop, _ = crop_from_box(normalized_bgr, best.box, margin)
    color_res = estimate_color(crop, calibration=cal, config=est_cfg)
    if color_res.color is None:
        return RobustCropResult(
            box=None,
            reason=f"color_robusto_abstenido:{color_res.abstention_reason or 'sin_color'}",
            color_check=color_res,
            solidity=best.solidity,
            score=best.score,
            n_candidates=len(candidates),
        )
    if color_res.color != color:
        return RobustCropResult(
            box=None,
            reason=f"color_robusto_no_coincide:{color_res.color}",
            color_check=color_res,
            solidity=best.solidity,
            score=best.score,
            n_candidates=len(candidates),
        )

    return RobustCropResult(
        box=best.box,
        reason="",
        box_source="recuperado_robusto",
        color_check=color_res,
        solidity=best.solidity,
        score=best.score,
        n_candidates=len(candidates),
    )


def load_default_calibration(profile_path: Path | str | None = None) -> tuple[ColorCalibration, str]:
    """Carga los prototipos Lab calibrados de S1–S9 (sin fuga de S10–S13) o el prior canónico."""
    candidate = (
        Path(profile_path)
        if profile_path is not None
        else Path(__file__).resolve().parents[1] / "evidencias" / "fase10_hsv" / "perfil_propuesto.json"
    )
    if candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8-sig"))
        protos = data.get("robust_prototypes")
        if isinstance(protos, dict):
            return ColorCalibration.from_jsonable(protos), f"perfil_s1_s9:{candidate.name}"
    return default_prior_calibration(), "prior_canonico"


def build_contact_sheet(
    samples: list,
    out_path: Path | str,
    *,
    seed: int = 42,
    total: int = 90,
    min_green: int = 35,
    min_blue: int = 35,
    tile_px: int = 96,
    cols: int = 10,
) -> dict:
    """Genera una hoja de contacto aleatoria con semilla fija para validación visual.

    Garantiza al menos ``min_green`` verdes y ``min_blue`` azules (cuando hay
    disponibles) hasta completar ``total`` mosaicos (por defecto 90 ≥ 80).
    No escribe rutas de archivo ni listas por foto.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    by_color = {c: [s for s in samples if getattr(s, "color", None) == c and getattr(s, "crop", None) is not None] for c in COLORS}
    chosen: list = []
    chosen_keys: set = set()

    def _take(pool: list, count: int) -> None:
        avail = [s for s in pool if getattr(s, "key", id(s)) not in chosen_keys]
        if not avail or count <= 0:
            return
        n = min(count, len(avail))
        idx = rng.choice(len(avail), size=n, replace=False)
        for i in sorted(idx.tolist()):
            item = avail[i]
            chosen.append(item)
            chosen_keys.add(getattr(item, "key", id(item)))

    _take(by_color["verde"], min_green)
    _take(by_color["azul"], min_blue)
    _take(by_color["rojo"], max(0, total - len(chosen)))
    if len(chosen) < total:
        rest = [s for s in samples if getattr(s, "crop", None) is not None and getattr(s, "key", id(s)) not in chosen_keys]
        _take(rest, total - len(chosen))

    rows_n = max(1, math.ceil(len(chosen) / max(1, cols))) if chosen else 1
    header_h = 34
    canvas = np.full((header_h + rows_n * tile_px, cols * tile_px, 3), 24, dtype=np.uint8)
    counts = {c: sum(1 for s in chosen if getattr(s, "color", None) == c) for c in COLORS}
    title = (
        f"M11b Validacion visual recuperados (semilla={seed}, n={len(chosen)}: "
        f"verde={counts['verde']}, azul={counts['azul']}, rojo={counts['rojo']})"
    )
    cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    for idx, s in enumerate(chosen):
        r, c_col = divmod(idx, cols)
        y0 = header_h + r * tile_px
        x0 = c_col * tile_px
        tile = cv2.resize(s.crop, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
        # Borde sutil por color de etiqueta
        border = {"rojo": (60, 60, 220), "verde": (60, 195, 70), "azul": (225, 130, 50)}.get(s.color, (180, 180, 180))
        cv2.rectangle(tile, (0, 0), (tile_px - 1, tile_px - 1), border, 1)
        ses_short = str(getattr(s, "session", "")).replace("sesion_", "s")
        sh_short = str(getattr(s, "label", ""))[:3]
        col_short = str(getattr(s, "color", ""))[:1]
        cv2.rectangle(tile, (1, 1), (tile_px - 2, 14), (15, 15, 15), -1)
        cv2.putText(
            tile,
            f"{ses_short} {col_short} {sh_short}",
            (3, 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (240, 245, 120),
            1,
            cv2.LINE_AA,
        )
        canvas[y0 : y0 + tile_px, x0 : x0 + tile_px] = tile

    if not cv2.imwrite(str(out_path), canvas):
        raise IOError(f"No se pudo escribir la hoja de contacto: {out_path}")
    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "seed": int(seed),
        "total": len(chosen),
        "by_color": counts,
    }
