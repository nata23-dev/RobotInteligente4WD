"""Estimación robusta de color sobre recortes BGR (M8, fase 2).

Módulo de lógica pura (biblioteca estándar, NumPy y OpenCV): sin E/S, sin
estado mutable y sin modificar el comportamiento por defecto de ``ai/color_check.py``
ni del detector de ``ai/perception.py``.

Técnicas implementadas (todas conmutables para medición y ablación):
1. Estadística circular para el tono HSV en ``[0, 180)`` (el rojo cruza 0/179) y
   para el ángulo de matiz en CIELAB ``atan2(b*, a*)`` en ``[0, 360)``.
2. Máscara de validez cromática: excluye baja saturación, sombras oscuras y
   reflejos especulares/sobreexpuestos, y pondera el tono por saturación/croma.
3. Segmentación figura vs fondo dentro del recorte (``none``, ``chroma_otsu``,
   ``lab_kmeans``) con morfología, componente conexa principal y descarte del
   anillo de borde (donde domina el fondo por ``crop_margin``).
4. Estadística robusta por percentiles (P5–P95) y medianas; control de fracción
   mínima de píxeles válidos (``valid_fraction``).
5. Espacio de color complementario: HSV circular, CIELAB ``(a*, b*)`` o
   combinación de ambos.
6. Corrección de iluminación opcional: balance de blancos (``gray_world``,
   ``white_patch``) y CLAHE aplicado exclusivamente sobre el canal V (nunca
   sobre H ni S).
7. Margen explícito y abstención segura (``pocos píxeles válidos``, ``ambiguo``,
   ``fuera de rango cromático``).
8. Calibración derivada desde datos (píxeles de la máscara de figura) y reporte
   de solapamiento / zona de conflicto verde↔azul en unidades de tono HSV.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import types

import cv2
import numpy as np

from app.contracts import COLORS

# Espacios, segmentadores y balances soportados
SPACES = ("hsv", "lab", "combinado")
SEG_MODES = ("none", "chroma_otsu", "lab_kmeans")
WB_MODES = ("none", "gray_world", "white_patch")

# Parámetros por defecto de la máscara cromática y abstención
DEFAULT_S_MIN = 35
DEFAULT_V_MIN = 25
DEFAULT_V_SPEC = 245
DEFAULT_S_SPEC = 65
DEFAULT_BORDER_FRAC = 0.12
DEFAULT_MIN_VALID_FRACTION = 0.04
DEFAULT_MIN_VALID_PIXELS = 12
DEFAULT_MIN_SCORE = 0.20
DEFAULT_MIN_MARGIN = 0.12


# ---------------------------------------------------------------------------
# Estadística circular
# ---------------------------------------------------------------------------


def circular_diff(values: np.ndarray | float, center: float, period: float):
    """Diferencia angular con signo en ``[-period/2, period/2)``."""
    half = period / 2.0
    return (np.asarray(values, dtype=np.float64) - float(center) + half) % period - half


def circular_distance(a: np.ndarray | float, b: float, period: float):
    """Distancia angular absoluta en ``[0, period/2]``."""
    return np.abs(circular_diff(a, b, period))


def circular_weighted_mean(values: np.ndarray, weights: np.ndarray | None = None, period: float = 180.0) -> tuple[float, float]:
    """``(media_circular, resultante_R)`` en ``[0, period)`` y ``[0, 1]``."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    if vals.size == 0:
        raise ValueError("circular_weighted_mean: vector vacío")
    if weights is None:
        w = np.ones(vals.size, dtype=np.float64)
    else:
        w = np.maximum(0.0, np.asarray(weights, dtype=np.float64).ravel())
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        w = np.ones(vals.size, dtype=np.float64)
        w_sum = float(vals.size)
    rad = vals * (2.0 * math.pi / period)
    s = float(np.sum(w * np.sin(rad))) / w_sum
    c = float(np.sum(w * np.cos(rad))) / w_sum
    angle = math.atan2(s, c)
    mean = (angle * period / (2.0 * math.pi)) % period
    r = min(1.0, math.hypot(s, c))
    return float(mean), float(r)


def circular_median_and_percentiles(
    values: np.ndarray,
    weights: np.ndarray | None = None,
    period: float = 180.0,
    percentiles: tuple[float, float] = (5.0, 95.0),
) -> tuple[float, float, float, float]:
    """``(mediana_circular, p_bajo_desenvuelto, p_alto_desenvuelto, dispersion_iqr)``.

    Desenvuelve los ángulos alrededor de la media circular ponderada para evitar
    el corte en 0/179 (HSV) o 0/360 (Lab).
    """
    vals = np.asarray(values, dtype=np.float64).ravel()
    mean, _ = circular_weighted_mean(vals, weights=weights, period=period)
    deltas = circular_diff(vals, mean, period)
    med_delta = float(np.median(deltas))
    p_lo, p_hi = np.percentile(deltas, list(percentiles))
    q25, q75 = np.percentile(deltas, [25.0, 75.0])
    med = (mean + med_delta) % period
    return float(med), float(mean + p_lo), float(mean + p_hi), float(q75 - q25)


# ---------------------------------------------------------------------------
# Corrección de iluminación (opcional y medible)
# ---------------------------------------------------------------------------


def apply_white_balance(image_bgr: np.ndarray, mode: str = "none", reference_bgr: np.ndarray | None = None) -> np.ndarray:
    """Aplica balance de blancos ``none`` | ``gray_world`` | ``white_patch``.

    ``reference_bgr`` permite estimar la ganancia sobre el fotograma completo y
    aplicarla al recorte; si es ``None``, se estima sobre ``image_bgr``.
    """
    if mode not in WB_MODES:
        raise ValueError(f"white_balance inválido: {mode!r}; válidos {WB_MODES}")
    if mode == "none":
        return image_bgr
    ref = image_bgr if reference_bgr is None else reference_bgr
    ref_f = ref.astype(np.float32)
    img_f = image_bgr.astype(np.float32)
    if mode == "gray_world":
        means = ref_f.reshape(-1, 3).mean(axis=0)
        gray = float(means.mean())
        gains = np.where(means > 1.0, gray / np.maximum(means, 1.0), 1.0)
    else:  # white_patch (percentil 98 robusto en lugar del máximo absoluto)
        p98 = np.percentile(ref_f.reshape(-1, 3), 98.0, axis=0)
        target = float(p98.mean())
        gains = np.where(p98 > 5.0, target / np.maximum(p98, 5.0), 1.0)
    # Limitar ganancias para no amplificar ruido ni invertir colores extremos
    gains = np.clip(gains, 0.55, 1.80)
    balanced = np.clip(img_f * gains.reshape(1, 1, 3), 0.0, 255.0).astype(np.uint8)
    return balanced


def apply_clahe_v(image_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (4, 4)) -> np.ndarray:
    """Aplica CLAHE únicamente sobre el canal V de HSV (nunca sobre H ni S)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ---------------------------------------------------------------------------
# Máscara de validez cromática y segmentación figura vs fondo
# ---------------------------------------------------------------------------


def _validate_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    if (
        not isinstance(crop_bgr, np.ndarray)
        or crop_bgr.dtype != np.uint8
        or crop_bgr.ndim != 3
        or crop_bgr.shape[2] != 3
    ):
        raise ValueError("crop_bgr: se esperaba np.ndarray BGR uint8 de forma (alto, ancho, 3)")
    return np.ascontiguousarray(crop_bgr)


def chromatic_mask(
    hsv: np.ndarray,
    s_min: int = DEFAULT_S_MIN,
    v_min: int = DEFAULT_V_MIN,
    v_spec: int = DEFAULT_V_SPEC,
    s_spec: int = DEFAULT_S_SPEC,
) -> np.ndarray:
    """Máscara booleana de píxeles cromáticos válidos (sin grises, sombras ni reflejos)."""
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    specular = (v >= v_spec) & (s < s_spec)
    return (s >= s_min) & (v >= v_min) & (~specular)


def _interior_mask(height: int, width: int, border_frac: float) -> np.ndarray:
    mask = np.ones((height, width), dtype=bool)
    if border_frac <= 0.0 or height < 8 or width < 8:
        return mask
    my = int(round(height * border_frac))
    mx = int(round(width * border_frac))
    if height - 2 * my >= 4 and width - 2 * mx >= 4:
        mask[:my, :] = False
        mask[height - my :, :] = False
        mask[:, :mx] = False
        mask[:, width - mx :] = False
    return mask


def _main_component(mask_u8: np.ndarray, prefer_center: bool = True) -> np.ndarray:
    """Conserva la componente conexa principal (priorizando presencia central)."""
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask_u8 > 0
    h, w = mask_u8.shape
    cx, cy = w / 2.0, h / 2.0
    diag = max(1.0, math.hypot(w, h))
    best_label = 1
    best_score = -1.0
    for idx in range(1, n_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        if prefer_center:
            dist = math.hypot(centroids[idx][0] - cx, centroids[idx][1] - cy) / diag
            # Favorece componentes grandes y cercanas al centro del recorte
            score = area * max(0.25, 1.0 - 0.9 * dist)
        else:
            score = area
        if score > best_score:
            best_score = score
            best_label = idx
    return labels == best_label


def _morph_clean(mask_bool: np.ndarray) -> np.ndarray:
    h, w = mask_bool.shape
    k = 3 if min(h, w) < 60 else 5
    kernel = np.ones((k, k), dtype=np.uint8)
    u8 = (mask_bool.astype(np.uint8)) * 255
    opened = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    if cv2.countNonZero(closed) < 8:
        return u8
    return closed


def _kmeans_2_lab(lab_ab: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Agrupa píxeles en 2 clusters deterministas en (a*, b*) y elige la figura."""
    h, w, _ = lab_ab.shape
    pts = lab_ab.reshape(-1, 2).astype(np.float32)
    chroma = np.hypot(pts[:, 0], pts[:, 1])
    if float(np.std(chroma)) < 2.0:
        return interior.copy()
    # Inicialización determinista: percentil 15 (fondo) vs percentil 85 (figura) por croma
    lo_idx = int(np.argmin(np.abs(chroma - np.percentile(chroma, 15.0))))
    hi_idx = int(np.argmin(np.abs(chroma - np.percentile(chroma, 85.0))))
    c0 = pts[lo_idx].copy()
    c1 = pts[hi_idx].copy()
    for _ in range(8):
        d0 = np.sum((pts - c0) ** 2, axis=1)
        d1 = np.sum((pts - c1) ** 2, axis=1)
        assign = d1 < d0
        if not np.any(assign) or np.all(assign):
            break
        c0 = pts[~assign].mean(axis=0)
        c1 = pts[assign].mean(axis=0)
    mask1 = assign.reshape(h, w)
    mask0 = ~mask1
    # Elegir el cluster de la figura: mayor croma ponderado por presencia central
    int_f = interior
    ch_map = chroma.reshape(h, w)
    def _fg_score(m: np.ndarray) -> float:
        if not np.any(m):
            return -1.0
        center_ratio = float(np.sum(m & int_f)) / float(np.sum(m))
        mean_chroma = float(np.median(ch_map[m]))
        return mean_chroma * (0.4 + 0.6 * center_ratio)
    return mask1 if _fg_score(mask1) >= _fg_score(mask0) else mask0


def segment_figure_mask(
    crop_bgr: np.ndarray,
    hsv: np.ndarray | None = None,
    lab: np.ndarray | None = None,
    *,
    mode: str = "chroma_otsu",
    border_frac: float = DEFAULT_BORDER_FRAC,
    s_min: int = DEFAULT_S_MIN,
    v_min: int = DEFAULT_V_MIN,
    v_spec: int = DEFAULT_V_SPEC,
    s_spec: int = DEFAULT_S_SPEC,
) -> np.ndarray:
    """Devuelve máscara booleana ``(H, W)`` de píxeles cromáticos de la figura.

    Modos:
    - ``none``: recorte completo filtrado solo por máscara cromática.
    - ``chroma_otsu``: mapa de croma (Lab + S) con Otsu + morfología +
      componente conexa principal + exclusión de borde.
    - ``lab_kmeans``: k-means determinista de 2 grupos en ``(a*, b*)`` +
      morfología + componente conexa principal + exclusión de borde.
    """
    if mode not in SEG_MODES:
        raise ValueError(f"Modo de segmentación inválido: {mode!r}; válidos {SEG_MODES}")
    crop = _validate_bgr(crop_bgr)
    if crop.size == 0:
        return np.zeros(crop.shape[:2], dtype=bool)
    if hsv is None:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    valid = chromatic_mask(hsv, s_min=s_min, v_min=v_min, v_spec=v_spec, s_spec=s_spec)
    if mode == "none":
        return valid

    h, w = crop.shape[:2]
    interior = _interior_mask(h, w, border_frac)
    if lab is None:
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:3].astype(np.float32) - 128.0
    chroma = np.hypot(ab[:, :, 0], ab[:, :, 1])

    if mode == "chroma_otsu":
        # Combina saturación HSV y croma Lab en [0, 255]
        s_norm = hsv[:, :, 1].astype(np.float32) / 255.0
        c_norm = np.clip(chroma / 70.0, 0.0, 1.0)
        score = np.clip((0.45 * s_norm + 0.55 * c_norm) * 255.0, 0.0, 255.0).astype(np.uint8)
        if float(np.std(score)) < 5.0:
            # Recorte casi uniforme (p. ej. figura llena o parche sintético)
            fg = interior & valid
        else:
            _, otsu_u8 = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg = (otsu_u8 > 0) & interior
    else:  # lab_kmeans
        fg = _kmeans_2_lab(ab, interior) & interior

    cleaned = _morph_clean(fg & valid)
    comp = _main_component(cleaned, prefer_center=True) & valid
    # Si la segmentación eliminó casi todo (p. ej. objeto muy pequeño o uniforme),
    # respaldar con los píxeles cromáticos del interior.
    if int(np.count_nonzero(comp)) < DEFAULT_MIN_VALID_PIXELS:
        interior_valid = interior & valid
        if int(np.count_nonzero(interior_valid)) >= DEFAULT_MIN_VALID_PIXELS:
            return interior_valid
        return valid
    return comp


# ---------------------------------------------------------------------------
# Calibración desde datos y verificación de solapamiento
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColorPrototype:
    """Parámetros calibrados de un color a partir de píxeles de figura."""

    color: str
    hsv_ranges: tuple  # tuplas de 6 enteros [h0, s0, v0, h1, s1, v1]
    hue_center: float  # en [0, 180)
    hue_half_width: float  # semiancho P5-P95 en unidades H de OpenCV
    s_p05: float
    s_p95: float
    v_p05: float
    v_p95: float
    lab_angle: float  # en [0, 360)
    lab_half_width: float  # semiancho P5-P95 en grados Lab
    lab_a_med: float
    lab_b_med: float
    lab_chroma_p05: float
    n_samples: int
    n_pixels: int
    source: str = "calibrado"  # 'calibrado' | 'prior'

    def to_jsonable(self) -> dict:
        return {
            "color": self.color,
            "hsv_ranges": [list(r) for r in self.hsv_ranges],
            "hue_center": round(self.hue_center, 2),
            "hue_half_width": round(self.hue_half_width, 2),
            "s_p05": round(self.s_p05, 1),
            "s_p95": round(self.s_p95, 1),
            "v_p05": round(self.v_p05, 1),
            "v_p95": round(self.v_p95, 1),
            "lab_angle": round(self.lab_angle, 2),
            "lab_half_width": round(self.lab_half_width, 2),
            "lab_a_med": round(self.lab_a_med, 2),
            "lab_b_med": round(self.lab_b_med, 2),
            "lab_chroma_p05": round(self.lab_chroma_p05, 2),
            "n_samples": int(self.n_samples),
            "n_pixels": int(self.n_pixels),
            "source": self.source,
        }


@dataclass(frozen=True)
class ColorCalibration:
    """Conjunto inmutable de prototipos por color para el estimador robusto."""

    prototypes: Mapping  # color -> ColorPrototype

    def __post_init__(self):
        if not isinstance(self.prototypes, Mapping) or set(self.prototypes) != set(COLORS):
            raise ValueError(f"prototypes: se requiere un prototipo por cada color de {COLORS}")
        object.__setattr__(self, "prototypes", types.MappingProxyType(dict(self.prototypes)))

    def hsv_dict(self) -> dict:
        return {c: [list(r) for r in self.prototypes[c].hsv_ranges] for c in COLORS}

    def to_jsonable(self) -> dict:
        return {c: self.prototypes[c].to_jsonable() for c in COLORS}

    @classmethod
    def from_jsonable(cls, data: Mapping) -> "ColorCalibration":
        protos = {}
        for c in COLORS:
            item = data[c]
            protos[c] = ColorPrototype(
                color=c,
                hsv_ranges=tuple(tuple(int(v) for v in r) for r in item["hsv_ranges"]),
                hue_center=float(item["hue_center"]),
                hue_half_width=float(item["hue_half_width"]),
                s_p05=float(item["s_p05"]),
                s_p95=float(item["s_p95"]),
                v_p05=float(item["v_p05"]),
                v_p95=float(item["v_p95"]),
                lab_angle=float(item["lab_angle"]),
                lab_half_width=float(item["lab_half_width"]),
                lab_a_med=float(item["lab_a_med"]),
                lab_b_med=float(item["lab_b_med"]),
                lab_chroma_p05=float(item["lab_chroma_p05"]),
                n_samples=int(item.get("n_samples", 0)),
                n_pixels=int(item.get("n_pixels", 0)),
                source=str(item.get("source", "calibrado")),
            )
        return cls(protos)


def default_prior_calibration() -> ColorCalibration:
    """Prototipos canónicos de respaldo (sin usar fotos del dataset)."""
    return ColorCalibration(
        {
            "rojo": ColorPrototype(
                color="rojo",
                hsv_ranges=((0, 55, 35, 12, 255, 255), (162, 55, 35, 179, 255, 255)),
                hue_center=176.0,
                hue_half_width=14.0,
                s_p05=55.0,
                s_p95=255.0,
                v_p05=35.0,
                v_p95=255.0,
                lab_angle=10.0,
                lab_half_width=32.0,
                lab_a_med=28.0,
                lab_b_med=5.0,
                lab_chroma_p05=12.0,
                n_samples=0,
                n_pixels=0,
                source="prior",
            ),
            "verde": ColorPrototype(
                color="verde",
                hsv_ranges=((35, 45, 35, 86, 255, 255),),
                hue_center=62.0,
                hue_half_width=24.0,
                s_p05=45.0,
                s_p95=255.0,
                v_p05=35.0,
                v_p95=255.0,
                lab_angle=155.0,
                lab_half_width=30.0,
                lab_a_med=-20.0,
                lab_b_med=10.0,
                lab_chroma_p05=10.0,
                n_samples=0,
                n_pixels=0,
                source="prior",
            ),
            "azul": ColorPrototype(
                color="azul",
                hsv_ranges=((92, 50, 35, 135, 255, 255),),
                hue_center=112.0,
                hue_half_width=18.0,
                s_p05=50.0,
                s_p95=255.0,
                v_p05=35.0,
                v_p95=255.0,
                lab_angle=255.0,
                lab_half_width=25.0,
                lab_a_med=-5.0,
                lab_b_med=-20.0,
                lab_chroma_p05=10.0,
                n_samples=0,
                n_pixels=0,
                source="prior",
            ),
        }
    )


def _hue_intervals_from_unwrapped(lo: float, hi: float, s0: int, v0: int, s1: int, v1: int) -> tuple:
    if hi - lo >= 179.0:
        return ((0, s0, v0, 179, s1, v1),)
    low = int(math.floor(lo)) % 180
    high = int(math.ceil(hi)) % 180
    if low > high:
        return (
            (0, s0, v0, high, s1, v1),
            (low, s0, v0, 179, s1, v1),
        )
    return ((low, s0, v0, high, s1, v1),)


def extract_figure_pixels(
    crop_bgr: np.ndarray,
    *,
    seg_mode: str = "chroma_otsu",
    white_balance: str = "none",
    clahe_v: bool = False,
    border_frac: float = DEFAULT_BORDER_FRAC,
    reference_bgr: np.ndarray | None = None,
) -> dict:
    """Extrae píxeles HSV y Lab de la máscara de figura de un recorte."""
    crop = _validate_bgr(crop_bgr)
    if crop.size == 0:
        return {"n_total": 0, "n_valid": 0, "valid_fraction": 0.0, "hsv": np.empty((0, 3), np.uint8), "ab": np.empty((0, 2), np.float32)}
    proc = apply_white_balance(crop, mode=white_balance, reference_bgr=reference_bgr)
    if clahe_v:
        proc = apply_clahe_v(proc)
    hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
    mask = segment_figure_mask(proc, hsv=hsv, lab=lab, mode=seg_mode, border_frac=border_frac)
    n_total = int(crop.shape[0] * crop.shape[1])
    n_valid = int(np.count_nonzero(mask))
    if n_valid == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "valid_fraction": 0.0,
            "hsv": np.empty((0, 3), np.uint8),
            "ab": np.empty((0, 2), np.float32),
        }
    ab = lab[:, :, 1:3].astype(np.float32) - 128.0
    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "valid_fraction": float(n_valid) / float(max(1, n_total)),
        "hsv": hsv[mask],
        "ab": ab[mask],
    }


def fit_calibration(
    crops_by_color: Mapping[str, list[np.ndarray]],
    *,
    seg_mode: str = "chroma_otsu",
    white_balance: str = "none",
    clahe_v: bool = False,
    border_frac: float = DEFAULT_BORDER_FRAC,
    hue_pad: float = 2.0,
    sv_pad: int = 10,
    max_pixels_per_crop: int = 600,
    prior: ColorCalibration | None = None,
) -> ColorCalibration:
    """Deriva intervalos y prototipos HSV/Lab SOLO desde píxeles de figura.

    Muestrea de forma determinista hasta ``max_pixels_per_crop`` píxeles por
    recorte para que fotos grandes no dominen la estadística sobre fotos pequeñas.
    Si un color no tiene muestras en el conjunto de entrenamiento (p. ej. al
    dejar fuera la única sesión verde en LOSO), usa el prototipo ``prior`` y lo
    marca con ``source="prior"``.
    """
    base_prior = prior or default_prior_calibration()
    prototypes = {}
    for color in COLORS:
        crops = list(crops_by_color.get(color) or ())
        hsv_chunks = []
        ab_chunks = []
        used_crops = 0
        for crop in crops:
            extracted = extract_figure_pixels(
                crop,
                seg_mode=seg_mode,
                white_balance=white_balance,
                clahe_v=clahe_v,
                border_frac=border_frac,
            )
            if extracted["n_valid"] < DEFAULT_MIN_VALID_PIXELS:
                continue
            used_crops += 1
            h_px = extracted["hsv"]
            ab_px = extracted["ab"]
            if len(h_px) > max_pixels_per_crop:
                step = max(1, len(h_px) // max_pixels_per_crop)
                h_px = h_px[::step][:max_pixels_per_crop]
                ab_px = ab_px[::step][:max_pixels_per_crop]
            hsv_chunks.append(h_px)
            ab_chunks.append(ab_px)
        if not hsv_chunks:
            prototypes[color] = base_prior.prototypes[color]
            continue

        all_hsv = np.concatenate(hsv_chunks, axis=0)
        all_ab = np.concatenate(ab_chunks, axis=0)
        h_vals = all_hsv[:, 0].astype(np.float64)
        s_vals = all_hsv[:, 1].astype(np.float64)
        v_vals = all_hsv[:, 2].astype(np.float64)

        h_med, h_lo_u, h_hi_u, _ = circular_median_and_percentiles(
            h_vals, weights=s_vals, period=180.0, percentiles=(5.0, 95.0)
        )
        s_p05, s_p95 = [float(x) for x in np.percentile(s_vals, [5.0, 95.0])]
        v_p05, v_p95 = [float(x) for x in np.percentile(v_vals, [5.0, 95.0])]

        s0 = max(25, int(math.floor(s_p05)) - sv_pad)
        v0 = max(20, int(math.floor(v_p05)) - sv_pad)
        s1 = min(255, int(math.ceil(s_p95)) + sv_pad)
        v1 = min(255, int(math.ceil(v_p95)) + sv_pad)
        ranges = _hue_intervals_from_unwrapped(
            h_lo_u - hue_pad, h_hi_u + hue_pad, s0, v0, s1, v1
        )
        h_half = max(4.0, (h_hi_u - h_lo_u) / 2.0 + hue_pad)

        # CIELAB: ángulo de matiz circular ponderado por croma
        chroma = np.hypot(all_ab[:, 0], all_ab[:, 1]).astype(np.float64)
        lab_angles = (np.degrees(np.arctan2(all_ab[:, 1], all_ab[:, 0])) % 360.0).astype(np.float64)
        lab_med, lab_lo_u, lab_hi_u, _ = circular_median_and_percentiles(
            lab_angles, weights=chroma, period=360.0, percentiles=(5.0, 95.0)
        )
        lab_half = max(12.0, (lab_hi_u - lab_lo_u) / 2.0)

        prototypes[color] = ColorPrototype(
            color=color,
            hsv_ranges=ranges,
            hue_center=float(h_med),
            hue_half_width=float(h_half),
            s_p05=s_p05,
            s_p95=s_p95,
            v_p05=v_p05,
            v_p95=v_p95,
            lab_angle=float(lab_med),
            lab_half_width=float(lab_half),
            lab_a_med=float(np.median(all_ab[:, 0])),
            lab_b_med=float(np.median(all_ab[:, 1])),
            lab_chroma_p05=float(np.percentile(chroma, 5.0)),
            n_samples=used_crops,
            n_pixels=int(len(all_hsv)),
            source="calibrado",
        )
    return ColorCalibration(prototypes)


def _hue_set(ranges: tuple) -> set[int]:
    out = set()
    for r in ranges:
        h0, _, _, h1, _, _ = r
        out.update(range(int(h0), int(h1) + 1))
    return out


def overlap_report(calibration: ColorCalibration) -> dict:
    """Verifica solapamientos HSV entre colores y cuantifica la zona verde↔azul."""
    hue_sets = {c: _hue_set(calibration.prototypes[c].hsv_ranges) for c in COLORS}
    overlaps = []
    for i, a in enumerate(COLORS):
        for b in COLORS[i + 1 :]:
            common = sorted(hue_sets[a] & hue_sets[b])
            if common:
                overlaps.append(
                    {
                        "pair": [a, b],
                        "hue_units": len(common),
                        "h_min": common[0],
                        "h_max": common[-1],
                    }
                )
    g = calibration.prototypes["verde"]
    bl = calibration.prototypes["azul"]
    g_hues = sorted(hue_sets["verde"])
    b_hues = sorted(hue_sets["azul"])
    g_max = max(g_hues) if g_hues else None
    b_min = min(b_hues) if b_hues else None
    gap_gv_az = (int(b_min) - int(g_max) - 1) if (g_max is not None and b_min is not None) else None
    center_sep_hsv = float(circular_distance(g.hue_center, bl.hue_center, 180.0))
    center_sep_lab = float(circular_distance(g.lab_angle, bl.lab_angle, 360.0))
    return {
        "has_overlap": bool(overlaps),
        "overlaps": overlaps,
        "verde_azul": {
            "verde_h_max": g_max,
            "azul_h_min": b_min,
            "hue_gap_units": gap_gv_az,
            "overlap_units": len(hue_sets["verde"] & hue_sets["azul"]),
            "center_distance_hsv": round(center_sep_hsv, 2),
            "center_distance_lab_deg": round(center_sep_lab, 2),
        },
    }


def resolve_hsv_overlaps(calibration: ColorCalibration) -> ColorCalibration:
    """Recorta cualquier solapamiento exacto entre intervalos HSV adyacentes (sin fuga)."""
    # Solo ajusta límites de rango HSV de exportación; no altera centros ni Lab.
    g = calibration.prototypes["verde"]
    bl = calibration.prototypes["azul"]
    g_hues = sorted(_hue_set(g.hsv_ranges))
    b_hues = sorted(_hue_set(bl.hsv_ranges))
    if not (g_hues and b_hues):
        return calibration
    overlap = set(g_hues) & set(b_hues)
    if not overlap:
        return calibration
    mid = int(round((g.hue_center + bl.hue_center) / 2.0))
    new_protos = dict(calibration.prototypes)
    g_new = []
    for r in g.hsv_ranges:
        h0, s0, v0, h1, s1, v1 = r
        h1_c = min(h1, mid)
        if h0 <= h1_c:
            g_new.append((h0, s0, v0, h1_c, s1, v1))
    b_new = []
    for r in bl.hsv_ranges:
        h0, s0, v0, h1, s1, v1 = r
        h0_c = max(h0, mid + 1)
        if h0_c <= h1:
            b_new.append((h0_c, s0, v0, h1, s1, v1))
    if g_new:
        new_protos["verde"] = ColorPrototype(**{**g.__dict__, "hsv_ranges": tuple(g_new)})
    if b_new:
        new_protos["azul"] = ColorPrototype(**{**bl.__dict__, "hsv_ranges": tuple(b_new)})
    return ColorCalibration(new_protos)


# ---------------------------------------------------------------------------
# Estimador robusto de color
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RobustColorConfig:
    space: str = "combinado"  # 'hsv' | 'lab' | 'combinado'
    seg_mode: str = "chroma_otsu"  # 'none' | 'chroma_otsu' | 'lab_kmeans'
    white_balance: str = "none"  # 'none' | 'gray_world' | 'white_patch'
    clahe_v: bool = False
    border_frac: float = DEFAULT_BORDER_FRAC
    min_valid_fraction: float = DEFAULT_MIN_VALID_FRACTION
    min_valid_pixels: int = DEFAULT_MIN_VALID_PIXELS
    min_score: float = DEFAULT_MIN_SCORE
    min_margin: float = DEFAULT_MIN_MARGIN
    hsv_weight: float = 0.45
    lab_weight: float = 0.55

    def __post_init__(self):
        if self.space not in SPACES:
            raise ValueError(f"space inválido: {self.space!r}; válidos {SPACES}")
        if self.seg_mode not in SEG_MODES:
            raise ValueError(f"seg_mode inválido: {self.seg_mode!r}; válidos {SEG_MODES}")
        if self.white_balance not in WB_MODES:
            raise ValueError(f"white_balance inválido: {self.white_balance!r}; válidos {WB_MODES}")


@dataclass(frozen=True)
class RobustColorResult:
    color: str | None
    scores: Mapping  # color -> puntaje en [0, 1]
    margin: float
    valid_fraction: float
    abstention_reason: str | None
    reason: str
    hue_median: float | None = None
    lab_angle: float | None = None
    chroma_median: float | None = None
    n_valid_pixels: int = 0


def _score_hsv_pixels(hsv_px: np.ndarray, calibration: ColorCalibration) -> dict[str, float]:
    h = hsv_px[:, 0].astype(np.float64)
    s = hsv_px[:, 1].astype(np.float64)
    v = hsv_px[:, 2].astype(np.float64)
    w = np.maximum(1.0, s)
    w_sum = float(w.sum())
    scores = {}
    for color in COLORS:
        p = calibration.prototypes[color]
        # Fracción ponderada en rango calibrado + afinidad angular circular suave
        in_rng = np.zeros(len(h), dtype=bool)
        for h0, s0, v0, h1, s1, v1 in p.hsv_ranges:
            in_rng |= (h >= h0) & (h <= h1) & (s >= s0) & (s <= s1) & (v >= v0) & (v <= v1)
        frac_in = float(w[in_rng].sum()) / w_sum
        sigma = max(8.0, 0.9 * p.hue_half_width)
        dist = circular_distance(h, p.hue_center, 180.0)
        affinity = float(np.sum(w * np.exp(-0.5 * (dist / sigma) ** 2))) / w_sum
        scores[color] = float(0.45 * frac_in + 0.55 * affinity)
    return scores


def _score_lab_pixels(ab_px: np.ndarray, calibration: ColorCalibration) -> dict[str, float]:
    a = ab_px[:, 0].astype(np.float64)
    b = ab_px[:, 1].astype(np.float64)
    chroma = np.hypot(a, b)
    angles = np.degrees(np.arctan2(b, a)) % 360.0
    w = np.maximum(1.0, chroma)
    w_sum = float(w.sum())
    scores = {}
    for color in COLORS:
        p = calibration.prototypes[color]
        # Separación inter-clase en Lab ≥ 70°: piso de 26° absorbe cambios de luz
        # entre sesiones (azul oscuro ↔ cian) sin invadir la clase vecina.
        sigma = max(26.0, 1.2 * p.lab_half_width)
        dist = circular_distance(angles, p.lab_angle, 360.0)
        # Penalizar suavemente píxeles con croma muy por debajo del p05 calibrado
        c_factor = np.clip(chroma / max(6.0, p.lab_chroma_p05), 0.35, 1.0)
        affinity = float(np.sum(w * c_factor * np.exp(-0.5 * (dist / sigma) ** 2))) / w_sum
        scores[color] = float(affinity)
    return scores


def estimate_color(
    crop_bgr: np.ndarray,
    calibration: ColorCalibration | None = None,
    config: RobustColorConfig | None = None,
    *,
    reference_bgr: np.ndarray | None = None,
) -> RobustColorResult:
    """Estima el color de un recorte BGR con abstención segura y margen explícito."""
    crop = _validate_bgr(crop_bgr)
    cfg = config or RobustColorConfig()
    cal = calibration or default_prior_calibration()
    zero_scores = types.MappingProxyType({c: 0.0 for c in COLORS})

    if crop.size == 0:
        return RobustColorResult(
            color=None,
            scores=zero_scores,
            margin=0.0,
            valid_fraction=0.0,
            abstention_reason="pocos píxeles válidos",
            reason="recorte vacío",
            n_valid_pixels=0,
        )

    extracted = extract_figure_pixels(
        crop,
        seg_mode=cfg.seg_mode,
        white_balance=cfg.white_balance,
        clahe_v=cfg.clahe_v,
        border_frac=cfg.border_frac,
        reference_bgr=reference_bgr,
    )
    n_valid = extracted["n_valid"]
    valid_frac = extracted["valid_fraction"]
    # En recortes grandes (p. ej. caja holgada con mucho fondo), ≥ 200 px de figura
    # segmentada con al menos 1% del recorte ya forman una muestra estadísticamente
    # suficiente; en recortes pequeños se exige ``min_valid_fraction``.
    enough_area = (n_valid >= 200 and valid_frac >= 0.01) or (valid_frac >= cfg.min_valid_fraction)
    if n_valid < cfg.min_valid_pixels or not enough_area:
        return RobustColorResult(
            color=None,
            scores=zero_scores,
            margin=0.0,
            valid_fraction=valid_frac,
            abstention_reason="pocos píxeles válidos",
            reason=(
                f"pocos píxeles válidos ({n_valid} px, {valid_frac:.1%} < "
                f"{cfg.min_valid_fraction:.1%})"
            ),
            n_valid_pixels=n_valid,
        )

    hsv_px = extracted["hsv"]
    ab_px = extracted["ab"]
    h_med, _, _, _ = circular_median_and_percentiles(
        hsv_px[:, 0], weights=hsv_px[:, 1], period=180.0
    )
    chroma = np.hypot(ab_px[:, 0], ab_px[:, 1])
    lab_angles = np.degrees(np.arctan2(ab_px[:, 1], ab_px[:, 0])) % 360.0
    lab_med, _, _, _ = circular_median_and_percentiles(lab_angles, weights=chroma, period=360.0)
    chroma_med = float(np.median(chroma))

    if cfg.space == "hsv":
        scores = _score_hsv_pixels(hsv_px, cal)
    elif cfg.space == "lab":
        scores = _score_lab_pixels(ab_px, cal)
    else:
        s_hsv = _score_hsv_pixels(hsv_px, cal)
        s_lab = _score_lab_pixels(ab_px, cal)
        total_w = max(1e-6, cfg.hsv_weight + cfg.lab_weight)
        scores = {
            c: float((cfg.hsv_weight * s_hsv[c] + cfg.lab_weight * s_lab[c]) / total_w)
            for c in COLORS
        }

    ranked = sorted(((scores[c], c) for c in COLORS), reverse=True)
    best_score, best_color = ranked[0]
    second_score, second_color = ranked[1]
    margin = float(best_score - second_score)
    frozen_scores = types.MappingProxyType({c: float(scores[c]) for c in COLORS})

    if best_score < cfg.min_score:
        return RobustColorResult(
            color=None,
            scores=frozen_scores,
            margin=margin,
            valid_fraction=valid_frac,
            abstention_reason="ambiguo",
            reason=(
                f"ningún color alcanza afinidad mínima ({best_color} {best_score:.2f} < "
                f"{cfg.min_score:.2f})"
            ),
            hue_median=h_med,
            lab_angle=lab_med,
            chroma_median=chroma_med,
            n_valid_pixels=n_valid,
        )

    if margin < cfg.min_margin:
        return RobustColorResult(
            color=None,
            scores=frozen_scores,
            margin=margin,
            valid_fraction=valid_frac,
            abstention_reason="ambiguo",
            reason=(
                f"ambiguo: {best_color} {best_score:.2f} vs {second_color} {second_score:.2f} "
                f"(margen {margin:.2f} < {cfg.min_margin:.2f})"
            ),
            hue_median=h_med,
            lab_angle=lab_med,
            chroma_median=chroma_med,
            n_valid_pixels=n_valid,
        )

    return RobustColorResult(
        color=best_color,
        scores=frozen_scores,
        margin=margin,
        valid_fraction=valid_frac,
        abstention_reason=None,
        reason=(
            f"color robusto {best_color} ({best_score:.2f}, margen {margin:.2f}, "
            f"válidos {valid_frac:.0%})"
        ),
        hue_median=h_med,
        lab_angle=lab_med,
        chroma_median=chroma_med,
        n_valid_pixels=n_valid,
    )


def make_color_check_estimator(
    calibration: ColorCalibration | None = None,
    config: RobustColorConfig | None = None,
):
    """Adaptador opt-in compatible con ``ai.color_check.crop_check(..., estimator=...)``.

    Devuelve un invocable ``(crop_bgr, vision_cfg, policy) -> (color | None, reason, scores)``.
    """
    cal = calibration or default_prior_calibration()
    cfg = config or RobustColorConfig()

    def _estimator(crop_bgr, vision_cfg, policy):
        res = estimate_color(crop_bgr, calibration=cal, config=cfg)
        return res.color, res.reason, dict(res.scores)

    return _estimator
