"""Núcleo de cálculo puro para calibración física guiada (M19).

Todas las funciones de este módulo son puras (sin E/S, sin hardware, sin red y
sin dependencias de cámara) y devuelven propuestas con incertidumbre y
procedencia explícitas.

Convenciones alineadas con el resto del repositorio:

* ``app/autonomy_config.py``: rangos válidos y banderas ``*_calibrated``.
* ``app/grip_geometry.py`` y ``ai/perception.py``: ``size_norm = sqrt(area_ratio)``
  y ``base_deg = 75`` en la posición de agarre.
* ``control/autonomy.py``:
  - Reposo visual: ``max(|Δex|, |Δsize_norm|) < rest_epsilon`` en fotogramas
    consecutivos válidos.
  - Umbral de observación tras un pulso:
    ``ack_at + (ms + settle_ms + camera_latency_ms) / 1000``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import statistics
from typing import Any

# Constantes de referencia y límites por defecto (declarados explícitamente).
GRASP_BASE_DEG = 75
DEFAULT_MIN_CAPTURAS_AGARRE = 5
DEFAULT_MAX_DISPERSION_X = 0.05
DEFAULT_MAX_DISPERSION_SIZE = 0.05
DEFAULT_K_ATIPICOS = 3.5
DEFAULT_MIN_CROP_FACTOR = 0.85

DEFAULT_PERIODO_ARUCO_MS = 100.0
DEFAULT_MODULO_ARUCO = 50
DEFAULT_MIN_CUADROS_LATENCIA = 10
DEFAULT_MAX_LATENCIA_MS = 2000.0
DEFAULT_MAX_DISPERSION_LATENCIA_MS = 250.0

DEFAULT_MIN_PARES_REPOSO = 20
DEFAULT_PERCENTIL_REPOSO = 95.0
DEFAULT_FACTOR_K_REPOSO = 2.0
DEFAULT_MAX_REST_EPSILON = 0.15
DEFAULT_MIN_REST_EPSILON = 1e-4

DEFAULT_MIN_PULSOS_ASENTAMIENTO = 5
DEFAULT_PERCENTIL_ASENTAMIENTO = 90.0
DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS = 300.0
DEFAULT_MAX_SETTLE_MS = 3000
DEFAULT_TRANSICIONES_QUIETAS = 2


class ErrorCalibracion(ValueError):
    """Error de validación o rechazo por calidad insuficiente en calibración."""


# ---------------------------------------------------------------------------
# Estadística robusta pura
# ---------------------------------------------------------------------------


def _finito(valor: Any, nombre: str) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ErrorCalibracion(f"{nombre}: se esperaba un número finito")
    v = float(valor)
    if not math.isfinite(v):
        raise ErrorCalibracion(f"{nombre}: valor no finito")
    return v


def percentil(valores: Sequence[float], p: float) -> float:
    """Percentil con interpolación lineal (equivalente a numpy.percentile)."""
    if not valores:
        raise ErrorCalibracion("percentil: lista vacía")
    p = _finito(p, "percentil")
    if not 0.0 <= p <= 100.0:
        raise ErrorCalibracion("percentil: debe estar entre 0 y 100")
    ordenados = sorted(_finito(v, "valor") for v in valores)
    n = len(ordenados)
    if n == 1:
        return ordenados[0]
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordenados[lo]
    frac = pos - lo
    return ordenados[lo] + frac * (ordenados[hi] - ordenados[lo])


def mad(valores: Sequence[float]) -> float:
    """Desviación absoluta mediana (MAD)."""
    if not valores:
        raise ErrorCalibracion("mad: lista vacía")
    med = statistics.median(valores)
    return float(statistics.median(abs(v - med) for v in valores))


def iqr(valores: Sequence[float]) -> float:
    """Rango intercuartílico (Q3 - Q1)."""
    if not valores:
        raise ErrorCalibracion("iqr: lista vacía")
    return float(percentil(valores, 75.0) - percentil(valores, 25.0))


def excluir_atipicos(
    valores: Sequence[float],
    k_mad: float = DEFAULT_K_ATIPICOS,
) -> tuple[list[float], list[float], str]:
    """Excluye atípicos con puntuación Z modificada (MAD) y respaldo IQR.

    Devuelve ``(inliers, outliers, metodo_usado)``.
    """
    datos = [_finito(v, "valor") for v in valores]
    if len(datos) < 4:
        return list(datos), [], "sin_filtro_n_menor_4"
    med = float(statistics.median(datos))
    m = mad(datos)
    if m > 1e-12:
        # Z modificada = 0.6745 * |x - mediana| / MAD <= k_mad
        limite = (k_mad / 0.6745) * m
        inliers = [x for x in datos if abs(x - med) <= limite]
        outliers = [x for x in datos if abs(x - med) > limite]
        return inliers, outliers, f"mad_z_modificada(k={k_mad})"
    rango_iqr = iqr(datos)
    if rango_iqr > 1e-12:
        q1 = percentil(datos, 25.0)
        q3 = percentil(datos, 75.0)
        lo = q1 - 1.5 * rango_iqr
        hi = q3 + 1.5 * rango_iqr
        inliers = [x for x in datos if lo <= x <= hi]
        outliers = [x for x in datos if x < lo or x > hi]
        return inliers, outliers, "iqr_1.5(mad=0)"
    # Más de la mitad de los valores son idénticos y Q1 == Q3:
    # solo se descartan valores que difieran de la mediana exacta.
    inliers = [x for x in datos if abs(x - med) <= 1e-12]
    outliers = [x for x in datos if abs(x - med) > 1e-12]
    if outliers:
        return inliers, outliers, "constante_exacta(mad=0,iqr=0)"
    return list(datos), [], "sin_dispersion"


def _resumen_robusto(
    valores: Sequence[float],
    k_mad: float = DEFAULT_K_ATIPICOS,
    decimales: int = 5,
) -> dict[str, Any]:
    inliers, outliers, metodo = excluir_atipicos(valores, k_mad=k_mad)
    if not inliers:
        raise ErrorCalibracion("Todos los valores fueron descartados como atípicos")
    med = float(statistics.median(inliers))
    m = mad(inliers)
    r_iqr = iqr(inliers)
    desv = float(statistics.pstdev(inliers)) if len(inliers) > 1 else 0.0
    sigma_robusta = 1.4826 * m
    return {
        "mediana": round(med, decimales),
        "mad": round(m, decimales),
        "sigma_robusta": round(sigma_robusta, decimales),
        "iqr": round(r_iqr, decimales),
        "std": round(desv, decimales),
        "min": round(min(inliers), decimales),
        "max": round(max(inliers), decimales),
        "n_total": len(valores),
        "n_usados": len(inliers),
        "n_atipicos": len(outliers),
        "metodo_atipicos": metodo,
        "_inliers": inliers,
    }


# ---------------------------------------------------------------------------
# 1. Calibración de agarre (x_target, size_norm_grip, size_norm_far, min_crop_px)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropuestaAgarre:
    x_target: float
    size_norm_grip: float
    size_norm_far: float
    min_crop_px: int | None
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extraer_captura_agarre(
    raw: Mapping[str, Any],
    indice: int,
    etiqueta: str,
    exigir_base_agarre: bool,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ErrorCalibracion(f"{etiqueta}[{indice}]: se esperaba un objeto")
    if exigir_base_agarre and "base_deg" in raw and raw["base_deg"] != GRASP_BASE_DEG:
        raise ErrorCalibracion(
            f"{etiqueta}[{indice}]: en posición de agarre la base debe estar en {GRASP_BASE_DEG}°"
        )

    crop_px: float | None = None
    if "cx_norm" in raw and raw["cx_norm"] is not None:
        cx_norm = _finito(raw["cx_norm"], f"{etiqueta}[{indice}].cx_norm")
    elif "bbox" in raw and "W" in raw and "H" in raw:
        w_img = _finito(raw["W"], f"{etiqueta}[{indice}].W")
        h_img = _finito(raw["H"], f"{etiqueta}[{indice}].H")
        if w_img <= 0 or h_img <= 0:
            raise ErrorCalibracion(f"{etiqueta}[{indice}]: W y H deben ser positivos")
        box = raw["bbox"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ErrorCalibracion(f"{etiqueta}[{indice}].bbox: [x, y, ancho, alto] en px")
        x, y, bw, bh = (_finito(v, f"{etiqueta}[{indice}].bbox") for v in box)
        if bw <= 0 or bh <= 0 or x < 0 or y < 0 or x + bw > w_img or y + bh > h_img:
            raise ErrorCalibracion(f"{etiqueta}[{indice}].bbox: fuera de la imagen")
        cx_norm = (x + bw / 2.0) / w_img
        crop_px = min(bw, bh)
    else:
        raise ErrorCalibracion(
            f"{etiqueta}[{indice}]: requiere 'cx_norm' o ('bbox', 'W', 'H')"
        )

    if not 0.0 <= cx_norm <= 1.0:
        raise ErrorCalibracion(f"{etiqueta}[{indice}].cx_norm: fuera de [0, 1]")

    if "size_norm" in raw and raw["size_norm"] is not None:
        size_norm = _finito(raw["size_norm"], f"{etiqueta}[{indice}].size_norm")
    elif "area_ratio" in raw and raw["area_ratio"] is not None:
        area_ratio = _finito(raw["area_ratio"], f"{etiqueta}[{indice}].area_ratio")
        if area_ratio <= 0.0 or area_ratio > 2.25:
            raise ErrorCalibracion(f"{etiqueta}[{indice}].area_ratio: fuera de (0, 2.25]")
        size_norm = math.sqrt(area_ratio)
    else:
        raise ErrorCalibracion(
            f"{etiqueta}[{indice}]: requiere 'size_norm' o 'area_ratio'"
        )

    if not 0.0 < size_norm <= 1.5:
        raise ErrorCalibracion(f"{etiqueta}[{indice}].size_norm: fuera de (0, 1.5]")

    if "crop_px" in raw and raw["crop_px"] is not None:
        crop_px = _finito(raw["crop_px"], f"{etiqueta}[{indice}].crop_px")
        if crop_px <= 0:
            raise ErrorCalibracion(f"{etiqueta}[{indice}].crop_px: debe ser positivo")

    return {"cx_norm": cx_norm, "size_norm": size_norm, "crop_px": crop_px}


def calcular_agarre(
    capturas_agarre: Sequence[Mapping[str, Any]],
    capturas_lejos: Sequence[Mapping[str, Any]],
    *,
    min_capturas_por_posicion: int = DEFAULT_MIN_CAPTURAS_AGARRE,
    max_dispersion_x: float = DEFAULT_MAX_DISPERSION_X,
    max_dispersion_size: float = DEFAULT_MAX_DISPERSION_SIZE,
    k_atipicos: float = DEFAULT_K_ATIPICOS,
    factor_min_crop: float = DEFAULT_MIN_CROP_FACTOR,
) -> PropuestaAgarre:
    """Calcula ``x_target``, ``size_norm_grip``, ``size_norm_far`` y opcional ``min_crop_px``.

    Exige ``>= min_capturas_por_posicion`` por posición (también tras excluir
    atípicos), rechaza si la dispersión (``std`` o ``iqr``) supera los límites
    declarados o si ``size_norm_far >= size_norm_grip``.
    """
    if isinstance(min_capturas_por_posicion, bool) or not isinstance(min_capturas_por_posicion, int):
        raise ErrorCalibracion("min_capturas_por_posicion: entero requerido")
    if min_capturas_por_posicion < 3:
        raise ErrorCalibracion("min_capturas_por_posicion: mínimo 3")
    max_dispersion_x = _finito(max_dispersion_x, "max_dispersion_x")
    max_dispersion_size = _finito(max_dispersion_size, "max_dispersion_size")
    if max_dispersion_x <= 0 or max_dispersion_size <= 0:
        raise ErrorCalibracion("límites de dispersión deben ser positivos")

    if not isinstance(capturas_agarre, Sequence) or isinstance(capturas_agarre, (str, bytes)):
        raise ErrorCalibracion("capturas_agarre: secuencia requerida")
    if not isinstance(capturas_lejos, Sequence) or isinstance(capturas_lejos, (str, bytes)):
        raise ErrorCalibracion("capturas_lejos: secuencia requerida")

    if len(capturas_agarre) < min_capturas_por_posicion:
        raise ErrorCalibracion(
            f"Faltan capturas en posición de agarre: {len(capturas_agarre)} < {min_capturas_por_posicion}"
        )
    if len(capturas_lejos) < min_capturas_por_posicion:
        raise ErrorCalibracion(
            f"Faltan capturas en posición lejana: {len(capturas_lejos)} < {min_capturas_por_posicion}"
        )

    agarre = [
        _extraer_captura_agarre(c, i, "capturas_agarre", exigir_base_agarre=True)
        for i, c in enumerate(capturas_agarre)
    ]
    lejos = [
        _extraer_captura_agarre(c, i, "capturas_lejos", exigir_base_agarre=False)
        for i, c in enumerate(capturas_lejos)
    ]

    res_x = _resumen_robusto([c["cx_norm"] for c in agarre], k_mad=k_atipicos, decimales=4)
    res_sg = _resumen_robusto([c["size_norm"] for c in agarre], k_mad=k_atipicos, decimales=4)
    res_sf = _resumen_robusto([c["size_norm"] for c in lejos], k_mad=k_atipicos, decimales=4)

    for nombre, res in (
        ("x_target", res_x),
        ("size_norm_grip", res_sg),
        ("size_norm_far", res_sf),
    ):
        if res["n_usados"] < min_capturas_por_posicion:
            raise ErrorCalibracion(
                f"{nombre}: tras excluir atípicos quedan {res['n_usados']} < "
                f"{min_capturas_por_posicion} capturas válidas"
            )

    if res_x["std"] > max_dispersion_x or res_x["iqr"] > max_dispersion_x:
        raise ErrorCalibracion(
            f"x_target: dispersión excesiva (std={res_x['std']}, iqr={res_x['iqr']} "
            f"> límite {max_dispersion_x})"
        )
    if res_sg["std"] > max_dispersion_size or res_sg["iqr"] > max_dispersion_size:
        raise ErrorCalibracion(
            f"size_norm_grip: dispersión excesiva (std={res_sg['std']}, iqr={res_sg['iqr']} "
            f"> límite {max_dispersion_size})"
        )
    if res_sf["std"] > max_dispersion_size or res_sf["iqr"] > max_dispersion_size:
        raise ErrorCalibracion(
            f"size_norm_far: dispersión excesiva (std={res_sf['std']}, iqr={res_sf['iqr']} "
            f"> límite {max_dispersion_size})"
        )

    x_target = round(res_x["mediana"], 4)
    size_norm_grip = round(res_sg["mediana"], 4)
    size_norm_far = round(res_sf["mediana"], 4)

    if size_norm_far >= size_norm_grip:
        raise ErrorCalibracion(
            f"Inconsistencia geométrica: size_norm_far ({size_norm_far}) "
            f"debe ser menor que size_norm_grip ({size_norm_grip})"
        )

    # Propuesta opcional de min_crop_px si todas las capturas lejanas traen caja/crop_px.
    crops_lejos = [c["crop_px"] for c in lejos if c["crop_px"] is not None]
    min_crop_px: int | None = None
    res_crop: dict[str, Any] | None = None
    if len(crops_lejos) == len(lejos):
        res_crop_full = _resumen_robusto(crops_lejos, k_mad=k_atipicos, decimales=2)
        prop_crop = int(math.floor(res_crop_full["min"] * factor_min_crop))
        if 8 <= prop_crop <= 1024:
            min_crop_px = prop_crop
            res_crop = {k: v for k, v in res_crop_full.items() if k != "_inliers"}
            res_crop["factor_seguridad"] = factor_min_crop

    incertidumbre: dict[str, Any] = {
        "x_target": {k: v for k, v in res_x.items() if k != "_inliers"},
        "size_norm_grip": {k: v for k, v in res_sg.items() if k != "_inliers"},
        "size_norm_far": {k: v for k, v in res_sf.items() if k != "_inliers"},
    }
    if res_crop is not None:
        incertidumbre["min_crop_px"] = res_crop

    procedencia = {
        "metodo": "capturas_estaticas_mediana_robusta",
        "base_agarre_deg": GRASP_BASE_DEG,
        "min_capturas_por_posicion": min_capturas_por_posicion,
        "max_dispersion_x": max_dispersion_x,
        "max_dispersion_size": max_dispersion_size,
        "k_atipicos": k_atipicos,
        "capturas_agarre_total": len(capturas_agarre),
        "capturas_lejos_total": len(capturas_lejos),
    }
    return PropuestaAgarre(
        x_target=x_target,
        size_norm_grip=size_norm_grip,
        size_norm_far=size_norm_far,
        min_crop_px=min_crop_px,
        incertidumbre=incertidumbre,
        procedencia=procedencia,
    )


# ---------------------------------------------------------------------------
# 2. Latencia de cámara — Reloj ArUco (DICT_4X4_50)
# ---------------------------------------------------------------------------


def id_reloj_aruco(
    t_ms: float,
    periodo_ms: float = DEFAULT_PERIODO_ARUCO_MS,
    modulo: int = DEFAULT_MODULO_ARUCO,
) -> int:
    """ID esperado del reloj ArUco en ``t_ms``: ``floor(t_ms / periodo_ms) % modulo``."""
    t_ms = _finito(t_ms, "t_ms")
    periodo_ms = _finito(periodo_ms, "periodo_ms")
    if periodo_ms <= 0:
        raise ErrorCalibracion("periodo_ms: debe ser positivo")
    if isinstance(modulo, bool) or not isinstance(modulo, int) or modulo < 2:
        raise ErrorCalibracion("modulo: entero >= 2")
    return int(math.floor(t_ms / periodo_ms)) % modulo


@dataclass(frozen=True)
class PropuestaLatencia:
    camera_latency_ms: int
    mediana_ms: float
    p95_ms: float
    n_cuadros: int
    n_repetidos_descartados: int
    n_desfases_descartados: int
    n_atipicos_descartados: int
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calcular_latencia_aruco(
    observaciones: Sequence[Mapping[str, Any]],
    *,
    periodo_ms: float = DEFAULT_PERIODO_ARUCO_MS,
    modulo: int = DEFAULT_MODULO_ARUCO,
    t_inicio_ms: float = 0.0,
    min_cuadros: int = DEFAULT_MIN_CUADROS_LATENCIA,
    max_latencia_valida_ms: float = DEFAULT_MAX_LATENCIA_MS,
    max_dispersion_ms: float = DEFAULT_MAX_DISPERSION_LATENCIA_MS,
    k_atipicos: float = DEFAULT_K_ATIPICOS,
) -> PropuestaLatencia:
    """Estima ``camera_latency_ms`` con el método del reloj ArUco (``DICT_4X4_50``).

    Cada observación es un mapeo con:
    * ``t_recepcion_ms``: marca temporal monotónica de recepción del fotograma.
    * ``marker_id``: entero ``0 <= marker_id < modulo``.
    * ``frame_id`` (opcional): identificador de cuadro para descartar duplicados.
    * ``t_despliegue_ms`` (opcional): instante real en que se mostró ese ID; si
      falta, se infiere del reloj periódico ``(t_recepcion - t_inicio)`` módulo
      ``periodo_ms * modulo``.

    Descarta cuadros repetidos (mismo ``frame_id`` o mismo ``marker_id``
    consecutivo en el mismo tramo de reloj) y desfases de ciclo (latencias
    negativas o superiores a ``max_latencia_valida_ms`` / medio ciclo).
    """
    periodo_ms = _finito(periodo_ms, "periodo_ms")
    t_inicio_ms = _finito(t_inicio_ms, "t_inicio_ms")
    max_latencia_valida_ms = _finito(max_latencia_valida_ms, "max_latencia_valida_ms")
    max_dispersion_ms = _finito(max_dispersion_ms, "max_dispersion_ms")
    if periodo_ms <= 0:
        raise ErrorCalibracion("periodo_ms: debe ser positivo")
    if isinstance(modulo, bool) or not isinstance(modulo, int) or modulo < 2:
        raise ErrorCalibracion("modulo: entero >= 2")
    if isinstance(min_cuadros, bool) or not isinstance(min_cuadros, int) or min_cuadros < 3:
        raise ErrorCalibracion("min_cuadros: entero >= 3")
    if not isinstance(observaciones, Sequence) or isinstance(observaciones, (str, bytes)):
        raise ErrorCalibracion("observaciones: secuencia requerida")

    t_ciclo = periodo_ms * modulo
    tope_ciclo = min(max_latencia_valida_ms, t_ciclo * 0.5)

    latencias: list[float] = []
    n_repetidos = 0
    n_desfases = 0
    prev_frame_id: Any = None
    prev_marker_id: int | None = None
    prev_t_rx: float | None = None

    for idx, obs in enumerate(observaciones):
        if not isinstance(obs, Mapping):
            raise ErrorCalibracion(f"observaciones[{idx}]: objeto requerido")
        t_rx = _finito(obs.get("t_recepcion_ms"), f"observaciones[{idx}].t_recepcion_ms")
        mid = obs.get("marker_id")
        if isinstance(mid, bool) or not isinstance(mid, int) or not 0 <= mid < modulo:
            raise ErrorCalibracion(
                f"observaciones[{idx}].marker_id: entero en [0, {modulo - 1}]"
            )

        # Descartar marcas de tiempo no monotónicas como desfase.
        if prev_t_rx is not None and t_rx < prev_t_rx:
            n_desfases += 1
            continue

        frame_id = obs.get("frame_id")
        if frame_id is not None and frame_id == prev_frame_id:
            n_repetidos += 1
            continue

        # Si se repite el mismo ID consecutivo sin haber pasado un ciclo completo,
        # corresponde al mismo marcador aún visible en pantalla (no mide nueva transición).
        if prev_marker_id is not None and mid == prev_marker_id:
            if prev_t_rx is None or (t_rx - prev_t_rx) < (t_ciclo - periodo_ms):
                n_repetidos += 1
                prev_frame_id = frame_id
                prev_t_rx = t_rx
                continue

        if "t_despliegue_ms" in obs and obs["t_despliegue_ms"] is not None:
            t_disp = _finito(obs["t_despliegue_ms"], f"observaciones[{idx}].t_despliegue_ms")
            lat = t_rx - t_disp
            if lat < 0.0 or lat > tope_ciclo:
                n_desfases += 1
                prev_frame_id = frame_id
                prev_marker_id = mid
                prev_t_rx = t_rx
                continue
        else:
            t_rel = t_rx - t_inicio_ms
            if t_rel < 0.0:
                n_desfases += 1
                continue
            ciclo_actual = math.floor(t_rel / t_ciclo)
            t_slot = ciclo_actual * t_ciclo + mid * periodo_ms
            if t_slot > t_rel:
                t_slot -= t_ciclo
            lat = t_rel - t_slot
            # Si cae por encima de medio ciclo, indica desfase de ciclo o reloj adelantado.
            if lat < 0.0 or lat > tope_ciclo:
                n_desfases += 1
                prev_frame_id = frame_id
                prev_marker_id = mid
                prev_t_rx = t_rx
                continue

        latencias.append(lat)
        prev_frame_id = frame_id
        prev_marker_id = mid
        prev_t_rx = t_rx

    if len(latencias) < min_cuadros:
        raise ErrorCalibracion(
            f"Cuadros válidos insuficientes para latencia: {len(latencias)} < {min_cuadros} "
            f"(repetidos={n_repetidos}, desfases={n_desfases})"
        )

    res = _resumen_robusto(latencias, k_mad=k_atipicos, decimales=2)
    inliers = res["_inliers"]
    if len(inliers) < min_cuadros:
        raise ErrorCalibracion(
            f"Tras excluir atípicos quedan {len(inliers)} < {min_cuadros} cuadros válidos"
        )

    mediana = round(float(statistics.median(inliers)), 2)
    p95 = round(float(percentil(inliers, 95.0)), 2)
    if res["iqr"] > max_dispersion_ms or (p95 - mediana) > max_dispersion_ms:
        raise ErrorCalibracion(
            f"Latencia con dispersión excesiva (iqr={res['iqr']} ms, "
            f"p95-mediana={round(p95 - mediana, 2)} ms > límite {max_dispersion_ms} ms)"
        )

    propuesta_ms = int(math.ceil(p95))
    if not 0 <= propuesta_ms <= 5000:
        raise ErrorCalibracion(f"camera_latency_ms fuera de rango permitido [0, 5000]: {propuesta_ms}")

    incertidumbre = {k: v for k, v in res.items() if k != "_inliers"}
    incertidumbre["p95_ms"] = p95
    incertidumbre["p95_menos_mediana_ms"] = round(p95 - mediana, 2)

    procedencia = {
        "metodo": "reloj_aruco_DICT_4X4_50",
        "criterio_propuesta": "ceil(p95)",
        "periodo_ms": periodo_ms,
        "modulo": modulo,
        "min_cuadros": min_cuadros,
        "max_latencia_valida_ms": tope_ciclo,
        "max_dispersion_ms": max_dispersion_ms,
        "observaciones_totales": len(observaciones),
    }
    return PropuestaLatencia(
        camera_latency_ms=propuesta_ms,
        mediana_ms=mediana,
        p95_ms=p95,
        n_cuadros=len(inliers),
        n_repetidos_descartados=n_repetidos,
        n_desfases_descartados=n_desfases,
        n_atipicos_descartados=res["n_atipicos"],
        incertidumbre=incertidumbre,
        procedencia=procedencia,
    )


# ---------------------------------------------------------------------------
# 3. Reposo visual (rest_epsilon)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropuestaReposoVisual:
    rest_epsilon: float
    percentil_usado: float
    factor_k: float
    valor_percentil: float
    mediana_ruido: float
    n_pares: int
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calcular_reposo_visual(
    muestras: Sequence[Mapping[str, Any]],
    *,
    min_pares: int = DEFAULT_MIN_PARES_REPOSO,
    percentil_ruido: float = DEFAULT_PERCENTIL_REPOSO,
    factor_k: float = DEFAULT_FACTOR_K_REPOSO,
    max_rest_epsilon: float = DEFAULT_MAX_REST_EPSILON,
    min_rest_epsilon: float = DEFAULT_MIN_REST_EPSILON,
    k_atipicos: float = 5.0,
) -> PropuestaReposoVisual:
    """Propone ``rest_epsilon = k × percentil(desplazamiento_consecutivo)``.

    El desplazamiento entre fotogramas consecutivos usa exactamente la métrica
    de ``control/autonomy.py``::

        moved = max(|ex[i] - ex[i-1]|, |size_norm[i] - size_norm[i-1]|)

    Por defecto ``percentil_ruido = 95.0`` y ``factor_k = 2.0``. Rechaza video
    congelado (todos los desplazamientos nulos) y ruido excesivo.
    """
    if isinstance(min_pares, bool) or not isinstance(min_pares, int) or min_pares < 5:
        raise ErrorCalibracion("min_pares: entero >= 5")
    percentil_ruido = _finito(percentil_ruido, "percentil_ruido")
    factor_k = _finito(factor_k, "factor_k")
    max_rest_epsilon = _finito(max_rest_epsilon, "max_rest_epsilon")
    min_rest_epsilon = _finito(min_rest_epsilon, "min_rest_epsilon")
    if not 50.0 <= percentil_ruido <= 99.9:
        raise ErrorCalibracion("percentil_ruido: debe estar entre 50 y 99.9")
    if factor_k <= 0:
        raise ErrorCalibracion("factor_k: debe ser positivo")
    if not 0 < max_rest_epsilon <= 0.5:
        raise ErrorCalibracion("max_rest_epsilon: debe estar en (0, 0.5]")
    if not isinstance(muestras, Sequence) or isinstance(muestras, (str, bytes)):
        raise ErrorCalibracion("muestras: secuencia requerida")

    filtradas: list[tuple[float, float]] = []
    prev_frame_id: Any = None
    n_repetidos = 0
    for idx, m in enumerate(muestras):
        if not isinstance(m, Mapping):
            raise ErrorCalibracion(f"muestras[{idx}]: objeto requerido")
        fid = m.get("frame_id")
        if fid is not None and fid == prev_frame_id:
            n_repetidos += 1
            continue
        ex = _finito(m.get("ex"), f"muestras[{idx}].ex")
        sn = _finito(m.get("size_norm"), f"muestras[{idx}].size_norm")
        if not -2.0 <= ex <= 2.0:
            raise ErrorCalibracion(f"muestras[{idx}].ex: fuera de [-2, 2]")
        if not 0.0 < sn <= 1.5:
            raise ErrorCalibracion(f"muestras[{idx}].size_norm: fuera de (0, 1.5]")
        filtradas.append((ex, sn))
        prev_frame_id = fid

    deltas = [
        max(abs(filtradas[i][0] - filtradas[i - 1][0]), abs(filtradas[i][1] - filtradas[i - 1][1]))
        for i in range(1, len(filtradas))
    ]
    if len(deltas) < min_pares:
        raise ErrorCalibracion(
            f"Pares consecutivos insuficientes para reposo visual: {len(deltas)} < {min_pares}"
        )
    if max(deltas) <= 1e-12:
        raise ErrorCalibracion(
            "Desplazamiento nulo en todos los cuadros: posible video congelado o fuente estática sin ruido"
        )

    res = _resumen_robusto(deltas, k_mad=k_atipicos, decimales=6)
    inliers = res["_inliers"]
    if len(inliers) < min_pares:
        raise ErrorCalibracion(
            f"Tras excluir atípicos quedan {len(inliers)} < {min_pares} pares válidos"
        )

    p_val = float(percentil(inliers, percentil_ruido))
    propuesto = round(max(min_rest_epsilon, factor_k * p_val), 5)
    if propuesto > max_rest_epsilon or propuesto <= 0.0:
        raise ErrorCalibracion(
            f"rest_epsilon propuesto ({propuesto}) excede el límite seguro ({max_rest_epsilon}): "
            "revisar iluminación, vibración o estabilidad de detección"
        )

    incertidumbre = {k: v for k, v in res.items() if k != "_inliers"}
    incertidumbre["valor_percentil"] = round(p_val, 6)
    incertidumbre["n_repetidos_descartados"] = n_repetidos

    procedencia = {
        "metodo": "ruido_estatico_entre_cuadros_consecutivos",
        "formula": f"{factor_k} * P{percentil_ruido:g}(max(|Δex|, |Δsize_norm|))",
        "percentil": percentil_ruido,
        "factor_k": factor_k,
        "min_pares": min_pares,
        "max_rest_epsilon": max_rest_epsilon,
        "muestras_totales": len(muestras),
    }
    return PropuestaReposoVisual(
        rest_epsilon=propuesto,
        percentil_usado=percentil_ruido,
        factor_k=factor_k,
        valor_percentil=round(p_val, 6),
        mediana_ruido=round(res["mediana"], 6),
        n_pares=len(inliers),
        incertidumbre=incertidumbre,
        procedencia=procedencia,
    )


# ---------------------------------------------------------------------------
# 4. Asentamiento (settle_ms)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropuestaAsentamiento:
    settle_ms: int
    mediana_ms: float
    percentil_usado: float
    valor_percentil_ms: float
    n_pulsos_total: int
    n_asentados: int
    n_no_asentados: int
    n_atipicos_descartados: int
    detalle_por_pulso: list[dict[str, Any]]
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tiempo_asentamiento_pulso(
    pulso: Mapping[str, Any],
    indice: int,
    rest_epsilon: float,
    camera_latency_ms: float,
    transiciones_quietas: int,
) -> dict[str, Any]:
    if not isinstance(pulso, Mapping):
        raise ErrorCalibracion(f"pulsos[{indice}]: objeto requerido")
    pulso_id = pulso.get("pulso_id", indice + 1)
    if "t_fin_pulso_ms" in pulso and pulso["t_fin_pulso_ms"] is not None:
        t_fin = _finito(pulso["t_fin_pulso_ms"], f"pulsos[{indice}].t_fin_pulso_ms")
    elif "t_ack_ms" in pulso and "duracion_ms" in pulso:
        t_fin = _finito(pulso["t_ack_ms"], f"pulsos[{indice}].t_ack_ms") + _finito(
            pulso["duracion_ms"], f"pulsos[{indice}].duracion_ms"
        )
    else:
        raise ErrorCalibracion(
            f"pulsos[{indice}]: requiere 't_fin_pulso_ms' o ('t_ack_ms' y 'duracion_ms')"
        )

    cuadros = pulso.get("cuadros")
    if not isinstance(cuadros, Sequence) or isinstance(cuadros, (str, bytes)):
        raise ErrorCalibracion(f"pulsos[{indice}].cuadros: secuencia requerida")

    validos: list[tuple[float, float, float]] = []
    prev_fid: Any = None
    for j, c in enumerate(cuadros):
        if not isinstance(c, Mapping):
            raise ErrorCalibracion(f"pulsos[{indice}].cuadros[{j}]: objeto requerido")
        fid = c.get("frame_id")
        if fid is not None and fid == prev_fid:
            continue
        t_ms = _finito(c.get("t_ms"), f"pulsos[{indice}].cuadros[{j}].t_ms")
        ex = _finito(c.get("ex"), f"pulsos[{indice}].cuadros[{j}].ex")
        sn = _finito(c.get("size_norm"), f"pulsos[{indice}].cuadros[{j}].size_norm")
        if t_ms >= t_fin:
            validos.append((t_ms, ex, sn))
        prev_fid = fid

    validos.sort(key=lambda item: item[0])
    if len(validos) < transiciones_quietas + 1:
        return {
            "pulso_id": pulso_id,
            "asentado": False,
            "motivo": "cuadros_insuficientes_tras_pulso",
            "tiempo_visual_ms": None,
            "settle_ms": None,
        }

    racha = 0
    for i in range(1, len(validos)):
        t_prev, ex_prev, sn_prev = validos[i - 1]
        t_cur, ex_cur, sn_cur = validos[i]
        delta = max(abs(ex_cur - ex_prev), abs(sn_cur - sn_prev))
        if delta < rest_epsilon:
            racha += 1
            if racha >= transiciones_quietas:
                # El reposo comenzó en el primer cuadro de la racha quieta.
                t_inicio_reposo = validos[i - transiciones_quietas][0]
                t_visual = t_inicio_reposo - t_fin
                t_settle = max(0.0, t_visual - camera_latency_ms)
                return {
                    "pulso_id": pulso_id,
                    "asentado": True,
                    "motivo": "ok",
                    "tiempo_visual_ms": round(t_visual, 2),
                    "settle_ms": round(t_settle, 2),
                }
        else:
            racha = 0

    return {
        "pulso_id": pulso_id,
        "asentado": False,
        "motivo": "no_alcanzo_reposo_visual",
        "tiempo_visual_ms": None,
        "settle_ms": None,
    }


def calcular_asentamiento(
    pulsos: Sequence[Mapping[str, Any]],
    *,
    rest_epsilon: float,
    camera_latency_ms: float = 0.0,
    min_pulsos: int = DEFAULT_MIN_PULSOS_ASENTAMIENTO,
    percentil_objetivo: float = DEFAULT_PERCENTIL_ASENTAMIENTO,
    transiciones_quietas: int = DEFAULT_TRANSICIONES_QUIETAS,
    max_dispersion_ms: float = DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS,
    max_settle_ms: int = DEFAULT_MAX_SETTLE_MS,
    k_atipicos: float = DEFAULT_K_ATIPICOS,
) -> PropuestaAsentamiento:
    """Estima ``settle_ms`` a partir de registros de cuadros tras ``>= min_pulsos`` pulsos.

    Por cada pulso busca el instante en que ocurren ``transiciones_quietas``
    transiciones consecutivas con ``max(|Δex|, |Δsize_norm|) < rest_epsilon``,
    descuenta ``camera_latency_ms`` (sin bajar de 0) y propone el percentil alto
    declarado (por defecto P90) redondeado hacia arriba.
    """
    rest_epsilon = _finito(rest_epsilon, "rest_epsilon")
    camera_latency_ms = _finito(camera_latency_ms, "camera_latency_ms")
    percentil_objetivo = _finito(percentil_objetivo, "percentil_objetivo")
    max_dispersion_ms = _finito(max_dispersion_ms, "max_dispersion_ms")
    if not 0.0 < rest_epsilon <= 0.5:
        raise ErrorCalibracion("rest_epsilon: debe estar en (0, 0.5]")
    if camera_latency_ms < 0.0:
        raise ErrorCalibracion("camera_latency_ms: no puede ser negativo")
    if isinstance(min_pulsos, bool) or not isinstance(min_pulsos, int) or min_pulsos < 3:
        raise ErrorCalibracion("min_pulsos: entero >= 3")
    if (
        isinstance(transiciones_quietas, bool)
        or not isinstance(transiciones_quietas, int)
        or transiciones_quietas < 1
    ):
        raise ErrorCalibracion("transiciones_quietas: entero >= 1")
    if not 50.0 <= percentil_objetivo <= 99.0:
        raise ErrorCalibracion("percentil_objetivo: debe estar entre 50 y 99")
    if not isinstance(pulsos, Sequence) or isinstance(pulsos, (str, bytes)):
        raise ErrorCalibracion("pulsos: secuencia requerida")
    if len(pulsos) < min_pulsos:
        raise ErrorCalibracion(
            f"Pulsos insuficientes para asentamiento: {len(pulsos)} < {min_pulsos}"
        )

    detalles = [
        _tiempo_asentamiento_pulso(
            p, i, rest_epsilon, camera_latency_ms, transiciones_quietas
        )
        for i, p in enumerate(pulsos)
    ]
    tiempos = [d["settle_ms"] for d in detalles if d["asentado"] and d["settle_ms"] is not None]
    n_no_asentados = len(detalles) - len(tiempos)

    if len(tiempos) < min_pulsos:
        raise ErrorCalibracion(
            f"Pulsos asentados insuficientes: {len(tiempos)} < {min_pulsos} "
            f"(no_asentados={n_no_asentados})"
        )

    res = _resumen_robusto(tiempos, k_mad=k_atipicos, decimales=2)
    inliers = res["_inliers"]
    if len(inliers) < min_pulsos:
        raise ErrorCalibracion(
            f"Tras excluir atípicos quedan {len(inliers)} < {min_pulsos} pulsos asentados"
        )

    if res["iqr"] > max_dispersion_ms or res["std"] > max_dispersion_ms:
        raise ErrorCalibracion(
            f"Asentamiento con dispersión excesiva (iqr={res['iqr']} ms, "
            f"std={res['std']} ms > límite {max_dispersion_ms} ms)"
        )

    p_val = round(float(percentil(inliers, percentil_objetivo)), 2)
    propuesto = int(math.ceil(p_val))
    if not 0 <= propuesto <= min(max_settle_ms, 5000):
        raise ErrorCalibracion(
            f"settle_ms propuesto ({propuesto}) fuera de rango seguro [0, {min(max_settle_ms, 5000)}]"
        )

    incertidumbre = {k: v for k, v in res.items() if k != "_inliers"}
    incertidumbre["valor_percentil_ms"] = p_val
    procedencia = {
        "metodo": "tiempo_hasta_reposo_visual_por_pulso",
        "criterio_propuesta": f"ceil(P{percentil_objetivo:g})",
        "rest_epsilon_usado": rest_epsilon,
        "camera_latency_ms_descontada": camera_latency_ms,
        "transiciones_quietas": transiciones_quietas,
        "min_pulsos": min_pulsos,
        "max_dispersion_ms": max_dispersion_ms,
        "pulsos_totales": len(pulsos),
    }
    return PropuestaAsentamiento(
        settle_ms=propuesto,
        mediana_ms=res["mediana"],
        percentil_usado=percentil_objetivo,
        valor_percentil_ms=p_val,
        n_pulsos_total=len(pulsos),
        n_asentados=len(inliers),
        n_no_asentados=n_no_asentados,
        n_atipicos_descartados=res["n_atipicos"],
        detalle_por_pulso=detalles,
        incertidumbre=incertidumbre,
        procedencia=procedencia,
    )


# ---------------------------------------------------------------------------
# 5. Campo de visión horizontal (camera_hfov_deg) — M24b, Etapa 5
# ---------------------------------------------------------------------------

DEFAULT_MIN_CAPTURAS_HFOV = 5
DEFAULT_MAX_DISPERSION_HFOV_DEG = 3.0
DEFAULT_MAX_DESCENTRADO_HFOV = 0.15  # |cx_norm − 0,5| máximo (bordes con distorsión)
HFOV_RANGO_DEG = (20.0, 120.0)  # mismo rango que app/motion_policy.py


@dataclass(frozen=True)
class PropuestaCampoVision:
    camera_hfov_deg: float
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hfov_desde_ancho(ancho_px: float, ancho_imagen_px: float, ancho_objeto_cm: float,
                     distancia_cm: float) -> float:
    """HFOV (grados) por el modelo estenopeico: un objeto de ``ancho_objeto_cm`` a
    ``distancia_cm`` de la cámara ocupa ``ancho_px`` de ``ancho_imagen_px``.

    ``f_px = ancho_px · distancia / ancho_objeto`` y ``HFOV = 2·atan(W / (2·f_px))``.
    """
    ancho_px = _finito(ancho_px, "ancho_px")
    w_img = _finito(ancho_imagen_px, "W")
    a = _finito(ancho_objeto_cm, "ancho_objeto_cm")
    d = _finito(distancia_cm, "distancia_cm")
    if ancho_px <= 0 or w_img <= 0 or a <= 0 or d <= 0:
        raise ErrorCalibracion("hfov: anchos y distancia deben ser positivos")
    if ancho_px >= w_img:
        raise ErrorCalibracion("hfov: el objeto no puede ocupar todo el ancho de la imagen")
    f_px = ancho_px * d / a
    return math.degrees(2.0 * math.atan(w_img / (2.0 * f_px)))


def calcular_campo_vision(
    capturas: Sequence[Mapping[str, Any]],
    *,
    ancho_objeto_cm: float,
    distancia_cm: float,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_HFOV,
    max_dispersion_deg: float = DEFAULT_MAX_DISPERSION_HFOV_DEG,
    max_descentrado: float = DEFAULT_MAX_DESCENTRADO_HFOV,
    k_atipicos: float = DEFAULT_K_ATIPICOS,
) -> PropuestaCampoVision:
    """Propone ``camera_hfov_deg`` (mediana robusta de capturas estáticas).

    Cada captura trae ``bbox`` ``[x, y, ancho, alto]`` y ``W``. Se rechazan objetos
    descentrados, pocas capturas, dispersión alta o un HFOV fuera de 20–120°."""
    if isinstance(min_capturas, bool) or not isinstance(min_capturas, int) or min_capturas < 3:
        raise ErrorCalibracion("min_capturas: entero ≥ 3")
    a = _finito(ancho_objeto_cm, "ancho_objeto_cm")
    d = _finito(distancia_cm, "distancia_cm")
    if not 1.0 <= a <= 100.0:
        raise ErrorCalibracion(f"ancho_objeto_cm fuera de rango razonable [1, 100]: {a}")
    if not 5.0 <= d <= 500.0:
        raise ErrorCalibracion(f"distancia_cm fuera de rango razonable [5, 500]: {d}")
    if not isinstance(capturas, Sequence) or isinstance(capturas, (str, bytes)):
        raise ErrorCalibracion("capturas: secuencia requerida")
    if len(capturas) < min_capturas:
        raise ErrorCalibracion(f"Faltan capturas: {len(capturas)} < {min_capturas}")
    valores = []
    for i, raw in enumerate(capturas):
        if not isinstance(raw, Mapping) or "bbox" not in raw or "W" not in raw:
            raise ErrorCalibracion(f"capturas[{i}]: requiere 'bbox' y 'W'")
        box = raw["bbox"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ErrorCalibracion(f"capturas[{i}].bbox: [x, y, ancho, alto] en px")
        x, _, bw, _ = (_finito(v, f"capturas[{i}].bbox") for v in box)
        w_img = _finito(raw["W"], f"capturas[{i}].W")
        cx = (x + bw / 2.0) / w_img if w_img > 0 else -1.0
        if abs(cx - 0.5) > max_descentrado:
            raise ErrorCalibracion(
                f"capturas[{i}]: objeto descentrado (cx_norm={cx:.3f}); colócalo frente a la "
                "cámara, en el centro de la imagen")
        valores.append(hfov_desde_ancho(bw, w_img, a, d))
    res = _resumen_robusto(valores, k_mad=k_atipicos, decimales=3)
    if res["n_usados"] < min_capturas:
        raise ErrorCalibracion(f"camera_hfov_deg: tras excluir atípicos quedan {res['n_usados']}"
                               f" < {min_capturas} capturas")
    if res["std"] > max_dispersion_deg or res["iqr"] > max_dispersion_deg:
        raise ErrorCalibracion(f"camera_hfov_deg: dispersión excesiva (std={res['std']}, "
                               f"iqr={res['iqr']} > {max_dispersion_deg}°)")
    hfov = round(res["mediana"], 2)
    if not HFOV_RANGO_DEG[0] <= hfov <= HFOV_RANGO_DEG[1]:
        raise ErrorCalibracion(f"camera_hfov_deg={hfov}° fuera de {HFOV_RANGO_DEG}; revisa el "
                               "ancho y la distancia medidos")
    return PropuestaCampoVision(
        camera_hfov_deg=hfov,
        incertidumbre={k: v for k, v in res.items() if k != "_inliers"},
        procedencia={
            "metodo": "modelo_estenopeico_ancho_conocido_mediana_robusta",
            "ancho_objeto_cm": a,
            "distancia_cm": d,
            "min_capturas": min_capturas,
            "max_dispersion_deg": max_dispersion_deg,
            "capturas_total": len(capturas),
            "nota": "ancho y distancia medidos a mano por la operadora",
        },
    )


# ---------------------------------------------------------------------------
# 6. Tamaño aparente del marcador ArUco (marker_size_norm_far / _deposit)
# ---------------------------------------------------------------------------

DEFAULT_MIN_CAPTURAS_MARCADOR = 5
DEFAULT_MAX_DISPERSION_MARCADOR = 0.03


@dataclass(frozen=True)
class PropuestaMarcadores:
    marker_size_norm_far: float
    marker_size_norm_deposit: float
    incertidumbre: dict[str, Any]
    procedencia: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tamanos_marcador(capturas, etiqueta, min_capturas):
    if not isinstance(capturas, Sequence) or isinstance(capturas, (str, bytes)):
        raise ErrorCalibracion(f"{etiqueta}: secuencia requerida")
    if len(capturas) < min_capturas:
        raise ErrorCalibracion(f"{etiqueta}: faltan capturas ({len(capturas)} < {min_capturas})")
    ids, sizes = set(), []
    for i, raw in enumerate(capturas):
        if not isinstance(raw, Mapping):
            raise ErrorCalibracion(f"{etiqueta}[{i}]: se esperaba un objeto")
        size = _finito(raw.get("size_norm"), f"{etiqueta}[{i}].size_norm")
        if not 0.0 < size <= 1.5:
            raise ErrorCalibracion(f"{etiqueta}[{i}].size_norm fuera de (0, 1.5]")
        ids.add(raw.get("id"))
        sizes.append(size)
    if len(ids) != 1:
        raise ErrorCalibracion(f"{etiqueta}: las capturas mezclan marcadores {sorted(map(str, ids))}")
    return sizes, ids.pop()


def calcular_marcadores(
    capturas_lejos: Sequence[Mapping[str, Any]],
    capturas_deposito: Sequence[Mapping[str, Any]],
    *,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_MARCADOR,
    max_dispersion: float = DEFAULT_MAX_DISPERSION_MARCADOR,
    k_atipicos: float = DEFAULT_K_ATIPICOS,
) -> PropuestaMarcadores:
    """Propone ``marker_size_norm_far`` y ``marker_size_norm_deposit`` con la MISMA
    definición que la aplicación (``ai/percept.py``): lado medio del marcador
    (perímetro/4) dividido por ``sqrt(W·H)``."""
    if isinstance(min_capturas, bool) or not isinstance(min_capturas, int) or min_capturas < 3:
        raise ErrorCalibracion("min_capturas: entero ≥ 3")
    lejos, id_lejos = _tamanos_marcador(capturas_lejos, "capturas_lejos", min_capturas)
    dep, id_dep = _tamanos_marcador(capturas_deposito, "capturas_deposito", min_capturas)
    res_far = _resumen_robusto(lejos, k_mad=k_atipicos, decimales=4)
    res_dep = _resumen_robusto(dep, k_mad=k_atipicos, decimales=4)
    for nombre, res in (("marker_size_norm_far", res_far), ("marker_size_norm_deposit", res_dep)):
        if res["n_usados"] < min_capturas:
            raise ErrorCalibracion(f"{nombre}: tras excluir atípicos quedan {res['n_usados']} < "
                                   f"{min_capturas}")
        if res["std"] > max_dispersion or res["iqr"] > max_dispersion:
            raise ErrorCalibracion(f"{nombre}: dispersión excesiva (std={res['std']}, "
                                   f"iqr={res['iqr']} > {max_dispersion})")
    far, deposit = round(res_far["mediana"], 4), round(res_dep["mediana"], 4)
    if far >= deposit:
        raise ErrorCalibracion(f"Inconsistencia: marker_size_norm_far ({far}) debe ser menor que "
                               f"marker_size_norm_deposit ({deposit})")
    return PropuestaMarcadores(
        marker_size_norm_far=far,
        marker_size_norm_deposit=deposit,
        incertidumbre={
            "marker_size_norm_far": {k: v for k, v in res_far.items() if k != "_inliers"},
            "marker_size_norm_deposit": {k: v for k, v in res_dep.items() if k != "_inliers"},
        },
        procedencia={
            "metodo": "capturas_estaticas_mediana_robusta",
            "definicion": "lado_medio_px / sqrt(W*H) (ai/percept.py)",
            "marcador_lejos": id_lejos,
            "marcador_deposito": id_dep,
            "min_capturas": min_capturas,
            "max_dispersion": max_dispersion,
        },
    )
