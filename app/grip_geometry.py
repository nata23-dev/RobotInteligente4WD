"""Distancia de agarre parametrizada por la GEOMETRÍA del brazo (módulo M10). Lógica pura.

Geometría medida por la operadora (03/12/2026, ``calibration/medidas_fisicas.json``):
la punta de la garra queda a **10 cm de la cámara** y a **16 cm de las ruedas
delanteras**, con la base en **75°** (posición de agarre).

La distancia de agarre NO se convierte a píxeles con un modelo inventado: se
define como «la figura está en la punta de la garra con la base a 75°» y se
**mide en la imagen** colocando físicamente cada figura allí (procedimiento en
``docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md``). Este módulo solo resume
esas mediciones en una PROPUESTA de:

* ``autonomy.grip.x_target``: media de ``cx/W`` de todas las capturas.
* ``vision.grip_roi`` ``[x, y, ancho, alto]``: rectángulo que contiene los
  centroides normalizados medidos, ampliado por un margen.
* ``autonomy.grip.size_norm_grip``: el menor, entre figuras, de la media de
  ``size_norm = sqrt(área_del_contorno / (W·H))`` — la misma fórmula que
  ``ai/perception.py``. Sin ``area_ratio`` medido no se propone (el recuadro
  sobrestima el área del contorno, sobre todo en el prisma).

Nada se escribe: la propuesta se revisa y se guarda a mano en Configuración.
``grip.calibrated`` solo debe pasar a ``true`` tras validar el agarre real.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import statistics

SHAPES = ("cubo", "cilindro", "prisma_triangular")
MIN_REPETITIONS = 3
CAMERA_TO_GRIPPER_CM = 10.0
FRONT_WHEELS_TO_GRIPPER_CM = 16.0
GRASP_BASE_DEG = 75


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name}: número finito")
    return float(value)


def _record(raw, index):
    if not isinstance(raw, Mapping):
        raise ValueError(f"capturas[{index}]: objeto")
    shape = raw.get("figura")
    if shape not in SHAPES:
        raise ValueError(f"capturas[{index}].figura: una de {SHAPES}")
    if raw.get("base_deg", GRASP_BASE_DEG) != GRASP_BASE_DEG:
        raise ValueError(f"capturas[{index}]: la base debe estar en {GRASP_BASE_DEG}°")
    width = _finite(raw.get("W"), f"capturas[{index}].W")
    height = _finite(raw.get("H"), f"capturas[{index}].H")
    if width <= 0 or height <= 0:
        raise ValueError(f"capturas[{index}]: W y H positivos")
    box = raw.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"capturas[{index}].bbox: [x, y, ancho, alto] en píxeles")
    x, y, w, h = (_finite(v, f"capturas[{index}].bbox") for v in box)
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
        raise ValueError(f"capturas[{index}].bbox: fuera de la imagen")
    area_ratio = raw.get("area_ratio")
    if area_ratio is not None:
        area_ratio = _finite(area_ratio, f"capturas[{index}].area_ratio")
        if not 0 < area_ratio <= (w * h) / (width * height) + 1e-9:
            raise ValueError(f"capturas[{index}].area_ratio: en (0, área del recuadro]")
    return {"figura": shape, "cx": (x + w / 2) / width, "cy": (y + h / 2) / height,
            "bbox_n": (x / width, y / height, w / width, h / height),
            "size_norm": None if area_ratio is None else math.sqrt(area_ratio)}


def propose(captures, margin=0.03) -> dict:
    """Propuesta (no aplicada) a partir de las capturas en la punta de la garra.

    ``captures``: lista de ``{"figura", "W", "H", "bbox": [x, y, w, h] (px),
    "area_ratio" (opcional), "base_deg" (opcional, debe ser 75)}``. Exige al
    menos ``MIN_REPETITIONS`` capturas por figura. ``margin``: ampliación del
    ``grip_roi`` en fracción de imagen a cada lado (0–0,2).
    """
    margin = _finite(margin, "margin")
    if not 0 <= margin <= 0.2:
        raise ValueError("margin: entre 0 y 0,2")
    if not isinstance(captures, (list, tuple)):
        raise ValueError("capturas: lista")
    records = [_record(raw, i) for i, raw in enumerate(captures)]
    by_shape = {s: [r for r in records if r["figura"] == s] for s in SHAPES}
    missing = {s: MIN_REPETITIONS - len(v) for s, v in by_shape.items()
               if len(v) < MIN_REPETITIONS}
    if missing:
        raise ValueError(f"faltan capturas por figura (mínimo {MIN_REPETITIONS}): {missing}")

    cxs = [r["cx"] for r in records]
    cys = [r["cy"] for r in records]
    x0, x1 = max(0.0, min(cxs) - margin), min(1.0, max(cxs) + margin)
    y0, y1 = max(0.0, min(cys) - margin), min(1.0, max(cys) + margin)
    warnings = []
    per_shape = {}
    for shape, rows in by_shape.items():
        sizes = [r["size_norm"] for r in rows if r["size_norm"] is not None]
        per_shape[shape] = {
            "capturas": len(rows),
            "cx_media": round(statistics.fmean(r["cx"] for r in rows), 4),
            "cx_desviacion": round(statistics.pstdev(r["cx"] for r in rows), 4),
            "cy_media": round(statistics.fmean(r["cy"] for r in rows), 4),
            "size_norm_media": round(statistics.fmean(sizes), 4) if len(sizes) == len(rows)
            else None,
        }
        if per_shape[shape]["cx_desviacion"] > 0.05:
            warnings.append(f"{shape}: cx disperso (> 5 % del ancho); repetir capturas")
    sizes = [v["size_norm_media"] for v in per_shape.values()]
    size_grip = None
    if all(s is not None for s in sizes):
        size_grip = round(min(sizes), 4)
    else:
        warnings.append("size_norm_grip sin proponer: falta area_ratio medido en alguna captura")
    return {
        "evidencia": "propuesta_desde_capturas_no_aplicada",
        "geometria": {"camara_a_garra_cm": CAMERA_TO_GRIPPER_CM,
                      "ruedas_delanteras_a_garra_cm": FRONT_WHEELS_TO_GRIPPER_CM,
                      "base_agarre_deg": GRASP_BASE_DEG,
                      "conversion_pixel_cm": None},
        "x_target": round(statistics.fmean(cxs), 4),
        "grip_roi": [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)],
        "size_norm_grip": size_grip,
        "por_figura": per_shape,
        "advertencias": warnings,
        "pendiente": ["Revisar y guardar a mano; grip.calibrated sigue en false hasta "
                      "validar el agarre real con cada figura"],
    }
