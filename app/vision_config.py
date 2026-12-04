"""Perfiles iniciales de software; no constituyen calibración física."""

import copy
import math


VALID_COLORS = ("rojo", "verde", "azul")
VALID_DETECTORS = ("hsv_rangos", "robusto")
_M14_VISION_DEFAULTS = ("enabled_colors", "detector", "reject", "crop_refine")


def reject_defaults():
    return {
        "enabled": False,
        "sv_floor_enabled": False,
        "sv_floors": {
            "rojo": [70, 50],
            "verde": [60, 45],
            "azul": [95, 70],
        },
        "local_contrast_enabled": False,
        "min_delta_e": 14.0,
        "border_or_oversize_enabled": False,
        "max_candidate_area_ratio": 0.45,
        "exclude_roi_enabled": False,
        "exclude_roi": [0.0, 0.80, 1.0, 0.20],
        "temporal_blue_enabled": False,
        "blue_confirm_frames": 3,
    }


def crop_refine_defaults():
    return {
        "enabled": False,
        "pad_ratio": 0.08,
        "min_side_px": 16,
        "expand_connected": True,
    }


def defaults():
    return {
        "rotation": 0,
        "flip_horizontal": False,
        "flip_vertical": False,
        "enabled_colors": list(VALID_COLORS),
        "detector": "hsv_rangos",
        "reject": reject_defaults(),
        "crop_refine": crop_refine_defaults(),
        "digital": {
            "brightness": 0,
            "contrast": 1.0,
            "saturation": 1.0,
            "gamma": 1.0,
            "sharpness": 0.0,
        },
        "hsv": {
            "rojo": [[0, 90, 60, 10, 255, 255], [170, 90, 60, 179, 255, 255]],
            "verde": [[35, 70, 50, 85, 255, 255]],
            "azul": [[90, 80, 50, 135, 255, 255]],
        },
        "interval_meta": {
            "rojo": [
                {"name": "Rojo bajo", "enabled": True},
                {"name": "Rojo alto", "enabled": True},
            ],
            "verde": [{"name": "Verde original", "enabled": True}],
            "azul": [{"name": "Azul original", "enabled": True}],
        },
        "search_roi": {"enabled": False, "rect": [0.0, 0.0, 1.0, 1.0]},
        "filters": {
            "min_width": 1,
            "min_height": 1,
            "min_area_ratio": 0.0,
            "aspect_min": 0.05,
            "aspect_max": 20.0,
            "solidity_min": 0.0,
            "extent_min": 0.0,
            "fill_min": 0.0,
            "reject_border": False,
        },
        "tracking": {
            "confirm_frames": 1,
            "size_ratio_max": 3.0,
            "smoothing": 0.5,
            "max_gap_s": 0.8,
        },
        "profile_name": "Original",
        "open_kernel": 3,
        "close_kernel": 5,
        "min_area": 80,
        "max_area_ratio": 0.85,
        "grip_roi": [0.35, 0.65, 0.30, 0.30],
        "crop_margin": 0.12,
        "tracking_radius": 0.20,
        "lost_frames": 4,
        "overlays": {
            "objects": True,
            "target": True,
            "axis": True,
            "roi": True,
            "markers": True,
            "search": True,
            "discarded": False,
            "regions": False,
        },
    }


def dataset_defaults():
    return {
        "burst_count": 10,
        "burst_interval_s": 1.0,
        "min_width": 320,
        "min_height": 240,
        "dark_mean": 45,
        "bright_mean": 215,
        "min_sharpness": 45.0,
        "min_object_ratio": 0.01,
        "similarity_distance": 4,
        "reject_exact_duplicates": False,
    }


def number(v, lo, hi, name, integer=False):
    if (
        type(v) not in ((int,) if integer else (int, float))
        or not math.isfinite(v)
        or not lo <= v <= hi
    ):
        raise ValueError(f"{name}: valor entre {lo} y {hi}")


def keys(v, expected, name):
    if not isinstance(v, dict) or set(v) != set(expected):
        raise ValueError(f"{name}: campos inválidos")


def validate(v, d):
    keys(v, defaults(), "Visión")
    if type(v["rotation"]) is not int or v["rotation"] not in (0, 90, 180, 270):
        raise ValueError("Orientación: 0, 90, 180 o 270")
    for k in ("flip_horizontal", "flip_vertical"):
        if type(v[k]) is not bool:
            raise ValueError(k + ": booleano requerido")
    ec = v["enabled_colors"]
    if (
        not isinstance(ec, list)
        or not 1 <= len(ec) <= len(VALID_COLORS)
        or any(not isinstance(c, str) or c not in VALID_COLORS for c in ec)
        or len(set(ec)) != len(ec)
    ):
        raise ValueError(
            "Colores habilitados: lista no vacía sin duplicados entre rojo, verde y azul"
        )
    if not isinstance(v["detector"], str) or v["detector"] not in VALID_DETECTORS:
        raise ValueError(f"Detector inválido: use uno de {VALID_DETECTORS}")
    rej = v["reject"]
    keys(rej, reject_defaults(), "Filtros de rechazo")
    for bk in (
        "enabled",
        "sv_floor_enabled",
        "local_contrast_enabled",
        "border_or_oversize_enabled",
        "exclude_roi_enabled",
        "temporal_blue_enabled",
    ):
        if type(rej[bk]) is not bool:
            raise ValueError(f"reject.{bk}: booleano requerido")
    keys(rej["sv_floors"], VALID_COLORS, "Pisos S/V")
    for color, pair in rej["sv_floors"].items():
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"reject.sv_floors.{color}: [s_min, v_min]")
        number(pair[0], 0, 255, f"reject.sv_floors.{color}[0]", True)
        number(pair[1], 0, 255, f"reject.sv_floors.{color}[1]", True)
    number(rej["min_delta_e"], 0.0, 150.0, "reject.min_delta_e")
    number(
        rej["max_candidate_area_ratio"],
        0.01,
        1.0,
        "reject.max_candidate_area_ratio",
    )
    check_roi(rej["exclude_roi"])
    number(rej["blue_confirm_frames"], 1, 15, "reject.blue_confirm_frames", True)
    cr = v["crop_refine"]
    keys(cr, crop_refine_defaults(), "Refinamiento de recorte")
    for bk in ("enabled", "expand_connected"):
        if type(cr[bk]) is not bool:
            raise ValueError(f"crop_refine.{bk}: booleano requerido")
    number(cr["pad_ratio"], 0.0, 0.5, "crop_refine.pad_ratio")
    number(cr["min_side_px"], 1, 512, "crop_refine.min_side_px", True)
    keys(v["digital"], defaults()["digital"], "Ajustes digitales")
    for k, lo, hi in [
        ("brightness", -40, 40),
        ("contrast", 0.7, 1.3),
        ("saturation", 0.7, 1.3),
        ("gamma", 0.7, 1.4),
        ("sharpness", 0, 1),
    ]:
        number(v["digital"][k], lo, hi, k)
    keys(v["hsv"], defaults()["hsv"], "HSV")
    for color, ranges in v["hsv"].items():
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= 16:
            raise ValueError("Intervalos HSV inválidos")
        for r in ranges:
            if not isinstance(r, list) or len(r) != 6:
                raise ValueError("HSV: seis límites")
            for i, n in enumerate(r):
                number(n, 0, 179 if i % 3 == 0 else 255, "HSV", True)
            if any(r[i] > r[i + 3] for i in range(3)):
                raise ValueError("HSV: mínimo mayor que máximo")
    keys(v["interval_meta"], v["hsv"], "Metadatos HSV")
    for color, meta in v["interval_meta"].items():
        if not isinstance(meta, list) or len(meta) != len(v["hsv"][color]):
            raise ValueError("Metadatos e intervalos HSV no coinciden")
        for m in meta:
            keys(m, {"name", "enabled"}, "Tonalidad")
            if (
                not isinstance(m["name"], str)
                or not 1 <= len(m["name"].strip()) <= 64
                or type(m["enabled"]) is not bool
            ):
                raise ValueError("Nombre o habilitación de tonalidad inválidos")
    if (
        not isinstance(v["profile_name"], str)
        or not 1 <= len(v["profile_name"].strip()) <= 64
    ):
        raise ValueError("Nombre de perfil inválido")
    keys(v["search_roi"], {"enabled", "rect"}, "Región de búsqueda")
    if type(v["search_roi"]["enabled"]) is not bool:
        raise ValueError("Búsqueda: booleano requerido")
    check_roi(v["search_roi"]["rect"])
    keys(v["filters"], defaults()["filters"], "Filtros")
    for k, lo, hi, integer in [
        ("min_width", 1, 4096, True),
        ("min_height", 1, 4096, True),
        ("min_area_ratio", 0, 1, False),
        ("aspect_min", 0.01, 100, False),
        ("aspect_max", 0.01, 100, False),
        ("solidity_min", 0, 1, False),
        ("extent_min", 0, 1, False),
        ("fill_min", 0, 1, False),
    ]:
        number(v["filters"][k], lo, hi, k, integer)
    if (
        v["filters"]["aspect_min"] > v["filters"]["aspect_max"]
        or type(v["filters"]["reject_border"]) is not bool
    ):
        raise ValueError("Filtros incompatibles")
    keys(v["tracking"], defaults()["tracking"], "Seguimiento")
    for k, lo, hi, i in [
        ("confirm_frames", 1, 15, True),
        ("size_ratio_max", 1, 10, False),
        ("smoothing", 0.05, 1, False),
        ("max_gap_s", 0.1, 5, False),
    ]:
        number(v["tracking"][k], lo, hi, k, i)
    for k in ("open_kernel", "close_kernel"):
        number(v[k], 1, 15, k, True)
        if v[k] % 2 == 0:
            raise ValueError("Kernel debe ser impar")
    number(v["min_area"], 1, 1000000, "Área mínima", True)
    number(v["max_area_ratio"], 0.01, 1, "Área máxima relativa")
    roi = v["grip_roi"]
    if not isinstance(roi, list) or len(roi) != 4:
        raise ValueError("ROI: x,y,ancho,alto")
    for n in roi:
        number(n, 0, 1, "ROI")
    if roi[2] <= 0 or roi[3] <= 0 or roi[0] + roi[2] > 1 or roi[1] + roi[3] > 1:
        raise ValueError("ROI fuera de imagen")
    number(v["crop_margin"], 0, 0.5, "Margen ROI")
    number(v["tracking_radius"], 0.01, 1, "Radio seguimiento")
    number(v["lost_frames"], 1, 30, "Pérdida temporal", True)
    keys(v["overlays"], defaults()["overlays"], "Overlays")
    if any(type(b) is not bool for b in v["overlays"].values()):
        raise ValueError("Overlay: booleano requerido")
    keys(d, dataset_defaults(), "Dataset")
    for k, lo, hi, i in [
        ("burst_count", 1, 100, True),
        ("burst_interval_s", 0.2, 60, False),
        ("min_width", 1, 4096, True),
        ("min_height", 1, 4096, True),
        ("dark_mean", 0, 254, False),
        ("bright_mean", 1, 255, False),
        ("min_sharpness", 0, 10000, False),
        ("min_object_ratio", 0, 1, False),
        ("similarity_distance", 0, 64, True),
    ]:
        number(d[k], lo, hi, k, i)
    if d["dark_mean"] >= d["bright_mean"]:
        raise ValueError("Umbrales de brillo invertidos")
    if type(d["reject_exact_duplicates"]) is not bool:
        raise ValueError("Duplicados: booleano requerido")


def migrate_vision(v):
    """Completa claves M14 ausentes en un dict de visión v3 válido sin mutar la entrada."""
    if not isinstance(v, dict):
        return v
    base = defaults()
    missing = set(base) - set(v)
    if set(v) <= set(base) and missing and missing <= set(_M14_VISION_DEFAULTS):
        out = copy.deepcopy(v)
        for k in missing:
            out[k] = copy.deepcopy(base[k])
        return out
    return v


def migrate(config):
    c = copy.deepcopy(config)
    # Solo se migran configuraciones completas del schema previo, nunca campos parciales.
    if "vision" not in c and "dataset_options" not in c and "schema_version" not in c:
        c.update(
            schema_version=2, vision=defaults(), dataset_options=dataset_defaults()
        )
    if c.get("schema_version") == 2 and isinstance(c.get("vision"), dict):
        v = c["vision"]
        base = defaults()
        v2_added = {"interval_meta", "search_roi", "filters", "tracking", "profile_name"}
        m14_set = set(_M14_VISION_DEFAULTS)
        all_added = v2_added | m14_set
        missing = set(base) - set(v)
        # Solo admitir el schema anterior completo, no reparar configuraciones rotas.
        if not (
            set(v) <= set(base)
            and (
                missing <= m14_set
                or missing == v2_added
                or missing == all_added
                or (v2_added <= missing and missing <= all_added)
            )
        ):
            return c
        if not isinstance(v.get("overlays"), dict):
            return c
        for k in all_added:
            v.setdefault(k, copy.deepcopy(base[k]))
        for k in ("search", "discarded", "regions"):
            v["overlays"].setdefault(k, base["overlays"][k])
        c["schema_version"] = 3
    if c.get("schema_version") == 3 and isinstance(c.get("vision"), dict):
        v = c["vision"]
        base = defaults()
        missing = set(base) - set(v)
        if set(v) <= set(base) and missing and missing <= set(_M14_VISION_DEFAULTS):
            for k in missing:
                v[k] = copy.deepcopy(base[k])
    return c


def check_roi(roi):
    if not isinstance(roi, list) or len(roi) != 4:
        raise ValueError("ROI: x,y,ancho,alto")
    for n in roi:
        number(n, 0, 1, "ROI")
    if (
        roi[2] <= 0
        or roi[3] <= 0
        or roi[0] + roi[2] > 1.00000001
        or roi[1] + roi[3] > 1.00000001
    ):
        raise ValueError("ROI fuera de imagen")
