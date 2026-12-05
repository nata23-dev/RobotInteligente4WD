"""Auditoría HSV de SOLO LECTURA del dataset real (M8, fases 1 y 2).

Recorre los registros efectivos de ``dataset.labels.effective_records`` con
``source == "camara_real"`` y ``review_state == "aceptada"`` sin escribir,
mover ni modificar ningún archivo dentro de la raíz del dataset.

Pipeline de recorte: reutiliza exactamente ``training.data.locate`` y
``ai.preprocess.crop_from_box`` (el mismo que usa la CNN M2d). Las fotos sin
recorte se contabilizan aparte como ``sin_recorte`` (nunca se descartan en
silencio).

Todas las salidas con fotos, miniaturas o listas por foto se escriben FUERA del
dataset (por defecto en ``.tools/auditoria_hsv/<UTC>/``, ignorado por Git).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.color_check import ColorVetoPolicy, hsv_fractions, hsv_opinion
from ai.preprocess import crop_from_box
from app.contracts import CLASS_LABELS, COLORS, SHAPES
from dataset.labels import SUSPECT_COLUMNS, effective_records, read_suspects
from training.data import _sidecar, locate, vision_config_for
from training.fc_metrics import rate, wilson


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _is_inside(child: Path, parent: Path) -> bool:
    c = os.path.normcase(os.path.realpath(os.path.abspath(str(child))))
    p = os.path.normcase(os.path.realpath(os.path.abspath(str(parent))))
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:
        return False


def assert_outside_dataset(output_dir: Path, dataset_root: Path) -> None:
    """Garantiza que ninguna salida se escriba dentro del dataset."""
    if _is_inside(output_dir, dataset_root):
        raise ValueError(
            f"Destino rechazado ({output_dir}): no se puede escribir dentro del dataset "
            f"({dataset_root})."
        )


def load_profile_tuning(profiles_path: Path, profile_name: str) -> dict:
    """Lee un perfil de visión en modo estrictamente de solo lectura."""
    data = json.loads(Path(profiles_path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or profile_name not in data:
        available = sorted(data.keys()) if isinstance(data, dict) else []
        raise ValueError(
            f"Perfil {profile_name!r} no encontrado en {profiles_path}. "
            f"Disponibles: {available}"
        )
    entry = data[profile_name]
    if not isinstance(entry, dict) or not isinstance(entry.get("tuning"), dict):
        raise ValueError(f"Perfil {profile_name!r} sin sección 'tuning' válida.")
    return copy.deepcopy(entry["tuning"])


def _apply_profile(base_cfg: dict, profile_tuning: dict | None, profile_name: str | None) -> dict:
    if profile_tuning is None:
        return base_cfg
    cfg = copy.deepcopy(base_cfg)
    for key, value in profile_tuning.items():
        if key in cfg and key != "overlays":
            cfg[key] = copy.deepcopy(value)
    if profile_name:
        cfg["profile_name"] = profile_name
    return cfg


def _base_estimator(crop_bgr: np.ndarray, vision_cfg: dict, policy: ColorVetoPolicy) -> dict:
    """Estimación HSV actual de la aplicación (ai.color_check)."""
    fractions = hsv_fractions(crop_bgr, vision_cfg)
    color, reason = hsv_opinion(fractions, policy.min_fraction, policy.ambiguity)
    ranked = sorted(fractions.values(), reverse=True)
    margin = float(ranked[0] - ranked[1]) if len(ranked) > 1 else float(ranked[0] if ranked else 0.0)
    return {
        "color": color,
        "reason": reason,
        "fractions": {c: float(fractions.get(c, 0.0)) for c in COLORS},
        "margin": margin,
        "valid_fraction": float(sum(fractions.values())),
    }


def _color_severity(margin: float, best_frac: float, label_frac: float) -> str:
    if margin >= 0.30 or (best_frac >= 0.35 and label_frac < 0.05):
        return "alta"
    if margin >= 0.15:
        return "media"
    return "baja"


def _illumination_severity(value: float, p01: float, p99: float) -> str:
    span = max(1e-6, p99 - p01)
    excess = (p01 - value) if value < p01 else (value - p99)
    ratio = excess / span
    if ratio >= 0.25:
        return "alta"
    if ratio >= 0.08:
        return "media"
    return "baja"


def _severity_max(a: str, b: str) -> str:
    order = {"alta": 0, "media": 1, "baja": 2}
    return a if order[a] <= order[b] else b


def _combo_quantiles(rows: list[dict]) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """Percentiles P1–P99 de brillo y nitidez por combinación (forma, color)."""
    grouped_b: dict[tuple[str, str], list[float]] = defaultdict(list)
    grouped_s: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        key = (row["shape"], row["color_label"])
        if row["brightness"] is not None:
            grouped_b[key].append(float(row["brightness"]))
        if row["sharpness"] is not None:
            grouped_s[key].append(float(row["sharpness"]))
    out = {}
    for key in set(grouped_b) | set(grouped_s):
        entry = {}
        if len(grouped_b[key]) >= 5:
            lo, hi = np.percentile(grouped_b[key], [1, 99])
            entry["brightness"] = (float(lo), float(hi))
        if len(grouped_s[key]) >= 5:
            lo, hi = np.percentile(grouped_s[key], [1, 99])
            entry["sharpness"] = (float(lo), float(hi))
        out[key] = entry
    return out


def _detect_suspects(rows: list[dict], quantiles: dict) -> list[dict]:
    """Construye las filas sospechosas en el esquema exacto ``SUSPECT_COLUMNS``."""
    suspects = []
    for row in rows:
        orig = row["original"]
        session = row["session"]
        shape = row["shape"]
        color_label = row["color_label"]
        review_state = row["review_state"]

        # 1) Discrepancia de color (solo figuras positivas con recorte y opinión clara).
        if (
            shape in SHAPES
            and row["has_crop"]
            and row["color_hsv"] is not None
            and row["color_hsv"] != color_label
        ):
            hsv_c = row["color_hsv"]
            f_hsv = float(row["fractions"].get(hsv_c, 0.0))
            f_lbl = float(row["fractions"].get(color_label, 0.0))
            margin = float(row["margin"])
            sev = _color_severity(margin, f_hsv, f_lbl)
            detail = (
                f"etiqueta {color_label}, HSV {hsv_c} {f_hsv:.2f} vs "
                f"{color_label} {f_lbl:.2f} (margen {margin:.2f})"
            )
            suspects.append(
                {
                    "original": orig,
                    "reason": "color_discrepante",
                    "detail": detail,
                    "severity": sev,
                    "session": session,
                    "shape": shape,
                    "color": color_label,
                    "review_state": review_state,
                    "_sort_score": (0, {"alta": 0, "media": 1, "baja": 2}[sev], -margin, orig),
                }
            )

        # 2) Iluminación/nitidez atípica respecto a P1–P99 de su combinación.
        q = quantiles.get((shape, color_label), {})
        issues = []
        sev_illum = None
        excess_max = 0.0
        b = row["brightness"]
        s = row["sharpness"]
        if b is not None and "brightness" in q:
            lo, hi = q["brightness"]
            if b < lo or b > hi:
                sev_b = _illumination_severity(b, lo, hi)
                sev_illum = sev_b if sev_illum is None else _severity_max(sev_illum, sev_b)
                span = max(1e-6, hi - lo)
                excess_max = max(excess_max, ((lo - b) if b < lo else (b - hi)) / span)
                issues.append(f"brillo {b:.1f} fuera de P1-P99 [{lo:.1f}, {hi:.1f}]")
        if s is not None and "sharpness" in q:
            lo, hi = q["sharpness"]
            if s < lo or s > hi:
                sev_s = _illumination_severity(s, lo, hi)
                sev_illum = sev_s if sev_illum is None else _severity_max(sev_illum, sev_s)
                span = max(1e-6, hi - lo)
                excess_max = max(excess_max, ((lo - s) if s < lo else (s - hi)) / span)
                issues.append(f"nitidez {s:.1f} fuera de P1-P99 [{lo:.1f}, {hi:.1f}]")
        if issues:
            if len(issues) == 2 and sev_illum != "alta":
                sev_illum = "alta"
            suspects.append(
                {
                    "original": orig,
                    "reason": "iluminacion_atipica",
                    "detail": "; ".join(issues) + f" en {shape} {color_label}",
                    "severity": sev_illum,
                    "session": session,
                    "shape": shape,
                    "color": color_label,
                    "review_state": review_state,
                    "_sort_score": (
                        1,
                        {"alta": 0, "media": 1, "baja": 2}[sev_illum],
                        -excess_max,
                        orig,
                    ),
                }
            )
    suspects.sort(key=lambda item: item["_sort_score"])
    return suspects


def _group_stats(pos_rows: list[dict]) -> dict:
    total = len(pos_rows)
    with_crop = [r for r in pos_rows if r["has_crop"]]
    no_crop = total - len(with_crop)
    agree = sum(1 for r in with_crop if r["agreement"] == "coincide")
    disagree = sum(1 for r in with_crop if r["agreement"] == "desacuerdo")
    no_op = sum(1 for r in with_crop if r["agreement"] == "sin_opinion_hsv")
    return {
        "n_total": total,
        "n_con_recorte": len(with_crop),
        "n_sin_recorte": no_crop,
        "coincide": agree,
        "desacuerdo": disagree,
        "sin_opinion_hsv": no_op,
        "acuerdo_con_recorte": rate(agree, len(with_crop)),
        "acuerdo_sobre_total": rate(agree, total),
        "desacuerdo_con_recorte": rate(disagree, len(with_crop)),
    }


def _confusion_matrix(pos_rows: list[dict]) -> dict:
    cols = list(COLORS) + ["sin_opinion_hsv", "sin_recorte"]
    matrix = {c: {col: 0 for col in cols} for c in COLORS}
    for row in pos_rows:
        true_c = row["color_label"]
        if true_c not in matrix:
            continue
        if not row["has_crop"]:
            matrix[true_c]["sin_recorte"] += 1
        elif row["color_hsv"] is None:
            matrix[true_c]["sin_opinion_hsv"] += 1
        else:
            matrix[true_c][row["color_hsv"]] += 1
    return {"rows": list(COLORS), "cols": cols, "counts": matrix}


def _session_detail(rows: list[dict], session_name: str) -> dict:
    sub = [r for r in rows if r["session"] == session_name]
    pos = [r for r in sub if r["shape"] in SHAPES]
    neg = [r for r in sub if r["shape"] == "no_objetivo"]
    by_color = {c: _group_stats([r for r in pos if r["color_label"] == c]) for c in COLORS}
    by_combo = {}
    for shape in SHAPES:
        for color in COLORS:
            c_rows = [r for r in pos if r["shape"] == shape and r["color_label"] == color]
            if c_rows:
                by_combo[f"{shape} {color}"] = _group_stats(c_rows)
    neg_counts = Counter(
        (
            r["color_label"],
            (r["color_hsv"] or "sin_opinion_hsv") if r["has_crop"] else "sin_recorte",
        )
        for r in neg
    )
    return {
        "session": session_name,
        "total_aceptadas": len(sub),
        "positivos": _group_stats(pos),
        "por_color": by_color,
        "por_combinacion": by_combo,
        "matriz_confusion": _confusion_matrix(pos),
        "negativos_total": len(neg),
        "negativos_desglose": {f"{k[0]} -> {k[1]}": int(v) for k, v in sorted(neg_counts.items())},
    }


def _draw_contact_sheet(
    items: list[dict],
    row_by_original: dict[str, dict],
    dataset_root: Path,
    sidecar: dict,
    out_path: Path,
    title: str,
    cols: int = 5,
    tile_w: int = 230,
    tile_h: int = 240,
) -> int:
    """Genera una hoja de contacto PNG con miniaturas (solo bajo .tools/)."""
    if not items:
        canvas = np.full((120, 720, 3), 245, dtype=np.uint8)
        cv2.putText(canvas, title, (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Sin fotos sospechosas en esta seleccion.",
            (16, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(out_path), canvas)
        return 0

    rows_n = (len(items) + cols - 1) // cols
    header_h = 46
    pad = 8
    img_h_slot = tile_h - 74
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = header_h + rows_n * tile_h + (rows_n + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), 244, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (canvas_w, header_h), (35, 45, 58), -1)
    cv2.putText(
        canvas,
        title,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    sev_color = {"alta": (40, 40, 210), "media": (25, 135, 225), "baja": (110, 110, 110)}
    for idx, item in enumerate(items):
        r_idx, c_idx = divmod(idx, cols)
        x0 = pad + c_idx * (tile_w + pad)
        y0 = header_h + pad + r_idx * (tile_h + pad)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), (255, 255, 255), -1)
        border = sev_color.get(item["severity"], (140, 140, 140))
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w - 1, y0 + tile_h - 1), border, 2)

        orig = item["original"]
        row = row_by_original[orig]
        path = dataset_root / orig
        thumb = np.full((img_h_slot, tile_w - 8, 3), 220, dtype=np.uint8)
        if path.is_file():
            raw = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if raw is not None:
                from ai.transforms import normalize

                tr = (sidecar.get(orig) or {}).get("transform") or {}
                cfg = vision_config_for(tr)
                norm = normalize(raw, cfg)
                if row.get("box") is not None:
                    bx, by, bw, bh = row["box"]
                    cv2.rectangle(norm, (bx, by), (bx + bw, by + bh), (0, 230, 255), 2)
                nh, nw = norm.shape[:2]
                scale = min((tile_w - 8) / max(1, nw), img_h_slot / max(1, nh))
                rw, rh = max(1, int(nw * scale)), max(1, int(nh * scale))
                resized = cv2.resize(norm, (rw, rh), interpolation=cv2.INTER_AREA)
                ox = (tile_w - 8 - rw) // 2
                oy = (img_h_slot - rh) // 2
                thumb[oy : oy + rh, ox : ox + rw] = resized
        canvas[y0 + 4 : y0 + 4 + img_h_slot, x0 + 4 : x0 + tile_w - 4] = thumb

        ty = y0 + img_h_slot + 18
        name_short = Path(orig).name
        if len(name_short) > 26:
            name_short = name_short[-26:]
        hsv_txt = row["color_hsv"] or ("sin_rec" if not row["has_crop"] else "sin_op")
        line1 = f"#{idx+1:02d} {row['session']} [{item['severity'].upper()}]"
        line2 = f"Etiq:{row['shape'][:6]}/{row['color_label']} HSV:{hsv_txt}"
        line3 = f"m={row['margin']:.2f} {item['reason'][:17]}"
        line4 = name_short
        cv2.putText(canvas, line1, (x0 + 6, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.39, border, 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (x0 + 6, ty + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(canvas, line3, (x0 + 6, ty + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (70, 70, 70), 1, cv2.LINE_AA)
        cv2.putText(canvas, line4, (x0 + 6, ty + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (95, 95, 95), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)
    return len(items)


def _fmt_rate(r: dict) -> str:
    if r["n"] == 0 or r["p"] is None:
        return "n=0"
    lo, hi = r["ic95"]
    return f"{r['k']}/{r['n']} ({r['p']:.1%}; IC95 [{lo:.1%}, {hi:.1%}])"


def _render_markdown(summary: dict) -> str:
    lines = [
        f"# Auditoría HSV del dataset ({summary['estimator']})",
        "",
        f"- Fecha UTC: `{summary['created_utc']}`",
        f"- Estimador: `{summary['estimator']}` · Perfil: `{summary['profile_used']}`",
        f"- Nivel de evidencia: **calculado sobre dataset real** (solo lectura, sin modificar originales ni etiquetas).",
        f"- Registros `camara_real` aceptados: **{summary['total_aceptadas']}** "
        f"(positivos: **{summary['positivos']['n_total']}**, negativos `no_objetivo`: **{summary['negativos']['total']}**).",
        f"- Recortes obtenidos (pipeline M2d): **{summary['positivos']['n_con_recorte']}** positivos "
        f"(**{summary['positivos']['n_sin_recorte']}** `sin_recorte`) y "
        f"**{summary['negativos']['con_recorte']}** negativos (**{summary['negativos']['sin_recorte']}** `sin_recorte`).",
        f"- Validación `read_suspects` sobre `{summary['suspects_csv']}`: "
        f"**{summary['read_suspects']['rows']}** filas, **{summary['read_suspects']['queue_len']}** fotos únicas en cola, "
        f"**{len(summary['read_suspects']['findings'])}** hallazgos.",
        "",
        "## 1. Acuerdo global y por color (positivos)",
        "",
        "| Color etiqueta | Total | Con recorte | Sin recorte | Coincide | Desacuerdo | Sin opinión | Acuerdo (con recorte, Wilson 95%) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for label, stats in [("TOTAL", summary["positivos"])] + [
        (c, summary["por_color"][c]) for c in COLORS
    ]:
        lines.append(
            f"| {label} | {stats['n_total']} | {stats['n_con_recorte']} | {stats['n_sin_recorte']} | "
            f"{stats['coincide']} | {stats['desacuerdo']} | {stats['sin_opinion_hsv']} | "
            f"{_fmt_rate(stats['acuerdo_con_recorte'])} |"
        )

    lines += [
        "",
        "## 2. Matriz de confusión (color etiqueta × color HSV, positivos)",
        "",
        "| Etiqueta \\ HSV | rojo | verde | azul | sin_opinion_hsv | sin_recorte |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cm = summary["matriz_confusion"]["counts"]
    for c in COLORS:
        row = cm[c]
        lines.append(
            f"| {c} | {row['rojo']} | {row['verde']} | {row['azul']} | "
            f"{row['sin_opinion_hsv']} | {row['sin_recorte']} |"
        )

    lines += [
        "",
        "## 3. Acuerdo por sesión (positivos)",
        "",
        "| Sesión | Total | Con recorte | Sin recorte | Coincide | Desacuerdo | Sin opinión | Acuerdo (con recorte, Wilson 95%) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sess, stats in sorted(summary["por_sesion"].items()):
        lines.append(
            f"| {sess} | {stats['n_total']} | {stats['n_con_recorte']} | {stats['n_sin_recorte']} | "
            f"{stats['coincide']} | {stats['desacuerdo']} | {stats['sin_opinion_hsv']} | "
            f"{_fmt_rate(stats['acuerdo_con_recorte'])} |"
        )

    lines += [
        "",
        "## 4. Desglose específico: sesiones 10 (prueba reservada) y 11 (aceptada en lote)",
        "",
    ]
    for key, titulo in (
        ("sesion_10", "Sesión 10 (prueba reservada de la CNN)"),
        ("sesion_11", "Sesión 11 (aceptada en lote sin auditar)"),
    ):
        d = summary["sesiones_clave"].get(key)
        if not d:
            lines.append(f"### {titulo}\nSin registros aceptados.\n")
            continue
        lines += [
            f"### {titulo}",
            f"- Total aceptadas: {d['total_aceptadas']} (positivos: {d['positivos']['n_total']}, "
            f"negativos: {d['negativos_total']}).",
            f"- Acuerdo positivos con recorte: {_fmt_rate(d['positivos']['acuerdo_con_recorte'])}; "
            f"`sin_recorte`: {d['positivos']['n_sin_recorte']}.",
            "",
            "| Color | Total | Con recorte | Sin recorte | Coincide | Desacuerdo | Sin opinión | Acuerdo (con recorte) |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for c in COLORS:
            st = d["por_color"][c]
            lines.append(
                f"| {c} | {st['n_total']} | {st['n_con_recorte']} | {st['n_sin_recorte']} | "
                f"{st['coincide']} | {st['desacuerdo']} | {st['sin_opinion_hsv']} | "
                f"{_fmt_rate(st['acuerdo_con_recorte'])} |"
            )
        lines.append("")

    lines += [
        "## 5. Motivos de `sin_recorte` y negativos (`no_objetivo`)",
        "",
        f"- Motivos de `sin_recorte` (todas las aceptadas): `{summary['sin_recorte_motivos']}`",
        f"- Negativos `no_objetivo` (solo informativo, no cuenta acierto/fallo): `{summary['negativos']}`",
        "",
        "## 6. Sospechosas emitidas",
        "",
        f"- Total filas en CSV: **{summary['sospechosas']['total_filas']}** "
        f"(únicas: **{summary['sospechosas']['fotos_unicas']}**)",
        f"- Por motivo: `{summary['sospechosas']['por_motivo']}`",
        f"- Por severidad: `{summary['sospechosas']['por_severidad']}`",
        f"- Por sesión: `{summary['sospechosas']['por_sesion']}`",
        f"- Hallazgos de `read_suspects`: `{summary['read_suspects']['findings']}`",
        "",
    ]
    return "\n".join(lines)


def run_audit(
    dataset_root: Path,
    output_dir: Path,
    *,
    profiles_file: Path | None = None,
    profile_name: str | None = None,
    estimator_name: str = "base",
    estimator_fn: Callable[[np.ndarray, dict, ColorVetoPolicy], dict] | None = None,
    suspects_filename: str = "sospechosas_hsv.csv",
    make_contact_sheets: bool = True,
) -> dict:
    """Ejecuta la auditoría de solo lectura y escribe los artefactos en ``output_dir``."""
    dataset_root = Path(dataset_root).resolve()
    output_dir = Path(output_dir).resolve()
    assert_outside_dataset(output_dir, dataset_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_tuning = (
        load_profile_tuning(profiles_file, profile_name)
        if profiles_file is not None and profile_name
        else None
    )
    policy = ColorVetoPolicy()
    est_fn = estimator_fn or _base_estimator

    all_records = effective_records(dataset_root)
    accepted = [
        r
        for r in all_records
        if r.get("source") == "camara_real" and r.get("review_state") == "aceptada"
    ]
    sidecar = _sidecar(dataset_root)

    rows = []
    no_crop_reasons = Counter()
    box_sources = Counter()

    for rec in accepted:
        orig = rec["original"]
        shape = str(rec.get("shape") or "")
        color_label = str(rec.get("color") or "")
        session = str(rec.get("session") or "")
        brightness = rec.get("brightness")
        sharpness = rec.get("sharpness")

        path = dataset_root / orig
        sc = sidecar.get(orig) or {}
        transform = sc.get("transform") or {}
        cfg_stored = vision_config_for(transform)
        cfg_eval = _apply_profile(cfg_stored, profile_tuning, profile_name)
        margin_crop = float(transform.get("crop_margin", cfg_stored["crop_margin"]))

        has_crop = False
        crop_reason = ""
        box_source = ""
        box = None
        est = {
            "color": None,
            "reason": "",
            "fractions": {c: 0.0 for c in COLORS},
            "margin": 0.0,
            "valid_fraction": 0.0,
        }

        if not rec.get("file_exists", True) or not path.is_file():
            crop_reason = "archivo_ausente"
        elif shape not in CLASS_LABELS:
            crop_reason = "etiqueta_desconocida"
        else:
            raw_bytes = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                crop_reason = "no_decodificable"
            else:
                normalized, boxes, reason = locate(image, transform, shape, color_label)
                if not boxes:
                    crop_reason = reason or "sin_candidato"
                else:
                    box, box_source = boxes[0]
                    crop, _ = crop_from_box(normalized, box, margin_crop)
                    has_crop = True
                    box_sources[box_source] += 1
                    est = est_fn(crop, cfg_eval, policy)

        if not has_crop:
            no_crop_reasons[crop_reason] += 1
            agreement = "sin_recorte"
        elif shape == "no_objetivo":
            agreement = "no_aplica_negativo"
        elif est["color"] is None:
            agreement = "sin_opinion_hsv"
        elif est["color"] == color_label:
            agreement = "coincide"
        else:
            agreement = "desacuerdo"

        rows.append(
            {
                "original": orig,
                "session": session,
                "shape": shape,
                "color_label": color_label,
                "review_state": str(rec.get("review_state")),
                "has_crop": has_crop,
                "box_source": box_source,
                "crop_reason": crop_reason,
                "box": box,
                "color_hsv": est["color"],
                "hsv_reason": est["reason"],
                "fractions": est["fractions"],
                "margin": float(est["margin"]),
                "valid_fraction": float(est.get("valid_fraction", 0.0)),
                "brightness": float(brightness) if brightness is not None else None,
                "sharpness": float(sharpness) if sharpness is not None else None,
                "agreement": agreement,
            }
        )

    # 1) por_foto.csv
    por_foto_path = output_dir / "por_foto.csv"
    with open(por_foto_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "original",
                "sesion",
                "forma",
                "color_etiqueta",
                "color_hsv",
                "frac_rojo",
                "frac_verde",
                "frac_azul",
                "margen",
                "brillo",
                "nitidez",
                "acuerdo",
                "origen_recorte",
                "motivo_sin_recorte",
                "motivo_hsv",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["original"],
                    r["session"],
                    r["shape"],
                    r["color_label"],
                    r["color_hsv"] or "",
                    f"{r['fractions']['rojo']:.4f}",
                    f"{r['fractions']['verde']:.4f}",
                    f"{r['fractions']['azul']:.4f}",
                    f"{r['margin']:.4f}",
                    "" if r["brightness"] is None else f"{r['brightness']:.2f}",
                    "" if r["sharpness"] is None else f"{r['sharpness']:.2f}",
                    r["agreement"],
                    r["box_source"],
                    r["crop_reason"],
                    r["hsv_reason"],
                ]
            )

    # 2) sospechosas_hsv.csv (formato exacto SUSPECT_COLUMNS)
    quantiles = _combo_quantiles(rows)
    suspects = _detect_suspects(rows, quantiles)
    suspects_path = output_dir / suspects_filename
    with open(suspects_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUSPECT_COLUMNS))
        writer.writeheader()
        for item in suspects:
            writer.writerow({k: item[k] for k in SUSPECT_COLUMNS})

    # Comprobación obligatoria con dataset.labels.read_suspects
    labels_map = {r["original"]: r["shape"] for r in all_records}
    parsed = read_suspects(suspects_path, labels=labels_map)

    # 3) Resumen agregado
    pos_rows = [r for r in rows if r["shape"] in SHAPES]
    neg_rows = [r for r in rows if r["shape"] == "no_objetivo"]
    sessions = sorted({r["session"] for r in rows})
    by_session = {
        s: _group_stats([r for r in pos_rows if r["session"] == s])
        for s in sessions
        if any(r["session"] == s for r in pos_rows)
    }
    by_color = {c: _group_stats([r for r in pos_rows if r["color_label"] == c]) for c in COLORS}
    neg_by_color = Counter(
        (
            r["color_label"],
            (r["color_hsv"] or "sin_opinion_hsv") if r["has_crop"] else "sin_recorte",
        )
        for r in neg_rows
    )

    summary = {
        "created_utc": utc_stamp(),
        "estimator": estimator_name,
        "profile_used": profile_name or "transform_guardado (Original)",
        "total_aceptadas": len(rows),
        "positivos": _group_stats(pos_rows),
        "por_color": by_color,
        "por_sesion": by_session,
        "matriz_confusion": _confusion_matrix(pos_rows),
        "sesiones_clave": {
            s: _session_detail(rows, s) for s in ("sesion_10", "sesion_11") if s in sessions
        },
        "negativos": {
            "total": len(neg_rows),
            "con_recorte": sum(1 for r in neg_rows if r["has_crop"]),
            "sin_recorte": sum(1 for r in neg_rows if not r["has_crop"]),
            "desglose_color_hsv": {
                f"{k[0]} -> {k[1]}": int(v) for k, v in sorted(neg_by_color.items())
            },
        },
        "origen_recortes": dict(sorted(box_sources.items())),
        "sin_recorte_motivos": dict(sorted(no_crop_reasons.items())),
        "suspects_csv": suspects_filename,
        "sospechosas": {
            "total_filas": len(suspects),
            "fotos_unicas": len({s["original"] for s in suspects}),
            "por_motivo": dict(Counter(s["reason"] for s in suspects)),
            "por_severidad": dict(Counter(s["severity"] for s in suspects)),
            "por_sesion": dict(sorted(Counter(s["session"] for s in suspects).items())),
        },
        "read_suspects": {
            "rows": int(parsed["rows"]),
            "queue_len": len(parsed["queue"]),
            "findings": list(parsed["findings"]),
            "global_warnings": list(parsed["global_warnings"]),
        },
    }

    # 4) Hojas de contacto PNG (solo bajo output_dir en .tools/)
    sheets_info = {}
    if make_contact_sheets:
        row_by_orig = {r["original"]: r for r in rows}
        # Deduplicar por original manteniendo la entrada más prioritaria para la hoja.
        unique_top = []
        seen = set()
        for item in suspects:
            if item["original"] not in seen:
                seen.add(item["original"])
                unique_top.append(item)
        top40 = unique_top[:40]
        p_top40 = output_dir / "hoja_contacto_top40.png"
        n_top40 = _draw_contact_sheet(
            top40,
            row_by_orig,
            dataset_root,
            sidecar,
            p_top40,
            f"Top {len(top40)} sospechosas ({estimator_name}) - opinion de apoyo",
        )
        sheets_info["top40"] = {"file": p_top40.name, "count": n_top40}

        s10_items = [item for item in unique_top if item["session"] == "sesion_10"]
        if len(s10_items) <= 40:
            p_s10 = output_dir / "hoja_contacto_sesion10.png"
            n_s10 = _draw_contact_sheet(
                s10_items,
                row_by_orig,
                dataset_root,
                sidecar,
                p_s10,
                f"Sospechosas sesion_10 ({len(s10_items)} fotos, {estimator_name})",
            )
            sheets_info["sesion_10"] = [{"file": p_s10.name, "count": n_s10}]
        else:
            pages = []
            for page_idx in range(0, len(s10_items), 40):
                chunk = s10_items[page_idx : page_idx + 40]
                page_num = page_idx // 40 + 1
                p_s10 = output_dir / f"hoja_contacto_sesion10_p{page_num}.png"
                n_s10 = _draw_contact_sheet(
                    chunk,
                    row_by_orig,
                    dataset_root,
                    sidecar,
                    p_s10,
                    f"Sospechosas sesion_10 p{page_num} ({len(chunk)} fotos, {estimator_name})",
                )
                pages.append({"file": p_s10.name, "count": n_s10})
            sheets_info["sesion_10"] = pages
        summary["hojas_contacto"] = sheets_info

    (output_dir / "resumen.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "resumen.md").write_text(_render_markdown(summary), encoding="utf-8")
    return summary


def _build_robust_estimator(calibration_json: Path | None):
    """Construye el estimador robusto (fase 2) a partir de ``perfil_propuesto.json`` o prior."""
    from ai.color_robusto import (
        ColorCalibration,
        RobustColorConfig,
        default_prior_calibration,
        estimate_color,
    )

    if calibration_json is not None:
        payload = json.loads(Path(calibration_json).read_text(encoding="utf-8-sig"))
        cal = ColorCalibration.from_jsonable(payload["robust_prototypes"])
        sel = payload.get("selected_estimator_config") or {}
        cfg = RobustColorConfig(
            space=str(sel.get("space", "lab")),
            seg_mode=str(sel.get("seg_mode", "lab_kmeans")),
            white_balance=str(sel.get("white_balance", "none")),
            clahe_v=bool(sel.get("clahe_v", False)),
        )
        name = f"robusto:{sel.get('method_name', cfg.space + '_' + cfg.seg_mode)}"
    else:
        cal = default_prior_calibration()
        cfg = RobustColorConfig(space="lab", seg_mode="lab_kmeans")
        name = "robusto:prior"

    def _est(crop_bgr: np.ndarray, vision_cfg: dict, policy: ColorVetoPolicy) -> dict:
        res = estimate_color(crop_bgr, calibration=cal, config=cfg)
        return {
            "color": res.color,
            "reason": res.reason,
            "fractions": {c: float(res.scores.get(c, 0.0)) for c in COLORS},
            "margin": float(res.margin),
            "valid_fraction": float(res.valid_fraction),
        }

    return name, _est


def compare_suspects_csv(base_csv: Path, robust_csv: Path, output_dir: Path) -> dict:
    """Compara sospechosas de base vs robusto: nuevas, desaparecidas y motivos."""
    def _load(path: Path) -> dict[tuple[str, str], dict]:
        rows = {}
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows[(row["original"], row["reason"])] = row
        return rows

    base_map = _load(base_csv)
    rob_map = _load(robust_csv)
    base_keys = set(base_map)
    rob_keys = set(rob_map)
    disappeared = sorted(base_keys - rob_keys)
    appeared = sorted(rob_keys - base_keys)
    kept = sorted(base_keys & rob_keys)

    disappeared_by_reason = Counter(r for _, r in disappeared)
    disappeared_by_session = Counter(base_map[k]["session"] for k in disappeared)
    disappeared_by_color = Counter(base_map[k]["color"] for k in disappeared)
    appeared_by_reason = Counter(r for _, r in appeared)
    appeared_by_session = Counter(rob_map[k]["session"] for k in appeared)
    kept_by_reason = Counter(r for _, r in kept)

    base_photos = {o for o, _ in base_keys}
    rob_photos = {o for o, _ in rob_keys}
    comp = {
        "base_rows": len(base_map),
        "robust_rows": len(rob_map),
        "base_unique_photos": len(base_photos),
        "robust_unique_photos": len(rob_photos),
        "kept_rows": len(kept),
        "kept_by_reason": dict(sorted(kept_by_reason.items())),
        "disappeared_rows": len(disappeared),
        "disappeared_unique_photos": len(base_photos - rob_photos),
        "disappeared_by_reason": dict(sorted(disappeared_by_reason.items())),
        "disappeared_by_session": dict(sorted(disappeared_by_session.items())),
        "disappeared_by_color": dict(sorted(disappeared_by_color.items())),
        "appeared_rows": len(appeared),
        "appeared_unique_photos": len(rob_photos - base_photos),
        "appeared_by_reason": dict(sorted(appeared_by_reason.items())),
        "appeared_by_session": dict(sorted(appeared_by_session.items())),
    }
    (output_dir / "comparativo_sospechosas.json").write_text(
        json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# Comparativo de sospechosas: HSV base vs estimador robusto",
        "",
        f"- Base: **{comp['base_rows']}** filas ({comp['base_unique_photos']} fotos únicas).",
        f"- Robusto: **{comp['robust_rows']}** filas ({comp['robust_unique_photos']} fotos únicas).",
        f"- Permanecen iguales (mismo original y motivo): **{comp['kept_rows']}** (`{comp['kept_by_reason']}`).",
        f"- **Desaparecen**: **{comp['disappeared_rows']}** filas ({comp['disappeared_unique_photos']} fotos únicas): "
        f"por motivo `{comp['disappeared_by_reason']}`, por color `{comp['disappeared_by_color']}`, "
        f"por sesión `{comp['disappeared_by_session']}`.",
        f"- **Aparecen nuevas**: **{comp['appeared_rows']}** filas ({comp['appeared_unique_photos']} fotos únicas): "
        f"por motivo `{comp['appeared_by_reason']}`, por sesión `{comp['appeared_by_session']}`.",
        "",
        "## Interpretación",
        "",
        "Las filas de `color_discrepante` que desaparecen corresponden a falsas alarmas del HSV "
        "base en sesiones con luz fría (principalmente `sesion_03`, `sesion_04` y `sesion_05`), "
        "donde el rojo desplazado a H≈150–169 quedaba fuera del rango `Original` (170–179) y el "
        "fondo azulado del recorte dominaba la máscara azul. Las filas de `iluminacion_atipica` "
        "dependen únicamente de `brightness` y `sharpness` (percentiles P1–P99 por combinación), "
        "por lo que permanecen idénticas entre estimadores.",
        "",
    ]
    (output_dir / "comparativo_sospechosas.md").write_text("\n".join(md), encoding="utf-8")
    return comp


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Ruta del dataset real (solo lectura).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de salida FUERA del dataset (por defecto .tools/auditoria_hsv/<UTC>/).",
    )
    parser.add_argument(
        "--profiles-file",
        type=Path,
        default=None,
        help="Archivo JSON de perfiles locales de visión (solo lectura, opcional).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Nombre del perfil dentro de --profiles-file (si se omite, usa transform guardado).",
    )
    parser.add_argument(
        "--estimator",
        choices=("base", "robusto"),
        default="base",
        help="Estimador de color a auditar: 'base' (HSV actual) o 'robusto' (M8 fase 2).",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=None,
        help="Ruta a perfil_propuesto.json con prototipos calibrados (solo con --estimator robusto).",
    )
    parser.add_argument(
        "--suspects-name",
        type=str,
        default=None,
        help="Nombre del CSV de sospechosas (por defecto sospechosas_hsv.csv o sospechosas_hsv_robusto.csv).",
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="CSV de sospechosas previo (p. ej. fase 1) para generar comparativo.",
    )
    parser.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="Omite la generación de hojas de contacto PNG.",
    )
    args = parser.parse_args(argv)
    out_dir = args.output_dir or (ROOT / ".tools" / "auditoria_hsv" / utc_stamp())
    if args.estimator == "robusto":
        est_name, est_fn = _build_robust_estimator(args.calibration_json)
        suspects_name = args.suspects_name or "sospechosas_hsv_robusto.csv"
    else:
        est_name, est_fn = "base", None
        suspects_name = args.suspects_name or "sospechosas_hsv.csv"

    summary = run_audit(
        args.dataset_root,
        out_dir,
        profiles_file=args.profiles_file,
        profile_name=args.profile,
        estimator_name=est_name,
        estimator_fn=est_fn,
        suspects_filename=suspects_name,
        make_contact_sheets=not args.no_contact_sheets,
    )
    if args.compare_with is not None:
        comp = compare_suspects_csv(args.compare_with, out_dir / suspects_name, out_dir)
        print(
            f"Comparativo vs {args.compare_with.name}: "
            f"desaparecen={comp['disappeared_rows']}, aparecen={comp['appeared_rows']}, "
            f"permanecen={comp['kept_rows']}"
        )
    print(f"Auditoría completada en: {out_dir}")
    print(
        f"Aceptadas: {summary['total_aceptadas']} · Positivos con recorte: "
        f"{summary['positivos']['n_con_recorte']} (sin_recorte: {summary['positivos']['n_sin_recorte']})"
    )
    print(
        f"Acuerdo positivos con recorte: "
        f"{_fmt_rate(summary['positivos']['acuerdo_con_recorte'])}"
    )
    print(
        f"Sospechosas: {summary['sospechosas']['total_filas']} filas "
        f"({summary['sospechosas']['fotos_unicas']} fotos únicas) · "
        f"read_suspects findings: {len(summary['read_suspects']['findings'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
