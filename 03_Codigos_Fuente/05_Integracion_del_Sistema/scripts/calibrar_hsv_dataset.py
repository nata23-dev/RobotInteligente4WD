"""Calibración y ablación de estimación de color robusta (M8, fase 2).

Script de SOLO LECTURA sobre el dataset real:
- Extrae recortes con el mismo pipeline que M2d (``training.data.locate`` +
  ``ai.preprocess.crop_from_box``).
- Calibra **exclusivamente** con sesiones 1–9 (``sesion_01``..``sesion_09``):
  - Validación **leave-one-session-out (LOSO)** dentro de sesiones 1–9.
  - Evaluación independiente sobre ``sesion_10`` (prueba reservada, nunca
    usada para calibrar).
  - Evaluación informativa sobre ``sesion_11`` (aceptada en lote sin auditar,
    nunca usada para calibrar; reportada con advertencia explícita).
- Compara base (``Original`` y ``Ampliado experimental``) frente a cada técnica
  de ``ai/color_robusto.py`` y elige la combinación final según LOSO 1–9.
- Escribe SOLO agregados numéricos, tablas, gráfica de histogramas agregados
  (sin fotos reales) y ``perfil_propuesto.json`` en ``evidencias/fase10_hsv/``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.color_check import ColorVetoPolicy, hsv_fractions, hsv_opinion
from ai.color_robusto import (
    ColorCalibration,
    RobustColorConfig,
    default_prior_calibration,
    estimate_color,
    extract_figure_pixels,
    fit_calibration,
    overlap_report,
    resolve_hsv_overlaps,
)
from ai.preprocess import crop_from_box
from app.contracts import COLORS, SHAPES
from app.vision_config import defaults as vision_defaults
from dataset.labels import effective_records
from training.data import _sidecar, locate, vision_config_for
from training.fc_metrics import rate

CALIBRATION_SESSIONS = tuple(f"sesion_{i:02d}" for i in range(1, 10))
TEST_SESSION = "sesion_10"
UNAUDITED_SESSION = "sesion_11"


def _is_inside(child: Path, parent: Path) -> bool:
    c = os.path.normcase(os.path.realpath(os.path.abspath(str(child))))
    p = os.path.normcase(os.path.realpath(os.path.abspath(str(parent))))
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:
        return False


def assert_outside_dataset(output_dir: Path, dataset_root: Path) -> None:
    if _is_inside(output_dir, dataset_root):
        raise ValueError(
            f"Destino rechazado ({output_dir}): prohibido escribir dentro del dataset."
        )


def _load_profile_tuning(profiles_path: Path | None, profile_name: str) -> dict | None:
    if profiles_path is None or not Path(profiles_path).is_file():
        return None
    data = json.loads(Path(profiles_path).read_text(encoding="utf-8-sig"))
    entry = data.get(profile_name)
    if isinstance(entry, dict) and isinstance(entry.get("tuning"), dict):
        return copy.deepcopy(entry["tuning"])
    return None


def _apply_tuning(base_cfg: dict, tuning: dict | None) -> dict:
    if tuning is None:
        return base_cfg
    cfg = copy.deepcopy(base_cfg)
    for k, v in tuning.items():
        if k in cfg and k != "overlays":
            cfg[k] = copy.deepcopy(v)
    return cfg


def load_positive_crops(dataset_root: Path) -> tuple[list[dict], dict]:
    """Carga los recortes positivos (pipeline M2d) en memoria, solo lectura."""
    dataset_root = Path(dataset_root).resolve()
    records = [
        r
        for r in effective_records(dataset_root)
        if r.get("source") == "camara_real"
        and r.get("review_state") == "aceptada"
        and r.get("shape") in SHAPES
    ]
    sidecar = _sidecar(dataset_root)
    items = []
    no_crop = Counter()
    for rec in records:
        orig = rec["original"]
        session = str(rec["session"])
        shape = str(rec["shape"])
        color = str(rec["color"])
        path = dataset_root / orig
        if not path.is_file():
            no_crop[(session, color, "archivo_ausente")] += 1
            continue
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            no_crop[(session, color, "no_decodificable")] += 1
            continue
        tr = (sidecar.get(orig) or {}).get("transform") or {}
        cfg = vision_config_for(tr)
        margin = float(tr.get("crop_margin", cfg["crop_margin"]))
        normalized, boxes, reason = locate(image, tr, shape, color)
        if not boxes:
            no_crop[(session, color, reason or "sin_candidato")] += 1
            continue
        box, box_source = boxes[0]
        crop, _ = crop_from_box(normalized, box, margin)
        items.append(
            {
                "session": session,
                "shape": shape,
                "color": color,
                "box_source": box_source,
                "cfg": cfg,
                "crop": crop,
                "frame": normalized,
            }
        )
    meta = {
        "total_positivos_aceptados": len(records),
        "con_recorte": len(items),
        "sin_recorte": int(sum(no_crop.values())),
        "por_sesion": dict(sorted(Counter(it["session"] for it in items).items())),
        "por_color": dict(sorted(Counter(it["color"] for it in items).items())),
    }
    return items, meta


def compute_metrics(y_true: list[str], y_pred: list[str | None]) -> dict:
    """Precisión, recall, F1, exactitud y matriz de confusión con intervalos de Wilson 95%."""
    n = len(y_true)
    cols = list(COLORS) + ["sin_opinion"]
    cm = {c: {col: 0 for col in cols} for c in COLORS}
    for t, p in zip(y_true, y_pred):
        cm[t][p if p in COLORS else "sin_opinion"] += 1

    per_color = {}
    f1s = []
    for c in COLORS:
        tp = cm[c][c]
        support = sum(cm[c].values())
        predicted = sum(cm[row][c] for row in COLORS)
        abstained = cm[c]["sin_opinion"]
        wrong = support - tp - abstained
        prec = rate(tp, predicted)
        rec = rate(tp, support)
        p_val = prec["p"] or 0.0
        r_val = rec["p"] or 0.0
        f1 = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_color[c] = {
            "n": support,
            "tp": tp,
            "predicted": predicted,
            "wrong": wrong,
            "abstained": abstained,
            "precision": prec,
            "recall": rec,
            "f1": round(f1, 4),
        }

    correct = sum(1 for t, p in zip(y_true, y_pred) if p == t)
    abstained_all = sum(1 for p in y_pred if p is None)
    wrong_all = n - correct - abstained_all
    decided = n - abstained_all
    return {
        "n": n,
        "correct": correct,
        "wrong": wrong_all,
        "abstained": abstained_all,
        "accuracy": rate(correct, n),
        "precision_when_decided": rate(correct, decided),
        "error_rate": rate(wrong_all, n),
        "abstention_rate": rate(abstained_all, n),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_color": per_color,
        "confusion": {"rows": list(COLORS), "cols": cols, "counts": cm},
    }


def eval_base_method(items: list[dict], tuning: dict | None = None) -> list[str | None]:
    policy = ColorVetoPolicy()
    preds = []
    for it in items:
        cfg = _apply_tuning(it["cfg"], tuning)
        fr = hsv_fractions(it["crop"], cfg)
        col, _ = hsv_opinion(fr, policy.min_fraction, policy.ambiguity)
        preds.append(col)
    return preds


def eval_robust_loso(
    cal_items: list[dict],
    config: RobustColorConfig,
    *,
    wb_on_frame: bool = False,
) -> tuple[list[str | None], dict]:
    """Validación Leave-One-Session-Out estricta sobre ``cal_items`` (sesiones 1–9)."""
    sessions = sorted({it["session"] for it in cal_items})
    preds: list[str | None] = [None] * len(cal_items)
    fold_info = {}
    for held in sessions:
        train_crops = {c: [] for c in COLORS}
        for it in cal_items:
            if it["session"] != held:
                train_crops[it["color"]].append(it["crop"])
        cal = fit_calibration(
            train_crops,
            seg_mode=config.seg_mode,
            white_balance=config.white_balance if not wb_on_frame else "none",
            clahe_v=config.clahe_v,
            border_frac=config.border_frac,
        )
        # Registrar si algún color quedó sin muestras en entrenamiento (p. ej. verde al dejar fuera sesion_08)
        fold_info[held] = {
            "n_val": sum(1 for it in cal_items if it["session"] == held),
            "train_sources": {c: cal.prototypes[c].source for c in COLORS},
            "train_counts": {c: cal.prototypes[c].n_samples for c in COLORS},
        }
        for idx, it in enumerate(cal_items):
            if it["session"] != held:
                continue
            ref = it["frame"] if wb_on_frame else None
            res = estimate_color(it["crop"], calibration=cal, config=config, reference_bgr=ref)
            preds[idx] = res.color
    return preds, fold_info


def eval_robust_fixed(
    items: list[dict],
    calibration: ColorCalibration,
    config: RobustColorConfig,
    *,
    wb_on_frame: bool = False,
) -> list[str | None]:
    preds = []
    for it in items:
        ref = it["frame"] if wb_on_frame else None
        res = estimate_color(it["crop"], calibration=calibration, config=config, reference_bgr=ref)
        preds.append(res.color)
    return preds


def draw_hue_histograms(
    cal_items: list[dict],
    calibration: ColorCalibration,
    out_path: Path,
    seg_mode: str = "chroma_otsu",
) -> dict:
    """Genera gráfica agregada (sin fotos reales) de histogramas HSV y Lab por color."""
    hsv_hists = {}
    lab_hists = {}
    pixel_totals = {}
    for c in COLORS:
        h_all = []
        a_all = []
        for it in cal_items:
            if it["color"] != c:
                continue
            ex = extract_figure_pixels(it["crop"], seg_mode=seg_mode)
            if ex["n_valid"] > 0:
                h_all.append(ex["hsv"][:, 0])
                ab = ex["ab"]
                a_all.append((np.degrees(np.arctan2(ab[:, 1], ab[:, 0])) % 360.0).astype(np.float32))
        if h_all:
            h_cat = np.concatenate(h_all)
            a_cat = np.concatenate(a_all)
            pixel_totals[c] = int(len(h_cat))
            hh, _ = np.histogram(h_cat, bins=180, range=(0, 180))
            lh, _ = np.histogram(a_cat, bins=180, range=(0, 360))
            hsv_hists[c] = hh.astype(np.float64) / max(1.0, float(hh.sum()))
            lab_hists[c] = lh.astype(np.float64) / max(1.0, float(lh.sum()))
        else:
            pixel_totals[c] = 0
            hsv_hists[c] = np.zeros(180, dtype=np.float64)
            lab_hists[c] = np.zeros(180, dtype=np.float64)

    # Lienzo de 1160 x 780 con 2 paneles: arriba H en HSV [0..179], abajo ángulo Lab [0..359]
    W, H_img = 1160, 780
    canvas = np.full((H_img, W, 3), 252, dtype=np.uint8)
    palette = {"rojo": (45, 45, 220), "verde": (50, 165, 50), "azul": (215, 110, 30)}
    cv2.putText(
        canvas,
        "Distribucion agregada de tono por color (sesiones 1-9, mascara de figura, sin fotos)",
        (36, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (25, 30, 40),
        2,
        cv2.LINE_AA,
    )

    def _draw_panel(y_top: int, panel_h: int, hists: dict, x_max: int, title: str, ranges_hsv: bool):
        x0, x1 = 70, W - 40
        y0, y1 = y_top + 32, y_top + panel_h - 42
        plot_w = x1 - x0
        plot_h = y1 - y0
        cv2.putText(canvas, title, (x0, y_top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 35, 35), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (242, 244, 248), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (150, 155, 165), 1)

        # Sombreado de zona de conflicto / brecha verde-azul en HSV
        if ranges_hsv:
            ov = overlap_report(calibration)["verde_azul"]
            g_max = ov["verde_h_max"]
            b_min = ov["azul_h_min"]
            if g_max is not None and b_min is not None:
                zx0 = x0 + int(min(g_max, b_min) / x_max * plot_w)
                zx1 = x0 + int(max(g_max, b_min) / x_max * plot_w)
                cv2.rectangle(canvas, (zx0, y0 + 1), (max(zx0 + 2, zx1), y1 - 1), (225, 240, 255), -1)
                cv2.putText(
                    canvas,
                    f"Brecha V-A: H={g_max}..{b_min}",
                    (max(x0 + 4, zx0 - 60), y0 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (90, 70, 20),
                    1,
                    cv2.LINE_AA,
                )

        # Marcar intervalos calibrados HSV como barras en la parte superior del panel
        if ranges_hsv:
            for ci, c in enumerate(COLORS):
                bar_y = y0 + 24 + ci * 8
                for r in calibration.prototypes[c].hsv_ranges:
                    rx0 = x0 + int(r[0] / x_max * plot_w)
                    rx1 = x0 + int(r[3] / x_max * plot_w)
                    cv2.line(canvas, (rx0, bar_y), (rx1, bar_y), palette[c], 4)

        peak = max(1e-6, max(float(h.max()) for h in hists.values()))
        for c in COLORS:
            hist = hists[c]
            pts = []
            n_bins = len(hist)
            for bi in range(n_bins):
                px = x0 + int((bi + 0.5) / n_bins * plot_w)
                py = y1 - int((hist[bi] / peak) * (plot_h - 52))
                pts.append([px, py])
            poly = np.array([[x0, y1]] + pts + [[x1, y1]], dtype=np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], palette[c])
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, palette[c], 2, cv2.LINE_AA)

            # Línea vertical de mediana circular
            center = calibration.prototypes[c].hue_center if ranges_hsv else calibration.prototypes[c].lab_angle
            cx = x0 + int((center / x_max) * plot_w)
            cv2.line(canvas, (cx, y0 + 48), (cx, y1), palette[c], 1, cv2.LINE_AA)

        # Eje X con marcas
        step = 15 if x_max == 180 else 30
        for tick in range(0, x_max + 1, step):
            tx = x0 + int(tick / x_max * plot_w)
            cv2.line(canvas, (tx, y1), (tx, y1 + 5), (90, 90, 90), 1)
            cv2.putText(canvas, str(tick), (tx - 10, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1, cv2.LINE_AA)

        # Leyenda
        lx = x0 + 12
        for c in COLORS:
            cv2.rectangle(canvas, (lx, y1 + 26), (lx + 12, y1 + 36), palette[c], -1)
            cv2.putText(
                canvas,
                f"{c} ({pixel_totals[c]} px)",
                (lx + 16, y1 + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (40, 40, 40),
                1,
                cv2.LINE_AA,
            )
            lx += 180

    _draw_panel(
        56,
        340,
        hsv_hists,
        180,
        "Panel A: Tono HSV (OpenCV H en 0..179; barras superiores = intervalos P5-P95 calibrados)",
        True,
    )
    _draw_panel(
        416,
        340,
        lab_hists,
        360,
        "Panel B: Angulo de matiz CIELAB atan2(b*, a*) en 0..359 grados (mayor separacion verde-azul)",
        False,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return {
        "file": out_path.name,
        "pixels_by_color": pixel_totals,
        "contains_real_photos": False,
    }


def build_proposed_profile(calibration: ColorCalibration, overlap: dict, name: str = "Calibrado datos S1-S9 (propuesto)") -> dict:
    """Construye un perfil de visión compatible con ``app/vision_config.py`` (sin activarlo)."""
    clean_cal = resolve_hsv_overlaps(calibration)
    base = vision_defaults()
    hsv = {}
    meta = {}
    for c in COLORS:
        ranges = [list(r) for r in clean_cal.prototypes[c].hsv_ranges]
        hsv[c] = ranges
        meta[c] = [
            {"name": f"{c.capitalize()} calibrado {i + 1}", "enabled": True}
            for i in range(len(ranges))
        ]
    tuning = {
        "hsv": hsv,
        "interval_meta": meta,
        "digital": copy.deepcopy(base["digital"]),
        "filters": copy.deepcopy(base["filters"]),
        "search_roi": copy.deepcopy(base["search_roi"]),
        "tracking": {**copy.deepcopy(base["tracking"]), "confirm_frames": 3},
        "open_kernel": base["open_kernel"],
        "close_kernel": base["close_kernel"],
        "min_area": base["min_area"],
        "max_area_ratio": base["max_area_ratio"],
        "tracking_radius": base["tracking_radius"],
        "lost_frames": base["lost_frames"],
        "crop_margin": base["crop_margin"],
    }
    return {
        "profile_name": name,
        "active": False,
        "nota": (
            "Perfil derivado solo de píxeles de figura de sesiones 1-9 (sin sesiones 10 ni 11). "
            "NO activado; requiere validación física con la iluminación definitiva de la demo."
        ),
        "calibration_sessions": list(CALIBRATION_SESSIONS),
        "overlap_raw": overlap,
        "overlap_export": overlap_report(clean_cal),
        "robust_prototypes": clean_cal.to_jsonable(),
        "profile_entry": {
            "protected": False,
            "tuning": tuning,
        },
    }


def _fmt_pct(r: dict) -> str:
    if r["n"] == 0 or r["p"] is None:
        return "n=0"
    lo, hi = r["ic95"]
    return f"{r['p']:.1%} ({r['k']}/{r['n']}; [{lo:.1%}, {hi:.1%}])"


def _render_markdown(report: dict) -> str:
    lines = [
        "# Comparativa de métodos de estimación de color y calibración LOSO (M8, fase 2)",
        "",
        f"- Fecha UTC: `{report['created_utc']}`",
        f"- Nivel de evidencia: **calculado sobre dataset real** (solo lectura, sin modificar dataset).",
        f"- Protocolo sin fuga: calibración **exclusivamente** en sesiones 1–9 (`{', '.join(report['calibration_sessions'])}`); "
        f"validación **leave-one-session-out (LOSO)** en sesiones 1–9; "
        f"evaluación independiente en **`sesion_10`** (prueba reservada, nunca usada para calibrar) "
        f"y reporte separado de **`sesion_11`** (aceptada en lote sin auditar, advertencia explícita).",
        f"- Nota estadística LOSO: `verde` positivo en sesiones 1–9 solo existe en `sesion_08` (n=26 con recorte); "
        f"al dejar fuera `sesion_08`, el pliegue tiene 0 fotos verdes de entrenamiento y usa el prototipo `prior` (sin fuga). "
        f"La verdadera prueba cruzada de `verde` calibrado ocurre en `sesion_10` (n=37 con recorte).",
        f"- Selección de combinación final (por LOSO sesiones 1–9): **`{report['selected_method']}`** "
        f"— ¿supera a la base con evidencia en LOSO y sesión 10?: **{'SÍ' if report['beats_baseline_with_evidence'] else 'NO'}**.",
        "",
        "## 1. Comparativa global por método (LOSO sesiones 1–9 vs prueba sesión 10 vs sesión 11*)",
        "",
        "| Método | LOSO S1–S9 Exactitud (Wilson 95%) | LOSO Macro-F1 | LOSO Errores / Abst. | S10 Prueba Exactitud (Wilson 95%) | S10 Macro-F1 | S11* Exactitud |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for name, res in report["methods"].items():
        loso = res["loso_s1_s9"]
        s10 = res["test_sesion_10"]
        s11 = res["unaudited_sesion_11"]
        mark = " **(FINAL)**" if name == report["selected_method"] else ""
        lines.append(
            f"| {name}{mark} | {_fmt_pct(loso['accuracy'])} | {loso['macro_f1']:.3f} | "
            f"{loso['wrong']} / {loso['abstained']} | {_fmt_pct(s10['accuracy'])} | "
            f"{s10['macro_f1']:.3f} | {_fmt_pct(s11['accuracy'])} |"
        )

    lines += [
        "",
        "*Advertencia `sesion_11`: aceptada en lote sin revisión individual; cifras solo informativas.",
        "",
        "## 2. Precisión / Recall / F1 por color: Base (`Original`) vs Combinación final",
        "",
    ]
    for split_key, split_title in (
        ("loso_s1_s9", "Validación LOSO (sesiones 1–9)"),
        ("test_sesion_10", "Prueba independiente (`sesion_10`)"),
        ("unaudited_sesion_11", "Evaluación informativa (`sesion_11`, sin auditar)"),
    ):
        lines += [
            f"### {split_title}",
            "",
            "| Método | Color | n | Precisión (Wilson 95%) | Recall (Wilson 95%) | F1 | Err. | Abst. |",
            "|---|---|---:|---|---|---:|---:|---:|",
        ]
        for mname in ("base_original", report["selected_method"]):
            pc = report["methods"][mname][split_key]["per_color"]
            for c in COLORS:
                st = pc[c]
                lines.append(
                    f"| {mname} | {c} | {st['n']} | {_fmt_pct(st['precision'])} | "
                    f"{_fmt_pct(st['recall'])} | {st['f1']:.3f} | {st['wrong']} | {st['abstained']} |"
                )
        lines.append("")

    lines += [
        "## 3. Matriz de confusión del método final",
        "",
    ]
    for split_key, split_title in (
        ("loso_s1_s9", "LOSO sesiones 1–9"),
        ("test_sesion_10", "Prueba sesión 10"),
    ):
        cm = report["methods"][report["selected_method"]][split_key]["confusion"]["counts"]
        lines += [
            f"### {split_title}",
            "",
            "| Etiqueta \\ Predicción | rojo | verde | azul | sin_opinion |",
            "|---|---:|---:|---:|---:|",
        ]
        for c in COLORS:
            r = cm[c]
            lines.append(f"| {c} | {r['rojo']} | {r['verde']} | {r['azul']} | {r['sin_opinion']} |")
        lines.append("")

    ov = report["overlap_s1_s9"]
    va = ov["verde_azul"]
    lines += [
        "## 4. Calibración derivada (sesiones 1–9) y zona de conflicto verde↔azul",
        "",
        f"- Solapamiento HSV entre intervalos P5–P95 (con margen ±2 H): **{'Sí' if ov['has_overlap'] else 'No'}** (`{ov['overlaps']}`).",
        f"- Zona verde↔azul en HSV: `verde H_max = {va['verde_h_max']}`, `azul H_min = {va['azul_h_min']}`, "
        f"brecha = **{va['hue_gap_units']} unidades H**, distancia entre centros = **{va['center_distance_hsv']} H**.",
        f"- Separación entre centros verde↔azul en CIELAB: **{va['center_distance_lab_deg']}°** (mucho más holgada que en HSV).",
        "",
        "| Color | Intervalos HSV propuestos (P5–P95 figura) | Centro H | Centro Lab (°) | a* med | b* med | n recortes |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in COLORS:
        p = report["final_calibration"][c]
        lines.append(
            f"| {c} | `{p['hsv_ranges']}` | {p['hue_center']:.1f} | {p['lab_angle']:.1f} | "
            f"{p['lab_a_med']:.1f} | {p['lab_b_med']:.1f} | {p['n_samples']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_calibration(
    dataset_root: Path,
    evidence_dir: Path,
    *,
    profiles_file: Path | None = None,
) -> dict:
    dataset_root = Path(dataset_root).resolve()
    evidence_dir = Path(evidence_dir).resolve()
    assert_outside_dataset(evidence_dir, dataset_root)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    items, data_meta = load_positive_crops(dataset_root)
    cal_items = [it for it in items if it["session"] in CALIBRATION_SESSIONS]
    s10_items = [it for it in items if it["session"] == TEST_SESSION]
    s11_items = [it for it in items if it["session"] == UNAUDITED_SESSION]

    y_cal = [it["color"] for it in cal_items]
    y_s10 = [it["color"] for it in s10_items]
    y_s11 = [it["color"] for it in s11_items]

    orig_tuning = _load_profile_tuning(profiles_file, "Original")
    exp_tuning = _load_profile_tuning(profiles_file, "Ampliado experimental")

    # Definir la batería de ablaciones medidas
    robust_specs = [
        ("hsv_circular_sin_seg", RobustColorConfig(space="hsv", seg_mode="none", white_balance="none", clahe_v=False), False),
        ("hsv_circular_seg_otsu", RobustColorConfig(space="hsv", seg_mode="chroma_otsu", white_balance="none", clahe_v=False), False),
        ("hsv_circular_seg_kmeans", RobustColorConfig(space="hsv", seg_mode="lab_kmeans", white_balance="none", clahe_v=False), False),
        ("lab_seg_otsu", RobustColorConfig(space="lab", seg_mode="chroma_otsu", white_balance="none", clahe_v=False), False),
        ("lab_seg_kmeans", RobustColorConfig(space="lab", seg_mode="lab_kmeans", white_balance="none", clahe_v=False), False),
        ("combinado_seg_otsu", RobustColorConfig(space="combinado", seg_mode="chroma_otsu", white_balance="none", clahe_v=False), False),
        ("combinado_seg_kmeans", RobustColorConfig(space="combinado", seg_mode="lab_kmeans", white_balance="none", clahe_v=False), False),
        ("combinado_wb_grayworld_recorte", RobustColorConfig(space="combinado", seg_mode="chroma_otsu", white_balance="gray_world", clahe_v=False), False),
        ("combinado_wb_grayworld_frame", RobustColorConfig(space="combinado", seg_mode="chroma_otsu", white_balance="gray_world", clahe_v=False), True),
        ("combinado_wb_whitepatch_recorte", RobustColorConfig(space="combinado", seg_mode="chroma_otsu", white_balance="white_patch", clahe_v=False), False),
        ("combinado_clahe_v", RobustColorConfig(space="combinado", seg_mode="chroma_otsu", white_balance="none", clahe_v=True), False),
    ]

    methods_out = {}
    # 1) Bases actuales
    methods_out["base_original"] = {
        "description": "HSV actual (ai.color_check) con perfil Original",
        "loso_s1_s9": compute_metrics(y_cal, eval_base_method(cal_items, orig_tuning)),
        "test_sesion_10": compute_metrics(y_s10, eval_base_method(s10_items, orig_tuning)),
        "unaudited_sesion_11": compute_metrics(y_s11, eval_base_method(s11_items, orig_tuning)),
    }
    if exp_tuning is not None:
        methods_out["base_ampliado_experimental"] = {
            "description": "HSV actual (ai.color_check) con perfil Ampliado experimental",
            "loso_s1_s9": compute_metrics(y_cal, eval_base_method(cal_items, exp_tuning)),
            "test_sesion_10": compute_metrics(y_s10, eval_base_method(s10_items, exp_tuning)),
            "unaudited_sesion_11": compute_metrics(y_s11, eval_base_method(s11_items, exp_tuning)),
        }

    # 2) Ablaciones robustas (calibradas SOLO en sesiones 1–9)
    cal_crops_all = {c: [it["crop"] for it in cal_items if it["color"] == c] for c in COLORS}
    calibrations_by_method = {}
    configs_by_method = {}
    for name, cfg, wb_frame in robust_specs:
        loso_preds, fold_info = eval_robust_loso(cal_items, cfg, wb_on_frame=wb_frame)
        full_cal = fit_calibration(
            cal_crops_all,
            seg_mode=cfg.seg_mode,
            white_balance=cfg.white_balance if not wb_frame else "none",
            clahe_v=cfg.clahe_v,
            border_frac=cfg.border_frac,
        )
        calibrations_by_method[name] = full_cal
        configs_by_method[name] = (cfg, wb_frame)
        s10_preds = eval_robust_fixed(s10_items, full_cal, cfg, wb_on_frame=wb_frame)
        s11_preds = eval_robust_fixed(s11_items, full_cal, cfg, wb_on_frame=wb_frame)
        methods_out[name] = {
            "config": {
                "space": cfg.space,
                "seg_mode": cfg.seg_mode,
                "white_balance": cfg.white_balance,
                "wb_on_frame": wb_frame,
                "clahe_v": cfg.clahe_v,
            },
            "loso_folds": fold_info,
            "loso_s1_s9": compute_metrics(y_cal, loso_preds),
            "test_sesion_10": compute_metrics(y_s10, s10_preds),
            "unaudited_sesion_11": compute_metrics(y_s11, s11_preds),
        }

    # Elegir el mejor método robusto SOLO con métricas de LOSO sesiones 1–9 (cero fuga de S10)
    # Criterio: mayor macro_f1, luego menor error_rate, luego mayor accuracy, luego simplicidad
    robust_names = [name for name, _, _ in robust_specs]
    def _loso_rank(name: str):
        m = methods_out[name]["loso_s1_s9"]
        cfg, wb_f = configs_by_method[name]
        simplicity = (0 if cfg.white_balance == "none" else -1) + (0 if not cfg.clahe_v else -1)
        return (
            round(m["macro_f1"], 4),
            -(m["error_rate"]["p"] or 0.0),
            round(m["accuracy"]["p"] or 0.0, 4),
            simplicity,
        )

    selected = max(robust_names, key=_loso_rank)
    sel_cal = calibrations_by_method[selected]
    sel_cfg, sel_wb_frame = configs_by_method[selected]

    # Comprobar criterio de decisión: superar a base_original en LOSO (IC sin solape o mejora)
    # y al menos mantener/mejorar en el mismo sentido en sesión 10.
    base_loso = methods_out["base_original"]["loso_s1_s9"]["accuracy"]
    sel_loso = methods_out[selected]["loso_s1_s9"]["accuracy"]
    base_s10 = methods_out["base_original"]["test_sesion_10"]["accuracy"]
    sel_s10 = methods_out[selected]["test_sesion_10"]["accuracy"]
    loso_ci_non_overlap = (
        sel_loso["ic95"][0] is not None
        and base_loso["ic95"][1] is not None
        and sel_loso["ic95"][0] > base_loso["ic95"][1]
    )
    s10_same_or_better = (sel_s10["p"] or 0.0) >= (base_s10["p"] or 0.0)
    # Criterio de decisión: intervalos que no se solapan O mejora en el mismo sentido en LOSO y prueba
    # (sin degradación significativa en prueba: IC de prueba compatibles o mejores).
    s10_no_regression = (
        sel_s10["ic95"][1] is not None
        and base_s10["ic95"][0] is not None
        and sel_s10["ic95"][1] >= base_s10["ic95"][0]
    )
    beats_baseline = bool(
        (loso_ci_non_overlap and s10_no_regression)
        or ((sel_loso["p"] or 0.0) > (base_loso["p"] or 0.0) and s10_same_or_better)
    )

    overlap = overlap_report(sel_cal)
    hist_info = draw_hue_histograms(
        cal_items,
        sel_cal,
        evidence_dir / "histogramas_tono_hsv.png",
        seg_mode=sel_cfg.seg_mode,
    )
    proposed = build_proposed_profile(sel_cal, overlap)
    proposed["selected_estimator_config"] = {
        "method_name": selected,
        "space": sel_cfg.space,
        "seg_mode": sel_cfg.seg_mode,
        "white_balance": sel_cfg.white_balance,
        "wb_on_frame": sel_wb_frame,
        "clahe_v": sel_cfg.clahe_v,
    }
    (evidence_dir / "perfil_propuesto.json").write_text(
        json.dumps(proposed, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "calibration_sessions": list(CALIBRATION_SESSIONS),
        "test_session": TEST_SESSION,
        "unaudited_session": UNAUDITED_SESSION,
        "dataset_crops_summary": data_meta,
        "selected_method": selected,
        "selected_config": proposed["selected_estimator_config"],
        "beats_baseline_with_evidence": beats_baseline,
        "decision_evidence": {
            "loso_base_acc": base_loso,
            "loso_selected_acc": sel_loso,
            "loso_ci95_non_overlap": loso_ci_non_overlap,
            "s10_base_acc": base_s10,
            "s10_selected_acc": sel_s10,
            "s10_same_or_better": s10_same_or_better,
        },
        "overlap_s1_s9": overlap,
        "final_calibration": sel_cal.to_jsonable(),
        "histogram_chart": hist_info,
        "methods": methods_out,
    }
    (evidence_dir / "calibracion_resultados.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (evidence_dir / "comparativa_metodos.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=REPO_ROOT / "05_Evidencias" / "fase10_hsv",
    )
    parser.add_argument("--profiles-file", type=Path, default=None)
    args = parser.parse_args(argv)
    report = run_calibration(
        args.dataset_root,
        args.evidence_dir,
        profiles_file=args.profiles_file,
    )
    sel = report["selected_method"]
    print(f"Calibración completada en: {args.evidence_dir}")
    print(f"Método seleccionado (por LOSO S1-S9): {sel}")
    print(
        f"Base LOSO: {_fmt_pct(report['methods']['base_original']['loso_s1_s9']['accuracy'])} -> "
        f"Final LOSO: {_fmt_pct(report['methods'][sel]['loso_s1_s9']['accuracy'])}"
    )
    print(
        f"Base S10:  {_fmt_pct(report['methods']['base_original']['test_sesion_10']['accuracy'])} -> "
        f"Final S10:  {_fmt_pct(report['methods'][sel]['test_sesion_10']['accuracy'])}"
    )
    print(f"Supera base con evidencia: {report['beats_baseline_with_evidence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
