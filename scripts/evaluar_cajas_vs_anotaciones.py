"""Evaluador de solo lectura de cajas de detectores contra anotaciones verdad-terreno (M18).

Calcula por foto:
- IoU con la caja anotada
- Completitud (fracción de la caja verdadera cubierta por la predicción)
- Caja que toca el borde de la imagen
- Foto perdida (sin candidato)
- Recortes generados en fotos negativas («sin_figura»)

Resume por forma, color, sesión y brillo, con intervalos de confianza al 95 %
declarados (Wilson para proporciones; bootstrap percentil para medias).
Separa siempre ``sesion_11`` como «prueba externa» y nunca ajusta parámetros.

Uso:
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\evaluar_cajas_vs_anotaciones.py ^
        --anotaciones evidencias\\fase18_anotaciones\\anotaciones.jsonl ^
        --muestra evidencias\\fase18_anotaciones\\muestra_anotacion.json ^
        --dataset-root C:\\RobotInteligente4WD_wt\\Datos\\dataset ^
        --detector perception
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.perception import Perception  # noqa: E402
from app.models import Frame  # noqa: E402
from app.vision_config import defaults as vision_defaults  # noqa: E402
from tools.anotador_cajas import EXTERNAL_SESSIONS, TOOL_VERSION  # noqa: E402
from tools.anotador_cajas.modelo import (  # noqa: E402
    AnnotationStore,
    clamp_box_norm,
    pixels_to_box_norm,
)
from tools.anotador_cajas.muestra import directory_sha256, load_manifest  # noqa: E402

Z_95 = 1.959963984540054


# ---------------------------------------------------------------------------
# Geometría e intervalos de confianza
# ---------------------------------------------------------------------------


def box_intersection_area(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def box_iou(
    gt: tuple[float, float, float, float], pred: tuple[float, float, float, float]
) -> float:
    inter = box_intersection_area(gt, pred)
    area_gt = max(0.0, gt[2] * gt[3])
    area_pred = max(0.0, pred[2] * pred[3])
    union = area_gt + area_pred - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def box_completeness(
    gt: tuple[float, float, float, float], pred: tuple[float, float, float, float]
) -> float:
    """Fracción de la caja verdadera cubierta por la caja predicha (recall espacial)."""
    area_gt = max(0.0, gt[2] * gt[3])
    if area_gt <= 0.0:
        return 0.0
    return box_intersection_area(gt, pred) / area_gt


def touches_border(box: tuple[float, float, float, float], eps: float = 0.004) -> bool:
    x, y, w, h = box
    return x <= eps or y <= eps or (x + w) >= (1.0 - eps) or (y + h) >= (1.0 - eps)


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Intervalo de confianza de Wilson al 95 % para una proporción k/n."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def bootstrap_mean_ci(
    values: list[float], *, seed: int = 42, resamples: int = 2000
) -> tuple[float, float] | None:
    """Intervalo de confianza bootstrap percentil al 95 % para la media."""
    n = len(values)
    if n == 0:
        return None
    if n == 1:
        v = round(float(values[0]), 4)
        return (v, v)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * resamples)]
    hi = means[min(resamples - 1, int(0.975 * resamples))]
    return (round(lo, 4), round(hi, 4))


# ---------------------------------------------------------------------------
# Adaptadores de detectores
# ---------------------------------------------------------------------------


def _build_vision_config(transform: dict | None) -> dict:
    cfg = vision_defaults()
    for key in ("rotation", "flip_horizontal", "flip_vertical"):
        if transform and key in transform:
            cfg[key] = transform[key]
    if transform and isinstance(transform.get("digital"), dict):
        for dk, dv in transform["digital"].items():
            if dk in cfg["digital"]:
                cfg["digital"][dk] = dv
    return cfg


def _detect_with_perception(bgr: np.ndarray, transform: dict | None, frame_id: int) -> dict:
    cfg = _build_vision_config(transform)
    perception = Perception(cfg)
    frame = Frame(
        id=frame_id,
        received_at=time.monotonic(),
        image=bgr,
        generation=f"eval-{frame_id}",
    )
    res = perception.process(frame)
    h, w = res.normalized.shape[:2]
    all_boxes = [pixels_to_box_norm(obj.box, w, h) for obj in res.observation.objects]
    target = res.observation.target
    if target is not None:
        primary = pixels_to_box_norm(target.box, w, h)
        primary_color = target.color
    elif res.observation.objects:
        best = max(res.observation.objects, key=lambda o: o.area_ratio * o.quality)
        primary = pixels_to_box_norm(best.box, w, h)
        primary_color = best.color
    else:
        primary = None
        primary_color = None
    return {
        "primary_box_norm": primary,
        "primary_color": primary_color,
        "all_boxes_norm": all_boxes,
        "image_px": [int(w), int(h)],
    }


def resolve_detector(name: str):
    """Resuelve el detector por nombre ('perception', 'robust' si existe, o 'mod:fn')."""
    lowered = name.strip().lower()
    if lowered in ("perception", "percepcion", "actual", "hsv"):
        return ("perception", _detect_with_perception)

    if lowered in ("robust", "robusto", "percepcion_robusta", "m14"):
        # Buscar detector robusto si ya fue integrado desde la rama de M14
        for mod_name, attr in (
            ("ai.perception", "RobustPerception"),
            ("ai.perception", "detect_robust"),
            ("ai.robust_perception", "RobustPerception"),
            ("ai.percepcion_robusta", "RobustPerception"),
        ):
            try:
                mod = importlib.import_module(mod_name)
                if hasattr(mod, attr):
                    obj = getattr(mod, attr)

                    def _wrap(bgr, transform, frame_id, _obj=obj):
                        cfg = _build_vision_config(transform)
                        if isinstance(_obj, type):
                            inst = _obj(cfg)
                            frame = Frame(
                                id=frame_id,
                                received_at=time.monotonic(),
                                image=bgr,
                                generation=f"eval-robust-{frame_id}",
                            )
                            res = inst.process(frame)
                            h, w = res.normalized.shape[:2]
                            all_boxes = [
                                pixels_to_box_norm(o.box, w, h)
                                for o in res.observation.objects
                            ]
                            tgt = res.observation.target
                            primary = (
                                pixels_to_box_norm(tgt.box, w, h)
                                if tgt is not None
                                else (all_boxes[0] if all_boxes else None)
                            )
                            return {
                                "primary_box_norm": primary,
                                "primary_color": tgt.color if tgt else None,
                                "all_boxes_norm": all_boxes,
                                "image_px": [int(w), int(h)],
                            }
                        return _obj(bgr, cfg)

                    return ("robust", _wrap)
            except ImportError:
                continue
        raise RuntimeError(
            "El detector 'robust' (M14) no está presente todavía en esta rama. "
            "Usa '--detector perception' o un adaptador 'modulo:funcion'."
        )

    if ":" in name:
        mod_name, fn_name = name.split(":", 1)
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        return (name, fn)

    raise ValueError(
        f"Detector desconocido: {name!r}. Opciones: 'perception', 'robust' (si existe M14) o 'modulo:funcion'."
    )


# ---------------------------------------------------------------------------
# Evaluación y agregación
# ---------------------------------------------------------------------------


def _read_bgr_readonly(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"No se pudo leer la imagen: {path}")
    return bgr


def summarize_group(rows: list[dict], *, seed: int = 42) -> dict:
    """Agrega métricas con IC al 95 % para un conjunto de filas evaluadas."""
    positives = [r for r in rows if r["estado"] == "caja"]
    negatives = [r for r in rows if r["estado"] == "sin_figura"]
    doubtful = [r for r in rows if r["estado"] == "dudosa"]

    n_pos = len(positives)
    detected = [r for r in positives if not r["perdida"]]
    n_det = len(detected)
    n_missed = n_pos - n_det

    ious_all = [r["iou"] for r in positives]
    ious_det = [r["iou"] for r in detected]
    comp_all = [r["completitud"] for r in positives]
    comp_det = [r["completitud"] for r in detected]

    iou_ge_50 = sum(1 for r in positives if r["iou"] >= 0.50)
    iou_ge_70 = sum(1 for r in positives if r["iou"] >= 0.70)
    border_pred = sum(1 for r in detected if r["toca_borde_pred"])
    border_gt = sum(1 for r in positives if r["toca_borde_gt"])

    n_neg = len(negatives)
    neg_fp_photos = sum(1 for r in negatives if r["recortes_en_negativo"] > 0)
    neg_total_crops = sum(r["recortes_en_negativo"] for r in negatives)

    def _mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    def _median(xs):
        return round(float(statistics.median(xs)), 4) if xs else None

    return {
        "n_total": len(rows),
        "n_positivos": n_pos,
        "n_negativos": n_neg,
        "n_dudosas": len(doubtful),
        "positivos": {
            "detectadas": n_det,
            "perdidas": n_missed,
            "tasa_perdidas": round(n_missed / n_pos, 4) if n_pos else None,
            "tasa_perdidas_ic95_wilson": wilson_ci(n_missed, n_pos),
            "iou_media_todas": _mean(ious_all),
            "iou_media_todas_ic95_bootstrap": bootstrap_mean_ci(ious_all, seed=seed),
            "iou_mediana_todas": _median(ious_all),
            "iou_media_detectadas": _mean(ious_det),
            "iou_media_detectadas_ic95_bootstrap": bootstrap_mean_ci(ious_det, seed=seed + 1),
            "completitud_media_todas": _mean(comp_all),
            "completitud_media_todas_ic95_bootstrap": bootstrap_mean_ci(comp_all, seed=seed + 2),
            "completitud_media_detectadas": _mean(comp_det),
            "iou_ge_050": iou_ge_50,
            "tasa_iou_ge_050": round(iou_ge_50 / n_pos, 4) if n_pos else None,
            "tasa_iou_ge_050_ic95_wilson": wilson_ci(iou_ge_50, n_pos),
            "iou_ge_070": iou_ge_70,
            "tasa_iou_ge_070": round(iou_ge_70 / n_pos, 4) if n_pos else None,
            "tasa_iou_ge_070_ic95_wilson": wilson_ci(iou_ge_70, n_pos),
            "toca_borde_pred": border_pred,
            "tasa_toca_borde_pred_en_detectadas": round(border_pred / n_det, 4) if n_det else None,
            "tasa_toca_borde_pred_ic95_wilson": wilson_ci(border_pred, n_det),
            "toca_borde_gt": border_gt,
        },
        "negativos": {
            "fotos_con_falso_positivo": neg_fp_photos,
            "tasa_falso_positivo": round(neg_fp_photos / n_neg, 4) if n_neg else None,
            "tasa_falso_positivo_ic95_wilson": wilson_ci(neg_fp_photos, n_neg),
            "recortes_totales_generados": neg_total_crops,
            "recortes_medios_por_negativo": round(neg_total_crops / n_neg, 4) if n_neg else None,
        },
    }


def evaluate_annotations(
    annotations_path: Path,
    dataset_root: Path,
    *,
    manifest_path: Path | None = None,
    detector_name: str = "perception",
    external_sessions: tuple[str, ...] = EXTERNAL_SESSIONS,
    seed: int = 42,
) -> dict:
    """Evalúa un detector contra las anotaciones guardadas (estrictamente solo lectura)."""
    dataset_root = Path(dataset_root)
    store = AnnotationStore(annotations_path, dataset_root=dataset_root)
    det_label, det_fn = resolve_detector(detector_name)

    manifest_by_id = {}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = load_manifest(manifest_path)
        manifest_by_id = {item["id"]: item for item in manifest["items"]}

    per_photo = []
    for idx, (item_id, ann) in enumerate(sorted(store.records.items()), start=1):
        meta = manifest_by_id.get(item_id, {})
        rel = ann["original"]
        img_path = dataset_root / Path(rel)
        bgr = _read_bgr_readonly(img_path)
        transform = ann.get("transform") or meta.get("transform") or {}
        pred = det_fn(bgr, transform, idx)

        estado = ann["estado"]
        session = ann.get("session") or meta.get("session") or "desconocida"
        is_ext = bool(ann.get("es_prueba_externa", session in external_sessions))

        row = {
            "id": item_id,
            "original": rel,
            "session": session,
            "es_prueba_externa": is_ext,
            "rol": "prueba_externa" if is_ext else "desarrollo",
            "shape": meta.get("shape", "desconocida"),
            "color": meta.get("color", "desconocido"),
            "brightness_bin": meta.get("brightness_bin", "desconocida"),
            "estado": estado,
            "num_candidatos": len(pred["all_boxes_norm"]),
            "primary_box_norm": list(pred["primary_box_norm"]) if pred["primary_box_norm"] else None,
            "primary_color": pred.get("primary_color"),
            "gt_box_norm": ann.get("caja_norm"),
            "perdida": False,
            "iou": None,
            "completitud": None,
            "toca_borde_pred": False,
            "toca_borde_gt": False,
            "recortes_en_negativo": 0,
        }

        if estado == "caja" and ann.get("caja_norm") is not None:
            gt = clamp_box_norm(tuple(ann["caja_norm"]))
            row["toca_borde_gt"] = touches_border(gt)
            if pred["primary_box_norm"] is None:
                row["perdida"] = True
                row["iou"] = 0.0
                row["completitud"] = 0.0
            else:
                pb = clamp_box_norm(tuple(pred["primary_box_norm"]))
                row["iou"] = round(box_iou(gt, pb), 4)
                row["completitud"] = round(box_completeness(gt, pb), 4)
                row["toca_borde_pred"] = touches_border(pb)
        elif estado == "sin_figura":
            row["recortes_en_negativo"] = len(pred["all_boxes_norm"])

        per_photo.append(row)

    dev_rows = [r for r in per_photo if not r["es_prueba_externa"]]
    ext_rows = [r for r in per_photo if r["es_prueba_externa"]]

    def _by_key(rows: list[dict], key: str) -> dict:
        grouped = defaultdict(list)
        for r in rows:
            grouped[r[key]].append(r)
        return {k: summarize_group(grouped[k], seed=seed) for k in sorted(grouped.keys())}

    return {
        "schema_version": 1,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "detector": det_label,
        "external_sessions": list(external_sessions),
        "external_policy": (
            "sesion_11 se informa por separado como prueba externa; no se ajusta ningún "
            "parámetro con ella."
        ),
        "confidence_intervals": {
            "proportions": "Intervalo de Wilson al 95 % (z=1.96)",
            "means": f"Bootstrap percentil al 95 % (2000 remuestreos, semilla={seed})",
        },
        "desarrollo": {
            "global": summarize_group(dev_rows, seed=seed),
            "por_forma": _by_key(dev_rows, "shape"),
            "por_color": _by_key(dev_rows, "color"),
            "por_sesion": _by_key(dev_rows, "session"),
            "por_brillo": _by_key(dev_rows, "brightness_bin"),
        },
        "prueba_externa": {
            "global": summarize_group(ext_rows, seed=seed),
            "por_forma": _by_key(ext_rows, "shape"),
            "por_color": _by_key(ext_rows, "color"),
            "por_brillo": _by_key(ext_rows, "brightness_bin"),
        },
        "per_photo": per_photo,
    }


def format_markdown(report: dict) -> str:
    """Genera un informe legible en Markdown con los IC declarados."""
    lines = [
        f"# Evaluación de cajas contra anotaciones — detector `{report['detector']}`",
        "",
        f"- **Fecha UTC:** {report['created_utc']}",
        f"- **IC proporciones:** {report['confidence_intervals']['proportions']}",
        f"- **IC medias:** {report['confidence_intervals']['means']}",
        f"- **Política externa:** {report['external_policy']}",
        "",
    ]

    def _fmt_ci(ci):
        if not ci:
            return "—"
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"

    def _fmt_val(v):
        return "—" if v is None else f"{v:.3f}"

    def _block(title: str, g: dict):
        p = g["positivos"]
        ng = g["negativos"]
        lines.extend(
            [
                f"## {title}",
                "",
                f"- **Fotos totales:** {g['n_total']} (positivas={g['n_positivos']}, negativas={g['n_negativos']}, dudosas={g['n_dudosas']})",
                f"- **IoU media (todas las positivas):** {_fmt_val(p['iou_media_todas'])} · IC95 {_fmt_ci(p['iou_media_todas_ic95_bootstrap'])}",
                f"- **IoU media (solo detectadas):** {_fmt_val(p['iou_media_detectadas'])} · IC95 {_fmt_ci(p['iou_media_detectadas_ic95_bootstrap'])}",
                f"- **Completitud media (todas):** {_fmt_val(p['completitud_media_todas'])} · IC95 {_fmt_ci(p['completitud_media_todas_ic95_bootstrap'])}",
                f"- **IoU ≥ 0.50:** {p['iou_ge_050']}/{g['n_positivos']} ({_fmt_val(p['tasa_iou_ge_050'])}) · IC95 {_fmt_ci(p['tasa_iou_ge_050_ic95_wilson'])}",
                f"- **Fotos perdidas (sin candidato):** {p['perdidas']}/{g['n_positivos']} ({_fmt_val(p['tasa_perdidas'])}) · IC95 {_fmt_ci(p['tasa_perdidas_ic95_wilson'])}",
                f"- **Predicción toca borde (en detectadas):** {p['toca_borde_pred']}/{p['detectadas']} ({_fmt_val(p['tasa_toca_borde_pred_en_detectadas'])}) · IC95 {_fmt_ci(p['tasa_toca_borde_pred_ic95_wilson'])}",
                f"- **Negativos con falso positivo:** {ng['fotos_con_falso_positivo']}/{g['n_negativos']} ({_fmt_val(ng['tasa_falso_positivo'])}) · IC95 {_fmt_ci(ng['tasa_falso_positivo_ic95_wilson'])} · Recortes generados: {ng['recortes_totales_generados']}",
                "",
            ]
        )

    _block("Desarrollo (sin sesion_11)", report["desarrollo"]["global"])
    _block("Prueba externa (sesion_11 — solo evaluación)", report["prueba_externa"]["global"])

    for section_title, key in (
        ("Desglose en desarrollo por forma", "por_forma"),
        ("Desglose en desarrollo por color", "por_color"),
        ("Desglose en desarrollo por sesión", "por_sesion"),
        ("Desglose en desarrollo por brillo", "por_brillo"),
    ):
        table = report["desarrollo"][key]
        if not table:
            continue
        lines.extend(
            [
                f"### {section_title}",
                "",
                "| Estrato | Pos | Perdidas | IoU media | Completitud | Neg | FP en neg | Recortes neg |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, g in table.items():
            p = g["positivos"]
            ng = g["negativos"]
            lines.append(
                f"| {k} | {g['n_positivos']} | {p['perdidas']} | {_fmt_val(p['iou_media_todas'])} | "
                f"{_fmt_val(p['completitud_media_todas'])} | {g['n_negativos']} | "
                f"{ng['fotos_con_falso_positivo']} | {ng['recortes_totales_generados']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Evalúa un detector de cajas contra anotaciones verdad-terreno (solo lectura)."
    )
    parser.add_argument(
        "--anotaciones",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones" / "anotaciones.jsonl",
        help="Archivo JSONL generado por el anotador de cajas.",
    )
    parser.add_argument(
        "--muestra",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones" / "muestra_anotacion.json",
        help="Manifiesto de la muestra (aporta forma, color, brillo).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Raíz del dataset (solo lectura).",
    )
    parser.add_argument(
        "--detector",
        default="perception",
        help="Nombre del detector: 'perception' (actual), 'robust' (si existe M14) o 'modulo:funcion'.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones",
        help="Carpeta donde se escriben los informes JSON y Markdown.",
    )
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--verificar-huella", action="store_true")
    args = parser.parse_args(argv)

    if not args.anotaciones.is_file():
        print(
            f"No existe el archivo de anotaciones: {args.anotaciones}\n"
            "Primero anota una tanda con: python tools/anotador_cajas/anotador.py",
            file=sys.stderr,
        )
        return 2

    before_hash = directory_sha256(args.dataset_root) if args.verificar_huella else None
    report = evaluate_annotations(
        args.anotaciones,
        args.dataset_root,
        manifest_path=args.muestra if args.muestra.is_file() else None,
        detector_name=args.detector,
        seed=args.semilla,
    )
    if args.verificar_huella:
        after_hash = directory_sha256(args.dataset_root)
        if before_hash != after_hash:
            print("ERROR: cambió la huella del dataset.", file=sys.stderr)
            return 3

    args.salida.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in report["detector"])
    json_out = args.salida / f"eval_cajas_{safe_name}.json"
    md_out = args.salida / f"eval_cajas_{safe_name}.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(format_markdown(report), encoding="utf-8")

    print(f"Informe JSON: {json_out}")
    print(f"Informe MD:   {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
