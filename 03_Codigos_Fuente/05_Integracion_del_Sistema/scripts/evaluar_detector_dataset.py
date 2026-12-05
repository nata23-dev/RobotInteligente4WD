"""Evaluación sin robot de detectores de percepción sobre el dataset real (solo lectura).

M14 Etapa 3:
- Compara ``hsv_rangos`` (viejo) vs ``robusto`` (nuevo), con y sin filtros de rechazo (§2.3)
  y con ``enabled_colors=["rojo"]``.
- Selecciona hiperparámetros de ``PerceptionRobusta`` sobre una cuadrícula pequeña
  pre-declarada evaluada **únicamente en sesiones de entrenamiento** (excluye
  ``sesion_10`` y ``sesion_11``).
- Evalúa ``sesion_10`` y ``sesion_11`` (luz de demo) UNA SOLA VEZ al final con el
  modelo congelado.
- Genera hojas de contacto (≥60 casos aleatorios con semilla fija + 30 peores fallos)
  en ``evidencias/fase14_percepcion/``.
- Estrictamente de solo lectura sobre el dataset real.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.perception import Perception, PerceptionRobusta, RobustDetectorParams, create_perception
from app.contracts import SHAPES
from app.models import Frame
from dataset.labels import resolve
from training.data import DOMINANCE, _sidecar, brightness_bin, vision_config_for

HELDOUT_SESSIONS = ("sesion_10", "sesion_11")

# Cuadrícula pequeña PRE-DECLARADA antes de medir (se evalúa SOLO en sesiones de entrenamiento)
PREDECLARED_GRID: dict[str, RobustDetectorParams] = {
    "G0_base": RobustDetectorParams(
        s_min=38, v_min=28, chroma_min=12.0, score_floor=58, otsu_weight=0.65, otsu_cap=125
    ),
    "G1_sensible": RobustDetectorParams(
        s_min=30, v_min=22, chroma_min=10.0, score_floor=48, otsu_weight=0.50, otsu_cap=110
    ),
    "G2_estricto": RobustDetectorParams(
        s_min=45, v_min=35, chroma_min=15.0, score_floor=68, otsu_weight=0.70, otsu_cap=135
    ),
    "G3_combinado": RobustDetectorParams(
        s_min=35, v_min=25, chroma_min=12.0, score_floor=55, otsu_weight=0.55, otsu_cap=115,
        color_space="combinado",
    ),
    "G4_chroma_alto": RobustDetectorParams(
        s_min=40, v_min=30, chroma_min=16.0, score_floor=62, otsu_weight=0.60, otsu_cap=120
    ),
    "G5_balanceado": RobustDetectorParams(
        s_min=35, v_min=25, chroma_min=14.0, score_floor=56, otsu_weight=0.50, otsu_cap=115
    ),
}


def load_accepted_records(dataset_root: Path) -> list[dict]:
    res = resolve(dataset_root)
    sidecar = _sidecar(dataset_root)
    items = []
    for r in res.records:
        if r.get("source") != "camara_real" or r.get("review_state") != "aceptada":
            continue
        if not r.get("file_exists", True):
            continue
        orig = r["original"]
        path = dataset_root / orig
        data = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        transform = (sidecar.get(orig) or {}).get("transform") or {}
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        items.append(
            {
                "original": orig,
                "session": str(r.get("session")),
                "label": r.get("shape"),
                "color": r.get("color"),
                "is_positive": r.get("shape") in SHAPES,
                "is_negative": r.get("shape") == "no_objetivo",
                "transform": transform,
                "brightness": gray_mean,
                "brightness_bin": brightness_bin(gray_mean),
                "image": img,
            }
        )
    return items


def classify_positive_outcome(valid_objects, expected_color: str) -> tuple[str, tuple | None]:
    """Clasifica el resultado proxy para un positivo (sin cajas verdad-terreno)."""
    same = sorted(
        ((float(o.area), o) for o in valid_objects if o.color == expected_color),
        key=lambda x: -x[0],
    )
    if len(same) == 1:
        return "correcto_dominante", same[0][1].box
    if len(same) > 1:
        if same[0][0] >= DOMINANCE * same[1][0]:
            return "correcto_dominante", same[0][1].box
        return "varios_sin_dominante", None
    # Ningún candidato del color esperado
    if valid_objects:
        return "color_equivocado", None
    return "ninguno", None


def eval_config_on_items(
    items: list[dict],
    *,
    detector: str = "hsv_rangos",
    robust_params: RobustDetectorParams | None = None,
    enabled_colors: list[str] | None = None,
    reject_overrides: dict | None = None,
    crop_refine_overrides: dict | None = None,
    collect_per_item: bool = False,
) -> dict:
    pos_counts = Counter()
    by_color: dict[str, Counter] = {}
    by_session: dict[str, Counter] = {}
    by_brightness: dict[str, Counter] = {}
    neg_total = 0
    neg_any = 0
    neg_by_color = Counter()
    neg_by_session: dict[str, Counter] = {}
    reject_reasons = Counter()
    times_ms = []
    per_item = {}

    for it in items:
        cfg = vision_config_for(it["transform"])
        cfg["detector"] = detector
        if enabled_colors is not None:
            cfg["enabled_colors"] = list(enabled_colors)
        if reject_overrides:
            cfg["reject"] = copy.deepcopy(cfg["reject"])
            cfg["reject"].update(copy.deepcopy(reject_overrides))
        if crop_refine_overrides:
            cfg["crop_refine"] = copy.deepcopy(cfg["crop_refine"])
            cfg["crop_refine"].update(copy.deepcopy(crop_refine_overrides))

        proc = create_perception(cfg, robust_params=robust_params)
        t0 = time.perf_counter()
        res = proc.process(Frame(0, time.monotonic(), it["image"], 0.0, "offline", "camara_real"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        valid = [o for o in res.observation.objects if o.valid]
        for rej_o in res.rejected:
            if rej_o.reason:
                for part in rej_o.reason.split("; "):
                    tag = part.split("(")[0].strip()
                    reject_reasons[tag] += 1

        if it["is_positive"]:
            outcome, box = classify_positive_outcome(valid, it["color"])
            pos_counts[outcome] += 1
            by_color.setdefault(it["color"], Counter())[outcome] += 1
            by_session.setdefault(it["session"], Counter())[outcome] += 1
            by_brightness.setdefault(it["brightness_bin"], Counter())[outcome] += 1
            if collect_per_item:
                per_item[it["original"]] = {
                    "outcome": outcome,
                    "box": box,
                    "n_valid": len(valid),
                    "valid_boxes": [(o.color, o.box) for o in valid],
                    "n_rejected": len(res.rejected),
                    "time_ms": round(dt_ms, 2),
                }
        elif it["is_negative"]:
            neg_total += 1
            cols = {o.color for o in valid}
            if cols:
                neg_any += 1
            for c in cols:
                neg_by_color[c] += 1
            sc = neg_by_session.setdefault(it["session"], Counter())
            sc["total"] += 1
            if cols:
                sc["any"] += 1
            for c in cols:
                sc[c] += 1
            if collect_per_item:
                per_item[it["original"]] = {
                    "outcome": "fp" if cols else "tn",
                    "fp_colors": sorted(cols),
                    "n_valid": len(valid),
                    "valid_boxes": [(o.color, o.box) for o in valid],
                    "n_rejected": len(res.rejected),
                    "time_ms": round(dt_ms, 2),
                }

    def _rates(counter: Counter) -> dict:
        tot = sum(counter.values())
        ok = counter["correcto_dominante"]
        return {
            "total": tot,
            "correcto_dominante": ok,
            "tasa_correcto": round(ok / max(1, tot), 4),
            "color_equivocado": counter["color_equivocado"],
            "varios_sin_dominante": counter["varios_sin_dominante"],
            "ninguno": counter["ninguno"],
        }

    arr_t = np.array(times_ms, dtype=np.float64) if times_ms else np.array([0.0])
    out = {
        "positives": _rates(pos_counts),
        "by_color": {c: _rates(cnt) for c, cnt in sorted(by_color.items())},
        "by_session": {s: _rates(cnt) for s, cnt in sorted(by_session.items())},
        "by_brightness": {b: _rates(cnt) for b, cnt in sorted(by_brightness.items())},
        "negatives": {
            "total": neg_total,
            "any_fp": neg_any,
            "any_fp_rate": round(neg_any / max(1, neg_total), 4),
            "by_color": {c: int(neg_by_color[c]) for c in ("rojo", "verde", "azul")},
            "by_color_rate": {
                c: round(neg_by_color[c] / max(1, neg_total), 4)
                for c in ("rojo", "verde", "azul")
            },
            "by_session": {s: dict(cnt) for s, cnt in sorted(neg_by_session.items())},
        },
        "timing_ms": {
            "median": round(float(np.median(arr_t)), 2),
            "p95": round(float(np.percentile(arr_t, 95)), 2),
            "mean": round(float(np.mean(arr_t)), 2),
        },
        "top_reject_reasons": dict(reject_reasons.most_common(12)),
    }
    if collect_per_item:
        out["per_item"] = per_item
    return out


def draw_boxes(img: np.ndarray, valid_boxes: list, title: str, ok: bool) -> np.ndarray:
    palette = {"rojo": (40, 45, 225), "verde": (60, 175, 55), "azul": (230, 125, 30)}
    canvas = img.copy()
    for col, (x, y, bw, bh) in valid_boxes:
        c = palette.get(col, (200, 200, 200))
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), c, 2)
        cv2.putText(canvas, col, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    canvas = cv2.resize(canvas, (220, 165), interpolation=cv2.INTER_AREA)
    bar_color = (35, 130, 35) if ok else (35, 35, 180)
    cv2.rectangle(canvas, (0, 0), (220, 20), bar_color, -1)
    cv2.putText(canvas, title[:34], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_contact_sheet(
    pairs: list[tuple[dict, dict, dict]], out_path: Path, cols: int = 4
) -> None:
    """Construye hoja de contacto (viejo izq | nuevo der por celda)."""
    if not pairs:
        return
    tiles = []
    for it, old_r, new_r in pairs:
        tag = f"{it['session']} {it['color'] if it['is_positive'] else 'NEG'}"
        ok_old = old_r["outcome"] in ("correcto_dominante", "tn")
        ok_new = new_r["outcome"] in ("correcto_dominante", "tn")
        left = draw_boxes(it["image"], old_r["valid_boxes"], f"V:{old_r['outcome'][:10]} {tag}", ok_old)
        right = draw_boxes(it["image"], new_r["valid_boxes"], f"N:{new_r['outcome'][:10]} {tag}", ok_new)
        tile = np.hstack([left, right])
        # Borde separador
        tile = cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(240, 240, 240))
        tiles.append(tile)
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * th, cols * tw, 3), 240, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 82])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Raíz del dataset real (solo lectura)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "05_Evidencias" / "fase14_percepcion",
        help="Carpeta de salida para JSON y hojas de contacto",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    print(f"[Etapa 3] Cargando dataset (solo lectura) desde {args.dataset} ...")
    all_items = load_accepted_records(args.dataset)
    train_items = [it for it in all_items if it["session"] not in HELDOUT_SESSIONS]
    s10_items = [it for it in all_items if it["session"] == "sesion_10"]
    s11_items = [it for it in all_items if it["session"] == "sesion_11"]
    print(
        f"  Total={len(all_items)} (train={len(train_items)}, s10={len(s10_items)}, s11={len(s11_items)})"
    )

    # 1. Línea base viejo en entrenamiento
    old_train = eval_config_on_items(train_items, detector="hsv_rangos")
    print(
        f"[Train viejo] pos={old_train['positives']['tasa_correcto']:.1%} "
        f"(R={old_train['by_color']['rojo']['tasa_correcto']:.1%} "
        f"G={old_train['by_color']['verde']['tasa_correcto']:.1%} "
        f"B={old_train['by_color']['azul']['tasa_correcto']:.1%}) "
        f"neg_fp={old_train['negatives']['any_fp_rate']:.1%} "
        f"t_med={old_train['timing_ms']['median']}ms"
    )

    # 2. Barrido de cuadrícula pre-declarada SOLO en sesiones de entrenamiento
    grid_results = {}
    best_name = None
    best_score = -1e9
    for gname, gparams in PREDECLARED_GRID.items():
        res_g = eval_config_on_items(train_items, detector="robusto", robust_params=gparams)
        grid_results[gname] = {
            "params": gparams.__dict__,
            "positives": res_g["positives"],
            "by_color": res_g["by_color"],
            "negatives": res_g["negatives"],
            "timing_ms": res_g["timing_ms"],
        }
        macro_pos = float(
            np.mean([res_g["by_color"][c]["tasa_correcto"] for c in ("rojo", "verde", "azul")])
        )
        neg_fp = res_g["negatives"]["any_fp_rate"]
        score = macro_pos - 0.5 * neg_fp
        print(
            f"  [Grid {gname:14s}] pos={res_g['positives']['tasa_correcto']:.1%} "
            f"(R={res_g['by_color']['rojo']['tasa_correcto']:.1%} "
            f"G={res_g['by_color']['verde']['tasa_correcto']:.1%} "
            f"B={res_g['by_color']['azul']['tasa_correcto']:.1%}) "
            f"neg_fp={neg_fp:.1%} t_med={res_g['timing_ms']['median']}ms score={score:.4f}"
        )
        if score > best_score:
            best_score = score
            best_name = gname

    best_params = PREDECLARED_GRID[best_name]
    print(f"[Grid elegida en train] {best_name} (score={best_score:.4f})")

    # 3. Evaluación COMPLETA (incluyendo s10 y s11 UNA SOLA VEZ) + ablación de filtros §2.3
    ablations_spec = {
        "sin_filtros": None,
        "solo_sv_floor": {"enabled": True, "sv_floor_enabled": True},
        "solo_contraste_local": {"enabled": True, "local_contrast_enabled": True},
        "solo_borde_o_grande": {"enabled": True, "border_or_oversize_enabled": True},
        "solo_exclude_roi": {"enabled": True, "exclude_roi_enabled": True},
        "sv_mas_contraste": {
            "enabled": True,
            "sv_floor_enabled": True,
            "local_contrast_enabled": True,
        },
        "todos_filtros": {
            "enabled": True,
            "sv_floor_enabled": True,
            "local_contrast_enabled": True,
            "border_or_oversize_enabled": True,
            "exclude_roi_enabled": True,
        },
    }

    eval_full = {"hsv_rangos": {}, "robusto": {}}
    per_item_old = None
    per_item_new = None
    for det_name in ("hsv_rangos", "robusto"):
        rp = best_params if det_name == "robusto" else None
        for abl_name, rej_ov in ablations_spec.items():
            collect = abl_name == "sin_filtros"
            r = eval_config_on_items(
                all_items,
                detector=det_name,
                robust_params=rp,
                reject_overrides=rej_ov,
                collect_per_item=collect,
            )
            if collect:
                if det_name == "hsv_rangos":
                    per_item_old = r.pop("per_item")
                else:
                    per_item_new = r.pop("per_item")
            eval_full[det_name][abl_name] = r
            print(
                f"  [{det_name:10s} | {abl_name:20s}] "
                f"pos={r['positives']['tasa_correcto']:.1%} "
                f"(R={r['by_color']['rojo']['tasa_correcto']:.1%} "
                f"G={r['by_color']['verde']['tasa_correcto']:.1%} "
                f"B={r['by_color']['azul']['tasa_correcto']:.1%}) "
                f"neg_fp={r['negatives']['any_fp_rate']:.1%} "
                f"(B={r['negatives']['by_color']['azul']} R={r['negatives']['by_color']['rojo']}) "
                f"med={r['timing_ms']['median']}ms p95={r['timing_ms']['p95']}ms"
            )

    # 4. enabled_colors=["rojo"] en ambos detectores
    red_only = {}
    for det_name in ("hsv_rangos", "robusto"):
        rp = best_params if det_name == "robusto" else None
        red_only[det_name] = eval_config_on_items(
            all_items,
            detector=det_name,
            robust_params=rp,
            enabled_colors=["rojo"],
        )
        r = red_only[det_name]
        print(
            f"  [solo_rojo | {det_name:10s}] "
            f"R={r['by_color']['rojo']['tasa_correcto']:.1%} "
            f"neg_fp={r['negatives']['any_fp_rate']:.1%} "
            f"(R={r['negatives']['by_color']['rojo']} G={r['negatives']['by_color']['verde']} B={r['negatives']['by_color']['azul']})"
        )

    # 5. Hojas de contacto (64 casos aleatorios semilla fija + 30 peores fallos)
    rng = random.Random(args.seed)
    strata = {"rojo": [], "verde": [], "azul": [], "neg": []}
    for it in all_items:
        key = it["color"] if it["is_positive"] else "neg"
        if key in strata:
            strata[key].append(it)
    sample_items = []
    for key in ("rojo", "verde", "azul", "neg"):
        pool = list(strata[key])
        rng.shuffle(pool)
        sample_items.extend(pool[:16])  # 4 * 16 = 64 casos aleatorios estratificados
    sample_pairs = [
        (it, per_item_old[it["original"]], per_item_new[it["original"]])
        for it in sample_items
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    sheet_rand = args.out / "hoja_contacto_aleatorios_64.jpg"
    build_contact_sheet(sample_pairs, sheet_rand, cols=4)

    # 30 peores fallos del detector nuevo (incluyendo rojo, azul, verde y falsos positivos en negativos)
    worst_pool = []
    for it in all_items:
        nr = per_item_new[it["original"]]
        if it["is_positive"] and nr["outcome"] != "correcto_dominante":
            prio = 0 if it["color"] == "rojo" else (1 if it["color"] == "azul" else 2)
            worst_pool.append((prio, it["original"], it))
        elif it["is_negative"] and nr["outcome"] == "fp":
            worst_pool.append((0 if "azul" in nr["fp_colors"] else 1, it["original"], it))
    worst_pool.sort(key=lambda x: (x[0], x[1]))
    # Balancear: hasta 10 rojo, 10 azul, 5 verde, 5 negativos (o completar hasta 30)
    chosen_worst = []
    seen_orig = set()
    for target_kind, limit in (("rojo", 10), ("azul", 10), ("verde", 5), ("neg", 5)):
        c_added = 0
        for _, orig, it in worst_pool:
            if orig in seen_orig:
                continue
            k = it["color"] if it["is_positive"] else "neg"
            if k == target_kind:
                chosen_worst.append(it)
                seen_orig.add(orig)
                c_added += 1
                if c_added >= limit:
                    break
    for _, orig, it in worst_pool:
        if len(chosen_worst) >= 30:
            break
        if orig not in seen_orig:
            chosen_worst.append(it)
            seen_orig.add(orig)
    worst_pairs = [
        (it, per_item_old[it["original"]], per_item_new[it["original"]])
        for it in chosen_worst[:30]
    ]
    sheet_worst = args.out / "hoja_contacto_peores_30.jpg"
    build_contact_sheet(worst_pairs, sheet_worst, cols=3)

    summary = {
        "dataset_root": str(args.dataset),
        "total_items": len(all_items),
        "heldout_sessions": list(HELDOUT_SESSIONS),
        "limits": [
            "Sin verdad-terreno de cajas (métricas proxy: candidato único o dominante >=3x del color etiquetado).",
            "sesion_11 (luz de demo) no contiene figuras azules ni negativos.",
            "Sin validación física sobre el robot real.",
        ],
        "selected_grid_name": best_name,
        "selected_grid_params": best_params.__dict__,
        "grid_train_only": grid_results,
        "eval_full": eval_full,
        "enabled_colors_rojo": red_only,
        "contact_sheets": {
            "random_64": str(sheet_rand),
            "random_64_bytes": sheet_rand.stat().st_size if sheet_rand.exists() else 0,
            "worst_30": str(sheet_worst),
            "worst_30_bytes": sheet_worst.stat().st_size if sheet_worst.exists() else 0,
        },
    }
    out_json = args.out / "resumen_etapa3.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Etapa 3] Resumen guardado en {out_json}")
    print(
        f"  Hojas de contacto: {sheet_rand.name} ({sheet_rand.stat().st_size/1024:.0f} KB), "
        f"{sheet_worst.name} ({sheet_worst.stat().st_size/1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
