"""Propone y evalúa (solo lectura) el perfil HSV M11b a partir de S1–S9 + S12 + S13.

No activa el perfil, no escribe en configuración de la app y no modifica
``evidencias/fase10_hsv/perfil_propuesto.json``.

Protocolo sin fuga:
- Calibración: exclusivamente píxeles de figura de los bloques de ENTRENAMIENTO
  de sesiones 1–9, 12 y 13 (nunca validación, nunca s10 consumida, nunca s11).
- Evaluación en bloques retenidos (no usados para calibrar): positivos de los
  bloques de validación de S1–S9 + S12 + S13 (evaluados con ``ai.perception.Perception``
  sobre fotogramas completos).
- Evaluación externa: ``sesion_11`` (84 positivos: 50 rojo, 34 verde, 0 azul;
  0 negativos) medida una sola vez al final sin ningún ajuste sobre ella.
- Evaluación de falsos positivos: todos los negativos aceptados (``no_objetivo``,
  desglosados en global, ``sin_color`` puro fondo y detecciones en colores ajenos
  al distractor etiquetado, especialmente falsos azules).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.color_robusto import (
    ColorCalibration,
    ColorPrototype,
    fit_calibration,
    overlap_report,
    resolve_hsv_overlaps,
)
from ai.perception import Perception
from app.contracts import COLORS, SHAPES
from app.models import Frame
from app.vision_config import (
    dataset_defaults,
    defaults as vision_defaults,
    validate as validate_vision,
)
from dataset.labels import resolve
from scripts.calibrar_hsv_dataset import assert_outside_dataset, build_proposed_profile
from training.data import DOMINANCE, _sidecar, vision_config_for
from training.fc_metrics import rate

CAL_SESSIONS = tuple(f"sesion_{i:02d}" for i in range(1, 10)) + ("sesion_12", "sesion_13")
EXTERNAL_SESSION = "sesion_11"
FLOOR_SEARCH_ROI = [0.0, 0.42, 1.0, 0.54]  # [x, y, w, h] -> y en [0.42, 0.96]


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    union = float(aw * ah + bw * bh) - inter
    return inter / max(1.0, union)


def _load_manifest_splits(manifest_csv: Path) -> tuple[dict[str, dict], dict[str, tuple[int, int, int, int]]]:
    """Lee asignación de subconjunto y cajas de referencia (solo lectura del manifiesto local)."""
    by_orig: dict[str, dict] = {}
    ref_box: dict[str, tuple[int, int, int, int]] = {}
    with manifest_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            orig = row["foto_original"]
            if orig not in by_orig or (row.get("archivo") and not row.get("motivo_exclusion")):
                by_orig[orig] = row
            if row.get("caja") and not row.get("motivo_exclusion"):
                try:
                    box = tuple(int(v) for v in json.loads(row["caja"]))
                    if len(box) == 4:
                        ref_box[orig] = box
                except (ValueError, TypeError):
                    pass
    return by_orig, ref_box


def build_detector_hsv_from_calibration(cal: ColorCalibration) -> tuple[dict[str, list[list[int]]], ColorCalibration]:
    """Deriva rangos HSV para el detector en vivo a partir de ``cal`` (solo bloques train).

    Ajustes basados en la física del detector ``Perception`` (sin tocar s11):
    - Techos ``S_max = 255, V_max = 255`` para no recortar figuras bien iluminadas.
    - Rojo: doble tramo circular ``[0..10]`` y ``[h_lo..179]`` para cubrir rojo
      bajo luz cálida y luz fría.
    - Verde: ampliado hasta ``h_hi`` (cubriendo verde bajo luz fría/tenue) con
      ``h_lo <= 45`` para seguir detectando verde bajo luz neutra/cálida, ``S_min``
      y ``V_min`` calibrados para luz baja.
    - Azul: ``H_min`` separado del verde (brecha ≥ 2 unidades H) y ``S_min`` /
      ``V_min`` elevados (a partir de ``s_p05`` y ``v_p05`` de figuras azules)
      para rechazar fondos/sombras oscuros azulados.
    """
    clean = resolve_hsv_overlaps(cal)
    p_r = clean.prototypes["rojo"]
    p_g = clean.prototypes["verde"]
    p_b = clean.prototypes["azul"]

    # Rojo: mantener tramo alto calibrado (p05..179) + tramo bajo clásico 0..10
    r_high_lo = min(155, min(r[0] for r in p_r.hsv_ranges if r[0] >= 120) if any(r[0] >= 120 for r in p_r.hsv_ranges) else 150)
    r_s0 = max(65, int(round(p_r.s_p05)) - 6)
    r_v0 = max(48, int(round(p_r.v_p05)) - 8)
    rojo_ranges = [
        [0, r_s0, r_v0, 10, 255, 255],
        [int(r_high_lo), r_s0, r_v0, 179, 255, 255],
    ]

    # Verde: cubrir verde tradicional (>=45) y verde frío/baja luz hasta h_hi (<=96)
    g_hi = min(96, max(r[3] for r in p_g.hsv_ranges))
    g_s0 = max(55, min(72, int(round(p_g.s_p05)) - 14))
    g_v0 = max(38, min(52, int(round(p_g.v_p05)) - 16))
    verde_ranges = [[45, int(g_s0), int(g_v0), int(g_hi), 255, 255]]

    # Azul: separado del verde por al menos 3 unidades H; S_min y V_min más altos
    # para eliminar falsos azules de sombras/paredes/sillas bajo luz fría.
    b_lo = max(int(g_hi) + 3, min(r[0] for r in p_b.hsv_ranges))
    b_hi = max(128, max(r[3] for r in p_b.hsv_ranges))
    b_s0 = max(95, int(round(p_b.s_p05)))
    b_v0 = max(55, int(round(p_b.v_p05)))
    azul_ranges = [[int(b_lo), int(b_s0), int(b_v0), int(b_hi), 255, 255]]

    hsv_dict = {"rojo": rojo_ranges, "verde": verde_ranges, "azul": azul_ranges}
    updated_protos = {}
    for c in COLORS:
        p = clean.prototypes[c]
        updated_protos[c] = ColorPrototype(
            **{**p.__dict__, "hsv_ranges": tuple(tuple(r) for r in hsv_dict[c])}
        )
    return hsv_dict, ColorCalibration(updated_protos)


def _make_cfg(base_cfg: dict, tuning: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for k, v in tuning.items():
        if k in cfg and k != "overlays":
            cfg[k] = copy.deepcopy(v)
    return cfg


def _eval_detector_on_frames(
    items: list[dict],
    tuning: dict,
    ref_boxes: dict[str, tuple[int, int, int, int]],
) -> dict:
    """Evalúa ``ai.perception.Perception`` con ``tuning`` sobre fotogramas completos."""
    pos_counts = {c: Counter() for c in COLORS}
    neg_all = Counter()
    neg_sin_color = Counter()
    neg_wrong_color = Counter()
    neg_by_color_fp = Counter()

    for it in items:
        cfg = _make_cfg(it["cfg"], tuning)
        res = Perception(cfg).process(Frame(0, time.monotonic(), it["image"], 0.0, "offline", "camara_real"))
        objs = [o for o in res.observation.objects if o.valid]
        label = it["shape"]
        color = it["color"]

        if label == "no_objetivo":
            neg_all["n"] += 1
            if objs:
                neg_all["any_fp"] += 1
            detected_colors = {o.color for o in objs if o.color in COLORS}
            for dc in detected_colors:
                neg_by_color_fp[dc] += 1
            if color == "sin_color":
                neg_sin_color["n"] += 1
                if objs:
                    neg_sin_color["any_fp"] += 1
                for dc in detected_colors:
                    neg_sin_color[f"fp_{dc}"] += 1
            else:
                neg_wrong_color["n"] += 1
                # Falso positivo de un color distinto al distractor etiquetado
                wrong_cols = [dc for dc in detected_colors if dc != color]
                if wrong_cols:
                    neg_wrong_color["any_wrong_color"] += 1
                if "azul" in wrong_cols:
                    neg_wrong_color["false_blue_on_non_blue_neg"] += 1
            continue

        st = pos_counts[color]
        st["n"] += 1
        same = sorted(
            ((float(o.area), tuple(int(v) for v in o.box)) for o in objs if o.color == color),
            key=lambda x: -x[0],
        )
        other = [o for o in objs if o.color != color]
        if same:
            st["any_correct_color"] += 1
        dominant_box = None
        if len(same) == 1:
            dominant_box = same[0][1]
        elif len(same) > 1 and same[0][0] >= DOMINANCE * same[1][0]:
            dominant_box = same[0][1]

        if dominant_box is not None:
            st["dominant_correct"] += 1
            ref = ref_boxes.get(it["original"])
            if ref is not None:
                st["with_ref_n"] += 1
                if _iou(dominant_box, ref) >= 0.20:
                    st["dominant_iou_ok"] += 1
        elif same:
            st["multi_no_dominant"] += 1
        else:
            st["no_candidate"] += 1
        if other:
            st["has_other_color_fp"] += 1

    per_color = {}
    tot_n = tot_dom = tot_any = tot_iou_ok = tot_ref = 0
    for c in COLORS:
        st = pos_counts[c]
        n = st["n"]
        tot_n += n
        tot_dom += st["dominant_correct"]
        tot_any += st["any_correct_color"]
        tot_iou_ok += st["dominant_iou_ok"]
        tot_ref += st["with_ref_n"]
        per_color[c] = {
            "n": n,
            "dominant_correct": rate(st["dominant_correct"], n),
            "any_correct_color": rate(st["any_correct_color"], n),
            "dominant_iou_ge_020_given_ref": rate(st["dominant_iou_ok"], st["with_ref_n"]),
            "multi_no_dominant": st["multi_no_dominant"],
            "no_candidate": st["no_candidate"],
            "has_other_color_fp": rate(st["has_other_color_fp"], n),
        }

    return {
        "positives_total": {
            "n": tot_n,
            "dominant_correct": rate(tot_dom, tot_n),
            "any_correct_color": rate(tot_any, tot_n),
            "dominant_iou_ge_020_given_ref": rate(tot_iou_ok, tot_ref),
        },
        "positives_by_color": per_color,
        "negatives": {
            "all_n": neg_all["n"],
            "any_detection": rate(neg_all["any_fp"], neg_all["n"]),
            "by_detected_color": {c: rate(neg_by_color_fp[c], neg_all["n"]) for c in COLORS},
            "sin_color_background_only": {
                "n": neg_sin_color["n"],
                "any_fp": rate(neg_sin_color["any_fp"], neg_sin_color["n"]),
                "by_color": {c: rate(neg_sin_color[f"fp_{c}"], neg_sin_color["n"]) for c in COLORS},
            },
            "colored_distractors_wrong_color_fp": {
                "n": neg_wrong_color["n"],
                "any_wrong_color": rate(neg_wrong_color["any_wrong_color"], neg_wrong_color["n"]),
                "false_blue_on_non_blue_neg": rate(
                    neg_wrong_color["false_blue_on_non_blue_neg"], neg_wrong_color["n"]
                ),
            },
        },
    }


def run(dataset_root: Path, export_data_dir: Path, evidence_dir: Path) -> dict:
    dataset_root = Path(dataset_root).resolve()
    export_data_dir = Path(export_data_dir).resolve()
    evidence_dir = Path(evidence_dir).resolve()
    assert_outside_dataset(evidence_dir, dataset_root)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    cv2.setNumThreads(1)
    by_orig, ref_boxes = _load_manifest_splits(export_data_dir / "manifiesto.csv")

    # 1. Calibrar EXCLUSIVAMENTE con recortes de bloques de ENTRENAMIENTO de S1..S9 + S12 + S13
    cal_set = set(CAL_SESSIONS)
    crops_by_color = {c: [] for c in COLORS}
    cal_counts = Counter()
    cal_sessions_used = set()
    for orig, row in by_orig.items():
        if (
            row.get("subconjunto") == "entrenamiento"
            and not row.get("motivo_exclusion")
            and row.get("archivo")
            and row.get("forma") in SHAPES
            and row.get("sesion") in cal_set
        ):
            crop = cv2.imread(str(export_data_dir / row["archivo"]))
            if crop is not None:
                crops_by_color[row["color"]].append(crop)
                cal_counts[row["color"]] += 1
                cal_sessions_used.add(row["sesion"])

    raw_cal = fit_calibration(crops_by_color, seg_mode="lab_kmeans", hue_pad=2.0, sv_pad=8)
    hsv_live, live_cal = build_detector_hsv_from_calibration(raw_cal)
    ov_raw = overlap_report(raw_cal)
    ov_live = overlap_report(live_cal)

    # Construir perfil propuesto compatible con app/vision_config.py (INACTIVO)
    proposed_json = build_proposed_profile(
        live_cal,
        ov_raw,
        name="Calibrado datos S1-S9+S12-S13 (propuesto M11b)",
    )
    proposed_json["calibration_sessions"] = sorted(cal_sessions_used)
    proposed_json["calibration_scope"] = (
        "Exclusivamente bloques de entrenamiento de S1-S9 + S12 + S13 "
        "(sin bloques de validación, sin s10 consumida y sin s11 externa)."
    )
    proposed_json["calibration_crop_counts"] = dict(sorted(cal_counts.items()))
    proposed_json["nota"] = (
        "Perfil HSV propuesto en M11b (INACTIVO). Verde ampliado para luz baja/fría "
        "(H 45-96, S>=g_s0, V>=g_v0) y azul endurecido en S/V mínimos (H 99-128, S>=95, V>=55) "
        "para reducir falsos positivos en fondos oscuros azulados. NO activado ni escrito en la "
        "configuración de la app; requiere validación física bajo luz de demostración."
    )
    proposed_json["recommended_optional_floor_roi"] = {
        "enabled": True,
        "rect": FLOOR_SEARCH_ROI,
        "nota": "ROI opcional de suelo [x=0.0, y=0.42, w=1.0, h=0.54] que elimina techo/sillas/paredes superiores.",
    }
    # Validar que el tuning cumple exactamente el esquema de app/vision_config.py
    test_full_cfg = vision_defaults()
    for k, v in proposed_json["profile_entry"]["tuning"].items():
        if k in test_full_cfg:
            test_full_cfg[k] = copy.deepcopy(v)
    validate_vision(test_full_cfg, dataset_defaults())

    # 2. Cargar fotogramas reales (solo lectura) para evaluar los perfiles en el detector real
    res = resolve(dataset_root)
    sidecar = _sidecar(dataset_root)
    accepted = [
        r for r in res.records
        if r.get("source") == "camara_real" and r.get("review_state") == "aceptada"
    ]

    val_blocks_originals = {
        orig for orig, row in by_orig.items()
        if row.get("subconjunto") == "validacion"
        and row.get("sesion") in cal_set
    }
    # Incluir también positivos de bloques no usados para calibrar: todos los de validacion (S1-S9+S12+S13)
    val_items = []
    s11_items = []
    neg_items = []

    for r in accepted:
        orig = r["original"]
        ses = str(r["session"])
        sh = r["shape"]
        col = str(r["color"])
        in_val = (orig in val_blocks_originals) and (sh in SHAPES)
        in_s11 = (ses == EXTERNAL_SESSION) and (sh in SHAPES)
        in_neg = (sh == "no_objetivo")
        if not (in_val or in_s11 or in_neg):
            continue
        img = cv2.imdecode(np.frombuffer((dataset_root / orig).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        tr = (sidecar.get(orig) or {}).get("transform") or {}
        item = {
            "original": orig,
            "session": ses,
            "shape": sh,
            "color": col,
            "cfg": vision_config_for(tr),
            "image": img,
        }
        if in_val:
            val_items.append(item)
        if in_s11:
            s11_items.append(item)
        if in_neg:
            neg_items.append(item)

    base_tuning = {
        k: copy.deepcopy(vision_defaults()[k])
        for k in proposed_json["profile_entry"]["tuning"]
    }
    s1_s9_path = ROOT / "evidencias" / "fase10_hsv" / "perfil_propuesto.json"
    s1_s9_tuning = json.loads(s1_s9_path.read_text(encoding="utf-8-sig"))["profile_entry"]["tuning"]
    m11b_tuning = copy.deepcopy(proposed_json["profile_entry"]["tuning"])
    m11b_roi_tuning = copy.deepcopy(m11b_tuning)
    m11b_roi_tuning["search_roi"] = {"enabled": True, "rect": list(FLOOR_SEARCH_ROI)}

    profiles = [
        ("original_vigente", base_tuning),
        ("propuesto_fase10_s1_s9", s1_s9_tuning),
        ("propuesto_m11b_hsv", m11b_tuning),
        ("propuesto_m11b_hsv_con_roi_suelo", m11b_roi_tuning),
    ]

    evaluation = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "evidence_level": "medido en dataset real (solo lectura); cero validación física",
        "calibration_sessions": sorted(cal_sessions_used),
        "calibration_crop_counts": dict(sorted(cal_counts.items())),
        "overlap_raw": ov_raw,
        "overlap_live": ov_live,
        "hsv_ranges_proposed": hsv_live,
        "eval_counts": {
            "validation_blocks_positives": len(val_items),
            "validation_blocks_by_color": dict(sorted(Counter(it["color"] for it in val_items).items())),
            "external_s11_positives": len(s11_items),
            "external_s11_by_color": dict(sorted(Counter(it["color"] for it in s11_items).items())),
            "external_s11_negatives": 0,
            "negatives_total": len(neg_items),
            "negatives_by_color": dict(sorted(Counter(it["color"] for it in neg_items).items())),
        },
        "s11_limitation": (
            "sesion_11 contiene 50 rojo, 34 verde, 0 azul y 0 negativos; se midió una sola vez "
            "sin ajustar parámetros sobre ella. No evalúa azul ni tasa de falsos positivos."
        ),
        "profiles": {},
    }

    for pname, tuning in profiles:
        evaluation["profiles"][pname] = {
            "validation_blocks": _eval_detector_on_frames(val_items, tuning, ref_boxes),
            "external_s11": _eval_detector_on_frames(s11_items, tuning, ref_boxes),
            "negatives": _eval_detector_on_frames(neg_items, tuning, ref_boxes)["negatives"],
        }

    proposed_json["evaluation_summary"] = {
        k: {
            "val_dominant": v["validation_blocks"]["positives_total"]["dominant_correct"],
            "val_by_color": {c: v["validation_blocks"]["positives_by_color"][c]["dominant_correct"] for c in COLORS},
            "s11_dominant": v["external_s11"]["positives_total"]["dominant_correct"],
            "s11_by_color": {c: v["external_s11"]["positives_by_color"][c]["dominant_correct"] for c in COLORS},
            "neg_sin_color_fp": v["negatives"]["sin_color_background_only"]["any_fp"],
            "neg_false_blue_non_blue": v["negatives"]["colored_distractors_wrong_color_fp"]["false_blue_on_non_blue_neg"],
        }
        for k, v in evaluation["profiles"].items()
    }

    (evidence_dir / "perfil_hsv_propuesto.json").write_text(
        json.dumps(proposed_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (evidence_dir / "evaluacion_perfil_hsv.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return evaluation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / ".tools" / "snapshot_m11b")
    parser.add_argument("--export-data", type=Path, default=ROOT / "exportacion_colab" / "m11b" / "Data")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "evidencias" / "fase13b_recorte")
    args = parser.parse_args(argv)
    ev = run(args.dataset_root, args.export_data, args.evidence_dir)
    print(json.dumps(ev["hsv_ranges_proposed"], indent=2))
    for pname, res in ev["profiles"].items():
        val_t = res["validation_blocks"]["positives_total"]["dominant_correct"]
        s11_t = res["external_s11"]["positives_total"]["dominant_correct"]
        vb = {c: res["validation_blocks"]["positives_by_color"][c]["dominant_correct"]["p"] for c in COLORS}
        sb = {c: res["external_s11"]["positives_by_color"][c]["dominant_correct"]["p"] for c in COLORS}
        n_bg = res["negatives"]["sin_color_background_only"]["any_fp"]
        n_fb = res["negatives"]["colored_distractors_wrong_color_fp"]["false_blue_on_non_blue_neg"]
        print(f"\n[{pname}]")
        print(f"  VAL dom: {val_t['k']}/{val_t['n']} ({val_t['p']}) by_col={vb}")
        print(f"  S11 dom: {s11_t['k']}/{s11_t['n']} ({s11_t['p']}) by_col={sb}")
        print(f"  NEG bg_sin_color fp: {n_bg['k']}/{n_bg['n']} ({n_bg['p']}); false_blue_on_non_blue_neg: {n_fb['k']}/{n_fb['n']} ({n_fb['p']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
