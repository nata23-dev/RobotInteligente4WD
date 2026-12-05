"""Calidad de recorte, galerías, regeneración de derivados y consistencia CNN (M14 Etapa 3b).

Estrictamente de solo lectura sobre el dataset real y ``models/current``.
Nunca modifica originales, etiquetas ni ``metadata/``.
Escribe derivados únicamente en ``--derivados`` (carpeta nueva fuera del dataset)
con un manifiesto ``manifest_derivados.jsonl`` que vincula cada derivado a su original.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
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

from ai.cnn_classifier import CNNClassifier
from ai.color_robusto import chromatic_mask
from ai.perception import PerceptionRobusta, RobustDetectorParams
from ai.preprocess import classifier_input, crop_from_box
from app.contracts import CLASS_LABELS, SHAPES
from app.models import Frame
from dataset.labels import resolve
from training.data import DOMINANCE, MAX_NEGATIVE_CROPS, _sidecar, locate, vision_config_for

DETECTOR_VERSION = "m14_robusto_borde_crop_refine_v1"
HELDOUT_SESSIONS = ("sesion_10", "sesion_11")


def _dominant_from_objects(valid_objects, label: str, color: str):
    negative = label == "no_objetivo"
    if negative and color == "sin_color":
        same = valid_objects
    else:
        same = [o for o in valid_objects if o.color == color]
    found = sorted(
        ((float(o.area), tuple(int(v) for v in o.box)) for o in same),
        key=lambda x: -x[0],
    )
    if negative and found:
        return [(b, "robusto") for _, b in found[:MAX_NEGATIVE_CROPS]], ""
    if len(found) == 1:
        return [(found[0][1], "robusto")], ""
    if len(found) > 1 and found[0][0] >= DOMINANCE * found[1][0]:
        return [(found[0][1], "robusto_dominante")], ""
    if found:
        return [], "varios_candidatos_sin_dominante"
    return [], "sin_candidato"


def _proxy_completeness(normalized: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Métrica proxy de completitud: fracción de la máscara cromática local contenida en la caja.

    Sin verdad-terreno de cajas: segmenta píxeles cromáticos en una ventana 1.6x alrededor
    de la caja y mide qué fracción cae dentro de ``box``.
    """
    h, w = normalized.shape[:2]
    bx, by, bw, bh = box
    pad_x = max(10, int(round(0.30 * bw)))
    pad_y = max(10, int(round(0.30 * bh)))
    wx0, wy0 = max(0, bx - pad_x), max(0, by - pad_y)
    wx1, wy1 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
    win = normalized[wy0:wy1, wx0:wx1]
    if win.size == 0:
        return 0.0
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:3].astype(np.float32) - 128.0
    bg_a = float(np.median(ab[:, :, 0]))
    bg_b = float(np.median(ab[:, :, 1]))
    chroma_rel = np.hypot(ab[:, :, 0] - bg_a, ab[:, :, 1] - bg_b)
    fg = chromatic_mask(hsv, s_min=38, v_min=28) & (chroma_rel >= 14.0)
    # Quedarse solo con componentes que intersectan la caja
    u8 = fg.astype(np.uint8) * 255
    n_lbl, labels = cv2.connectedComponents(u8, connectivity=8)
    if n_lbl <= 1:
        return 1.0
    ix0, iy0 = bx - wx0, by - wy0
    ix1, iy1 = ix0 + bw, iy0 + bh
    box_labels = set(np.unique(labels[iy0:iy1, ix0:ix1]).tolist())
    box_labels.discard(0)
    if not box_labels:
        return 0.0
    comp_mask = np.isin(labels, list(box_labels))
    total_px = int(np.count_nonzero(comp_mask))
    if total_px == 0:
        return 0.0
    inside_px = int(np.count_nonzero(comp_mask[iy0:iy1, ix0:ix1]))
    return float(inside_px) / float(total_px)


def _box_iou(a: tuple, b: tuple) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return float(inter) / float(max(1, union))


def _load_manual_annotations(ann_dir: Path | None) -> dict[str, tuple[int, int, int, int]]:
    """Carga cajas verdad-terreno manuales si existen (M18: evidencias/fase18_anotaciones/)."""
    if ann_dir is None or not ann_dir.is_dir():
        return {}
    out = {}
    for p in sorted(ann_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = data if isinstance(data, list) else data.get("annotations", [])
        for row in rows:
            if isinstance(row, dict) and "original" in row and "box" in row:
                box = row["box"]
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    out[str(row["original"])] = tuple(int(v) for v in box)
    return out


def _make_gallery_tile(
    normalized: np.ndarray,
    old_box: tuple | None,
    new_box: tuple | None,
    margin: float,
    title: str,
) -> np.ndarray:
    def _crop_thumb(box, label_txt, ok_color):
        if box is None:
            tile = np.full((128, 128, 3), 45, dtype=np.uint8)
            cv2.putText(tile, "SIN RECORTE", (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 230), 1, cv2.LINE_AA)
        else:
            crop, _ = crop_from_box(normalized, box, margin)
            tile = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (128, 18), ok_color, -1)
        cv2.putText(tile, label_txt[:22], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        return tile

    left = _crop_thumb(old_box, f"V:{title}", (70, 70, 140) if old_box else (40, 40, 170))
    right = _crop_thumb(new_box, f"N:{title}", (40, 130, 50) if new_box else (40, 40, 170))
    pair = np.hstack([left, right])
    return cv2.copyMakeBorder(pair, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(235, 235, 235))


def _save_gallery(tiles: list[np.ndarray], out_path: Path, cols: int = 4) -> None:
    if not tiles:
        return
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * th, cols * tw, 3), 235, dtype=np.uint8)
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 84])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"))
    ap.add_argument("--modelo", type=Path, default=Path(r"C:\RobotInteligente4WD_wt\Datos\models\current"))
    ap.add_argument("--derivados", type=Path, default=ROOT / "derivados_recortes_m14")
    ap.add_argument("--evidencia", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase14_percepcion")
    ap.add_argument("--anotaciones", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase18_anotaciones")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    dataset_root = args.dataset.resolve()
    derivados_root = args.derivados.resolve()
    if dataset_root == derivados_root or dataset_root in derivados_root.parents:
        raise ValueError("La carpeta --derivados debe estar FUERA del dataset original")

    manual_boxes = _load_manual_annotations(args.anotaciones)
    print(f"[Etapa 3b] Dataset={dataset_root} | Anotaciones manuales M18={len(manual_boxes)}")

    res = resolve(dataset_root)
    sidecar = _sidecar(dataset_root)
    clf = CNNClassifier.load(args.modelo) if args.modelo.is_dir() else None
    print(f"  CNN actual cargada: {clf is not None} ({args.modelo})")

    variants = ("viejo_locate", "nuevo_robusto", "nuevo_robusto_refinado")
    metrics = {
        v: {
            "pos_total": 0,
            "pos_with_crop": 0,
            "pos_by_color_total": Counter(),
            "pos_by_color_crop": Counter(),
            "pos_train_total": 0,
            "pos_train_crop": 0,
            "completeness": [],
            "border_touch": 0,
            "aspects": [],
            "aspect_bad": 0,
            "manual_ious": [],
            "neg_total": 0,
            "neg_with_crop": 0,
            "neg_crops_total": 0,
        }
        for v in variants
    }

    derivados_crops_dir = derivados_root / "crops"
    derivados_crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    gallery_candidates = []  # (orig, session, color, margin, norm, old_box, new_box, comp_old, comp_new)
    consistency_pairs = []  # (true_label, old_x, new_x, session, color)

    for rec in res.records:
        if rec.get("source") != "camara_real" or rec.get("review_state") != "aceptada":
            continue
        if not rec.get("file_exists", True):
            continue
        orig = rec["original"]
        session = str(rec.get("session"))
        label = rec.get("shape")
        color = str(rec.get("color"))
        is_pos = label in SHAPES
        is_neg = label == "no_objetivo"
        if not (is_pos or is_neg):
            continue

        path = dataset_root / orig
        data = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        sha = hashlib.sha256(data).hexdigest()
        tr = (sidecar.get(orig) or {}).get("transform") or {}
        cfg_base = vision_config_for(tr)
        margin = float(tr.get("crop_margin", cfg_base["crop_margin"]))

        # 1) Viejo locate
        norm, boxes_old, reason_old = locate(img, tr, label, color)

        # 2) Nuevo robusto (sin crop_refine, con filtro borde_o_grande)
        cfg_rob = copy.deepcopy(cfg_base)
        cfg_rob["detector"] = "robusto"
        cfg_rob["reject"]["enabled"] = True
        cfg_rob["reject"]["border_or_oversize_enabled"] = True
        res_rob = PerceptionRobusta(cfg_rob, robust_params=RobustDetectorParams()).process(
            Frame(0, time.monotonic(), img, 0.0, "offline", "camara_real")
        )
        valid_rob = [o for o in res_rob.observation.objects if o.valid]
        boxes_rob, reason_rob = _dominant_from_objects(valid_rob, label, color)

        # 3) Nuevo robusto + crop_refine
        cfg_ref = copy.deepcopy(cfg_rob)
        cfg_ref["crop_refine"]["enabled"] = True
        cfg_ref["crop_refine"]["pad_ratio"] = 0.06
        cfg_ref["crop_refine"]["expand_connected"] = True
        res_ref = PerceptionRobusta(cfg_ref, robust_params=RobustDetectorParams()).process(
            Frame(0, time.monotonic(), img, 0.0, "offline", "camara_real")
        )
        valid_ref = [o for o in res_ref.observation.objects if o.valid]
        boxes_ref, reason_ref = _dominant_from_objects(valid_ref, label, color)

        h, w = norm.shape[:2]
        by_v = {
            "viejo_locate": boxes_old,
            "nuevo_robusto": boxes_rob,
            "nuevo_robusto_refinado": boxes_ref,
        }

        comp_old_val = None
        comp_new_val = None
        for vname, blist in by_v.items():
            m = metrics[vname]
            if is_pos:
                m["pos_total"] += 1
                m["pos_by_color_total"][color] += 1
                if session not in HELDOUT_SESSIONS:
                    m["pos_train_total"] += 1
                if blist:
                    box = blist[0][0]
                    bx, by, bw, bh = box
                    m["pos_with_crop"] += 1
                    m["pos_by_color_crop"][color] += 1
                    if session not in HELDOUT_SESSIONS:
                        m["pos_train_crop"] += 1
                    comp = _proxy_completeness(norm, box)
                    m["completeness"].append(comp)
                    if vname == "viejo_locate":
                        comp_old_val = comp
                    elif vname == "nuevo_robusto_refinado":
                        comp_new_val = comp
                    if bx <= 0 or by <= 0 or bx + bw >= w or by + bh >= h:
                        m["border_touch"] += 1
                    asp = float(bw) / float(max(1, bh))
                    m["aspects"].append(asp)
                    if not (0.35 <= asp <= 2.85):
                        m["aspect_bad"] += 1
                    if orig in manual_boxes:
                        m["manual_ious"].append(_box_iou(box, manual_boxes[orig]))
            else:
                m["neg_total"] += 1
                if blist:
                    m["neg_with_crop"] += 1
                    m["neg_crops_total"] += len(blist)

        # Guardar derivados (nuevo_robusto_refinado)
        for idx, (box, bsrc) in enumerate(boxes_ref):
            crop, bounds = crop_from_box(norm, box, margin)
            rel_crop = f"crops/{session}/{label}_{color}_{Path(orig).stem}_{idx}.png"
            out_file = derivados_root / rel_crop
            out_file.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_file), crop)
            manifest_rows.append(
                {
                    "derived": rel_crop,
                    "original": orig,
                    "original_sha256": sha,
                    "session": session,
                    "label": label,
                    "color": color,
                    "review_state": str(rec.get("review_state")),
                    "captured_utc": rec.get("captured_utc"),
                    "flags": list(rec.get("flags") or ()),
                    "index_in_photo": idx,
                    "box": list(box),
                    "crop_bounds": list(bounds),
                    "crop_margin": margin,
                    "crop_px": int(min(crop.shape[:2])),
                    "image_shape": [int(h), int(w)],
                    "box_source": f"{bsrc}_refinado",
                    "detector_version": DETECTOR_VERSION,
                }
            )

        if is_pos:
            old_b = boxes_old[0][0] if boxes_old else None
            new_b = boxes_ref[0][0] if boxes_ref else None
            gallery_candidates.append(
                (orig, session, color, margin, norm, old_b, new_b, comp_old_val, comp_new_val)
            )
            if clf is not None and old_b is not None and new_b is not None:
                c_old, _ = crop_from_box(norm, old_b, margin)
                c_new, _ = crop_from_box(norm, new_b, margin)
                consistency_pairs.append(
                    (
                        label,
                        classifier_input(c_old, clf.spec),
                        classifier_input(c_new, clf.spec),
                        session,
                        color,
                    )
                )

    # Escribir manifiesto de derivados
    manifest_path = derivados_root / "manifest_derivados.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    # Galerías antiguo vs nuevo: 48 pares aleatorios (semilla fija) + 30 peores
    rng = random.Random(args.seed)
    pool = list(gallery_candidates)
    rng.shuffle(pool)
    rand_tiles = [
        _make_gallery_tile(norm, ob, nb, m, f"{s} {c}")
        for (_, s, c, m, norm, ob, nb, _, _) in pool[:48]
    ]
    gal_rand = args.evidencia / "galeria_recortes_48.jpg"
    _save_gallery(rand_tiles, gal_rand, cols=4)

    # 30 peores: priorizar positivos donde nuevo o viejo tiene baja completitud o falta recorte
    def _worst_key(item):
        _, _, _, _, _, ob, nb, co, cn = item
        if nb is None:
            return (0, 0.0)
        if co is not None and cn is not None:
            return (1, min(co, cn))
        return (2, cn if cn is not None else 0.0)

    worst_sorted = sorted(gallery_candidates, key=_worst_key)[:30]
    worst_tiles = [
        _make_gallery_tile(norm, ob, nb, m, f"{s} {c}")
        for (_, s, c, m, norm, ob, nb, _, _) in worst_sorted
    ]
    gal_worst = args.evidencia / "galeria_recortes_peores_30.jpg"
    _save_gallery(worst_tiles, gal_worst, cols=3)

    # Consistencia entrenamiento/servicio con CNN actual
    consistency_summary = {"available": False}
    if clf is not None and consistency_pairs:
        x_old = np.stack([p[1] for p in consistency_pairs], axis=0)
        x_new = np.stack([p[2] for p in consistency_pairs], axis=0)
        probs_old = clf.predict_inputs(x_old)
        probs_new = clf.predict_inputs(x_new)
        pred_old = probs_old.argmax(axis=1)
        pred_new = probs_new.argmax(axis=1)
        true_idx = np.array([CLASS_LABELS.index(p[0]) for p in consistency_pairs])
        conf_old = probs_old.max(axis=1)
        conf_new = probs_new.max(axis=1)
        agree = float(np.mean(pred_old == pred_new))
        acc_old = float(np.mean(pred_old == true_idx))
        acc_new = float(np.mean(pred_new == true_idx))
        disagree_pairs = Counter()
        for po, pn in zip(pred_old, pred_new):
            if po != pn:
                disagree_pairs[f"{CLASS_LABELS[po]} -> {CLASS_LABELS[pn]}"] += 1
        by_color_cons = {}
        for col in ("rojo", "verde", "azul"):
            idxs = [i for i, p in enumerate(consistency_pairs) if p[4] == col]
            if idxs:
                by_color_cons[col] = {
                    "n": len(idxs),
                    "agreement": round(float(np.mean(pred_old[idxs] == pred_new[idxs])), 4),
                    "acc_old": round(float(np.mean(pred_old[idxs] == true_idx[idxs])), 4),
                    "acc_new": round(float(np.mean(pred_new[idxs] == true_idx[idxs])), 4),
                }
        consistency_summary = {
            "available": True,
            "model_dir": str(args.modelo),
            "n_compared": len(consistency_pairs),
            "agreement_rate": round(agree, 4),
            "prediction_change_rate": round(1.0 - agree, 4),
            "shape_accuracy_old_crops": round(acc_old, 4),
            "shape_accuracy_new_crops": round(acc_new, 4),
            "accuracy_delta_pp": round((acc_new - acc_old) * 100.0, 2),
            "mean_conf_old": round(float(np.mean(conf_old)), 4),
            "mean_conf_new": round(float(np.mean(conf_new)), 4),
            "mean_abs_conf_diff": round(float(np.mean(np.abs(conf_new - conf_old))), 4),
            "by_color": by_color_cons,
            "top_changes": dict(disagree_pairs.most_common(10)),
        }

    def _summarize_variant(m: dict) -> dict:
        comp = np.array(m["completeness"], dtype=np.float64) if m["completeness"] else np.array([0.0])
        asp = np.array(m["aspects"], dtype=np.float64) if m["aspects"] else np.array([1.0])
        out = {
            "pos_total": m["pos_total"],
            "pos_with_crop": m["pos_with_crop"],
            "pos_crop_rate": round(m["pos_with_crop"] / max(1, m["pos_total"]), 4),
            "pos_train_crop_rate": round(m["pos_train_crop"] / max(1, m["pos_train_total"]), 4),
            "pos_by_color": {
                c: {
                    "with_crop": int(m["pos_by_color_crop"][c]),
                    "total": int(m["pos_by_color_total"][c]),
                    "rate": round(m["pos_by_color_crop"][c] / max(1, m["pos_by_color_total"][c]), 4),
                }
                for c in ("rojo", "verde", "azul")
            },
            "proxy_completeness_median": round(float(np.median(comp)), 4),
            "proxy_completeness_mean": round(float(np.mean(comp)), 4),
            "proxy_completeness_p10": round(float(np.percentile(comp, 10)), 4),
            "border_touch_rate": round(m["border_touch"] / max(1, m["pos_with_crop"]), 4),
            "aspect_median": round(float(np.median(asp)), 3),
            "aspect_p05": round(float(np.percentile(asp, 5)), 3),
            "aspect_p95": round(float(np.percentile(asp, 95)), 3),
            "aspect_bad_rate": round(m["aspect_bad"] / max(1, m["pos_with_crop"]), 4),
            "neg_total": m["neg_total"],
            "neg_with_crop": m["neg_with_crop"],
            "neg_crop_rate": round(m["neg_with_crop"] / max(1, m["neg_total"]), 4),
            "neg_crops_total": m["neg_crops_total"],
        }
        if m["manual_ious"]:
            ious = np.array(m["manual_ious"], dtype=np.float64)
            out["manual_gt_iou_n"] = len(ious)
            out["manual_gt_iou_mean"] = round(float(np.mean(ious)), 4)
            out["manual_gt_iou_median"] = round(float(np.median(ious)), 4)
        return out

    report = {
        "detector_version": DETECTOR_VERSION,
        "dataset_root": str(dataset_root),
        "derivados_root": str(derivados_root),
        "derived_crops_count": len(manifest_rows),
        "manual_annotations_used": len(manual_boxes),
        "limits": [
            "Sin verdad-terreno de cajas (métricas proxy declaradas; listo para leer evidencias/fase18_anotaciones/ cuando exista)."
            if not manual_boxes
            else f"Evaluado con {len(manual_boxes)} cajas verdad-terreno de M18.",
            "La CNN actual (models/current) se entrenó con recortes del localizador viejo; activar recortes nuevos en vivo sin reentrenar introduce desajuste de distribución.",
        ],
        "variants": {v: _summarize_variant(metrics[v]) for v in variants},
        "cnn_consistency": consistency_summary,
        "galleries": {
            "random_48": str(gal_rand),
            "random_48_bytes": gal_rand.stat().st_size if gal_rand.exists() else 0,
            "worst_30": str(gal_worst),
            "worst_30_bytes": gal_worst.stat().st_size if gal_worst.exists() else 0,
        },
    }
    out_json = args.evidencia / "resumen_etapa3b_recortes.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (derivados_root / "resumen_derivados.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for v in variants:
        rv = report["variants"][v]
        print(
            f"  [{v:22s}] pos_crop={rv['pos_crop_rate']:.1%} "
            f"(R={rv['pos_by_color']['rojo']['rate']:.1%} G={rv['pos_by_color']['verde']['rate']:.1%} B={rv['pos_by_color']['azul']['rate']:.1%}) "
            f"comp_med={rv['proxy_completeness_median']:.3f} comp_mean={rv['proxy_completeness_mean']:.3f} "
            f"borde={rv['border_touch_rate']:.1%} neg_crop={rv['neg_crop_rate']:.1%}"
        )
    if consistency_summary.get("available"):
        c = consistency_summary
        print(
            f"  [Consistencia CNN actual] n={c['n_compared']} acuerdo={c['agreement_rate']:.1%} "
            f"cambio={c['prediction_change_rate']:.1%} acc_viejo={c['shape_accuracy_old_crops']:.1%} "
            f"acc_nuevo={c['shape_accuracy_new_crops']:.1%} delta={c['accuracy_delta_pp']:+.2f}pp"
        )
    print(f"[Etapa 3b] Derivados={len(manifest_rows)} en {derivados_root} | Resumen={out_json}")


if __name__ == "__main__":
    main()
