"""Simulación de umbrales de confirmación y consenso temporal N/M (M20, §2.3).

Simula la regla real de la aplicación (``CNNClassifier.decide`` +
``ai.shape_consensus.ShapeConsensus``) sobre secuencias de cuadros consecutivos reales
(ráfagas cronológicas por sesión y combinación) sin modificar ningún umbral de la
aplicación ni ``autonomy.local.json``.

Solo lectura sobre ``dataset/`` y ``models/``.
Distingue explícitamente:
* Selección/curva de operación en particiones válidas sin fuga.
* Medición única al final sobre ``sesion_11`` (vía predicciones OOF LOSO de ``_m2e``,
  únicas sin fuga para ``sesion_11``), con sus limitaciones (sin azul ni negativos).
* Nunca usa ``sesion_10`` ni ``sesion_11`` para ajustar umbrales ni temperatura.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.cnn_classifier import CNNClassifier
from ai.shape_consensus import ShapeConsensus, vote
from app.contracts import (
    CLASS_LABELS,
    SHAPES,
    UNKNOWN_LABEL,
    ModelIdentity,
    ObservationIdentity,
    ShapeClassification,
)
from scripts.evaluar_calibracion_cnn import (
    apply_temperature,
    extract_logits_and_probs,
    fit_temperature,
    probs_to_log_probs,
    wilson_ci,
)
from training.data import build_samples

# Cuadrícula declarada de antemano (nunca ajustada a posteriori)
CONFIDENCE_GRID = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
MARGIN_GRID = (0.10, 0.20, 0.30, 0.40, 0.55)
CONSENSUS_GRID = ((1, 1), (2, 3), (3, 5), (4, 5), (4, 6))
TARGET_FALSE_CONF_RATE = 0.02
DEFAULT_BURST_GAP_S = 5.0


def _parse_utc(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def build_real_bursts(
    samples: list,
    probs: np.ndarray,
    burst_gap_s: float = DEFAULT_BURST_GAP_S,
) -> list[dict]:
    """Agrupa muestras reales en ráfagas consecutivas por ``(session, label, color)``.

    Cada ráfaga contiene cuadros ordenados cronológicamente con salto <= ``burst_gap_s`` s.
    """
    grouped: dict[tuple[str, str, str], list[tuple[float, str, int, object, np.ndarray]]] = defaultdict(list)
    for idx, (s, p) in enumerate(zip(samples, probs)):
        t = _parse_utc(s.captured_utc)
        t_sort = t if t is not None else float(idx)
        grouped[(s.session, s.label, s.color)].append((t_sort, s.original, s.index_in_photo, s, p))

    bursts: list[dict] = []
    for (session, label, color), items in sorted(grouped.items()):
        items.sort(key=lambda row: (row[0], row[1], row[2]))
        current: list[tuple] = []
        last_t: float | None = None
        for row in items:
            t_cur = row[0]
            if current and last_t is not None and (t_cur - last_t) > burst_gap_s:
                bursts.append({
                    "session": session,
                    "true_label": label,
                    "color": color,
                    "frames": current,
                })
                current = []
            current.append(row)
            last_t = t_cur
        if current:
            bursts.append({
                "session": session,
                "true_label": label,
                "color": color,
                "frames": current,
            })
    return bursts


def decide_frame(probs: np.ndarray, conf_thr: float, margin_thr: float) -> tuple[str, float, float, bool]:
    """Regla idéntica a ``CNNClassifier.decide`` para un vector de probabilidades."""
    order = np.argsort(-probs, kind="stable")
    top = float(probs[order[0]])
    second = float(probs[order[1]])
    confidence = min(1.0, max(0.0, top))
    margin = min(1.0, max(0.0, top - second))
    best = CLASS_LABELS[int(order[0])]
    if confidence < conf_thr or margin < margin_thr:
        return UNKNOWN_LABEL, confidence, margin, False
    return best, confidence, margin, True


def simulate_operating_point(
    bursts: list[dict],
    conf_thr: float,
    margin_thr: float,
    consensus_n: int,
    consensus_m: int,
    model_identity: ModelIdentity | None = None,
) -> dict:
    """Simula ``ShapeConsensus`` real sobre ráfagas consecutivas reales.

    Evalúa en dos niveles complementarios:
    1. **Por ráfaga/track**: alimenta cada cuadro consecutivo de la ráfaga al
       ``ShapeConsensus`` real; registra la primera confirmación emitida (si la hay).
       Mide directamente si el robot confirmaría una etiqueta correcta o errónea.
    2. **Por ventana deslizante de longitud M** (en ráfagas con >= M cuadros):
       aplica ``ai.shape_consensus.vote`` sobre cada ventana contigua de M cuadros.
    """
    if model_identity is None:
        model_identity = ModelIdentity("sim", "0" * 64, "pp1-sim")

    # 1. Simulación por ráfaga/track usando ShapeConsensus real
    total_tracks = 0
    pos_tracks = 0
    neg_tracks = 0
    tracks_confirmed = 0
    tracks_correct = 0
    tracks_false_conf = 0
    tracks_fc_neg_as_shape = 0
    tracks_fc_wrong_shape = 0
    tracks_fc_cyl_cube = 0
    tracks_rejected = 0
    per_class_tracks: dict[str, dict[str, int]] = {
        c: {"total": 0, "confirmed": 0, "correct": 0, "false_conf": 0, "abstained": 0}
        for c in CLASS_LABELS
    }

    # 2. Simulación por ventanas contiguas de longitud M usando vote()
    win_total = 0
    win_pos = 0
    win_neg = 0
    win_confirmed = 0
    win_correct = 0
    win_false_conf = 0
    win_fc_neg_as_shape = 0
    win_fc_wrong_shape = 0
    win_fc_cyl_cube = 0

    for b_idx, burst in enumerate(bursts):
        true_label = burst["true_label"]
        frames = burst["frames"]
        if len(frames) < consensus_n:
            # Una ráfaga más corta que N nunca podría confirmar; la contamos igual en tracks
            pass

        total_tracks += 1
        per_class_tracks[true_label]["total"] += 1
        if true_label in SHAPES:
            pos_tracks += 1
        else:
            neg_tracks += 1

        sc = ShapeConsensus(
            model=model_identity,
            consensus_n=consensus_n,
            consensus_m=consensus_m,
            min_crop_px=1,
            max_age_s=3600.0,
        )
        confirmed_label = None
        rejected_flag = False
        frame_decisions = []

        for f_idx, (_t, _orig, _idx_p, _sample, probs) in enumerate(frames):
            lbl, conf, marg, acc = decide_frame(probs, conf_thr, margin_thr)
            frame_decisions.append((lbl, acc))
            obs = ObservationIdentity(
                generation="sim-m20",
                vision_revision=1,
                provenance="fixture_prueba",
                frame_id=f_idx + 1,
                received_at=float(f_idx) * 0.2,
                content_digest=f"{b_idx:08x}{f_idx:08x}",
            )
            cls_obj = ShapeClassification(
                identity=obs,
                track_id=1,
                label=lbl,
                probs={name: float(v) for name, v in zip(CLASS_LABELS, probs)},
                confidence=conf,
                margin=marg,
                accepted=acc,
                reason="sim",
                model=model_identity,
                inference_ms=0.0,
            )
            ts = sc.update(obs, track_id=1, crop_px=64, classification=cls_obj, now=float(f_idx) * 0.2)
            if confirmed_label is None and ts.state == "confirmada":
                confirmed_label = ts.label
            if ts.state == "rechazada":
                rejected_flag = True

        if confirmed_label is not None:
            tracks_confirmed += 1
            per_class_tracks[true_label]["confirmed"] += 1
            if confirmed_label == true_label:
                tracks_correct += 1
                per_class_tracks[true_label]["correct"] += 1
            else:
                tracks_false_conf += 1
                per_class_tracks[true_label]["false_conf"] += 1
                if true_label == "no_objetivo":
                    tracks_fc_neg_as_shape += 1
                else:
                    tracks_fc_wrong_shape += 1
                    if {true_label, confirmed_label} == {"cubo", "cilindro"}:
                        tracks_fc_cyl_cube += 1
        else:
            per_class_tracks[true_label]["abstained"] += 1
            if rejected_flag and true_label == "no_objetivo":
                tracks_rejected += 1

        # Ventanas contiguas de tamaño M
        if len(frame_decisions) >= consensus_m:
            for start in range(0, len(frame_decisions) - consensus_m + 1):
                win = frame_decisions[start : start + consensus_m]
                acc_labels = [lbl for lbl, acc in win if acc]
                state, w_label, _agree = vote(acc_labels, consensus_n, consensus_m, len(win))
                win_total += 1
                if true_label in SHAPES:
                    win_pos += 1
                else:
                    win_neg += 1
                if state == "confirmada":
                    win_confirmed += 1
                    if w_label == true_label:
                        win_correct += 1
                    else:
                        win_false_conf += 1
                        if true_label == "no_objetivo":
                            win_fc_neg_as_shape += 1
                        else:
                            win_fc_wrong_shape += 1
                            if {true_label, w_label} == {"cubo", "cilindro"}:
                                win_fc_cyl_cube += 1

    def pack_rates(
        total: int,
        positives: int,
        negatives: int,
        confirmed: int,
        correct: int,
        false_conf: int,
        fc_neg: int,
        fc_wrong: int,
        fc_cyl_cube: int,
    ) -> dict:
        fc_over_total = (false_conf / total) if total > 0 else 0.0
        fc_over_total_ci = list(wilson_ci(false_conf, total))
        fc_over_conf = (false_conf / confirmed) if confirmed > 0 else None
        fc_over_conf_ci = list(wilson_ci(false_conf, confirmed)) if confirmed > 0 else [0.0, 1.0]
        correct_rate_pos = (correct / positives) if positives > 0 else 0.0
        correct_rate_pos_ci = list(wilson_ci(correct, positives))
        meets_point_total = (confirmed > 0) and (fc_over_total <= TARGET_FALSE_CONF_RATE)
        meets_point_conf = (confirmed > 0) and (fc_over_conf is not None and fc_over_conf <= TARGET_FALSE_CONF_RATE)
        meets_wilson_total = (confirmed > 0) and (fc_over_total_ci[1] <= TARGET_FALSE_CONF_RATE)
        meets_wilson_conf = (confirmed > 0) and (fc_over_conf_ci[1] <= TARGET_FALSE_CONF_RATE)
        return {
            "total": total,
            "positives": positives,
            "negatives": negatives,
            "confirmed": confirmed,
            "correct_confirmations": correct,
            "false_confirmations": false_conf,
            "fc_negative_as_shape": fc_neg,
            "fc_wrong_shape": fc_wrong,
            "fc_cilindro_cubo": fc_cyl_cube,
            "correct_confirmation_rate_over_positives": float(correct_rate_pos),
            "correct_confirmation_rate_wilson95": correct_rate_pos_ci,
            "false_confirmation_rate_over_total": float(fc_over_total),
            "false_confirmation_rate_over_total_wilson95": fc_over_total_ci,
            "false_confirmation_rate_over_confirmed": None if fc_over_conf is None else float(fc_over_conf),
            "false_confirmation_rate_over_confirmed_wilson95": fc_over_conf_ci,
            "meets_2pct_point_over_total": bool(meets_point_total),
            "meets_2pct_point_over_confirmed": bool(meets_point_conf),
            "meets_2pct_wilson95_upper_over_total": bool(meets_wilson_total),
            "meets_2pct_wilson95_upper_over_confirmed": bool(meets_wilson_conf),
        }

    per_class_out = {}
    for c, d in per_class_tracks.items():
        tot = d["total"]
        per_class_out[c] = {
            **d,
            "correct_rate": (d["correct"] / tot) if tot > 0 else 0.0,
            "correct_rate_wilson95": list(wilson_ci(d["correct"], tot)),
            "false_conf_rate": (d["false_conf"] / tot) if tot > 0 else 0.0,
            "false_conf_rate_wilson95": list(wilson_ci(d["false_conf"], tot)),
        }

    return {
        "confidence": float(conf_thr),
        "margin": float(margin_thr),
        "consensus_n": int(consensus_n),
        "consensus_m": int(consensus_m),
        "tracks": pack_rates(
            total_tracks, pos_tracks, neg_tracks, tracks_confirmed, tracks_correct,
            tracks_false_conf, tracks_fc_neg_as_shape, tracks_fc_wrong_shape, tracks_fc_cyl_cube,
        ),
        "tracks_per_class": per_class_out,
        "windows_M": pack_rates(
            win_total, win_pos, win_neg, win_confirmed, win_correct,
            win_false_conf, win_fc_neg_as_shape, win_fc_wrong_shape, win_fc_cyl_cube,
        ),
    }


def sweep_grid(
    bursts: list[dict],
    conf_grid=CONFIDENCE_GRID,
    margin_grid=MARGIN_GRID,
    consensus_grid=CONSENSUS_GRID,
    model_identity: ModelIdentity | None = None,
) -> dict:
    """Barre todas las combinaciones predeclaradas y resume qué puntos cumplen <= 2 %."""
    points = []
    for cn, cm in consensus_grid:
        for conf in conf_grid:
            for marg in margin_grid:
                points.append(
                    simulate_operating_point(bursts, conf, marg, cn, cm, model_identity=model_identity)
                )

    def best_meeting(points_list, section: str, flag: str):
        eligible = [p for p in points_list if p[section][flag]]
        if not eligible:
            return None
        eligible.sort(
            key=lambda p: (
                -p[section]["correct_confirmation_rate_over_positives"],
                p[section]["false_confirmation_rate_over_total"],
                -p["confidence"],
            )
        )
        return eligible[0]

    demo_point = next(
        (p for p in points if p["confidence"] == 0.60 and p["margin"] == 0.20
         and p["consensus_n"] == 3 and p["consensus_m"] == 5),
        None,
    )
    m2d_point = next(
        (p for p in points if p["confidence"] == 0.75 and p["margin"] == 0.55
         and p["consensus_n"] == 3 and p["consensus_m"] == 5),
        None,
    )

    burst_lengths = [len(b["frames"]) for b in bursts]
    return {
        "n_bursts": len(bursts),
        "n_frames_total": sum(burst_lengths),
        "burst_length_min": min(burst_lengths) if burst_lengths else 0,
        "burst_length_median": float(np.median(burst_lengths)) if burst_lengths else 0.0,
        "burst_length_max": max(burst_lengths) if burst_lengths else 0,
        "bursts_ge_5_frames": sum(1 for l in burst_lengths if l >= 5),
        "bursts_by_label": dict(Counter(b["true_label"] for b in bursts)),
        "grid_size": len(points),
        "summary": {
            "tracks_count_meeting_2pct_point_over_total": sum(
                1 for p in points if p["tracks"]["meets_2pct_point_over_total"]
            ),
            "tracks_count_meeting_2pct_point_over_confirmed": sum(
                1 for p in points if p["tracks"]["meets_2pct_point_over_confirmed"]
            ),
            "tracks_count_meeting_2pct_wilson95_over_total": sum(
                1 for p in points if p["tracks"]["meets_2pct_wilson95_upper_over_total"]
            ),
            "tracks_count_meeting_2pct_wilson95_over_confirmed": sum(
                1 for p in points if p["tracks"]["meets_2pct_wilson95_upper_over_confirmed"]
            ),
            "windows_count_meeting_2pct_point_over_total": sum(
                1 for p in points if p["windows_M"]["meets_2pct_point_over_total"]
            ),
            "windows_count_meeting_2pct_wilson95_over_total": sum(
                1 for p in points if p["windows_M"]["meets_2pct_wilson95_upper_over_total"]
            ),
            "windows_count_meeting_2pct_wilson95_over_confirmed": sum(
                1 for p in points if p["windows_M"]["meets_2pct_wilson95_upper_over_confirmed"]
            ),
            "best_tracks_point_over_total": best_meeting(points, "tracks", "meets_2pct_point_over_total"),
            "best_tracks_point_over_confirmed": best_meeting(points, "tracks", "meets_2pct_point_over_confirmed"),
            "best_tracks_wilson95_over_total": best_meeting(points, "tracks", "meets_2pct_wilson95_upper_over_total"),
            "best_tracks_wilson95_over_confirmed": best_meeting(points, "tracks", "meets_2pct_wilson95_upper_over_confirmed"),
            "best_windows_wilson95_over_total": best_meeting(points, "windows_M", "meets_2pct_wilson95_upper_over_total"),
            "best_windows_wilson95_over_confirmed": best_meeting(points, "windows_M", "meets_2pct_wilson95_upper_over_confirmed"),
            "demo_manual_060_020_3de5": demo_point,
            "m2d_metadata_075_055_3de5": m2d_point,
        },
        "operating_curve": points,
    }


def run_threshold_calibration(
    datos_root: Path,
    out_dir: Path,
    burst_gap_s: float = DEFAULT_BURST_GAP_S,
) -> dict:
    dataset_root = datos_root / "dataset"
    models_root = datos_root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    clf_eval = CNNClassifier.load(models_root / "m2d-20261203-eval-s42-forma-color")
    clf_final_m2d = CNNClassifier.load(models_root / "m2d-20261203-final-forma-color")

    build = build_samples(
        dataset_root,
        profile="final_nueve",
        spec=clf_eval.spec,
        keep_normalized=False,
        accepted_only=True,
        exclude_unreviewed_sessions=False,
    )
    by_key = {s.key: s for s in build.samples}

    # Cargar partición de validación de m2d-eval para ajustar T* (NUNCA s10 ni s11)
    eval_dir = models_root / "m2d-20261203-eval-s42-forma-color"
    with open(eval_dir / "predicciones_validation.csv", encoding="utf-8") as fh:
        val_keys = [f"{r['original']}#{r['indice']}" for r in csv.DictReader(fh)]
    val_samples = [by_key[k] for k in val_keys if k in by_key]
    x_val = np.stack([s.x for s in val_samples], axis=0)
    y_val = np.asarray([s.y for s in val_samples], dtype=int)
    p_val_raw, logits_val, _ = extract_logits_and_probs(clf_eval, x_val, eval_dir)
    t_fit = fit_temperature(logits_val, y_val)
    t_star = t_fit["temperature"]

    # Partición no vista s12 + s13 (capturadas 2026-12-04 después de crear m2d)
    s12_13 = [s for s in build.samples if s.session in ("sesion_12", "sesion_13")]
    x_s12_13 = np.stack([s.x for s in s12_13], axis=0)
    p_eval_s12_13_raw, logits_eval_s12_13, _ = extract_logits_and_probs(clf_eval, x_s12_13, eval_dir)
    p_eval_s12_13_cal = apply_temperature(logits_eval_s12_13, t_star)

    final_dir = models_root / "m2d-20261203-final-forma-color"
    p_fin_s12_13_raw, _logits_fin, _ = extract_logits_and_probs(clf_final_m2d, x_s12_13, final_dir)

    bursts_eval_raw = build_real_bursts(s12_13, p_eval_s12_13_raw, burst_gap_s=burst_gap_s)
    bursts_eval_cal = build_real_bursts(s12_13, p_eval_s12_13_cal, burst_gap_s=burst_gap_s)
    bursts_fin_raw = build_real_bursts(s12_13, p_fin_s12_13_raw, burst_gap_s=burst_gap_s)

    sweep_eval_raw = sweep_grid(bursts_eval_raw, model_identity=clf_eval.identity)
    sweep_eval_cal = sweep_grid(bursts_eval_cal, model_identity=clf_eval.identity)
    sweep_fin_raw = sweep_grid(bursts_fin_raw, model_identity=clf_final_m2d.identity)

    # Medición ÚNICA al final sobre sesion_11 (vía _m2e/loso OOF, únicas predicciones sin fuga en s11)
    # Nunca se usa sesion_11 para ajustar ni seleccionar.
    loso_dir = models_root / "_m2e/loso/base-8fd99271c6/s42"
    external_s11_report = None
    if (loso_dir / "sesion_11.npz").is_file():
        with np.load(loso_dir / "sesion_11.npz", allow_pickle=False) as z:
            keys_s11 = [str(k) for k in z["keys"]]
            probs_s11_raw = np.asarray(z["forma_60"], dtype=np.float64)
        s11_samples, s11_probs = [], []
        for k, pr in zip(keys_s11, probs_s11_raw):
            if k in by_key:
                s11_samples.append(by_key[k])
                s11_probs.append(pr)
        s11_probs_arr = np.asarray(s11_probs, dtype=np.float64)
        bursts_s11 = build_real_bursts(s11_samples, s11_probs_arr, burst_gap_s=burst_gap_s)

        # Evaluar ÚNICAMENTE puntos fijos predeclarados (demo manual, m2d metadata y mejor de s12+s13 si existe)
        fixed_points = [
            ("cuadro_unico_060_020_1de1", 0.60, 0.20, 1, 1),
            ("cuadro_unico_075_055_1de1", 0.75, 0.55, 1, 1),
            ("demo_manual_060_020_3de5", 0.60, 0.20, 3, 5),
            ("m2d_metadata_075_055_3de5", 0.75, 0.55, 3, 5),
            ("estricto_090_040_3de5", 0.90, 0.40, 3, 5),
        ]
        best_cand = sweep_eval_raw["summary"].get("best_tracks_point_over_confirmed")
        if best_cand is not None:
            fixed_points.append((
                "candidato_desde_s12_s13",
                best_cand["confidence"],
                best_cand["margin"],
                best_cand["consensus_n"],
                best_cand["consensus_m"],
            ))
        eval_s11_points = {}
        for tag, c_thr, m_thr, cn, cm in fixed_points:
            eval_s11_points[tag] = simulate_operating_point(bursts_s11, c_thr, m_thr, cn, cm)
        external_s11_report = {
            "source": "_m2e/loso/base-8fd99271c6/s42/sesion_11.npz (OOF sin fuga; única fuente sin fuga para s11)",
            "measured_once_at_end": True,
            "never_used_for_tuning": True,
            "limitations": (
                "sesion_11 (n=52) NO contiene color azul ni clase no_objetivo (0 negativos). "
                "No puede medir tasa de falsos positivos sobre distractores ni rendimiento en azul."
            ),
            "n_frames": len(s11_samples),
            "n_bursts": len(bursts_s11),
            "bursts_by_label": dict(Counter(b["true_label"] for b in bursts_s11)),
            "evaluated_points": eval_s11_points,
        }

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_level": "calculado sobre secuencias de cuadros reales (simulación offline de ShapeConsensus; sin robot ni cámara en vivo)",
        "target_false_confirmation_rate": TARGET_FALSE_CONF_RATE,
        "burst_gap_s": burst_gap_s,
        "grid": {
            "confidence": list(CONFIDENCE_GRID),
            "margin": list(MARGIN_GRID),
            "consensus_n_m": [list(pair) for pair in CONSENSUS_GRID],
        },
        "current_model_note": (
            "El modelo current (colab-m11b-final-v1) se entrenó sin datos retenidos (s01..s13); "
            "no puede calibrarse ni evaluarse sobre secuencias de Datos sin fuga. Sus umbrales en "
            "metadata.json son 1.0/1.0 (target_met=false, abstención total)."
        ),
        "temperature_fit_for_m2d_eval": {
            "fitted_on": "validation (bloques sesion_01..08, n=96)",
            **t_fit,
        },
        "sweeps": {
            "m2d_eval_unseen_s12_s13_raw": sweep_eval_raw,
            "m2d_eval_unseen_s12_s13_temp_calibrated": sweep_eval_cal,
            "m2d_final_unseen_s12_s13_raw": sweep_fin_raw,
        },
        "external_s11_final_check": external_s11_report,
    }

    out_path = out_dir / "calibracion_umbrales_confirmacion.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datos",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos"),
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias/fase20_umbrales",
    )
    parser.add_argument("--burst-gap-s", type=float, default=DEFAULT_BURST_GAP_S)
    args = parser.parse_args(argv)
    rep = run_threshold_calibration(args.datos, args.salida, burst_gap_s=args.burst_gap_s)
    print(f"Simulación de umbrales guardada en: {args.salida / 'calibracion_umbrales_confirmacion.json'}")
    for name, sw in rep["sweeps"].items():
        s = sw["summary"]
        print(
            f"  [{name}] bursts={sw['n_bursts']}, frames={sw['n_frames_total']} | "
            f"tracks<=2%(pt/tot)={s['tracks_count_meeting_2pct_point_over_total']}, "
            f"tracks<=2%(pt/conf)={s['tracks_count_meeting_2pct_point_over_confirmed']}, "
            f"tracks<=2%(W95/conf)={s['tracks_count_meeting_2pct_wilson95_over_confirmed']}, "
            f"win<=2%(W95/conf)={s['windows_count_meeting_2pct_wilson95_over_confirmed']}"
        )
        demo = s["demo_manual_060_020_3de5"]
        if demo:
            tr = demo["tracks"]
            print(
                f"    Demo 0.60/0.20 (3/5): conf={tr['confirmed']}/{tr['total']}, "
                f"ok={tr['correct_confirmations']}/{tr['positives']} ({tr['correct_confirmation_rate_over_positives']:.3f}), "
                f"FC={tr['false_confirmations']} (neg={tr['fc_negative_as_shape']}, wrong={tr['fc_wrong_shape']}, cyl<->cub={tr['fc_cilindro_cubo']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
