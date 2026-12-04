"""Evaluación reproducible y calibración de la CNN (M20, §2.2).

Solo lectura sobre ``dataset/`` y ``models/``: nunca escribe en el worktree de datos.
Carga cada modelo con el ejecutor real de la aplicación (``ai.cnn_classifier``) y el
mismo preprocesado/recorte que en vivo (``training.data.build_samples`` +
``ai.preprocess.classifier_input``).

Calcula sobre las particiones válidas sin fuga:
* Paridad numérica contra artefactos/predicciones guardadas (ONNX y NPZ).
* Matriz de confusión, exactitud, macro-F1, precisión y sensibilidad por clase.
* Diagrama de fiabilidad (bins), ECE, MCE, NLL y Brier score.
* Escalado de temperatura ajustado EXCLUSIVAMENTE en validación (nunca en prueba
  externa ni en sesiones reservadas).
* Intervalos de confianza al 95 % por remuestreo bootstrap determinista con semilla.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.cnn_classifier import (
    CNNClassifier,
    NumpyBackend,
    SELF_CHECK_TOLERANCE,
    self_check_input,
    softmax,
)
from app.contracts import CLASS_LABELS, SHAPES
from training.data import build_samples

PARITY_TOLERANCE = 1e-3
DEFAULT_N_BINS = 10
DEFAULT_N_BOOT = 1000
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# Métricas puras, calibración y bootstrap (sin TensorFlow ni SciPy)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Intervalo de confianza de Wilson al 95 % para una proporción k/n."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < n_classes and 0 <= yp < n_classes:
            cm[int(yt), int(yp)] += 1
    return cm


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_LABELS,
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = int(len(y_true))
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    acc = float((y_true == y_pred).mean()) if n > 0 else 0.0
    per_class = {}
    f1_present = []
    f1_all = []
    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx])
        support = int(cm[idx, :].sum())
        pred_pos = int(cm[:, idx].sum())
        prec = tp / pred_pos if pred_pos > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_all.append(f1)
        if support > 0:
            f1_present.append(f1)
        per_class[name] = {
            "support": support,
            "predicted": pred_pos,
            "tp": tp,
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "recall_wilson95": list(wilson_ci(tp, support)),
            "precision_wilson95": list(wilson_ci(tp, pred_pos)),
        }
    return {
        "n": n,
        "accuracy": acc,
        "accuracy_wilson95": list(wilson_ci(int((y_true == y_pred).sum()), n)),
        "macro_f1": float(np.mean(f1_all)) if f1_all else 0.0,
        "macro_f1_present_classes": float(np.mean(f1_present)) if f1_present else 0.0,
        "per_class": per_class,
        "confusion": cm.tolist(),
    }


def nll_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def reliability_diagram(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
) -> dict:
    """Diagrama de fiabilidad uniforme en [0, 1] + ECE y MCE."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n = int(len(y_true))
    if n == 0:
        return {"n": 0, "n_bins": n_bins, "ece": 0.0, "mce": 0.0, "bins": []}
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_conf = float(confs[mask].mean())
            acc = float(correct[mask].mean())
            gap = abs(acc - mean_conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            mean_conf = None
            acc = None
            gap = None
        bins.append({
            "bin": i,
            "lower": lo,
            "upper": hi,
            "count": cnt,
            "mean_confidence": mean_conf,
            "accuracy": acc,
            "abs_gap": gap,
        })
    return {
        "n": n,
        "n_bins": n_bins,
        "ece": float(ece),
        "mce": float(mce),
        "mean_confidence": float(confs.mean()),
        "empirical_accuracy": float(correct.mean()),
        "bins": bins,
    }


def probs_to_log_probs(probs: np.ndarray) -> np.ndarray:
    """Convierte probabilidades a log-probabilidades (equivalente a logits salvo constante)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return np.log(p)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Aplica escalado de temperatura ``softmax(logits / T)``."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"Temperatura inválida: {temperature}")
    return softmax(np.asarray(logits, dtype=np.float64) / float(temperature))


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 10.0,
) -> dict:
    """Ajusta el escalar de temperatura T minimizando NLL (búsqueda gruesa + sección áurea).

    Determinista y sin dependencias externas (solo NumPy).
    """
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    if len(y_true) == 0:
        raise ValueError("No se puede ajustar temperatura con 0 muestras")

    def loss(t: float) -> float:
        return nll_score(y_true, apply_temperature(logits, t))

    grid = np.geomspace(t_min, t_max, 200)
    losses = [loss(float(t)) for t in grid]
    best_i = int(np.argmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])

    # Refinamiento por sección áurea en escala logarítmica
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = math.log(lo), math.log(hi)
    c = b - (b - a) * invphi
    d = a + (b - a) * invphi
    fc, fd = loss(math.exp(c)), loss(math.exp(d))
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * invphi
            fc = loss(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * invphi
            fd = loss(math.exp(d))
    best_t = math.exp(0.5 * (a + b))
    nll_before = loss(1.0)
    nll_after = loss(best_t)
    return {
        "temperature": float(best_t),
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "n_fit": int(len(y_true)),
    }


def bootstrap_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    n_bins: int = DEFAULT_N_BINS,
    class_names: tuple[str, ...] = CLASS_LABELS,
) -> dict:
    """Intervalos de confianza al 95 % por remuestreo bootstrap (con semilla)."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)
    eces = np.empty(n_boot, dtype=np.float64)
    nlls = np.empty(n_boot, dtype=np.float64)
    briers = np.empty(n_boot, dtype=np.float64)
    n_classes = len(class_names)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pr = probs[idx]
        yp = np.argmax(pr, axis=1)
        accs[b] = float((yt == yp).mean())
        cm = confusion_matrix(yt, yp, n_classes)
        f1_list = []
        for c in range(n_classes):
            tp = cm[c, c]
            sup = cm[c, :].sum()
            pp = cm[:, c].sum()
            p_c = tp / pp if pp > 0 else 0.0
            r_c = tp / sup if sup > 0 else 0.0
            f1_list.append((2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0)
        f1s[b] = float(np.mean(f1_list))
        eces[b] = reliability_diagram(yt, pr, n_bins=n_bins)["ece"]
        nlls[b] = nll_score(yt, pr)
        briers[b] = brier_score(yt, pr)

    def summarize(arr: np.ndarray) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"ci95": [float(lo), float(hi)], "std": float(np.std(arr, ddof=1))}

    return {
        "n_boot": n_boot,
        "seed": seed,
        "accuracy": summarize(accs),
        "macro_f1": summarize(f1s),
        "ece": summarize(eces),
        "nll": summarize(nlls),
        "brier": summarize(briers),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = DEFAULT_N_BINS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    class_names: tuple[str, ...] = CLASS_LABELS,
) -> dict:
    """Resumen completo de métricas, calibración y bootstrap para un vector de probabilidades."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)
    cls = classification_metrics(y_true, y_pred, class_names=class_names)
    rel = reliability_diagram(y_true, probs, n_bins=n_bins)
    boot = bootstrap_metrics(
        y_true, probs, n_boot=n_boot, seed=seed, n_bins=n_bins, class_names=class_names
    )
    return {
        "classification": cls,
        "calibration": {
            "ece": rel["ece"],
            "mce": rel["mce"],
            "nll": nll_score(y_true, probs),
            "brier": brier_score(y_true, probs),
            "mean_confidence": rel["mean_confidence"],
            "empirical_accuracy": rel["empirical_accuracy"],
            "bins": rel["bins"],
        },
        "bootstrap": boot,
    }


# ---------------------------------------------------------------------------
# Inferencia con el ejecutor de la aplicación y verificación de paridad
# ---------------------------------------------------------------------------


def extract_logits_and_probs(clf: CNNClassifier, x_batch: np.ndarray, model_dir: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Ejecuta el clasificador real (ONNX) y obtiene logits exactos con NumpyBackend.

    Devuelve ``(probs_onnx, logits_npz, max_abs_delta_onnx_vs_npz)``.
    """
    probs_onnx, _ = clf.predict_heads(x_batch)
    npz_path = model_dir / "weights.npz"
    if npz_path.is_file():
        np_backend = NumpyBackend(npz_path)
        pooled = np_backend._pooled(x_batch)
        logits_npz = (pooled @ np_backend.dense[0] + np_backend.dense[1]).astype(np.float64)
        probs_npz = softmax(logits_npz)
        max_delta = float(np.max(np.abs(probs_onnx - probs_npz))) if len(x_batch) else 0.0
    else:
        logits_npz = probs_to_log_probs(probs_onnx)
        max_delta = 0.0
    return probs_onnx, logits_npz, max_delta


def check_model_self_parity(model_dir: Path) -> dict:
    """Carga el modelo con CNNClassifier.load y verifica paridad self_check y ONNX vs NPZ."""
    clf = CNNClassifier.load(model_dir)
    sc_x = self_check_input(clf.spec.size, clf.spec.num_channels)[None]
    probs_onnx, _ = clf.predict_heads(sc_x)
    expected = np.asarray(clf.metadata["self_check"]["probs"], dtype=np.float64)
    delta_self = float(np.max(np.abs(probs_onnx[0] - expected)))
    npz_delta = None
    npz_path = model_dir / "weights.npz"
    if npz_path.is_file():
        np_backend = NumpyBackend(npz_path)
        probs_npz, _ = np_backend.predict_heads(sc_x)
        npz_delta = float(np.max(np.abs(probs_onnx[0] - probs_npz[0])))
    return {
        "model_dir": model_dir.name,
        "version": clf.metadata["version"],
        "artifact_sha256": clf.metadata["artifact"]["sha256"],
        "has_color": clf.has_color,
        "thresholds_in_metadata": clf.metadata["thresholds"],
        "self_check_max_abs_delta": delta_self,
        "self_check_within_tolerance": delta_self <= SELF_CHECK_TOLERANCE,
        "onnx_vs_npz_self_check_delta": npz_delta,
        "onnx_vs_npz_within_tolerance": (npz_delta is None or npz_delta <= PARITY_TOLERANCE),
    }


def _load_saved_csv(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _csv_key(row: dict) -> str:
    return f"{row['original']}#{row['indice']}"


def run_evaluation(
    datos_root: Path,
    out_dir: Path,
    n_bins: int = DEFAULT_N_BINS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict:
    dataset_root = datos_root / "dataset"
    models_root = datos_root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verificación de paridad y carga de todos los modelos ejecutables
    runnable_names = [
        "current",
        "colab-m11b-final-v1",
        "m2d-20261203-eval-s42-forma-color",
        "m2d-20261203-final-forma-color",
        "current_prev_antes_colab",
    ]
    parity_checks = {}
    for name in runnable_names:
        mdir = models_root / name
        if (mdir / "metadata.json").is_file():
            parity_checks[name] = check_model_self_parity(mdir)

    # 2. Construir muestras reales con la normalización/recorte exactos de la aplicación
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

    results: dict = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "datos_root": str(datos_root),
        "evidence_level": "calculado sobre datos reales (solo lectura; sin cámara en vivo ni robot)",
        "parity_tolerance": PARITY_TOLERANCE,
        "bootstrap_config": {"n_boot": n_boot, "seed": seed, "n_bins": n_bins},
        "model_self_parity": parity_checks,
        "models": {},
    }

    # --- A) current / colab-m11b-final-v1 (SIN datos retenidos) ---
    colab_metrics = json.loads((models_root / "colab-m11b-final-v1/metricas.json").read_text(encoding="utf-8"))
    results["models"]["current (colab-m11b-final-v1)"] = {
        "evaluation_allowed": False,
        "reason": (
            "Entrenado sin datos retenidos (no_holdout=true) con las 13 sesiones "
            "sesion_01..sesion_13 (n=1025). Evaluarlo sobre cualquier sesión de Datos "
            "constituiría fuga de datos."
        ),
        "identical_to": "colab-m11b-final-v1",
        "artifact_sha256": parity_checks["current"]["artifact_sha256"],
        "thresholds_in_metadata": parity_checks["current"]["thresholds_in_metadata"],
        "thresholds_target_met": colab_metrics["thresholds"].get("target_met"),
        "historical_reference_previous_colab_model": {
            "warning": "Métricas guardadas en metricas.json del modelo PREVIO de Colab (cuyos pesos no están en Datos/models).",
            "validation_n200": {
                "n": colab_metrics["previous_model_validation"]["n"],
                "accuracy": colab_metrics["previous_model_validation"]["accuracy"],
                "macro_f1": colab_metrics["previous_model_validation"]["macro_f1"],
                "accuracy_wilson95": colab_metrics["previous_model_validation"]["accuracy_wilson95"],
            },
            "external_s11_n56": {
                "n": colab_metrics["previous_model_external_s11"]["n"],
                "accuracy": colab_metrics["previous_model_external_s11"]["metrics"]["accuracy"],
                "macro_f1": colab_metrics["previous_model_external_s11"]["metrics"]["macro_f1"],
                "limitations": colab_metrics["previous_model_external_s11"]["limitations"],
            },
        },
    }

    # --- B) m2d-20261203-eval-s42-forma-color ---
    eval_dir = models_root / "m2d-20261203-eval-s42-forma-color"
    val_rows = _load_saved_csv(eval_dir / "predicciones_validation.csv")
    test_rows = _load_saved_csv(eval_dir / "predicciones_test.csv")

    def infer_csv_partition(rows: list[dict], clf: CNNClassifier, mdir: Path) -> dict:
        matched = []
        missing = []
        saved_probs = []
        for r in rows:
            k = _csv_key(r)
            s = by_key.get(k)
            if s is None:
                missing.append(k)
                continue
            matched.append(s)
            saved_probs.append([float(r[f"p_{c}"]) for c in CLASS_LABELS])
        x_batch = np.stack([s.x for s in matched], axis=0)
        y_true = np.asarray([s.y for s in matched], dtype=int)
        probs_onnx, logits_npz, delta_onnx_npz = extract_logits_and_probs(clf, x_batch, mdir)
        saved_arr = np.asarray(saved_probs, dtype=np.float64)
        delta_saved = float(np.max(np.abs(probs_onnx - saved_arr)))
        argmax_agree = float((np.argmax(probs_onnx, axis=1) == np.argmax(saved_arr, axis=1)).mean())
        return {
            "samples": matched,
            "missing_keys": missing,
            "y_true": y_true,
            "probs": probs_onnx,
            "logits": logits_npz,
            "parity": {
                "n_matched": len(matched),
                "n_missing": len(missing),
                "max_abs_delta_vs_saved_csv": delta_saved,
                "argmax_agreement_vs_saved_csv": argmax_agree,
                "max_abs_delta_onnx_vs_npz": delta_onnx_npz,
                "within_tolerance": delta_saved <= PARITY_TOLERANCE and delta_onnx_npz <= PARITY_TOLERANCE,
            },
        }

    def infer_session_partition(sessions: tuple[str, ...], clf: CNNClassifier, mdir: Path) -> dict:
        matched = [s for s in build.samples if s.session in sessions]
        x_batch = np.stack([s.x for s in matched], axis=0)
        y_true = np.asarray([s.y for s in matched], dtype=int)
        probs_onnx, logits_npz, delta_onnx_npz = extract_logits_and_probs(clf, x_batch, mdir)
        return {
            "samples": matched,
            "y_true": y_true,
            "probs": probs_onnx,
            "logits": logits_npz,
            "sessions_counts": dict(Counter(s.session for s in matched)),
            "color_counts": dict(Counter(s.color for s in matched)),
            "parity": {
                "n_samples": len(matched),
                "max_abs_delta_onnx_vs_npz": delta_onnx_npz,
                "within_tolerance": delta_onnx_npz <= PARITY_TOLERANCE,
            },
        }

    val_data = infer_csv_partition(val_rows, clf_eval, eval_dir)
    test_s10_data = infer_csv_partition(test_rows, clf_eval, eval_dir)
    s12_eval = infer_session_partition(("sesion_12",), clf_eval, eval_dir)
    s13_eval = infer_session_partition(("sesion_13",), clf_eval, eval_dir)
    s12_13_eval = infer_session_partition(("sesion_12", "sesion_13"), clf_eval, eval_dir)

    # Ajuste de temperatura EXCLUSIVAMENTE en validation (bloques s01..s08, n=96)
    temp_fit_eval = fit_temperature(val_data["logits"], val_data["y_true"])
    t_star = temp_fit_eval["temperature"]

    def pack_partition(pdata: dict, role: str, temp: float | None) -> dict:
        raw_eval = evaluate_predictions(
            pdata["y_true"], pdata["probs"], n_bins=n_bins, n_boot=n_boot, seed=seed
        )
        entry = {
            "role": role,
            "n": int(len(pdata["y_true"])),
            "parity": pdata["parity"],
            "raw": raw_eval,
        }
        if "sessions_counts" in pdata:
            entry["sessions_counts"] = pdata["sessions_counts"]
            entry["color_counts"] = pdata["color_counts"]
        if temp is not None:
            cal_probs = apply_temperature(pdata["logits"], temp)
            entry["temperature_applied"] = float(temp)
            entry["calibrated"] = evaluate_predictions(
                pdata["y_true"], cal_probs, n_bins=n_bins, n_boot=n_boot, seed=seed
            )
        return entry

    results["models"]["m2d-20261203-eval-s42-forma-color"] = {
        "evaluation_allowed": True,
        "trained_on": "train (bloques de sesion_01..09 + sesion_11; creado 2026-12-03T18:13:03Z)",
        "temperature_fit": {
            "fitted_on": "validation (bloques sesion_01..08, n=96; NUNCA en prueba externa)",
            **temp_fit_eval,
        },
        "partitions": {
            "validation_bloques_s01_s08": pack_partition(
                val_data, "validacion_exploratoria_misma_luz (ajuste de T*)", t_star
            ),
            "test_s10": pack_partition(
                test_s10_data, "prueba_reservada_m2d_ya_consumida (sin ajuste)", t_star
            ),
            "unseen_sesion_12": pack_partition(
                s12_eval, "sesion_posterior_no_vista (2026-12-04; casi sin verde con localizador HSV)", t_star
            ),
            "unseen_sesion_13": pack_partition(
                s13_eval, "sesion_posterior_no_vista (2026-12-04; casi sin verde con localizador HSV)", t_star
            ),
            "unseen_sesion_12_13": pack_partition(
                s12_13_eval, "sesiones_posteriores_no_vistas_combinadas (sin ajuste)", t_star
            ),
        },
    }

    # --- C) m2d-20261203-final-forma-color (= current_prev_antes_colab) ---
    final_m2d_dir = models_root / "m2d-20261203-final-forma-color"
    s12_fin = infer_session_partition(("sesion_12",), clf_final_m2d, final_m2d_dir)
    s13_fin = infer_session_partition(("sesion_13",), clf_final_m2d, final_m2d_dir)
    s12_13_fin = infer_session_partition(("sesion_12", "sesion_13"), clf_final_m2d, final_m2d_dir)

    results["models"]["m2d-20261203-final-forma-color"] = {
        "evaluation_allowed": True,
        "identical_to": "current_prev_antes_colab",
        "trained_on": "sesion_01..sesion_11 completas (sin holdout en s01..s11; creado 2026-12-03T18:22:56Z)",
        "temperature_fit": None,
        "temperature_note": "No tiene partición de validación propia; no se ajusta temperatura sobre s12/s13.",
        "partitions": {
            "unseen_sesion_12": pack_partition(
                s12_fin, "sesion_posterior_no_vista (2026-12-04; sin ajuste)", None
            ),
            "unseen_sesion_13": pack_partition(
                s13_fin, "sesion_posterior_no_vista (2026-12-04; sin ajuste)", None
            ),
            "unseen_sesion_12_13": pack_partition(
                s12_13_fin, "sesiones_posteriores_no_vistas_combinadas (sin ajuste)", None
            ),
        },
    }

    # --- D) _m2e/loso/base-8fd99271c6/s42 (predicciones fuera de pliegue guardadas) ---
    loso_dir = models_root / "_m2e/loso/base-8fd99271c6/s42"
    if loso_dir.is_dir():
        def load_loso_folds(fold_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
            ys, ps = [], []
            for fn in fold_names:
                p_npz = loso_dir / f"{fn}.npz"
                if not p_npz.is_file():
                    continue
                with np.load(p_npz, allow_pickle=False) as z:
                    keys = [str(k) for k in z["keys"]]
                    probs = np.asarray(z["forma_60"], dtype=np.float64)
                for k, pr in zip(keys, probs):
                    s = by_key.get(k)
                    if s is not None:
                        ys.append(s.y)
                        ps.append(pr)
            return np.asarray(ys, dtype=int), np.asarray(ps, dtype=np.float64)

        y_s01_09, p_s01_09 = load_loso_folds([f"sesion_{i:02d}" for i in range(1, 10)])
        y_s11, p_s11 = load_loso_folds(["sesion_11"])
        t_loso = fit_temperature(probs_to_log_probs(p_s01_09), y_s01_09)
        t_loso_val = t_loso["temperature"]
        results["models"]["_m2e/loso/base-8fd99271c6/s42 (OOF guardado)"] = {
            "evaluation_allowed": True,
            "artifact_type": "predicciones_oof_guardadas (sin pesos ejecutables; época 60)",
            "temperature_fit": {
                "fitted_on": "OOF sesion_01..sesion_09 (NUNCA sesion_11)",
                **t_loso,
            },
            "partitions": {
                "oof_s01_s09": {
                    "role": "validacion_loso_s01_s09 (ajuste de T*)",
                    "n": int(len(y_s01_09)),
                    "raw": evaluate_predictions(y_s01_09, p_s01_09, n_bins=n_bins, n_boot=n_boot, seed=seed),
                    "temperature_applied": float(t_loso_val),
                    "calibrated": evaluate_predictions(
                        y_s01_09, apply_temperature(probs_to_log_probs(p_s01_09), t_loso_val),
                        n_bins=n_bins, n_boot=n_boot, seed=seed,
                    ),
                },
                "oof_externa_s11": {
                    "role": "prueba_externa_s11_loso (medida una vez; sin azul ni negativos)",
                    "n": int(len(y_s11)),
                    "limitations": "sesion_11 no contiene azul ni no_objetivo (n=52).",
                    "raw": evaluate_predictions(y_s11, p_s11, n_bins=n_bins, n_boot=n_boot, seed=seed),
                    "temperature_applied": float(t_loso_val),
                    "calibrated": evaluate_predictions(
                        y_s11, apply_temperature(probs_to_log_probs(p_s11), t_loso_val),
                        n_bins=n_bins, n_boot=n_boot, seed=seed,
                    ),
                },
            },
        }

    out_path = out_dir / "evaluacion_calibracion_cnn.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datos",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos"),
        help="Raíz del worktree de solo lectura con dataset/ y models/",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias/fase20_umbrales",
        help="Directorio de salida para evidencias JSON",
    )
    parser.add_argument("--bins", type=int, default=DEFAULT_N_BINS)
    parser.add_argument("--boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    res = run_evaluation(args.datos, args.salida, n_bins=args.bins, n_boot=args.boot, seed=args.seed)
    print(f"Evaluación completada. Guardada en: {args.salida / 'evaluacion_calibracion_cnn.json'}")
    for mname, mdata in res["models"].items():
        if not mdata.get("evaluation_allowed"):
            print(f"  [{mname}] NO EVALUABLE: {mdata['reason']}")
            continue
        tf = mdata.get("temperature_fit")
        t_str = f"T*={tf['temperature']:.3f}" if tf else "sin T*"
        print(f"  [{mname}] ({t_str})")
        for pname, pdata in mdata["partitions"].items():
            raw_cls = pdata["raw"]["classification"]
            raw_cal = pdata["raw"]["calibration"]
            line = (
                f"    - {pname} (n={pdata['n']}): "
                f"acc={raw_cls['accuracy']:.3f}, macroF1={raw_cls['macro_f1']:.3f}, "
                f"ECE={raw_cal['ece']:.3f}, NLL={raw_cal['nll']:.3f}"
            )
            if "calibrated" in pdata:
                cal_cal = pdata["calibrated"]["calibration"]
                line += f" -> post-T ECE={cal_cal['ece']:.3f}, NLL={cal_cal['nll']:.3f}"
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
