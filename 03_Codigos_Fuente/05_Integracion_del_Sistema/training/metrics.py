"""Métricas orientadas a seguridad (lógica pura, solo NumPy).

Definiciones (fijadas ANTES de ver resultados; docs/CNN.md §6):

* Una predicción se **acepta** si ``p_max ≥ confianza`` y ``p_max − p_2 ≥ margen``;
  si no, es ``desconocido``.
* **Falsa confirmación** (FC) = forma equivocada aceptada (verdad: otra forma)
  + negativo aceptado como forma (verdad: ``no_objetivo``, aceptada: una forma).
  Aceptar una forma como ``no_objetivo`` NO es falsa confirmación (falla
  segura: el robot la ignora), pero se cuenta como recobrado perdido.
* ``fc_rate`` = FC / total de muestras evaluadas. ``fc_per_accepted_shape`` =
  FC / formas aceptadas (probabilidad de que una forma aceptada sea errónea).
* ``shape_recall`` = formas aceptadas correctas / muestras de forma.

Regla de umbrales (``select_thresholds``), elegida en validación o fuera de pliegue:

1. Rejilla: confianza 0,30–0,99 (paso 0,01) × margen 0,00–0,90 (paso 0,05).
2. Factibles: ``fc_rate ≤ objetivo`` (por defecto 0,02).
3. Si hay factibles: máximo ``shape_recall``; empates ⇒ umbrales MÁS altos
   (confianza y luego margen): más conservador.
4. Si no hay: mínimo ``fc_rate``; empates ⇒ máximo ``shape_recall`` y umbrales altos.
   Se informa que el objetivo no se alcanzó.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ai.shape_consensus import vote
from app.contracts import CLASS_LABELS

UNKNOWN = -1
NEGATIVE = CLASS_LABELS.index("no_objetivo")
FC_TARGET = 0.02
CONF_GRID = tuple(round(0.30 + 0.01 * i, 2) for i in range(70))
MARGIN_GRID = tuple(round(0.05 * i, 2) for i in range(19))
CROP_CANDIDATES = (8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96)
CROP_BINS = (0, 16, 24, 32, 48, 64, 96, 10_000)


def decide(probs, confidence, margin):
    """Índice de clase aceptada o ``UNKNOWN`` (-1) por fila."""
    probs = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-probs, axis=1, kind="stable")
    rows = np.arange(len(probs))
    top = probs[rows, order[:, 0]]
    second = probs[rows, order[:, 1]] if probs.shape[1] > 1 else np.zeros(len(probs))
    accepted = (top >= confidence) & ((top - second) >= margin)
    return np.where(accepted, order[:, 0], UNKNOWN)


def confusion(y_true, y_pred, n=len(CLASS_LABELS)):
    """Matriz (n, n + 1): filas verdad, columnas predicción (+ columna 'desconocido')."""
    out = np.zeros((n, n + 1), dtype=int)
    for t, p in zip(y_true, y_pred):
        out[int(t), n if p == UNKNOWN else int(p)] += 1
    return out


def safety_counts(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    is_shape_pred = (y_pred != UNKNOWN) & (y_pred != NEGATIVE)
    is_shape_true = y_true != NEGATIVE
    wrong_shape = int(np.sum(is_shape_pred & is_shape_true & (y_pred != y_true)))
    negative_as_shape = int(np.sum(is_shape_pred & ~is_shape_true))
    correct_shape = int(np.sum(is_shape_pred & (y_pred == y_true)))
    accepted_shapes = int(np.sum(is_shape_pred))
    shapes_total = int(np.sum(is_shape_true))
    negatives_total = int(np.sum(~is_shape_true))
    fc = wrong_shape + negative_as_shape
    total = len(y_true)
    return {
        "total": total,
        "shapes_total": shapes_total,
        "negatives_total": negatives_total,
        "wrong_shape_accepted": wrong_shape,
        "negative_accepted_as_shape": negative_as_shape,
        "false_confirmations": fc,
        "fc_rate": fc / total if total else None,
        "fc_per_accepted_shape": fc / accepted_shapes if accepted_shapes else None,
        "accepted_shapes": accepted_shapes,
        "correct_shape_accepted": correct_shape,
        "shape_recall": correct_shape / shapes_total if shapes_total else None,
        "negatives_rejected": int(np.sum(~is_shape_true & (y_pred == NEGATIVE))),
        "negative_rejection_rate": (
            float(np.sum(~is_shape_true & (y_pred == NEGATIVE))) / negatives_total
            if negatives_total else None
        ),
        "unknown": int(np.sum(y_pred == UNKNOWN)),
        "accuracy_argmax_or_accepted": (
            float(np.sum(y_pred == y_true)) / total if total else None
        ),
    }


def per_class(conf_matrix) -> dict:
    """Precisión y recobrado por clase (sobre predicciones aceptadas)."""
    n = conf_matrix.shape[0]
    out = {}
    for i, name in enumerate(CLASS_LABELS[:n]):
        tp = int(conf_matrix[i, i])
        predicted = int(conf_matrix[:, i].sum())
        actual = int(conf_matrix[i, :].sum())
        out[name] = {
            "support": actual,
            "precision": tp / predicted if predicted else None,
            "recall": tp / actual if actual else None,
        }
    return out


def evaluate(y_true, probs, confidence=0.0, margin=0.0) -> dict:
    """Resumen completo a unos umbrales dados (0, 0 ⇒ argmax sin rechazo)."""
    y_pred = decide(probs, confidence, margin)
    matrix = confusion(y_true, y_pred)
    return {
        "thresholds": {"confidence": confidence, "margin": margin},
        "confusion": matrix.tolist(),
        "confusion_labels": list(CLASS_LABELS) + ["desconocido"],
        "per_class": per_class(matrix),
        **safety_counts(y_true, y_pred),
    }


def select_thresholds(y_true, probs, target=FC_TARGET) -> dict:
    """Aplica la regla del docstring del módulo. Devuelve la elección y su porqué."""
    best = None
    feasible_found = False
    for c in CONF_GRID:
        for m in MARGIN_GRID:
            s = safety_counts(y_true, decide(probs, c, m))
            rate = s["fc_rate"] if s["fc_rate"] is not None else 1.0
            recall = s["shape_recall"] or 0.0
            feasible = rate <= target
            key = (1 if feasible else 0, recall if feasible else -rate,
                   recall if not feasible else 0.0, c, m)
            if best is None or key > best[0]:
                best = (key, c, m, s)
            feasible_found = feasible_found or feasible
    _, c, m, s = best
    return {
        "confidence": c,
        "margin": m,
        "target_fc_rate": target,
        "target_met": feasible_found,
        "rule": "max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos"
        if feasible_found else "objetivo no alcanzable: mínimo fc_rate; empates ⇒ max recobrado",
        "at_choice": s,
        "baseline_argmax": safety_counts(y_true, decide(probs, 0.0, 0.0)),
    }


def breakdown(keys, y_true, probs, confidence, margin) -> dict:
    """Métricas por grupo (sesión, rango de brillo, rango de crop_px, origen de caja…)."""
    keys = list(keys)
    out = {}
    for key in sorted(set(keys), key=str):
        idx = [i for i, k in enumerate(keys) if k == key]
        yt = np.asarray(y_true)[idx]
        pr = np.asarray(probs)[idx]
        argmax = np.argmax(pr, axis=1)
        s = safety_counts(yt, decide(pr, confidence, margin))
        out[str(key)] = {
            "n": len(idx),
            "accuracy_argmax": float(np.mean(argmax == yt)),
            "fc_rate": s["fc_rate"],
            "false_confirmations": s["false_confirmations"],
            "shape_recall": s["shape_recall"],
            "unknown": s["unknown"],
        }
    return out


def crop_bin(value) -> str:
    for low, high in zip(CROP_BINS, CROP_BINS[1:]):
        if low <= value < high:
            return f"{low}-{high - 1}" if high < 10_000 else f"≥{low}"
    return "desconocido"


def select_min_crop(y_true, probs, crop_px, confidence, margin, target=FC_TARGET,
                    min_support=10) -> dict:
    """``min_crop_px`` basado en datos.

    Regla: el menor candidato ``t`` con (a) al menos ``min_support`` muestras con
    ``crop_px`` en ``[t, siguiente candidato)`` o ``t`` ≥ percentil 5 observado (no
    hay evidencia por debajo de lo observado), y (b) ``fc_rate`` de las muestras
    con ``crop_px ≥ t`` ≤ objetivo. Si ninguno cumple (b), el que minimiza ``fc_rate``.
    """
    crop_px = np.asarray(crop_px)
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    p5 = float(np.percentile(crop_px, 5)) if len(crop_px) else 0.0
    floor = max(8, int(p5) // 4 * 4)
    curve = []
    chosen = None
    for i, t in enumerate(CROP_CANDIDATES):
        if t < floor:
            continue
        keep = crop_px >= t
        if not np.any(keep):
            break
        s = safety_counts(y_true[keep], decide(probs[keep], confidence, margin))
        nxt = CROP_CANDIDATES[i + 1] if i + 1 < len(CROP_CANDIDATES) else 10_000
        band = int(np.sum((crop_px >= t) & (crop_px < nxt)))
        point = {"min_crop_px": t, "n_kept": int(keep.sum()), "n_band": band,
                 "fc_rate": s["fc_rate"], "shape_recall": s["shape_recall"],
                 "accuracy_argmax": float(np.mean(np.argmax(probs[keep], 1) == y_true[keep]))}
        curve.append(point)
        if chosen is None and s["fc_rate"] is not None and s["fc_rate"] <= target:
            chosen = point
    if chosen is None and curve:
        chosen = min(curve, key=lambda p: (p["fc_rate"], -p["min_crop_px"]))
        reason = "objetivo de fc no alcanzado en ningún corte: se toma el de menor fc_rate"
    else:
        reason = "menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado"
    return {
        "min_crop_px": int(chosen["min_crop_px"]) if chosen else floor,
        "observed_p5": p5,
        "floor_no_extrapolation": floor,
        "reason": reason,
        "curve": curve,
    }


def simulate_consensus(groups, order, y_true, probs, confidence, margin, consensus_n,
                       consensus_m) -> dict:
    """Falsa confirmación a nivel de track simulando el consenso N/M.

    Aproximación: dentro de cada ``(grupo, clase verdadera)`` y en orden de
    captura, cada ventana deslizante de ``M`` fotos consecutivas se trata como un
    track. Nunca mezcla grupos (sesiones) ni clases. Cada foto es una toma
    distinta (reposicionada), no un fotograma de video: la correlación real entre
    fotogramas consecutivos es MAYOR, por lo que esta simulación no prueba la
    tasa en vivo; solo compara umbrales y N/M de forma coherente.
    """
    y_pred = decide(probs, confidence, margin)
    streams = defaultdict(list)
    for i, (g, o) in enumerate(zip(groups, order)):
        streams[(g, int(y_true[i]))].append((o, i))
    counts = defaultdict(int)
    windows = 0
    for (g, truth), items in streams.items():
        items.sort(key=lambda t: (str(t[0]), t[1]))
        idx = [i for _, i in items]
        for start in range(0, max(0, len(idx) - consensus_m + 1)):
            window = idx[start : start + consensus_m]
            accepted = [CLASS_LABELS[y_pred[i]] for i in window if y_pred[i] != UNKNOWN]
            state, label, _ = vote(accepted, consensus_n, consensus_m, len(window))
            windows += 1
            counts[state] += 1
            if state == "confirmada":
                wrong = truth == NEGATIVE or CLASS_LABELS.index(label) != truth
                counts["confirmada_erronea" if wrong else "confirmada_correcta"] += 1
                if truth == NEGATIVE:
                    counts["negativo_confirmado_como_forma"] += 1
            elif state == "rechazada" and truth != NEGATIVE:
                counts["forma_rechazada_como_negativo"] += 1
    fc = counts["confirmada_erronea"]
    shape_windows = sum(
        max(0, len(v) - consensus_m + 1) for (g, t), v in streams.items() if t != NEGATIVE
    )
    return {
        "consensus_n": consensus_n,
        "consensus_m": consensus_m,
        "windows": windows,
        "states": dict(counts),
        "track_fc_rate": fc / windows if windows else None,
        "track_shape_confirm_rate": (
            counts["confirmada_correcta"] / shape_windows if shape_windows else None
        ),
        "nota": "ventanas de M fotos consecutivas de la misma sesión y clase; aproximación",
    }
