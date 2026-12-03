"""Métricas de la CNN de FORMA y COLOR (M2d). Lógica pura (NumPy), sin TensorFlow.

Definiciones fijadas ANTES de ver datos reales (01/12/2026):

* Forma: las de ``training.metrics`` (M2), sin cambios.
* Color: solo sobre POSITIVOS (la cabeza de color no se entrena ni se evalúa con
  ``no_objetivo``). Aceptado si ``p_max ≥ confianza_color`` y margen ≥ ``margen_color``.
* Compuesta: «forma color» aceptada si la forma se acepta como figura Y el color
  se acepta (``ai.cnn_classifier``). ``no_objetivo`` aceptado no lleva color.
* **Falsa confirmación compuesta (FC)**: una etiqueta «forma color» aceptada con
  la forma O el color equivocados, o un negativo aceptado como figura. Se
  desglosa en ``fc_forma`` (forma mal) y ``fc_solo_color`` (forma bien, color mal).
* Recobrado compuesto: «forma color» correctas aceptadas / positivos.
* Por cada una de las 9 combinaciones + ``no_objetivo``: n, recobrado y FC con
  intervalo de Wilson al 95 % (los n son pequeños: los intervalos son anchos).

Regla de umbrales (la de M2: minimizar falsas confirmaciones):

1. Umbrales de FORMA con ``training.metrics.select_thresholds`` (FC de forma ≤ 2 %).
2. Con ellos fijos, umbrales de COLOR en la rejilla 0,34–0,99 × 0,00–0,90: entre
   los pares con tasa de FC COMPUESTA ≤ 2 % se elige el de mayor recobrado
   compuesto (empates ⇒ umbrales más altos); si ninguno cumple, el de menor FC.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math

import numpy as np

from ai.shape_consensus import vote
from app.contracts import CLASS_LABELS, COLORS, SHAPES
from training import metrics as M

UNKNOWN = -1
NEGATIVE = CLASS_LABELS.index("no_objetivo")
COLOR_CONF_GRID = tuple(round(0.34 + 0.01 * i, 2) for i in range(66))
COLOR_MARGIN_GRID = M.MARGIN_GRID
FC_TARGET = M.FC_TARGET
Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Intervalo de Wilson ``(bajo, alto)`` para k/n; ``(None, None)`` si n = 0."""
    if n <= 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def rate(k, n) -> dict:
    low, high = wilson(k, n)
    return {"k": int(k), "n": int(n), "p": (k / n) if n else None, "ic95": [low, high]}


def decide_color(color_probs, confidence, margin):
    """Índice de color aceptado o ``UNKNOWN`` por fila."""
    return M.decide(color_probs, confidence, margin)


def compound_predictions(shape_probs, color_probs, shape_thr, color_thr):
    """``(forma_pred, color_pred)`` por fila con la regla de la aplicación.

    ``forma_pred``: índice de ``CLASS_LABELS`` o ``UNKNOWN``. ``color_pred``:
    índice de ``COLORS`` solo si la forma aceptada es una figura y el color se
    acepta; si la forma es figura y el color NO se acepta, la forma pasa a
    ``UNKNOWN`` (la aplicación devuelve «desconocido»).
    """
    shape_pred = M.decide(shape_probs, shape_thr["confidence"], shape_thr["margin"]).copy()
    color_pred = np.full(len(shape_pred), UNKNOWN)
    col = decide_color(color_probs, color_thr["confidence"], color_thr["margin"])
    is_shape = (shape_pred != UNKNOWN) & (shape_pred != NEGATIVE)
    color_pred[is_shape] = col[is_shape]
    shape_pred[is_shape & (col == UNKNOWN)] = UNKNOWN
    return shape_pred, color_pred


def compound_counts(y_shape, y_color, shape_pred, color_pred) -> dict:
    """Recuentos de seguridad de la etiqueta compuesta."""
    y_shape, y_color = np.asarray(y_shape), np.asarray(y_color)
    accepted_fig = (shape_pred != UNKNOWN) & (shape_pred != NEGATIVE)
    positive = y_shape != NEGATIVE
    shape_ok = shape_pred == y_shape
    color_ok = color_pred == y_color
    neg_as_fig = int(np.sum(accepted_fig & ~positive))
    wrong_shape = int(np.sum(accepted_fig & positive & ~shape_ok))
    only_color = int(np.sum(accepted_fig & positive & shape_ok & ~color_ok))
    correct = int(np.sum(accepted_fig & positive & shape_ok & color_ok))
    fc = neg_as_fig + wrong_shape + only_color
    total, positives = len(y_shape), int(positive.sum())
    return {
        "total": total, "positives": positives, "negatives": total - positives,
        "accepted_compound": int(accepted_fig.sum()),
        "correct_compound": correct,
        "false_confirmations": fc,
        "fc_negative_as_figure": neg_as_fig,
        "fc_wrong_shape": wrong_shape,
        "fc_only_color": only_color,
        "fc_rate": fc / total if total else None,
        "compound_recall": correct / positives if positives else None,
        "negatives_rejected": int(np.sum(~positive & (shape_pred == NEGATIVE))),
        "unknown": int(np.sum(shape_pred == UNKNOWN)),
    }


def select_color_thresholds(y_shape, y_color, shape_probs, color_probs, shape_thr,
                            target=FC_TARGET) -> dict:
    """Regla 2 del docstring. Devuelve la elección y su porqué."""
    best, feasible_found = None, False
    for c in COLOR_CONF_GRID:
        for m in COLOR_MARGIN_GRID:
            sp, cp = compound_predictions(shape_probs, color_probs, shape_thr,
                                          {"confidence": c, "margin": m})
            s = compound_counts(y_shape, y_color, sp, cp)
            fc_rate = s["fc_rate"] if s["fc_rate"] is not None else 1.0
            recall = s["compound_recall"] or 0.0
            feasible = fc_rate <= target
            key = (1 if feasible else 0, recall if feasible else -fc_rate,
                   recall if not feasible else 0.0, c, m)
            if best is None or key > best[0]:
                best = (key, c, m, s)
            feasible_found = feasible_found or feasible
    _, c, m, s = best
    return {"confidence": c, "margin": m, "target_fc_rate": target, "target_met": feasible_found,
            "rule": ("max recobrado compuesto con FC compuesta ≤ objetivo; empates ⇒ umbrales "
                     "más altos") if feasible_found else
                    "objetivo no alcanzable: mínima FC compuesta; empates ⇒ max recobrado",
            "at_choice": s}


def color_head_report(y_shape, y_color, color_probs, color_thr=None) -> dict:
    """Matriz de confusión de COLOR (solo positivos), en argmax y a umbrales."""
    positive = np.asarray(y_shape) != NEGATIVE
    yc = np.asarray(y_color)[positive]
    cp = np.asarray(color_probs)[positive]
    out = {"n_positives": int(positive.sum()), "labels": list(COLORS) + ["desconocido"]}
    for name, thr in (("argmax", {"confidence": 0.0, "margin": 0.0}), ("umbrales", color_thr)):
        if thr is None:
            continue
        pred = decide_color(cp, thr["confidence"], thr["margin"])
        matrix = M.confusion(yc, pred, n=len(COLORS))
        per = {}
        for i, color in enumerate(COLORS):
            n = int(matrix[i].sum())
            per[color] = {"recall": rate(int(matrix[i, i]), n),
                          "accepted_wrong": rate(int(matrix[i, :len(COLORS)].sum() - matrix[i, i]), n)}
        out[name] = {"thresholds": dict(thr), "confusion": matrix.tolist(),
                     "accuracy": float(np.mean(pred == yc)) if len(yc) else None,
                     "per_color": per}
    return out


def per_combo(y_shape, y_color, shape_pred, color_pred) -> dict:
    """Recobrado y FC por combinación forma×color + ``no_objetivo``, con Wilson y n."""
    y_shape, y_color = np.asarray(y_shape), np.asarray(y_color)
    out = {}
    accepted_fig = (shape_pred != UNKNOWN) & (shape_pred != NEGATIVE)
    for si, shape in enumerate(SHAPES):
        for ci, color in enumerate(COLORS):
            rows = (y_shape == si) & (y_color == ci)
            n = int(rows.sum())
            correct = int(np.sum(rows & accepted_fig & (shape_pred == si) & (color_pred == ci)))
            wrong = int(np.sum(rows & accepted_fig & ~((shape_pred == si) & (color_pred == ci))))
            into = accepted_fig & (shape_pred == si) & (color_pred == ci)
            into_wrong = int(np.sum(into & ~((y_shape == si) & (y_color == ci))))
            out[f"{shape} {color}"] = {
                "n": n,
                "recall": rate(correct, n),
                "false_confirmations": rate(wrong, n),
                "accepted_as_this": int(into.sum()),
                "accepted_as_this_wrong": rate(into_wrong, int(into.sum())),
            }
    rows = y_shape == NEGATIVE
    n = int(rows.sum())
    out["no_objetivo"] = {
        "n": n,
        "recall": rate(int(np.sum(rows & (shape_pred == NEGATIVE))), n),
        "false_confirmations": rate(int(np.sum(rows & accepted_fig)), n),
        "accepted_as_this": int(np.sum(shape_pred == NEGATIVE)),
        "accepted_as_this_wrong": rate(int(np.sum((shape_pred == NEGATIVE) & ~rows)),
                                       int(np.sum(shape_pred == NEGATIVE))),
    }
    return out


def agreement_by_color(y_shape, y_color, color_pred, hsv_colors, veto_policy=None) -> dict:
    """Acuerdo CNN–HSV por color de la CNN (aceptado) y por color VERDADERO.

    ``hsv_colors``: color HSV dominante por fila (texto de ``COLORS`` o ``None``).
    ``veto_policy``: ``ai.color_check.ColorVetoPolicy`` para contar los vetos.
    """
    from ai.color_check import check_color

    by_cnn = {c: Counter() for c in COLORS}
    by_true = {c: Counter() for c in COLORS}
    vetoed_rows = np.zeros(len(color_pred), bool)
    for i, (cp, hsv) in enumerate(zip(color_pred, hsv_colors)):
        if np.asarray(y_shape)[i] != NEGATIVE:
            true = COLORS[int(np.asarray(y_color)[i])]
            by_true[true]["hsv_" + (hsv or "sin_opinion")] += 1
        if cp == UNKNOWN:
            continue
        cnn = COLORS[int(cp)]
        if veto_policy is not None:
            check = check_color(cnn, hsv, veto_policy)
            agreement, vetoed = check.agreement, check.vetoed
        else:
            agreement = ("sin_opinion_hsv" if hsv is None else
                         "coincide" if hsv == cnn else "desacuerdo")
            vetoed = False
        by_cnn[cnn][agreement] += 1
        if vetoed:
            by_cnn[cnn]["vetados"] += 1
            vetoed_rows[i] = True
    summary = {}
    for color in COLORS:
        counts = by_cnn[color]
        n = sum(counts[a] for a in ("coincide", "desacuerdo", "sin_opinion_hsv"))
        summary[color] = {"cnn_accepted": n, "coincide": rate(counts["coincide"], n),
                          "desacuerdo": rate(counts["desacuerdo"], n),
                          "sin_opinion_hsv": rate(counts["sin_opinion_hsv"], n),
                          "vetados": int(counts["vetados"]),
                          "hsv_vs_true_color": dict(by_true[color])}
    return summary, vetoed_rows


def apply_veto(shape_pred, color_pred, vetoed_rows):
    """Predicciones tras el veto HSV: una fila vetada pasa a «desconocido»."""
    sp, cp = shape_pred.copy(), color_pred.copy()
    sp[vetoed_rows] = UNKNOWN
    cp[vetoed_rows] = UNKNOWN
    return sp, cp


def simulate_consensus_compound(groups, order, y_shape, y_color, shape_pred, color_pred,
                                consensus_n, consensus_m) -> dict:
    """Consenso N/M simulado con votos (forma, color); mismo método que M2.

    Ventanas de M fotos consecutivas del mismo grupo, forma y color verdaderos.
    Aproximación: fotos reposicionadas, no fotogramas de vídeo.
    """
    streams = defaultdict(list)
    for i, (g, o) in enumerate(zip(groups, order)):
        streams[(g, int(y_shape[i]), int(y_color[i]) if y_shape[i] != NEGATIVE else -1)].append((o, i))
    counts, windows = Counter(), 0
    for (g, ts, tc), items in streams.items():
        items.sort(key=lambda t: (str(t[0]), t[1]))
        idx = [i for _, i in items]
        for start in range(0, max(0, len(idx) - consensus_m + 1)):
            window = idx[start:start + consensus_m]
            keys = []
            for i in window:
                if shape_pred[i] == UNKNOWN:
                    continue
                label = CLASS_LABELS[shape_pred[i]]
                keys.append(label if shape_pred[i] == NEGATIVE else (label, COLORS[color_pred[i]]))
            state, key, _ = vote(keys, consensus_n, consensus_m, len(window))
            windows += 1
            counts[state] += 1
            if state == "confirmada":
                label, color = key
                right = ts != NEGATIVE and CLASS_LABELS.index(label) == ts and COLORS.index(color) == tc
                counts["confirmada_correcta" if right else "confirmada_erronea"] += 1
    positive_windows = sum(max(0, len(v) - consensus_m + 1) for (g, ts, tc), v in streams.items()
                           if ts != NEGATIVE)
    return {"consensus_n": consensus_n, "consensus_m": consensus_m, "windows": windows,
            "states": dict(counts),
            "track_fc_rate": counts["confirmada_erronea"] / windows if windows else None,
            "track_confirm_rate": (counts["confirmada_correcta"] / positive_windows
                                   if positive_windows else None),
            "nota": "ventanas de M fotos consecutivas por (grupo, forma, color); aproximación"}


def full_report(y_shape, y_color, shape_probs, color_probs, shape_thr, color_thr,
                hsv_colors=None, veto_policy=None, groups=None, order=None,
                consensus=(3, 5)) -> dict:
    """Todas las métricas de M2d para un conjunto de predicciones."""
    y_shape, y_color = np.asarray(y_shape), np.asarray(y_color)
    out = {
        "shape_argmax": M.evaluate(y_shape, shape_probs, 0.0, 0.0),
        "shape_at_thresholds": M.evaluate(y_shape, shape_probs, shape_thr["confidence"],
                                          shape_thr["margin"]),
        "color": color_head_report(y_shape, y_color, color_probs, color_thr),
    }
    zero = {"confidence": 0.0, "margin": 0.0}
    for name, (st, ct) in (("compound_argmax", (zero, zero)),
                           ("compound_at_thresholds", (shape_thr, color_thr))):
        sp, cp = compound_predictions(shape_probs, color_probs, st, ct)
        out[name] = {"counts": compound_counts(y_shape, y_color, sp, cp),
                     "per_combo": per_combo(y_shape, y_color, sp, cp)}
    sp, cp = compound_predictions(shape_probs, color_probs, shape_thr, color_thr)
    if hsv_colors is not None:
        agreement, vetoed = agreement_by_color(y_shape, y_color, cp, hsv_colors, veto_policy)
        vsp, vcp = apply_veto(sp, cp, vetoed)
        out["hsv_agreement_by_color"] = agreement
        out["compound_with_hsv_veto"] = {"counts": compound_counts(y_shape, y_color, vsp, vcp),
                                         "per_combo": per_combo(y_shape, y_color, vsp, vcp)}
    if groups is not None and order is not None:
        out["consensus_simulation"] = simulate_consensus_compound(
            groups, order, y_shape, y_color, sp, cp, *consensus)
    return out
