"""M2e, Etapa 1: diagnóstico del modelo de EVALUACIÓN de M2d sin cambiar el modelo.

Solo lectura (instantánea del dataset + caché de recortes) y solo ``.venv``: la
inferencia usa el backend NumPy de la APLICACIÓN (``ai.cnn_classifier``) sobre el
mismo preprocesado. Por subconjunto de la división M0d:

* ``train``: el modelo lo vio (mide ajuste, no generalización).
* ``validation``/``margen``: misma luz que el entrenamiento (optimista).
* ``test`` (sesión 10): prueba YA CONSUMIDA por M2d; solo informativa, nunca
  para elegir nada.

Salidas: matrices de confusión, exactitud por sesión, distribución de
predicciones, error frente a tamaño/brillo/nitidez/color/sesión/calidad de
recorte, rasgos de silueta cubo↔cilindro y una galería por sesión.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.contracts import CLASS_LABELS, COLORS, SHAPES
from training import fc_data as D
from training import fc_fase2 as F2
from training import fc_metrics as FM
from training import metrics as M

SUBSET_ORDER = ("train", "validation", "margen", "test")
SUBSET_NOTE = {
    "train": "visto en el entrenamiento (ajuste, no generalización)",
    "validation": "misma luz que el entrenamiento (optimista)",
    "margen": "fotos de frontera entre bloques (misma luz; no entrenaron el modelo de evaluación)",
    "test": "sesión 10: prueba YA CONSUMIDA por M2d; solo informativa",
}
CROP_BINS = (0, 32, 48, 64, 96, 10_000)
BRIGHT_BINS = (0, 60, 90, 120, 150, 256)
GALLERY_PER_CLASS = 16
TILE = 64


# ---------------------------------------------------------------------------
# Rasgos de cada recorte (lógica pura)
# ---------------------------------------------------------------------------


def sharpness(crop_bgr) -> float:
    """Varianza del laplaciano del gris del recorte (mayor = más nítido)."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def touches_border(sample) -> bool:
    """La caja del detector toca el borde de la imagen: la figura puede estar cortada."""
    x, y, w, h = sample.box
    height, width = sample.image_shape[:2]
    return x <= 0 or y <= 0 or x + w >= width or y + h >= height


def silhouette(crop_bgr) -> dict:
    """Rasgos de la silueta cromática (sin exclusión de borde).

    ``fill``: fracción del recorte que es figura; ``extent``: área / caja de la
    silueta; ``solidity``: área / envolvente convexa; ``aspect``: alto / ancho de
    la caja de la silueta; ``dark``: fracción de píxeles oscuros y poco saturados
    (V < 60 y S < 80), un indicador grueso de sombra.
    """
    from ai.color_robusto import segment_figure_mask

    mask = segment_figure_mask(crop_bgr, mode="chroma_otsu", border_frac=0.0)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    dark = float(np.mean((hsv[:, :, 2] < 60) & (hsv[:, :, 1] < 80)))
    m8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"fill": 0.0, "extent": None, "solidity": None, "aspect": None, "dark": dark}
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    x, y, w, h = cv2.boundingRect(c)
    hull = float(cv2.contourArea(cv2.convexHull(c)))
    return {"fill": float(mask.mean()), "extent": area / float(w * h) if w * h else None,
            "solidity": area / hull if hull else None, "aspect": h / float(w) if w else None,
            "dark": dark}


def bin_of(value, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= value < hi:
            return f"[{lo},{hi})"
    return "fuera"


def quantile_bins(values, q=(0, 0.25, 0.5, 0.75, 1.0)):
    vals = np.asarray([v for v in values if v is not None], float)
    if not len(vals):
        return None
    edges = np.unique(np.quantile(vals, q))
    edges[-1] = edges[-1] + 1e-9
    return edges.tolist()


def accuracy_by(keys, correct) -> dict:
    groups = defaultdict(list)
    for k, ok in zip(keys, correct):
        groups[str(k)].append(bool(ok))
    return {k: FM.rate(sum(v), len(v)) for k, v in sorted(groups.items())}


def auc(scores_pos, scores_neg):
    """AUC (Mann-Whitney) de separar dos grupos por un rasgo; ``None`` si falta uno."""
    a = np.asarray([v for v in scores_pos if v is not None], float)
    b = np.asarray([v for v in scores_neg if v is not None], float)
    if not len(a) or not len(b):
        return None
    greater = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
    return float(greater / (len(a) * len(b)))


# ---------------------------------------------------------------------------
# Galería
# ---------------------------------------------------------------------------


def _tile(crop, border):
    side = max(crop.shape[:2])
    canvas = np.zeros((side, side, 3), np.uint8)
    y0, x0 = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    canvas[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    tile = cv2.resize(canvas, (TILE - 4, TILE - 4), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=border)


def gallery(rows, path, title) -> None:
    """``rows``: [(etiqueta, [(recorte, borde_bgr), …])]; PNG con una fila por clase."""
    label_w, head = 150, 26
    width = label_w + GALLERY_PER_CLASS * TILE
    canvas = np.full((head + max(1, len(rows)) * TILE, width, 3), 255, np.uint8)
    cv2.putText(canvas, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for r, (label, tiles) in enumerate(rows):
        y = head + r * TILE
        cv2.putText(canvas, label, (4, y + TILE // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 1, cv2.LINE_AA)
        for k, (crop, border) in enumerate(tiles[:GALLERY_PER_CLASS]):
            x = label_w + k * TILE
            canvas[y:y + TILE, x:x + TILE] = _tile(crop, border)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


# ---------------------------------------------------------------------------
# Diagnóstico completo
# ---------------------------------------------------------------------------


def predict(model_dir, samples):
    from ai.cnn_classifier import NumpyBackend

    backend = NumpyBackend(Path(model_dir) / "weights.npz")
    x = np.stack([s.x for s in samples]).astype(np.float32)
    shape, color = [], []
    for start in range(0, len(x), 64):
        ps, pc = backend.predict_heads(x[start:start + 64])
        shape.append(ps)
        color.append(pc)
    return np.concatenate(shape), np.concatenate(color)


def _subset_block(samples, ps, pc, feats) -> dict:
    y_shape, y_color, mask = D.targets(samples)
    pred = np.argmax(ps, 1)
    ok = pred == y_shape
    pos = mask > 0
    conf = M.confusion(y_shape, pred).tolist()
    cut = [f["corte"] for f in feats]
    out = {
        "n": len(samples),
        "exactitud_forma": FM.rate(int(ok.sum()), len(samples)),
        "macro_f1_forma": _macro(y_shape, pred),
        "color_positivos": FM.rate(int((np.argmax(pc, 1)[pos] == y_color[pos]).sum()),
                                   int(pos.sum())),
        "matriz_forma_argmax": conf,
        "distribucion_prediccion": {CLASS_LABELS[c]: int(np.sum(pred == c))
                                    for c in range(len(CLASS_LABELS))},
        "distribucion_verdad": {CLASS_LABELS[c]: int(np.sum(y_shape == c))
                                for c in range(len(CLASS_LABELS))},
        "por_sesion": accuracy_by([s.session for s in samples], ok),
        "por_color": accuracy_by([s.color if s.label in SHAPES else "negativo" for s in samples],
                                 ok),
        "por_combinacion": accuracy_by([D.combo(s) for s in samples], ok),
        "por_crop_px": accuracy_by([bin_of(s.crop_px, CROP_BINS) for s in samples], ok),
        "por_brillo": accuracy_by([bin_of(s.brightness, BRIGHT_BINS) for s in samples], ok),
        "por_origen_caja": accuracy_by([s.box_source for s in samples], ok),
        "por_caja_en_borde": accuracy_by(["cortada" if c else "completa" for c in cut], ok),
        "confianza_media": float(np.mean(np.max(ps, 1))),
    }
    sharp_edges = quantile_bins([f["nitidez"] for f in feats])
    if sharp_edges:
        out["por_nitidez_cuartil"] = accuracy_by([bin_of(f["nitidez"], sharp_edges)
                                                  for f in feats], ok)
        out["nitidez_cuartiles"] = sharp_edges
    for name in ("dark", "fill", "aspect_caja"):
        edges = quantile_bins([f[name] for f in feats])
        if edges:
            out[f"por_{name}_cuartil"] = accuracy_by(
                [bin_of(f[name], edges) if f[name] is not None else "sin" for f in feats], ok)
            out[f"{name}_cuartiles"] = edges
    return out


def _macro(y, p):
    from training.fc_loso import macro_f1

    return macro_f1(y, p)


def _features(s) -> dict:
    sil = silhouette(s.crop)
    x, y, w, h = s.box
    return {"nitidez": sharpness(s.crop), "corte": touches_border(s),
            "aspect_caja": h / float(w) if w else None, **sil}


def ambiguity(samples, feats) -> dict:
    """Separabilidad cubo↔cilindro por rasgos geométricos simples, por sesión y global.

    AUC ≈ 0,5: el rasgo no distingue; ≥ 0,8: lo distingue bien. Si ni la caja ni la
    silueta separan cubo y cilindro en una sesión, la confusión tiene una parte
    física (vista/resolución), no solo de entrenamiento.
    """
    out = {}
    sessions = sorted({s.session for s in samples})
    for key in ["global", *sessions]:
        rows = [(s, f) for s, f in zip(samples, feats)
                if (key == "global" or s.session == key) and s.label in ("cubo", "cilindro")]
        cubes = [f for s, f in rows if s.label == "cubo"]
        cyls = [f for s, f in rows if s.label == "cilindro"]
        if not cubes or not cyls:
            continue
        entry = {"n_cubo": len(cubes), "n_cilindro": len(cyls)}
        for name in ("aspect_caja", "aspect", "extent", "solidity", "fill"):
            a = auc([f[name] for f in cyls], [f[name] for f in cubes])
            entry[f"auc_{name}"] = None if a is None else max(a, 1 - a)
            entry[f"mediana_{name}"] = {
                "cubo": _median([f[name] for f in cubes]),
                "cilindro": _median([f[name] for f in cyls])}
        out[key] = entry
    return out


def _median(values):
    vals = [v for v in values if v is not None]
    return float(np.median(vals)) if vals else None


def run(ctx, model_dir, evidence, log=print) -> dict:
    samples = ctx["samples"]
    log(f"diagnóstico: {len(samples)} recortes, modelo de evaluación {model_dir}")
    ps, pc = predict(model_dir, samples)
    feats = [_features(s) for s in samples]
    subsets = defaultdict(list)
    for i, s in enumerate(samples):
        subsets[ctx["subset_of"][s.original]].append(i)
    result = {"modelo": str(model_dir), "subconjuntos": {}, "notas": SUBSET_NOTE}
    for name in SUBSET_ORDER:
        idx = subsets.get(name, [])
        if not idx:
            continue
        result["subconjuntos"][name] = _subset_block([samples[i] for i in idx], ps[idx],
                                                     pc[idx], [feats[i] for i in idx])
    non_test = [i for i in range(len(samples)) if ctx["subset_of"][samples[i].original] != "test"]
    result["ambiguedad_cubo_cilindro"] = ambiguity([samples[i] for i in non_test],
                                                   [feats[i] for i in non_test])
    result["calidad_recorte"] = _crop_quality(samples, feats, non_test)
    result["galerias"] = _galleries(ctx, samples, ps, Path(evidence) / "galerias")
    return result


def _crop_quality(samples, feats, idx) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for i in idx:
        s, f = samples[i], feats[i]
        key = f"{s.session}|{s.label}"
        for name in ("corte", "fill", "dark", "aspect_caja", "solidity", "extent"):
            by[key][name].append(f[name])
        by[key]["crop_px"].append(s.crop_px)
        by[key]["brillo"].append(s.brightness)
        by[key]["nitidez"].append(f["nitidez"])
    out = {}
    for key, cols in sorted(by.items()):
        out[key] = {"n": len(cols["crop_px"]),
                    "cortadas": int(sum(bool(v) for v in cols["corte"])),
                    **{f"mediana_{k}": _median(v) for k, v in cols.items() if k != "corte"}}
    return out


def _galleries(ctx, samples, ps, folder) -> list:
    """Una galería por sesión: hasta 16 recortes por clase, en orden de captura.

    Borde: verde = bien clasificado; rojo = mal; gris = el modelo lo vio al entrenar.
    """
    pred = np.argmax(ps, 1)
    by = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(samples):
        by[s.session][s.label].append(i)
    paths = []
    for session in sorted(by):
        rows = []
        for label in CLASS_LABELS:
            idx = sorted(by[session].get(label, []),
                         key=lambda i: samples[i].captured_utc or samples[i].original)
            if not idx:
                continue
            step = max(1, len(idx) // GALLERY_PER_CLASS)
            picked = idx[::step][:GALLERY_PER_CLASS]
            tiles = []
            for i in picked:
                seen = ctx["subset_of"][samples[i].original] == "train"
                good = CLASS_LABELS[pred[i]] == samples[i].label
                border = (160, 160, 160) if seen else ((40, 170, 40) if good else (30, 30, 220))
                tiles.append((samples[i].crop, border))
            rows.append((f"{label} ({len(idx)})", tiles))
        path = Path(folder) / f"galeria_{session}.png"
        consumed = " - PRUEBA YA CONSUMIDA (solo informativa)" if session == "sesion_10" else ""
        gallery(rows, path, f"{session}: verde=bien, rojo=mal, gris=visto en entrenamiento "
                            f"(modelo eval M2d){consumed}")
        paths.append(str(path.name))
    return paths
