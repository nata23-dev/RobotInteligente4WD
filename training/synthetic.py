"""Datos SINTÉTICOS para pruebas y para el sondeo del entorno (nunca el dataset real).

* ``synthetic_image``: imagen BGR 240×320 con una figura roja dibujada
  (cuadrado → ``cubo``, círculo → ``cilindro``, triángulo → ``prisma_triangular``)
  o un negativo rojo (franja/anillo/mancha irregular), fondo gris con brillo
  variable y ruido. Devuelve también la caja verdadera.
* ``write_synthetic_dataset``: escribe en un directorio TEMPORAL un dataset con
  la misma estructura que ``dataset/`` (``images/``, ``metadata/manifest.csv``,
  ``metadata/vision_v2.jsonl``, ``metadata/reviews.json`` y, opcionalmente,
  ``metadata/split_sessions.json``) para probar la tubería extremo a extremo.

M2d: ``color`` (rojo, verde, azul) para figuras y negativos de color, con el
MISMO consumo del generador aleatorio que el rojo (las pruebas anteriores dan
idénticas imágenes). Los colores sintéticos caen en los rangos HSV POR DEFECTO
de la aplicación; no imitan la luz fría del dataset real.

Rotulado: todo lo generado aquí es ``fixture_prueba``/sintético; no mide nada real.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np

from app.contracts import CLASS_LABELS

RED = (30, 30, 200)  # BGR: detectado como "rojo" por el HSV por defecto
# M2d: colores sintéticos BGR dentro del HSV por defecto (verde H≈60, azul H≈112).
COLOR_BGR = {"rojo": RED, "verde": (40, 170, 40), "azul": (200, 90, 30)}


def synthetic_image(label: str, rng, size=(240, 320), color: str = "rojo"):
    """``(imagen BGR, caja (x, y, w, h))`` con una figura o un negativo de ``color``."""
    if color not in COLOR_BGR:
        raise ValueError(f"Color sintético desconocido: {color!r}")
    height, width = size
    background = int(rng.integers(40, 200))
    image = np.full((height, width, 3), background, np.uint8)
    image = np.clip(image.astype(np.int16) + rng.integers(-12, 12, image.shape), 0, 255)
    image = image.astype(np.uint8)
    side = int(rng.integers(40, 90))
    cx = int(rng.integers(side, width - side))
    cy = int(rng.integers(side, height - side))
    shade = tuple(int(np.clip(c * rng.uniform(0.75, 1.2), 0, 255)) for c in COLOR_BGR[color])
    if label == "cubo":
        cv2.rectangle(image, (cx - side // 2, cy - side // 2), (cx + side // 2, cy + side // 2),
                      shade, -1)
    elif label == "cilindro":
        cv2.circle(image, (cx, cy), side // 2, shade, -1)
    elif label == "prisma_triangular":
        pts = np.array([[cx, cy - side // 2], [cx - side // 2, cy + side // 2],
                        [cx + side // 2, cy + side // 2]], np.int32)
        cv2.fillPoly(image, [pts], shade)
    elif label == "no_objetivo":
        kind = int(rng.integers(0, 3))
        if kind == 0:
            cv2.rectangle(image, (cx - side, cy - 6), (cx + side, cy + 6), shade, -1)
        elif kind == 1:
            cv2.circle(image, (cx, cy), side // 2, shade, 7)
        else:
            pts = (rng.normal(0, side / 3, (7, 2)) + (cx, cy)).astype(np.int32)
            cv2.fillPoly(image, [cv2.convexHull(pts)], shade)
    else:
        raise ValueError(f"Etiqueta sintética desconocida: {label!r}")
    mask = cv2.inRange(image, np.array(shade) - 1, np.array(shade) + 1)
    x, y, w, h = cv2.boundingRect(mask)
    return image, (int(x), int(y), int(w), int(h))


def synthetic_inputs(n_per_class: int, seed: int = 0):
    """Entradas preprocesadas ``(x, y)`` sintéticas, equilibradas por clase."""
    from ai.preprocess import classifier_input, crop_from_box

    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n_per_class):
        for index, label in enumerate(CLASS_LABELS):
            image, box = synthetic_image(label, rng)
            crop, _ = crop_from_box(image, box, 0.12)
            xs.append(classifier_input(crop))
            ys.append(index)
    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=int)


def _png(image) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("No se pudo codificar PNG sintético")
    return data.tobytes()


def _captured(s_index, c_index, k, legacy):
    """Hora de captura sintética. ``legacy``: el formato de M2 (idéntico a antes,
    solo rojo). Con colores (M2d): un día por sesión, una hora por (clase, color)
    y tomas separadas 10 s, siempre válidas aunque haya muchas fotos."""
    if legacy:
        return f"2026-11-30T00:{s_index:02d}:{k:02d}+00:00"
    seconds = k * 10
    return (f"2026-11-{s_index + 1:02d}T{c_index:02d}:{seconds // 60 % 60:02d}:"
            f"{seconds % 60:02d}+00:00")


def write_synthetic_dataset(root, sessions=("sesion_01", "sesion_02", "sesion_03"),
                            per_class=6, seed=0, split=None, corrections=False,
                            training_ready=True, colors=None):
    """Dataset sintético en ``root`` (debe ser un directorio temporal).

    ``split``: ``None`` (sin ``split_sessions.json``) o mapeo sesión → subconjunto.
    ``corrections``: si es verdadero, escribe un ``label_corrections.jsonl`` vacío
    de eventos (presente) para ejercitar ``corrections_digest``.
    ``colors`` (M2d): ``None`` = solo rojo, exactamente como antes; o un mapeo
    sesión → colores de esa sesión (p. ej. una sesión por color, como las 06–08
    reales). Los negativos de cada color se rotulan ``no_objetivo`` con ese color.
    """
    from app.vision_config import defaults

    root = Path(root)
    rng = np.random.default_rng(seed)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    manifest_rows, sidecar, reviews = [], [], {}
    legacy = colors is None
    for s_index, session in enumerate(sessions):
        session_colors = ("rojo",) if legacy else tuple(colors[session])
        for label in CLASS_LABELS:
            for c_index, color in enumerate(session_colors):
                for k in range(per_class):
                    image, _ = synthetic_image(label, rng, color=color)
                    tag = "" if color == "rojo" else color[:2]
                    name = f"images/{label}/{session}/{s_index:02d}{label[:3]}{tag}{k:03d}.png"
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data = _png(image)
                    path.write_bytes(data)
                    _append(manifest_rows, sidecar, reviews, name, label, color, session,
                            _captured(s_index, c_index + 10 * CLASS_LABELS.index(label), k,
                                      legacy), data, image, defaults)
    return _finish_dataset(root, manifest_rows, sidecar, reviews, corrections, split,
                           training_ready)


def _append(manifest_rows, sidecar, reviews, name, label, color, session, captured, data,
            image, defaults):
    """Registra una foto sintética en manifiesto, sidecar de visión y revisiones."""
    manifest_rows.append({
        "image": name, "shape": label, "color": color, "session": session,
        "source": "camara_real",
        "captured_utc": captured,
    })
    sidecar.append({
        "schema_version": 2, "original": name, "source": "camara_real",
        "shape": label, "color": color, "session": session,
        "transform": defaults(), "review": "aceptada", "crop": None,
        "roi": None,
        "quality": {"sha256": hashlib.sha256(data).hexdigest(),
                    "brightness_mean": float(image.mean())},
        "negative_kind": (("objeto_rojo_ajeno" if color == "rojo" else "otro")
                          if label == "no_objetivo" else None),
    })
    reviews[name] = {"state": "aceptada", "updated_utc": "2026-11-30T00:00:00+00:00"}


def _finish_dataset(root, manifest_rows, sidecar, reviews, corrections, split, training_ready):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(manifest_rows[0]))
    writer.writeheader()
    writer.writerows(manifest_rows)
    (root / "metadata" / "manifest.csv").write_text(buffer.getvalue(), encoding="utf-8")
    (root / "metadata" / "vision_v2.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in sidecar), encoding="utf-8")
    (root / "metadata" / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")
    digest = None
    if corrections:
        data = b""
        (root / "metadata" / "label_corrections.jsonl").write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
    if split is not None:
        payload = {"schema_version": 2, "valid": True, "training_ready": training_ready,
                   "seed": 42, "sessions": dict(split), "items": [], "warnings": []}
        if digest is not None:
            payload["corrections_digest"] = digest
        (root / "metadata" / "split_sessions.json").write_text(json.dumps(payload),
                                                               encoding="utf-8")
    return root
