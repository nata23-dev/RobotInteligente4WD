"""Datos de la CNN de FORMA y COLOR (M2d). Lógica pura (NumPy), sin TensorFlow.

* ``targets``/``head_weights``: objetivo de forma (4 clases) y de color (3 clases).
  La cabeza de color se entrena SOLO con positivos: en ``no_objetivo`` su peso es
  0 (enmascarado) y su objetivo es un marcador que nunca contribuye a la pérdida.
  Pesos por clase inversos a la frecuencia en ambas cabezas (rojo ≫ verde/azul);
  en la de color, contados solo sobre positivos.

* Validación sin fugas entre ráfagas (``make_blocks``/``assign_folds``/``fold_split``):
  cada color nuevo está en UNA sola sesión, así que dejar una sesión fuera no
  sirve para evaluar color. Se usan bloques de ``BLOCK_SIZE`` fotos consecutivas
  por flujo ``(sesión, forma, color)`` ordenadas por ``captured_utc``:

  - La unidad es la FOTO original (sus recortes viajan juntos).
  - Quedan vinculadas en el mismo bloque las fotos de una ráfaga (capturas
    consecutivas a ≤ ``BURST_WINDOW_S`` s, la misma ventana que usa
    ``dataset.inventory`` para ráfagas) y los duplicados exactos (SHA‑256); un
    bloque se alarga antes que partir una ráfaga.
  - Bloques con duplicados exactos en flujos distintos van al mismo pliegue.
  - Margen de ``GAP`` fotos: cuando un bloque está en validación, las ``GAP``
    fotos anteriores y posteriores de su flujo NO se usan para entrenar en ese
    pliegue (se purgan; siguen teniendo su predicción en el pliegue propio).
  - ``K_FOLDS`` pliegues; cada flujo se reparte entre pliegues de forma
    equilibrada (codicioso y determinista con semilla).

  Esta validación es EXPLORATORIA: misma luz y mismas figuras entre
  entrenamiento y validación; no es una prueba independiente.

* ``read_block_split``: si ``metadata/split_sessions.json`` existe, tiene
  ``training_ready: true`` y declara el modo ``bloques`` (M0d), se usa su
  asignación por foto (entrenamiento/validación por bloques de tiempo y prueba
  = sesión reservada). El formato exacto de M0d aún no está publicado en el
  repositorio: el lector es tolerante y se declara provisional.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from app.contracts import CLASS_LABELS, COLORS, SHAPES

COLOR_CLASSES = COLORS
NEGATIVE = CLASS_LABELS.index("no_objetivo")
BLOCK_SIZE = 8
GAP = 2
K_FOLDS = 5
BURST_WINDOW_S = 3.0  # igual que dataset.inventory.BURST_WINDOW_S
SPLIT_SUBSETS = ("train", "validation", "test")
DEFAULT_RESERVED_SESSIONS = ("sesion_10",)


# ---------------------------------------------------------------------------
# Objetivos y pesos
# ---------------------------------------------------------------------------


def color_index(sample) -> int:
    """Índice de color de un POSITIVO; -1 para ``no_objetivo`` (enmascarado)."""
    if sample.label not in SHAPES:
        return -1
    if sample.color not in COLOR_CLASSES:
        raise ValueError(f"Positivo con color inválido: {sample.original} ({sample.color!r})")
    return COLOR_CLASSES.index(sample.color)


def targets(samples):
    """``(y_forma, y_color, máscara_color)``; ``y_color`` = 0 donde la máscara es 0."""
    y_shape = np.asarray([CLASS_LABELS.index(s.label) for s in samples], dtype=int)
    raw = np.asarray([color_index(s) for s in samples], dtype=int)
    mask = (raw >= 0).astype(np.float32)
    return y_shape, np.where(raw >= 0, raw, 0), mask


def inverse_frequency(y, num_classes, mask=None) -> np.ndarray:
    """Peso por clase = N / (clases presentes × n_clase) sobre las filas con máscara."""
    y = np.asarray(y, dtype=int)
    keep = np.ones(len(y), bool) if mask is None else np.asarray(mask) > 0
    counts = np.bincount(y[keep], minlength=num_classes).astype(float)
    present = counts > 0
    weights = np.zeros(num_classes)
    if present.any():
        weights[present] = keep.sum() / (present.sum() * counts[present])
    return weights


def head_weights(samples):
    """Pesos por muestra de cada cabeza: ``(w_forma, w_color, pesos_clase)``.

    ``w_color`` es 0 en los negativos (enmascarado de la cabeza de color).
    """
    y_shape, y_color, mask = targets(samples)
    shape_cw = inverse_frequency(y_shape, len(CLASS_LABELS))
    color_cw = inverse_frequency(y_color, len(COLOR_CLASSES), mask)
    w_shape = shape_cw[y_shape].astype(np.float32)
    w_color = (color_cw[y_color] * mask).astype(np.float32)
    info = {"forma": {c: float(w) for c, w in zip(CLASS_LABELS, shape_cw)},
            "color": {c: float(w) for c, w in zip(COLOR_CLASSES, color_cw)}}
    return w_shape, w_color, info


def combo(sample) -> str:
    """Combinación forma×color (9) o ``no_objetivo`` (sin color)."""
    return "no_objetivo" if sample.label not in SHAPES else f"{sample.label} {sample.color}"


def combos_order() -> list:
    return [f"{s} {c}" for s in SHAPES for c in COLOR_CLASSES] + ["no_objetivo"]


# ---------------------------------------------------------------------------
# Bloques temporales
# ---------------------------------------------------------------------------


def _time(value):
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass(frozen=True)
class Block:
    block_id: str
    stream: tuple  # (sesión, forma, color)
    originals: tuple  # en orden de captura
    position: int  # orden del bloque dentro de su flujo


def stream_of(sample) -> tuple:
    return (sample.session, sample.label, sample.color)


def _photos(samples):
    """Una entrada por foto original: ``original → (flujo, hora, sha256)``."""
    photos = {}
    for s in samples:
        if s.original in photos and photos[s.original][0] != stream_of(s):
            raise ValueError(f"Foto con dos flujos distintos: {s.original}")
        photos.setdefault(s.original, (stream_of(s), _time(s.captured_utc), s.sha256,
                                       str(s.captured_utc or "")))
    return photos


def make_blocks(samples, block_size=BLOCK_SIZE, burst_window_s=BURST_WINDOW_S):
    """Bloques por flujo. Devuelve ``(bloques, bloque_de_original, vecinos_de_margen)``.

    ``vecinos_de_margen[block_id]``: las ``GAP`` fotos anteriores y posteriores
    del bloque en su flujo (se purgan del entrenamiento cuando el bloque valida).
    """
    if block_size < 1:
        raise ValueError("block_size ≥ 1")
    photos = _photos(samples)
    by_stream = defaultdict(list)
    for original, (stream, t, sha, raw) in photos.items():
        by_stream[stream].append((t if t is not None else float("inf"), raw, original))
    blocks, block_of = [], {}
    for stream in sorted(by_stream, key=str):
        items = sorted(by_stream[stream])
        ordered = [o for _, _, o in items]
        times = [t for t, _, _ in items]
        current, position = [], 0
        for i, original in enumerate(ordered):
            linked = (
                i > 0
                and np.isfinite(times[i]) and np.isfinite(times[i - 1])
                and times[i] - times[i - 1] <= burst_window_s
            )
            if current and len(current) >= block_size and not linked:
                blocks.append(Block(_block_id(stream, position), stream, tuple(current), position))
                position += 1
                current = []
            current.append(original)
        if current:
            # Un resto muy corto se une al bloque anterior del mismo flujo.
            if blocks and blocks[-1].stream == stream and len(current) < block_size // 2:
                last = blocks.pop()
                blocks.append(Block(last.block_id, stream, last.originals + tuple(current),
                                    last.position))
            else:
                blocks.append(Block(_block_id(stream, position), stream, tuple(current), position))
    for b in blocks:
        for o in b.originals:
            block_of[o] = b.block_id
    neighbors = _margins(blocks, by_stream)
    return blocks, block_of, neighbors


def _block_id(stream, position) -> str:
    return f"{stream[0]}|{stream[1]}|{stream[2]}|{position:03d}"


def _margins(blocks, by_stream, gap=GAP):
    order = {}
    for stream, items in by_stream.items():
        order[stream] = [o for _, _, o in sorted(items)]
    out = {}
    for b in blocks:
        seq = order[b.stream]
        first, last = seq.index(b.originals[0]), seq.index(b.originals[-1])
        out[b.block_id] = tuple(seq[max(0, first - gap):first] + seq[last + 1:last + 1 + gap])
    return out


def assign_folds(samples, blocks, k=K_FOLDS, seed=42) -> dict:
    """``block_id → pliegue``. Bloques con duplicados exactos entre sí, al mismo pliegue.

    Codicioso: los grupos de bloques se recorren en orden aleatorio (semilla) y
    cada uno va al pliegue con MENOS fotos de su flujo (empates: menos fotos en
    total, luego el índice menor). Así cada flujo se reparte entre pliegues.
    """
    if k < 2:
        raise ValueError("k ≥ 2")
    uf = _UnionFind()
    block_of = {o: b.block_id for b in blocks for o in b.originals}
    first_by_sha = {}
    for s in samples:
        uf.find(block_of[s.original])
        if s.sha256 in first_by_sha:
            uf.union(first_by_sha[s.sha256], block_of[s.original])
        else:
            first_by_sha[s.sha256] = block_of[s.original]
    groups = defaultdict(list)
    for b in blocks:
        groups[uf.find(b.block_id)].append(b)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    per_stream = defaultdict(lambda: np.zeros(k, int))
    total = np.zeros(k, int)
    fold_of = {}
    for key in keys:
        members = groups[key]
        main = members[0].stream
        size = sum(len(b.originals) for b in members)
        fold = min(range(k), key=lambda f: (per_stream[main][f], total[f], f))
        for b in members:
            fold_of[b.block_id] = fold
            per_stream[b.stream][fold] += len(b.originals)
        total[fold] += size
    return fold_of


def fold_split(samples, block_of, fold_of, neighbors, fold):
    """Índices ``(entrenamiento, validación, purgados)`` de UN pliegue."""
    val_blocks = {b for b, f in fold_of.items() if f == fold}
    purged_originals = set()
    for b in val_blocks:
        purged_originals.update(neighbors.get(b, ()))
    train, val, purged = [], [], []
    for i, s in enumerate(samples):
        block = block_of[s.original]
        if block in val_blocks:
            val.append(i)
        elif s.original in purged_originals:
            purged.append(i)
        else:
            train.append(i)
    return train, val, purged


def inner_split(samples, indices, block_of, seed, fraction=0.15):
    """Validación interna (solo parada temprana) POR BLOQUES dentro de ``indices``.

    Por flujo, ~``fraction`` de sus bloques (al menos 1 si el flujo tiene ≥ 4
    bloques en entrenamiento). Devuelve ``(ajuste, validación_interna)``.
    """
    rng = np.random.default_rng(seed)
    by_stream = defaultdict(set)
    for i in indices:
        by_stream[stream_of(samples[i])].add(block_of[samples[i].original])
    held = set()
    for stream in sorted(by_stream, key=str):
        blocks = sorted(by_stream[stream])
        n = int(round(len(blocks) * fraction))
        if len(blocks) >= 4:
            n = max(1, n)
        if n:
            held.update(rng.choice(blocks, size=n, replace=False).tolist())
    fit = [i for i in indices if block_of[samples[i].original] not in held]
    val = [i for i in indices if block_of[samples[i].original] in held]
    return fit, val


def block_summary(samples, blocks, fold_of) -> dict:
    """Resumen para el informe: bloques y fotos por pliegue y por combinación."""
    per_fold = Counter()
    combos = defaultdict(Counter)
    photos_fold = {}
    for b in blocks:
        photos_fold.update({o: fold_of[b.block_id] for o in b.originals})
    seen = set()
    for s in samples:
        if s.original in seen:
            continue
        seen.add(s.original)
        per_fold[photos_fold[s.original]] += 1
        combos[combo(s)][photos_fold[s.original]] += 1
    sizes = [len(b.originals) for b in blocks]
    return {
        "blocks": len(blocks),
        "block_size_target": BLOCK_SIZE,
        "block_sizes": {"min": min(sizes), "max": max(sizes),
                        "median": float(np.median(sizes))} if sizes else None,
        "gap_photos": GAP,
        "photos_per_fold": {str(f): int(n) for f, n in sorted(per_fold.items())},
        "photos_per_combo_and_fold": {c: {str(f): int(n) for f, n in sorted(v.items())}
                                      for c, v in sorted(combos.items())},
    }


def blocks_digest(blocks, fold_of) -> str:
    rows = sorted((b.block_id, list(b.originals), fold_of[b.block_id]) for b in blocks)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


# ---------------------------------------------------------------------------
# División por bloques de M0d (si existe y está habilitada)
# ---------------------------------------------------------------------------


def read_block_split(root):
    """``(asignación original → subconjunto | None, motivos)``. Solo lectura.

    Se acepta solo si existe ``metadata/split_sessions.json`` con
    ``training_ready: true`` y modo ``bloques`` (``mode`` o ``modo``) y cada
    elemento de ``items`` trae su foto (``image``/``original``) y su subconjunto
    (``subset``/``conjunto``) en train/validation/test. Si no, ``None`` y por qué.
    """
    path = Path(root) / "metadata" / "split_sessions.json"
    if not path.is_file():
        return None, ["no existe metadata/split_sessions.json"]
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return None, [f"split_sessions.json ilegible: {exc}"]
    if not isinstance(data, dict):
        return None, ["split_sessions.json no es un objeto"]
    reasons = []
    if data.get("training_ready") is not True:
        reasons.append("training_ready no es true")
    mode = data.get("mode", data.get("modo"))
    if mode != "bloques":
        reasons.append(f"modo {mode!r} ≠ 'bloques' (división por sesión: no sirve para color)")
    assignment = {}
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        original = item.get("image", item.get("original"))
        subset = item.get("subset", item.get("conjunto"))
        if isinstance(original, str) and subset in SPLIT_SUBSETS:
            assignment[original] = subset
    if not assignment:
        reasons.append("sin asignación por foto en items")
    if reasons:
        return None, reasons
    return assignment, []


def apply_reserved(samples, reserved=DEFAULT_RESERVED_SESSIONS):
    """Separa las sesiones reservadas como prueba independiente (no se tocan)."""
    reserved = set(reserved or ())
    kept = [s for s in samples if s.session not in reserved]
    held = sorted({s.session for s in samples if s.session in reserved})
    return kept, held
