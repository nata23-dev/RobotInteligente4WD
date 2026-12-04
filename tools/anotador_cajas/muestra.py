"""Generación de muestra estratificada de solo lectura para anotación de cajas.

Nunca escribe, renombra ni modifica nada dentro del dataset. Lee las etiquetas
efectivas desde ``dataset.labels.resolve`` y genera un manifiesto reproducible
con semilla fija.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from dataset.labels import resolve
from tools.anotador_cajas import EXTERNAL_SESSIONS, SCHEMA_VERSION, TOOL_VERSION

POSITIVE_SHAPES = ("cubo", "cilindro", "prisma_triangular")
BRIGHTNESS_EDGES = (60.0, 100.0, 140.0)
BRIGHTNESS_LABELS = ("oscura", "media_baja", "media_alta", "alta")


def brightness_bin(value: float | None) -> str:
    """Clasifica el brillo medio en los mismos tramos del proyecto (0-60-100-140-256)."""
    if value is None:
        return "desconocida"
    if value < BRIGHTNESS_EDGES[0]:
        return BRIGHTNESS_LABELS[0]
    if value < BRIGHTNESS_EDGES[1]:
        return BRIGHTNESS_LABELS[1]
    if value < BRIGHTNESS_EDGES[2]:
        return BRIGHTNESS_LABELS[2]
    return BRIGHTNESS_LABELS[3]


def file_sha256(path: Path) -> str:
    """Calcula el SHA-256 de un archivo en modo estrictamente de solo lectura."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_sha256(root: Path) -> tuple[str, int]:
    """Huella determinista de un directorio completo (rutas relativas + contenido)."""
    if not root.exists():
        return "MISSING", 0
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(root).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    return h.hexdigest(), len(files)


def _round_robin_select(buckets: dict, target: int, rng: random.Random) -> list:
    """Selecciona hasta ``target`` elementos repartiendo equitativamente entre cubetas."""
    if target <= 0 or not buckets:
        return []
    keys = sorted(buckets.keys())
    queues = {}
    for k in keys:
        items = list(buckets[k])
        items.sort(key=lambda r: r["original"])
        rng.shuffle(items)
        queues[k] = items
    selected = []
    while len(selected) < target:
        progressed = False
        for k in keys:
            if len(selected) >= target:
                break
            if queues[k]:
                selected.append(queues[k].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _stratified_pick(records: list, target: int, group_fn, sub_fn, rng: random.Random) -> list:
    """Selección estratificada en dos niveles: primero por ``group_fn``, luego por ``sub_fn``."""
    if not records or target <= 0:
        return []
    target = min(target, len(records))
    by_group = defaultdict(list)
    for rec in records:
        by_group[group_fn(rec)].append(rec)

    # Asignar cupo por grupo principal (reparto equitativo respetando disponibilidad)
    group_keys = sorted(by_group.keys())
    remaining = {k: len(by_group[k]) for k in group_keys}
    quotas = {k: 0 for k in group_keys}
    assigned = 0
    while assigned < target:
        active = [k for k in group_keys if remaining[k] > 0]
        if not active:
            break
        for k in active:
            if assigned >= target:
                break
            quotas[k] += 1
            remaining[k] -= 1
            assigned += 1

    picked = []
    for k in group_keys:
        sub_buckets = defaultdict(list)
        for rec in by_group[k]:
            sub_buckets[sub_fn(rec)].append(rec)
        picked.extend(_round_robin_select(sub_buckets, quotas[k], rng))
    return picked


def _normalize_transform(transform) -> dict:
    t = dict(transform or {})
    return {
        "rotation": int(t.get("rotation", 0)),
        "flip_horizontal": bool(t.get("flip_horizontal", False)),
        "flip_vertical": bool(t.get("flip_vertical", False)),
    }


def build_stratified_sample(
    dataset_root: Path,
    *,
    positives_target: int = 216,
    negatives_target: int = 36,
    seed: int = 42,
    external_sessions: tuple[str, ...] = EXTERNAL_SESSIONS,
    include_external: bool = True,
) -> dict:
    """Construye el manifiesto de muestra estratificada sin escribir en ``dataset_root``."""
    dataset_root = Path(dataset_root)
    resolution = resolve(dataset_root)
    accepted = [
        r
        for r in resolution.records
        if r["review_state"] == "aceptada"
        and r["source"] == "camara_real"
        and r["file_exists"]
        and (include_external or r["session"] not in external_sessions)
    ]

    positives = [r for r in accepted if r["shape"] in POSITIVE_SHAPES]
    negatives = [r for r in accepted if r["shape"] == "no_objetivo"]

    rng = random.Random(seed)
    chosen_pos = _stratified_pick(
        positives,
        positives_target,
        group_fn=lambda r: (r["shape"], r["color"]),
        sub_fn=lambda r: (r["session"], brightness_bin(r["brightness"])),
        rng=rng,
    )
    chosen_neg = _stratified_pick(
        negatives,
        negatives_target,
        group_fn=lambda r: (r["color"], r["negative_kind"] or "sin_tipo"),
        sub_fn=lambda r: (r["session"], brightness_bin(r["brightness"])),
        rng=rng,
    )

    chosen = chosen_pos + chosen_neg
    rng.shuffle(chosen)

    items = []
    for rec in chosen:
        rel = rec["original"]
        abs_path = dataset_root / Path(rel)
        is_ext = rec["session"] in external_sessions
        b_val = rec["brightness"]
        b_bin = brightness_bin(b_val)
        items.append(
            {
                "id": rel,
                "original": rel,
                "original_sha256": file_sha256(abs_path),
                "shape": rec["shape"],
                "color": rec["color"],
                "negative_kind": rec["negative_kind"],
                "session": rec["session"],
                "rol": "prueba_externa" if is_ext else "desarrollo",
                "es_prueba_externa": is_ext,
                "brightness": round(float(b_val), 3) if b_val is not None else None,
                "brightness_bin": b_bin,
                "transform": _normalize_transform(rec["transform"]),
                "captured_utc": rec["captured_utc"],
            }
        )

    summary = summarize_sample(items)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "external_sessions": list(external_sessions),
        "selection_policy": {
            "review_state": "aceptada",
            "source": "camara_real",
            "positives_target": positives_target,
            "negatives_target": negatives_target,
            "include_external": include_external,
            "external_note": (
                "Los elementos con rol='prueba_externa' (p. ej. sesion_11) solo se "
                "usan para evaluación final; nunca para ajustar parámetros."
            ),
        },
        "summary": summary,
        "items": items,
    }


def summarize_sample(items: list[dict]) -> dict:
    """Resume conteos de una muestra por estrato."""
    pos = [i for i in items if i["shape"] in POSITIVE_SHAPES]
    neg = [i for i in items if i["shape"] == "no_objetivo"]
    return {
        "total": len(items),
        "positives": len(pos),
        "negatives": len(neg),
        "by_rol": dict(sorted(Counter(i["rol"] for i in items).items())),
        "by_shape": dict(sorted(Counter(i["shape"] for i in items).items())),
        "by_color": dict(sorted(Counter(i["color"] for i in items).items())),
        "by_shape_color": {
            f"{k[0]}|{k[1]}": v
            for k, v in sorted(Counter((i["shape"], i["color"]) for i in items).items())
        },
        "by_session": dict(sorted(Counter(i["session"] for i in items).items())),
        "by_brightness_bin": dict(
            sorted(Counter(i["brightness_bin"] for i in items).items())
        ),
    }


def write_manifest_atomic(manifest: dict, output_path: Path) -> None:
    """Escribe el manifiesto JSON de forma atómica."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    payload = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(payload)
        f.flush()
        import os

        os.fsync(f.fileno())
    tmp.replace(output_path)


def load_manifest(manifest_path: Path) -> dict:
    """Carga un manifiesto de muestra y valida su estructura básica."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("Manifiesto de muestra inválido: falta la lista 'items'.")
    return data
