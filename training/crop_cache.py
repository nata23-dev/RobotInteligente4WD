"""Caché local de recortes para los experimentos de M2c (ignorada por git).

Construir las muestras (``training.data.build_samples``) exige decodificar cada
original y pasar la percepción completa: es lo lento y lo único que toca el
dataset. La caché lo hace **una vez** y guarda, por muestra:

* el recorte BGR exacto con ``crop_margin`` (lo que ve la CNN en vivo);
* un **contexto** BGR con margen ``CONTEXT_MARGIN`` (0,30) alrededor de la misma
  caja, su origen en la imagen normalizada y el tamaño de esa imagen, para que
  los aumentos de caja (``training.augment.augment_cached``) recorten al azar
  sin volver a abrir el dataset;
* todos los metadatos de ``Sample`` (sesión, etiqueta efectiva, origen de la
  caja, brillo, ``crop_px``, SHA‑256 del original…).

Solo lectura del dataset: se usa ``build_samples`` (que no escribe) y unos pocos
``read_bytes`` para la huella. La caché vive en ``models/_cache_recortes/``
(``.gitignore``) y NO contiene modelos; no se publica.

**Invalidación**: la huella (``source_fingerprint``) cubre los registros
efectivos (etiqueta, color, revisión, sesión, marcas), el tamaño y la fecha de
cada original, el sidecar de visión, la versión de la caché, el perfil, el
margen de contexto y el código que decide las cajas y los recortes. Si algo
cambia, la caché se reconstruye.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ai.preprocess import PreprocessSpec, classifier_input
from training.data import DatasetBuild, Sample, build_samples

CACHE_VERSION = 1
CONTEXT_MARGIN = 0.30
DEFAULT_DIR_NAME = "_cache_recortes"
# Código que determina qué muestras salen y con qué píxeles (si cambia, se reconstruye).
_CODE_FILES = ("training/data.py", "ai/perception.py", "ai/transforms.py", "ai/preprocess.py",
               "app/vision_config.py", "dataset/labels.py")
_SCALAR_FIELDS = ("original", "session", "label", "color", "box", "box_source", "crop_margin",
                  "crop_px", "brightness", "sha256", "captured_utc", "review_state", "flags",
                  "index_in_photo", "group", "context_origin", "image_shape")


def _sha_file(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def source_fingerprint(root, profile="inicial_rojo", context_margin=CONTEXT_MARGIN) -> str:
    """Huella de todo lo que determina el contenido de la caché (lectura pura)."""
    from dataset.labels import resolve

    root = Path(root).resolve()
    resolution = resolve(root)  # lectura pura (no consistent()/recover())
    rows = []
    for r in resolution.records:
        path = root / r["original"]
        stat = path.stat() if path.is_file() else None
        rows.append([r.get("original"), r.get("session"), r.get("source"), r.get("shape"),
                     r.get("color"), r.get("negative_kind"), r.get("review_state"),
                     sorted(r.get("flags") or ()), stat.st_size if stat else None,
                     stat.st_mtime_ns if stat else None])
    rows.sort(key=lambda row: str(row[0]))
    repo = Path(__file__).resolve().parents[1]
    payload = {
        "cache_version": CACHE_VERSION,
        "profile": profile,
        "context_margin": context_margin,
        "records": rows,
        "corrections_digest": resolution.corrections_digest,
        "vision_sidecar": _sha_file(root / "metadata" / "vision_v2.jsonl"),
        "code": {name: _sha_file(repo / name) for name in _CODE_FILES},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _sample_row(s: Sample) -> dict:
    row = {}
    for name in _SCALAR_FIELDS:
        value = getattr(s, name)
        row[name] = list(value) if isinstance(value, tuple) else value
    return row


def _sample_from_row(row: dict, crop, context, spec) -> Sample:
    values = dict(row)
    for name in ("box", "flags", "context_origin", "image_shape"):
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return Sample(**values, crop=crop, context=context, x=classifier_input(crop, spec))


def save_cache(build: DatasetBuild, folder, fingerprint: str) -> Path:
    """Escribe ``recortes.npz`` + ``muestras.json`` de forma atómica (``.tmp`` → final)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for prefix, items in (("in", build.samples), ("oop", build.out_of_profile)):
        for i, s in enumerate(items):
            if s.crop is None or s.context is None:
                raise ValueError("Muestra sin recorte/contexto: construye con context_margin")
            arrays[f"{prefix}_crop_{i:05d}"] = s.crop
            arrays[f"{prefix}_ctx_{i:05d}"] = s.context
    meta = {
        "cache_version": CACHE_VERSION,
        "fingerprint": fingerprint,
        "context_margin": CONTEXT_MARGIN,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build": {
            "root": build.root, "profile": build.profile,
            "excluded": build.excluded, "corrections_digest": build.corrections_digest,
            "corrections_present": build.corrections_present,
            "findings": [str(f) for f in build.findings], "groups": build.groups,
            "duplicates": [list(d) for d in build.duplicates],
            "crop_margin_values": list(build.crop_margin_values),
            "unreviewed_sessions": list(build.unreviewed_sessions),
            "elapsed_s": build.elapsed_s,
        },
        "samples": [_sample_row(s) for s in build.samples],
        "out_of_profile": [_sample_row(s) for s in build.out_of_profile],
    }
    tmp_npz, tmp_json = folder / "recortes.tmp.npz", folder / "muestras.tmp.json"
    np.savez(tmp_npz, **arrays)
    tmp_json.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp_npz.replace(folder / "recortes.npz")
    tmp_json.replace(folder / "muestras.json")  # el JSON final marca la caché completa
    return folder


def load_cache(folder, fingerprint: str | None = None, spec: PreprocessSpec | None = None):
    """``DatasetBuild`` desde la caché, o ``None`` si falta o la huella no coincide."""
    folder = Path(folder)
    meta_path, npz_path = folder / "muestras.json", folder / "recortes.npz"
    if not (meta_path.is_file() and npz_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_version") != CACHE_VERSION:
        return None
    if fingerprint is not None and meta.get("fingerprint") != fingerprint:
        return None
    spec = PreprocessSpec() if spec is None else spec
    with np.load(npz_path, allow_pickle=False) as data:
        samples = [_sample_from_row(row, data[f"in_crop_{i:05d}"], data[f"in_ctx_{i:05d}"], spec)
                   for i, row in enumerate(meta["samples"])]
        oop = [_sample_from_row(row, data[f"oop_crop_{i:05d}"], data[f"oop_ctx_{i:05d}"], spec)
               for i, row in enumerate(meta["out_of_profile"])]
    b = meta["build"]
    return DatasetBuild(
        root=b["root"], profile=b["profile"], samples=samples, out_of_profile=oop,
        excluded=b["excluded"], corrections_digest=b["corrections_digest"],
        corrections_present=b["corrections_present"], findings=tuple(b["findings"]),
        groups=b["groups"], duplicates=[tuple(d) for d in b["duplicates"]],
        crop_margin_values=tuple(b["crop_margin_values"]),
        unreviewed_sessions=tuple(b["unreviewed_sessions"]), elapsed_s=b["elapsed_s"],
    )


def cached_build(root, cache_root, profile="inicial_rojo", log=print):
    """Caché válida o reconstrucción (solo lectura del dataset). ``(build, info)``."""
    fingerprint = source_fingerprint(root, profile)
    folder = Path(cache_root) / fingerprint[:16]
    started = time.monotonic()
    build = load_cache(folder, fingerprint)
    if build is not None:
        info = {"cache": str(folder), "fingerprint": fingerprint, "rebuilt": False,
                "seconds": round(time.monotonic() - started, 1)}
        log(f"caché de recortes válida: {folder} ({len(build.samples)} muestras)")
        return build, info
    log("construyendo la caché de recortes (lectura del dataset)…")
    build = build_samples(root, profile, keep_normalized=False, context_margin=CONTEXT_MARGIN)
    save_cache(build, folder, fingerprint)
    info = {"cache": str(folder), "fingerprint": fingerprint, "rebuilt": True,
            "seconds": round(time.monotonic() - started, 1)}
    log(f"caché escrita en {folder} ({len(build.samples)} muestras, {info['seconds']} s)")
    return build, info


def with_spec(samples, spec: PreprocessSpec) -> list:
    """Copias de las muestras con ``x`` = ``classifier_input(crop, spec)`` (sin tocar las originales)."""
    return [replace(s, x=classifier_input(s.crop, spec)) for s in samples]
