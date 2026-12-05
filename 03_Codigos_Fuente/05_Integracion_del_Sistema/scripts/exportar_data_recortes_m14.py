"""Exporta paquete ZIP de carpetas por clase desde los derivados M14 para Colab (Etapa 5).

Reutiliza el formato de M11b (``Data/entrenamiento/<clase>/``, ``Data/validacion/<clase>/``,
``Data/externa_s11/<clase>/``, manifiesto CSV, resumen JSON y ZIP) y la misma partición
por bloques de sesión de ``training.fc_data`` (sin fugas entre sesiones, ráfagas,
duplicados ni derivados; ``sesion_11`` solo prueba externa).

No modifica ``scripts/exportar_data_carpetas.py``, no toca ``models/`` ni ``dataset/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data import Sample
from training.fc_data import assign_folds, fold_split, make_blocks


def external_folder_name(session_name: str) -> str:
    clean = str(session_name).strip()
    if clean.startswith("sesion_"):
        return "externa_s" + clean[len("sesion_") :]
    return "externa_" + clean


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def split_groups(samples: list[Sample], seed: int = 42, minimum: int = 15):
    """Misma regla de partición por bloques de sesión que M11b."""
    blocks, block_of, neighbors = make_blocks(samples)
    folds = assign_folds(samples, blocks, k=5, seed=seed)
    candidates = []
    for fold in range(5):
        train, val, purged = fold_split(samples, block_of, folds, neighbors, fold)
        counts = Counter(samples[i].label for i in val)
        deficit = sum(
            max(0, minimum - counts[c])
            for c in ("cubo", "cilindro", "prisma_triangular")
        )
        train_counts = Counter(samples[i].label for i in train)
        missing = sum(
            train_counts[c] == 0
            for c in ("cubo", "cilindro", "prisma_triangular", "no_objetivo")
        )
        candidates.append(
            (
                (
                    missing,
                    deficit,
                    abs(len(val) / max(1, len(train) + len(val)) - 0.2),
                    fold,
                ),
                train,
                val,
                purged,
            )
        )
    score, train, val, purged = min(candidates)
    assignment = {
        i: subset
        for subset, indices in [
            ("entrenamiento", train),
            ("validacion", val),
            ("purgado", purged),
        ]
        for i in indices
    }
    return assignment, block_of, {
        "fold": score[-1],
        "minimum_deficit": score[1],
        "missing_train_classes": score[0],
        "margin_photos": 2,
    }


def audit_split(samples, assignment, block_of, external_samples=()):
    """Verifica cero fugas entre entrenamiento, validación y sesión externa."""
    groups = {
        subset: [s for i, s in enumerate(samples) if assignment[i] == subset]
        for subset in ("entrenamiento", "validacion")
    }
    for fld in ("original", "sha256"):
        if {getattr(s, fld) for s in groups["entrenamiento"]} & {
            getattr(s, fld) for s in groups["validacion"]
        }:
            raise ValueError(f"Fuga por {fld}")
    train_blocks = {block_of[s.original] for s in groups["entrenamiento"]}
    val_blocks = {block_of[s.original] for s in groups["validacion"]}
    if train_blocks & val_blocks:
        raise ValueError("Fuga de bloque o ráfaga")
    _, _, neighbors = make_blocks(samples)
    forbidden = {o for b in val_blocks for o in neighbors.get(b, ())}
    if forbidden & {s.original for s in groups["entrenamiento"]}:
        raise ValueError("Fuga por margen temporal")
    if any(s.review_state != "aceptada" for s in list(samples) + list(external_samples)):
        raise ValueError("Muestra sin aceptar")
    ext_sessions = {s.session for s in external_samples}
    ext_originals = {s.original for s in external_samples}
    ext_shas = {s.sha256 for s in external_samples}
    pool_tv = groups["entrenamiento"] + groups["validacion"]
    if ext_sessions & {s.session for s in pool_tv}:
        raise ValueError("Sesión externa mezclada en entrenamiento o validación")
    if ext_originals & {s.original for s in pool_tv}:
        raise ValueError("Foto externa mezclada en entrenamiento o validación")
    if ext_shas & {s.sha256 for s in pool_tv}:
        raise ValueError("Duplicado SHA-256 de foto externa en entrenamiento o validación")
    return {
        "original_overlap": 0,
        "sha256_overlap": 0,
        "block_overlap": 0,
        "temporal_margin_overlap": 0,
        "external_overlap": 0,
        "only_accepted": True,
    }


def _quality_check(row: dict, min_crop_px: int) -> str:
    if row.get("review_state") != "aceptada":
        return "no_aceptada"
    bx, by, bw, bh = row["box"]
    if not (0.35 <= bw / max(1, bh) <= 2.85):
        return "aspecto_invalido"
    if int(row.get("crop_px", 0)) < min_crop_px:
        return "menor_min_crop_px"
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--derivados", type=Path, default=ROOT / "derivados_recortes_m14")
    ap.add_argument("--salida", type=Path, default=ROOT / "exportacion_colab_m14")
    ap.add_argument("--evidencia", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase14_percepcion")
    ap.add_argument("--externa", type=str, default="sesion_11")
    ap.add_argument("--min-crop-px", type=int, default=24)
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args(argv)

    deriv_root = args.derivados.resolve()
    manifest_in = deriv_root / "manifest_derivados.jsonl"
    if not manifest_in.is_file():
        raise FileNotFoundError(
            f"No existe {manifest_in}; ejecute primero scripts/regenerar_recortes_m14.py"
        )

    rows = [
        json.loads(line)
        for line in manifest_in.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest_in_sha = sha256_file(manifest_in)

    kept_tv_rows = []
    kept_ext_rows = []
    quality_dropped = Counter()

    for row in rows:
        crop_path = deriv_root / row["derived"]
        if not crop_path.is_file():
            quality_dropped["archivo_derivado_ausente"] += 1
            continue
        q = _quality_check(row, args.min_crop_px)
        if q:
            quality_dropped[q] += 1
            continue
        if args.externa and str(row["session"]) == args.externa:
            kept_ext_rows.append(row)
        else:
            kept_tv_rows.append(row)

    def _to_sample(row: dict) -> Sample:
        return Sample(
            original=row["original"],
            session=str(row["session"]),
            label=str(row["label"]),
            color=str(row["color"]),
            box=tuple(int(v) for v in row["box"]),
            box_source=str(row["box_source"]),
            crop_margin=float(row["crop_margin"]),
            crop_px=int(row["crop_px"]),
            brightness=0.0,
            sha256=str(row["original_sha256"]),
            captured_utc=row.get("captured_utc"),
            review_state=str(row["review_state"]),
            flags=tuple(row.get("flags") or ()),
            index_in_photo=int(row.get("index_in_photo", 0)),
        )

    tv_samples = [_to_sample(r) for r in kept_tv_rows]
    ext_samples = [_to_sample(r) for r in kept_ext_rows]

    assignment, block_of, split_meta = split_groups(tv_samples, seed=args.semilla)
    audit = audit_split(tv_samples, assignment, block_of, external_samples=ext_samples)

    out_root = args.salida.resolve()
    data_dir = out_root / "Data"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    ext_folder = external_folder_name(args.externa) if args.externa else None
    coverage = {}
    csv_rows = []

    def _export_item(subset_name: str, row: dict, block_id: str):
        cls_dir = data_dir / subset_name / row["label"]
        cls_dir.mkdir(parents=True, exist_ok=True)
        src = deriv_root / row["derived"]
        fname = f"{row['session']}_{Path(row['derived']).name}"
        dst = cls_dir / fname
        shutil.copy2(src, dst)
        b = coverage.setdefault(
            subset_name,
            {"clase": Counter(), "forma_color": Counter(), "sesion": Counter()},
        )
        b["clase"][row["label"]] += 1
        b["forma_color"][f"{row['label']} {row['color']}"] += 1
        b["sesion"][row["session"]] += 1
        csv_rows.append(
            {
                "subset": subset_name,
                "export_rel": dst.relative_to(data_dir).as_posix(),
                "derived_rel": row["derived"],
                "original": row["original"],
                "original_sha256": row["original_sha256"],
                "session": row["session"],
                "block": block_id,
                "label": row["label"],
                "color": row["color"],
                "box": json.dumps(row["box"]),
                "box_source": row["box_source"],
                "detector_version": row["detector_version"],
            }
        )

    purged_count = 0
    for idx, row in enumerate(kept_tv_rows):
        sub = assignment[idx]
        if sub == "purgado":
            purged_count += 1
            continue
        _export_item(sub, row, block_of[row["original"]])

    if ext_folder:
        for row in kept_ext_rows:
            _export_item(ext_folder, row, f"externa:{row['session']}")

    manifest_csv = data_dir / "manifest_export.csv"
    if csv_rows:
        with manifest_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    frozen_cov = {
        sub: {k: dict(sorted(v.items())) for k, v in b.items()}
        for sub, b in sorted(coverage.items())
    }

    summary = {
        "source_derivados": str(deriv_root),
        "source_manifest_sha256": manifest_in_sha,
        "external_session": args.externa,
        "external_folder": ext_folder,
        "seed": args.semilla,
        "min_crop_px": args.min_crop_px,
        "total_derived_input": len(rows),
        "quality_dropped": dict(quality_dropped),
        "purged_temporal_margin": purged_count,
        "exported_total": len(csv_rows),
        "split_meta": split_meta,
        "leakage_audit": audit,
        "coverage": frozen_cov,
    }
    (data_dir / "resumen_export.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    zip_path = out_root / "Data_recortes_m14.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(data_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(out_root).as_posix())

    summary["zip_path"] = str(zip_path)
    summary["zip_bytes"] = zip_path.stat().st_size
    summary["zip_sha256"] = sha256_file(zip_path)

    (data_dir / "resumen_export.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.evidencia.mkdir(parents=True, exist_ok=True)
    ev_json = args.evidencia / "resumen_etapa5_export.json"
    ev_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[Etapa 5] Exportados={len(csv_rows)} (purgados={purged_count}, descartados_calidad={sum(quality_dropped.values())})"
    )
    for sub, b in frozen_cov.items():
        print(f"  {sub:15s}: total={sum(b['clase'].values())} clases={b['clase']}")
    print(
        f"  Auditoria fugas={audit}\n  ZIP={zip_path} ({summary['zip_bytes']/1024/1024:.2f} MB, sha256={summary['zip_sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
