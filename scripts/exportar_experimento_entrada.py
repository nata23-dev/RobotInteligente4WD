"""Exportador local (solo lectura) para el Experimento M22: imagen completa vs recortes.

Genera un paquete ZIP autocontenido para Google Colab con las 5 representaciones
de entrada (A, B, C, D, E), manifiesto CSV con etiquetas, sesión, identificador
de foto original, bloque de ráfaga/duplicado, partición (desarrollo / externa_s11),
caja normalizada de la figura para Grad-CAM, bandera de subconjunto común, informe
de cobertura y huellas SHA-256.

Estrictamente de solo lectura sobre ``--dataset``. Verifica SHA-256 de ``dataset/``
y ``dataset/metadata/`` antes y después de exportar.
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

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.contracts import CLASS_LABELS
from dataset.labels import resolve
from training.data import Sample, _sidecar, locate, vision_config_for
from training.experimento_entrada.recorte_m14 import locate_m14_refined
from training.experimento_entrada.transformaciones import (
    extract_context_window,
    extract_crop_variant,
    orient_image_like_app,
    pad_to_square_with_box,
)
from training.fc_data import make_blocks

CONFIG_PATH = ROOT / "training" / "experimento_entrada" / "config_experimento.json"


def tree_sha256(root: Path) -> dict:
    """Calcula huella SHA-256 determinista de todos los archivos bajo ``root``."""
    root = Path(root)
    if not root.exists():
        return {"sha256": None, "files": 0, "bytes": 0}
    files = sorted(p for p in root.rglob("*") if p.is_file())
    h = hashlib.sha256()
    total_bytes = 0
    for p in files:
        rel = p.relative_to(root).as_posix()
        data = p.read_bytes()
        total_bytes += len(data)
        fh = hashlib.sha256(data).hexdigest()
        h.update(f"{rel}:{fh}\n".encode("utf-8"))
    return {"sha256": h.hexdigest(), "files": len(files), "bytes": total_bytes}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_m18_annotations(path: Path | None) -> dict[str, tuple[int, int, int, int]]:
    """Carga anotaciones manuales de cajas de M18 (``anotaciones.jsonl``) si existen."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, tuple[int, int, int, int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        orig = row.get("original") or row.get("image")
        box = row.get("box") or row.get("bbox")
        if orig and isinstance(box, (list, tuple)) and len(box) == 4:
            out[str(orig)] = tuple(int(round(v)) for v in box)
    return out


def _quality_ok_box(
    box: tuple[int, int, int, int],
    img_shape: tuple[int, int],
    min_crop_px: int,
    aspect_range: tuple[float, float],
    reject_border: bool = False,
) -> tuple[bool, str]:
    h, w = img_shape
    bx, by, bw, bh = box
    if bw <= 0 or bh <= 0:
        return False, "caja_vacia"
    if max(bw, bh) < min_crop_px:
        return False, "menor_min_crop_px"
    aspect = bw / float(max(1, bh))
    if not (aspect_range[0] <= aspect <= aspect_range[1]):
        return False, "aspecto_invalido"
    if reject_border and (bx <= 0 or by <= 0 or bx + bw >= w or by + bh >= h):
        return False, "caja_toca_borde"
    return True, ""


def audit_zero_leakage(rows: list[dict], external_session: str) -> dict:
    """Audita estrictamente cero fugas entre desarrollo y prueba externa."""
    dev = [r for r in rows if r["subset"] == "desarrollo"]
    ext = [r for r in rows if r["subset"] != "desarrollo"]

    dev_orig = {r["original"] for r in dev}
    ext_orig = {r["original"] for r in ext}
    dev_sha = {r["original_sha256"] for r in dev}
    ext_sha = {r["original_sha256"] for r in ext}
    dev_blk = {r["block_id"] for r in dev}
    ext_blk = {r["block_id"] for r in ext}
    dev_sess = {r["session"] for r in dev}
    ext_sess = {r["session"] for r in ext}

    if dev_orig & ext_orig:
        raise ValueError(f"Fuga de foto original entre desarrollo y externa: {len(dev_orig & ext_orig)}")
    if dev_sha & ext_sha:
        raise ValueError(f"Fuga de duplicado SHA-256 entre desarrollo y externa: {len(dev_sha & ext_sha)}")
    if dev_blk & ext_blk:
        raise ValueError(f"Fuga de bloque entre desarrollo y externa: {len(dev_blk & ext_blk)}")
    if external_session in dev_sess:
        raise ValueError(f"Sesión externa {external_session} presente en desarrollo")
    if dev_sess & ext_sess:
        raise ValueError(f"Sesiones solapadas entre desarrollo y externa: {sorted(dev_sess & ext_sess)}")

    # Verificar además que ningún bloque cruce sesiones dentro de desarrollo
    blk_sessions: dict[str, set[str]] = {}
    for r in dev:
        blk_sessions.setdefault(r["block_id"], set()).add(r["session"])
    cross_session_blocks = [b for b, ss in blk_sessions.items() if len(ss) > 1]
    if cross_session_blocks:
        raise ValueError(f"Bloques cruzando sesiones: {cross_session_blocks[:5]}")

    return {
        "original_overlap": 0,
        "sha256_overlap": 0,
        "block_overlap": 0,
        "session_overlap": 0,
        "cross_session_blocks": 0,
        "only_accepted_real": True,
        "external_session": external_session,
        "dev_sessions": sorted(dev_sess),
        "ext_sessions": sorted(ext_sess),
    }


def _make_standalone_preprocess_py() -> str:
    """Crea una copia autónoma de ``ai/preprocess.py`` sin importar ``ai.transforms``."""
    src = (ROOT / "ai" / "preprocess.py").read_text(encoding="utf-8")
    helper = (
        "def crop_bounds(box, dimensions, margin):\n"
        "    x, y, w, h = box\n"
        "    width, height = dimensions\n"
        "    return (\n"
        "        max(0, int(x - w * margin)),\n"
        "        max(0, int(y - h * margin)),\n"
        "        min(width, int(x + w + w * margin + 1)),\n"
        "        min(height, int(y + h + h * margin + 1)),\n"
        "    )\n"
    )
    return src.replace("from ai.transforms import crop_bounds", helper)


def export_experiment_dataset(
    dataset_root: Path,
    out_dir: Path,
    evidence_dir: Path | None = None,
    m18_annotations_path: Path | None = None,
    config_path: Path = CONFIG_PATH,
) -> dict:
    """Ejecuta la exportación completa (solo lectura sobre ``dataset_root``)."""
    dataset_root = Path(dataset_root).resolve()
    out_dir = Path(out_dir).resolve()
    if dataset_root == out_dir or dataset_root in out_dir.parents:
        raise ValueError("--salida debe estar FUERA del dataset de origen")

    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    policy = cfg["data_policy"]
    external_session = str(policy["external_session"])
    min_crop_px = int(policy["min_crop_px"])
    aspect_range = tuple(float(v) for v in policy["aspect_range"])
    context_k = float(policy["context_window_k"])

    # 1. Huellas SHA-256 ANTES de leer
    hashes_before = {
        "dataset": tree_sha256(dataset_root),
        "metadata": tree_sha256(dataset_root / "metadata"),
    }

    manual_boxes = load_m18_annotations(m18_annotations_path)
    box_source_declaration = (
        "m18_manual" if manual_boxes else "hsv_actual_o_m14_fallback (anotaciones.jsonl M18 no encontradas)"
    )

    res = resolve(dataset_root)
    sidecar = _sidecar(dataset_root)

    # 2. Filtrar estrictamente fotos aceptadas de cámara real
    accepted_records = []
    skipped_records = Counter()
    for rec in res.records:
        if rec.get("source") != policy["source_filter"]:
            skipped_records["fuente_no_camara_real"] += 1
            continue
        if rec.get("review_state") != policy["review_state_filter"]:
            skipped_records[f"revision_{rec.get('review_state')}"] += 1
            continue
        if not rec.get("file_exists", True):
            skipped_records["archivo_ausente"] += 1
            continue
        if rec.get("shape") not in CLASS_LABELS:
            skipped_records["clase_invalida"] += 1
            continue
        accepted_records.append(rec)

    # 3. Construir bloques de ráfaga/duplicado usando training.fc_data.make_blocks
    photo_entries = []
    seen_shas_by_session: dict[str, set[str]] = {}
    for rec in accepted_records:
        orig = rec["original"]
        path = dataset_root / orig
        raw = path.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            skipped_records["imagen_ilegible"] += 1
            continue
        sha = hashlib.sha256(raw).hexdigest()
        tr = (sidecar.get(orig) or {}).get("transform") or {}
        photo_entries.append(
            {
                "rec": rec,
                "original": orig,
                "photo_id": hashlib.sha256(orig.encode("utf-8")).hexdigest()[:16],
                "sha256": sha,
                "img": img,
                "transform": tr,
                "session": str(rec["session"]),
                "label": str(rec["shape"]),
                "color": str(rec.get("color") or "sin_color"),
                "captured_utc": rec.get("captured_utc"),
            }
        )
        seen_shas_by_session.setdefault(str(rec["session"]), set()).add(sha)

    # Eliminar duplicados SHA-256 que crucen externa vs desarrollo (defensa extra)
    ext_shas = seen_shas_by_session.get(external_session, set())
    dedup_entries = []
    for ent in photo_entries:
        if ent["session"] != external_session and ent["sha256"] in ext_shas:
            skipped_records["duplicado_sha256_de_externa"] += 1
            continue
        dedup_entries.append(ent)
    photo_entries = dedup_entries

    dummy_samples = [
        Sample(
            original=e["original"],
            session=e["session"],
            label=e["label"],
            color=e["color"],
            box=(0, 0, 10, 10),
            box_source="experimento_m22",
            crop_margin=float(policy["crop_margin_default"]),
            crop_px=64,
            brightness=0.0,
            sha256=e["sha256"],
            captured_utc=e["captured_utc"],
            review_state="aceptada",
            flags=(),
        )
        for e in photo_entries
    ]
    _blocks, block_of, _neighbors = make_blocks(dummy_samples)

    # 4. Preparar directorio de trabajo temporal para las imágenes exportadas
    pkg_dir = out_dir / "exp22_paquete"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    variant_folders = (
        "A_recorte_actual",
        "B_recorte_m14",
        "C_completa_64",
        "D_completa_128",
        "E_contexto_64",
    )

    losses = {v: Counter() for v in variant_folders}
    manifest_rows: list[dict] = []
    common_photo_ids: set[str] = set()

    for ent in photo_entries:
        orig = ent["original"]
        pid = ent["photo_id"]
        sess = ent["session"]
        label = ent["label"]
        color = ent["color"]
        tr = ent["transform"]
        img = ent["img"]
        subset = "externa_s11" if sess == external_session else "desarrollo"
        session_note = (
            "externa_una_sola_vez_sin_azul_ni_negativos"
            if subset == "externa_s11"
            else ("consumida_en_m2d_m11b" if sess == "sesion_10" else "desarrollo_loso")
        )
        block_id = block_of[orig]
        cfg_vis = vision_config_for(tr)
        margin = float(tr.get("crop_margin", cfg_vis["crop_margin"]))

        # Imagen orientada exactamente como la ve la aplicación
        oriented = orient_image_like_app(img, tr)
        oh, ow = oriented.shape[:2]

        # Localizador A (HSV actual de training.data.locate)
        norm_a, boxes_a, reason_a = locate(img, tr, label, color)
        box_a = None
        if boxes_a:
            cand_box = boxes_a[0][0]
            ok_a, q_reason_a = _quality_ok_box(
                cand_box, norm_a.shape[:2], min_crop_px, aspect_range, reject_border=False
            )
            if ok_a:
                box_a = cand_box
            else:
                losses["A_recorte_actual"][q_reason_a] += 1
        else:
            losses["A_recorte_actual"][reason_a or "sin_candidato"] += 1

        # Localizador B (M14 robusto + crop_refine)
        norm_b, boxes_b, reason_b = locate_m14_refined(img, tr, label, color)
        box_b = None
        if boxes_b:
            cand_box_b = boxes_b[0][0]
            ok_b, q_reason_b = _quality_ok_box(
                cand_box_b, norm_b.shape[:2], min_crop_px, aspect_range, reject_border=False
            )
            if ok_b:
                box_b = cand_box_b
            else:
                losses["B_recorte_m14"][q_reason_b] += 1
        else:
            losses["B_recorte_m14"][reason_b or "sin_candidato"] += 1

        # Caja de referencia para Grad-CAM en imagen completa (C y D)
        if orig in manual_boxes:
            ref_box = manual_boxes[orig]
            ref_box_src = "m18_manual"
        elif box_a is not None:
            ref_box = box_a
            ref_box_src = "hsv_actual"
        elif box_b is not None:
            ref_box = box_b
            ref_box_src = "m14_robusto"
        else:
            ref_box = None
            ref_box_src = "sin_caja"

        # Variante E (ventana de contexto k=2.0 sobre centroide de candidato HSV A)
        box_e = box_a
        if box_e is None:
            losses["E_contexto_64"][reason_a or "sin_candidato_hsv"] += 1

        has_all = (box_a is not None) and (box_b is not None) and (box_e is not None)
        if has_all:
            common_photo_ids.add(pid)

        def _save_variant(v_name: str, v_img: np.ndarray, b_norm, b_src: str):
            rel = f"{v_name}/{subset}/{label}/{sess}_{pid}.png"
            dst = pkg_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), v_img)
            manifest_rows.append(
                {
                    "variant": v_name,
                    "photo_id": pid,
                    "original": orig,
                    "original_sha256": ent["sha256"],
                    "session": sess,
                    "block_id": block_id,
                    "subset": subset,
                    "session_note": session_note,
                    "label": label,
                    "color": color,
                    "rel_path": rel,
                    "box_norm_x0": f"{b_norm[0]:.6f}" if b_norm else "",
                    "box_norm_y0": f"{b_norm[1]:.6f}" if b_norm else "",
                    "box_norm_x1": f"{b_norm[2]:.6f}" if b_norm else "",
                    "box_norm_y1": f"{b_norm[3]:.6f}" if b_norm else "",
                    "box_annotation_source": b_src,
                    "in_common_subset": "1" if has_all else "0",
                }
            )

        # Exportar A
        if box_a is not None:
            crop_a, bnorm_a = extract_crop_variant(norm_a, box_a, margin=margin, size=64)
            _save_variant("A_recorte_actual", crop_a, bnorm_a, "m18_manual" if orig in manual_boxes else "hsv_actual")

        # Exportar B
        if box_b is not None:
            crop_b, bnorm_b = extract_crop_variant(norm_b, box_b, margin=margin, size=64)
            _save_variant("B_recorte_m14", crop_b, bnorm_b, "m18_manual" if orig in manual_boxes else "m14_robusto")

        # Exportar C (64x64 completa orientada, rellena a cuadrado sin deformar)
        full_64, bnorm_c = pad_to_square_with_box(oriented, ref_box, size=64, pad="constant")
        _save_variant("C_completa_64", full_64, bnorm_c, ref_box_src)

        # Exportar D (128x128 completa orientada, rellena a cuadrado sin deformar)
        full_128, bnorm_d = pad_to_square_with_box(oriented, ref_box, size=128, pad="constant")
        _save_variant("D_completa_128", full_128, bnorm_d, ref_box_src)

        # Exportar E (64x64 ventana de contexto k=2.0)
        if box_e is not None:
            win_e, bnorm_e = extract_context_window(norm_a, box_e, k=context_k, size=64, pad="constant")
            _save_variant("E_contexto_64", win_e, bnorm_e, "m18_manual" if orig in manual_boxes else "hsv_actual")

    # 5. Auditoría de cero fugas
    leakage_audit = audit_zero_leakage(manifest_rows, external_session=external_session)

    # 6. Escribir manifiesto CSV y archivos auxiliares en el paquete
    manifest_csv = pkg_dir / "manifiesto_experimento.csv"
    if manifest_rows:
        with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    (pkg_dir / "config_experimento.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (pkg_dir / "preproceso_compartido.py").write_text(
        _make_standalone_preprocess_py(), encoding="utf-8"
    )

    # 7. Construir informe de cobertura
    coverage_by_variant = {}
    total_accepted = len(photo_entries)
    total_dev = sum(1 for e in photo_entries if e["session"] != external_session)
    total_ext = sum(1 for e in photo_entries if e["session"] == external_session)

    for v in variant_folders:
        v_rows = [r for r in manifest_rows if r["variant"] == v]
        dev_rows = [r for r in v_rows if r["subset"] == "desarrollo"]
        ext_rows = [r for r in v_rows if r["subset"] == "externa_s11"]
        common_dev = [r for r in dev_rows if r["in_common_subset"] == "1"]
        common_ext = [r for r in ext_rows if r["in_common_subset"] == "1"]
        coverage_by_variant[v] = {
            "total": len(v_rows),
            "coverage_rate": round(len(v_rows) / max(1, total_accepted), 4),
            "desarrollo_n": len(dev_rows),
            "desarrollo_by_class": dict(sorted(Counter(r["label"] for r in dev_rows).items())),
            "desarrollo_by_session": dict(sorted(Counter(r["session"] for r in dev_rows).items())),
            "desarrollo_by_color": dict(sorted(Counter(r["color"] for r in dev_rows).items())),
            "externa_s11_n": len(ext_rows),
            "externa_s11_by_class": dict(sorted(Counter(r["label"] for r in ext_rows).items())),
            "externa_s11_by_color": dict(sorted(Counter(r["color"] for r in ext_rows).items())),
            "common_subset_desarrollo_n": len(common_dev),
            "common_subset_externa_s11_n": len(common_ext),
            "losses": dict(sorted(losses[v].items())),
            "box_annotation_sources": dict(sorted(Counter(r["box_annotation_source"] for r in v_rows).items())),
        }

    # 8. Verificar huellas SHA-256 DESPUÉS de leer (inmutabilidad garantizada)
    hashes_after = {
        "dataset": tree_sha256(dataset_root),
        "metadata": tree_sha256(dataset_root / "metadata"),
    }
    if hashes_before != hashes_after:
        raise RuntimeError("VIOLACIÓN DE SOLO LECTURA: cambió la huella SHA-256 del dataset")

    summary = {
        "experiment_id": cfg["experiment_id"],
        "dataset_root": str(dataset_root),
        "total_accepted_camara_real": total_accepted,
        "total_desarrollo": total_dev,
        "total_externa_s11": total_ext,
        "common_subset_total_photos": len(common_photo_ids),
        "skipped_records": dict(sorted(skipped_records.items())),
        "m18_annotations_loaded": len(manual_boxes),
        "box_annotation_declaration": box_source_declaration,
        "leakage_audit": leakage_audit,
        "coverage_by_variant": coverage_by_variant,
        "dataset_hashes_before": hashes_before,
        "dataset_hashes_after": hashes_after,
        "readonly_verified": hashes_before == hashes_after,
    }

    (pkg_dir / "cobertura_experimento.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 9. Empaquetar ZIP
    zip_path = out_dir / "exp22_datos_entrada.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(pkg_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(pkg_dir).as_posix())

    summary["zip_path"] = str(zip_path)
    summary["zip_sha256"] = file_sha256(zip_path)
    summary["zip_bytes"] = zip_path.stat().st_size

    if evidence_dir is not None:
        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "informe_cobertura.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Ruta del dataset real (solo lectura).",
    )
    ap.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "salida_experimento_m22",
        help="Carpeta de salida para el ZIP de Colab (fuera de Datos).",
    )
    ap.add_argument(
        "--evidencia",
        type=Path,
        default=ROOT / "evidencias" / "fase22_experimento",
        help="Carpeta donde guardar el informe de cobertura JSON.",
    )
    ap.add_argument(
        "--anotaciones-m18",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Anotador\evidencias\fase18_anotaciones\anotaciones.jsonl"),
        help="Ruta opcional a anotaciones.jsonl de M18.",
    )
    args = ap.parse_args(argv)

    summary = export_experiment_dataset(
        dataset_root=args.dataset,
        out_dir=args.salida,
        evidence_dir=args.evidencia,
        m18_annotations_path=args.anotaciones_m18,
    )
    print(f"Exportación M22 completada: {summary['zip_path']} ({summary['zip_bytes'] / (1024*1024):.2f} MB)")
    print(f"ZIP SHA-256: {summary['zip_sha256']}")
    print(f"Aceptadas camara_real: {summary['total_accepted_camara_real']} (dev={summary['total_desarrollo']}, s11={summary['total_externa_s11']})")
    print(f"Subconjunto común (A∩B∩C∩D∩E): {summary['common_subset_total_photos']} fotos")
    for v, info in summary["coverage_by_variant"].items():
        print(f"  {v}: total={info['total']} ({info['coverage_rate']*100:.1f}%), dev={info['desarrollo_n']}, s11={info['externa_s11_n']}, perdidas={sum(info['losses'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
