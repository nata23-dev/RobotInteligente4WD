"""Matriz de cobertura actual del dataset real (solo lectura, M18).

Cuenta las fotos aceptadas de cámara real por:
  forma × color × sesión × distancia aproximada (tamaño de recorte) × brillo
y expone las celdas vacías (n=0) y pobres (0 < n < umbral).

Uso:
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\matriz_cobertura_actual.py ^
        --dataset-root C:\\RobotInteligente4WD_wt\\Datos\\dataset ^
        --salida evidencias\\fase18_anotaciones
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.perception import Perception  # noqa: E402
from app.models import Frame  # noqa: E402
from app.vision_config import defaults as vision_defaults  # noqa: E402
from dataset.labels import resolve  # noqa: E402
from tools.anotador_cajas import EXTERNAL_SESSIONS, TOOL_VERSION  # noqa: E402
from tools.anotador_cajas.muestra import (  # noqa: E402
    BRIGHTNESS_LABELS,
    POSITIVE_SHAPES,
    brightness_bin,
    directory_sha256,
)

POSITIVE_COLORS = ("rojo", "verde", "azul")
DISTANCE_BINS = ("sin_caja", "lejos_pequeno", "media", "cerca_grande")
DISTANCE_THRESHOLDS_PX = (60, 120)  # max(w, h) en px sobre la imagen normalizada


def distance_bin_from_box(box: tuple | None) -> tuple[str, int | None]:
    """Clasifica la distancia aproximada a partir del lado mayor del recorte (px)."""
    if box is None:
        return ("sin_caja", None)
    _, _, w, h = box
    side = int(max(w, h))
    if side < DISTANCE_THRESHOLDS_PX[0]:
        return ("lejos_pequeno", side)
    if side < DISTANCE_THRESHOLDS_PX[1]:
        return ("media", side)
    return ("cerca_grande", side)


def _vision_cfg(transform: dict | None) -> dict:
    cfg = vision_defaults()
    for key in ("rotation", "flip_horizontal", "flip_vertical"):
        if transform and key in transform:
            cfg[key] = transform[key]
    return cfg


def _detect_crop_box(img_path: Path, transform: dict | None, expected_color: str, idx: int) -> tuple | None:
    data = np.fromfile(str(img_path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    perception = Perception(_vision_cfg(transform))
    frame = Frame(
        id=idx,
        received_at=time.monotonic(),
        image=bgr,
        generation=f"cov-{idx}",
    )
    res = perception.process(frame)
    objs = res.observation.objects
    if not objs:
        return None
    same_color = [o for o in objs if o.color == expected_color]
    candidates = same_color if same_color else list(objs)
    best = max(candidates, key=lambda o: o.area)
    return tuple(best.box)


def analyze_coverage(
    dataset_root: Path,
    *,
    poor_threshold: int = 10,
    external_sessions: tuple[str, ...] = EXTERNAL_SESSIONS,
) -> dict:
    """Analiza la cobertura del dataset en modo estrictamente de solo lectura."""
    dataset_root = Path(dataset_root)
    resolution = resolve(dataset_root)
    accepted = [
        r
        for r in resolution.records
        if r["review_state"] == "aceptada"
        and r["source"] == "camara_real"
        and r["file_exists"]
    ]

    positives = [r for r in accepted if r["shape"] in POSITIVE_SHAPES]
    negatives = [r for r in accepted if r["shape"] == "no_objetivo"]

    # Contadores para positivos
    by_shape_color = Counter()
    by_sc_session = Counter()
    by_sc_brightness = Counter()
    by_sc_distance = Counter()
    by_sc_dist_bright = Counter()
    by_5d = Counter()
    sides_by_sc = defaultdict(list)

    sessions_all = sorted({r["session"] for r in accepted})

    for idx, rec in enumerate(positives, start=1):
        shape = rec["shape"]
        color = rec["color"]
        session = rec["session"]
        b_bin = brightness_bin(rec["brightness"])
        box = _detect_crop_box(
            dataset_root / Path(rec["original"]), rec["transform"], color, idx
        )
        d_bin, side_px = distance_bin_from_box(box)

        by_shape_color[(shape, color)] += 1
        by_sc_session[(shape, color, session)] += 1
        by_sc_brightness[(shape, color, b_bin)] += 1
        by_sc_distance[(shape, color, d_bin)] += 1
        by_sc_dist_bright[(shape, color, d_bin, b_bin)] += 1
        by_5d[(shape, color, session, d_bin, b_bin)] += 1
        if side_px is not None:
            sides_by_sc[(shape, color)].append(side_px)

    # Celdas vacías y pobres en la rejilla operativa (forma × color × distancia_con_caja × brillo)
    empty_4d = []
    poor_4d = []
    for shape in POSITIVE_SHAPES:
        for color in POSITIVE_COLORS:
            for d_bin in ("lejos_pequeno", "media", "cerca_grande"):
                for b_bin in BRIGHTNESS_LABELS:
                    n = by_sc_dist_bright[(shape, color, d_bin, b_bin)]
                    cell = {
                        "shape": shape,
                        "color": color,
                        "distancia": d_bin,
                        "brillo": b_bin,
                        "n": n,
                    }
                    if n == 0:
                        empty_4d.append(cell)
                    elif n < poor_threshold:
                        poor_4d.append(cell)

    # Celdas vacías y pobres en forma × color × sesión
    empty_sc_session = []
    for session in sessions_all:
        for shape in POSITIVE_SHAPES:
            for color in POSITIVE_COLORS:
                if by_sc_session[(shape, color, session)] == 0:
                    empty_sc_session.append(
                        {"session": session, "shape": shape, "color": color, "n": 0}
                    )

    # Resumen de negativos
    neg_by_color_kind = Counter(
        (r["color"], r["negative_kind"] or "sin_tipo") for r in negatives
    )
    neg_by_session = Counter(r["session"] for r in negatives)
    neg_by_brightness = Counter(brightness_bin(r["brightness"]) for r in negatives)

    # Sesiones independientes por color (cuántas sesiones tienen >=1 foto de cada color)
    sessions_by_color = {
        c: sorted({r["session"] for r in positives if r["color"] == c})
        for c in POSITIVE_COLORS
    }

    return {
        "schema_version": 1,
        "tool_version": TOOL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "external_sessions": list(external_sessions),
        "thresholds": {
            "brightness_edges": [60, 100, 140],
            "distance_max_side_px": {
                "lejos_pequeno": f"< {DISTANCE_THRESHOLDS_PX[0]} px",
                "media": f"{DISTANCE_THRESHOLDS_PX[0]}..{DISTANCE_THRESHOLDS_PX[1]-1} px",
                "cerca_grande": f">= {DISTANCE_THRESHOLDS_PX[1]} px",
                "sin_caja": "detector Perception no encontró candidato",
            },
            "poor_cell_threshold": poor_threshold,
        },
        "totals": {
            "accepted_total": len(accepted),
            "positives": len(positives),
            "negatives": len(negatives),
            "sessions": sessions_all,
            "sessions_by_color": sessions_by_color,
        },
        "positives_by_shape_color": {
            f"{s}|{c}": by_shape_color[(s, c)]
            for s in POSITIVE_SHAPES
            for c in POSITIVE_COLORS
        },
        "positives_by_shape_color_session": {
            f"{s}|{c}|{sess}": by_sc_session[(s, c, sess)]
            for s in POSITIVE_SHAPES
            for c in POSITIVE_COLORS
            for sess in sessions_all
            if by_sc_session[(s, c, sess)] > 0
        },
        "positives_by_shape_color_brightness": {
            f"{s}|{c}|{b}": by_sc_brightness[(s, c, b)]
            for s in POSITIVE_SHAPES
            for c in POSITIVE_COLORS
            for b in BRIGHTNESS_LABELS
        },
        "positives_by_shape_color_distance": {
            f"{s}|{c}|{d}": by_sc_distance[(s, c, d)]
            for s in POSITIVE_SHAPES
            for c in POSITIVE_COLORS
            for d in DISTANCE_BINS
        },
        "positives_5d_nonzero": {
            f"{s}|{c}|{sess}|{d}|{b}": n
            for (s, c, sess, d, b), n in sorted(by_5d.items())
        },
        "empty_cells_4d": empty_4d,
        "poor_cells_4d": sorted(poor_4d, key=lambda x: (x["n"], x["shape"], x["color"])),
        "empty_cells_shape_color_session_count": len(empty_sc_session),
        "crop_side_px_stats": {
            f"{s}|{c}": {
                "count_with_box": len(sides_by_sc[(s, c)]),
                "min": min(sides_by_sc[(s, c)]) if sides_by_sc[(s, c)] else None,
                "median": int(np.median(sides_by_sc[(s, c)])) if sides_by_sc[(s, c)] else None,
                "max": max(sides_by_sc[(s, c)]) if sides_by_sc[(s, c)] else None,
            }
            for s in POSITIVE_SHAPES
            for c in POSITIVE_COLORS
        },
        "negatives": {
            "total": len(negatives),
            "by_color_kind": {
                f"{k[0]}|{k[1]}": v for k, v in sorted(neg_by_color_kind.items())
            },
            "by_session": dict(sorted(neg_by_session.items())),
            "by_brightness": dict(sorted(neg_by_brightness.items())),
        },
    }


def format_markdown(report: dict) -> str:
    t = report["totals"]
    lines = [
        "# Matriz de cobertura actual del dataset real (M18)",
        "",
        f"- **Fecha UTC:** {report['created_utc']}",
        f"- **Fotos aceptadas de cámara real:** {t['accepted_total']} (positivas={t['positives']}, negativas={t['negatives']})",
        f"- **Sesiones totales:** {len(t['sessions'])} ({', '.join(t['sessions'])})",
        f"- **Sesiones con rojo:** {len(t['sessions_by_color']['rojo'])} ({', '.join(t['sessions_by_color']['rojo'])})",
        f"- **Sesiones con verde:** {len(t['sessions_by_color']['verde'])} ({', '.join(t['sessions_by_color']['verde'])})",
        f"- **Sesiones con azul:** {len(t['sessions_by_color']['azul'])} ({', '.join(t['sessions_by_color']['azul'])})",
        "",
        "## 1. Positivos por forma × color",
        "",
        "| Forma | Rojo | Verde | Azul | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    sc = report["positives_by_shape_color"]
    for s in POSITIVE_SHAPES:
        r, v, a = sc[f"{s}|rojo"], sc[f"{s}|verde"], sc[f"{s}|azul"]
        lines.append(f"| {s} | {r} | {v} | {a} | {r + v + a} |")

    lines.extend(
        [
            "",
            "## 2. Positivos por forma × color × brillo",
            "",
            "| Forma × Color | Oscura (<60) | Media baja (60–99) | Media alta (100–139) | Alta (≥140) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    scb = report["positives_by_shape_color_brightness"]
    for s in POSITIVE_SHAPES:
        for c in POSITIVE_COLORS:
            vals = [scb[f"{s}|{c}|{b}"] for b in BRIGHTNESS_LABELS]
            lines.append(f"| {s} · {c} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")

    lines.extend(
        [
            "",
            "## 3. Positivos por forma × color × distancia aproximada (tamaño de recorte)",
            "",
            f"Criterio (lado mayor de caja detectada por Perception): lejos `<60 px`, media `60–119 px`, cerca `≥120 px`.",
            "",
            "| Forma × Color | Sin caja | Lejos (<60 px) | Media (60–119 px) | Cerca (≥120 px) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    scd = report["positives_by_shape_color_distance"]
    for s in POSITIVE_SHAPES:
        for c in POSITIVE_COLORS:
            vals = [scd[f"{s}|{c}|{d}"] for d in DISTANCE_BINS]
            lines.append(f"| {s} · {c} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")

    lines.extend(
        [
            "",
            f"## 4. Celdas vacías (n=0) y pobres (0 < n < {report['thresholds']['poor_cell_threshold']}) en forma × color × distancia × brillo",
            "",
            f"- **Celdas vacías (n=0):** {len(report['empty_cells_4d'])} de 108 posibles (3 formas × 3 colores × 3 distancias × 4 brillos).",
            f"- **Celdas pobres (1..{report['thresholds']['poor_cell_threshold']-1}):** {len(report['poor_cells_4d'])}.",
            "",
            "### Celdas pobres ordenadas de menor a mayor",
            "",
            "| Forma | Color | Distancia | Brillo | n |",
            "|---|---|---|---|---:|",
        ]
    )
    for cell in report["poor_cells_4d"][:25]:
        lines.append(
            f"| {cell['shape']} | {cell['color']} | {cell['distancia']} | {cell['brillo']} | {cell['n']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Negativos (`no_objetivo`)",
            "",
            f"- **Total negativos aceptados:** {report['negatives']['total']}",
            f"- **Por color y tipo:** `{json.dumps(report['negatives']['by_color_kind'], ensure_ascii=False)}`",
            f"- **Por brillo:** `{json.dumps(report['negatives']['by_brightness'], ensure_ascii=False)}`",
            f"- **Por sesión:** `{json.dumps(report['negatives']['by_session'], ensure_ascii=False)}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Calcula la matriz de cobertura actual del dataset (solo lectura)."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Raíz del dataset de solo lectura.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones",
        help="Carpeta de salida para matriz_cobertura.json y .md.",
    )
    parser.add_argument(
        "--umbral-pobre",
        type=int,
        default=10,
        help="Umbral debajo del cual una celda se marca como pobre.",
    )
    parser.add_argument("--verificar-huella", action="store_true")
    args = parser.parse_args(argv)

    before_hash = directory_sha256(args.dataset_root) if args.verificar_huella else None
    report = analyze_coverage(args.dataset_root, poor_threshold=args.umbral_pobre)
    if args.verificar_huella:
        after_hash = directory_sha256(args.dataset_root)
        if before_hash != after_hash:
            print("ERROR: cambió la huella del dataset.", file=sys.stderr)
            return 3

    args.salida.mkdir(parents=True, exist_ok=True)
    json_out = args.salida / "matriz_cobertura.json"
    md_out = args.salida / "matriz_cobertura.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(format_markdown(report), encoding="utf-8")

    print(f"Matriz JSON: {json_out}")
    print(f"Matriz MD:   {md_out}")
    print(
        f"Aceptadas={report['totals']['accepted_total']} "
        f"(pos={report['totals']['positives']}, neg={report['totals']['negatives']}), "
        f"celdas_4D_vacias={len(report['empty_cells_4d'])}/108, "
        f"celdas_4D_pobres={len(report['poor_cells_4d'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
