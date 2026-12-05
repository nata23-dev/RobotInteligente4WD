"""Exporta curvas y superficies de control del controlador difuso (M3).

Para el informe de la materia. Sin dependencias nuevas (stdlib + NumPy) y sin
hardware: evalúa ``ai.fuzzy.FuzzyController`` sobre rejillas fijas y escribe:

* ``pertenencias_<variable>.csv`` y ``.svg``: funciones de pertenencia de ``ex``,
  ``proximidad`` y ``duracion`` (esta última como fracción del tope).
* ``superficie_<perfil>.csv``: estado, patrón y ms sobre la rejilla ex × proximidad.
* ``superficie.json``: todas las superficies y los parámetros usados.
* ``superficie_<perfil>.svg``: mapa de duración (azul secuencial) y mapa de
  patrón (código de texto en cada celda).
* ``manifiesto.json``: lista de archivos con su SHA-256.

Las superficies usan topes y mínimos efectivos **sintéticos de ilustración**
(``--max-ms``, ``--min-effective-ms``), no la tabla de pulsos medida. Los
parámetros difusos son valores iniciales **no calibrados**.

Reproducible: misma configuración ⇒ mismos bytes (sin marcas de tiempo). Solo
escribe dentro de ``--output``. No lee ``config.local.json`` ni
``autonomy.local.json`` salvo que se pase de forma explícita con ``--config``
(y nunca ``config.local.json``).

Uso::

    python scripts/export_fuzzy_curves.py [--output DIR] [--config fuzzy.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ai import fuzzy_rules as fr  # noqa: E402
from ai.fuzzy import FuzzyController  # noqa: E402
from app.contracts import CORE_PATTERNS, PROFILES, FuzzyInput, MotionCaps  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "05_Evidencias" / "fase06_M3" / "curvas"
EX_GRID = np.round(np.linspace(-2.0, 2.0, 81), 6)
PROXIMITY_GRID = np.round(np.linspace(0.0, 1.0, 41), 6)
CURVE_POINTS = 401
SURFACE_COLUMNS = ("ex", "proximidad", "estado", "patron", "ms", "centroide_ms")

# Paleta de referencia (modo claro, impresión): categórica en orden fijo,
# secuencial azul, tintas y rejilla recesivas.
CATEGORICAL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS, NEUTRAL = "#e7e7e7", "#c2c2c2", "#efefef"
FONT = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"
PATTERN_CODE = {
    "adelante": "A",
    "atras": "R",
    "izquierda": "I",
    "derecha": "D",
    "girar_izquierda": "GI",
    "girar_derecha": "GD",
}
STATUS_CODE = {
    "zona_muerta": "zm",
    "en_rango": "ok",
    "precision_insuficiente": "pi",
    "sin_datos": "sd",
}


def _fmt(value) -> str:
    """Número con formato estable (reproducible byte a byte)."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.6f}".rstrip("0").rstrip(".") or "0"


def _write(out_dir: Path, name: str, text: str, written: dict) -> None:
    path = (out_dir / name).resolve()
    if out_dir.resolve() not in path.parents:
        raise ValueError(f"ruta fuera del directorio de salida: {name}")
    path.write_text(text, encoding="utf-8", newline="\n")
    written[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------


def membership_tables(controller: FuzzyController) -> dict:
    cfg = controller.config
    specs = {
        "ex": (fr.EX_UNIVERSE, fr.EX_TERMS, cfg["ex_terms"]),
        "proximidad": (fr.PROXIMITY_UNIVERSE, fr.PROXIMITY_TERMS, cfg["proximity_terms"]),
        "duracion": (fr.DURATION_UNIVERSE, fr.DURATION_TERMS, cfg["duration_terms"]),
    }
    tables = {}
    for variable, ((lo, hi), terms, params) in specs.items():
        xs = np.linspace(lo, hi, CURVE_POINTS)
        tables[variable] = {
            "x": xs,
            "terms": {t: fr.trapezoid(xs, *params[t]) for t in terms},
            "params": {t: list(params[t]) for t in terms},
        }
    return tables


def surfaces(controller: FuzzyController, max_ms: int, min_effective_ms: int) -> dict:
    caps = MotionCaps(max_ms=max_ms, allowed_patterns=CORE_PATTERNS)
    me = {p: min_effective_ms for p in CORE_PATTERNS}
    out = {}
    for profile in PROFILES:
        rows = []
        for p in PROXIMITY_GRID:
            for ex in EX_GRID:
                res = controller(FuzzyInput(profile=profile, ex=float(ex), proximity=float(p),
                                            caps=caps, min_effective_ms=me, last=None))
                rows.append({
                    "ex": float(ex),
                    "proximidad": float(p),
                    "estado": res.status,
                    "patron": res.motion.pattern if res.motion else None,
                    "ms": res.motion.ms if res.motion else None,
                    "centroide_ms": (None if res.trace.centroid_ms is None
                                     else round(res.trace.centroid_ms, 3)),
                })
        out[profile] = rows
    return out


# ---------------------------------------------------------------------------
# SVG (texto)
# ---------------------------------------------------------------------------


def _svg_open(width, height, title):
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' aria-label='{escape(title)}'>",
        f"<title>{escape(title)}</title>",
        f"<rect width='{width}' height='{height}' fill='{SURFACE}'/>",
    ]


def membership_svg(variable: str, table: dict) -> str:
    width, height = 760, 340
    left, right, top, bottom = 56, 150, 44, 48
    pw, ph = width - left - right, height - top - bottom
    xs = table["x"]
    lo, hi = float(xs[0]), float(xs[-1])

    def sx(x):
        return left + (x - lo) / (hi - lo) * pw

    def sy(y):
        return top + (1.0 - y) * ph

    unit = {"ex": "ex (normalizado)", "proximidad": "proximidad (0 lejos … 1 en rango)",
            "duracion": "fracción del tope del universo"}[variable]
    title = f"Funciones de pertenencia — {variable} (valores iniciales, sin calibrar)"
    parts = _svg_open(width, height, title)
    parts.append(f"<text x='{left}' y='24' {FONT} font-size='15' fill='{INK}'>"
                 f"{escape(title)}</text>")
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = sy(g)
        color = AXIS if g == 0.0 else GRID
        parts.append(f"<line x1='{left}' y1='{y:.1f}' x2='{left + pw}' y2='{y:.1f}' "
                     f"stroke='{color}' stroke-width='1'/>")
        parts.append(f"<text x='{left - 8}' y='{y + 4:.1f}' {FONT} font-size='11' "
                     f"fill='{INK2}' text-anchor='end'>{_fmt(g)}</text>")
    for k in range(5):
        x = lo + (hi - lo) * k / 4
        parts.append(f"<text x='{sx(x):.1f}' y='{top + ph + 18}' {FONT} font-size='11' "
                     f"fill='{INK2}' text-anchor='middle'>{_fmt(round(x, 3))}</text>")
    parts.append(f"<text x='{left + pw / 2:.1f}' y='{height - 10}' {FONT} font-size='12' "
                 f"fill='{INK2}' text-anchor='middle'>{escape(unit)}</text>")
    for i, (term, degrees) in enumerate(table["terms"].items()):
        color = CATEGORICAL[i]
        points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs, degrees))
        parts.append(f"<polyline points='{points}' fill='none' stroke='{color}' "
                     f"stroke-width='2' stroke-linejoin='round'/>")
        # Etiqueta directa sobre la meseta solo con ≤ 4 términos (con más se
        # solapan; la leyenda identifica cada curva).
        a, b, c, d = table["params"][term]
        peak = (b + c) / 2
        if len(table["terms"]) <= 4:
            parts.append(f"<text x='{sx(peak):.1f}' y='{sy(1.0) - 6:.1f}' {FONT} "
                         f"font-size='11' fill='{INK}' text-anchor='middle'>"
                         f"{escape(term)}</text>")
        # Leyenda (identidad nunca solo por color).
        ly = top + 14 + i * 20
        parts.append(f"<line x1='{left + pw + 18}' y1='{ly}' x2='{left + pw + 38}' y2='{ly}' "
                     f"stroke='{color}' stroke-width='2'/>")
        parts.append(f"<text x='{left + pw + 44}' y='{ly + 4}' {FONT} font-size='11' "
                     f"fill='{INK}'>{escape(term)}</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def surface_svg(profile: str, rows: list, max_ms: int, min_ms: int) -> str:
    nx, ny = len(EX_GRID), len(PROXIMITY_GRID)
    cell_w, cell_h = 8, 6
    left, top = 64, 56
    map_w, map_h = nx * cell_w, ny * cell_h
    gap = 70
    width = left + map_w + 210
    height = top + 2 * map_h + gap + 70
    moving = [r["ms"] for r in rows if r["ms"] is not None]
    vmax = max(moving) if moving else 1
    vmin = min(moving) if moving else 0
    title = (f"Superficie de control — perfil {profile} (caps.max_ms={max_ms}, "
             f"min_efectivo={min_ms} ms sintético; sin calibrar)")
    parts = _svg_open(width, height, title)
    parts.append(f"<text x='{left}' y='22' {FONT} font-size='14' fill='{INK}'>"
                 f"{escape(title)}</text>")

    def color_for(ms):
        if ms is None:
            return NEUTRAL
        frac = 0.0 if vmax == vmin else (ms - vmin) / (vmax - vmin)
        return SEQUENTIAL[min(len(SEQUENTIAL) - 1, int(frac * len(SEQUENTIAL)))]

    def axes(y0, label):
        parts.append(f"<text x='{left}' y='{y0 - 8}' {FONT} font-size='12' fill='{INK}'>"
                     f"{escape(label)}</text>")
        for k, ex in enumerate((-2, -1, 0, 1, 2)):
            x = left + (ex + 2) / 4 * map_w
            parts.append(f"<text x='{x:.1f}' y='{y0 + map_h + 14}' {FONT} font-size='10' "
                         f"fill='{INK2}' text-anchor='middle'>{ex}</text>")
        for p in (0.0, 0.5, 1.0):
            y = y0 + (1.0 - p) * (map_h - cell_h) + cell_h / 2
            parts.append(f"<text x='{left - 6}' y='{y + 3:.1f}' {FONT} font-size='10' "
                         f"fill='{INK2}' text-anchor='end'>{_fmt(p)}</text>")
        parts.append(f"<text x='{left - 44}' y='{y0 + map_h / 2:.1f}' {FONT} font-size='10' "
                     f"fill='{INK2}' transform='rotate(-90 {left - 44} {y0 + map_h / 2:.1f})' "
                     f"text-anchor='middle'>proximidad</text>")

    # Mapa 1: duración (ms).
    y0 = top
    axes(y0, "Duración del pulso (ms); gris = no se mueve")
    for idx, r in enumerate(rows):
        i, j = idx % nx, idx // nx
        x = left + i * cell_w
        y = y0 + (ny - 1 - j) * cell_h
        parts.append(f"<rect x='{x}' y='{y}' width='{cell_w}' height='{cell_h}' "
                     f"fill='{color_for(r['ms'])}'/>")
    # Leyenda secuencial.
    lx = left + map_w + 24
    parts.append(f"<text x='{lx}' y='{y0 + 10}' {FONT} font-size='11' fill='{INK}'>ms</text>")
    for k, color in enumerate(SEQUENTIAL):
        lo_ms = vmin + (vmax - vmin) * k / len(SEQUENTIAL)
        parts.append(f"<rect x='{lx}' y='{y0 + 18 + k * 16}' width='14' height='14' "
                     f"fill='{color}'/>")
        parts.append(f"<text x='{lx + 20}' y='{y0 + 29 + k * 16}' {FONT} font-size='10' "
                     f"fill='{INK2}'>≥ {int(round(lo_ms))}</text>")
    parts.append(f"<rect x='{lx}' y='{y0 + 22 + len(SEQUENTIAL) * 16}' width='14' height='14' "
                 f"fill='{NEUTRAL}'/>")
    parts.append(f"<text x='{lx + 20}' y='{y0 + 33 + len(SEQUENTIAL) * 16}' {FONT} "
                 f"font-size='10' fill='{INK2}'>sin movimiento</text>")

    # Mapa 2: patrón / estado con código de texto (rejilla gruesa legible).
    y1 = top + map_h + gap
    axes(y1, "Patrón ganador / estado (código en cada celda)")
    step_x, step_y = 4, 4
    for idx, r in enumerate(rows):
        i, j = idx % nx, idx // nx
        if i % step_x or j % step_y:
            continue
        code = PATTERN_CODE[r["patron"]] if r["patron"] else STATUS_CODE[r["estado"]]
        x = left + i * cell_w + cell_w / 2
        y = y1 + (ny - 1 - j) * cell_h + cell_h / 2 + 3
        ink = INK if r["patron"] else INK2
        parts.append(f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='9' fill='{ink}' "
                     f"text-anchor='middle'>{code}</text>")
    parts.append(f"<rect x='{left}' y='{y1}' width='{map_w}' height='{map_h}' fill='none' "
                 f"stroke='{AXIS}' stroke-width='1'/>")
    legend = [f"{c} = {p}" for p, c in PATTERN_CODE.items()]
    legend += [f"{c} = {s}" for s, c in STATUS_CODE.items()]
    for k, line in enumerate(legend):
        parts.append(f"<text x='{lx}' y='{y1 + 10 + k * 15}' {FONT} font-size='10' "
                     f"fill='{INK2}'>{escape(line)}</text>")
    parts.append(f"<text x='{left + map_w / 2:.1f}' y='{height - 12}' {FONT} font-size='11' "
                 f"fill='{INK2}' text-anchor='middle'>ex (negativo = objeto a la izquierda)"
                 f"</text>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------


def _plain(value):
    """MappingProxy/tupla → dict/lista JSON."""
    if hasattr(value, "items"):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _load_config(path: Path | None):
    if path is None:
        return None
    if path.name.lower() == "config.local.json":
        raise ValueError("No se lee config.local.json: pasa un JSON con la sección 'fuzzy'")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    # Admite el archivo de autonomía completo o solo la sección.
    if isinstance(data, dict) and "fuzzy" in data and "schema" not in data:
        data = data["fuzzy"]
    return data


def export(out_dir: Path, config=None, max_ms: int = 700, min_effective_ms: int = 50) -> dict:
    controller = FuzzyController(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    tables = membership_tables(controller)
    for variable, table in tables.items():
        lines = ["x," + ",".join(table["terms"])]
        for k, x in enumerate(table["x"]):
            lines.append(",".join([_fmt(x)] + [_fmt(table["terms"][t][k])
                                              for t in table["terms"]]))
        _write(out_dir, f"pertenencias_{variable}.csv", "\n".join(lines) + "\n", written)
        _write(out_dir, f"pertenencias_{variable}.svg", membership_svg(variable, table), written)

    surf = surfaces(controller, max_ms, min_effective_ms)
    for profile, rows in surf.items():
        lines = ["ex,proximidad,estado,patron,ms,centroide_ms"]
        for r in rows:
            lines.append(",".join([
                _fmt(r["ex"]), _fmt(r["proximidad"]), r["estado"], r["patron"] or "",
                "" if r["ms"] is None else str(r["ms"]),
                "" if r["centroide_ms"] is None else _fmt(r["centroide_ms"]),
            ]))
        _write(out_dir, f"superficie_{profile}.csv", "\n".join(lines) + "\n", written)
        _write(out_dir, f"superficie_{profile}.svg",
               surface_svg(profile, rows, max_ms, min_effective_ms), written)
    payload = {
        "nota": ("Superficies con topes y mínimos efectivos sintéticos de ilustración; "
                 "parámetros difusos iniciales sin calibrar. No son mediciones físicas."),
        "caps_max_ms": max_ms,
        "min_effective_ms": min_effective_ms,
        "config": _plain(controller.config),
        "reglas": [
            {"rule_id": r.rule_id, "antecedentes": [f"{v}/{t}" for v, t in r.antecedents],
             "consecuente": r.consequent, "peso": r.weight, "tipo": r.kind}
            for r in fr.RULES
        ],
        "columnas": list(SURFACE_COLUMNS),
        "superficies": {
            profile: [[r[c] for c in SURFACE_COLUMNS] for r in rows]
            for profile, rows in surf.items()
        },
    }
    _write(out_dir, "superficie.json",
           json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
           + "\n", written)
    manifest = {"archivos": dict(sorted(written.items()))}
    _write(out_dir, "manifiesto.json",
           json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1) + "\n", {})
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=None,
                        help="JSON con la sección 'fuzzy' (por defecto: valores iniciales)")
    parser.add_argument("--max-ms", type=int, default=700)
    parser.add_argument("--min-effective-ms", type=int, default=50)
    args = parser.parse_args(argv)
    written = export(args.output, _load_config(args.config), args.max_ms,
                     args.min_effective_ms)
    print(f"{len(written) + 1} archivos escritos en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
