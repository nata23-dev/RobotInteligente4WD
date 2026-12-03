"""Convierte mediciones del operador en una tabla reproducible; no calibra compuertas."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.contracts import CORE_PATTERNS
from app.pulse_table import PATTERN_UNITS, PulseTable

CSV_PATH = ROOT / "calibration/mediciones_pulsos_2026-12-02.csv"
OUTPUT_PATH = ROOT / "calibration/pulse_table.json"
COLUMNS = ("movimiento", "ms", "repeticion", "medida", "desvio", "pulsos_para_90", "nota")


def integer(text, field, low, high=None):
    if not re.fullmatch(r"[0-9]+", text or ""):
        raise ValueError(f"{field}: entero requerido (sin coma decimal)")
    value = int(text)
    if value < low or (high is not None and value > high):
        raise ValueError(f"{field}: fuera de rango {low}..{high}")
    return value


def number(text, field):
    if text == "":
        return None
    if "," in text:
        raise ValueError(f"{field}: coma decimal rechazada; use punto decimal")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{field}: número con punto decimal requerido") from None
    if not math.isfinite(value):
        raise ValueError(f"{field}: número finito requerido")
    return value


def read_rows(text):
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != list(COLUMNS):
        raise ValueError(f"CSV: encabezado exacto requerido: {','.join(COLUMNS)}")
    seen, rows = set(), []
    for line, row in enumerate(reader, 2):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"fila {line}: columnas incorrectas; coma decimal rechazada")
        name = row["movimiento"]
        if name not in CORE_PATTERNS:
            raise ValueError(f"fila {line}.movimiento: patrón desconocido {name!r}")
        ms = integer(row["ms"], f"fila {line}.ms", 50, 700)
        rep = integer(row["repeticion"], f"fila {line}.repeticion", 1)
        key = (name, ms, rep)
        if key in seen:
            raise ValueError(f"fila {line}: duplicado movimiento/ms/repeticion {key}")
        seen.add(key)
        measure = number(row["medida"], f"fila {line}.medida")
        drift = number(row["desvio"], f"fila {line}.desvio")
        count = (integer(row["pulsos_para_90"], f"fila {line}.pulsos_para_90", 1)
                 if row["pulsos_para_90"] else None)
        turn = PATTERN_UNITS[name] == "deg"
        if turn and (measure is not None or drift is not None):
            raise ValueError(f"fila {line}.medida/desvio: giro admite solo pulsos_para_90 (deg)")
        if not turn and count is not None:
            raise ValueError(f"fila {line}.pulsos_para_90: traslación requiere medida en cm")
        if not turn and drift is not None and measure is None:
            raise ValueError(f"fila {line}.desvio: requiere medida")
        if measure is not None and measure < 0:
            raise ValueError(f"fila {line}.medida: no negativa hacia el lado nombrado")
        rows.append(dict(name=name, ms=ms, rep=rep, measure=measure, drift=drift,
                         count=count, note=row["nota"], line=line))
    if not rows:
        raise ValueError("CSV: vacío, sin filas de mediciones")
    return rows


def drift_to_table(pattern, drift):
    """apply_drive usa left=drift en adelante y left=-drift en atras."""
    return -drift if pattern == "adelante" else drift


def minimum_effective(points, threshold):
    """El punto y TODOS los posteriores deben superar la resolución mínima."""
    return next((p["ms"] for i, p in enumerate(points)
                 if all(q["mean"] >= threshold for q in points[i:])), None)


def build_table(text):
    rows = read_rows(text)
    dates = ["2026-12-02"]
    for row in rows:
        match = re.search(r"fecha=(\d{4}-\d{2}-\d{2})", row["note"])
        if match:
            dates.append(match.group(1))
    data = dict(schema_version=2, source="measured", date=max(dates),
                operator="operador del proyecto",
                surface="superficie plana; sin cuadrícula certificada",
                battery_note="no registrada", effect_threshold={"cm": 0.5, "deg": 2.0},
                measurement_resolution={"cm": 0.5, "deg": 1.0}, patterns={}, notes=[
                    "Giros: estimaciones por conteo de pulsos hasta 90°, sin transportador; std incluye cuantización.",
                    "Giros N=1 con nota de ángulo directo: std=2×resolución_deg=2°; no validado en lazo cerrado.",
                    "min_effective_ms: primer punto cuyo mean y todos los posteriores >= max(umbral, 2×resolución): 1 cm / 2°.",
                    "Giros reasignados el 2026-12-02 a nombres físicos: antihorario=girar_izquierda; horario=girar_derecha.",
                    "La reasignación deriva de la observación del operador, no de una medición nueva. El CSV conserva el rótulo antiguo en cada fila de giro.",
                    "Deriva null: no medida. Patrones sin datos: no utilizables. Mediciones por un operador, sin validación en lazo cerrado.",
                ])
    # La cota pertenece a las filas anotadas, nunca a un nombre fijado en código.
    for name, ms in sorted({(r["name"], r["ms"]) for r in rows
                            if "se pasa poco" in r["note"].lower()}):
        data["notes"].append(f"{name} {ms} ms: cota inferior (se pasa poco); "
                             "estimación por conteo, no ángulo directo medido.")
    ignored, warnings = [], []
    atras_ranges = []
    atras_meta = None
    for name in CORE_PATTERNS:
        points = []
        for ms in sorted({r["ms"] for r in rows if r["name"] == name}):
            group = [r for r in rows if r["name"] == name and r["ms"] == ms]
            valid = [r for r in group if r["count"] is not None or r["measure"] is not None]
            ignored.extend(f"fila {r['line']}: {name} {ms} ms sin cifra; {r['note']}"
                           for r in group if r not in valid)
            if len(valid) < 3:
                ignored.append(f"{name} {ms} ms omitido: n={len(valid)} < 3")
                continue
            turn = PATTERN_UNITS[name] == "deg"
            values = [90.0 / r["count"] if turn else r["measure"] for r in valid]
            std = statistics.stdev(values)
            if turn:
                uncertainty = []
                for r in valid:
                    n = r["count"]
                    direct = n == 1 and "90 grados perfectos" in r["note"].lower()
                    uncertainty.append(2.0 if direct else (90 / (n - 0.5) - 90 / (n + 0.5)) / 2)
                std = max(std, *uncertainty)
            drifts = [drift_to_table(name, r["drift"]) for r in valid if r["drift"] is not None]
            complete = len(drifts) == len(valid)
            if drifts and not complete:
                warnings.append(f"{name} {ms} ms: deriva parcial; se conserva null")
            if (((name == "derecha" and ms in (200, 350)) or (name == "atras" and ms == 350))
                    and len(set(values)) == 1):
                warnings.append(f"{name} {ms} ms: tres valores idénticos; confirmar mediciones independientes")
            if name == "atras" and any("medido_fisicamente" in r["note"] for r in valid):
                atras_ranges.append(f"{ms}ms={min(values):.1f}..{max(values):.1f} (n={len(valid)})")
                if atras_meta is None:
                    sample_note = next(r["note"] for r in valid if "medido_fisicamente" in r["note"])
                    f_match = re.search(r"fecha=(\d{4}-\d{2}-\d{2})", sample_note)
                    s_match = re.search(r"fuente=([^;]+)", sample_note)
                    atras_meta = (
                        f_match.group(1) if f_match else data["date"],
                        s_match.group(1).strip() if s_match else "operadora",
                    )
            points.append(dict(ms=ms, n=len(valid), mean=statistics.mean(values), std=std,
                               drift_mean=statistics.mean(drifts) if complete else None,
                               drift_std=statistics.stdev(drifts) if complete else None))
        unit = PATTERN_UNITS[name]
        threshold = max(data["effect_threshold"][unit], 2 * data["measurement_resolution"][unit])
        data["patterns"][name] = dict(unit=unit, points=points,
                                      min_effective_ms=minimum_effective(points, threshold))
    if atras_ranges and atras_meta is not None:
        fecha, fuente = atras_meta
        atras_pts = data["patterns"]["atras"]["points"]
        ms_lo, ms_hi = atras_pts[0]["ms"], atras_pts[-1]["ms"]
        data["notes"].append(
            f"atras: medido_fisicamente {fecha}, fuente {fuente}; deriva no medida (null). "
            f"No lineal (arranque/inercia); no extrapolar fuera de {ms_lo}-{ms_hi} ms."
        )
        data["notes"].append("atras rangos [min..max] cm: " + "; ".join(atras_ranges) + ".")
    return PulseTable(data).to_jsonable(), ignored, warnings


def serialize(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def report(data, ignored, warnings):
    lines = [f"Mediciones físicas del operador ({data['date']}); sin validación en lazo cerrado."]
    for name in CORE_PATTERNS:
        entry = data["patterns"][name]
        lines.append(f"{name} ({entry['unit']}): min_effective_ms={entry['min_effective_ms']}")
        for p in entry["points"]:
            drift = ("no medida" if p["drift_mean"] is None else
                     f"{p['drift_mean']:.6f} ± {p['drift_std']:.6f} cm")
            lines.append(f"  {p['ms']} ms n={p['n']} media={p['mean']:.6f} std={p['std']:.6f} deriva={drift}")
    lines += ["Filas/puntos ignorados:"] + ignored + ["Advertencias:"] + warnings + data["notes"]
    return "\n".join(lines)


def write_table(data, destination, force=False):
    destination = Path(destination)
    if destination.exists() and not force:
        raise FileExistsError(f"{destination.name}: ya existe; use --force")
    # Validar ANTES de reemplazar; un error no destruye la tabla anterior.
    content = serialize(PulseTable(data).to_jsonable())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=destination.parent, prefix=destination.name + ".",
                                         suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        PulseTable.load(temporary)
        temporary.replace(destination)
        PulseTable.load(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        data, ignored, warnings = build_table(args.csv.read_text(encoding="utf-8-sig"))
        print(report(data, ignored, warnings))
        if not args.dry_run:
            write_table(data, args.output, args.force)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error de calibración: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
