"""Resumen de los ciclos del comportamiento físico (M24b, Etapa 4).

Lee ``logs/ciclos/ciclo_*.json`` (o el directorio indicado) y muestra métricas y
sugerencias de ajuste. **Solo lectura:** nunca escribe configuración ni modifica
los registros.

Uso::

    python scripts/resumen_ciclos.py [--dir logs/ciclos] [--json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.registro_ciclos import DEFAULT_DIR, load_cycles, metrics, suggestions  # noqa: E402


def render(m, bad, advice) -> str:
    lines = [f"Ciclos registrados: {m['ciclos']}"]
    if m["ciclos"]:
        lines.append("Resultados: " + ", ".join(f"{k}={v}" for k, v in
                                                 sorted(m["por_resultado"].items())))
        lines.append(f"Tasa de completado: {m['tasa_completado']:.0%}")
        lines.append(f"Duración media: {m['duracion_media_s']} s")
        if m["tiempo_medio_por_etapa_s"]:
            lines.append("Tiempo medio por etapa (s): " + ", ".join(
                f"{k}={v}" for k, v in m["tiempo_medio_por_etapa_s"].items()))
        lines.append(f"Intentos de agarre medios: {m['intentos_agarre_medios']}")
        lines.append(f"Verificaciones (estimación visual): {m['verificaciones']} · "
                     f"corregidas por la operadora: {m['correcciones_verificacion']}")
        lines.append(f"Descartes: {m['descartes_por_motivo']}")
        lines.append(f"Giros de búsqueda medios: {m['giros_busqueda_medios']}")
        lines.append(f"Propuestas no aprobadas: {m['propuestas']}")
        lines.append(f"Pulsos por patrón: {m['pulsos_por_patron']}")
        if m["motivos_de_aborto"]:
            lines.append(f"Motivos de aborto: {m['motivos_de_aborto']}")
    if bad:
        lines.append(f"Archivos ilegibles (ignorados): {len(bad)}")
    lines.append("")
    lines.append("Sugerencias (no se aplican solas; la configuración la edita la operadora):")
    lines += [f"- {s}" for s in advice]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="directorio de ciclos")
    parser.add_argument("--json", action="store_true", help="salida JSON")
    args = parser.parse_args(argv)
    cycles, bad = load_cycles(args.dir)
    m = metrics(cycles)
    advice = suggestions(m)
    if args.json:
        print(json.dumps({"metricas": m, "ilegibles": bad, "sugerencias": advice},
                         ensure_ascii=False, indent=2))
    else:
        print(render(m, bad, advice))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
