"""Demuestra en SIMULACIÓN que la alineación por giros converge sin oscilar (M10).

Barre errores angulares iniciales de −60° a +60° (paso 2°) y 20 semillas con la
tabla de pulsos MEDIDA (``calibration/pulse_table.json``) y la difusa real (M3)
en el perfil ``alineacion`` (solo giros), para varias zonas muertas angulares y
una referencia sin zona muerta angular. Escribe:

* ``evidencias/fase12_parametros/alineacion_zona_muerta.json``
* ``evidencias/fase12_parametros/alineacion_zona_muerta.md``

**Evidencia de simulación, no física.** Geometría de cámara FICTICIA (HFOV 60°,
cámara en el centro de giro). No lee configuración privada, no abre la cámara y
no usa la red.

Uso::

    python scripts/sim_alineacion_zona_muerta.py
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.fuzzy import FuzzyController  # noqa: E402
from app.autonomy_integration import simulation_autonomy_config  # noqa: E402
from app.motion_policy import DEFAULT_DEAD_ZONE_DEG, rotation_min_step_deg  # noqa: E402
from app.pulse_table import PulseTable  # noqa: E402
from simulation.alignment import sweep, summarize  # noqa: E402

OUTPUT = ROOT / "evidencias" / "fase12_parametros"
DEAD_ZONES = (4.0, 4.5, 5.0, 5.5, 6.0)
THETAS = tuple(t for t in range(-60, 61, 2) if t != 0)
SEEDS = tuple(range(20))


def run(output=OUTPUT):
    table = PulseTable.load(ROOT / "calibration" / "pulse_table.json")
    cases = []
    for dz in DEAD_ZONES:
        cfg = simulation_autonomy_config(overrides={"motion_policy.dead_zone_deg": dz})
        runs = sweep(THETAS, SEEDS, table=table, fuzzy=FuzzyController(cfg["fuzzy"]),
                     ex_tolerance=cfg["heuristic"]["ex_tolerance"], max_ms=200)
        cases.append({"caso": f"zona muerta {dz:g}°", "dead_zone_deg": dz,
                      "fuzzy_dead_zone_ex": cfg["fuzzy"]["dead_zone"],
                      "ex_tolerance": cfg["heuristic"]["ex_tolerance"],
                      "por_defecto": dz == DEFAULT_DEAD_ZONE_DEG,
                      "resumen": summarize(runs),
                      "ejemplos_con_sobrepaso": [
                          {"theta0_deg": r.theta0_deg, "semilla": r.seed, "pulsos": r.pulses,
                           "cambios_de_signo": r.sign_flips, "final_deg": r.final_deg,
                           "traza": r.trace}
                          for r in runs if r.sign_flips >= 2][:3]})
    cfg = simulation_autonomy_config()
    reference = dict(cfg["fuzzy"], dead_zone={"enter": 0.02, "exit": 0.04})
    runs = sweep(THETAS, SEEDS, table=table, fuzzy=FuzzyController(reference),
                 ex_tolerance=0.02, max_ms=200)
    cases.append({"caso": "referencia sin zona muerta angular (error ≤ 0,02 en ex ≈ 0,7°)",
                  "dead_zone_deg": None, "fuzzy_dead_zone_ex": reference["dead_zone"],
                  "ex_tolerance": 0.02, "por_defecto": False, "resumen": summarize(runs),
                  "ejemplos_con_sobrepaso": [
                      {"theta0_deg": r.theta0_deg, "semilla": r.seed, "pulsos": r.pulses,
                       "cambios_de_signo": r.sign_flips, "final_deg": r.final_deg,
                       "traza": r.trace}
                      for r in runs if r.sign_flips >= 2][:3]})
    report = {
        "evidencia": "simulacion_no_fisica",
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "tabla_pulsos": {"origen": table.source, "fecha": table.date,
                         "paso_minimo_giro_deg": rotation_min_step_deg(table)},
        "barrido": {"theta0_deg": [THETAS[0], THETAS[-1], 2], "semillas": len(SEEDS),
                    "distancia_cm": 60.0, "hfov_simulado_deg": 60.0, "max_ms": 200,
                    "ruido": "std de la tabla + 5 % relativo; 0,3 px de ruido de visión"},
        "limitaciones": [
            "PulseTable.predict interpola linealmente entre 50, 100, 200 y 380 ms: la no "
            "linealidad medida solo se refleja en esos puntos.",
            "200 ms es cota inferior (se pasa un poco) y 350 ms no tiene cifra: no están "
            "representados con fidelidad.",
            "La cámara simulada está en el centro de giro; en el robot real está adelantada.",
            "HFOV 60° es la geometría ficticia del simulador, no el de la cámara real.",
        ],
        "casos": cases,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "alineacion_zona_muerta.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Alineación por giros con zona muerta angular — evidencia de SIMULACIÓN",
        "",
        f"Generado por `scripts/sim_alineacion_zona_muerta.py` ({report['fecha']}). Tabla "
        f"`{table.source}` del {table.date}; paso mínimo de giro "
        f"{report['tabla_pulsos']['paso_minimo_giro_deg']:g}°. {len(THETAS)} ángulos "
        f"iniciales (−60°…+60°) × {len(SEEDS)} semillas por caso. No es evidencia física.",
        "",
        "| Caso | enter/exit (ex) | Convergen | Con ≥2 cambios de signo | Máx. cambios | "
        "Máx. pulsos | Pulsos medios | Máx. error final (°) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case in cases:
        s = case["resumen"]
        zone = case["fuzzy_dead_zone_ex"]
        name = case["caso"] + (" **(por defecto)**" if case["por_defecto"] else "")
        lines.append(
            f"| {name} | {zone['enter']}/{zone['exit']} | {s['convergen']}/{s['corridas']} | "
            f"{s['con_oscilacion_(>=2_cambios_de_signo)']} | {s['max_cambios_de_signo']} | "
            f"{s['max_pulsos']} | {s['media_pulsos']} | {s['max_error_final_deg']} |")
    lines += ["", "## Limitaciones", ""] + [f"- {text}" for text in report["limitaciones"]]
    (output / "alineacion_zona_muerta.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    report = run(args.output)
    for case in report["casos"]:
        print(case["caso"], json.dumps(case["resumen"], ensure_ascii=False))


if __name__ == "__main__":
    main()
