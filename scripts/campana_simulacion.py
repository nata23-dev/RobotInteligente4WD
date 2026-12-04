"""Ejecuta la campaña de simulación E2E (módulo M15) y genera evidencias JSON y Markdown.

**Evidencia exclusiva de SIMULACIÓN, no física.** Usa ``calibration/pulse_table.json``
con un modelo no lineal declarado (inercia, holgura y deriva parásita), el stack
real de decisión (``HeuristicMachine`` + ``ArmSequencer`` + ``FuzzyController`` +
``PerceptBuilder`` + ``motion_policy``) y semillas fijas reproducibles.

Uso::

    python scripts/campana_simulacion.py
    python scripts/campana_simulacion.py --tag base
    python scripts/campana_simulacion.py --output evidencias/fase15_M15 --tag post_fix
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.arm_sequence import ArmSequencer, ArmSettings  # noqa: E402
from simulation.campaign import run_campaign  # noqa: E402

DEFAULT_OUTPUT = ROOT / "evidencias" / "fase15_M15"


def _wrap_with_arm(heuristic, autonomy_cfg, app_cfg):
    return ArmSequencer(heuristic, ArmSettings.from_configs(autonomy_cfg, app_cfg))


def render_markdown(report: dict, tag: str) -> str:
    t = report["totales"]
    m = report["modelo_no_lineal"]
    lines = [
        f"# Campaña de simulación E2E — {tag}",
        "",
        f"> **Nivel de evidencia:** SIMULACIÓN únicamente (generado {report['generado']}). "
        f"Tabla de pulsos `{report['tabla_pulsos']['source']}` ({report['tabla_pulsos']['date']}). "
        "**No es evidencia física** ni valida hardware real, cámara real ni CNN.",
        "",
        "## Qué simula y qué NO simula",
        "",
        "- **Sí simula:** `HeuristicMachine` (M4) + `ArmSequencer` (M10) + `FuzzyController` (M3, "
        "Mamdani + centroide) + `PerceptBuilder` + `motion_policy` (sin laterales, zona muerta angular "
        "5,5° + 2° con HFOV simulado 60°); tabla medida `calibration/pulse_table.json` con modelo no "
        f"lineal declarado (amplitud de inercia {m['inertia_amplitude_frac']:.0%}, holgura giro "
        f"{m['turn_backlash_deg']}°, holgura lineal {m['linear_backlash_cm']} cm, deriva lateral σ="
        f"{m['forward_lateral_drift_std_cm']} cm, deriva angular σ={m['forward_heading_drift_std_deg']}°, "
        f"ruido relativo {m['noise_frac']:.0%}); cámara pinhole ficticia 320×240 con jitter/latencia/pérdidas.",
        "- **NO simula:** física real de ruedas Mecanum, fricción del piso, batería, colisiones, "
        "oclusiones, óptica/HFOV real de ESP32-CAM, red Wi-Fi, firmware real del ESP32, detector HSV "
        "real, CNN real ni agarre/depósito mecánico físico.",
        "",
        "## Resumen global",
        "",
        "| Métrica | Valor |",
        "|---|---:|",
        f"| Corridas totales | {t['corridas_totales']} |",
        f"| Corridas completables | {t['corridas_completables']} |",
        f"| Ciclos completos y entregados en estación correcta | {t['ciclos_completos_ok']} / "
        f"{t['corridas_completables']} ({t['tasa_ciclo_completo']:.1%}) |",
        f"| Casos de aborto seguro esperado (forma incierta / pérdida perm.) | "
        f"{t['abortos_seguros_ok']} / {t['corridas_aborto_esperado']} |",
        f"| **Violaciones de invariantes (I1–I8 + M10)** | **{t['violaciones_invariantes']}** |",
        f"| Pulsos laterales emitidos en automático | {t['pulsos_laterales_emitidos']} |",
        f"| Casos con oscilación (≥2 cambios de signo de `ex`) | {t['casos_oscilacion']} |",
        f"| Eventos de sobreimpulso (`sobrepaso`) | {t['eventos_sobreimpulso']} |",
        f"| Eventos de realineación (APROXIMAR→ALINEAR) | {t['eventos_realineacion']} |",
        f"| Promedio pulsos / giros (completados) | {t['promedio_pulsos_completados']} / "
        f"{t['promedio_giros_completados']} |",
        f"| Tiempo simulado medio (completados) | {t['promedio_tiempo_sim_completados_s']} s |",
        "",
        "## Resultados por grupo",
        "",
        "| Grupo | Corridas | Completados OK | Resultado seguro | Pulsos med. | Giros med. | "
        "Tiempo sim. (s) | Oscilaciones | Sobrepasos | Realineaciones | Violaciones |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, g in report["por_grupo"].items():
        comp_txt = "N/A (aborto esp.)" if g["expected_safe_abort"] else (
            f"{g['completed_ok']}/{g['total']} ({g['completion_rate']:.0%})"
        )
        lines.append(
            f"| `{gname}` | {g['total']} | {comp_txt} | {g['safe_outcomes']}/{g['total']} | "
            f"{g['avg_pulses']:.1f} | {g['avg_turns']:.1f} | {g['avg_sim_time_s']:.1f} | "
            f"{g['oscillation_cases']} | {g['overshoot_events']} | {g['realign_events']} | "
            f"{g['invariant_violations']} |"
        )

    lines += [
        "",
        "## Tabla de causas",
        "",
        "| Causa | Conteo |",
        "|---|---:|",
    ]
    for cause, count in sorted(report["tabla_causas"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{cause}` | {count} |")

    failed = [
        r for r in report["corridas"]
        if (not r["expected_safe_abort"] and not r["delivered_correctly"])
        or r["invariant_violations"]
    ]
    if failed:
        lines += [
            "",
            "## Detalle de corridas no completadas o con incidencias",
            "",
            "| Caso | Grupo | Dist (cm) | Áng (°) | Etapa fallo | Motivo | Pulsos | Giros | Osc | Violaciones |",
            "|---|---|---:|---:|---|---|---:|---:|---:|---|",
        ]
        for r in failed:
            lines.append(
                f"| `{r['case_id']}` | `{r['group']}` | {r['distance_cm']:.0f} | "
                f"{r['angle_deg']:+.0f} | `{r['fail_stage']}` | `{r['abort_reason']}` | "
                f"{r['pulses_total']} | {r['turns_total']} | {'sí' if r['oscillation'] else 'no'} | "
                f"{', '.join(r['invariant_violations']) or '0'} |"
            )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tag", default="base", help="Etiqueta del archivo de salida (p. ej. base, post_fix)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    report = run_campaign(wrap_decide=_wrap_with_arm)
    report["generado"] = datetime.now().astimezone().isoformat(timespec="seconds")
    report["tag"] = args.tag

    args.output.mkdir(parents=True, exist_ok=True)
    json_path = args.output / f"campana_{args.tag}.json"
    md_path = args.output / f"campana_{args.tag}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report, args.tag), encoding="utf-8")

    t = report["totales"]
    print(f"[CAMPANA SIMULACION:{args.tag}] corridas={t['corridas_totales']} "
          f"completados={t['ciclos_completos_ok']}/{t['corridas_completables']} "
          f"({t['tasa_ciclo_completo']:.1%}) abortos_seguros={t['abortos_seguros_ok']}/"
          f"{t['corridas_aborto_esperado']} violaciones={t['violaciones_invariantes']} "
          f"oscilaciones={t['casos_oscilacion']} sobreimpulsos={t['eventos_sobreimpulso']}")
    print(f"Evidencias: {json_path} y {md_path}")
    return 0 if t["violaciones_invariantes"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
