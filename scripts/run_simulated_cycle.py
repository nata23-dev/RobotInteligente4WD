"""Ejecuta UN ciclo autónomo en SIMULACIÓN con los componentes reales (M6).

Lazo: ``Application`` (simulación) → ``Controller`` + ``Dispatcher`` + firmware
simulado → ``AutonomyRunner`` + ``HeuristicMachine`` + ``FuzzyController`` +
``PerceptBuilder`` sobre el mundo simulado de M4 y su clasificador simulado
(doble de prueba, NO es la CNN). Escribe la telemetría ``CycleRecord`` en
``evidencias/fase08a_M6/simulacion/ciclo_<forma>_<color>.json``.

**Evidencia de SIMULACIÓN, no física.** No lee ``config.local.json`` ni
``autonomy.local.json`` (usa los valores por defecto y los ejemplos de
simulación), no abre la cámara y no usa la red. El dataset se dirige a un
directorio temporal.

Uso::

    python scripts/run_simulated_cycle.py --shape cubo --color rojo
    python scripts/run_simulated_cycle.py --all          # 3 formas en rojo + verde/azul
    python scripts/run_simulated_cycle.py --scenario cambio_de_generacion
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.application import Application  # noqa: E402
from app.autonomy_integration import SIMULATION_EXAMPLES, example_keys  # noqa: E402
from app.config import defaults  # noqa: E402
from app.contracts import SHAPES, COLORS, to_jsonable  # noqa: E402
from simulation import EVIDENCE_LABEL  # noqa: E402
from simulation.scenarios import SCENARIOS  # noqa: E402

OUTPUT = ROOT / "evidencias" / "fase08a_M6" / "simulacion"


class HeadlessApp:
    """Aplicación en simulación sin ventana. Un hilo emula el ``tick`` de la UI
    (salud del controlador, cada 50 ms), igual que ``MainWindow.tick``."""

    def __init__(self, workdir):
        workdir = Path(workdir)
        config = defaults()
        config["dataset_dir"] = str(workdir / "dataset")
        self.app = Application(
            simulation=True, config=config,
            autonomy_path=workdir / "autonomy.ausente.json",
            telemetry_path=workdir / "autonomia_ciclos.jsonl",
            p0_path=workdir / "p0.ausente.json",
        )
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="tick-headless", daemon=True)
        self.app.controller.tick()
        self._ticker.start()
        self.app.controller.change_mode("automatico")

    def _tick(self):
        while not self._stop.wait(0.05):
            if not self.app.reconfiguring:
                self.app.controller.tick()

    def close(self):
        self._stop.set()
        self._ticker.join(1)
        self.app.close()


def run_cycle(shape="cubo", color="rojo", scenario="ciclo_feliz", seed=0, mode="simulacion",
              timeout_s=150.0, workdir=None):
    """Ejecuta un ciclo y devuelve el informe (dict JSON). No escribe en disco."""
    with tempfile.TemporaryDirectory() as temp:
        harness = HeadlessApp(workdir or temp)
        app = harness.app
        try:
            started = time.monotonic()
            session = app.start_autonomy(mode, confirmed=True, scenario=scenario, shape=shape,
                                         color=color, seed=seed)
            while not session.runner.terminal and time.monotonic() - started < timeout_s:
                time.sleep(0.1)
            if not session.runner.terminal:
                app.emergency_stop("Tiempo máximo del script agotado")
                session.runner.join(2)
            elapsed = time.monotonic() - started
            firmware = [a for a, _ in app.firmware_simulator.history]
            snapshot = session.runner.snapshot()
            world = session.live.snapshot()
            return {
                "evidencia": "simulacion",
                "rotulo": EVIDENCE_LABEL,
                "advertencia": f"Simulación: NO es evidencia física. Tabla de pulsos {app.pulse_table.source}, "
                               "firmware simulado, cámara pinhole y clasificador simulado "
                               "(no es la CNN). Geometría y planes base: ejemplo_simulacion; "
                               "el contacto por figura procede de las referencias o configuración explícita.",
                "generado": datetime.now().astimezone().isoformat(timespec="seconds"),
                "escenario": scenario,
                "descripcion_escenario": SCENARIOS[scenario],
                "forma": shape,
                "color": color,
                "semilla": seed,
                "modo": mode,
                "tabla_pulsos": {"source": app.pulse_table.source, "date": app.pulse_table.date,
                                  "mundo_misma_tabla": session.live.world.table is app.pulse_table},
                "efectos_simulados": [to_jsonable(item[1]) for item in session.live.world.history
                                      if item[0] == "drive"],
                "patrones_aceptados_por_etapa": dict(Counter(
                    f"{r.stage.value}/{r.outcome.pattern}" for r in session.records
                    if r.outcome and r.outcome.kind == "drive" and r.outcome.accepted)),
                "estados_difusa": dict(Counter(r.fuzzy.status for r in session.records if r.fuzzy)),
                "resultados_actuacion": dict(Counter(r.outcome.status for r in session.records if r.outcome)),
                "duracion_s": round(elapsed, 2),
                "runner": {
                    "estado": snapshot["state"],
                    "motivo_final": snapshot["finish_reason"],
                    "envios": snapshot["submissions"],
                    "pulsos_por_etapa": snapshot["stage_pulses"],
                    "ms_por_etapa": snapshot["stage_ms"],
                },
                "mundo_simulado": {
                    "entregas": {str(k): v for k, v in world["deliveries"].items()},
                    "fotogramas": world["frames"],
                    "stops_recibidos": session.live.stops,
                    "edad_max_percepcion_al_actuar_s": max(
                        (age for _, age in session.live.actuation_percept_ages if age is not None),
                        default=None,
                    ),
                },
                "firmware_simulado": {
                    "ordenes": {a: firmware.count(a) for a in sorted(set(firmware))},
                },
                "valores_ejemplo_simulacion": {k: SIMULATION_EXAMPLES[k]
                                               for k in example_keys(session.config)},
                "registros": [to_jsonable(r) | {"contract_version": 1} for r in session.records],
            }
        finally:
            harness.close()


def write_report(report, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    name = f"ciclo_{report['forma']}_{report['color']}"
    if report["escenario"] != "ciclo_feliz":
        name += f"_{report['escenario']}"
    path = output / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shape", choices=SHAPES, default="cubo")
    parser.add_argument("--color", choices=COLORS, default="rojo")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="ciclo_feliz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all", action="store_true",
                        help="tres formas en rojo y cubo en verde/azul (ciclo feliz)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # consolas cp1252 de Windows
    runs = (
        [(s, "rojo") for s in SHAPES] + [("cubo", "verde"), ("cubo", "azul")]
        if args.all else [(args.shape, args.color)]
    )
    ok = True
    for shape, color in runs:
        report = run_cycle(shape, color, args.scenario, args.seed)
        path = write_report(report, args.output)
        r = report["runner"]
        print(f"[SIMULACIÓN] {shape}/{color} {args.scenario}: {r['estado']} ({r['motivo_final']}) "
              f"entregas={report['mundo_simulado']['entregas']} "
              f"en {report["duracion_s"]} s -> {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        ok = ok and (args.scenario != "ciclo_feliz" or r["estado"] == "completado")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
