"""Demostración reproducible en simulación del flujo completo M19 (sin hardware).

Ejecuta los 4 cálculos/flujos del asistente sobre fuentes sintéticas y aplica
la escritura segura sobre un ``autonomy.local.json`` temporal en el directorio
de evidencias, registrando ``gate_report`` antes y después.

Uso::

    python scripts/demo_asistente_calibracion.py [--salida evidencias/fase19_calibracion/simulacion_e2e]
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import autonomy_config
from tools.asistente_calibracion.asentamiento import (
    analizar_grabacion_asentamiento,
    generar_grabacion_sintetica_asentamiento,
)
from tools.asistente_calibracion.asistente import (
    flujo_agarre_cli,
    flujo_latencia_cli,
    flujo_reposo_visual_cli,
)
from tools.asistente_calibracion.escribir_config import (
    escribir_config_segura,
    evaluar_compuertas_solo_lectura,
)
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import FuenteVideoSimulada


def ejecutar_demo(salida: Path) -> dict:
    salida = salida.resolve()
    salida.mkdir(parents=True, exist_ok=True)
    sesion = SesionCalibracion(
        base_dir=salida,
        simulacion=True,
        ahora=datetime(2026, 12, 4, 12, 0),
    )

    # 1. Agarre (simulado)
    fuente_obj = FuenteVideoSimulada(modo="objeto_rojo", cx_norm=0.49, size_norm=0.31, ruido_px=0.5, semilla=7)

    def _pos(p: str):
        if p == "agarre":
            fuente_obj.configurar_escena(cx_norm=0.49, size_norm=0.31)
        else:
            fuente_obj.configurar_escena(cx_norm=0.50, size_norm=0.14)

    flujo_agarre_cli(
        fuente_obj,
        sesion,
        input_fn=lambda _p: "",
        output_fn=lambda _s: None,
        min_capturas=5,
        guardar_png=False,
        on_cambio_posicion=_pos,
    )

    # 2. Latencia reloj ArUco (simulado)
    fuente_aruco = FuenteVideoSimulada(
        modo="reloj_aruco",
        latencia_ms=135.0,
        periodo_aruco_ms=100.0,
        paso_tiempo_ms=100.0,
        semilla=11,
    )
    prop_lat = flujo_latencia_cli(
        fuente_aruco,
        sesion,
        input_fn=lambda _p: "",
        output_fn=lambda _s: None,
        min_cuadros=10,
        periodo_ms=100.0,
        t_inicio_ms=0.0,
        abrir_ventana_reloj=False,
    )

    # 3. Reposo visual (simulado)
    fuente_reposo = FuenteVideoSimulada(modo="objeto_rojo", cx_norm=0.50, size_norm=0.28, ruido_px=0.9, semilla=13)
    prop_rep = flujo_reposo_visual_cli(
        fuente_reposo,
        sesion,
        input_fn=lambda _p: "",
        output_fn=lambda _s: None,
        min_pares=20,
    )

    # 4. Asentamiento (grabación sintética)
    grab = generar_grabacion_sintetica_asentamiento(
        tiempos_asentamiento_ms=[180.0, 200.0, 200.0, 220.0, 240.0, 200.0],
        rest_epsilon=prop_rep["rest_epsilon"],
        camera_latency_ms=prop_lat["camera_latency_ms"],
        semilla=19,
    )
    ruta_grab = sesion.guardar_json("grabacion_asentamiento_sintetica.json", grab)
    prop_asent = analizar_grabacion_asentamiento(
        ruta_grab,
        rest_epsilon=prop_rep["rest_epsilon"],
        camera_latency_ms=prop_lat["camera_latency_ms"],
        min_pulsos=5,
    ).to_dict()
    sesion.registrar_propuesta("asentamiento", prop_asent)

    # 5. Escritura segura sobre un autonomy.local.json temporal (nunca toca la raíz)
    cfg_demo = sesion.directorio / "autonomy.demo.json"
    autonomy_config.save(autonomy_config.defaults(), cfg_demo)
    comp_antes = evaluar_compuertas_solo_lectura(autonomy_config.load(cfg_demo))
    res_escritura = escribir_config_segura(
        sesion.datos["propuestas"],
        config_path=cfg_demo,
        input_fn=lambda _p: "SI",
        output_fn=lambda _s: None,
        ahora=datetime(2026, 12, 4, 12, 1, 0),
    )

    resumen = {
        "rotulo": "SIMULACION_SINTETICA (NO es evidencia fisica)",
        "sesion_dir": str(sesion.directorio.relative_to(ROOT).as_posix()),
        "propuestas": sesion.datos["propuestas"],
        "compuertas_antes": comp_antes,
        "compuertas_despues": res_escritura["compuertas"],
        "respaldo_creado": Path(res_escritura["respaldo"]).name if res_escritura["respaldo"] else None,
        "hardware_allowed_final": autonomy_config.load(cfg_demo)["hardware_allowed"],
    }
    (salida / "resumen_simulacion_m19.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return resumen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        default=REPO_ROOT / "05_Evidencias" / "fase19_calibracion" / "simulacion_e2e",
    )
    args = parser.parse_args(argv)
    resumen = ejecutar_demo(args.salida)
    print(json.dumps(resumen["compuertas_despues"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
