"""Pruebas de grabación pasiva y análisis de asentamiento con grabaciones sintéticas (M19 — Etapa 3)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.asistente_calibracion.asentamiento import (
    GrabadorAsentamiento,
    analizar_grabacion_asentamiento,
    flujo_asentamiento_cli,
    generar_grabacion_sintetica_asentamiento,
)
from tools.asistente_calibracion.calculos import ErrorCalibracion
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import FuenteVideoSimulada


class AsentamientoSinteticoTest(unittest.TestCase):
    def test_analizar_grabacion_sintetica_desde_archivo(self):
        tiempos = [180.0, 200.0, 200.0, 220.0, 240.0, 200.0]
        grab = generar_grabacion_sintetica_asentamiento(
            tiempos_asentamiento_ms=tiempos,
            rest_epsilon=0.01,
            camera_latency_ms=120.0,
            paso_cuadro_ms=20.0,
            semilla=9,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "grabacion_asentamiento.json"
            ruta.write_text(json.dumps(grab, ensure_ascii=False, indent=2), encoding="utf-8")

            prop = analizar_grabacion_asentamiento(
                ruta,
                rest_epsilon=0.01,
                camera_latency_ms=120.0,
                min_pulsos=5,
                percentil_objetivo=90.0,
            )
            self.assertEqual(prop.n_asentados, 6)
            self.assertAlmostEqual(prop.mediana_ms, 200.0, delta=20.0)
            self.assertGreaterEqual(prop.settle_ms, 220)
            self.assertLessEqual(prop.settle_ms, 260)

    def test_grabador_rechaza_pulso_mayor_a_100ms(self):
        fuente = FuenteVideoSimulada(modo="objeto_rojo", ruido_px=0.5)
        grabador = GrabadorAsentamiento(fuente)
        with self.assertRaises(ErrorCalibracion):
            grabador.grabar_ventana_pulso(pulso_id=1, duracion_pulso_ms=150, n_cuadros=10)

    def test_grabador_exporta_json_valido(self):
        fuente = FuenteVideoSimulada(modo="objeto_rojo", ruido_px=0.4)
        grabador = GrabadorAsentamiento(fuente)
        grabador.grabar_ventana_pulso(pulso_id=1, duracion_pulso_ms=80, n_cuadros=12)
        with tempfile.TemporaryDirectory() as tmp:
            destino = grabador.exportar(Path(tmp) / "grab.json")
            data = json.loads(destino.read_text(encoding="utf-8"))
            self.assertEqual(data["procedimiento"], "grabacion_solo_video_sin_ordenes")
            self.assertEqual(len(data["pulsos"]), 1)
            self.assertEqual(len(data["pulsos"][0]["cuadros"]), 12)

    def test_flujo_cli_analiza_archivo_y_registra_en_manifiesto(self):
        grab = generar_grabacion_sintetica_asentamiento(
            tiempos_asentamiento_ms=[160.0, 180.0, 180.0, 200.0, 200.0],
            rest_epsilon=0.01,
            camera_latency_ms=80.0,
            semilla=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            ruta = base / "grab_sintetica.json"
            ruta.write_text(json.dumps(grab), encoding="utf-8")
            sesion = SesionCalibracion(base_dir=base, simulacion=True)
            fuente = FuenteVideoSimulada(modo="objeto_rojo")
            entradas = iter(["0.01", "80", "a", str(ruta)])
            salidas: list[str] = []

            prop = flujo_asentamiento_cli(
                fuente,
                sesion,
                input_fn=lambda _p: next(entradas),
                output_fn=salidas.append,
                min_pulsos=5,
            )
            self.assertIn("asentamiento", sesion.datos["propuestas"])
            self.assertGreaterEqual(prop["settle_ms"], 180)
            self.assertLessEqual(prop["settle_ms"], 220)


if __name__ == "__main__":
    unittest.main()
