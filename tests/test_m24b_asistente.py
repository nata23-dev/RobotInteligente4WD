"""M24b · Etapa 5: asistente de calibración — campo de visión y tamaño del ArUco.

Fuentes de video SINTÉTICAS y directorios temporales: ni robot, ni cámara real,
ni ``autonomy.local.json`` del repositorio.
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from app import autonomy_config
from app.autonomy_integration import load_autonomy_with_measurements
from tools.asistente_calibracion.asistente import (
    CalibracionCancelada,
    flujo_campo_vision_cli,
    flujo_marcadores_cli,
)
from tools.asistente_calibracion.calculos import (
    ErrorCalibracion,
    calcular_campo_vision,
    calcular_marcadores,
    hfov_desde_ancho,
)
from tools.asistente_calibracion.escribir_config import (
    escribir_config_segura,
    preparar_actualizacion,
)
from tools.asistente_calibracion.reloj_aruco import generar_marcador_aruco, medir_marcador_aruco
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import CuadroVideo, FuenteVideoSimulada

ROOT = Path(__file__).resolve().parents[1]


class FuenteMarcador:
    """Fuente sintética: marcador ``marker_id`` de ``lado_px`` centrado en 640×480."""

    def __init__(self, marker_id=0, lado_px=80):
        self.marker_id, self.lado_px, self.n = marker_id, lado_px, 0

    def leer(self):
        self.n += 1
        img = np.full((480, 640, 3), 255, np.uint8)
        m = generar_marcador_aruco(self.marker_id, size_px=self.lado_px, borde_px=0)
        y, x = (480 - self.lado_px) // 2, (640 - self.lado_px) // 2
        img[y:y + self.lado_px, x:x + self.lado_px] = m
        return CuadroVideo(frame_bgr=img, t_recepcion_ms=100.0 * self.n, frame_id=self.n)

    def cerrar(self):
        return None


def respuestas(*items):
    it = iter(items)
    return lambda _prompt: next(it)


def captura(ancho_px, W=320, cx=0.5):
    x = cx * W - ancho_px / 2
    return {"bbox": [x, 100, ancho_px, ancho_px], "W": W}


class CamposDeVisionTest(unittest.TestCase):
    def test_formula_estenopeica(self):
        # Objeto de 10 cm a 20 cm que ocupa la mitad del ancho ⇒ f = W/2·2 ⇒ HFOV = 2·atan(0,5).
        self.assertAlmostEqual(hfov_desde_ancho(160, 320, 10, 20),
                               math.degrees(2 * math.atan(0.5)), places=6)

    def test_propuesta_robusta_y_rechazos(self):
        caps = [captura(w) for w in (98, 100, 101, 99, 102)]
        p = calcular_campo_vision(caps, ancho_objeto_cm=8.0, distancia_cm=25.0)
        self.assertAlmostEqual(p.camera_hfov_deg, hfov_desde_ancho(100, 320, 8.0, 25.0), places=1)
        self.assertEqual(p.procedencia["distancia_cm"], 25.0)
        with self.assertRaises(ErrorCalibracion):  # pocas capturas
            calcular_campo_vision(caps[:3], ancho_objeto_cm=8.0, distancia_cm=25.0)
        with self.assertRaises(ErrorCalibracion):  # descentrado
            calcular_campo_vision([captura(100, cx=0.85)] * 5, ancho_objeto_cm=8, distancia_cm=25)
        with self.assertRaises(ErrorCalibracion):  # dispersión alta
            calcular_campo_vision([captura(w) for w in (60, 140, 80, 120, 100)],
                                  ancho_objeto_cm=8.0, distancia_cm=25.0)
        with self.assertRaises(ErrorCalibracion):  # fuera de 20–120°
            calcular_campo_vision([captura(300)] * 5, ancho_objeto_cm=50.0, distancia_cm=10.0)

    def test_flujo_cli_con_fuente_sintetica(self):
        with tempfile.TemporaryDirectory() as tmp:
            sesion = SesionCalibracion(base_dir=tmp, simulacion=True)
            fuente = FuenteVideoSimulada(modo="objeto_rojo", size_norm=0.25, ruido_px=0.3)
            out = []
            p = flujo_campo_vision_cli(fuente, sesion, input_fn=respuestas(
                "abc", "7,5", "30", "", "", "", "", ""), output_fn=out.append,
                guardar_png=False)
            self.assertTrue(20.0 <= p["camera_hfov_deg"] <= 120.0)
            self.assertIn("campo_vision", sesion.datos["propuestas"])
            self.assertTrue(any("Escribe un número" in line for line in out))
            with self.assertRaises(CalibracionCancelada):
                flujo_campo_vision_cli(fuente, sesion, input_fn=respuestas("c"),
                                       output_fn=out.append, guardar_png=False)


class MarcadoresTest(unittest.TestCase):
    def test_medicion_igual_que_la_aplicacion(self):
        frame = FuenteMarcador(lado_px=80).leer().frame_bgr
        m = medir_marcador_aruco(frame)
        self.assertEqual(m["id"], 0)
        # ai/percept.py: size_norm = (perímetro/4) / sqrt(W·H).
        self.assertAlmostEqual(m["size_norm"], m["lado_px"] / math.sqrt(640 * 480), places=5)
        self.assertAlmostEqual(m["lado_px"], 80, delta=2)
        self.assertIsNone(medir_marcador_aruco(np.full((100, 100, 3), 255, np.uint8)))

    def test_calculo_y_rechazos(self):
        lejos = [{"id": 1, "size_norm": 0.10 + i * 0.001} for i in range(5)]
        dep = [{"id": 1, "size_norm": 0.40 + i * 0.001} for i in range(5)]
        p = calcular_marcadores(lejos, dep)
        self.assertLess(p.marker_size_norm_far, p.marker_size_norm_deposit)
        with self.assertRaises(ErrorCalibracion):  # invertidos
            calcular_marcadores(dep, lejos)
        with self.assertRaises(ErrorCalibracion):  # mezcla de marcadores
            calcular_marcadores(lejos[:4] + [{"id": 2, "size_norm": 0.1}], dep)

    def test_flujo_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            sesion = SesionCalibracion(base_dir=tmp, simulacion=True)
            fuente = FuenteMarcador(marker_id=2, lado_px=60)
            answers = [""] * 5

            def entrada(prompt):
                if not answers:
                    fuente.lado_px = 180  # «junto a la estación»
                    answers.extend([""] * 5)
                return answers.pop()

            p = flujo_marcadores_cli(fuente, sesion, input_fn=entrada, output_fn=lambda _: None,
                                     guardar_png=False)
            self.assertLess(p["marker_size_norm_far"], p["marker_size_norm_deposit"])
            self.assertEqual(p["procedencia"]["marcador_lejos"], 2)


class EscrituraSeguraTest(unittest.TestCase):
    def propuestas(self):
        caps = [captura(w) for w in (98, 100, 101, 99, 102)]
        cv = calcular_campo_vision(caps, ancho_objeto_cm=8.0, distancia_cm=25.0).to_dict()
        mk = calcular_marcadores([{"id": 0, "size_norm": 0.1 + i * 1e-3} for i in range(5)],
                                 [{"id": 0, "size_norm": 0.4 + i * 1e-3} for i in range(5)])
        return {"campo_vision": cv, "marcadores": mk.to_dict()}

    def test_preparar_solo_toca_las_claves_medidas(self):
        base = autonomy_config.defaults()
        nueva, cambios = preparar_actualizacion(base, self.propuestas())
        self.assertIsNotNone(nueva["motion_policy"]["camera_hfov_deg"])
        self.assertEqual(nueva["heuristic"]["marker_size_norm_far"], 0.102)
        self.assertEqual(nueva["heuristic"]["marker_size_norm_deposit"], 0.402)
        self.assertEqual(nueva["hardware_allowed"], base["hardware_allowed"])
        self.assertEqual(nueva["mode"], base["mode"])
        self.assertEqual({c["seccion"] for c in cambios}, {"campo_vision", "marcadores"})
        for k in ("grip", "visual_feedback", "limits", "comportamiento"):
            self.assertEqual(nueva[k], base[k])

    def test_rechaza_sin_evidencia_o_inconsistente(self):
        base = autonomy_config.defaults()
        props = self.propuestas()
        bad = dict(props["campo_vision"])
        bad.pop("incertidumbre")
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"campo_vision": bad})
        bad = dict(props["marcadores"], marker_size_norm_far=0.5)
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"marcadores": bad})
        bad = dict(props["campo_vision"], camera_hfov_deg=150.0)
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"campo_vision": bad})

    def test_escritura_con_respaldo_confirmacion_y_carga_por_la_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "autonomy.local.json"
            original = autonomy_config.defaults()
            path.write_text(json.dumps(original), encoding="utf-8")
            r = escribir_config_segura(self.propuestas(), config_path=path,
                                       input_fn=lambda _: "no", output_fn=lambda _: None)
            self.assertFalse(r["aplicado"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), original)
            r = escribir_config_segura(self.propuestas(), config_path=path,
                                       input_fn=lambda _: "SI", output_fn=lambda _: None,
                                       ahora=datetime(2026, 12, 4, 12, 0, 0), root=Path(tmp))
            self.assertTrue(r["aplicado"])
            self.assertTrue(Path(r["respaldo"]).exists())
            cfg = load_autonomy_with_measurements(path)  # la aplicación la acepta
            self.assertEqual(cfg["heuristic"]["marker_size_norm_deposit"], 0.402)
            self.assertFalse(cfg["hardware_allowed"])
            self.assertFalse((Path(tmp) / "p0_contenido.json").exists())


if __name__ == "__main__":
    unittest.main()
