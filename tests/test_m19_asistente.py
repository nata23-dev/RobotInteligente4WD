"""Pruebas del asistente de calibración (agarre, latencia ArUco, reposo visual y seguridad, M19)."""

from __future__ import annotations

import ast
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest

from tools.asistente_calibracion.asistente import (
    CalibracionCancelada,
    flujo_agarre_cli,
    flujo_latencia_cli,
    flujo_reposo_visual_cli,
)
from tools.asistente_calibracion.reloj_aruco import (
    detectar_marcador_aruco,
    generar_marcador_aruco,
)
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import (
    FuenteVideoSimulada,
    resolver_camera_url,
    sanitizar_url,
)

ROOT = Path(__file__).resolve().parents[1]


class VideoYPrivacidadTest(unittest.TestCase):
    def test_sanitizar_url_elimina_credenciales_y_query(self):
        cruda = "http://admin:clave_secreta@192.168.1.50:81/stream?token=XYZ123#frag"
        limpia = sanitizar_url(cruda)
        self.assertEqual(limpia, "http://192.168.1.50:81/stream")
        self.assertNotIn("clave_secreta", limpia)
        self.assertNotIn("XYZ123", limpia)
        self.assertNotIn("admin", limpia)

    def test_resolver_camera_url_no_expone_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.local.json"
            cfg.write_text(
                json.dumps(
                    {
                        "camera_url": "http://127.0.0.1:81/stream",
                        "api_key": "SECRETO_NO_IMPRIMIR",
                    }
                ),
                encoding="utf-8",
            )
            url = resolver_camera_url(cli_url=None, config_path=cfg)
            self.assertEqual(url, "http://127.0.0.1:81/stream")
            self.assertNotIn("SECRETO_NO_IMPRIMIR", url or "")


class RelojArucoImagenTest(unittest.TestCase):
    def test_generar_y_detectar_marcadores_4x4_50(self):
        for mid in (0, 7, 25, 49):
            img = generar_marcador_aruco(mid, size_px=180, borde_px=24)
            detectado = detectar_marcador_aruco(img)
            self.assertEqual(detectado, mid)


class FlujosAsistenteSimuladoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_flujo_agarre_con_reintento_y_manifiesto(self):
        fuente = FuenteVideoSimulada(
            modo="objeto_rojo",
            cx_norm=0.49,
            size_norm=0.32,
            ruido_px=0.5,
            semilla=7,
        )

        def cambiar_pos(pos: str):
            if pos == "agarre":
                fuente.configurar_escena(cx_norm=0.49, size_norm=0.32)
            else:
                fuente.configurar_escena(cx_norm=0.51, size_norm=0.14)

        sesion = SesionCalibracion(
            base_dir=self.base,
            camera_url="http://user:SECRETO@192.168.0.10:81/stream?k=1",
            simulacion=False,
            ahora=datetime(2026, 12, 4, 10, 30),
        )
        # 5 capturas agarre (con 1 reintento 'r' que descarta la 1.ª -> 7 entradas) + 5 lejos = 12
        entradas = iter(["", "r", "", "", "", "", "", "", "", "", "", ""])
        salidas: list[str] = []

        prop = flujo_agarre_cli(
            fuente,
            sesion,
            input_fn=lambda _p: next(entradas),
            output_fn=salidas.append,
            min_capturas=5,
            guardar_png=True,
            on_cambio_posicion=cambiar_pos,
        )

        self.assertEqual(sesion.directorio.name, "sesion_20261204_1030")
        self.assertAlmostEqual(prop["x_target"], 0.49, delta=0.03)
        self.assertAlmostEqual(prop["size_norm_grip"], 0.32, delta=0.03)
        self.assertAlmostEqual(prop["size_norm_far"], 0.14, delta=0.03)
        self.assertLess(prop["size_norm_far"], prop["size_norm_grip"])
        self.assertIsNotNone(prop["min_crop_px"])

        manifiesto = json.loads(sesion.manifiesto_path.read_text(encoding="utf-8"))
        self.assertTrue(manifiesto["no_es_dataset"])
        self.assertNotIn("SECRETO", json.dumps(manifiesto))
        self.assertIn("agarre", manifiesto["propuestas"])
        self.assertTrue((sesion.directorio / "capturas_agarre.json").exists())

    def test_flujo_agarre_cancelar(self):
        fuente = FuenteVideoSimulada(modo="objeto_rojo")
        sesion = SesionCalibracion(base_dir=self.base, simulacion=True)
        with self.assertRaises(CalibracionCancelada):
            flujo_agarre_cli(
                fuente,
                sesion,
                input_fn=lambda _p: "c",
                output_fn=lambda _s: None,
                min_capturas=5,
                guardar_png=False,
            )

    def test_flujo_latencia_reloj_aruco_simulado(self):
        fuente = FuenteVideoSimulada(
            modo="reloj_aruco",
            latencia_ms=130.0,
            periodo_aruco_ms=100.0,
            paso_tiempo_ms=100.0,
            semilla=11,
        )
        sesion = SesionCalibracion(base_dir=self.base, simulacion=True)
        salidas: list[str] = []

        prop = flujo_latencia_cli(
            fuente,
            sesion,
            input_fn=lambda _p: "",
            output_fn=salidas.append,
            min_cuadros=10,
            periodo_ms=100.0,
            t_inicio_ms=0.0,
            abrir_ventana_reloj=False,
        )
        self.assertGreaterEqual(prop["n_cuadros"], 10)
        # Con paso=100ms y latencia=130ms, t_disp = t - 130 cae en el slot anterior (100..200 ms)
        self.assertGreaterEqual(prop["mediana_ms"], 100.0)
        self.assertLessEqual(prop["mediana_ms"], 220.0)
        self.assertIn("latencia_camara", sesion.datos["propuestas"])

    def test_flujo_reposo_visual_simulado(self):
        fuente = FuenteVideoSimulada(
            modo="objeto_rojo",
            cx_norm=0.50,
            size_norm=0.28,
            ruido_px=1.0,
            semilla=13,
        )
        sesion = SesionCalibracion(base_dir=self.base, simulacion=True)
        prop = flujo_reposo_visual_cli(
            fuente,
            sesion,
            input_fn=lambda _p: "",
            output_fn=lambda _s: None,
            min_pares=20,
        )
        self.assertGreater(prop["rest_epsilon"], 0.0)
        self.assertLess(prop["rest_epsilon"], 0.15)
        self.assertIn("reposo_visual", sesion.datos["propuestas"])


class SeguridadSinMovimientoTest(unittest.TestCase):
    def test_asistente_no_importa_modulos_de_movimiento_ni_sesion(self):
        prohibidos = {
            "hardware.bridge",
            "control.command_dispatcher",
            "control.autonomy",
            "control.safety",
            "control.controller",
            "control.arm_sequence",
        }
        paquete = ROOT / "tools" / "asistente_calibracion"
        for py in paquete.glob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name, prohibidos, f"{py.name} importa {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module, prohibidos, f"{py.name} importa {node.module}")


if __name__ == "__main__":
    unittest.main()
