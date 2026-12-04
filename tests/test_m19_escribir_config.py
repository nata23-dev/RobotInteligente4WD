"""Pruebas de escritura segura de autonomy.local.json (M19 — Etapa 4)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from app import autonomy_config
from tools.asistente_calibracion.calculos import ErrorCalibracion
from tools.asistente_calibracion.escribir_config import (
    escribir_config_segura,
    evaluar_compuertas_solo_lectura,
    preparar_actualizacion,
)


def _propuesta_agarre_valida():
    return {
        "x_target": 0.49,
        "size_norm_grip": 0.31,
        "size_norm_far": 0.14,
        "min_crop_px": 24,
        "incertidumbre": {
            "x_target": {"std": 0.005, "iqr": 0.006, "n_usados": 5},
            "size_norm_grip": {"std": 0.006, "iqr": 0.007, "n_usados": 5},
            "size_norm_far": {"std": 0.004, "iqr": 0.005, "n_usados": 5},
        },
        "procedencia": {"metodo": "capturas_estaticas_mediana_robusta"},
    }


def _propuesta_latencia_valida():
    return {
        "camera_latency_ms": 145,
        "mediana_ms": 135.0,
        "p95_ms": 144.2,
        "n_cuadros": 14,
        "incertidumbre": {"iqr": 12.0, "p95_menos_mediana_ms": 9.2, "n_usados": 14},
        "procedencia": {"metodo": "reloj_aruco_DICT_4X4_50"},
    }


def _propuesta_reposo_valida():
    return {
        "rest_epsilon": 0.012,
        "valor_percentil": 0.006,
        "n_pares": 25,
        "incertidumbre": {"iqr": 0.002, "valor_percentil": 0.006, "n_usados": 25},
        "procedencia": {"metodo": "ruido_estatico_entre_cuadros_consecutivos"},
    }


def _propuesta_asentamiento_valida():
    return {
        "settle_ms": 240,
        "n_asentados": 6,
        "incertidumbre": {"iqr": 25.0, "std": 18.0, "n_usados": 6},
        "procedencia": {"metodo": "tiempo_hasta_reposo_visual_por_pulso"},
    }


class EscrituraSeguraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cfg_path = self.dir / "autonomy.local.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_respaldo_creado_y_claves_ajenas_y_hardware_allowed_intactos(self):
        inicial = autonomy_config.defaults()
        inicial["limits"]["global_max_ms"] = 180
        inicial["heuristic"]["nota_usuario"] = "conservar"
        inicial["hardware_allowed"] = False
        autonomy_config.save(inicial, self.cfg_path)
        bytes_originales = self.cfg_path.read_bytes()

        res = escribir_config_segura(
            {"agarre": _propuesta_agarre_valida(), "latencia_camara": _propuesta_latencia_valida()},
            config_path=self.cfg_path,
            input_fn=lambda _p: "SI",
            output_fn=lambda _s: None,
            ahora=datetime(2026, 12, 4, 12, 0, 5),
        )

        self.assertTrue(res["aplicado"])
        respaldo = Path(res["respaldo"])
        self.assertTrue(respaldo.exists())
        self.assertEqual(respaldo.name, "autonomy.local.json.bak_20261204_120005")
        self.assertEqual(respaldo.read_bytes(), bytes_originales)

        cargada = autonomy_config.load(self.cfg_path)
        # Solo se marcaron las banderas medidas de verdad
        self.assertTrue(cargada["grip"]["calibrated"])
        self.assertTrue(cargada["visual_feedback"]["camera_latency_calibrated"])
        self.assertFalse(cargada["visual_feedback"]["rest_calibrated"])
        self.assertFalse(cargada["visual_feedback"]["settle_calibrated"])
        # Valores aplicados
        self.assertEqual(cargada["grip"]["x_target"], 0.49)
        self.assertEqual(cargada["classifier"]["min_crop_px"], 24)
        self.assertEqual(cargada["visual_feedback"]["camera_latency_ms"], 145)
        # Nunca toca hardware_allowed, mode ni claves ajenas
        self.assertIs(cargada["hardware_allowed"], False)
        self.assertEqual(cargada["mode"], "off")
        self.assertEqual(cargada["limits"]["global_max_ms"], 180)
        self.assertEqual(cargada["heuristic"]["nota_usuario"], "conservar")

        # gate_report muestra qué desapareció y qué sigue pendiente
        self.assertIn("agarre_sin_calibrar", res["compuertas"]["calibraciones_resueltas"])
        self.assertIn("latencia_camara_sin_calibrar", res["compuertas"]["calibraciones_resueltas"])
        self.assertIn("settle_sin_calibrar", res["compuertas"]["calibraciones_pendientes"])
        self.assertIn("reposo_visual_sin_calibrar", res["compuertas"]["calibraciones_pendientes"])

    def test_cancelacion_sin_confirmacion_no_modifica_ni_respalda(self):
        autonomy_config.save(autonomy_config.defaults(), self.cfg_path)
        antes = self.cfg_path.read_bytes()
        res = escribir_config_segura(
            {"reposo_visual": _propuesta_reposo_valida()},
            config_path=self.cfg_path,
            input_fn=lambda _p: "no",
            output_fn=lambda _s: None,
        )
        self.assertFalse(res["aplicado"])
        self.assertIsNone(res["respaldo"])
        self.assertEqual(self.cfg_path.read_bytes(), antes)

    def test_atomicidad_si_save_falla_conserva_archivo_intacto(self):
        inicial = autonomy_config.defaults()
        inicial["limits"]["global_max_ms"] = 175
        autonomy_config.save(inicial, self.cfg_path)
        antes = self.cfg_path.read_bytes()

        with mock.patch.object(Path, "replace", side_effect=OSError("fallo de disco simulado")):
            with self.assertRaises(OSError):
                escribir_config_segura(
                    {"reposo_visual": _propuesta_reposo_valida()},
                    config_path=self.cfg_path,
                    input_fn=lambda _p: "SI",
                    output_fn=lambda _s: None,
                )

        # El archivo original permanece intacto y no queda ningún .tmp huérfano
        self.assertEqual(self.cfg_path.read_bytes(), antes)
        self.assertFalse(self.cfg_path.with_name(self.cfg_path.name + ".tmp").exists())

    def test_rechaza_valores_absurdos_sin_evidencia_y_hardware_allowed(self):
        base = autonomy_config.defaults()

        # Intento de incluir hardware_allowed en propuesta
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"hardware_allowed": True})

        # size_norm_far >= size_norm_grip
        mal_agarre = _propuesta_agarre_valida()
        mal_agarre["size_norm_far"] = 0.40
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"agarre": mal_agarre})

        # Incertidumbre demasiado alta en latencia
        mala_lat = _propuesta_latencia_valida()
        mala_lat["incertidumbre"]["iqr"] = 450.0
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"latencia_camara": mala_lat})

        # Falta evidencia / procedencia
        sin_ev = _propuesta_asentamiento_valida()
        sin_ev.pop("incertidumbre")
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"asentamiento": sin_ev})

        # rest_epsilon absurdo (> 0.15)
        mal_eps = _propuesta_reposo_valida()
        mal_eps["rest_epsilon"] = 0.35
        with self.assertRaises(ErrorCalibracion):
            preparar_actualizacion(base, {"reposo_visual": mal_eps})

    def test_todas_las_calibraciones_despejan_todos_los_calibration_warnings(self):
        base = autonomy_config.defaults()
        nueva, _ = preparar_actualizacion(
            base,
            {
                "agarre": _propuesta_agarre_valida(),
                "latencia_camara": _propuesta_latencia_valida(),
                "reposo_visual": _propuesta_reposo_valida(),
                "asentamiento": _propuesta_asentamiento_valida(),
            },
        )
        comp = evaluar_compuertas_solo_lectura(nueva)
        self.assertEqual(comp["calibraciones_pendientes"], [])
        self.assertEqual(
            set(comp["calibraciones_resueltas"]),
            set(autonomy_config.CALIBRATION_WARNINGS),
        )
        # Siguen los bloqueos de seguridad (modo_off y runtime)
        self.assertIn("modo_off", comp["bloqueos_modo_actual"])
        self.assertIn("estado_de_ejecucion_no_evaluado", comp["otros_bloqueos_hardware"])


if __name__ == "__main__":
    unittest.main()
