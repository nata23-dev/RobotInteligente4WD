"""Pruebas unitarias del núcleo puro de cálculos de calibración (M19 — Etapa 1)."""

from __future__ import annotations

import math
import unittest

from tools.asistente_calibracion.calculos import (
    ErrorCalibracion,
    calcular_agarre,
    calcular_asentamiento,
    calcular_latencia_aruco,
    calcular_reposo_visual,
    excluir_atipicos,
    id_reloj_aruco,
    iqr,
    mad,
    percentil,
)


class EstadisticaRobustaTest(unittest.TestCase):
    def test_percentil_mad_iqr_exactos(self):
        datos = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertAlmostEqual(percentil(datos, 50.0), 30.0)
        self.assertAlmostEqual(percentil(datos, 25.0), 20.0)
        self.assertAlmostEqual(percentil(datos, 75.0), 40.0)
        self.assertAlmostEqual(iqr(datos), 20.0)
        self.assertAlmostEqual(mad(datos), 10.0)

    def test_excluir_atipicos_detecta_valor_extremo(self):
        datos = [100.0, 101.0, 99.0, 100.5, 99.5, 100.2, 450.0]
        inliers, outliers, metodo = excluir_atipicos(datos)
        self.assertEqual(outliers, [450.0])
        self.assertEqual(len(inliers), 6)
        self.assertIn("mad", metodo)

    def test_excluir_atipicos_respaldo_constante(self):
        datos = [0.5, 0.5, 0.5, 0.5, 0.5, 0.95]
        inliers, outliers, _ = excluir_atipicos(datos)
        self.assertEqual(inliers, [0.5, 0.5, 0.5, 0.5, 0.5])
        self.assertEqual(outliers, [0.95])


class CalculoAgarreTest(unittest.TestCase):
    def _capturas_validas(self):
        # 6 capturas en agarre (una atípica) y 6 lejos (una atípica)
        agarre = [
            {"cx_norm": 0.480, "size_norm": 0.310, "base_deg": 75},
            {"cx_norm": 0.482, "size_norm": 0.312, "base_deg": 75},
            {"cx_norm": 0.478, "size_norm": 0.308, "base_deg": 75},
            {"cx_norm": 0.481, "size_norm": 0.311, "base_deg": 75},
            {"cx_norm": 0.479, "size_norm": 0.309, "base_deg": 75},
            {"cx_norm": 0.920, "size_norm": 0.850, "base_deg": 75},  # atípica
        ]
        lejos = [
            {"W": 320, "H": 240, "bbox": [140, 100, 32, 30], "area_ratio": 0.0144},
            {"W": 320, "H": 240, "bbox": [141, 100, 33, 31], "area_ratio": 0.0146},
            {"W": 320, "H": 240, "bbox": [139, 101, 31, 30], "area_ratio": 0.0142},
            {"W": 320, "H": 240, "bbox": [140, 99, 32, 31], "area_ratio": 0.0145},
            {"W": 320, "H": 240, "bbox": [140, 100, 32, 30], "area_ratio": 0.0143},
            {"W": 320, "H": 240, "bbox": [10, 10, 120, 120], "area_ratio": 0.1600},  # atípica
        ]
        return agarre, lejos

    def test_agarre_recupera_medianas_excluyendo_atipicos_y_propone_min_crop(self):
        agarre, lejos = self._capturas_validas()
        prop = calcular_agarre(agarre, lejos, min_capturas_por_posicion=5)
        self.assertAlmostEqual(prop.x_target, 0.48, places=4)
        self.assertAlmostEqual(prop.size_norm_grip, 0.31, places=4)
        self.assertAlmostEqual(prop.size_norm_far, math.sqrt(0.0144), places=3)
        # Mínimo lado de bbox en inliers lejos = 30 -> floor(30 * 0.85) = 25
        self.assertEqual(prop.min_crop_px, 25)
        self.assertEqual(prop.incertidumbre["x_target"]["n_atipicos"], 1)
        self.assertEqual(prop.incertidumbre["size_norm_grip"]["n_atipicos"], 1)
        self.assertEqual(prop.incertidumbre["size_norm_far"]["n_atipicos"], 1)
        self.assertEqual(prop.procedencia["base_agarre_deg"], 75)

    def test_agarre_rechaza_pocas_capturas(self):
        agarre, lejos = self._capturas_validas()
        with self.assertRaises(ErrorCalibracion):
            calcular_agarre(agarre[:4], lejos, min_capturas_por_posicion=5)
        with self.assertRaises(ErrorCalibracion):
            calcular_agarre(agarre, lejos[:4], min_capturas_por_posicion=5)

    def test_agarre_rechaza_dispersion_excesiva(self):
        agarre = [
            {"cx_norm": 0.20, "size_norm": 0.30, "base_deg": 75},
            {"cx_norm": 0.35, "size_norm": 0.30, "base_deg": 75},
            {"cx_norm": 0.50, "size_norm": 0.30, "base_deg": 75},
            {"cx_norm": 0.65, "size_norm": 0.30, "base_deg": 75},
            {"cx_norm": 0.80, "size_norm": 0.30, "base_deg": 75},
        ]
        lejos = [{"cx_norm": 0.5, "size_norm": 0.12} for _ in range(5)]
        with self.assertRaises(ErrorCalibracion):
            calcular_agarre(agarre, lejos, min_capturas_por_posicion=5, max_dispersion_x=0.05)

    def test_agarre_rechaza_far_mayor_o_igual_a_grip(self):
        agarre = [{"cx_norm": 0.5, "size_norm": 0.15, "base_deg": 75} for _ in range(5)]
        lejos = [{"cx_norm": 0.5, "size_norm": 0.25} for _ in range(5)]
        with self.assertRaises(ErrorCalibracion):
            calcular_agarre(agarre, lejos, min_capturas_por_posicion=5)

    def test_agarre_rechaza_base_distinta_de_75(self):
        agarre = [{"cx_norm": 0.5, "size_norm": 0.30, "base_deg": 35} for _ in range(5)]
        lejos = [{"cx_norm": 0.5, "size_norm": 0.12} for _ in range(5)]
        with self.assertRaises(ErrorCalibracion):
            calcular_agarre(agarre, lejos, min_capturas_por_posicion=5)


class CalculoLatenciaArucoTest(unittest.TestCase):
    def test_id_reloj_aruco_ciclico(self):
        self.assertEqual(id_reloj_aruco(0.0, periodo_ms=100, modulo=50), 0)
        self.assertEqual(id_reloj_aruco(150.0, periodo_ms=100, modulo=50), 1)
        self.assertEqual(id_reloj_aruco(4999.0, periodo_ms=100, modulo=50), 49)
        self.assertEqual(id_reloj_aruco(5000.0, periodo_ms=100, modulo=50), 0)

    def test_latencia_descarta_repetidos_y_desfases_y_cruza_ciclo(self):
        # Latencia real sintética: ~140 ms (entre 135 y 145 ms), cruzando el borde ID 48->49->0->1...
        periodo = 100.0
        modulo = 50
        observaciones = []
        fid = 1
        jitters = [0, 2, -2, 4, -4, 1, -1, 3, -3, 5, -5, 2, -2, 0]
        for idx, jitter in enumerate(jitters):
            slot = 46 + idx  # cruza 49 -> 50 (ID 0) -> 51 (ID 1)...
            t_disp = slot * periodo
            mid = slot % modulo
            t_rx = t_disp + 140.0 + jitter
            observaciones.append({"t_recepcion_ms": t_rx, "marker_id": mid, "frame_id": fid})
            # Cuadro repetido con mismo frame_id
            observaciones.append({"t_recepcion_ms": t_rx + 5.0, "marker_id": mid, "frame_id": fid})
            # Cuadro repetido del mismo marcador 30 ms después (misma ranura)
            fid += 1
            observaciones.append({"t_recepcion_ms": t_rx + 30.0, "marker_id": mid, "frame_id": fid})
            fid += 1

        # Inyectar un desfase de ciclo (ID adelantado respecto al reloj -> latencia ~4900 ms)
        observaciones.append({"t_recepcion_ms": 6200.0, "marker_id": 13, "frame_id": fid})
        fid += 1
        # Inyectar un atípico aislado (latencia de 900 ms dentro de medio ciclo)
        observaciones.append({"t_recepcion_ms": 7000.0, "marker_id": 11, "frame_id": fid})

        prop = calcular_latencia_aruco(
            observaciones, periodo_ms=periodo, modulo=modulo, t_inicio_ms=0.0, min_cuadros=10
        )
        self.assertAlmostEqual(prop.mediana_ms, 140.0, delta=2.0)
        self.assertAlmostEqual(prop.p95_ms, 144.35, delta=1.5)
        self.assertEqual(prop.camera_latency_ms, math.ceil(prop.p95_ms))
        self.assertEqual(prop.n_cuadros, len(jitters))
        self.assertEqual(prop.n_repetidos_descartados, len(jitters) * 2)
        self.assertEqual(prop.n_desfases_descartados, 1)
        self.assertEqual(prop.n_atipicos_descartados, 1)

    def test_latencia_rechaza_pocos_cuadros(self):
        obs = [
            {"t_recepcion_ms": i * 100.0 + 120.0, "marker_id": i, "frame_id": i}
            for i in range(5)
        ]
        with self.assertRaises(ErrorCalibracion):
            calcular_latencia_aruco(obs, min_cuadros=10)

    def test_latencia_rechaza_dispersion_alta(self):
        # Latencias alternando entre 50 y 650 ms
        obs = []
        for i in range(12):
            lat = 50.0 if i % 2 == 0 else 650.0
            obs.append(
                {
                    "t_recepcion_ms": i * 1000.0 + lat,
                    "t_despliegue_ms": i * 1000.0,
                    "marker_id": i % 50,
                    "frame_id": i + 1,
                }
            )
        with self.assertRaises(ErrorCalibracion):
            calcular_latencia_aruco(obs, min_cuadros=10, max_dispersion_ms=200.0)


class CalculoReposoVisualTest(unittest.TestCase):
    def test_reposo_visual_formula_exacta_k_por_percentil(self):
        # Construimos 21 muestras -> 20 deltas exactamente [0.001, 0.002, ..., 0.020] / 2
        # (cada delta = 0.0005 * i, con P95 = 0.009525 -> 2.0 * P95 = 0.01905)
        muestras = [{"ex": 0.0, "size_norm": 0.25, "frame_id": 0}]
        ex_actual = 0.0
        signo = 1.0
        for i in range(1, 21):
            paso = 0.0005 * i
            ex_actual += signo * paso
            signo *= -1.0
            muestras.append({"ex": ex_actual, "size_norm": 0.25, "frame_id": i})
            # Insertar un frame duplicado que debe ser ignorado
            if i == 5:
                muestras.append({"ex": ex_actual, "size_norm": 0.25, "frame_id": i})

        prop = calcular_reposo_visual(muestras, min_pares=20, percentil_ruido=95.0, factor_k=2.0)
        esperado_p95 = percentil([0.0005 * i for i in range(1, 21)], 95.0)
        self.assertAlmostEqual(prop.valor_percentil, esperado_p95, places=6)
        self.assertAlmostEqual(prop.rest_epsilon, round(2.0 * esperado_p95, 5), places=5)
        self.assertEqual(prop.n_pares, 20)
        self.assertEqual(prop.incertidumbre["n_repetidos_descartados"], 1)

    def test_reposo_visual_rechaza_video_congelado(self):
        muestras = [{"ex": 0.1, "size_norm": 0.25, "frame_id": i} for i in range(25)]
        with self.assertRaises(ErrorCalibracion):
            calcular_reposo_visual(muestras, min_pares=20)

    def test_reposo_visual_rechaza_ruido_excesivo(self):
        muestras = [
            {"ex": (0.25 if i % 2 == 0 else -0.25), "size_norm": 0.25, "frame_id": i}
            for i in range(25)
        ]
        with self.assertRaises(ErrorCalibracion):
            calcular_reposo_visual(muestras, min_pares=20, max_rest_epsilon=0.15)


class CalculoAsentamientoTest(unittest.TestCase):
    def _hacer_pulso(self, pulso_id: int, tiempo_reposo_ms: float, latencia_ms: float = 0.0):
        # Fin de pulso en t=1000 ms; el objeto se mueve hasta t_fin + latencia + tiempo_reposo
        # y luego queda quieto con ruido < 0.002 (< rest_epsilon=0.01)
        t_fin = 1000.0
        t_quieto = t_fin + latencia_ms + tiempo_reposo_ms
        cuadros = []
        ex = 0.30
        for step in range(0, 45):
            t_ms = t_fin + step * 20.0
            if t_ms <= t_quieto:
                ex -= 0.025  # movimiento claro > 0.01
            else:
                ex += 0.001 if step % 2 == 0 else -0.001  # ruido en reposo
            cuadros.append({"t_ms": t_ms, "ex": round(ex, 5), "size_norm": 0.22, "frame_id": step})
        return {"pulso_id": pulso_id, "t_fin_pulso_ms": t_fin, "cuadros": cuadros}

    def test_asentamiento_recupera_percentil_y_descuenta_latencia(self):
        tiempos_reales = [180.0, 200.0, 200.0, 220.0, 240.0, 200.0]
        latencia = 100.0
        pulsos = [self._hacer_pulso(i + 1, t, latencia_ms=latencia) for i, t in enumerate(tiempos_reales)]
        # Agregar un pulso atípico de 700 ms (pero con pocos cuadros después, o tiempo mucho mayor)
        pulsos.append(self._hacer_pulso(99, 600.0, latencia_ms=latencia))

        prop = calcular_asentamiento(
            pulsos,
            rest_epsilon=0.01,
            camera_latency_ms=latencia,
            min_pulsos=5,
            percentil_objetivo=90.0,
        )
        self.assertEqual(prop.n_atipicos_descartados, 1)
        self.assertEqual(prop.n_asentados, 6)
        self.assertAlmostEqual(prop.mediana_ms, 200.0, delta=1.0)
        self.assertEqual(prop.settle_ms, math.ceil(percentil(tiempos_reales, 90.0)))

    def test_asentamiento_rechaza_pocos_pulsos_asentados(self):
        pulsos = [self._hacer_pulso(i + 1, 200.0) for i in range(3)]
        with self.assertRaises(ErrorCalibracion):
            calcular_asentamiento(pulsos, rest_epsilon=0.01, min_pulsos=5)

    def test_asentamiento_rechaza_dispersion_alta(self):
        tiempos = [60.0, 100.0, 450.0, 500.0, 550.0, 120.0]
        pulsos = [self._hacer_pulso(i + 1, t) for i, t in enumerate(tiempos)]
        with self.assertRaises(ErrorCalibracion):
            calcular_asentamiento(
                pulsos, rest_epsilon=0.01, min_pulsos=5, max_dispersion_ms=100.0
            )


if __name__ == "__main__":
    unittest.main()
