# Campaña de simulación E2E — base

> **Nivel de evidencia:** SIMULACIÓN únicamente (generado 2026-12-03T21:01:19-06:00). Tabla de pulsos `measured` (2026-12-03). **No es evidencia física** ni valida hardware real, cámara real ni CNN.

## Qué simula y qué NO simula

- **Sí simula:** `HeuristicMachine` (M4) + `ArmSequencer` (M10) + `FuzzyController` (M3, Mamdani + centroide) + `PerceptBuilder` + `motion_policy` (sin laterales, zona muerta angular 5,5° + 2° con HFOV simulado 60°); tabla medida `calibration/pulse_table.json` con modelo no lineal declarado (amplitud de inercia 6%, holgura giro 1.2°, holgura lineal 0.4 cm, deriva lateral σ=0.15 cm, deriva angular σ=0.35°, ruido relativo 5%); cámara pinhole ficticia 320×240 con jitter/latencia/pérdidas.
- **NO simula:** física real de ruedas Mecanum, fricción del piso, batería, colisiones, oclusiones, óptica/HFOV real de ESP32-CAM, red Wi-Fi, firmware real del ESP32, detector HSV real, CNN real ni agarre/depósito mecánico físico.

## Resumen global

| Métrica | Valor |
|---|---:|
| Corridas totales | 126 |
| Corridas completables | 114 |
| Ciclos completos y entregados en estación correcta | 83 / 114 (72.8%) |
| Casos de aborto seguro esperado (forma incierta / pérdida perm.) | 12 / 12 |
| **Violaciones de invariantes (I1–I8 + M10)** | **0** |
| Pulsos laterales emitidos en automático | 0 |
| Casos con oscilación (≥2 cambios de signo de `ex`) | 12 |
| Eventos de sobreimpulso (`sobrepaso`) | 253 |
| Eventos de realineación (APROXIMAR→ALINEAR) | 31 |
| Promedio pulsos / giros (completados) | 14.69 / 3.1 |
| Tiempo simulado medio (completados) | 18.35 s |

## Resultados por grupo

| Grupo | Corridas | Completados OK | Resultado seguro | Pulsos med. | Giros med. | Tiempo sim. (s) | Oscilaciones | Sobrepasos | Realineaciones | Violaciones |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_formas_colores` | 18 | 12/18 (67%) | 12/18 | 11.0 | 2.0 | 36.1 | 0 | 30 | 0 | 0 |
| `B_distancias_angulos` | 30 | 19/30 (63%) | 19/30 | 11.3 | 2.6 | 38.3 | 6 | 63 | 9 | 0 |
| `C_distractores` | 12 | 8/12 (67%) | 8/12 | 11.0 | 2.0 | 36.1 | 0 | 20 | 0 | 0 |
| `D1_perdida_temporal_breve` | 9 | 8/9 (89%) | 8/9 | 14.4 | 3.9 | 24.5 | 3 | 25 | 6 | 0 |
| `D2_perdida_temporal_media` | 9 | 8/9 (89%) | 8/9 | 14.4 | 3.9 | 24.5 | 3 | 25 | 6 | 0 |
| `D3_perdida_permanente` | 6 | N/A (aborto esp.) | 6/6 | 2.0 | 1.0 | 9.9 | 0 | 6 | 0 | 0 |
| `E_forma_incierta` | 6 | N/A (aborto esp.) | 6/6 | 0.0 | 0.0 | 5.1 | 0 | 0 | 0 | 0 |
| `F_ruido_1.5px` | 9 | 7/9 (78%) | 7/9 | 12.9 | 2.7 | 30.8 | 0 | 21 | 2 | 0 |
| `F_ruido_3.0px` | 9 | 7/9 (78%) | 7/9 | 13.1 | 2.9 | 32.7 | 0 | 21 | 3 | 0 |
| `G_latencia_2_drop_10` | 9 | 7/9 (78%) | 7/9 | 13.1 | 2.9 | 30.5 | 0 | 21 | 3 | 0 |
| `G_latencia_4_drop_20` | 9 | 7/9 (78%) | 7/9 | 13.0 | 2.7 | 30.6 | 0 | 21 | 2 | 0 |

## Tabla de causas

| Causa | Conteo |
|---|---:|
| `ciclo_completo_ok` | 83 |
| `transportar:tiempo_de_etapa_agotado` | 31 |
| `buscar:busqueda_agotada` | 6 |
| `reconocer:heuristica:reconocimiento_abandonado: incierta_estable (I4)` | 6 |

## Detalle de corridas no completadas o con incidencias

| Caso | Grupo | Dist (cm) | Áng (°) | Etapa fallo | Motivo | Pulsos | Giros | Osc | Violaciones |
|---|---|---:|---:|---|---|---:|---:|---:|---|
| `A_prisma_triangular_rojo_s0` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `A_prisma_triangular_rojo_s1` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `A_prisma_triangular_verde_s0` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `A_prisma_triangular_verde_s1` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `A_prisma_triangular_azul_s0` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `A_prisma_triangular_azul_s1` | `A_formas_colores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `B_d28_a-20_cubo_s0` | `B_distancias_angulos` | 28 | -20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 4 | 2 | no | 0 |
| `B_d28_a-20_cubo_s1` | `B_distancias_angulos` | 28 | -20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 2 | no | 0 |
| `B_d28_a+20_cilindro_s0` | `B_distancias_angulos` | 28 | +20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 6 | 3 | no | 0 |
| `B_d45_a-10_cubo_s0` | `B_distancias_angulos` | 45 | -10 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 6 | 1 | no | 0 |
| `B_d45_a-10_cubo_s1` | `B_distancias_angulos` | 45 | -10 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `B_d45_a+10_prisma_triangular_s0` | `B_distancias_angulos` | 45 | +10 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `B_d45_a+10_prisma_triangular_s1` | `B_distancias_angulos` | 45 | +10 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `B_d65_a-20_cilindro_s0` | `B_distancias_angulos` | 65 | -20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 10 | 4 | sí | 0 |
| `B_d65_a-20_cilindro_s1` | `B_distancias_angulos` | 65 | -20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 10 | 4 | sí | 0 |
| `B_d65_a+20_prisma_triangular_s0` | `B_distancias_angulos` | 65 | +20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 10 | 4 | sí | 0 |
| `B_d65_a+20_prisma_triangular_s1` | `B_distancias_angulos` | 65 | +20 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 9 | 3 | sí | 0 |
| `C_distractor_mismo_color_prisma_triangular_s0` | `C_distractores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `C_distractor_mismo_color_prisma_triangular_s1` | `C_distractores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `C_distractor_otro_color_prisma_triangular_s0` | `C_distractores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `C_distractor_otro_color_prisma_triangular_s1` | `C_distractores` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `D1_perdida_breve_prisma_triangular_s0` | `D1_perdida_temporal_breve` | 45 | +6 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 7 | 3 | no | 0 |
| `D2_perdida_media_prisma_triangular_s0` | `D2_perdida_temporal_media` | 45 | +6 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 7 | 3 | no | 0 |
| `F_ruido_1.5px_prisma_triangular_s0` | `F_ruido_1.5px` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `F_ruido_1.5px_prisma_triangular_s1` | `F_ruido_1.5px` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `F_ruido_3.0px_prisma_triangular_s0` | `F_ruido_3.0px` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `F_ruido_3.0px_prisma_triangular_s1` | `F_ruido_3.0px` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `G_lat2_drop10_prisma_triangular_s0` | `G_latencia_2_drop_10` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `G_lat2_drop10_prisma_triangular_s1` | `G_latencia_2_drop_10` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `G_lat4_drop20_prisma_triangular_s0` | `G_latencia_4_drop_20` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
| `G_lat4_drop20_prisma_triangular_s1` | `G_latencia_4_drop_20` | 45 | +8 | `transportar` | `heuristica:tiempo_de_etapa_agotado: transportar` | 5 | 1 | no | 0 |
