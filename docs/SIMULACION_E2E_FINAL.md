# Simulación E2E con parámetros reales y revisión de heurística y lógica difusa (módulo M15)

**Fecha:** 03/12/2026 · **Rama:** `feat/fase-15-simulacion-e2e` (base `origin/feat/fase-09-integracion`, commit `e5cd282`).

> [!WARNING]
> **Simulado ≠ físico.** Todo resultado de este documento corresponde a **evidencia de simulación y fixtures sintéticos**. Ningún escenario simulado predice el comportamiento físico del robot real, la óptica real de la ESP32-CAM ni el rendimiento de la CNN. **P0** (rueda que gira al encender) y las calibraciones físicas de agarre/HFOV/settle siguen pendientes.

---

## 1. Método

### 1.1 Campaña determinista E2E (`simulation/campaign.py` + `scripts/campana_simulacion.py`)

Se diseñó una matriz reproducible de **126 corridas** con semillas fijas (`0`, `1`, `2`) sobre reloj simulado (`SimClock`), conectando el stack real de decisión:
- `ai.heuristics.HeuristicMachine` (M4) envuelto con `control.arm_sequence.ArmSequencer` (M10: base 35° en detección, 75° en agarre).
- `ai.fuzzy.FuzzyController` (M3: inferencia Mamdani mín/máx + centroide continuo).
- `ai.percept.PerceptBuilder` (M4) y `app.motion_policy` (M10: sin patrones laterales en automático, zona muerta angular `5,5° + 2,0°` de histéresis proyectada con el HFOV simulado de `60°`).
- **Tabla de pulsos medida** (`calibration/pulse_table.json`, `source="measured"`, `2026-12-03`): adelante 50/100/200/350 ms ≈ 2,1/6,3/13,5/23,6 cm; atrás ≈ 1,3/4,8/12,5/22,4 cm; giros 50/100/200/380 ms ≈ 9–10°/22,5°/45°/90°.
- **Modelo no lineal declarado (`NonlinearWorld`):**
  - Curvatura suave entre vértices medidos (amplitud `6 %`: penalización de arranque en pulsos cortos, respuesta suave en medios; `1,0` exacto en los puntos medidos y **sin extrapolación** fuera del rango medido).
  - Holgura mecánica (backlash) al invertir sentido: `1,2°` en giro (`girar_izquierda ↔ girar_derecha`) y `0,4 cm` en traslación (`adelante ↔ atras`).
  - Deriva parásita declarada en avance/atrás (`σ_lateral = 0,15 cm`, `σ_angular = 0,35°`) y ruido relativo `5 %` adicional al `std` medido de la tabla.
- **Retroalimentación visual equivalente al `AutonomyRunner` real:** asentamiento + latencia + reposo visual en dos fotogramas consecutivos (`rest_epsilon = 0,005`), detección de `sin_efecto`/`sobrepaso`/`objetivo_perdido`/`video_congelado`, presupuestos por etapa y gancho `on_not_executed`.
- **Verificación independiente de invariantes en cada paso:** I1 (frescura/ámbito), I2 (no doble actuación sin resultado), I3 (cierre de garra solo con forma confirmada, ROI y alineación), I4 (presupuesto de reconocimiento), I5 (`ABORT` terminal), I6 (sin reanudación tras cambio de ámbito), I7 (topes y presupuestos), I8 (destino solo por forma), y M10 (0 laterales, base en 35°/75°, nunca cierre ≤ 35° en automático).

**Qué NO simula:** física real de ruedas Mecanum, fricción del suelo, caída de batería, colisiones, oclusiones (brazo/figura), óptica/HFOV real de la ESP32-CAM, red Wi-Fi, firmware real del ESP32, detector HSV real, CNN real (`SimulatedShapeSource` es un doble de prueba sin confianzas) ni agarre/depósito mecánico físico.

### 1.2 Demo reproducible de extremo a extremo (`scripts/demo_simulacion.py`)

Ejecuta `Application(simulation=True)` de arriba abajo (sin robot, sin cámara física, sin red, sin tocar `dataset/` ni archivos `*.local.json`):
- Arranque headless con `tick()` cada 50 ms y cambio a modo `automatico`.
- Armado simulado en `simulacion` con confirmación explícita (`Dispatcher` + `Controller` + `AutonomyRunner` + `WorldCoupledSimulator` + `LiveSimWorld`).
- Ciclo completo con figura roja (`cubo rojo`, semilla 0), generando capturas PNG por etapa (cámara simulada + vista cenital 2D + telemetría), registro legible (`registro.txt`) y resumen (`resumen.json`).
- Segunda sesión simulada interrumpida con `emergency_stop()` para verificar STOP GLOBAL (Runner terminal, sesión desarmada, STOP reflejado en el mundo).

---

## 2. Tablas de resultados de la campaña

Evidencia completa en [`evidencias/fase15_M15/campana_base.md`](../evidencias/fase15_M15/campana_base.md) y [`evidencias/fase15_M15/campana_base.json`](../evidencias/fase15_M15/campana_base.json).

### 2.1 Resumen global (antes / después — sin cambios en `ai/heuristics.py` ni `ai/fuzzy*`)

| Métrica | Campaña base (M15) | Post-corrección |
|---|---:|---:|
| Corridas totales | 126 | N/A (sin defectos en `ai/`) |
| Corridas completables | 114 | — |
| Ciclos completos y entregados en estación correcta | **83 / 114 (72,8 %)** | — |
| Ciclos completos cuando el marcador de destino queda en FOV | **83 / 83 (100,0 %)** | — |
| Casos de aborto seguro esperado (`forma_incierta`, `perdida_permanente`) | **12 / 12 (100,0 %)** | — |
| **Violaciones de invariantes (I1–I8 + M10)** | **0** | — |
| Pulsos laterales emitidos en automático | **0** | — |
| Casos con oscilación (≥ 2 cambios de signo de `ex`, todos amortiguados) | 12 | — |
| Eventos de `sobrepaso` (incluye cruces benignos a zona muerta) | 253 | — |
| Eventos de realineación (`APROXIMAR → ALINEAR`) | 31 | — |
| Promedio pulsos / giros (completados) | 14,69 / 3,10 | — |
| Tiempo simulado medio (completados) | 18,35 s | — |

### 2.2 Resultados por grupo

| Grupo | Corridas | Completados OK | Resultado seguro | Pulsos med. | Giros med. | Tiempo sim. (s) | Oscilaciones | Sobrepasos | Realineaciones | Violaciones |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_formas_colores` | 18 | 12/18 (67 %) | 12/18 | 11,0 | 2,0 | 36,1 | 0 | 30 | 0 | 0 |
| `B_distancias_angulos` | 30 | 19/30 (63 %) | 19/30 | 11,3 | 2,6 | 38,3 | 6 | 63 | 9 | 0 |
| `C_distractores` | 12 | 8/12 (67 %) | 8/12 | 11,0 | 2,0 | 36,1 | 0 | 20 | 0 | 0 |
| `D1_perdida_temporal_breve` | 9 | 8/9 (89 %) | 8/9 | 14,4 | 3,9 | 24,5 | 3 | 25 | 6 | 0 |
| `D2_perdida_temporal_media` | 9 | 8/9 (89 %) | 8/9 | 14,4 | 3,9 | 24,5 | 3 | 25 | 6 | 0 |
| `D3_perdida_permanente` | 6 | N/A (aborto esp.) | **6/6** | 2,0 | 1,0 | 9,9 | 0 | 6 | 0 | 0 |
| `E_forma_incierta` | 6 | N/A (aborto esp.) | **6/6** | 0,0 | 0,0 | 5,1 | 0 | 0 | 0 | 0 |
| `F_ruido_1.5px` | 9 | 7/9 (78 %) | 7/9 | 12,9 | 2,7 | 30,8 | 0 | 21 | 2 | 0 |
| `F_ruido_3.0px` | 9 | 7/9 (78 %) | 7/9 | 13,1 | 2,9 | 32,7 | 0 | 21 | 3 | 0 |
| `G_latencia_2_drop_10` | 9 | 7/9 (78 %) | 7/9 | 13,1 | 2,9 | 30,5 | 0 | 21 | 3 | 0 |
| `G_latencia_4_drop_20` | 9 | 7/9 (78 %) | 7/9 | 13,0 | 2,7 | 30,6 | 0 | 21 | 2 | 0 |

### 2.3 Tabla de causas

| Causa | Conteo | Interpretación |
|---|---:|---|
| `ciclo_completo_ok` | 83 | Ciclo completo y entrega en la estación correspondiente a la forma (100 % de los casos con marcador visible tras recoger). |
| `transportar:tiempo_de_etapa_agotado` | 31 | En el **100 % (31/31)** de estos casos, tras girar hacia la figura en un extremo, el marcador de la estación en el extremo opuesto salió del HFOV simulado de 60° (`marcador_destino_no_visible`). El contrato v1 prohíbe el barrido a ciegas (`docs/HEURISTICA_Y_SIMULACION.md` §4.3). |
| `buscar:busqueda_agotada` | 6 | Aborto seguro esperado en `D3_perdida_permanente` (6/6). |
| `reconocer:heuristica:reconocimiento_abandonado: incierta_estable (I4)` | 6 | Aborto seguro esperado en `E_forma_incierta` (6/6), sin recoger. |

---

## 3. Hallazgos y decisión de Etapa 2

1. **Cero defectos reproducibles en `ai/heuristics.py` y `ai/fuzzy*.py`:**
   - Verificación directa sobre los 31 casos no completados: en **31/31** el marcador de destino no estaba presente en `Percept.markers` al entrar en `TRANSPORTAR` (`marcador_visible=0`).
   - Experimento de control geométrico: al alejar las estaciones a `stations_x = 180 cm` (sin cambiar una sola línea de `ai/`), **25/31** completaron el ciclo inmediatamente con 0 violaciones; los 6 restantes (`±20°`) seguían fuera del cono de ±30°.
   - **18/18** corridas de pérdida temporal (breve y media) recuperaron el objetivo en `APROXIMAR` sin bucles ni abortos.
   - **12/12** corridas con distractores (mismo color y distinto color) rechazaron el distractor (lista negra) y seleccionaron la figura real.
   - **18/18** corridas de ruido alto (1,5 y 3,0 px) y **18/18** de latencia/pérdidas (hasta 4 frames y 20 % drop) no produjeron ningún fallo de percepción, control ni estabilidad.
   - Las 12 oscilaciones detectadas (`sign_changes` entre 2 y 3) se amortiguaron todas gracias a la anti-oscilación y a la zona muerta angular de M10 (`5,5° + 2,0°`); ninguna produjo bucle ni aborto.
2. **Decisión (principio de Etapa 2):** siguiendo estrictamente la regla *«Si la campaña no muestra defectos, no cambies nada y dilo: no mejoramos por mejorar»*, **no se modificó `ai/heuristics.py`, `ai/fuzzy.py`, `ai/fuzzy_rules.py` ni `control/autonomy.py`**.
3. **Observación registrada (no defecto de código, sino compromiso de geometría/contrato v1):**
   - Mientras el contrato v1 no admita un perfil `busqueda` sin `track_id`/`marker_id` (propuesta v2 en `docs/HEURISTICA_Y_SIMULACION.md` §8), la disposición de la pista de demostración debe asegurar que las tres estaciones ArUco permanezcan dentro del campo visual tras orientarse hacia la figura.
   - En giros con `|ex| ≈ 0,4–0,65` y la tabla medida (`≈ 0,23 °/ms`), los pulsos de `78–117 ms` pueden cruzar ligeramente el eje (un giro correctivo adicional). Como siempre convergen y no causan fallos en simulación, no se retocan las funciones de pertenencia sin mediciones físicas en lazo cerrado.

---

## 4. Demo reproducible

Comando único (desde la raíz del repositorio, sin robot ni red):

```powershell
.venv\Scripts\python.exe scripts\demo_simulacion.py
```

Evidencias generadas en [`evidencias/fase15_M15/demo/`](../evidencias/fase15_M15/demo/):
- `etapa_01_buscar.png` … `etapa_08_completado.png` (capturas por etapa con cámara simulada + vista cenital 2D + telemetría).
- `registro.txt` (traza legible de etapas, pulsos, servos y verificación de STOP).
- `resumen.json` (resultado estructurado: `estado: "completado"`, `entregas: {"1": "Cubos"}`, `duracion_s: 13.95`, `verificacion_stop.ok: true`).

---

## 5. Niveles de evidencia

| Entregable / Afirmación | Nivel de evidencia |
|---|---|
| `simulation/campaign.py`, `scripts/campana_simulacion.py` (126 corridas, tabla medida + modelo no lineal) | **implementado · probado en simulación** |
| Invariantes I1–I8 + M10 (0 violaciones, 0 pulsos laterales en 126 corridas) | **probado en simulación** |
| Revisión de `ai/heuristics.py` y `ai/fuzzy*.py` (sin cambios necesarios) | **revisado por código · probado en simulación** |
| `scripts/demo_simulacion.py` (arranque, armado simulado, ciclo rojo completo, PNG por etapa, parada y STOP) | **implementado · probado en simulación** |
| `tests/test_m15_campana.py` (9 pruebas unitarias e integración en simulación) | **probado con fixtures / simulación** |
| `docs/INFORME_CODIGO_NO_USADO.md` (análisis estático + `git grep`, solo lectura) | **revisado por código** |
| Comportamiento en hardware real (giros, avance/atrás, garra, base, HFOV, CNN, STOP/Wi-Fi) | **pendiente de prueba física** |

---

## 6. Limitaciones y qué debe medirse en el robot real

1. **P0 (rueda que gira al encender):** abierto y sin diagnosticar; bloquea autonomía en hardware real.
2. **Campo de visión real (`motion_policy.camera_hfov_deg`):** en simulación se usa `60°` ficticio; sin medirlo en la ESP32-CAM real, la zona muerta angular de `5,5°` permanece inactiva en modo real.
3. **Geometría de agarre y depósito:** `x_target`, `grip_roi`, `size_norm_grip`, `size_norm_far`, `marker_size_norm_deposit` y `marker_size_norm_far` siguen sin calibrar físicamente (ver `docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`).
4. **Retroalimentación visual real:** `settle_ms`, `camera_latency_ms` y `rest_epsilon` deben medirse sobre video real.
5. **Agarre y depósito físicos:** cerrar la garra a 45°/48°/47° no confirma sujeción física; la verificación en `VERIFICAR` es visual sin movimiento y no prueba el depósito mecánico.
6. **Visibilidad de estaciones en `TRANSPORTAR`:** en demostración física, colocar las estaciones ArUco dentro del campo visual desde la zona de recogida (o aprobar contrato v2 con barrido angular controlado).
7. **Suite de pruebas (verificada en M15):**
   - Base (`e5cd282`, antes de M15): `1138` ejecutadas, `1120` aprobadas, `18` omitidas (TensorFlow ausente en `.venv`), `0` fallos, `0` errores, `415,98 s` (`success: true`).
   - Final (tras M15, con `tests/test_m15_campana.py`): **`1147` ejecutadas, `1129` aprobadas, `18` omitidas, `0` fallos, `0` errores, `410,03 s` (`success: true`)**. Evidencia en [`evidencias/fase15_M15/suite_final/unittest_summary.json`](../evidencias/fase15_M15/suite_final/unittest_summary.json). Ninguna prueba inestable conocida (`test_window_close_stops_runner`, `test_original_survives_perception_failure_and_expires`) requirió repetición.
