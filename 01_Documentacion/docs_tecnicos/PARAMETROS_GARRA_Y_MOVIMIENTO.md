# Parámetros físicos de garra y brazo, movimiento fino y zona muerta de giro (M10)

**Rama:** `feat/fase-12-parametros` (creada desde `f5c2d54` e integrada con `origin/feat/fase-09-integracion` en `bb2db2d`).  
**Estado global:** implementado, revisado por código, probado con fixtures y probado en simulación. **Nada de M10 está probado físicamente** sobre el robot real ni validado definitivamente.

> [!WARNING]
> **Límites de evidencia:** los valores físicos del 03/12/2026 fueron medidos por la operadora y son el insumo de diseño, **no** validación física en lazo cerrado. Un ángulo solicitado nunca es una posición medida, el tiempo de asentamiento es evidencia de tiempo (no de posición) y cerrar la garra nunca confirma agarre. **P0** (rueda que gira al encender) sigue abierto.

---

## 1. Datos físicos de partida (operadora, 03/12/2026)

Fuente versionada: [`calibration/medidas_fisicas.json`](../calibration/medidas_fisicas.json) y [`calibration/pulse_table.json`](../calibration/pulse_table.json).

- **Garra (GPIO21):** firmware `35°–60°`; `60°` = abierta/HOME; `35°` = cierre total (nunca sobre una pieza en automático). Ángulos de cierre ordenados a mano por figura: **cubo 45°**, **cilindro 48°**, **prisma triangular 47°**.
- **Base (GPIO18):** firmware `35°–115°`; **75°** = centro / posición planeada de agarre; **35°** = extremo derecho (la garra sale de la vista de la cámara ⇒ posición de detección); **90°** = tope mecánico izquierdo (más allá la garra queda en diagonal frente a la cámara e inútil).
- **Geometría del brazo (base a 75°):** punta de la garra a **10 cm de la cámara** y a **16 cm de las ruedas delanteras**.
- **Giros medidos:** `girar_izquierda` 50 ms = `9,0°` (`std = 0,451°`), `girar_derecha` 50 ms = `10,0°` (`std = 0,557°`); 100 ms = `22,5°`; 200 ms = `45,0°` (cota inferior: «se pasa un poco»); 350 ms sin cifra («falta un poco»); 380 ms = `90,0°` (`≈ 0,237 °/ms`). Paso fino mínimo `≈ 9–10°`.
- **Laterales medidos (350 ms):** `izquierda` `8,17 cm` lateral con `7,5 cm` de avance (diagonal); `derecha` `11,0 cm` lateral con `≈ 5 cm` de retroceso en la rueda trasera derecha y giro parásito. Asimétricos y no fiables para alineación fina.

---

## 2. Diagnóstico previo sobre la base `f5c2d54`

Verificado por inspección de código antes de editar:

1. **Límites de base y garra:** `app/config.py:21` definía `BASE_FIRMWARE_MAX = 115` y `:54` la garra `{35, 60, home 60, closed 35}`. En `app/config.py:185-191`, un `servos.base.max > 90` personalizado solo emitía aviso; `control/command_dispatcher.py:423-425` y `control/autonomy.py:185-189` aplicaban el `max` de configuración sin imponer un techo lógico en Python de `90°`.
2. **Ángulos por figura y posiciones de base:** los ángulos de cierre por figura **ya existían** como `heuristic.grip_contact_deg` (cargados por defecto desde `calibration/medidas_fisicas.json` vía `with_physical_defaults` y aplicados en `ai/heuristics.py:1093-1108`). **No existían** posiciones de base para detección/agarre ni ninguna secuencia de base (la heurística nunca ordena la base).
3. **«Cierre provisional 35°»:** aparecía en el botón manual de `ui/tabs/manual.py:206` y en el campo de `ui/tabs/configuracion.py:212`. En simulación, `grip_plan.cerrar = 38` era un ejemplo en `app/autonomy_integration.py:55`.
4. **Laterales en autonomía:** los perfiles por defecto de `ai/heuristics.py:126-135` incluían `izquierda`/`derecha`, `ai/fuzzy_rules.py:153-158` tenía reglas `lateral_*` y el perfil `final` (`:96`) usaba laterales sin giros.

---

## 3. Implementación (cambios exactos y decisiones)

No se modificaron `ai/`, `training/`, `models/`, el firmware ni `dataset/`.

### 3.1 Límites lógicos en Python y sección `arm` (`app/config.py`, despachador, Runner y UI)

- **Rangos lógicos en Python:** `BASE_LOGICAL_RANGE = (35, 90)` y `GRIPPER_LOGICAL_RANGE = (35, 60)`.
- **Funciones únicas de comprobación:**
  - `servo_limits(c, name)`: devuelve la intersección `(max(spec["min"], low), min(spec["max"], high))`. Un `servos.base.max > 90` personalizado se conserva en el archivo (sin sobrescribirlo ni romper cargas existentes), pero **nunca amplía el rango efectivo**.
  - `check_servo_target(c, name, degree)`: rechaza con `ValueError` y mensaje claro cualquier objetivo fuera de `35–90°` (base) o `35–60°` (garra), o fuera de los límites configurados más estrictos; **nunca recorta en silencio**.
- **Consumidores:** `control/command_dispatcher.py` (todas las órdenes, manuales o autónomas), `control/autonomy.py::RunnerSettings.from_configs` y `ui/tabs/manual.py` (campos, spinbox, slider, presets y envío).
- **Sección `arm`:** `{"base_detect_deg": 35, "base_grasp_deg": 75}`, añadida a `defaults()`, `config.example.json`, `calibration/config.compartida.json` y `ui/tabs/configuracion.py`.
- **Migración segura:** `migrate_arm(c)` completa claves ausentes **solo en la copia en memoria** y `load()` registra advertencia (`log.warning`); nunca escribe en disco ni pisa valores personalizados.

### 3.2 Cierre por figura sin clave duplicada y atajos manuales

- No se creó una clave duplicada `grip_close_angle_by_shape`: se reutiliza `heuristic.grip_contact_deg` (cubo `45°`, cilindro `48°`, prisma triangular `47°`) con `grip_squeeze_deg = 0` por defecto.
- En `ui/tabs/manual.py`: botones por figura (**Cubo 45°**, **Cilindro 48°**, **Prisma 47°**), el botón de `35°` pasa a llamarse **Total 35°** (y en `ui/tabs/configuracion.py`: «Garra · cierre total manual, sin pieza (°)»), y en Base se añade el botón **Detección 35°**.

### 3.3 Secuencia del brazo en autonomía (`control/arm_sequence.py`)

`ArmSequencer` envuelve `HeuristicMachine` en `app/application.py` con la misma interfaz `DecidePort` + `NotExecutedListener`, en lógica pura (sin E/S, sin leer reloj, sin tocar `ai/`):

1. **Inicio / detección:** antes de permitir observar a la heurística, activa la base (`ENABLE_SERVO`, el firmware la lleva a HOME `75°`) y la ordena a `arm.base_detect_deg` (`35°`). En ciclos posteriores (`BUSCAR`/`RECONOCER`), vuelve a `35°`.
2. **Transición a agarre:** antes de emitir cualquier `MOVE` con perfil `final` o cualquier orden de `garra` en `RECOGER`, lleva la base a `arm.base_grasp_deg` (`75°`) e informa a la heurística con `on_not_executed(..., "brazo:reposicionando_base", now)` para no perder sincronización ni emitir pulsos dobles.
3. **Asentamiento obligatorio (evidencia de tiempo):** tras el `ACK` de cada orden de base exige un fotograma recibido con `received_at >= ack + settle + SERVO_MARGIN_S + camera_latency_s` (`2°/65 ms + 200 ms`; `800 ms` al activar). Es evidencia de tiempo, **no** de posición medida.
4. **Sin reintentos:** cualquier fallo, rechazo, cancelación o falta de resultado de una orden de base termina en `ABORT` irreversible hasta `reset()`.
5. **Guarda de cierre (defensa en profundidad):** una orden de cierre de garra exige etapa `RECOGER`, forma confirmada (`target_label ∈ SHAPES`), prohíbe `≤ 35°`, exige el ángulo exacto configurado para la forma y, fuera de simulación (`provenance != "simulacion"`), aborta si la forma carece de ángulo configurado.

### 3.4 Política de movimiento fino y zona muerta angular (`app/motion_policy.py`)

- **Sin laterales en modo automático:** `motion_policy.apply()` retira `izquierda` y `derecha` de todos los perfiles de la heurística (`alineacion`, `aproximacion`, `final`, `marcador`) al cargar `autonomy.local.json` o construir la configuración simulada (`app/autonomy_integration.py`). Además, `control/autonomy.py::AutonomyRunner` añade defensa en profundidad abortando con `patron_lateral_prohibido_en_automatico`. Los laterales permanecen disponibles en modo **manual**.
- **Reajuste de tolerancias sin laterales en `final`:** como `final` queda solo con `adelante`, si `grip_ex_tolerance` y `realign_ex` no fueron fijados explícitamente por el usuario, se ajustan respecto al borde del término difuso `centrado` para que un desvío regrese a `ALINEAR` (giros) en lugar de bloquearse.
- **Sección `motion_policy` en `autonomy.local.json`** (opcional en archivos antiguos; completada en memoria en `app/autonomy_config.py`):

| Parámetro | Por defecto | Justificación |
|---|---:|---|
| `dead_zone_deg` | **5,5°** | El paso mínimo medido es `9°` (`girar_izquierda`) y `10°` (`girar_derecha`, `std = 0,56°`). Para evitar ciclos límite con paso `s`, se necesita `d ≥ s/2`; tomando el paso medio mayor más una desviación típica medida: `(10° + 0,56°)/2 = 5,28° → 5,5°` (paso de 0,5°). En simulación reduce los casos con ≥2 cambios de signo de `116/1200` (4°) y `15/1200` (5°) a `3/1200` (0,25 %) con máximo 4 pulsos. |
| `hysteresis_deg` | **2,0°** | `≈ 2 ×` la resolución declarada de medición angular (`1°`); evita entrar y salir de la zona muerta por ruido visual. |
| `camera_hfov_deg` | **`null`** | El campo de visión horizontal de la ESP32-CAM **no está medido**. Mientras sea `null`, la zona muerta angular queda **inactiva** (se registra nota en log) y se conserva `fuzzy.dead_zone` en unidades de `ex` sin inventar ningún valor. |

### 3.5 Simulación de alineación con la tabla medida (evidencia exclusiva de SIMULACIÓN)

Código: [`simulation/alignment.py`](../simulation/alignment.py) y [`scripts/sim_alineacion_zona_muerta.py`](../scripts/sim_alineacion_zona_muerta.py).  
Evidencia: [`evidencias/fase12_parametros/alineacion_zona_muerta.md`](../evidencias/fase12_parametros/alineacion_zona_muerta.md) y [`alineacion_zona_muerta.json`](../evidencias/fase12_parametros/alineacion_zona_muerta.json).

Barrido: tabla `measured` (03/12/2026), 60 ángulos iniciales (`−60°…+60°`, paso `2°`, excluyendo `0°`) × 20 semillas = 1200 corridas por caso, ruido de tabla + 5 % relativo y `0,3 px` de ruido visual, HFOV simulado ficticio `60°`:

| Caso | `enter/exit` (`ex`) | Convergen | Con ≥2 cambios de signo | Máx. cambios | Máx. pulsos | Pulsos medios | Máx. error final (°) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zona muerta 4° | 0,1211 / 0,1820 | 1200/1200 | 116 | 5 | 5 | 2,105 | 5,85 |
| Zona muerta 4,5° | 0,1363 / 0,1973 | 1200/1200 | 50 | 5 | 5 | 1,975 | 5,85 |
| Zona muerta 5° | 0,1515 / 0,2127 | 1200/1200 | 15 | 2 | 5 | 1,889 | 5,85 |
| **Zona muerta 5,5° (por defecto)** | **0,1668 / 0,2280** | **1200/1200** | **3** | **2** | **4** | **1,827** | **5,85** |
| Zona muerta 6° | 0,1820 / 0,2434 | 1200/1200 | 3 | 2 | 4 | 1,769 | 6,00 |
| Referencia sin zona muerta angular (`ex ≤ 0,02 ≈ 0,7°`) | 0,0200 / 0,0400 | 286/1200 | 407 | 5 | 7 | 2,664 | 1,436 |

**Limitaciones del simulador respecto a la no linealidad medida:**
1. `PulseTable.predict` interpola **linealmente entre** los puntos medidos (`50, 100, 200, 380 ms`); la no linealidad medida solo se refleja en esos vértices.
2. El punto de `200 ms` es una cota inferior («se pasa un poco») y `350 ms` («falta un poco») no tiene cifra en la tabla: el simulador **no** reproduce fielmente esa zona.
3. La cámara simulada está en el centro de giro y usa un HFOV ficticio de `60°`; en el robot real la cámara está adelantada respecto al eje de giro y el HFOV está sin medir.

### 3.6 Distancia de agarre sin conversión píxel → cm

- [`app/grip_geometry.py`](../app/grip_geometry.py) y [`scripts/proponer_agarre_desde_capturas.py`](../scripts/proponer_agarre_desde_capturas.py) proponen `x_target`, `grip_roi` y `size_norm_grip` a partir de capturas medidas (mínimo 3 repeticiones por figura, base a `75°`). Nunca escriben configuración y mantienen `conversion_pixel_cm: null`.
- Procedimiento paso a paso para la operadora (incluyendo medición de `camera_hfov_deg`): [`docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`](PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md).

---

## 4. Integración con `origin/feat/fase-09-integracion` (M2e y cámara)

En el commit de merge `bb2db2d` se integró `origin/feat/fase-09-integracion` (que incorpora M2e y los arreglos de cámara/captura). El único conflicto de fusión se produjo en `app/autonomy_config.py::_with_optional_keys`, y se resolvió conservando **ambos** cambios:
- `classifier.color_veto_estimator` (`lab_seg_kmeans` por defecto, M2e) junto con `classifier.color_veto`;
- `motion_policy` (M10), manteniendo intacta la sección `arm` en `app/config.py`.

---

## 5. Pruebas ejecutadas y resultados

Intérprete: `C:\RobotInteligente4WD\.venv\Scripts\python.exe` (sin instalar paquetes; cámara física bloqueada y red solo loopback en `scripts/check_software.py`).

| Ejecución | Resultado | Evidencia |
|---|---|---|
| Línea base previa a M10 (`f5c2d54`, reportada en relevo) | 1024 ejecutadas: 1010 aprobadas, 14 omitidas, 0 fallos (684 s) | `docs/RELEVO_M10.md` |
| `tests.test_m10_parametros` (verificación de relevo) | 44/44 OK (15,7 s) | salida directa |
| 1.ª suite completa pre-merge (`check_software.py`) | 1068 ejecutadas, 1052 aprobadas, 14 omitidas, **1 fallo** (`test_original_survives_perception_failure_and_expires`, inestable preexistente bajo carga) y **1 error** (`test_three_shapes_with_measured_table_and_closes`, `TimeoutError` en `arm_autonomous.result(3)` por contención al ejecutar 3 `Application` en paralelo), 672,2 s | [`evidencias/fase12_parametros/suite/unittest_summary.json`](../evidencias/fase12_parametros/suite/unittest_summary.json) |
| Repetición aislada 3/3 de las 2 pruebas fallidas | **3/3 OK** (15,8 s / 15,8 s / 15,6 s; más verificación previa 15,7 s) | [`evidencias/fase12_parametros/suite/aisladas.txt`](../evidencias/fase12_parametros/suite/aisladas.txt) |
| 2.ª suite completa pre-merge (`check_software.py`) | 1068 ejecutadas, 1053 aprobadas, 14 omitidas, 0 errores, **1 fallo** (`test_three_shapes_with_measured_table_and_closes` con `prisma_triangular`: `sesion_perdida_o_stop` por contención GIL/heartbeat en paralelo). Todas las 1024 pruebas previas (incluidas `test_original_survives_perception_failure_and_expires` y `test_window_close_stops_runner`) pasaron. 607,1 s | [`evidencias/fase12_parametros/suite_repeticion/unittest_summary.json`](../evidencias/fase12_parametros/suite_repeticion/unittest_summary.json) |
| Ajuste de `test_three_shapes_with_measured_table_and_closes` a secuencial (`0f134f7`, sin debilitar aserciones ni plazos) + `tests.test_m10_parametros` | 44/44 OK (42,5 s) | salida directa |
| Post-merge (`bb2db2d`): `tests.test_m10_parametros`, `tests.test_autonomy_config`, `tests.test_m2e_veto` | **92/92 OK** (43,3 s) | salida directa |
| **Suite completa final post-merge (`check_software.py`)** | **1138 ejecutadas, 1120 aprobadas, 18 omitidas (TensorFlow ausente en `.venv`), 0 fallos, 0 errores, 448,3 s (`success: true`)** | [`evidencias/fase12_parametros/suite_post_merge/unittest_summary.json`](../evidencias/fase12_parametros/suite_post_merge/unittest_summary.json) |

---

## 6. Archivos propios y archivos de otros dueños modificados

**Archivos nuevos de M10:**
- `app/grip_geometry.py`, `app/motion_policy.py`, `control/arm_sequence.py`, `simulation/alignment.py`
- `scripts/proponer_agarre_desde_capturas.py`, `scripts/sim_alineacion_zona_muerta.py`
- `tests/test_m10_parametros.py`
- `docs/RELEVO_M10.md`, `docs/PARAMETROS_GARRA_Y_MOVIMIENTO.md`, `docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`
- `evidencias/fase12_parametros/` (`alineacion_zona_muerta.{json,md}`, `suite/`, `suite_repeticion/`, `suite_post_merge/`)

**Archivos de otros dueños modificados (declaración obligatoria):**
- Código/configuración: `app/config.py`, `app/autonomy_config.py`, `app/autonomy_integration.py`, `app/application.py`, `control/autonomy.py`, `control/command_dispatcher.py`, `ui/tabs/manual.py`, `ui/tabs/configuracion.py`, `config.example.json`, `calibration/config.compartida.json`
- Pruebas: `tests/test_integration_cycle.py` (2 adaptaciones mínimas: inicio de ciclo en `buscar` por base 35° y única actuación de servo admitida en `forma_incierta` = base 35°)
- Documentación (notas M10): `docs/CONTROL_MANUAL_BRAZO.md`, `docs/CONTRATOS_INTEGRACION.md`, `docs/INTEGRACION_AUTONOMIA.md`, `docs/HEURISTICA_Y_SIMULACION.md`

**Carpetas intocadas (verificado con `git diff --name-only origin/feat/fase-09-integracion..HEAD`):** `ai/`, `training/`, `models/`, firmware y `dataset/`.

---

## 7. Pendientes físicos (bloquean la autonomía en hardware real)

1. **Medir `x_target`, `grip_roi` y `size_norm_grip`** con el montaje definitivo siguiendo [`docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`](PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md) (más `size_norm_far` y `marker_size_norm_deposit`).
2. **Medir `motion_policy.camera_hfov_deg`** (sin él la zona muerta angular de `5,5°` permanece inactiva en robot real).
3. **Probar físicamente la secuencia del brazo** (`35°` detección → `75°` agarre), el tiempo real de asentamiento y el **agarre real** de cubo (45°), cilindro (48°) y prisma triangular (47°) en modo `propuesta` antes de marcar `grip.calibrated: true`.
4. **Probar físicamente la alineación angular sin laterales** y comprobar la convergencia real con `5,5°` + `2,0°`.
5. **Pendientes previos del proyecto:** P0 (rueda al encender), `settle`/latencia de cámara/reposo visual, confirmación física de sentidos de giro y recuperación STOP/heartbeat/Wi-Fi.
