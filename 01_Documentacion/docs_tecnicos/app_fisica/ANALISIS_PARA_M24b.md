# Análisis técnico para M24b — Comportamiento físico acordado

> Rama base: `feat/app-fisica` · Fecha: 2026-12-04 · Estado: **solo análisis (sin implementar)**.
> Especificación de referencia: [COMPORTAMIENTO_FISICO.md](COMPORTAMIENTO_FISICO.md) (Anexo A literal).
> Convención de evidencia: cada afirmación sobre el código actual fue **verificada leyendo código** en `feat/app-fisica`; las propuestas de diseño para M24b y umbrales físicos pendientes se marcan como **propuesta / hipótesis a medir en físico**.

---

## 1. Mapeo regla por regla del Anexo A contra los módulos actuales

| Regla del Anexo A | Módulos actuales que la cubren (verificado leyendo código) | Qué falta / qué cambiar en M24b |
|---|---|---|
| **1. Inicio:** activar base → 35° (despeja cámara), garra abierta 60° | `control/arm_sequence.py` (`ArmSequencer`, `ArmSettings`, `DETECT_STAGES`, `GRIPPER_HOME_DEG=60`); `app/config.py` (`ARM_DEFAULTS`, `BASE_LOGICAL_RANGE=(35, 90)`). Al iniciar en `BUSCAR`, `ArmSequencer` ya activa `base` (HOME 75°) y la ordena a 35°. | Asegurar explícitamente que la garra quede activada y abierta en 60° al inicio (hoy `garra` solo se activa/abre al entrar a `RECOGER` en `ai/heuristics.py::_recoger`). |
| **2. Observar (robot quieto, varios cuadros, HSV/M14 + CNN consenso):**<br>• Reconoce figura no descartada → más cercana (mayor `size_norm`; desempate más centrada `abs(ex)`) → Acercarse.<br>• Ve figura pero CNN insegura → hasta 3 acercamientos cortos (`adelante`) → si sigue sin reconocerla, descartar y seguir.<br>• No ve ninguna → girar 45° horario; tras 8 giros (360°), detener («sin figuras»). | `ai/perception.py` (`Perception`, `PerceptionRobusta` de M14, detección ArUco); `ai/cnn_provider.py` (`CNNShapeProvider`, consenso temporal `consensus_n`/`consensus_m`); `ai/percept.py` (`PerceptBuilder`); `ai/heuristics.py` (`_buscar`, `_reconocer`, `_candidates`). | • `_buscar` hoy solo espera y aborta por `search_timeout_s` (no gira 45° horario ni cuenta 8 giros).<br>• `_reconocer` hoy deshabilita el acercamiento con `camara_real` (devuelve `WAIT`). Hay que habilitar hasta 3 pulsos cortos medidos de `adelante` con cámara real (sujeto a tope `max_ms` y tabla medida), y al agotarlos descartar en memoria espacial (no solo `track_id`) y seguir buscando.<br>• Exigir N cuadros nuevos con robot quieto antes de decidir (hoy basta 1 `Percept` nuevo). |
| **3. Acercarse:** difusa calcula pulsos (solo giros + `adelante`, sin laterales). Antes del tramo final, base vuelve a 75°. | `ai/fuzzy.py` (`FuzzyController`), `ai/fuzzy_rules.py`, `app/motion_policy.py` (prohíbe `izquierda`/`derecha` en automático, zona muerta angular 5,5°), `ai/heuristics.py` (`_alinear`, `_aproximar`), `control/arm_sequence.py` (ya mueve base a 75° antes de `MOVE` con perfil `final`). | Reutilizar tal cual `FuzzyController`, `motion_policy` y `ArmSequencer`. Solo verificar que la transición `alineacion` → `aproximacion` → `final` respete el nuevo estado de `Observar` y que `base=75°` esté confirmada en tiempo antes del primer pulso `final`. |
| **4. Agarrar (máx. 3 intentos):** cerrar al ángulo de la forma (cubo 45°, cilindro 48°, prisma 47°). **Verificación visual:** retroceder un pulso corto medido y comprobar si la pieza se movió con la garra o quedó en el suelo. Reintento cerca (abrir+cerrar) o lejos (acercarse con pulsos cortos). Tras 3 fallos: descartar pieza, base a 35°, continuar búsqueda. | `calibration/medidas_fisicas.json` (`grip_contact_deg`: 45/48/47°), `app/physical_measurements.py`, `ai/heuristics.py::_recoger` y `grip_ready`, `control/arm_sequence.py` (valida cierre exacto por forma y prohíbe cierre total 35°), `calibration/pulse_table.json` (`atras` medido 50–350 ms). | • `ai/heuristics.py::_recoger` hoy pasa directo a `TRANSPORTAR` tras cerrar sin verificar.<br>• Agregar subflujo de verificación visual tras cierre: foto previa → pulso corto medido de `atras` (50–100 ms) → esperar asentamiento+latencia → foto posterior → clasificar sujeta / no sujeta cerca / no sujeta lejos.<br>• Agregar contador de intentos (máx. 3), reintento local o re-aproximación, y descarte + retorno de base a 35° + vuelta a `BUSCAR` sin abortar el ciclo. |
| **5. Buscar estación:** con pieza sujeta, base a 35° (despeja cámara) y busca ArUco de la forma (0 cubo, 1 cilindro, 2 prisma). Si no lo ve, gira 45° horario; tras 360° (8 giros) se detiene sujetando la pieza. | `ai/heuristics.py::destination_for_shape`, `_destination_markers`, `app/config.py` (`aruco`: cubo 0, cilindro 1, prisma 2), `ai/perception.py` (detección ArUco). | • **Cambio crítico en `control/arm_sequence.py`**: hoy `GRASP_STAGES` incluye `TRANSPORTAR` (mantiene base en 75°). Según Anexo A, durante la búsqueda de estación con pieza sujeta la base debe ir a **35°** para despejar la cámara, y volver a **75°** en `DEPOSITAR` (`Soltar`).<br>• Agregar etapa/subestado de giro de búsqueda 45° horario (máx. 8 giros) buscando el ArUco destino; si se agotan 360°, terminar detenido (`PAUSADO`/`ABORTADO` seguro) **sin abrir la garra**. |
| **6. Acercarse a estación:** pulsos de lógica difusa hasta tamaño «cerca» calibrado del marcador ArUco. | `ai/heuristics.py::_transportar`, `ai/fuzzy.py` (perfil `marcador`), `control/autonomy.py::_marker_proximity`. | Reutilizar tal cual; calibrar `heuristic.marker_size_norm_far` y `heuristic.marker_size_norm_deposit` en físico. Ojo: con la base a 35° la pieza NO estará en `grip_roi` central, así que retirar o adaptar la guarda `any(t.in_grip_roi)` de `_transportar` (hoy aborta si no ve la pieza en la ROI central durante el transporte). |
| **7. Soltar:** base vuelve a 75°, abre pinza (60°), retrocede pulso corto, se detiene. Fin del ciclo. | `ai/heuristics.py::_depositar` (abre garra a 60°), `control/arm_sequence.py`. | • `ArmSequencer`: mover base de 35° → 75° antes de abrir la garra en `DEPOSITAR`.<br>• Tras abrir la garra (60°), emitir un pulso corto medido de `atras` (sin objetivo visual) y finalizar con `DONE` (hoy `_depositar` pasa a `_verificar` sin retroceder). |
| **Paso a paso con alternativas:** proponer con motivo; rechazar → otra alternativa sin detenerse; caducar → reproponer con imagen nueva. | `control/autonomy.py` (`Proposal`, `ProposalBox`, `AutonomyRunner._wait_proposal`), `control/controller.py`, `ui/tabs/automatico.py`. | Hoy rechazar o caducar una propuesta invoca `on_not_executed`, incrementa `no_motion` y aborta tras `max_no_motion=2` (y en `ArmSequencer` rechazar una orden de base aborta al instante). Ver §6 para rediseño completo. |
| **Automático:** mismas reglas sin aprobación, solo con calibraciones y compuertas cumplidas. | `app/autonomy_config.py::gate_report`, `control/controller.py`, `app/application.py`. | Ya cubierto y verificado en `feat/app-fisica`; mantener intacto. |
| **Registro por ciclo («aprender»):** archivo por ciclo + resumen acumulado + sugerencias no autoaplicadas. | `control/autonomy.py::JsonlTelemetry` (escribe `CycleRecord` por paso en `logs/autonomia_*.jsonl`). | Agregar escritor estructurado por ciclo y analizador de resúmenes + generador de propuestas de ajuste (ver §7). |
| **Seguridad:** STOP GLOBAL/Esc, latido 0,25 s, caducidad 1200 ms, supervisor 0,75 s, límites servos/pulsos, sin rearme ni reenvío automático. | `control/command_dispatcher.py`, `control/safety.py`, `control/communication.py`, `control/autonomy.py`, `app/config.py`. | **No modificar ni debilitar.** Todas las extensiones de M24b deben pasar por `MotionPort`, `gate_report` y `Dispatcher`. |

---

## 2. Cambios de contrato necesarios (`app/contracts.py`)

### Problema actual (verificado leyendo `app/contracts.py` L762–790)
Hoy `CONTRACT_VERSION = 1` y `Decision.__post_init__` impone:
```python
if self.kind is ActionKind.MOVE:
    if self.profile is None or self.caps is None:
        raise ValueError("MOVE: requiere profile y caps")
    if self.track_id is None and self.marker_id is None:
        raise ValueError("MOVE: requiere track_id o marker_id")
```
Esto bloquea tres acciones exigidas por el Anexo A:
1. **Giro de búsqueda de 45° horario** (cuando no hay figura ni marcador visible).
2. **Retroceso corto de verificación de agarre** (tras cerrar la pinza, pulso corto medido de `atras` sin depender de un `track_id` visible).
3. **Retroceso corto tras soltar** en la estación (pulso corto medido de `atras` al liberar la pieza).

Además, `PROFILES` actual es `("busqueda", "reconocimiento", "alineacion", "aproximacion", "final", "marcador")` y `AutonomyRunner._execute_move` siempre llama a `self._fuzzy(FuzzyInput(...))`, que exige `ex` de un objetivo o marcador para producir un pulso.

### Extensión mínima y segura propuesta (`CONTRACT_VERSION = 2`)
Requiere aprobación explícita de la operadora antes de implementar en M24b:

1. **Subir `CONTRACT_VERSION = 2`** (manteniendo compatibilidad de lectura de telemetría v1).
2. **Agregar `ActionKind.OPEN_LOOP_PULSE`** (o perfil específico con duración solicitada acotada) — preferible **un `ActionKind` dedicado `PULSE_FIXED`** (o campo opcional `fixed_motion: MotionRequest | None = None` en `Decision` cuando `kind is ActionKind.MOVE` y `profile in ("busqueda", "verificacion_agarre", "retroceso_soltar")`):
   - **Opción recomendada (mínima y más explícita):** añadir `ActionKind.PULSE` con campo opcional `motion: MotionRequest | None = None` en `Decision`, manteniendo `ActionKind.MOVE` 100 % intacto (sigue exigiendo `track_id` o `marker_id` y pasando por `FuzzyController`).
   - Para `ActionKind.PULSE`:
     - `track_id` y `marker_id` son `None` (o informativos opcionales).
     - `motion` es `MotionRequest(pattern, ms)` obligatorio, con `pattern` limitado a `("girar_derecha", "atras", "adelante")` (nunca laterales).
     - `caps` sigue siendo obligatorio (`MotionCaps(max_ms, allowed_patterns)`) y se valida que `motion.pattern in caps.allowed_patterns` y `PULSE_MS_MIN <= motion.ms <= caps.max_ms`.
3. **Validación de topes en el Runner (defensa en profundidad):**
   - `ms <= settings.global_max_ms` (nota: si el giro de 45° requiere ~200 ms, coincide con el `global_max_ms = 200` actual; si requiriera >200 ms, ver §3).
   - `pattern not in AUTONOMOUS_FORBIDDEN_PATTERNS` (`izquierda`, `derecha`).
   - `pulse_table.predict(pattern, ms) is not None` (prohibida cualquier extrapolación fuera de los puntos medidos).
   - Presupuestos de etapa (`max_pulses_per_stage`, `max_ms_per_stage`) y conteo estricto de giros (máx. 8 giros por búsqueda = 360°).
   - Revalidación de compuertas (`_runner_gate`), sesión propia y aprobación en modo «Paso a paso» exactamente igual que `MOVE`.
4. **Etapas (`BehaviorStage`):** evaluar añadir `BUSCAR_ESTACION` (o distinguir subetapa dentro de `TRANSPORTAR`) para que `ArmSequencer` pueda aplicar `base=35°` durante la búsqueda de estación y `base=75°` antes de `DEPOSITAR` sin ambigüedad.

---

## 3. Giro de 45° horario (`girar_derecha`)

### Datos medidos actuales (verificado leyendo `calibration/pulse_table.json` L139–176)
| Pulso (`ms`) | Media (`deg`) | Desv. típica (`deg`) | `n` | Nota en tabla |
|---:|---:|---:|---:|---|
| 50 | 10,0 | 0,56 | 3 | `min_effective_ms = 50` |
| 100 | 22,5 | 2,86 | 3 | conteo hasta 90° |
| 200 | 45,0 | 12,0 | 3 | **cota inferior («se pasa poco»)**; `std` alta por cuantización de conteo |
| 380 | 90,0 | 2,0 | 3 | ~0,237 °/ms |

### Cómo obtener la duración sin extrapolar
- **Interpolación inversa por tramos sobre `PulseTable`:** `45,0°` cae exactamente dentro del intervalo medido `[50, 380]` ms (no hay extrapolación). Con los puntos actuales, la interpolación lineal inversa de 45° da **200 ms**.
- **Riesgo observado:** la propia nota de `pulse_table.json` indica que 200 ms «se pasa un poco» de 45° (`std = 12°`). Si cada giro real fuera ~50–55°, 8 giros cubrirían 400–440° (solapamiento aceptable para búsqueda, mejor pasarse un poco que quedarse corto y dejar un sector ciego; un sector ciego ocurre si el giro real supera el `HFOV` de la cámara).
- **Alternativa segura con `global_max_ms = 200`:** como 200 ms está justo en el tope `limits.global_max_ms = 200`, un pulso único de 180–200 ms respeta el límite global sin subir topes. Si tras medir en físico 45° requiriera >200 ms, es preferible dividirlo en **dos pulsos de ~100 ms** (cada uno ≈ 22,5°) en lugar de elevar `global_max_ms`.

### Qué medir en físico para confirmarlo (hipótesis a validar con robot real)
1. Medir con transportador o marca en el suelo (N ≥ 5 repeticiones, con batería cargada y con batería media) el ángulo real de `girar_derecha` en **150 ms, 180 ms y 200 ms**.
2. Medir el **campo de visión horizontal (`HFOV`)** de la ESP32-CAM a la altura real del robot (regla de seguridad de búsqueda: el paso de giro debe cumplir `paso_deg <= 0,8 × HFOV` para garantizar solapamiento entre cuadros consecutivos y cero zonas ciegas). Si el `HFOV` real fuera < 55°, un giro de 45° dejaría poco margen en los bordes.
3. Registrar las nuevas mediciones en `calibration/mediciones.csv` y regenerar `calibration/pulse_table.json` con `scripts/pulse_calibration.py`.

---

## 4. Verificación visual del agarre

### Procedimiento del Anexo A
Cerrar pinza (45°/48°/47°) → esperar asentamiento de garra → tomar cuadro «antes» → retroceder un pulso corto medido (`atras`, 50 ms ≈ 1,3 cm o 100 ms ≈ 4,8 cm según `pulse_table.json`) → esperar asentamiento + latencia de cámara → tomar cuadro «después» → decidir si la pieza viajó con la garra o quedó en el suelo.

### Señales disponibles (verificado en `ai/percept.py` y `app/contracts.py`)
Por cada `TargetEstimate` visible en los cuadros «antes» y «después»:
- `in_grip_roi` (`bool`): indica si el centroide/caja cae dentro de `config["vision"]["grip_roi"]`.
- `size_norm` (`float`): tamaño aparente normalizado (`sqrt(area) / min(W, H)` o equivalente).
- `ex` (`float`): error horizontal respecto a `grip.x_target`.
- `box` (`(x, y, w, h)`) y `color`.

### Criterio propuesto (hipótesis a calibrar en físico)
Al retroceder un pulso corto medido de `atras` (p. ej. **100 ms ≈ 4,8 cm**; 50 ms ≈ 1,3 cm puede ser demasiado pequeño frente al ruido de segmentación):
- **Pieza SUJETA (se movió con la garra):**
  - La pieza mantiene `in_grip_roi == True` (o permanece en la zona inferior-central de la imagen) Y su `size_norm` **no disminuye significativamente** (`|size_after - size_before| <= tol_size_held`) Y `|ex_after - ex_before| <= tol_ex_held`, **o** queda ocluida/parcialmente tapada dentro de la zona de pinza de forma consistente (esto debe observarse en fotos reales con la garra cerrada a 45°/47°/48°!).
- **Pieza NO SUJETA (quedó en el suelo):**
  - El robot retrocedió ~5 cm y la pieza quedó atrás: su `size_norm` **disminuye claramente** (`size_before - size_after >= delta_size_dropped`), su posición vertical `cy` sube (se aleja del borde inferior) y/o sale de `grip_roi`.
  - **Subcaso «sigue cerca»:** `size_after >= size_norm_near_retry` y `|ex_after| <= grip_ex_tolerance` → abrir pinza (60°), re-cerrar.
  - **Subcaso «quedó lejos»:** `size_after < size_norm_near_retry` o desalineada → abrir pinza (60°), acercarse con pulsos cortos medidos (`adelante` / alineación) y reintentar.

### Umbrales a calibrar y riesgos
- **Umbrales a medir en físico:** `verify_back_ms` (candidato 100 ms), `delta_size_dropped`, `tol_size_held`, `size_norm_near_retry`, y comportamiento de `in_grip_roi` cuando la pinza está cerrada sujetando cada forma (cubo, cilindro, prisma).
- **Riesgos principales:**
  1. **Oclusión por la propia pinza:** al cerrar la pinza en 75°, los dedos pueden tapar parte de la figura y hacer que el detector HSV/M14 pierda el contorno aunque la pieza SÍ esté sujeta (falso negativo). **Mitigación:** comprobar en fotos físicas si la pieza sujeta sigue siendo visible en `grip_roi` antes de fijar la regla; si se ocluye parcialmente, combinar comprobación con `base=35°` (donde la cámara vuelve a ver la pieza desplazada lateralmente o confirma el suelo vacío donde estaba).
  2. **Arrastre parcial sin sujeción:** la pinza empuja la pieza al retroceder sin agarrarla bien. **Mitigación:** pulso de `atras` de 100 ms (no 50 ms) para separar claramente las dos situaciones.
  3. **Múltiples piezas de igual color en escena:** no confundir otra pieza al fondo con la pieza soltada → asociar por proximidad `(ex, size_norm)` respecto a `grip_roi`.

---

## 5. Descarte de piezas cuando cambian los `track_id` al girar

### Problema
`ai/perception.py` asigna `track_id` por asociación 2D en imagen (`iou`/distancia de centroides entre fotogramas consecutivos). Al girar 45° o retroceder y volver a observar, la misma pieza sale y vuelve a entrar al campo de visión y recibe un `track_id` **nuevo**. La `blacklist` actual de `ai/heuristics.py` (conjunto de `track_id: int`) deja de reconocerla y el robot entraría en bucle infinito sobre la misma pieza fallida.

### Propuesta de memoria espacial ligera (odométrica-angular)
Mantener en el estado del ciclo un registro `discarded_items: tuple[DiscardedItem, ...]` donde cada entrada guarda:
- `heading_deg: float`: orientación acumulada estimada del robot en el instante del descarte (suma de `pulse_table.predict(pattern, ms).mean` por cada giro ejecutado en el ciclo, normalizada a `[0°, 360°)`).
- `bearing_deg: float`: ángulo relativo de la pieza en la imagen (`motion_policy.ex_to_deg(target.ex, hfov_deg)`), dando un **azimut absoluto estimado** `abs_bearing_deg = (heading_deg + bearing_deg) % 360`.
- `size_norm: float` (proxy de distancia) y `color: str`.
- `reason: str` (`"reconocimiento_agotado"` | `"agarre_agotado"`) y `attempts: int`.

**Regla de coincidencia (descarte activo):**
Al evaluar candidatos en `Observar`, un `TargetEstimate` se considera descartado si coincide con algún `DiscardedItem` en:
- `color` igual (si hay color confiable),
- diferencia angular circular `angle_diff(abs_bearing_est, item.abs_bearing_deg) <= discard_angle_tol_deg` (propuesta inicial: **15°–20°**, por la incertidumbre acumulada de giros sin encoder),
- y relación de tamaño dentro de un margen amplio (`0.5 <= size_norm / item.size_norm <= 2.0`, teniendo en cuenta pequeños desplazamientos por acercamientos).

**Riesgos y límites:**
- Sin encoders, la odometría angular deriva con los giros (acumula ~2–12° por pulso). Por eso el descarte vive **solo dentro del ciclo actual** (se reinicia al iniciar nuevo ciclo) y se complementa con un tope duro de intentos totales por ciclo (`max_discarded_per_cycle`, p. ej. 6) para garantizar terminación.

---

## 6. Modo «Paso a paso» con alternativas

### Estado actual (verificado en `control/autonomy.py` L331–418 y `ai/heuristics.py` L1311–1322)
- `ProposalBox` guarda una sola `Proposal` con `approval_ttl_s` (por defecto 5,0 s).
- Si la operadora pulsa **Rechazar** o la propuesta **caduca**, el Runner llama `on_not_executed(...)`, lo que incrementa `no_motion` y **aborta el ciclo** tras `max_no_motion = 2` (y en `ArmSequencer`, rechazar una orden de base aborta al primer rechazo).
- Esto contradice el Anexo A: *"Si la rechaza, el robot propone otra alternativa (otra figura, girar, otro pulso) sin detenerse. Si una propuesta caduca, se vuelve a proponer con una imagen nueva."*

### Propuesta de diseño para M24b
1. **Generador de alternativas ordenadas (`DecisionPlan` / lista priorizada):**
   Para cada situación de decisión, la heurística produce una lista ordenada `alternatives: tuple[Decision, ...]` (opción 0 = principal; opciones 1..k = alternativas válidas dentro de las mismas compuertas de seguridad):
   - **En `Observar` / selección de figura:** [elegir candidato #1 (más cercano), elegir candidato #2 (siguiente no descartado), girar 45° horario para buscar otra].
   - **En `Acercarse` / `Acercarse a estación`:** [pulso difuso óptimo, pulso más corto en la misma dirección (p. ej. `min_effective_ms`), giro correctivo menor / esperar nuevo cuadro].
   - **En `Agarrar`:** [cerrar pinza al ángulo de la forma, re-alinear con pulso mínimo, descartar pieza y buscar otra].
   - **En `Inicio` / posicionamiento de base (35° / 75°):** si la operadora rechaza mover la base, ofrecer alternativa segura (p. ej. esperar/reconfirmar sin avanzar a agarre, nunca operar garra con base mal posicionada).
2. **Al rechazar una propuesta:**
   - El Runner marca la opción `idx` como rechazada para ese paso, avanza a `idx + 1` (sin incrementar contador de aborto por fallo de movimiento) y publica la siguiente alternativa en `ProposalBox` con motivo claro en español (ej. *"Alternativa 2/3: girar 45° horario porque se rechazó acercarse a T1"*).
   - Si se agotan todas las alternativas del cuadro actual, toma una **imagen nueva** y vuelve a proponer desde la lista recalculada (nunca detiene el ciclo por rechazo).
3. **Al caducar una propuesta (`approval_ttl_s`):**
   - No abortar ni incrementar `no_motion`. Descartar la propuesta caducada, solicitar un `Percept` fresco de `ObservationPort`, recalcular la decisión sobre la imagen nueva y publicar una nueva `Proposal` con nuevo `id` y nuevo `expires_at`.
4. **Protección de sesión y latido (sin debilitar seguridad):**
   - Mientras espera aprobación en `ProposalBox`, el Runner **sigue llamando `self._report()`** periódicamente (como ya hace hoy en `_wait_proposal`) para que `Controller.tick()` renueve el `controller_lease_s` (0,65 s) y el despachador siga enviando el heartbeat (0,25 s) al firmware (caducidad 1 200 ms).
   - STOP GLOBAL / Esc, cambio de pestaña, pérdida de sesión o fallo de compuerta siguen cancelando la espera de propuesta de inmediato (< 0,2 s).
   - La aprobación sigue siendo estrictamente de **un solo uso**, ligada al `proposal.id` y revalidada antes de enviar al despachador.

---

## 7. Registro por ciclo («aprender» sin autoaplicar)

### Qué existe hoy (verificado en `control/autonomy.py::JsonlTelemetry`)
- `JsonlTelemetry` escribe una línea JSON (`CycleRecord.to_json_line()`) por cada paso del Runner en `logs/autonomia_YYYYMMDD.jsonl` (etapa, decisión, salida difusa, resultado, notas).
- No agrupa por ciclo individual ni calcula métricas agregadas ni genera sugerencias.

### Propuesta mínima para M24b
1. **Un archivo por ciclo** en `logs/ciclos/ciclo_YYYYMMDD_HHMMSS_<id>.json` (local, fuera de Git porque `logs/*` está en `.gitignore`):
   - Metadatos: `cycle_id`, `started_at`, `ended_at`, `duration_s`, `mode` (`propuesta`/`hardware`), `outcome` (`completado`, `sin_figuras`, `estacion_no_encontrada`, `cancelado`, `abortado`), `model_version`, `vision_detector`.
   - Secuencia resumida de eventos: qué vio (candidatos, colores, tamaños, consensos CNN), qué decidió (incluyendo rechazos y alternativas elegidas en Paso a paso), qué resultó (`ok`, `sin_efecto`, `sobrepaso`, agarre sujeta/no sujeta), intentos de reconocimiento y agarre por pieza, piezas descartadas, giros de búsqueda ejecutados y tiempos por etapa.
2. **Resumen acumulado** en `logs/ciclos/resumen_acumulado.json` (actualizado atómicamente al cerrar cada ciclo):
   - Total de ciclos por resultado.
   - Tasa de éxito de reconocimiento y de agarre **por forma** (`cubo`, `cilindro`, `prisma_triangular`).
   - Promedio de intentos de agarre y de acercamientos de reconocimiento por forma.
   - Giros de búsqueda reales vs. esperados y tasa de `sin_efecto` / `sobrepaso` por patrón (`adelante`, `atras`, `girar_derecha`, `girar_izquierda`).
3. **Propuestas de ajuste (solo sugerencias; la operadora decide si aplicarlas):**
   A partir de ≥ N ciclos acumulados (p. ej. N ≥ 5), el sistema muestra en un panel/informe de recomendaciones (nunca escribe `autonomy.local.json` ni `pulse_table.json` automáticamente):
   - Si una forma falla agarre repetidamente en el primer intento (`tasa_fallo > 40 %`): proponer revisar `grip_contact_deg` (±1–2°) o recalibrar `size_norm_grip` con M19.
   - Si predominan `sobrepaso` al alinear: proponer aumentar `motion_policy.dead_zone_deg` (+0,5–1,0°).
   - Si predominan `sin_efecto` al avanzar/retroceder: proponer revisar `min_effective_ms` o batería en `pulse_table.json`.
   - Si los acercamientos de reconocimiento agotan 3 intentos frecuentemente: proponer activar `PerceptionRobusta` / `crop_refine` de M14 o revisar iluminación/modelo CNN.

---

## 8. Calibraciones físicas que bloquean el comportamiento y cobertura de M19

| Calibración / Compuerta | Campo / Archivo | Bloquea en «Automático» | Cubierta por M19 (`tools/asistente_calibracion/`) | Qué falta para M24b |
|---|---|---|---|---|
| **Geometría de agarre** (`x_target`, `size_norm_far`, `size_norm_grip`, `grip.calibrated`) | `autonomy.local.json` (`grip.*`) | Sí (advertencia en Paso a paso) | **Sí** (`calcular_agarre` + flujo guiado estático con base en 75°) | Integrar el botón/flujo M19 en la pestaña Configuración/Calibración de la UI. |
| **Recorte mínimo CNN** (`min_crop_px`) | `autonomy.local.json` (`classifier.min_crop_px`) | Sí | **Sí** (propuesto por `calcular_agarre`) | Ninguno en cálculo; solo validar con modelo CNN activo. |
| **Latencia de cámara** (`camera_latency_ms`, `camera_latency_calibrated`) | `autonomy.local.json` (`visual_feedback.*`) | Sí | **Sí** (`calcular_latencia_aruco` con reloj ArUco 4×4_50) | Integrar en UI. |
| **Reposo visual** (`rest_epsilon`, `rest_calibrated`) | `autonomy.local.json` (`visual_feedback.*`) | Sí | **Sí** (`calcular_reposo_visual`) | Integrar en UI. |
| **Asentamiento** (`settle_ms`, `settle_calibrated`) | `autonomy.local.json` (`visual_feedback.*`) | Sí | **Sí** (`asentamiento.py`, graba video mientras operadora envía pulsos ≤ 100 ms) | Integrar en UI. |
| **Campo de visión horizontal (`camera_hfov_deg`)** | `autonomy.local.json` (`motion_policy.camera_hfov_deg`) | No bloquea `gate_report`, pero **bloquea la zona muerta angular y el descarte espacial** | **No** (M19 aún no mide HFOV) | Añadir paso guiado estático en M24b (objeto de ancho conocido a distancia medida → `HFOV = 2·atan(W/(2·D·frac))`). |
| **Tamaño del ArUco al depositar** (`marker_size_norm_far`, `marker_size_norm_deposit`) | `autonomy.local.json` (`heuristic.*`) | **Bloquea `Acercarse a estación` / `Soltar`** (sin calibrar devuelve `WAIT`) | **No** (M19 mide figura, no marcador ArUco) | Añadir paso guiado estático en M24b: mostrar cartel ArUco a distancia «lejos» y a distancia de «depósito» y guardar medianas. |
| **Verificación de giro 45°** (`girar_derecha`) | `calibration/pulse_table.json` | No bloquea (tabla ya marcada `measured`), pero 200 ms tiene `std=12°` | **No** | Medición física simple (150/180/200 ms) y actualización de tabla. |
| **P0 (rueda al encender)** | `autonomy.local.p0.json` | **Sí (en ambos modos)** | **No** (diagnóstico físico manual; bandera privada) | Mantener igual: solo la operadora la crea tras contener P0 físicamente. |
| **Permiso explícito** (`hardware_allowed`) | `autonomy.local.json` | **Sí (en ambos modos)** | **No** (M19 nunca toca `hardware_allowed` por diseño de seguridad) | Mantener igual: decisión explícita de la operadora. |

---

## 9. Plan de etapas sugerido para M24b

| Etapa M24b | Alcance | Criterio de aceptación | Riesgos principales |
|---|---|---|---|
| **M24b-1: Contrato v2 + `PULSE` acotado** | Aprobar con operadora y subir `CONTRACT_VERSION = 2` en `app/contracts.py`; soportar `ActionKind.PULSE` en `AutonomyRunner` con validación estricta contra `PulseTable` (sin extrapolar), `global_max_ms` y prohibición de laterales. | Pruebas unitarias de contrato v2, retrocompatibilidad de lectura v1 y pruebas del Runner con `Simulator` verificando que STOP/latido/caducidad/supervisor siguen intactos. | Romper consumidores v1 si no se prueban serialización y `CycleRecord`. |
| **M24b-2: Integrar asistente M19 + calibración ArUco y HFOV en UI** | Integrar `tools/asistente_calibracion/` en la pestaña de Calibración/Configuración y añadir los dos flujos estáticos faltantes (`marker_size_norm_far`/`deposit` y `camera_hfov_deg`). | Flujos guiados probados con fixtures y escritura atómica con respaldo; despejan las compuertas reales sin tocar `hardware_allowed` ni P0. | Bloquear hilo de Tk durante captura (mantener siempre en hilos de trabajo). |
| **M24b-3: Nuevo comportamiento físico (pasos 1–7 del Anexo A)** | Implementar nueva máquina de estados (reutilizando `Perception`/M14, `CNNShapeProvider`, `FuzzyController`, `ArmSequencer` actualizado con base 35° en búsqueda de estación y 75° en agarre/soltar): inicio (base 35°, garra 60°), observar + 3 acercamientos + giro 45° × 8, agarrar máx. 3 intentos con verificación visual por retroceso corto, descarte espacial, buscar estación ArUco (45° × 8), acercarse y soltar + retroceso corto. | Pruebas deterministas de cada transición y borde (360° sin figuras, 360° sin estación sujetando pieza, 3 fallos de reconocimiento/agarre, cambio de `track_id`, verificación visual sujeta/cerca/lejos) con `Simulator` inyectado; 0 regresiones en seguridad. | Oclusión de la pieza por la pinza en verificación visual; deriva angular al descartar tras varios giros. |
| **M24b-4: «Paso a paso» con alternativas y renovación al caducar** | Extender `ProposalBox`, `AutonomyRunner` y `ui/tabs/automatico.py` para proponer lista ordenada de alternativas al rechazar (sin detenerse) y reproponer con imagen nueva al caducar (sin abortar), manteniendo latido y aprobación de un solo uso. | Pruebas de Runner + UI verificando rechazos consecutivos recorriendo alternativas, caducidad con refresco de imagen, y STOP inmediato en cualquier estado. | Si la alternativa seleccionada queda desfasada respecto al fotograma actual, debe revalidarse antes de ejecutar. |
| **M24b-5: Registro por ciclo y sugerencias de mejora** | Escritor por ciclo (`logs/ciclos/ciclo_*.json`), resumen acumulado y panel/informe de recomendaciones no autoaplicadas. | Pruebas de generación de archivo por ciclo, agregación correcta y verificación de que nunca modifica `autonomy.local.json` ni `pulse_table.json`. | Crecimiento de disco en `logs/ciclos/` (aplicar rotación o límite de archivos). |
| **M24b-6: Validación en robot físico (operadora)** | Calibrar en físico con M19, medir giro 45° y verificación de agarre, ejecutar ciclos en **«Paso a paso»** primero y luego en **«Automático»**. | Al menos 1 ciclo físico completo aprobado paso a paso por forma y verificación de STOP físico antes de habilitar «Automático». | Variación por nivel de batería, fricción del suelo e iluminación ambiente. |
