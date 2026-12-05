# Heurística, percepción fusionada y mundo simulado (módulo M4)

**Estado (30/11/2026, corrección M4.1):** implementado, revisado por código y **probado en simulación y
con fixtures sintéticos**. Nada de lo que se describe aquí está probado físicamente. El simulador **no es
evidencia física**, y su clasificador **no mide la CNN**. Contratos v1 (`app/contracts.py`) sin cambios.

**M4.1** (alineada con el Runner de M5, `origin/feat/fase-07b-autonomia:control/autonomy.py`):

1. VERIFICAR es puramente visual y **sin movimiento** (se eliminó el retroceso con perfil `marcador`), §4.4.
2. `PAUSADO` emite `ABORT` con `pausa_por_cambio_de_ambito`, §4.2.
3. `HeuristicMachine.on_not_executed(decision, reason, now)` implementa el Protocol
   `NotExecutedListener` de M5. La inferencia anterior queda solo como respaldo, §4.1.

| Archivo | Qué contiene |
|---|---|
| `ai/percept.py` | `PerceptBuilder`: `Observation` + `TrackShape` → `Percept` (lógica pura) |
| `ai/heuristics.py` | Máquina de estados pura (`step`, `HeuristicState`, `HeuristicParams`), `HeuristicMachine` para el Runner, `default_config`/`validate_config`, y el enum heredado `Stage` |
| `simulation/` | `world.py` (mundo, reloj y pulsos), `camera.py` (pinhole y fallos), `shapes.py` (clasificador simulado), `ports.py` (`SimulatedPorts`) y `scenarios.py` |
| `tests/test_percept.py`, `tests/test_heuristics.py`, `tests/test_simulation_*.py` | Pruebas. `tests/test_simulation_conductor.py` es el conductor mínimo de lazo cerrado (no es el Runner) |

## 1. Percepción fusionada (`ai/percept.py`)

`PerceptBuilder(x_target=0.5, grip_roi=(0.35, 0.65, 0.30, 0.30), min_confirmed_frames=0)`.
`build(observation, provenance, shapes, content_digest=None) -> Percept`;
`build_with_diagnostics(...)` devuelve además los motivos de descarte, que también quedan en
`last_diagnostics`. `reset()` borra los contadores.

- **Identidad:** `ObservationIdentity(observation.generation, frame_id, vision_revision,
  observation.received_at, provenance, content_digest)`. `received_at` es el instante de **recepción en la
  PC**. La procedencia la aporta el llamador; con un `Frame` real se obtiene con
  `provenance_from_frame_source(frame.source)`.
- **`TargetEstimate`:** se crea uno por cada detección con `track_id` y `valid`. `W` y `H` salen de
  `observation.dimensions`.

| Campo | Fórmula |
|---|---|
| `ex` | `(cx − x_target·W)/(W/2)`, recortado a [−2, 2]. `cx` es el centroide suavizado del seguimiento |
| `size_norm` | `sqrt(area_ratio)` (= `apparent_size`), recortado a [0, 1,5] |
| `bottom_y` | `(y + h)/H`, recortado a [0, 1] |
| `in_grip_roi` | El centroide normalizado `(cx/W, cy/H)` cae dentro de `grip_roi`, bordes incluidos |
| `confirmed_frames` | Fotogramas **consecutivos** con el track visible y `confirmed`. Se cuentan por `(generation, vision_revision, provenance, track_id)` y se reinician al cambiar el ámbito, al perder el track o al dejar de estar confirmado. Un fotograma repetido o atrasado no suma |
| `color` | El del HSV, solo informativo: nunca interviene en el destino |
| `shape` | El `TrackShape` recibido si pertenece al mismo track y ámbito. Si no, se crea uno `sin_modelo` (modelo, etiqueta y confianza nulos, `sources=()`, `frames_seen=0`, `crop_px=0`) y el motivo va a los diagnósticos |

- **`MarkerEstimate`:** `ex` usa la misma fórmula sobre `Marker.center`. `size_norm =
  apparent_size/sqrt(W·H)`, recortado a [0, 1,5]. Como `apparent_size` es el lado medio en píxeles, el
  resultado equivale a `sqrt(área del marcador/área de la imagen)`, igual que en los objetos.
  `valid = Marker.valid`.
- `perception_ms = observation.processing_ms`.
- **Entrada inválida** ⇒ `ValueError`/`TypeError` en español, y los contadores no cambian. Son
  inválidos: dimensiones nulas o no enteras, NaN o infinitos, `area_ratio` negativo, color fuera de
  `COLORS`, generación vacía, `frame_id` nulo o procedencia desconocida. **Nunca** se produce un `Percept`
  con valores inventados.
- No importa `cv2`, `ai.perception`, `hardware`, `control`, `ui`, `ai.fuzzy`, `time` ni `random` (prueba
  estática). Acepta como detecciones y marcadores cualquier objeto con los atributos de
  `ObjectDetection` y `Marker`.

## 2. Máquina de estados (`ai/heuristics.py`)

`step(state, percept, last_outcome, now, params) -> (state, Decision)` es **pura**: mismo estado y
entradas ⇒ misma salida. No tiene reloj propio, ni E/S, ni `random`, y no muta sus entradas (estado
`frozen`). Las transiciones que no actúan se encadenan dentro del mismo paso (máximo 12). Así, si la
figura ya está confirmada y alineada, un solo paso pasa de BUSCAR a APROXIMAR y emite el `MOVE` de
aproximación.

```mermaid
stateDiagram-v2
    [*] --> INACTIVO
    INACTIVO --> BUSCAR: primera llamada
    BUSCAR --> RECONOCER: track confirmado por el seguimiento
    RECONOCER --> ALINEAR: TrackShape confirmada y válida
    RECONOCER --> BUSCAR: rechazada (lista negra) / pérdida
    ALINEAR --> APROXIMAR: |ex| ≤ tolerancia
    APROXIMAR --> ALINEAR: |ex| > realign_ex
    APROXIMAR --> RECOGER: size_norm ≥ grip, en ROI, |ex| ≤ grip_ex_tolerance
    RECOGER --> TRANSPORTAR: garra cerrada (paso lógico, no confirma agarre)
    TRANSPORTAR --> DEPOSITAR: marcador de SU estación en rango
    DEPOSITAR --> VERIFICAR: garra abierta
    VERIFICAR --> COMPLETADO: verificación visual en el sitio (no física)
    VERIFICAR --> BUSCAR: cycles > 1
    BUSCAR --> PAUSADO: cambio de ámbito antes de actuar (emite ABORT)
    RECONOCER --> ABORTADO
    ALINEAR --> ABORTADO
    APROXIMAR --> ABORTADO
    RECOGER --> ABORTADO
    TRANSPORTAR --> ABORTADO
    DEPOSITAR --> ABORTADO
    VERIFICAR --> ABORTADO
    ABORTADO --> [*]: solo reset()
    COMPLETADO --> [*]: solo reset()
    PAUSADO --> [*]: solo reset()
```

### 2.1 Orden de cada paso

1. **Entradas:** tipos de `state`, `params`, `percept`, `last_outcome` y `now` (finito ≥ 0). Si alguno
   es inválido ⇒ `ABORT entrada_invalida`.
2. **Etapas terminales:** `ABORTADO` ⇒ `ABORT` con el mismo motivo; `COMPLETADO` ⇒ `DONE`;
   `PAUSADO` ⇒ `ABORT pausa_por_cambio_de_ambito: …` (con `Decision.stage = PAUSADO`). **Ninguna se
   reanuda sola**: solo `reset()` las abandona.
3. **Relojes:** si `now` retrocede ⇒ `ABORT reloj_no_monotonico`. Si el ciclo supera
   `limits.cycle_timeout_s` ⇒ `ABORT ciclo_agotado`.
4. **Resultado de la actuación anterior** (I2), según la tabla 2.3.
5. **Compuerta de percepción:**
   - sin `Percept` ⇒ `WAIT sin_percepcion`;
   - otro ámbito ⇒ `PAUSADO` o `ABORT` (§4.2);
   - edad mayor que `limits.max_percept_age_s` ⇒ `WAIT percepcion_obsoleta`;
   - `frame_id` anterior al último visto ⇒ `WAIT percepcion_atrasada`;
   - `content_digest` repetido ⇒ `WAIT posible_video_congelado`, y con `visual_feedback.frozen_frames`
     iguales ⇒ `ABORT video_congelado`.
6. **Etapa.** Toda actuación exige además una imagen **posterior** a la última actuación
   (`received_at > last_action_at`). Es el ciclo Observar → Decidir → pulso → imagen nueva → Corregir.

Cualquier excepción dentro de `step` ⇒ `ABORT error_interno: …`. Nunca se reintenta.

### 2.2 Tabla de transiciones (condición → etapa → `Decision`)

| Etapa | Condición | Siguiente | `Decision` |
|---|---|---|---|
| BUSCAR | Sin candidatos (track con `confirmed_frames ≥ 1`, fuera de lista negra, no `rechazada`) | BUSCAR | `WAIT sin_candidatos` |
| BUSCAR | Sin candidatos durante `search_timeout_s` | ABORTADO | `ABORT busqueda_agotada` |
| BUSCAR | Hay candidato: el de mayor `size_norm`, después menor `\|ex\|` y después menor `track_id` | RECONOCER | (encadena) |
| RECONOCER | `confirmed_frames < min_confirmed_frames` | RECONOCER | `WAIT confirmando_candidato` |
| RECONOCER | `confirmada` y `is_valid_for == (True, "ok")` | ALINEAR | (encadena; fija etiqueta y modelo) |
| RECONOCER | `confirmada` pero no válida | RECONOCER | `WAIT consenso_no_valido: <código>` |
| RECONOCER | `rechazada` | BUSCAR | (lista negra; encadena) |
| RECONOCER | `incierta` durante `uncertain_stable_frames` | según política | I4 |
| RECONOCER | `sin_modelo` | RECONOCER | `WAIT figura_pendiente_de_clasificacion_cnn` |
| RECONOCER | Sin confirmar, procedencia `simulacion`, `min_crop_px` no nulo, `crop_px < min_crop_px`, sin ambigüedad y con presupuesto | RECONOCER | `MOVE reconocimiento`, `caps(≤120, ("adelante",))` |
| RECONOCER | Sin confirmar, con `camara_real`/`fixture_prueba`, `min_crop_px` nulo o recorte suficiente | RECONOCER | `WAIT esperando_consenso…` |
| RECONOCER | Ambigüedad (otro candidato con `size_norm ≥ ambiguity_ratio·size_norm`) | RECONOCER | `WAIT ambiguedad_entre_tracks` |
| RECONOCER | Presupuesto de acercamiento agotado o `recognition_timeout_s` | ABORTADO / BUSCAR | I4 (`on_recognition_exhausted`) |
| ALINEAR | `\|ex\| ≤ ex_tolerance`, o `≤ ex_tolerance·no_motion_ex_factor` si la difusa no movió | APROXIMAR | (encadena) |
| ALINEAR | Si no | ALINEAR | `MOVE alineacion`, `caps(≤150, giros + laterales)` |
| APROXIMAR | Geometría de agarre no disponible (§5) | APROXIMAR | `WAIT geometria_de_agarre_sin_calibrar` |
| APROXIMAR | `\|ex\| > realign_ex`, o en rango con `\|ex\| > grip_ex_tolerance` | ALINEAR | (encadena; máximo `max_realign`) |
| APROXIMAR | `size_norm < size_norm_far` | APROXIMAR | `MOVE aproximacion`, `caps(≤200, …)` |
| APROXIMAR | `size_norm_far ≤ size_norm < size_norm_grip` | APROXIMAR | `MOVE final`, `caps(≤100, adelante + laterales)` |
| APROXIMAR | En rango, alineado y en la ROI | RECOGER | (encadena) |
| APROXIMAR | En rango y alineado, fuera de la ROI | APROXIMAR | `WAIT objetivo_fuera_de_roi_de_agarre` |
| RECOGER | Plan de garra no disponible | RECOGER | `WAIT plan_de_garra_sin_calibrar` |
| RECOGER | Falla alguna condición de I3 | RECOGER | `WAIT recoger_no_autorizado: <motivo>` |
| RECOGER | I3 se cumple (se comprueba **antes de cada** servo) | RECOGER | `ENABLE_SERVO garra` → `SERVO abrir` → `SERVO cerrar` |
| RECOGER | Los tres servos con resultado `ok` | TRANSPORTAR | (encadena: `garra_cerrada_sin_confirmar_agarre`) |
| TRANSPORTAR | Ninguna figura en la ROI durante más de `transport_drop_frames` | ABORTADO | `ABORT objeto_no_visible_en_garra` |
| TRANSPORTAR | Rango de depósito no disponible | TRANSPORTAR | `WAIT rango_de_deposito_sin_calibrar` |
| TRANSPORTAR | No se ve un marcador **de su estación** | TRANSPORTAR | `WAIT marcador_destino_no_visible` |
| TRANSPORTAR | El marcador de su estación está lejos o desalineado | TRANSPORTAR | `MOVE marcador`, `marker_id`, `caps(≤200, …)` |
| TRANSPORTAR | `size_norm ≥ marker_size_norm_deposit` y `\|ex\| ≤ ex_tolerance` | DEPOSITAR | (encadena) |
| DEPOSITAR | Plan de depósito no disponible | DEPOSITAR | `WAIT plan_de_deposito_sin_calibrar` |
| DEPOSITAR | El marcador de destino está visible | DEPOSITAR | `SERVO garra abrir` |
| DEPOSITAR | Resultado `ok` | VERIFICAR | (encadena) |
| VERIFICAR | Fotograma no posterior a la apertura, o ya evaluado | VERIFICAR | `WAIT` (sin movimiento) |
| VERIFICAR | Fotograma nuevo sin `verify_frames` confirmaciones seguidas | VERIFICAR | `WAIT verificando en el sitio…` (sin movimiento) |
| VERIFICAR | `verify_frames` fotogramas seguidos con el marcador de destino visible y una figura compatible con `\|ex − ex_marcador\| ≤ verify_ex_tolerance` | COMPLETADO / BUSCAR | `DONE "completado: verificación visual en el sitio (no física, sin movimiento)…; fuera de la ROI de agarre: sí/no observado"` |
| VERIFICAR | `verify_max_frames` evaluados o `verify_timeout_s` sin confirmar | ABORTADO | `ABORT verificacion_visual_no_confirmada: …` |
| ALINEAR … VERIFICAR | Etapa más larga que `stage_timeout_s` | ABORTADO | `ABORT tiempo_de_etapa_agotado: <etapa>` (u otro motivo específico) |
| Cualquiera | Objetivo invisible durante más de `limits.max_lost_frames` | BUSCAR | Pérdida; más de `max_target_losses` ⇒ `ABORT objetivo_perdido_repetido` |
| Cualquiera | Presupuesto de la etapa agotado | ABORTADO | `ABORT presupuesto_de_etapa_agotado` (I7) |
| BUSCAR / RECONOCER (sin actuar todavía) | Cambio de generación, revisión visual o procedencia | PAUSADO | `ABORT pausa_por_cambio_de_ambito: <cambio> …` |
| RECONOCER … APROXIMAR | La etiqueta confirmada cambia | ABORTADO | `ABORT forma_inconsistente` |

**`profile`** es siempre uno de `PROFILES`; `busqueda` no se usa porque no hay barrido (§4.3). Los
`MOVE` llevan `track_id` (salvo `marcador`, que lleva `marker_id`) y un `reason` en español. **Ninguna
`Decision` contiene duraciones**: `caps.max_ms` es un tope.

### 2.3 Resultados de actuación (`ActuationOutcome`)

Un resultado es *nuevo* si no es el último consumido; se compara una huella con tipo, estado, patrón,
ms, servo, instantes y fotograma observado. El Runner puede repetir el último resultado sin efecto.

| Situación | Efecto |
|---|---|
| Resultado nuevo sin orden pendiente | `ABORT resultado_sin_orden_pendiente` |
| `submitted_at` anterior a la orden pendiente | Se ignora (atrasado) |
| Tipo distinto al pendiente; patrón fuera de `allowed_patterns` o `ms > max_ms`; servo distinto | `ABORT resultado_inconsistente` |
| Servo o `enable` sin `ok`/`accepted` | `ABORT resultado_servo_<estado>` |
| `ok` | Continúa; reinicia `sin_efecto` |
| `sin_efecto` | Contador; más de `max_no_effect` ⇒ `ABORT sin_efecto_repetido` |
| `sobrepaso` | El tope siguiente admite `atras` |
| `objetivo_perdido` | Pérdida (BUSCAR desde RECONOCER/ALINEAR/APROXIMAR); más de `max_target_losses` ⇒ ABORT |
| `frame_invalido` | Contador; más de `max_invalid_frames` ⇒ ABORT; si no, espera una imagen nueva |
| `rechazada`, `video_congelado`, `timeout`, `cancelada` (o `accepted=False`) | **Siempre ABORT**. Nada se reenvía |
| Orden pendiente sin resultado | `WAIT esperando_resultado`; tras `outcome_timeout_s` ⇒ `ABORT sin_resultado_de_actuacion` |
| `on_not_executed(decision, reason, now)` de la orden pendiente | La libera y registra que no hubo pulso (§4.1); `sombra_sin_envio` no cuenta; el resto cuenta en `max_no_motion` |
| Orden pendiente sin resultado ni gancho y llega un `Percept` posterior (solo `MOVE`) | **Respaldo**: se infiere "no ejecutada" (§4.1) |

La heurística **solo decide**: nunca reenvía nada; el Runner ejecuta.

## 3. Invariantes y cómo se prueban

| # | Invariante | Implementación | Prueba |
|---|---|---|---|
| I1 | Ninguna actuación con una percepción obsoleta o de otro ámbito | Compuerta (edad, ámbito, orden, digest) e imagen posterior a la última actuación | `InvariantsTest` (9 secuencias aleatorias × 1200 pasos), `RecognitionApproachTest`, `TerminalAndScopeTest` |
| I2 | Ninguna segunda actuación sin el resultado de la anterior | `Pending` en el estado; `WAIT` hasta el resultado o hasta `on_not_executed`; respaldo acotado en §4.1 | `InvariantsTest` (modelo independiente de "pendiente", con llamadas aleatorias al gancho), `OutcomeTableTest`, `NotExecutedTest` |
| I3 | `RECOGER` solo con `confirmada`, etiqueta objetivo, mismo `track_id`, `is_valid_for` verdadero, ROI y alineación | `grip_ready(...)` antes de **cada** servo | `GripMatrixTest` (se quita una condición cada vez, todos los estados), I3 reimplementada en `InvariantsTest`, escenarios |
| I4 | Presupuesto de reconocimiento agotado ⇒ abandono | `_recognition_exhausted`: `abortar` (por defecto) o `lista_negra` | `RecognitionApproachTest.test_budget_and_abandon`/`test_ms_budget` |
| I5 | Todo `ABORT` es terminal | `ABORTADO` y `PAUSADO` responden siempre `ABORT` con el mismo motivo hasta `reset()` | `InvariantsTest`, `TerminalAndScopeTest`, `ScenarioTest.test_abort_is_terminal_in_closed_loop` |
| I6 | La reconexión no reanuda | Ámbito fijo por ciclo; cambio ⇒ `PAUSADO` (emite `ABORT`) o `ABORT`, y volver al ámbito anterior no reanuda | `TerminalAndScopeTest.test_generation_change`, escenario `cambio_de_generacion`, `ScenarioTest.test_scope_change_before_acting_pauses_with_abort` |
| I7 | `max_ms ≤` tope de la etapa y suma ordenada por etapa `≤` presupuesto | `_stage_cap` = min(perfil, `global_max_ms`, restante de `max_ms_per_stage`), más `max_pulses_per_stage` | `InvariantsTest` (acumula `caps.max_ms` por etapa), escenario `presupuesto_agotado` |
| I8 | El destino depende solo de la forma | `destination_for_shape(label)` ⇒ estación ⇒ marcador con esa `station` | `DestinationTest` (impostores de otra estación), `InvariantsTest` (permutación de colores ⇒ decisiones idénticas), escenarios con 3 formas × 3 colores |

**Pureza:** las mismas entradas dan la misma salida, y ni el estado ni el `Percept` cambian
(`PurityTest`). Tampoco se importan `hardware`, `control`, `ui`, `ai.fuzzy`, `cv2`, `time`, `random`,
`ai.perception` ni `simulation` (prueba estática). `destination_for_shape` (M1) importa
`ai.perception` de forma diferida para leer `STATIONS`: la carga de OpenCV ocurre dentro de esa función
existente, no en `ai/heuristics.py`.

## 4. Decisiones y desviaciones justificadas

### 4.1 Órdenes no ejecutadas: `on_not_executed` y respaldo

En v1, `ActuationOutcome` **no puede expresar "no hubo pulso"**: `drive` exige `pattern` y `ms`. El
Runner de M5 lo resuelve con un gancho opcional (Protocol `NotExecutedListener`):
`on_not_executed(decision, reason, now)`. Lo llama cuando una `Decision` de actuación no se ejecutó, con
estos motivos: `difusa:<estado>` (`zona_muerta`, `en_rango`, `precision_insuficiente`, `sin_datos`),
`objetivo_ausente_en_percepcion`, `sombra_sin_envio`, `propuesta_rechazada`, `propuesta_caducada` y
`propuesta_invalidada_por_revalidacion`.

- **`HeuristicMachine.on_not_executed`** (con lock) delega en la función pura
  `not_executed(state, decision, reason, now, params)`:
  - solo actúa si `decision` es la que creó la orden pendiente (misma clave: etapa, tipo, perfil,
    objetivo, topes o servo) y `now` no es anterior a la orden. Una notificación ajena, repetida, sin
    orden pendiente o en una etapa terminal se ignora y queda en `notes`;
  - libera la orden, marca `released`, guarda `not_executed_reason` y lo registra en `notes`
    (`no_ejecutada:<motivo>`). **No reenvía nada ni lee el reloj**;
  - `sombra_sin_envio` no cuenta como fallo (en modo sombra nunca se mueve). El resto cuenta en
    `max_no_motion`; al superarlo la máquina queda ABORTADA (`difusa_sin_movimiento_repetido` u
    `orden_no_ejecutada_repetida`) y el siguiente `decide` devuelve `ABORT`;
  - un servo no ejecutado no avanza el plan de garra: I3 se vuelve a comprobar antes de reemitirlo;
  - datos inválidos (no es una `Decision` de actuación, motivo vacío, `now` no finito) ⇒ ABORTADO.
    Nunca lanza.
- **Fin de la alineación:** el `ex` del `Percept` fresco (`|ex| ≤ ex_tolerance`). La banda ampliada
  `ex_tolerance·no_motion_ex_factor` (0,30) solo se acepta si la difusa dijo que ya está
  (`difusa:zona_muerta` o `difusa:en_rango`) o, como respaldo, si se infirió sin motivo. Con
  `precision_insuficiente`, `objetivo_ausente…` o `sombra…` no se amplía.
- **Respaldo (comportamiento anterior, conservado):** si el gancho no se llama y llega un `Percept`
  **posterior** a un `MOVE`, del mismo ámbito y sin resultado, se infiere
  `inferida:percepcion_posterior_sin_resultado`. Cuenta igual en `max_no_motion` y **nunca** se
  aplica a servos.
- Toda nueva actuación sigue exigiendo una imagen posterior a la orden anterior. Si después llega un
  resultado de una orden liberada, se aborta (`resultado_sin_orden_pendiente`). M5 debe seguir
  aplicando su propia I2 (defensa en profundidad).
- **Propuesta de contrato v2** (no aplicada): llevar el motivo dentro del contrato
  (`ActuationOutcome(kind="none", …)`) para no depender de un gancho opcional.

### 4.2 Cambio de generación, revisión visual o procedencia

El ámbito `(generation, vision_revision, provenance)` se fija con la primera percepción del ciclo.
Cuando cambia:

- **Sin ninguna actuación emitida** (BUSCAR/RECONOCER del primer ciclo) ⇒ `PAUSADO`. Es terminal y
  emite `Decision(stage=PAUSADO, kind=ABORT, abort_reason="pausa_por_cambio_de_ambito: <cambio> antes
  de actuar; requiere reset()")` en cada llamada hasta `reset()`. Antes emitía `WAIT`, pero el Runner
  de M5 trata `WAIT` como "seguir observando" y no terminaría nunca. Con `ABORT` el Runner termina de
  inmediato (`heuristica:pausa_por_cambio_de_ambito…`): no ha pasado nada físico, pero tampoco se
  continúa.
- **Con alguna actuación emitida** ⇒ `ABORT cambio_de_generacion`, `cambio_de_revision_visual` o
  `cambio_de_procedencia`.

Volver al ámbito original no reanuda en ningún caso. El prefijo `pausa_por_cambio_de_ambito` permite
a M5/M6 distinguir esta pausa (nada se actuó) de una falla.

### 4.3 Limitación de BUSCAR: sin barrido a ciegas

`Decision(MOVE)` exige `track_id` o `marker_id`, así que no existe un giro de búsqueda sin objetivo.
BUSCAR espera (`WAIT sin_candidatos`) y aborta al agotar `search_timeout_s`. Lo mismo ocurre en
TRANSPORTAR si el marcador de destino no está a la vista. **La demostración parte con la figura (y las
estaciones) a la vista.**

**Propuesta de contrato v2** (no aplicada): permitir `MOVE` con `profile="busqueda"` sin `track_id`
ni `marker_id`, solo con giros en `allowed_patterns` y con un presupuesto angular propio.

### 4.4 Otras decisiones

- **`ai.heuristics.Stage` se conserva.** `git grep` muestra que su único consumidor de código es
  `tests/test_contracts.py:479` (M1). Las demás apariciones son documentación. Retirarlo rompería una
  prueba ajena. La heurística usa `BehaviorStage`.
- **`HeuristicState.target_model`:** si M6 no pasa `model=` a `HeuristicMachine`, se fija el modelo
  del primer consenso confirmado y se exige ese mismo modelo hasta el final del ciclo. Así se detecta
  un cambio de modelo con `modelo_distinto`.
- **Recorte para el acercamiento:** se usa `TrackShape.crop_px` y, si vale 0 (`sin_modelo`), el lado
  menor de la caja.
- **ENABLE_SERVO:** la activación lleva el servo a HOME en el firmware (garra 60°). `degrees` del
  `ServoIntent` repite el ángulo de apertura del plan como referencia; el Runner valida contra
  `config["servos"]`.
- **Verificación visual en el sitio, sin movimiento (M4.1):** tras abrir la garra, VERIFICAR no
  emite ninguna orden. Evalúa cada fotograma nuevo una sola vez (posterior a la apertura). Un
  fotograma confirma si el marcador de **su** estación es visible y hay una figura compatible (no
  confirmada como otra forma) en la zona de la estación: `|ex − ex_marcador| ≤ verify_ex_tolerance`.
  Además registra si esa figura queda fuera de la ROI de agarre.
  - Con `verify_frames` confirmaciones seguidas ⇒ `DONE` con un texto que dice "no física, sin
    movimiento" e indica si se observó fuera de la ROI.
  - Si no se confirma tras `verify_max_frames` fotogramas o `verify_timeout_s` ⇒ `ABORT
    verificacion_visual_no_confirmada: …`. **Nunca se inventa éxito.**
  - **Límite honesto:** sin moverse, una figura soltada justo delante y una aún sujeta pueden verse
    igual. La verificación es débil y no prueba un depósito físico.
  - Las claves `verify_retreat_pulses` y `verify_retreat_max_ms` desaparecen. Si aparecen en la
    configuración, son claves desconocidas y dan `ValueError`.
- **Presupuesto de acercamiento:** es por objetivo (se reinicia al elegir otro candidato). Lo acotan
  además `max_target_losses` y el presupuesto de la etapa RECONOCER.

## 5. Configuración y lo que NO está calibrado

La sección opaca `heuristic` de `autonomy.local.json` la valida `validate_config`. Las claves ausentes
toman su valor por defecto; las desconocidas, los tipos incorrectos y los valores fuera de rango dan
`ValueError`. `default_config()["calibrated"] is False`: **son valores iniciales de diseño, no
mediciones**.

| Clave | Por defecto | Significado |
|---|---|---|
| `cycles` | 1 | Ciclos antes de COMPLETADO |
| `min_confirmed_frames` | 3 | Fotogramas confirmados para reconocer |
| `search_timeout_s` / `recognition_timeout_s` / `stage_timeout_s` | 30 / 20 / 60 | Tiempos máximos por etapa |
| `outcome_timeout_s` | 10 | Espera máxima de un resultado |
| `max_target_losses` / `max_no_effect` / `max_no_motion` / `max_realign` / `max_invalid_frames` | 2 / 2 / 4 / 3 / 2 | Contadores |
| `ex_tolerance` / `no_motion_ex_factor` / `realign_ex` / `grip_ex_tolerance` | 0,15 / 2,0 / 0,45 / 0,25 | Tolerancias de `ex` |
| `ambiguity_ratio` / `uncertain_stable_frames` | 0,85 / 5 | Cancelación del acercamiento |
| `on_recognition_exhausted` | `abortar` | o `lista_negra` (I4) |
| `recognition_approach` | `enabled: true`, `max_pulses: 4`, `max_ms_total: 480` | Solo en simulación |
| `profiles.<perfil>.max_ms` | reconocimiento 120, alineacion 150, aproximacion 200, final 100, marcador 200 | `final ≤ aproximacion` (validado) |
| `profiles.<perfil>.patterns` | reconocimiento `[adelante]` (obligatorio); alineacion giros + laterales; aproximacion `adelante` + giros + laterales; final `adelante` + laterales; marcador `adelante` + giros + laterales | ⊆ `CORE_PATTERNS` *(Nota M10, 03/12/2026: sin tocar `ai/heuristics.py`, `app/motion_policy.py` retira `izquierda`/`derecha` de todos los perfiles automáticos en tiempo de carga/integración y el Runner aborta si se solicita un lateral; ver [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md))* |
| `marker_size_norm_deposit` | `null` | Rango de depósito: **sin calibrar** |
| `grip_plan` | `null` | `{abrir, cerrar}` en 35–60°, `cerrar < abrir`: **sin calibrar** |
| `deposit_plan` | `null` | `{abrir}` en 35–60°: **sin calibrar** |
| `transport_drop_frames` | 5 | Fotogramas sin figura en la ROI durante el transporte |
| `verify_frames` / `verify_max_frames` / `verify_timeout_s` / `verify_ex_tolerance` | 2 / 8 / 10 / 0,35 | Verificación en el sitio (`verify_max_frames ≥ verify_frames`, validado) |

Además se usan `limits.*` (`max_percept_age_s`, `global_max_ms`, `max_ms_per_stage`,
`max_pulses_per_stage`, `cycle_timeout_s`, `max_lost_frames`), `visual_feedback.frozen_frames`,
`classifier.min_crop_px`, `classifier.max_age_s` y `grip.*`.

**Sin calibrar hasta medición física** (todos nulos o marcados):

- `grip.x_target`: `PerceptBuilder` usa 0,5 y la compuerta avisa `x_objetivo_nulo`;
- `classifier.min_crop_px`: nulo ⇒ no hay acercamiento de reconocimiento;
- `grip.size_norm_far`/`size_norm_grip`/`calibrated`;
- `heuristic.grip_plan`, `heuristic.deposit_plan` y `heuristic.marker_size_norm_deposit`.

**Con `camara_real` o `fixture_prueba`, cualquiera de ellos da `WAIT …_sin_calibrar`.** Solo con
procedencia `simulacion` se usan los `SIMULATION_EXAMPLES`: far 0,16, grip 0,30, depósito 0,40, garra
60/38° y depósito 60°. Son ejemplos coherentes con la geometría del simulador, y cada `Decision` que
los usa lleva `[ejemplo_simulacion]` en `reason`.

## 6. Mundo simulado (`simulation/`) — alcance y límites

**Todo resultado es evidencia de SIMULACIÓN, no física.**

- **Mundo** (`world.py`):
  - pose 2D (cm, grados), objetos con forma, color, tamaño y estado (`suelo`/`garra`/`depositado`),
    estaciones ArUco con los ids y nombres de `STATIONS`, y distractores;
  - semilla fija (`random.Random(seed)`) y `SimClock` inyectable (nunca `time.sleep`);
  - sin colisiones ni oclusiones.
- **Pulsos:**
  - el efecto sale **solo** de `PulseTable.placeholder().predict` (valores **ficticios**); fuera del
    rango medido no hay movimiento (`fuera_de_rango_medido: no se extrapola`), y por debajo del mínimo
    efectivo, tampoco;
  - se añade ruido gaussiano y la deriva de la tabla;
  - cada efecto se rotula con el origen de la tabla (`placeholder`).
- **Garra simulada:** cerrar (< 45°) sujeta solo un objeto dentro de una zona ficticia delante de la
  cámara; abrir (≥ 50°) lo deja en el suelo, y se cuenta como depositado si queda a ≤ 12 cm de un
  marcador.
- **Cámara** (`camera.py`):
  - pinhole aproximada de 320×240, 60° de campo y horizonte al 42 %, con la cámara a 5,5 cm del suelo
    (geometría **ficticia**);
  - produce los dataclasses reales `ObjectDetection`, `Marker` y `Observation`, que pasan por
    `PerceptBuilder` con `SIM_GRIP_ROI = (0,30, 0,58, 0,40, 0,37)`;
  - fallos inyectables: latencia en fotogramas, pérdidas, fotogramas atrasados, video congelado y
    reconexión;
  - el seguimiento asocia por verdad terreno: no es el `Tracker` real, que depende de `time.monotonic`.
- **Clasificador simulado** (`shapes.py`, `SimulatedShapeSource`):
  - consenso esquemático (`pendiente` → `confirmada`/`rechazada`/`incierta`/`insuficiente`);
  - tasa de error configurable y confusiones explícitas;
  - `confidence` siempre nulo (no se inventan confianzas);
  - modelo `SIMULATED_MODEL` ("simulado-no-cnn");
  - es un doble de prueba: **no es evidencia del rendimiento de la CNN**.
- **Puertos** (`ports.py`, `SimulatedPorts`):
  - cumplen estructuralmente `ObservationPort` y `MotionPort` (misma firma; sin `arm`/`verify`/
    `release`);
  - `submit_*` devuelven un `Future` ya completado con un `SimAck`; el ACK no prueba movimiento, y el
    efecto va aparte;
  - `stop` rechaza toda orden posterior.
- **Escenarios** (`scenarios.py`, cada uno con su prueba): `ciclo_feliz` (3 formas × 3 colores: el
  destino cambia con la forma y no con el color), `objetivo_perdido`, `distractor_rechazado`,
  `forma_incierta`, `cambio_de_generacion`, `video_congelado`, `fotograma_atrasado`,
  `error_clasificacion`, `presupuesto_agotado`, `acercamiento_reconocimiento` y `latencia_y_perdidas`.
  - **Consecuencia documentada de `error_clasificacion`:** si el clasificador etiqueta un cubo como
    cilindro, el sistema sigue sus reglas y lo deposita en *Cilindros*. La heurística no puede
    corregir un error consistente de la CNN; solo la calidad del modelo y del consenso lo evitan.
- **Conductor de pruebas** (`tests/test_simulation_conductor.py`): heurística + **doble determinista
  de la difusa** (proporcional; respeta `caps` y los mínimos efectivos) + puertos simulados. Construye
  `ActuationOutcome` con evidencia `visual` del fotograma posterior tras 0,3 s de asentamiento
  simulado. Como el Runner de M5, llama a `on_not_executed` cuando la difusa no mueve o falta el
  objetivo; `notify=False` ejercita solo el respaldo. **No es el Runner de M5.**

## 7. Qué debe cablear M6 (y lo que espera M5)

```python
from ai.percept import PerceptBuilder
from ai.heuristics import HeuristicMachine
from app.contracts import provenance_from_frame_source

builder = PerceptBuilder(x_target=autonomy["grip"]["x_target"] or 0.5,
                         grip_roi=tuple(config["vision"]["grip_roi"]))
percept = builder.build(result.observation, provenance_from_frame_source(frame.source),
                        shapes_by_track, content_digest)   # shapes: consenso de M2
decide = HeuristicMachine(autonomy, model=modelo_cargado)   # firma decide(percept, outcome, now)
decision = decide(percept, last_outcome, time.monotonic())
# El Runner de M5 detecta y llama decide.on_not_executed(decision, motivo, now) por sí solo.
decide.reset()   # única forma de salir de ABORTADO/COMPLETADO/PAUSADO (acción del operador)
```

- **`content_digest`:** M6 debe calcularlo (por ejemplo, SHA-256 truncado de los bytes del JPEG o de
  la imagen normalizada) para que la heurística y el Runner detecten video congelado. Si es `None`, no
  se detecta.
- **`builder.reset()`** al cambiar de sesión. El cambio de ámbito ya reinicia los contadores solo.
- **Simulación de extremo a extremo:** `build_scenario(...)` da `SimulatedPorts`, que se inyecta como
  `ObservationPort` y `MotionPort` del Runner real. Los resultados de `SimAck` deben convertirse a
  `ActuationOutcome` con la retroalimentación visual del Runner (§3.5 del plan).
- **Lo que espera M5:**
  - todo `ABORT` (también el de `PAUSADO`, `abort_reason` con el prefijo `pausa_por_cambio_de_ambito`)
    ⇒ STOP y fin;
  - debe pasar a `decide` el `ActuationOutcome` de **cada** orden ejecutada (repetirlo es inofensivo);
  - cuando una orden no se ejecuta, debe llamar a `on_not_executed` (el Runner de `8d67768` ya lo hace)
    y volver a llamar con un `Percept` **posterior**. Sin el gancho funciona el respaldo (§4.1).

## 8. Propuestas de ampliación de contrato (NO aplicadas; requieren `CONTRACT_VERSION = 2` y aprobación)

1. **Barrido de búsqueda:** `MOVE` con `profile="busqueda"` sin `track_id`/`marker_id`, solo giros y con
   presupuesto angular.
2. **Informar que no hubo pulso dentro del contrato:** `ActuationOutcome(kind="none")`. Hoy lo cubre el
   gancho opcional `on_not_executed` de M5 (§4.1); el contrato lo haría obligatorio.
3. *(Retirada en M4.1: VERIFICAR ya no retrocede, así que no hace falta un perfil `retroceso`.)*

## 9. Riesgos residuales y pendientes físicos

- **P0** (rueda que gira al encender): abierto y sin diagnosticar. Tampoco hay tabla de pulsos medida
  (P1), ni `settle`/latencia/reposo visual, ni `x_objetivo`/`grip_roi`/HSV con el montaje definitivo,
  ni prueba de STOP/heartbeat/Wi-Fi. **Sin ellos no hay movimiento autónomo en hardware real.**
- **Geometría de agarre** (`size_norm_far`/`grip`), **plan de garra y de depósito**, rango de depósito
  frente al marcador y método de las estaciones: **pendientes de medición**. Hoy solo existen ejemplos
  de simulación.
- **Verificación débil:** es visual y en el sitio, sin movimiento (§4.4). No distingue una figura
  soltada justo delante de una aún sujeta, y no confirma un agarre ni un depósito físico.
- **Errores de la CNN:** un error consistente de forma lleva la figura a otra estación (escenario
  `error_clasificacion`).
- **Simulación:** la geometría, la tabla, la garra y el seguimiento simulados son ficticios. Que un
  escenario se complete no predice el comportamiento físico.

## 10. Actualización 03/12/2026 — nota M10 (política de movimiento y secuencia del brazo)

Sin modificar `ai/heuristics.py` ni `ai/percept.py` (propiedad de M4), el módulo M10 (`feat/fase-12-parametros`, ver [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md)) añade en la capa de aplicación/control:

- **Sin laterales en automático (`app/motion_policy.py`):** al construir o cargar la configuración de autonomía, `izquierda` y `derecha` se retiran de todos los perfiles (`alineacion`, `aproximacion`, `final`, `marcador`), y el Runner añade defensa en profundidad abortando con `patron_lateral_prohibido_en_automatico`. Como `final` queda solo con `adelante`, `realign_ex` y `grip_ex_tolerance` se ajustan automáticamente (si no fueron fijados explícitamente) respecto al borde de `centrado` para realinear mediante giros.
- **Secuencia del brazo (`control/arm_sequence.py::ArmSequencer`):** envuelve a `HeuristicMachine` con la misma interfaz `DecidePort` + `NotExecutedListener`, moviendo la base a `35°` (detección) y `75°` (agarre) sin modificar la máquina de estados de M4.
- **Simulación de alineación (`simulation/alignment.py`):** añade barrido aislado de zona muerta angular (5,5° por defecto) con la tabla medida; sigue siendo evidencia exclusiva de simulación con HFOV ficticio de 60°.
