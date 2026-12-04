# Contratos de integración v1 (módulo M1) · ampliación v2 (M24b)

> **Contrato v2 (M24b, aprobado por la operadora el 04/12/2026).** `CONTRACT_VERSION = 2`, ampliación
> aditiva y retrocompatible (la construcción posicional v1 sigue funcionando):
>
> - `ActionKind.PULSE` («pulso fijo»): `Decision(..., caps=MotionCaps, motion=MotionRequest(pattern, ms))`,
>   sin `profile`. Patrones admitidos `PULSE_PATTERNS = (girar_derecha, atras, adelante)`; nunca laterales
>   ni `girar_izquierda`. `motion.pattern ∈ caps.allowed_patterns` y `motion.ms ≤ caps.max_ms`. El Runner
>   lo revalida: tabla medida sin extrapolar (`predict(...) is not None`), `≤ global_max_ms`,
>   `≥ min_effective_ms`, presupuestos por etapa, aprobación en «Paso a paso» y compuertas/sesión justo
>   antes de enviar. Resultado: `evidence="solo_tiempo"` con el fotograma posterior en `observed` y la
>   nota `pulso_fijo_efecto_no_clasificado_por_el_runner` (un ACK no prueba movimiento).
> - `ActionKind.MOVE` queda **intacto** (difusa, `track_id` o `marker_id`).
> - `BehaviorStage.BUSCAR_ESTACION`: búsqueda del ArUco de destino con la pieza sujeta.
> - `Decision.alternatives` (tupla, máx. `MAX_ALTERNATIVES = 5`): alternativas seguras ordenadas para
>   «Paso a paso»; solo en decisiones de actuación, sin anidamiento. `Decision.options` = principal +
>   alternativas.
> - `read_telemetry_line(line)`: lee registros JSONL v1 y v2 (`READABLE_CONTRACT_VERSIONS = (1, 2)`).

**Estado:** implementado y probado con fixtures sintéticos (`CONTRACT_VERSION = 1`; corrección M1.1
del 29/11/2026: `GateReport.warnings`, claves de runtime normativas y estado `pendiente` en el
adaptador, sin cambio de versión de los contratos). Este documento es
**normativo** para los agentes de M2–M7a: si el código y este texto difieren, se reporta la discrepancia
en lugar de improvisar. Cualquier ampliación o cambio de un contrato exige subir `CONTRACT_VERSION` y la
aprobación del usuario.

Archivos de M1: `app/contracts.py`, `app/contract_adapters.py`, `app/autonomy_config.py`,
`app/pulse_table.py`, `ai/preprocess.py` y sus pruebas (`tests/test_contracts.py`,
`tests/test_contract_adapters.py`, `tests/test_autonomy_config.py`, `tests/test_pulse_table.py`,
`tests/test_preprocess.py`, `tests/test_autonomy_publication_audit.py`).

Lo que M1 **no** hace: no implementa CNN, difusa, heurística, Runner ni percepción fusionada; no toca
`app/config.py` (schema 3), `app/models.py`, `control/**`, `hardware/**`, `ui/**` ni el firmware; no
crea `calibration/pulse_table.json` ni `autonomy.local.json`.

## 1. Reglas generales

1. **Contratos inmutables y válidos por construcción.** Todos son `@dataclass(frozen=True)` y se validan
   en `__post_init__`: `TypeError` si el tipo es incorrecto, `ValueError` si el valor está fuera de
   dominio (mensajes en español). Si una instancia existe, cumple sus invariantes.
2. **Propiedad de datos.** `frozen=True` no congela mapeos ni arrays, por eso:
   - `freeze_array(a)`: copia C-contigua con `writeable = False`.
   - `freeze_value(v)`: `Mapping` → `MappingProxyType` sobre copia profunda; `list`/`tuple`/`set` →
     `tuple`; `ndarray` → `freeze_array`; escalares y contratos tal cual; otro tipo → `TypeError`.
   - Modificar el objeto original después de construir **no** altera el contrato. Quien necesite
     modificar, copia.
   - Los contratos **no portan imágenes completas**: solo `CropRequest.crop` (un recorte pequeño).
3. **Telemetría.** `to_jsonable(obj)` (y el método `.to_jsonable()` de cada contrato) produce estructuras
   aptas para `json.dumps`: los arrays se resumen como `{"array": {"shape", "dtype", "sha256_16"}}`, los
   `Enum` se serializan por valor, los no finitos como `null` y se omiten las claves con aspecto de
   credencial (`password`, `api_key`, `secret`, `token`, `ssid`).
4. **Pureza.** `app/contracts.py` solo importa biblioteca estándar y NumPy. Ningún módulo nuevo importa
   `hardware`, `control`, `ui`, `dataset`, TensorFlow ni dependencias nuevas; `cv2` solo en
   `ai/preprocess.py` (comprobado por análisis estático en `tests/test_contracts.py`).
5. **Patrones por nombre.** Los contratos nunca contienen arreglos `[-1, 0, 1]`. Solo nombran uno de los
   seis `CORE_PATTERNS`; el Runner (M5) los resuelve desde `config["patterns"]`, la única fuente de
   verdad.
6. **Relojes.** Todos los instantes (`received_at`, `submitted_at`, `ack_at`, `now`) son
   `time.monotonic()` de la PC. `received_at` es el instante de **recepción**, no de captura (la cámara
   no da marca de captura). La edad se calcula al consumir: `identity.age(now)`; nunca se almacena.

## 2. Constantes

| Constante | Valores |
|---|---|
| `PROVENANCES` | `camara_real`, `simulacion`, `fixture_prueba` |
| `SHAPES` | `cubo`, `cilindro`, `prisma_triangular` |
| `CLASS_LABELS` | `SHAPES` + `no_objetivo` (la CNN puede además devolver `desconocido`) |
| `COLORS` | `rojo`, `verde`, `azul` (solo HSV; nunca deciden el destino) |
| `CORE_PATTERNS` | `adelante`, `atras`, `izquierda`, `derecha`, `girar_izquierda`, `girar_derecha` |
| `TRACK_STATES` | `sin_modelo`, `pendiente`, `insuficiente`, `incierta`, `rechazada`, `confirmada` |
| `PROFILES` | `busqueda`, `reconocimiento`, `alineacion`, `aproximacion`, `final`, `marcador` |
| `FUZZY_STATUSES` | `mover`, `zona_muerta`, `en_rango`, `precision_insuficiente`, `sin_datos` |
| `EVIDENCE` | `visual`, `solo_tiempo`, `ninguna` |
| `OUTCOME_STATUSES` | `ok`, `sin_efecto`, `sobrepaso`, `objetivo_perdido`, `rechazada`, `timeout`, `cancelada`, `video_congelado`, `frame_invalido` |
| `AUTONOMY_MODES` | `off`, `sombra`, `simulacion`, `propuesta`, `hardware` |
| `PULSE_MS_MIN`/`MAX` | 50 / 700 ms (mismos límites que `app/config.py`) |

`provenance_from_frame_source(source)` traduce `Frame.source` a `PROVENANCES`. Valores verificados en el
código el 29/11/2026: `camara_real` (por defecto de `Frame`, usado por la cámara) y `fixture_prueba`
(pruebas y scripts). `simulacion` queda reservado para el mundo simulado de M4. **Cualquier otro valor ⇒
`ValueError` (falla cerrada).**

## 3. Contratos

### 3.1 `ObservationIdentity`

- **Productor:** percepción fusionada (M4, `ai/percept.py`) a partir de `Frame`/`Observation`.
  **Consumidores:** todos.
- **Campos:** `generation` (texto no vacío = `Frame.generation`), `frame_id ≥ 0`, `vision_revision ≥ 0`,
  `received_at` finito ≥ 0, `provenance ∈ PROVENANCES`, `content_digest` opcional (1–64 hex en
  minúscula; sirve para detectar video congelado).
- **Propiedades:** `scope = (generation, vision_revision, provenance)`, el ámbito donde un `track_id`
  tiene sentido (el `Tracker` de `ai/perception.py` se reinicia al cambiar la generación);
  `age(now) = max(0, now − received_at)`.

### 3.2 `ModelIdentity`

`version` (texto), `sha256` (64 hex en minúscula del artefacto), `preprocessing_id` (de
`PreprocessSpec`). Dos modelos son el mismo si y solo si coinciden `sha256` **y** `preprocessing_id`
(`same_as`). Renombrar la versión no invalida un consenso; cambiar los pesos o el preprocesamiento sí.

### 3.3 `CropRequest` (percepción → CNN)

- **Productor:** M4/M6, con `ai.preprocess.crop_from_box`. **Consumidor:** clasificador (M2).
- `identity`, `track_id ≥ 1`, `box`, `crop` (BGR `uint8` H×W×3 no vacío, congelado), `crop_px > 0`
  (lado menor del recorte antes de reescalar).
- **`box = (x, y, ancho, alto)`**, en píxeles de la imagen normalizada, igual que
  `ObjectDetection.box` (`cv2.boundingRect`). No es `(x1, y1, x2, y2)`.
- **No tiene campo de color**: la independencia de color se garantiza por construcción.

### 3.4 `ShapeClassification` (CNN, un fotograma)

- **Productor:** M2. **Consumidor:** consenso temporal (M2, que produce `TrackShape`).
- `label ∈ CLASS_LABELS ∪ {desconocido}`; `probs`: claves ⊆ `CLASS_LABELS`, cada valor en [0, 1], suma
  1 ± 1e-3, y debe incluir la etiqueta si esta no es `desconocido`; `confidence` y `margin` en [0, 1];
  `accepted` booleano (una clasificación `desconocido` nunca es aceptada); `reason` no vacío; `model`;
  `inference_ms ≥ 0`.
- **Prohibido:** inventar confianzas sin un modelo válido. Sin modelo no se produce
  `ShapeClassification`: el `TrackShape` queda en `sin_modelo`.

### 3.5 `TrackShape` (consenso temporal) y reglas de reutilización

- **Productor:** consenso N/M de M2 (parámetros en `autonomy.local.json → classifier`).
  **Consumidores:** `TargetEstimate`, heurística, adaptador de UI.
- **Invariantes en construcción:**
  - `sin_modelo` ⇒ `model`, `label` y `confidence` nulos.
  - Cualquier otro estado ⇒ `model` no nulo.
  - `confirmada` ⇒ `label ∈ SHAPES`, `frames_agree ≥ 1`, `sources` no vacío.
  - `rechazada` ⇒ `label` es `no_objetivo` o nulo. `pendiente`/`insuficiente`/`incierta` ⇒ `label`
    nulo.
  - `frames_agree ≤ frames_seen`.
  - **Toda** fuente tiene el mismo `scope` que el `TrackShape`, en cualquier estado.
- **`is_valid_for(identity, track_id, model, now, max_age_s) → (bool, código)`.** El orden de
  comprobación es normativo; el primer fallo gana:

| # | Código | Condición |
|---|---|---|
| 1 | `sin_modelo` | `state == "sin_modelo"` |
| 2 | `track_distinto` | `track_id` distinto |
| 3 | `generacion_distinta` | `identity.generation` distinta |
| 4 | `revision_visual_distinta` | `identity.vision_revision` distinta |
| 5 | `procedencia_distinta` | `identity.provenance` distinta |
| 6 | `modelo_distinto` | `model` nulo o con otro `sha256` o `preprocessing_id` |
| 7 | `sin_fuentes` | `sources` vacío |
| 8 | `obsoleta` | `now − newest_received_at > max_age_s` |
| — | `ok` | todo coincide |

  **Nunca** se reutiliza una clasificación de otro track, generación, revisión visual, procedencia o
  modelo, ni una obsoleta. La heurística (I3 del plan) solo autoriza `RECOGER` con `confirmada`,
  etiqueta objetivo, mismo `track_id`, `is_valid_for(...) == (True, "ok")` e `in_grip_roi`.

### 3.6 `TargetEstimate`, `MarkerEstimate` y `Percept` (lo que ve la heurística)

- **Productor:** M4 (`ai/percept.py`, único dueño). **Consumidores:** heurística (M4), Runner (M5).
- `TargetEstimate`:
  - `track_id ≥ 1`; `color ∈ COLORS`; `box (x, y, ancho, alto)`.
  - `ex = (cx − x_objetivo)/(W/2)`, finito en [−2, 2]. `ex < 0` significa que el objeto está a la
    izquierda.
  - `size_norm = sqrt(area_ratio)` en [0, 1,5]; `bottom_y` en [0, 1].
  - `in_grip_roi`, `confirmed_frames ≥ 0`, `shape: TrackShape`.
- `MarkerEstimate`: `id ≥ 0`, `station` (texto o nulo), `ex`, `size_norm`, `valid`.
- `Percept`: `identity`, `targets` (sin `track_id` repetidos), `markers`, `perception_ms ≥ 0`. **Rechaza**
  (`ValueError`) cualquier objetivo cuyo `shape` tenga otra `generation`, `vision_revision` o
  `provenance` que `identity`, o cuyo `shape.track_id` difiera del `track_id`.

### 3.7 `Decision` (heurística → Runner/difusa)

- `BehaviorStage`: `INACTIVO`, `PAUSADO`, `BUSCAR`, `RECONOCER`, `ALINEAR`, `APROXIMAR`, `RECOGER`,
  `TRANSPORTAR`, `DEPOSITAR`, `VERIFICAR`, `COMPLETADO`, `ABORTADO`. Es nuevo y **no sustituye** a
  `ai.heuristics.Stage` (que pertenece a M4).
- `ActionKind`: `MOVE`, `SERVO`, `ENABLE_SERVO`, `WAIT`, `ABORT`, `DONE`.
- `MotionCaps(max_ms ∈ [50, 700], allowed_patterns)`: tupla no vacía, ⊆ `CORE_PATTERNS`, sin repetidos.
  Es un **tope**, no una duración.
- `ServoIntent(name ∈ {garra, base}, degrees ∈ [0, 180])`: el contrato solo valida el dominio. El rango
  calibrado (garra 35–60, base 35–115 en firmware) lo valida el Runner con `config["servos"]`. **Nota M10
  (03/12/2026):** sin cambiar `CONTRACT_VERSION = 1` ni el firmware, la capa de seguridad en Python
  (`app/config.py::servo_limits`/`check_servo_target`), el despachador y `RunnerSettings` imponen el rango
  lógico **base 35–90°** y **garra 35–60°** (intersección con `config["servos"]`), rechazando con mensaje
  claro cualquier objetivo fuera de ese rango. Además, `app/autonomy_config.py` incorpora la sección
  opcional `motion_policy` (compatibilidad hacia atrás en memoria); ver
  [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md).
- **Invariantes** (se rechaza todo lo que sobre o falte):
  - `MOVE` ⇒ `profile ∈ PROFILES`, `caps`, y `track_id` o `marker_id`. Solo `MOVE` lleva
    `profile`/`caps`.
  - `SERVO`/`ENABLE_SERVO` ⇒ `servo`. Solo estos lo llevan.
  - `ABORT` ⇒ `abort_reason`. Solo `ABORT` lo lleva.
  - La heurística no define duraciones.

### 3.8 Difusa: `FuzzyInput` → `FuzzyOutput`

- **Productor:** M3 (`ai/fuzzy.py`). **Consumidor:** Runner (M5).
- `FuzzyInput`:
  - `profile`; `ex`; `proximity` en [0, 1] o `None` (desconocida); `caps`.
  - `min_effective_ms`: patrón → ms, **solo** con los patrones utilizables de la tabla.
  - `last: LastMotion | None`.
- `FuzzyTrace`:
  - `memberships` (variable → término → grado en [0, 1]), `fired_rules` (`RuleFiring`),
    `pattern_scores` (≥ 0).
  - `centroid_ms`: centroide crudo o `None`.
  - `aggregated_summary`: números finitos.
  - `adjustments`: textos, p. ej. `elevado_a_minimo_efectivo` o `limitado_por_tope`.
- `MotionRequest(pattern ∈ CORE_PATTERNS, ms ∈ [50, 700])`.
- **Semántica de `FuzzyOutput(status, motion, trace)`:**
  - `status == "mover"` ⇔ `motion is not None`. **Nunca** existe un pulso de 0 ms: no mover se expresa
    con `motion=None` y un estado explícito.
  - `zona_muerta`: el error está dentro de la banda muerta y no conviene corregir.
  - `en_rango`: la etapa ya cumplió su objetivo (por ejemplo, alineado).
  - `precision_insuficiente`: el pulso mínimo efectivo medido para el patrón elegido supera el tope
    permitido (`caps.max_ms` o el límite por proximidad). **La duración no se infla**: no se mueve, y
    la heurística decide (otra etapa, otro patrón o aborto).
  - `sin_datos`: faltan entradas fiables, por ejemplo un patrón sin `min_effective_ms`.
  - Cuando hay movimiento: `pattern ∈ caps.allowed_patterns` y `min_effective_ms[pattern] ≤ ms ≤
    caps.max_ms` (lo prueba M3). Si el centroide queda por debajo del mínimo efectivo y el mínimo cabe en
    el tope, se eleva al mínimo y se anota `elevado_a_minimo_efectivo`.

### 3.9 `ActuationOutcome` y puertos

- **Productor:** Runner (M5). **Consumidores:** heurística (`last_outcome`) y telemetría.
- **Semántica:**
  - `accepted` es el ACK del firmware: **no prueba movimiento**. Un ángulo solicitado no es una
    posición medida y cerrar la garra no confirma agarre.
  - `evidence = visual` exige `observed`, un fotograma posterior validado, nuevo y de la misma
    generación.
  - `solo_tiempo`: solo se sabe que pasó el tiempo. `ninguna`: no hay evidencia.
  - `servo`/`enable` nunca tienen `evidence = visual` en v1 (no hay medición de posición del servo).
  - `accepted = False` ⇒ `status ∈ {rechazada, timeout, cancelada}`.
  - `drive` ⇒ `pattern` y `ms`, sin `servo`. `servo`/`enable` ⇒ `servo`, sin `pattern` ni `ms`.
  - `ack_at ≥ submitted_at`; `ex_delta ∈ [−4, 4]`; `proximity_delta ∈ [−1, 1]`.
- **Una orden fallida nunca se reenvía.** I2: no hay segunda orden sin un `ActuationOutcome` válido de
  la anterior.
- En `propuesta` con calibraciones pendientes, `notes` incluye obligatoriamente
  `retroalimentacion_no_calibrada` (§5.2).
- **Puertos (`Protocol`):**
  - `ObservationPort`: `latest_percept()`, `now()`. Es de solo lectura: el modo `sombra` no puede
    enviar ni detener.
  - `MotionPort`: `submit_drive(pattern, ms)`, `submit_servo(name, degrees)`, `enable_servo(name)`
    (devuelven `Future`) y `stop(reason)`. **No existen `arm`, `verify` ni `release`**: el armado lo
    autoriza el operador fuera del Runner (lo comprueban las pruebas).
- **`CycleRecord`** (JSONL en `logs/`): `mode`, `provenance`, `stage`, `cycle`, `started_at ≤
  finished_at`, y `decision`/`fuzzy`/`outcome`/`notes` opcionales. `to_jsonable()` añade
  `contract_version` y `duration_ms`; `to_json_line()` produce una línea JSON ordenada.

## 4. Adaptador `TrackShape → Observation` (`app/contract_adapters.py`)

`observation_with_classification(observation, target_shape, valid)` devuelve una **nueva**
`Observation` (`dataclasses.replace`; `app/models.py` no cambia):

| Caso | `shape` / `predicted_class` / `confidence` / `destination` | `classification_state` |
|---|---|---|
| `target_shape` nulo, o su `model` es nulo (estado `sin_modelo`) | nulos | `sin_modelo` |
| Hay modelo pero `valid=False` (obsoleto, otro modelo, otra generación…) | nulos | `pendiente` |
| Hay modelo pero el ámbito difiere de la observación (generación, revisión o `track_id`) | nulos | `pendiente` |
| Válido, sin confirmar (`pendiente`, `insuficiente`, `incierta`, `rechazada`) | nulos | estado del `TrackShape` |
| Válido y `confirmada` | forma, forma, confianza media, estación | `confirmada` |

`valid` debe ser el resultado de `TrackShape.is_valid_for(...)`. Como defensa adicional, el adaptador
compara el ámbito con la observación. `sin_modelo` se reserva para la ausencia real de modelo; un
consenso no reutilizable con modelo cargado se muestra como `pendiente` (hace falta un consenso nuevo) y
**nunca** expone forma, confianza ni destino. El destino sale **solo de la forma**
(`destination_for_shape`): `config["aruco"]` da forma → id (cubo 0, cilindro 1, prisma 2) y
`ai.perception.STATIONS` da id → estación ("Cubos", "Cilindros", "Prismas triangulares"). Las tablas no
se duplican y el color HSV nunca interviene.

## 5. Configuración privada de autonomía (`app/autonomy_config.py`)

- **Archivo:** `autonomy.local.json` en la raíz del proyecto, **ignorado por Git** (`autonomy.local.json`
  y `autonomy.local.*`) y **privado para el auditor** (`scripts/audit_publication.py::private_path`). Va
  aparte porque `app/config.py::validate` exige el conjunto exacto de claves del schema 3.
- **API:**
  - `defaults()`.
  - `validate(c, app_simulation=None)`.
  - `load(path=LOCAL, app_simulation=None)`: archivo ausente ⇒ `defaults()`. **Nunca escribe** y
    rechaza leer `config.local.json`.
  - `save(c, path=LOCAL)`: escritura atómica con temporal más reemplazo; solo bajo llamada explícita;
    se niega a escribir `config.local.json`.
  - `gate_report(cfg, app_config, pulse_table, runtime=None) → GateReport(blockers, allowed,
    warnings=())`: pura. `allowed ⇔ not blockers`; `warnings` nunca impide operar.
  - `needs_uncalibrated_note(report)`: verdadero si alguna calibración de `CALIBRATION_WARNINGS`
    sigue en `report.warnings`.
- **Esquema 1:**
  - Claves exactas; las desconocidas, los tipos incorrectos (los booleanos no valen como números) y
    los valores fuera de rango dan `ValueError`.
  - Los valores por defecto son **políticas iniciales no calibradas**, no mediciones.
  - `fuzzy` y `heuristic` son mapeos opacos: JSON sin secretos, que validan M3 y M4.
  - `grip.x_target` es una fracción del ancho en [0, 1].
  - `grip.calibrated = true` exige `x_target`, `size_norm_far < size_norm_grip`.
- **Coherencia de modo:**
  - `hardware` exige `hardware_allowed: true`, siempre.
  - Con `app_simulation` conocido: `simulacion` solo con simulación activa, y `hardware` solo con
    simulación inactiva.
  - `propuesta` es válido en ambos casos.
- **Bloqueos de `gate_report`.** Lista todos los bloqueos, sin cortocircuito:
  - `off` → `modo_off`.
  - `sombra` → solo comprueba la coherencia de modo (no mueve nada).
  - `simulacion` o `propuesta` en simulación → solo exige una tabla de pulsos con patrones utilizables
    (`placeholder` admitida).
  - `propuesta` o `hardware` con robot real:
    - bloqueos en ambos modos: `tabla_pulsos_ausente`, `tabla_pulsos_placeholder_con_hardware_real`,
      `tabla_pulsos_sin_patrones_utilizables`, `hardware_no_permitido` y todas las claves de runtime
      (tabla siguiente);
    - calibraciones (`CALIBRATION_WARNINGS`): `settle_sin_calibrar`, `latencia_camara_sin_calibrar`,
      `reposo_visual_sin_calibrar`, `x_objetivo_nulo`, `agarre_sin_calibrar`, `min_crop_px_nulo`.
      En **`hardware` bloquean**. En **`propuesta` son `warnings`**: el nivel N5 las mide precisamente
      en `propuesta`, con un humano aprobando cada pulso, así que exigirlas calibradas antes sería
      circular;
    - sin `runtime` ⇒ `estado_de_ejecucion_no_evaluado`; `runtime` que no es mapeo ⇒
      `estado_de_ejecucion_invalido`; claves desconocidas ⇒
      `estado_de_ejecucion_con_claves_desconocidas`; cualquier clave ausente o distinta de `True`
      (incluidos `1` o `"si"`) bloquea con su código.
  - `off`, `sombra` y `simulacion` (y `propuesta` en simulación) nunca producen `warnings`.
  - Entradas inválidas ⇒ `configuracion_autonomia_invalida` o
    `configuracion_aplicacion_sin_simulation`.
  - `gate_report` **no arma ni autoriza**: el Runner la vuelve a evaluar inmediatamente antes de cada
    pulso aprobado.

### 5.1 Claves de runtime (normativas)

M5 (Runner) y M6 (UI) **deben** aportar exactamente estas claves en `runtime`, con valor booleano
`True` solo cuando la condición se ha comprobado en ese instante. Son obligatorias en `propuesta` y en
`hardware` con robot real (`RUNTIME_CHECKS`):

| Clave | Significa `True` | Código de bloqueo si no es `True` |
|---|---|---|
| `sesion_armada` | Sesión armada por el operador con autorización vigente de un solo uso | `sesion_no_armada` |
| `estado_remoto_fresco` | Estado del ESP32 fresco y en reposo | `estado_remoto_no_fresco_o_en_movimiento` |
| `video_fresco_camara_real` | Fotograma fresco con procedencia `camara_real` | `video_no_fresco_o_no_camara_real` |
| `sin_captura_dataset` | No hay captura de dataset en curso | `captura_de_dataset_activa` |
| `sin_stop_pendiente` | No hay STOP pendiente | `stop_pendiente` |
| `confirmacion_ui` | El operador confirmó explícitamente en la UI | `sin_confirmacion_explicita_en_ui` |
| `p0_contenido` | La rueda que gira al encender (P0) está resuelta o contenida (corte físico accesible) | `p0_no_resuelto_ni_contenido` |

Desde M1.1, `p0_contenido` también es obligatoria en `propuesta` con robot real, no solo en `hardware`.

### 5.2 Nota obligatoria `retroalimentacion_no_calibrada`

Mientras `gate_report` devuelva en `warnings` alguna calibración (`needs_uncalibrated_note(report)`
es verdadero), **M5 debe añadir la nota `retroalimentacion_no_calibrada`**
(`UNCALIBRATED_FEEDBACK_NOTE`) a `notes` de **todo** `ActuationOutcome` producido en `propuesta`. Esto
incluye drive, servo y enable, y cualquier estado. Consecuencias normativas:

- Un resultado con esa nota no sirve como evidencia calibrada de efecto: sus `ex_delta` y
  `proximity_delta` se registran para medir (N5), no para validar el comportamiento autónomo.
- `hardware` nunca la necesita, porque con cualquier calibración pendiente está bloqueado.
- La nota se calcula con el `GateReport` reevaluado inmediatamente antes del pulso, no con uno anterior.

## 6. Tabla de pulsos (`app/pulse_table.py`)

- **Archivo de datos:** `calibration/pulse_table.json`, generado por M7a a partir de mediciones
  manuales. M1 no lo crea.
- **Esquema 1:**
  - Claves exactas: `source` (`placeholder` o `measured`), `date` (AAAA-MM-DD), `operator`, `surface`,
    `battery_note`, `effect_threshold {cm, deg}` y `measurement_resolution {cm, deg}`.
  - `patterns` contiene **exactamente los seis** `CORE_PATTERNS`, independientes. Las cuatro diagonales de
    `config["patterns"]` no se admiten en v1.
  - Cada patrón tiene `unit` (`cm` en traslaciones y `deg` en giros; la deriva siempre en cm),
    `min_effective_ms` y `points [{ms, n, mean, std, drift_mean, drift_std}]`.
- **Validación:**
  - `ms` estrictamente crecientes y en [50, 700].
  - `n ≥ 1`, o `n ≥ 3` si es `measured`.
  - Desviaciones ≥ 0.
  - `min_effective_ms` en [50, 700] y **dentro del rango medido**, o `null`. `null` significa patrón no
    utilizable: nunca se inventa un valor.
- **API:**
  - `PulseTable.load(path)` (solo lectura) y `PulseTable.placeholder()`, que da valores **ficticios**
    rotulados, solo para simulación y pruebas.
  - `.source`, `.min_effective_ms(p)`, `.usable_patterns()`, `.measured_range(p)`.
  - `.predict(p, ms) → Prediction | None`: interpolación lineal **solo dentro del rango medido**
    (`exact` y `effective = ms ≥ min_effective_ms`). Fuera del rango o con un patrón no utilizable
    devuelve `None`: **nunca extrapola**.
  - `.allowed_for(app_simulation)`: `placeholder` solo con simulación activa.

### 6.1 Extensión compatible v2 (M7a, 02/12/2026)

`schema_version` admite 1 y 2. `PulseTable.placeholder()` conserva el esquema 1
y exactamente sus valores ficticios. En v1 ambas cifras de deriva son obligatorias
y numéricas. En v2 `drift_mean` y `drift_std` pueden ser ambos `null`: deriva no
medida. Un null suelto es inválido. La interpolación de deriva solo se realiza si
ambos extremos la tienen; un extremo desconocido produce ambos campos `None`.
No cambian unidades, n≥3 en measured, orden de ms, no extrapolación ni validación
de mínimos. Un patrón sin mediciones admite `points: []`, `min_effective_ms: null`.

Solo v2 permite `notes` opcional: lista de hasta 20 textos, cada uno de hasta 200
caracteres. `Prediction.drift_mean/drift_std` son `float | None`. El simulador usa
cero únicamente para integrar la pose cuando falta deriva y deja constancia en
`MotionEffect.note = "deriva_no_medida"`; conserva moved/effective.

El conversor `scripts/pulse_calibration.py` genera el archivo measured desde el CSV
versionado, con salida determinista y reemplazo atómico; `--dry-run` solo informa,
`--force` autoriza sustituir un archivo existente. Una tabla measured no calibra
otras compuertas: hardware_allowed, P0, settle, latencia, reposo y geometría de
agarre conservan sus reglas. Véase [informe físico](CALIBRACION_FISICA_2026_12_02.md).

### 6.2 Referencias de brazo y contacto

`app/physical_measurements.py::load` lee `calibration/medidas_fisicas.json`
(schema 1, claves/tipos/rangos exactos, mapeos inmutables, sin escritura).
La integración completa `heuristic.grip_contact_deg` solo si la clave falta en
la configuración privada; un valor explícito manda, también en simulación.
El mapa opcional usa figuras conocidas y enteros 35–60; `grip_squeeze_deg` es
entero 0–5, por defecto 0 (apriete no validado). Contacto menos apriete determina
el cierre de esa figura, siempre dentro del rango y menor que apertura. Sin mapa
para la figura se conserva `grip_plan`; plan nulo con cámara real sigue exigiendo
espera explícita. No se marca grip.calibrated ni se completa geometría visual.
Ángulo ordenado, ACK y cierre no representan posición ni agarre confirmado.

## 7. Recorte y entrada del clasificador (`ai/preprocess.py`)

- `crop_from_box(normalized_bgr, box, margin) → (crop, (x1, y1, x2, y2))`: usa
  `ai.transforms.crop_bounds(box, (ancho, alto), margin)` y devuelve una **copia** de
  `normalized[y1:y2, x1:x2]`. Es idéntico a la derivación de `dataset/capture.py` con
  `config["vision"]["crop_margin"]` (paridad probada sobre el fixture `tests/vision_fixtures.scene`). Un
  recorte vacío da `ValueError`.
- `PreprocessSpec(size=64, channels="gray", pad="constant", interpolation="area")` está congelado.
  `preprocessing_id = "pp1-" + sha256(campos + versión)[:16]` es estable y cambia si cambia cualquier
  campo. El canal por defecto es gris (estrategia v3); M2 compara con `rgb` en validación.
- `classifier_input(crop, spec)` devuelve `float32 (size, size, C)` en [0, 1]:
  - gris o RGB (convierte desde BGR);
  - relleno a cuadrado **centrado** que conserva la proporción (negro o `replicate`);
  - reescalado con la interpolación del `spec`.
  - Es determinista, sin aleatoriedad ni superposiciones.
- M2 debe usar **esta misma función** al entrenar y al inferir, y guardar `preprocessing_id` en
  `models/<versión>/metadata.json`.

## 8. Propiedad de archivos

Tabla del plan v2 §6, con la fila M0b de la adenda v3. Un archivo tiene un solo dueño; editar uno ajeno
exige declararlo en el informe del módulo.

| Módulo | Archivos de los que es **único dueño** |
|---|---|
| M0 | `dataset/inventory.py`, `scripts/dataset_inventory.py`, `tests/test_dataset_inventory.py`, `docs/INVENTARIO_DATASET.md` |
| M0b (v3) | `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py`, `tests/test_labels.py`, `tests/test_review_tool.py`, `tests/test_review_ui.py`, `docs/REVISION_ETIQUETAS.md` (+ edición mínima `dataset/tools.py::split_sessions` y gancho de pestaña) |
| M1 | `app/contracts.py`, `app/autonomy_config.py`, `app/pulse_table.py`, `app/contract_adapters.py`, `ai/preprocess.py`, `.gitignore`, `scripts/audit_publication.py` (solo la lista de privados), `tests/test_contracts.py`, `tests/test_contract_adapters.py`, `tests/test_autonomy_config.py`, `tests/test_pulse_table.py`, `tests/test_preprocess.py`, `tests/test_autonomy_publication_audit.py`, `docs/CONTRATOS_INTEGRACION.md` |
| M2 | `training/**`, `ai/cnn_classifier.py`, `ai/classifier.py`, `requirements-train.txt`, `scripts/train_*`, `tests/test_cnn_*` |
| M3 | `ai/fuzzy.py`, `ai/fuzzy_rules.py`, `scripts/export_fuzzy_curves.py`, `tests/test_fuzzy.py` |
| M4 | `ai/heuristics.py`, **`ai/percept.py`**, `simulation/**`, `tests/test_heuristics.py`, `tests/test_simulation_*` |
| M5 | `control/autonomy.py`, `control/command_dispatcher.py`, `control/safety.py`, `control/controller.py`, `app/models.py` (solo `Command`), `tests/test_autonomy*.py`, `tests/test_dispatcher.py` |
| M6 | `app/application.py`, `ui/**` (excepto los archivos de M0b), `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`, scripts de validación de integración |
| M7a | `scripts/pulse_calibration.py`, `tests/test_pulse_calibration.py` |

**Nota de nombres:** el patrón `tests/test_autonomy*.py` de M5 también coincide con los archivos de M1
`tests/test_autonomy_config.py` y `tests/test_autonomy_publication_audit.py`. Esos dos son de **M1**; M5
no debe editarlos (su prefijo propio puede ser, por ejemplo, `tests/test_autonomy_runner*.py`).

## 9. Ejemplo mínimo de uso (simulación)

```python
from app.contracts import *
from app.pulse_table import PulseTable

ident = ObservationIdentity("g1", 42, 3, 100.0, "simulacion")
model = ModelIdentity("v1", "a" * 64, "pp1-0011223344556677")
shape = TrackShape(7, "g1", 3, "simulacion", model, "confirmada", "cubo", 0.92, 3, 4, 70, (ident,))
ok, code = shape.is_valid_for(ident, 7, model, now=100.2, max_age_s=0.8)   # (True, "ok")
percept = Percept(ident, (TargetEstimate(7, "rojo", (300, 200, 60, 60), -0.1, 0.25, 0.6,
                                         False, 4, shape),), (), 5.0)
caps = MotionCaps(200, ("girar_izquierda", "girar_derecha"))
table = PulseTable.placeholder()          # FICTICIA: solo con simulación activa
assert table.allowed_for(True) and not table.allowed_for(False)
table.predict("girar_izquierda", 150)    # interpolado; fuera del rango medido devuelve None
```
