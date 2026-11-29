# Plan técnico integrado v2 — Fases 04 a 09 (Robot Inteligente 4WD)

> **Nota (29/11/2026):** este es el plan v2. La estrategia incremental con figuras rojas, los perfiles de cobertura, el módulo M0b y el calendario real están en `PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md`, que **prevalece** donde se contradicen. Los prompts están en `prompts/`; el SHA base vigente es `ce1fcaf` (el v2 se escribió sobre `d32efa3`).

**Versión:** 2 · 27/11/2026, ~11:00 (México centro) · **Base de código revisada:** `feat/fase-03-vision` @ `d32efa3` · **Entrega:** 30/11/2026 (objetivo interno 29/11)
**Estado:** aprobado por el usuario en arquitectura, contratos, Mamdani+centroide, entorno de entrenamiento separado, ONNX+OpenCV como ruta preferente y acercamiento de reconocimiento (inicialmente en simulación). Esta versión incorpora sus 9 correcciones. Nada de lo descrito está implementado salvo lo marcado como *existente*.

**Documentos de implementación asociados:** `prompts/PROMPT_M0_INVENTARIO_DATASET.md` · `prompts/PROMPT_M1_CONTRATOS.md` (este último contiene la especificación normativa campo a campo de los contratos).

## 0. Registro de cambios respecto a la v1

| # | Cambio | Origen |
|---|---|---|
| 1 | **Propietario exclusivo de sesión** (`session_owner`) y cambios en `command_dispatcher.py`, `safety.py`, `controller.py` y `Command`; **M5 es dueño del despachador** | Corrección 1 y 8 |
| 2 | Identidad de observación ampliada (revisión visual, procedencia, resumen de contenido); reglas de no reutilización de clasificaciones; política de propiedad de datos (copias + solo lectura) | Corrección 2 |
| 3 | Mamdani/centroide con **duración calculada por defuzzificación continua**; estados `zona_muerta`, `en_rango`, `precision_insuficiente`; el pulso mínimo efectivo nunca se infla por encima del tope | Corrección 3 |
| 4 | **Calibración de pulsos sin dependencia circular**: se mide con los controles manuales existentes y la tabla medida habilita después `propuesta` y `hardware`. Seis patrones independientes | Corrección 4 |
| 5 | Retroalimentación visual endurecida: tiempo + identidad + reposo visual + detección de video congelado; evidencia etiquetada (`visual`/`solo_tiempo`/`ninguna`); tabla de pruebas obligatorias | Corrección 5 |
| 6 | Semántica estricta de modos y de aborto (sombra no puede ni detener ni tocar una sesión ajena); revalidación inmediata antes de cada pulso aprobado en `propuesta`; cada aprobación vale para un solo pulso | Corrección 6 |
| 7 | **Dataset:** la ruta real se toma de `dataset_dir` (el valor por defecto `dataset` es la carpeta del *código*, con datos en `images/`, `metadata/`, `derived/`); respaldo y inventario estrictamente de solo lectura; **sin mínimo de imágenes definido todavía**; generalización por color sin usar el conjunto de prueba | Corrección 7 |
| 8 | Un único dueño por archivo (`ai/percept.py` → M4); **worktrees separados** por agente | Corrección 8 |
| 9 | Orden de prioridades fijado; infraestructura secundaria acotada | Corrección 9 |
| 10 | **Hallazgo de la revisión de código:** `app/config.py::validate` exige que el conjunto de claves sea exactamente `set(defaults())`. Una sección `autonomy` dentro de `config.local.json` **haría fallar la carga**. La configuración de autonomía irá en un archivo privado propio (`autonomy.local.json`) | Revisión |
| 11 | **Hallazgo:** `consistent()` llama a `recover()`, que reescribe archivos y borra journals. `originals()`, `review()` y `split_sessions()` lo usan; `split_sessions()` además escribe. **El inventario no puede usarlas.** Abrir la aplicación también ejecuta `recover()` al construir `DatasetCapture` (comportamiento existente, no nuevo) | Revisión |
| 12 | Retirado el comando `Compress-Archive -Path dataset\*` del Anexo A de la v1: incluía el código Python y no respetaba un `dataset_dir` personalizado. Lo sustituye la herramienta de respaldo de M0 | Revisión |

## 1. Principios de integración

1. Una sola aplicación Python. Los módulos hablan con dataclasses definidas en `app/contracts.py` (M1). `Observation` y `Frame` no cambian; `Command` solo gana campos con valor por defecto (M5).
2. Lógica pura / E/S aislada: fusión de percepción, difusa y heurística son puras (reloj como argumento). Solo el **Runner** (M5) tiene E/S y solo a través de un puerto de movimiento restringido.
3. Un único emisor y un único despachador. No existe segundo despachador ni segunda autoridad de movimiento. El contador de secuencias `Dispatcher.seq` sigue siendo único.
4. "No recoger una forma no confirmada": defensa en profundidad (heurística, Runner, pruebas de propiedades).
5. Nada de datos ficticios en hardware. Sin modelo válido: "Figura pendiente de clasificación CNN".
6. Firmware, pines, patrones, límites, heartbeat, watchdog, recuperación 03.3-C y STOP prioritario: intactos.
7. Sin dependencias nuevas en la aplicación (solo biblioteca estándar, NumPy y OpenCV ya instalados). TensorFlow/Keras solo en `.venv-train`.

## 2. Arquitectura de ejecución

```mermaid
flowchart TD
    CAM[Frame fresco] --> PER[Perception.process: HSV, filtros, tracks (existente)]
    PER --> CROP[ai/preprocess: recorte con crop_bounds existente]
    CROP --> CNN[Trabajador de clasificación: ShapeClassification]
    CNN --> CONS[Consenso temporal: TrackShape con fuentes y antigüedad]
    PER --> PCT[ai/percept.build_percept: Percept]
    CONS --> PCT
    PCT --> RUN
    subgraph RUN[Runner (M5): único con E/S, solo vía MotionPort]
      H[Heurística: Decision] --> F[Difusa Mamdani: FuzzyOutput]
      F --> CAL[Tabla de pulsos: mínimo efectivo, rango medido]
      CAL --> SUB[submit owner=autonomo]
      SUB --> WAIT[Fin lógico + asentamiento + latencia de cámara]
      WAIT --> OBS[Frame posterior válido + reposo visual]
      OBS --> OUT[ActuationOutcome]
      OUT --> H
    end
    SUB --> SAFE[Dispatcher único + Safety + firmware]
```

Hilos: cámara → percepción (existentes) → **clasificación** (nuevo, último recorte de tracks candidatos, ≤ 5 Hz, resultados descartados si cambia track/generación/revisión/modelo) → **Runner** (nuevo, un hilo, cancelable, con latido propio de salud).

## 3. Contratos (resumen; texto normativo en `prompts/PROMPT_M1_CONTRATOS.md`)

### 3.1 Mapa

| Contrato | Productor → consumidor | Notas clave |
|---|---|---|
| `ObservationIdentity` | percepción → todos | generación, `frame_id`, `vision_revision`, `received_at` (monotónico, **recepción**), `provenance` (`camara_real`/`simulacion`/`fixture_prueba`), `content_digest` |
| `CropRequest` | percepción → CNN | recorte congelado; **no incluye el color** (independencia de color por construcción) |
| `ShapeClassification` | CNN → consenso | un frame; identidad del frame + `ModelIdentity` |
| `TrackShape` | consenso → heurística | estado, etiqueta, `sources` (identidades de los frames que lo originaron), antigüedad, modelo, revisión visual; `is_valid_for(...)` |
| `TargetEstimate`, `MarkerEstimate`, `Percept` | `ai/percept.py` (M4) → heurística | `ex` normalizado, `size_norm`, `bottom_y`, `in_grip_roi`; la edad se calcula al consumir |
| `Decision` | heurística → Runner | etapa, perfil difuso, topes, intención de servo; **sin duraciones** |
| `FuzzyInput`/`FuzzyOutput`/`FuzzyTrace` | Runner ↔ difusa | estados `mover`/`zona_muerta`/`en_rango`/`precision_insuficiente`; traza completa |
| `ActuationOutcome` | Runner → heurística | ACK ≠ movimiento; `evidence`: `visual`/`solo_tiempo`/`ninguna` |
| `ObservationPort`, `MotionPort` | Runner ↔ aplicación | **`MotionPort` no tiene `arm`, `verify` ni `release`** |
| `CycleRecord` | Runner → `logs/` | telemetría JSONL con procedencia y modo |

### 3.2 Identidad y reutilización

- Un `Percept` y todo lo que se funde en él comparten `ObservationIdentity`. El `track_id` solo identifica algo dentro de `(generation, vision_revision)`, porque el seguimiento se reinicia con cada generación (`Perception.process`).
- `TrackShape.is_valid_for(identity, track_id, model, now, max_age_s)` devuelve `(False, motivo)` si difiere el **track**, la **generación**, la **revisión/perfil visual**, el **modelo** (SHA-256), la **procedencia**, o si el frame más reciente que lo originó es **obsoleto**. Un cambio de modelo o de revisión visual reinicia el consenso.
- Una clasificación atrasada (resultado que llega después de que el track cambió o se perdió) se descarta; nunca se asocia al track vigente.

### 3.3 Propiedad de datos

`dataclass(frozen=True)` no es inmutabilidad profunda. Política:
1. Cada contrato normaliza en `__post_init__`: mapeos → `MappingProxyType` sobre **copia propia** (recursivo); secuencias → `tuple`; arrays → **copia** C-contigua con `writeable=False`.
2. Los contratos no portan imágenes completas; solo recortes pequeños. Quien necesite modificar, copia.
3. Un recorte congelado es una convención verificada por pruebas (la bandera de escritura puede reactivarse en un array que posee su memoria); la seguridad real descansa en que nadie conserva referencia al búfer original.
4. Para telemetría, `to_jsonable()` omite arrays (los resume por forma, tipo y huella).

### 3.4 Difusa (Mamdani + centroide)

- **Entradas:** `ex` (error horizontal normalizado, `x_objetivo` calibrado), `proximity` (0 lejos … 1 en rango), contexto `last` (histéresis) y `min_effective_ms` por patrón (de la tabla medida).
- **Salidas:** patrón (por activación de reglas) y **duración continua por centroide** del consecuente agregado, sobre un universo discretizado `[0, tope]`. No selecciona entre duraciones fijas.
- **Duración efectiva:** `ms = centroide` → si `ms < min_efectivo(patrón)` y `min_efectivo ≤ tope(etapa, proximidad)`, se eleva al mínimo efectivo **registrándolo en la traza**; si `min_efectivo > tope` → **no se mueve** y se devuelve `precision_insuficiente` (la duración nunca se infla por encima del tope). Si la magnitud inferida es despreciable frente al mínimo efectivo → `zona_muerta`. Nunca se emite 0 ms.
- **Histéresis y zona muerta:** umbral de entrada menor que el de salida; si el signo del error se invierte tras el pulso anterior se reduce el tope siguiente (anti-oscilación).
- **Progresividad:** las reglas acortan al aumentar la proximidad y el tope por perfil decrece con la proximidad.
- **Traza:** pertenencias de cada variable, reglas disparadas con grado de cada antecedente y fuerza, resultado agregado resumido, centroide, ajustes aplicados.

### 3.5 Retroalimentación visual

Un pulso se considera observado solo si el frame cumple **todo**:
1. **Tiempo:** `received_at ≥ t_fin_pulso_conservador + settle + L_cam`, con `t_fin_pulso_conservador = instante en que regresó el ACK + ms` (el firmware empezó a contar antes).
2. **Identidad:** misma generación y revisión visual, `frame_id` mayor, track reasociado de forma explícita.
3. **No congelado:** `content_digest` distinto del frame previo cuando se esperaba movimiento; ≥ *k* frames idénticos → `video_congelado` y aborto.
4. **Reposo visual:** dos frames válidos consecutivos con desplazamiento del objetivo por debajo de ε.
`settle`, `L_cam` y ε **se miden** (compuerta física); hasta entonces son valores conservadores marcados `no calibrado` y bloquean `hardware`.
- **Servos:** sin retroalimentación de posición. El asentamiento se calcula con el firmware (≤ 2° por 65 ms, 200 ms final, 800 ms de activación), con peor caso si no hay referencia aceptada. La evidencia de un servo es `solo_tiempo`; **el cierre de garra nunca se presenta como agarre confirmado**. Una estimación visual no se presenta como medición física.

### 3.6 Configuración de autonomía

Archivo privado **`autonomy.local.json`** (nuevo, ignorado por Git, añadido al auditor de publicación), cargado por `app/autonomy_config.py`. Ausente ⇒ valores por defecto con `mode: "off"` y `hardware_allowed: false`. La carga **nunca escribe**. `app/config.py` y el schema 3 de visión no cambian. Incluye modo, `hardware_allowed`, límites y presupuestos, parámetros de retroalimentación (`settle_ms`, `camera_latency_ms`, banderas de calibración), clasificador (consenso N/M, umbrales, `min_crop_px`, ruta del modelo), geometría de agarre (`x_objetivo`, tamaños) y secciones opacas para difusa. `autonomy.mode` se valida contra `config["simulation"]`: `simulacion` solo con simulación activa; `hardware` solo con simulación inactiva.

### 3.7 Tabla de pulsos

`calibration/pulse_table.json` con **seis patrones independientes** (`adelante`, `atras`, `izquierda`, `derecha`, `girar_izquierda`, `girar_derecha`). Por patrón y por duración: `n`, media, dispersión, deriva (media/dispersión), unidad (cm o grados) y resolución de medición; además `min_effective_ms`, batería, superficie, fecha, operador y `source` (`placeholder` | `measured`). Reglas: no se extrapola fuera del rango medido; `placeholder` solo con la aplicación en simulación; `measured` exige `n ≥ 3` por punto.

## 4. Sesión, propietario y seguridad (M5)

### 4.1 Estado actual verificado en el código

- `Dispatcher._execute("arm")` solo permite armar si `safety.mode == "manual"` y fija el estado "Armado manual explícitamente".
- El heartbeat lo genera `Dispatcher._run` con `Command("heartbeat")` (propietario `manual` por defecto) y pasa por `_execute` → `Safety.require(owner, gen)`.
- `Safety.require` exige `owner == self.mode` **y** `owner == "manual"`. Es decir, hoy ni un propietario autónomo ni su heartbeat pueden existir.
- La UI envía `Command(action, params)` desde `app/application.py::command` (propietario `manual`); `Controller.drive` también.
- `Dispatcher.seq` es el único contador de secuencias (se reinicia en cada armado). STOP no pasa por la cola ni por `require`.
- `Controller.change_mode` hace `stop()` si hay conexión, sesión o actividad; `Controller.tick` renueva `controller_at`.
- `test_modes_are_exclusive` (tests/test_dispatcher.py) comprueba, tras cambiar a modo `dataset`, que no se puede armar y que `start_autonomous()` lanza `NotImplementedError`.

### 4.2 Diseño: propietario exclusivo de sesión

- **`Safety.session_owner: str | None`.** Se fija únicamente al aceptarse un `arm`; se pone a `None` en **todas** las rutas de `invalidate()` (STOP, cambio de modo, pérdida de enlace, caducidad de lease, cierre).
- **Mapa modo → propietario:** `manual → "manual"`, `automatico → "autonomo"`, `dataset → ninguno`.
- **`Safety.require(owner, generation)`:** exige `connected`, sesión viva, misma generación, `owner == session_owner` **y** `OWNER_FOR_MODE[mode] == owner`. Manual y autónomo son mutuamente excluyentes: durante una sesión autónoma las órdenes manuales se rechazan (STOP sigue disponible), y viceversa.
- **Armado:** `Command("arm", owner=X)` solo si `OWNER_FOR_MODE[mode] == X`. Para `X == "autonomo"` se exige además una **autorización de armado de un solo uso** emitida por `Controller.authorize_autonomous_arm(...)` tras confirmación explícita del operador en la UI: ligada a la generación vigente, con caducidad corta, consumida por el despachador. Además deben cumplirse las compuertas de la sección 4.3. **El Runner nunca recibe esa capacidad.**
- **Heartbeat:** `Command("heartbeat", owner=safety.session_owner)`; mantiene el contador `seq` único y la política 03.3-C.
- **Salud del Runner:** durante una sesión autónoma, `Controller.tick` solo renueva `controller_at` si el Runner reportó actividad reciente. Si el Runner se cuelga, el lease caduca y el supervisor existente detiene la sesión. El Runner reporta actividad también mientras espera (≤ 100 ms).
- **Cambio de modo:** `Controller.change_mode` conserva `stop()/invalidate()`; además cancela la autorización pendiente, limpia `session_owner` y señala la cancelación del Runner **antes** de cambiar el modo.
- **`Command`:** se añaden únicamente campos opcionales con valor por defecto (p. ej. `authorization`). Ningún llamador existente cambia. `Observation` y `Frame` no se tocan.
- **Sin rearmado automático:** tras pérdida de enlace o recuperación 03.3-C, `session_owner` queda en `None`, el Runner queda en estado terminal y no reanuda.
- **`start_autonomous`:** debe seguir bloqueado por defecto (`autonomy.mode = "off"`). Si cambia el contrato de la excepción, se **conserva el propósito de `test_modes_are_exclusive`** (en modo `dataset` no se arma ni se inicia autonomía) y se añaden pruebas más estrictas.

### 4.3 Compuertas para movimiento autónomo

Para `propuesta` y `hardware` (todas necesarias): `autonomy.mode` compatible con `simulation`; `hardware_allowed: true` en el archivo privado (solo para hardware real); tabla de pulsos `measured` (en simulación se admite `placeholder`); parámetros de retroalimentación calibrados (`settle`, `L_cam`); `x_objetivo`/geometría de agarre calibrados; sesión armada por el operador con autorización de un solo uso; estado remoto fresco y en reposo; video fresco con procedencia `camara_real`; sin captura de dataset ni STOP pendiente; confirmación explícita en la UI. `hardware` además exige que la UI muestre el estado de P0 como resuelto/contenido.

### 4.4 Modos

| Modo | ¿Envía órdenes? | ¿Puede llamar `stop()`? | Puerto | Aborto |
|---|---|---|---|---|
| `off` | no | no | ninguno | — |
| `sombra` | **no** | **no** | `ObservationPort` (sin `submit`/`stop`) | solo registra "habría abortado"; no toca `controller_at`, no afecta a una sesión manual ajena |
| `simulacion` | sí, solo con `config["simulation"] = True` | sí, sobre **su propia** sesión | `MotionPort` | `stop()` y estado terminal |
| `propuesta` | un pulso **tras cada confirmación humana** | sí, sobre su propia sesión | `MotionPort` | `stop()` y estado terminal |
| `hardware` | sí | sí, sobre su propia sesión | `MotionPort` | `stop()` y estado terminal |

- En `propuesta`, **inmediatamente antes de enviar** el pulso aprobado se vuelven a evaluar todas las compuertas y la frescura (percepción, generación, estado remoto, STOP, modo). La aprobación es de un solo uso, vale para esa decisión concreta y caduca: no autoriza los pulsos siguientes.
- Un aborto jamás actúa sobre una sesión que no pertenece al Runner.

### 4.5 Pruebas específicas de seguridad (M5, además de las de comportamiento)

Armado y propietario: arm manual idéntico al actual; arm autónomo sin autorización / vencida / reutilizada / de otra generación / con `mode` incompatible / sin `hardware_allowed` → rechazado; el Runner no puede armar (el puerto no lo expone y un despachador espía no recibe `arm`/`verify`/`release`); heartbeat con el propietario de la sesión y `seq` estrictamente creciente sin reinicio; exclusión manual/autónomo con STOP operativo; cambio de modo → parada inmediata, `session_owner = None`, Runner cancelado, autorización invalidada; sin rearmado tras pérdida de enlace; caducidad de lease por Runner colgado; STOP durante la espera del Runner sin órdenes posteriores.
Retroalimentación: latencia variable; frames atrasados (capturados antes, recibidos después); frames congelados; cambio de generación y de revisión visual; pérdida del objetivo; clasificación atrasada; ACK sin desplazamiento; orden rechazada (no se reenvía; 2 rechazos consecutivos abortan); `actuators_busy`; caducidad del heartbeat; asentamiento de servo y ausencia de retroalimentación de posición.
Modos: sombra con cero llamadas a `submit` y a `stop`; propuesta con revalidación posterior a la confirmación y aprobación de un solo uso; simulación solo con simulación activa.
Regresión: las pruebas existentes pasan (la modificación de `test_modes_are_exclusive` se documenta y conserva su propósito).

## 5. Módulos y criterios de aceptación

Todas las ramas parten de `feat/fase-03-vision` (verificar el SHA local antes de crear el worktree; vigente `ce1fcaf`). Nada se integra en `main`. Un commit independiente por módulo.

### M0 · Inventario real del dataset y respaldo no destructivo — `feat/fase-04-inventario-dataset` (primero; sin dependencias)
Prompt: `prompts/PROMPT_M0_INVENTARIO_DATASET.md` + adenda v3. Solo lectura sobre el dataset; respaldo ZIP nuevo con manifiesto SHA-256 y verificación; sin recuperación de transacciones; sin división persistente.

### M1 · Contratos de integración y configuración — `feat/fase-04-contratos` (segundo; bloquea M2–M5)
Prompt: `prompts/PROMPT_M1_CONTRATOS.md`. `app/contracts.py`, `app/autonomy_config.py`, `app/pulse_table.py`, `ai/preprocess.py`, adaptador `Percept → Observation`, `.gitignore` y auditor para `autonomy.local.json`. No toca `control/`, `app/config.py`, `app/models.py` ni la UI.

### M2 · CNN: entrenamiento, evaluación e inferencia — `feat/fase-05-cnn`
- Entorno `.venv-train` separado; `scripts/train_env_probe.py` diagnostica compatibilidad antes de fijar `requirements-train.txt`. La aplicación no importa TensorFlow salvo demostración de compatibilidad total.
- Despliegue preferente **ONNX + `cv2.dnn`** con **prueba de paridad numérica** (≥ 50 recortes, tolerancia documentada); alternativa NumPy sobre pesos exportados; TensorFlow en la app solo si pasa limpieza + `pip check`.
- Lee únicamente `split_sessions.json` con `training_ready: true`. Aumentos solo en entrenamiento. **El conjunto de prueba se usa una sola vez, al final, y nunca para elegir modelo, arquitectura ni umbrales** (los umbrales se eligen en validación).
- **Independencia del color:** la CNN no recibe el color; entrada RGB con aumentos de tono/canal/grises **o** entrada en grises, comparadas en validación. Diagnósticos complementarios (no criterio de selección final sobre test): exactitud por color y validación dejando un color fuera, calculada sobre entrenamiento/validación. *(v3: perfil inicial solo rojo, grises por defecto.)*
- Rechazo: clase `no_objetivo`, umbrales de confianza/margen fijados en validación, consenso temporal N/M (implementado aquí con los contratos `TrackShape`), evaluación con negativos de sesiones no vistas.
- Curva exactitud vs. `crop_px` → `classifier.min_crop_px` basado en datos.
- Paquete `models/<versión>/` con `metadata.json` (clases, preprocesamiento, tamaño, umbrales, semilla, hash del split, métricas, SHA-256, fecha, versiones). `ai/cnn_classifier.py` implementa `Classifier`; `PendingClassifier` sigue por defecto.
- Archivos propios: `training/**`, `ai/cnn_classifier.py`, `ai/classifier.py` (contrato), `requirements-train.txt`, `scripts/train_*`, `tests/test_cnn_*`.

### M3 · Lógica difusa — `feat/fase-06-difusa`
Mamdani + centroide según 3.4, sin dependencias nuevas, parámetros en la sección opaca `fuzzy` de la configuración con valores iniciales marcados "sin calibrar". Archivos: `ai/fuzzy.py`, `ai/fuzzy_rules.py`, `scripts/export_fuzzy_curves.py`, `tests/test_fuzzy.py`.
Aceptación: pertenencias (cobertura y solapamiento); tabla de reglas; propiedades sobre rejilla (signo correcto, duración no creciente con la proximidad, `ms` dentro de `[min_efectivo, tope]` cuando hay movimiento, patrón dentro de `allowed_patterns`, determinismo, < 5 ms por decisión); **la duración varía de forma continua con las entradas** (prueba de que existen más de tres valores distintos y de monotonía por tramos); casos `precision_insuficiente`, `zona_muerta`, `en_rango`; histéresis y anti-oscilación; traza completa y reproducible; export de curvas y superficies para el reporte.

### M4 · Heurística, percepción fusionada y mundo simulado — `feat/fase-07a-heuristica`
- Archivos: `ai/heuristics.py`, **`ai/percept.py` (único dueño)**, `simulation/**`, `tests/test_heuristics.py`, `tests/test_simulation_*`.
- Máquina pura `step(state, percept, last_outcome, now) → (state, Decision)`; etapas `BUSCAR → RECONOCER → ALINEAR → APROXIMAR → RECOGER → TRANSPORTAR → DEPOSITAR → VERIFICAR → COMPLETADO | ABORTADO`; destino por forma.
- **Acercamiento de reconocimiento** (solo simulación en esta fase): requiere candidato confirmado por el tracker en frames distintos, `crop_px < min_crop_px`, patrón de avance corto, presupuesto de pulsos y de milisegundos, cancelación estricta (objetivo perdido, ambigüedad, `rechazada`/`incierta` estable, presupuesto agotado, frame obsoleto). Un track rechazado entra en lista negra. **Nunca autoriza `RECOGER`.**
- Invariantes verificadas con secuencias aleatorias: I1 ninguna orden desde percepción obsoleta o de otra generación; I2 ninguna segunda orden sin `ActuationOutcome` válido; I3 `RECOGER` solo con `TrackShape.confirmada`, etiqueta objetivo, mismo `track_id`, `is_valid_for(...)` verdadero e `in_grip_roi`; I4 presupuesto de reconocimiento agotado ⇒ abandono; I5 todo aborto es terminal; I6 la reconexión no reanuda; I7 `ms` ≤ tope y acumulado ≤ presupuesto; I8 destino solo por forma.
- **Mundo simulado mínimo**, numérico, sin renderizado: pose, objetos, proyección pinhole aproximada, pulso→desplazamiento con ruido y calibración `placeholder`, latencia, pérdidas, frames atrasados/congelados y distractores. Sus resultados son evidencia de **simulación**, no física.

### M5 · Runner de autonomía, despachador y seguridad — `feat/fase-07b-autonomia`
- Archivos propios: `control/autonomy.py`, **`control/command_dispatcher.py`**, `control/safety.py`, `control/controller.py`, `app/models.py` (solo campos opcionales de `Command`), `tests/test_autonomy*.py`, modificaciones documentadas de `tests/test_dispatcher.py`.
- Implementa 4.2–4.5 y 3.5. Resuelve patrones por nombre desde `config["patterns"]` (única fuente de verdad). Modo `sombra` con puerto de solo lectura. JSONL de ciclo en `logs/`.

### M6 · Integración, UI y documentación — `feat/fase-08a-integracion`
Cableado en `app/application.py` (propiedad exclusiva), trabajador de clasificación, pestaña Automático (cámara protagonista; etapa; forma y confianza **solo con modelo válido**; selector de modo y autorizaciones), Diagnóstico avanzado (traza difusa, presupuestos), prueba de extremo a extremo en simulación y actualización de la bitácora y del auditor. **Único** módulo que edita `application.py`, `ui/**` (salvo lo de M0b) y `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`. Infraestructura secundaria y cosmética: mínima.

### M7a · Registro y análisis de calibración de pulsos — `feat/fase-08b-calibracion-pulsos` (pequeño; software offline)
`scripts/pulse_calibration.py`: lee una hoja CSV con las mediciones del operador (seis patrones independientes; por duración: repeticiones, desplazamiento o giro, deriva, resolución, batería, superficie, notas), calcula media, dispersión, deriva, pulso mínimo efectivo y escribe `calibration/pulse_table.json` validado con `app/pulse_table.py`. No toca hardware. Dueño: este script y su prueba.

### M7 · Validación física escalonada (sin rama de código)
Sección 7.

### M8 · Reporte y entrega (en paralelo)
Solo resultados comprobados; cada cifra con ID de evidencia (archivo, fecha, ejecutor, nivel de evidencia). Simulación y fixtures rotulados. Se puede escribir ya: introducción, materiales (pines/API verificados), arquitectura y seguridad, procesamiento de imágenes, método de dataset (cifras reales tras M0), diseño difuso y heurístico. Estructura según rúbrica de la profesora (confirmar antes de maquetar).

## 6. Dependencias, worktrees y propiedad de archivos

```text
M0 ─────────────────────────────────────────────┐ (independiente; primero)
M1 ─┬─> M2 CNN ─────────────────────────────────┤
    ├─> M3 difusa ──────────────────────────────┼─> M6 integración ─> M7 físico
    ├─> M4 heurística + percept + mundo ────────┤
    └─> M5 runner + despachador + seguridad ────┘
M7a (independiente de M2–M5; necesita M1 para el esquema) ─> alimenta M7
M8 reporte: continuo
```

**Worktrees (un agente = un worktree = una rama; nunca dos agentes en el mismo árbol):**

```powershell
cd C:\RobotInteligente4WD
git fetch origin
git rev-parse feat/fase-03-vision          # vigente: ce1fcaf836f690f650fb60d8a81530b00606e323 (o un SHA posterior documentado)
git worktree add C:\RobotInteligente4WD_wt\M0 -b feat/fase-04-inventario-dataset feat/fase-03-vision
git worktree add C:\RobotInteligente4WD_wt\M1 -b feat/fase-04-contratos feat/fase-03-vision
```
Notas: los archivos ignorados (`config.local.json`, `.venv`, `.tools`) **no existen** en los worktrees; los agentes usan el intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe` sin instalar paquetes. Desde el 29/11 el dataset está versionado y sí aparece en los worktrees, pero las pruebas siguen usando datos temporales. Las herramientas de producción se ejecutan con `--project-root C:\RobotInteligente4WD`. M2–M5 se crean después de fusionar M1 en una rama base común (`feat/fase-04-base`, creada por el usuario tras revisión). La suite completa (usa Tk y loopback) se ejecuta solo al cierre de cada módulo y de uno en uno.

| Módulo | Archivos de los que es **único dueño** |
|---|---|
| M0 | `dataset/inventory.py`, `scripts/dataset_inventory.py`, `tests/test_dataset_inventory.py`, `docs/INVENTARIO_DATASET.md` |
| M0b (v3) | `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py`, `tests/test_labels.py`, `tests/test_review_tool.py`, `tests/test_review_ui.py`, `docs/REVISION_ETIQUETAS.md` (+ edición mínima `dataset/tools.py::split_sessions` y gancho de pestaña) |
| M1 | `app/contracts.py`, `app/autonomy_config.py`, `app/pulse_table.py`, `app/contract_adapters.py`, `ai/preprocess.py`, `.gitignore`, `scripts/audit_publication.py` (solo la lista de privados), `tests/test_contracts.py`, `tests/test_autonomy_config.py`, `tests/test_pulse_table.py`, `tests/test_preprocess.py`, `docs/CONTRATOS_INTEGRACION.md` |
| M2 | `training/**`, `ai/cnn_classifier.py`, `ai/classifier.py`, `requirements-train.txt`, `scripts/train_*`, `tests/test_cnn_*` |
| M3 | `ai/fuzzy.py`, `ai/fuzzy_rules.py`, `scripts/export_fuzzy_curves.py`, `tests/test_fuzzy.py` |
| M4 | `ai/heuristics.py`, **`ai/percept.py`**, `simulation/**`, `tests/test_heuristics.py`, `tests/test_simulation_*` |
| M5 | `control/autonomy.py`, `control/command_dispatcher.py`, `control/safety.py`, `control/controller.py`, `app/models.py` (solo `Command`), `tests/test_autonomy*.py`, `tests/test_dispatcher.py` |
| M6 | `app/application.py`, `ui/**` (excepto los archivos de M0b), `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`, scripts de validación de integración |
| M7a | `scripts/pulse_calibration.py`, `tests/test_pulse_calibration.py` |

Cada módulo añade su propio `docs/<módulo>.md` y entrega un informe; la bitácora se actualiza en M6. Merge: M1 → {M0, M0b, M7a, M2, M3, M4, M5} → M6, siempre a una rama de integración, nunca a `main` sin aprobación del usuario.

## 7. Niveles de validación y compuertas físicas

| Nivel | Qué es | Evidencia | Requiere |
|---|---|---|---|
| N0 | Contratos y pruebas unitarias | Fixtures | M1 |
| N1 | Módulos aislados | Fixtures / datos reales offline | M2–M4 |
| N2 | Lazo cerrado en mundo simulado + simulador de firmware | Simulación | M4, M5 |
| N3 | Repetición con fotos reales: percepción + CNN offline, sin mover nada | Datos reales | M0, M2 |
| N4 | **Modo sombra en vivo** (decide y registra; cero órdenes; se compara con los movimientos manuales para validar signos y convenciones) | Física (sin órdenes) | Percepción calibrada, M6 |
| N5 | **Pulsos unitarios supervisados** (`propuesta`, un pulso por confirmación; mide `settle`, `L_cam`, reposo visual) | Física | P0 resuelto o contenido, **tabla medida (P1)**, corte físico accesible |
| N6 | Ciclo autónomo parcial supervisado: buscar → reconocer → alinear → aproximar | Física | N5, compuertas 4.3 |
| N7 | + recoger (cierre calibrado; verificación visual de sujeción, nunca "agarre confirmado") | Física | N6 + P5 |
| N8 | + transportar → depositar → verificar, por forma | Física | N7 + P6 |

**Calibración sin circularidad:**
1. Resolver o contener **P0** de forma segura.
2. Con los **controles manuales existentes** (pestaña Manual) medir **seis patrones independientes** — avance, retroceso, lateral izquierdo, lateral derecho, giro izquierdo, giro derecho — a varias duraciones, ≥ 3 repeticiones por punto, registrando desplazamiento (cm) o giro (°), dispersión, deriva, pulso mínimo efectivo, batería y superficie. No se extrapola fuera del rango medido.
3. M7a convierte esas mediciones en `pulse_table.json` (`source: measured`).
4. Solo entonces se habilitan `propuesta` y `hardware`. Ninguna de las dos es necesaria para medir.

**Compuertas físicas persistentes:**
- **P0:** rueda que gira al encender. *Incidencia abierta, sin causa diagnosticada.* (GPIO12 como pin de strapping y los jumpers EN son solo líneas de investigación.) Sin P0 resuelto o contenido no hay N5 ni superior. Se diagnostica sin energía de motores y con mediciones.
- **P1:** tabla de pulsos medida (arriba). **P2:** `settle`, `L_cam`, ε de reposo visual. **P3:** `x_objetivo`, `grip_roi`, HSV/ROI con montaje definitivo. **P4:** STOP bajo movimiento, caducidad de heartbeat, recuperación tras corte Wi-Fi. **P5:** geometría de agarre real (dimensiones medidas de las figuras, ángulos de cierre, estabilidad con carga). **P6:** método de depósito y estaciones (marcadores impresos al 100 % y medidos).
- **Pendientes del usuario, sin datos supuestos:** geometría de agarre, método definitivo de depósito, medidas actuales del dataset y la resolución de P0.

## 8. Prioridades

**Orden de prioridad:** (1) inventario y preparación real del dataset → (2) entrenamiento e inferencia CNN → (3) control difuso funcional → (4) máquina de estados completa → (5) integración segura → (6) validación física → (7) documentación. Las ramas se desarrollan en paralelo, pero la revisión y las decisiones siguen este orden. **Infraestructura secundaria acotada:** mundo simulado numérico sin gráficos, UI funcional sin ornamento, sin migraciones ni refactors no necesarios.

> El calendario original viernes 27 → lunes 30 de esta sección quedó obsoleto; el calendario vigente está en `PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md` §8. El objetivo sigue siendo el ciclo completo; no se garantizan resultados físicos todavía no comprobados.

## 9. Riesgos

| Riesgo | Efecto | Mitigación |
|---|---|---|
| P0 sin resolver | Bloquea toda prueba con movimiento | Empezar hoy; contención física; diagnóstico documentado |
| Dataset insuficiente o confundido con sesión | CNN poco fiable; división no habilitada | M0 lo expone; capturas dirigidas por la matriz de cobertura; negativos de sesiones separadas |
| Recortes diminutos a 320×240 | Clasificación no fiable a distancia | Curva exactitud vs `crop_px`; reconocimiento por acercamiento con presupuesto estricto |
| Falsos positivos HSV | Candidatos basura | Calibración física + clase `no_objetivo` + consenso temporal |
| Latencia MJPEG / frames congelados | Correcciones con imágenes anteriores al pulso | `L_cam` medida, reposo visual, resumen de contenido, pruebas con latencia variable |
| Sin PWM de velocidad ni sensores | Pulso mínimo no repetible; sin posición de servo | Tabla medida, lazo cerrado visual, evidencia etiquetada |
| Agarre con altura fija y 25° de rango de garra | Recogida incierta | P5 temprano; límites documentados con honestidad |
| Modificar el despachador | Regresiones de seguridad | M5 único dueño; pruebas específicas; las existentes intactas |
| Colisión de ramas | Retrabajo | Worktrees, un dueño por archivo, contratos congelados tras M1 |
| Entorno TensorFlow incompatible | Compromete la app | `.venv-train` separado; ONNX/`cv2.dnn` con paridad numérica; NumPy como alternativa |

## 10. Pendientes del usuario (sin datos supuestos)

1. Ejecutar M0 (respaldo e inventario) con la aplicación cerrada y revisar el informe.
2. Estado de P0 y de las baterías.
3. Medidas reales de las tres figuras, forma de sujeción y método de depósito (P5, P6).
4. Revisión de los prompts antes de lanzarlos.
