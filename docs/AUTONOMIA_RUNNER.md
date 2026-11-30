# Runner de autonomía y propietario exclusivo de sesión (módulo M5)

Rama `feat/fase-07b-autonomia` · base `feat/fase-04-base` (`e3bd85a`, posterior a `ff98dfd`) · 29/11/2026.

> **Nivel de evidencia de todo este documento:** *implementado* y *probado con simulador de firmware
> y dobles sintéticos* (`hardware/simulator.py`, mundo/cámara falsos en `tests/`). **Nada se ha probado
> físicamente.** Las tablas "measured" de las pruebas son fixtures sintéticos. La autonomía sigue
> **bloqueada por defecto** (`autonomy.mode = "off"`) y sin movimiento autónomo en hardware real hasta
> cerrar las compuertas físicas P0–P6.

## 1. Qué añade M5

| Archivo | Cambio |
|---|---|
| `control/autonomy.py` (nuevo) | Runner (`AutonomyRunner`), puertos restringidos (`DispatcherMotionPort`, `ReadOnlyObservation`), buzón de propuestas (`ProposalBox`), parámetros (`RunnerSettings`), telemetría JSONL (`JsonlTelemetry`) y `Protocol` de los puertos inyectados (`DecidePort`, `FuzzyPort`, `NotExecutedListener`). |
| `control/safety.py` | `session_owner`, `OWNER_FOR_MODE`, `require` con propietario, autorización de armado de un solo uso (`ArmAuthorization`). |
| `control/command_dispatcher.py` | Armado por propietario (`manual`/`autonomo`), consumo de la autorización y compuertas para `autonomo`, heartbeat con el propietario de la sesión, `close_hooks`. |
| `control/controller.py` | `authorize_autonomous_arm`, `arm_autonomous`, compuertas de armado y por pulso, salud del Runner en `tick`, cancelación en `change_mode`, `start_autonomous`/`stop_autonomous`/`shutdown`, propuestas. |
| `app/models.py` | `Command.authorization` (opcional, `None` por defecto, fuera de `repr`). |

Contratos de M1 (`app/contracts.py`, `app/autonomy_config.py`, `app/pulse_table.py`) **sin cambios**.
Firmware, protocolo, pines, heartbeat (0,25 s), lease del controlador, watchdog (1,2 s), STOP prioritario y
recuperación 03.3-C **sin cambios**.

## 2. Propietario exclusivo de sesión

```text
modo de la app   →  único propietario   (OWNER_FOR_MODE)
manual           →  "manual"
automatico       →  "autonomo"
dataset          →  ninguno (nadie arma ni mueve)
```

- `Safety.session_owner` se fija **solo** cuando el despachador acepta un `arm`, y vuelve a `None` en
  **todas** las rutas de `invalidate()` (STOP, cambio de modo, pérdida de enlace, lease caducado,
  cierre, configuración). `invalidate()` también descarta la autorización pendiente.
- `Safety.require(owner, gen)`: conexión ∧ sesión ∧ misma generación ∧ `owner == session_owner` ∧
  `OWNER_FOR_MODE[mode] == owner`. Manual y autónomo se excluyen; **STOP no pasa por aquí**.
- Heartbeat: `Command("heartbeat", owner=session_owner)` con el **mismo** `Dispatcher.seq`.
- Sin rearmado automático: tras pérdida de enlace y recuperación 03.3-C el propietario queda en `None`,
  la sesión en 0 y el Runner en estado terminal.

### 2.1 Armado autónomo

1. La UI pide confirmación explícita y llama `Controller.authorize_autonomous_arm(True)` (cualquier otro
   valor ⇒ `AutonomyBlocked`). Solo en modo Automático, sin sesión, y con `autonomy.mode` en
   `simulacion`/`propuesta`/`hardware` (`off` y `sombra` nunca arman).
2. Se emite **una** `ArmAuthorization` (testigo aleatorio, generación vigente, caducidad
   `limits.arm_authorization_ttl_s`). Emitir otra sustituye a la anterior.
3. `Controller.arm_autonomous(auth)` envía `Command("arm", owner="autonomo", authorization=auth)`.
4. El despachador **consume** el testigo en el primer intento (válido o no): desconocido, reutilizado,
   de otra generación o caducado ⇒ `PermissionError`. Un intento fallido por cualquier precondición
   (sin conexión, lease, STOP en curso, modo) también lo agota.
5. Tras leer `state` fresco y en reposo, evalúa `autonomy_config.gate_report(...)` con las claves de
   runtime normativas (§4). Bloqueado ⇒ `PermissionError` con la lista de bloqueos; no se envía `arm`.

El **Runner nunca recibe** esta capacidad: no ve el despachador, `Safety` ni el `Controller`.

## 3. Ciclo del Runner

```mermaid
flowchart TD
    P[Percept nuevo y fresco<br/>misma generación/revisión/procedencia] --> D[decide inyectado: Decision]
    D -->|WAIT| P
    D -->|ABORT| AB[Aborto terminal + STOP propio]
    D -->|DONE| OK[Completado + STOP propio]
    D -->|MOVE| F[fuzzy inyectado: FuzzyOutput]
    F -->|zona_muerta / en_rango /<br/>precision_insuficiente / sin_datos| NE[No se mueve;<br/>on_not_executed] --> P
    F -->|mover| V[Validar patrón y ms contra caps,<br/>global_max_ms, tabla y presupuestos]
    D -->|SERVO / ENABLE_SERVO| VS[Validar contra config servos]
    V --> PR{propuesta?}
    VS --> PR
    PR -->|sí| AP[Publicar propuesta;<br/>esperar UNA aprobación;<br/>revalidar escena]
    PR -->|no| RV
    AP --> RV[Revalidar antes de enviar:<br/>sesión propia, STOP, compuertas, frescura]
    RV --> S[submit por MotionPort<br/>owner=autonomo]
    S --> A[ACK ≤ 1 s, sin reintentos]
    A -->|rechazo / timeout / cancelada| O
    A -->|drive| W[Esperar: ACK + ms + settle + L_cam]
    W --> OBS[Fotograma válido + reposo visual]
    A -->|servo| ST[Asentamiento del firmware<br/>solo tiempo]
    OBS --> O[ActuationOutcome<br/>entregado una vez a decide]
    ST --> O
    O --> P
```

Estados (`RunnerState`): `creado → ejecutando ⇄ esperando_aprobacion → completado | abortado | cancelado`.
Los tres últimos son **terminales**: un Runner se ejecuta una sola vez (`start()` de nuevo ⇒
`RuntimeError`); para otro ciclo se crea otro Runner con una sesión nueva.

### 3.1 Retroalimentación visual (plan v2 §3.5)

Un `drive` se considera observado solo con un fotograma que cumpla **todo**:

1. **Tiempo:** `received_at ≥ t_ack + ms + settle_ms + camera_latency_ms` (valores de
   `visual_feedback`; por defecto 500/500 ms **no calibrados**).
2. **Identidad:** misma generación, revisión visual y procedencia; `frame_id` mayor; objetivo
   reasociado explícitamente por su `track_id` (o `marker_id`).
3. **No congelado:** `content_digest` presente y distinto del anterior; `frozen_frames` idénticos
   consecutivos ⇒ `video_congelado` y aborto. Sin `content_digest` ⇒ `frame_invalido` y aborto
   (**M6 debe aportar el resumen de contenido** en `ObservationIdentity`).
4. **Reposo visual:** dos fotogramas válidos consecutivos con `max(|Δex|, |Δsize_norm|) < rest_epsilon`.

Clasificación del resultado (`evidence = "visual"`): objetivo ausente ⇒ `objetivo_perdido`;
`|Δex|` y `|Δsize_norm|` < ε ⇒ `sin_efecto` (ACK sin desplazamiento); cambio de signo de `ex` con
`|ex_después| ≥ ε` ⇒ `sobrepaso`; en otro caso `ok`. Sin fotograma válido en
`OBSERVATION_TIMEOUT_S = 2 s` tras el umbral ⇒ `timeout` (`solo_tiempo`) y aborto. Todo resultado visual
lleva `delta_visual_estimado_no_es_medicion_fisica`.

**Nota `retroalimentacion_no_calibrada`:** se añade a **todo** `ActuationOutcome` cuando
`needs_uncalibrated_note(report)` es verdadero con el `GateReport` reevaluado justo antes del pulso
(propuesta con calibraciones en `warnings`) **y además**, por prudencia, siempre que alguna de las
banderas `settle_calibrated`/`camera_latency_calibrated`/`rest_calibrated` sea falsa (incluye
`simulacion`). `hardware` nunca la necesita porque con calibraciones pendientes está bloqueado.

### 3.2 Servos (sin retroalimentación de posición)

- `ENABLE_SERVO`: espera 800 ms + 50 ms de margen.
- `SERVO`: `ceil(|Δ°|/2) × 65 ms + 200 ms` + 50 ms. Δ se calcula desde el último objetivo **aceptado**
  por el Runner en su sesión; sin referencia ⇒ **peor caso** sobre todo el rango de `config["servos"]`
  (nota `asentamiento_peor_caso_sin_referencia`).
- Ángulo fuera de `config["servos"]` ⇒ aborto, nunca se recorta.
- Evidencia siempre `solo_tiempo`; notas `sin_retroalimentacion_de_posicion`,
  `angulo_solicitado_no_medido` y, para la garra, `agarre_no_confirmado`. **Nunca se declara agarre.**

### 3.3 Presupuestos, rechazos y abortos

| Límite (`autonomy.local.json`) | Efecto |
|---|---|
| `max_pulses_per_stage` | Actuaciones (drive o servo) acumuladas por etapa; superarlo ⇒ `presupuesto_de_pulsos_agotado` |
| `max_ms_per_stage` | ms de drive acumulados por etapa ⇒ `presupuesto_de_ms_agotado` |
| `global_max_ms` y `caps.max_ms` | Todo `ms` ≤ ambos y ≥ `min_effective_ms` del patrón; si no ⇒ `duracion_fuera_de_tope` (sin recortar) |
| `cycle_timeout_s` | Duración total del Runner ⇒ `tiempo_de_ciclo_agotado` |
| `max_no_effect` | `sin_efecto` consecutivos ⇒ `sin_efecto_repetido` |
| `max_consecutive_rejections` | Rechazos del firmware consecutivos (p. ej. `actuators_busy`) ⇒ `rechazos_consecutivos` |
| `max_lost_frames` | Intervalos de `max_percept_age_s` sin fotograma fresco, u objetivo ausente al decidir ⇒ `percepcion_perdida` / `objetivo_perdido_repetidamente` |
| `max_percept_age_s` | Percepción más vieja nunca se usa (I1); revalidada justo antes de enviar |

**Sin reenvío automático:** cada orden produce exactamente un `ActuationOutcome` y nunca se repite.
`PermissionError` del despachador ⇒ aborto; ACK sin respuesta en `ACK_TIMEOUT_S = 1 s` ⇒ se cancela
el `Future`, resultado `timeout` y aborto; `Future` cancelado (p. ej. por STOP) ⇒ `cancelada` y aborto.
Excepciones en `decide`/`fuzzy`/`on_not_executed` o salidas que no son contratos ⇒ aborto seguro.
Cambio de generación, revisión visual o procedencia ⇒ aborto (I6), aunque vuelva la original.

**Toda terminación** (completado, abortado, cancelado) de un modo con movimiento llama `MotionPort.stop`
sobre **su** sesión; `DispatcherMotionPort.stop` comprueba bajo `Safety.lock` que la sesión vigente sea
autónoma y de su generación y, si no, no hace nada (un aborto jamás actúa sobre una sesión ajena). El
estado terminal se publica **después** de solicitar ese STOP.

## 4. Compuertas (claves de runtime normativas, `CONTRATOS_INTEGRACION.md` §5.1)

| Clave | Al armar (despachador → `Controller._arm_gate`) | Antes de cada pulso (`Controller._runner_gate`) |
|---|---|---|
| `sesion_armada` | `True`: la autorización de un solo uso se acaba de consumir y validar | Sesión vigente, propietario `autonomo`, misma generación, modo Automático, despachador abierto |
| `estado_remoto_fresco` | `state` leído en ese instante (≤ 0,75 s) y en reposo | Heartbeat confirmado hace ≤ 0,75 s, despachador sin orden en curso ni cola (03.3-C suspende `state` durante la sesión) |
| `video_fresco_camara_real` | De la sonda de la app | Percepción del Runner fresca con `camara_real` **y** la sonda, si la informa |
| `sin_captura_dataset` | Sonda de la app | Sonda de la app |
| `sin_stop_pendiente` | Sin hilo STOP vivo ni estado "Pendiente de confirmación" | Ídem |
| `confirmacion_ui` | `True` (la autorización solo se emite con confirmación explícita) | `propuesta`: aprobación humana recién consumida; `hardware`: `start_autonomous(confirmed=True)` |
| `p0_contenido` | Sonda de la app | Sonda de la app |

La **sonda** (`runtime_probe`) la aporta M6; solo se toman de ella `video_fresco_camara_real`,
`sin_captura_dataset` y `p0_contenido`, y solo cuenta el valor exactamente `True`. Sin sonda, con robot
real (`config["simulation"] = False`), esas claves faltan y `gate_report` bloquea (**falla cerrada**). En
simulación `gate_report` no exige claves de runtime (diseño de M1). La sonda debe ser rápida, no bloquear
y no llamar al `Controller` (se invoca desde el hilo del despachador y del Runner).

## 5. Modos

| Modo | Envía | `stop()` | Puerto | Aborto | Requisitos |
|---|---|---|---|---|---|
| `off` | no | no | — | — | Por defecto; `start_autonomous` ⇒ `AutonomyBlocked` |
| `sombra` | **no** | **no** | `ReadOnlyObservation` (solo `latest_percept`/`now`) | Solo nota `habria_abortado:<motivo>` y fin | No dataset; puede convivir con una sesión manual ajena; no informa actividad ni toca `controller_at` |
| `simulacion` | sí | sí, la suya | `DispatcherMotionPort` | STOP propio y terminal | `config["simulation"] = True` (lo valida `autonomy_config.validate`) y sesión autónoma |
| `propuesta` | un pulso por aprobación | sí, la suya | `DispatcherMotionPort` + `ProposalBox` | STOP propio y terminal | Sesión autónoma; con robot real, compuertas y sonda |
| `hardware` | sí | sí, la suya | `DispatcherMotionPort` | STOP propio y terminal | `hardware_allowed`, calibraciones completas, sonda, `confirmed=True` |

**Propuesta.** El Runner publica una `Proposal` (id aleatorio, etapa, patrón y ms o servo, motivo,
`frame_id`), caduca a los `approval_ttl_s`. `approve_proposal(id)` vale **una vez** (una segunda
confirmación devuelve `False`) y la aprobación caduca en `approval_ttl_s`. Tras aprobar se exige un
fotograma fresco del mismo ámbito con el objetivo presente y sin desplazamiento ≥ `rest_epsilon` respecto a
la propuesta (si la escena cambió: `propuesta_invalidada_por_revalidacion`, no se envía y se propone de
nuevo) y después la revalidación común (sesión, STOP, compuertas, frescura). Se envía exactamente el
patrón y los ms aprobados. Propuestas rechazadas o caducadas no se envían.

## 6. Salud del Runner y cierre

- El Runner informa actividad en cada espera, como mucho cada 20 ms (≤ 100 ms exigidos).
- Durante una sesión `autonomo`, `Controller.tick` renueva `controller_at` solo si el Runner informó
  actividad (o se aceptó el armado) en el último segundo (`RUNNER_ACTIVITY_MAX_AGE_S`). Un Runner
  colgado deja caducar el lease (0,65 s) y el supervisor existente envía STOP (probado: < 2,5 s).
- `change_mode`: cancela la autorización pendiente y señala la cancelación del Runner **antes** de
  `stop()/invalidate()` y del cambio de modo. También cancela un Runner en `sombra` (para N4 se inicia
  en la pestaña donde se vaya a conducir manualmente y no se cambia de pestaña durante la sesión).
- `Dispatcher.close()` ejecuta `close_hooks` antes de su STOP de cierre: `Controller.shutdown` cancela el
  Runner y espera ≤ 0,5 s sin bloquear el cierre.

## 7. Interfaces que M6 debe cablear

```python
ctrl = Controller(dispatcher)                       # ya lo hace app/application.py; queda en "off"
ctrl.configure_autonomy(
    autonomy=autonomy_config.load(app_simulation=config["simulation"]),
    pulse_table=PulseTable.load(...) | PulseTable.placeholder() (solo simulación),
    runtime_probe=lambda: {"video_fresco_camara_real": bool, "sin_captura_dataset": bool,
                           "p0_contenido": bool},
    telemetry=None,                                 # None ⇒ logs/autonomia_ciclos.jsonl
)
ctrl.gate_report(runtime)                          # para mostrar bloqueos/avisos en la UI
auth = ctrl.authorize_autonomous_arm(True)         # tras confirmación explícita del operador
ctrl.arm_autonomous(auth)                          # Future del despachador
runner = ctrl.start_autonomous(decide, fuzzy, observation_port, confirmed=...)
ctrl.pending_proposal(); ctrl.approve_proposal(id); ctrl.reject_proposal(id)
ctrl.stop_autonomous(); ctrl.autonomy_snapshot()
```

- `decide`: `HeuristicMachine` de M4 (`decide(Percept | None, ActuationOutcome | None, float) →
  Decision`). **Convención del Runner:** cada `ActuationOutcome` se entrega exactamente **una vez**, en la
  primera llamada posterior; el resto recibe `None`. Gancho **opcional** `on_not_executed(decision,
  reason, now)` cuando una actuación decidida no se ejecutó (`difusa:<estado>`, `sombra_sin_envio`,
  `propuesta_rechazada`, `propuesta_caducada`, `propuesta_invalidada_por_revalidacion`,
  `objetivo_ausente_en_percepcion`). No se fabrica un `ActuationOutcome` para esos casos porque el
  contrato exige patrón y ms en `drive`. **M4 debe usar este gancho (o la evolución de `ex`) para no
  quedar en `WAIT` indefinido por su I2** tras una decisión no ejecutada; si no, el ciclo acabará por
  `tiempo_de_ciclo_agotado` (falla segura).
- `fuzzy`: `FuzzyController` de M3 (`FuzzyInput → FuzzyOutput`). El Runner construye `FuzzyInput` con
  `ex` del objetivo, `proximity` (solo con `grip.size_norm_far/grip` configurados; si no, `None`),
  `caps` de la decisión, `min_effective_ms` de **todos** los patrones utilizables de la tabla y `last`
  (`LastMotion` del último drive sobre el mismo objetivo).
- `observation_port`: `ObservationPort` de la app con `latest_percept()` y `now()` (`time.monotonic`,
  el mismo reloj que `received_at`). Debe aportar `content_digest`.

## 8. Telemetría

Un `CycleRecord` por decisión (más uno final con `completado|abortado|cancelado:<motivo>`) en JSONL,
por defecto `logs/autonomia_ciclos.jsonl` (ignorado por Git). `CycleRecord.to_json_line()` resume
arrays y omite claves sensibles: sin credenciales ni imágenes. Un fallo de escritura se registra una vez
en el log y nunca afecta al Runner.

## 9. Pruebas (`tests/test_autonomy_runner*.py`, `tests/test_dispatcher.py`)

| Archivo | Cubre |
|---|---|
| `test_autonomy_runner.py` (44) | Ciclo cerrado; un resultado por orden entregado una vez; WAIT; abortos terminales; excepciones en `decide`/`fuzzy`; estados difusos sin movimiento; salida difusa fuera de contrato; `global_max_ms`; presupuestos; `cycle_timeout`; settle + latencia; latencia variable; percepciones obsoletas; video congelado; sin `content_digest`; cambio de generación y de revisión sin reanudar; objetivo perdido; ACK sin desplazamiento; sobrepaso; sin observación ⇒ timeout; rechazo sin reenvío y 2 rechazos abortan; reinicio del contador; `PermissionError`; `Future` que nunca completa; pérdida de sesión durante la espera; compuertas bloqueadas; cancelación (también durante el ACK); estado terminal tras el STOP propio; actividad ≤ 100 ms; servos (800 ms, peor caso, referencia, sin agarre); servo fuera de rango; sombra sin envíos ni STOP; propuesta (sin aprobación no hay envío, un solo uso, caducidad, rechazo, revalidación, STOP entre confirmación y envío); telemetría JSONL; construcción y ausencia de importaciones de M3/M4 |
| `test_autonomy_runner_session.py` (33) | Con `Dispatcher` + `Simulator` + `Controller`: arm manual idéntico; manual rechazado en Automático; arm autónomo con autorización; sin autorización / falsificada / caducada / reutilizada / de otra generación / intento fallido que la agota / modo incompatible / confirmación no explícita / `sombra` y `off` / sin `hardware_allowed` / sin sonda (falla cerrada) / tabla placeholder con robot real / `hardware` sin calibrar; `simulacion` exige simulación; `Controller` por defecto en `off`; el Runner no arma, verifica ni libera (espía de `_execute`); heartbeat `autonomo` y `seq` estrictamente creciente; exclusión manual↔autónomo con STOP operativo; cambio de modo cancela Runner, sesión y autorización; sin rearmado tras pérdida de enlace; Runner colgado ⇒ lease caducado; STOP durante la espera sin órdenes posteriores; cierre con Runner activo; sombra junto a una sesión manual ajena; propuesta vía Controller; propuesta con robot real (fixture) y nota; procedencia no `camara_real` con robot real; `hardware` exige confirmación |
| `test_autonomy_runner_properties.py` (2) | 8 semillas aleatorias deterministas: I1, I2, I5, I6, I7 y un único STOP por terminación; sombra sin `submit` ni `stop` |
| `test_dispatcher.py::test_modes_are_exclusive` | Modificada (ver informe): `AutonomyBlocked` en lugar de `NotImplementedError` y comprobaciones más estrictas |

Las semillas, la cámara y el mundo son **sintéticos**; los tiempos reales de la PC intervienen
(pruebas con ms y esperas cortas). Repetidas 3–4 veces sin fallos intermitentes.

## 10. Riesgos residuales y pendientes

- **Nada físico está validado.** P0 (rueda al encender) abierto; P1 tabla medida; P2 `settle`, `L_cam`,
  ε; P3 `x_objetivo`/`grip_roi`/HSV; P4 STOP bajo movimiento, caducidad de heartbeat y recuperación
  Wi-Fi; P5 geometría de agarre; P6 depósito/estaciones.
- `estado_remoto_fresco` durante la sesión se infiere del heartbeat (03.3-C suspende `state`): no
  confirma posición ni reposo físico.
- Un ACK no prueba movimiento; `ex_delta`/`proximity_delta` son estimaciones visuales.
- Un Runner colgado dentro de `decide`/`fuzzy` no puede interrumpirse (hilo Python): el lease caduca y
  el robot se detiene, pero ese Runner sigue "activo" y bloquea iniciar otro hasta reiniciar la app
  (decisión conservadora).
- `sobrepaso` solo detecta el cambio de signo de `ex`; no hay detección de sobrepaso en profundidad.
- El modelo de efecto, la latencia y los resúmenes de contenido de las pruebas son sintéticos.
