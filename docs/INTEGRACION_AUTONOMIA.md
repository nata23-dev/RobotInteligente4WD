# Integración de la autonomía en la aplicación (M6)

Rama `feat/fase-08a-integracion`, 30/11/2026. Integra M1 (contratos), M3 (difusa),
M4 (heurística, percepción fusionada y simulación) y M5 (Runner y seguridad) en la
aplicación única. **Nada de este documento es evidencia física**: todo lo ejecutado
es *probado en simulación* o *probado con fixtures*. P0–P6 siguen abiertos.

## 1. Lazo integrado

```
 UI Automático ──(modo, Iniciar con confirmación, Aprobar/Rechazar, Detener=STOP)──┐
                                                                                   ▼
 Application.start_autonomy ──► Controller.configure_autonomy(cfg, tabla, sonda, telemetría)
        │                         authorize_autonomous_arm(True) → arm_autonomous (un solo uso)
        │                         start_autonomous(decide, fuzzy, observation)
        ▼
 AutonomyRunner (M5) ── Observar → Decidir → UN pulso → Detener → imagen nueva válida → Corregir
   │  observation.latest_percept()      decide = HeuristicMachine (M4)
   │                                    fuzzy  = FuzzyController (M3, Mamdani + centroide)
   ▼
 DispatcherMotionPort ──► Dispatcher (único seq, propietario "autonomo") ──► firmware
                                                                              │
   real: HTTPBridge → ESP32           simulación: WorldCoupledSimulator ──────┘
                                                    └─ refleja órdenes ACEPTADAS en el
                                                       mundo simulado (LiveSimWorld)
 Observación:
   cámara  : VisionWorker → VisionObservationPort → PerceptBuilder (+ ShapeProvider)
   mundo   : LiveSimWorld (SimCamera de M4 → PerceptBuilder + SimulatedShapeSource)
```

* `sombra` usa `ReadOnlyObservation`: **cero** `submit`/`stop`; registra lo que habría hecho.
* `simulacion` (solo con la aplicación en simulación) y `propuesta` arman como `autonomo`
  tras confirmación explícita. En `propuesta` cada acción espera **una** aprobación
  (un solo uso, con caducidad) y ejecuta **un** pulso.
* `hardware` **no** se ofrece en la interfaz: `start_autonomy("hardware")` y
  `select_autonomy_mode("hardware")` lanzan `AutonomyBlocked`.
* Antes de verificar o armar, `start_autonomy` evalúa las compuertas del modo; con
  cualquier bloqueo no sale ninguna orden hacia el robot (ni `verify`).

## 2. Qué es real y qué es simulado

| Pieza | En `scripts/run_simulated_cycle.py` y `tests/test_integration_cycle.py` |
|---|---|
| `Application`, `Controller`, `Dispatcher`, `SafetyState` (sesión, propietario, autorización de un solo uso, heartbeat, supervisión, STOP prioritario) | **real** |
| `AutonomyRunner`, `DispatcherMotionPort`, `ProposalBox`, `JsonlTelemetry` | **real** |
| `HeuristicMachine`, `FuzzyController`, `PerceptBuilder` | **real** |
| Firmware | simulado: `hardware.simulator.Simulator` vía `WorldCoupledSimulator` (ver §6, H1) |
| Mundo, cámara (pinhole sin imagen: solo detecciones) y clasificador | simulados (M4); el clasificador es `SimulatedShapeSource`, modelo `simulado-no-cnn`, confianza `None` — **no es la CNN** |
| Tabla de pulsos | `PulseTable.placeholder()` (solo se carga con la aplicación en simulación) |
| Geometría de agarre, planes de garra/depósito, settle/latencia, umbrales | valores `ejemplo_simulacion` (§4), solo en memoria |

El tiempo es real (`time.monotonic`): el mundo avanza en un hilo propio y aplica cada
`drive` al terminar el pulso; un STOP cancela los pulsos pendientes. Un ciclo completo
dura ≈ 17–20 s y usa ≈ 35–43 órdenes.

## 3. Configuración

* `autonomy.local.json` (privado, ignorado por git): ausente ⇒ `mode: "off"`. Inválido
  ⇒ evento de error, autonomía `off` y la aplicación abre igual.
* Tabla de pulsos: `pulse_table_path` medido y válido ⇒ se usa; si no, `placeholder`
  **solo** con la aplicación en simulación; con robot real ⇒ `None` (compuerta
  `tabla_pulsos_ausente`).
* `heuristic.marker_size_norm_far` (nueva, E2, `None` por defecto): extremo "lejos"
  de la proximidad al marcador. Junto a `marker_size_norm_deposit` da
  `proximidad = clamp((size_norm − far)/(deposit − far), 0, 1)`; `None` si falta alguno
  o `far ≥ deposit`.
* `autonomy.local.p0.json` (privado; la aplicación nunca lo escribe): solo
  `{"p0_contenido": true, "nota": "<diagnóstico físico>"}` activa `p0_contenido`.
  Ausente o distinto ⇒ `False` (P0 abierto).
* Sonda de ejecución (`runtime_probe`), exactamente tres claves:
  `video_fresco_camara_real` (último fotograma fresco, `camara_real`, edad ≤
  `frame_max_age_s`), `sin_captura_dataset` (sin captura/ráfaga ni modo dataset) y
  `p0_contenido`.

## 4. Ejecutar

```powershell
# Un ciclo simulado (evidencia en evidencias\fase08a_M6\simulacion\ciclo_<forma>_<color>.json)
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\run_simulated_cycle.py --shape cilindro --color rojo
# Tres formas en rojo + cubo verde/azul
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\run_simulated_cycle.py --all
# Un escenario de fallo de M4
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\run_simulated_cycle.py --scenario video_congelado
# Pruebas de integración
C:\RobotInteligente4WD\.venv\Scripts\python.exe -m unittest tests.test_integration_units tests.test_integration_app tests.test_integration_cycle tests.test_integration_ui
```

El script no lee `config.local.json` ni `autonomy.local.json`, no abre la cámara ni la
red y dirige el dataset a un temporal. Cada JSON lleva `"evidencia": "simulacion"` y la
advertencia correspondiente.

Demostración con interfaz: abrir la aplicación en simulación, pestaña **Automático**,
modo **Simulación**, elegir figura/color/escenario, **Iniciar** (pide confirmación).
El visor muestra un **esquema** de las detecciones simuladas (rotulado; la cámara
simulada no produce imagen), la tira de etapas, razón, salida difusa, presupuestos,
procedencia y compuertas. **Detener** y **STOP GLOBAL**/Esc cancelan el Runner y envían
STOP. **Pausar** está deshabilitado: el Runner no tiene una pausa con semántica segura.

## 5. Cómo se engancha la CNN (M2)

`Application.shape_provider` (hoy `NoModelShapes`) es un `ShapeProvider`:

```python
class ShapeProvider(Protocol):
    source: str
    def __call__(self, inputs: ShapeInputs) -> Mapping[int, TrackShape]: ...
```

`ShapeInputs` trae `identity` (`ObservationIdentity` con generación, `frame_id`,
`vision_revision`, procedencia y `content_digest`), la `Observation`, el `Frame` y la
imagen normalizada. M2 debe devolver, por `track_id`, un `TrackShape` del mismo ámbito
(`identity.scope`) con su `ModelIdentity` (versión, hash del modelo y del
preprocesamiento), estado (`confirmada` solo con consenso entre fotogramas) y
confianza real o `None`. Nunca debe inventar una clase: sin modelo válido ⇒ `{}` (la
UI muestra "Sin modelo CNN" y la heurística no recoge). Basta con asignar
`app.shape_provider = ProveedorCNN(...)` antes de `start_autonomy`; nada más cambia.

## 6. Correcciones de integración 3.1–3.4 y hallazgos

| # | Problema (caso reproducible) | Resolución | Prueba |
|---|---|---|---|
| 3.1 | El Runner no podía calcular la proximidad al marcador (sin extremo "lejos"). | E2: `heuristic.marker_size_norm_far` (validada, `far < deposit`). E1: `AutonomyRunner._marker_proximity` con la fórmula de §3; `None` si falta. | `test_integration_units.MarkerProximityTest` |
| 3.2 | La simulación necesita valores donde la configuración real tiene `None`. | `simulation_autonomy_config()` aplica `SIMULATION_EXAMPLES` (`ejemplo_simulacion`) solo en memoria; con `camara_real` la heurística no los usa y espera (`geometria_de_agarre_sin_calibrar`); la difusa sin proximidad da `sin_datos`. | `SimulationConfigTest`, `RealCameraWithoutCalibrationTest` |
| 3.3 | Una salida difusa sin pulso no debe atascar el ciclo; un cambio de generación debe terminar al instante. | Verificado con el Runner real: `on_not_executed` libera la orden y la heurística avanza; cambio de generación/revisión ⇒ `abortado` con un solo STOP del Runner y sin reanudar. | `NotExecutedHookTest`, `FailureScenarioTest` |
| 3.4a | `rest_epsilon` 0,02 > cambio de `size_norm` de un pulso mínimo lejos del objeto (≈ 0,01) ⇒ `sin_efecto_repetido`. | Ejemplo `visual_feedback.rest_epsilon = 0,005`. | e2e |
| 3.4b | Cerca del agarre el centroide (≈ 12 ms) < `negligible_fraction` 0,25 × 100 ms ⇒ `magnitud_despreciable` repetida. | Ejemplo `fuzzy.negligible_fraction = 0,05`. | e2e |
| 3.4c | Regla de sobrepaso (ii) de M3: cambio de signo lateral con proximidad previa ≥ 0,75 deshabilita `adelante` ⇒ atasco del cilindro. | Ejemplo `fuzzy.overshoot.min_proximity = 0,98`. | e2e (cilindro) |
| 3.4d | Regla de resolución de M3: con 0,06 < \|ex\| < ≈ 0,12 el lateral ganador queda bajo la resolución y la salida entera es `zona_muerta` aunque falte avanzar. | Ejemplo `fuzzy.dead_zone = {enter 0,14, exit 0,20}`. *(Nota M10, 03/12/2026: sustituido al retirarse los laterales en automático; `SIMULATION_EXAMPLES` usa ahora `motion_policy.camera_hfov_deg = 60.0` —ficticio del simulador— para derivar `fuzzy.dead_zone ≈ {0,17, 0,23}` desde la zona muerta angular de 5,5° + 2°.)* | e2e |
| 3.4e | `en_rango` difuso empieza (grado ≥ 0,5) antes que el umbral heurístico (p = 1) ⇒ espera en p ≈ 0,99. | Ejemplo: términos `cerca`/`en_rango` estrechados. Queda una banda residual mínima, **falla segura** (espera/aborta por presupuesto). | e2e; barrido 33/33 ciclos completados con la aplicación integrada (semillas 0–10 × 3 formas, color rotando; `evidencias/fase08a_M6/simulacion/barrido_33_ciclos.txt`) |
| 3.4f | Tope por defecto de `alineacion` 150 ms con proximidad desconocida ⇒ reducción difusa a 90 ms < mínimo 100 de la tabla ⇒ `precision_insuficiente`. | Ejemplo: `profiles.alineacion/final.max_ms = 200`. | e2e |

Hallazgos en archivos de otros dueños (no modificados; propuesta para su dueño):

* **H1 – `hardware/simulator.py`:** `_tick` hace `last_step = now` y pierde la fracción
  de paso de servo en cada consulta; con consultas cada 0,25 s un giro de 22° termina
  después del contrato del Runner (11 × 65 ms + 200 ms = 0,915 s) y el siguiente `drive`
  recibe `actuators_busy`. Reproducción: `SimulatorStepClockTest`. Propuesta: avanzar
  `last_step += steps * 0.065` (lo hace `WorldCoupledSimulator`, solo para la
  simulación de M6).
* **H2 – `control/command_dispatcher.py`:** tras `stop()`, `safety.session` ya es falso
  antes de que el hilo STOP llegue al firmware; en esa ventana el sondeo de supervisión
  puede leer `motor_activo` del pulso en curso y emitir un segundo STOP ("Actuadores o
  armado inesperados durante supervisión") y marcar `connected = False`. Es redundante
  y seguro, pero obliga a reverificar. Se observa bajo carga en las pruebas e2e.
  Propuesta: omitir el sondeo mientras `stop_thread` esté vivo o `stop_state` sea
  "Pendiente de confirmación".
* **H3 – `ai/fuzzy*.py` (M3):** 3.4c y 3.4d se resolvieron solo en los ejemplos. Propuesta:
  que la regla de resolución degrade a "solo avance" cuando el lateral queda bajo
  resolución, y que la regla de sobrepaso considere la proximidad actual.
* **H4 – `ai/heuristics.py` (M4):** aceptar `difusa:en_rango` como llegada a rango
  (eliminaría la banda residual de 3.4e) y revisar el tope por defecto de
  `alineacion` frente al mínimo de la tabla (3.4f).

## 7. Límites conocidos

* No hay CNN (M2 pendiente): con cámara real no hay forma confirmada ⇒ no se recoge.
* `x_objetivo` nulo con cámara: el `PerceptBuilder` usa 0,5 solo para observar; la
  compuerta `x_objetivo_nulo` sigue activa y en `hardware` bloquea.
* La heurística v1 no hace barrido a ciegas: objetivo perdido ⇒ aborta.
* Una clasificación errónea consistente lleva la figura a la estación equivocada
  (la heurística no puede corregirla; prueba `error_clasificacion`).
* Cerrar la garra no confirma agarre (`agarre_no_confirmado`); la verificación final es
  visual y simulada.

## 8. Actualización 03/12/2026 — nota M10 (brazo y política de movimiento)

Desde M10 (`feat/fase-12-parametros`, ver [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md)):

* `Application.start_autonomy` (`app/application.py`) envuelve `HeuristicMachine(cfg)` con `control/arm_sequence.py::ArmSequencer` (lógica pura): activa la base y la lleva a detección (`35°`) antes de observar, pasa a agarre (`75°`) antes del perfil `final` o de cualquier orden de garra esperando fotograma posterior a asentamiento + latencia, y bloquea todo cierre de garra sin forma confirmada o con `35°`.
* `app/autonomy_integration.py` aplica `app/motion_policy.py` tanto en `simulation_autonomy_config()` como en `load_autonomy_with_measurements()`: retira los laterales de todos los perfiles automáticos (además el Runner aborta con `patron_lateral_prohibido_en_automatico`) y sustituye el antiguo `fuzzy.dead_zone` de 3.4d en simulación por `motion_policy.camera_hfov_deg = 60.0` (HFOV ficticio del simulador; en robot real permanece `null` hasta medición física).
* **Evidencia:** probado en simulación y con fixtures; **nada de M10 está probado físicamente**.
