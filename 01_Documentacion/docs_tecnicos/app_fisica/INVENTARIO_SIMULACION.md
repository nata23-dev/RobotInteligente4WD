# Inventario de elementos de simulación — `feat/app-fisica` (Etapa 2)

> Fecha: 2026-12-04 · Rama: `feat/app-fisica`
> Decisión de la operadora: la aplicación es **solo física**. Se elimina el modo/mundo simulado de la aplicación y se conserva, oculto y únicamente inyectado dentro de las pruebas automáticas, el simulador de firmware (`hardware/simulator.py`).

## Criterios de decisión

- **Quitar**: código, scripts, modos, controles de interfaz, valores de ejemplo de simulación y pruebas que existen únicamente para el mundo simulado o para los modos `simulacion` / `sombra`.
- **Conservar oculto para pruebas**: dobles de prueba y simulador de firmware que protegen STOP, latido, caducidad de sesión, supervisor y despachador sin mover el robot real. Nunca importados ni seleccionables desde la aplicación productiva.
- **Conservar (adaptar)**: módulos productivos y pruebas de seguridad/autonomía/percepción/CNN/calibración que se mantienen operando contra el robot real (retirando sus ramas de simulación).

## Decisión sobre claves internas de modos de autonomía

- En la interfaz de la pestaña **Automático** solo se muestran dos modos:
  - **«Paso a paso»** → clave interna `"propuesta"`
  - **«Automático»** → clave interna `"hardware"`
- **Motivo de conservar las claves internas (`"off"`, `"propuesta"`, `"hardware"`):** mantiene compatibilidad con `autonomy.local.json`, `app/autonomy_config.py`, `app/contracts.py`, `control/autonomy.py`, `control/controller.py` y el formato de telemetría JSONL (`CycleRecord`) sin romper esquemas ni compuertas existentes. Los modos `"simulacion"` y `"sombra"` se eliminan de `AUTONOMY_MODES`, `autonomy_config`, `Controller`, `AutonomyRunner`, `Application` y la UI. Si un `autonomy.local.json` heredado tuviera `"simulacion"` o `"sombra"`, `validate()` lo rechaza y la aplicación degrada de forma segura a `"off"`.
- **Compatibilidad de `config.local.json` heredados:** se retira la clave `"simulation"` de `app/config.py::defaults()`, `config.example.json` y la pestaña Configuración. Si un `config.local.json` existente en disco aún contiene `"simulation"` (booleano), `validate()` la descarta en memoria al cargar (sin escribir el archivo) para no impedir abrir la aplicación física.

---

## 1. Módulos y archivos de simulación

| Archivo / Símbolo | Quién lo usa | Decisión | Motivo |
|---|---|---|---|
| `simulation/` (`__init__.py`, `alignment.py`, `camera.py`, `campaign.py`, `ports.py`, `scenarios.py`, `shapes.py`, `world.py`) | `app/live_simulation.py`, `ui/tabs/automatico.py`, scripts de simulación, pruebas de mundo simulado | **Quitar** | Mundo 2D y cámara pinhole ficticios; eliminados por decisión de aplicación solo física. |
| `app/live_simulation.py` (`WorldCoupledSimulator`, `LiveWorld`, `build_live_scenario`, `FRAME_PERIOD_S`) | `app/application.py`, `ui/tabs/automatico.py`, `tests/test_integration_*.py`, `tests/test_turn_and_atras.py` | **Quitar** | Acoplamiento del mundo simulado con la aplicación en vivo. |
| `app/autonomy_integration.py` (`SIMULATION_EXAMPLES`, `SIMULATION_EXAMPLE_LABEL`, `simulation_autonomy_config`, `simulation_grip_overrides`, `example_keys`, `SimulationShapes`) | `app/application.py`, `scripts/`, `simulation/`, pruebas | **Quitar** | Ejemplos de simulación y doble de clasificación ficticio; nunca deben existir en la app física. |
| `ai/heuristics.py` (`SIMULATION_EXAMPLES`, `EXAMPLE_TAG`, `NO_SIM`, `_is_sim`, ramas de `sombra` y valores de ejemplo en `_grip_thresholds`, `_grip_plan`, `_deposit_size`) | `ai/heuristics.py`, `tests/test_heuristics.py` | **Quitar (símbolos y ramas de simulación); conservar heurística física** | Sin calibración en cámara real la heurística debe responder `WAIT` explícito, nunca usar valores de ejemplo. |
| `hardware/simulator.py` (`Simulator`) | `tests/test_dispatcher.py`, `tests/test_communications_recovery.py`, `tests/test_autonomy_runner_session.py`, `tests/test_simulator.py`, pruebas de `Application`/UI (inyectado en pruebas) | **Conservar oculto para pruebas** | Simula la API HTTP/sesión/latido/STOP del firmware ESP32 para pruebas automáticas sin mover el robot real. La aplicación nunca lo importa ni lo instancia por sí sola. |

---

## 2. Configuración, contratos, control, aplicación e interfaz

| Archivo / Símbolo | Quién lo usa | Decisión | Motivo |
|---|---|---|---|
| `main.py` (`--simulacion`, `--real`, `--smoke-ui` simulado) | `INICIAR_APLICACION.bat`, ejecución CLI | **Quitar `--simulacion`/`--real`; conservar `--smoke-ui` en modo físico desarmado** | La app arranca siempre contra el robot real; sin robot conectado abre desarmada y muestra «Sin conexión con el robot». |
| `INICIAR_APLICACION.bat` | Operadora | **Conservar** | No fija `--simulacion`; solo invoca `main.py %*`. |
| `app/config.py` (`defaults()["simulation"]`, validación estricta de `simulation`) y `config.example.json` | `app/application.py`, `app/autonomy_config.py`, `control/`, `ui/` | **Quitar clave `simulation` (con descarte en memoria de clave booleana heredada)** | La aplicación no tiene modo simulación; evita romper `config.local.json` previos sin editarlos. |
| `app/contracts.py` (`AUTONOMY_MODES`, `PROVENANCES`, `_FRAME_SOURCES`) | Todo el sistema de autonomía | **Quitar `"simulacion"` y `"sombra"` de `AUTONOMY_MODES`; quitar `"simulacion"` de `PROVENANCES`/`_FRAME_SOURCES`** | Quedan únicamente `("off", "propuesta", "hardware")` y procedencias `("camara_real", "fixture_prueba")`. |
| `app/autonomy_config.py` (`app_simulation`, ramas `simulacion` y `sombra` en `validate` y `gate_report`) | `Controller`, `Application`, `tests/test_autonomy_config.py` | **Quitar ramas de simulación y sombra; conservar todas las compuertas físicas** | Toda autonomía opera sobre el robot real con fail-closed intacto (`hardware_allowed`, tabla medida, calibraciones, P0, `RUNTIME_CHECKS`). |
| `app/pulse_table.py` (`allowed_for(app_simulation)`, `placeholder()`) | `Application._load_pulse_table`, pruebas | **Adaptar `allowed_for` (solo `measured` permitido en app física); conservar `placeholder()` solo como fixture explícito para pruebas unitarias de validación** | En la app real nunca se carga una tabla `placeholder`; `gate_report` sigue rechazándola si se inyecta. |
| `control/autonomy.py` (`MOTION_MODES`, `RunnerSettings.app_simulation`, `ReadOnlyObservation`, ramas `mode == "sombra"`) | `Controller`, `AutonomyRunner` | **Quitar `simulacion`/`sombra`/`app_simulation`/`ReadOnlyObservation`; conservar Runner y todas las guardas** | `MOTION_MODES = ("propuesta", "hardware")`. El Runner siempre exige `camara_real` y sesión autónoma armada. |
| `control/arm_sequence.py` (ramas `provenance == "simulacion"` y `sombra`) | `Application`, `tests/test_m10_parametros.py` | **Quitar ramas de simulación y sombra; conservar secuencia de brazo (35°/75° y cierre por forma)** | Sin ángulo de cierre medido para la forma confirmada siempre aborta; orden de base rechazada siempre aborta. |
| `control/controller.py` (`app_simulation`, rama `mode == "sombra"`) | `Application`, pruebas | **Quitar ramas de simulación y sombra; conservar arbitraje, autorización de un solo uso y lease** | Solo existen `off`, `propuesta` y `hardware` con todas las compuertas intactas. |
| `app/application.py` (`simulation`, `WorldCoupledSimulator`, `SOURCE_WORLD`, `UI_AUTONOMY_MODES`, `default_autonomy_source`, `simulation_autonomy_config`, `firmware_simulator`) | `main.py`, `ui/`, pruebas | **Quitar toda lógica de simulación; añadir inyección `bridge_factory=None` solo para pruebas** | `Application._compose()` siempre crea `HTTPBridge` reales; sin robot conectado abre desarmada. Las pruebas inyectan `hardware.simulator.Simulator` vía `bridge_factory`. |
| `ui/main_window.py` (etiqueta «Modo simulación» / «Simulador listo») | Ventana principal | **Quitar textos de simulación; mostrar «Sin conexión con el robot» cuando no hay enlace** | Cumple requisito de arranque físico desarmado sin conexión. |
| `ui/tabs/configuracion.py` (casilla `simulation` y diálogo de cambio simulación/real) | Pestaña Configuración | **Quitar** | Sin selector simulación/real en configuración. |
| `ui/tabs/automatico.py` (`MODE_LABELS` con `simulacion`/`sombra`/`off`, `sim_options`, `top_view`, `simulated_schematic`, `_show_schematic`, `_render_world`, badges de simulación) | Pestaña Automático | **Quitar controles/textos de simulación; dejar solo «Paso a paso» (`propuesta`) y «Automático» (`hardware`)** | «Automático» queda visible pero bloqueado por compuertas mientras falten calibraciones o P0. |
| `ui/components/widgets.py` (rama `status == "simulacion"` en `Video`) | Visor de video | **Quitar** | Ya no existe estado de cámara simulada. |
| `tools/asistente_calibracion/` y `scripts/demo_asistente_calibracion.py` (M19) | Independiente (se integrará en UI en M24b) | **Conservar** | M19 no usa `simulation/` ni `WorldCoupledSimulator`; su opción `--simulacion` es solo generador sintético en memoria para pruebas unitarias de cálculos M19. |

---

## 3. Scripts de simulación

| Archivo | Quién lo usa | Decisión | Motivo |
|---|---|---|---|
| `scripts/run_simulated_cycle.py` | Ejecución manual de ciclo en mundo simulado | **Quitar** | Depende íntegramente de `simulation/` y `SIMULATION_EXAMPLES`. |
| `scripts/demo_simulacion.py` | Demo reproducible en mundo simulado (M15) | **Quitar** | Depende íntegramente de `simulation/`. |
| `scripts/campana_simulacion.py` | Campaña de escenarios en mundo simulado (M15) | **Quitar** | Depende íntegramente de `simulation/campaign.py`. |
| `scripts/sim_alineacion_zona_muerta.py` | Simulación de zona muerta angular (M10) | **Quitar** | Depende íntegramente de `simulation/alignment.py`. |

---

## 4. Pruebas automáticas (retiradas vs. conservadas/adaptadas)

### Pruebas retiradas por existir únicamente para el mundo simulado eliminado

| Archivo / Prueba | Motivo del retiro |
|---|---|
| `tests/test_simulation_world.py` | Prueba exclusivamente `simulation/world.py`, `simulation/camera.py` y `simulation/shapes.py` (eliminados). |
| `tests/test_simulation_scenarios.py` | Prueba exclusivamente `simulation/scenarios.py` y `simulation/ports.py` (eliminados). |
| `tests/test_simulation_conductor.py` | Prueba exclusivamente ciclos en `simulation/` con `SIMULATION_EXAMPLES` (eliminados). |
| `tests/test_m15_campana.py` | Prueba exclusivamente `simulation/campaign.py`, `scripts/campana_simulacion.py` y `scripts/demo_simulacion.py` (eliminados). |
| `tests/test_m10_parametros.py::AlignmentSimulationTest` y `MeasuredEndToEndTest` | Usan `simulation/alignment.py` y `simulation/world.py`. **Se conservan** las otras 7 clases del archivo (`ServoLimitsTest`, `ArmConfigMigrationTest`, `ArmSequenceTest`, `GripCloseRulesTest`, `MotionPolicyTest`, `GripGeometryTest`). |
| `tests/test_integration_cycle.py::HappyCycleTest`, `FailureScenarioTest`, `NotExecutedHookTest` | Ejecutan el mundo simulado (`SOURCE_WORLD` / `WorldCoupledSimulator`). **Se conserva** `GateAndModeTest` (adaptado a `propuesta`/`hardware` reales con simulador de firmware inyectado). |
| `tests/test_turn_and_atras.py` (solo aserciones que instancian `simulation.world.World` o `live_simulation`) | El mundo simulado fue eliminado. **Se conservan** todas las pruebas de polaridad de patrones, `RunnerSettings`, coherencia difusa/heurística y tabla medida de `atras`. |
| `tests/test_physical_measurements.py` (solo bloque de `simulation.world` dentro de `test_shape_closing_in_heuristic_and_simulator`) | Se conserva la verificación de carga, errores, precedencia privada, compuertas y ángulos de cierre en `HeuristicMachine`. |
| `tests/test_pulse_calibration.py::test_signs_against_apply_drive` (dependencia de `simulation.world.apply_drive`) | Se reemplaza la comparación contra `apply_drive` por verificación directa de signos contra `app/config.py::PATTERNS` (sin debilitar la aserción). |

### Pruebas conservadas (adaptadas donde usaban modos `simulacion`/`sombra` o `config["simulation"]`, sin debilitar seguridad)

- `tests/test_simulator.py`, `tests/test_dispatcher.py`, `tests/test_communications_recovery.py`: intactas, inyectan `hardware.simulator.Simulator`.
- `tests/test_autonomy_runner.py`, `tests/test_autonomy_runner_properties.py`, `tests/test_autonomy_runner_session.py`, `tests/test_autonomy_runner_support.py`: conservadas (retirando solo subcasos de `simulacion`/`sombra`; todas las pruebas de STOP, latido, caducidad, supervisor, compuertas, autorización de un solo uso y `propuesta`/`hardware` permanecen con sus mismos plazos y aserciones).
- `tests/test_contracts.py`, `tests/test_autonomy_config.py`, `tests/test_percept.py`, `tests/test_heuristics.py`, `tests/test_fuzzy.py`, `tests/test_perception_robusta.py`, `tests/test_enabled_colors.py`, `tests/test_cnn_classifier.py`, `tests/test_cnn_provider.py`, `tests/test_m19_*.py`: conservadas, actualizando únicamente las constantes de modos/procedencias eliminados.
- `tests/test_application.py`, `tests/test_integration_app.py`, `tests/test_integration_units.py`, `tests/test_integration_ui.py`, `tests/test_ui_redesign.py`, `tests/test_phase03_ui.py`, `tests/test_config.py`: conservadas, inyectando `hardware.simulator.Simulator` vía `bridge_factory` donde se necesita probar interacción de UI/comandos sin hardware real, y añadiendo verificación de arranque desarmado con «Sin conexión con el robot» y modos «Paso a paso» / «Automático».
