# 01 — Mapa del sistema (Inventario, arquitectura, concurrencia, configuración y ramas)

**Agente:** M21 · **Fecha:** 2026-12-04 · **Base auditada:** `origin/feat/fase-09-integracion` @ `355fdd1` · **Rama de auditoría:** `audit/m21-revision-integral`

> **Convención de niveles de evidencia aplicada en todo este documento:**
> - **[verificado ejecutando]**: comprobado directamente mediante ejecución de comandos/scripts/pruebas en esta sesión.
> - **[verificado leyendo código]**: leído e inspeccionado directamente en el código fuente o mediante `git show`/`git diff`.
> - **[reportado por otro agente sin verificar]**: tomado de informes/documentos de otros agentes sin re-ejecución directa.
> - **[hipótesis]**: inferencia técnica pendiente de confirmación empírica o física.

---

## 1. Resumen cuantitativo del repositorio base

Inventario automático por AST ejecutado sobre `C:\RobotInteligente4WD_wt\RevisionM21` (**[verificado ejecutando]**):

| Directorio | Archivos | Líneas | Rol principal |
|---|---:|---:|---|
| raíz (`main.py`) | 1 | 40 | Punto de entrada único (`Application` + `MainWindow`) |
| `ai/` | 17 | 6 209 | Visión, CNN, consenso, color robusto, lógica difusa, heurística y fusión de percepción |
| `app/` | 15 | 4 862 | Composición de la aplicación, contratos v1, configuraciones, política de movimiento, tabla de pulsos |
| `control/` | 7 | 2 808 | Despachador único, seguridad, comunicaciones, controlador, Runner autónomo y secuencia de brazo |
| `hardware/` | 7 | 594 | Puente HTTP, protocolo API 1, cámara MJPEG, simulador de firmware y telemetría |
| `ui/` | 18 | 5 685 | Interfaz Tkinter/ttk (Automático, Manual, Dataset, Configuración, calibrador y revisor) |
| `dataset/` | 10 | 5 823 | Captura, ráfagas, almacenamiento transaccional, etiquetas aditivas, revisión e inventario |
| `training/` | 27 | 8 344 | Entrenamiento offline CNN (`.venv-train` / Colab), caché de recortes, LOSO y reportes |
| `simulation/` | 8 | 2 080 | Mundo 2D, cámara sintética, escenarios, alineación y campaña E2E (M15) |
| `scripts/` | 30 | 6 524 | Herramientas CLI (entrenamiento, calibración, diagnósticos, auditoría, demo y checks) |
| `firmware/` | 9 | 3 770 | Firmware oficial `Robot4WD_Firmware_V1.ino` (334 L) + 8 sketches históricos recuperados |
| `tests/` | 74 | 21 334 | Suite `unittest` (aplicación, contratos, IA, seguridad, UI, entrenamiento) |
| **TOTAL** | **223** | **68 073** | — |

---

## 2. Tabla integral por módulo

Estado de uso: **Vivo** (usado en la aplicación principal en tiempo real), **Solo simulación**, **Solo herramientas** (CLI/offline/entrenamiento/calibración), **Muerto** (sin consumidores reales). Todos los conteos y relaciones son **[verificado ejecutando]** (AST) + **[verificado leyendo código]**.

### 2.1 Punto de entrada y `ai/`

| Módulo | Responsabilidad | Entradas / Salidas | Depende de (local) | Quién lo usa | Líneas | Pruebas que lo cubren | Estado |
|---|---|---|---|---|---:|---|---|
| `main.py` | Arranque de la app (`--sim`, `--smoke-ui`), logging y cierre | CLI args → ventana Tkinter | `app.application`, `ui.main_window` | Usuario / `.bat` | 40 | `check_software` (`--smoke-ui`) | **Vivo** |
| `ai/perception.py` | Segmentación HSV, morfología, filtros, tracking determinista y detección ArUco | `Frame` + `config["vision"]` → `Result(Observation, masks, normalized)` | `ai.transforms`, `app.models`, `app.video_diagnostics` | `ai/vision.py`, `dataset/capture.py`, `training/data.py`, `ui/vision_panel.py` | 399 | `test_perception.py`, `test_calibration_advanced.py` (+8) | **Vivo** |
| `ai/vision.py` | Hilo `VisionWorker` que procesa el último frame sin bloquear UI; contiene clases muertas `Vision` y `LatestObservation` (L13-29) | `Camera` → `snapshot()` con último `Result` | `ai.perception`, `app.models`, `app.video_diagnostics` | `app/application.py`, `scripts/diagnose_video.py` | 152 | `test_perception.py` | **Vivo** (parcial muerto L13-29) |
| `ai/transforms.py` | Rotación 0/90/180/270°, flips y ajustes digitales (brillo, contraste, gamma, nitidez) | `ndarray` + config → `ndarray` | — | `ai/perception.py`, `ai/preprocess.py`, `ui/video_source.py` (+7) | 64 | `test_vision_transforms.py`, `test_preprocess.py` | **Vivo** |
| `ai/preprocess.py` | Recorte de bbox con margen, `letterbox_square` 64×64, modos `gray`/`rgb`, normalización `[0,1]` | `ndarray` + bbox → tensor `(64,64,C)` float32 | `ai.transforms` | `ai/cnn_classifier.py`, `ai/cnn_provider.py`, `training/*` (+10) | 317 | `test_preprocess.py`, `test_cnn_classifier.py` (+5) | **Vivo** |
| `ai/cnn_classifier.py` | Inferencia CNN pura en NumPy/ONNX (sin TensorFlow), lectura de `weights.npz`/`model.onnx`, soporta 1 o 2 cabezas (forma y color) | Recorte 64×64 → `ShapePrediction` | `ai.preprocess`, `app.contracts` | `ai/cnn_provider.py`, `training/*`, `scripts/eval_cnn.py` | 682 | `test_cnn_classifier.py`, `test_cnn_app.py` (+8) | **Vivo** |
| `ai/shape_consensus.py` | Ventana deslizante `N` de `M` con umbrales de confianza y margen + caducidad temporal por track | `ShapePrediction` → `TrackShape` (`confirmada`/`incierta`/`no_objetivo`) | `app.contracts` | `ai/cnn_provider.py`, `training/metrics.py`, `training/fc_metrics.py` | 227 | `test_cnn_consensus.py`, `test_cnn_provider.py` (+2) | **Vivo** |
| `ai/color_robusto.py` | Estimador de color independiente en CIELAB + k-means (prior sin fotos, sin HSV) | Recorte BGR → color + confianza | `app.contracts` | `ai/color_check.py`, `scripts/audit_hsv_dataset.py`, `training/fc_fase2.py` | 952 | `test_color_robusto.py` | **Vivo** |
| `ai/color_check.py` | Veto cruzado CNN-color vs. estimador independiente (`lab_seg_kmeans` o `hsv_rangos`) | Recorte + predicción CNN → decisión de veto | `ai.color_robusto`, `ai.transforms`, `app.contracts` | `ai/cnn_provider.py`, `training/*` (+4) | 261 | `test_m2d_forma_color.py`, `test_m2e_loso.py` | **Vivo** |
| `ai/cnn_provider.py` | Implementación viva de `ShapeProvider`: recorta, infiere con `CNNClassifier`, aplica `color_check` y `ShapeConsensus` bajo `_inference_lock` | `ShapeInputs` → `{track_id: TrackShape}` | `ai.cnn_classifier`, `ai.color_check`, `ai.preprocess`, `ai.shape_consensus`, `app.contracts` | `app/application.py`, `scripts/verificar_modelo_forma_color.py` | 333 | `test_cnn_provider.py`, `test_cnn_app.py`, `test_m2d_forma_color.py` | **Vivo** |
| `ai/percept.py` | `PerceptBuilder`: fusiona `Observation` (HSV/ArUco) + `{track_id: TrackShape}` → `Percept` inmutable con ámbito y `content_digest` | `Observation` + `TrackShape` → `Percept` | `app.contracts` | `app/application.py`, `app/live_simulation.py`, `simulation/ports.py` | 278 | `test_percept.py`, `test_integration_units.py` | **Vivo** |
| `ai/fuzzy_rules.py` | Definición declarativa de conjuntos difusos (trapezoidales/triangulares), 24+ reglas Mamdani y perfiles (`alineacion`, `aproximacion`, `final`, `marcador`, `buscar`) | Config → esquema validado | `app.contracts` | `ai/fuzzy.py`, `app/autonomy_integration.py` | 514 | `test_fuzzy.py` (vía `ai.fuzzy`) | **Vivo** |
| `ai/fuzzy.py` | Motor Mamdani puro (mínimo/máximo + defuzzificación por centroide sobre malla discreta) + detección de sobrepaso y ajuste a `PulseTable` | `FuzzyInput` → `FuzzyOutput(MotionIntent)` | `ai.fuzzy_rules`, `app.contracts` | `app/application.py`, `simulation/campaign.py`, `scripts/export_fuzzy_curves.py` | 411 | `test_fuzzy.py`, `test_m10_parametros.py` (+2) | **Vivo** |
| `ai/heuristics.py` | `HeuristicMachine`: máquina de estados de 8+ etapas (`BUSCAR`..`VERIFICAR`), selección de objetivo, presupuestos, degradación y abortos. Conserva enum heredado `Stage` (L64) | `(Percept, ActuationOutcome, now)` → `Decision` | `app.contracts`, `app.contract_adapters` | `app/application.py`, `app/autonomy_integration.py`, `simulation/campaign.py` | 1 374 | `test_heuristics.py`, `test_contracts.py` (+3) | **Vivo** |
| `ai/calibration.py` | Sugerencia de rangos HSV desde muestra de píxeles en calibrador visual | Píxeles HSV → intervalos propuestos | `app.vision_config` | `ui/color_calibrator.py` (dinámico/import) | 110 | `test_calibration_advanced.py` | **Vivo** (UI calibración) |
| `ai/profiles.py` | Gestión de perfiles HSV persistidos (`vision_profiles.local.json`) | Config visión ↔ JSON perfiles | `app.config` | `ui/vision_panel.py` (dinámico) | 106 | `test_calibration_advanced.py` | **Vivo** (UI calibración) |
| `ai/classifier.py` | Stub histórico de Fase 01 (`Classifier`, `PendingClassifier`, `ShapeClassifier`) | — | `app.models` | Ninguno | 28 | Ninguna | **Muerto** |

### 2.2 `app/`

| Módulo | Responsabilidad | Entradas / Salidas | Depende de (local) | Quién lo usa | Líneas | Pruebas que lo cubren | Estado |
|---|---|---|---|---|---:|---|---|
| `app/contracts.py` | Contratos v1 inmutables (`Percept`, `Decision`, `FuzzyInput/Output`, `ActuationOutcome`, `CycleRecord`, protocolos `MotionPort`/`ObservationPort`) | Tipos de datos | — | 50+ módulos en `ai/`, `app/`, `control/`, `simulation/` | 1 048 | `test_contracts.py` (+28) | **Vivo** |
| `app/application.py` | Composición central (`Application`), cola de tareas `jobs`, eventos UI, carga de CNN, inicio/cierre de autonomía y captura | Configs → hilos, servicios, sesiones | `ai.*`, `app.*`, `control.*`, `hardware.*`, `dataset.*` | `main.py`, `ui/*`, `scripts/demo_simulacion.py` | 918 | `test_application.py`, `test_integration_app.py` (+14) | **Vivo** |
| `app/autonomy_integration.py` | `VisionObservationPort`, `frame_digest`, `make_runtime_probe`, `load_p0_flag`, `AutonomySession`, `SIMULATION_EXAMPLES` | `VisionWorker` + `PerceptBuilder` → `Percept` | `ai.fuzzy_rules`, `ai.heuristics`, `app.autonomy_config`, `app.motion_policy`, `app.physical_measurements` | `app/application.py`, `ui/tabs/automatico.py`, `app/live_simulation.py` | 571 | `test_integration_units.py`, `test_integration_ui.py` (+6) | **Vivo** |
| `app/autonomy_config.py` | Validación fail-closed de `autonomy.local.json` y compuertas puras `gate_report` | JSON → config validada + `GateReport` | `app.contracts`, `app.motion_policy` | `app/application.py`, `control/controller.py`, `control/autonomy.py` | 465 | `test_autonomy_config.py`, `test_autonomy_runner.py` | **Vivo** |
| `app/pulse_table.py` | Carga/validación de `calibration/pulse_table.json` (v1/v2), interpolación lineal y mínimos efectivos | JSON/CSV → `PulseTable` | `app.contracts` | `app/application.py`, `ai/fuzzy.py`, `simulation/world.py`, `scripts/pulse_calibration.py` | 364 | `test_pulse_table.py`, `test_pulse_calibration.py` (+9) | **Vivo** |
| `app/live_simulation.py` | `WorldCoupledSimulator` y escenarios en vivo para operar la UI sin robot | `Command` → pose en `World` + `Observation` | `ai.percept`, `hardware.simulator`, `simulation.*` | `app/application.py`, `ui/tabs/automatico.py` | 312 | `test_integration_units.py`, `test_turn_and_atras.py` | **Solo simulación** |
| `app/config.py` | Configuración principal `config.local.json` (schema 3), rangos lógicos `servo_limits`/`check_servo_target` (base 35-90°, garra 35-60°), migración `arm` | JSON ↔ dict validado | `app.vision_config`, `app.physical_measurements` | 22+ módulos | 298 | `test_config.py` (+29) | **Vivo** |
| `app/vision_config.py` | Esquema y validación de `vision` (HSV, filtros, ROI, tracking, overlays) y `dataset_options` | Dict ↔ dict validado | — | `app/config.py`, `ai/calibration.py`, `dataset/*` | 247 | `test_config.py`, `test_cnn_training_data.py` (+4) | **Vivo** |
| `app/motion_policy.py` | Política M10: prohíbe laterales en automático y convierte zona muerta angular (5.5°+2°) a `ex` si hay `camera_hfov_deg` | Config autonomía → config ajustada + notas | `ai` | `app/autonomy_integration.py`, `control/autonomy.py`, `simulation/*` | 224 | `test_m10_parametros.py` | **Vivo** |
| `app/grip_geometry.py` | Propone `x_target`, `grip_roi` y `size_norm_grip` desde capturas medidas sin conversión px→cm | Mediciones → propuesta JSON | — | `scripts/proponer_agarre_desde_capturas.py` | 129 | `test_m10_parametros.py` | **Solo herramientas** |
| `app/contract_adapters.py` | Adaptadores `Observation` ↔ contratos v1 (`observation_with_classification`, etc.) | `Observation` ↔ `Target`/`Percept` | `ai.perception`, `app.config`, `app.contracts`, `app.models` | `ai/heuristics.py`, `simulation/campaign.py` | 88 | `test_contract_adapters.py` (+5) | **Vivo** |
| `app/video_diagnostics.py` | Contadores thread-safe de recepción de frames, drops, inferencia y captura | Eventos → métricas JSON | — | `hardware/camera.py`, `ai/vision.py`, `ai/cnn_provider.py`, `dataset/capture.py` | 84 | `test_video_capture_audit.py` | **Vivo** |
| `app/physical_measurements.py` | Lector validado de `calibration/medidas_fisicas.json` (base 35/75/90°, contacto cubo 45°/cilindro 48°/prisma 47°) | JSON → dict inmutable | `app.contracts` | `app/config.py`, `app/autonomy_integration.py`, `ui/tabs/manual.py`, `simulation/world.py` | 62 | `test_physical_measurements.py` | **Vivo** |
| `app/models.py` | Dataclasses base (`Command`, `Frame`, `Observation`, `DetectedObject`, `Marker`) | Tipos base | — | 18+ módulos | 51 | `test_application.py` (+22) | **Vivo** |

### 2.3 `control/` y `hardware/`

| Módulo | Responsabilidad | Entradas / Salidas | Depende de (local) | Quién lo usa | Líneas | Pruebas que lo cubren | Estado |
|---|---|---|---|---|---:|---|---|
| `control/autonomy.py` | `AutonomyRunner` (M5): único hilo autónomo con E/S; ciclo Observar→Decidir→Difusa→Compuerta→1 pulso→Esperar reposo; `ProposalBox`, `JsonlTelemetry` | `ObservationPort` + `MotionPort` + `DecidePort` + `FuzzyPort` → `CycleRecord` | `app.autonomy_config`, `app.config`, `app.contracts`, `app.models`, `app.motion_policy` | `app/application.py`, `control/controller.py`, `control/arm_sequence.py` | 1 260 | `test_autonomy_runner*.py` (6 suites) | **Vivo** |
| `control/command_dispatcher.py` | Único emisor secuenciado (`seq` creciente), cola `maxsize=8`, hilo `seguridad` (heartbeat 250 ms y recuperación desarmada), `stop-prioritario` fuera de cola | `Command` → `Future` + llamadas a `HTTPBridge` | `app.config`, `app.models`, `control.communication`, `control.safety`, `hardware.protocol`, `hardware.telemetry` | `app/application.py`, `control/controller.py` | 609 | `test_dispatcher.py`, `test_communications_recovery.py` (+3) | **Vivo** |
| `control/arm_sequence.py` | `ArmSequencer` (M10): envuelve `HeuristicMachine`; mueve base a 35° (detectar) y 75° (agarrar); guarda de cierre por forma (prohíbe 35°) | `(Percept, Outcome, now)` → `Decision` | `app.config`, `app.contracts`, `control.autonomy` | `app/application.py`, `ui/tabs/manual.py`, `scripts/campana_simulacion.py` | 360 | `test_m10_parametros.py` | **Vivo** |
| `control/controller.py` | Arbitraje de modos (`manual`/`dataset`/`automatico`), autorización de armado de un solo uso, `tick()` de lease y arranque de `AutonomyRunner` | Acciones UI → `Dispatcher` / `AutonomyRunner` | `app.autonomy_config`, `app.models`, `control.autonomy`, `control.communication`, `control.safety` | `app/application.py` | 360 | `test_dispatcher.py`, `test_autonomy_runner_session.py` (+4) | **Vivo** |
| `control/safety.py` | Estado de seguridad en memoria (`generation`, `session`, `session_owner`, `lease`, autorización de un solo uso, `invalidate`) | Consultas/mutaciones bajo `RLock` | — | `control/command_dispatcher.py`, `control/controller.py` | 140 | `test_autonomy_runner_session.py`, `test_dispatcher.py` | **Vivo** |
| `control/communication.py` | Máquina de estados de enlace (`Sin verificar`..`Recuperada-desarmado`/`Estado remoto desconocido`), backoff `0.5/1/2/3 s`, métricas 60 s | Eventos HTTP → estado y métricas | `hardware.telemetry` | `control/command_dispatcher.py`, `control/controller.py` | 78 | `test_communications_recovery.py` | **Vivo** |
| `hardware/simulator.py` | Simulador in-memory del firmware API 1 (interlocks, step servos 2°/65 ms, lease 1200 ms, challenge, STOP) | Acciones API 1 → dict JSON | `hardware.protocol` | `app/live_simulation.py`, tests | 179 | `test_communications_recovery.py` (+6) | **Solo simulación** |
| `hardware/bridge.py` | Cliente HTTP (`requests.Session`) con 4 propósitos (`control`, `stop`, `recovery`, `heartbeat`) y cabecera `X-Robot-Key` | `(action, params)` → dict JSON | `hardware.protocol`, `hardware.telemetry` | `app/application.py`, `scripts/diagnose_communications.py` | 129 | `test_communications_recovery.py`, `test_external_review.py` (+8) | **Vivo** |
| `hardware/camera.py` | Hilo `camara` (`cv2.VideoCapture` FFmpeg) con reconexión, `generation`, `frame_id`, marca `time.monotonic()` y frescura | `camera_url` → `snapshot()` con `Frame` | `app.models`, `app.video_diagnostics` | `app/application.py`, `scripts/diagnose_video.py` | 114 | `test_camera_dataset.py`, `test_perception.py` (+5) | **Vivo** |
| `hardware/protocol.py` | Validadores de respuestas `/api/health` y `/api/state`, `APIError` y lista `SEQUENCED` | Dict HTTP → validación o `APIError` | `app.config` | `control/command_dispatcher.py`, `hardware/bridge.py`, `hardware/simulator.py` | 71 | `test_config.py`, `test_communications_recovery.py` (+6) | **Vivo** |
| `hardware/telemetry.py` | Ventana deslizante de latencias (p50/p95/máx) y clasificación `error_kind` | Excepciones/tiempos → resumen | — | `control/command_dispatcher.py`, `control/communication.py`, `hardware/bridge.py` | 67 | `test_communications_recovery.py` | **Vivo** |
| `hardware/camera_controls.py` | Stub `Capability`/`CameraControls` (`NotImplementedError`) para ajustes HTTP ESP32-CAM | — | — | Ninguno | 33 | Ninguna | **Muerto** (espera físico) |

### 2.4 `ui/`, `dataset/`, `training/`, `simulation/`, `scripts/` y `firmware/`

| Grupo / Módulos clave | Responsabilidad | Líneas totales | Pruebas | Estado |
|---|---|---:|---|---|
| `ui/` (18 archivos: `main_window.py` 426L, `tabs/automatico.py` 706L, `tabs/manual.py` 540L, `tabs/dataset.py` 488L, `tabs/configuracion.py` 456L, `color_calibrator.py` 560L, `dataset_review.py` 1078L, `vision_panel.py` 329L, `components/widgets.py` 363L, etc.) | Interfaz clara Tkinter/ttk; `tick()` cada 80 ms; STOP global (`Esc`) y 4 pestañas; `automatico.py` solo ofrece `off/sombra/simulacion/propuesta` (no `hardware`). `dataset_review.py` es herramienta standalone (M0b). | 5 685 | `test_ui_redesign.py`, `test_integration_ui.py`, `test_review_ui.py`, `test_video_capture_audit.py` | **Vivo** (`dataset_review.py`: **Solo herramientas**) |
| `dataset/` (10 archivos: `capture.py` 253L, `burst.py` 101L, `storage.py` 124L, `quality.py` 54L, `normalize.py` 141L, `tools.py` 1015L, `labels.py` 753L, `review_tool.py` 734L, `inventory.py` 2647L) | Captura atómica con journal/rollback, ráfagas cancelables, revisión persistente `reviews.json`, correcciones aditivas `label_corrections.jsonl` e inventario de solo lectura (`inventory.py`). | 5 823 | `test_camera_dataset.py`, `test_dataset_advanced.py`, `test_labels.py`, `test_dataset_inventory.py`, `test_split_blocks.py` | **Vivo** (captura/ráfaga/tools) + **Solo herramientas** (`inventory.py`, `review_tool.py`) |
| `training/` (27 archivos: `data.py`, `augment.py`, `model.py`, `pipeline.py`, `forma_color.py`, `fc_model.py`, `fc_fase2.py`, `fc_loso.py`, `m2e_*.py`, etc.) | Entrenamiento offline en `.venv-train` (TensorFlow/Keras), experimentos M2/M2c/M2d/M2e, LOSO, evaluación externa y exportación a `weights.npz`/`model.onnx`. | 8 344 | `test_cnn_training_data.py`, `test_m2c_training.py`, `test_m2d_forma_color.py`, `tests/train/*` (omitidas sin TF) | **Solo herramientas** |
| `simulation/` (8 archivos: `world.py`, `camera.py`, `ports.py`, `shapes.py`, `scenarios.py`, `alignment.py`, `campaign.py`) | Simulación física 2D con tabla de pulsos, cámara sintética (320×240, HFOV 60° ficticio), doble de formas y campaña E2E de 126 corridas (M15). | 2 080 | `test_simulation_world.py`, `test_simulation_scenarios.py`, `test_m15_campana.py`, `test_m10_parametros.py` | **Solo simulación** |
| `scripts/` (30 archivos: `check_software.py`, `audit_publication.py`, `pulse_calibration.py`, `campana_simulacion.py`, `demo_simulacion.py`, `run_simulated_cycle.py`, `audit_hsv_dataset.py`, `calibrar_hsv_dataset.py`, `train_*.py`, `diagnose_*.py`, etc.) | Utilidades CLI de verificación, calibración, entrenamiento y diagnóstico. Dos scripts muertos confirmados por M15/M16: `benchmark_capture_audit.py` (50L) y `validate_video_pipeline.py` (147L). | 6 524 | Cobertura parcial (`test_color_robusto.py`, `test_m15_campana.py`, `test_pulse_calibration.py`) | **Solo herramientas** (2 **Muerto**) |
| `firmware/Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino` | Firmware principal API 1 en ESP32 Dev Module: tarea FreeRTOS `actuatorTask` (5 ms), watchdog 1200 ms, interlocks ruedas/servos, HTTP en puerto 80. | 334 | Probado indirectamente vía `hardware/simulator.py` (sin compilación SDK en repo) | **Vivo** (hardware) |
| `firmware/historico_recuperado/*` (8 archivos `.ino`) | Copias históricas recuperadas (V4, V6, V7, Robodacta). No se compilan ni usan en producción. | 3 436 | Ninguna | **Muerto** (archivo histórico) |

---

## 3. Diagramas de arquitectura y flujo de un ciclo real

### 3.1 Arquitectura general del sistema (**[verificado leyendo código]**)

```mermaid
flowchart TB
    subgraph HW["Hardware físico (Wi-Fi local)"]
        CAM["ESP32-CAM OV5640\nMJPEG :81/stream"]
        ESP["ESP32 Principal\nRobot4WD_Firmware_V1.ino\nHTTP :80 + FreeRTOS actuatorTask"]
    end

    subgraph PC["Aplicación Python única (main.py -> app/application.py)"]
        UI["UI Tkinter (Hilo principal)\nui/main_window.py + tabs/*\ntick() cada 80 ms"]
        HCAM["hardware/camera.py\nCamera._run (hilo camara)"]
        VW["ai/vision.py\nVisionWorker._run (hilo percepcion)"]
        PERC["ai/perception.py\nPerception.process (HSV + ArUco + Track)"]
        CNN["ai/cnn_provider.py\nCNNShapeProvider.__call__\n(CNNClassifier + color_check + ShapeConsensus)"]
        PORT["app/autonomy_integration.py\nVisionObservationPort.latest_percept\n+ PerceptBuilder.build"]
        RUNNER["control/autonomy.py\nAutonomyRunner._run\n(hilo runner-autonomia)"]
        ARM["control/arm_sequence.py\nArmSequencer.__call__"]
        HEUR["ai/heuristics.py\nHeuristicMachine.__call__"]
        FUZZY["ai/fuzzy.py\nFuzzyController.__call__"]
        CTRL["control/controller.py\nController (modos, lease, compuertas)"]
        DISP["control/command_dispatcher.py\nDispatcher (hilos despacho, seguridad, stop-prioritario)"]
        BR["hardware/bridge.py\nHTTPBridge (control/stop/recovery/heartbeat)"]
    end

    CAM -->|HTTP MJPEG| HCAM
    HCAM -->|Frame| VW
    VW --> PERC
    PERC -->|Result| PORT
    PORT --> CNN
    CNN -->|TrackShape| PORT
    PORT -->|Percept| RUNNER
    RUNNER --> ARM
    ARM --> HEUR
    RUNNER --> FUZZY
    RUNNER -->|MotionPort| DISP
    UI -->|STOP / Armar / Aprobar| CTRL
    CTRL --> RUNNER
    CTRL --> DISP
    DISP --> BR
    BR -->|HTTP API 1 + X-Robot-Key| ESP
```

### 3.2 Flujo exacto de un ciclo real (funciones y archivos verificados) (**[verificado leyendo código]**)

```mermaid
sequenceDiagram
    participant Cam as ESP32-CAM
    participant HCam as hardware/camera.py<br/>Camera._run()
    participant VW as ai/vision.py<br/>VisionWorker._run()
    participant Perc as ai/perception.py<br/>Perception.process()
    participant VPort as app/autonomy_integration.py<br/>VisionObservationPort.latest_percept()
    participant CNN as ai/cnn_provider.py<br/>CNNShapeProvider.__call__()
    participant PB as ai/percept.py<br/>PerceptBuilder.build()
    participant Run as control/autonomy.py<br/>AutonomyRunner._run()
    participant Arm as control/arm_sequence.py<br/>ArmSequencer.__call__()
    participant Heur as ai/heuristics.py<br/>HeuristicMachine.__call__()
    participant Fuz as ai/fuzzy.py<br/>FuzzyController.__call__()
    participant Gate as app/autonomy_config.py<br/>gate_report()
    participant Disp as control/command_dispatcher.py<br/>Dispatcher.submit() / _run()
    participant FW as firmware/Robot4WD_Firmware_V1.ino<br/>drive() / actuatorTask()

    Cam->>HCam: cv2.VideoCapture.read()
    HCam->>VW: Camera.snapshot() -> Frame(id, generation, received_at)
    VW->>Perc: Perception.process(frame) [HSV, morfología, tracking, ArUco]
    Perc-->>VW: Result(frame, observation, normalized)
    Run->>VPort: AutonomyRunner._next_percept() -> latest_percept()
    VPort->>CNN: CNNShapeProvider.__call__(ShapeInputs)
    Note over CNN: preprocess -> CNNClassifier.predict()<br/>-> check_color() -> ShapeConsensus.update()
    CNN-->>VPort: {track_id: TrackShape}
    VPort->>PB: PerceptBuilder.build(observation, provenance, shapes, digest)
    PB-->>Run: Percept (inmutable, con content_digest)
    Run->>Arm: self._decide(percept, pending_outcome, now)
    Arm->>Heur: HeuristicMachine.__call__(percept, outcome, now)
    Heur-->>Arm: Decision(stage, kind, profile, caps, servo)
    Arm-->>Run: Decision (con guarda de base 35/75 y cierre por forma)
    alt Decision.kind == MOVE
        Run->>Fuz: FuzzyController.__call__(FuzzyInput)
        Fuz-->>Run: FuzzyOutput(MotionIntent: pattern, ms)
        Run->>Gate: self._gate(runtime_state) [re-evaluación pre-envío]
        Gate-->>Run: GateReport(ok=True)
        Run->>Disp: DispatcherMotionPort.drive() -> Dispatcher.submit(Command)
        Disp->>FW: HTTPBridge.request("drive") -> POST /api/drive
        FW->>FW: acceptCommand() -> digitalWrite() -> actuatorTask() detiene tras ms
        FW-->>Disp: 200 OK {"ok": true, "ms": ...}
        Disp-->>Run: Future.result() (ACK lógico)
        Run->>VPort: _wait_settled(): espera ACK + settle_ms + camera_latency_ms<br/>+ nuevo frame_id + reposo visual (rest_epsilon)
    end
```

---

## 4. Concurrencia: hilos, colas, candados y temporizadores

Todos los elementos de esta sección han sido **[verificado ejecutando]** (escaneo AST/regex sobre todo el código) y **[verificado leyendo código]**.

### 4.1 Hilos del sistema

| Nombre de hilo | Archivo y línea | Tipo | Responsabilidad |
|---|---|---|---|
| Principal (Tkinter) | `main.py` / `ui/main_window.py` | Principal | Renderizado UI, `tick()` cada 80 ms, renovación de `Controller.tick()`, eventos de usuario y `Esc` (STOP) |
| `archivos-y-ciclo` | `app/application.py:100` | Daemon | Ejecuta `Application.jobs` (`maxsize=8`) bajo `operation_lock` (reconfiguración, capturas, exportaciones) |
| `camara` | `hardware/camera.py:41` | Daemon | Lectura continua de `cv2.VideoCapture`, reconexión tras `camera_retry_s`, actualiza último `Frame` |
| `percepcion` | `ai/vision.py:63` | Daemon | Consume último `Frame` nuevo de `Camera`, ejecuta `Perception.process()`, guarda último `Result` |
| `despacho` | `control/command_dispatcher.py:38` | Daemon | Consume `Dispatcher.queue` (`maxsize=8`), ejecuta órdenes HTTP secuenciadas (`seq++`) |
| `seguridad` | `control/command_dispatcher.py:39` | Daemon | Hilo supervisor: heartbeat cada `heartbeat_s` (250 ms), verifica lease del controlador, recuperación desarmada |
| `stop-prioritario` | `control/command_dispatcher.py:120` | Daemon (bajo demanda) | Envía `POST /api/stop` y `GET /api/state` por `stop_bridge` independiente, sin cola ni `capture_gate` |
| `runner-autonomia` | `control/autonomy.py:551` | Daemon (por sesión) | Bucle de control autónomo `AutonomyRunner._run()`; reporta actividad cada ≤ 20 ms (`WAIT_SLICE_S`) |
| `mundo-simulado` | `app/live_simulation.py:172` | Daemon (solo sim) | Bombea frames sintéticos del mundo 2D en modo simulación |
| `rafaga` | `dataset/burst.py:35` | Daemon (bajo demanda) | Captura espaciada de ráfagas del dataset con guardas repetidas |
| `cierre` / `ui-*` | `ui/main_window.py:417`, `ui/tabs/automatico.py:341` | Daemon (bajo demanda) | Cierre ordenado sin congelar Tk; acciones asíncronas de pestaña Automático |
| `QueueListener` | `app/application.py:58` | Daemon | Drena cola de logging (`maxsize=2000`) a `logs/robot.log` rotativo |
| `actuatorTask` (ESP32) | `firmware/Robot4WD_Firmware_V1.ino:110` | FreeRTOS (5 ms) | Corta ruedas al vencer `motorMs`, ejecuta pasos de servo (2°/65 ms), vigila `LEASE_MS=1200 ms` y cambios de red |

### 4.2 Candados (Locks) y orden de adquisición crítico

| Candado | Ubicación | Quién lo toma y qué protege | Riesgo conocido |
|---|---|---|---|
| `Safety.lock` (`RLock`) | `control/safety.py:48` | `Dispatcher`, `Controller`, `Application.update_config`. Protege `generation`, `session`, `connected`, `state`, `queue.put/cancel`. | **Hallazgo M17 #2**: en `Dispatcher._run()` se resolvía `future.set_result()` dentro del candado (puede ejecutar callbacks bajo lock). |
| `Application.capture_lock` = `Dispatcher.capture_gate` (`Lock`) | `app/application.py:93`, `control/command_dispatcher.py:52` | Mutua exclusión entre captura de dataset y envío/ejecución de órdenes. **STOP nunca lo toma.** | `355fdd1` corrigió falso bloqueo en `make_runtime_probe`; **Hallazgo M17 #1** detectó regresión residual en pruebas/guarda. |
| `Dispatcher.stop_lock` (`Lock`) | `control/command_dispatcher.py:42` | Serializa la creación del hilo `stop-prioritario`. | Bajo riesgo. |
| `Application.operation_lock` (`Lock`) | `app/application.py:92` | Serializa trabajos en `archivos-y-ciclo`. | Bajo riesgo. |
| `Application.autonomy_lock` (`RLock`) | `app/application.py:79` | Protege `autonomy_session`, `autonomy_starting` y `autonomy_records`. | Bajo riesgo. |
| `CNNShapeProvider._inference_lock` (`Lock`) | `ai/cnn_provider.py:91` | Serializa inferencia NumPy/ONNX sin bloquear consultas UI (`_lock` separado L89). | Bien separado (auditoría 03/12). |
| `Camera.lock` / `Camera.lifecycle` | `hardware/camera.py:15-16` | Protegen último `Frame` y arranque/detención del stream. | **Hallazgo M17 #3**: orden de snapshot y frescura. |
| `Controller._lock` (`RLock`) | `control/controller.py:57` | Protege `runner`, `autonomy`, `proposals`. Toma `Safety.lock` dentro (`_lock` → `Safety.lock`). | Mantener orden fijo para evitar deadlock. |
| `guard` (`SemaphoreHandle_t`) | `Robot4WD_Firmware_V1.ino:49` | Protege `RobotState st` entre `WebServer` y `actuatorTask`. Sin red dentro del mutex. | Bien diseñado. |

### 4.3 Temporizadores y caducidades clave

| Parámetro / Constante | Valor por defecto | Archivo | Efecto al vencer |
|---|---:|---|---|
| `LEASE_MS` (firmware) | `1200 ms` | `Robot4WD_Firmware_V1.ino:41` | `latchStop("heartbeat_timeout")` en ESP32 |
| `heartbeat_s` | `0.25 s` | `app/config.py:56` | Periodo de envío de `POST /api/heartbeat` |
| `HEARTBEAT_CONFIRMATION_LIMIT_S` | `0.75 s` | `control/communication.py` | Supervisor dispara `stop()` si no se confirma heartbeat |
| `controller_lease_s` | `0.65 s` | `app/config.py:57` | Si UI/`Controller.tick()` deja de renovar, se suspende heartbeat y se detiene |
| `RUNNER_ACTIVITY_MAX_AGE_S` | `1.0 s` | `control/autonomy.py:70` | Si `AutonomyRunner` se cuelga > 1 s, `Controller.tick()` deja de renovar lease |
| `STATE_MAX_AGE_S` | `0.75 s` | `control/communication.py` | Estado remoto se considera caducado (`stale_state`) |
| `frame_max_age_s` / `max_percept_age_s` | `0.8 s` | `app/config.py:60`, `autonomy_config.py:94` | Fotograma/percepción obsoleta; cuenta como fotograma perdido |
| `ACK_TIMEOUT_S` | `1.0 s` | `control/autonomy.py:73` | Aborto terminal del Runner si una orden no recibe ACK |
| `OBSERVATION_TIMEOUT_S` | `2.0 s` | `control/autonomy.py:76` | Aborto terminal del Runner si tras un pulso no llega fotograma válido en reposo |
| `approval_ttl_s` / `arm_authorization_ttl_s` | `5.0 s` | `app/autonomy_config.py:95-96` | Caduca propuesta pendiente o autorización de armado de un solo uso |
| `UI tick` | `80 ms` | `ui/main_window.py:166` | Refresco de interfaz y renovación de `Controller.tick()` |
| `MOTOR_DEADTIME_MS` | `50 ms` | `Robot4WD_Firmware_V1.ino:45` | Tiempo mínimo entre dos pulsos motrices (`actuators_busy`) |

---

## 5. Mapa completo de configuración y calibración física pendiente

### 5.1 `config.local.json` (`app/config.py` + `app/vision_config.py`, schema 3) (**[verificado leyendo código]**)

| Clave | Valor por defecto | Quién la lee | ¿Requiere calibración física? |
|---|---|---|---|
| `simulation` | `True` | `Application`, `Controller`, `autonomy_config` | No (selector de modo) |
| `robot_url`, `camera_url`, `api_key` | `""` | `HTTPBridge`, `Camera` | **Sí** (red real ESP32/ESP32-CAM; `robot_url` DHCP puede variar) |
| `timeout_s` | `0.18` (rango 0.05–0.30) | `HTTPBridge` | **Sí** (operador observó p95 312 ms en 0.30 s; 0.18 s es agresivo en Wi-Fi real) |
| `heartbeat_s` / `controller_lease_s` | `0.25` / `0.65` | `Dispatcher`, `Safety` | Validar bajo carga física con video simultáneo |
| `frame_max_age_s` / `camera_timeout_ms` | `0.8` / `1500` | `Camera`, `make_runtime_probe` | Validar contra latencia real medida |
| `pulse_min_ms` / `pulse_max_ms` / `pulse_ms` | `50` / `700` / `150` | `Dispatcher`, `RunnerSettings`, `ui/tabs/manual.py` | Fijados por firmware (50–700 ms) |
| `patterns` (10 patrones Mecanum) | `adelante=[-1,1,-1,1]`, `girar_izquierda=[1,1,1,1]`, etc. | `Dispatcher`, `RunnerSettings` | **Sí** (reconfirmar sentido de `girar_izquierda`/`girar_derecha` tras M7a-FIX) |
| `servos.garra` / `servos.base` | garra `35–60°` (home 60); base `35–90°` (home 75) | `config.servo_limits`, `Dispatcher`, `RunnerSettings` | Medidos 02/12 (`medidas_fisicas.json`), falta validar agarre completo en ciclo |
| `arm` | `base_detect_deg: 35`, `base_grasp_deg: 75` | `ArmSequencer` | Medidos 03/12, **sin probar físicamente en secuencia autónoma** |
| `aruco` | `DICT_4X4_50`, cubo 0, cilindro 1, prisma 2 | `Perception`, `HeuristicMachine` | **Sí** (imprimir carteles y validar detección a distancia real) |
| `vision.rotation`, `flip_*`, `digital.*` | `0`, `False`, neutros | `transforms.py`, `Perception` | **Sí** (cámara real requiere rotación 270° según historial Fase 03.4-R) |
| `vision.hsv` (`rojo`, `verde`, `azul`) | Rangos genéricos de software | `Perception`, `color_check` | **Sí** (crítico: HSV por defecto tiene 15.3% recall en verde y 97% FP en negativos según M14) |
| `vision.grip_roi` | `[0.35, 0.65, 0.30, 0.30]` | `Perception`, `PerceptBuilder` | **Sí** (placeholder no calibrado) |
| `vision.open_kernel`, `close_kernel`, `min_area`, `filters.*`, `tracking.*` | `3`, `5`, `80`, permisivos | `Perception` | **Sí** (ajustar con montaje e iluminación definitivos) |

### 5.2 `autonomy.local.json` (`app/autonomy_config.py`, schema 1) y `autonomy.local.p0.json` (**[verificado leyendo código]**)

| Clave | Valor por defecto | Quién la lee | ¿Requiere calibración física? |
|---|---|---|---|
| `mode` / `hardware_allowed` | `"off"` / `False` | `Controller`, `AutonomyRunner`, `gate_report` | Habilitar solo tras superar todas las compuertas |
| `pulse_table_path` | `"calibration/pulse_table.json"` | `Application`, `PulseTable` | Medida 02/12 (n=3, sin `atras`, sin deriva en adelante/derecha, sin voltaje de batería) |
| `limits.*` (`global_max_ms=200`, `max_pulses_per_stage=20`, `max_ms_per_stage=3000`, `cycle_timeout_s=300`, `max_no_effect=2`, etc.) | Políticas conservadoras | `RunnerSettings`, `AutonomyRunner` | Ajustar según pruebas físicas escalonadas |
| `visual_feedback.settle_ms` / `settle_calibrated` | `500` / `False` | `RunnerSettings`, `gate_report` | **Sí (BLOQUEA `hardware`)** — usar M19 |
| `visual_feedback.camera_latency_ms` / `camera_latency_calibrated` | `500` / `False` | `RunnerSettings`, `ArmSequencer`, `gate_report` | **Sí (BLOQUEA `hardware`)** — usar M19 |
| `visual_feedback.rest_epsilon` / `rest_calibrated` | `0.02` / `False` | `RunnerSettings`, `gate_report` | **Sí (BLOQUEA `hardware`)** — usar M19 |
| `classifier.model_dir` | `"models/current"` | `Application._load_shape_provider` | Apunta a pesos actuales (ver Etapa 5) |
| `classifier.min_crop_px` | `None` | `CNNShapeProvider`, `gate_report` | **Sí (BLOQUEA `hardware`)** — usar M19 |
| `classifier.consensus_n` / `consensus_m` / `confidence_threshold` / `margin_threshold` | `3` / `5` / `None` / `None` | `CNNShapeProvider`, `ShapeConsensus` | **Sí** (calibrar sobre modelo reentrenado e independiente; ver M20) |
| `classifier.color_veto` / `color_veto_estimator` | `{rojo:True, verde:False, azul:False}` / `"lab_seg_kmeans"` | `CNNShapeProvider`, `color_check` | Revisar tras reentrenamiento con recortes M14 |
| `grip.x_target`, `size_norm_far`, `size_norm_grip`, `calibrated` | `None`, `None`, `None`, `False` | `RunnerSettings`, `PerceptBuilder`, `gate_report` | **Sí (BLOQUEA `hardware`)** — usar M19 |
| `motion_policy.camera_hfov_deg` | `None` | `motion_policy.apply` | **Sí** (sin HFOV medido, la zona muerta angular de 5.5° queda inactiva) |
| `heuristic.grip_contact_deg` / `grip_squeeze_deg` | `{cubo:45, cilindro:48, prisma:47}` (de `medidas_fisicas.json`) / `0` | `HeuristicMachine`, `ArmSequencer` | `grip_squeeze_deg=0` **sin validar agarre real** |
| `heuristic.marker_size_norm_far` / `marker_size_norm_deposit` | `None` / `None` | `RunnerSettings._marker_proximity`, `HeuristicMachine` | **Sí** (sin ellos, el robot no puede aproximarse al marcador ArUco de depósito) |
| `autonomy.local.p0.json` (`p0_contenido`, `nota`) | Ausente (`False`) | `load_p0_flag` → `make_runtime_probe` | **Sí (BLOQUEA `propuesta` y `hardware`)** — diagnosticar rueda al encender |

---

## 6. Inventario de ramas paralelas y matriz de conflictos previsibles

Todas las ramas fueron inspeccionadas mediante `git log` y `git diff --stat HEAD...origin/<rama>` contra `origin/feat/fase-09-integracion` (`355fdd1`) (**[verificado ejecutando]** y **[verificado leyendo código]**):

| Rama | Agente | Commits sobre base | Integrada en base | Qué aporta | Conflictos previsibles al integrar |
|---|---|---:|:---:|---|---|
| `feat/fase-09-integracion` | Base | 0 (`355fdd1`) | **Sí (base)** | M0–M10 + M15 (simulación E2E 126 corridas + informe código muerto) + fix compuerta de captura | — |
| `feat/fase-14-percepcion-robusta` | M14 | 8 (`f561717`) | No | `vision.enabled_colors`, `PerceptionRobusta` (Lab+Otsu+`lab_seg_kmeans`), filtros de rechazo, `crop_refine`, regenerador/exportador de recortes Colab | **Medio** si se integra junto con M16 (ambas tocan/refieren `ai/vision.py` o `app/vision_config.py`; M14 edita `ai/perception.py`, `ai/profiles.py`, `ai/vision.py`, `app/vision_config.py`, `training/data.py`, `ui/vision_panel.py`, `ui/tabs/configuracion.py`). **Bajo** con M17/M18/M19/M20. |
| `audit/m17` | M17 | 6 (`627f02f`) | No | Auditoría de ruta crítica + 5 parches aislados en `evidencias/fase17_auditoria/parches/*.diff` + suites independientes (`tests/test_m17_*.py`) | **Bajo** (los parches son `.diff` a aplicar selectivamente sobre `app/autonomy_integration.py`, `control/command_dispatcher.py`, `hardware/camera.py`, `ai/cnn_classifier.py`). Revisar solapamiento de parche #1 con `355fdd1`. |
| `feat/fase-18-anotador-y-captura` | M18 | 4 (`a4e8b65`) | No | Anotador Tkinter de cajas (`tools/anotador_cajas/`), evaluador IoU con IC, matriz de cobertura real del dataset y plan de captura dirigida | **Ninguno** (100% archivos nuevos en `tools/anotador_cajas/`, `scripts/`, `docs/`, `tests/`, `evidencias/`). |
| `feat/fase-19-asistente-calibracion` | M19 | 6 (`cd44a28`) | No | Asistente CLI/GUI sin movimiento (`tools/asistente_calibracion/`) para medir latencia ArUco, reposo visual, agarre y asentamiento + escritura atómica segura | **Ninguno** (100% archivos nuevos en `tools/asistente_calibracion/`, `scripts/`, `docs/`, `tests/`, `evidencias/`). |
| `feat/fase-20-umbrales-cnn` | M20 | ~5 (`6a4feb2`) | No | Auditoría de modelos CNN en `Datos`, evaluación calibración/temperatura (ECE/NLL), barrido de 200 umbrales de consenso y cuaderno `training/colab_v2/entrenamiento_v2.ipynb` | **Ninguno** (100% archivos nuevos en `training/colab_v2/`, `scripts/`, `docs/`, `tests/`, `evidencias/`). |
| `feat/fase-09-entrega` | M09 | 2 (`5a1bf8c`) | No | Empaquetador reproducible `scripts/build_delivery.py` (1 782 L), `entrega/mapa_entrega.json`, `entrega/README_plantilla.txt` y pruebas | **Bajo** (solo toca `README.md` + archivos nuevos; habrá que actualizar `mapa_entrega.json` tras integrar M14/M17/M18/M19/M20). |
| `feat/fase-16-limpieza` | M16 | 3 (`f98b879`) | No | Elimina 3 archivos muertos (`ai/classifier.py`, `scripts/benchmark_capture_audit.py`, `scripts/validate_video_pipeline.py`) y crea `docs/INDICE.md` | **Ninguno** con las demás ramas (solo borra 3 archivos sin consumidores y añade 2 docs). |
| `feat/fase-13-colab` | M11/M11b | 12 (`71f088e`) | No | Flujo anterior de exportación/importación Colab (`training/colab_*.py`, `training/recorte_robusto.py`) y propuesta de perfil HSV inactivo | **Superado parcialmente** por M14 (exportador de recortes) y M20 (`training/colab_v2/`). Conviene rescatar solo `training/colab_import.py` si hace falta importar pesos `.keras` → `weights.npz`/`model.onnx`, evitando duplicar cuadernos. |
| `feat/fase-22-experimento-entrada-cnn` | M22 | 2 (`cbbbad2`) | No | Experimento controlado de entrada CNN + Grad-CAM (`training/experimento_entrada/`, `scripts/exportar_experimento_entrada.py`, `docs/EXPERIMENTO_ENTRADA_CNN.md`) | **Ninguno** (100% archivos nuevos: 10 archivos, 4 567 líneas). |
| `data/dataset-2026-12-04` | Datos | 3 (`61c17b2`) | Rama de datos (solo lectura) | Dataset real (2 824 archivos en `dataset/`), `models/` (180 archivos) y `colab/` (resultados de entrenamiento en Drive) | No se fusiona con ramas de código (rama independiente de datos). |

### 6.1 Auditoría exhaustiva de las 35 ramas remotas (`git branch -r` + `git merge-base --is-ancestor`)

Verificación directa ejecutada contra `origin/feat/fase-09-integracion` (`355fdd1`) (**[verificado ejecutando]**):

- **Total de ramas remotas (excluyendo `HEAD`):** **35**
  - **24 ramas YA contenidas** en `origin/feat/fase-09-integracion` (`merge-base --is-ancestor` = 0):
    `origin/main` (`4bd6ba6`), `origin/ui/fase-01-1` (`46e20f8`), `origin/docs/contexto-agentes` (`73a0ce9`), `origin/feat/fase-03-vision` (`73a0ce9`), `origin/feat/fase-04-base` (`7860a96`), `origin/feat/fase-04-contratos` (`4dffc48`), `origin/feat/fase-04-inventario-dataset` (`31681fb`), `origin/feat/fase-04-revision-etiquetas` (`afaf651`), `origin/feat/fase-04-split-color` (`ecd1e89`), `origin/feat/fase-04-split-negativos` (`7860a96`), `origin/feat/fase-05-cnn` (`8fde885`), `origin/feat/fase-05c-mejoras` (`b7f1fb1`), `origin/feat/fase-05d-forma-color` (`6946cdd`), `origin/feat/fase-06-difusa` (`a608b6d`), `origin/feat/fase-07a-heuristica` (`79e3164`), `origin/feat/fase-07b-autonomia` (`8d67768`), `origin/feat/fase-08a-integracion` (`f6d8a0f`), `origin/feat/fase-08b-calibracion-hw` (`3c886ec`), `origin/feat/fase-09-integracion` (`355fdd1`), `origin/feat/fase-10-hsv-auditoria` (`0232573`), `origin/feat/fase-11-giro-atras` (`fa254cc`), `origin/feat/fase-12-parametros` (`e5cd282`), `origin/feat/fase-15-simulacion-e2e` (`1c44dea`), `origin/fix/auditoria-camara-dataset` (`f509c9e`).
  - **11 ramas con commits propios SIN integrar en `feat/fase-09-integracion`:**
    1. `origin/feat/fase-16-limpieza` (`f98b879`, +3 commits): limpieza de 3 archivos muertos + `docs/INDICE.md`.
    2. `origin/audit/m17` (`627f02f`, +6 commits): auditoría de ruta crítica + 5 parches `.diff` + pruebas independientes.
    3. `origin/feat/fase-14-percepcion-robusta` (`f561717`, +8 commits): `enabled_colors`, `PerceptionRobusta`, filtros, `crop_refine` y exportador Colab.
    4. `origin/feat/fase-18-anotador-y-captura` (`a4e8b65`, +4 commits): anotador Tkinter de cajas, evaluador IoU, matriz de cobertura y plan de captura.
    5. `origin/feat/fase-19-asistente-calibracion` (`cd44a28`, +6 commits): asistente CLI/GUI de calibración física y escritura segura.
    6. `origin/feat/fase-20-umbrales-cnn` (`6a4feb2`, +6 commits): evaluación calibración CNN, barrido de umbrales y Colab v2.
    7. `origin/feat/fase-09-entrega` (`5a1bf8c`, +2 commits): empaquetador reproducible `scripts/build_delivery.py` del ZIP de rúbrica.
    8. `origin/feat/fase-13-colab` (`71f088e`, +12 commits): flujo previo Colab M11/M11b (parcialmente superado por M14+M20; útil `colab_import.py`).
    9. `origin/feat/fase-22-experimento-entrada-cnn` (`cbbbad2`, +2 commits): experimento de representaciones de entrada CNN + Grad-CAM + cuaderno Colab (10 archivos nuevos).
    10. `origin/data/dataset-2026-12-04` (`61c17b2`, +3 commits): rama independiente de datos/modelos/Colab (no se fusiona con código).
    11. `origin/audit/m21-revision-integral` (esta rama): auditoría integral M21 (solo `docs/revision_m21/` y `evidencias/fase21_revision/`).
