# Informe de código no usado, duplicados y restos históricos (módulo M15)

**Fecha:** 03/12/2026 · **Rama:** `feat/fase-15-simulacion-e2e` (sobre base `e5cd282`) · **Modo:** solo lectura (**no se eliminó ningún archivo ni símbolo**).

## Método de verificación

1. Análisis estático por AST de todos los archivos `.py` del repositorio (excluyendo `.venv/` y `.git/`), separando referencias en producción (`app/`, `ai/`, `control/`, `hardware/`, `ui/`, `simulation/`), herramientas (`scripts/`, `training/`, `dataset/`) y pruebas (`tests/`).
2. Confirmación manual con `git grep` de cada candidato para descartar usos internos dentro del propio módulo, callbacks de Tkinter y protocolos estructurales.
3. Revisión de scripts históricos, duplicados funcionales y documentación de compatibilidad.

---

## 1. Clasificación: «Seguro de retirar»

Elementos sin referencias activas en producción ni en pruebas (o sustituidos por contratos v1 ya integrados) que pueden retirarse en una limpieza dedicada sin afectar la suite actual ni el robot.

| Elemento / Ruta | Tipo | Evidencia (`git grep` / AST) | Motivo y nota de retirada |
|---|---|---|---|
| `ai/classifier.py` (`Classifier`, `PendingClassifier`, `ShapeClassifier`) | Módulo completo (28 líneas) | `0` importaciones en producción, `0` en `scripts/`, `0` en `tests/`. `git grep` solo encuentra su propia definición. | Resto histórico de fase 01 (`Frame → Observation`). La aplicación usa `app.autonomy_integration.ShapeProvider` / `NoModelShapes` y `ai.cnn_provider.CNNShapeProvider` / `ai.cnn_classifier.CNNClassifier`. |
| `ai/vision.py::Vision` y `ai/vision.py::LatestObservation` (líneas 13–29) | Protocolo y clase auxiliares | `0` referencias fuera de `ai/vision.py` (en producción, scripts y pruebas). `VisionWorker` (línea 31+) sí es producción activa. | Restos de fase 01 previos a `VisionWorker` y `VisionObservationPort`. Retirar solo esas dos definiciones; **conservar `VisionWorker`**. |
| `scripts/benchmark_capture_audit.py` | Script puntual | `0` referencias en `tests/`, `0` en `docs/`, `0` en `*.bat`. | Script ad-hoc de auditoría de captura del 03/12/2026 ya cerrada. |
| `scripts/validate_video_pipeline.py` | Script puntual | `0` referencias en `tests/`, `0` en `docs/`, `0` en `*.bat`. | Script de validación manual del pipeline de video sin consumidores automáticos. |

---

## 2. Clasificación: «Retirar después de validar en físico»

Elementos que hoy no se llaman desde la aplicación principal, pero que dependen de validaciones físicas pendientes o sirven de respaldo/diagnóstico durante las pruebas con hardware real.

| Elemento / Ruta | Tipo | Evidencia (`git grep` / AST) | Por qué esperar a la validación física |
|---|---|---|---|
| `hardware/camera_controls.py` (`Capability`, `CameraControls`) | Módulo (33 líneas) | `0` importaciones en producción, `scripts/` y `tests/`. | Stub conservador para ajustes remotos de la ESP32-CAM (`NotImplementedError` hasta verificar el firmware real de cámara). Retirar solo si se confirma definitivamente que no se usarán ajustes HTTP de cámara. |
| `scripts/diagnose_video.py` | Script de diagnóstico | `0` en `tests/`, `1` referencia en `docs/`. | Útil para diagnosticar la ESP32-CAM física durante pruebas en campo; retirar o archivar tras cerrar validación física de video. |
| `scripts/diagnose_communications.py` | Script de diagnóstico | `1` en `tests/`, `2` en `docs/`. | Herramienta de diagnóstico de enlace ESP32 (heartbeat/STOP/Wi-Fi); conservar hasta validar P0 y recuperación física Wi-Fi. |
| `app/grip_geometry.py` + `scripts/proponer_agarre_desde_capturas.py` | Módulo + script de calibración (M10) | `0` importaciones en la app principal; usado por el script y `tests/test_m10_parametros.py`. | Herramienta activa para la medición física pendiente de `x_target`, `grip_roi`, `size_norm_grip` y `camera_hfov_deg`. |
| `scripts/calibrar_hsv_dataset.py` y `scripts/audit_hsv_dataset.py` | Scripts de calibración/auditoría HSV | `1` prueba cada uno, `1` doc cada uno. | Necesarios mientras el agente M14 y las pruebas físicas cierran perfiles HSV con el montaje definitivo. |
| `scripts/pulse_calibration.py` | Script de calibración física (M7a) | `1` prueba, `3` docs. | Genera `calibration/pulse_table.json`; necesario si se recalibran pulsos tras resolver P0 o cambiar batería/superficie. |
| `ai/heuristics.py` perfiles por defecto con laterales (`izquierda`/`derecha`) | Configuración heredada en código | `app/motion_policy.py` retira los laterales al cargar y `AutonomyRunner` aborta si llegan. | Conservar la capa de defensa en profundidad hasta confirmar en físico que la alineación solo por giros cumple todos los casos. |

---

## 3. Clasificación: «Conservar (evidencia/pruebas)»

Elementos sin consumo directo en el flujo principal de producción (o con aparente duplicidad), pero que sostienen pruebas de contrato, reproducibilidad de entregas, entrenamiento CNN o evidencias documentales.

| Elemento / Ruta | Tipo | Evidencia (`git grep` / AST) | Motivo de conservación |
|---|---|---|---|
| `ai/heuristics.py::Stage` (línea 64) | Enum heredado de fase 01 | Consumido explícitamente en `tests/test_contracts.py:479` y `tests/test_heuristics.py:804`. | Retirarlo rompería `test_contracts.py` (propiedad de M1). Ya documentado en `docs/HEURISTICA_Y_SIMULACION.md` §4.4. |
| `app/contract_adapters.py::observation_with_classification` | Adaptador de contrato (M1) | `0` en producción, `1` suite dedicada (`tests/test_contract_adapters.py`), documentado en `docs/CONTRATOS_INTEGRACION.md:229`. | Contrato público v1 probado y reservado para integraciones que necesiten proyectar `TrackShape` sobre `Observation`. |
| `simulation/alignment.py` + `scripts/sim_alineacion_zona_muerta.py` | Simulación aislada (M10) | `0` en app principal; consumido por `tests/test_m10_parametros.py` y `docs/PARAMETROS_GARRA_Y_MOVIMIENTO.md`. | Evidencia reproducible de la selección de `dead_zone_deg = 5,5°` y `hysteresis_deg = 2,0°`. |
| `simulation/campaign.py` + `scripts/campana_simulacion.py` | Campaña E2E (M15) | Consumido por `tests/test_m15_campana.py` y `docs/SIMULACION_E2E_FINAL.md`. | Evidencia reproducible de las 126 corridas E2E con tabla medida y modelo no lineal. |
| `scripts/run_simulated_cycle.py` (M6) junto a `scripts/demo_simulacion.py` (M15) | Par de scripts de simulación (duplicado parcial) | `run_simulated_cycle.py` tiene `3` referencias en `docs/INTEGRACION_AUTONOMIA.md` y soporta `--scenario` y `--all`; `demo_simulacion.py` genera PNG por etapa y comprueba STOP en un comando. | Son complementarios: conservar ambos (uno para matriz `--all`/`--scenario` de M6, otro como demo visual de un comando de M15). |
| `scripts/validate_phase03.py` y `scripts/validate_phase03_4.py` | Scripts de validación histórica (Fase 03) | `7` y `1` referencias en `docs/VALIDACION_FASE03.md` y bitácora maestra. | Evidencia histórica de cierre de Fase 03 y verificación de 20 layouts sin cámara real. |
| `scripts/export_fuzzy_curves.py` | Generador de curvas Mamdani (M3) | `1` prueba, `4` docs (`docs/LOGICA_DIFUSA.md`). | Reproduce byte a byte las curvas de pertenencia y superficies del controlador difuso. |
| `scripts/check_software.py` y `scripts/audit_publication.py` | Verificación de suite y publicación | `23` y `13` referencias en docs; `audit_publication.py` tiene `4` pruebas. | Infraestructura esencial de calidad y política de publicación. |
| `training/*.py` y `scripts/train_*`, `scripts/m2*`, `scripts/eval_cnn.py`, `scripts/evaluar_sesion_externa.py`, `scripts/verificar_modelo_forma_color.py`, `scripts/make_fc_fixture.py`, `scripts/train_env_probe.py` | Pipeline offline de entrenamiento CNN (M2) | Ejecutados en `.venv-train` o Colab; referenciados en docs y pruebas de entrenamiento. | Separados deliberadamente de la app de inferencia (sin TensorFlow en `.venv`). |
| `scripts/dataset_inventory.py`, `scripts/dataset_review.py`, `scripts/generate_markers.py`, `scripts/verify_materials.py` | Utilidades de dataset y materiales | Referenciados en docs y pruebas de M0/M0b/fase 03. | Parte activa de gestión de dataset (solo lectura / capa aditiva) y marcadores ArUco. |

---

## 4. Resumen cuantitativo y duplicados identificados

- **Módulos de producción sin ninguna importación activa (`0` en producción, scripts y pruebas):** **2** (`ai/classifier.py`, `hardware/camera_controls.py`), más **2 clases** huérfanas dentro de un módulo activo (`ai/vision.py::Vision` y `LatestObservation`).
- **Duplicado funcional parcial identificado:** `scripts/run_simulated_cycle.py` (M6) y `scripts/demo_simulacion.py` (M15) comparten el patrón de arnés headless sobre `Application(simulation=True)`. No se unificaron porque M6 es propiedad de otro módulo y ambos tienen propósitos distintos (`--all`/`--scenario` JSON vs demo visual con PNG por etapa y comprobación de STOP).
- **Resto histórico en producción mantenido por pruebas:** `ai/heuristics.py::Stage` (solo consumido por `tests/test_contracts.py` y `tests/test_heuristics.py`).
- **Acción ejecutada en M15:** ninguna eliminación (solo inventario y clasificación basada en evidencia).
