# Índice de documentación — Robot Inteligente 4WD

Guía rápida de la documentación del repositorio: qué explica cada documento, cuál es la referencia **vigente** y qué archivos son **históricos** (registro de fases anteriores, planes o prompts).

> **Puntos de entrada generales:** [Bitácora maestra](../ESTADO_PROYECTO_ROBOT_INTELIGENTE.md) (fotografía histórica; contrastar siempre con el código actual) · [Contexto para agentes](../CLAUDE.md) · [Arquitectura base](ARQUITECTURA.md) · [Contratos de integración v1](CONTRATOS_INTEGRACION.md) · [Sistema de diseño UI](DESIGN_SYSTEM.md).

---

## 1. Documentación vigente por tema

### Los cuatro pilares de Inteligencia Artificial

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Heurística** | [HEURISTICA_Y_SIMULACION.md](HEURISTICA_Y_SIMULACION.md) | Máquina de estados de 8 etapas, percepción fusionada (`ai/percept.py`), criterios de transición y desempate. |
| **Procesamiento de imágenes** | [VISION_Y_DATASET_FASE03.md](VISION_Y_DATASET_FASE03.md) · [CALIBRACION_HSV.md](CALIBRACION_HSV.md) · [HSV_MEJORES_PRACTICAS.md](HSV_MEJORES_PRACTICAS.md) | Pipeline de visión, detección de figuras y ArUco, perfiles HSV y estimadores robustos de color. |
| **Redes neuronales (CNN)** | [CNN.md](CNN.md) · [CNN_FORMA_COLOR.md](CNN_FORMA_COLOR.md) | Arquitectura CNN de forma y forma+color, inferencia local sin TensorFlow (`ai/cnn_classifier.py`), consenso temporal y métricas. |
| **Lógica difusa** | [LOGICA_DIFUSA.md](LOGICA_DIFUSA.md) | Controlador Mamdani con defuzzificación por centroide para dirección y duración continua de pulso (`ai/fuzzy.py`, `ai/fuzzy_rules.py`). |

### Integración, autonomía, comunicaciones y seguridad

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Runner y seguridad** | [AUTONOMIA_RUNNER.md](AUTONOMIA_RUNNER.md) | `AutonomyRunner`, propiedad exclusiva de sesión, STOP global, interlocks, watchdog y límites de actuadores. |
| **Integración en la app** | [INTEGRACION_AUTONOMIA.md](INTEGRACION_AUTONOMIA.md) | Conexión de visión, CNN, difusa, heurística y runner dentro de la aplicación única Python y la pestaña Automático. |
| **Comunicaciones y API** | [COMUNICACIONES_Y_RECUPERACION.md](COMUNICACIONES_Y_RECUPERACION.md) · [CONTRATO_API.md](CONTRATO_API.md) | Protocolo HTTP con el ESP32, heartbeat, recuperación segura sin rearmado automático y contrato API v1. |
| **Control manual de brazo** | [CONTROL_MANUAL_BRAZO.md](CONTROL_MANUAL_BRAZO.md) | Objetivos locales de garra (GPIO21) y base (GPIO18) y sus límites de seguridad. |
| **Política de publicación** | [consolidacion/POLITICA_PUBLICACION.md](consolidacion/POLITICA_PUBLICACION.md) | Política colaborativa vigente: qué se versiona, qué permanece privado (`.local.*`, credenciales, `.venv*`, `.tools/`) y auditoría. |

### Calibración física

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Tabla de pulsos medida** | [CALIBRACION_FISICA_2026_12_02.md](CALIBRACION_FISICA_2026_12_02.md) | Medición física de avance y giros (`calibration/pulse_table.json`), mínimos efectivos e incertidumbres sin extrapolación. |
| **Parámetros de garra y giro** | [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md) | Límites de garra/base, zona muerta de giro (`dead_zone_deg`), histéresis y movimiento fino. |
| **Procedimiento de agarre** | [PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md](PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md) | Procedimiento paso a paso para medir `grip_roi`, `x_target`, `size_norm_grip` y HFOV de cámara en físico. |
| **Plan de pruebas físicas** | [PLAN_DE_PRUEBAS_FISICAS.md](PLAN_DE_PRUEBAS_FISICAS.md) | Puerta posterior y checklist controlado para validación sobre el robot real. |
| **Estaciones ArUco** | [recursos/estaciones_aruco.pdf](recursos/estaciones_aruco.pdf) | Marcadores imprimibles de las estaciones de depósito. |

### Simulación

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Simulación E2E final** | [SIMULACION_E2E_FINAL.md](SIMULACION_E2E_FINAL.md) | Campaña de 126 corridas E2E con tabla medida, demo reproducible (`scripts/demo_simulacion.py`) y verificación de STOP. |
| **Mundo simulado y arnés** | [HEURISTICA_Y_SIMULACION.md](HEURISTICA_Y_SIMULACION.md) · [INTEGRACION_AUTONOMIA.md](INTEGRACION_AUTONOMIA.md) | Geometría de cámara pinhole simulada y arnés headless (`scripts/run_simulated_cycle.py`). |

### Colab / entrenamiento CNN

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Entrenamiento CNN** | [CNN.md](CNN.md) · [CNN_FORMA_COLOR.md](CNN_FORMA_COLOR.md) · [RELEVO_M2e.md](RELEVO_M2e.md) | Pipeline offline en `training/` (entorno `.venv-train`), validación cruzada por sesión (LOSO), exportación y estado del último relevo. |

> **Nota sobre Colab:** el cuaderno/flujo específico de Google Colab se desarrolla en su rama dedicada (`feat/fase-13-colab`) y no forma parte de esta rama; la especificación de modelo, preprocesamiento y carga vigente en la aplicación es la documentada en [CNN.md](CNN.md) y [CNN_FORMA_COLOR.md](CNN_FORMA_COLOR.md).

### Dataset

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Captura y estructura** | [GUIA_DATASET.md](GUIA_DATASET.md) | Captura de imágenes, derivados, sesiones y reglas de no destrucción de originales. |
| **Inventario y respaldo** | [INVENTARIO_DATASET.md](INVENTARIO_DATASET.md) | Auditoría de solo lectura del dataset (`scripts/dataset_inventory.py`) y respaldo reproducible. |
| **Revisión de etiquetas** | [REVISION_ETIQUETAS.md](REVISION_ETIQUETAS.md) | Capa aditiva de corrección de etiquetas (`dataset/labels.py`, `scripts/dataset_review.py`) sin alterar originales. |
| **Auditoría de cámara y captura** | [AUDITORIA_CAMARA_DATASET_2026_12_03.md](AUDITORIA_CAMARA_DATASET_2026_12_03.md) | Diagnóstico del flujo de video y captura del 03/12/2026. |

### Mantenimiento y limpieza

| Tema | Documento vigente | Qué explica |
|---|---|---|
| **Código no usado** | [INFORME_CODIGO_NO_USADO.md](INFORME_CODIGO_NO_USADO.md) | Inventario M15 por AST/`git grep` de módulos sin referencias, elementos a esperar validación física y piezas a conservar. |

---

## 2. Documentación histórica y de planificación (solo registro)

Estos archivos se conservan como trazabilidad del proyecto; **no** sustituyen la documentación vigente ni implican que lo planificado esté validado en físico.

- **Planes y prompts por módulo (fases 04–09):** [plan/README.md](plan/README.md) · [plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md](plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md) · [plan/PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md](plan/PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md) · prompts de módulo en `docs/plan/prompts/`.
- **Prompts históricos (fases 01–03 y consolidación):** [prompts/README.md](prompts/README.md) y archivos en `docs/prompts/`.
- **Histórico pre-consolidación:** [historico/README_preconsolidacion_2026_11_29.md](historico/README_preconsolidacion_2026_11_29.md).
- **Consolidaciones y relevos puntuales:** [CONSOLIDACION_FASE02_1.md](CONSOLIDACION_FASE02_1.md) · [consolidacion/CONSOLIDACION_2026_11_29.md](consolidacion/CONSOLIDACION_2026_11_29.md) · [RELEVO_M10.md](RELEVO_M10.md) · [RELEVO_M2e.md](RELEVO_M2e.md).
- **Informes de validación de fases anteriores:** [PLAN_FASE03.md](PLAN_FASE03.md) · [VALIDACION_FASE01.md](VALIDACION_FASE01.md) · [VALIDACION_UI_FASE01_1.md](VALIDACION_UI_FASE01_1.md) · [VALIDACION_FASE03.md](VALIDACION_FASE03.md) · [VALIDACION_FASE03_4R.md](VALIDACION_FASE03_4R.md).
