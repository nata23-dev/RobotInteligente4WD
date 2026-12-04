# Propuesta de actualización — `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`

> **Nota (M21):** Este archivo es una **propuesta completa** de actualización de la bitácora oficial (`docs/revision_m21/BITACORA_PROPUESTA.md`). No sobrescribe `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`. Está redactada para que cualquier agente futuro pueda retomar el proyecto sin contexto previo, corrigiendo las descripciones obsoletas (p. ej. fechas 30/11 o 02/12, «CNN pendiente», «sin ramas paralelas») y conservando la trazabilidad honesta por nivel de evidencia.

---

# Robot Inteligente 4WD — Estado maestro vigente (Actualización 2026-12-04, v2.0)

**Proyecto:** Robot móvil inteligente 4WD Mecanum para detección, clasificación y transporte autónomo de figuras geométricas (cubo, cilindro, prisma triangular).  
**Asignatura:** Inteligencia Artificial (integración obligatoria de los 4 parciales: Heurística, Procesamiento de imágenes, Redes neuronales desde cero y Lógica difusa).  
**Rama base de código:** `origin/feat/fase-09-integracion` @ `355fdd1` (Nota: `main` sigue en `4bd6ba6`, no tocar sin aprobación explícita).  
**Rama de datos (solo lectura):** `origin/data/dataset-2026-12-04` @ `61c17b2` (worktree `C:\RobotInteligente4WD_wt\Datos`).  
**Intérprete de la aplicación:** `C:\RobotInteligente4WD\.venv\Scripts\python.exe` (Python 3.12, OpenCV 4.12, NumPy 2.2, **sin TensorFlow**).

---

## 1. Fotografía exacta del estado actual (qué existe y con qué evidencia)

| Componente | Estado técnico | Evidencia verificada | Pendiente / Bloqueo |
|---|---|---|---|
| **Arquitectura y app única Python** | Implementado (68 073 líneas, 223 archivos) | Suite base `unittest`: **1 147 ejecutadas, 1 129 aprobadas, 18 omitidas (TF), 0 fallos** | Integrar ramas M09/M14/M16/M17/M18/M19/M20. |
| **Firmware principal ESP32** (`Robot4WD_Firmware_V1.ino`, API 1) | Instalado y probado en manual por operadora | Código revisado; pruebas físicas manuales reportadas por operadora | **P0 abierto** (rueda gira al energizar); validar STOP bajo movimiento y corte Wi-Fi. |
| **ESP32-CAM OV5640** | Transmite MJPEG en red local (`192.168.4.1:81/stream`) | Reportado por operadora; 1 834 fotos reales capturadas | **No se ha recuperado su código fuente `.ino`**; medir latencia real con M19. |
| **Procesamiento de imágenes (P2)** | Base HSV + ArUco en `ai/perception.py`; mejora robusta + `enabled_colors` en rama **M14** (sin integrar) | Offline sobre 1 834 fotos reales (M14): base tiene 48.5% recall y 97% FP en negativos; M14 sube a 85.7% recall | Integrar M14; calibrar HSV/luz definitiva; imprimir y validar carteles ArUco IDs 0/1/2. |
| **Red Neuronal — CNN desde cero (P3)** | Inferencia NumPy/ONNX (`ai/cnn_classifier.py`), consenso N/M (`ai/shape_consensus.py`), modelos en `Datos/models/` y `Datos/colab/` | `models/current` (`colab-m11b-final-v1`, 212k params, `pretrained=false`) tiene paridad ≤ 5.1e-7, **pero `no_holdout=true` y `thresholds=1.0/1.0`** (no confirma en vivo). Pesos de `m11b_evaluado` (74.5% val / 78.6% s11 / 88.4% rojo s11) existen en `Datos/colab/m11b_evaluado/modelo.keras`. | Capturar `sesion_14/15` (dejar `s15` intocable), reentrenar en **Colab v2 (M20)** con recortes consistentes con el detector en vivo, fijar umbrales operativos (≠ 1.0) y exportar `.keras` + `.h5` + `.onnx` + `.npz`. |
| **Heurística (P1)** | `ai/heuristics.py` (FSM 10 etapas + presupuestos + lista negra) + `control/arm_sequence.py` (base 35°→75°, cierre por forma) | 126/126 corridas E2E en simulación (M15) | Calibrar `grip.*`, `marker_size_norm_*` y probar en físico; reforzar explicación de función heurística en PDF. |
| **Lógica difusa (P4)** | Mamdani + centroide (`ai/fuzzy.py`, `ai/fuzzy_rules.py`, 22 reglas) | Propiedades numéricas + simulación E2E (M15) | **`calibrated=false`**, 0 pruebas en lazo cerrado físico, `camera_hfov_deg=null` (zona muerta angular inactiva), `atras` sin medir (3 reglas inactivas), laterales prohibidos (8 reglas inactivas). |
| **Calibración física** | `calibration/pulse_table.json` (medida 02/12 sin `atras`) y `calibration/medidas_fisicas.json` (base 35/75/90°, contacto cubo 45°/cilindro 48°/prisma 47°) | Medido por operadora 02/12; giros reasignados en M7a-FIX | Confirmar giros tras M7a-FIX; medir `atras`; ejecutar asistente **M19** (`camera_latency_ms`, `rest_epsilon`, `grip.*`, `min_crop_px`, `settle_ms`); medir `camera_hfov_deg` y ArUco. |
| **Entregables académicos (Anexo A)** | Empaquetador `scripts/build_delivery.py` listo en rama **M09** | Probado en software con fixtures | **Ausentes:** PDF final (11–12 cuartillas), esquemáticos editables+PDF, presentación, video real en Drive y demostración física presencial. |

---

## 2. Mapa de ramas activas pendientes de integración

Todas cuelgan de `origin/feat/fase-09-integracion` (`355fdd1`) o cercano y **no están fusionadas aún**:

1. `feat/fase-16-limpieza` (M16, `f98b879`): borra 3 archivos muertos y añade `docs/INDICE.md`. **Integrar 1.º.**
2. `audit/m17` (M17, `627f02f`): 5 parches aislados en `evidencias/fase17_auditoria/parches/` (compuerta captura, `Future` fuera del candado, `latest_percept` bajo candado, masa nula CNN, diagnóstico supervisor de `sesion_perdida_o_stop`). **Aplicar 2.º.**
3. `feat/fase-14-percepcion-robusta` (M14, `f561717`): `vision.enabled_colors`, `PerceptionRobusta`, filtros opcionales, `crop_refine` y exportador Colab. **Integrar 3.º.**
4. `feat/fase-18-anotador-y-captura` (M18, `a4e8b65`): anotador Tkinter de cajas, evaluador IoU, matriz de cobertura y plan de captura dirigida. **Integrar 4.º (0 conflictos).**
5. `feat/fase-19-asistente-calibracion` (M19, `cd44a28`): asistente CLI/GUI sin movimiento para medir latencia ArUco, reposo, agarre y asentamiento + escritura atómica. **Integrar 5.º (0 conflictos).**
6. `feat/fase-20-umbrales-cnn` (M20, `6a4feb2`): auditoría CNN, calibración temperatura/umbrales y `training/colab_v2/entrenamiento_v2.ipynb`. **Integrar 6.º (0 conflictos).**
7. `feat/fase-09-entrega` (M09, `5a1bf8c`): `scripts/build_delivery.py` y `entrega/mapa_entrega.json`. **Integrar 7.º y actualizar mapa.**
8. `feat/fase-13-colab` (M11/M11b, `71f088e`): superado por M14 + M20; rescatar solo `training/colab_import.py` si hace falta convertir `.keras` → `.onnx`/`.npz`/`.h5`.

---

## 3. Reglas invariantes del proyecto (no negociables)

- **Seguridad primero:** nunca debilitar STOP, heartbeat (250 ms), watchdog ESP32 (1 200 ms), `gate_report` ni P0. Nunca rearmar automáticamente.
- **Datos inmutables:** jamás escribir en `C:\RobotInteligente4WD_wt\Datos` ni llamar a `dataset/storage.py::recover()` en herramientas de lectura.
- **Honestidad de evidencia:** distinguir siempre *verificado ejecutando / verificado leyendo código / simulación / fixtures / físico / pendiente*. Prohibido reportar métricas sin sus pesos en la misma carpeta.
- **Sin secretos en Git ni en el ZIP:** validar con `scripts/audit_publication.py` y `scripts/build_delivery.py`.

---

## 4. Ruta crítica inmediata (siguiente orden de ejecución)

1. **M22 (Agente):** integrar M16 → parches M17 → M14 → M18 → M19 → M20 → M09 sobre una rama nueva de integración; verificar suite ×2.
2. **Físico Fase B–C (Operadora):** diagnosticar/contener P0 (`autonomy.local.p0.json`), imprimir carteles ArUco 0/1/2, medir `atras`, confirmar giros y completar el asistente **M19**.
3. **Datos y CNN Fase D (Operadora + Colab + M24):** anotar muestra M18, capturar `sesion_14` y `sesion_15` (holdout estricto) en luz real, reentrenar en `colab_v2` con los mismos recortes que en vivo y umbrales operativos (≠ `1.0/1.0`).
4. **Físico Fase E (M23 + Operadora):** calibrar difusa contra `pulse_table.json` + `camera_hfov_deg`, pasar pruebas en `sombra` → `propuesta` (E1..E4) → `hardware` (meta ≥ 6/9 ciclos completos grabados).
5. **Entrega Fase F (Equipo + M25):** PDF final (Anexo A), esquemáticos editables+PDF, presentación, video público en Drive y `RobotInteligente4WD.zip`.

*Referencia completa de auditoría:* `docs/revision_m21/00_RESUMEN_EJECUTIVO.md` a `06_PLAN_MAESTRO.md`.
