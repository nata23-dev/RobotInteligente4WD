# 02 — Revisión de fondo de los cuatro temas de Inteligencia Artificial

**Agente:** M21 · **Fecha:** 2026-12-04 · **Base auditada:** `origin/feat/fase-09-integracion` @ `355fdd1` + ramas M14/M18/M19/M20 + `Datos` @ `61c17b2`

> Cada afirmación indica su nivel de evidencia: **[verificado ejecutando]**, **[verificado leyendo código]**, **[reportado por otro agente sin verificar]** o **[hipótesis]**.

---

## Resumen comparativo de participación real

| Tema (Parcial) | ¿Implementado en código? | ¿Participa de verdad en el ciclo de la app? | Evidencia máxima actual | Estado frente a la defensa ante la maestra |
|---|---|---|---|---|
| **1. Heurística** | Sí (`ai/heuristics.py`, `control/arm_sequence.py`) | **Sí** (decide etapa, objetivo, destino y abortos) | Simulación E2E (126 corridas M15) | **Parcial** — falta validación física y reforzar el discurso académico (es sobre todo FSM; función heurística de selección muy simple). |
| **2. Procesamiento de imágenes** | Sí (`ai/perception.py`, `ai/transforms.py`, `ai/color_robusto.py`) | **Sí** (HSV, morfología, tracking, ArUco, recortes) | Offline sobre 1 834 fotos reales (M14); sin lazo físico | **Crítico** — HSV base tiene 15.3% recall verde y 97% FP en negativos; requiere integrar M14 y calibrar en luz real. |
| **3. Redes neuronales (CNN)** | Sí (`ai/cnn_classifier.py`, `ai/cnn_provider.py`, `training/*`) | **Sí** (inferencia NumPy/ONNX + consenso N/M → destino y cierre) | Offline (paridad ≤ 5.1e-7); **sin evaluación independiente válida del modelo actual** | **Crítico (bloqueante)** — `models/current` tiene `thresholds=1.0/1.0` (bloquea confirmación), `no_holdout=true` (no evaluable), y 48.6% de cambios de clase si se usa con recortes M14. |
| **4. Lógica difusa** | Sí (`ai/fuzzy.py`, `ai/fuzzy_rules.py`) | **Sí** (Mamdani + centroide decide patrón y `ms` de cada pulso) | Propiedades numéricas + simulación E2E | **Crítico** — `calibrated=False`, sin lazo cerrado físico, 11/22 reglas inactivas en automático (laterales prohibidos + `atras` sin medir), `camera_hfov_deg=null`. |

---

## 1. Procesamiento de imágenes (Segundo parcial)

### 1.1 Qué se implementó exactamente (**[verificado leyendo código]**)
- **Normalización y ajustes** (`ai/transforms.py`): rotación 0/90/180/270°, flips y ajustes digitales (brillo, contraste, saturación, gamma, nitidez).
- **Segmentación HSV** (`ai/perception.py:172-208`, `app/vision_config.py:19-23`):
  - Conversión `cv2.cvtColor(image, cv2.COLOR_BGR2HSV)`.
  - Rangos por defecto: `rojo` doble intervalo `[0,90,60..10,255,255]` y `[170,90,60..179,255,255]`; `verde` `[35,70,50..85,255,255]`; `azul` `[90,80,50..135,255,255]`.
  - Morfología: `MORPH_OPEN` kernel 3×3 (`open_kernel=3`) seguido de `MORPH_CLOSE` kernel 5×5 (`close_kernel=5`), multiplicado por `search_roi`.
- **Extracción de objetos y filtros** (`ai/perception.py:209-260`):
  - Contornos externos (`RETR_EXTERNAL`), momentos para centroide `(x, y)`, `boundingRect`, solidez (`area / convexHull`), extensión (`area / (bw*bh)`), relleno y cobertura por color.
  - Regla de color único (`ai/perception.py:232-233`): si ≥ 2 colores superan 15% del contorno, se descarta como `"incierto"`.
  - Filtros por defecto (`app/vision_config.py:33-54`): `min_area=80`, `max_area_ratio=0.85`, `aspect_min=0.05..20.0`, `solidity_min=0.0`, `reject_border=False` (muy permisivos por defecto).
- **Seguimiento determinista (`Tracker.select`, `ai/perception.py:70-160`)**:
  - Asociación por color, distancia euclídea normalizada `≤ tracking_radius` (`0.20`), relación de área `≤ 3.0` y brecha `≤ 0.8 s`.
  - Suavizado exponencial de centroide (`smoothing = 0.5`), error horizontal normalizado `error_x = 2 * pos_x - 1` (rango `[-1, 1]`).
  - Selección de objetivo (`L155-157`): `max(area_ratio * quality - 0.1 * abs(error_x))`.
- **Marcadores ArUco** (`ai/perception.py:169-170`): diccionario `DICT_4X4_50`, mapeo fijo `0 → Cubos`, `1 → Cilindros`, `2 → Prismas triangulares` (`L12`), sin estimación métrica de pose (solo centro, `error_x` y tamaño aparente).
- **Recortes** (`ai/preprocess.py:91-111`): `crop_from_box` recorta sobre la imagen `normalized` (sin overlays ni ajustes digitales) con margen `crop_margin = 0.12`.

### 1.2 ¿Decide algo en el ciclo físico?
**Sí** (**[verificado leyendo código]**): `VisionWorker` produce `Result(Observation, normalized)` que `VisionObservationPort` convierte en `Percept`; sus `ex`, `size_norm`, `in_grip_roi`, recortes y marcadores ArUco alimentan directamente a la CNN, la heurística y la lógica difusa.

### 1.3 Evidencia existente y resultados de M14
- **Rendimiento en CPU con fixtures** (**[reportado por otro agente sin verificar]**, bitácora §17): QVGA 5.45 ms media / 9.36 ms p95; VGA 34.58 ms media / 45.92 ms p95.
- **Evaluación offline sobre 1 834 fotos reales de cámara** (**[reportado por otro agente sin verificar]**, `origin/feat/fase-14-percepcion-robusta:docs/PERCEPCION_ROBUSTA.md`, leído vía `git show`):
  - Detector base `hsv_rangos` sin filtros: **48.5%** recall total (**61.7% rojo, 15.3% verde, 59.8% azul**) y **97.0% de falsos positivos en negativos** (195/201 detectados falsamente como azul, 36/201 como rojo).
  - Con `enabled_colors = ["rojo"]` (M14): `hsv_rangos` logra **67.9%** recall rojo y baja los FP en negativos a **18.4%** (0 FP verde/azul); `robusto` sube recall rojo a **97.1%** pero con **48.3%** FP en negativos.
  - `PerceptionRobusta` (Lab + Otsu + `lab_seg_kmeans`) con `solo_borde_o_grande`: **85.7%** recall total (95.0% rojo, 64.0% verde, 91.8% azul), completitud proxy mediana 1.000 (media 0.924; 0.936 con `crop_refine`), pero latencia 3.6× (13.03–14.53 ms media, ~30 ms p95) y 81.6% FP en negativos sin los demás filtros.
- **Validación física en vivo con robot real:** **AUSENTE** (ni perfiles HSV calibrados con luz definitiva, ni ArUco impresos validados en campo visual del robot).

### 1.4 Defectos de diseño / implementación
1. **Detector base inusable fuera del rojo ideal:** bajo luz fría/azulada el fondo dispara falsos positivos azules en 97% de negativos y pierde 85% de figuras verdes (**[reportado por otro agente sin verificar]**, M14).
2. **Sin verdad-terreno de cajas (IoU real):** las métricas de M14 usan completitud proxy porque aún no existen anotaciones manuales (la herramienta para crearlas está en M18 sin ejecutar por la operadora).
3. **M14 no está integrado en la base** (`feat/fase-09-integracion`): la app actual ni siquiera tiene `vision.enabled_colors`.

### 1.5 Qué falta para defenderlo ante la maestra
- Integrar M14 (al menos `enabled_colors` y, tras reentrenar CNN, decidir si se activa `robusto` + filtros).
- Calibrar orientación (`rotation`), perfil HSV/filtros y `grip_roi` bajo la iluminación real de exposición, guardando capturas reales de: original → máscara → contornos → recorte → detección ArUco impreso (IDs 0, 1, 2).

---

## 2. Redes Neuronales — CNN (Tercer parcial)

### 2.1 Qué se implementó exactamente (**[verificado leyendo código]**)
- **Arquitectura desde cero (sin redes preentrenadas)** (`training/fc_model.py:43-70`, `training/model.py`, `Datos/models/current/metadata.json`):
  - Entrada: tensor `(64, 64, 6)` float32 (`[R, G, B en [0,1], luminancia BT.601 normalizada por recorte, Sobel-x / 4, Sobel-y / 4]`).
  - Backbone: 3 bloques `[Conv2D(f, 3×3, padding='same', use_bias=False) → BatchNormalization(ε=1e-3, momentum=0.9) → ReLU → MaxPooling2D(2×2)]` → `GlobalAveragePooling2D` → `Dropout(0.3)`.
  - En `training/fc_model.py` (M2d): `filters = (16, 32, 64)` (~25k parámetros), dos cabezas `Dense(4, softmax)` (forma) y `Dense(3, softmax)` (color), pérdida `CE(forma) + λ·CE(color)` con peso 0 en color para `no_objetivo`.
  - En `Datos/models/current` (`colab-m11b-final-v1`): `filters = [48, 96, 192]`, **212 068 parámetros**, `pretrained: false`, **solo cabeza de forma** (`with_color: false`, 4 clases: `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`).
- **Preprocesado entrenamiento vs. vivo** (`ai/preprocess.py`):
  - **Consistencia exacta de algoritmo**: tanto entrenamiento como vivo usan `PreprocessSpec` con huella `preprocessing_id = pp1-8394c7980a18f567` (`size=64, channels='rgb', pad='constant', interpolation='area', normalization='per_crop', edges='sobel', color_stream='rgb_unit'`).
  - Exportación con BatchNorm plegada a `model.onnx` (opset 13, `cv2.dnn`) y `weights.npz` (NumPy puro, sin TensorFlow en `.venv`). Paridad numérica verificada ≤ `5.07e-7` (`Datos/models/current/metadata.json:71-74`).
- **Consenso y veto en vivo** (`ai/cnn_provider.py`, `ai/shape_consensus.py`, `ai/color_check.py`):
  - Máximo 3 tracks por fotograma (`DEFAULT_MAX_TRACKS = 3`), presupuesto `90 ms`, `min_crop_px = 24`.
  - Consenso `N/M` (`consensus_n=3, consensus_m=5` sobre últimos `M` cuadros clasificados; caducidad `max_age_s=0.8 s`).
  - Segunda opinión de color (`lab_seg_kmeans` por defecto, veto activo solo en rojo cuando el modelo tiene cabeza de color).

### 2.2 ¿Decide algo en el ciclo físico?
**Sí en arquitectura** (**[verificado leyendo código]**): `HeuristicMachine` exige `shape.state == "confirmada"` (invariante I3) antes de salir de `RECONOCER`; usa la clase predicha para elegir la estación ArUco (`destination_for_shape`: 0/1/2) y el ángulo de cierre de la garra (`cubo: 45°`, `cilindro: 48°`, `prisma: 47°`).
**NO en la práctica con la configuración actual**: ver defecto crítico #1 abajo.

### 2.3 Evidencia, métricas reproducibles vs. no reproducibles y riesgo de recorte
- **Métricas reproducibles (verificadas por M20 en `Datos/models/`, **[reportado por otro agente sin verificar]**):**
  - `m2d-20261203-eval-s42-forma-color`: validación misma luz (`n=96`) **60.4%** exactitud; prueba `s10` (`n=164`) **33.5%**; sesiones no vistas `s12+s13` (`n=510`) **35.5%** (macro-F1 0.350, ECE 0.318).
  - `m2d-20261203-final-forma-color`: `s12+s13` (`n=510`) **39.6%** exactitud.
  - `_m2e/loso` (OOF guardado sin pesos): `s01..s09` (`n=549`) **55.4%**; `externa_s11` (`n=52`, sin azul ni negativos) **61.5%** (calibración temperatura `T*=1.823` baja ECE de 0.184 a 0.105).
- **Métricas NO reproducibles (**[verificado leyendo código]** en `Datos/models/current/metadata.json` y M20):**
  - `models/current` (`colab-m11b-final-v1`) fue entrenado con **todas las sesiones (`s01..s13`, `no_holdout=true`, `n=1025`)**, por lo que **no existe ninguna partición independiente** para medirlo hoy.
  - El modelo previo de Colab que reportó `74.5%` en validación (`n=200`) y `78.6%` en `externa_s11` (`n=56`) **no tiene sus pesos guardados en `Datos/models/`** (aunque sí existe `Datos/colab/m11b_evaluado/modelo.keras`, ver Etapa 5!).
- **Riesgo de desajuste de recorte (**[reportado por otro agente sin verificar]**, M14 Etapa 3b):** al alimentar `models/current` con recortes de M14 (`robusto + crop_refine`) en lugar de recortes viejos HSV, **48.6% de las predicciones cambian de clase** (`n=995`).

### 2.4 Defectos críticos de diseño / implementación
1. **BLOQUEANTE — Umbrales imposibles en `models/current/metadata.json:38-41` (**[verificado leyendo código]**):** `thresholds: {"confidence": 1.0, "margin": 1.0}`. Si `autonomy.local.json` deja `confidence_threshold: null` y `margin_threshold: null`, ninguna predicción softmax cumple `margin >= 1.0` → la CNN queda **permanentemente bloqueada** (`incierta`).
2. **BLOQUEANTE — Modelo sin evaluación independiente y pobre generalización entre sesiones:** los modelos evaluables caen a **35–40%** en sesiones nuevas (`s12/s13`) y **0/200 combinaciones** de umbrales alcanzan ≤ 2% de falsas confirmaciones (M20).
3. **Sin temperatura de calibración en inferencia viva:** `CNNClassifier` no aplica scaling de temperatura `T*` (propuesto por M20 para reducir sobreconfianza).
4. **Error de división por cero latente en `CNNClassifier`** (**[verificado leyendo código]**, Hallazgo M17 #4): si una cabeza o entrada produce masa nula, falta manejo explícito (parcheado en `audit/m17`).

### 2.5 Qué falta para defenderlo ante la maestra
- Capturar 1–2 sesiones nuevas **completamente retenidas** (con luz real de demo, cubriendo las 3 formas y negativos) y anotar una muestra con M18.
- Reentrenar en Colab v2 (`training/colab_v2/entrenamiento_v2.ipynb`, M20) usando **exactamente** el mismo localizador/recorte que correrá en vivo (M14), guardando pesos + métricas reproducibles + matriz de confusión + curvas de aprendizaje + calibración de umbrales válidos (no `1.0/1.0`).
- Medir y registrar latencia y acierto de inferencia en vivo con la cámara real sobre las piezas físicas.

---

## 3. Heurística (Primer parcial)

### 3.1 Qué se implementó exactamente (**[verificado leyendo código]**)
- **Máquina de estados pura** (`ai/heuristics.py`, 1 374 L):
  - Estados (`BehaviorStage`): `INACTIVO → BUSCAR → RECONOCER → ALINEAR → APROXIMAR → RECOGER → TRANSPORTAR → DEPOSITAR → VERIFICAR → COMPLETADO` (más `ABORTADO` y `PAUSADO` terminales).
  - Función de selección de objetivo (`ai/heuristics.py:843-852`): filtra tracks con `confirmed_frames >= 1`, fuera de `blacklist` y no `rechazada`; elige `min(targets, key=lambda t: (-t.size_norm, abs(t.ex), t.track_id))` (el más grande; desempate por menor `|ex|` y menor `track_id`).
  - Transiciones y condiciones de aborto:
    - `BUSCAR` (sin barrido ciego en v1; `search_timeout_s = 30 s`).
    - `RECONOCER` (exige forma confirmada por CNN — invariante I3; permite hasta 4 pulsos de `recognition_approach` si el recorte es pequeño; `recognition_timeout_s = 20 s`; si falla → aborta o lista negra).
    - `ALINEAR` (`|ex| <= ex_tolerance = 0.15`; `max_realign = 3`).
    - `APROXIMAR` (perfil `aproximacion` y luego `final`; si `|ex| > realign_ex = 0.45` vuelve a `ALINEAR`; exige `grip_ready`: forma confirmada, `size_norm >= size_norm_grip`, `|ex| <= grip_ex_tolerance`, `in_grip_roi`).
    - `RECOGER` (abre garra a 60°, cierra a `grip_contact_deg[forma] - grip_squeeze_deg`: cubo 45°, cilindro 48°, prisma 47°).
    - `TRANSPORTAR` (busca y se aproxima al marcador ArUco `destination_for_shape(label)` = 0/1/2; aborta si el objeto desaparece de la garra por `transport_drop_frames = 5`).
    - `DEPOSITAR` (abre garra a 60°) → `VERIFICAR` (visual sin movimiento: 2 de 8 frames sin objeto en garra o en estación; nunca inventa confirmación física).
  - Presupuestos y guardas: `max_pulses_per_stage = 20`, `max_ms_per_stage = 3000`, `stage_timeout_s = 60 s`, `max_target_losses = 2`, `max_no_effect = 2`, `max_no_motion = 4`, `outcome_timeout_s = 10 s`.
- **Envoltorio de brazo** (`control/arm_sequence.py`, 360 L): mueve base a `35°` (despejar cámara) para detectar/reconocer y a `75°` (centro) antes de aproximación `final` y `RECOGER`; prohíbe cierre total `35°` sobre piezas.

### 3.2 ¿Decide algo en el ciclo físico?
**Sí** (**[verificado leyendo código]**): `AutonomyRunner` consulta `self._decide(percept, pending_outcome, now)` en cada iteración; ninguna actuación ocurre sin una `Decision` explícita de la heurística.
Sin embargo, con cámara real hoy emite `WAIT` en `APROXIMAR`/`RECOGER`/`TRANSPORTAR` porque `grip.*`, `marker_size_norm_*` y `deposit_plan` no están calibrados (`None`).

### 3.3 Crítica académica: ¿es realmente heurística o solo una máquina de estados?
**Evaluación honesta (**[verificado leyendo código]**):**
- En sentido académico estricto de IA (búsqueda heurística con función de evaluación $f(n)/h(n)$ o sistema basado en reglas heurísticas), la implementación actual es **90% una máquina de estados finitos (FSM) con reglas de producción deterministas** y solo **10% función heurística de selección** (`_best` ordena lexicográficamente por `(-size_norm, |ex|, track_id)` y `Tracker.select` usa `area_ratio * quality - 0.1 * |ex|`).
- Esto **es defendible** ante la rúbrica de la maestra («Primer parcial – Heurística: descripción de las reglas implementadas, condiciones evaluadas y acciones ejecutadas dentro del sistema»), porque la rúbrica explícitamente la define como **sistema de reglas, condiciones y acciones**.
- **Cómo reforzarla sin romper nada:** documentar formalmente la **función de utilidad heurística de selección de objetivo** (ya presente en `Tracker.select` y `_best`), las **reglas de poda/descarte** (lista negra de tracks rechazados, presupuestos de pulsos/tiempo, abandono I4) y las **reglas de decisión ante incertidumbre** (re-alineación si `|ex| > realign_ex`, retroceso de etapa si se pierde el objetivo).

### 3.4 Evidencia y defectos
- **Evidencia:** 126/126 corridas simuladas en M15 (con escenarios nominales y de fallo), pruebas unitarias exhaustivas (`test_heuristics.py`, `test_m10_parametros.py`). **Cero evidencia física.**
- **Defectos:**
  1. **Sin recuperación en `BUSCAR`:** v1 prohíbe barrido ciego; si la pieza o el marcador ArUco no están inicialmente dentro del campo visual, tras 30 s/60 s aborta. En exposición física, esto exige colocar la pieza y el marcador dentro del campo visual o diseñar una búsqueda angular acotada.
  2. **Perfiles por defecto en `ai/heuristics.py:122-137` aún listan laterales** (`izquierda`/`derecha`), que luego `app/motion_policy.py` elimina dinámicamente al cargar; es una inconsistencia confusa si alguien lee `heuristics.py` solo.

---

## 4. Lógica difusa (Cuarto parcial)

### 4.1 Qué se implementó exactamente (**[verificado leyendo código]**)
- **Tipo de sistema** (`ai/fuzzy.py`, `ai/fuzzy_rules.py`): **Mamdani puro** con inferencia `AND = min`, implicación por recorte (`min`), agregación `max` por patrón ganador y **defuzzificación por centroide** sobre una malla discreta de `universe_points` puntos en `[0, universe_top]` (`ai/fuzzy.py:359-367`).
- **Variables y funciones de pertenencia trapezoidales `[a, b, c, d]`** (`ai/fuzzy_rules.py:301-321`):
  - `ex ∈ [-2, 2]`: `izq_lejos [-2,-2,-0.8,-0.35]`, `izq_cerca [-0.8,-0.45,-0.25,-0.03]`, `centrado [-0.25,-0.05,0.05,0.25]`, `der_cerca [0.03,0.25,0.45,0.8]`, `der_lejos [0.35,0.8,2,2]`.
  - `proximidad ∈ [0, 1]`: `lejos [0,0,0.2,0.45]`, `media [0.2,0.45,0.45,0.7]`, `cerca [0.45,0.7,0.75,0.92]`, `en_rango [0.75,0.92,1,1]`.
  - `duracion ∈ [0, 1]` (fracción de `universe_top`): `muy_corta [0,0,0.1,0.3]`, `corta [0.1,0.3,0.3,0.5]`, `media [0.3,0.5,0.5,0.75]`, `larga [0.5,0.75,1,1]`.
  - Variables auxiliares nítidas: `signo ∈ {izq, der}`, `sobrepaso ∈ {no, si}`.
- **Base de reglas** (`ai/fuzzy_rules.py:136-187`): **22 reglas** (`8 izq + 8 der + 3 avance + 3 retroceso`).
- **Conversión a pulsos físicos** (`ai/fuzzy.py:254-256, 351-403`):
  1. `universe_top = min(caps.max_ms, profile.max_ms) * (1 - proximity_reduction * proximity)`.
  2. Si hay cambio de signo de `ex` (anti-oscilación): `effective_top = min(universe_top, max(last.ms * 0.5, min_effective_ms))`.
  3. Se calcula el centroide `raw` sobre el consecuente agregado del patrón ganador.
  4. Si el pulso anterior del mismo patrón no produjo progreso (`min_progress`): refuerzo `raw = max(raw, last.ms * reinforcement_factor)`.
  5. Si `raw < negligible_fraction * min_effective_ms` → `zona_muerta`; si `min_effective_ms > effective_top` → `precision_insuficiente`; si `raw < min_effective_ms` → se eleva a `min_effective_ms`; redondeo entero acotado a `[50, 700]` ms.

### 4.2 ¿Decide algo en el ciclo físico?
**Sí en arquitectura** (**[verificado leyendo código]**): cada vez que la heurística emite `ActionKind.MOVE`, `AutonomyRunner` llama a `FuzzyController.__call__(FuzzyInput)` y envía el patrón y duración en `ms` resultantes al `Dispatcher` (no es decorativa).

### 4.3 ¿Está calibrada contra la tabla de pulsos medida? ¿Hay evidencia de lazo cerrado físico?
- **NO está calibrada contra `calibration/pulse_table.json`** (**[verificado leyendo código]**): `default_config()["calibrated"]` es `False` (`ai/fuzzy_rules.py:299`). Aunque `FuzzyController` consulta `min_effective_ms` de la tabla medida (`50 ms` para adelante/giros, `100 ms` para laterales, `None` para atrás), las funciones de pertenencia, topes por perfil (`max_ms`), `proximity_reduction` y `dead_zone` son valores de diseño no ajustados a los desplazamientos físicos reales (ej. 50 ms adelante = 2.13 cm; 50 ms giro = 9–10°).
- **Evidencia de lazo cerrado físico:** **CERO (ninguna prueba física en lazo cerrado)**. Toda la evidencia es numérica/simulada (`scripts/export_fuzzy_curves.py`, M10 alineación con HFOV ficticio 60°, M15 campaña E2E).

### 4.4 Defectos de diseño / implementación
1. **Mitad de las reglas inactivas en automático (**[verificado leyendo código]**):** al prohibir laterales en M10 (`app/motion_policy.py`) y no existir datos medidos de `atras` en `calibration/pulse_table.json`, **8 reglas `lateral_*` y 3 reglas `retroceso_sobrepaso_*` nunca se ejecutan** en modo automático (quedan 11/22 reglas activas: 8 `giro_*` + 3 `avance_*`).
2. **Perfil `final` casi vacío tras M10 (**[verificado leyendo código]**):** `PROFILE_PATTERNS["final"]` solo permite `("adelante", "atras", "izquierda", "derecha")` (`ai/fuzzy_rules.py:96`). Sin laterales y sin `atras`, en `final` **solo existe `adelante`**: si el objeto se descentra ligeramente en la aproximación final, la difusa no puede corregir con giro y depende de re-alinear.
3. **Parches de simulación no llevados a defaults (**[verificado leyendo código]**):** `app/autonomy_integration.py:80-100` sobreescribe `proximity_terms`, `negligible_fraction=0.05` y `overshoot.min_proximity=0.98` SOLO en simulación para evitar que la difusa declare `en_rango` (desde 0.83) antes que la heurística (1.0) o que entre en `zona_muerta` cerca del objeto. En el robot real con defaults sin calibrar, ese desacoplo sigue latente.
4. **Zona muerta angular inactiva en real:** sin medir `motion_policy.camera_hfov_deg` (hoy `None`), la zona muerta de 5.5°+2° de M10 no se aplica y se usa el default `0.06/0.12` (demasiado estrecho para un giro mínimo de 9–10° → riesgo de oscilación izquierda-derecha).

### 4.5 Qué falta para defenderlo ante la maestra
- Medir `camera_hfov_deg`, `x_target`, `size_norm_far/grip` y `marker_size_norm_far/deposit` (con M19).
- Calibrar `proximity_terms` y `dead_zone` en `autonomy.local.json` para que sean coherentes con la heurística y la resolución mínima de giro (9–10° a 50 ms) y avance (2.13 cm a 50 ms).
- Medir `atras` en `pulse_table.json` si se quiere demostrar recuperación por sobrepaso (o declarar explícitamente la limitación).
- Grabar **al menos 1 sesión real de lazo cerrado físico** (alineación + aproximación) exportando el log JSONL con entradas `(ex, proximidad)`, grados de pertenencia, reglas disparadas, centroide en `ms` y movimiento observado del robot.
