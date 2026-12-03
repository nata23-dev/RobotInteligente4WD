# CNN de forma y color (M2d) — arquitectura, datos, entrenamiento y métricas

Documento de entrega del apartado de **redes neuronales (CNN)** del proyecto. Fecha de
las corridas: **03/12/2026**, rama `feat/fase-09-integracion`. Fase 1 (diseño y tubería
con datos sintéticos): `docs/CNN.md` §14 y `evidencias/fase05d_M2/`. Fase 2 (este
documento): entrenamiento con el dataset real, evaluación honesta y exportación.

Evidencias (solo figuras y JSON pequeños, **sin imágenes del dataset**):
`evidencias/fase05d/` — informe completo generado `INFORME_FASE2.md`, `composicion.json`,
`A_semilla42.json`, `B_final.json`, `D_semilla0.json`, `D_semilla1.json`,
`test_ledger_forma_color.jsonl`, `verificacion_app.json` y las figuras PNG.

**Niveles de evidencia** usados en este documento (cada cifra lleva el suyo):

* **[prueba]** medido sobre la **prueba reservada** (sesión 10, evaluada una vez con el
  modelo de evaluación; registro previo en el libro de la prueba).
* **[validación]** medido sobre validación (bloques de las sesiones de entrenamiento:
  misma luz y mismas figuras; **optimista**).
* **[software]** comprobado con código/pruebas (paridad, carga, recarga, textos).
* **[pendiente]** no probado: vídeo en vivo, robot, otra luz u otro fondo.

---

## 1. Arquitectura

Red convolucional pequeña **entrenada desde cero** (inicialización aleatoria con semilla;
**ningún peso preentrenado**), con **dos cabezas**: forma y color.

| capa | tipo | salida | parámetros |
|---|---|---|---|
| entrada | Input | 64 × 64 × 6 | 0 |
| conv0 → bn0 → relu0 → pool0 | Conv 3×3 (16, sin sesgo) + BatchNorm + ReLU + MaxPool 2×2 | 32 × 32 × 16 | 864 + 64 |
| conv1 → bn1 → relu1 → pool1 | Conv 3×3 (32, sin sesgo) + BatchNorm + ReLU + MaxPool 2×2 | 16 × 16 × 32 | 4 608 + 128 |
| conv2 → bn2 → relu2 → pool2 | Conv 3×3 (64, sin sesgo) + BatchNorm + ReLU + MaxPool 2×2 | 8 × 8 × 64 | 18 432 + 256 |
| gap → dropout | Promedio global + Dropout 0,3 | 64 | 0 |
| `dense` → `forma` | Dense 4 + softmax (cubo, cilindro, prisma_triangular, no_objetivo) | 4 | 260 |
| `color_dense` → `color` | Dense 3 + softmax (rojo, verde, azul) | 3 | 195 |
| **total** | | | **24 807** (24 583 entrenables; 224 = medias/varianzas móviles de BN) |

[software] Conteo real de `model.summary()` en `models/<modelo>/arquitectura.txt` (el
«Total params: 73 975» que imprime Keras suma los 49 168 estados del optimizador Adam, que
no forman parte del modelo). Diagrama: `arquitectura.png` en la carpeta del modelo.

Pérdida: **CE(forma) + λ · CE(color)**, λ = 1, con pesos por clase inversos a la frecuencia
en cada cabeza.

**Justificación de las decisiones** (fijadas en la fase 1, antes de ver datos reales):

* **6 canales** `[R, G, B | luminancia normalizada por recorte | Sobel‑x | Sobel‑y]`: los
  tres primeros (RGB en [0, 1], sin normalizar) conservan el color absoluto; los tres
  últimos son la rama de forma que mejor funcionó en M2c (V2/V3: normalización por recorte
  + bordes Sobel, +10–15 puntos frente a escala de grises simple).
* **Doble cabeza** sobre el mismo tronco: una sola red clasifica «forma color»
  (requisito de la rúbrica) y cada cabeza se mide y umbraliza por separado; la etiqueta
  compuesta solo se acepta si **ambas** superan sus umbrales.
* **Enmascarado del color en negativos**: en `no_objetivo` el peso de la cabeza de color
  es 0 (gradiente nulo; probado en `tests/train/test_m2d_training.py`). Un negativo no
  tiene «color de figura» y no debe enseñar a la cabeza de color.
* **Sin aumentos de tono, saturación ni balance de blancos** (`training.augment.check_no_hue`
  los rechaza): cambiar el tono cambiaría la etiqueta de color. Brillo, contraste y gamma
  se aplican iguales a los tres canales.
* **Tamaño pequeño** (≈ 25 000 parámetros, límite 100 000): pocos cientos de fotos, CPU de
  4 núcleos e inferencia trivial en la aplicación (ONNX con `cv2.dnn` o NumPy).

## 2. Conjunto de datos

**Fuente:** `dataset/` (solo lectura; huella SHA‑256 de contenido idéntica al empezar y al
terminar, §7). 11 sesiones de captura con la cámara real (`sesion_01`…`sesion_11`).
**Criterio de aceptación:** solo fotos con revisión `aceptada` (Dataset Studio, M0b) y con
la etiqueta efectiva (`dataset.labels.resolve`, correcciones aditivas). Excluidas: 317
`rechazada`; ninguna `sin_revisar` (ninguna sesión con revisión incompleta). La sesión 11
fue aceptada en bloque por la operadora (sin auditoría independiente): solo está en
entrenamiento, **nunca** en la prueba.

**Recorte:** el mismo localizador que la aplicación (`training.data.locate`, perfil HSV
Original guardado con cada foto; rojo con máscara ampliada solo para localizar). Si no hay
una caja única o dominante, la foto se excluye (`sin_recorte`). **No se modificó** `locate`
ni `ai/perception.py`.

**División (M0d, `metadata/split_sessions.json`, modo `bloques`, `training_ready: true`):**
bloques de 8 fotos consecutivas por (sesión, forma, color), ráfagas (≤ 1,5 s) y duplicados
exactos vinculados en el mismo bloque, **margen de 2 fotos** a cada lado de cada frontera
entre subconjuntos (60 fotos apartadas), validación ≈ 20 % de bloques, **prueba reservada =
sesión 10 completa** (la única con las 9 combinaciones y negativos de los 3 colores).

Fotos por combinación y subconjunto — fotos de la división / **con recorte** / sin recorte
(`composicion.json`):

| combinación | train | validation | test (sesión 10) | margen (solo modelo final) |
|---|---|---|---|---|
| cubo rojo | 113 / **109** / 4 | 25 / **20** / 5 | 18 / **17** / 1 | 8 / 7 |
| cubo verde | 21 / **5** / 16 | 3 / **2** / 1 | 27 / **17** / 10 | 4 / 4 |
| cubo azul | 56 / **8** / 48 | 10 / **9** / 1 | 17 / **8** / 9 | 4 / 4 |
| cilindro rojo | 110 / **106** / 4 | 21 / **20** / 1 | 17 / **16** / 1 | 16 / 16 |
| cilindro verde | 19 / **4** / 15 | 5 / **4** / 1 | 24 / **15** / 9 | 0 / 0 |
| cilindro azul | 8 / **5** / 3 | 6 / **6** / 0 | 22 / **8** / 14 | 4 / 4 |
| prisma rojo | 121 / **118** / 3 | 27 / **25** / 2 | 16 / **16** / 0 | 8 / 8 |
| prisma verde | 14 / **9** / 5 | 3 / **1** / 2 | 25 / **5** / 20 | 4 / 1 |
| prisma azul | 9 / **8** / 1 | 0 / **0** / 0 | 25 / **4** / 21 | 0 / 0 |
| no_objetivo | 51 / **51** (73 recortes) / 0 | 7 / **7** (9) / 0 | 54 / **34** (58) / 20 | 12 / 12 |
| **total** | 522 / **423** (445 recortes) / 99 | 107 / **94** (96) / 13 | 245 / **140** (164) / 105 | 60 / 56 (60) |

* Fotos aceptadas sin recorte: **221** (99 + 13 + 105 + 4): 127 por «varios candidatos sin
  dominante» y 94 por «sin candidato». Positivos verdes 82 (de 149), azules 97 (de 161),
  rojos 22; negativos 20 (todos de la sesión 10) (M8 midió 82/149 verde y 98/162 azul; la diferencia de una foto azul viene de contar
  sobre la división y no sobre el manifiesto).
* **Aviso:** seis combinaciones tienen **menos de 10 fotos de entrenamiento con recorte**:
  cubo verde 5, cubo azul 8, cilindro verde 4, cilindro azul 5, prisma verde 9, prisma
  azul 8. Validación sin ningún prisma azul.
* Sesión 11 (en train): cilindro rojo 15/15 con recorte, cubo rojo 14/15, prisma rojo
  19/20, cilindro verde 4/19, cubo verde 0/15.
* **Negativos** (`no_objetivo`): fotos con objetos que no son figuras objetivo o con
  distractores de color; hasta 2 recortes por foto (todo candidato coloreado es un
  negativo); su cabeza de color se enmascara. En la prueba hay negativos rojos, verdes,
  azules y 10 «sin color».
* No se sobremuestreó ni se duplicó ninguna foto; el desequilibrio se compensa con los
  pesos de clase (§4).

## 3. Preparación de datos y aumentos

1. Imagen normalizada de la aplicación (`ai.perception`) con la configuración de visión
   guardada con cada foto; caja del detector HSV; recorte con margen 0,12 (el mismo
   `crop_from_box` y margen que usa la aplicación en vivo: sin desfase entrenamiento ↔
   inferencia).
2. Redimensionado a 64 × 64 (relleno constante, interpolación por área).
3. Canales: RGB en [0, 1]; luminancia **estandarizada por recorte** (media 0, desviación 1);
   **Sobel‑x / Sobel‑y** de esa luminancia (`ai.preprocess`, `pp1-8394c7980a18f567`).
4. **Aumentos** (frescos en cada época, solo en entrenamiento; los «fuertes» V3 de M2c):
   caja desplazada ±15 % y escalada 0,85–1,15 dentro de un contexto de margen 0,30;
   rotación ±10°; volteo horizontal (p = 0,5); brillo ±25 %; contraste 0,5–1,6; gamma
   0,5–2,0; desenfoque gaussiano (p = 0,5, σ 0,3–1,5); ruido (p = 0,5, σ 0,08).
   **Prohibidos:** tono, saturación, balance de blancos y alteración por canal.
5. Caché local de recortes (`models/_cache_recortes/`, ignorada por Git, 40 MB): el dataset
   se lee una sola vez.

## 4. Entrenamiento

| parámetro | valor |
|---|---|
| optimizador | Adam, tasa de aprendizaje 0,002 |
| lote | 16 |
| épocas | máximo 80, mínimo 20; parada temprana por pérdida total ponderada de **validación**, paciencia 15; se restauran los pesos de la mejor época |
| pesos de clase (A) | forma: cubo 0,91 · cilindro 0,97 · prisma 0,82 · no_objetivo 1,52; color (solo positivos): rojo 0,37 · verde 6,89 · azul 5,90 |
| λ (pérdida de color) | 1,0 |
| semilla | 42 (principal); 0 y 1 (variabilidad, §5.4) |
| determinismo | `keras.utils.set_random_seed` + `enable_op_determinism` |
| hardware | Intel Core de 11.ª generación (Intel64 Family 6 Model 140), 4 hilos lógicos, sin GPU; Windows 11; **TensorFlow limitado a 3 hilos** (intra e inter) y OpenCV a 3 |
| software | Python 3.12.10, TensorFlow 2.20.0, Keras 3.15.1, ONNX 1.23.2, NumPy 2.2.6, OpenCV 4.12.0 |

**Tiempos reales** (medidos): A — 80 épocas, **419,5 s** de entrenamiento (486 s la etapa
completa, con caché y exportación); B — 74 épocas, **491,3 s** (510,6 s la etapa).

**Protocolo (A, evaluación honesta):** entrenamiento con `train` (445 recortes); la época
(mejor pérdida de validación: **época 74**; la parada temprana no llegó a activarse) y los
umbrales se eligieron **solo con `validation`** (96 recortes); la prueba se predijo una
sola vez, después de escribir el registro en `test_ledger_forma_color.jsonl`.

**Umbrales elegidos con validación** (regla de M2, pre-registrada: falsas confirmaciones ≤
2 %, máximo recobrado, empates ⇒ umbrales más altos): forma confianza **0,75** · margen
**0,55**; color confianza **0,99** · margen **0,90**; `min_crop_px` = **28**. Consenso
recomendado 3/5 (sin cambios).

**Modelo final (B):** misma arquitectura, semilla 42 y **74 épocas** (fijadas en A, sin
mirar la prueba), entrenado con **todas las fotos aceptadas con recorte**: 765 recortes de
713 fotos (train 445 + validación 96 + prueba 164 + margen 60). Umbrales: los de validación
de A. **Es el modelo que carga la aplicación.** Rótulo en `metadata.json`/`classes.json`:
«**modelo final, sin datos retenidos; las métricas de la sección A pertenecen al modelo de
evaluación, no a este**». No tiene métrica propia: no queda ningún dato retenido con el que
medirlo.

Curvas: `evidencias/fase05d/A_s42_curvas.png` (pérdidas y exactitudes de forma y color,
entrenamiento y validación) y `B_final_curvas.png` (solo entrenamiento).

## 5. Métricas (modelo de evaluación A, semilla 42)

### 5.1 Prueba reservada (sesión 10) — la única cifra independiente

[prueba] Argmax (sin rechazo), recortes con n e intervalo de Wilson al 95 %:

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| **global** | **55/164 = 33,5 %** [26,8–41,1] | **106/106 = 100 %** [96,5–100] | **55/164 = 33,5 %** [26,8–41,1] |
| rojo | 27/49 = 55,1 % [41,3–68,1] | 49/49 = 100 % [92,7–100] | 27/49 = 55,1 % |
| verde | 14/37 = 37,8 % [24,1–53,9] | 37/37 = 100 % [90,6–100] | 14/37 = 37,8 % |
| azul | **0/20 = 0 %** [0–16,1] | 20/20 = 100 % [83,9–100] | 0/20 = 0 % |

(Las cifras de color coinciden con la referencia de M8 para la sesión 10: n = 106 → rojo
49, verde 37, azul 20.)

Matriz de **forma** en la prueba (argmax; filas = verdad):

| | cubo | cilindro | prisma | no_objetivo |
|---|---|---|---|---|
| cubo (42) | **14** | 18 | 9 | 1 |
| cilindro (39) | 9 | **17** | 12 | 1 |
| prisma (25) | 11 | 4 | **10** | 0 |
| no_objetivo (58) | 21 | 3 | 20 | **14** |

Matriz de **color** en la prueba (argmax, positivos): diagonal perfecta (rojo 49, verde 37,
azul 20). A los umbrales de color (0,99/0,90): rojo 48 aceptados + 1 desconocido, verde 31
+ 6, **azul 0 + 20 desconocidos** (las confianzas de azul no llegan a 0,99).

**A umbrales (lo que usaría la aplicación):** 10 «forma color» aceptadas de 164; **5
correctas** (recobrado compuesto **4,7 %**); **5 falsas confirmaciones (3,0 %)**, todas de
forma equivocada con color correcto; ningún negativo aceptado como figura (0/58); 7
negativos rechazados; 147 desconocidas. El objetivo de ≤ 2 % de falsas confirmaciones,
cumplido en validación (0 %), **no se cumple en la prueba** (3,0 %).

Por combinación (a umbrales; n pequeños, intervalos muy anchos — tabla completa con Wilson
en `INFORME_FASE2.md`):

| combinación | n | recobrado | falsas confirmaciones |
|---|---|---|---|
| cubo rojo | 17 | 0 | 4 (23,5 % [9,6–47,3]) |
| cubo verde | 17 | 0 | 0 |
| cubo azul | 8 | 0 | 0 |
| cilindro rojo | 16 | 4 (25,0 % [10,2–49,5]) | 0 |
| cilindro verde | 15 | 0 | 0 |
| cilindro azul | 8 | 0 | 0 |
| prisma rojo | 16 | 1 (6,2 %) | 1 (6,2 %) |
| prisma verde | 5 | 0 | 0 |
| prisma azul | 4 | 0 | 0 |
| no_objetivo | 58 | 7 rechazados (12,1 %) | 0 (0 % [0–6,2]) |

Consenso 3/5 simulado (ventanas de fotos consecutivas, aproximación): 124 ventanas, 2
confirmaciones correctas y **2 erróneas** (1,6 %); 114 inciertas.

### 5.2 Validación (optimista: misma luz que el entrenamiento)

[validación] Forma **58/96 = 60,4 %** [50,4–69,6]; color **87/87 = 100 %** [95,8–100];
compuesta 60,4 %. A umbrales: 19 aceptadas, **19 correctas, 0 falsas confirmaciones**,
recobrado compuesto 21,8 %; consenso 3/5 simulado: 11 confirmaciones correctas, 0 erróneas
(42 ventanas).

### 5.3 Segunda opinión HSV y política de veto

Veto por defecto **sin cambios** (`DEFAULT_VETO`: rojo sí, verde/azul no; recomendación de
M8 hasta validar bajo la luz de la demo). Dos estimadores, comparados con el color argmax
de la CNN en **todos** los positivos (`lab_seg_kmeans` calibrado solo con positivos de
train; tabla completa en `INFORME_FASE2.md`):

| conjunto | estimador | HSV = color verdadero | desacuerdo con la CNN | vetos que bloquearían un color CNN correcto |
|---|---|---|---|---|
| prueba (106) | actual | 104/106 = 98,1 % [93,4–99,5] (2 sin opinión) | 0 | 1 (rojo sin opinión HSV) |
| prueba (106) | `lab_seg_kmeans` | 106/106 = 100 % [96,5–100] | 0 | 0 |
| validación (87) | actual | 44/87: **43 rojos vistos como «azul»** (sesiones 03 y 05, luz azulada) | 43 (rojo) | **43** |
| validación (87) | `lab_seg_kmeans` | 87/87 = 100 % | 0 | 0 |

[prueba]/[validación] Lectura: en la sesión 10 los dos estimadores coinciden con la CNN.
En validación, el estimador HSV **actual** vetaría 43 rojos correctos (con veto, el
recobrado compuesto de validación cae de 21,8 % a 3,4 %); `lab_seg_kmeans` no veta ninguno.
Con el veto actual, en la prueba la compuesta no cambia (5 FC, 4,7 % de recobrado) con
ninguno de los dos estimadores: los 5 errores son de **forma**, no de color, y el veto de
color no puede evitarlos.

### 5.4 Semillas extra (D)

Mismo protocolo que A con las semillas 0 y 1 (pre-registradas en el libro de la prueba);
cada semilla elige su época y sus umbrales con **su** validación. La prueba ya se había
mirado con la semilla 42: estas filas miden **variabilidad**, no son pruebas independientes
(registradas como reutilización declarada). No se exportaron modelos.

| semilla | mejor época | umbrales forma / color | forma [prueba] | color [prueba] | FC compuesta a umbrales [prueba] | recobrado compuesto [prueba] | forma [validación] |
|---|---|---|---|---|---|---|---|
| **42 (principal)** | 74 | 0,75·0,55 / 0,99·0,90 | 55/164 = 33,5 % [26,8–41,1] | 106/106 = 100 % | 5/164 = 3,0 % | 4,7 % | 58/96 = 60,4 % |
| 0 | 41 | 0,62·0,40 / 0,89·0,80 | 64/164 = 39,0 % [31,9–46,7] | 106/106 = 100 % | **16/164 = 9,8 %** | 9,4 % | 47/96 = 49,0 % |
| 1 | 52 | 0,71·0,50 / 0,93·0,85 | 64/164 = 39,0 % [31,9–46,7] | 99/106 = 93,4 % [87,0–96,8] | 2/164 = 1,2 % | 6,6 % | 56/96 = 58,3 % |

Tiempos: 244,9 s (semilla 0, 56 épocas) y 290,8 s (semilla 1, 67 épocas).

Lectura: la exactitud de forma en la prueba se mueve entre 33,5 % y 39,0 % (intervalos
solapados); el color entre 93,4 % (la semilla 1 toma 7 azules por verdes) y 100 %. Lo más
inestable son las **falsas confirmaciones a umbrales: de 1,2 % a 9,8 %** según la semilla
(la semilla 0 acepta 4 negativos como figura y 12 formas equivocadas): con tan pocos datos
de validación, los umbrales elegidos no transfieren de forma fiable a otra sesión. La
semilla principal (42) se fijó antes de ver nada y no es la mejor ni la peor en todo.
En las tres semillas el HSV actual vetaría en validación 42–43 rojos correctos de las
sesiones 03/05 y `lab_seg_kmeans` ninguno.

### 5.5 Comparación con M2 y M2c

| | protocolo | exactitud de forma |
|---|---|---|
| M2 (30/11) | solo rojo, solo forma, fuera de pliegue (LOSO 5 sesiones) | 55,0 % |
| M2c V3 (30/11) | ídem, macro de 5 sesiones | 67,7 % |
| **M2d A, validación** | 9 combinaciones + negativos, bloques dentro de las mismas sesiones | 60,4 % |
| **M2d A, prueba reservada** | sesión 10 completa, nunca vista | **33,5 %** (rojo 55,1 %) |

No son protocolos equivalentes (M2/M2c: solo rojo y sin negativos de otros colores); la
única cifra independiente es la de la prueba reservada.

### 5.6 Limitaciones (lectura honesta)

* **La forma no generaliza a la sesión reservada**: 33,5 % [26,8–41,1] en la prueba frente
  a 60,4 % en validación. La validación por bloques comparte luz, fondo y figuras con el
  entrenamiento y es **optimista**; la prueba es una sesión distinta. Con 4 clases, 33,5 %
  está poco por encima de lo que daría responder siempre la clase mayoritaria de la prueba
  (no_objetivo, 58/164 = 35,4 %).
* **El color sí se aprendió** (100 % en la prueba y en validación), pero con una sola luz y
  un solo fondo, y con ayuda de un recorte que ya proviene de un detector HSV: no prueba
  robustez ante otra iluminación.
* **Pocas fotos de verde y azul**: seis combinaciones con < 10 fotos de entrenamiento con
  recorte; el localizador no da recorte para el 55 % de los positivos verdes (82/149) y el
  60 % de los azules (97/161). **Azul: 0/20 formas correctas en la prueba.**
* **Umbrales muy conservadores** (color 0,99/0,90): en la prueba el robot se quedaría casi
  siempre en «desconocido/incierta» (147/164), y ninguna figura azul se acepta.
* **Falsas confirmaciones en la prueba (3,0 %) por encima del objetivo (2 %)**; las 5 son
  de forma con el color correcto: 4 cubos rojos aceptados como «cilindro rojo» y 1 prisma
  rojo aceptado como «cubo rojo» (matriz de forma a umbrales).
* La mejor época (74) quedó cerca del tope pre-registrado de 80 épocas: la pérdida de
  validación aún bajaba lentamente. No se cambió el tope después de ver los resultados.
* **Variabilidad entre semillas alta** (§5.4): las falsas confirmaciones a umbrales van de 1,2 % a 9,8 %; el consenso 3/5 y la compuerta HSV no sustituyen una validación en la luz de la demo.
* El **modelo final (B)** no tiene métricas propias (no quedan datos retenidos); se espera
  que sea igual o algo mejor que el de evaluación, pero **no está medido**.
* Nada de esto es una prueba física: **[pendiente]** vídeo en vivo, robot, luz de la demo.

## 6. Implementación y entrega

| archivo (en `models/m2d-20261203-final-forma-color/` y copia en `models/current/`) | uso |
|---|---|
| `model.onnx` | inferencia de la aplicación (`cv2.dnn`), 2 salidas `probs` y `color_probs` |
| `weights.npz` | respaldo NumPy (BN plegada) |
| `modelo.keras` | modelo Keras completo (formato nativo) |
| `pesos.weights.h5` | pesos en HDF5 (`build_fc_model().load_weights(...)`) |
| `modelo.h5` | modelo completo en HDF5 heredado de Keras |
| `metadata.json` | contrato de la aplicación (`schema_version` 1, umbrales, paridad, rótulo) |
| `classes.json` | clases de forma y color, entrada 64×64×6 y orden de canales, preprocesado, umbrales de validación, huella del dataset, semilla y fecha |
| `arquitectura.txt` / `arquitectura.png` | `model.summary()`, tabla de capas y diagrama |
| `curvas_entrenamiento.png` | curvas del entrenamiento del modelo final |

`models/` sigue fuera de Git (`.gitignore`: `models/*-forma-color/`, `models/current/`,
respaldos y predicciones por foto). El modelo de evaluación de A está en
`models/m2d-20261203-eval-s42-forma-color/` (mismos formatos).

[software] **Paridad** Keras ↔ aplicación (80 recortes): ONNX 7,7e‑7 y NumPy 3,0e‑7 (≤ 1e‑6)
en el modelo final; recarga de `modelo.keras`, `modelo.h5` y `pesos.weights.h5`: Δ = 0.

[software] **La aplicación lo carga**: `ai.cnn_provider.load_shape_provider` con la
configuración por defecto (`classifier.model_dir = models/current`) → `CNNShapeProvider`,
«CNN m2d-20261203-final-forma-color (final_nueve) · forma y color», no exploratorio, ONNX.
`scripts/verificar_modelo_forma_color.py` pasa al proveedor real recortes de la sesión 10
como fotogramas consecutivos y recoge los textos de la pestaña Automático (sin Tk):

* con consenso: «**cubo rojo (CNN) · HSV: rojo (coincide)**»;
* sin consenso: «forma sin confirmar (incierta) (CNN)», «… (insuficiente) (CNN)», «…
  (pendiente) (CNN)»;
* sin modelo: «Sin modelo CNN».

No se necesitó ningún cambio en la capa de presentación (ya mostraba forma + color desde
la fase 1). No es una evaluación: el modelo final vio esas fotos.

## 7. Reproducción

```
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_forma_color_fase2.py --etapa A
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_forma_color_fase2.py --etapa B
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_forma_color_fase2.py --etapa acuerdo-A
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_forma_color_fase2.py --etapa D --semillas 0 1
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_forma_color_fase2.py --etapa informe
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\verificar_modelo_forma_color.py
```

La etapa A se niega a evaluar dos veces la misma prueba (libro
`evidencias/fase05d/test_ledger_forma_color.jsonl`); D solo la reutiliza declarándolo.
Huella SHA‑256 del contenido del dataset (sin `__pycache__`, que Python regenera al importar
el paquete `dataset`): `d43e83dce349b13f8eb53be444d3013cd0d7511f813156db1222705d63fcf652`
(1768 archivos), **idéntica** al empezar y al terminar cada etapa.

Pruebas: `tests/train/test_m2d_fase2.py` (`.venv-train`, tubería A→B→C→D con datos
sintéticos) y `tests/test_m2d_fase2_plots.py` (entorno de la aplicación).
