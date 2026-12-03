# CNN de formas (módulo M2)

Rama `feat/fase-05-cnn`, 30/11/2026. Clasificador de **forma** (`cubo`, `cilindro`,
`prisma_triangular`, `no_objetivo`) para la aplicación única. Perfil actual:
**`inicial_rojo`** (solo figuras rojas). El color lo detecta HSV y **no entra** al
modelo; el destino se decide por la forma.

> **M2d (01/12/2026, §14):** variante con dos salidas, forma **y** color, entrenada
> desde cero con entrada de 6 canales. El color de la CNN es información añadida y una
> segunda opinión frente a HSV, nunca la regla de destino. Solo probada con datos sintéticos.

> **Límites declarados (se repiten en cada informe):**
> - Solo se entrenó y evaluó con figuras **rojas**: la **independencia del color NO está
>   demostrada**.
> - Una única superficie de fondo/iluminación por sesión y un solo entorno: la
>   **generalización a otros entornos NO está demostrada**.
> - No se comparó RGB + aumentos de tono frente a grises (con un solo color no es
>   informativa): **pendiente** del perfil `final_nueve`.
> - Nada de esto es una prueba física. El modelo actual es **exploratorio**.

## 1. Arquitectura y por qué

```
entrada gris 64×64×1 (ai/preprocess.py, preprocessing_id pp1-…)
 → [Conv 3×3 (16) + BN + ReLU + MaxPool 2×2]
 → [Conv 3×3 (32) + BN + ReLU + MaxPool 2×2]
 → [Conv 3×3 (64) + BN + ReLU + MaxPool 2×2]
 → GlobalAveragePooling → Dropout 0,3 → Dense(4, softmax)          ≈ 24 000 parámetros
```

* Pequeña a propósito: unos cientos de fotos, CPU de 4 núcleos (i3‑1115G4) y una
  inferencia NumPy trivial como alternativa.
* BatchNorm con **momento 0,9**: con el valor por defecto de Keras (0,99) y ~10 pasos por
  época las medias móviles no convergían y la red daba salida uniforme en inferencia
  (primera corrida, conservada como `evidencias/fase05_M2/INVALIDA_bn_momentum_…`).
* Adam 2e‑3, lote 16 (memoria: el equipo tiene ~1 GB libre), pesos por clase inversos a la frecuencia, parada temprana por
  pérdida de validación (mínimo 20 épocas, paciencia 15, mejores pesos restaurados).
* Determinismo: semillas de Python, NumPy y TensorFlow (`keras.utils.set_random_seed`) +
  `tf.config.experimental.enable_op_determinism()`; los aumentos usan un
  `numpy.random.Generator` con semilla. Misma semilla y mismos datos ⇒ mismo modelo en la
  misma máquina (no se garantiza bit a bit entre CPU distintas).

## 2. Preprocesamiento (idéntico en entrenamiento e inferencia)

* `ai.preprocess.crop_from_box(normalized, box, margin)` → `classifier_input(crop,
  PreprocessSpec())`: gris, relleno a cuadrado (negro), 64×64 con `INTER_AREA`, `float32`
  en [0, 1]. `preprocessing_id` se guarda en `metadata.json` y la aplicación rechaza un
  modelo con otro.
* **Margen**: `crop_margin = 0,12` (el de `config["vision"]` con el que se capturó todo el
  dataset; el entrenamiento comprueba que hay un único valor). El modelo lo guarda en
  `metadata.json` y `ai/cnn_provider.py` usa **ese** margen en vivo, aunque la
  configuración de visión cambie, para que no haya desfase.
* **Cajas de entrenamiento** (`training/data.py`): se reconstruye la imagen normalizada con
  `ai.perception.Perception` y la configuración de visión guardada con cada original; la
  caja es la del detector HSV de la aplicación (único candidato del color, o el dominante
  si su área ≥ 3× la segunda). **Hallazgo:** en las sesiones 03–05 (luz azulada) el rojo
  aparece con tono ≈ 150–165, fuera del HSV por defecto (170–179/0–10): el detector de la
  aplicación **no encuentra** esas figuras. Para poder entrenar con ellas, *solo al
  construir el dataset*, se usa una máscara de rojo ampliada (tono 0–12 y 140–179, S y
  V ≥ 50) con la misma morfología; el informe desglosa las métricas por origen de la caja
  (`percepcion`, `percepcion_dominante`, `hsv_ampliado`). **La visión de la aplicación no
  cambia**: calibrar el HSV rojo con el montaje definitivo sigue siendo un pendiente físico
  del usuario y, sin él, en esa iluminación la CNN no recibe recortes.
* Prueba de no‑skew: `tests/test_cnn_training_data.py::NoSkewTest` (mismos píxeles de
  entrada en entrenamiento y en el camino en vivo).

## 3. Entorno y vía de despliegue

* `.venv-train` (privado, ignorado): `C:\RobotInteligente4WD\.venv-train`, Python 3.12 de
  `.runtime`, `requirements-train.txt` (TensorFlow 2.20.0, Keras 3.15.1, ONNX 1.23.2;
  NumPy 2.2.6 y OpenCV 4.12.0.88 **idénticos** a la aplicación). `pip check` limpio.
* `scripts/train_env_probe.py` crea/reutiliza el entorno, instala si falta TensorFlow y
  verifica entrenamiento + exportación + paridad (`evidencias/fase05_M2/sondeo_entorno.json`).
* Árbol de decisión: (1) **ONNX + `cv2.dnn.readNetFromONNX`** si su paridad con Keras
  cumple máx |Δp| ≤ 1e‑3 sobre ≥ 50 recortes; (2) si no, **`weights.npz` + NumPy**
  (conv por im2col, ReLU, max‑pool, BN plegada, densa, softmax) con la misma tolerancia;
  (3) si ninguna, detenerse y reportar. El ONNX se construye con `onnx.helper` a partir de
  los pesos de Keras con la BN plegada (sin `tf2onnx`, que no hace falta). Ambos artefactos
  se exportan siempre; `metadata.json → artifact` indica el desplegado.
* La aplicación **no importa TensorFlow** (prueba `IndependenceTest`).

## 4. Datos y protocolo

* Fuente: `dataset.labels.resolve(root)` (**etiqueta efectiva** con las correcciones de
  M0b; nunca la carpeta). Solo lectura: no se llama a `consistent()`, `recover()`,
  `set_review` ni `split_sessions`.
* Solo fotos `camara_real` con `review_state == aceptada`. Una sesión con alguna foto
  `sin_revisar` (p. ej. una `sesion_06` recién capturada) se excluye **entera** hasta
  terminar su revisión; el informe lo dice (`sessions_excluded_unreviewed`).
* Perfil `inicial_rojo`: formas en
  **rojo** y `no_objetivo` (rojo o `sin_color`). Azul/verde ⇒ `fuera_de_perfil`: se
  informan aparte, no se entrenan ni se borran. `corrections_digest` y un `data_digest` de
  las muestras quedan en `metadata.json`.
* Grupos independientes = sesiones, unidas si comparten un original idéntico (SHA‑256). Un
  original y sus recortes viajan siempre juntos.
* Aumentos solo en entrenamiento: caja del detector desplazada (±8 %) y escalada
  (0,90–1,15) con nuevo recorte por la misma tubería, rotación ±10°, volteo horizontal,
  brillo ±0,20, contraste 0,7–1,4, gamma 0,7–1,5, desenfoque ligero y ruido. Sin cambios de
  tono (entrada gris).

### Modo `exploratorio`

Validación cruzada **dejando una sesión fuera**. En cada pliegue: entrenamiento con las
demás sesiones (15 % por original como validación interna solo para la parada temprana) y
predicción de la sesión excluida. Métricas, umbrales y `min_crop_px` salen **solo** de esas
predicciones fuera de pliegue. El modelo exportado se entrena con todas las sesiones
durante la mediana de las mejores épocas. Marca `exploratory: true`, `final: false`,
`test_used: false`. Con una clase en una sola sesión, el informe avisa de que su métrica
no es válida.

### Modo `final`

Se **niega** (código 2, motivos exactos) si no existe `metadata/split_sessions.json`, si
`valid`/`training_ready` no son verdaderos, si su `corrections_digest` no coincide con el
actual, si alguna de las 4 clases falta en train/validation/test o tiene < 3 grupos.
Entrena en `train`, elige parada temprana, umbrales y `min_crop_px` **solo** en
`validation` y evalúa `test` **una vez**. `evidencias/fase05_M2/test_ledger.jsonl` registra
cada uso (antes de evaluar); una segunda evaluación de la misma división exige
`--reevaluar-test-invalida`, queda registrada y marca `test_valid_as_holdout: false`.

## 5. Reproducir

```powershell
# 1) Entorno (una vez; ~5–10 min de descarga)
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\train_env_probe.py
# 2) Exploratorio (≈ 15 min en la CPU del usuario)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_cnn.py --mode exploratorio --dataset-root C:\RobotInteligente4WD\dataset
# 3) Final, cuando split_sessions.json tenga training_ready: true (≈ 3–5 min)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_cnn.py --mode final --dataset-root C:\RobotInteligente4WD\dataset
# Diagnóstico offline con la inferencia de la app (sin TensorFlow)
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\eval_cnn.py --dataset-root C:\RobotInteligente4WD\dataset
# Pruebas de entrenamiento (solo .venv-train)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe -m unittest discover -s tests/train -t .
# Regenerar el fixture sintético de pruebas
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\train_env_probe.py --make-fixture
```

**Reanudable:** cada pliegue terminado guarda sus probabilidades fuera de pliegue y su
historia en `models/_reanudacion/<clave>/` (ignorado por git), y el modelo final sus
pesos. Si la corrida se interrumpe, repetir **el mismo comando** continúa sin repetir lo
hecho; la clave es una huella de datos, semilla, hiperparámetros, aumentos y
preprocesamiento, así que con cualquier cambio se empieza de cero. Entre pliegues se
libera Keras (`keras.backend.clear_session()` + `gc.collect()`). Al terminar, la
carpeta de reanudación se borra y el informe lista lo reanudado (`resumed_from_disk`).

Salidas: `models/<versión>/` (`model.onnx`, `weights.npz`, `metadata.json`, `README.md`) y
la **copia** `models/current/`; informe en `evidencias/fase05_M2/<versión>/`
(`informe.md`, `informe.json`, `curvas_perdida.png`, `predicciones_fuera_de_pliegue.csv`).
Antes del modo final el usuario debe: capturar/revisar sesiones, revisar etiquetas con M0b
(sin sospechosas pendientes), tener negativos en ≥ 3 sesiones y en los tres conjuntos, y
generar `split_sessions.json` desde Dataset Studio hasta que diga `training_ready: true`.

## 6. Cómo leer el informe y cómo se eligen los umbrales

* **Falsa confirmación (FC)** = forma equivocada aceptada + negativo aceptado como forma.
  Es la métrica principal: una FC lleva la figura a la estación equivocada. Aceptar una
  forma como `no_objetivo` no es FC (falla segura) pero resta recobrado.
* Se informan: matriz de confusión (con columna `desconocido`), precisión/recobrado por
  clase, FC y su tasa, recobrado de formas, rechazo de negativos, desgloses por sesión
  (peor caso), brillo del recorte, `crop_px` y origen de la caja, curvas de pérdida,
  paridad, tiempos y versiones.
* **Regla de umbrales** (fijada antes de ver resultados, `training/metrics.py`): rejilla
  confianza 0,30–0,99 × margen 0,00–0,90; entre los pares con tasa de FC ≤ 2 % se elige el
  de mayor recobrado de formas (empates ⇒ umbrales más altos); si ninguno cumple, el de
  menor FC. Se informa el recobrado sacrificado frente a argmax.
* **`min_crop_px`**: el menor corte candidato con tasa de FC ≤ 2 % sin bajar del percentil 5
  del `crop_px` observado (no se extrapola a tamaños sin datos).

## 7. Consenso N/M y proveedor

* `ai/shape_consensus.py` (puro, reloj explícito): ámbito `(generation, vision_revision,
  provenance)` + `track_id`. Ventana = **últimos M fotogramas clasificados** del ámbito;
  votan solo los aceptados. Estados: `insuficiente` (`crop_px < min_crop_px`, no se
  clasifica), `pendiente` (ventana sin llenar), `confirmada`/`rechazada` (≥ N votos y
  mayoría única), `incierta` (ventana llena sin mayoría). Caducidad `max_age_s`; cambio de
  ámbito, de modelo o pérdida del track ⇒ reinicio. `confidence` = media de los votos
  concordantes.
  *Interpretación declarada:* el prompt habla de «últimas M clasificaciones aceptadas»;
  contar solo aceptadas confirmaría con 3 aceptadas entre 100 dudosas. Se eligió la
  variante más conservadora (los fotogramas no aceptados diluyen la ventana).
* `ai/cnn_provider.py::CNNShapeProvider` (`source = "cnn"`): por fotograma `camara_real`/
  `fixture_prueba` con imagen normalizada, hasta **3 tracks** (los de mayor área) y un
  **presupuesto de 90 ms** por llamada; lo que no cabe queda sin clasificar en ese
  fotograma (`sin_modelo`, sin inventar). Cualquier error ⇒ `{}` + evento de diagnóstico.

## 8. Carga en la aplicación (E3/E4) y configuración

* `Application._compose` → `_load_shape_provider()` → `ai.cnn_provider.load_shape_provider`
  con `classifier.model_dir` (por defecto `models/current`). Modelo válido ⇒
  `CNNShapeProvider`; sin modelo, hash o metadatos incoherentes, autoverificación numérica
  fallida o cualquier error ⇒ `NoModelShapes` + evento. La app abre igual y la autonomía no
  cambia de estado.
* Al cargar se valida: esquema, clases == `CLASS_LABELS`, `preprocessing_id`, forma de
  entrada, margen, SHA‑256 del artefacto, umbrales (confianza ≥ 1/4), `min_crop_px`,
  coherencia `exploratory`/`final`/`test_used` y una **autoverificación numérica** (entrada
  determinista; |Δp| ≤ 1e‑3 frente a lo registrado al exportar).
* Pestaña Automático: «Sin modelo CNN» sin modelo; con modelo, la forma y la confianza
  **del consenso** y la etiqueta «modelo exploratorio» si `metadata.exploratory`.
* **Umbrales y `min_crop_px`**: si en `autonomy.local.json` son `null`, el proveedor usa
  los recomendados del modelo. **Compuerta:** `min_crop_px_nulo` (M1) mira la
  configuración del usuario, no el modelo: para `hardware` el usuario debe copiar
  explícitamente el fragmento del informe (§9 del informe) a su `autonomy.local.json →
  classifier`. La aplicación nunca escribe ese archivo.

## 9. Si el modelo falla

Sin modelo o modelo rechazado ⇒ todos los tracks `sin_modelo` ⇒ la heurística espera en
RECONOCER («figura pendiente de clasificación CNN») y nunca recoge. Un fallo de inferencia
en un fotograma ⇒ `{}` y reinicio del consenso. Una forma solo habilita RECOGER si está
`confirmada`, es válida (`is_valid_for`) y coincide con el objetivo (prueba
`HeuristicGateIntegrationTest` con la heurística real).

## 10. Ampliar a azul y verde (sin cambiar la arquitectura)

1. Capturar sesiones con figuras azules y verdes (y negativos de esos colores), las tres
   formas en cada sesión, luz/fondo distintos entre sesiones.
2. Revisar etiquetas con M0b y regenerar `split_sessions.json` (`training_ready: true`).
3. Reentrenar con el mismo script (perfil `final_nueve` en `training/data.py::PROFILES`),
   mismo `PreprocessSpec` y mismas clases, en modo `final`. Comparar entonces gris frente a
   RGB + aumentos de tono en validación y la validación dejando un color fuera.
4. Un modelo nuevo es otra carpeta `models/<versión>/`; el inicial se conserva.

## 11. Publicación

`models/*-explo-*/` y `models/current/` están en `.gitignore`: los exploratorios se quedan
locales. Solo se versiona, tras revisión, la carpeta de un modelo con `final: true`. Los
modelos no contienen imágenes del dataset. `tests/fixtures/cnn_fixture/` es un fixture
**sintético** de pruebas, no un modelo del proyecto.

## 12. Corrida exploratoria del 30/11/2026 (`cnn-inicial_rojo-explo-20261130-1938`)

Informe completo: `evidencias/fase05_M2/cnn-inicial_rojo-explo-20261130-1938/informe.md`.
Pesos **no versionados** (exploratorio). Nivel de evidencia: fotos reales *offline*,
predicciones fuera de pliegue (LOSO, 5 sesiones, 433 recortes de 413 originales aceptados).

| | argmax | con umbrales (conf 0,68 · margen 0,50) |
|---|---|---|
| Exactitud / recobrado de formas | 55,0 % (238/433) / 50,55 % | — / 18,8 % |
| Falsas confirmaciones | 181 (41,8 %) | 7 (1,62 %) |
| Negativos rechazados | 55/71 | 35/71 |

* Por sesión excluida (argmax): s01 44,9 % · s02 28,2 % · s03 50,0 % · s04 68,9 % ·
  s05 70,6 %. El **cubo** es la clase peor separada (recobrado 2,6 % con umbrales).
* Consenso 3/5 simulado: 0 confirmaciones erróneas en 368 ventanas, pero solo 12,8 % de
  confirmaciones correctas: el robot casi siempre quedaría en «incierta».
* **Lectura honesta:** el modelo es **conservador pero poco útil**; sirve para demostrar la
  integración (sombra/simulación), no para operar. Las sesiones 01–02 (las que el detector
  de la aplicación sí encuentra, origen `percepcion`) son las **peores** (41 %): las cajas
  `hsv_ampliado` (s03–05) salen mejor, de modo que la mejora aparente no se trasladaría
  al detector en vivo (§2, hallazgo HSV). El prisma no aparece en s01 y los negativos solo
  en s03–05 (uno en s03), así que varios pliegues no ven ejemplos de alguna clase.
* Paridad Keras ↔ aplicación en 80 recortes reales: ONNX máx |Δp| 1,1e‑6; NumPy 3,3e‑7.
  Inferencia ONNX en la aplicación: mediana 1,4 ms, p95 1,8 ms por recorte.
* Prioridades para mejorar (requieren al usuario): calibrar HSV rojo; más sesiones con las
  tres formas y negativos en cada una; revisar etiquetas de cubo/cilindro (las más
  confundidas) con M0b.

## 13. M2c: variantes pre-registradas desde cero (30/11–01/12/2026)

Rama `feat/fase-05c-mejoras`. Objetivo: mejorar la CNN **entrenada desde cero** (sin pesos
preentrenados, sin redes de terceros, ≤ 100 000 parámetros por red) atacando el
diagnóstico de la corrida base: 55 % fuera de pliegue, cubo peor clase, exactitud
dependiente del brillo del recorte y recortes pequeños. Pre-registro con huellas del
código: `evidencias/fase05c_M2/PREREGISTRO.md` (escrito antes de entrenar).

### 13.1 Nuevos modos de preprocesado (excepción E5)

`ai/preprocess.PreprocessSpec` gana dos campos; con sus valores por defecto **no entran en
la huella**, así que el `preprocessing_id` de todas las especificaciones anteriores (y de
los modelos ya empaquetados) es idéntico (prueba con los identificadores fijados
literalmente en `tests/test_m2c_preprocess.py`).

* `normalization="per_crop"`: `(x − media) / max(desviación, 0,01)` sobre la entrada ya
  reescalada (incluido el relleno).
* `edges="sobel"` (solo gris): añade Sobel‑x y Sobel‑y 3×3 del canal normalizado, ÷ 4
  (3 canales).
* La tubería se divide en `unit_input` (recorte → cuadrado → tamaño → [0, 1]) y
  `finish_input` (normalización y bordes); `classifier_input = finish_input(unit_input(·))`.
  Los aumentos de entrenamiento se aplican entre ambas etapas y terminan con la **misma**
  `finish_input` que la aplicación (prueba de paridad).
* `ai/cnn_classifier.py`: el cargador reconstruye la especificación **declarada** por el
  modelo (`spec_for_metadata`, campos conocidos + huella recalculada idéntica) en lugar de
  suponer la por defecto. Las demás comprobaciones (esquema, clases, forma de entrada,
  SHA‑256, umbrales, autoverificación numérica) no cambian; una declaración incoherente se
  rechaza igual que antes.

### 13.2 Caché de recortes y aumentos desde la caché

`training/crop_cache.py` construye una vez (≈ 6 s) las muestras del perfil en **solo
lectura** y guarda por muestra el recorte exacto (margen 0,12) y un contexto con margen
0,30, en `models/_cache_recortes/<huella>/` (ignorado por git; contiene píxeles del
dataset: nunca se publica). La huella cubre registros efectivos, tamaño/fecha de cada
original, sidecar de visión, perfil y el código de recorte; si algo cambia se reconstruye.
`training.augment.augment_cached` hace las cuentas en coordenadas de la imagen completa, así
que con los aumentos base es **idéntico** a `augment_sample` de M2 (0 de 8 660 recortes
de prueba salen del contexto con los datos reales).

### 13.3 Ejecutor y reproducción

`training/variants.py` (definiciones y regla de selección, lógica pura),
`training/experiment.py` (una variante a la vez, cada pliegue de cada red guardado en
`models/_reanudacion/m2c/<clave>/` al terminar; repetir el mismo comando reanuda; Keras se
libera entre pliegues) y `training/m2c_report.py` (informe).

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\m2c_variantes.py cache --dataset-root C:\RobotInteligente4WD\dataset
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\m2c_variantes.py run V0 --dataset-root C:\RobotInteligente4WD\dataset
#   … run V1, run V2, run V3, run V4 (en este orden: V3 depende de V1/V2 y V4 de V3)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\m2c_variantes.py informe --exportar --dataset-root C:\RobotInteligente4WD\dataset
# Pruebas: sin TensorFlow (tests.test_m2c_preprocess, tests.test_m2c_training) y con él
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe -m unittest tests.train.test_m2c_experiment
```

### 13.4 Resultados (offline con fotos reales, fuera de pliegue)

Informe completo: `evidencias/fase05c_M2/m2c-variantes-20261130/informe.md`. Mismas 433
muestras que la base (`data_digest` idéntico). **V0 reproduce la base exactamente** (mismas
exactitudes por sesión y mismas mejores épocas): el arnés de la caché es fiel.

| | macro (5 sesiones) | global | cajas `percepcion` (s01–02) | parámetros |
|---|---|---|---|---|
| V0 control | 52,5 % | 55,0 % | 41,2 % | 23 892 |
| V1 normalización por recorte | 62,3 % | 63,7 % | 58,3 % | 23 892 |
| V2 V1 + Sobel | 63,7 % | 65,6 % | 61,5 % | 24 180 |
| **V3 V2 + aumentos fuertes (elegida)** | **67,7 %** | **70,7 %** | **65,2 %** | 24 180 |
| V4 V3 × 3 semillas | 63,0 % | 66,7 % | 64,7 % | 72 540 |

* Elegida por la regla pre-registrada: **V3**. V4 queda −4,7 puntos frente a V3: no se
  adopta (resultado offline).
* **Cautela:** la misma configuración de V3 con semillas 142/242 da 58,3 % y 60,6 % macro.
  La mejora V0 → V1/V2/V3 (≈ +10–15 puntos) supera ese ruido; las diferencias entre V1, V2
  y V3 no. Elegir entre variantes con 5 sesiones es optimista; la cifra honesta exige el
  modo `final`.
* Con los umbrales de la regla de M2 (confianza 0,77 · margen 0,50): 8 falsas
  confirmaciones (1,85 %), recobrado de formas 24,3 % (base 18,8 %); consenso 3/5
  simulado: 0 confirmaciones erróneas y 17,6 % de confirmaciones correctas (base 12,8 %).
  El cubo sigue siendo débil con umbrales (recobrado 8,7 %); la confusión cilindro → cubo
  es la principal (38/119 con argmax).
* Por brillo, el rango 60–99 pasa de 46,5 % a 72,8 %.
* Modelo exportado **exploratorio, no versionado**:
  `models/cnn-inicial_rojo-explo-m2c-V3-20261130-2214/` (+ `models/current/` del worktree
  M2c), preprocesado `pp1-dd49e3fbc374f437` (gris + normalización por recorte + Sobel, 64×64×3).
  Paridad Keras ↔ app: ONNX 3,6e‑7, NumPy 1,8e‑7. Inferencia en la app: mediana 1,6 ms,
  p95 1,8 ms por recorte. Para usarlo en la aplicación principal hay que copiar esa carpeta
  a `models/current/` del checkout que se ejecute y copiar a mano el fragmento del informe
  (§6) a `autonomy.local.json → classifier`.

## 14. M2d: CNN de forma **y color** desde cero (01/12/2026)

Rama `feat/fase-05d-forma-color` (base M2c `b7f1fb1`). **Estado: implementado y probado
con fixtures SINTÉTICOS. Sin corrida con el dataset real todavía (fase 2, a la espera de
autorización explícita del usuario). No validado físicamente.**

La regla de destino **no cambia**: el destino se decide **por forma**. El color de la CNN
es información añadida («cubo rojo») y una segunda opinión frente a HSV; no sustituye al
detector HSV ni a sus rangos calibrados.

### 14.1 Entrada de 6 canales (`ai/preprocess.py`)

`PreprocessSpec(channels="rgb", normalization="per_crop", edges="sobel",
color_stream="rgb_unit")` → `pp1-8394c7980a18f567`, entrada 64×64×6:

| canales | contenido | por qué |
|---|---|---|
| 0–2 | RGB en [0, 1] **sin** normalizar por recorte | la normalización por recorte borra el color absoluto; la cabeza de color lo necesita |
| 3–5 | la rama de V3 sobre la luminancia BT.601 del mismo RGB: luminancia normalizada por recorte + Sobel‑x + Sobel‑y | la mejor rama de forma de M2c, **mismo código** (`finish_input(luminance(rgb), spec.shape_branch_spec)`) |

`color_stream` es un campo **añadido** con valor por defecto `"none"`: las huellas de
preprocesado anteriores (M2 `pp1-84a1f482e539610b`, V3 `pp1-dd49e3fbc374f437`) no cambian
y los modelos de solo forma cargan igual.

### 14.2 Red y pérdida (`training/fc_model.py`)

Tronco de M2: 3 × (Conv 3×3 + BatchNorm (momentum 0,9) + ReLU + MaxPool) → GAP → Dropout;
dos cabezas densas: **forma** (4 clases) y **color** (rojo, verde, azul). **24 807
parámetros** (≤ 100 000), sin pesos preentrenados.

Pérdida = CE(forma) + λ·CE(color), λ = 1 (`--lambda-color`). Keras 3 no admite
`class_weight` con varias salidas, así que los pesos de clase de **ambas** cabezas se
pasan como pesos por muestra (frecuencia inversa, media 1). En la cabeza de color los
`no_objetivo` llevan **peso 0** (enmascarados): no tienen color de figura y no deben
enseñar a la cabeza de color. Prueba: con un lote solo de negativos, los pesos de
`color_dense` no cambian en absoluto (`tests/train/test_m2d_training.py`).

### 14.3 Aumentos sin tono (`training/augment.py`)

Los fuertes de V3 (`FC_PARAMS == STRONG_PARAMS`) aplicados al RGB **antes** de calcular la
rama de forma: geometría idéntica en los tres canales; brillo, gamma y contraste con el
**mismo** factor y la **misma** media global en R, G y B; ruido con un único campo
compartido. Nada de tono, saturación, balance de blancos ni jitter por canal
(`check_no_hue` rechaza esas claves). Propiedad comprobada: el aumento **conmuta con
cualquier permutación de canales** y una imagen gris sigue gris.

### 14.4 Decisión compuesta (`ai/cnn_classifier.py`)

1. Forma: umbrales de forma (regla de M2). Si se rechaza → `desconocido`; si es
   `no_objetivo` → sin color.
2. Color: umbrales de color propios (`color_thresholds`). Si la forma es una figura pero el
   color no supera sus umbrales → **`desconocido`** (no se confirma «cubo ?»).
3. **Confianza compuesta = producto** P(forma)·P(color). Justificación: es la probabilidad
   conjunta estimada de «forma Y color», siempre ≤ mínimo de las dos, y penaliza que ambas
   sean dudosas a la vez (0,8 y 0,8 → 0,64; el mínimo diría 0,8). El margen compuesto es el
   mínimo de los dos márgenes. La aceptación la deciden los umbrales por cabeza; el
   producto es la confianza que se informa.

Los metadatos del modelo declaran `color_classes`, `compound_confidence: "producto"`,
`color_thresholds` y `self_check.color_probs`; la carga rechaza metadatos incoherentes y
comprueba la autoverificación de **las dos** cabezas.

### 14.5 Umbrales por cabeza

* Forma: la regla de M2 (§6) sobre las predicciones fuera de pliegue: máximo recobrado con
  tasa de falsas confirmaciones ≤ 2 %; empates ⇒ umbrales más altos.
* Color, con la forma ya fijada: máximo **recobrado compuesto** con **falsas confirmaciones
  compuestas** ≤ 2 %. Una confirmación compuesta es falsa si un negativo se acepta como
  figura, si la forma es otra **o si solo el color es otro** («cubo verde» confirmado como
  «cubo rojo» cuenta como error).

### 14.6 Segunda opinión HSV y veto (`ai/color_check.py`)

* Fracción de píxeles del **recorte** en cada color usando los **rangos HSV calibrados de
  la configuración de visión activa** (`hsv` + `interval_meta`, con la transformación
  `digital` del perfil). Sin rangos fijos en el código y sin reescribir el detector.
* Opinión HSV = color dominante si su fracción ≥ 0,10 y la segunda < 0,5 × la primera; si
  no, «sin opinión».
* **Veto** si el color de la CNN **o** el de HSV tiene el veto activo y no coinciden (o HSV
  no tiene opinión). Por defecto: **rojo sí, verde y azul no** (sus rangos aún no están
  calibrados con el montaje definitivo). Configurable en `autonomy.local.json →
  classifier.color_veto` (`{"rojo": true, "verde": false, "azul": false}`); la clave es
  opcional: los archivos anteriores cargan con el valor por defecto y la aplicación nunca
  los escribe.
* Un fotograma vetado **no vota** y, si el seguimiento estaba confirmado, pasa a
  `incierta`: no hay confirmación.
* El acuerdo CNN–HSV se cuenta **siempre** por color (también con el veto desactivado):
  `CNNShapeProvider.agreement_summary()` y la tabla del informe.
* Si la configuración de visión no está disponible, se usa el color del detector y se
  registra el evento.

### 14.7 Consenso 3/5 con color (`ai/shape_consensus.py`)

Se reutiliza el mismo consenso; el voto pasa a ser el par (forma, color). Un cambio de
color es un desacuerdo («cubo rojo, cubo azul, cubo rojo, cubo azul» no confirma). Con
modelos de solo forma el color es `None` y el comportamiento es idéntico al de M2.

### 14.8 Contratos (excepción mínima autorizada)

`app/contracts.py` sigue en v1 (`CONTRACT_VERSION = 1`). Solo se añaden, al final y con
`None` por defecto: `ModelIdentity.color_classes` y `ShapeClassification.color`
(validados: solo con una forma de figura y con un modelo que declare ese color). Propiedad
`compound_label`. `TrackShape` no cambia. Pruebas: `tests/test_m2d_contracts.py`.

### 14.9 Interfaz

Pestaña Automático: con un modelo de forma y color el objetivo muestra, por ejemplo,
«cubo rojo (CNN, exploratorio) · HSV: rojo (coincide)» o «… · HSV: verde (desacuerdo,
veto)». Sin porcentajes inventados. Sin modelo: «Sin modelo CNN», como antes.

### 14.10 Validación y protocolo (fase 2)

* **No** se usa dejar-una-sesión-fuera para color: cada sesión tiene un solo color, así que
  validar en una sesión no vista confundiría color con sesión y luz.
* Si `metadata/split_sessions.json` tiene `training_ready: true` **y** modo `bloques` (M0d)
  → protocolo `bloques_m0d`: entrenamiento/validación/prueba, con la prueba evaluada **una
  sola vez** (registro de usos). *El formato «bloques» de M0d aún no existe en ninguna
  rama; el lector es provisional y tolerante* (`training/fc_data.read_block_split`).
* Si no → `cv_bloques_exploratoria`: 5 pliegues por bloques de 8 fotos consecutivas por
  (sesión, forma, color), ordenadas por `captured_utc`; las ráfagas (≤ 3 s) y los
  duplicados exactos (mismo SHA‑256) quedan en el mismo bloque/pliegue; 2 fotos a cada lado
  de un bloque de validación se **purgan** del entrenamiento de ese pliegue. **EXPLORATORIO,
  sin prueba independiente** (misma luz y mismas figuras).
* `sesion_10` (colores mezclados) queda **reservada** como prueba independiente y no se usa
  (`--reservar-sesion`).
* Pliegues reanudables (`models/_reanudacion/m2d/`, uno guardado a la vez); vigilancia de
  memoria (`training/resources.py`): aborta con código 4 si el proceso supera 2 GB o si
  quedan < 350 MB libres; repetir el MISMO comando reanuda. Lotes de 16.

### 14.11 Informe (`training/fc_report.py`)

Métricas separadas de forma, color y compuestas; matrices de confusión de forma y de
color; recobrado y falsas confirmaciones de las 9 combinaciones + `no_objetivo`, con
intervalo de Wilson al 95 % y n explícito; acuerdo CNN–HSV por color y compuesta con veto;
consenso 3/5 simulado; variabilidad entre semillas (`--semillas 42 142 242`); paridad de
exportación; predicciones fuera de pliegue en CSV. Una corrida sintética se rotula como
tal en el informe.

### 14.12 Exportación

ONNX con dos salidas (`probs`, `color_probs`) para `cv2.dnn`, con alternativa NumPy
(`weights.npz`). Objetivo de paridad Keras ↔ aplicación ≤ 1e‑6 (se informa); la carga
tolera 1e‑3, como en M2. Modelos exploratorios **no versionados** (`models/*-explo-*/`).

### 14.13 Comandos

```powershell
# Fixture sintético de pruebas (ya versionado en tests/fixtures/cnn_forma_color_fixture/)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\make_fc_fixture.py
# Pruebas de entrenamiento (TensorFlow)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe -m unittest tests.train.test_m2d_training
# Fase 2 (solo con autorización del usuario para leer el dataset)
C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\train_cnn.py --modo forma_color --dataset-root C:\RobotInteligente4WD\dataset --semillas 42 142 242
```

Para usar un modelo exportado en la aplicación: copiar su carpeta a `models/current/` y
copiar a mano el fragmento del informe (incluido `color_veto`) a
`autonomy.local.json → classifier`.

### 14.14 Resultados

Por ahora solo sintéticos (ver `evidencias/fase05d_M2/README.md`). Ninguna cifra de esta
sección describe el rendimiento con fotos reales.

**Fase 2 (03/12/2026): resultados con el dataset real** en `docs/CNN_FORMA_COLOR.md`
(evidencias en `evidencias/fase05d/`). Resumen [prueba reservada, sesión 10, modelo de
evaluación, semilla 42]: forma 55/164 = 33,5 % [26,8–41,1], color 106/106 = 100 %
[96,5–100], compuesta a umbrales 5 correctas y 5 falsas confirmaciones (3,0 %) de 164.
El modelo que carga la aplicación (`models/current` = `m2d-20261203-final-forma-color`) es
el **modelo final, sin datos retenidos**: esas métricas pertenecen al modelo de evaluación.
