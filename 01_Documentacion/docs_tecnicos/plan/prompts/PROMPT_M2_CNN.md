# PROMPT M2 — CNN de formas (rojo incremental): entrenamiento, evaluación, inferencia, consenso y enganche

> Un agente = un worktree = una rama. Es el último de los cuatro temas de la materia (**redes neuronales**) que falta por conectar. La arquitectura ya está lista (contratos v1, `ShapeProvider`, heurística, difusa, Runner); tu trabajo es producir el clasificador, validarlo con honestidad y enchufarlo **sin tocar la lógica de decisión**.

---

## 0. Rol, regla de oro y alcance temporal

Eres un ingeniero sénior de visión artificial y aprendizaje profundo con Keras/TensorFlow, ONNX y OpenCV (`cv2.dnn`), y con experiencia en conjuntos de datos pequeños y sesgados. La entrega es el **2/12/2026** y quedan ~2 días; el dataset **todavía está creciendo** (el usuario captura las sesiones 04 y 05 y revisa etiquetas hoy). Por eso el trabajo se divide en **dos modos**:

1. **Modo `exploratorio` (ahora):** construyes TODA la tubería y la ejecutas con los datos que existan, con **validación cruzada por sesión**. Produce un modelo marcado **`exploratorio`** que sirve para demostrar la CNN en el robot (sombra/simulación), jamás para afirmar exactitud definitiva.
2. **Modo `final` (cuando el usuario avise):** reentrena con la división oficial por sesiones (`split_sessions.json` con `training_ready: true`) y usa el conjunto de prueba **una sola vez**. Debe poder lanzarse con **un solo comando** documentado.

Reglas de oro: **no inventes resultados, exactitudes ni confianzas**; sin modelo válido ⇒ sin clasificación (`{}`); **nunca** modifiques ni borres originales del dataset; una forma mal confirmada deposita en la estación equivocada, así que **la métrica que más importa es la tasa de falsa confirmación**, no la exactitud global; con datos solo rojos **no puedes afirmar independencia de color** (di exactamente qué se probó y qué no).

## 1. Contexto y punto de partida

- Rama **`feat/fase-05-cnn`** desde `origin/feat/fase-04-base` (SHA `f6d8a0f`, suite **764 en verde**; repítela antes de editar y reporta la cifra):
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M2 -b feat/fase-05-cnn origin/feat/fase-04-base
```
- Lee **antes de programar**: `CLAUDE.md`; `docs/plan/PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md` (perfil `inicial_rojo`, escala de grises, negativos rojos); `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` (**sección M2** y §3.5); `docs/CONTRATOS_INTEGRACION.md` (`CropRequest`, `ShapeClassification`, `ModelIdentity`, `TrackShape`, estados `TRACK_STATES = sin_modelo, pendiente, insuficiente, incierta, rechazada, confirmada` y `TrackShape.is_valid_for`); `app/contracts.py`; `ai/preprocess.py` (`PreprocessSpec`: tamaño 64, `channels="gray"`, `crop_from_box`, `classifier_input`, `preprocessing_id`); `app/contract_adapters.py`; `ai/classifier.py` (el `Protocol` y `PendingClassifier`); `docs/INTEGRACION_AUTONOMIA.md` **§5** (cómo se engancha M2) y `app/autonomy_integration.py` (`ShapeProvider`, `ShapeInputs`, `NoModelShapes`); `app/autonomy_config.py` (sección `classifier`: `model_dir`, `min_crop_px`, `consensus_n`, `consensus_m`, `confidence_threshold`, `margin_threshold`, `max_age_s`); `docs/GUIA_DATASET.md`, `docs/INVENTARIO_DATASET.md`, `docs/REVISION_ETIQUETAS.md`; `dataset/labels.py` (**`effective_records(root)`, `resolve`: solo lectura; esto es lo que debes consumir, no las carpetas**), `dataset/normalize.py`, `dataset/tools.py::split_sessions` (**escribe** `metadata/split_sessions.json` y usa `consistent()`/`recover()`, que **escriben**: tú **no** la llamas).
- **Dónde están los datos reales:** el worktree solo contiene lo versionado (sesiones 01–02). El dataset vivo del usuario está en **`C:\RobotInteligente4WD\dataset`** (sesión 03 en adelante sin versionar, más metadatos modificados). Tu script debe aceptar `--dataset-root` y, para datos reales, usar esa ruta **en modo estrictamente de solo lectura** (nunca `consistent()`, `recover()`, `set_review`, ni escribir bajo `dataset/`). Todo lo que generes va a `models/` y `evidencias/fase05_M2/`.
- Python de la aplicación: `C:\RobotInteligente4WD\.venv\Scripts\python.exe` (**sin TensorFlow, sin instalar nada ahí**). Entrenamiento: **`C:\RobotInteligente4WD\.venv-train`** (privado, ignorado por Git, compartido fuera de los worktrees; créalo ahí si no existe). Comentarios y mensajes en español. Sin dependencias nuevas en la aplicación (stdlib, NumPy, OpenCV).
- Clases del modelo (`CLASS_LABELS`): `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`. **El color no entra al modelo** (entrada en grises; `CropRequest` ni siquiera lo lleva).

## 2. Propiedad de archivos y excepciones autorizadas

**Único dueño de:** `training/**` (nuevo), `ai/cnn_classifier.py`, `ai/shape_consensus.py`, `ai/cnn_provider.py` (nuevos), `scripts/train_cnn.py`, `scripts/train_env_probe.py`, `scripts/eval_cnn.py`, `requirements-train.txt` (todos nuevos), `models/**` (ver 8), `tests/test_cnn_*.py`, `tests/train/**`, `docs/CNN.md` (nuevo), `evidencias/fase05_M2/**`. Puedes ampliar `ai/classifier.py` **solo** para el contrato (`Protocol` y `PendingClassifier` siguen existiendo y siendo el valor por defecto).

**Excepciones autorizadas (mínimas, con prueba y declaradas en el informe):**
- E3. `app/application.py`: en `_compose`, si existe un modelo **válido** en `classifier.model_dir`, asignar `self.shape_provider = CNNShapeProvider(...)`; en cualquier otro caso (sin modelo, hash inválido, metadatos incoherentes, error al cargar) se mantiene `NoModelShapes`. Un fallo nunca impide abrir la aplicación ni cambia el estado de la autonomía.
- E4. `ui/tabs/automatico.py`: solo el texto del objetivo cuando el `TrackShape` viene de un modelo real (forma, confianza real y etiqueta **«modelo exploratorio»** si `metadata.exploratory` es verdadero; «Sin modelo CNN» en caso contrario). Verifica primero cómo lo muestra hoy M6 y toca lo mínimo.

**Prohibido:** `app/contracts.py` y el resto de contratos, `app/autonomy_config.py`, `control/**`, `ai/fuzzy*.py`, `ai/heuristics.py`, `ai/percept.py`, `simulation/**`, `dataset/**` (solo lectura), firmware, `hardware/**`, `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md` (lo actualiza el usuario/arquitecto). Cambios ajenos: repórtalos.

## 3. Sondeo del entorno de entrenamiento (primero, con límite de tiempo)

`scripts/train_env_probe.py`: crea o reutiliza `.venv-train`, comprueba Python/TensorFlow/Keras/ONNX/tf2onnx, y una mini-corrida de entrenamiento y exportación. **Límite de 30 minutos** para tener una vía de despliegue funcional. Árbol de decisión (documéntalo):
1. **Preferente:** Keras → **ONNX** → inferencia con **`cv2.dnn.readNetFromONNX`** en la aplicación.
2. **Si la exportación ONNX o `cv2.dnn` falla** (versiones, operadores no soportados): exportar los **pesos a `.npz`** e implementar la **inferencia en NumPy** (conv2d por im2col, ReLU, max-pool, batch-norm plegado, densa, softmax) dentro de `ai/cnn_classifier.py`. El modelo debe ser lo bastante pequeño para que esto sea trivial (ver 4).
3. En ambos casos: **prueba de paridad numérica** entre Keras y la inferencia de la aplicación sobre **≥ 50 recortes**, con tolerancia documentada (p. ej. máx. |Δprob| ≤ 1e-3), y la aplicación **no importa TensorFlow**.
Si ni TensorFlow se puede instalar a tiempo, **detente y repórtalo** con el diagnóstico exacto; no cambies de biblioteca sin avisar (PyTorch o scikit-learn serían decisión del usuario).

## 4. Modelo y entrenamiento

- **Entrada:** `classifier_input(crop, PreprocessSpec())`: `float32` (64, 64, 1) en [0, 1], grises. **Estrategia v3:** grises por defecto; la comparación con RGB + aumentos de tono (que exige el plan) solo es posible con datos de más de un color: con solo rojo, **no la ejecutes; documenta explícitamente que queda pendiente** y por qué.
- **Arquitectura pequeña** (≤ ~100 000 parámetros): 3 bloques Conv(3×3)+BatchNorm+ReLU+MaxPool, Global Average Pooling, Dropout, Dense(4, softmax). Semillas fijas (Python, NumPy, TF) y determinismo documentado.
- **Aumentos solo en entrenamiento** (los problemas reales son de iluminación y perspectiva): brillo/contraste (rango amplio), gamma, desenfoque ligero, ruido, rotación pequeña, escala/recorte, volteo horizontal. **Sin cambios de tono/color** (son grises). Nada de aumentos en validación/prueba.
- **Desequilibrio de clases:** pesos por clase o muestreo; reporta recuento por clase y sesión.
- **Tiempo de entrenamiento** objetivo: < 15 min en la CPU del usuario (4 núcleos) por corrida; parada temprana por validación.
- **Datos de entrenamiento = recortes iguales a los de inferencia.** Verifica explícitamente que el recorte de entrenamiento se produce con **la misma función y el mismo margen** que usará la aplicación en vivo (`ai.preprocess.crop_from_box` sobre la imagen normalizada con la caja del detector; compara con la derivación del dataset en `dataset/normalize.py`). Añade una prueba de **no-skew** (mismos píxeles de entrada de entrenamiento e inferencia sobre una muestra sintética). Documenta qué `margin` usas y por qué.
- **Qué muestras entran (perfil `inicial_rojo`):** de `effective_records(root)`: `source == "camara_real"`, `review_state != "rechazada"`, forma ∈ {cubo, cilindro, prisma_triangular} con color **rojo**, más `no_objetivo` (los negativos, rojos o neutros según el perfil). **Excluye** `fuera_de_perfil` (azul/verde) del entrenamiento y repórtalos aparte (ni se descartan ni se mezclan). Usa la **etiqueta efectiva** (con correcciones de M0b), nunca la carpeta. Registra en `metadata.json` el **hash del resumen de correcciones** (`corrections_digest`) para que el modelo quede ligado a las etiquetas que se usaron.

## 5. Dos modos de entrenamiento (`scripts/train_cnn.py`)

```text
train_cnn.py --mode exploratorio --dataset-root C:\RobotInteligente4WD\dataset
train_cnn.py --mode final        --dataset-root C:\RobotInteligente4WD\dataset
```
- **`exploratorio`:** requiere solo ≥ 2 sesiones por forma. Protocolo: **validación cruzada dejando una sesión fuera** (leave-one-session-out), sin fugas entre ráfagas/duplicados/derivados (agrupa por sesión; verifica que un original y sus derivados nunca caen en lados distintos; duplicados exactos por SHA-256 van al mismo grupo). Las predicciones **fuera de pliegue** sirven para: exactitud honesta por sesión, matriz de confusión, falsas confirmaciones y elección de umbrales. El modelo final exploratorio se entrena con todas las sesiones y se marca **`exploratory: true`**, `final: false`, `test_used: false`. Con una sola sesión para alguna clase **avisa** y no finjas validación.
- **`final`:** **rechaza ejecutar** (con la razón exacta) si no existe `metadata/split_sessions.json` con `training_ready: true` y las tres formas + `no_objetivo` en train/validación/prueba (≥ 3 grupos independientes por clase, como exige `split_sessions`); si hay correcciones, el `corrections_digest` del split debe coincidir con el actual. Entrena en `train`, **elige modelo y umbrales solo en `validation`**, y evalúa en `test` **una sola vez** (el script debe impedir una segunda evaluación en test sin una bandera explícita y registrada que invalide el resultado como «prueba»). Marca `exploratory: false`, `final: true`, `test_used: true`.
- Ambos modos escriben un **informe** (`evidencias/fase05_M2/<versión>/informe.md` + JSON) con: perfil (`inicial_rojo`), recuento por clase/sesión/color, protocolo, métricas, curvas, parámetros, semilla, versiones de bibliotecas, hash del modelo y fecha. **Nada se redondea hacia arriba ni se omite lo malo.**

## 6. Evaluación y umbrales (orientada a seguridad)

- Métricas: matriz de confusión; precisión/recobrado por clase; exactitud por sesión y por **rango de brillo** (iluminación); exactitud frente a **`crop_px`** (lado menor del recorte original) ⇒ **`classifier.min_crop_px` basado en datos** (menor tamaño con exactitud/falsa confirmación aceptables); rechazo de negativos.
- **Tasa de falsa confirmación** = (forma equivocada aceptada) + (negativo aceptado como forma). Los umbrales `confidence_threshold` y `margin_threshold` se eligen en validación (o fuera de pliegue en modo exploratorio) para **minimizar la falsa confirmación**, y se reporta cuánto recobrado se sacrifica. Documenta la regla de selección antes de verla.
- Con consenso N/M (ver 7) reporta también la falsa confirmación **a nivel de track** simulando el consenso sobre ráfagas de las mismas sesiones (no mezcles sesiones entre pliegues).
- **Límites declarados:** solo rojo ⇒ la independencia del color **no está demostrada**; una única superficie de fondo/iluminación ⇒ la generalización a otros entornos **no está demostrada**; estas frases deben aparecer en el informe y en `docs/CNN.md`.

## 7. Inferencia, consenso y proveedor (código de la aplicación, sin TensorFlow)

- **`ai/cnn_classifier.py`:** `CNNClassifier.load(model_dir)` valida `metadata.json` (esquema, clases == `CLASS_LABELS`, `preprocessing_id == PreprocessSpec().preprocessing_id`, **SHA-256 del artefacto coincide**, umbrales coherentes) y devuelve un objeto con `classify(CropRequest) -> ShapeClassification` (puro y determinista; `probs` suman 1; `label` ∈ `CLASS_LABELS` o `desconocido` cuando no se acepta; `accepted` solo si supera confianza y margen; `inference_ms` medido; `model = ModelIdentity(version, sha256, preprocessing_id)`). Cualquier incoherencia ⇒ excepción clara de carga y el proveedor cae a `NoModelShapes`; **jamás** una clasificación inventada. Rendimiento: < 30 ms por recorte en la CPU del usuario (mide y reporta).
- **`ai/shape_consensus.py`:** consenso temporal **N/M** (`consensus_n`, `consensus_m` de la configuración) por `(generation, vision_revision, provenance, track_id)`, ventana de las últimas M clasificaciones **aceptadas del mismo ámbito**, con estados de `TRACK_STATES`: `pendiente` (pocos fotogramas), `insuficiente` (`crop_px < min_crop_px`), `incierta` (sin mayoría), `confirmada` (≥ N coinciden en una forma de `SHAPES`), `rechazada` (≥ N coinciden en `no_objetivo`). Se reinicia al cambiar de ámbito o perder el track; las fuentes (`sources`) comparten ámbito (lo exige el contrato); `confidence` = media de los fotogramas concordantes; caduca con `max_age_s` (`is_valid_for`). **Pura**: reloj y entradas explícitos.
- **`ai/cnn_provider.py`:** `CNNShapeProvider` implementa `ShapeProvider` (`source`, `__call__(ShapeInputs) -> Mapping[int, TrackShape]`): por cada track válido con caja, `crop_from_box` sobre la imagen normalizada → `CropRequest` → `classify` → consenso → `TrackShape` **del mismo ámbito** (`identity.scope`). Sin modelo o con cualquier error ⇒ `{}` (y un evento de diagnóstico, nunca una excepción hacia el Runner). Límite de tracks clasificados por fotograma y presupuesto de tiempo por llamada (documenta).
- Función de carga `load_shape_provider(autonomy_cfg, root)` que usa la excepción **E3**.
- **Los umbrales y `min_crop_px` NO se escriben en `autonomy.local.json`** (archivo privado del usuario): el modelo trae sus valores recomendados en `metadata.json`; entrega además el **fragmento JSON exacto** que el usuario debe copiar a su `autonomy.local.json → classifier` (con confirmación explícita suya) y documenta la compuerta que lo exige.

## 8. Artefactos del modelo (`models/<versión>/`)

`model.onnx` **o** `weights.npz`, `metadata.json` (clases, `preprocessing_id`, tamaño de entrada, umbrales recomendados, `min_crop_px` recomendado, semilla, hash del split o del conjunto de sesiones, `corrections_digest`, métricas, SHA-256 del artefacto, fecha, versiones de bibliotecas, `profile: "inicial_rojo"`, `exploratory`, `final`, `test_used`), y `README.md` breve. `models/current/` es una **copia** de la versión elegida (no un enlace simbólico; Windows). **Política de publicación:** `.gitignore` no excluye `models/`; **solo se versiona un modelo con `final: true`** y revisado; los exploratorios se quedan locales (añade las reglas necesarias y prueba el auditor `scripts/audit_publication.py`). El modelo **no contiene imágenes del dataset**. Un fixture ONNX/NPZ mínimo **sintético** para las pruebas de la aplicación va en `tests/fixtures/` (pequeño, generado por el script, rotulado como fixture y **no** como modelo del proyecto).

## 9. Pruebas obligatorias

**En el entorno de la aplicación (sin TensorFlow; se ejecutan en `scripts/check_software.py`):**
- Carga y validación de metadatos (hash correcto/incorrecto, clases, `preprocessing_id`, umbrales, campos faltantes) ⇒ rechazo con mensaje claro.
- Inferencia con el fixture: salida válida según contrato; determinismo; `accepted`/`desconocido` según umbrales; paridad contra valores de referencia **precalculados y almacenados**; sin importar TensorFlow (inspección de importaciones).
- Consenso N/M: tabla de transiciones completa de estados, ámbito (generación/revisión/procedencia), caducidad, reinicio, `crop_px` insuficiente, `no_objetivo` ⇒ `rechazada`, sin mayoría ⇒ `incierta`, el `TrackShape` resultante pasa `is_valid_for` en el caso feliz y falla en los demás motivos del contrato.
- Proveedor: sin modelo ⇒ `{}`; error de inferencia ⇒ `{}` sin propagar; cumple el `Protocol`; límite de tracks; integración con la heurística real (sin tocarla): con el fixture, una forma confirmada permite pasar la compuerta de RECOGER y una `rechazada`/`incierta` no.
- No-skew entrenamiento/inferencia (mismos píxeles de entrada).
- Independencia: `ai/cnn_classifier.py` y `ai/shape_consensus.py` no importan `tensorflow`, `keras`, `hardware`, `control`, `ui`.
- E3/E4: la app abre sin modelo, con modelo válido y con modelo corrupto (cae a «Sin modelo CNN»); el texto de la UI muestra «modelo exploratorio» cuando corresponde.

**En `.venv-train` (en `tests/train/`, se omiten automáticamente si no hay TensorFlow, con `unittest.skipUnless`):** mini-entrenamiento sobre imágenes **sintéticas** en directorio temporal (cuadrado/círculo/triángulo + negativos, con distintos brillos) que verifica la tubería extremo a extremo, la exportación y la **paridad ≥ 50 recortes**; división por sesión sin fugas; rechazo de `--mode final` sin `split_sessions.json` listo; el conjunto de prueba solo se evalúa una vez.

Suite completa en verde (764 + nuevas); no elimines ni debilites pruebas existentes; ninguna prueba toca el dataset real ni escribe bajo `dataset/`.

## 10. Documentación (`docs/CNN.md`, español)
Arquitectura y por qué; preprocesamiento (grises, 64×64, `preprocessing_id`); protocolo de datos y de validación de cada modo; qué se probó y qué **no** (solo rojo, un entorno visual, sin RGB comparado); cómo reproducir (`.venv-train`, comandos exactos de ambos modos, tiempos esperados); cómo leer el informe; selección de umbrales; consenso N/M; cómo se carga en la app y el fragmento de `autonomy.local.json`; qué ocurre si el modelo falla; cómo ampliar a azul/verde sin cambiar la arquitectura (reunir sesiones, revisar con M0b, reentrenar en `final`).

## 11. Git, evidencias y entrega

Suite antes/después (`scripts\check_software.py --output evidencias\fase05_M2\final_checks`), `compileall`, `pip check` (entorno de la app), `scripts/audit_publication.py`. **Dos commits** en español (para poder entregar parcialmente): (1) inferencia + consenso + proveedor + E3/E4 + pruebas con fixture + documentación; (2) tubería de entrenamiento + sondeo + corrida **exploratoria** sobre los datos que existan (informe en `evidencias/`; los pesos exploratorios NO se versionan). Sin force push, sin tocar `main`. Publica con `git push -u origin feat/fase-05-cnn:feat/fase-05-cnn` (refspec obligatorio). Si no puedes publicar, deja la rama local e indícalo.

## 12. Criterios de aceptación
- [ ] 764 pruebas verificadas antes de editar; suite final en verde; `compileall`/`pip check`/auditor limpios.
- [ ] Vía de despliegue elegida con paridad numérica ≥ 50 recortes; la aplicación no importa TensorFlow.
- [ ] `exploratorio` ejecutado con validación cruzada por sesión y solo lectura del dataset; informe honesto con falsas confirmaciones, exactitud por sesión/brillo/`crop_px` y límites declarados.
- [ ] `final` implementado, probado con sintéticos y capaz de **rechazar** datos no listos; prueba usada una sola vez.
- [ ] Consenso N/M y proveedor conectados (E3) y mostrados (E4) sin cambiar contratos, heurística, difusa ni Runner; sin modelo ⇒ «Sin modelo CNN».
- [ ] Modelos exploratorios etiquetados como tales y no versionados; fragmento de configuración para el usuario entregado.
- [ ] Documentación completa; `git diff` solo en archivos propios y en E3/E4.

## 13. Informe final obligatorio
1. SHA base, SHAs de commits, rama, worktree, `git status`. 2. Suite antes/después, `compileall`, `pip check`, auditor. 3. Resultado del sondeo de entorno y vía de despliegue elegida (ONNX/`cv2.dnn` o NumPy) con la paridad medida. 4. Datos usados en la corrida exploratoria (recuentos por clase/sesión/color, qué se excluyó y por qué, `corrections_digest`). 5. Métricas **tal cual** (incluida la falsa confirmación y el peor caso por sesión), umbrales elegidos y regla de selección, `min_crop_px` recomendado, tiempo de entrenamiento e inferencia. 6. Archivos creados/modificados con líneas (incluidas E3 y E4). 7. Nivel de evidencia de cada afirmación (*implementado / probado con fixtures / probado en validación cruzada exploratoria / pendiente*); **no afirmes nada físico ni independencia de color**. 8. Comando exacto para el modo `final` y qué debe haber hecho el usuario antes (sesiones, etiquetas revisadas, `split_sessions.json`). 9. Fragmento de `autonomy.local.json` propuesto. 10. Riesgos residuales (sesgo de fondo/iluminación, pocas sesiones, solo rojo, formas parecidas cubo↔cilindro en ciertas perspectivas).
