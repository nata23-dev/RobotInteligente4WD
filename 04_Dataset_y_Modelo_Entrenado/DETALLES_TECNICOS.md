# Detalles técnicos del dataset y de la CNN

Todas las cifras salen de los archivos de esta carpeta (`metadata.json`, `metricas.json`,
`dataset/metadata/`). Las fotos, los recortes y los modelos se copiaron sin cambios de la rama
`origin/data/dataset-2026-12-04` (mismos blobs de Git, verificado en M24c).

## Dataset (`dataset/`)

- `images/`: 2 151 fotos originales de la cámara del robot (320 × 240), sesiones `sesion_01`
  a `sesion_13`, tomadas entre el 25/11 y el 03/12/2026 (hora de México).
- `derived/`: 666 recortes guardados al capturar.
- `metadata/manifest.csv`: una fila por foto (forma, color, sesión, hora, cuadro).
- `metadata/label_corrections.jsonl`: correcciones de etiqueta **aditivas** (capa M0b); los
  originales nunca se modifican. 102 fotos tienen la etiqueta corregida.
- `metadata/reviews.json`: revisión de cada foto; 1 834 aceptadas y 317 rechazadas.
- `metadata/split_sessions.json`: división por sesión (hoy marcada como no válida porque las
  etiquetas cambiaron después; el entrenamiento de Colab usó su propia división por bloques).

Conteo con la etiqueta efectiva (manifiesto + correcciones), calculado con
`dataset/labels.py::resolve` sobre una copia:

| forma | rojo | azul | verde | sin color | total | aceptadas |
|---|---|---|---|---|---|---|
| cubo | 253 | 220 | 179 | 0 | 652 | 551 |
| cilindro | 273 | 166 | 173 | 0 | 612 | 532 |
| prisma triangular | 299 | 161 | 190 | 0 | 650 | 550 |
| no objetivo (negativos) | 122 | 49 | 55 | 11 | 237 | 201 |

## Datos de entrenamiento (`datos_entrenamiento_cnn/Data_colab.zip`)

Sin descomprimir. SHA-256 `e6fa22bc…ce045`, el mismo que registra `metricas.json`
(`data_zip_sha256`). Contiene 1 185 recortes PNG: `entrenamiento/` 769, `validacion/` 200,
`externa_s11/` 56 (sesión 11, apartada) y `referencia_s10/` 160 (sesión 10, ya consumida),
más `manifiesto.csv` (recorte ↔ foto original con su SHA-256), `exportacion.json` y el
preprocesamiento compartido (`preproceso_compartido.py`, `colab_runtime.py`).

## Modelo en uso (`modelo_en_uso/`, versión `colab-m11b-final-v1`)

- CNN propia, sin preentrenar: filtros 48-96-192, 212 068 parámetros, 4 salidas
  (`cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`).
- Entrada 64 × 64 × 6: recorte RGB + bordes Sobel, normalizado por recorte, margen 0,12,
  recorte mínimo 24 px.
- Entrenado en Google Colab (semilla 42, capacidad 3, 42 épocas, sin aumentos) con **todos**
  los datos (`no_holdout: true`), incluidas validación y sesión 11. Por eso sus cifras se
  toman del gemelo evaluado.
- La app usa `model.onnx` (con OpenCV, sin TensorFlow); `weights.npz` es la alternativa.
  Paridad con Keras: 5,1·10⁻⁷ (ONNX) y 2,3·10⁻⁷ (NPZ).
- Consenso recomendado: 3 de 5 cuadros. Umbrales guardados: confianza 1,0 y margen 1,0
  (`target_met: false`: no se alcanzó la meta de ≤ 2 % de confirmaciones falsas). La app los
  usa salvo que `autonomy.local.json` defina `classifier.confidence_threshold` y
  `classifier.margin_threshold`.
- La app lo busca en `classifier.model_dir` = `04_Dataset_y_Modelo_Entrenado/modelo_en_uso`,
  ruta relativa a la raíz del repositorio.

## Cómo se evaluó (`modelo_evaluado/`, gemelo con los mismos ajustes)

- Validación por bloques (200 recortes): exactitud **74,5 %** (IC95 % 68,0–80,0), macro-F1
  0,713. Por clase (recall): prisma 97,3 %, cubo 73,1 %, no objetivo 60 %, cilindro 52,3 %.
  La confusión principal: 26 de 65 cilindros se clasificaron como cubo (`matriz.png`).
- Sesión 11 apartada, nunca vista (56 recortes, sin azul ni negativos): **78,6 %**; 10 de los
  22 cilindros salieron como cubo.
- Fotos de días distintos (dejar fuera una sesión completa, LOSO): **55–62 %**. Esta cifra
  **no está** en `metricas.json`; viene de la prueba LOSO de la configuración anterior M2d
  (`01_Documentacion/docs_tecnicos/RELEVO_M2e.md`: media ≈ 55 % sin s07 y 62 % en s11).
- Estado declarado en `metricas.json`: exploratorio, cero validación física.

## Modelos anteriores (`modelos_anteriores/`)

`current_prev_antes_colab` (modelo previo a Colab), `m2d-20261203-*` (forma + color),
`_m2d_fase2` y `_m2e` (resultados LOSO por pliegue). Solo historial; la app no los usa.
`models/colab-m11b-final-v1` de la rama de datos no se copió: es idéntico a `modelo_en_uso`.

## Reentrenar

Con el entorno `.venv-train` (TensorFlow): `scripts/train_cnn.py` y `training/` en
`03_Codigos_Fuente/05_Integracion_del_Sistema/`. Usa la **misma arquitectura** y el mismo
`preprocess.py`; deja el modelo nuevo en una carpeta propia y cambia `classifier.model_dir`
solo después de verificarlo. No se encontró el cuaderno de Colab en el repositorio.
