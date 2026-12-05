# Informe CNN de formas — modo `exploratorio` — `cnn-inicial_rojo-explo-20261130-1938`

Fecha (UTC): 2026-12-01T01:48:15Z · Perfil: `inicial_rojo` · Semilla: 42

> **MODELO EXPLORATORIO.** Sirve para demostrar la CNN en sombra/simulación; **no** es una estimación definitiva de exactitud. Métricas = predicciones **fuera de pliegue** con validación cruzada dejando una sesión fuera (sin conjunto de prueba). `exploratory: true`, `final: false`, `test_used: false`.

- ⚠ Hiperparámetros (momento de BN 0,9, tasa 2e-3, aumentos, épocas) ajustados el 30/11 tras observar el pliegue sin sesion_05 (dos pruebas) y una corrida inválida por el defecto de BN: la estimación fuera de pliegue es algo OPTIMISTA.

## 1. Datos (lectura del dataset, sin escribir)

Raíz: `C:\RobotInteligente4WD\dataset` · `corrections_digest`: `0abec643f162899d40573041b98344a1542161babf468e018f9bab444e7c211b`

| clase | sesion_01 | sesion_02 | sesion_03 | sesion_04 | sesion_05 | total |
|---|---|---|---|---|---|---|
| cubo | 25 | 30 | 10 | 29 | 21 | 115 |
| cilindro | 24 | 30 | 9 | 35 | 21 | 119 |
| prisma_triangular | 0 | 50 | 10 | 34 | 34 | 128 |
| no_objetivo | 0 | 0 | 1 | 37 | 33 | 71 |

Muestras: 433 (de 413 originales). Origen de la caja: {'percepcion': 187, 'percepcion_dominante': 6, 'hsv_ampliado': 240}. Estados de revisión: {'aceptada': 433}. Marcas: {'orientacion_dudosa': 3}.

Excluidos (originales): {'sin_recorte:varios_candidatos_sin_dominante': 13, 'rechazada': 50, 'fuera_de_perfil': 52, 'fuera_de_perfil_sin_recorte:varios_candidatos_sin_dominante': 46, 'sin_recorte:sin_candidato': 1}. Fuera de perfil (azul/verde): 52 originales, 6 con recorte utilizable para el diagnóstico; no entran al entrenamiento ni se borran.

Grupos independientes (sesiones unidas por duplicados exactos): {'sesion_01': 'sesion_01', 'sesion_02': 'sesion_02', 'sesion_03': 'sesion_03', 'sesion_04': 'sesion_04', 'sesion_05': 'sesion_05'} · duplicados exactos: 0
Margen de recorte usado: [0.12]

### 1.1 Hallazgo HSV: desajuste con la aplicación en vivo

**240 de 433 recortes (55 %)** salieron con una máscara de rojo **ampliada** (tono 0–12 y 140–179, S y V ≥ 50), no con el detector de la aplicación. Bajo la luz azulada de las sesiones 03–05 el rojo de las figuras aparece con **tono ≈ 150–165**, fuera del HSV rojo por defecto (170–179 / 0–10): el detector en vivo **no encuentra** esas figuras.

La máscara ampliada se usa **solo para construir el dataset de entrenamiento**; la visión de la aplicación no cambia. Por tanto existe un **desajuste entrenamiento ↔ aplicación en vivo**: en esa iluminación la CNN no recibirá recortes (y los recortes de esas cajas pueden diferir de los del detector real) **hasta que el usuario calibre el HSV rojo** con el montaje definitivo (pendiente físico). Las métricas se desglosan por origen de la caja en §3.

## 2. Protocolo

Validación cruzada dejando un grupo (sesión) fuera: 5 pliegues ['sesion_01', 'sesion_02', 'sesion_03', 'sesion_04', 'sesion_05']. En cada pliegue se entrena con el resto (parada temprana con una validación interna del 15 % por ORIGINAL, estratificada, paciencia 15, máx. 80 épocas, mejores pesos restaurados) y se predice la sesión excluida. Métricas, umbrales y min_crop_px salen SOLO de esas predicciones fuera de pliegue. El modelo exportado se entrena con TODAS las sesiones durante la mediana de las mejores épocas (65) sin validación. Aumentos solo en entrenamiento; pesos por clase inversos a la frecuencia. Sin conjunto de prueba.

## 3. Resultados

Conjunto evaluado: **predicciones fuera de pliegue (todas las sesiones)**

**Sin umbrales (argmax)**

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 51 | 46 | 15 | 3 | 0 |
| **cilindro** | 36 | 64 | 10 | 9 | 0 |
| **prisma_triangular** | 50 | 8 | 68 | 2 | 0 |
| **no_objetivo** | 1 | 9 | 6 | 55 | 0 |

| Métrica | Valor |
|---|---|
| Muestras | 433 |
| Falsas confirmaciones (FC) | 181 |
| · forma equivocada aceptada | 165 |
| · negativo aceptado como forma | 16 |
| Tasa de FC (FC / muestras) | 41.80 % |
| FC / formas aceptadas | 49.73 % |
| Recobrado de formas (aceptadas correctas / formas) | 50.55 % |
| Negativos rechazados como no_objetivo | 55 / 71 |
| Desconocido (no aceptadas) | 0 |

**Con umbrales elegidos** (confianza 0.68, margen 0.5)

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 3 | 2 | 2 | 0 | 108 |
| **cilindro** | 1 | 24 | 0 | 1 | 93 |
| **prisma_triangular** | 2 | 0 | 41 | 0 | 85 |
| **no_objetivo** | 0 | 0 | 0 | 35 | 36 |

| Métrica | Valor |
|---|---|
| Muestras | 433 |
| Falsas confirmaciones (FC) | 7 |
| · forma equivocada aceptada | 7 |
| · negativo aceptado como forma | 0 |
| Tasa de FC (FC / muestras) | 1.62 % |
| FC / formas aceptadas | 9.33 % |
| Recobrado de formas (aceptadas correctas / formas) | 18.78 % |
| Negativos rechazados como no_objetivo | 35 / 71 |
| Desconocido (no aceptadas) | 322 |

| clase | soporte | precisión | recobrado |
|---|---|---|---|
| cubo | 115 | 50.00 % | 2.61 % |
| cilindro | 119 | 92.31 % | 20.17 % |
| prisma_triangular | 128 | 95.35 % | 32.03 % |
| no_objetivo | 71 | 97.22 % | 49.30 % |

**Por sesión (peor caso visible)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| sesion_01 | 49 | 44.90 % | 3 | 6.12 % | 12.24 % | 40 |
| sesion_02 | 110 | 28.18 % | 0 | 0.00 % | 2.73 % | 107 |
| sesion_03 | 30 | 50.00 % | 0 | 0.00 % | 6.90 % | 26 |
| sesion_04 | 135 | 68.89 % | 4 | 2.96 % | 31.63 % | 75 |
| sesion_05 | 109 | 70.64 % | 0 | 0.00 % | 34.21 % | 74 |

**Por brillo medio del recorte (gris 0–255)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| 0-59 | 53 | 56.60 % | 0 | 0.00 % | 0.00 % | 42 |
| 100-139 | 143 | 69.23 % | 4 | 2.80 % | 32.84 % | 87 |
| 140-255 | 20 | 40.00 % | 2 | 10.00 % | 20.00 % | 14 |
| 60-99 | 217 | 46.54 % | 1 | 0.46 % | 10.87 % | 179 |

**Por crop_px (lado menor del recorte original)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| 0-15 | 12 | 33.33 % | 1 | 8.33 % | 0.00 % | 10 |
| 16-23 | 55 | 38.18 % | 1 | 1.82 % | 0.00 % | 50 |
| 24-31 | 81 | 45.68 % | 3 | 3.70 % | 13.70 % | 64 |
| 32-47 | 118 | 56.78 % | 1 | 0.85 % | 17.31 % | 91 |
| 48-63 | 99 | 61.62 % | 0 | 0.00 % | 24.44 % | 68 |
| 64-95 | 46 | 67.39 % | 1 | 2.17 % | 40.48 % | 25 |
| ≥96 | 22 | 77.27 % | 0 | 0.00 % | 16.67 % | 14 |

**Por origen de la caja**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| hsv_ampliado | 240 | 67.08 % | 3 | 1.25 % | 30.90 % | 148 |
| percepcion | 187 | 41.18 % | 4 | 2.14 % | 7.30 % | 168 |
| percepcion_dominante | 6 | 0.00 % | 0 | 0.00 % | 0.00 % | 6 |

## 4. Umbrales y `min_crop_px`

Regla (fijada antes de ver resultados): max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos. Objetivo de FC por muestra ≤ 2.00 %; alcanzado: **True**.

Elegidos: confianza **0.68**, margen **0.5**. Recobrado de formas: 50.55 % (argmax) → 18.78 % (con umbrales); FC: 181 → 7.

`min_crop_px` recomendado: **16** (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado; p5 observado 17.0 px).

| min_crop_px | n conservadas | n en banda | tasa FC | recobrado | exactitud argmax |
|---|---|---|---|---|---|
| 16 | 421 | 21 | 1.43 % | 19.21 % | 55.58 % |
| 20 | 400 | 34 | 1.25 % | 19.88 % | 56.75 % |
| 24 | 366 | 39 | 1.37 % | 21.59 % | 58.20 % |
| 28 | 327 | 42 | 0.61 % | 22.42 % | 60.55 % |
| 32 | 285 | 69 | 0.70 % | 23.97 % | 61.75 % |
| 40 | 216 | 49 | 0.46 % | 27.22 % | 64.35 % |
| 48 | 167 | 48 | 0.60 % | 28.99 % | 65.27 % |
| 56 | 119 | 51 | 0.84 % | 27.17 % | 64.71 % |
| 64 | 68 | 37 | 1.47 % | 37.50 % | 70.59 % |
| 80 | 31 | 9 | 0.00 % | 35.71 % | 77.42 % |
| 96 | 22 | 22 | 0.00 % | 16.67 % | 77.27 % |

**Consenso N/M simulado** (N=3, M=5): 368 ventanas; estados {'incierta': 297, 'confirmada': 39, 'confirmada_correcta': 39, 'rechazada': 32, 'confirmada_erronea': 0}; tasa de FC por track 0.00 %; confirmación correcta de formas 12.75 %. Nota: ventanas de M fotos consecutivas de la misma sesión y clase; aproximación.

## 6. Diagnóstico de color (no es criterio de selección)

6 recortes fuera de perfil [('cubo', 'azul'), ('cubo', 'verde')] evaluados DESPUÉS de elegir modelo y umbrales: exactitud argmax 0.000, aceptadas correctas 0, FC 0. Muestra mínima de una sola forma: NO demuestra independencia de color.

## 7. Modelo, exportación y paridad

Arquitectura: {'type': '3×(Conv3x3+BN+ReLU+MaxPool)+GAP+Dropout+Dense', 'filters': [16, 32, 64], 'dropout': 0.3, 'params': 23892} · parámetros: 23892
Entrenamiento: {'final_epochs': 65, 'final_seconds': 169.8, 'fold_best_epochs': [65, 16, 75, 75, 55], 'max_epochs': 80, 'patience': 15, 'batch_size': 16, 'resumed_from_disk': [], 'determinism': 'semillas Python/NumPy/TF + enable_op_determinism'}
Artefacto desplegado: `model.onnx` (SHA-256 `18632618f8e074d996f36f539f0f9027ffc7767f2aeba436bde5fa52a21de001`); alternativa: `weights.npz`.
Paridad Keras ↔ aplicación (80 recortes reales): ONNX/cv2.dnn {'n': 80, 'max_abs_delta': 1.1324882507324219e-06, 'mean_abs_delta': 1.126580791321885e-07, 'argmax_agreement': 1.0} · NumPy {'n': 80, 'max_abs_delta': 3.3092853468641437e-07, 'mean_abs_delta': 4.1857377003280406e-08, 'argmax_agreement': 1.0}. Tolerancia máx |Δp| ≤ 0.001.
Inferencia en la aplicación: {'n': 60, 'median_ms': 1.409, 'p95_ms': 1.761, 'max_ms': 1.991, 'backend': 'onnx'}
Versiones: {'python': '3.12.10', 'tensorflow': '2.20.0', 'keras': '3.15.1', 'onnx': '1.23.2', 'numpy': '2.2.6', 'opencv': '4.12.0', 'platform': 'Windows-11-10.0.26100-SP0'}
Duración total: 564.5 s

## 8. Límites declarados

- Solo se entrenó y evaluó con figuras ROJAS: la independencia del color NO está demostrada (la entrada en grises la favorece, pero no se probó con azul/verde salvo el diagnóstico cualitativo indicado).
- Una única superficie de fondo/iluminación por sesión y un solo entorno (la casa del usuario): la generalización a otros entornos NO está demostrada.
- No se comparó entrada RGB + aumentos de tono frente a grises: con datos de un solo color la comparación no es informativa; queda pendiente del perfil final_nueve.
- Nada de esto es una prueba física: no hay clasificación en el robot real ni en video en vivo; las tasas a nivel de track son una simulación sobre fotos sueltas.

## 9. Fragmento propuesto para `autonomy.local.json → classifier`

No se escribe automáticamente: el usuario debe copiarlo y confirmarlo.

```json
{
  "model_dir": "models/current",
  "min_crop_px": 16,
  "consensus_n": 3,
  "consensus_m": 5,
  "confidence_threshold": 0.68,
  "margin_threshold": 0.5,
  "max_age_s": 0.8
}
```
