# Informe CNN de formas — modo `exploratorio` — `cnn-inicial_rojo-explo-20261130-1857`

Fecha (UTC): 2026-12-01T00:57:37Z · Perfil: `inicial_rojo` · Semilla: 42

> **MODELO EXPLORATORIO.** Sirve para demostrar la CNN en sombra/simulación; **no** es una estimación definitiva de exactitud. Métricas = predicciones **fuera de pliegue** con validación cruzada dejando una sesión fuera (sin conjunto de prueba). `exploratory: true`, `final: false`, `test_used: false`.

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

## 2. Protocolo

Validación cruzada dejando un grupo (sesión) fuera: 5 pliegues ['sesion_01', 'sesion_02', 'sesion_03', 'sesion_04', 'sesion_05']. En cada pliegue se entrena con el resto (parada temprana con una validación interna del 15 % por ORIGINAL, estratificada, paciencia 10, máx. 60 épocas, mejores pesos restaurados) y se predice la sesión excluida. Métricas, umbrales y min_crop_px salen SOLO de esas predicciones fuera de pliegue. El modelo exportado se entrena con TODAS las sesiones durante la mediana de las mejores épocas (5) sin validación. Aumentos solo en entrenamiento; pesos por clase inversos a la frecuencia. Sin conjunto de prueba.

## 3. Resultados

Conjunto evaluado: **predicciones fuera de pliegue (todas las sesiones)**

**Sin umbrales (argmax)**

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 51 | 25 | 39 | 0 | 0 |
| **cilindro** | 51 | 24 | 44 | 0 | 0 |
| **prisma_triangular** | 84 | 0 | 44 | 0 | 0 |
| **no_objetivo** | 33 | 0 | 38 | 0 | 0 |

| Métrica | Valor |
|---|---|
| Muestras | 433 |
| Falsas confirmaciones (FC) | 314 |
| · forma equivocada aceptada | 243 |
| · negativo aceptado como forma | 71 |
| Tasa de FC (FC / muestras) | 72.52 % |
| FC / formas aceptadas | 72.52 % |
| Recobrado de formas (aceptadas correctas / formas) | 32.87 % |
| Negativos rechazados como no_objetivo | 0 / 71 |
| Desconocido (no aceptadas) | 0 |

**Con umbrales elegidos** (confianza 0.99, margen 0.9)

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 0 | 0 | 0 | 0 | 115 |
| **cilindro** | 0 | 0 | 0 | 0 | 119 |
| **prisma_triangular** | 0 | 0 | 0 | 0 | 128 |
| **no_objetivo** | 0 | 0 | 0 | 0 | 71 |

| Métrica | Valor |
|---|---|
| Muestras | 433 |
| Falsas confirmaciones (FC) | 0 |
| · forma equivocada aceptada | 0 |
| · negativo aceptado como forma | 0 |
| Tasa de FC (FC / muestras) | 0.00 % |
| FC / formas aceptadas | — |
| Recobrado de formas (aceptadas correctas / formas) | 0.00 % |
| Negativos rechazados como no_objetivo | 0 / 71 |
| Desconocido (no aceptadas) | 433 |

| clase | soporte | precisión | recobrado |
|---|---|---|---|
| cubo | 115 | — | 0.00 % |
| cilindro | 119 | — | 0.00 % |
| prisma_triangular | 128 | — | 0.00 % |
| no_objetivo | 71 | — | 0.00 % |

**Por sesión (peor caso visible)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| sesion_01 | 49 | 48.98 % | 0 | 0.00 % | 0.00 % | 49 |
| sesion_02 | 110 | 27.27 % | 0 | 0.00 % | 0.00 % | 110 |
| sesion_03 | 30 | 33.33 % | 0 | 0.00 % | 0.00 % | 30 |
| sesion_04 | 135 | 25.19 % | 0 | 0.00 % | 0.00 % | 135 |
| sesion_05 | 109 | 19.27 % | 0 | 0.00 % | 0.00 % | 109 |

**Por brillo medio del recorte (gris 0–255)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| 0-59 | 53 | 5.66 % | 0 | 0.00 % | 0.00 % | 53 |
| 100-139 | 143 | 29.37 % | 0 | 0.00 % | 0.00 % | 143 |
| 140-255 | 20 | 75.00 % | 0 | 0.00 % | 0.00 % | 20 |
| 60-99 | 217 | 27.19 % | 0 | 0.00 % | 0.00 % | 217 |

**Por crop_px (lado menor del recorte original)**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| 0-15 | 12 | 0.00 % | 0 | 0.00 % | 0.00 % | 12 |
| 16-23 | 55 | 16.36 % | 0 | 0.00 % | 0.00 % | 55 |
| 24-31 | 81 | 28.40 % | 0 | 0.00 % | 0.00 % | 81 |
| 32-47 | 118 | 29.66 % | 0 | 0.00 % | 0.00 % | 118 |
| 48-63 | 99 | 28.28 % | 0 | 0.00 % | 0.00 % | 99 |
| 64-95 | 46 | 45.65 % | 0 | 0.00 % | 0.00 % | 46 |
| ≥96 | 22 | 13.64 % | 0 | 0.00 % | 0.00 % | 22 |

**Por origen de la caja**

| grupo | n | exactitud argmax | FC | tasa FC | recobrado formas | desconocido |
|---|---|---|---|---|---|---|
| hsv_ampliado | 240 | 27.08 % | 0 | 0.00 % | 0.00 % | 240 |
| percepcion | 187 | 28.34 % | 0 | 0.00 % | 0.00 % | 187 |
| percepcion_dominante | 6 | 16.67 % | 0 | 0.00 % | 0.00 % | 6 |

## 4. Umbrales y `min_crop_px`

Regla (fijada antes de ver resultados): max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos. Objetivo de FC por muestra ≤ 2.00 %; alcanzado: **True**.

Elegidos: confianza **0.99**, margen **0.9**. Recobrado de formas: 32.87 % (argmax) → 0.00 % (con umbrales); FC: 314 → 0.

`min_crop_px` recomendado: **16** (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado; p5 observado 17.0 px).

| min_crop_px | n conservadas | n en banda | tasa FC | recobrado | exactitud argmax |
|---|---|---|---|---|---|
| 16 | 421 | 21 | 0.00 % | 0.00 % | 28.27 % |
| 20 | 400 | 34 | 0.00 % | 0.00 % | 29.00 % |
| 24 | 366 | 39 | 0.00 % | 0.00 % | 30.05 % |
| 28 | 327 | 42 | 0.00 % | 0.00 % | 30.58 % |
| 32 | 285 | 69 | 0.00 % | 0.00 % | 30.53 % |
| 40 | 216 | 49 | 0.00 % | 0.00 % | 30.09 % |
| 48 | 167 | 48 | 0.00 % | 0.00 % | 31.14 % |
| 56 | 119 | 51 | 0.00 % | 0.00 % | 31.93 % |
| 64 | 68 | 37 | 0.00 % | 0.00 % | 35.29 % |
| 80 | 31 | 9 | 0.00 % | 0.00 % | 19.35 % |
| 96 | 22 | 22 | 0.00 % | 0.00 % | 13.64 % |

**Consenso N/M simulado** (N=3, M=5): 368 ventanas; estados {'incierta': 368, 'confirmada_erronea': 0}; tasa de FC por track 0.00 %; confirmación correcta de formas 0.00 %. Nota: ventanas de M fotos consecutivas de la misma sesión y clase; aproximación.

## 6. Diagnóstico de color (no es criterio de selección)

6 recortes fuera de perfil [('cubo', 'azul'), ('cubo', 'verde')] evaluados DESPUÉS de elegir modelo y umbrales: exactitud argmax 1.000, aceptadas correctas 0, FC 0. Muestra mínima de una sola forma: NO demuestra independencia de color.

## 7. Modelo, exportación y paridad

Arquitectura: {'type': '3×(Conv3x3+BN+ReLU+MaxPool)+GAP+Dropout+Dense', 'filters': [16, 32, 64], 'dropout': 0.3, 'params': 23892} · parámetros: 23892
Entrenamiento: {'final_epochs': 5, 'final_seconds': 15.8, 'fold_best_epochs': [2, 4, 2, 19, 11], 'max_epochs': 60, 'patience': 10, 'batch_size': 32, 'determinism': 'semillas Python/NumPy/TF + enable_op_determinism'}
Artefacto desplegado: `model.onnx` (SHA-256 `8fbd946d2a519a9f9dd269b7ce10b067da6a1cc10e3c89c98cc08148fca1143d`); alternativa: `weights.npz`.
Paridad Keras ↔ aplicación (80 recortes reales): ONNX/cv2.dnn {'n': 80, 'max_abs_delta': 5.960464477539063e-08, 'mean_abs_delta': 1.4668330550193787e-08, 'argmax_agreement': 1.0} · NumPy {'n': 80, 'max_abs_delta': 5.971828181960959e-08, 'mean_abs_delta': 1.7483158024599044e-08, 'argmax_agreement': 1.0}. Tolerancia máx |Δp| ≤ 0.001.
Inferencia en la aplicación: {'n': 60, 'median_ms': 1.856, 'p95_ms': 3.211, 'max_ms': 8.574, 'backend': 'onnx'}
Versiones: {'python': '3.12.10', 'tensorflow': '2.20.0', 'keras': '3.15.1', 'onnx': '1.23.2', 'numpy': '2.2.6', 'opencv': '4.12.0', 'platform': 'Windows-11-10.0.26100-SP0'}
Duración total: 196.4 s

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
  "confidence_threshold": 0.99,
  "margin_threshold": 0.9,
  "max_age_s": 0.8
}
```
