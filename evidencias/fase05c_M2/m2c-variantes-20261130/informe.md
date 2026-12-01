# M2c — CNN de formas desde cero: variantes pre-registradas V0–V4 (`m2c-variantes-20261130`)

Fecha (UTC): 2026-12-01T04:17:09Z · Perfil `inicial_rojo` (solo rojo) · semilla base 42

> **Nivel de evidencia: offline con fotos reales** (predicciones fuera de pliegue, validación cruzada dejando una sesión fuera). No es una prueba física ni en vídeo en vivo. Modelo **exploratorio**, sin versionar. Sin pesos preentrenados ni redes de terceros: todas las redes se entrenaron desde cero.

> ⚠ **Elegir entre 5 variantes con solo 5 sesiones es optimista**: la exactitud de la elegida está sesgada al alza (se elige el máximo de varias estimaciones ruidosas sobre las mismas sesiones). Además, los hiperparámetros base se ajustaron el 30/11 mirando el pliegue sin sesion_05. La cifra honesta exige una prueba independiente (modo `final`).

## 1. Resultado y elección

Regla fijada ANTES de ver resultados (`training/variants.py`): mayor exactitud argmax **media macro** sobre las 5 sesiones excluidas; empate (iguales a 1 decimal en puntos) ⇒ menos parámetros. V3 parte de la mejor entre V1 y V2 con la misma regla. V4 solo se adopta si supera a V3 en ≥ 3 puntos, es la mejor y es empaquetable sin cambiar contratos v1 ni la validación de modelo de la aplicación.

| variante | macro (5 ses.) | global | sesion_01 | sesion_02 | sesion_03 | sesion_04 | sesion_05 | redes | parámetros | épocas mejores (pliegues) |
|---|---|---|---|---|---|---|---|---|---|---|
| **V0** | 52.5 % | 55.0 % | 44.9 % | 28.2 % | 50.0 % | 68.9 % | 70.6 % | 1 | 23892 | 65, 16, 75, 75, 55 |
| **V1** | 62.3 % | 63.7 % | 55.1 % | 62.7 % | 60.0 % | 63.7 % | 69.7 % | 1 | 23892 | 80, 70, 70, 73, 30 |
| **V2** | 63.7 % | 65.6 % | 51.0 % | 71.8 % | 63.3 % | 64.4 % | 67.9 % | 1 | 24180 | 24, 42, 79, 53, 27 |
| **V3** | 67.7 % | 70.7 % | 65.3 % | 73.6 % | 53.3 % | 67.4 % | 78.9 % | 1 | 24180 | 78, 79, 75, 47, 60 |
| **V4** | 63.0 % | 66.7 % | 55.1 % | 70.9 % | 50.0 % | 67.4 % | 71.6 % | 3 | 72540 | 78, 79, 75, 47, 60 |

* V3 parte de **V2**.
* Mejor entre V0–V3: **V3**. V4: V4 − V3 = -4.7 puntos (se exigen ≥ +3): no se adopta, resultado offline.
* **Elegida: V3** (V2 + aumentos fuertes (solo entrenamiento)).

### 1.1 Control V0 frente a la corrida base

|  | base (M2, 30/11) | V0 (esta corrida) |
|---|---|---|
| exactitud global | 55.0 % | 55.0 % |
| exactitud macro | 52.5 % | 52.5 % |
| mismas muestras (data_digest) | 71ba97d0bdc0… | 71ba97d0bdc0… ✔ iguales |

V0 reproduce EXACTAMENTE la exactitud por sesión de la base.

### 1.2 Variabilidad por semilla (información; NO cambia la selección)

| red | macro | sin sesion_01 | sin sesion_02 | sin sesion_03 | sin sesion_04 | sin sesion_05 |
|---|---|---|---|---|---|---|
| V4 semilla 42 | 67.7 % | 65.3 % | 73.6 % | 53.3 % | 67.4 % | 78.9 % |
| V4 semilla 142 | 58.3 % | 53.1 % | 68.2 % | 46.7 % | 59.3 % | 64.2 % |
| V4 semilla 242 | 60.6 % | 49.0 % | 64.5 % | 53.3 % | 68.1 % | 67.9 % |

La MISMA configuración varía entre 58.3 % y 67.7 % de exactitud macro solo por la semilla. V0–V2 se midieron con una sola semilla, así que las diferencias entre variantes de unos pocos puntos están dentro de este ruido: la elección por la regla es la pre-registrada, pero su ventaja no está demostrada.

## 2. Por clase (argmax, fuera de pliegue)

| variante | recobrado cubo | recobrado cilindro | recobrado prisma_triangular | recobrado no_objetivo |
|---|---|---|---|---|
| V0 | 44.3 % | 53.8 % | 53.1 % | 77.5 % |
| V1 | 61.7 % | 47.1 % | 76.6 % | 71.8 % |
| V2 | 68.7 % | 50.4 % | 82.0 % | 56.3 % |
| V3 | 73.0 % | 52.1 % | 82.0 % | 77.5 % |
| V4 | 67.8 % | 47.9 % | 84.4 % | 64.8 % |

## 3. Por brillo medio del recorte y por tamaño (exactitud argmax)

| variante | 0-59 (n=53) | 60-99 (n=217) | 100-139 (n=143) | 140-255 (n=20) |
|---|---|---|---|---|
| V0 | 56.6 % | 46.5 % | 69.2 % | 40.0 % |
| V1 | 56.6 % | 63.1 % | 68.5 % | 55.0 % |
| V2 | 49.1 % | 67.7 % | 67.8 % | 70.0 % |
| V3 | 56.6 % | 72.8 % | 72.7 % | 70.0 % |
| V4 | 49.1 % | 67.7 % | 72.7 % | 60.0 % |

| variante | 0-15 (n=12) | 16-23 (n=55) | 24-31 (n=81) | 32-47 (n=118) | 48-63 (n=99) | 64-95 (n=46) | ≥96 (n=22) |
|---|---|---|---|---|---|---|---|
| V0 | 33.3 % | 38.2 % | 45.7 % | 56.8 % | 61.6 % | 67.4 % | 77.3 % |
| V1 | 33.3 % | 40.0 % | 58.0 % | 67.8 % | 71.7 % | 80.4 % | 68.2 % |
| V2 | 41.7 % | 40.0 % | 67.9 % | 65.3 % | 72.7 % | 84.8 % | 63.6 % |
| V3 | 33.3 % | 52.7 % | 67.9 % | 71.2 % | 78.8 % | 82.6 % | 81.8 % |
| V4 | 33.3 % | 52.7 % | 67.9 % | 69.5 % | 73.7 % | 73.9 % | 54.5 % |

**Por origen de la caja** (`percepcion` = detector de la aplicación, sesiones 01–02; `hsv_ampliado` = máscara ampliada solo para entrenar, sesiones 03–05). Solo la columna `percepcion` se parece a lo que verá la aplicación en vivo hoy.

| variante | percepcion (n=187) | percepcion_dominante (n=6) | hsv_ampliado (n=240) |
|---|---|---|---|
| V0 | 41.2 % | 0.0 % | 67.1 % |
| V1 | 58.3 % | 16.7 % | 69.2 % |
| V2 | 61.5 % | 33.3 % | 69.6 % |
| V3 | 65.2 % | 50.0 % | 75.4 % |
| V4 | 64.7 % | 33.3 % | 69.2 % |

## 4. Seguridad por variante (umbrales elegidos por la regla de M2 en las predicciones fuera de pliegue de CADA variante)

Regla de umbrales (`training/metrics.py`, sin cambios): máximo recobrado de formas con tasa de FC ≤ 2 %; empates ⇒ umbrales más altos. FC = forma equivocada aceptada + negativo aceptado como forma.

| variante | umbrales (conf · margen) | FC | tasa FC | recobrado formas | negativos rechazados | consenso 3/5: confirmaciones correctas | consenso: confirmaciones erróneas | min_crop_px |
|---|---|---|---|---|---|---|---|---|
| V0 | 0.68 · 0.50 | 7 | 1.62 % | 18.78 % | 35/71 | 12.75 % | 0 | 16 |
| V1 | 0.93 · 0.90 | 7 | 1.62 % | 7.46 % | 12/71 | 1.31 % | 0 | 16 |
| V2 | 0.86 · 0.80 | 8 | 1.85 % | 16.85 % | 14/71 | 12.75 % | 0 | 16 |
| V3 | 0.77 · 0.50 | 8 | 1.85 % | 24.31 % | 22/71 | 17.65 % | 0 | 16 |
| V4 | 0.70 · 0.55 | 7 | 1.62 % | 24.86 % | 18/71 | 24.51 % | 0 | 16 |

## 5. Variante elegida (V3) en detalle

**Matriz de confusión argmax**

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 84 | 19 | 7 | 5 | 0 |
| **cilindro** | 38 | 62 | 13 | 6 | 0 |
| **prisma_triangular** | 15 | 6 | 105 | 2 | 0 |
| **no_objetivo** | 5 | 6 | 5 | 55 | 0 |

**Con umbrales de la regla** (confianza 0.77, margen 0.50)

| verdad \ predicción | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| **cubo** | 10 | 0 | 0 | 0 | 105 |
| **cilindro** | 4 | 11 | 0 | 1 | 103 |
| **prisma_triangular** | 4 | 0 | 67 | 1 | 56 |
| **no_objetivo** | 0 | 0 | 0 | 22 | 49 |

| Métrica | Valor |
|---|---|
| Muestras | 433 |
| Falsas confirmaciones (FC) | 8 |
| · forma equivocada aceptada | 8 |
| · negativo aceptado como forma | 0 |
| Tasa de FC (FC / muestras) | 1.85 % |
| FC / formas aceptadas | 8.33 % |
| Recobrado de formas (aceptadas correctas / formas) | 24.31 % |
| Negativos rechazados como no_objetivo | 22 / 71 |
| Desconocido (no aceptadas) | 313 |

| clase | soporte | precisión | recobrado |
|---|---|---|---|
| cubo | 115 | 55.56 % | 8.70 % |
| cilindro | 119 | 100.00 % | 9.24 % |
| prisma_triangular | 128 | 100.00 % | 52.34 % |
| no_objetivo | 71 | 91.67 % | 30.99 % |

Recobrado de formas: 69.34 % (argmax) → 24.31 % (con umbrales); FC: 114 → 8.

**Consenso 3/5 simulado**: 368 ventanas; estados {'incierta': 303, 'confirmada': 54, 'confirmada_correcta': 54, 'rechazada': 11, 'confirmada_erronea': 0}; tasa de confirmación errónea por ventana 0.00 %; confirmación correcta de formas 17.65 %. ventanas de M fotos consecutivas de la misma sesión y clase; aproximación; las fotos son tomas distintas, no fotogramas de vídeo.

**Curva de `min_crop_px`**

Criterio explícito: el menor corte candidato cuyo conjunto conservado (crop_px ≥ corte) tenga tasa de FC ≤ 2 % con los umbrales elegidos, sin bajar del percentil 5 observado (p5 = 17.0 px ⇒ suelo 16 px; no se extrapola a tamaños sin datos). Resultado: **16 px** (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado).

| min_crop_px | n conservadas | n en banda | tasa FC | recobrado | exactitud argmax |
|---|---|---|---|---|---|
| 16 | 421 | 21 | 1.66 % | 24.86 % | 71.73 % |
| 20 | 400 | 34 | 1.50 % | 25.73 % | 72.25 % |
| 24 | 366 | 39 | 1.64 % | 26.98 % | 74.59 % |
| 28 | 327 | 42 | 0.61 % | 27.76 % | 76.45 % |
| 32 | 285 | 69 | 0.70 % | 30.17 % | 76.49 % |
| 40 | 216 | 49 | 0.00 % | 30.56 % | 77.78 % |
| 48 | 167 | 48 | 0.00 % | 32.61 % | 80.24 % |
| 56 | 119 | 51 | 0.00 % | 32.61 % | 81.51 % |
| 64 | 68 | 37 | 0.00 % | 31.25 % | 82.35 % |
| 80 | 31 | 9 | 0.00 % | 28.57 % | 80.65 % |
| 96 | 22 | 22 | 0.00 % | 16.67 % | 81.82 % |

## 6. Modelo exportado (exploratorio, no versionado)

* Versión `cnn-inicial_rojo-explo-m2c-V3-20261130-2214` en `models/` del worktree (ignorado por git) y copia `models/current/` del worktree. Entrenado con TODAS las sesiones durante la mediana de las mejores épocas (75), 163.4 s.
* Preprocesado `pp1-dd49e3fbc374f437` ({'size': 64, 'channels': 'gray', 'pad': 'constant', 'interpolation': 'area', 'normalization': 'per_crop', 'edges': 'sobel', 'preprocessing_id': 'pp1-dd49e3fbc374f437'}); entrada [64, 64, 3].
* Parámetros: 24180 (límite 100 000).
* Artefacto desplegado `model.onnx`; paridad Keras ↔ aplicación (80 recortes reales): ONNX máx |Δp| 3.58e-07, NumPy 1.80e-07 (tolerancia 1e-3).
* Validado con `CNNClassifier.load` (el cargador de la aplicación).
* **Tiempo de inferencia** en la aplicación (`classify`, incluye preprocesado; 60 recortes, backend onnx): mediana 1.621 ms, p95 1.832 ms, máx 2.128 ms.
* Diagnóstico de color (no es criterio): 6 recortes fuera de perfil [('cubo', 'azul'), ('cubo', 'verde')] evaluados DESPUÉS de elegir modelo y umbrales: exactitud argmax 0.333, aceptadas correctas 1, FC 0. Muestra mínima de una sola forma: NO demuestra independencia de color.

Fragmento propuesto para `autonomy.local.json → classifier` (no se escribe automáticamente; el usuario debe copiarlo y confirmarlo):

```json
{
  "model_dir": "models/current",
  "min_crop_px": 16,
  "consensus_n": 3,
  "consensus_m": 5,
  "confidence_threshold": 0.77,
  "margin_threshold": 0.5,
  "max_age_s": 0.8
}
```

## 7. Datos y caché

* Muestras: 433 recortes de 413 originales aceptados, 5 sesiones; `data_digest` `71ba97d0bdc024aa…`; `corrections_digest` `0abec643f162899d…`.
* Caché de recortes: `C:\RobotInteligente4WD_wt\M2c\models\_cache_recortes\9a2d64d8902aee44` (huella `9a2d64d8902aee44…`), contexto con margen 0,30. El dataset se leyó en solo lectura.
* Recortes aumentados que necesitaron salir del contexto guardado (se recortan al contexto): V0 0/101145, V1 0/107770, V2 0/84262, V3 9239/111436, V4 27071/328196.

## 8. Qué NO se probó

- Figuras azules y verdes: solo hay rojo en el perfil `inicial_rojo`; la independencia del color sigue sin demostrar.
- Otras arquitecturas, tamaños de entrada (p. ej. 96 px), tasas de aprendizaje, épocas o regularización: fuera del pre-registro (solo cambian entrada y aumentos).
- Ecualización local (CLAHE), relleno replicado en lugar de negro, márgenes de recorte distintos de 0,12 y cajas del detector en vivo para las sesiones 03–05 (siguen saliendo de la máscara HSV ampliada).
- Pesos preentrenados o redes de terceros: prohibidos por la tarea; todo se entrena desde cero.
- Conjuntos de más de 3 redes, destilación o calibración de probabilidades (temperatura).
- Clasificación en vídeo en vivo o en el robot: nada de esto es una prueba física.
- Conjunto de prueba independiente: no existe todavía (`split_sessions.json` sin `training_ready`); todo es validación cruzada por sesión.

## 9. Límites declarados

- Solo se entrenó y evaluó con figuras ROJAS: la independencia del color NO está demostrada (la entrada en grises la favorece, pero no se probó con azul/verde salvo el diagnóstico cualitativo indicado).
- Una única superficie de fondo/iluminación por sesión y un solo entorno (la casa del usuario): la generalización a otros entornos NO está demostrada.
- No se comparó entrada RGB + aumentos de tono frente a grises: con datos de un solo color la comparación no es informativa; queda pendiente del perfil final_nueve.
- Nada de esto es una prueba física: no hay clasificación en el robot real ni en video en vivo; las tasas a nivel de track son una simulación sobre fotos sueltas.
- Las sesiones 03–05 usan cajas de la máscara HSV ampliada (no las del detector en vivo): cualquier mejora en ellas no se traslada a la aplicación hasta calibrar el HSV rojo.

## 10. Niveles de evidencia

- **Implementado y probado con fixtures sintéticos**: modos de preprocesado, paridad entrenamiento ↔ aplicación, caché, aumentos desde la caché, ejecutor reanudable, carga en la aplicación de modelos con el nuevo preprocesado.
- **Offline con fotos reales**: todas las cifras de este informe.
- **Pendiente**: prueba independiente (modo final), vídeo en vivo, robot, azul/verde, calibración HSV rojo con el montaje definitivo.

