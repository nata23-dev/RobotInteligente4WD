# Inventario de modelos CNN y particiones válidas sin fuga (M20, §2.1)

**Fuente verificada (solo lectura):** worktree `C:\RobotInteligente4WD_wt\Datos` (rama `data/dataset-2026-12-04`, commit `42174b08f21adf8316f80ca919d06e598150a36a`).  
**Nivel de evidencia:** verificado directamente contra `metadata.json`, `metricas.json`, `predicciones_*.csv`, `manifest.csv`, `reviews.json`, `label_corrections.jsonl` y `split_sessions.json`.

---

## 1. Estado del dataset (`Datos/dataset/`)

* `dataset/metadata/split_sessions.json`: contiene `{"valid": false, "reason": "Etiquetas modificadas; regenerar división"}`. **No se utiliza** por estar marcado inválido.
* Total de filas en `manifest.csv`: **2 151** (13 sesiones: `sesion_01` a `sesion_13`).
* Muestras aceptadas y localizables con el detector HSV real de la aplicación (`training.data.build_samples(..., profile="final_nueve", accepted_only=True)`): **1 275** recortes (excluidas: 317 `rechazada`, 417 `sin_recorte:sin_candidato`, 222 `sin_recorte:varios_candidatos_sin_dominante`).

| Sesión | Rango UTC (`captured_utc`) | Filas manifiesto | Recortes HSV (`build_samples`) | Clases presentes (en recortes HSV) | Colores presentes (en recortes HSV) |
|---|---|---:|---:|---|---|
| `sesion_01` | `2026-11-25T20:56Z .. 2026-11-26T00:53Z` | 134 | 54 | cubo, cilindro | rojo, azul, verde |
| `sesion_02` | `2026-11-29T22:10Z .. 22:38Z` | 116 | 110 | cubo, cilindro, prisma | rojo |
| `sesion_03` | `2026-11-29T23:17Z .. 23:30Z` | 39 | 30 | cubo, cilindro, prisma, no_objetivo | rojo |
| `sesion_04` | `2026-11-30T22:39Z .. 23:04Z` | 137 | 135 | cubo, cilindro, prisma, no_objetivo | rojo |
| `sesion_05` | `2026-11-30T23:10Z .. 23:23Z` | 103 | 109 | cubo, cilindro, prisma, no_objetivo | rojo |
| `sesion_06` | `2026-12-01T15:29Z .. 15:38Z` | 78 | 21 | cubo, cilindro, prisma | rojo |
| `sesion_07` | `2026-12-01T15:38Z .. 15:50Z` | 109 | 39 | cubo, cilindro, prisma | azul |
| `sesion_08` | `2026-12-01T15:50Z .. 16:07Z` | 136 | 26 | cubo, cilindro, prisma | verde |
| `sesion_09` | `2026-12-01T16:07Z .. 16:16Z` | 48 | 25 | no_objetivo | rojo, azul, verde |
| `sesion_10` | `2026-12-01T16:54Z .. 2026-12-03T00:41Z` | 267 | 164 | cubo (42), cilindro (39), prisma (25), no_objetivo (58) | rojo (55), verde (41), azul (48), sin_color (20) |
| `sesion_11` | `2026-12-03T00:42Z .. 01:21Z` | 84 | 52 | cubo (14), cilindro (19), prisma (19); **0 negativos** | rojo (48), verde (4); **0 azul** |
| `sesion_12` | `2026-12-04T00:11Z .. 00:57Z` | 440 | 263 | cubo (60), cilindro (66), prisma (90), no_objetivo (47) | rojo (106), azul (156), verde (1) |
| `sesion_13` | `2026-12-04T00:59Z .. 01:35Z` | 460 | 247 | cubo (55), cilindro (78), prisma (84), no_objetivo (30) | rojo (139), azul (107), verde (1) |

> **Observación crítica sobre `sesion_12` y `sesion_13`:** fueron capturadas el **2026-12-04** (~6 horas **después** de entrenar los modelos `m2d-20261203-*`). En el manifiesto sí incluyen verde (157 y 166 fotos), pero con el localizador HSV por defecto de la aplicación casi todas las fotos verdes se pierden (`verde = 1` en cada sesión); por ello, toda evaluación con `build_samples` sobre `sesion_12`/`sesion_13` refleja el pipeline actual (rojo + azul + negativos, casi sin verde).

---

## 2. Tabla verificada de modelos (`Datos/models/`)

| Carpeta / Modelo | Versión y SHA-256 (`model.onnx`) | Fecha creación UTC | Sesiones / muestras de entrenamiento | Particiones VÁLIDAS sin fuga en `Datos` | Particiones PROHIBIDAS (fuga) |
|---|---|---|---|---|---|
| `current` | `colab-m11b-final-v1` (`802a0f53de1b...`) — **idéntico byte a byte a `colab-m11b-final-v1`** | `2026-12-04T05:03:09Z` | **TODAS** (`sesion_01..sesion_13`, n=1 025, `no_holdout=true`, modo `entrenamiento_final_sin_datos_retenidos`) | **NINGUNA (0 muestras).** Solo se verifica integridad y paridad `self_check`. | `sesion_01..sesion_13` (todas) |
| `colab-m11b-final-v1` | `colab-m11b-final-v1` (`802a0f53de1b...`) | `2026-12-04T05:03:09Z` | **TODAS** (`sesion_01..sesion_13`, n=1 025, `no_holdout=true`) | **NINGUNA (0 muestras).** | `sesion_01..sesion_13` (todas) |
| `m2d-20261203-eval-s42-forma-color` | `m2d-20261203-eval-s42-forma-color` (`55fdfa8ab3ee...`) | `2026-12-03T18:13:03Z` | `train` = bloques de `sesion_01..09` + **`sesion_11`** (445 recortes; ver `docs/CNN_FORMA_COLOR.md` §2) | 1. `validation` (`predicciones_validation.csv`, n=96, bloques `s01..s08`, misma luz — usada para ajustar T*).<br>2. `test` (`predicciones_test.csv`, `sesion_10`, n=164 — ya consumida en M2d, nunca para ajustar).<br>3. **`sesion_12` (n=263) y `sesion_13` (n=247)** (n=510 combinadas; capturadas 6 h después de crear el modelo). | Bloques de `train` (`s01..s09`), **`sesion_11`** (usada en `train` de M2d) |
| `m2d-20261203-final-forma-color` | `m2d-20261203-final-forma-color` (`402ef99def61...`) | `2026-12-03T18:22:56Z` | `sesion_01..sesion_11` completas (`train` + `val` + `test` + margen; sin holdout sobre `s01..s11`) | **`sesion_12` (n=263) y `sesion_13` (n=247)** (n=510 combinadas; capturadas 6 h después). Sin partición de validación propia para ajustar T*. | `sesion_01..sesion_11` (todas) |
| `current_prev_antes_colab` | `m2d-20261203-final-forma-color` (`402ef99def61...`) — **idéntico a `m2d-20261203-final-forma-color`** | `2026-12-03T18:22:56Z` | Idéntico a `m2d-20261203-final-forma-color` (`sesion_01..sesion_11`) | Idéntico: `sesion_12` y `sesion_13` | `sesion_01..sesion_11` |
| `_m2d_fase2` (`D-s0`, `D-s1`) | Sin pesos ejecutables (solo `predicciones_validation.csv` y `predicciones_test.csv`) | `2026-12-03` | Solo predicciones CSV de semillas 0 y 1 | No ejecutable (no hay `model.onnx` ni `weights.npz`) | N/A |
| `_m2e/loso/*` (6 variantes × `s42`) | Sin pesos ejecutables (solo predicciones OOF `.npz` y `.json` por pliegue) | `2026-12-03` | Validación Leave-One-Session-Out sobre `sesion_01..09` y `sesion_11` | Predicciones OOF guardadas sin fuga por sesión, incluida **`sesion_11` (n=52)** donde `sesion_11` quedó completamente fuera de entrenamiento. | No tiene artefacto ejecutable para nuevas imágenes |

---

## 3. Evaluaciones explícitamente imposibles hoy

1. **Evaluación honesta del modelo actualmente desplegado (`current` = `colab-m11b-final-v1`):** **IMPOSIBLE hoy** con los datos existentes en `Datos`. Su `metricas.json` declara explícitamente `no_holdout: true`, `training_mode: "entrenamiento_final_sin_datos_retenidos"` e `included_sessions: sesion_01..sesion_13`. Cualquier evaluación sobre `sesion_01..sesion_13` mediría memorización (fuga de datos), no generalización.
2. **Reproducción en vivo del modelo previo de Colab (el de validación n=200 acc=0.745 / externa s11 n=56 acc=0.786):** **IMPOSIBLE**, porque sus pesos no fueron guardados en `Datos/models/` (solo existen sus métricas agregadas dentro de `colab-m11b-final-v1/metricas.json` bajo `previous_model_validation` y `previous_model_external_s11`).
3. **Evaluación de `azul` o `no_objetivo` en `sesion_11`:** **IMPOSIBLE**, porque `sesion_11` tiene `0` muestras de color azul y `0` muestras de `no_objetivo`.
4. **Evaluación de `verde` con el localizador HSV por defecto en `sesion_12` y `sesion_13`:** prácticamente **IMPOSIBLE** (`n = 1` en cada sesión), porque el detector HSV por defecto no segmenta el verde bajo esa luz; requiere la recuperación robusta (M14 / M11b).
