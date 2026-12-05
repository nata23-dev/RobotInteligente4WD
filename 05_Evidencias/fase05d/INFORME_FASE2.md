# M2d fase 2 — CNN de forma y color: informe de entrenamiento y evaluación

Generado por `scripts/train_forma_color_fase2.py --etapa informe` desde los JSON de esta carpeta. Nada de este informe es una prueba física (sin vídeo en vivo ni robot).

## 1. Composición real de los datos

Fotos de la división oficial (M0d, modo `bloques`) por combinación y subconjunto. «con recorte» = el localizador `training.data.locate` (perfil HSV Original) encontró la figura; sin recorte la foto no entra en ningún conjunto. `margen` = fotos aceptadas que M0d aparta en las fronteras entre subconjuntos (solo entran en el modelo final B).

| combinación | train fotos | train con recorte (recortes) | train sin_recorte | validation fotos | val con recorte | val sin_recorte | test fotos | test con recorte | test sin_recorte | margen fotos | margen con recorte |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cubo rojo | 113 | 109 (109) | 4 | 25 | 20 | 5 | 18 | 17 | 1 | 8 | 7 |
| cubo verde | 21 | 5 (5) | 16 | 3 | 2 | 1 | 27 | 17 | 10 | 4 | 4 |
| cubo azul | 56 | 8 (8) | 48 | 10 | 9 | 1 | 17 | 8 | 9 | 4 | 4 |
| cilindro rojo | 110 | 106 (106) | 4 | 21 | 20 | 1 | 17 | 16 | 1 | 16 | 16 |
| cilindro verde | 19 | 4 (4) | 15 | 5 | 4 | 1 | 24 | 15 | 9 | 0 | 0 |
| cilindro azul | 8 | 5 (5) | 3 | 6 | 6 | 0 | 22 | 8 | 14 | 4 | 4 |
| prisma_triangular rojo | 121 | 118 (118) | 3 | 27 | 25 | 2 | 16 | 16 | 0 | 8 | 8 |
| prisma_triangular verde | 14 | 9 (9) | 5 | 3 | 1 | 2 | 25 | 5 | 20 | 4 | 1 |
| prisma_triangular azul | 9 | 8 (8) | 1 | 0 | 0 | 0 | 25 | 4 | 21 | 0 | 0 |
| no_objetivo | 51 | 51 (73) | 0 | 7 | 7 | 0 | 54 | 34 | 20 | 12 | 12 |

Totales por subconjunto: `{"train": {"fotos": 522, "fotos_con_recorte": 423, "recortes": 445, "sin_recorte": 99, "motivo:sin_recorte:sin_candidato": 33, "motivo:sin_recorte:varios_candidatos_sin_dominante": 66}, "validation": {"fotos": 107, "sin_recorte": 13, "motivo:sin_recorte:varios_candidatos_sin_dominante": 9, "fotos_con_recorte": 94, "recortes": 96, "motivo:sin_recorte:sin_candidato": 4}, "test": {"fotos": 245, "fotos_con_recorte": 140, "recortes": 164, "sin_recorte": 105, "motivo:sin_recorte:varios_candidatos_sin_dominante": 49, "motivo:sin_recorte:sin_candidato": 56}, "margen": {"fotos": 60, "fotos_con_recorte": 56, "recortes": 60, "sin_recorte": 4, "motivo:sin_recorte:varios_candidatos_sin_dominante": 3, "motivo:sin_recorte:sin_candidato": 1}}`

> **AVISO — pocas fotos de entrenamiento (< 10 con recorte):** cubo verde (5), cubo azul (8), cilindro verde (4), cilindro azul (5), prisma_triangular verde (9), prisma_triangular azul (8). Sus resultados son muy inciertos.

**Sesión 11** (Revisada por la operadora (aceptada en bloque, sin auditoría independiente). Según la división M0d solo está en train; nunca en la prueba reservada.): `{"cilindro rojo": {"fotos": 15, "con_recorte": 15}, "cilindro verde": {"fotos": 19, "con_recorte": 4}, "cubo verde": {"fotos": 15, "con_recorte": 0}, "cubo rojo": {"fotos": 15, "con_recorte": 14}, "prisma_triangular rojo": {"fotos": 20, "con_recorte": 19}}`.

Exclusiones en el dataset completo (fotos): `{"sin_recorte:varios_candidatos_sin_dominante": 127, "rechazada": 317, "sin_recorte:sin_candidato": 94}`. Sesiones excluidas por revisión incompleta: ninguna. Muestras fuera de la división: 0.

División: `{"mode": "bloques", "training_ready": true, "reserved_test": ["sesion_10"], "session_subsets": {"sesion_01": ["train", "validation"], "sesion_02": ["train", "validation"], "sesion_03": ["train", "validation"], "sesion_04": ["train", "validation"], "sesion_05": ["train", "validation"], "sesion_06": ["train", "validation"], "sesion_07": ["train", "validation"], "sesion_08": ["train", "validation"], "sesion_09": ["train"], "sesion_10": ["test"], "sesion_11": ["train"]}, "parameters": {"bloque_fotos": 8, "bloque_min_fotos": 4, "margen_fotos": 2, "rafaga_ventana_s": 1.5, "fraccion_validacion": 0.2, "min_color_eval": 10, "min_color_train": 30, "min_train_negatives": 10, "reserved_test_auto": true}, "corrections_digest_division": "830c41988ba575a9e3450339196f5b3354264f28a460da6da1826101f72a5b30", "corrections_digest_actual": "830c41988ba575a9e3450339196f5b3354264f28a460da6da1826101f72a5b30", "split_digest": "1ed40a586850feb6ef238c81cdd434a80f8523600a67fed4f69d795a8926c07e"}`

## 2. Experimento A — evaluación honesta (semilla 42)

**Nivel de evidencia:** medido sobre la prueba reservada (sesión 10, evaluada una vez) y sobre validación (misma luz que entrenamiento: optimista)

- Rótulo: modelo de evaluación (entrenado solo con train; época y umbrales elegidos con validation; prueba reservada evaluada una vez).
- Semilla 42; épocas ejecutadas 80, mejor época (validación) **74**; 419.5 s de entrenamiento.
- Subconjuntos: `{"train": {"recortes": 445, "fotos": 423}, "validation": {"recortes": 96, "fotos": 94}, "test": {"recortes": 164, "fotos": 140, "sesiones": ["sesion_10"]}}`.
- Pesos de clase: `{"forma": {"cubo": 0.9118852459016393, "cilindro": 0.967391304347826, "prisma_triangular": 0.8240740740740741, "no_objetivo": 1.523972602739726}, "color": {"rojo": 0.37237237237237236, "verde": 6.888888888888889, "azul": 5.904761904761905}}`.
- Prueba válida como reservada: **True**.

**Exactitudes en la PRUEBA RESERVADA** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 55/164 = 33.5 % [26.8 %–41.1 %] | 106/106 = 100.0 % [96.5 %–100.0 %] | 55/164 = 33.5 % [26.8 %–41.1 %] |
| rojo | 27/49 = 55.1 % [41.3 %–68.1 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 27/49 = 55.1 % [41.3 %–68.1 %] |
| verde | 14/37 = 37.8 % [24.1 %–53.9 %] | 37/37 = 100.0 % [90.6 %–100.0 %] | 14/37 = 37.8 % [24.1 %–53.9 %] |
| azul | 0/20 = 0.0 % [0.0 %–16.1 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 0/20 = 0.0 % [0.0 %–16.1 %] |

**Exactitudes en VALIDACIÓN** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 58/96 = 60.4 % [50.4 %–69.6 %] | 87/87 = 100.0 % [95.8 %–100.0 %] | 58/96 = 60.4 % [50.4 %–69.6 %] |
| rojo | 39/65 = 60.0 % [47.9 %–71.0 %] | 65/65 = 100.0 % [94.4 %–100.0 %] | 39/65 = 60.0 % [47.9 %–71.0 %] |
| verde | 2/7 = 28.6 % [8.2 %–64.1 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 2/7 = 28.6 % [8.2 %–64.1 %] |
| azul | 8/15 = 53.3 % [30.1 %–75.2 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 8/15 = 53.3 % [30.1 %–75.2 %] |

### Prueba reservada (umbrales de validación)

Umbrales — forma: confianza 0.75 · margen 0.55; color: confianza 0.99 · margen 0.90.

#### Forma

Exactitud argmax 33.5 % (n = 164).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 14 | 18 | 9 | 1 | 0 |
| cilindro | 9 | 17 | 12 | 1 | 0 |
| prisma_triangular | 11 | 4 | 10 | 0 | 0 |
| no_objetivo | 21 | 3 | 20 | 14 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 0 | 4 | 0 | 0 | 38 |
| cilindro | 0 | 4 | 0 | 0 | 35 |
| prisma_triangular | 1 | 0 | 1 | 0 | 23 |
| no_objetivo | 0 | 0 | 0 | 7 | 51 |

#### Color (solo positivos)

n = 106; exactitud argmax 100.0 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 37 | 0 | 0 |
| azul | 0 | 0 | 20 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 48 | 0 | 0 | 1 |
| verde | 0 | 31 | 0 | 6 |
| azul | 0 | 0 | 0 | 20 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 48/49 = 98.0 % [89.3 %–99.6 %] | 0/49 = 0.0 % [0.0 %–7.3 %] |
| verde | 31/37 = 83.8 % [68.9 %–92.3 %] | 0/37 = 0.0 % [0.0 %–9.4 %] |
| azul | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 148; correctas 41 → recobrado compuesto 38.7 %
- **Falsas confirmaciones compuestas: 107 (65.2 %)** = negativo como figura 44 + forma equivocada 63 + solo color equivocado 0
- Negativos rechazados 14 · desconocidas 0

**A umbrales**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 10; correctas 5 → recobrado compuesto 4.7 %
- **Falsas confirmaciones compuestas: 5 (3.0 %)** = negativo como figura 0 + forma equivocada 5 + solo color equivocado 0
- Negativos rechazados 7 · desconocidas 147

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 17 | 0/17 = 0.0 % [0.0 %–18.4 %] | 4/17 = 23.5 % [9.6 %–47.3 %] | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] |
| cubo verde | 17 | 0/17 = 0.0 % [0.0 %–18.4 %] | 0/17 = 0.0 % [0.0 %–18.4 %] | 0 | n = 0 |
| cubo azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| cilindro rojo | 16 | 4/16 = 25.0 % [10.2 %–49.5 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 8 | 4/8 = 50.0 % [21.5 %–78.5 %] |
| cilindro verde | 15 | 0/15 = 0.0 % [0.0 %–20.4 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0 | n = 0 |
| cilindro azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| prisma_triangular rojo | 16 | 1/16 = 6.2 % [1.1 %–28.3 %] | 1/16 = 6.2 % [1.1 %–28.3 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| prisma_triangular verde | 5 | 0/5 = 0.0 % [0.0 %–43.4 %] | 0/5 = 0.0 % [0.0 %–43.4 %] | 0 | n = 0 |
| prisma_triangular azul | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 | n = 0 |
| no_objetivo | 58 | 7/58 = 12.1 % [6.0 %–22.9 %] | 0/58 = 0.0 % [0.0 %–6.2 %] | 7 | 0/7 = 0.0 % [0.0 %–35.4 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 10 | 10/10 = 100.0 % [72.2 %–100.0 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0 | {'hsv_rojo': 48, 'hsv_sin_opinion': 1} |
| verde | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_verde': 36, 'hsv_sin_opinion': 1} |
| azul | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_azul': 20} |

**Compuesta a umbrales CON veto HSV**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 10; correctas 5 → recobrado compuesto 4.7 %
- **Falsas confirmaciones compuestas: 5 (3.0 %)** = negativo como figura 0 + forma equivocada 5 + solo color equivocado 0
- Negativos rechazados 7 · desconocidas 147

#### Consenso N/M simulado (votos forma+color)

3/5: 124 ventanas; estados {'incierta': 114, 'confirmada': 4, 'confirmada_erronea': 2, 'confirmada_correcta': 2, 'rechazada': 6}; tasa de confirmación errónea 1.6 %; confirmación correcta 2.9 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en la prueba reservada: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 104/106 = 98.1 % [93.4 %–99.5 %] | {'rojo': 48, 'verde': 40, 'azul': 68, 'sin_opinion': 8} | 5 (3.0 %) | 4.7 % |
| lab_seg_kmeans | 106/106 = 100.0 % [96.5 %–100.0 %] | {'rojo': 55, 'verde': 41, 'azul': 67, 'sin_opinion': 1} | 5 (3.0 %) | 4.7 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 10 | 10/10 = 100.0 % [72.2 %–100.0 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0 |
| actual | verde | 0 | n = 0 | n = 0 | n = 0 | 0 |
| actual | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | rojo | 10 | 10/10 = 100.0 % [72.2 %–100.0 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0/10 = 0.0 % [0.0 %–27.8 %] | 0 |
| lab_seg_kmeans | verde | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma); calculado después con las probabilidades guardadas del mismo modelo (sin nueva inferencia de la CNN ni ajuste alguno):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 48/49 = 98.0 % [89.3 %–99.6 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 1/49 = 2.0 % [0.4 %–10.7 %] | 1 (1) |
| actual | verde | 37 | 37/37 = 100.0 % [90.6 %–100.0 %] | 36/37 = 97.3 % [86.2 %–99.5 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 1/37 = 2.7 % [0.5 %–13.8 %] | 0 (0) |
| actual | azul | 20 | 20/20 = 100.0 % [83.9 %–100.0 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 (0) |
| lab_seg_kmeans | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0 (0) |
| lab_seg_kmeans | verde | 37 | 37/37 = 100.0 % [90.6 %–100.0 %] | 37/37 = 100.0 % [90.6 %–100.0 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 0 (0) |
| lab_seg_kmeans | azul | 20 | 20/20 = 100.0 % [83.9 %–100.0 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 (0) |

### Validación (donde se eligieron época y umbrales)

Umbrales — forma: confianza 0.75 · margen 0.55; color: confianza 0.99 · margen 0.90.

- Regla forma: max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- Regla color: max recobrado compuesto con FC compuesta ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- `min_crop_px` = 28 (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado).

#### Forma

Exactitud argmax 60.4 % (n = 96).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 21 | 6 | 2 | 2 | 0 |
| cilindro | 18 | 7 | 2 | 3 | 0 |
| prisma_triangular | 4 | 1 | 21 | 0 | 0 |
| no_objetivo | 0 | 0 | 0 | 9 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 0 | 0 | 0 | 0 | 31 |
| cilindro | 0 | 1 | 0 | 0 | 29 |
| prisma_triangular | 0 | 0 | 18 | 0 | 8 |
| no_objetivo | 0 | 0 | 0 | 6 | 3 |

#### Color (solo positivos)

n = 87; exactitud argmax 100.0 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 65 | 0 | 0 | 0 |
| verde | 0 | 7 | 0 | 0 |
| azul | 0 | 0 | 15 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 64 | 0 | 0 | 1 |
| verde | 0 | 5 | 0 | 2 |
| azul | 0 | 0 | 8 | 7 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 64/65 = 98.5 % [91.8 %–99.7 %] | 0/65 = 0.0 % [0.0 %–5.6 %] |
| verde | 5/7 = 71.4 % [35.9 %–91.8 %] | 0/7 = 0.0 % [0.0 %–35.4 %] |
| azul | 8/15 = 53.3 % [30.1 %–75.2 %] | 0/15 = 0.0 % [0.0 %–20.4 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 82; correctas 49 → recobrado compuesto 56.3 %
- **Falsas confirmaciones compuestas: 33 (34.4 %)** = negativo como figura 0 + forma equivocada 33 + solo color equivocado 0
- Negativos rechazados 9 · desconocidas 0

**A umbrales**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 19; correctas 19 → recobrado compuesto 21.8 %
- **Falsas confirmaciones compuestas: 0 (0.0 %)** = negativo como figura 0 + forma equivocada 0 + solo color equivocado 0
- Negativos rechazados 6 · desconocidas 71

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 20 | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 | n = 0 |
| cubo verde | 2 | 0/2 = 0.0 % [0.0 %–65.8 %] | 0/2 = 0.0 % [0.0 %–65.8 %] | 0 | n = 0 |
| cubo azul | 9 | 0/9 = 0.0 % [0.0 %–29.9 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 0 | n = 0 |
| cilindro rojo | 20 | 1/20 = 5.0 % [0.9 %–23.6 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| cilindro verde | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 | n = 0 |
| cilindro azul | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 | n = 0 |
| prisma_triangular rojo | 25 | 17/25 = 68.0 % [48.4 %–82.8 %] | 0/25 = 0.0 % [0.0 %–13.3 %] | 17 | 0/17 = 0.0 % [0.0 %–18.4 %] |
| prisma_triangular verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| prisma_triangular azul | 0 | n = 0 | n = 0 | 0 | n = 0 |
| no_objetivo | 9 | 6/9 = 66.7 % [35.4 %–87.9 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 18 | 2/18 = 11.1 % [3.1 %–32.8 %] | 16/18 = 88.9 % [67.2 %–96.9 %] | 0/18 = 0.0 % [0.0 %–17.6 %] | 16 | {'hsv_rojo': 22, 'hsv_azul': 43} |
| verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 | {'hsv_verde': 7} |
| azul | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_azul': 15} |

**Compuesta a umbrales CON veto HSV**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 3; correctas 3 → recobrado compuesto 3.4 %
- **Falsas confirmaciones compuestas: 0 (0.0 %)** = negativo como figura 0 + forma equivocada 0 + solo color equivocado 0
- Negativos rechazados 6 · desconocidas 87

#### Consenso N/M simulado (votos forma+color)

3/5: 42 ventanas; estados {'incierta': 31, 'confirmada': 11, 'confirmada_correcta': 11}; tasa de confirmación errónea 0.0 %; confirmación correcta 26.2 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en validación: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 44/87 = 50.6 % [40.3 %–60.8 %] | {'rojo': 22, 'azul': 66, 'sin_opinion': 1, 'verde': 7} | 0 (0.0 %) | 3.4 % |
| lab_seg_kmeans | 87/87 = 100.0 % [95.8 %–100.0 %] | {'rojo': 74, 'azul': 15, 'verde': 7} | 0 (0.0 %) | 21.8 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 18 | 2/18 = 11.1 % [3.1 %–32.8 %] | 16/18 = 88.9 % [67.2 %–96.9 %] | 0/18 = 0.0 % [0.0 %–17.6 %] | 16 |
| actual | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| actual | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | rojo | 18 | 18/18 = 100.0 % [82.4 %–100.0 %] | 0/18 = 0.0 % [0.0 %–17.6 %] | 0/18 = 0.0 % [0.0 %–17.6 %] | 0 |
| lab_seg_kmeans | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| lab_seg_kmeans | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma); calculado después con las probabilidades guardadas del mismo modelo (sin nueva inferencia de la CNN ni ajuste alguno):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 65 | 65/65 = 100.0 % [94.4 %–100.0 %] | 22/65 = 33.8 % [23.5 %–46.0 %] | 43/65 = 66.2 % [54.0 %–76.5 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 43 (43) |
| actual | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| actual | azul | 15 | 15/15 = 100.0 % [79.6 %–100.0 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0 (0) |
| lab_seg_kmeans | rojo | 65 | 65/65 = 100.0 % [94.4 %–100.0 %] | 65/65 = 100.0 % [94.4 %–100.0 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 0 (0) |
| lab_seg_kmeans | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| lab_seg_kmeans | azul | 15 | 15/15 = 100.0 % [79.6 %–100.0 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0 (0) |

Estimador `lab_seg_kmeans`: `{"estimador": "lab_seg_kmeans", "config": {"space": "lab", "seg_mode": "lab_kmeans", "white_balance": "none", "clahe_v": false}, "calibrado_con": {"rojo": 333, "verde": 18, "azul": 21}, "nota": "calibración ajustada solo con recortes positivos del subconjunto train"}`.

**Compuesta en la prueba, a umbrales de validación**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 10; correctas 5 → recobrado compuesto 4.7 %
- **Falsas confirmaciones compuestas: 5 (3.0 %)** = negativo como figura 0 + forma equivocada 5 + solo color equivocado 0
- Negativos rechazados 7 · desconocidas 147

## 3. Modelo final de entrega (B) y exportación (C)

**modelo final, sin datos retenidos; las métricas de la sección A pertenecen al modelo de evaluación, no a este.**

- Entrenado con 765 recortes de 713 fotos aceptadas (origen: `{'validation': 96, 'margen': 60, 'train': 445, 'test': 164}`), 74 épocas (mejor época de validación de A (semilla 42)), semilla 42, 491.3 s.
- Umbrales: `{"shape": {"confidence": 0.75, "margin": 0.55}, "color": {"confidence": 0.99, "margin": 0.9}}` (validación de A (semilla 42); la prueba no se miró); `min_crop_px` = 28.
- Carpeta: `C:\RobotInteligente4WD_wt\Integracion\models\m2d-20261203-final-forma-color`; copia operativa en `models/current`: True.
- Parámetros: 24807 (entrenables 24583).
- Paridad Keras ↔ aplicación en 80 recortes: ONNX 7.75e-07, NumPy 2.95e-07 (≤ 1e-6: {'onnx': True, 'npz': True}).
- Recarga de formatos Keras (máx |Δp| frente al modelo entrenado): `{"modelo.keras": 0.0, "pesos.weights.h5": 0.0, "modelo.h5": 0.0}`.

| archivo | bytes |
|---|---|
| `arquitectura.png` | 229903 |
| `arquitectura.txt` | 5893 |
| `classes.json` | 2052 |
| `curvas_entrenamiento.png` | 144459 |
| `metadata.json` | 4731 |
| `model.onnx` | 98880 |
| `modelo.h5` | 375240 |
| `modelo.keras` | 374991 |
| `pesos.weights.h5` | 359160 |
| `README.md` | 745 |
| `weights.npz` | 100446 |

Verificación de carga con el cargador y el proveedor de la aplicación: `{"version": {"folder": "C:\\RobotInteligente4WD_wt\\Integracion\\models\\m2d-20261203-final-forma-color", "version": "m2d-20261203-final-forma-color", "has_color": true, "exploratory": false, "backend": "OnnxBackend", "provider": "CNNShapeProvider", "note": "Modelo cargado: CNN m2d-20261203-final-forma-color (final_nueve) · forma y color"}, "current": {"folder": "C:\\RobotInteligente4WD_wt\\Integracion\\models\\current", "version": "m2d-20261203-final-forma-color", "has_color": true, "exploratory": false, "backend": "OnnxBackend", "provider": "CNNShapeProvider", "note": "Modelo cargado: CNN m2d-20261203-final-forma-color (final_nueve) · forma y color"}}`.

## 4. Semillas extra (D): variabilidad

Misma división, mismo protocolo; cada semilla elige su época y sus umbrales con validación. La prueba ya se había mirado con la semilla 42: estas cifras miden variabilidad, no son una segunda prueba independiente.

| semilla | mejor época | forma (prueba) | color (prueba) | compuesta (prueba) | FC compuesta a umbrales (prueba) | recobrado compuesto (prueba) | forma (val) | color (val) |
|---|---|---|---|---|---|---|---|---|
| 42 | 74 | 55/164 = 33.5 % [26.8 %–41.1 %] | 106/106 = 100.0 % [96.5 %–100.0 %] | 55/164 = 33.5 % [26.8 %–41.1 %] | 5/164 (3.0 %) | 4.7 % | 58/96 = 60.4 % [50.4 %–69.6 %] | 87/87 = 100.0 % [95.8 %–100.0 %] |
| 0 | 41 | 64/164 = 39.0 % [31.9 %–46.7 %] | 106/106 = 100.0 % [96.5 %–100.0 %] | 64/164 = 39.0 % [31.9 %–46.7 %] | 16/164 (9.8 %) | 9.4 % | 47/96 = 49.0 % [39.2 %–58.8 %] | 86/87 = 98.9 % [93.8 %–99.8 %] |
| 1 | 52 | 64/164 = 39.0 % [31.9 %–46.7 %] | 99/106 = 93.4 % [87.0 %–96.8 %] | 64/164 = 39.0 % [31.9 %–46.7 %] | 2/164 (1.2 %) | 6.6 % | 56/96 = 58.3 % [48.3 %–67.7 %] | 87/87 = 100.0 % [95.8 %–100.0 %] |

## Anexo D — semilla 0

**Nivel de evidencia:** variabilidad; prueba reutilizada (declarado)

- Rótulo: modelo de evaluación (entrenado solo con train; época y umbrales elegidos con validation; prueba reservada evaluada una vez).
- Semilla 0; épocas ejecutadas 56, mejor época (validación) **41**; 244.9 s de entrenamiento.
- Subconjuntos: `{"train": {"recortes": 445, "fotos": 423}, "validation": {"recortes": 96, "fotos": 94}, "test": {"recortes": 164, "fotos": 140, "sesiones": ["sesion_10"]}}`.
- Pesos de clase: `{"forma": {"cubo": 0.9118852459016393, "cilindro": 0.967391304347826, "prisma_triangular": 0.8240740740740741, "no_objetivo": 1.523972602739726}, "color": {"rojo": 0.37237237237237236, "verde": 6.888888888888889, "azul": 5.904761904761905}}`.
- Prueba válida como reservada: **False** (reutilización declarada: semilla de variabilidad pre-registrada (0); la prueba ya se miró con la semilla principal; no se ajusta nada con ella).

**Exactitudes en la PRUEBA RESERVADA** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 64/164 = 39.0 % [31.9 %–46.7 %] | 106/106 = 100.0 % [96.5 %–100.0 %] | 64/164 = 39.0 % [31.9 %–46.7 %] |
| rojo | 30/49 = 61.2 % [47.2 %–73.6 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 30/49 = 61.2 % [47.2 %–73.6 %] |
| verde | 16/37 = 43.2 % [28.7 %–59.1 %] | 37/37 = 100.0 % [90.6 %–100.0 %] | 16/37 = 43.2 % [28.7 %–59.1 %] |
| azul | 4/20 = 20.0 % [8.1 %–41.6 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 4/20 = 20.0 % [8.1 %–41.6 %] |

**Exactitudes en VALIDACIÓN** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 47/96 = 49.0 % [39.2 %–58.8 %] | 86/87 = 98.9 % [93.8 %–99.8 %] | 46/96 = 47.9 % [38.2 %–57.8 %] |
| rojo | 37/65 = 56.9 % [44.8 %–68.2 %] | 64/65 = 98.5 % [91.8 %–99.7 %] | 36/65 = 55.4 % [43.3 %–66.8 %] |
| verde | 1/7 = 14.3 % [2.6 %–51.3 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 1/7 = 14.3 % [2.6 %–51.3 %] |
| azul | 0/15 = 0.0 % [0.0 %–20.4 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] |

### Prueba reservada (umbrales de validación)

Umbrales — forma: confianza 0.62 · margen 0.40; color: confianza 0.89 · margen 0.80.

#### Forma

Exactitud argmax 39.0 % (n = 164).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 20 | 10 | 11 | 1 | 0 |
| cilindro | 10 | 13 | 12 | 4 | 0 |
| prisma_triangular | 7 | 0 | 17 | 1 | 0 |
| no_objetivo | 0 | 0 | 44 | 14 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 2 | 6 | 1 | 0 | 33 |
| cilindro | 0 | 5 | 4 | 2 | 28 |
| prisma_triangular | 1 | 0 | 3 | 0 | 21 |
| no_objetivo | 0 | 0 | 12 | 11 | 35 |

#### Color (solo positivos)

n = 106; exactitud argmax 100.0 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 37 | 0 | 0 |
| azul | 0 | 0 | 20 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 36 | 0 | 1 |
| azul | 0 | 0 | 6 | 14 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 49/49 = 100.0 % [92.7 %–100.0 %] | 0/49 = 0.0 % [0.0 %–7.3 %] |
| verde | 36/37 = 97.3 % [86.2 %–99.5 %] | 0/37 = 0.0 % [0.0 %–9.4 %] |
| azul | 6/20 = 30.0 % [14.5 %–51.9 %] | 0/20 = 0.0 % [0.0 %–16.1 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 144; correctas 50 → recobrado compuesto 47.2 %
- **Falsas confirmaciones compuestas: 94 (57.3 %)** = negativo como figura 44 + forma equivocada 50 + solo color equivocado 0
- Negativos rechazados 14 · desconocidas 0

**A umbrales**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 26; correctas 10 → recobrado compuesto 9.4 %
- **Falsas confirmaciones compuestas: 16 (9.8 %)** = negativo como figura 4 + forma equivocada 12 + solo color equivocado 0
- Negativos rechazados 11 · desconocidas 125

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 17 | 1/17 = 5.9 % [1.0 %–27.0 %] | 6/17 = 35.3 % [17.3 %–58.7 %] | 2 | 1/2 = 50.0 % [9.5 %–90.5 %] |
| cubo verde | 17 | 1/17 = 5.9 % [1.0 %–27.0 %] | 1/17 = 5.9 % [1.0 %–27.0 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| cubo azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| cilindro rojo | 16 | 5/16 = 31.2 % [14.2 %–55.6 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 11 | 6/11 = 54.5 % [28.0 %–78.7 %] |
| cilindro verde | 15 | 0/15 = 0.0 % [0.0 %–20.4 %] | 4/15 = 26.7 % [10.9 %–52.0 %] | 0 | n = 0 |
| cilindro azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| prisma_triangular rojo | 16 | 3/16 = 18.8 % [6.6 %–43.0 %] | 1/16 = 6.2 % [1.1 %–28.3 %] | 3 | 0/3 = 0.0 % [0.0 %–56.1 %] |
| prisma_triangular verde | 5 | 0/5 = 0.0 % [0.0 %–43.4 %] | 0/5 = 0.0 % [0.0 %–43.4 %] | 5 | 5/5 = 100.0 % [56.6 %–100.0 %] |
| prisma_triangular azul | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 4 | 4/4 = 100.0 % [51.0 %–100.0 %] |
| no_objetivo | 58 | 11/58 = 19.0 % [10.9 %–30.9 %] | 4/58 = 6.9 % [2.7 %–16.4 %] | 13 | 2/13 = 15.4 % [4.3 %–42.2 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 16 | 15/16 = 93.8 % [71.7 %–98.9 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 1/16 = 6.2 % [1.1 %–28.3 %] | 1 | {'hsv_rojo': 48, 'hsv_sin_opinion': 1} |
| verde | 6 | 6/6 = 100.0 % [61.0 %–100.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 | {'hsv_verde': 36, 'hsv_sin_opinion': 1} |
| azul | 4 | 4/4 = 100.0 % [51.0 %–100.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 | {'hsv_azul': 20} |

**Compuesta a umbrales CON veto HSV**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 25; correctas 9 → recobrado compuesto 8.5 %
- **Falsas confirmaciones compuestas: 16 (9.8 %)** = negativo como figura 4 + forma equivocada 12 + solo color equivocado 0
- Negativos rechazados 11 · desconocidas 126

#### Consenso N/M simulado (votos forma+color)

3/5: 124 ventanas; estados {'confirmada': 9, 'confirmada_erronea': 7, 'incierta': 106, 'confirmada_correcta': 2, 'rechazada': 9}; tasa de confirmación errónea 5.6 %; confirmación correcta 2.9 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en la prueba reservada: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 104/106 = 98.1 % [93.4 %–99.5 %] | {'rojo': 48, 'verde': 40, 'azul': 68, 'sin_opinion': 8} | 16 (9.8 %) | 8.5 % |
| lab_seg_kmeans | 106/106 = 100.0 % [96.5 %–100.0 %] | {'rojo': 55, 'verde': 41, 'azul': 67, 'sin_opinion': 1} | 16 (9.8 %) | 9.4 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 16 | 15/16 = 93.8 % [71.7 %–98.9 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 1/16 = 6.2 % [1.1 %–28.3 %] | 1 |
| actual | verde | 6 | 6/6 = 100.0 % [61.0 %–100.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 |
| actual | azul | 4 | 4/4 = 100.0 % [51.0 %–100.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 |
| lab_seg_kmeans | rojo | 16 | 16/16 = 100.0 % [80.6 %–100.0 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 0 |
| lab_seg_kmeans | verde | 6 | 6/6 = 100.0 % [61.0 %–100.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 |
| lab_seg_kmeans | azul | 4 | 4/4 = 100.0 % [51.0 %–100.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 48/49 = 98.0 % [89.3 %–99.6 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 1/49 = 2.0 % [0.4 %–10.7 %] | 1 (1) |
| actual | verde | 37 | 37/37 = 100.0 % [90.6 %–100.0 %] | 36/37 = 97.3 % [86.2 %–99.5 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 1/37 = 2.7 % [0.5 %–13.8 %] | 0 (0) |
| actual | azul | 20 | 20/20 = 100.0 % [83.9 %–100.0 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 (0) |
| lab_seg_kmeans | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0 (0) |
| lab_seg_kmeans | verde | 37 | 37/37 = 100.0 % [90.6 %–100.0 %] | 37/37 = 100.0 % [90.6 %–100.0 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 0/37 = 0.0 % [0.0 %–9.4 %] | 0 (0) |
| lab_seg_kmeans | azul | 20 | 20/20 = 100.0 % [83.9 %–100.0 %] | 20/20 = 100.0 % [83.9 %–100.0 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 (0) |

### Validación (donde se eligieron época y umbrales)

Umbrales — forma: confianza 0.62 · margen 0.40; color: confianza 0.89 · margen 0.80.

- Regla forma: max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- Regla color: max recobrado compuesto con FC compuesta ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- `min_crop_px` = 28 (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado).

#### Forma

Exactitud argmax 49.0 % (n = 96).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 10 | 5 | 15 | 1 | 0 |
| cilindro | 4 | 7 | 16 | 3 | 0 |
| prisma_triangular | 3 | 1 | 21 | 1 | 0 |
| no_objetivo | 0 | 0 | 0 | 9 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 0 | 0 | 0 | 0 | 31 |
| cilindro | 0 | 1 | 1 | 0 | 28 |
| prisma_triangular | 0 | 0 | 18 | 0 | 8 |
| no_objetivo | 0 | 0 | 0 | 6 | 3 |

#### Color (solo positivos)

n = 87; exactitud argmax 98.9 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 64 | 0 | 1 | 0 |
| verde | 0 | 7 | 0 | 0 |
| azul | 0 | 0 | 15 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 63 | 0 | 0 | 2 |
| verde | 0 | 7 | 0 | 0 |
| azul | 0 | 0 | 15 | 0 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 63/65 = 96.9 % [89.5 %–99.2 %] | 0/65 = 0.0 % [0.0 %–5.6 %] |
| verde | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] |
| azul | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 82; correctas 37 → recobrado compuesto 42.5 %
- **Falsas confirmaciones compuestas: 45 (46.9 %)** = negativo como figura 0 + forma equivocada 44 + solo color equivocado 1
- Negativos rechazados 9 · desconocidas 0

**A umbrales**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 20; correctas 19 → recobrado compuesto 21.8 %
- **Falsas confirmaciones compuestas: 1 (1.0 %)** = negativo como figura 0 + forma equivocada 1 + solo color equivocado 0
- Negativos rechazados 6 · desconocidas 70

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 20 | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 | n = 0 |
| cubo verde | 2 | 0/2 = 0.0 % [0.0 %–65.8 %] | 0/2 = 0.0 % [0.0 %–65.8 %] | 0 | n = 0 |
| cubo azul | 9 | 0/9 = 0.0 % [0.0 %–29.9 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 0 | n = 0 |
| cilindro rojo | 20 | 1/20 = 5.0 % [0.9 %–23.6 %] | 1/20 = 5.0 % [0.9 %–23.6 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| cilindro verde | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 | n = 0 |
| cilindro azul | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 | n = 0 |
| prisma_triangular rojo | 25 | 17/25 = 68.0 % [48.4 %–82.8 %] | 0/25 = 0.0 % [0.0 %–13.3 %] | 18 | 1/18 = 5.6 % [1.0 %–25.8 %] |
| prisma_triangular verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] |
| prisma_triangular azul | 0 | n = 0 | n = 0 | 0 | n = 0 |
| no_objetivo | 9 | 6/9 = 66.7 % [35.4 %–87.9 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 19 | 0/19 = 0.0 % [0.0 %–16.8 %] | 19/19 = 100.0 % [83.2 %–100.0 %] | 0/19 = 0.0 % [0.0 %–16.8 %] | 19 | {'hsv_rojo': 22, 'hsv_azul': 43} |
| verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 | {'hsv_verde': 7} |
| azul | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_azul': 15} |

**Compuesta a umbrales CON veto HSV**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 1; correctas 1 → recobrado compuesto 1.1 %
- **Falsas confirmaciones compuestas: 0 (0.0 %)** = negativo como figura 0 + forma equivocada 0 + solo color equivocado 0
- Negativos rechazados 6 · desconocidas 89

#### Consenso N/M simulado (votos forma+color)

3/5: 42 ventanas; estados {'incierta': 31, 'confirmada': 11, 'confirmada_correcta': 11}; tasa de confirmación errónea 0.0 %; confirmación correcta 26.2 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en validación: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 44/87 = 50.6 % [40.3 %–60.8 %] | {'rojo': 22, 'azul': 66, 'sin_opinion': 1, 'verde': 7} | 0 (0.0 %) | 1.1 % |
| lab_seg_kmeans | 87/87 = 100.0 % [95.8 %–100.0 %] | {'rojo': 74, 'azul': 15, 'verde': 7} | 1 (1.0 %) | 21.8 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 19 | 0/19 = 0.0 % [0.0 %–16.8 %] | 19/19 = 100.0 % [83.2 %–100.0 %] | 0/19 = 0.0 % [0.0 %–16.8 %] | 19 |
| actual | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| actual | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | rojo | 19 | 19/19 = 100.0 % [83.2 %–100.0 %] | 0/19 = 0.0 % [0.0 %–16.8 %] | 0/19 = 0.0 % [0.0 %–16.8 %] | 0 |
| lab_seg_kmeans | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| lab_seg_kmeans | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 64 | 64/64 = 100.0 % [94.3 %–100.0 %] | 22/64 = 34.4 % [23.9 %–46.6 %] | 42/64 = 65.6 % [53.4 %–76.1 %] | 0/64 = 0.0 % [0.0 %–5.7 %] | 42 (42) |
| actual | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| actual | azul | 16 | 15/16 = 93.8 % [71.7 %–98.9 %] | 16/16 = 100.0 % [80.6 %–100.0 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 0 (0) |
| lab_seg_kmeans | rojo | 64 | 64/64 = 100.0 % [94.3 %–100.0 %] | 64/64 = 100.0 % [94.3 %–100.0 %] | 0/64 = 0.0 % [0.0 %–5.7 %] | 0/64 = 0.0 % [0.0 %–5.7 %] | 0 (0) |
| lab_seg_kmeans | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| lab_seg_kmeans | azul | 16 | 15/16 = 93.8 % [71.7 %–98.9 %] | 15/16 = 93.8 % [71.7 %–98.9 %] | 1/16 = 6.2 % [1.1 %–28.3 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 1 (0) |

Estimador `lab_seg_kmeans`: `{"estimador": "lab_seg_kmeans", "config": {"space": "lab", "seg_mode": "lab_kmeans", "white_balance": "none", "clahe_v": false}, "calibrado_con": {"rojo": 333, "verde": 18, "azul": 21}, "nota": "calibración ajustada solo con recortes positivos del subconjunto train"}`.

## Anexo D — semilla 1

**Nivel de evidencia:** variabilidad; prueba reutilizada (declarado)

- Rótulo: modelo de evaluación (entrenado solo con train; época y umbrales elegidos con validation; prueba reservada evaluada una vez).
- Semilla 1; épocas ejecutadas 67, mejor época (validación) **52**; 290.8 s de entrenamiento.
- Subconjuntos: `{"train": {"recortes": 445, "fotos": 423}, "validation": {"recortes": 96, "fotos": 94}, "test": {"recortes": 164, "fotos": 140, "sesiones": ["sesion_10"]}}`.
- Pesos de clase: `{"forma": {"cubo": 0.9118852459016393, "cilindro": 0.967391304347826, "prisma_triangular": 0.8240740740740741, "no_objetivo": 1.523972602739726}, "color": {"rojo": 0.37237237237237236, "verde": 6.888888888888889, "azul": 5.904761904761905}}`.
- Prueba válida como reservada: **False** (reutilización declarada: semilla de variabilidad pre-registrada (1); la prueba ya se miró con la semilla principal; no se ajusta nada con ella).

**Exactitudes en la PRUEBA RESERVADA** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 64/164 = 39.0 % [31.9 %–46.7 %] | 99/106 = 93.4 % [87.0 %–96.8 %] | 64/164 = 39.0 % [31.9 %–46.7 %] |
| rojo | 31/49 = 63.3 % [49.3 %–75.3 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 31/49 = 63.3 % [49.3 %–75.3 %] |
| verde | 14/37 = 37.8 % [24.1 %–53.9 %] | 37/37 = 100.0 % [90.6 %–100.0 %] | 14/37 = 37.8 % [24.1 %–53.9 %] |
| azul | 4/20 = 20.0 % [8.1 %–41.6 %] | 13/20 = 65.0 % [43.3 %–81.9 %] | 4/20 = 20.0 % [8.1 %–41.6 %] |

**Exactitudes en VALIDACIÓN** (argmax, sin rechazo; argmax sin rechazo; compuesta = forma y color correctos en positivos, forma (no_objetivo) correcta en negativos)

| | forma | color (positivos) | compuesta |
|---|---|---|---|
| global | 56/96 = 58.3 % [48.3 %–67.7 %] | 87/87 = 100.0 % [95.8 %–100.0 %] | 56/96 = 58.3 % [48.3 %–67.7 %] |
| rojo | 45/65 = 69.2 % [57.2 %–79.1 %] | 65/65 = 100.0 % [94.4 %–100.0 %] | 45/65 = 69.2 % [57.2 %–79.1 %] |
| verde | 2/7 = 28.6 % [8.2 %–64.1 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 2/7 = 28.6 % [8.2 %–64.1 %] |
| azul | 0/15 = 0.0 % [0.0 %–20.4 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] |

### Prueba reservada (umbrales de validación)

Umbrales — forma: confianza 0.71 · margen 0.50; color: confianza 0.93 · margen 0.85.

#### Forma

Exactitud argmax 39.0 % (n = 164).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 18 | 10 | 13 | 1 | 0 |
| cilindro | 5 | 12 | 14 | 8 | 0 |
| prisma_triangular | 5 | 0 | 19 | 1 | 0 |
| no_objetivo | 5 | 0 | 38 | 15 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 0 | 1 | 0 | 0 | 41 |
| cilindro | 0 | 1 | 1 | 1 | 36 |
| prisma_triangular | 0 | 0 | 6 | 0 | 19 |
| no_objetivo | 0 | 0 | 0 | 10 | 48 |

#### Color (solo positivos)

n = 106; exactitud argmax 93.4 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 37 | 0 | 0 |
| azul | 0 | 7 | 13 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 36 | 0 | 1 |
| azul | 0 | 0 | 5 | 15 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 49/49 = 100.0 % [92.7 %–100.0 %] | 0/49 = 0.0 % [0.0 %–7.3 %] |
| verde | 36/37 = 97.3 % [86.2 %–99.5 %] | 0/37 = 0.0 % [0.0 %–9.4 %] |
| azul | 5/20 = 25.0 % [11.2 %–46.9 %] | 0/20 = 0.0 % [0.0 %–16.1 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 139; correctas 49 → recobrado compuesto 46.2 %
- **Falsas confirmaciones compuestas: 90 (54.9 %)** = negativo como figura 43 + forma equivocada 47 + solo color equivocado 0
- Negativos rechazados 15 · desconocidas 0

**A umbrales**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 9; correctas 7 → recobrado compuesto 6.6 %
- **Falsas confirmaciones compuestas: 2 (1.2 %)** = negativo como figura 0 + forma equivocada 2 + solo color equivocado 0
- Negativos rechazados 10 · desconocidas 144

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 17 | 0/17 = 0.0 % [0.0 %–18.4 %] | 1/17 = 5.9 % [1.0 %–27.0 %] | 0 | n = 0 |
| cubo verde | 17 | 0/17 = 0.0 % [0.0 %–18.4 %] | 0/17 = 0.0 % [0.0 %–18.4 %] | 0 | n = 0 |
| cubo azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| cilindro rojo | 16 | 1/16 = 6.2 % [1.1 %–28.3 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 2 | 1/2 = 50.0 % [9.5 %–90.5 %] |
| cilindro verde | 15 | 0/15 = 0.0 % [0.0 %–20.4 %] | 1/15 = 6.7 % [1.2 %–29.8 %] | 0 | n = 0 |
| cilindro azul | 8 | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | n = 0 |
| prisma_triangular rojo | 16 | 6/16 = 37.5 % [18.5 %–61.4 %] | 0/16 = 0.0 % [0.0 %–19.4 %] | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] |
| prisma_triangular verde | 5 | 0/5 = 0.0 % [0.0 %–43.4 %] | 0/5 = 0.0 % [0.0 %–43.4 %] | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] |
| prisma_triangular azul | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 0/4 = 0.0 % [0.0 %–49.0 %] | 0 | n = 0 |
| no_objetivo | 58 | 10/58 = 17.2 % [9.6 %–28.9 %] | 0/58 = 0.0 % [0.0 %–6.2 %] | 11 | 1/11 = 9.1 % [1.6 %–37.7 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 8 | 8/8 = 100.0 % [67.6 %–100.0 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 | {'hsv_rojo': 48, 'hsv_sin_opinion': 1} |
| verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 | {'hsv_verde': 36, 'hsv_sin_opinion': 1} |
| azul | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_azul': 20} |

**Compuesta a umbrales CON veto HSV**

- Positivos 106 · negativos 58 · total 164
- «forma color» aceptadas: 9; correctas 7 → recobrado compuesto 6.6 %
- **Falsas confirmaciones compuestas: 2 (1.2 %)** = negativo como figura 0 + forma equivocada 2 + solo color equivocado 0
- Negativos rechazados 10 · desconocidas 144

#### Consenso N/M simulado (votos forma+color)

3/5: 124 ventanas; estados {'incierta': 114, 'confirmada': 1, 'confirmada_correcta': 1, 'rechazada': 9}; tasa de confirmación errónea 0.0 %; confirmación correcta 1.4 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en la prueba reservada: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 104/106 = 98.1 % [93.4 %–99.5 %] | {'rojo': 48, 'verde': 40, 'azul': 68, 'sin_opinion': 8} | 2 (1.2 %) | 6.6 % |
| lab_seg_kmeans | 106/106 = 100.0 % [96.5 %–100.0 %] | {'rojo': 55, 'verde': 41, 'azul': 67, 'sin_opinion': 1} | 2 (1.2 %) | 6.6 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 8 | 8/8 = 100.0 % [67.6 %–100.0 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 |
| actual | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| actual | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | rojo | 8 | 8/8 = 100.0 % [67.6 %–100.0 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0/8 = 0.0 % [0.0 %–32.4 %] | 0 |
| lab_seg_kmeans | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| lab_seg_kmeans | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 48/49 = 98.0 % [89.3 %–99.6 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 1/49 = 2.0 % [0.4 %–10.7 %] | 1 (1) |
| actual | verde | 44 | 37/44 = 84.1 % [70.6 %–92.1 %] | 36/44 = 81.8 % [68.0 %–90.5 %] | 7/44 = 15.9 % [7.9 %–29.4 %] | 1/44 = 2.3 % [0.4 %–11.8 %] | 0 (0) |
| actual | azul | 13 | 13/13 = 100.0 % [77.2 %–100.0 %] | 13/13 = 100.0 % [77.2 %–100.0 %] | 0/13 = 0.0 % [0.0 %–22.8 %] | 0/13 = 0.0 % [0.0 %–22.8 %] | 0 (0) |
| lab_seg_kmeans | rojo | 49 | 49/49 = 100.0 % [92.7 %–100.0 %] | 49/49 = 100.0 % [92.7 %–100.0 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0/49 = 0.0 % [0.0 %–7.3 %] | 0 (0) |
| lab_seg_kmeans | verde | 44 | 37/44 = 84.1 % [70.6 %–92.1 %] | 37/44 = 84.1 % [70.6 %–92.1 %] | 7/44 = 15.9 % [7.9 %–29.4 %] | 0/44 = 0.0 % [0.0 %–8.0 %] | 0 (0) |
| lab_seg_kmeans | azul | 13 | 13/13 = 100.0 % [77.2 %–100.0 %] | 13/13 = 100.0 % [77.2 %–100.0 %] | 0/13 = 0.0 % [0.0 %–22.8 %] | 0/13 = 0.0 % [0.0 %–22.8 %] | 0 (0) |

### Validación (donde se eligieron época y umbrales)

Umbrales — forma: confianza 0.71 · margen 0.50; color: confianza 0.93 · margen 0.85.

- Regla forma: max recobrado de formas con fc_rate ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- Regla color: max recobrado compuesto con FC compuesta ≤ objetivo; empates ⇒ umbrales más altos (objetivo cumplido: True).
- `min_crop_px` = 28 (menor corte con fc_rate ≤ objetivo y sin extrapolar por debajo del p5 observado).

#### Forma

Exactitud argmax 58.3 % (n = 96).

**Matriz de forma (argmax)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 15 | 3 | 11 | 2 | 0 |
| cilindro | 11 | 8 | 9 | 2 | 0 |
| prisma_triangular | 0 | 2 | 24 | 0 | 0 |
| no_objetivo | 0 | 0 | 0 | 9 | 0 |

**Matriz de forma (a umbrales)** (filas: verdad; columnas: predicción)

| | cubo | cilindro | prisma_triangular | no_objetivo | desconocido |
|---|---|---|---|---|---|
| cubo | 0 | 0 | 0 | 0 | 31 |
| cilindro | 0 | 2 | 1 | 0 | 27 |
| prisma_triangular | 0 | 0 | 20 | 0 | 6 |
| no_objetivo | 0 | 0 | 0 | 7 | 2 |

#### Color (solo positivos)

n = 87; exactitud argmax 100.0 %.

**Matriz de color (argmax)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 65 | 0 | 0 | 0 |
| verde | 0 | 7 | 0 | 0 |
| azul | 0 | 0 | 15 | 0 |

**Matriz de color (a umbrales de color)** (filas: verdad; columnas: predicción)

| | rojo | verde | azul | desconocido |
|---|---|---|---|---|
| rojo | 65 | 0 | 0 | 0 |
| verde | 0 | 7 | 0 | 0 |
| azul | 0 | 0 | 15 | 0 |

| color | recobrado [IC95] | aceptado con otro color [IC95] |
|---|---|---|
| rojo | 65/65 = 100.0 % [94.4 %–100.0 %] | 0/65 = 0.0 % [0.0 %–5.6 %] |
| verde | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] |
| azul | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] |

#### Compuesta («forma color»)

**Argmax (sin rechazo)**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 83; correctas 47 → recobrado compuesto 54.0 %
- **Falsas confirmaciones compuestas: 36 (37.5 %)** = negativo como figura 0 + forma equivocada 36 + solo color equivocado 0
- Negativos rechazados 9 · desconocidas 0

**A umbrales**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 23; correctas 22 → recobrado compuesto 25.3 %
- **Falsas confirmaciones compuestas: 1 (1.0 %)** = negativo como figura 0 + forma equivocada 1 + solo color equivocado 0
- Negativos rechazados 7 · desconocidas 66

Por combinación (a umbrales):

| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | aceptadas como esta | de ellas erróneas [IC95] |
|---|---|---|---|---|---|
| cubo rojo | 20 | 0/20 = 0.0 % [0.0 %–16.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 0 | n = 0 |
| cubo verde | 2 | 0/2 = 0.0 % [0.0 %–65.8 %] | 0/2 = 0.0 % [0.0 %–65.8 %] | 0 | n = 0 |
| cubo azul | 9 | 0/9 = 0.0 % [0.0 %–29.9 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 0 | n = 0 |
| cilindro rojo | 20 | 2/20 = 10.0 % [2.8 %–30.1 %] | 0/20 = 0.0 % [0.0 %–16.1 %] | 2 | 0/2 = 0.0 % [0.0 %–65.8 %] |
| cilindro verde | 4 | 0/4 = 0.0 % [0.0 %–49.0 %] | 1/4 = 25.0 % [4.6 %–69.9 %] | 0 | n = 0 |
| cilindro azul | 6 | 0/6 = 0.0 % [0.0 %–39.0 %] | 0/6 = 0.0 % [0.0 %–39.0 %] | 0 | n = 0 |
| prisma_triangular rojo | 25 | 20/25 = 80.0 % [60.9 %–91.1 %] | 0/25 = 0.0 % [0.0 %–13.3 %] | 20 | 0/20 = 0.0 % [0.0 %–16.1 %] |
| prisma_triangular verde | 1 | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] |
| prisma_triangular azul | 0 | n = 0 | n = 0 | 0 | n = 0 |
| no_objetivo | 9 | 7/9 = 77.8 % [45.3 %–93.7 %] | 0/9 = 0.0 % [0.0 %–29.9 %] | 7 | 0/7 = 0.0 % [0.0 %–35.4 %] |

_Los n son pequeños (sobre todo verde y azul): los intervalos son anchos y una diferencia de pocos puntos no es significativa._

#### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)

| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |
|---|---|---|---|---|---|---|
| rojo | 22 | 2/22 = 9.1 % [2.5 %–27.8 %] | 20/22 = 90.9 % [72.2 %–97.5 %] | 0/22 = 0.0 % [0.0 %–14.9 %] | 20 | {'hsv_rojo': 22, 'hsv_azul': 43} |
| verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 | {'hsv_verde': 7} |
| azul | 0 | n = 0 | n = 0 | n = 0 | 0 | {'hsv_azul': 15} |

**Compuesta a umbrales CON veto HSV**

- Positivos 87 · negativos 9 · total 96
- «forma color» aceptadas: 3; correctas 2 → recobrado compuesto 2.3 %
- **Falsas confirmaciones compuestas: 1 (1.0 %)** = negativo como figura 0 + forma equivocada 1 + solo color equivocado 0
- Negativos rechazados 7 · desconocidas 86

#### Consenso N/M simulado (votos forma+color)

3/5: 42 ventanas; estados {'incierta': 29, 'confirmada': 13, 'confirmada_correcta': 13}; tasa de confirmación errónea 0.0 %; confirmación correcta 31.0 %. ventanas de M fotos consecutivas por (grupo, forma, color); aproximación.

### HSV en validación: dos estimadores

| estimador | exactitud HSV en positivos [IC95] | opiniones | FC compuesta con veto | recobrado compuesto con veto |
|---|---|---|---|---|
| actual | 44/87 = 50.6 % [40.3 %–60.8 %] | {'rojo': 22, 'azul': 66, 'sin_opinion': 1, 'verde': 7} | 1 (1.0 %) | 2.3 % |
| lab_seg_kmeans | 87/87 = 100.0 % [95.8 %–100.0 %] | {'rojo': 74, 'azul': 15, 'verde': 7} | 1 (1.0 %) | 25.3 % |

Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto `{'rojo': True, 'verde': False, 'azul': False}` (sin cambiar `DEFAULT_VETO`):

| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas |
|---|---|---|---|---|---|---|
| actual | rojo | 22 | 2/22 = 9.1 % [2.5 %–27.8 %] | 20/22 = 90.9 % [72.2 %–97.5 %] | 0/22 = 0.0 % [0.0 %–14.9 %] | 20 |
| actual | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| actual | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |
| lab_seg_kmeans | rojo | 22 | 22/22 = 100.0 % [85.1 %–100.0 %] | 0/22 = 0.0 % [0.0 %–14.9 %] | 0/22 = 0.0 % [0.0 %–14.9 %] | 0 |
| lab_seg_kmeans | verde | 1 | 1/1 = 100.0 % [20.7 %–100.0 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0/1 = 0.0 % [0.0 %–79.3 %] | 0 |
| lab_seg_kmeans | azul | 0 | n = 0 | n = 0 | n = 0 | 0 |

Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin compuerta de forma):

| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide [IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN correcta) |
|---|---|---|---|---|---|---|---|
| actual | rojo | 65 | 65/65 = 100.0 % [94.4 %–100.0 %] | 22/65 = 33.8 % [23.5 %–46.0 %] | 43/65 = 66.2 % [54.0 %–76.5 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 43 (43) |
| actual | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| actual | azul | 15 | 15/15 = 100.0 % [79.6 %–100.0 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0 (0) |
| lab_seg_kmeans | rojo | 65 | 65/65 = 100.0 % [94.4 %–100.0 %] | 65/65 = 100.0 % [94.4 %–100.0 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 0/65 = 0.0 % [0.0 %–5.6 %] | 0 (0) |
| lab_seg_kmeans | verde | 7 | 7/7 = 100.0 % [64.6 %–100.0 %] | 7/7 = 100.0 % [64.6 %–100.0 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0/7 = 0.0 % [0.0 %–35.4 %] | 0 (0) |
| lab_seg_kmeans | azul | 15 | 15/15 = 100.0 % [79.6 %–100.0 %] | 15/15 = 100.0 % [79.6 %–100.0 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0/15 = 0.0 % [0.0 %–20.4 %] | 0 (0) |

Estimador `lab_seg_kmeans`: `{"estimador": "lab_seg_kmeans", "config": {"space": "lab", "seg_mode": "lab_kmeans", "white_balance": "none", "clahe_v": false}, "calibrado_con": {"rojo": 333, "verde": 18, "azul": 21}, "nota": "calibración ajustada solo con recortes positivos del subconjunto train"}`.

