# Matriz de cobertura actual del dataset real (M18)

- **Fecha UTC:** 2026-12-04T07:41:59.279755+00:00
- **Fotos aceptadas de cámara real:** 1834 (positivas=1633, negativas=201)
- **Sesiones totales:** 13 (sesion_01, sesion_02, sesion_03, sesion_04, sesion_05, sesion_06, sesion_07, sesion_08, sesion_09, sesion_10, sesion_11, sesion_12, sesion_13)
- **Sesiones con rojo:** 10 (sesion_01, sesion_02, sesion_03, sesion_04, sesion_05, sesion_06, sesion_10, sesion_11, sesion_12, sesion_13)
- **Sesiones con verde:** 5 (sesion_08, sesion_10, sesion_11, sesion_12, sesion_13)
- **Sesiones con azul:** 5 (sesion_01, sesion_07, sesion_10, sesion_12, sesion_13)

## 1. Positivos por forma × color

| Forma | Rojo | Verde | Azul | Total |
|---|---:|---:|---:|---:|
| cubo | 210 | 152 | 189 | 551 |
| cilindro | 244 | 148 | 140 | 532 |
| prisma_triangular | 271 | 145 | 134 | 550 |

## 2. Positivos por forma × color × brillo

| Forma × Color | Oscura (<60) | Media baja (60–99) | Media alta (100–139) | Alta (≥140) |
|---|---:|---:|---:|---:|
| cubo · rojo | 12 | 132 | 39 | 27 |
| cubo · verde | 0 | 127 | 0 | 25 |
| cubo · azul | 0 | 143 | 9 | 37 |
| cilindro · rojo | 1 | 165 | 37 | 41 |
| cilindro · verde | 0 | 131 | 0 | 17 |
| cilindro · azul | 0 | 114 | 0 | 26 |
| prisma_triangular · rojo | 0 | 222 | 36 | 13 |
| prisma_triangular · verde | 0 | 124 | 0 | 21 |
| prisma_triangular · azul | 0 | 118 | 0 | 16 |

## 3. Positivos por forma × color × distancia aproximada (tamaño de recorte)

Criterio (lado mayor de caja detectada por Perception): lejos `<60 px`, media `60–119 px`, cerca `≥120 px`.

| Forma × Color | Sin caja | Lejos (<60 px) | Media (60–119 px) | Cerca (≥120 px) |
|---|---:|---:|---:|---:|
| cubo · rojo | 5 | 98 | 52 | 55 |
| cubo · verde | 0 | 27 | 4 | 121 |
| cubo · azul | 0 | 0 | 2 | 187 |
| cilindro · rojo | 20 | 142 | 30 | 52 |
| cilindro · verde | 0 | 24 | 2 | 122 |
| cilindro · azul | 0 | 0 | 0 | 140 |
| prisma_triangular · rojo | 33 | 126 | 29 | 83 |
| prisma_triangular · verde | 0 | 20 | 7 | 118 |
| prisma_triangular · azul | 0 | 0 | 0 | 134 |

## 4. Celdas vacías (n=0) y pobres (0 < n < 10) en forma × color × distancia × brillo

- **Celdas vacías (n=0):** 59 de 108 posibles (3 formas × 3 colores × 3 distancias × 4 brillos).
- **Celdas pobres (1..9):** 16.

### Celdas pobres ordenadas de menor a mayor

| Forma | Color | Distancia | Brillo | n |
|---|---|---|---|---:|
| cilindro | rojo | media | media_alta | 1 |
| cilindro | rojo | cerca_grande | oscura | 1 |
| cubo | rojo | media | oscura | 1 |
| prisma_triangular | verde | cerca_grande | alta | 1 |
| cilindro | verde | media | alta | 2 |
| cubo | azul | media | alta | 2 |
| cubo | rojo | lejos_pequeno | oscura | 2 |
| cubo | rojo | media | media_alta | 2 |
| prisma_triangular | rojo | media | alta | 2 |
| cubo | verde | media | alta | 4 |
| cubo | verde | cerca_grande | alta | 4 |
| cilindro | verde | cerca_grande | alta | 5 |
| prisma_triangular | verde | lejos_pequeno | media_baja | 7 |
| prisma_triangular | verde | media | alta | 7 |
| cubo | azul | cerca_grande | media_alta | 9 |
| cubo | rojo | cerca_grande | oscura | 9 |

## 5. Negativos (`no_objetivo`)

- **Total negativos aceptados:** 201
- **Por color y tipo:** `{"azul|candidato_coloreado": 38, "azul|objeto_rojo_ajeno": 1, "rojo|candidato_coloreado": 87, "rojo|fotografia_sin_candidato": 4, "rojo|objeto_rojo_ajeno": 17, "sin_color|candidato_coloreado": 10, "sin_color|fondo": 1, "verde|candidato_coloreado": 37, "verde|fotografia_sin_candidato": 2, "verde|objeto_rojo_ajeno": 2, "verde|otro": 2}`
- **Por brillo:** `{"alta": 19, "media_alta": 30, "media_baja": 141, "oscura": 11}`
- **Por sesión:** `{"sesion_03": 1, "sesion_04": 30, "sesion_05": 20, "sesion_06": 1, "sesion_09": 18, "sesion_10": 54, "sesion_12": 44, "sesion_13": 33}`
