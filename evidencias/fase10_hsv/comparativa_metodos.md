# Comparativa de métodos de estimación de color y calibración LOSO (M8, fase 2)

- Fecha UTC: `20261203T061120Z`
- Nivel de evidencia: **calculado sobre dataset real** (solo lectura, sin modificar dataset).
- Protocolo sin fuga: calibración **exclusivamente** en sesiones 1–9 (`sesion_01, sesion_02, sesion_03, sesion_04, sesion_05, sesion_06, sesion_07, sesion_08, sesion_09`); validación **leave-one-session-out (LOSO)** en sesiones 1–9; evaluación independiente en **`sesion_10`** (prueba reservada, nunca usada para calibrar) y reporte separado de **`sesion_11`** (aceptada en lote sin auditar, advertencia explícita).
- Nota estadística LOSO: `verde` positivo en sesiones 1–9 solo existe en `sesion_08` (n=26 con recorte); al dejar fuera `sesion_08`, el pliegue tiene 0 fotos verdes de entrenamiento y usa el prototipo `prior` (sin fuga). La verdadera prueba cruzada de `verde` calibrado ocurre en `sesion_10` (n=37 con recorte).
- Selección de combinación final (por LOSO sesiones 1–9): **`lab_seg_kmeans`** — ¿supera a la base con evidencia en LOSO y sesión 10?: **SÍ**.

## 1. Comparativa global por método (LOSO sesiones 1–9 vs prueba sesión 10 vs sesión 11*)

| Método | LOSO S1–S9 Exactitud (Wilson 95%) | LOSO Macro-F1 | LOSO Errores / Abst. | S10 Prueba Exactitud (Wilson 95%) | S10 Macro-F1 | S11* Exactitud |
|---|---|---:|---:|---|---:|---|
| base_original | 63.0% (284/451; [58.4%, 67.3%]) | 0.702 | 139 / 28 | 98.1% (104/106; [93.4%, 99.5%]) | 0.992 | 82.7% (43/52; [70.3%, 90.6%]) |
| base_ampliado_experimental | 58.3% (263/451; [53.7%, 62.8%]) | 0.668 | 108 / 80 | 96.2% (102/106; [90.7%, 98.5%]) | 0.981 | 82.7% (43/52; [70.3%, 90.6%]) |
| hsv_circular_sin_seg | 99.6% (449/451; [98.4%, 99.9%]) | 0.991 | 2 / 0 | 99.1% (105/106; [94.8%, 99.8%]) | 0.995 | 98.1% (51/52; [89.9%, 99.7%]) |
| hsv_circular_seg_otsu | 94.0% (424/451; [91.4%, 95.9%]) | 0.930 | 0 / 27 | 83.0% (88/106; [74.7%, 89.0%]) | 0.749 | 98.1% (51/52; [89.9%, 99.7%]) |
| hsv_circular_seg_kmeans | 98.7% (445/451; [97.1%, 99.4%]) | 0.994 | 0 / 6 | 98.1% (104/106; [93.4%, 99.5%]) | 0.987 | 98.1% (51/52; [89.9%, 99.7%]) |
| lab_seg_otsu | 95.6% (431/451; [93.2%, 97.1%]) | 0.933 | 0 / 20 | 84.0% (89/106; [75.8%, 89.7%]) | 0.773 | 98.1% (51/52; [89.9%, 99.7%]) |
| lab_seg_kmeans **(FINAL)** | 99.8% (450/451; [98.8%, 100.0%]) | 0.996 | 0 / 1 | 99.1% (105/106; [94.8%, 99.8%]) | 0.995 | 98.1% (51/52; [89.9%, 99.7%]) |
| combinado_seg_otsu | 95.6% (431/451; [93.2%, 97.1%]) | 0.933 | 0 / 20 | 84.0% (89/106; [75.8%, 89.7%]) | 0.773 | 98.1% (51/52; [89.9%, 99.7%]) |
| combinado_seg_kmeans | 99.8% (450/451; [98.8%, 100.0%]) | 0.996 | 0 / 1 | 99.1% (105/106; [94.8%, 99.8%]) | 0.995 | 98.1% (51/52; [89.9%, 99.7%]) |
| combinado_wb_grayworld_recorte | 74.7% (337/451; [70.5%, 78.5%]) | 0.429 | 18 / 96 | 50.9% (54/106; [41.6%, 60.3%]) | 0.463 | 63.5% (33/52; [49.9%, 75.2%]) |
| combinado_wb_grayworld_frame | 93.3% (421/451; [90.7%, 95.3%]) | 0.832 | 0 / 30 | 82.1% (87/106; [73.7%, 88.2%]) | 0.723 | 98.1% (51/52; [89.9%, 99.7%]) |
| combinado_wb_whitepatch_recorte | 93.3% (421/451; [90.7%, 95.3%]) | 0.875 | 1 / 29 | 83.0% (88/106; [74.7%, 89.0%]) | 0.749 | 96.2% (50/52; [87.0%, 98.9%]) |
| combinado_clahe_v | 95.1% (429/451; [92.7%, 96.8%]) | 0.922 | 0 / 22 | 85.8% (91/106; [78.0%, 91.2%]) | 0.816 | 98.1% (51/52; [89.9%, 99.7%]) |

*Advertencia `sesion_11`: aceptada en lote sin revisión individual; cifras solo informativas.

## 2. Precisión / Recall / F1 por color: Base (`Original`) vs Combinación final

### Validación LOSO (sesiones 1–9)

| Método | Color | n | Precisión (Wilson 95%) | Recall (Wilson 95%) | F1 | Err. | Abst. |
|---|---|---:|---|---|---:|---:|---:|
| base_original | rojo | 381 | 100.0% (214/214; [98.2%, 100.0%]) | 56.2% (214/381; [51.1%, 61.1%]) | 0.719 | 139 | 28 |
| base_original | verde | 26 | 100.0% (26/26; [87.1%, 100.0%]) | 100.0% (26/26; [87.1%, 100.0%]) | 1.000 | 0 | 0 |
| base_original | azul | 44 | 24.0% (44/183; [18.4%, 30.7%]) | 100.0% (44/44; [92.0%, 100.0%]) | 0.388 | 0 | 0 |
| lab_seg_kmeans | rojo | 381 | 100.0% (381/381; [99.0%, 100.0%]) | 100.0% (381/381; [99.0%, 100.0%]) | 1.000 | 0 | 0 |
| lab_seg_kmeans | verde | 26 | 100.0% (26/26; [87.1%, 100.0%]) | 100.0% (26/26; [87.1%, 100.0%]) | 1.000 | 0 | 0 |
| lab_seg_kmeans | azul | 44 | 100.0% (43/43; [91.8%, 100.0%]) | 97.7% (43/44; [88.2%, 99.6%]) | 0.989 | 0 | 1 |

### Prueba independiente (`sesion_10`)

| Método | Color | n | Precisión (Wilson 95%) | Recall (Wilson 95%) | F1 | Err. | Abst. |
|---|---|---:|---|---|---:|---:|---:|
| base_original | rojo | 49 | 100.0% (48/48; [92.6%, 100.0%]) | 98.0% (48/49; [89.3%, 99.6%]) | 0.990 | 0 | 1 |
| base_original | verde | 37 | 100.0% (36/36; [90.4%, 100.0%]) | 97.3% (36/37; [86.2%, 99.5%]) | 0.986 | 0 | 1 |
| base_original | azul | 20 | 100.0% (20/20; [83.9%, 100.0%]) | 100.0% (20/20; [83.9%, 100.0%]) | 1.000 | 0 | 0 |
| lab_seg_kmeans | rojo | 49 | 100.0% (49/49; [92.7%, 100.0%]) | 100.0% (49/49; [92.7%, 100.0%]) | 1.000 | 0 | 0 |
| lab_seg_kmeans | verde | 37 | 100.0% (36/36; [90.4%, 100.0%]) | 97.3% (36/37; [86.2%, 99.5%]) | 0.986 | 0 | 1 |
| lab_seg_kmeans | azul | 20 | 100.0% (20/20; [83.9%, 100.0%]) | 100.0% (20/20; [83.9%, 100.0%]) | 1.000 | 0 | 0 |

### Evaluación informativa (`sesion_11`, sin auditar)

| Método | Color | n | Precisión (Wilson 95%) | Recall (Wilson 95%) | F1 | Err. | Abst. |
|---|---|---:|---|---|---:|---:|---:|
| base_original | rojo | 48 | 100.0% (39/39; [91.0%, 100.0%]) | 81.2% (39/48; [68.1%, 89.8%]) | 0.897 | 0 | 9 |
| base_original | verde | 4 | 100.0% (4/4; [51.0%, 100.0%]) | 100.0% (4/4; [51.0%, 100.0%]) | 1.000 | 0 | 0 |
| base_original | azul | 0 | n=0 | n=0 | 0.000 | 0 | 0 |
| lab_seg_kmeans | rojo | 48 | 100.0% (48/48; [92.6%, 100.0%]) | 100.0% (48/48; [92.6%, 100.0%]) | 1.000 | 0 | 0 |
| lab_seg_kmeans | verde | 4 | 100.0% (3/3; [43.9%, 100.0%]) | 75.0% (3/4; [30.1%, 95.4%]) | 0.857 | 0 | 1 |
| lab_seg_kmeans | azul | 0 | n=0 | n=0 | 0.000 | 0 | 0 |

## 3. Matriz de confusión del método final

### LOSO sesiones 1–9

| Etiqueta \ Predicción | rojo | verde | azul | sin_opinion |
|---|---:|---:|---:|---:|
| rojo | 381 | 0 | 0 | 0 |
| verde | 0 | 26 | 0 | 0 |
| azul | 0 | 0 | 43 | 1 |

### Prueba sesión 10

| Etiqueta \ Predicción | rojo | verde | azul | sin_opinion |
|---|---:|---:|---:|---:|
| rojo | 49 | 0 | 0 | 0 |
| verde | 0 | 36 | 0 | 1 |
| azul | 0 | 0 | 20 | 0 |

## 4. Calibración derivada (sesiones 1–9) y zona de conflicto verde↔azul

- Solapamiento HSV entre intervalos P5–P95 (con margen ±2 H): **No** (`[]`).
- Zona verde↔azul en HSV: `verde H_max = 89`, `azul H_min = 99`, brecha = **9 unidades H**, distancia entre centros = **18.0 H**.
- Separación entre centros verde↔azul en CIELAB: **71.57°** (mucho más holgada que en HSV).

| Color | Intervalos HSV propuestos (P5–P95 figura) | Centro H | Centro Lab (°) | a* med | b* med | n recortes |
|---|---|---:|---:|---:|---:|---:|
| rojo | `[[149, 69, 56, 179, 174, 179]]` | 170.0 | 357.7 | 25.0 | -1.0 | 381 |
| verde | `[[79, 86, 48, 89, 224, 170]]` | 85.0 | 180.0 | -19.0 | 0.0 | 26 |
| azul | `[[99, 55, 104, 108, 137, 255]]` | 103.0 | 251.6 | -5.0 | -16.0 | 44 |
