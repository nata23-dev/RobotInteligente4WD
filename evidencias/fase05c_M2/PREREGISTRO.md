# M2c — Pre-registro de variantes (escrito ANTES de entrenar ninguna)

Fecha: 2026-12-01T03:09:57Z (UTC) · 30/11/2026 hora local · rama `feat/fase-05c-mejoras`
(base `8fde885`). Ninguna variante V0–V4 se había entrenado sobre fotos reales al
escribir esto; solo se habían ejecutado pruebas con datos sintéticos.

Huellas SHA-256 del código que define variantes, aumentos, ejecutor, preprocesado y
métricas en este momento:

| archivo | SHA-256 |
|---|---|
| `training/variants.py` | `7f1b6b259ed6da535a594105fdf4d66f5739490ae30da8571f449a1812bc076b` |
| `training/augment.py` | `32ff7a6988eeb751373c2c6b7b4bdc13bcf1c7701f41651631c35a68466a90e2` |
| `training/experiment.py` | `274329f7caedf9cc246a0384a85a41d49960e53a6be920eb2f560bd977d01adf` |
| `ai/preprocess.py` | `b3574b26561f2337685a4fc9e275eedd5b59dd6a721684e4108025cdad5a8790` |
| `training/metrics.py` | `c29a9faad9625e2ea591f441e366515efcb65d49835413b0dbf36ba6ace87f30` (sin cambios desde M2) |

## Datos

Caché `models/_cache_recortes/9a2d64d8902aee44` (huella completa
`9a2d64d8…6d3d4e`): 433 recortes de 413 originales aceptados, 5 sesiones.
`data_digest` y `corrections_digest` **idénticos** a los de la corrida base
`cnn-inicial_rojo-explo-20261130-1938` (mismas muestras). Contexto con margen 0,30:
con los aumentos base, 0 de 8 660 recortes aumentados de prueba salen del contexto, así
que V0 debe reproducir la base bit a bit (misma máquina, operaciones deterministas).

## Protocolo común (el de la base)

Validación cruzada dejando una sesión fuera (5 pliegues); pliegue `f` con semilla
`42 + f` (red, validación interna del 15 % por original y aumentos); máx. 80 épocas,
paciencia 15, mínimo 20, lote 16, Adam 2e‑3, BN momento 0,9, pesos por clase inversos
a la frecuencia. Misma arquitectura (3×Conv3×3+BN+ReLU+MaxPool, 16/32/64 filtros,
GAP, Dropout 0,3, Dense 4); solo cambian los canales de entrada. Sin pesos
preentrenados ni redes de terceros.

## Variantes

| | entrada (`PreprocessSpec`) | aumentos |
|---|---|---|
| V0 | pp1: gris 64×64 en [0, 1] | base (`PARAMS`) |
| V1 | `normalization="per_crop"`: (x − media)/max(desv., 0,01) | base |
| V2 | V1 + `edges="sobel"`: canales Sobel‑x/y 3×3 del canal normalizado ÷ 4 (3 canales) | base |
| V3 | la mejor entre V1 y V2 (regla de abajo) | fuertes (`STRONG_PARAMS`) |
| V4 | V3 × 3 redes (semillas base 42, 142, 242), promedio de probabilidades | fuertes |

Aumentos base (M2, sin cambios): caja ±8 %, escala 0,90–1,15, rotación ±10°, espejo
0,5, brillo ±0,20, contraste 0,7–1,4, gamma 0,7–1,5, desenfoque p 0,3 (3×3, σ 0,3–1,0),
ruido p 0,5 (σ ≤ 0,04).

Aumentos fuertes (V3/V4): caja **±15 %**, escala **0,85–1,15** recortando al azar del
contexto de margen 0,30 (lo que excede el contexto se recorta a él y se cuenta),
rotación ±10°, espejo 0,5, brillo ±0,25, contraste 0,5–1,6, gamma 0,5–2,0, desenfoque
p 0,5 (5×5, σ 0,3–1,5), ruido p 0,5 (σ ≤ 0,08). Solo en entrenamiento.

Todos los aumentos fotométricos se aplican sobre el gris en [0, 1] y después se aplica
`ai.preprocess.finish_input` (el mismo código que la aplicación).

## Regla de selección

1. Métrica: exactitud argmax **media macro** sobre las 5 sesiones excluidas (cada sesión
   pesa igual).
2. Gana la mayor; empate = iguales al redondear a 0,1 puntos ⇒ menos parámetros; si
   persiste, la variante de menor número.
3. Candidatas V0–V3. V4 se adopta solo si (a) supera a V3 en ≥ 3 puntos, (b) es también
   la mejor por la regla frente a V0–V3 (interpretación declarada: no se adopta un
   conjunto peor que una variante simple) y (c) puede empaquetarse sin cambiar los
   contratos v1 ni la validación de modelo de la aplicación. Si (a) y (b) se cumplen, se
   intenta y verifica el empaquetado antes de decidir (c); si no, V4 es resultado offline.
4. Umbrales, `min_crop_px` y consenso 3/5 de la elegida: reglas de M2 sin cambios
   (`training/metrics.py`), sobre sus predicciones fuera de pliegue.

---

## Registro de ejecución (añadido DESPUÉS; lo anterior no se modificó)

* 30/11 ~21:10: el sistema detuvo V1 por falta de memoria tras su primer pliegue (sin
  fallo del código). Por indicación del usuario, cada variante se lanzó solo con ≥ 2 GB
  libres y una a la vez; V1 reanudó sin repetir el pliegue guardado.
* Memoria libre medida antes de lanzar cada variante: V1 2 566 MB (21:28), V2 2 645 MB
  (21:32), V3 2 822 MB (21:40), V4 2 749 MB (21:52). Condición del usuario para V4
  (V1–V3 terminadas antes de las 23:30 y memoria suficiente): cumplida (V3 terminó 21:51),
  así que **V4 sí se ejecutó** (terminó 22:13).
* V3 partió de **V2** (regla: 63,7 % frente a 62,3 % de V1).
* Elección por la regla: **V3** (macro 67,7 %). V4: 63,0 % (−4,7 puntos frente a V3):
  no se adopta; queda como resultado offline. No hubo que decidir su empaquetado.
* Cambios posteriores al pre-registro, todos de **presentación** (no tocan variantes,
  aumentos, métricas ni la regla): opción `--v4-no-ejecutada` del informe (al final no
  se usó), tabla de variabilidad por semilla, tabla por origen de la caja, orden de
  secciones y redacción del motivo de V4 en `training/variants.py::final_choice`.
* Hallazgo no previsto: la misma configuración de V3 con semillas 142 y 242 da 58,3 % y
  60,6 % de exactitud macro (frente a 67,7 % con 42). Las diferencias entre V1, V2 y V3
  están dentro de ese ruido de semilla.
