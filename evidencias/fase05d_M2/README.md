# Evidencias M2d: CNN de forma y color (fase 1)

Fecha: 01/12/2026. Rama `feat/fase-05d-forma-color`, base `b7f1fb1` (M2c).

**Todo lo de este archivo es sintético o de software.** En la fase 1 **no se leyó el
dataset real** (a la espera de la autorización explícita del usuario). Ninguna cifra de
aquí describe el rendimiento con fotos reales ni con el robot.

## Huella del dataset (solo lectura)

Huella solo de metadatos (ruta relativa, tamaño, `mtime_ns`; sin abrir ningún archivo)
de `C:\RobotInteligente4WD\dataset`:

| momento | archivos | bytes | sha256 de la lista |
|---|---|---|---|
| inicio (01/12 12:14) | 1434 | 82 668 790 | `b237b789db5aab1e43657f13c1449fc50d219ed06f5971af3faac0da059b311a` |
| final (01/12, tras todas las pruebas) | 1434 | 82 668 790 | idéntico al inicio |

## Línea base antes de editar

`scripts/check_software.py` (entorno de la aplicación): 887 ejecutadas, 879 OK, 7 omitidas
(requieren TensorFlow), **1 fallo**:
`test_external_review.OriginalIndependenceUITests.test_original_survives_perception_failure_and_expires`
(prueba de interfaz sensible a la carga; pasa aislada). `test_window_close_stops_runner`
pasó.

## Pruebas después de M2d (probado con fixtures sintéticos)

| entorno | comando | resultado |
|---|---|---|
| aplicación | `scripts/check_software.py` | 946 ejecutadas, 933 OK, 0 fallos, 0 errores, 13 omitidas (las que requieren TensorFlow) |
| aplicación | `-m unittest tests.test_m2d_forma_color tests.test_m2d_contracts` | 47 + 6 OK, sin omisiones |
| `.venv-train` | `-m unittest discover -s tests/train -t .` | 13 OK (M2, M2c y las 6 nuevas de M2d) |

## Fixture sintético de dos cabezas

`scripts/make_fc_fixture.py` → `tests/fixtures/cnn_forma_color_fixture/` (24 807
parámetros, figuras dibujadas de 3 colores, unos segundos de entrenamiento). Paridad
Keras ↔ aplicación sobre 48 recortes de referencia:

| artefacto | cabeza de forma | cabeza de color |
|---|---|---|
| ONNX (`cv2.dnn`) | 3,6e‑7 | 5,4e‑7 |
| NumPy (`weights.npz`) | 3,1e‑7 | 6,8e‑7 |

Objetivo ≤ 1e‑6: cumplido en las dos cabezas y los dos artefactos. Exactitud sobre esos
recortes **sintéticos**: forma 93,8 %, color 100 % (no significa nada para fotos reales).

## Tubería completa con un dataset sintético (directorio temporal)

`run_forma_color` sobre 4 sesiones sintéticas (rojo, azul, verde y `sesion_10` mezclada),
10 fotos por combinación, 2 épocas y 2 semillas (42, 142): 148,6 s. Comprobado:

* `sesion_10` encontrada y **no usada** (reservada).
* 12 bloques, 5 pliegues, 120 recortes; informe con las 9 combinaciones + `no_objetivo`,
  matrices de forma y color, acuerdo CNN–HSV por color, consenso 3/5 simulado y
  variabilidad entre semillas.
* Exportación: paridad ONNX 4,2e‑7 y NumPy 3,2e‑7 (≤ 1e‑6), carga validada con
  `CNNClassifier.load`.
* Con 2 épocas el modelo no aprende (exactitud de forma 17–35 %), así que la regla de
  umbrales eligió los más altos (0,99/0,90): 0 aceptadas y 0 falsas confirmaciones. Es lo
  esperado con un modelo sin entrenar: la regla prefiere no confirmar.

El CLI `scripts/train_cnn.py --modo forma_color --max-epochs 1 --sin-exportar` sobre otro
dataset sintético temporal terminó con código 0 (21,4 s). `--mode exploratorio|final`
siguen disponibles; `--help` funciona en la consola cp1252.

## Lo que NO se probó en la fase 1

* Entrenamiento y evaluación con el dataset real (fase 2).
* Rangos HSV del montaje definitivo; el veto por defecto solo está activo para el rojo.
* Vídeo en vivo, robot, iluminación distinta: nada físico.
* El formato «bloques» de M0d (`split_sessions.json`) aún no existe: el lector es
  provisional y solo se probó con archivos sintéticos.
