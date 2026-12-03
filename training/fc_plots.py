"""Figuras de la CNN de forma y color (M2d, fase 2) dibujadas con OpenCV.

En ``.venv-train`` no hay matplotlib ni pydot/graphviz y no se instala nada:
las curvas, las matrices de confusión y el diagrama de la arquitectura se
dibujan con primitivas de OpenCV (texto ASCII: ``cv2.putText`` no dibuja
tildes). Lógica de dibujo pura: no lee el dataset ni contiene imágenes de él.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRID = (225, 225, 225)
TRAIN = (180, 90, 30)   # azul oscuro (BGR)
VAL = (40, 120, 230)    # naranja (BGR)
EXTRA = (60, 150, 60)   # verde (BGR)
FONT = cv2.FONT_HERSHEY_SIMPLEX
SHORT = {"prisma_triangular": "prisma_triang."}


def _ascii(text) -> str:
    """``cv2.putText`` solo dibuja ASCII: se quitan tildes y signos."""
    table = str.maketrans("áéíóúÁÉÍÓÚñÑü×λ·–—", "aeiouAEIOUnNuxL.--")
    return str(text).translate(table).encode("ascii", "replace").decode("ascii")


def _put(image, text, org, scale=0.45, color=BLACK, thick=1):
    cv2.putText(image, _ascii(text), (int(org[0]), int(org[1])), FONT, scale, color, thick,
                cv2.LINE_AA)


def _panel(image, box, title, series, y_range=None, y_label="", legend_bottom=False):
    """Un panel de líneas: ``series`` = [(nombre, valores, color, grosor)]."""
    x0, y0, x1, y1 = box
    cv2.rectangle(image, (x0, y0), (x1, y1), BLACK, 1)
    _put(image, title, (x0, y0 - 8), 0.5, BLACK, 1)
    usable = [(n, [v for v in vals if v is not None], c, t) for n, vals, c, t in series]
    usable = [s for s in usable if s[1]]
    if not usable:
        _put(image, "sin datos", (x0 + 10, (y0 + y1) // 2))
        return
    longest = max(len(vals) for _, vals, _, _ in series)
    if y_range is None:
        low = min(min(v) for _, v, _, _ in usable)
        high = max(max(v) for _, v, _, _ in usable)
        low = min(0.0, low)
        high = high if high > low else low + 1.0
    else:
        low, high = y_range
    for k in range(5):  # rejilla horizontal y etiquetas del eje y
        value = low + (high - low) * k / 4
        y = int(y1 - (y1 - y0) * k / 4)
        cv2.line(image, (x0 + 1, y), (x1 - 1, y), GRID, 1)
        _put(image, f"{value:.2f}", (x0 - 46, y + 4), 0.38)
    for k in range(0, longest + 1, max(1, longest // 8)):
        x = int(x0 + (x1 - x0) * (k - 1) / max(1, longest - 1)) if k else x0
        _put(image, str(max(k, 1)), (x - 4, y1 + 16), 0.38)
    _put(image, "epoca", ((x0 + x1) // 2 - 20, y1 + 32), 0.4)
    if y_label:
        _put(image, y_label, (x0 + 6, y0 + 16), 0.4)
    series = [s for s in series if any(v is not None for v in s[1])]  # sin datos: sin leyenda
    legend_y = (y1 - 10 - 16 * (len(series) - 1)) if legend_bottom else y0 + 16
    for name, vals, color, thick in series:
        pts = [(int(x0 + (x1 - x0) * j / max(1, longest - 1)),
                int(y1 - (y1 - y0) * (min(max(v, low), high) - low) / (high - low)))
               for j, v in enumerate(vals) if v is not None]
        if len(pts) >= 2:
            cv2.polylines(image, [np.array(pts, np.int32)], False, color, thick, cv2.LINE_AA)
        elif pts:
            cv2.circle(image, pts[0], 3, color, -1)
        cv2.line(image, (x1 - 190, legend_y - 4), (x1 - 160, legend_y - 4), color, thick)
        _put(image, name, (x1 - 154, legend_y), 0.4)
        legend_y += 16


def plot_training_curves(history, path, title, marker_epoch=None) -> Path:
    """Tres paneles: pérdidas, exactitud de forma y exactitud de color por época.

    ``history``: filas de ``training.fc_model.train_fc`` (con ``loss``,
    ``forma_loss``, ``color_loss``, ``val_*`` y, si hubo monitor,
    ``acc_forma_*``/``acc_color_*``). ``marker_epoch``: época elegida (línea
    vertical).
    """
    def col(key):
        return [row.get(key) for row in history]

    width, height = 1500, 520
    image = np.full((height, width, 3), 255, np.uint8)
    _put(image, title, (20, 26), 0.6, BLACK, 1)
    boxes = [(70, 70, 480, 440), (570, 70, 980, 440), (1070, 70, 1480, 440)]
    loss_series = [("entren. total", col("loss"), TRAIN, 2),
                   ("valid. total", col("val_loss"), VAL, 2),
                   ("entren. forma", col("forma_loss"), TRAIN, 1),
                   ("valid. forma", col("val_forma_loss"), VAL, 1),
                   ("entren. color", col("color_loss"), EXTRA, 1),
                   ("valid. color", col("val_color_loss"), (0, 0, 200), 1)]
    _panel(image, boxes[0], "Perdida ponderada (CE)", loss_series)
    _panel(image, boxes[1], "Exactitud de FORMA (argmax)",
           [("entrenamiento", col("acc_forma_train"), TRAIN, 2),
            ("validacion", col("acc_forma_val"), VAL, 2)], (0.0, 1.0), legend_bottom=True)
    _panel(image, boxes[2], "Exactitud de COLOR (argmax, positivos)",
           [("entrenamiento", col("acc_color_train"), TRAIN, 2),
            ("validacion", col("acc_color_val"), VAL, 2)], (0.0, 1.0), legend_bottom=True)
    if marker_epoch:
        n = len(history)
        for x0, y0, x1, y1 in boxes:
            x = int(x0 + (x1 - x0) * (marker_epoch - 1) / max(1, n - 1))
            cv2.line(image, (x, y0 + 1), (x, y1 - 1), (120, 120, 120), 1, cv2.LINE_AA)
        _put(image, f"linea gris: epoca elegida con validacion ({marker_epoch})",
             (70, 500), 0.45)
    note = ("Perdida de entrenamiento: con aumentos y dropout; exactitudes: recortes sin "
            "aumentos, modo inferencia")
    _put(image, note, (600, 500), 0.42)
    path = Path(path)
    cv2.imwrite(str(path), image)
    return path


def plot_confusion(matrix, row_labels, col_labels, path, title) -> Path:
    """Matriz de confusión con recuentos; sombreado por proporción de la fila."""
    matrix = np.asarray(matrix, dtype=int)
    rows, cols = matrix.shape
    cell_w, cell_h, left, top = 120, 56, 190, 110
    width = left + cols * cell_w + 30
    height = top + rows * cell_h + 70
    image = np.full((height, width, 3), 255, np.uint8)
    _put(image, title, (14, 28), 0.55)
    _put(image, "filas: verdad  |  columnas: prediccion  |  sombreado: fraccion de la fila",
         (14, 52), 0.42)
    for j, name in enumerate(col_labels):
        _put(image, SHORT.get(name, name)[:14], (left + j * cell_w + 6, top - 14), 0.42)
    for i, name in enumerate(row_labels):
        total = max(1, int(matrix[i].sum()))
        _put(image, f"{name[:17]} (n={int(matrix[i].sum())})",
             (8, top + i * cell_h + cell_h // 2 + 5), 0.42)
        for j in range(cols):
            frac = matrix[i, j] / total
            shade = int(255 - 170 * frac)
            x0, y0 = left + j * cell_w, top + i * cell_h
            fill = (255, shade, shade) if (i == j) else (shade, shade, 255)
            cv2.rectangle(image, (x0, y0), (x0 + cell_w, y0 + cell_h), fill, -1)
            cv2.rectangle(image, (x0, y0), (x0 + cell_w, y0 + cell_h), (150, 150, 150), 1)
            _put(image, str(int(matrix[i, j])), (x0 + cell_w // 2 - 10, y0 + cell_h // 2 + 6),
                 0.6, BLACK, 1)
    _put(image, "azul: aciertos (diagonal)  rojo: errores", (14, height - 20), 0.42)
    path = Path(path)
    cv2.imwrite(str(path), image)
    return path


def plot_architecture(layers, path, title, total_params, trainable_params) -> Path:
    """Diagrama vertical de capas con la bifurcación en dos cabezas.

    ``layers``: [(nombre, tipo, forma_salida, parámetros)] en orden; las dos
    últimas capas densas (``dense``/``color_dense``) se dibujan lado a lado.
    """
    trunk = [l for l in layers if l[0] not in ("dense", "color_dense", "forma", "color")]
    heads = {l[0]: l for l in layers if l[0] in ("dense", "color_dense")}
    box_w, box_h, gap = 460, 34, 12
    width = 1000
    height = 120 + len(trunk) * (box_h + gap) + 170
    image = np.full((height, width, 3), 255, np.uint8)
    _put(image, title, (20, 30), 0.6)
    _put(image, f"Parametros totales {total_params}  |  entrenables {trainable_params}  |  "
                "sin pesos preentrenados", (20, 56), 0.45)
    x0 = (width - box_w) // 2
    y = 80
    for name, kind, shape, params in trunk:
        color = {"Conv2D": (255, 230, 200), "BatchNormalization": (230, 245, 230),
                 "MaxPooling2D": (230, 230, 255), "InputLayer": (235, 235, 235)}.get(
                     kind, (245, 245, 245))
        cv2.rectangle(image, (x0, y), (x0 + box_w, y + box_h), color, -1)
        cv2.rectangle(image, (x0, y), (x0 + box_w, y + box_h), (110, 110, 110), 1)
        _put(image, f"{name}  [{kind}]  salida {shape}  params {params}", (x0 + 8, y + 22), 0.42)
        if y + box_h + gap < height:
            cv2.arrowedLine(image, (width // 2, y + box_h), (width // 2, y + box_h + gap),
                            (90, 90, 90), 1, tipLength=0.4)
        y += box_h + gap
    split_y = y + 20
    for k, key in enumerate(("dense", "color_dense")):
        if key not in heads:
            continue
        name, kind, shape, params = heads[key]
        hx = 70 + k * 470
        cv2.line(image, (width // 2, y - gap), (hx + 210, split_y), (90, 90, 90), 1, cv2.LINE_AA)
        cv2.rectangle(image, (hx, split_y), (hx + 420, split_y + 60), (220, 240, 255), -1)
        cv2.rectangle(image, (hx, split_y), (hx + 420, split_y + 60), (110, 110, 110), 1)
        head = ("cabeza FORMA: softmax 4 (cubo, cilindro, prisma, no_objetivo)" if key == "dense"
                else "cabeza COLOR: softmax 3 (rojo, verde, azul)")
        _put(image, head, (hx + 8, split_y + 22), 0.42)
        _put(image, f"{name} [{kind}] salida {shape} params {params}", (hx + 8, split_y + 44),
             0.42)
    _put(image, "Perdida = CE(forma) + lambda * CE(color); la cabeza de color se enmascara "
                "(peso 0) en no_objetivo", (20, height - 30), 0.45)
    path = Path(path)
    cv2.imwrite(str(path), image)
    return path
