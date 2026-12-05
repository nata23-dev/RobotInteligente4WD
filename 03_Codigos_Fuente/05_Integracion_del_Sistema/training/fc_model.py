"""Modelo de FORMA y COLOR desde cero (M2d). Solo ``.venv-train`` (TensorFlow/Keras).

Arquitectura (sin pesos preentrenados; conteo real en el informe, ≈ 25 000):

```
entrada 64×64×6  [R, G, B en [0,1] | luminancia normalizada por recorte, Sobel-x, Sobel-y]
 → 3 × [Conv 3×3 sin sesgo + BN (momento 0,9) + ReLU + MaxPool 2×2]   (16, 32, 64)
 → GlobalAveragePooling → Dropout 0,3
 → cabeza «forma»: Dense(4, softmax)   (nombre de capa ``dense``)
 → cabeza «color»: Dense(3, softmax)   (nombre de capa ``color_dense``)
```

Pérdida = CE(forma) + λ · CE(color), λ = 1 por defecto. La cabeza de color se
entrena SOLO con positivos: los ``no_objetivo`` llevan peso 0 en la cabeza de
color (``training.fc_data.head_weights``), de modo que su gradiente es nulo.
Los pesos por clase de ambas cabezas van dentro de esos pesos por muestra (Keras
3 no admite ``class_weight`` con varias salidas).

Exportación (mismo esquema que M2, sin ``tf2onnx``): BN plegada; ``weights.npz``
con ``color_kernel``/``color_bias`` además de las claves de M2; ONNX con DOS
salidas ``probs`` (forma) y ``color_probs`` (color), opset 13, que ``cv2.dnn``
carga con ``getUnconnectedOutLayersNames``.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np  # noqa: E402

from training.model import (BATCH_SIZE, BN_EPSILON, BN_MOMENTUM, DROPOUT, FILTERS,  # noqa: E402
                            LEARNING_RATE, MIN_EPOCHS, ONNX_OPSET, seed_everything)

DEFAULT_LAMBDA = 1.0
NUM_COLORS = 3
MAX_PARAMS = 100_000
SHAPE_HEAD, COLOR_HEAD = "forma", "color"


def build_fc_model(input_shape=(64, 64, 6), num_classes=4, num_colors=NUM_COLORS,
                   filters=FILTERS, dropout=DROPOUT, color_weight=DEFAULT_LAMBDA):
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape, name="entrada")
    x = inputs
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(epsilon=BN_EPSILON, momentum=BN_MOMENTUM, name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    shape_out = layers.Dense(num_classes, activation="softmax", name="dense")(x)
    color_out = layers.Dense(num_colors, activation="softmax", name="color_dense")(x)
    # Salidas con nombre estable: el diccionario de pérdidas y pesos usa estas claves.
    shape_out = layers.Identity(name=SHAPE_HEAD)(shape_out)
    color_out = layers.Identity(name=COLOR_HEAD)(color_out)
    model = keras.Model(inputs, {SHAPE_HEAD: shape_out, COLOR_HEAD: color_out},
                        name="cnn_forma_color")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={SHAPE_HEAD: "sparse_categorical_crossentropy",
              COLOR_HEAD: "sparse_categorical_crossentropy"},
        loss_weights={SHAPE_HEAD: 1.0, COLOR_HEAD: float(color_weight)},
    )
    return model


def _fit_arrays(samples):
    from training.fc_data import head_weights, targets

    y_shape, y_color, _ = targets(samples)
    w_shape, w_color, info = head_weights(samples)
    return ({SHAPE_HEAD: y_shape, COLOR_HEAD: y_color},
            {SHAPE_HEAD: w_shape, COLOR_HEAD: w_color}, info)


def _val_loss(model, x, y, w):
    """Pérdida total ponderada de validación (misma fórmula que el entrenamiento)."""
    result = model.evaluate(x, y, sample_weight=w, verbose=0, batch_size=BATCH_SIZE,
                            return_dict=True)
    return float(result["loss"]), {k: float(v) for k, v in result.items()}


def train_fc(samples, *, seed, epochs, augment_fn, val_samples=None, patience=15,
             min_epochs=MIN_EPOCHS, color_weight=DEFAULT_LAMBDA, input_shape=(64, 64, 6),
             log=None, guard=None, monitor=None):
    """Entrena con aumentos frescos por época; parada temprana por pérdida de validación.

    ``augment_fn(samples, rng) -> x``. ``guard()`` (opcional) se llama cada época
    y puede lanzar para abortar limpiamente (p. ej. memoria). ``monitor(model)``
    (opcional, fase 2) devuelve métricas extra de la época (p. ej. exactitudes
    sin aumentos); solo predice, no cambia pesos ni la parada temprana. Devuelve
    ``(modelo, historia, mejor_época, pesos_por_clase)``.
    """
    seed_everything(seed)
    model = build_fc_model(input_shape=tuple(input_shape), color_weight=color_weight)
    rng = np.random.default_rng(seed)
    y, w, info = _fit_arrays(samples)
    val = None
    if val_samples:
        vy, vw, _ = _fit_arrays(val_samples)
        vx = np.stack([s.x for s in val_samples]).astype(np.float32)
        val = (vx, vy, vw)
    history, best, waited = [], (np.inf, None, 0), 0
    for epoch in range(1, epochs + 1):
        if guard is not None:
            guard()
        x = augment_fn(samples, rng)
        result = model.fit(x, y, sample_weight=w, batch_size=BATCH_SIZE, epochs=1, verbose=0,
                           shuffle=True)
        row = {"epoch": epoch, **{k: float(v[0]) for k, v in result.history.items()}}
        if val is not None:
            loss, parts = _val_loss(model, *val)
            row.update({f"val_{k}": v for k, v in parts.items()})
            if loss < best[0] - 1e-4:
                best, waited = (loss, model.get_weights(), epoch), 0
            else:
                waited += 1
        if monitor is not None:
            row.update(monitor(model))
        history.append(row)
        if log is not None and (epoch == 1 or epoch % 10 == 0):
            log(row)
        if val is not None and waited >= patience and epoch >= min_epochs:
            break
    if best[1] is not None:
        model.set_weights(best[1])
        best_epoch = best[2]
    else:
        best_epoch = len(history)
    return model, history, best_epoch, info


def predict_fc(model, x):
    """``(probs_forma (N, 4), probs_color (N, 3))`` en ``float64``."""
    out = model.predict(np.asarray(x, dtype=np.float32), verbose=0, batch_size=BATCH_SIZE)
    return (np.asarray(out[SHAPE_HEAD], dtype=np.float64),
            np.asarray(out[COLOR_HEAD], dtype=np.float64))


def load_fc(path, input_shape=(64, 64, 6), color_weight=DEFAULT_LAMBDA):
    model = build_fc_model(input_shape=tuple(input_shape), color_weight=color_weight)
    model.load_weights(str(path))
    return model


def folded_weights_fc(model) -> dict:
    """Pesos con BN plegada: claves de M2 + ``color_kernel``/``color_bias``."""
    out = {}
    for i in range(len(FILTERS)):
        kernel = model.get_layer(f"conv{i}").get_weights()[0].astype(np.float64)
        gamma, beta, mean, var = (v.astype(np.float64)
                                  for v in model.get_layer(f"bn{i}").get_weights())
        scale = gamma / np.sqrt(var + model.get_layer(f"bn{i}").epsilon)
        out[f"conv{i}_kernel"] = (kernel * scale).astype(np.float32)
        out[f"conv{i}_bias"] = (beta - mean * scale).astype(np.float32)
    dense_k, dense_b = model.get_layer("dense").get_weights()
    color_k, color_b = model.get_layer("color_dense").get_weights()
    out.update(dense_kernel=dense_k.astype(np.float32), dense_bias=dense_b.astype(np.float32),
               color_kernel=color_k.astype(np.float32), color_bias=color_b.astype(np.float32))
    return out


def build_onnx_fc(weights: dict, input_size=64, channels=6):
    """Grafo ONNX de dos salidas equivalente a ``ai.cnn_classifier.NumpyBackend``."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    from ai.cnn_classifier import COLOR_OUTPUT, SHAPE_OUTPUT

    nodes, inits, current, i = [], [], "entrada", 0
    while f"conv{i}_kernel" in weights:
        kernel = weights[f"conv{i}_kernel"].transpose(3, 2, 0, 1)  # HWIO → OIHW
        inits.append(numpy_helper.from_array(np.ascontiguousarray(kernel, np.float32), f"W{i}"))
        inits.append(numpy_helper.from_array(weights[f"conv{i}_bias"].astype(np.float32), f"B{i}"))
        nodes.append(helper.make_node("Conv", [current, f"W{i}", f"B{i}"], [f"c{i}"],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        nodes.append(helper.make_node("MaxPool", [f"r{i}"], [f"p{i}"], kernel_shape=[2, 2],
                                      strides=[2, 2]))
        current, i = f"p{i}", i + 1
    nodes.append(helper.make_node("GlobalAveragePool", [current], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    for prefix, kernel_key, bias_key, out_name in (
        ("d", "dense_kernel", "dense_bias", SHAPE_OUTPUT),
        ("k", "color_kernel", "color_bias", COLOR_OUTPUT),
    ):
        inits.append(numpy_helper.from_array(weights[kernel_key].astype(np.float32), f"W{prefix}"))
        inits.append(numpy_helper.from_array(weights[bias_key].astype(np.float32), f"B{prefix}"))
        nodes.append(helper.make_node("Gemm", ["flat", f"W{prefix}", f"B{prefix}"],
                                      [f"logits_{prefix}"]))
        nodes.append(helper.make_node("Softmax", [f"logits_{prefix}"], [out_name], axis=1))
    graph = helper.make_graph(
        nodes, "cnn_forma_color",
        [helper.make_tensor_value_info("entrada", TensorProto.FLOAT,
                                       [1, channels, input_size, input_size])],
        [helper.make_tensor_value_info(SHAPE_OUTPUT, TensorProto.FLOAT,
                                       [1, weights["dense_kernel"].shape[1]]),
         helper.make_tensor_value_info(COLOR_OUTPUT, TensorProto.FLOAT,
                                       [1, weights["color_kernel"].shape[1]])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)],
                              producer_name="robot4wd-m2d")
    model.ir_version = 8  # compatible con el lector ONNX de OpenCV 4.12
    onnx.checker.check_model(model)
    return model


def save_onnx_fc(weights: dict, path, input_size=64, channels=6) -> None:
    import onnx

    onnx.save(build_onnx_fc(weights, input_size, channels), str(path))


def parity_fc(reference, other) -> dict:
    """Paridad de las dos cabezas: ``{"forma": …, "color": …, "max_abs_delta": …}``."""
    from training.model import parity

    shape, color = parity(reference[0], other[0]), parity(reference[1], other[1])
    return {"forma": shape, "color": color,
            "max_abs_delta": max(shape["max_abs_delta"] or 0.0, color["max_abs_delta"] or 0.0)}
