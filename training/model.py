"""Modelo Keras, entrenamiento determinista y exportación (solo ``.venv-train``).

Arquitectura (≈ 24 000 parámetros, ver ``build_model``): 3 bloques
Conv 3×3 (sin sesgo) + BatchNorm + ReLU + MaxPool 2×2 (16, 32, 64 filtros),
promedio global, Dropout 0,3 y Dense(4, softmax). Pequeña a propósito: pocos
cientos de imágenes, CPU de 4 núcleos y una inferencia NumPy trivial.

Exportación (sin ``tf2onnx``):

* ``weights.npz``: kernels con la BatchNorm **plegada** (W·γ/√(σ²+ε), β − μ·γ/√(σ²+ε)).
* ``model.onnx``: el mismo grafo plegado construido con ``onnx.helper``
  (Conv → Relu → MaxPool ×3 → GlobalAveragePool → Flatten → Gemm → Softmax,
  opset 13, entrada NCHW 1×1×64×64), que ``cv2.dnn`` carga sin operadores raros.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import gc  # noqa: E402
import random  # noqa: E402

import numpy as np  # noqa: E402

FILTERS = (16, 32, 64)
DROPOUT = 0.3
BN_EPSILON = 1e-3
# Momento 0,9 (no 0,99 por defecto): con pocos cientos de imágenes hay ~10 pasos por
# época y las medias móviles de BN no convergían (salida uniforme en inferencia).
BN_MOMENTUM = 0.9
MIN_EPOCHS = 20
LEARNING_RATE = 2e-3
# Lotes pequeños: menos memoria pico (la RAM libre del equipo del usuario es ~1 GB).
BATCH_SIZE = 16
ONNX_OPSET = 13


def seed_everything(seed: int) -> None:
    """Semillas de Python, NumPy y TensorFlow + operaciones deterministas."""
    import keras
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # versiones sin la API: se documenta en el informe
        pass


def build_model(input_shape=(64, 64, 1), num_classes=4, filters=FILTERS, dropout=DROPOUT):
    import keras
    from keras import layers

    inputs = keras.Input(shape=input_shape, name="entrada")
    x = inputs
    for i, f in enumerate(filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(epsilon=BN_EPSILON, momentum=BN_MOMENTUM,
                                      name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="dense")(x)
    model = keras.Model(inputs, outputs, name="cnn_formas")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weights(y, num_classes=4) -> dict:
    """Pesos inversos a la frecuencia (clases ausentes ⇒ sin peso)."""
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(float)
    present = counts > 0
    weights = np.zeros(num_classes)
    weights[present] = len(y) / (present.sum() * counts[present])
    return {i: float(w) for i, w in enumerate(weights) if w > 0}


def train(samples, y, *, seed, epochs, val_x=None, val_y=None, patience=15,
          batch_size=BATCH_SIZE, augment=True, log=None, min_epochs=MIN_EPOCHS,
          augment_fn=None, input_shape=(64, 64, 1)):
    """Entrena con aumentos frescos por época (generados con NumPy y semilla).

    Con ``val_x`` se hace parada temprana por pérdida de validación (se restauran
    los mejores pesos; no se detiene antes de ``min_epochs``). Devuelve ``(modelo, historia, mejor_época)``.

    M2c: ``augment_fn(samples, rng)`` sustituye a ``augment_batch`` (p. ej. los
    aumentos desde la caché) e ``input_shape`` admite entradas de 3 canales. Con
    los valores por defecto el comportamiento es el de M2.
    """
    from training.augment import augment_batch

    augment_fn = augment_batch if augment_fn is None else augment_fn
    seed_everything(seed)
    model = build_model(input_shape=tuple(input_shape))
    rng = np.random.default_rng(seed)
    weights = class_weights(y)
    y = np.asarray(y, dtype=int)
    plain = np.stack([s.x for s in samples]).astype(np.float32)
    history = []
    best = (np.inf, None, 0)
    waited = 0
    for epoch in range(1, epochs + 1):
        x = augment_fn(samples, rng) if augment else plain
        result = model.fit(x, y, batch_size=batch_size, epochs=1, verbose=0,
                           class_weight=weights, shuffle=True)
        row = {"epoch": epoch, "loss": float(result.history["loss"][0]),
               "accuracy": float(result.history["accuracy"][0])}
        if val_x is not None and len(val_x):
            val_loss, val_acc = model.evaluate(val_x, np.asarray(val_y), verbose=0,
                                               batch_size=batch_size)
            row.update(val_loss=float(val_loss), val_accuracy=float(val_acc))
            if val_loss < best[0] - 1e-4:
                best = (val_loss, model.get_weights(), epoch)
                waited = 0
            else:
                waited += 1
        history.append(row)
        if log is not None and (epoch == 1 or epoch % 10 == 0):
            log(row)
        if val_x is not None and len(val_x) and waited >= patience and epoch >= min_epochs:
            break
    if best[1] is not None:
        model.set_weights(best[1])
        best_epoch = best[2]
    else:
        best_epoch = len(history)
    return model, history, best_epoch


def predict(model, x) -> np.ndarray:
    return np.asarray(model.predict(np.asarray(x, dtype=np.float32), verbose=0,
                                    batch_size=BATCH_SIZE), dtype=np.float64)


def release() -> None:
    """Libera el grafo y la memoria de Keras entre pliegues."""
    import keras

    keras.backend.clear_session()
    gc.collect()


def save_weights(model, path) -> None:
    model.save_weights(str(path))


def load_trained(path, input_shape=(64, 64, 1)):
    """Reconstruye la arquitectura y carga pesos guardados (reanudación)."""
    model = build_model(input_shape=tuple(input_shape))
    model.load_weights(str(path))
    return model


def count_params(model) -> int:
    return int(model.count_params())


# ---------------------------------------------------------------------------
# Exportación
# ---------------------------------------------------------------------------


def folded_weights(model) -> dict:
    """Pesos con BatchNorm plegada, con las claves que espera ``NumpyBackend``."""
    out = {}
    for i in range(len(FILTERS)):
        kernel = model.get_layer(f"conv{i}").get_weights()[0].astype(np.float64)
        gamma, beta, mean, var = (w.astype(np.float64)
                                  for w in model.get_layer(f"bn{i}").get_weights())
        eps = model.get_layer(f"bn{i}").epsilon
        scale = gamma / np.sqrt(var + eps)
        out[f"conv{i}_kernel"] = (kernel * scale).astype(np.float32)
        out[f"conv{i}_bias"] = (beta - mean * scale).astype(np.float32)
    dense_k, dense_b = model.get_layer("dense").get_weights()
    out["dense_kernel"] = dense_k.astype(np.float32)
    out["dense_bias"] = dense_b.astype(np.float32)
    return out


def save_npz(weights: dict, path) -> None:
    np.savez(path, **weights)


def build_onnx(weights: dict, input_size=64, channels=1):
    """Grafo ONNX equivalente a ``NumpyBackend`` (pesos plegados)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits = [], []
    current = "entrada"
    i = 0
    while f"conv{i}_kernel" in weights:
        kernel = weights[f"conv{i}_kernel"].transpose(3, 2, 0, 1)  # HWIO → OIHW
        inits.append(numpy_helper.from_array(np.ascontiguousarray(kernel, np.float32), f"W{i}"))
        inits.append(numpy_helper.from_array(weights[f"conv{i}_bias"].astype(np.float32), f"B{i}"))
        nodes.append(helper.make_node("Conv", [current, f"W{i}", f"B{i}"], [f"c{i}"],
                                      kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        nodes.append(helper.make_node("MaxPool", [f"r{i}"], [f"p{i}"], kernel_shape=[2, 2],
                                      strides=[2, 2]))
        current = f"p{i}"
        i += 1
    nodes.append(helper.make_node("GlobalAveragePool", [current], ["gap"]))
    nodes.append(helper.make_node("Flatten", ["gap"], ["flat"], axis=1))
    inits.append(numpy_helper.from_array(weights["dense_kernel"].astype(np.float32), "Wd"))
    inits.append(numpy_helper.from_array(weights["dense_bias"].astype(np.float32), "Bd"))
    nodes.append(helper.make_node("Gemm", ["flat", "Wd", "Bd"], ["logits"]))
    nodes.append(helper.make_node("Softmax", ["logits"], ["probs"], axis=1))
    num_classes = weights["dense_kernel"].shape[1]
    graph = helper.make_graph(
        nodes, "cnn_formas",
        [helper.make_tensor_value_info("entrada", TensorProto.FLOAT,
                                       [1, channels, input_size, input_size])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, num_classes])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)],
                              producer_name="robot4wd-m2")
    model.ir_version = 8  # compatible con el lector ONNX de OpenCV 4.12
    onnx.checker.check_model(model)
    return model


def save_onnx(weights: dict, path, input_size=64, channels=1) -> None:
    import onnx

    onnx.save(build_onnx(weights, input_size, channels), str(path))


def parity(reference_probs, other_probs) -> dict:
    """Paridad numérica entre dos vías de inferencia sobre las mismas entradas."""
    a = np.asarray(reference_probs, dtype=np.float64)
    b = np.asarray(other_probs, dtype=np.float64)
    delta = np.abs(a - b)
    return {
        "n": int(len(a)),
        "max_abs_delta": float(delta.max()) if delta.size else None,
        "mean_abs_delta": float(delta.mean()) if delta.size else None,
        "argmax_agreement": float(np.mean(np.argmax(a, 1) == np.argmax(b, 1))) if len(a) else None,
    }
