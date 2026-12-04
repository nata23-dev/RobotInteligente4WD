"""Clasificador CNN de formas para la aplicación (módulo M2), SIN TensorFlow.

Carga un paquete ``models/<versión>/`` producido por ``scripts/train_cnn.py`` y
clasifica ``CropRequest`` → ``ShapeClassification`` (contratos v1). Dos vías de
inferencia, ambas con NumPy/OpenCV únicamente:

* ``onnx``: ``model.onnx`` con ``cv2.dnn.readNetFromONNX`` (preferente).
* ``npz``: ``weights.npz`` (pesos con la normalización por lotes ya plegada) y
  una implementación NumPy de conv2d por im2col, ReLU, max-pool 2×2, promedio
  global, densa y softmax (alternativa si ONNX/``cv2.dnn`` fallan).

Reglas de seguridad:

* Cualquier incoherencia del paquete (esquema, clases, ``preprocessing_id``,
  SHA-256 del artefacto, umbrales, autoverificación numérica) ⇒
  ``ModelLoadError`` con un mensaje claro. Quien carga cae a ``NoModelShapes``;
  jamás se produce una clasificación inventada.
* ``classify`` es determinista (misma entrada ⇒ mismas probabilidades); solo
  ``inference_ms`` depende del reloj.
* ``accepted`` exige superar **a la vez** el umbral de confianza y el de margen
  (probabilidad mayor − segunda). Si no se acepta, ``label = "desconocido"``.

M2d — modelos de FORMA y COLOR (dos cabezas). Un paquete con ``color_classes``
en ``metadata.json`` tiene una segunda salida (``color_probs``) y umbrales
propios (``color_thresholds``). La clasificación es compuesta:

* La forma se decide igual que antes (umbrales de forma). ``no_objetivo`` y
  ``desconocido`` NUNCA llevan color (la cabeza de color solo se entrenó con
  positivos).
* Si la forma aceptada es una de ``SHAPES``, la cabeza de color debe superar
  también SUS umbrales; si no, el resultado es ``desconocido`` (no se acepta una
  forma con un color dudoso).
* Confianza compuesta = **producto** p(forma) · p(color | figura): es la
  probabilidad conjunta de la etiqueta «cubo rojo» bajo el modelo (la cabeza de
  color estima el color condicionado a que sea una figura) y siempre es menor o
  igual que el mínimo de las dos, es decir, más conservadora. El margen compuesto
  es el mínimo de los dos márgenes. La ACEPTACIÓN no depende de ese producto sino
  de los umbrales de cada cabeza (``docs/CNN.md`` §14).

Los paquetes sin ``color_classes`` (M2/M2c) se cargan y clasifican exactamente
igual que antes (``color = None``).
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from ai.preprocess import PreprocessSpec, classifier_input, spec_from_jsonable
from app.contracts import (
    CLASS_LABELS,
    COLORS,
    SHAPES,
    UNKNOWN_LABEL,
    CropRequest,
    ModelIdentity,
    ShapeClassification,
)

METADATA_FILE = "metadata.json"
METADATA_SCHEMA = 1
FORMATS = {"onnx": "model.onnx", "npz": "weights.npz"}
PROFILES = ("inicial_rojo", "final_nueve", "fixture_prueba")
# M2d: nombres de las salidas ONNX de un modelo de dos cabezas.
SHAPE_OUTPUT = "probs"
COLOR_OUTPUT = "color_probs"
COMPOUND_CONFIDENCE = "producto"
# Tolerancia de la autoverificación al cargar (misma que la paridad de M2).
SELF_CHECK_TOLERANCE = 1e-3
REQUIRED_KEYS = (
    "schema_version",
    "version",
    "classes",
    "preprocessing",
    "input_shape",
    "crop_margin",
    "artifact",
    "thresholds",
    "min_crop_px",
    "profile",
    "exploratory",
    "final",
    "test_used",
    "self_check",
)


class ModelLoadError(ValueError):
    """El paquete del modelo no es utilizable (mensaje en español)."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def self_check_input(size: int = 64, channels: int = 1) -> np.ndarray:
    """Entrada determinista (sin aleatoriedad) para la autoverificación al cargar.

    Patrón de rampas y un cuadrado claro: ejercita todas las capas con valores
    distintos de cero. ``float32`` de forma ``(size, size, channels)`` en [0, 1].
    """
    i, j = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    image = ((i * 7 + j * 13) % size) / float(size - 1)
    q = size // 4
    image[q : 3 * q, q : 3 * q] = 0.85
    image = image.astype(np.float32)[:, :, None]
    return np.ascontiguousarray(np.repeat(image, channels, axis=2), dtype=np.float32)


# ---------------------------------------------------------------------------
# Vías de inferencia
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def conv2d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Convolución 3×3 (o k×k impar) con relleno 'same' y paso 1, por im2col.

    ``x``: (N, H, W, Cin); ``kernel``: (kh, kw, Cin, Cout) como Keras; ``bias``: (Cout,).
    """
    kh, kw, cin, cout = kernel.shape
    ph, pw = kh // 2, kw // 2
    n, h, w, _ = x.shape
    padded = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    # (N, H, W, Cin, kh, kw): ventanas sobre los ejes espaciales.
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(1, 2))
    patches = windows.reshape(n * h * w, cin * kh * kw)
    weights = kernel.transpose(2, 0, 1, 3).reshape(cin * kh * kw, cout)
    out = patches @ weights + bias
    return out.reshape(n, h, w, cout)


def max_pool_2x2(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    x = x[:, : h2 * 2, : w2 * 2, :]
    return x.reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))


class NumpyBackend:
    """Inferencia NumPy sobre ``weights.npz`` (pesos con BN plegada).

    Claves esperadas: ``conv{i}_kernel`` (kh, kw, Cin, Cout), ``conv{i}_bias``
    (i = 0..k-1), ``dense_kernel`` (C, clases) y ``dense_bias``.
    """

    name = "npz"

    def __init__(self, path):
        try:
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        except Exception as exc:  # archivo corrupto, no es npz, etc.
            raise ModelLoadError(f"weights.npz ilegible: {exc}") from None
        convs = []
        index = 0
        while f"conv{index}_kernel" in arrays:
            kernel = arrays[f"conv{index}_kernel"]
            bias = arrays.get(f"conv{index}_bias")
            if kernel.ndim != 4 or bias is None or bias.shape != (kernel.shape[3],):
                raise ModelLoadError(f"weights.npz: capa conv{index} con forma inválida")
            if convs and convs[-1][0].shape[3] != kernel.shape[2]:
                raise ModelLoadError(f"weights.npz: canales incoherentes en conv{index}")
            convs.append((kernel, bias))
            index += 1
        if not convs:
            raise ModelLoadError("weights.npz: sin capas convolucionales")
        dense_k, dense_b = arrays.get("dense_kernel"), arrays.get("dense_bias")
        if (
            dense_k is None
            or dense_b is None
            or dense_k.ndim != 2
            or dense_k.shape[0] != convs[-1][0].shape[3]
            or dense_b.shape != (dense_k.shape[1],)
        ):
            raise ModelLoadError("weights.npz: capa densa ausente o incoherente")
        self.convs = tuple(convs)
        self.dense = (dense_k, dense_b)
        self.input_channels = convs[0][0].shape[2]
        self.num_classes = dense_k.shape[1]
        # M2d: cabeza de color opcional (``color_kernel``/``color_bias``) sobre el
        # MISMO vector del promedio global que la cabeza de forma.
        color_k, color_b = arrays.get("color_kernel"), arrays.get("color_bias")
        if (color_k is None) != (color_b is None):
            raise ModelLoadError("weights.npz: cabeza de color incompleta")
        if color_k is not None and (
            color_k.ndim != 2 or color_k.shape[0] != dense_k.shape[0]
            or color_b.shape != (color_k.shape[1],)
        ):
            raise ModelLoadError("weights.npz: cabeza de color incoherente")
        self.color = None if color_k is None else (color_k, color_b)
        self.num_colors = None if color_k is None else color_k.shape[1]

    def _pooled(self, batch):
        x = np.asarray(batch, dtype=np.float32)
        for kernel, bias in self.convs:
            x = max_pool_2x2(np.maximum(conv2d_same(x, kernel, bias), 0.0))
        return x.mean(axis=(1, 2))

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self.predict_heads(batch)[0]

    def predict_heads(self, batch: np.ndarray):
        """``(probs_forma, probs_color | None)`` en ``float64``."""
        pooled = self._pooled(batch)
        logits = pooled @ self.dense[0] + self.dense[1]
        shape = softmax(logits.astype(np.float64)).astype(np.float64)
        if self.color is None:
            return shape, None
        color_logits = pooled @ self.color[0] + self.color[1]
        return shape, softmax(color_logits.astype(np.float64)).astype(np.float64)


class OnnxBackend:
    """Inferencia con ``cv2.dnn`` sobre ``model.onnx`` (entrada NCHW, salida softmax)."""

    name = "onnx"

    def __init__(self, path):
        try:
            self.net = cv2.dnn.readNetFromONNX(str(path))
        except cv2.error as exc:
            raise ModelLoadError(f"model.onnx no se puede cargar con cv2.dnn: {exc}") from None
        if self.net.empty():
            raise ModelLoadError("model.onnx: red vacía al cargar con cv2.dnn")
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        # M2d: un modelo de dos cabezas declara dos salidas (forma y color).
        try:
            names = tuple(self.net.getUnconnectedOutLayersNames())
        except cv2.error:
            names = ()
        self.output_names = names
        self.two_heads = len(names) == 2

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self.predict_heads(batch)[0]

    def predict_heads(self, batch: np.ndarray):
        """``(probs_forma, probs_color | None)``; una muestra por pasada (lote fijo a 1)."""
        x = np.ascontiguousarray(np.asarray(batch, dtype=np.float32).transpose(0, 3, 1, 2))
        shapes, colors = [], []
        for sample in x:
            self.net.setInput(sample[None])
            if not self.two_heads:
                shapes.append(np.asarray(self.net.forward(), dtype=np.float64).reshape(-1))
                continue
            outs = [np.asarray(o, dtype=np.float64).reshape(-1)
                    for o in self.net.forward(list(self.output_names))]
            # La cabeza de forma tiene 4 clases y la de color 3: se ordenan por tamaño
            # para no depender del orden en que cv2.dnn nombra las salidas.
            outs.sort(key=lambda o: -o.size)
            shapes.append(outs[0])
            colors.append(outs[1])
        return np.stack(shapes), (np.stack(colors) if self.two_heads else None)


# ---------------------------------------------------------------------------
# Validación de metadatos
# ---------------------------------------------------------------------------


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelLoadError(f"{name}: se esperaba un número en [0, 1]")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ModelLoadError(f"{name}: fuera de [0, 1]")
    return value


def spec_for_metadata(meta) -> PreprocessSpec:
    """Especificación de preprocesado que DECLARA el modelo (M2c).

    Se reconstruye con ``ai.preprocess.spec_from_jsonable`` (campos conocidos y
    ``preprocessing_id`` recalculado idéntico al guardado). Si la declaración no
    es reconstruible se devuelve la especificación por defecto, y
    ``validate_metadata`` rechazará el modelo si su identificador no coincide
    (mismo comportamiento que antes de M2c para esos paquetes).
    """
    pre = meta.get("preprocessing") if isinstance(meta, Mapping) else None
    try:
        return spec_from_jsonable(dict(pre)) if isinstance(pre, Mapping) else PreprocessSpec()
    except (TypeError, ValueError):
        return PreprocessSpec()


def validate_metadata(meta, spec: PreprocessSpec | None = None) -> dict:
    """Comprueba la coherencia de ``metadata.json``; devuelve una copia normalizada.

    ``spec``: especificación que la aplicación va a usar. Si es ``None`` se usa
    la que declara el propio modelo (``spec_for_metadata``); en ambos casos el
    ``preprocessing_id`` guardado debe coincidir con el de ``spec``.
    No mira archivos (eso lo hace ``CNNClassifier.load``). Lanza ``ModelLoadError``.
    """
    if not isinstance(meta, Mapping):
        raise ModelLoadError("metadata.json: se esperaba un objeto JSON")
    spec = spec_for_metadata(meta) if spec is None else spec
    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing:
        raise ModelLoadError(f"metadata.json: faltan campos {missing}")
    if meta["schema_version"] != METADATA_SCHEMA:
        raise ModelLoadError(
            f"metadata.json: schema_version {meta['schema_version']!r} no admitido "
            f"(se espera {METADATA_SCHEMA})"
        )
    version = meta["version"]
    if not isinstance(version, str) or not version.strip() or len(version) > 64:
        raise ModelLoadError("metadata.json: version de 1 a 64 caracteres")
    if not isinstance(meta["classes"], list) or meta["classes"] != list(CLASS_LABELS):
        raise ModelLoadError(
            f"metadata.json: clases {meta['classes']!r} distintas de {list(CLASS_LABELS)}"
        )
    pre = meta["preprocessing"]
    if not isinstance(pre, Mapping) or pre.get("preprocessing_id") != spec.preprocessing_id:
        got = pre.get("preprocessing_id") if isinstance(pre, Mapping) else pre
        raise ModelLoadError(
            f"metadata.json: preprocessing_id {got!r} distinto del de la aplicación "
            f"{spec.preprocessing_id!r}"
        )
    expected_shape = [spec.size, spec.size, spec.num_channels]
    if not isinstance(meta["input_shape"], list) or meta["input_shape"] != expected_shape:
        raise ModelLoadError(
            f"metadata.json: input_shape {meta['input_shape']!r} ≠ {expected_shape}"
        )
    margin = meta["crop_margin"]
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not (
        math.isfinite(margin) and 0.0 <= margin <= 0.5
    ):
        raise ModelLoadError("metadata.json: crop_margin debe estar en [0, 0.5]")
    artifact = meta["artifact"]
    if not isinstance(artifact, Mapping):
        raise ModelLoadError("metadata.json: artifact debe ser un objeto")
    fmt = artifact.get("format")
    if fmt not in FORMATS or artifact.get("file") != FORMATS.get(fmt):
        raise ModelLoadError(
            f"metadata.json: artifact {dict(artifact)!r} no admitido (formatos {FORMATS})"
        )
    digest = artifact.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(
        c not in "0123456789abcdef" for c in digest
    ):
        raise ModelLoadError("metadata.json: artifact.sha256 de 64 hex en minúscula")
    thresholds = meta["thresholds"]
    if not isinstance(thresholds, Mapping):
        raise ModelLoadError("metadata.json: thresholds debe ser un objeto")
    confidence = _probability(thresholds.get("confidence"), "thresholds.confidence")
    margin_thr = _probability(thresholds.get("margin"), "thresholds.margin")
    if confidence < 1.0 / len(CLASS_LABELS):
        raise ModelLoadError(
            "metadata.json: thresholds.confidence por debajo del azar (1/4): incoherente"
        )
    min_crop = meta["min_crop_px"]
    if isinstance(min_crop, bool) or not isinstance(min_crop, int) or not 8 <= min_crop <= 1024:
        raise ModelLoadError("metadata.json: min_crop_px entero entre 8 y 1024")
    if meta["profile"] not in PROFILES:
        raise ModelLoadError(f"metadata.json: profile {meta['profile']!r} no admitido")
    for flag in ("exploratory", "final", "test_used"):
        if type(meta[flag]) is not bool:
            raise ModelLoadError(f"metadata.json: {flag} debe ser booleano")
    if meta["exploratory"] == meta["final"]:
        raise ModelLoadError("metadata.json: un modelo es exploratorio o final, no ambos ni ninguno")
    if meta["final"] and not meta["test_used"]:
        raise ModelLoadError("metadata.json: un modelo final debe declarar test_used = true")
    if meta["exploratory"] and meta["test_used"]:
        raise ModelLoadError("metadata.json: un modelo exploratorio no puede haber usado test")
    check = meta["self_check"]
    probs = check.get("probs") if isinstance(check, Mapping) else None
    if not _probability_vector(probs, len(CLASS_LABELS)):
        raise ModelLoadError("metadata.json: self_check.probs debe ser 4 probabilidades que suman 1")
    out = json.loads(json.dumps(meta))
    out["thresholds"] = {"confidence": confidence, "margin": margin_thr}
    color = _validate_color_metadata(meta, spec)
    if color is not None:
        out["color_thresholds"] = color
    return out


def _probability_vector(values, length) -> bool:
    return (
        isinstance(values, list)
        and len(values) == length
        and not any(isinstance(p, bool) or not isinstance(p, (int, float)) for p in values)
        and abs(sum(values) - 1.0) <= 1e-3
    )


def color_classes_of(meta) -> tuple | None:
    """Clases de color declaradas por el paquete (M2d) o ``None`` (solo forma)."""
    classes = meta.get("color_classes") if isinstance(meta, Mapping) else None
    return None if classes is None else tuple(classes)


def _validate_color_metadata(meta, spec: PreprocessSpec):
    """Campos M2d de un modelo de forma y color; ``None`` si el modelo es de solo forma."""
    classes = meta.get("color_classes")
    if classes is None:
        present = [k for k in ("color_thresholds", "compound_confidence") if k in meta]
        if present:
            raise ModelLoadError(f"metadata.json: {present} sin color_classes")
        return None
    if (
        not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes)
        or any(c not in COLORS for c in classes)
    ):
        raise ModelLoadError(
            f"metadata.json: color_classes debe ser una lista sin repetidos (≥ 2) de {COLORS}")
    if not spec.has_color:
        raise ModelLoadError("metadata.json: un modelo con color necesita una entrada RGB")
    if meta.get("compound_confidence") != COMPOUND_CONFIDENCE:
        raise ModelLoadError(
            f"metadata.json: compound_confidence debe ser {COMPOUND_CONFIDENCE!r}")
    thresholds = meta.get("color_thresholds")
    if not isinstance(thresholds, Mapping):
        raise ModelLoadError("metadata.json: color_thresholds debe ser un objeto")
    confidence = _probability(thresholds.get("confidence"), "color_thresholds.confidence")
    margin = _probability(thresholds.get("margin"), "color_thresholds.margin")
    if confidence < 1.0 / len(classes):
        raise ModelLoadError("metadata.json: color_thresholds.confidence por debajo del azar")
    check = meta["self_check"]
    if not _probability_vector(check.get("color_probs"), len(classes)):
        raise ModelLoadError(
            "metadata.json: self_check.color_probs debe tener una probabilidad por color")
    return {"confidence": confidence, "margin": margin}


def _self_check(got, expected, head):
    expected = np.asarray(expected, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    if got.shape != expected.shape or not np.all(np.isfinite(got)):
        raise ModelLoadError(f"Autoverificación ({head}): salida con forma inválida o no finita")
    delta = float(np.max(np.abs(got - expected)))
    if delta > SELF_CHECK_TOLERANCE:
        raise ModelLoadError(
            f"Autoverificación numérica fallida en la cabeza de {head} (máx |Δp| = "
            f"{delta:.2e} > {SELF_CHECK_TOLERANCE:.0e}): la inferencia no reproduce el "
            "modelo exportado"
        )


# ---------------------------------------------------------------------------
# Clasificador
# ---------------------------------------------------------------------------


class CNNClassifier:
    """Clasificador listo para usar. Créalo con ``CNNClassifier.load(model_dir)``."""

    def __init__(self, backend, metadata, identity, spec, confidence_threshold,
                 margin_threshold, model_dir=None):
        self.backend = backend
        self.metadata = metadata
        self.identity = identity
        self.spec = spec
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)
        self.model_dir = model_dir

    # -- carga ---------------------------------------------------------------

    @classmethod
    def load(cls, model_dir, confidence_threshold=None, margin_threshold=None):
        """Valida el paquete y devuelve el clasificador; ``ModelLoadError`` si no.

        ``confidence_threshold``/``margin_threshold``: si son ``None`` se usan los
        recomendados en ``metadata.json`` (elegidos en validación al entrenar).
        """
        model_dir = Path(model_dir)
        meta_path = model_dir / METADATA_FILE
        if not meta_path.is_file():
            raise ModelLoadError(f"Sin modelo: no existe {meta_path}")
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelLoadError(f"metadata.json ilegible: {exc}") from None
        # La especificación es la que declara el modelo (campos + huella verificada):
        # pp1 por defecto para los paquetes anteriores a M2c, idéntico a antes.
        spec = spec_for_metadata(raw) if isinstance(raw, Mapping) else PreprocessSpec()
        meta = validate_metadata(raw, spec)
        artifact = meta["artifact"]
        path = model_dir / artifact["file"]
        if not path.is_file():
            raise ModelLoadError(f"Falta el artefacto del modelo: {path.name}")
        actual = sha256_file(path)
        if actual != artifact["sha256"]:
            raise ModelLoadError(
                f"SHA-256 de {path.name} no coincide con metadata.json "
                f"({actual[:12]}… ≠ {artifact['sha256'][:12]}…): artefacto alterado"
            )
        backend = OnnxBackend(path) if artifact["format"] == "onnx" else NumpyBackend(path)
        colors = color_classes_of(meta)
        if isinstance(backend, NumpyBackend) and (
            backend.input_channels != spec.num_channels
            or backend.num_classes != len(CLASS_LABELS)
        ):
            raise ModelLoadError("weights.npz: canales de entrada o clases incoherentes")
        if isinstance(backend, NumpyBackend) and (
            (colors is None) != (backend.color is None)
            or (colors is not None and backend.num_colors != len(colors))
        ):
            raise ModelLoadError("weights.npz: cabeza de color incoherente con color_classes")
        if isinstance(backend, OnnxBackend) and backend.two_heads != (colors is not None):
            raise ModelLoadError("model.onnx: número de salidas incoherente con color_classes")
        # Autoverificación numérica: la vía de inferencia de ESTA instalación debe
        # reproducir las probabilidades registradas al exportar (las dos cabezas).
        try:
            probs, color_probs = backend.predict_heads(
                self_check_input(spec.size, spec.num_channels)[None])
            probs = probs[0]
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Fallo de inferencia en la autoverificación: {exc}") from None
        _self_check(probs, meta["self_check"]["probs"], "forma")
        if colors is not None:
            if color_probs is None:
                raise ModelLoadError("Autoverificación: el artefacto no tiene cabeza de color")
            _self_check(color_probs[0], meta["self_check"]["color_probs"], "color")
        conf = meta["thresholds"]["confidence"] if confidence_threshold is None else confidence_threshold
        marg = meta["thresholds"]["margin"] if margin_threshold is None else margin_threshold
        conf = _probability(conf, "confidence_threshold")
        marg = _probability(marg, "margin_threshold")
        identity = ModelIdentity(meta["version"], actual, spec.preprocessing_id, colors)
        return cls(backend, meta, identity, spec, conf, marg, model_dir)

    # -- propiedades ---------------------------------------------------------

    @property
    def color_classes(self) -> tuple | None:
        return self.identity.color_classes

    @property
    def has_color(self) -> bool:
        return self.identity.color_classes is not None

    @property
    def color_thresholds(self) -> dict | None:
        return self.metadata.get("color_thresholds") if self.has_color else None

    @property
    def exploratory(self) -> bool:
        return bool(self.metadata.get("exploratory"))

    @property
    def crop_margin(self) -> float:
        return float(self.metadata["crop_margin"])

    @property
    def recommended_min_crop_px(self) -> int:
        return int(self.metadata["min_crop_px"])

    # -- inferencia ----------------------------------------------------------

    def predict_inputs(self, batch: np.ndarray) -> np.ndarray:
        """Probabilidades (N, 4) para entradas ya preprocesadas (N, size, size, C)."""
        probs = self.backend.predict(batch)
        if probs.ndim != 2 or probs.shape[1] != len(CLASS_LABELS):
            raise RuntimeError("Salida del modelo con forma inesperada")
        if not np.all(np.isfinite(probs)):
            raise RuntimeError("Salida del modelo no finita")
        return probs

    def decide(self, probs) -> tuple:
        """``(label, confidence, margin, accepted, reason)`` para un vector de probabilidades."""
        probs = np.asarray(probs, dtype=np.float64)
        order = np.argsort(-probs, kind="stable")
        top, second = float(probs[order[0]]), float(probs[order[1]])
        confidence = min(1.0, max(0.0, top))
        margin = min(1.0, max(0.0, top - second))
        best = CLASS_LABELS[int(order[0])]
        if confidence < self.confidence_threshold:
            return UNKNOWN_LABEL, confidence, margin, False, (
                f"confianza {confidence:.3f} < umbral {self.confidence_threshold:.3f} ({best})"
            )
        if margin < self.margin_threshold:
            return UNKNOWN_LABEL, confidence, margin, False, (
                f"margen {margin:.3f} < umbral {self.margin_threshold:.3f} ({best})"
            )
        return best, confidence, margin, True, (
            f"aceptada: confianza {confidence:.3f} y margen {margin:.3f} superan los umbrales"
        )

    def predict_heads(self, batch: np.ndarray):
        """``(probs_forma (N, 4), probs_color (N, C) | None)`` para entradas preprocesadas."""
        probs, colors = self.backend.predict_heads(batch)
        if probs.ndim != 2 or probs.shape[1] != len(CLASS_LABELS):
            raise RuntimeError("Salida del modelo con forma inesperada")
        if not np.all(np.isfinite(probs)):
            raise RuntimeError("Salida del modelo no finita")
        if not self.has_color:
            return probs, None
        if colors is None or colors.shape != (len(probs), len(self.color_classes)):
            raise RuntimeError("Salida de color con forma inesperada")
        if not np.all(np.isfinite(colors)):
            raise RuntimeError("Salida de color no finita")
        return probs, colors

    def decide_color(self, color_probs) -> tuple:
        """``(color, confianza, margen, aceptado, motivo)`` con los umbrales de COLOR."""
        probs = np.asarray(color_probs, dtype=np.float64)
        order = np.argsort(-probs, kind="stable")
        top = float(probs[order[0]])
        second = float(probs[order[1]]) if len(probs) > 1 else 0.0
        confidence = min(1.0, max(0.0, top))
        margin = min(1.0, max(0.0, top - second))
        best = self.color_classes[int(order[0])]
        thr = self.color_thresholds
        if confidence < thr["confidence"]:
            return best, confidence, margin, False, (
                f"color {best}: confianza {confidence:.3f} < umbral {thr['confidence']:.3f}")
        if margin < thr["margin"]:
            return best, confidence, margin, False, (
                f"color {best}: margen {margin:.3f} < umbral {thr['margin']:.3f}")
        return best, confidence, margin, True, f"color {best} aceptado ({confidence:.3f})"

    def classify(self, request: CropRequest) -> ShapeClassification:
        return self.classify_detailed(request)[0]

    def classify_detailed(self, request: CropRequest):
        """``(ShapeClassification, detalles)``; ``detalles`` lleva las probabilidades de
        color y las confianzas por cabeza (para el informe y la interfaz)."""
        if not isinstance(request, CropRequest):
            raise TypeError("request: CropRequest")
        started = time.perf_counter()
        x = classifier_input(request.crop, self.spec)
        probs, colors = self.predict_heads(x[None])
        probs = probs[0]
        # Renormaliza en float64 para que la suma sea 1 dentro de la tolerancia del contrato.
        probs = np.clip(probs, 0.0, 1.0)
        shape_mass = probs.sum()
        if shape_mass <= 0:
            raise RuntimeError("Salida de forma sin masa de probabilidad positiva")
        probs = probs / shape_mass
        label, confidence, margin, accepted, reason = self.decide(probs)
        details = {"shape_label": label, "shape_confidence": confidence,
                   "shape_margin": margin, "color_probs": None, "color_candidate": None,
                   "color_confidence": None, "color_accepted": None}
        color = None
        if colors is not None:
            color_probs = np.clip(colors[0], 0.0, 1.0)
            color_mass = color_probs.sum()
            if color_mass <= 0:
                raise RuntimeError("Salida de color sin masa de probabilidad positiva")
            color_probs = color_probs / color_mass
            details["color_probs"] = {c: float(v) for c, v in zip(self.color_classes, color_probs)}
            if accepted and label in SHAPES:
                best, c_conf, c_margin, c_ok, c_reason = self.decide_color(color_probs)
                details.update(color_candidate=best, color_confidence=c_conf,
                               color_accepted=c_ok)
                if c_ok:
                    color = best
                    confidence = c_conf * confidence  # producto (ver docstring del módulo)
                    margin = min(margin, c_margin)
                    reason = f"{reason}; {c_reason}; confianza compuesta = producto"
                else:
                    reason = f"forma {label} aceptada pero {c_reason}: no se acepta"
                    label, accepted = UNKNOWN_LABEL, False
        elapsed = (time.perf_counter() - started) * 1000.0
        result = ShapeClassification(
            identity=request.identity,
            track_id=request.track_id,
            label=label,
            probs={name: float(v) for name, v in zip(CLASS_LABELS, probs)},
            confidence=confidence,
            margin=margin,
            accepted=accepted,
            reason=reason,
            model=self.identity,
            inference_ms=max(0.0, elapsed),
            color=color,
        )
        return result, details
