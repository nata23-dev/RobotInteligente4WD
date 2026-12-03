"""M2e: validación cruzada DEJANDO UNA SESIÓN FUERA (LOSO) para la CNN de forma y color.

Por qué: la prueba reservada de M2d (sesión 10) ya se miró y la validación por
bloques comparte luz con el entrenamiento (optimista). Para elegir arquitectura,
aumentos, épocas y umbrales sin volver a usar la sesión 10 se entrena con todas
las sesiones aceptadas MENOS una y se evalúa en la que queda fuera, una vez por
sesión. La sesión 10 queda fuera de TODO (``EXCLUDED_SESSIONS``): ni entrena ni
evalúa en LOSO; solo puede citarse aparte como «prueba ya consumida».

Unidad de reparto = grupo independiente de ``training.data.build_samples``
(sesiones unidas por duplicados exactos; hoy cada sesión es su propio grupo). Al
dejar fuera un grupo entero no hay fugas entre ráfagas, duplicados ni derivados:
``check_no_leak`` lo comprueba por original, SHA-256, grupo y sesión, y lanza
``LeakError`` si algo se cruza. Los bloques y márgenes de M0d separaban
entrenamiento y validación DENTRO de una sesión; en LOSO la sesión entera está en
un solo lado, así que las fotos de margen entran en su sesión (sin cruzar).

Configuraciones (``ExpConfig``): un factor por experimento frente a ``base`` (la
configuración de M2d: 64×64×6, aumentos fuertes de V3, pesos de clase, Adam
2e-3, lote 16). Épocas FIJAS (``epochs``) y predicciones de la sesión fuera en
varios ``checkpoints``: el número de épocas del modelo final se elige también con
LOSO, nunca con la sesión 10.

Lógica de datos y métricas en NumPy/OpenCV (se prueba con ``.venv``); el
entrenamiento importa TensorFlow/Keras solo dentro de las funciones (``.venv-train``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from ai.preprocess import PreprocessSpec, finish_input, luminance, unit_input
from app.contracts import CLASS_LABELS, COLORS, SHAPES
from training import fc_data as D
from training.augment import (STRONG_PARAMS, check_no_hue, context_crop, geometric_multi,
                              jitter_box, photometric_multi)

EXCLUDED_SESSIONS = ("sesion_10",)  # prueba reservada de M2d, ya consumida
SMALL_FOLD_N = 30  # pliegues con menos recortes: «no fiable»
PREREGISTERED_SEEDS = (42, 7)
NEGATIVE = CLASS_LABELS.index("no_objetivo")

# Aumentos «amplio» (factor b), fijados ANTES de ver resultados LOSO. Parten de los
# fuertes de V3/M2d y añaden: rotación ±15°, escala 0,80–1,20, borrado aleatorio
# pequeño y una ganancia por canal (balance de blancos simulado) que SOLO entra en
# la rama de forma (luminancia + Sobel): los canales RGB que ve la cabeza de color
# no cambian de tono. Ninguna clave es de tono/matiz (``check_no_hue``).
AMPLIO_PARAMS = dict(STRONG_PARAMS, rotation_deg=15.0, box_scale=(0.80, 1.20),
                     erase_p=0.3, erase_area=(0.02, 0.10),
                     ganancia_rama_forma=(0.75, 1.25))
# Aumentos de ILUMINACIÓN (Etapa 2 recortada, pedida por la usuaria el 03/12): brillo,
# contraste y gamma más amplios y un gradiente de iluminación multiplicativo (igual en
# los tres canales: no cambia el tono). El balance de blancos va aparte
# (``ExpConfig.balance_blancos``) porque SÍ toca la relación entre canales.
ILUMINACION_PARAMS = dict(STRONG_PARAMS, brightness=0.35, contrast=(0.4, 1.8),
                          gamma=(0.4, 2.5), gradiente_p=0.5, gradiente=(0.6, 1.4))
AUGMENTS = {"base": dict(STRONG_PARAMS), "amplio": AMPLIO_PARAMS,
            "iluminacion": ILUMINACION_PARAMS}
# "6c" = [R,G,B,Y',Sx,Sy] (M2d); "rgb3" = RGB en [0,1]; "rgb3n" = RGB normalizado por
# recorte (media y desviación GLOBALES de los tres canales: conserva la relación
# entre canales, es decir, el color, salvo una transformación afín común).
INPUTS = ("6c", "rgb3", "rgb3n")
SAMPLINGS = ("pesos", "equilibrado")
CLAHE_CLIP = 2.0
CLAHE_TILES = (4, 4)


class LeakError(RuntimeError):
    """Un original, SHA-256, grupo o sesión aparece a la vez en entrenamiento y evaluación."""


# ---------------------------------------------------------------------------
# Configuración de un experimento
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpConfig:
    """Un experimento LOSO. ``base`` reproduce la configuración de M2d."""

    name: str
    size: int = 64
    entrada: str = "6c"           # en INPUTS (ver arriba)
    clahe: bool = False           # CLAHE sobre L (CIELAB) de la entrada, antes de las ramas
    aumentos: str = "base"        # clave de AUGMENTS
    muestreo: str = "pesos"       # "pesos" de clase (M2d) | "equilibrado" por figura×color
    dropout: float = 0.3
    weight_decay: float = 0.0     # > 0 ⇒ AdamW (decaimiento desacoplado)
    label_smoothing: float = 0.0  # solo cabeza de forma
    filters: tuple = (16, 32, 64)
    crop_margin: float = 0.12     # margen del recorte (≤ 0,30, el contexto de la caché)
    epochs: int = 60
    checkpoints: tuple = (30, 45, 60)
    # Balance de blancos simulado: ganancia por canal (min, max) aplicada a TODA la
    # entrada (también a lo que ve la cabeza de color), normalizada a media 1. Es una
    # EXCEPCIÓN declarada a la regla de M2d «sin aumentos de color», autorizada por la
    # usuaria para M2e; acotada (un rojo sigue siendo rojo) y vigilada con la
    # exactitud de color LOSO. None ⇒ desactivado (como M2d).
    balance_blancos: tuple | None = None
    # Parada temprana (0 ⇒ épocas fijas, como M2d): se detiene si la media móvil de
    # la pérdida de ENTRENAMIENTO no mejora un 0,5 % en ``parada`` épocas, nunca antes
    # de ``parada_min``. No mira ningún dato del pliegue evaluado.
    parada: int = 0
    parada_min: int = 20

    def __post_init__(self):
        if self.entrada not in INPUTS:
            raise ValueError(f"entrada: una de {INPUTS}")
        if self.aumentos not in AUGMENTS:
            raise ValueError(f"aumentos: uno de {tuple(AUGMENTS)}")
        if self.muestreo not in SAMPLINGS:
            raise ValueError(f"muestreo: uno de {SAMPLINGS}")
        if not 0.0 < self.crop_margin <= 0.30:
            raise ValueError("crop_margin: en (0, 0,30] (contexto guardado en la caché)")
        if not self.checkpoints or max(self.checkpoints) != self.epochs \
                or min(self.checkpoints) < 1 or list(self.checkpoints) != sorted(self.checkpoints):
            raise ValueError("checkpoints: crecientes y el último igual a epochs")
        if not 0.0 <= self.label_smoothing < 0.5 or not 0.0 <= self.dropout < 1.0 \
                or self.weight_decay < 0:
            raise ValueError("regularización fuera de rango")
        check_no_hue(AUGMENTS[self.aumentos])
        if self.balance_blancos is not None:
            low, high = self.balance_blancos
            if not 0.5 <= low < high <= 1.5:
                raise ValueError("balance_blancos: (min, max) dentro de [0,5, 1,5]")
        if self.parada < 0 or self.parada_min < 1:
            raise ValueError("parada/parada_min fuera de rango")

    def spec(self) -> PreprocessSpec:
        if self.entrada == "6c":
            return PreprocessSpec(size=self.size, channels="rgb", normalization="per_crop",
                                  edges="sobel", color_stream="rgb_unit")
        if self.entrada == "rgb3n":
            return PreprocessSpec(size=self.size, channels="rgb", normalization="per_crop")
        return PreprocessSpec(size=self.size, channels="rgb")

    def to_jsonable(self) -> dict:
        data = asdict(self)
        data["filters"] = list(self.filters)
        data["checkpoints"] = list(self.checkpoints)
        for key in ("balance_blancos", "parada", "parada_min"):  # claves anteriores intactas
            if data[key] == getattr(BASE_DEFAULTS, key):
                data.pop(key)
            elif isinstance(data[key], tuple):
                data[key] = list(data[key])
        data["preprocessing_id"] = self.spec().preprocessing_id
        data["aumentos_params"] = {k: list(v) if isinstance(v, tuple) else v
                                   for k, v in AUGMENTS[self.aumentos].items()}
        return data

    @property
    def key(self) -> str:
        payload = self.to_jsonable()
        payload.pop("name")
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


BASE_DEFAULTS = SimpleNamespace(balance_blancos=None, parada=0, parada_min=20)
BASE = ExpConfig("base")
# Un factor por experimento (Etapa 2 del prompt M2e), registrados ANTES de entrenar.
CONFIGS = {c.name: c for c in (
    BASE,
    replace(BASE, name="a_rgb3", entrada="rgb3"),
    replace(BASE, name="b_aumentos", aumentos="amplio"),
    replace(BASE, name="c_96", size=96),
    replace(BASE, name="d_clahe", clahe=True),
    replace(BASE, name="e_equilibrado", muestreo="equilibrado"),
    replace(BASE, name="f_regularizacion", dropout=0.5, weight_decay=1e-2, label_smoothing=0.1),
    replace(BASE, name="f_menos_filtros", filters=(8, 16, 32)),
    replace(BASE, name="f_mas_filtros", filters=(24, 48, 96)),
    replace(BASE, name="g_margen20", crop_margin=0.20),
)}
# Etapa 2 RECORTADA (03/12, a petición de la usuaria: ≤ 3 configuraciones, una semilla,
# parada temprana, ≤ 2,5 h). Fijadas ANTES de entrenarlas; la combinada (c) se
# decide tras ver (a) y (b) y se registra igual antes de entrenar.
PARADA = dict(parada=8, parada_min=20)
RECORTADA = {c.name: c for c in (
    replace(BASE, name="i_iluminacion_bb", aumentos="iluminacion",
            balance_blancos=(0.80, 1.25), **PARADA),
    replace(BASE, name="r_rgb3n", entrada="rgb3n", **PARADA),
    replace(BASE, name="c_iluminacion_bb_rgb3n", entrada="rgb3n", aumentos="iluminacion",
            balance_blancos=(0.80, 1.25), **PARADA),
)}
CONFIGS.update(RECORTADA)


# ---------------------------------------------------------------------------
# Pliegues LOSO sin fugas
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    name: str          # grupo independiente (hoy, el nombre de la sesión)
    sessions: tuple
    train: tuple       # índices en la lista de muestras
    test: tuple


def check_no_leak(samples, train, test) -> None:
    """``LeakError`` si entrenamiento y evaluación comparten original, SHA, grupo o sesión."""
    for attr in ("original", "sha256", "group", "session"):
        a = {getattr(samples[i], attr) for i in train}
        b = {getattr(samples[i], attr) for i in test}
        shared = a & b
        if shared:
            raise LeakError(f"{attr} compartido entre entrenamiento y evaluación: "
                            f"{sorted(map(str, shared))[:3]}")


def loso_folds(samples, excluded=EXCLUDED_SESSIONS) -> list:
    """Un pliegue por grupo independiente; las sesiones ``excluded`` no entran en ninguno."""
    usable = [i for i, s in enumerate(samples) if s.session not in excluded]
    groups = sorted({samples[i].group or samples[i].session for i in usable})
    folds = []
    for g in groups:
        test = tuple(i for i in usable if (samples[i].group or samples[i].session) == g)
        train = tuple(i for i in usable if (samples[i].group or samples[i].session) != g)
        check_no_leak(samples, train, test)
        if any(samples[i].session in excluded for i in train + test):
            raise LeakError("una sesión excluida entró en un pliegue")
        folds.append(Fold(g, tuple(sorted({samples[i].session for i in test})), train, test))
    return folds


def folds_digest(samples, folds) -> str:
    rows = [[f.name, sorted(samples[i].key for i in f.test)] for f in folds]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Entradas y aumentos
# ---------------------------------------------------------------------------


def clahe_l(unit_rgb) -> np.ndarray:
    """CLAHE sobre L de CIELAB de una entrada RGB ``[0, 1]`` (a*, b* intactos)."""
    rgb8 = np.clip(np.rint(np.asarray(unit_rgb, np.float32) * 255.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)
    lab[:, :, 0] = clahe.apply(np.ascontiguousarray(lab[:, :, 0]))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(out, dtype=np.float32) / np.float32(255.0)


def finish_with_shape_gain(unit_rgb, spec: PreprocessSpec, gains=None) -> np.ndarray:
    """``finish_input`` aplicando ``gains`` (por canal) SOLO a la rama de forma.

    Con ``gains=None`` o sin rama de forma (``rgb3``) es exactamente ``finish_input``.
    Los canales RGB de la salida son siempre los de ``unit_rgb`` (tono intacto).
    """
    if gains is None or spec.color_stream != "rgb_unit":
        return finish_input(unit_rgb, spec)
    rgb = np.ascontiguousarray(unit_rgb, dtype=np.float32)
    shaded = np.clip(rgb * np.asarray(gains, np.float32)[None, None, :], 0.0, 1.0)
    branch = finish_input(luminance(shaded), spec.shape_branch_spec)
    return np.ascontiguousarray(np.concatenate([rgb, branch], axis=2), dtype=np.float32)


def crop_for(sample, margin) -> np.ndarray:
    """Recorte BGR con ``margin`` (el guardado si coincide; si no, desde el contexto)."""
    if math.isclose(margin, sample.crop_margin):
        return sample.crop
    return context_crop(sample, sample.box, margin)


def make_input(sample, cfg: ExpConfig) -> np.ndarray:
    """Entrada SIN aumentos (evaluación): recorte → unit → [CLAHE] → finish."""
    spec = cfg.spec()
    unit = unit_input(crop_for(sample, cfg.crop_margin), spec.unit_spec)
    if cfg.clahe:
        unit = clahe_l(unit)
    return finish_input(unit, spec)


def random_erase(unit, rng, area) -> np.ndarray:
    """Rectángulo pequeño relleno con el color MEDIO del recorte (no altera el tono global)."""
    h, w = unit.shape[:2]
    frac = rng.uniform(*area)
    aspect = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
    eh = int(round(min(h, math.sqrt(frac * h * w * aspect))))
    ew = int(round(min(w, math.sqrt(frac * h * w / aspect))))
    if eh < 1 or ew < 1:
        return unit
    y0 = int(rng.integers(0, h - eh + 1))
    x0 = int(rng.integers(0, w - ew + 1))
    out = unit.copy()
    out[y0:y0 + eh, x0:x0 + ew, :] = unit.reshape(-1, unit.shape[2]).mean(axis=0)
    return out


def illumination_gradient(unit, rng, span) -> np.ndarray:
    """Rampa lineal multiplicativa (de ``span[0]`` a ``span[1]``) en una dirección al azar;
    el MISMO factor en los tres canales (no cambia el tono)."""
    h, w = unit.shape[:2]
    angle = rng.uniform(0.0, 2.0 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = (xx - (w - 1) / 2) * math.cos(angle) + (yy - (h - 1) / 2) * math.sin(angle)
    proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
    low, high = (span[0], span[1]) if rng.random() < 0.5 else (span[1], span[0])
    ramp = (low + (high - low) * proj)[:, :, None]
    return np.clip(unit * ramp, 0.0, 1.0).astype(np.float32)


def white_balance_gain(unit, rng, span) -> np.ndarray:
    """Balance de blancos simulado: ganancia por canal en ``span`` normalizada a media 1."""
    gains = rng.uniform(span[0], span[1], size=unit.shape[2]).astype(np.float32)
    gains /= np.float32(gains.mean())
    return np.clip(unit * gains[None, None, :], 0.0, 1.0).astype(np.float32)


def augment_input(sample, rng, cfg: ExpConfig, stats=None) -> np.ndarray:
    """Entrada AUMENTADA (solo entrenamiento) con el MISMO final que ``make_input``."""
    params = AUGMENTS[cfg.aumentos]
    spec = cfg.spec()
    box = jitter_box(sample.box, sample.image_shape, rng, params)
    crop = context_crop(sample, box, cfg.crop_margin, stats)
    unit = unit_input(crop, spec.unit_spec)
    unit = photometric_multi(geometric_multi(unit, rng, params), rng, params)
    if params.get("gradiente_p") and rng.random() < params["gradiente_p"]:
        unit = illumination_gradient(unit, rng, params["gradiente"])
    if cfg.balance_blancos is not None:
        unit = white_balance_gain(unit, rng, cfg.balance_blancos)
    if params.get("erase_p") and rng.random() < params["erase_p"]:
        unit = random_erase(unit, rng, params["erase_area"])
    gains = None
    if params.get("ganancia_rama_forma"):
        gains = rng.uniform(*params["ganancia_rama_forma"], size=3)
    if cfg.clahe:
        unit = clahe_l(unit)
    return finish_with_shape_gain(unit, spec, gains)


# ---------------------------------------------------------------------------
# Objetivos, pesos y muestreo
# ---------------------------------------------------------------------------


def epoch_indices(samples, cfg: ExpConfig, rng) -> np.ndarray:
    """Índices de la época: todos (``pesos``) o sorteo equilibrado por figura×color."""
    n = len(samples)
    if cfg.muestreo == "pesos":
        return np.arange(n)
    combos = [D.combo(s) for s in samples]
    counts = Counter(combos)
    p = np.array([1.0 / counts[c] for c in combos])
    return rng.choice(n, size=n, replace=True, p=p / p.sum())


def fit_weights(samples, cfg: ExpConfig):
    """``(w_forma, w_color, info)``: pesos de clase (M2d) o uniformes con muestreo equilibrado."""
    if cfg.muestreo == "pesos":
        return D.head_weights(samples)
    _, _, mask = D.targets(samples)
    return (np.ones(len(samples), np.float32), mask.astype(np.float32),
            {"forma": "uniforme (muestreo equilibrado)", "color": "uniforme en positivos"})


# ---------------------------------------------------------------------------
# Modelo y entrenamiento (solo .venv-train)
# ---------------------------------------------------------------------------


def build_model(cfg: ExpConfig):
    """Misma topología que ``training.fc_model.build_fc_model`` con los hiperparámetros de ``cfg``.

    Los nombres de capa (``conv{i}``, ``bn{i}``, ``dense``, ``color_dense``) son los
    mismos: la exportación de M2d (BN plegada, ONNX de 2 salidas, NumPy) sirve igual.
    """
    import keras
    from keras import layers

    from training.fc_model import COLOR_HEAD, SHAPE_HEAD
    from training.model import BN_EPSILON, BN_MOMENTUM, LEARNING_RATE

    spec = cfg.spec()
    inputs = keras.Input(shape=(spec.size, spec.size, spec.num_channels), name="entrada")
    x = inputs
    for i, f in enumerate(cfg.filters):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(epsilon=BN_EPSILON, momentum=BN_MOMENTUM, name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(cfg.dropout, name="dropout")(x)
    shape_out = layers.Identity(name=SHAPE_HEAD)(
        layers.Dense(len(CLASS_LABELS), activation="softmax", name="dense")(x))
    color_out = layers.Identity(name=COLOR_HEAD)(
        layers.Dense(len(COLORS), activation="softmax", name="color_dense")(x))
    model = keras.Model(inputs, {SHAPE_HEAD: shape_out, COLOR_HEAD: color_out},
                        name="cnn_forma_color")
    if cfg.weight_decay > 0:
        optimizer = keras.optimizers.AdamW(LEARNING_RATE, weight_decay=cfg.weight_decay)
    else:
        optimizer = keras.optimizers.Adam(LEARNING_RATE)
    shape_loss = (keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing)
                  if cfg.label_smoothing > 0 else "sparse_categorical_crossentropy")
    model.compile(optimizer=optimizer,
                  loss={SHAPE_HEAD: shape_loss, COLOR_HEAD: "sparse_categorical_crossentropy"},
                  loss_weights={SHAPE_HEAD: 1.0, COLOR_HEAD: 1.0})
    return model


def train_model(train_samples, cfg: ExpConfig, seed, *, eval_x=None, guard=None, log=None,
                monitor=False):
    """Entrena hasta ``cfg.epochs`` épocas desde cero (parada temprana si ``cfg.parada``).

    Con parada temprana, las predicciones de los ``checkpoints`` no alcanzados son
    las de la época de parada (``info["parada_epoca"]``).

    Si ``eval_x`` se da, devuelve las probabilidades de las dos cabezas en cada
    ``checkpoint`` (solo predice: no influye en el entrenamiento). ``monitor``
    añade a la historia la exactitud de forma/color sobre los recortes de
    entrenamiento SIN aumentos (``acc_forma_train``/``acc_color_train``; solo
    predice). Devuelve ``(modelo, {época: (p_forma, p_color)}, info)``.
    """
    from training.fc_model import COLOR_HEAD, SHAPE_HEAD, predict_fc
    from training.model import BATCH_SIZE, seed_everything

    seed_everything(seed)
    model = build_model(cfg)
    rng = np.random.default_rng(seed)
    y_shape, y_color, _ = D.targets(train_samples)
    w_shape, w_color, weight_info = fit_weights(train_samples, cfg)
    stats, history, out = {}, [], {}
    plain = None
    if monitor:
        plain = np.stack([make_input(s, cfg) for s in train_samples]).astype(np.float32)
        _, _, mask = D.targets(train_samples)
        positive = mask > 0
    t0 = time.monotonic()
    ema, best, best_epoch, stopped = None, None, 0, None
    for epoch in range(1, cfg.epochs + 1):
        if guard is not None:
            guard()
        idx = epoch_indices(train_samples, cfg, rng)
        x = np.stack([augment_input(train_samples[i], rng, cfg, stats) for i in idx])
        ys = y_shape[idx]
        if cfg.label_smoothing > 0:
            ys = np.eye(len(CLASS_LABELS), dtype=np.float32)[ys]
        result = model.fit(x.astype(np.float32), {SHAPE_HEAD: ys, COLOR_HEAD: y_color[idx]},
                           sample_weight={SHAPE_HEAD: w_shape[idx], COLOR_HEAD: w_color[idx]},
                           batch_size=BATCH_SIZE, epochs=1, verbose=0, shuffle=True)
        history.append({"epoch": epoch, **{k: float(v[0]) for k, v in result.history.items()}})
        if plain is not None:
            ps, pc = predict_fc(model, plain)
            history[-1]["acc_forma_train"] = float(np.mean(np.argmax(ps, 1) == y_shape))
            history[-1]["acc_color_train"] = float(np.mean(
                np.argmax(pc, 1)[positive] == y_color[positive])) if positive.any() else None
        if eval_x is not None and epoch in cfg.checkpoints:
            out[epoch] = predict_fc(model, eval_x)
        if log is not None and (epoch == 1 or epoch % 10 == 0):
            log(f"  época {epoch}/{cfg.epochs} pérdida {history[-1].get('loss', float('nan')):.3f}")
        if cfg.parada:
            loss = history[-1]["loss"]
            ema = loss if ema is None else 0.7 * ema + 0.3 * loss
            if best is None or ema < best * 0.995:
                best, best_epoch = ema, epoch
            elif epoch >= cfg.parada_min and epoch - best_epoch >= cfg.parada \
                    and epoch < cfg.epochs:
                stopped = epoch
                break
    if stopped is not None and eval_x is not None:
        final = predict_fc(model, eval_x)
        for e in cfg.checkpoints:
            out.setdefault(e, final)
    info = {"seconds": round(time.monotonic() - t0, 1), "history": history,
            "parada_epoca": stopped,
            "class_weights": weight_info, "augment_crops": stats, "train": len(train_samples)}
    return model, out, info


# ---------------------------------------------------------------------------
# Almacén de pliegues (reanudable, fuera de Git)
# ---------------------------------------------------------------------------


class LosoStore:
    """``<raíz>/<config>-<clave[:10]>/s<semilla>/<pliegue>.npz`` + ``.json``."""

    def __init__(self, root, cfg: ExpConfig, data_digest: str):
        self.cfg = cfg
        self.dir = Path(root) / f"{cfg.name}-{cfg.key[:10]}"
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self.dir / "config.json"
        payload = {"config": cfg.to_jsonable(), "key": cfg.key, "data_digest": data_digest}
        if stamp.is_file():
            saved = json.loads(stamp.read_text(encoding="utf-8"))
            if saved.get("key") != cfg.key or saved.get("data_digest") != data_digest:
                raise RuntimeError(f"Almacén incoherente en {self.dir} (otra config o datos)")
        else:
            stamp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    def paths(self, seed, fold_name):
        folder = self.dir / f"s{seed}"
        folder.mkdir(exist_ok=True)
        return folder / f"{fold_name}.npz", folder / f"{fold_name}.json"

    def load(self, seed, fold_name):
        npz, info = self.paths(seed, fold_name)
        if not (npz.is_file() and info.is_file()):
            return None
        with np.load(npz) as data:
            keys = [str(k) for k in data["keys"]]
            probs = {int(e): (data[f"forma_{e}"], data[f"color_{e}"])
                     for e in self.cfg.checkpoints}
        return keys, probs, json.loads(info.read_text(encoding="utf-8"))

    def save(self, seed, fold_name, keys, probs, info):
        npz, info_path = self.paths(seed, fold_name)
        arrays = {"keys": np.asarray(keys)}
        for epoch, (ps, pc) in probs.items():
            arrays[f"forma_{epoch}"] = np.asarray(ps)
            arrays[f"color_{epoch}"] = np.asarray(pc)
        tmp = npz.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        info_path.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        tmp.replace(npz)  # el .npz final marca el pliegue terminado


def run_loso(samples, cfg: ExpConfig, seeds, store_root, data_digest, *, folds=None,
             guard=None, log=print, only=None):
    """Entrena/reanuda todos los pliegues × semillas de ``cfg``. Devuelve el almacén."""
    from training.model import count_params, release

    folds = folds if folds is not None else loso_folds(samples)
    store = LosoStore(store_root, cfg, data_digest)
    for seed in seeds:
        for fold in folds:
            if only and fold.name not in only:
                continue
            keys = [samples[i].key for i in fold.test]
            saved = store.load(seed, fold.name)
            if saved is not None and saved[0] == keys:
                continue
            train_s = [samples[i] for i in fold.train]
            eval_x = np.stack([make_input(samples[i], cfg) for i in fold.test]).astype(np.float32)
            log(f"{cfg.name} s{seed} pliegue {fold.name}: {len(train_s)} entrenamiento, "
                f"{len(keys)} fuera")
            model, probs, info = train_model(train_s, cfg, seed, eval_x=eval_x, guard=guard)
            info.update(fold=fold.name, sessions=list(fold.sessions), test=len(keys),
                        params=count_params(model), seed=seed)
            store.save(seed, fold.name, keys, probs, info)
            del model
            release()
            log(f"{cfg.name} s{seed} pliegue {fold.name}: {info['seconds']} s")
    return store


# ---------------------------------------------------------------------------
# Métricas (lógica pura)
# ---------------------------------------------------------------------------


def macro_f1(y_true, y_pred, labels=None):
    """Macro-F1 sobre ``labels`` (por defecto, las clases presentes en la verdad).

    ``None`` si hay menos de 2 clases (un pliegue de una sola clase no mide
    discriminación). Una predicción de una clase ausente cuenta como falso
    positivo de esa clase y falso negativo de la verdadera, pero solo puntúan
    las clases de ``labels``.
    """
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    labels = sorted(set(y_true.tolist())) if labels is None else list(labels)
    if len(labels) < 2:
        return None
    scores = []
    for c in labels:
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores))


def fold_metrics(samples, shape_probs, color_probs) -> dict:
    """Métricas argmax de un pliegue: macro-F1/exactitud de forma, color, distribución."""
    y_shape, y_color, mask = D.targets(samples)
    ps = np.argmax(shape_probs, 1)
    pc = np.argmax(color_probs, 1)
    positive = mask > 0
    present = sorted(set(y_shape.tolist()))
    recall = {}
    for c in present:
        rows = y_shape == c
        recall[CLASS_LABELS[c]] = float(np.mean(ps[rows] == c))
    return {
        "n": len(samples),
        "clases": [CLASS_LABELS[c] for c in present],
        "macro_f1_forma": macro_f1(y_shape, ps),
        "exactitud_forma": float(np.mean(ps == y_shape)) if len(samples) else None,
        "recobrado_por_clase": recall,
        "prediccion": {CLASS_LABELS[c]: int(np.sum(ps == c)) for c in range(len(CLASS_LABELS))},
        "color_positivos": (float(np.mean(pc[positive] == y_color[positive]))
                            if positive.any() else None),
        "n_positivos": int(positive.sum()),
        "no_fiable": len(samples) < SMALL_FOLD_N or len(present) < 2,
    }


def _sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(per_fold_seed, folds_order) -> dict:
    """Agrega ``{(pliegue, semilla): métricas}``.

    * Por pliegue: media de las semillas.
    * ``macro_f1_media``/``sd``: media y desviación ENTRE pliegues (los pliegues
      con < 2 clases no tienen macro-F1 y no entran).
    * ``*_fiables``: lo mismo solo con pliegues de n ≥ ``SMALL_FOLD_N``.
    * ``sd_semillas``: desviación de la media entre pliegues de cada semilla.
    """
    seeds = sorted({s for _, s in per_fold_seed})
    rows = {}
    for fold in folds_order:
        ms = [per_fold_seed[(fold, s)] for s in seeds if (fold, s) in per_fold_seed]
        if not ms:
            continue
        f1 = [m["macro_f1_forma"] for m in ms if m["macro_f1_forma"] is not None]
        acc = [m["exactitud_forma"] for m in ms]
        col = [m["color_positivos"] for m in ms if m["color_positivos"] is not None]
        rows[fold] = {"n": ms[0]["n"], "no_fiable": ms[0]["no_fiable"],
                      "clases": ms[0]["clases"],
                      "macro_f1_forma": statistics.fmean(f1) if f1 else None,
                      "exactitud_forma": statistics.fmean(acc),
                      "color_positivos": statistics.fmean(col) if col else None,
                      "semillas": len(ms)}
    f1_all = [r["macro_f1_forma"] for r in rows.values() if r["macro_f1_forma"] is not None]
    f1_rel = [r["macro_f1_forma"] for r in rows.values()
              if r["macro_f1_forma"] is not None and not r["no_fiable"]]
    acc_all = [r["exactitud_forma"] for r in rows.values()]
    per_seed = []
    for s in seeds:
        vals = [per_fold_seed[(f, s)]["macro_f1_forma"] for f in rows
                if (f, s) in per_fold_seed and per_fold_seed[(f, s)]["macro_f1_forma"] is not None]
        if vals:
            per_seed.append(statistics.fmean(vals))
    return {
        "por_pliegue": rows,
        "macro_f1_media": statistics.fmean(f1_all) if f1_all else None,
        "macro_f1_sd": _sd(f1_all),
        "pliegues_con_macro_f1": len(f1_all),
        "macro_f1_media_fiables": statistics.fmean(f1_rel) if f1_rel else None,
        "macro_f1_sd_fiables": _sd(f1_rel),
        "pliegues_fiables": len(f1_rel),
        "exactitud_media": statistics.fmean(acc_all) if acc_all else None,
        "exactitud_sd": _sd(acc_all),
        "macro_f1_por_semilla": dict(zip(seeds, per_seed)),
        "sd_semillas": _sd(per_seed),
    }


def compare(base_summary, cand_summary) -> dict:
    """Δ macro-F1 medio frente a ``base`` y el criterio pre-registrado.

    Convincente ⇔ Δ > desviación entre pliegues (la mayor de las dos
    configuraciones). Se informa también la desviación de las diferencias
    pareadas por pliegue (más sensible, solo informativa).
    """
    b, c = base_summary, cand_summary
    if b["macro_f1_media"] is None or c["macro_f1_media"] is None:
        return {"delta": None, "convincente": False}
    delta = c["macro_f1_media"] - b["macro_f1_media"]
    threshold = max(b["macro_f1_sd"], c["macro_f1_sd"])
    paired = [c["por_pliegue"][f]["macro_f1_forma"] - b["por_pliegue"][f]["macro_f1_forma"]
              for f in b["por_pliegue"] if f in c["por_pliegue"]
              and b["por_pliegue"][f]["macro_f1_forma"] is not None
              and c["por_pliegue"][f]["macro_f1_forma"] is not None]
    return {"delta": delta, "umbral_sd_pliegues": threshold, "convincente": delta > threshold,
            "pareadas": paired, "sd_pareadas": _sd(paired),
            "pliegues_mejor": sum(1 for d in paired if d > 0),
            "pliegues_peor": sum(1 for d in paired if d < 0)}


def oof_matrix(samples, store: LosoStore, seeds, folds, epoch):
    """Predicciones fuera de muestra por semilla: ``{semilla: (idx, p_forma, p_color)}``."""
    index_of = {s.key: i for i, s in enumerate(samples)}
    out = {}
    for seed in seeds:
        idx, ps, pc = [], [], []
        for fold in folds:
            saved = store.load(seed, fold.name)
            if saved is None:
                raise RuntimeError(f"Falta el pliegue {fold.name} (semilla {seed})")
            keys, probs, _ = saved
            idx += [index_of[k] for k in keys]
            ps.append(probs[epoch][0])
            pc.append(probs[epoch][1])
        out[seed] = (np.asarray(idx), np.concatenate(ps), np.concatenate(pc))
    return out


def evaluate_store(samples, store: LosoStore, seeds, folds, epoch) -> dict:
    """``summarize`` de un almacén completo en la época ``epoch`` (+ macro-F1 agrupado)."""
    per = {}
    pooled = {}
    for seed, (idx, ps, pc) in oof_matrix(samples, store, seeds, folds, epoch).items():
        sub = [samples[i] for i in idx]
        y, _, _ = D.targets(sub)
        pooled[seed] = macro_f1(y, np.argmax(ps, 1), labels=range(len(CLASS_LABELS)))
        start = 0
        for fold in folds:
            n = len(fold.test)
            per[(fold.name, seed)] = fold_metrics(sub[start:start + n], ps[start:start + n],
                                                  pc[start:start + n])
            start += n
    out = summarize(per, [f.name for f in folds])
    out["macro_f1_agrupado_por_semilla"] = pooled
    out["epoch"] = epoch
    out["detalle"] = {f"{k[0]}|s{k[1]}": v for k, v in per.items()}
    return out
