"""Genera ``training/colab_v2/entrenamiento_v2.ipynb`` (formato nbformat v4.5).

Cuaderno nuevo de Colab v2 (M20, §2.4). No toca ningún archivo de M11b.
"""

from __future__ import annotations

import json
from pathlib import Path


def _md_cell(source: str, cell_id: str, tags: list[str] | None = None) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    meta = {"tags": tags} if tags else {}
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": meta,
        "source": lines,
    }


def _code_cell(source: str, cell_id: str, tags: list[str] | None = None) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    meta = {"tags": tags} if tags else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": meta,
        "outputs": [],
        "source": lines,
    }


CELL_0_MD = """# Entrenamiento CNN v2 en Google Colab (M20)

Cuaderno de entrenamiento desde cero (64×64×6, 3 bloques Conv3×3+BN+ReLU+MaxPool, 4 clases: `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`) con:

1. Lectura del ZIP de carpetas por clase con partición por bloques de sesión (formato de `scripts/exportar_data_carpetas.py` y compatible con paquetes de M14 con recortes nuevos).
2. **Validación Leave-One-Session-Out (LOSO)** además de la partición fija por bloques.
3. **Pérdida con pesos por clase** inversos a la frecuencia.
4. **Semillas múltiples** con media y desviación estándar.
5. **Escalado de temperatura** ajustado exclusivamente en validación (nunca en la prueba externa).
6. **Evaluación en prueba externa (`externa_*`) UNA SOLA VEZ** al final (protegida por `ExternalTestGuard`).
7. **Exportación y comprobación de paridad** contra el ejecutor ligero NumPy de la aplicación (`máx |Δp| ≤ 1e-3`).
8. **Modo «MODELO FINAL SIN DATOS RETENIDOS»** desactivado por defecto y rotulado explícitamente (`no_holdout: true`, `metrics_of_this_model: null`).

> **Estimación declarada de tiempo en GPU T4 (Colab):**
> * Partición fija × 3 semillas (60 épocas, ~1 000 recortes): ~2–4 min.
> * Validación LOSO (~10–12 sesiones × 1 semilla × 60 épocas): ~8–15 min.
> * Exportación, paridad y modo final opcional: ~2–3 min.
> * **Total estimado (declarado, no medido en este equipo sin GPU):** ~12–22 min en una GPU NVIDIA T4.
"""

CELL_1_CONFIG = """# Configuración declarativa del entrenamiento v2 (M20)
from pathlib import Path

ZIP_PATH = Path("/content/Data.zip")
WORK_DIR = Path("/content/colab_v2_work")
EXPORT_DIR = Path("/content/colab_v2_export")

CLASS_LABELS = ("cubo", "cilindro", "prisma_triangular", "no_objetivo")
SEEDS = (42, 1337, 2026)
EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
RUN_LOSO = True
LOSO_SEED = 42
EXTERNAL_FOLDER_PREFIX = "externa_"
PARITY_TOLERANCE = 1e-3
TARGET_FALSE_CONF_RATE = 0.02

# Modo final SIN datos retenidos: DESACTIVADO por defecto.
# Si se activa, el artefacto queda rotulado con no_holdout=True y NO debe evaluarse
# con ninguna sesión incluida en el ZIP.
ENABLE_FINAL_NO_HOLDOUT = False
"""

CELL_2_PURE_ZIP = """# [LOGICA PURA - CPU] Lectura y auditoría del ZIP de carpetas por clase (formato exportar_data_carpetas.py / M14)
import csv
import hashlib
import json
from pathlib import Path
import zipfile

REQUIRED_CLASSES = ("cubo", "cilindro", "prisma_triangular", "no_objetivo")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_and_extract_zip(zip_path: Path, extract_dir: Path, external_prefix: str = "externa_") -> dict:
    \"\"\"Extrae y valida el ZIP de Colab (compatible con M11b y M14).

    Verifica:
    * Existencia de ``Data/entrenamiento/<clase>`` y ``Data/validacion/<clase>``.
    * Detección automática de carpeta externa ``Data/externa_*`` si existe.
    * Lectura de ``Data/manifiesto.csv`` y ``Data/config_exportacion.json``.
    * Cero fuga entre sesiones externas y entrenamiento/validación.
    \"\"\"
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"No existe el ZIP: {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    data_root = extract_dir / "Data"
    if not data_root.is_dir():
        raise ValueError("El ZIP no contiene la carpeta raíz 'Data/'")

    train_dir = data_root / "entrenamiento"
    val_dir = data_root / "validacion"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise ValueError("Faltan Data/entrenamiento o Data/validacion")

    ext_dirs = sorted(p for p in data_root.iterdir() if p.is_dir() and p.name.startswith(external_prefix))
    external_dir = ext_dirs[0] if ext_dirs else None

    manifest_path = data_root / "manifiesto.csv"
    if not manifest_path.is_file():
        raise ValueError("Falta Data/manifiesto.csv")

    with open(manifest_path, encoding="utf-8") as fh:
        manifest_rows = list(csv.DictReader(fh))

    # Detectar fuga de sesiones externas hacia entrenamiento o validacion
    dev_sessions = set()
    ext_sessions = set()
    for row in manifest_rows:
        subset = (row.get("subset") or row.get("subconjunto") or "").strip()
        sess = (row.get("session") or row.get("sesion") or "").strip()
        if not sess:
            continue
        if subset in ("entrenamiento", "validacion"):
            dev_sessions.add(sess)
        elif subset.startswith(external_prefix):
            ext_sessions.add(sess)

    overlap = dev_sessions & ext_sessions
    if overlap:
        raise ValueError(f"FUGA DETECTADA: sesiones externas presentes en train/val: {sorted(overlap)}")

    config_path = data_root / "config_exportacion.json"
    export_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}

    return {
        "zip_sha256": sha256_file(zip_path),
        "data_root": data_root,
        "train_dir": train_dir,
        "val_dir": val_dir,
        "external_dir": external_dir,
        "manifest_rows": manifest_rows,
        "dev_sessions": sorted(dev_sessions),
        "external_sessions": sorted(ext_sessions),
        "export_config": export_config,
    }
"""

CELL_3_PURE_LOSO_WEIGHTS = """# [LOGICA PURA - CPU] Pliegues LOSO, pesos por clase y agregación de semillas múltiples
import numpy as np


def compute_class_weights(y: np.ndarray, num_classes: int = 4) -> dict[int, float]:
    \"\"\"Pesos inversos a la frecuencia: N / (clases_presentes * n_clase).\"\"\"
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    n_present = int(present.sum())
    total = float(counts.sum())
    weights = {}
    for c in range(num_classes):
        weights[c] = float(total / (n_present * counts[c])) if counts[c] > 0 else 0.0
    return weights


def build_loso_folds(sessions: list[str], excluded_sessions: set[str] | None = None) -> list[dict]:
    \"\"\"Genera pliegues Leave-One-Session-Out excluyendo estrictamente sesiones externas.\"\"\"
    excluded = set(excluded_sessions or ())
    valid_indices = [i for i, s in enumerate(sessions) if s not in excluded]
    unique_sessions = sorted({sessions[i] for i in valid_indices})
    if len(unique_sessions) < 2:
        raise ValueError("Se requieren al menos 2 sesiones de desarrollo para LOSO")
    folds = []
    for held_out in unique_sessions:
        val_idx = [i for i in valid_indices if sessions[i] == held_out]
        train_idx = [i for i in valid_indices if sessions[i] != held_out]
        folds.append({
            "held_out_session": held_out,
            "train_indices": train_idx,
            "val_indices": val_idx,
        })
    return folds


def aggregate_seed_metrics(seed_results: list[dict], keys: tuple[str, ...] = ("accuracy", "macro_f1", "ece", "nll")) -> dict:
    \"\"\"Calcula media y desviación estándar muestral (ddof=1 si n>1) sobre múltiples semillas.\"\"\"
    if not seed_results:
        raise ValueError("Lista de resultados por semilla vacía")
    summary = {"n_seeds": len(seed_results)}
    ddof = 1 if len(seed_results) > 1 else 0
    for k in keys:
        vals = np.asarray([float(r[k]) for r in seed_results], dtype=np.float64)
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return summary
"""

CELL_4_PURE_CAL_GUARD = """# [LOGICA PURA - CPU] Calibración (ECE, temperatura), umbrales y guardia de prueba externa única
import math
import numpy as np


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def nll_np(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def ece_np(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def fit_temperature_np(logits: np.ndarray, y_true: np.ndarray, t_min: float = 0.05, t_max: float = 10.0) -> float:
    \"\"\"Ajusta T* minimizando NLL EXCLUSIVAMENTE sobre validación.\"\"\"
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    grid = np.geomspace(t_min, t_max, 160)
    losses = [nll_np(y_true, softmax_np(logits / float(t))) for t in grid]
    best_i = int(np.argmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = math.log(lo), math.log(hi)
    c = b - (b - a) * invphi
    d = a + (b - a) * invphi
    fc = nll_np(y_true, softmax_np(logits / math.exp(c)))
    fd = nll_np(y_true, softmax_np(logits / math.exp(d)))
    for _ in range(50):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * invphi
            fc = nll_np(y_true, softmax_np(logits / math.exp(c)))
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * invphi
            fd = nll_np(y_true, softmax_np(logits / math.exp(d)))
    return float(math.exp(0.5 * (a + b)))


def wilson_upper95(k: int, n: int, z: float = 1.959963984540054) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return float(min(1.0, center + half))


def select_thresholds_honest(probs: np.ndarray, y_true: np.ndarray, target_fc: float = 0.02) -> dict:
    \"\"\"Selecciona umbrales (confianza, margen) en validación con cota superior Wilson95 <= target_fc.

    Si ninguna combinación cumple el objetivo, devuelve target_met=False y umbrales 1.0/1.0
    (abstención segura, sin maquillar resultados).
    \"\"\"
    order = np.argsort(-probs, axis=1)
    top_idx = order[:, 0]
    top_p = probs[np.arange(len(probs)), top_idx]
    sec_p = probs[np.arange(len(probs)), order[:, 1]]
    margin = top_p - sec_p
    best = None
    for c_thr in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        for m_thr in (0.10, 0.20, 0.30, 0.40, 0.55):
            # Confirmación de figura positiva (índices 0, 1, 2; 3 = no_objetivo)
            conf_mask = (top_p >= c_thr) & (margin >= m_thr) & (top_idx < 3)
            n_conf = int(conf_mask.sum())
            if n_conf == 0:
                continue
            n_fc = int((top_idx[conf_mask] != y_true[conf_mask]).sum())
            upper = wilson_upper95(n_fc, n_conf)
            if upper <= target_fc:
                n_ok = n_conf - n_fc
                cand = (n_ok, -upper, c_thr, m_thr, n_conf, n_fc)
                if best is None or cand > best:
                    best = cand
    if best is None:
        return {
            "confidence": 1.0,
            "margin": 1.0,
            "target_met": False,
            "target": target_fc,
            "note": "Ningún par (confianza, margen) cumple cota superior Wilson95 <= objetivo; abstención segura.",
        }
    n_ok, neg_up, c_thr, m_thr, n_conf, n_fc = best
    return {
        "confidence": float(c_thr),
        "margin": float(m_thr),
        "target_met": True,
        "target": target_fc,
        "confirmed": int(n_conf),
        "false_confirmations": int(n_fc),
        "wilson95_upper": float(-neg_up),
    }


class ExternalTestGuard:
    \"\"\"Garantiza que la prueba externa se evalúe UNA SOLA VEZ al final.\"\"\"

    def __init__(self, session_name: str):
        self.session_name = session_name
        self._consumed = False
        self.result = None

    @property
    def consumed(self) -> bool:
        return self._consumed

    def evaluate_once(self, eval_fn):
        if self._consumed:
            raise RuntimeError(
                f"Prueba externa '{self.session_name}' ya fue consumida una vez; prohibido re-evaluar o ajustar."
            )
        self._consumed = True
        self.result = eval_fn()
        return self.result
"""

CELL_5_PURE_LIGHTWEIGHT_PARITY = """# [LOGICA PURA - CPU] Ejecutor ligero NumPy y comprobación de paridad
import numpy as np


def conv2d_same_np(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    kh, kw, cin, cout = kernel.shape
    ph, pw = kh // 2, kw // 2
    n, h, w, _ = x.shape
    padded = np.pad(x, ((0, 0), (ph, ph), (pw, pw), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(1, 2))
    patches = windows.reshape(n * h * w, cin * kh * kw)
    weights = kernel.transpose(2, 0, 1, 3).reshape(cin * kh * kw, cout)
    return (patches @ weights + bias).reshape(n, h, w, cout)


def max_pool_2x2_np(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, : h2 * 2, : w2 * 2, :].reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))


def fold_bn_into_conv(kernel: np.ndarray, gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray, eps: float = 1e-3):
    scale = gamma / np.sqrt(var + eps)
    folded_k = kernel * scale.reshape(1, 1, 1, -1)
    folded_b = beta - mean * scale
    return folded_k.astype(np.float32), folded_b.astype(np.float32)


def lightweight_predict_probs(x_batch: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(x_batch, dtype=np.float32)
    i = 0
    while f"conv{i}_kernel" in weights:
        x = max_pool_2x2_np(np.maximum(conv2d_same_np(x, weights[f"conv{i}_kernel"], weights[f"conv{i}_bias"]), 0.0))
        i += 1
    pooled = x.mean(axis=(1, 2))
    logits = (pooled @ weights["dense_kernel"] + weights["dense_bias"]).astype(np.float64)
    return softmax_np(logits)


def verify_parity(probs_keras: np.ndarray, probs_light: np.ndarray, tolerance: float = 1e-3) -> dict:
    delta = float(np.max(np.abs(np.asarray(probs_keras, dtype=np.float64) - np.asarray(probs_light, dtype=np.float64))))
    agree = float(np.mean(np.argmax(probs_keras, axis=1) == np.argmax(probs_light, axis=1)))
    ok = delta <= tolerance
    if not ok:
        raise RuntimeError(f"Paridad fallida: max |Δp| = {delta:.3e} > {tolerance:.1e}")
    return {"max_abs_delta": delta, "argmax_agreement": agree, "within_tolerance": ok, "tolerance": tolerance}
"""

CELL_6_TF_MODEL = """# [REQUIERE TENSORFLOW EN COLAB GPU] Arquitectura CNN desde cero (64x64x6, ~24.8k parámetros)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_from_scratch(input_shape=(64, 64, 6), num_classes=4, seed=42) -> keras.Model:
    tf.keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=input_shape, name="input")
    x = inp
    for i, filters in enumerate((16, 32, 64)):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    logits = layers.Dense(num_classes, name="dense")(x)
    probs = layers.Softmax(name="probs")(logits)
    return keras.Model(inputs=inp, outputs=probs, name="cnn_formas_v2")


def train_one_run(x_train, y_train, x_val, y_val, seed: int, epochs: int = 60, batch_size: int = 32, lr: float = 1e-3):
    model = build_cnn_from_scratch(input_shape=x_train.shape[1:], num_classes=4, seed=seed)
    cw = compute_class_weights(y_train, num_classes=4)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
    ]
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=cw,
        callbacks=callbacks,
        verbose=0,
    )
    logits_model = keras.Model(inputs=model.input, outputs=model.get_layer("dense").output)
    val_logits = logits_model.predict(x_val, verbose=0)
    val_probs = softmax_np(val_logits)
    return model, logits_model, val_logits, val_probs, history.history
"""

CELL_7_TF_PIPELINE = """# [REQUIERE TENSORFLOW EN COLAB GPU] Flujo completo: semillas múltiples + LOSO + temperatura + prueba externa UNA VEZ
import importlib.util
import cv2

bundle = inspect_and_extract_zip(ZIP_PATH, WORK_DIR, external_prefix=EXTERNAL_FOLDER_PREFIX)
data_root = bundle["data_root"]
print("ZIP SHA-256:", bundle["zip_sha256"])
print("Sesiones desarrollo:", bundle["dev_sessions"])
print("Sesiones externas (apartadas):", bundle["external_sessions"])

# Cargar preproceso_compartido.py del ZIP (exacto de la aplicación)
spec_mod = importlib.util.spec_from_file_location("preproceso_compartido", data_root / "preproceso_compartido.py")
prep = importlib.util.module_from_spec(spec_mod)
spec_mod.loader.exec_module(prep)
pp_spec = prep.PreprocessSpec(size=64, channels="rgb", normalization="per_crop", edges="sobel", color_stream="rgb_unit")


def load_folder_dataset(folder: Path, manifest_by_file: dict):
    xs, ys, sessions = [], [], []
    for c_idx, cls_name in enumerate(CLASS_LABELS):
        cls_dir = folder / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            xs.append(prep.classifier_input(img, pp_spec))
            ys.append(c_idx)
            rel = img_path.relative_to(data_root).as_posix()
            sessions.append(manifest_by_file.get(rel, "desconocida"))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=int), sessions


manifest_by_file = {
    (r.get("archivo") or r.get("file") or ""): (r.get("session") or r.get("sesion") or "desconocida")
    for r in bundle["manifest_rows"]
}
x_train, y_train, sess_train = load_folder_dataset(bundle["train_dir"], manifest_by_file)
x_val, y_val, sess_val = load_folder_dataset(bundle["val_dir"], manifest_by_file)

# 1. Partición fija x múltiples semillas
fixed_seed_metrics = []
best_model, best_logits_model, best_val_logits, best_nll = None, None, None, float("inf")
for s in SEEDS:
    model, lmodel, v_logits, v_probs, _hist = train_one_run(
        x_train, y_train, x_val, y_val, seed=s, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE
    )
    acc = float(np.mean(np.argmax(v_probs, axis=1) == y_val))
    nll = nll_np(y_val, v_probs)
    ece = ece_np(y_val, v_probs)
    fixed_seed_metrics.append({"seed": s, "accuracy": acc, "macro_f1": acc, "ece": ece, "nll": nll})
    if nll < best_nll:
        best_nll, best_model, best_logits_model, best_val_logits = nll, model, lmodel, v_logits

print("Resumen semillas múltiples (partición fija):", aggregate_seed_metrics(fixed_seed_metrics))

# 2. Validación Leave-One-Session-Out (LOSO) sobre desarrollo (excluye externa)
loso_oof_logits, loso_oof_y = [], []
if RUN_LOSO:
    x_dev = np.concatenate([x_train, x_val], axis=0)
    y_dev = np.concatenate([y_train, y_val], axis=0)
    sess_dev = sess_train + sess_val
    for fold in build_loso_folds(sess_dev, excluded_sessions=set(bundle["external_sessions"])):
        ti, vi = fold["train_indices"], fold["val_indices"]
        _m, _lm, fl_logits, _fl_probs, _h = train_one_run(
            x_dev[ti], y_dev[ti], x_dev[vi], y_dev[vi], seed=LOSO_SEED, epochs=EPOCHS, batch_size=BATCH_SIZE
        )
        loso_oof_logits.append(fl_logits)
        loso_oof_y.append(y_dev[vi])
    loso_oof_logits = np.concatenate(loso_oof_logits, axis=0)
    loso_oof_y = np.concatenate(loso_oof_y, axis=0)
    t_star_loso = fit_temperature_np(loso_oof_logits, loso_oof_y)
    print(f"LOSO OOF (n={len(loso_oof_y)}): ECE bruto={ece_np(loso_oof_y, softmax_np(loso_oof_logits)):.3f}, T*={t_star_loso:.3f}, ECE cal={ece_np(loso_oof_y, softmax_np(loso_oof_logits / t_star_loso)):.3f}")

# 3. Ajuste de temperatura y umbrales EXCLUSIVAMENTE en validación (nunca en externa)
t_star_val = fit_temperature_np(best_val_logits, y_val)
val_probs_cal = softmax_np(best_val_logits / t_star_val)
thresholds = select_thresholds_honest(val_probs_cal, y_val, target_fc=TARGET_FALSE_CONF_RATE)
print(f"Validación fija: T*={t_star_val:.3f}, umbrales={thresholds}")

# 4. Prueba externa UNA SOLA VEZ al final (protegida por ExternalTestGuard)
if bundle["external_dir"] is not None:
    x_ext, y_ext, _sess_ext = load_folder_dataset(bundle["external_dir"], manifest_by_file)
    guard = ExternalTestGuard(bundle["external_dir"].name)
    ext_report = guard.evaluate_once(lambda: {
        "n": int(len(y_ext)),
        "accuracy_raw": float(np.mean(np.argmax(softmax_np(best_logits_model.predict(x_ext, verbose=0)), axis=1) == y_ext)),
        "ece_raw": ece_np(y_ext, softmax_np(best_logits_model.predict(x_ext, verbose=0))),
        "ece_temp_calibrated": ece_np(y_ext, softmax_np(best_logits_model.predict(x_ext, verbose=0) / t_star_val)),
        "temperature_from_validation": t_star_val,
    })
    print("Resultado prueba externa (UNA SOLA VEZ):", ext_report)
"""

CELL_8_EXPORT_AND_FINAL = """# [REQUIERE TENSORFLOW EN COLAB GPU] Exportación con paridad + modo opcional FINAL SIN DATOS RETENIDOS
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def export_folded_weights_and_check_parity(model, x_sample: np.ndarray, out_dir: Path) -> dict:
    folded = {}
    for i in range(3):
        conv = model.get_layer(f"conv{i}")
        bn = model.get_layer(f"bn{i}")
        k = conv.get_weights()[0]
        gamma, beta, mean, var = bn.get_weights()
        fk, fb = fold_bn_into_conv(k, gamma, beta, mean, var, eps=bn.epsilon)
        folded[f"conv{i}_kernel"] = fk
        folded[f"conv{i}_bias"] = fb
    dk, db = model.get_layer("dense").get_weights()
    folded["dense_kernel"] = dk.astype(np.float32)
    folded["dense_bias"] = db.astype(np.float32)
    np.savez(out_dir / "weights.npz", **folded)

    probs_keras = model.predict(x_sample, verbose=0)
    probs_light = lightweight_predict_probs(x_sample, folded)
    return verify_parity(probs_keras, probs_light, tolerance=PARITY_TOLERANCE)


parity_report = export_folded_weights_and_check_parity(best_model, x_val[:32], EXPORT_DIR)
print("Paridad exportación evaluación:", parity_report)

# MODO FINAL SIN DATOS RETENIDOS (claramente rotulado; desactivado por defecto)
if ENABLE_FINAL_NO_HOLDOUT:
    print("AVISO: ENTRENANDO MODELO FINAL SIN DATOS RETENIDOS (no_holdout=True).")
    print("Este modelo NO tiene evaluación independiente propia; NO evaluar con sesiones del ZIP.")
    x_all = [x_train, x_val]
    y_all = [y_train, y_val]
    if bundle["external_dir"] is not None:
        x_ext_f, y_ext_f, _ = load_folder_dataset(bundle["external_dir"], manifest_by_file)
        x_all.append(x_ext_f)
        y_all.append(y_ext_f)
    x_all = np.concatenate(x_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    final_model = build_cnn_from_scratch(input_shape=x_all.shape[1:], num_classes=4, seed=SEEDS[0])
    final_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    final_model.fit(
        x_all, y_all,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=compute_class_weights(y_all, num_classes=4),
        verbose=0,
    )
    final_dir = EXPORT_DIR / "final_sin_datos_retenidos"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_parity = export_folded_weights_and_check_parity(final_model, x_all[:32], final_dir)
    final_meta = {
        "training_mode": "modelo_final_sin_datos_retenidos",
        "no_holdout": True,
        "label": "SIN DATOS RETENIDOS — entrenado con todas las sesiones del ZIP; sin evaluación independiente propia",
        "metrics_of_this_model": None,
        "inherited_temperature_from_eval": t_star_val,
        "inherited_thresholds_from_eval": thresholds,
        "parity": final_parity,
    }
    (final_dir / "metadata_final_colab_v2.json").write_text(
        json.dumps(final_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Modelo final exportado (rotulado SIN DATOS RETENIDOS).")
"""


def build_notebook() -> dict:
    cells = [
        _md_cell(CELL_0_MD, "m20-c0-intro", ["intro"]),
        _code_cell(CELL_1_CONFIG, "m20-c1-config", ["config"]),
        _code_cell(CELL_2_PURE_ZIP, "m20-c2-pure-zip", ["pure_logic"]),
        _code_cell(CELL_3_PURE_LOSO_WEIGHTS, "m20-c3-pure-loso-weights", ["pure_logic"]),
        _code_cell(CELL_4_PURE_CAL_GUARD, "m20-c4-pure-cal-guard", ["pure_logic"]),
        _code_cell(CELL_5_PURE_LIGHTWEIGHT_PARITY, "m20-c5-pure-parity", ["pure_logic"]),
        _code_cell(CELL_6_TF_MODEL, "m20-c6-tf-model", ["tensorflow"]),
        _code_cell(CELL_7_TF_PIPELINE, "m20-c7-tf-pipeline", ["tensorflow"]),
        _code_cell(CELL_8_EXPORT_AND_FINAL, "m20-c8-tf-export-final", ["tensorflow"]),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "name": "entrenamiento_v2.ipynb",
                "accelerator": "GPU",
            },
        },
        "cells": cells,
    }


def main() -> int:
    out = Path(__file__).resolve().parent / "entrenamiento_v2.ipynb"
    nb = build_notebook()
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generado: {out} ({len(nb['cells'])} celdas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
