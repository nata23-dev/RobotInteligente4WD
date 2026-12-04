"""Genera ``training/experimento_entrada/experimento_entrada.ipynb`` (nbformat v4.5).

Cuaderno autocontenido para Google Colab (GPU T4) del Experimento M22:
¿imagen completa o recorte? (CNN desde cero, protocolo LOSO, ≥3 semillas,
aumento de datos/ruido, reproducibilidad de m11b_evaluado, Grad-CAM + oclusión
por parches, tabla comparativa y recomendación automática según §6).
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


CELL_0_MD = """# Experimento M22 — ¿Imagen completa o recorte? (CNN desde cero, LOSO, aumento/ruido y Grad-CAM)

Este cuaderno implementa el experimento controlado **M22** para responder dos preguntas:
1. **¿Qué representación de entrada generaliza mejor a sesiones no vistas (LOSO)?**
2. **¿La red mira la figura o el fondo/estructura del robot?** (Grad-CAM + oclusión por parches).

### Variantes comparadas (misma arquitectura base desde cero, sin redes preentrenadas)
| Prioridad | ID variante | Entrada | Aumento/Ruido | Tiempo estimado T4 |
|---:|---|---|---|---:|
| 0 | `A_repro_m11b` | Reproducción de `colab/m11b_evaluado/modelo.keras` sobre `Data_colab.zip` | N/A (solo inferencia) | ~1 min |
| 1 | `C_completa_64_aug` | Imagen completa orientada (sin deformar), 64×64×6 | **Sí** | ~7 min |
| 2 | `A_recorte_actual_sin_aug` | Referencia A: recorte HSV actual, 64×64×6 | No | ~5 min |
| 3 | `A_recorte_actual_aug` | Ablación A: recorte HSV actual, 64×64×6 | **Sí** | ~6 min |
| 4 | `C_completa_64_sin_aug` | Ablación C: imagen completa, 64×64×6 | No | ~6 min |
| 5 | `E_contexto_64_aug` | Ventana de contexto `k=2.0×` centrada en centroide HSV, 64×64×6 | **Sí** | ~6 min |
| 6 | `B_recorte_m14_aug` | Recorte refinado M14 (`crop_refine`), 64×64×6 | **Sí** | ~6 min |
| 7 | `D_completa_128_aug` | Imagen completa orientada, 128×128×6 (4 bloques) | **Sí** | ~15 min |

> **Total estimado en GPU NVIDIA T4 gratuita (declarado, no medido en CPU local):** ~52–75 min si se corre todo de una vez.
> El cuaderno guarda **checkpoints por variante, semilla y pliegue LOSO** en Google Drive (`exp22_<variante>_<fecha>/`), por lo que puedes ejecutar 1 o 2 variantes por sesión y reanudar sin perder progreso.

### Reglas estrictas del protocolo
- **Sesión 11 (`externa_s11`)**: prueba externa de luz de demostración; **NO tiene color azul ni negativos (`no_objetivo=0`)**. Se evalúa **UNA SOLA VEZ** al final (protegida por `ExternalTestGuard`) y **nunca** decide la variante ganadora.
- **Sesión 10 (`sesion_10`)**: rotulada como ya consumida en M2d/M11b.
- **Cero fugas**: ningún original, duplicado SHA-256 ni bloque de ráfaga cruza particiones.
"""

CELL_1_DRIVE_CONFIG = """# 1. Montar Google Drive y declarar rutas y variantes a ejecutar
from datetime import date
from pathlib import Path

try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except Exception:
    IN_COLAB = False

# === CONFIGURACIÓN DE LA OPERADORA ===
DRIVE_ROOT = Path("/content/drive/MyDrive/RobotInteligente4WD_Exp22")
DATA_ZIP_PATH = DRIVE_ROOT / "exp22_datos_entrada.zip"
M11B_EVAL_DIR = DRIVE_ROOT / "m11b_evaluado"
DATA_COLAB_ZIP_PATH = DRIVE_ROOT / "Data_colab.zip"

# Fecha fija para agrupar carpetas exp22_<variante>_<fecha> y permitir reanudar entre días
RUN_DATE = date.today().isoformat()  # Ejemplo: "2026-12-04" — fija la misma fecha si reanudas otro día

# Orden de prioridad recomendado (puedes dejar solo un subconjunto para correr por partes)
VARIANTS_TO_RUN = [
    "C_completa_64_aug",
    "A_recorte_actual_sin_aug",
    "A_recorte_actual_aug",
    "C_completa_64_sin_aug",
    "E_contexto_64_aug",
    "B_recorte_m14_aug",
    "D_completa_128_aug",
]

# Activar SOLO cuando todas las variantes que deseas comparar hayan terminado su LOSO + Grad-CAM
RUN_FINAL_COMPARISON_AND_EXTERNAL_S11 = False

WORK_DIR = Path("/content/exp22_work")
print(f"IN_COLAB={IN_COLAB} | DRIVE_ROOT={DRIVE_ROOT} | RUN_DATE={RUN_DATE}")
"""

CELL_2_PURE_IO_AUDIT = """# [LOGICA PURA - CPU] Carga del paquete ZIP, auditoría de fugas y manejo de checkpoints
import csv
import hashlib
import json
from pathlib import Path
import zipfile

CLASSES = ("cubo", "cilindro", "prisma_triangular", "no_objetivo")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_and_audit_exp22_zip(zip_path: Path, extract_dir: Path) -> dict:
    \"\"\"Extrae ``exp22_datos_entrada.zip`` y audita estrictamente cero fugas.\"\"\"
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"No se encontró el ZIP: {zip_path}")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    manifest_path = extract_dir / "manifiesto_experimento.csv"
    config_path = extract_dir / "config_experimento.json"
    if not manifest_path.is_file() or not config_path.is_file():
        raise ValueError("El ZIP no contiene manifiesto_experimento.csv o config_experimento.json")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with manifest_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    ext_sess = str(cfg["data_policy"]["external_session"])
    dev = [r for r in rows if r["subset"] == "desarrollo"]
    ext = [r for r in rows if r["subset"] != "desarrollo"]

    if {r["original"] for r in dev} & {r["original"] for r in ext}:
        raise ValueError("FUGA: originales compartidos entre desarrollo y externa")
    if {r["original_sha256"] for r in dev} & {r["original_sha256"] for r in ext}:
        raise ValueError("FUGA: duplicados SHA-256 compartidos entre desarrollo y externa")
    if {r["block_id"] for r in dev} & {r["block_id"] for r in ext}:
        raise ValueError("FUGA: bloques compartidos entre desarrollo y externa")
    if ext_sess in {r["session"] for r in dev}:
        raise ValueError(f"FUGA: sesión externa {ext_sess} presente en desarrollo")

    return {
        "zip_sha256": sha256_file(zip_path),
        "extract_dir": extract_dir,
        "config": cfg,
        "manifest_rows": rows,
        "dev_sessions": sorted({r["session"] for r in dev}),
        "ext_sessions": sorted({r["session"] for r in ext}),
    }


def variant_output_dir(drive_root: Path, variant_id: str, run_date: str) -> Path:
    d = Path(drive_root) / f"exp22_{variant_id}_{run_date}"
    d.mkdir(parents=True, exist_ok=True)
    return d
"""

CELL_3_PURE_AUG_LOSO_METRICS = """# [LOGICA PURA - CPU] Aumento/ruido, pliegues LOSO sin fugas, métricas, bootstrap y calibración
import math
import cv2
import numpy as np


def augment_image_with_noise(img_bgr: np.ndarray, rng: np.random.Generator, box_norm=None, cfg: dict | None = None) -> np.ndarray:
    \"\"\"Aumento realista + ruido (gaussiano, sal y pimienta, fotometría, geometría, desenfoque) sin recortar la figura.\"\"\"
    c = cfg or {}
    h, w = img_bgr.shape[:2]
    angle = float(rng.uniform(*c.get("rotation_deg_range", (-12.0, 12.0))))
    scale = float(rng.uniform(*c.get("zoom_range", (0.90, 1.10))))
    dx = float(rng.uniform(*c.get("shift_frac_range", (-0.06, 0.06)))) * w
    dy = float(rng.uniform(*c.get("shift_frac_range", (-0.06, 0.06)))) * h

    if c.get("keep_figure_unclipped", True) and box_norm is not None:
        bx0, by0, bx1, by1 = box_norm
        corners = np.array(
            [[bx0 * w, by0 * h, 1.0], [bx1 * w, by0 * h, 1.0], [bx1 * w, by1 * h, 1.0], [bx0 * w, by1 * h, 1.0]],
            dtype=np.float64,
        )
        ok = False
        for sc in (scale, min(scale, 1.0), 0.95, 0.90):
            m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, sc)
            m[0, 2] += dx
            m[1, 2] += dy
            pts = corners @ m.T
            if pts[:, 0].min() >= 0 and pts[:, 0].max() <= w - 1 and pts[:, 1].min() >= 0 and pts[:, 1].max() <= h - 1:
                scale = sc
                ok = True
                break
        if not ok:
            angle, scale, dx, dy = 0.0, 1.0, 0.0, 0.0

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    out = cv2.warpAffine(img_bgr, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(*c.get("hue_delta_deg_cv_range", (-8, 8))))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(*c.get("saturation_scale_range", (0.85, 1.15)))), 0.0, 255.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    out_f = out.astype(np.float32) / 255.0
    out_f = np.clip(
        (out_f - 0.5) * float(rng.uniform(*c.get("contrast_range", (0.80, 1.20))))
        + 0.5
        + float(rng.uniform(*c.get("brightness_delta_range", (-0.12, 0.12)))),
        0.0,
        1.0,
    )
    out_f = np.power(out_f, float(rng.uniform(*c.get("gamma_range", (0.80, 1.25)))), dtype=np.float32)

    if rng.random() < float(c.get("blur_prob", 0.30)):
        out_f = cv2.GaussianBlur(out_f, (3, 3), float(rng.uniform(*c.get("blur_sigma_range", (0.3, 1.0)))))
    if rng.random() < float(c.get("gaussian_noise_prob", 0.50)):
        sigma = float(rng.uniform(*c.get("gaussian_noise_sigma_range", (0.01, 0.05))))
        out_f = np.clip(out_f + rng.normal(0.0, sigma, size=out_f.shape).astype(np.float32), 0.0, 1.0)
    if rng.random() < float(c.get("salt_pepper_apply_prob", 0.30)):
        p = float(rng.uniform(*c.get("salt_pepper_prob_range", (0.002, 0.015))))
        u = rng.random((h, w))
        out_f[u < 0.5 * p] = 0.0
        out_f[u > 1.0 - 0.5 * p] = 1.0

    return np.rint(np.clip(out_f, 0.0, 1.0) * 255.0).astype(np.uint8)


def build_loso_folds_with_inner_val(sessions: list[str], block_ids: list[str], seed: int = 42, val_frac: float = 0.15) -> list[dict]:
    \"\"\"Construye pliegues LOSO con validación interna por bloques (la sesión dejada fuera NUNCA se toca para early stopping).\"\"\"
    unique_sessions = sorted(set(sessions))
    if len(unique_sessions) < 2:
        raise ValueError("Se requieren al menos 2 sesiones para LOSO")
    folds = []
    rng = np.random.default_rng(seed)
    for held in unique_sessions:
        test_idx = [i for i, s in enumerate(sessions) if s == held]
        pool_idx = [i for i, s in enumerate(sessions) if s != held]
        pool_blocks = sorted({block_ids[i] for i in pool_idx})
        perm = rng.permutation(len(pool_blocks))
        n_val_b = max(1, int(round(val_frac * len(pool_blocks))))
        val_blocks = {pool_blocks[k] for k in perm[:n_val_b]}
        inner_val = [i for i in pool_idx if block_ids[i] in val_blocks]
        inner_train = [i for i in pool_idx if block_ids[i] not in val_blocks]
        if not inner_train:
            inner_train, inner_val = pool_idx, []
        # Auditoría interna: cero fuga de bloques o sesiones
        if {block_ids[i] for i in inner_train} & {block_ids[i] for i in inner_val}:
            raise RuntimeError("Fuga de bloque entre inner_train e inner_val")
        if held in {sessions[i] for i in pool_idx}:
            raise RuntimeError("Fuga de sesión dejada fuera")
        folds.append({
            "held_out_session": held,
            "train_indices": inner_train,
            "inner_val_indices": inner_val,
            "test_indices": test_idx,
        })
    return folds


def compute_class_weights(y: np.ndarray, num_classes: int = 4) -> dict[int, float]:
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    n_present = int((counts > 0).sum())
    total = float(counts.sum())
    return {c: (float(total / (n_present * counts[c])) if counts[c] > 0 else 0.0) for c in range(num_classes)}


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def ece_np(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    if len(y_true) == 0:
        return 0.0
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / len(y_true)) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, classes: tuple[str, ...] = CLASSES) -> dict:
    \"\"\"Calcula exactitud, macro-F1, sensibilidad por clase, confusión cilindro<->cubo, falsas confirmaciones no_objetivo y ECE.\"\"\"
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(y_true)
    pred = np.argmax(probs, axis=1) if n > 0 else np.empty((0,), dtype=int)
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    if n > 0:
        np.add.at(cm, (y_true, pred), 1)
    per_class = {}
    f1s = []
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        per_class[cname] = {
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "n": int(cm[i, :].sum()),
        }
        if cm[i, :].sum() > 0:
            f1s.append(f1)

    # Confusión cilindro <-> cubo (índices 0=cubo, 1=cilindro)
    n_cc = int(cm[0, :].sum() + cm[1, :].sum())
    cyl_cube_conf = float((cm[0, 1] + cm[1, 0]) / max(1, n_cc))

    # Falsas confirmaciones de no_objetivo (índice 3 predicho como figura positiva 0/1/2)
    n_neg = int(cm[3, :].sum())
    neg_fc_rate = float((cm[3, 0] + cm[3, 1] + cm[3, 2]) / max(1, n_neg)) if n_neg > 0 else None

    return {
        "n": int(n),
        "accuracy": float(np.mean(y_true == pred)) if n > 0 else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "macro_f1_all4": float(np.mean([per_class[c]["f1"] for c in classes])),
        "per_class": per_class,
        "confusion": cm.tolist(),
        "cyl_cube_confusion_rate": cyl_cube_conf,
        "no_objetivo_false_conf_rate": neg_fc_rate,
        "ece": ece_np(y_true, probs),
    }


def bootstrap_macro_f1_ci(y_true: np.ndarray, probs: np.ndarray, n_resamples: int = 2000, ci: float = 0.95, seed: int = 42) -> dict:
    \"\"\"Intervalo de confianza por remuestreo bootstrap sobre macro-F1.\"\"\"
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    vals = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        vals[b] = compute_full_metrics(y_true[idx], probs[idx])["macro_f1"]
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)),
        "ci_low": float(np.quantile(vals, alpha)),
        "ci_high": float(np.quantile(vals, 1.0 - alpha)),
    }


def paired_bootstrap_delta_macro_f1(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, n_resamples: int = 2000, seed: int = 42) -> dict:
    \"\"\"Prueba bootstrap pareada (B - A) sobre el mismo subconjunto de fotos.\"\"\"
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    n = len(y_true)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        fa = compute_full_metrics(y_true[idx], probs_a[idx])["macro_f1"]
        fb = compute_full_metrics(y_true[idx], probs_b[idx])["macro_f1"]
        deltas[b] = fb - fa
    p_one_sided = float(np.mean(deltas <= 0.0))
    return {
        "delta_mean": float(np.mean(deltas)),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "p_value_one_sided": p_one_sided,
    }
"""

CELL_4_PURE_GUARD_GRADCAM_DECISION = """# [LOGICA PURA - CPU] ExternalTestGuard, métrica Grad-CAM en caja y regla de decisión automática (§6)
import numpy as np


class ExternalTestGuard:
    \"\"\"Garantiza que la sesión externa (sesion_11) se evalúe UNA SOLA VEZ al final.\"\"\"

    def __init__(self, session_name: str = "sesion_11"):
        self.session_name = session_name
        self._consumed = False
        self.result = None

    @property
    def consumed(self) -> bool:
        return self._consumed

    def evaluate_once(self, eval_fn):
        if self._consumed:
            raise RuntimeError(
                f"Prueba externa '{self.session_name}' ya fue evaluada una vez; prohibido repetir o ajustar."
            )
        self._consumed = True
        self.result = eval_fn()
        return self.result


def gradcam_energy_in_box(heatmap: np.ndarray, box_norm_xyxy: tuple[float, float, float, float]) -> dict:
    \"\"\"Calcula la fracción de energía Grad-CAM que cae dentro de la caja de la figura.

    Parameters
    ----------
    heatmap : np.ndarray
        Mapa 2D no negativo (H, W) en [0, 1] o >= 0.
    box_norm_xyxy : tuple[float, float, float, float]
        Caja normalizada (x0, y0, x1, y1) en [0, 1].
    \"\"\"
    hm = np.maximum(np.asarray(heatmap, dtype=np.float64), 0.0)
    h, w = hm.shape[:2]
    total_energy = float(hm.sum())
    if total_energy <= 1e-12:
        return {"energy_in_box": 0.0, "box_area_fraction": 0.0, "concentration_ratio": 0.0}

    x0, y0, x1, y1 = box_norm_xyxy
    ix0 = max(0, min(w - 1, int(np.floor(x0 * w))))
    iy0 = max(0, min(h - 1, int(np.floor(y0 * h))))
    ix1 = max(ix0 + 1, min(w, int(np.ceil(x1 * w))))
    iy1 = max(iy0 + 1, min(h, int(np.ceil(y1 * h))))

    in_energy = float(hm[iy0:iy1, ix0:ix1].sum())
    frac = in_energy / total_energy
    area_frac = float((ix1 - ix0) * (iy1 - iy0)) / float(max(1, h * w))
    conc = frac / max(1e-6, area_frac)
    return {
        "energy_in_box": float(frac),
        "box_area_fraction": float(area_frac),
        "concentration_ratio": float(conc),
    }


def verify_m11b_reproduction(measured: dict, expected_cfg: dict) -> dict:
    \"\"\"Comprueba que la reproducción de m11b_evaluado cumple la tolerancia declarada.\"\"\"
    tol = float(expected_cfg["tolerance_abs"])
    checks = {
        "val_accuracy": abs(measured["val_accuracy"] - float(expected_cfg["expected_val_accuracy"])),
        "val_macro_f1": abs(measured["val_macro_f1"] - float(expected_cfg["expected_val_macro_f1"])),
        "ext_s11_accuracy": abs(measured["ext_s11_accuracy"] - float(expected_cfg["expected_ext_s11_accuracy"])),
    }
    passed = all(delta <= tol for delta in checks.values())
    report = {"passed": passed, "tolerance_abs": tol, "deltas": checks, "measured": measured}
    if not passed and expected_cfg.get("abort_on_mismatch", True):
        raise RuntimeError(f"REPRODUCCIÓN M11b FALLIDA (tolerancia {tol}): {checks}")
    return report


def evaluate_section6_decision(variant_summaries: dict[str, dict], criteria: dict) -> dict:
    \"\"\"Aplica la regla de decisión predeclarada (§6) usando SOLO métricas LOSO + Grad-CAM (NUNCA s11).\"\"\"
    ref_id = criteria["reference_variant"]
    if ref_id not in variant_summaries:
        raise ValueError(f"Falta la variante de referencia '{ref_id}' para aplicar §6")
    ref = variant_summaries[ref_id]

    ref_f1 = float(ref["loso_macro_f1_mean"])
    ref_std = float(ref["loso_macro_f1_std"])
    ref_ci_hi = float(ref["loso_macro_f1_ci_high"])
    ref_cc = float(ref["cyl_cube_confusion_rate"])
    ref_fc = ref.get("no_objetivo_false_conf_rate")

    evaluations = {}
    passing = []
    for vid, v in variant_summaries.items():
        if vid == ref_id:
            evaluations[vid] = {"role": "referencia", "passes_all": False, "reasons": ["Variante de referencia A"]}
            continue
        reasons = []
        v_f1 = float(v["loso_macro_f1_mean"])
        v_std = float(v["loso_macro_f1_std"])
        v_ci_lo = float(v["loso_macro_f1_ci_low"])
        margin = v_f1 - ref_f1
        seed_spread = max(ref_std, v_std)

        beats_margin = margin > seed_spread
        non_overlapping_ci = v_ci_lo > ref_ci_hi
        paired_ok = (v.get("paired_p_vs_ref") is not None) and (float(v["paired_p_vs_ref"]) <= float(criteria["paired_p_max"]))
        stat_ok = beats_margin and (non_overlapping_ci or paired_ok)
        if not stat_ok:
            reasons.append(f"No supera a {ref_id} con margen > variación de semillas e IC/prueba pareada (Δ={margin:+.4f}, std={seed_spread:.4f})")

        cc_ok = float(v["cyl_cube_confusion_rate"]) <= ref_cc + float(criteria["max_cyl_cube_confusion_worsening"])
        if not cc_ok:
            reasons.append(f"Empeora confusión cilindro<->cubo ({v['cyl_cube_confusion_rate']:.3f} vs {ref_cc:.3f})")

        v_fc = v.get("no_objetivo_false_conf_rate")
        if ref_fc is not None and v_fc is not None:
            fc_ok = float(v_fc) <= float(ref_fc) + float(criteria["max_no_objetivo_fc_worsening"])
        else:
            fc_ok = True
        if not fc_ok:
            reasons.append(f"Empeora falsas confirmaciones no_objetivo ({v_fc:.3f} vs {ref_fc:.3f})")

        gc_e = float(v.get("gradcam_energy_in_box_mean", 0.0))
        gc_c = float(v.get("gradcam_concentration_ratio_mean", 0.0))
        gradcam_ok = (gc_e >= float(criteria["min_gradcam_energy_in_figure_box"])) or (
            gc_c >= float(criteria["min_gradcam_concentration_ratio"]) and gc_e >= 0.35
        )
        if not gradcam_ok:
            reasons.append(f"Grad-CAM disperso en fondo (energía en figura={gc_e:.3f}, concentración={gc_c:.2f}x)")

        ok = stat_ok and cc_ok and fc_ok and gradcam_ok
        evaluations[vid] = {
            "role": "candidata",
            "delta_macro_f1": float(margin),
            "passes_all": ok,
            "reasons": reasons if reasons else ["Cumple todos los criterios de §6"],
        }
        if ok:
            passing.append((v_f1, vid))

    if passing:
        passing.sort(reverse=True)
        winner = passing[0][1]
        recommendation = f"RECOMENDAR {winner}: supera a {ref_id} en LOSO, no empeora errores críticos y Grad-CAM se concentra en la figura."
    else:
        winner = None
        recommendation = (
            f"SEGUIR CON A/B Y PRIORIZAR DATOS (plan de captura M18): ninguna variante superó a {ref_id} "
            "cumpliendo simultáneamente margen LOSO, errores críticos y foco de Grad-CAM."
        )

    return {
        "reference": ref_id,
        "recommended_variant": winner,
        "recommendation": recommendation,
        "evaluations": evaluations,
        "external_s11_used_for_decision": False,
    }
"""

CELL_5_TF_MODELS_GRADCAM = """# [REQUIERE TENSORFLOW EN COLAB GPU] Arquitectura CNN desde cero (64x64 y 128x128), Grad-CAM y oclusión por parches
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_exp22(input_size: int = 64, capacity: int = 3, num_classes: int = 4, seed: int = 42) -> tuple[keras.Model, str]:
    \"\"\"Construye la CNN desde cero (misma base que M11b; bloque extra documentado para 128x128).\"\"\"
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    inp = keras.Input(shape=(input_size, input_size, 6), name="entrada")
    x = inp
    filters_seq = (16, 32, 64) if input_size == 64 else (16, 32, 64, 64)
    last_conv = ""
    for i, f in enumerate(filters_seq):
        last_conv = f"conv{i}"
        x = layers.Conv2D(f * capacity, 3, padding="same", use_bias=False, name=last_conv)(x)
        x = layers.BatchNormalization(epsilon=0.001, momentum=0.9, name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    probs = layers.Dense(num_classes, activation="softmax", name="dense")(x)
    model = keras.Model(inp, probs, name=f"cnn_exp22_{input_size}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, last_conv


def compute_gradcam_tf(model: keras.Model, x_single: np.ndarray, class_idx: int, last_conv_name: str) -> np.ndarray:
    \"\"\"Calcula mapa Grad-CAM (H, W) en [0, 1] para una imagen (1, H, W, 6).\"\"\"
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_name).output, model.output],
    )
    x_t = tf.cast(x_single[None, ...], tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x_t, training=False)
        if isinstance(preds, dict):
            preds = preds["forma"]
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.nn.relu(cam).numpy()
    if cam.max() > 1e-8:
        cam = cam / cam.max()
    h, w = x_single.shape[:2]
    return cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def compute_patch_occlusion_tf(
    model: keras.Model,
    img_bgr: np.ndarray,
    prep_fn,
    class_idx: int,
    patch_size: int = 8,
    stride: int = 8,
) -> np.ndarray:
    \"\"\"Mapa de sensibilidad por oclusión de parches (caída de probabilidad al tapar cada parche).\"\"\"
    base_x = prep_fn(img_bgr)[None, ...]
    base_p = float(model.predict(base_x, verbose=0)[0, class_idx])
    h, w = img_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    patches, coords = [], []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y2, x2 = min(h, y + patch_size), min(w, x + patch_size)
            occ = img_bgr.copy()
            occ[y:y2, x:x2] = 0
            patches.append(prep_fn(occ))
            coords.append((y, y2, x, x2))
    preds = model.predict(np.asarray(patches, dtype=np.float32), batch_size=64, verbose=0)
    for (y, y2, x, x2), p_vec in zip(coords, preds):
        drop = max(0.0, base_p - float(p_vec[class_idx]))
        heat[y:y2, x:x2] += drop
        counts[y:y2, x:x2] += 1.0
    heat = heat / np.maximum(1.0, counts)
    if heat.max() > 1e-8:
        heat = heat / heat.max()
    return heat
"""

CELL_6_TF_REPRO_M11B = """# [REQUIERE TENSORFLOW EN COLAB GPU] Paso 0 obligatorio: reproducir colab/m11b_evaluado
import importlib.util
import zipfile

bundle = extract_and_audit_exp22_zip(DATA_ZIP_PATH, WORK_DIR / "exp22_data")
CFG = bundle["config"]
print("Paquete exp22 auditado OK | ZIP SHA-256:", bundle["zip_sha256"])
print("Sesiones desarrollo LOSO:", bundle["dev_sessions"])
print("Sesión externa (apartada):", bundle["ext_sessions"])

# Cargar preproceso_compartido.py del ZIP
spec_mod = importlib.util.spec_from_file_location("preproceso_compartido", bundle["extract_dir"] / "preproceso_compartido.py")
prep_mod = importlib.util.module_from_spec(spec_mod)
spec_mod.loader.exec_module(prep_mod)


def make_pp_spec(size: int):
    pb = CFG["preprocessing_base"]
    return prep_mod.PreprocessSpec(
        size=size,
        channels=pb["channels"],
        pad=pb["pad"],
        interpolation=pb["interpolation"],
        normalization=pb["normalization"],
        edges=pb["edges"],
        color_stream=pb["color_stream"],
    )


# Reproducir m11b_evaluado sobre Data_colab.zip
m11b_model_path = M11B_EVAL_DIR / "modelo.keras"
if not m11b_model_path.is_file() or not DATA_COLAB_ZIP_PATH.is_file():
    raise FileNotFoundError(
        f"Faltan archivos para reproducir M11b: {m11b_model_path} o {DATA_COLAB_ZIP_PATH}. "
        "Sube colab/m11b_evaluado/ y colab/Data_colab.zip a tu carpeta de Drive."
    )

m11b_extract = WORK_DIR / "m11b_repro_data"
m11b_extract.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(DATA_COLAB_ZIP_PATH, "r") as zf:
    zf.extractall(m11b_extract)

m11b_data_root = m11b_extract / "Data"
with (m11b_data_root / "manifiesto.csv").open(encoding="utf-8") as fh:
    m11b_rows = list(csv.DictReader(fh))

pp64 = make_pp_spec(64)
m11b_model = keras.models.load_model(str(m11b_model_path))


def _eval_m11b_subset(subset_name: str):
    sub_rows = [r for r in m11b_rows if r.get("archivo") and not r.get("motivo_exclusion") and r.get("subconjunto") == subset_name]
    xs = np.stack([prep_mod.classifier_input(cv2.imread(str(m11b_data_root / r["archivo"])), pp64) for r in sub_rows])
    ys = np.array([CLASSES.index(r["forma"]) for r in sub_rows], dtype=int)
    raw_pred = m11b_model.predict(xs, batch_size=64, verbose=0)
    probs = raw_pred["forma"] if isinstance(raw_pred, dict) else raw_pred
    return compute_full_metrics(ys, probs)


val_m = _eval_m11b_subset("validacion")
ext_m = _eval_m11b_subset("externa_s11")
repro_report = verify_m11b_reproduction(
    {
        "val_n": val_m["n"],
        "val_accuracy": val_m["accuracy"],
        "val_macro_f1": val_m["macro_f1_all4"],
        "ext_s11_n": ext_m["n"],
        "ext_s11_accuracy": ext_m["accuracy"],
    },
    CFG["reproduction_m11b"],
)
repro_dir = variant_output_dir(DRIVE_ROOT, "A_repro_m11b", RUN_DATE)
(repro_dir / "reproduccion_m11b.json").write_text(json.dumps(repro_report, indent=2, ensure_ascii=False), encoding="utf-8")
print("REPRODUCCIÓN M11b VERIFICADA OK:", json.dumps(repro_report, indent=2))
"""

CELL_7_TF_LOSO_LOOP = """# [REQUIERE TENSORFLOW EN COLAB GPU] Entrenamiento LOSO por variante y semilla con reanudación automática en Drive
import matplotlib.pyplot as plt
import time

VARIANTS_BY_ID = {v["id"]: v for v in CFG["variants"]}
SEEDS = [int(s) for s in CFG["training"]["seeds"]]
EPOCHS = int(CFG["training"]["epochs"])
BATCH_SIZE = int(CFG["training"]["batch_size"])
PATIENCE = int(CFG["training"]["early_stopping_patience"])


def load_variant_images(folder_name: str, subset: str = "desarrollo"):
    v_rows = [r for r in bundle["manifest_rows"] if r["variant"] == folder_name and r["subset"] == subset]
    imgs, ys, sessions, blocks, boxes, common = [], [], [], [], [], []
    for r in v_rows:
        im = cv2.imread(str(bundle["extract_dir"] / r["rel_path"]), cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f"Imagen ilegible: {r['rel_path']}")
        imgs.append(im)
        ys.append(CLASSES.index(r["label"]))
        sessions.append(r["session"])
        blocks.append(r["block_id"])
        if r["box_norm_x0"]:
            boxes.append((float(r["box_norm_x0"]), float(r["box_norm_y0"]), float(r["box_norm_x1"]), float(r["box_norm_y1"])))
        else:
            boxes.append(None)
        common.append(r["in_common_subset"] == "1")
    return v_rows, imgs, np.asarray(ys, dtype=int), sessions, blocks, boxes, np.asarray(common, dtype=bool)


def train_model_with_optional_aug(imgs_train, y_train, boxes_train, x_val, y_val, pp_spec, use_aug: bool, input_size: int, seed: int):
    model, last_conv = build_cnn_exp22(input_size=input_size, capacity=int(CFG["architecture"]["capacity"]), seed=seed)
    cw = compute_class_weights(y_train, num_classes=4)
    rng = np.random.default_rng(seed)

    if not use_aug:
        x_tr = np.stack([prep_mod.classifier_input(im, pp_spec) for im in imgs_train])
        cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)] if len(y_val) else []
        hist = model.fit(
            x_tr, y_train,
            validation_data=(x_val, y_val) if len(y_val) else None,
            epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=cw, callbacks=cbs, verbose=0,
        )
        return model, last_conv, hist.history

    # Con aumento + ruido dinámico por época (sin recortar figura)
    best_val_loss = float("inf")
    best_weights = None
    wait = 0
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    for ep in range(EPOCHS):
        x_ep = np.stack([
            prep_mod.classifier_input(augment_image_with_noise(im, rng, box_norm=bx, cfg=CFG["augmentation"]), pp_spec)
            for im, bx in zip(imgs_train, boxes_train)
        ])
        h = model.fit(
            x_ep, y_train,
            validation_data=(x_val, y_val) if len(y_val) else None,
            epochs=1, batch_size=BATCH_SIZE, class_weight=cw, verbose=0,
        ).history
        history["loss"].append(float(h["loss"][0]))
        history["accuracy"].append(float(h["accuracy"][0]))
        if len(y_val):
            vl = float(h["val_loss"][0])
            history["val_loss"].append(vl)
            history["val_accuracy"].append(float(h["val_accuracy"][0]))
            if vl < best_val_loss - 1e-4:
                best_val_loss = vl
                best_weights = model.get_weights()
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    if best_weights is not None:
        model.set_weights(best_weights)
    return model, last_conv, history


for vid in VARIANTS_TO_RUN:
    vcfg = VARIANTS_BY_ID[vid]
    vdir = variant_output_dir(DRIVE_ROOT, vid, RUN_DATE)
    summary_file = vdir / "metricas_loso.json"
    if summary_file.is_file():
        print(f"[SKIP] {vid} ya completada en {summary_file}")
        continue

    t0 = time.time()
    print(f"=== Ejecutando variante {vid} (size={vcfg['input_size']}, aug={vcfg['augmentation']}) ===")
    pp_spec = make_pp_spec(int(vcfg["input_size"]))
    v_rows, imgs, y_all, sessions, blocks, boxes, common_mask = load_variant_images(vcfg["folder"], "desarrollo")
    x_clean = np.stack([prep_mod.classifier_input(im, pp_spec) for im in imgs])

    seed_reports = []
    oof_probs_by_seed = {}
    last_hist = None

    for seed in SEEDS:
        oof_path = vdir / f"oof_seed{seed}.npz"
        if oof_path.is_file():
            oof_probs = np.load(oof_path)["probs"]
            print(f"  [REANUDAR] {vid} seed={seed} OOF cargado desde Drive")
        else:
            folds = build_loso_folds_with_inner_val(sessions, blocks, seed=seed, val_frac=float(CFG["training"]["val_fraction_within_train_sessions"]))
            oof_probs = np.zeros((len(y_all), 4), dtype=np.float32)
            for fold in folds:
                held = fold["held_out_session"]
                f_ckpt = vdir / f"ckpt_seed{seed}_{held}.npy"
                if f_ckpt.is_file():
                    oof_probs[fold["test_indices"]] = np.load(f_ckpt)
                    continue
                ti, vi, tei = fold["train_indices"], fold["inner_val_indices"], fold["test_indices"]
                m, _lc, hist = train_model_with_optional_aug(
                    [imgs[i] for i in ti], y_all[ti], [boxes[i] for i in ti],
                    x_clean[vi], y_all[vi], pp_spec, bool(vcfg["augmentation"]), int(vcfg["input_size"]), seed,
                )
                last_hist = hist
                p_te = m.predict(x_clean[tei], batch_size=64, verbose=0)
                oof_probs[tei] = p_te
                np.save(f_ckpt, p_te)
            np.savez(oof_path, probs=oof_probs, y=y_all, common_mask=common_mask)

        # Entrenar y guardar modelo completo de desarrollo (sin s11) para Grad-CAM y eventual confirmación final
        model_path = vdir / f"modelo_dev_seed{seed}.keras"
        if not model_path.is_file():
            m_dev, _lc, hist = train_model_with_optional_aug(
                imgs, y_all, boxes, np.empty((0, int(vcfg["input_size"]), int(vcfg["input_size"]), 6), np.float32),
                np.empty((0,), int), pp_spec, bool(vcfg["augmentation"]), int(vcfg["input_size"]), seed,
            )
            m_dev.save(str(model_path))
            last_hist = hist

        oof_probs_by_seed[seed] = oof_probs
        m_full = compute_full_metrics(y_all, oof_probs)
        m_common = compute_full_metrics(y_all[common_mask], oof_probs[common_mask])
        seed_reports.append({"seed": seed, "full": m_full, "common": m_common})

    # Promediar probabilidades OOF entre semillas y calcular estadísticas + bootstrap
    mean_probs = np.mean([oof_probs_by_seed[s] for s in SEEDS], axis=0)
    f1s_full = [r["full"]["macro_f1"] for r in seed_reports]
    f1s_common = [r["common"]["macro_f1"] for r in seed_reports]
    boot_full = bootstrap_macro_f1_ci(y_all, mean_probs, n_resamples=int(CFG["decision_criteria"]["bootstrap_resamples"]))
    boot_common = bootstrap_macro_f1_ci(y_all[common_mask], mean_probs[common_mask], n_resamples=int(CFG["decision_criteria"]["bootstrap_resamples"]))
    agg_full = compute_full_metrics(y_all, mean_probs)
    agg_common = compute_full_metrics(y_all[common_mask], mean_probs[common_mask])

    report = {
        "variant_id": vid,
        "variant_config": vcfg,
        "elapsed_s": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "seed_reports": seed_reports,
        "loso_macro_f1_mean": float(np.mean(f1s_full)),
        "loso_macro_f1_std": float(np.std(f1s_full, ddof=1)) if len(f1s_full) > 1 else 0.0,
        "loso_macro_f1_ci_low": boot_full["ci_low"],
        "loso_macro_f1_ci_high": boot_full["ci_high"],
        "loso_common_macro_f1_mean": float(np.mean(f1s_common)),
        "loso_common_macro_f1_std": float(np.std(f1s_common, ddof=1)) if len(f1s_common) > 1 else 0.0,
        "loso_common_macro_f1_ci_low": boot_common["ci_low"],
        "loso_common_macro_f1_ci_high": boot_common["ci_high"],
        "accuracy": agg_full["accuracy"],
        "cyl_cube_confusion_rate": agg_full["cyl_cube_confusion_rate"],
        "no_objetivo_false_conf_rate": agg_full["no_objetivo_false_conf_rate"],
        "ece": agg_full["ece"],
        "full_metrics_ensemble": agg_full,
        "common_metrics_ensemble": agg_common,
    }
    summary_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Guardar matriz de confusión PNG
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = np.asarray(agg_full["confusion"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_title(f"{vid} — LOSO OOF (macro-F1={report['loso_macro_f1_mean']:.3f})")
    plt.tight_layout()
    plt.savefig(vdir / f"matriz_confusion_{vid}.png", dpi=140)
    plt.close(fig)

    if last_hist and last_hist.get("loss"):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(last_hist["loss"], label="train_loss")
        if last_hist.get("val_loss"):
            ax.plot(last_hist["val_loss"], label="val_loss")
        ax.legend(); ax.set_title(f"Curvas de entrenamiento — {vid}")
        plt.tight_layout()
        plt.savefig(vdir / f"curvas_{vid}.png", dpi=140)
        plt.close(fig)

    print(f"  [LISTO] {vid}: LOSO macro-F1={report['loso_macro_f1_mean']:.4f} ± {report['loso_macro_f1_std']:.4f} | común={report['loso_common_macro_f1_mean']:.4f}")
"""

CELL_8_TF_GRADCAM = """# [REQUIERE TENSORFLOW EN COLAB GPU] Interpretabilidad: Grad-CAM + oclusión por parches sobre muestra fija
import matplotlib.pyplot as plt

icfg = CFG["interpretability"]

for vid in VARIANTS_TO_RUN:
    vcfg = VARIANTS_BY_ID[vid]
    vdir = variant_output_dir(DRIVE_ROOT, vid, RUN_DATE)
    gc_file = vdir / "gradcam_resumen.json"
    if gc_file.is_file():
        print(f"[SKIP Grad-CAM] {vid} ya calculado")
        continue
    model_path = vdir / f"modelo_dev_seed{SEEDS[0]}.keras"
    oof_path = vdir / f"oof_seed{SEEDS[0]}.npz"
    if not model_path.is_file() or not oof_path.is_file():
        print(f"[PENDIENTE] {vid} aún no tiene modelo/OOF")
        continue

    model = keras.models.load_model(str(model_path))
    last_conv = "conv2" if int(vcfg["input_size"]) == 64 else "conv3"
    pp_spec = make_pp_spec(int(vcfg["input_size"]))
    v_rows, imgs, y_all, _s, _b, boxes, _cm = load_variant_images(vcfg["folder"], "desarrollo")
    oof_probs = np.load(oof_path)["probs"]
    preds = np.argmax(oof_probs, axis=1)

    rng = np.random.default_rng(int(icfg["sample_seed"]))
    selected_idx = []
    for c_idx in range(4):
        ok_i = [i for i in range(len(y_all)) if y_all[i] == c_idx and preds[i] == c_idx and boxes[i] is not None]
        err_i = [i for i in range(len(y_all)) if y_all[i] == c_idx and preds[i] != c_idx and boxes[i] is not None]
        rng.shuffle(ok_i); rng.shuffle(err_i)
        selected_idx.extend(ok_i[: int(icfg["correct_per_class"])])
        selected_idx.extend(err_i[: int(icfg["errors_per_class"])])

    patch_sz = int(icfg["occlusion_patch_64"] if int(vcfg["input_size"]) == 64 else icfg["occlusion_patch_128"])
    stride_sz = int(icfg["occlusion_stride_64"] if int(vcfg["input_size"]) == 64 else icfg["occlusion_stride_128"])

    energies, concs, details = [], [], []
    cols = 3
    rows_n = max(1, len(selected_idx))
    fig, axes = plt.subplots(rows_n, cols, figsize=(9, 2.6 * rows_n))
    if rows_n == 1:
        axes = np.asarray([axes])

    for r_i, idx in enumerate(selected_idx):
        im_bgr = imgs[idx]
        x_in = prep_mod.classifier_input(im_bgr, pp_spec)
        p_cls = int(preds[idx])
        gc_map = compute_gradcam_tf(model, x_in, p_cls, last_conv)
        occ_map = compute_patch_occlusion_tf(model, im_bgr, lambda z: prep_mod.classifier_input(z, pp_spec), p_cls, patch_sz, stride_sz)
        stats = gradcam_energy_in_box(gc_map, boxes[idx])
        energies.append(stats["energy_in_box"])
        concs.append(stats["concentration_ratio"])
        details.append({
            "photo_id": v_rows[idx]["photo_id"],
            "true": CLASSES[y_all[idx]],
            "pred": CLASSES[p_cls],
            "box_source": v_rows[idx]["box_annotation_source"],
            **stats,
        })
        rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = boxes[idx]
        axes[r_i, 0].imshow(rgb); axes[r_i, 0].set_title(f"T:{CLASSES[y_all[idx]]} P:{CLASSES[p_cls]}", fontsize=8)
        axes[r_i, 1].imshow(rgb); axes[r_i, 1].imshow(gc_map, cmap="jet", alpha=0.45)
        axes[r_i, 1].add_patch(plt.Rectangle((x0 * w, y0 * h), (x1 - x0) * w, (y1 - y0) * h, fill=False, edgecolor="lime", lw=1.5))
        axes[r_i, 1].set_title(f"Grad-CAM E={stats['energy_in_box']:.2f} ({stats['concentration_ratio']:.1f}x)", fontsize=8)
        axes[r_i, 2].imshow(rgb); axes[r_i, 2].imshow(occ_map, cmap="magma", alpha=0.45)
        axes[r_i, 2].set_title("Oclusión por parches", fontsize=8)
        for c_i in range(3):
            axes[r_i, c_i].axis("off")

    plt.tight_layout()
    plt.savefig(vdir / f"gradcam_{vid}.png", dpi=130)
    plt.close(fig)

    gc_summary = {
        "variant_id": vid,
        "n_evaluated": len(details),
        "box_annotation_sources": sorted({d["box_source"] for d in details}),
        "gradcam_energy_in_box_mean": float(np.mean(energies)) if energies else 0.0,
        "gradcam_energy_in_box_std": float(np.std(energies, ddof=1)) if len(energies) > 1 else 0.0,
        "gradcam_concentration_ratio_mean": float(np.mean(concs)) if concs else 0.0,
        "details": details,
    }
    gc_file.write_text(json.dumps(gc_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Grad-CAM LISTO] {vid}: energía en figura={gc_summary['gradcam_energy_in_box_mean']:.3f}, concentración={gc_summary['gradcam_concentration_ratio_mean']:.2f}x")
"""

CELL_9_TF_FINAL_TABLE_AND_S11 = """# [REQUIERE TENSORFLOW EN COLAB GPU] Tabla comparativa, decisión automática (§6) y confirmación ÚNICA en sesion_11
if not RUN_FINAL_COMPARISON_AND_EXTERNAL_S11:
    print("Celda final en espera. Cambia RUN_FINAL_COMPARISON_AND_EXTERNAL_S11 = True cuando termines todas las variantes.")
else:
    summaries = {}
    for vcfg in CFG["variants"]:
        vid = vcfg["id"]
        vdir = variant_output_dir(DRIVE_ROOT, vid, RUN_DATE)
        m_path = vdir / "metricas_loso.json"
        if not m_path.is_file():
            continue
        data = json.loads(m_path.read_text(encoding="utf-8"))
        g_path = vdir / "gradcam_resumen.json"
        if g_path.is_file():
            gdata = json.loads(g_path.read_text(encoding="utf-8"))
            data["gradcam_energy_in_box_mean"] = gdata["gradcam_energy_in_box_mean"]
            data["gradcam_concentration_ratio_mean"] = gdata["gradcam_concentration_ratio_mean"]
        summaries[vid] = data

    # Prueba bootstrap pareada en el subconjunto común contra referencia A
    ref_id = CFG["decision_criteria"]["reference_variant"]
    if ref_id in summaries:
        ref_dir = variant_output_dir(DRIVE_ROOT, ref_id, RUN_DATE)
        ref_npz = np.load(ref_dir / f"oof_seed{SEEDS[0]}.npz")
        ref_probs_common = np.mean([np.load(ref_dir / f"oof_seed{s}.npz")["probs"] for s in SEEDS], axis=0)[ref_npz["common_mask"]]
        ref_y_common = ref_npz["y"][ref_npz["common_mask"]]
        for vid, sdata in summaries.items():
            if vid == ref_id:
                continue
            vdir = variant_output_dir(DRIVE_ROOT, vid, RUN_DATE)
            v_npz = np.load(vdir / f"oof_seed{SEEDS[0]}.npz")
            v_probs_common = np.mean([np.load(vdir / f"oof_seed{s}.npz")["probs"] for s in SEEDS], axis=0)[v_npz["common_mask"]]
            if len(v_probs_common) == len(ref_probs_common):
                pb = paired_bootstrap_delta_macro_f1(ref_y_common, ref_probs_common, v_probs_common)
                sdata["paired_p_vs_ref"] = pb["p_value_one_sided"]
                sdata["paired_delta_common"] = pb

    decision = evaluate_section6_decision(summaries, CFG["decision_criteria"])
    print("=== DECISIÓN AUTOMÁTICA (§6, SOLO LOSO + Grad-CAM) ===")
    print(json.dumps(decision, indent=2, ensure_ascii=False))

    # Confirmación ÚNICA en sesion_11 (NUNCA decide; sin azul ni negativos)
    guard = ExternalTestGuard("sesion_11")
    ext_results = guard.evaluate_once(lambda: {
        vid: (lambda vcfg: (
            lambda vdir, pp: (
                lambda rows, imgs, y_ext, *_rest: compute_full_metrics(
                    y_ext,
                    np.mean([
                        keras.models.load_model(str(vdir / f"modelo_dev_seed{s}.keras")).predict(
                            np.stack([prep_mod.classifier_input(im, pp) for im in imgs]), batch_size=64, verbose=0
                        )
                        for s in SEEDS
                    ], axis=0),
                )
            )(*load_variant_images(vcfg["folder"], "externa_s11"))
        )(variant_output_dir(DRIVE_ROOT, vid, RUN_DATE), make_pp_spec(int(vcfg["input_size"]))))(VARIANTS_BY_ID[vid])
        for vid in summaries
    })

    final_bundle = {
        "run_date": RUN_DATE,
        "decision_section6": decision,
        "loso_summaries": summaries,
        "external_s11_confirmation_once": {
            "note": CFG["data_policy"]["external_session_notes"],
            "results": ext_results,
        },
    }
    out_json = DRIVE_ROOT / f"resumen_comparativo_exp22_{RUN_DATE}.json"
    out_json.write_text(json.dumps(final_bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # Tabla Markdown comparativa
    lines = [
        "# Tabla comparativa — Experimento M22",
        "",
        "| Variante | LOSO macro-F1 (media ± std) | IC95% | Común macro-F1 | Acc | Conf. cil↔cubo | FC no_obj | ECE | Grad-CAM E_fig | s11 Acc (conf.) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vid, s in summaries.items():
        s11_acc = ext_results[vid]["accuracy"]
        fc = s["no_objetivo_false_conf_rate"]
        fc_str = f"{fc:.3f}" if fc is not None else "N/A"
        lines.append(
            f"| `{vid}` | {s['loso_macro_f1_mean']:.4f} ± {s['loso_macro_f1_std']:.4f} "
            f"| [{s['loso_macro_f1_ci_low']:.3f}, {s['loso_macro_f1_ci_high']:.3f}] "
            f"| {s['loso_common_macro_f1_mean']:.4f} | {s['accuracy']:.3f} "
            f"| {s['cyl_cube_confusion_rate']:.3f} | {fc_str} | {s['ece']:.3f} "
            f"| {s.get('gradcam_energy_in_box_mean', 0.0):.3f} | {s11_acc:.3f} |"
        )
    lines.extend(["", f"**Recomendación automática (§6):** {decision['recommendation']}"])
    out_md = DRIVE_ROOT / f"resumen_comparativo_exp22_{RUN_DATE}.md"
    out_md.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print("\\n".join(lines))
"""


def build_notebook() -> dict:
    cells = [
        _md_cell(CELL_0_MD, "m22-c0-intro", ["intro"]),
        _code_cell(CELL_1_DRIVE_CONFIG, "m22-c1-config", ["config"]),
        _code_cell(CELL_2_PURE_IO_AUDIT, "m22-c2-pure-io", ["pure_logic"]),
        _code_cell(CELL_3_PURE_AUG_LOSO_METRICS, "m22-c3-pure-metrics", ["pure_logic"]),
        _code_cell(CELL_4_PURE_GUARD_GRADCAM_DECISION, "m22-c4-pure-decision", ["pure_logic"]),
        _code_cell(CELL_5_TF_MODELS_GRADCAM, "m22-c5-tf-models", ["tensorflow"]),
        _code_cell(CELL_6_TF_REPRO_M11B, "m22-c6-tf-repro-m11b", ["tensorflow"]),
        _code_cell(CELL_7_TF_LOSO_LOOP, "m22-c7-tf-loso", ["tensorflow"]),
        _code_cell(CELL_8_TF_GRADCAM, "m22-c8-tf-gradcam", ["tensorflow"]),
        _code_cell(CELL_9_TF_FINAL_TABLE_AND_S11, "m22-c9-tf-final", ["tensorflow"]),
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
                "name": "experimento_entrada.ipynb",
                "accelerator": "GPU",
            },
        },
        "cells": cells,
    }


def main() -> int:
    out = Path(__file__).resolve().parent / "experimento_entrada.ipynb"
    nb = build_notebook()
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generado: {out} ({len(nb['cells'])} celdas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
