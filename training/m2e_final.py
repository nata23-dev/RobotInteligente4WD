"""M2e, Etapa 3: modelo FINAL con todas las fotos aceptadas y exportación (solo ``.venv-train``).

* Configuración, número de épocas y umbrales salen de LOSO (``loso_resumen.json`` y
  ``umbrales_oof.json`` en las evidencias); la sesión 10 no eligió nada.
* Entrena con TODOS los recortes aceptados (incluidas las sesiones 10 y 11 y las
  fotos de margen): modelo «final, sin datos retenidos». No tiene métricas propias.
* Exporta en los formatos de M2d: ``model.onnx`` (2 salidas), ``weights.npz`` (BN
  plegada; paridad ≤ 1e-6 frente a Keras), ``modelo.keras``, ``pesos.weights.h5``,
  ``modelo.h5``, ``classes.json``, ``arquitectura.txt``/``.png``, curvas y README.
* ``models/current`` solo se reemplaza tras COPIAR el actual a
  ``models/current_prev_m2d/`` (si esa copia ya existe, no se toca).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from app.contracts import CLASS_LABELS, COLORS
from training import fc_fase2 as F2
from training import fc_loso as L
from training import resources as R

FINAL_LABEL = ("modelo final M2e, sin datos retenidos: entrenado con todas las fotos "
               "aceptadas; no tiene métricas propias. Configuración, épocas y umbrales "
               "elegidos con validación cruzada dejando una sesión fuera (LOSO)")
PREV_NAME = "current_prev_m2d"
PARITY_TARGET = 1e-6
LOAD_TOLERANCE = 1e-3
MIN_PARITY_CROPS = 50


def _channels_desc(cfg) -> list:
    if cfg.entrada == "6c":
        return ["R", "G", "B", "luminancia_normalizada_por_recorte", "sobel_x", "sobel_y"]
    return ["R", "G", "B"]


def session_lists(train_samples, all_samples) -> dict:
    """Sesiones que el evaluador externo debe rechazar para este modelo.

    ``sesiones_entrenamiento``: las del entrenamiento; ``sesiones_seleccion``: las
    que eligieron configuración/épocas/umbrales (LOSO); ``sesiones_consumidas``: la
    prueba de M2d ya mirada (sesión 10).
    """
    loso = sorted({s.session for s in all_samples} - set(L.EXCLUDED_SESSIONS))
    return {"sesiones_entrenamiento": sorted({s.session for s in train_samples}),
            "sesiones_seleccion": loso, "sesiones_consumidas": list(L.EXCLUDED_SESSIONS)}


def backup_current(models_dir, log=print) -> dict:
    """Copia ``models/current`` a ``models/current_prev_m2d`` (una sola vez; nunca se pisa)."""
    current = Path(models_dir) / "current"
    prev = Path(models_dir) / PREV_NAME
    if not current.exists():
        return {"copiado": False, "motivo": "no hay models/current"}
    if prev.exists():
        log(f"{prev.name} ya existe: se conserva tal cual (no se sobrescribe)")
        return {"copiado": False, "motivo": f"{prev.name} ya existía", "ruta": str(prev)}
    shutil.copytree(current, prev)
    meta = json.loads((prev / "metadata.json").read_text(encoding="utf-8"))
    log(f"models/current copiado a {prev.name} (versión {meta.get('version')})")
    return {"copiado": True, "ruta": str(prev), "version": meta.get("version")}


def _keras_formats(model, cfg, folder, probe_x) -> dict:
    import keras

    from training.fc_model import predict_fc

    reference = predict_fc(model, probe_x)
    out = {}

    def delta(other):
        return float(max(np.max(np.abs(reference[0] - other[0])),
                         np.max(np.abs(reference[1] - other[1]))))

    model.save(str(folder / "modelo.keras"))
    loaded = keras.models.load_model(str(folder / "modelo.keras"), compile=False)
    out["modelo.keras"] = {"max_abs_delta_recarga": delta(F2._heads(loaded.predict(probe_x,
                                                                                   verbose=0)))}
    model.save_weights(str(folder / "pesos.weights.h5"))
    fresh = L.build_model(cfg)
    fresh.load_weights(str(folder / "pesos.weights.h5"))
    out["pesos.weights.h5"] = {"max_abs_delta_recarga": delta(predict_fc(fresh, probe_x)),
                               "uso": "training.fc_loso.build_model(CONFIGS[...]).load_weights(...)"}
    try:
        model.save(str(folder / "modelo.h5"))
        loaded_h5 = keras.models.load_model(str(folder / "modelo.h5"), compile=False)
        out["modelo.h5"] = {"max_abs_delta_recarga": delta(F2._heads(loaded_h5.predict(
            probe_x, verbose=0))), "formato": "HDF5 heredado de Keras (legacy)"}
    except Exception as exc:  # noqa: BLE001 - se informa, no se oculta
        (folder / "modelo.h5").unlink(missing_ok=True)
        out["modelo.h5"] = {"error": f"no admitido por esta versión de Keras: {exc}"}
    for name in ("modelo.keras", "pesos.weights.h5", "modelo.h5"):
        path = folder / name
        if path.is_file():
            out[name]["bytes"] = path.stat().st_size
            out[name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _architecture(model, cfg, folder, title) -> dict:
    from training.fc_plots import plot_architecture

    spec = cfg.spec()
    lines = []
    model.summary(print_fn=lambda text, *a, **k: lines.append(str(text)), line_length=110)
    layers = []
    for layer in model.layers:
        shape = getattr(layer, "output", None)
        shape = tuple(shape.shape) if shape is not None and hasattr(shape, "shape") else "?"
        layers.append((layer.name, type(layer).__name__, str(shape).replace("None", "N"),
                       int(layer.count_params())))
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    size = spec.size
    diagram = [f"entrada {size}x{size}x{spec.num_channels} [{', '.join(_channels_desc(cfg))}]",
               "   |"]
    for i, f in enumerate(cfg.filters):
        size //= 2
        diagram.append(f"   +-- conv{i} 3x3 ({f}, sin sesgo) -> bn{i} -> relu{i} -> pool{i} 2x2"
                       f"   => {size}x{size}x{f}")
    diagram += [f"   +-- gap (promedio global) => {cfg.filters[-1]} -> dropout {cfg.dropout}",
                "          |                                   |",
                "   dense: Dense(4, softmax)          color_dense: Dense(3, softmax)",
                "   'forma'                           'color' (peso 0 en no_objetivo)"]
    text = [title, "=" * len(title), "", "## model.summary()", "", *lines, "",
            f"Parámetros totales: {total}", f"Parámetros entrenables: {trainable}",
            f"Parámetros no entrenables (medias/varianzas móviles de BN): {total - trainable}",
            "Pesos preentrenados: ninguno (inicialización aleatoria con semilla).", "",
            "## Configuración M2e", "", json.dumps(cfg.to_jsonable(), ensure_ascii=False,
                                                    indent=1), "",
            "## Capas (nombre | tipo | forma de salida | parámetros)", ""]
    text += [f"{n:<12} | {k:<20} | {s:<22} | {p}" for n, k, s, p in layers]
    text += ["", "## Diagrama", "", *diagram, ""]
    (Path(folder) / "arquitectura.txt").write_text("\n".join(text), encoding="utf-8")
    plot_architecture(layers, Path(folder) / "arquitectura.png", title, total, trainable)
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable}


def export(model, cfg, samples, models_dir, version, thresholds, min_crop, seed, history,
           fingerprint, build, extra, log=print) -> dict:
    """Paquete completo del modelo en ``models/<versión>`` (nunca sobrescribe una carpeta)."""
    from ai.cnn_classifier import (COMPOUND_CONFIDENCE, CNNClassifier, NumpyBackend, OnnxBackend,
                                   self_check_input, sha256_file)
    from ai.color_check import (DEFAULT_AMBIGUITY, DEFAULT_MIN_FRACTION, DEFAULT_VETO,
                                DEFAULT_VETO_ESTIMATOR, LAB_SEG_KMEANS)
    from training.fc_model import folded_weights_fc, parity_fc, predict_fc, save_onnx_fc
    from training.fc_plots import plot_training_curves
    from training.forma_color import CONSENSUS, data_digest
    from training.model import save_npz
    from training.pipeline import versions

    if cfg.clahe:
        raise NotImplementedError("CLAHE no está en ai/preprocess: la aplicación no podría "
                                  "reproducir la entrada (añadirlo antes de exportar)")
    spec = cfg.spec()
    folder = Path(models_dir) / version
    if folder.exists():
        raise FileExistsError(f"Ya existe {folder}: no se sobrescribe un modelo")
    folder.mkdir(parents=True)
    weights = folded_weights_fc(model)
    save_npz(weights, folder / "weights.npz")
    save_onnx_fc(weights, folder / "model.onnx", spec.size, spec.num_channels)
    picked = samples[:: max(1, len(samples) // 80)][:80]
    if len(picked) < MIN_PARITY_CROPS:
        raise RuntimeError(f"Paridad con {len(picked)} < {MIN_PARITY_CROPS} recortes")
    px = np.stack([L.make_input(s, cfg) for s in picked]).astype(np.float32)
    reference = predict_fc(model, px)
    parity = {"n_crops": len(picked), "target": f"máx |Δp| ≤ {PARITY_TARGET}",
              "load_tolerance": LOAD_TOLERANCE,
              "onnx": parity_fc(reference, OnnxBackend(folder / "model.onnx").predict_heads(px)),
              "npz": parity_fc(reference, NumpyBackend(folder / "weights.npz").predict_heads(px))}
    if parity["onnx"]["max_abs_delta"] <= LOAD_TOLERANCE:
        deploy, alternate = "onnx", "npz"
    elif parity["npz"]["max_abs_delta"] <= LOAD_TOLERANCE:
        deploy, alternate = "npz", "onnx"
        log("ONNX/cv2.dnn no supera la paridad: se despliega la vía NumPy (weights.npz)")
    else:
        raise RuntimeError(f"Ninguna vía de inferencia supera la paridad: {parity}")
    parity["target_met"] = {k: parity[k]["max_abs_delta"] <= PARITY_TARGET
                            for k in ("onnx", "npz")}
    files = {"onnx": "model.onnx", "npz": "weights.npz"}
    check_shape, check_color = predict_fc(model, self_check_input(spec.size,
                                                                  spec.num_channels)[None])
    meta = {
        "schema_version": 1, "version": version, "created_utc": F2.utc_now(),
        "classes": list(CLASS_LABELS), "color_classes": list(COLORS),
        "compound_confidence": COMPOUND_CONFIDENCE,
        "preprocessing": spec.to_jsonable(),
        "input_shape": [spec.size, spec.size, spec.num_channels],
        "crop_margin": float(cfg.crop_margin),
        "artifact": {"format": deploy, "file": files[deploy],
                     "sha256": sha256_file(folder / files[deploy])},
        "alternate_artifact": {"format": alternate, "file": files[alternate],
                               "sha256": sha256_file(folder / files[alternate])},
        "thresholds": dict(thresholds["shape"]),
        "color_thresholds": dict(thresholds["color"]),
        "min_crop_px": int(min_crop["min_crop_px"]),
        "consensus_recommended": {"n": CONSENSUS[0], "m": CONSENSUS[1]},
        "color_check": {"veto_default": dict(DEFAULT_VETO),
                        "estimator_default": DEFAULT_VETO_ESTIMATOR,
                        "estimator_config": dict(LAB_SEG_KMEANS),
                        "min_fraction": DEFAULT_MIN_FRACTION, "ambiguity": DEFAULT_AMBIGUITY,
                        "nota": ("segunda opinión de color independiente de la CNN: "
                                 "lab_seg_kmeans con calibración previa (sin fotos) por "
                                 "defecto; hsv_rangos (rangos de visión) configurable")},
        "seed": seed, "profile": "final_nueve", "exploratory": False, "final": True,
        "test_used": True, "data_digest": data_digest(samples),
        "corrections_digest": None if build is None else build.corrections_digest,
        "architecture": {"type": "3×(Conv3x3+BN+ReLU+MaxPool)+GAP+Dropout+[Dense forma, "
                                 "Dense color]", "filters": list(cfg.filters),
                         "dropout": cfg.dropout, "params": int(model.count_params()),
                         "pretrained": False},
        "m2e_config": cfg.to_jsonable(),
        "parity": parity,
        "self_check": {"input": f"ai.cnn_classifier.self_check_input({spec.size}, "
                                f"{spec.num_channels})",
                       "probs": (check_shape[0] / check_shape[0].sum()).tolist(),
                       "color_probs": (check_color[0] / check_color[0].sum()).tolist()},
        "versions": versions(),
        "limits": [
            "Métricas de referencia: validación cruzada dejando una sesión fuera (LOSO) sobre "
            "fotos ya capturadas; NO es una prueba en una sesión nueva ni una prueba física.",
            "Este modelo final se entrenó con TODAS las fotos aceptadas (incluida la sesión 10): "
            "no tiene datos retenidos ni métricas propias.",
            "Verde y azul: pocas fotos y una sola sesión por color; la sesión 07 (azul) tiene "
            "recortes mayoritariamente de fondo (fallo del localizador).",
            "Nada de esto es una prueba física: sin vídeo en vivo ni robot.",
        ],
        "contains_dataset_images": False,
        "modelo_tipo": "final_sin_datos_retenidos", "rotulo": FINAL_LABEL,
        "dataset_fingerprint_sha256": fingerprint["sha256"],
        "metrics_of_this_model": None,
        **extra,
    }
    (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    CNNClassifier.load(folder)  # comprobación con el cargador de la aplicación
    formats = _keras_formats(model, cfg, folder, px)
    arch = _architecture(model, cfg, folder, f"CNN forma+color {version}")
    plot_training_curves(history, folder / "curvas_entrenamiento.png",
                         f"{version} - {cfg.epochs} epocas fijadas con LOSO, sin validacion")
    classes = {
        "version": version, "rotulo": FINAL_LABEL, "modelo_tipo": meta["modelo_tipo"],
        "clases_forma": list(CLASS_LABELS), "clases_color": list(COLORS),
        "entrada": {"alto": spec.size, "ancho": spec.size, "canales": spec.num_channels,
                    "orden_canales": _channels_desc(cfg), "layout_keras": "NHWC",
                    "layout_onnx": "NCHW"},
        "preprocesado": spec.to_jsonable(), "crop_margin": meta["crop_margin"],
        "salidas": {"keras": ["forma", "color"], "onnx": ["probs", "color_probs"]},
        "umbrales": {"forma": meta["thresholds"], "color": meta["color_thresholds"],
                     "min_crop_px": meta["min_crop_px"],
                     "origen": extra.get("thresholds_source")},
        "consenso_recomendado": meta["consensus_recommended"],
        "veto_color_por_defecto": {"veto": dict(DEFAULT_VETO),
                                   "estimador": DEFAULT_VETO_ESTIMATOR},
        "huella_dataset_sha256": fingerprint["sha256"],
        "huella_datos_entrenamiento": meta["data_digest"], "semilla": seed,
        "fecha_utc": meta["created_utc"], "parametros": arch["total"],
        "archivos": {"onnx": "model.onnx", "numpy": "weights.npz", "keras": "modelo.keras",
                     "pesos_h5": "pesos.weights.h5",
                     "keras_h5": "modelo.h5" if (folder / "modelo.h5").is_file() else None},
    }
    (folder / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    (folder / "README.md").write_text(
        f"# Modelo CNN de forma y color `{version}` (M2e)\n\n**{FINAL_LABEL}.**\n\n"
        f"Clases de forma {list(CLASS_LABELS)}; colores {list(COLORS)}; entrada "
        f"{spec.size}×{spec.size}×{spec.num_channels} (`{spec.preprocessing_id}`), margen de "
        f"recorte {cfg.crop_margin}; artefacto `{files[deploy]}` (SHA-256 en metadata.json). "
        "Entrenado desde cero (sin pesos preentrenados). No contiene imágenes del dataset.\n\n"
        "Archivos: `model.onnx` (aplicación), `weights.npz` (respaldo NumPy), `modelo.keras`, "
        "`pesos.weights.h5`, `modelo.h5`, `classes.json`, `arquitectura.txt`/`.png`, "
        "`curvas_entrenamiento.png`. Ver `docs/CNN_FORMA_COLOR.md` (sección v2, M2e).\n",
        encoding="utf-8")
    listing = {p.name: p.stat().st_size for p in sorted(folder.iterdir()) if p.is_file()}
    return {"version": version, "folder": str(folder), "parity": parity,
            "keras_formats": formats, "architecture": arch, "files": listing,
            "meta_digest": hashlib.sha256((folder / "metadata.json").read_bytes()).hexdigest()}


def run_final(ctx, config_name, evidence, models_dir, *, name=None, make_current=True,
              fingerprint=None, seed=42, log=print) -> dict:
    """Entrena y exporta el modelo final con la configuración y umbrales de LOSO."""
    evidence = Path(evidence)
    thr_path = evidence / "umbrales_oof.json"
    if not thr_path.is_file():
        raise SystemExit(f"Falta {thr_path}: ejecuta antes --etapa umbrales")
    thr = json.loads(thr_path.read_text(encoding="utf-8"))
    if thr["config"] != config_name:
        raise SystemExit(f"Los umbrales son de {thr['config']}, no de {config_name}")
    epochs = int(thr["epoch"])
    base_cfg = L.CONFIGS[config_name]
    cfg = replace(base_cfg, epochs=epochs, checkpoints=(epochs,))
    samples = ctx["samples"]
    memory = [R.check_before("entrenar el modelo final M2e", log)]
    log(f"modelo final: {config_name}, {epochs} épocas, {len(samples)} recortes, semilla {seed}")
    t0 = time.monotonic()
    model, _, info = L.train_model(samples, cfg, seed, guard=R.guard(), monitor=True)
    log(f"entrenado en {round(time.monotonic() - t0, 1)} s")
    version = f"{name or 'm2e-' + time.strftime('%Y%m%d')}-final-{config_name}-forma-color"
    version = version[:64]
    by_subset = Counter(ctx["subset_of"][s.original] for s in samples)
    extra = {"thresholds_source": (f"predicciones fuera de muestra de LOSO ({config_name}, época "
                                   f"{epochs}, semillas {thr['semillas']}; {thr['origen']}); "
                                   "la sesión 10 no intervino"),
             "epochs_source": "LOSO (época del checkpoint elegido)",
             "loso_referencia": "evidencias/fase05e/loso_resumen.json",
             "split_digest": ctx["split_digest"],
             **session_lists(samples, samples)}
    export_info = export(model, cfg, samples, models_dir, version, thr["elegidos"],
                         thr["min_crop"], seed, info["history"], fingerprint or {},
                         ctx["build"], extra, log)
    backup = None
    if make_current:
        backup = backup_current(models_dir, log)
        if backup.get("copiado") or backup.get("motivo", "").endswith("ya existía"):
            current = Path(models_dir) / "current"
            if current.exists():
                shutil.rmtree(current)
            shutil.copytree(Path(models_dir) / version, current)  # copia, no enlace
            log(f"models/current ← {version}")
    verification = {"version": F2.verify_app_loads(models_dir, version)}
    if make_current:
        verification["current"] = F2.verify_app_loads(models_dir)
    from training.fc_plots import plot_training_curves

    plot_training_curves(info["history"], evidence / "final_curvas.png",
                         f"Modelo final M2e ({config_name}) - {epochs} epocas fijadas con LOSO")
    return {"etapa": "final", "label": FINAL_LABEL, "config": cfg.to_jsonable(),
            "epochs": epochs, "seed": seed, "samples": len(samples),
            "originals": len({s.original for s in samples}),
            "recortes_por_subconjunto_de_origen": dict(by_subset),
            "sesiones": dict(Counter(s.session for s in samples)),
            "umbrales": thr["elegidos"], "min_crop": thr["min_crop"],
            "training": {k: v for k, v in info.items() if k != "history"},
            "history": info["history"], "export": export_info, "respaldo_current": backup,
            "verificacion_carga": verification, "memory": memory}
