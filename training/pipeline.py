"""Modos ``exploratorio`` y ``final`` del entrenamiento (requiere TensorFlow).

* **exploratorio**: validación cruzada dejando una sesión (grupo independiente)
  fuera. Las predicciones fuera de pliegue dan las métricas honestas, los
  umbrales y ``min_crop_px``. El modelo exportado se entrena con todas las
  sesiones y queda ``exploratory: true``, ``final: false``, ``test_used: false``.
* **final**: exige ``metadata/split_sessions.json`` con ``training_ready: true``,
  las 4 clases en train/validación/prueba y ≥ 3 grupos por clase, y el mismo
  ``corrections_digest`` que el actual. Entrena en ``train``, elige parada
  temprana, umbrales y ``min_crop_px`` SOLO con ``validation`` y evalúa ``test``
  una vez; el registro ``test_ledger.jsonl`` impide una segunda evaluación salvo
  con ``allow_test_reuse`` (que queda registrado e invalida el resultado como prueba).

Escribe solo en ``models/`` y en la carpeta de evidencias indicada.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import statistics
import time

import numpy as np

from ai.preprocess import PreprocessSpec
from app.contracts import CLASS_LABELS
from training import metrics as M
from training.data import brightness_bin, build_samples, class_groups
from training.report import LIMITS, plot_curves, write_report

TOLERANCE = 1e-3
MIN_PARITY_CROPS = 50


class FinalNotReady(RuntimeError):
    """El modo final se niega a ejecutar; ``reasons`` explica exactamente por qué."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("Modo final rechazado:\n- " + "\n- ".join(self.reasons))


class TestAlreadyUsed(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def versions() -> dict:
    import cv2
    import keras
    import onnx
    import tensorflow as tf

    return {"python": platform.python_version(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "onnx": onnx.__version__, "numpy": np.__version__,
            "opencv": cv2.__version__, "platform": platform.platform()}


def data_digest(samples) -> str:
    rows = sorted((s.original, s.index_in_photo, s.sha256, s.label, s.session) for s in samples)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _xy(samples):
    return (np.stack([s.x for s in samples]).astype(np.float32),
            np.asarray([s.y for s in samples], dtype=int))


def _inner_split(samples, seed, fraction=0.15):
    """Validación interna para la parada temprana: por ORIGINAL (sus recortes
    juntos), estratificada por clase. Solo decide la época; nunca se informa."""
    rng = np.random.default_rng(seed)
    by_label = {}
    for s in samples:
        by_label.setdefault(s.label, set()).add(s.original)
    held = set()
    for label, originals in sorted(by_label.items()):
        originals = sorted(originals)
        k = max(1, int(round(len(originals) * fraction))) if len(originals) > 3 else 0
        held.update(rng.choice(originals, size=k, replace=False).tolist() if k else [])
    train = [s for s in samples if s.original not in held]
    val = [s for s in samples if s.original in held]
    return train, val


def _evaluation_block(name, samples, probs, thresholds):
    y = np.asarray([s.y for s in samples])
    c, m = thresholds["confidence"], thresholds["margin"]
    return {
        "name": name,
        "thresholds": {"confidence": c, "margin": m},
        "argmax": M.evaluate(y, probs, 0.0, 0.0),
        "at_thresholds": M.evaluate(y, probs, c, m),
        "by_session": M.breakdown([s.session for s in samples], y, probs, c, m),
        "by_brightness": M.breakdown([brightness_bin(s.brightness) for s in samples], y, probs, c, m),
        "by_crop_px": M.breakdown([M.crop_bin(s.crop_px) for s in samples], y, probs, c, m),
        "by_box_source": M.breakdown([s.box_source for s in samples], y, probs, c, m),
    }


def _selection(samples, probs, consensus):
    y = np.asarray([s.y for s in samples])
    sel = M.select_thresholds(y, probs)
    min_crop = M.select_min_crop(y, probs, [s.crop_px for s in samples],
                                 sel["confidence"], sel["margin"])
    cons = M.simulate_consensus([s.group for s in samples],
                                [s.captured_utc or s.original for s in samples],
                                y, probs, sel["confidence"], sel["margin"], *consensus)
    return sel, min_crop, cons


def _color_diagnostic(model, build, thresholds):
    from training.model import predict

    samples = build.out_of_profile
    if not samples:
        return {"n": 0, "text": "Sin recortes fuera de perfil utilizables (azul/verde): no se "
                                "pudo ejecutar el diagnóstico cualitativo de color."}
    x, y = _xy(samples)
    probs = predict(model, x)
    s = M.safety_counts(y, M.decide(probs, thresholds["confidence"], thresholds["margin"]))
    argmax = float(np.mean(np.argmax(probs, 1) == y))
    colors = sorted({(t.label, t.color) for t in samples})
    return {"n": len(samples), "pairs": colors, "accuracy_argmax": argmax, "safety": s,
            "text": f"{len(samples)} recortes fuera de perfil {colors} evaluados DESPUÉS de "
                    f"elegir modelo y umbrales: exactitud argmax {argmax:.3f}, aceptadas "
                    f"correctas {s['correct_shape_accepted']}, FC {s['false_confirmations']}. "
                    "Muestra mínima de una sola forma: NO demuestra independencia de color."}


def _export(model, build, out_models, version, flags, sel, min_crop, consensus, extra,
            parity_x, seed, make_current, log, spec=None):
    """Escribe ``models/<versión>/`` y devuelve ``(metadata, parity)``.

    ``spec`` (M2c): especificación de preprocesado del modelo (por defecto pp1 gris
    64×64 en [0, 1]); se guarda completa en ``metadata.json → preprocessing``.
    """
    from ai.cnn_classifier import NumpyBackend, OnnxBackend, self_check_input, sha256_file
    from training.model import (FILTERS, DROPOUT, count_params, folded_weights, parity,
                                predict, save_npz, save_onnx)

    spec = PreprocessSpec() if spec is None else spec
    folder = Path(out_models) / version
    if folder.exists():
        raise FileExistsError(f"Ya existe {folder}: no se sobrescribe un modelo")
    folder.mkdir(parents=True)
    weights = folded_weights(model)
    save_npz(weights, folder / "weights.npz")
    save_onnx(weights, folder / "model.onnx", spec.size, spec.num_channels)
    reference = predict(model, parity_x)
    onnx_probs = OnnxBackend(folder / "model.onnx").predict(parity_x)
    npz_probs = NumpyBackend(folder / "weights.npz").predict(parity_x)
    par = {"n_crops": int(len(parity_x)), "tolerance": f"máx |Δp| ≤ {TOLERANCE}",
           "onnx": parity(reference, onnx_probs), "npz": parity(reference, npz_probs)}
    if len(parity_x) < MIN_PARITY_CROPS:
        raise RuntimeError(f"Paridad con {len(parity_x)} < {MIN_PARITY_CROPS} recortes")
    if par["onnx"]["max_abs_delta"] <= TOLERANCE:
        deploy, alternate = "onnx", "npz"
    elif par["npz"]["max_abs_delta"] <= TOLERANCE:
        deploy, alternate = "npz", "onnx"
        log("ONNX/cv2.dnn no supera la paridad: se despliega la vía NumPy (weights.npz)")
    else:
        raise RuntimeError(f"Ninguna vía de inferencia supera la paridad: {par}")
    files = {"onnx": "model.onnx", "npz": "weights.npz"}
    check = predict(model, self_check_input(spec.size, spec.num_channels)[None])[0]
    check = (check / check.sum()).tolist()
    margins = build.crop_margin_values
    if len(margins) != 1:
        raise RuntimeError(f"Márgenes de recorte distintos en el dataset: {margins}")
    meta = {
        "schema_version": 1,
        "version": version,
        "created_utc": utc_now(),
        "classes": list(CLASS_LABELS),
        "preprocessing": spec.to_jsonable(),
        "input_shape": [spec.size, spec.size, spec.num_channels],
        "crop_margin": float(margins[0]),
        "artifact": {"format": deploy, "file": files[deploy],
                     "sha256": sha256_file(folder / files[deploy])},
        "alternate_artifact": {"format": alternate, "file": files[alternate],
                               "sha256": sha256_file(folder / files[alternate])},
        "thresholds": {"confidence": sel["confidence"], "margin": sel["margin"]},
        "thresholds_selection": {k: sel[k] for k in ("rule", "target_fc_rate", "target_met")},
        "min_crop_px": int(min_crop["min_crop_px"]),
        "consensus_recommended": {"n": consensus[0], "m": consensus[1]},
        "seed": seed,
        "profile": build.profile,
        **flags,
        "data_digest": data_digest(build.samples),
        "corrections_digest": build.corrections_digest,
        "architecture": {"type": "3×(Conv3x3+BN+ReLU+MaxPool)+GAP+Dropout+Dense",
                         "filters": list(FILTERS), "dropout": DROPOUT,
                         "params": count_params(model)},
        "parity": par,
        "self_check": {"input": f"ai.cnn_classifier.self_check_input({spec.size}, "
                                f"{spec.num_channels})", "probs": check},
        "versions": versions(),
        "color_independence": "no demostrada (perfil solo rojo)",
        "limits": list(LIMITS),
        "contains_dataset_images": False,
        **extra,
    }
    (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    kind = "EXPLORATORIO (no versionar)" if flags["exploratory"] else "FINAL"
    (folder / "README.md").write_text(
        f"# Modelo CNN `{version}` — {kind}\n\n"
        f"Perfil `{build.profile}`; clases {list(CLASS_LABELS)}; entrada {spec.channels} "
        f"{spec.size}×{spec.size}, normalización `{spec.normalization}`, bordes `{spec.edges}` "
        f"(`{spec.preprocessing_id}`); artefacto `{files[deploy]}` (SHA-256 en metadata.json).\n"
        "Umbrales y `min_crop_px` recomendados en `metadata.json`. No contiene imágenes del "
        "dataset. Generado por `scripts/train_cnn.py`; ver `docs/CNN.md` y el informe en "
        "`evidencias/fase05_M2/`.\n", encoding="utf-8")
    # Comprobación final con el cargador de la aplicación (mismo código que en vivo).
    from ai.cnn_classifier import CNNClassifier

    CNNClassifier.load(folder)
    if make_current:
        current = Path(out_models) / "current"
        if current.exists():
            shutil.rmtree(current)
        shutil.copytree(folder, current)  # copia, no enlace (Windows)
    return meta, par


def _inference_timing(folder, samples):
    from ai.cnn_classifier import CNNClassifier
    from app.contracts import CropRequest, ObservationIdentity
    from ai.preprocess import crop_from_box

    clf = CNNClassifier.load(folder)
    identity = ObservationIdentity("medicion", 0, 0, 1.0, "fixture_prueba")
    times = []
    for s in samples[:60]:
        if s.normalized is not None:
            crop, _ = crop_from_box(s.normalized, s.box, s.crop_margin)
        else:  # M2c: muestras de la caché (recorte exacto guardado)
            crop = s.crop
        req = CropRequest(identity, 1, s.box, crop, max(1, s.crop_px))
        times.append(clf.classify(req).inference_ms)
    times.sort()
    return {"n": len(times), "median_ms": round(statistics.median(times), 3),
            "p95_ms": round(times[int(0.95 * (len(times) - 1))], 3),
            "max_ms": round(times[-1], 3), "backend": clf.backend.name}


def _config_fragment(meta, consensus):
    return {
        "model_dir": "models/current",
        "min_crop_px": meta["min_crop_px"],
        "consensus_n": consensus[0],
        "consensus_m": consensus[1],
        "confidence_threshold": meta["thresholds"]["confidence"],
        "margin_threshold": meta["thresholds"]["margin"],
        "max_age_s": 0.8,
    }


def _parity_inputs(samples, n=80):
    picked = samples[:: max(1, len(samples) // n)][:n]
    return np.stack([s.x for s in picked]).astype(np.float32)


# ---------------------------------------------------------------------------
# Modo exploratorio
# ---------------------------------------------------------------------------


def run_key(build, seed, max_epochs, patience, consensus) -> str:
    """Huella de TODO lo que determina los pliegues: si cambia, no se reanuda."""
    from training import augment, model as K

    payload = {"data": data_digest(build.samples), "seed": seed, "max_epochs": max_epochs,
               "patience": patience, "consensus": list(consensus),
               "groups": sorted({s.group for s in build.samples}),
               "hyper": {"filters": list(K.FILTERS), "dropout": K.DROPOUT,
                         "bn_momentum": K.BN_MOMENTUM, "lr": K.LEARNING_RATE,
                         "batch": K.BATCH_SIZE, "min_epochs": K.MIN_EPOCHS},
               "augment": augment.PARAMS, "preprocessing": PreprocessSpec().preprocessing_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class Checkpoints:
    """Puntos de control de una corrida exploratoria en ``models/_reanudacion/<clave>``.

    Cada pliegue terminado guarda sus probabilidades fuera de pliegue (``.npz``) y
    su resumen (``.json``); el modelo final guarda sus pesos. Volver a ejecutar el
    MISMO comando con los mismos datos e hiperparámetros reanuda sin repetir nada.
    """

    def __init__(self, out_models, key, enabled=True):
        self.enabled = enabled
        self.dir = Path(out_models) / "_reanudacion" / key[:16]
        self.key = key
        self.state = {}
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)
            state = self.dir / "estado.json"
            if state.is_file():
                data = json.loads(state.read_text(encoding="utf-8"))
                if data.get("key") != key:
                    raise RuntimeError(f"Clave de reanudación incoherente en {self.dir}")
                self.state = data
            else:
                self.state = {"key": key, "created_utc": utc_now()}
                self._save_state()

    def _save_state(self):
        (self.dir / "estado.json").write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def version(self, proposed):
        if not self.enabled:
            return proposed
        if "version" not in self.state:
            self.state["version"] = proposed
            self._save_state()
        return self.state["version"]

    def load_fold(self, held):
        if not self.enabled:
            return None
        npz, info = self.dir / f"pliegue_{held}.npz", self.dir / f"pliegue_{held}.json"
        if not (npz.is_file() and info.is_file()):
            return None
        with np.load(npz) as data:
            return data["indices"].tolist(), data["probs"], json.loads(
                info.read_text(encoding="utf-8"))

    def save_fold(self, held, indices, probs, info):
        if not self.enabled:
            return
        tmp = self.dir / f"pliegue_{held}.tmp.npz"
        np.savez(tmp, indices=np.asarray(indices), probs=np.asarray(probs))
        (self.dir / f"pliegue_{held}.json").write_text(json.dumps(info, ensure_ascii=False),
                                                       encoding="utf-8")
        tmp.replace(self.dir / f"pliegue_{held}.npz")  # el .npz completo marca el pliegue hecho

    def final_paths(self):
        return self.dir / "final.weights.h5", self.dir / "final.json"

    def clear(self):
        if self.enabled and self.dir.exists():
            shutil.rmtree(self.dir)


def run_exploratory(dataset_root, out_models, out_evidence, *, seed=42, max_epochs=80,
                    patience=15, consensus=(3, 5), version=None, make_current=True,
                    log=print, build=None, resume=True):
    from training.model import (BATCH_SIZE, load_trained, predict, release, save_weights,
                                train)

    started = time.monotonic()
    build = build or build_samples(dataset_root)
    samples = build.samples
    warnings = [
        "Hiperparámetros (momento de BN 0,9, tasa 2e-3, aumentos, épocas) ajustados el "
        "30/11 tras observar el pliegue sin sesion_05 (dos pruebas) y una corrida inválida "
        "por el defecto de BN: la estimación fuera de pliegue es algo OPTIMISTA.",
    ]
    groups = sorted({s.group for s in samples})
    per_class = class_groups(samples)
    for label, g in per_class.items():
        if len(g) == 0:
            raise RuntimeError(f"La clase {label} no tiene muestras: no se puede entrenar")
        if len(g) < 2:
            warnings.append(f"La clase {label} solo aparece en {sorted(g)}: sin validación fuera "
                            "de sesión para ella; sus métricas fuera de pliegue NO son una "
                            "estimación válida (el modelo no la vio al entrenar ese pliegue).")
    for label, g in per_class.items():
        if len(g) < 3:
            warnings.append(f"La clase {label} aparece en solo {len(g)} grupo(s) independiente(s) "
                            f"{sorted(g)}: el modo final no podrá ejecutarse todavía.")
    tiny = {s for s in groups if sum(1 for x in samples if x.group == s) < 20}
    if tiny:
        warnings.append(f"Grupos con < 20 muestras (estimación por sesión muy ruidosa): {sorted(tiny)}")
    if len(groups) < 2:
        raise RuntimeError("Se necesitan ≥ 2 sesiones para validación cruzada por sesión")
    checkpoints = Checkpoints(out_models, run_key(build, seed, max_epochs, patience, consensus),
                              enabled=resume)
    version = checkpoints.version(
        version or f"cnn-inicial_rojo-explo-{datetime.now():%Y%m%d-%H%M}")
    oof = np.zeros((len(samples), len(CLASS_LABELS)))
    histories, best_epochs, folds, resumed = {}, [], [], []
    for fold, held in enumerate(groups):
        test_idx = [i for i, s in enumerate(samples) if s.group == held]
        saved = checkpoints.load_fold(held)
        if saved is not None and saved[0] == test_idx:
            oof[test_idx] = saved[1]
            info = saved[2]
            resumed.append(held)
            log(f"pliegue sin {held}: reanudado desde disco (exactitud argmax "
                f"{info['fold']['accuracy_argmax']:.3f})")
        else:
            train_s = [s for s in samples if s.group != held]
            fit_s, val_s = _inner_split(train_s, seed + fold)
            vx, vy = _xy(val_s)
            t0 = time.monotonic()
            model, hist, best = train(fit_s, [s.y for s in fit_s], seed=seed + fold,
                                      epochs=max_epochs, val_x=vx, val_y=vy, patience=patience)
            x_held, _ = _xy([samples[i] for i in test_idx])
            probs = predict(model, x_held)
            oof[test_idx] = probs
            acc = float(np.mean(np.argmax(probs, 1) == [samples[i].y for i in test_idx]))
            info = {"history": hist, "best": best, "fold": {
                "held_out": held, "train": len(fit_s), "inner_val": len(val_s),
                "held": len(test_idx), "best_epoch": best, "epochs_run": len(hist),
                "accuracy_argmax": acc, "seconds": round(time.monotonic() - t0, 1),
                "classes_in_train": sorted({s.label for s in fit_s}),
                "classes_held": sorted({samples[i].label for i in test_idx})}}
            checkpoints.save_fold(held, test_idx, probs, info)
            del model, vx, vy, x_held
            release()  # libera Keras/TF entre pliegues (memoria)
            log(f"pliegue sin {held}: exactitud argmax {acc:.3f} ({len(test_idx)} muestras), "
                f"mejor época {best}, {info['fold']['seconds']} s")
        histories[f"sin_{held}"] = info["history"]
        best_epochs.append(info["best"])
        folds.append(info["fold"])
    sel, min_crop, cons = _selection(samples, oof, consensus)
    final_epochs = max(5, int(statistics.median(best_epochs)))
    weights_path, final_info = checkpoints.final_paths()
    if resume and weights_path.is_file() and final_info.is_file():
        model = load_trained(weights_path)
        info = json.loads(final_info.read_text(encoding="utf-8"))
        final_hist, final_seconds = info["history"], info["seconds"]
        resumed.append("final_todas")
        log("modelo final: reanudado desde disco")
    else:
        t0 = time.monotonic()
        model, final_hist, _ = train(samples, [s.y for s in samples], seed=seed,
                                     epochs=final_epochs)
        final_seconds = round(time.monotonic() - t0, 1)
        if resume:
            save_weights(model, weights_path)
            final_info.write_text(json.dumps({"history": final_hist, "seconds": final_seconds}),
                                  encoding="utf-8")
    histories["final_todas"] = final_hist
    partial = Path(out_models) / version
    if resume and partial.exists() and not (Path(out_evidence) / version / "informe.md").exists():
        shutil.rmtree(partial)  # exportación propia a medias de una corrida interrumpida
    flags = {"exploratory": True, "final": False, "test_used": False}
    extra = {"protocol": "leave-one-session-out", "metrics_kind": "fuera_de_pliegue",
             "oof_summary": M.safety_counts([s.y for s in samples],
                                            M.decide(oof, sel["confidence"], sel["margin"])),
             "groups": sorted(groups)}
    meta, par = _export(model, build, out_models, version, flags, sel, min_crop, consensus,
                        extra, _parity_inputs(samples), seed, make_current, log)
    evidence = Path(out_evidence) / version
    evidence.mkdir(parents=True, exist_ok=True)
    plot_curves(histories, evidence / "curvas_perdida.png")
    _write_predictions(evidence / "predicciones_fuera_de_pliegue.csv", samples, oof)
    result = {
        "mode": "exploratorio",
        "created_utc": utc_now(),
        "seed": seed,
        "warnings": warnings,
        "data": dict(build.summary(), root=str(build.root)),
        "protocol": (
            f"Validación cruzada dejando un grupo (sesión) fuera: {len(groups)} pliegues "
            f"{groups}. En cada pliegue se entrena con el resto (parada temprana con una "
            "validación interna del 15 % por ORIGINAL, estratificada, paciencia "
            f"{patience}, máx. {max_epochs} épocas, mejores pesos restaurados) y se predice la "
            "sesión excluida. Métricas, umbrales y min_crop_px salen SOLO de esas predicciones "
            "fuera de pliegue. El modelo exportado se entrena con TODAS las sesiones durante "
            f"la mediana de las mejores épocas ({final_epochs}) sin validación. Aumentos solo en "
            "entrenamiento; pesos por clase inversos a la frecuencia. Sin conjunto de prueba."),
        "folds": folds,
        "evaluation": _evaluation_block("predicciones fuera de pliegue (todas las sesiones)",
                                        samples, oof, sel),
        "thresholds_selection": sel,
        "min_crop_selection": min_crop,
        "consensus_simulation": cons,
        "color_diagnostic": _color_diagnostic(model, build, sel),
        "training": {"final_epochs": final_epochs, "final_seconds": final_seconds,
                     "fold_best_epochs": best_epochs, "max_epochs": max_epochs,
                     "patience": patience, "batch_size": BATCH_SIZE,
                     "resumed_from_disk": resumed,
                     "determinism": "semillas Python/NumPy/TF + enable_op_determinism"},
        "parity": par,
        "inference_timing": _inference_timing(Path(out_models) / version, samples),
        "versions": meta["versions"],
        "model": meta,
        "config_fragment": _config_fragment(meta, consensus),
        "histories": histories,
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    write_report(result, evidence)
    checkpoints.clear()  # corrida completa: ya no hace falta reanudar
    return result


def _write_predictions(path, samples, probs):
    lines = ["original,indice,sesion,etiqueta,origen_caja,crop_px,brillo," +
             ",".join(f"p_{c}" for c in CLASS_LABELS)]
    for s, p in zip(samples, probs):
        lines.append(",".join([s.original, str(s.index_in_photo), s.session, s.label,
                               s.box_source, str(s.crop_px), f"{s.brightness:.1f}"] +
                              [f"{v:.6f}" for v in p]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Modo final
# ---------------------------------------------------------------------------


def read_split(root):
    path = Path(root) / "metadata" / "split_sessions.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"_ilegible": True}


def split_digest(split, corrections_digest, profile) -> str:
    payload = {"sessions": split.get("sessions"), "corrections_digest": corrections_digest,
               "profile": profile}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def final_readiness(build, split) -> list:
    """Motivos EXACTOS por los que el modo final no puede ejecutarse (vacío = listo)."""
    reasons = []
    if split is None:
        return ["No existe metadata/split_sessions.json (genéralo con Dataset Studio / "
                "dataset.tools.split_sessions cuando las etiquetas estén revisadas)."]
    if split.get("_ilegible"):
        return ["metadata/split_sessions.json ilegible."]
    if split.get("valid") is not True:
        reasons.append("split_sessions.json no es válido (valid ≠ true).")
    if split.get("training_ready") is not True:
        reasons.append("split_sessions.json tiene training_ready = false "
                       f"(avisos: {split.get('warnings', [])}).")
    if build.corrections_present:
        if split.get("corrections_digest") != build.corrections_digest:
            reasons.append(
                "corrections_digest del split "
                f"({str(split.get('corrections_digest'))[:12]}…) ≠ actual "
                f"({str(build.corrections_digest)[:12]}…): las etiquetas cambiaron después de "
                "dividir; vuelve a generar split_sessions.json.")
    sessions = split.get("sessions") or {}
    missing = sorted({s.session for s in build.samples} - set(sessions))
    if missing:
        reasons.append(f"Sesiones con muestras que no están en el split: {missing}.")
    for label in CLASS_LABELS:
        for subset in ("train", "validation", "test"):
            if not any(s.label == label and sessions.get(s.session) == subset
                       for s in build.samples):
                reasons.append(f"La clase {label} no tiene muestras en {subset}.")
    for label, groups in class_groups(build.samples).items():
        if len(groups) < 3:
            reasons.append(f"La clase {label} solo tiene {len(groups)} grupo(s) independiente(s) "
                           f"{sorted(groups)}; se exigen ≥ 3.")
    return reasons


def _ledger(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_final(dataset_root, out_models, out_evidence, *, ledger_path, seed=42, max_epochs=100,
              patience=15, consensus=(3, 5), version=None, make_current=True,
              allow_test_reuse=False, log=print, build=None):
    from training.model import predict, train

    started = time.monotonic()
    build = build or build_samples(dataset_root)
    split = read_split(dataset_root)
    reasons = final_readiness(build, split)
    if reasons:
        raise FinalNotReady(reasons)
    digest = split_digest(split, build.corrections_digest, build.profile)
    previous = [e for e in _ledger(ledger_path) if e.get("split_digest") == digest]
    if previous and not allow_test_reuse:
        raise TestAlreadyUsed(
            f"El conjunto de prueba de esta división ya se evaluó ({previous[0]['utc']}, "
            f"modelo {previous[0]['version']}). Una segunda evaluación invalida el resultado "
            "como prueba; solo con --reevaluar-test-invalida (queda registrado).")
    subset = split["sessions"]
    train_s = [s for s in build.samples if subset.get(s.session) == "train"]
    val_s = [s for s in build.samples if subset.get(s.session) == "validation"]
    test_s = [s for s in build.samples if subset.get(s.session) == "test"]
    vx, vy = _xy(val_s)
    model, hist, best = train(train_s, [s.y for s in train_s], seed=seed, epochs=max_epochs,
                              val_x=vx, val_y=vy, patience=patience)
    val_probs = predict(model, vx)
    sel, min_crop, cons = _selection(val_s, val_probs, consensus)
    version = version or f"cnn-{build.profile}-final-{datetime.now():%Y%m%d-%H%M}"
    # Registro ANTES de mirar la prueba: un fallo posterior también cuenta como uso.
    entry = {"split_digest": digest, "version": version, "utc": utc_now(),
             "reuse_flag": bool(previous), "valid_as_holdout": not previous}
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    tx, ty = _xy(test_s)
    test_probs = predict(model, tx)
    test_block = _evaluation_block("prueba (una sola vez)", test_s, test_probs, sel)
    flags = {"exploratory": False, "final": True, "test_used": True}
    extra = {"protocol": "split_sessions", "split_digest": digest,
             "test_reused": bool(previous), "test_valid_as_holdout": not previous,
             "test_summary": test_block["at_thresholds"],
             "subsets": {k: len(v) for k, v in (("train", train_s), ("validation", val_s),
                                                ("test", test_s))}}
    meta, par = _export(model, build, out_models, version, flags, sel, min_crop, consensus,
                        extra, _parity_inputs(build.samples), seed, make_current, log)
    evidence = Path(out_evidence) / version
    evidence.mkdir(parents=True, exist_ok=True)
    plot_curves({"final": hist}, evidence / "curvas_perdida.png")
    warnings = []
    if previous:
        warnings.append("PRUEBA REUTILIZADA: este resultado NO es una estimación de prueba válida.")
    result = {
        "mode": "final",
        "created_utc": utc_now(),
        "seed": seed,
        "warnings": warnings,
        "test_reused": bool(previous),
        "data": dict(build.summary(), root=str(build.root)),
        "protocol": (f"División oficial por sesiones ({subset}). Entrenamiento en train "
                     f"({len(train_s)}), parada temprana y umbrales en validation ({len(val_s)}), "
                     f"prueba ({len(test_s)}) evaluada una vez tras fijarlo todo."),
        "evaluation": _evaluation_block("validación", val_s, val_probs, sel),
        "test_evaluation": test_block,
        "thresholds_selection": sel,
        "min_crop_selection": min_crop,
        "consensus_simulation": cons,
        "color_diagnostic": _color_diagnostic(model, build, sel),
        "training": {"best_epoch": best, "epochs_run": len(hist), "max_epochs": max_epochs,
                     "patience": patience},
        "parity": par,
        "inference_timing": _inference_timing(Path(out_models) / version, build.samples),
        "versions": meta["versions"],
        "model": meta,
        "config_fragment": _config_fragment(meta, consensus),
        "histories": {"final": hist},
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    write_report(result, evidence)
    return result
