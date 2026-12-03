"""Entrenamiento y evaluación de la CNN de FORMA y COLOR (M2d). Solo ``.venv-train``.

Uso: ``scripts/train_cnn.py --modo forma_color`` (ver ``docs/CNN.md`` §14).

Datos (solo lectura del dataset): ``training.crop_cache.cached_build`` con el
perfil ``final_nueve`` (que lee la etiqueta efectiva con
``dataset.labels.resolve``, la misma de ``effective_records``), solo
``camara_real`` aceptadas; las sesiones con revisión incompleta se excluyen
enteras. Las sesiones reservadas como prueba independiente (por defecto
``sesion_10``) se apartan y NO se tocan salvo en la división oficial de M0d.

Protocolo:

* ``bloques_m0d`` — si ``metadata/split_sessions.json`` existe con
  ``training_ready: true`` y modo ``bloques``: entrenamiento en ``train``,
  parada temprana y umbrales en ``validation`` y ``test`` evaluado UNA vez
  (registro en ``test_ledger_forma_color.jsonl`` ANTES de mirar).
* ``cv_bloques_exploratoria`` — si no: validación cruzada de 5 pliegues por
  bloques de 8 fotos consecutivas (``training.fc_data``), EXPLORATORIA: misma
  luz y mismas figuras, sin prueba independiente. Cada pliegue se guarda en
  ``models/_reanudacion/m2d/<clave>/`` al terminar; repetir el comando reanuda.
  Variabilidad: el mismo protocolo con varias semillas (``seeds``).

Nunca se inventan cifras: todo sale de las predicciones guardadas; el informe
separa lo medido (fotos reales offline) de lo no probado (vídeo, robot).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import time

import numpy as np

from ai.preprocess import PreprocessSpec
from app.contracts import CLASS_LABELS, COLORS
from training import fc_data as D
from training import fc_metrics as FM
from training import metrics as M
from training import resources as R

FC_SPEC = PreprocessSpec(channels="rgb", normalization="per_crop", edges="sobel",
                         color_stream="rgb_unit")
PROFILE = "final_nueve"
MAX_EPOCHS = 80
PATIENCE = 15
CONSENSUS = (3, 5)
LOAD_TOLERANCE = 1e-3  # la del cargador de la aplicación (no cambia)
PARITY_TARGET = 1e-6   # objetivo de paridad entrenamiento ↔ aplicación (como M2)
MIN_PARITY_CROPS = 50
LEDGER_NAME = "test_ledger_forma_color.jsonl"
LIMITS_FC = (
    "Validación por bloques dentro de la MISMA luz y las MISMAS figuras: exploratoria, "
    "optimista; no estima el rendimiento en otra luz ni con otras figuras.",
    "Verde y azul: pocas fotos (decenas por combinación) y una sola sesión por color; los "
    "intervalos de confianza son anchos y el color puede aprenderse junto con el fondo/luz.",
    "Luz fría del dataset: verde (tono ≈ 83–88) y azul (≈ 90–106) muy próximos; el veto "
    "HSV de verde/azul está desactivado por defecto hasta calibrar.",
    "Nada de esto es una prueba física: sin vídeo en vivo ni robot.",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------


def prepare(dataset_root, cache_root, reserved=D.DEFAULT_RESERVED_SESSIONS, log=print):
    """Muestras del perfil con entrada de 6 canales, apartando las sesiones reservadas."""
    from training.crop_cache import cached_build, with_spec

    build, cache_info = cached_build(dataset_root, cache_root, PROFILE, log=log)
    samples = with_spec(build.samples, FC_SPEC)
    kept, held = D.apply_reserved(samples, reserved)
    return {"build": build, "samples": kept, "reserved_found": held,
            "reserved_requested": list(reserved or ()), "cache": cache_info,
            "all_samples": samples}


def hsv_opinions(dataset_root, samples, policy=None):
    """Color HSV dominante de cada recorte con la configuración de visión guardada con
    su original (rangos calibrados de entonces; nada fijo en el código)."""
    from ai.color_check import ColorVetoPolicy, hsv_fractions, hsv_opinion
    from training.data import _sidecar, vision_config_for

    policy = policy or ColorVetoPolicy()
    sidecar = _sidecar(Path(dataset_root))
    configs, out = {}, []
    for s in samples:
        if s.original not in configs:
            configs[s.original] = vision_config_for((sidecar.get(s.original) or {}).get("transform"))
        fractions = hsv_fractions(s.crop, configs[s.original])
        color, _ = hsv_opinion(fractions, policy.min_fraction, policy.ambiguity)
        out.append(color)
    return out


def data_digest(samples) -> str:
    rows = sorted((s.original, s.index_in_photo, s.sha256, s.label, s.color, s.session)
                  for s in samples)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def _x(samples):
    return np.stack([s.x for s in samples]).astype(np.float32)


# ---------------------------------------------------------------------------
# Pliegues reanudables
# ---------------------------------------------------------------------------


class FoldStore:
    """Pliegues terminados en ``<raíz>/<clave[:16]>/`` (probabilidades de las 2 cabezas)."""

    def __init__(self, root, key):
        self.dir = Path(root) / key[:16]
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self.dir / "clave.txt"
        if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() != key:
            raise RuntimeError(f"Clave de reanudación incoherente en {self.dir}")
        stamp.write_text(key, encoding="utf-8")

    def load(self, name):
        npz, info = self.dir / f"{name}.npz", self.dir / f"{name}.json"
        if not (npz.is_file() and info.is_file()):
            return None
        with np.load(npz) as data:
            return (data["indices"].tolist(), data["shape"], data["color"],
                    json.loads(info.read_text(encoding="utf-8")))

    def save(self, name, indices, shape, color, info):
        tmp = self.dir / f"{name}.tmp.npz"
        np.savez(tmp, indices=np.asarray(indices), shape=np.asarray(shape),
                 color=np.asarray(color))
        (self.dir / f"{name}.json").write_text(json.dumps(info, ensure_ascii=False),
                                               encoding="utf-8")
        tmp.replace(self.dir / f"{name}.npz")  # el .npz completo marca el pliegue hecho

    def final_paths(self):
        return self.dir / "final.weights.h5", self.dir / "final.json"


def run_key(samples, blocks_digest, seed, max_epochs, patience, color_weight, protocol) -> str:
    from training import model as K
    from training.augment import FC_PARAMS
    from training.crop_cache import CONTEXT_MARGIN

    payload = {"m2d": 1, "protocol": protocol, "data": data_digest(samples),
               "blocks": blocks_digest, "seed": seed, "spec": FC_SPEC.to_jsonable(),
               "augment": FC_PARAMS, "context_margin": CONTEXT_MARGIN, "lambda": color_weight,
               "max_epochs": max_epochs, "patience": patience,
               "hyper": {"filters": list(K.FILTERS), "dropout": K.DROPOUT,
                         "bn_momentum": K.BN_MOMENTUM, "lr": K.LEARNING_RATE,
                         "batch": K.BATCH_SIZE, "min_epochs": K.MIN_EPOCHS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _augmenter(stats):
    from training.augment import FC_PARAMS, augment_cached_fc_batch

    def aug(batch, rng):
        return augment_cached_fc_batch(batch, rng, FC_SPEC, FC_PARAMS, stats)
    return aug


def _train_one(fit, val, seed, max_epochs, patience, color_weight, log, tag):
    from training.fc_model import train_fc

    stats = {}
    t0 = time.monotonic()
    model, hist, best, weights = train_fc(
        fit, seed=seed, epochs=max_epochs, augment_fn=_augmenter(stats), val_samples=val,
        patience=patience, color_weight=color_weight,
        input_shape=(FC_SPEC.size, FC_SPEC.size, FC_SPEC.num_channels), guard=R.guard())
    return model, {"history": hist, "best": best, "class_weights": weights,
                   "augment_crops": stats, "seconds": round(time.monotonic() - t0, 1),
                   "tag": tag}


def run_cv(samples, seed, store_root, *, max_epochs=MAX_EPOCHS, patience=PATIENCE,
           color_weight=1.0, log=print):
    """Validación cruzada por bloques (5 pliegues) de UNA semilla, reanudable."""
    from training.fc_model import predict_fc
    from training.model import count_params, release

    blocks, block_of, neighbors = D.make_blocks(samples)
    fold_of = D.assign_folds(samples, blocks, D.K_FOLDS, seed=42)  # bloques fijos entre semillas
    digest = D.blocks_digest(blocks, fold_of)
    key = run_key(samples, digest, seed, max_epochs, patience, color_weight, "cv_bloques")
    store = FoldStore(store_root, key)
    oof_shape = np.zeros((len(samples), len(CLASS_LABELS)))
    oof_color = np.zeros((len(samples), len(COLORS)))
    folds, histories, resumed = [], {}, []
    for fold in range(D.K_FOLDS):
        train_idx, val_idx, purged = D.fold_split(samples, block_of, fold_of, neighbors, fold)
        name = f"pliegue_{fold}"
        saved = store.load(name)
        if saved is not None and saved[0] == val_idx:
            _, ps, pc, info = saved
            resumed.append(fold)
            log(f"s{seed} pliegue {fold}: reanudado")
        else:
            R.check_before(f"pliegue {fold} (semilla {seed})", log)
            fit_idx, inner_idx = D.inner_split(samples, train_idx, block_of, seed + fold)
            model, info = _train_one([samples[i] for i in fit_idx], [samples[i] for i in inner_idx],
                                     seed + fold, max_epochs, patience, color_weight, log,
                                     f"s{seed}/p{fold}")
            ps, pc = predict_fc(model, _x([samples[i] for i in val_idx]))
            info.update(params=count_params(model), fold=fold, train=len(fit_idx),
                        inner_val=len(inner_idx), val=len(val_idx), purged=len(purged))
            store.save(name, val_idx, ps, pc, info)
            del model
            release()  # libera Keras/TF entre pliegues (memoria)
            log(f"s{seed} pliegue {fold}: {len(val_idx)} validación, mejor época {info['best']}, "
                f"{info['seconds']} s")
        oof_shape[val_idx], oof_color[val_idx] = ps, pc
        histories[f"pliegue_{fold}"] = info["history"]
        folds.append({k: info[k] for k in ("fold", "train", "inner_val", "val", "purged", "best",
                                           "params", "seconds", "class_weights", "augment_crops")})
    return {"seed": seed, "key": key, "store": str(store.dir), "oof_shape": oof_shape,
            "oof_color": oof_color, "folds": folds, "histories": histories, "resumed": resumed,
            "blocks": D.block_summary(samples, blocks, fold_of), "blocks_digest": digest,
            "params": folds[0]["params"]}


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------


def evaluate(samples, shape_probs, color_probs, hsv, consensus=CONSENSUS, thresholds=None):
    """Umbrales (si no se dan, se eligen con la regla de M2 sobre estas predicciones)
    y el informe completo de forma, color y compuesta."""
    from ai.color_check import ColorVetoPolicy

    y_shape, y_color, _ = D.targets(samples)
    if thresholds is None:
        shape_sel = M.select_thresholds(y_shape, shape_probs)
        shape_thr = {"confidence": shape_sel["confidence"], "margin": shape_sel["margin"]}
        color_sel = FM.select_color_thresholds(y_shape, y_color, shape_probs, color_probs,
                                               shape_thr)
        color_thr = {"confidence": color_sel["confidence"], "margin": color_sel["margin"]}
        min_crop = M.select_min_crop(y_shape, shape_probs, [s.crop_px for s in samples],
                                     shape_thr["confidence"], shape_thr["margin"])
        selection = {"shape": shape_sel, "color": color_sel, "min_crop": min_crop}
    else:
        shape_thr, color_thr = thresholds["shape"], thresholds["color"]
        selection = None
    report = FM.full_report(
        y_shape, y_color, shape_probs, color_probs, shape_thr, color_thr, hsv_colors=hsv,
        veto_policy=ColorVetoPolicy(), groups=[s.session for s in samples],
        order=[s.captured_utc or s.original for s in samples], consensus=consensus)
    report["by_session"] = M.breakdown([s.session for s in samples], y_shape, shape_probs,
                                       shape_thr["confidence"], shape_thr["margin"])
    report["counts_by_combo"] = {c: sum(1 for s in samples if D.combo(s) == c)
                                 for c in D.combos_order()}
    return {"thresholds": {"shape": shape_thr, "color": color_thr}, "selection": selection,
            "report": report}


def seed_variability(evals) -> dict:
    """Resumen de varias semillas a los umbrales de CADA una (no se promedian modelos)."""
    rows = []
    for seed, ev in evals.items():
        r = ev["report"]
        rows.append({"seed": seed,
                     "shape_argmax_accuracy": r["shape_argmax"]["accuracy_argmax_or_accepted"],
                     "color_argmax_accuracy": r["color"]["argmax"]["accuracy"],
                     "compound_fc_rate": r["compound_at_thresholds"]["counts"]["fc_rate"],
                     "compound_recall": r["compound_at_thresholds"]["counts"]["compound_recall"]})
    out = {"per_seed": rows}
    for key in ("shape_argmax_accuracy", "color_argmax_accuracy", "compound_recall"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            out[key] = {"min": min(values), "max": max(values),
                        "media": statistics.fmean(values)}
    return out


# ---------------------------------------------------------------------------
# Exportación (paquete de la aplicación)
# ---------------------------------------------------------------------------


def export_fc(model, samples, out_models, version, flags, thresholds, min_crop, consensus,
              extra, seed, make_current, log=print, build=None):
    """Escribe ``models/<versión>/`` (ONNX de dos salidas + NumPy) y lo valida con la app."""
    from ai.cnn_classifier import (COMPOUND_CONFIDENCE, CNNClassifier, NumpyBackend,
                                   OnnxBackend, self_check_input, sha256_file)
    from ai.color_check import DEFAULT_AMBIGUITY, DEFAULT_MIN_FRACTION, DEFAULT_VETO
    from training.fc_model import (folded_weights_fc, parity_fc, predict_fc, save_onnx_fc)
    from training.model import DROPOUT, FILTERS, count_params, save_npz
    from training.pipeline import versions

    folder = Path(out_models) / version
    if folder.exists():
        raise FileExistsError(f"Ya existe {folder}: no se sobrescribe un modelo")
    folder.mkdir(parents=True)
    weights = folded_weights_fc(model)
    save_npz(weights, folder / "weights.npz")
    save_onnx_fc(weights, folder / "model.onnx", FC_SPEC.size, FC_SPEC.num_channels)
    picked = samples[:: max(1, len(samples) // 80)][:80]
    if len(picked) < MIN_PARITY_CROPS:
        raise RuntimeError(f"Paridad con {len(picked)} < {MIN_PARITY_CROPS} recortes")
    px = _x(picked)
    reference = predict_fc(model, px)
    par = {"n_crops": len(picked), "target": f"máx |Δp| ≤ {PARITY_TARGET}",
           "load_tolerance": LOAD_TOLERANCE,
           "onnx": parity_fc(reference, OnnxBackend(folder / "model.onnx").predict_heads(px)),
           "npz": parity_fc(reference, NumpyBackend(folder / "weights.npz").predict_heads(px))}
    if par["onnx"]["max_abs_delta"] <= LOAD_TOLERANCE:
        deploy, alternate = "onnx", "npz"
    elif par["npz"]["max_abs_delta"] <= LOAD_TOLERANCE:
        deploy, alternate = "npz", "onnx"
        log("ONNX/cv2.dnn no supera la paridad: se despliega la vía NumPy (weights.npz)")
    else:
        raise RuntimeError(f"Ninguna vía de inferencia supera la paridad: {par}")
    par["target_met"] = {k: par[k]["max_abs_delta"] <= PARITY_TARGET for k in ("onnx", "npz")}
    files = {"onnx": "model.onnx", "npz": "weights.npz"}
    check_shape, check_color = predict_fc(model, self_check_input(FC_SPEC.size,
                                                                  FC_SPEC.num_channels)[None])
    margins = sorted({s.crop_margin for s in samples})
    if len(margins) != 1:
        raise RuntimeError(f"Márgenes de recorte distintos en el dataset: {margins}")
    meta = {
        "schema_version": 1, "version": version, "created_utc": utc_now(),
        "classes": list(CLASS_LABELS), "color_classes": list(COLORS),
        "compound_confidence": COMPOUND_CONFIDENCE,
        "preprocessing": FC_SPEC.to_jsonable(),
        "input_shape": [FC_SPEC.size, FC_SPEC.size, FC_SPEC.num_channels],
        "crop_margin": float(margins[0]),
        "artifact": {"format": deploy, "file": files[deploy],
                     "sha256": sha256_file(folder / files[deploy])},
        "alternate_artifact": {"format": alternate, "file": files[alternate],
                               "sha256": sha256_file(folder / files[alternate])},
        "thresholds": dict(thresholds["shape"]),
        "color_thresholds": dict(thresholds["color"]),
        "min_crop_px": int(min_crop["min_crop_px"]),
        "consensus_recommended": {"n": consensus[0], "m": consensus[1]},
        "color_check": {"veto_default": dict(DEFAULT_VETO), "min_fraction": DEFAULT_MIN_FRACTION,
                        "ambiguity": DEFAULT_AMBIGUITY,
                        "nota": "segunda opinión HSV con los rangos de la configuración en uso"},
        "seed": seed, "profile": PROFILE, **flags,
        "data_digest": data_digest(samples),
        "corrections_digest": None if build is None else build.corrections_digest,
        "architecture": {"type": "3×(Conv3x3+BN+ReLU+MaxPool)+GAP+Dropout+[Dense forma, "
                                 "Dense color]",
                         "filters": list(FILTERS), "dropout": DROPOUT,
                         "params": count_params(model), "pretrained": False},
        "parity": par,
        "self_check": {"input": f"ai.cnn_classifier.self_check_input({FC_SPEC.size}, "
                                f"{FC_SPEC.num_channels})",
                       "probs": (check_shape[0] / check_shape[0].sum()).tolist(),
                       "color_probs": (check_color[0] / check_color[0].sum()).tolist()},
        "versions": versions(),
        "limits": list(LIMITS_FC),
        "contains_dataset_images": False,
        **extra,
    }
    (folder / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    kind = "EXPLORATORIO (no versionar)" if flags["exploratory"] else "FINAL"
    (folder / "README.md").write_text(
        f"# Modelo CNN de forma y color `{version}` — {kind}\n\n"
        f"Clases de forma {list(CLASS_LABELS)}; colores {list(COLORS)}; entrada 64×64×6 "
        f"(`{FC_SPEC.preprocessing_id}`); artefacto `{files[deploy]}` (SHA-256 en "
        "metadata.json). Entrenado desde cero (sin pesos preentrenados). No contiene imágenes "
        "del dataset. Ver `docs/CNN.md` §14.\n", encoding="utf-8")
    CNNClassifier.load(folder)  # comprobación final con el cargador de la aplicación
    if make_current:
        current = Path(out_models) / "current"
        if current.exists():
            shutil.rmtree(current)
        shutil.copytree(folder, current)  # copia, no enlace (Windows)
    return meta, par


def config_fragment(meta, consensus=CONSENSUS) -> dict:
    from ai.color_check import DEFAULT_VETO

    return {"model_dir": "models/current", "min_crop_px": meta["min_crop_px"],
            "consensus_n": consensus[0], "consensus_m": consensus[1],
            "confidence_threshold": meta["thresholds"]["confidence"],
            "margin_threshold": meta["thresholds"]["margin"], "max_age_s": 0.8,
            "color_veto": dict(DEFAULT_VETO)}


# ---------------------------------------------------------------------------
# Corridas
# ---------------------------------------------------------------------------


def run_forma_color(dataset_root, out_models, out_evidence, *, seeds=(42,), max_epochs=MAX_EPOCHS,
                    patience=PATIENCE, consensus=CONSENSUS, version=None, make_current=False,
                    export=True, reserved=D.DEFAULT_RESERVED_SESSIONS, cache_root=None,
                    color_weight=1.0, ledger_path=None, allow_test_reuse=False, log=print,
                    synthetic=False):
    """Corrida completa. Devuelve el resultado (también escrito en el informe).

    ``synthetic``: rotula el informe como datos SINTÉTICOS (pruebas); nunca se
    mezclan con el dataset real.
    """
    from training.fc_report import write_report

    started = time.monotonic()
    out_models = Path(out_models)
    cache_root = Path(cache_root) if cache_root else out_models / "_cache_recortes"
    memory = [R.check_before("construir/cargar los recortes", log)]
    data = prepare(dataset_root, cache_root, reserved, log)
    samples = data["samples"]
    if not samples:
        raise RuntimeError("Sin muestras utilizables del perfil final_nueve")
    hsv = hsv_opinions(dataset_root, samples)
    assignment, split_reasons = D.read_block_split(dataset_root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    if assignment is not None:
        result = _run_m0d(data, samples, hsv, assignment, out_models, out_evidence, seeds[0],
                          max_epochs, patience, consensus, color_weight, version or
                          f"cnn-forma_color-final-{stamp}", make_current, ledger_path,
                          allow_test_reuse, log)
    else:
        result = _run_cv(data, samples, hsv, out_models, seeds, max_epochs, patience,
                         consensus, color_weight, version or f"cnn-forma_color-explo-{stamp}",
                         make_current, export, log)
        result["split_not_used_because"] = split_reasons
    result["synthetic"] = bool(synthetic)
    result["memory"] = memory + result.get("memory", [])
    result["elapsed_s"] = round(time.monotonic() - started, 1)
    predictions = result.pop("_predictions", None)
    folder = Path(out_evidence) / result["version"]
    write_report(result, folder)
    if predictions is not None:
        write_predictions(folder / "predicciones_fuera_de_pliegue.csv", *predictions)
    return result


def write_predictions(path, samples, shape_probs, color_probs, hsv):
    """CSV por recorte (sin píxeles): verdad, probabilidades de las dos cabezas y HSV."""
    head = ["original", "indice", "sesion", "forma", "color", "origen_caja", "crop_px", "brillo",
            "hsv"] + [f"p_{c}" for c in CLASS_LABELS] + [f"pc_{c}" for c in COLORS]
    lines = [",".join(head)]
    for s, ps, pc, h in zip(samples, shape_probs, color_probs, hsv):
        lines.append(",".join([s.original, str(s.index_in_photo), s.session, s.label, s.color,
                               s.box_source, str(s.crop_px), f"{s.brightness:.1f}", h or ""] +
                              [f"{v:.6f}" for v in ps] + [f"{v:.6f}" for v in pc]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _data_summary(data, samples, hsv):
    build = data["build"]
    from collections import Counter

    return {
        "profile": PROFILE, "samples": len(samples),
        "originals": len({s.original for s in samples}),
        "by_combo": {c: sum(1 for s in samples if D.combo(s) == c) for c in D.combos_order()},
        "by_session": dict(Counter(s.session for s in samples)),
        "by_box_source": dict(Counter(s.box_source for s in samples)),
        "hsv_opinion": dict(Counter(h or "sin_opinion" for h in hsv)),
        "excluded": {k: len(v) for k, v in build.excluded.items()},
        "sessions_excluded_unreviewed": list(build.unreviewed_sessions),
        "reserved_requested": data["reserved_requested"],
        "reserved_found_and_untouched": data["reserved_found"],
        "corrections_digest": build.corrections_digest,
        "data_digest": data_digest(samples), "cache": data["cache"],
    }


def _run_cv(data, samples, hsv, out_models, seeds, max_epochs, patience, consensus,
            color_weight, version, make_current, export, log):
    store_root = out_models / "_reanudacion" / "m2d"
    runs, evals = {}, {}
    for seed in seeds:
        runs[seed] = run_cv(samples, seed, store_root, max_epochs=max_epochs, patience=patience,
                            color_weight=color_weight, log=log)
        evals[seed] = evaluate(samples, runs[seed]["oof_shape"], runs[seed]["oof_color"], hsv,
                               consensus)
    primary = seeds[0]
    ev = evals[primary]
    result = {
        "mode": "forma_color", "protocol": "cv_bloques_exploratoria", "version": version,
        "created_utc": utc_now(), "seeds": list(seeds), "primary_seed": primary,
        "data": _data_summary(data, samples, hsv),
        "protocol_text": (
            f"Validación cruzada EXPLORATORIA de {D.K_FOLDS} pliegues por bloques de "
            f"{D.BLOCK_SIZE} fotos consecutivas por (sesión, forma, color), ráfagas y duplicados "
            f"vinculados, {D.GAP} fotos de margen purgadas del entrenamiento junto a cada bloque "
            "de validación. Misma luz y mismas figuras: SIN prueba independiente."),
        "blocks": runs[primary]["blocks"],
        "evaluation": ev,
        "seed_variability": seed_variability(evals) if len(seeds) > 1 else None,
        "folds": {s: runs[s]["folds"] for s in seeds},
        "resumed": {s: runs[s]["resumed"] for s in seeds},
        "params": runs[primary]["params"],
        "histories": runs[primary]["histories"],
        "lambda": color_weight,
        "_predictions": (samples, runs[primary]["oof_shape"], runs[primary]["oof_color"], hsv),
    }
    if export:
        result.update(_export_all(samples, data, runs[primary], ev, out_models, version,
                                  primary, max_epochs, patience, consensus, color_weight,
                                  make_current, log))
    return result


def _export_all(samples, data, run, ev, out_models, version, seed, max_epochs, patience,
                consensus, color_weight, make_current, log):
    """Modelo exportado: todas las muestras (no reservadas), mediana de las mejores épocas."""
    from training.fc_model import load_fc
    from training.model import release
    from training.pipeline import _inference_timing

    epochs = max(5, int(statistics.median(f["best"] for f in run["folds"])))
    store = FoldStore(out_models / "_reanudacion" / "m2d", run["key"])
    weights_path, info_path = store.final_paths()
    shape = (FC_SPEC.size, FC_SPEC.size, FC_SPEC.num_channels)
    memory = [R.check_before("entrenar el modelo exportado", log)]
    if weights_path.is_file() and info_path.is_file():
        model = load_fc(weights_path, shape, color_weight)
        final_info = json.loads(info_path.read_text(encoding="utf-8"))
        log("modelo exportado: reanudado desde disco")
    else:
        model, final_info = _train_one(samples, None, seed, epochs, patience, color_weight, log,
                                       "final")
        final_info = {"history": final_info["history"], "seconds": final_info["seconds"],
                      "epochs": epochs}
        model.save_weights(str(weights_path))
        info_path.write_text(json.dumps(final_info), encoding="utf-8")
    flags = {"exploratory": True, "final": False, "test_used": False}
    extra = {"protocol": "cv_bloques_exploratoria", "metrics_kind": "fuera_de_pliegue",
             "oof_compound": ev["report"]["compound_at_thresholds"]["counts"],
             "lambda": color_weight, "blocks_digest": run["blocks_digest"]}
    meta, par = export_fc(model, samples, out_models, version, flags, ev["thresholds"],
                          ev["selection"]["min_crop"], consensus, extra, seed, make_current,
                          log, data["build"])
    del model
    release()
    return {"model": meta, "parity": par, "final_epochs": epochs,
            "final_seconds": final_info.get("seconds"),
            "inference_timing": _inference_timing(out_models / version, samples),
            "config_fragment": config_fragment(meta, consensus), "memory": memory}


def _ledger(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _run_m0d(data, samples, hsv, assignment, out_models, out_evidence, seed, max_epochs,
             patience, consensus, color_weight, version, make_current, ledger_path,
             allow_test_reuse, log):
    """División oficial por bloques de M0d: train / validation / test (una vez)."""
    from training.fc_model import predict_fc
    from training.pipeline import _inference_timing

    everything = data["all_samples"]  # la prueba puede ser la sesión reservada
    by_subset = {k: [i for i, s in enumerate(everything) if assignment.get(s.original) == k]
                 for k in D.SPLIT_SUBSETS}
    missing = [k for k, v in by_subset.items() if not v]
    if missing:
        raise RuntimeError(f"División M0d sin muestras en {missing}")
    digest = hashlib.sha256(json.dumps(sorted(assignment.items())).encode()).hexdigest()
    ledger_path = Path(ledger_path or Path(out_evidence) / LEDGER_NAME)
    previous = [e for e in _ledger(ledger_path) if e.get("split_digest") == digest]
    if previous and not allow_test_reuse:
        raise RuntimeError(f"La prueba de esta división ya se evaluó ({previous[0]['utc']}); "
                           "solo con --reevaluar-test-invalida (queda registrado).")
    train_s = [everything[i] for i in by_subset["train"]]
    val_s = [everything[i] for i in by_subset["validation"]]
    test_s = [everything[i] for i in by_subset["test"]]
    memory = [R.check_before("entrenar (división M0d)", log)]
    model, info = _train_one(train_s, val_s, seed, max_epochs, patience, color_weight, log, "m0d")
    hsv_all = hsv_opinions(data["build"].root, everything)
    val_hsv = [hsv_all[i] for i in by_subset["validation"]]
    test_hsv = [hsv_all[i] for i in by_subset["test"]]
    val_ev = evaluate(val_s, *predict_fc(model, _x(val_s)), val_hsv, consensus)
    entry = {"split_digest": digest, "version": version, "utc": utc_now(),
             "reuse_flag": bool(previous), "valid_as_holdout": not previous}
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as stream:  # ANTES de mirar la prueba
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    test_ev = evaluate(test_s, *predict_fc(model, _x(test_s)), test_hsv, consensus,
                       thresholds=val_ev["thresholds"])
    flags = {"exploratory": False, "final": True, "test_used": True}
    extra = {"protocol": "bloques_m0d", "split_digest": digest, "test_reused": bool(previous),
             "test_valid_as_holdout": not previous, "lambda": color_weight,
             "test_compound": test_ev["report"]["compound_at_thresholds"]["counts"]}
    meta, par = export_fc(model, train_s + val_s, out_models, version, flags,
                          val_ev["thresholds"], val_ev["selection"]["min_crop"], consensus,
                          extra, seed, make_current, log, data["build"])
    return {"mode": "forma_color", "protocol": "bloques_m0d", "version": version,
            "created_utc": utc_now(), "seeds": [seed], "primary_seed": seed,
            "data": _data_summary(data, samples, hsv),
            "protocol_text": ("División oficial de M0d por bloques: entrenamiento en train, "
                              "parada temprana y umbrales en validation, prueba evaluada UNA vez."),
            "subsets": {k: len(v) for k, v in by_subset.items()},
            "evaluation": val_ev, "test_evaluation": test_ev,
            "warnings": (["PRUEBA REUTILIZADA: no es una estimación de prueba válida."]
                         if previous else []),
            "params": meta["architecture"]["params"], "histories": {"m0d": info["history"]},
            "model": meta, "parity": par, "lambda": color_weight,
            "inference_timing": _inference_timing(out_models / version, train_s),
            "config_fragment": config_fragment(meta, consensus), "memory": memory}
