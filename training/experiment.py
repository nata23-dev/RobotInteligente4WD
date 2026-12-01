"""Experimentos pre-registrados de M2c (requiere TensorFlow solo para entrenar).

Ejecuta UNA variante a la vez (``run_variant``) con el protocolo de la corrida
base: validación cruzada dejando una sesión fuera, mismas muestras (caché de
recortes), mismas semillas. Cada pliegue de cada red se guarda en
``models/_reanudacion/m2c/<clave>/`` en cuanto termina: repetir el mismo comando
continúa sin rehacer nada (la clave cubre datos, preprocesado, aumentos,
semilla e hiperparámetros, así que una red idéntica — p. ej. el miembro de
semilla 42 de V4, que es V3 — se reutiliza). Entre pliegues se libera Keras.

``write_comparison`` aplica la regla de ``training.variants`` (fijada antes de ver
resultados), escribe el informe y, con ``export=True``, entrena y empaqueta la
variante elegida como modelo EXPLORATORIO (no versionado), validado con el
cargador de la aplicación.

Salidas por variante en ``<evidencias>/<corrida>/<V>/``: ``resumen.json``,
``predicciones_fuera_de_pliegue.csv`` y ``curvas_perdida.png``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import statistics
import time

import numpy as np

from app.contracts import CLASS_LABELS
from training import metrics as M
from training.crop_cache import CONTEXT_MARGIN, with_spec
from training.data import brightness_bin
from training.variants import (BASE_SEED, MAX_PARAMS_PER_NET, choose_v3_base, final_choice,
                               fixed_variants, macro_accuracy, v3_from, v4_from)

VARIANT_ORDER = ("V0", "V1", "V2", "V3", "V4")
CONSENSUS = (3, 5)
MAX_EPOCHS = 80
PATIENCE = 15


def augment_params(name):
    from training import augment

    return {"base": augment.PARAMS, "fuerte": augment.STRONG_PARAMS}[name]


# ---------------------------------------------------------------------------
# Variantes (V3 y V4 dependen de resultados ya guardados)
# ---------------------------------------------------------------------------


def load_summary(run_dir, name):
    path = Path(run_dir) / name / "resumen.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def resolve_variant(name, run_dir):
    fixed = fixed_variants()
    if name in fixed:
        return fixed[name]
    sums = {n: load_summary(run_dir, n) for n in ("V1", "V2", "V3")}
    if name in ("V3", "V4"):
        if sums["V1"] is None or sums["V2"] is None:
            raise RuntimeError("V3/V4 necesitan antes los resultados de V1 y V2")
        base = fixed[choose_v3_base({k: v for k, v in sums.items() if v and k != "V3"})]
        v3 = v3_from(base)
        if name == "V3":
            return v3
        if sums["V3"] is None:
            raise RuntimeError("V4 necesita antes los resultados de V3")
        return v4_from(v3)
    raise ValueError(f"Variante desconocida: {name!r}")


# ---------------------------------------------------------------------------
# Una red (miembro) con validación cruzada por sesión, reanudable
# ---------------------------------------------------------------------------


def member_key(build, spec, augment_name, seed, max_epochs, patience) -> str:
    from training import model as K
    from training.pipeline import data_digest

    payload = {"m2c": 1, "data": data_digest(build.samples), "seed": seed,
               "groups": sorted({s.group for s in build.samples}),
               "spec": spec.to_jsonable(), "augment": augment_params(augment_name),
               "context_margin": CONTEXT_MARGIN, "max_epochs": max_epochs, "patience": patience,
               "hyper": {"filters": list(K.FILTERS), "dropout": K.DROPOUT,
                         "bn_momentum": K.BN_MOMENTUM, "lr": K.LEARNING_RATE,
                         "batch": K.BATCH_SIZE, "min_epochs": K.MIN_EPOCHS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class FoldStore:
    """Pliegues terminados de una red en ``<raíz>/<clave[:16]>/`` (``.npz`` + ``.json``)."""

    def __init__(self, root, key):
        self.dir = Path(root) / key[:16]
        self.dir.mkdir(parents=True, exist_ok=True)
        stamp = self.dir / "clave.txt"
        if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() != key:
            raise RuntimeError(f"Clave de reanudación incoherente en {self.dir}")
        stamp.write_text(key, encoding="utf-8")

    def load(self, held):
        npz, info = self.dir / f"pliegue_{held}.npz", self.dir / f"pliegue_{held}.json"
        if not (npz.is_file() and info.is_file()):
            return None
        with np.load(npz) as data:
            return data["indices"].tolist(), data["probs"], json.loads(
                info.read_text(encoding="utf-8"))

    def save(self, held, indices, probs, info):
        tmp = self.dir / f"pliegue_{held}.tmp.npz"
        np.savez(tmp, indices=np.asarray(indices), probs=np.asarray(probs))
        (self.dir / f"pliegue_{held}.json").write_text(json.dumps(info, ensure_ascii=False),
                                                       encoding="utf-8")
        tmp.replace(self.dir / f"pliegue_{held}.npz")  # el .npz completo marca el pliegue

    def final_paths(self):
        return self.dir / "final.weights.h5", self.dir / "final.json"


def run_member(build, spec, augment_name, seed, *, store_root, max_epochs=MAX_EPOCHS,
               patience=PATIENCE, log=print, tag=""):
    """Validación cruzada dejando una sesión fuera para UNA red. Devuelve OOF y pliegues."""
    from training.augment import augment_cached_batch
    from training.model import count_params, predict, release, train
    from training.pipeline import _inner_split, _xy

    key = member_key(build, spec, augment_name, seed, max_epochs, patience)
    store = FoldStore(store_root, key)
    samples = with_spec(build.samples, spec)
    params = augment_params(augment_name)
    shape = (spec.size, spec.size, spec.num_channels)
    groups = sorted({s.group for s in samples})
    oof = np.zeros((len(samples), len(CLASS_LABELS)))
    folds, histories, resumed = [], {}, []
    for fold, held in enumerate(groups):
        test_idx = [i for i, s in enumerate(samples) if s.group == held]
        saved = store.load(held)
        if saved is not None and saved[0] == test_idx:
            oof[test_idx] = saved[1]
            info = saved[2]
            resumed.append(held)
            log(f"{tag} pliegue sin {held}: reanudado (exactitud {info['fold']['accuracy_argmax']:.3f})")
        else:
            train_s = [s for s in samples if s.group != held]
            fit_s, val_s = _inner_split(train_s, seed + fold)
            vx, vy = _xy(val_s)
            stats = {}

            def aug(batch, rng, _stats=stats):
                return augment_cached_batch(batch, rng, spec, params, _stats)

            t0 = time.monotonic()
            model, hist, best = train(fit_s, [s.y for s in fit_s], seed=seed + fold,
                                      epochs=max_epochs, val_x=vx, val_y=vy, patience=patience,
                                      augment_fn=aug, input_shape=shape)
            n_params = count_params(model)
            x_held, _ = _xy([samples[i] for i in test_idx])
            probs = predict(model, x_held)
            oof[test_idx] = probs
            acc = float(np.mean(np.argmax(probs, 1) == [samples[i].y for i in test_idx]))
            info = {"history": hist, "best": best, "params": n_params,
                    "augment_crops": dict(stats), "fold": {
                        "held_out": held, "train": len(fit_s), "inner_val": len(val_s),
                        "held": len(test_idx), "best_epoch": best, "epochs_run": len(hist),
                        "accuracy_argmax": acc, "seconds": round(time.monotonic() - t0, 1)}}
            store.save(held, test_idx, probs, info)
            del model, vx, vy, x_held
            release()  # libera Keras/TF entre pliegues (memoria)
            log(f"{tag} pliegue sin {held}: exactitud {acc:.3f} ({len(test_idx)}), mejor época "
                f"{best}, {info['fold']['seconds']} s, recortes aumentados fuera de contexto "
                f"{stats.get('clipped', 0)}/{stats.get('crops', 0)}")
        histories[f"sin_{held}"] = info["history"]
        folds.append(dict(info["fold"], best=info["best"], params=info["params"],
                          augment_crops=info.get("augment_crops", {})))
    return {"key": key, "store": str(store.dir), "seed": seed, "oof": oof, "folds": folds,
            "histories": histories, "resumed": resumed, "params": folds[0]["params"]}


# ---------------------------------------------------------------------------
# Resumen de una variante (fuera de pliegue)
# ---------------------------------------------------------------------------


def summarize(variant, samples, oof, members) -> dict:
    y = np.asarray([s.y for s in samples])
    by_session = M.breakdown([s.group for s in samples], y, oof, 0.0, 0.0)
    sel = M.select_thresholds(y, oof)
    c, m = sel["confidence"], sel["margin"]
    min_crop = M.select_min_crop(y, oof, [s.crop_px for s in samples], c, m)
    cons = M.simulate_consensus([s.group for s in samples],
                                [s.captured_utc or s.original for s in samples],
                                y, oof, c, m, *CONSENSUS)
    params = members[0]["params"]
    clipped = sum(f["augment_crops"].get("clipped", 0) for mb in members for f in mb["folds"])
    crops = sum(f["augment_crops"].get("crops", 0) for mb in members for f in mb["folds"])
    return {
        "variant": variant.name,
        "description": variant.description,
        "spec": variant.spec.to_jsonable(),
        "augment": variant.augment,
        "seeds": list(variant.seeds),
        "nets": len(members),
        "params_per_net": params,
        "params": params * len(members),
        "macro_accuracy": macro_accuracy(by_session),
        "pooled_accuracy": float(np.mean(np.argmax(oof, 1) == y)),
        "by_session": by_session,
        "argmax": M.evaluate(y, oof, 0.0, 0.0),
        "thresholds_selection": sel,
        "at_thresholds": M.evaluate(y, oof, c, m),
        "by_brightness": M.breakdown([brightness_bin(s.brightness) for s in samples], y, oof, c, m),
        "by_crop_px": M.breakdown([M.crop_bin(s.crop_px) for s in samples], y, oof, c, m),
        "by_box_source": M.breakdown([s.box_source for s in samples], y, oof, c, m),
        "min_crop_selection": min_crop,
        "consensus_simulation": cons,
        "members": [{"seed": mb["seed"], "key": mb["key"][:16], "resumed": mb["resumed"],
                     "folds": mb["folds"]} for mb in members],
        "augment_crops_outside_context": {"clipped": clipped, "crops": crops},
        "fold_best_epochs": [f["best"] for f in members[0]["folds"]],
    }


def run_variant(name, build, run_dir, store_root, *, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                log=print) -> dict:
    """Entrena/evalúa UNA variante (sus redes una tras otra) y escribe su resumen."""
    from training.pipeline import _write_predictions
    from training.report import plot_curves

    variant = resolve_variant(name, run_dir)
    started = time.monotonic()
    members = []
    for seed in variant.seeds:
        members.append(run_member(build, variant.spec, variant.augment, seed,
                                  store_root=store_root, max_epochs=max_epochs,
                                  patience=patience, log=log, tag=f"{name}/s{seed}"))
    if members[0]["params"] > MAX_PARAMS_PER_NET:
        raise RuntimeError(f"{name}: {members[0]['params']} parámetros > {MAX_PARAMS_PER_NET}")
    oof = np.mean([mb["oof"] for mb in members], axis=0)
    samples = build.samples
    summary = summarize(variant, samples, oof, members)
    summary["seconds"] = round(time.monotonic() - started, 1)
    out = Path(run_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    _write_predictions(out / "predicciones_fuera_de_pliegue.csv", samples, oof)
    plot_curves(members[0]["histories"], out / "curvas_perdida.png")
    (out / "resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    log(f"{name}: exactitud macro {summary['macro_accuracy']:.4f} · global "
        f"{summary['pooled_accuracy']:.4f} · {summary['params']} parámetros")
    return summary


# ---------------------------------------------------------------------------
# Exportación de la variante elegida (modelo EXPLORATORIO, no versionado)
# ---------------------------------------------------------------------------


def export_choice(name, build, run_dir, store_root, out_models, *, version, make_current=True,
                  log=print):
    """Entrena con TODAS las sesiones (mediana de las mejores épocas) y empaqueta."""
    from dataclasses import replace

    from training.augment import augment_cached_batch
    from training.model import load_trained, save_weights, train
    from training.pipeline import (_color_diagnostic, _config_fragment, _export,
                                   _inference_timing, _parity_inputs)

    variant = resolve_variant(name, run_dir)
    if variant.ensemble:
        raise NotImplementedError("Exportar un conjunto (V4) no está implementado")
    summary = load_summary(run_dir, name)
    spec = variant.spec
    samples = with_spec(build.samples, spec)
    params = augment_params(variant.augment)
    shape = (spec.size, spec.size, spec.num_channels)
    epochs = max(5, int(statistics.median(summary["fold_best_epochs"])))
    key = member_key(build, spec, variant.augment, BASE_SEED, MAX_EPOCHS, PATIENCE)
    store = FoldStore(store_root, key)
    weights_path, info_path = store.final_paths()
    if weights_path.is_file() and info_path.is_file():
        model = load_trained(weights_path, shape)
        final_info = json.loads(info_path.read_text(encoding="utf-8"))
        log("modelo final: reanudado desde disco")
    else:
        t0 = time.monotonic()

        def aug(batch, rng):
            return augment_cached_batch(batch, rng, spec, params)

        model, hist, _ = train(samples, [s.y for s in samples], seed=BASE_SEED, epochs=epochs,
                               augment_fn=aug, input_shape=shape)
        final_info = {"history": hist, "seconds": round(time.monotonic() - t0, 1)}
        save_weights(model, weights_path)
        info_path.write_text(json.dumps(final_info), encoding="utf-8")
    sel = summary["thresholds_selection"]
    min_crop = summary["min_crop_selection"]
    flags = {"exploratory": True, "final": False, "test_used": False}
    extra = {"protocol": "leave-one-session-out", "metrics_kind": "fuera_de_pliegue",
             "groups": sorted({s.group for s in samples}), "m2c_variant": name,
             "m2c_run": Path(run_dir).name, "oof_summary": summary["at_thresholds"]}
    folder = Path(out_models) / version
    if folder.exists() and not (Path(run_dir) / "eleccion.json").exists():
        shutil.rmtree(folder)  # exportación propia a medias de una corrida interrumpida
    meta, par = _export(model, build, out_models, version, flags, sel, min_crop, CONSENSUS,
                        extra, _parity_inputs(samples), BASE_SEED, make_current, log, spec=spec)
    view = replace(build, samples=samples, out_of_profile=with_spec(build.out_of_profile, spec))
    color = _color_diagnostic(model, view, sel)
    timing = _inference_timing(folder, samples)
    return {"version": version, "variant": name, "final_epochs": epochs,
            "final_seconds": final_info["seconds"], "parity": par, "inference_timing": timing,
            "metadata": meta, "config_fragment": _config_fragment(meta, CONSENSUS),
            "color_diagnostic": color}
