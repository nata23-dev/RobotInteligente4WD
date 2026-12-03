"""M2e: resumen de los experimentos LOSO y umbrales con predicciones FUERA DE MUESTRA.

Lógica pura (NumPy) sobre los almacenes de ``training.fc_loso``; se ejecuta con
``.venv``. Nada de esto mira la sesión 10.

Criterio de selección (fijado ANTES de ver los resultados LOSO):

* Métrica principal: macro-F1 de FORMA (argmax) medio entre pliegues LOSO, en la
  época ``PRIMARY_EPOCH`` (último checkpoint), promediando antes las 2 semillas de
  cada pliegue. Los pliegues de una sola clase (s09: solo negativos) no tienen
  macro-F1 y no entran en la media (se informan aparte).
* Un factor «mejora de forma convincente» si su Δ frente a ``base`` supera la
  desviación entre pliegues (la mayor de las dos). Si ninguno lo hace, se
  conserva ``base``.
* Sensibilidad (informativa, declarada antes): la misma media sin el pliegue
  ``sesion_07`` (sus recortes son mayoritariamente fondo: el localizador no
  encontró la figura; ver diagnóstico) y solo con pliegues de n ≥ 30.

Umbrales (``thresholds_from_oof``): sobre las predicciones fuera de muestra de
LOSO de la configuración elegida (todas las semillas agrupadas), con la regla de
M2d (forma: máximo recobrado con FC ≤ 2 %; color: máximo recobrado compuesto con
FC compuesta ≤ 2 %) y una variante CONSERVADORA: además, el extremo superior del
IC de Wilson al 95 % de la FC compuesta ≤ 2 % en CADA semilla. Se usa la
conservadora si es factible.
"""

from __future__ import annotations

from pathlib import Path
import statistics

import numpy as np

from app.contracts import CLASS_LABELS, COLORS
from training import fc_data as D
from training import fc_loso as L
from training import fc_metrics as FM
from training import metrics as M

PRIMARY_EPOCH = 60
SENSITIVITY_DROP = ("sesion_07",)
FC_TARGET = 0.02


def _complete(store, seeds, folds) -> list:
    return [(s, f.name) for s in seeds for f in folds if store.load(s, f.name) is None]


def _restrict(summary_rows, keep) -> dict:
    vals = [r["macro_f1_forma"] for f, r in summary_rows.items()
            if f in keep and r["macro_f1_forma"] is not None]
    return {"media": statistics.fmean(vals) if vals else None,
            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0, "pliegues": len(vals)}


def loso_summary(samples, folds, store_root, data_digest, seeds, names=None, epoch=None,
                 log=print) -> dict:
    """Tabla de todas las configuraciones con almacén (completo o parcial)."""
    names = names or list(L.CONFIGS)
    out = {"semillas": list(seeds), "pliegues": [
        {"pliegue": f.name, "sesiones": list(f.sessions), "n": len(f.test),
         "no_fiable": len(f.test) < L.SMALL_FOLD_N,
         "clases": sorted({samples[i].label for i in f.test})} for f in folds],
        "folds_digest": L.folds_digest(samples, folds), "configuraciones": {},
        "criterio": __doc__.split("Criterio de selección")[1].split("Umbrales (")[0].strip()}
    summaries = {}
    for name in names:
        cfg = L.CONFIGS[name]
        folder = Path(store_root) / f"{cfg.name}-{cfg.key[:10]}"
        if not folder.is_dir():
            continue
        store = L.LosoStore(store_root, cfg, data_digest)
        missing = _complete(store, seeds, folds)
        entry = {"config": cfg.to_jsonable(), "faltan": [f"s{s}/{f}" for s, f in missing]}
        if missing:
            done = [s for s in seeds if all((s, f.name) not in missing for f in folds)]
            entry["semillas_completas"] = done
            if not done:
                out["configuraciones"][name] = entry
                continue
            use_seeds = done
        else:
            use_seeds = list(seeds)
        entry["semillas_usadas"] = use_seeds
        entry["por_epoca"] = {}
        for e in cfg.checkpoints:
            ev = L.evaluate_store(samples, store, use_seeds, folds, e)
            keep = [f.name for f in folds if f.name not in SENSITIVITY_DROP]
            ev["sin_" + "_".join(SENSITIVITY_DROP)] = _restrict(ev["por_pliegue"], keep)
            entry["por_epoca"][e] = ev
        secs = []
        for s in use_seeds:
            for f in folds:
                secs.append(store.load(s, f.name)[2].get("seconds", 0))
        entry["segundos_por_entrenamiento"] = statistics.fmean(secs) if secs else None
        out["configuraciones"][name] = entry
        summaries[name] = entry
    primary = epoch or PRIMARY_EPOCH
    out["epoca_principal"] = primary
    base = summaries.get("base")
    if base is not None and primary in base["por_epoca"]:
        b = base["por_epoca"][primary]
        for name, entry in summaries.items():
            if name == "base" or primary not in entry["por_epoca"]:
                continue
            same_seeds = entry["semillas_usadas"] == base["semillas_usadas"]
            cmp = L.compare(b, entry["por_epoca"][primary])
            cmp["mismas_semillas_que_base"] = same_seeds
            key = "sin_" + "_".join(SENSITIVITY_DROP)
            if b[key]["media"] is not None and entry["por_epoca"][primary][key]["media"] is not None:
                cmp["delta_" + key] = entry["por_epoca"][primary][key]["media"] - b[key]["media"]
            entry["frente_a_base"] = cmp
        winners = [(e["frente_a_base"]["delta"], n) for n, e in summaries.items()
                   if "frente_a_base" in e and e["frente_a_base"]["convincente"]
                   and e["frente_a_base"]["mismas_semillas_que_base"]]
        out["convincentes"] = [n for _, n in sorted(winners, reverse=True)]
        out["eleccion"] = out["convincentes"][0] if out["convincentes"] else "base"
    return out


# ---------------------------------------------------------------------------
# Umbrales fuera de muestra
# ---------------------------------------------------------------------------


def _wilson_ok(counts) -> bool:
    _, high = FM.wilson(counts["false_confirmations"], counts["total"])
    return high is not None and high <= FC_TARGET


def conservative_thresholds(per_seed, shape_grid=None) -> dict:
    """Rejilla forma × color: máximo recobrado compuesto medio entre semillas con la FC
    compuesta de CADA semilla con extremo superior de Wilson ≤ 2 %. Empates ⇒
    umbrales más altos. ``per_seed``: ``[(y_forma, y_color, p_forma, p_color)]``."""
    best = None
    shape_grid = shape_grid or [(c, m) for c in M.CONF_GRID[::5] for m in M.MARGIN_GRID[::2]]
    color_grid = [(c, m) for c in FM.COLOR_CONF_GRID[::2] for m in FM.COLOR_MARGIN_GRID[::2]]
    for sc, sm in shape_grid:
        shape_thr = {"confidence": sc, "margin": sm}
        # Con la forma fija, el color solo puede quitar aceptaciones: se descarta pronto
        # una forma cuyo recobrado máximo ya no supera al mejor.
        for cc, cm in color_grid:
            color_thr = {"confidence": cc, "margin": cm}
            counts = []
            for ys, yc, ps, pc in per_seed:
                sp, cp = FM.compound_predictions(ps, pc, shape_thr, color_thr)
                counts.append(FM.compound_counts(ys, yc, sp, cp))
            if not all(_wilson_ok(c) for c in counts):
                continue
            recall = statistics.fmean(c["compound_recall"] or 0.0 for c in counts)
            key = (recall, sc, sm, cc, cm)
            if best is None or key > best[0]:
                best = (key, shape_thr, color_thr, counts)
    if best is None:
        return {"factible": False}
    _, shape_thr, color_thr, counts = best
    return {"factible": True, "shape": shape_thr, "color": color_thr,
            "recobrado_compuesto_medio": best[0][0], "por_semilla": counts}


def thresholds_from_oof(samples, folds, store_root, data_digest, seeds, name, epoch=None) -> dict:
    cfg = L.CONFIGS[name]
    epoch = epoch or cfg.epochs
    store = L.LosoStore(store_root, cfg, data_digest)
    oof = L.oof_matrix(samples, store, seeds, folds, epoch)
    per_seed, pooled = [], {"ys": [], "yc": [], "ps": [], "pc": [], "crop": []}
    for seed, (idx, ps, pc) in oof.items():
        sub = [samples[i] for i in idx]
        ys, yc, _ = D.targets(sub)
        per_seed.append((ys, yc, ps, pc))
        pooled["ys"].append(ys)
        pooled["yc"].append(yc)
        pooled["ps"].append(ps)
        pooled["pc"].append(pc)
        pooled["crop"] += [s.crop_px for s in sub]
    ys, yc = np.concatenate(pooled["ys"]), np.concatenate(pooled["yc"])
    ps, pc = np.concatenate(pooled["ps"]), np.concatenate(pooled["pc"])
    # Regla de M2d sobre lo agrupado.
    shape_sel = M.select_thresholds(ys, ps, target=FC_TARGET)
    shape_thr = {"confidence": shape_sel["confidence"], "margin": shape_sel["margin"]}
    color_sel = FM.select_color_thresholds(ys, yc, ps, pc, shape_thr, target=FC_TARGET)
    color_thr = {"confidence": color_sel["confidence"], "margin": color_sel["margin"]}
    m2d_rule = {"shape": shape_thr, "color": color_thr,
                "seleccion_forma": {k: v for k, v in shape_sel.items() if k != "baseline_argmax"},
                "seleccion_color": color_sel,
                "por_semilla": [_counts_at(y1, y2, p1, p2, shape_thr, color_thr)
                                for y1, y2, p1, p2 in per_seed]}
    conservative = conservative_thresholds(per_seed)
    if conservative["factible"]:
        chosen, source = conservative, "conservadora (Wilson superior ≤ 2 % en cada semilla)"
    else:
        chosen, source = m2d_rule, "regla de M2d (la conservadora no es factible)"
    chosen_thr = {"shape": chosen["shape"], "color": chosen["color"]}
    min_crop = M.select_min_crop(ys, ps, pooled["crop"], chosen_thr["shape"]["confidence"],
                                 chosen_thr["shape"]["margin"])
    detail = []
    for seed, (y1, y2, p1, p2) in zip(oof, per_seed):
        counts = _counts_at(y1, y2, p1, p2, chosen_thr["shape"], chosen_thr["color"])
        sp, cp = FM.compound_predictions(p1, p2, chosen_thr["shape"], chosen_thr["color"])
        detail.append({"semilla": seed, "compuesta": counts,
                       "fc_ic95": FM.rate(counts["false_confirmations"], counts["total"]),
                       "recobrado_ic95": FM.rate(counts["correct_compound"],
                                                 counts["positives"]),
                       "por_combinacion": FM.per_combo(y1, y2, sp, cp),
                       "forma_a_umbrales": M.evaluate(y1, p1, chosen_thr["shape"]["confidence"],
                                                      chosen_thr["shape"]["margin"])})
    return {"config": name, "epoch": epoch, "semillas": list(oof), "n_por_semilla": len(ys)
            // max(1, len(per_seed)), "regla_m2d": m2d_rule, "conservadora": conservative,
            "elegidos": chosen_thr, "origen": source, "min_crop": min_crop,
            "detalle_por_semilla": detail,
            "nota": ("predicciones FUERA DE MUESTRA de LOSO (cada recorte predicho por un "
                     "modelo que no vio su sesión); la sesión 10 no interviene")}


def _counts_at(ys, yc, ps, pc, shape_thr, color_thr) -> dict:
    sp, cp = FM.compound_predictions(ps, pc, shape_thr, color_thr)
    return FM.compound_counts(ys, yc, sp, cp)
