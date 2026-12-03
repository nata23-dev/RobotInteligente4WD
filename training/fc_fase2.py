"""CNN de FORMA y COLOR, fase 2 (M2d): evaluación honesta, modelo final y exportación.

Solo ``.venv-train``. Uso: ``scripts/train_forma_color_fase2.py`` (ver
``docs/CNN_FORMA_COLOR.md``). Reutiliza la tubería de la fase 1
(``training.forma_color``, ``fc_data``, ``fc_model``, ``fc_metrics``) sin cambiar
la arquitectura, el preprocesado, los aumentos ni las reglas de umbrales.

Etapas (en este orden; cada una deja su resultado en ``<evidencias>/``):

* **A — evaluación honesta** (``run_evaluation``): división oficial por bloques
  de M0d (``metadata/split_sessions.json``, modo ``bloques``). Entrenamiento con
  ``train``; época (parada temprana) y umbrales SOLO con ``validation``; la
  prueba reservada (``test`` = sesión 10) se evalúa una vez, con un registro en
  ``test_ledger_forma_color.jsonl`` escrito ANTES de predecirla.
* **B — modelo final de entrega** (``run_final``): misma arquitectura, semilla
  y número de épocas fijado en A; entrena con TODAS las fotos aceptadas con
  recorte (entrenamiento + validación + prueba + las del margen temporal). Sin
  datos retenidos: las métricas de A pertenecen al modelo de evaluación.
* **C — exportación** (``export_package``): ONNX de 2 salidas + NumPy (paridad
  ≤ 1e-6), ``modelo.keras``, ``pesos.weights.h5``, ``modelo.h5`` (si Keras lo
  admite), ``classes.json``, ``arquitectura.txt`` + diagrama PNG, curvas y
  copia operativa en ``models/current`` (la anterior se renombra, no se borra).
* **D — semillas extra** (``run_evaluation`` con otra semilla): misma división
  y protocolo; la prueba ya se miró con la semilla principal, así que su
  registro se marca como reutilización (solo mide variabilidad, nada se ajusta).

Datos: solo lectura del dataset (caché de recortes en ``models/_cache_recortes``).
Solo fotos ``aceptada`` de sesiones con revisión completa (``build_samples``);
ninguna ``sin_revisar`` ni ``rechazada`` entra en ningún subconjunto.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

from app.contracts import CLASS_LABELS, COLORS, SHAPES
from training import fc_data as D
from training import fc_metrics as FM
from training import forma_color as FC
from training import resources as R

SUBSETS = ("train", "validation", "test")
MARGIN = "margen"
UNASSIGNED = "sin_asignar"
PRIMARY_SEED = 42
PREREGISTERED_SEEDS = (42, 0, 1)
FEW_TRAIN_PHOTOS = 10
FINAL_LABEL = ("modelo final, sin datos retenidos; las métricas de la sección A pertenecen al "
               "modelo de evaluación, no a este")
EVAL_LABEL = ("modelo de evaluación (entrenado solo con train; época y umbrales elegidos con "
              "validation; prueba reservada evaluada una vez)")
LAB_ESTIMATOR = "lab_seg_kmeans"
PROMPT_SPLIT = ("Falta preparar la división: abre la aplicación → Dataset Studio → Preparar "
                "división (modo bloques), o ejecuta (escribe metadata/split_sessions.json): "
                "C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe -c \"from dataset.tools "
                "import split_sessions; split_sessions(r'<raíz del dataset>', seed=42, "
                "mode='bloques')\"")


class PreconditionError(RuntimeError):
    """Una precondición de la fase 2 no se cumple: no se entrena nada."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Huella del dataset (solo lectura)
# ---------------------------------------------------------------------------


def dataset_fingerprint(root) -> dict:
    """SHA-256 del CONTENIDO de todos los archivos del dataset (ruta, tamaño, sha)."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            rows.append([path.relative_to(root).as_posix(), path.stat().st_size,
                         hashlib.sha256(path.read_bytes()).hexdigest()])
    return {"files": len(rows), "bytes": sum(r[1] for r in rows),
            "sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "utc": utc_now()}


# ---------------------------------------------------------------------------
# Contexto de datos
# ---------------------------------------------------------------------------


def combo_of(shape, color) -> str:
    return "no_objetivo" if shape not in SHAPES else f"{shape} {color}"


def load_context(dataset_root, cache_root, log=print) -> dict:
    """Muestras (todas las aceptadas con recorte), división M0d y opiniones HSV."""
    root = Path(dataset_root)
    assignment, reasons = D.read_block_split(root)
    if assignment is None:
        raise PreconditionError(f"{PROMPT_SPLIT}. Motivos: {reasons}")
    split = json.loads((root / "metadata" / "split_sessions.json").read_text(encoding="utf-8-sig"))
    data = FC.prepare(root, cache_root, reserved=(), log=log)
    samples = data["all_samples"]
    if not samples:
        raise PreconditionError("Sin muestras utilizables del perfil final_nueve")
    bad = sorted({s.original for s in samples if s.review_state != "aceptada"})
    if bad:  # build_samples ya lo garantiza; se comprueba de nuevo por seguridad
        raise PreconditionError(f"Muestras no aceptadas en el entrenamiento: {bad[:5]}")
    margin = {m["original"]: m for m in split.get("excluded_margin") or []}
    subset_of = {}
    for s in samples:
        subset_of[s.original] = (assignment.get(s.original)
                                 or (MARGIN if s.original in margin else UNASSIGNED))
    digest = hashlib.sha256(json.dumps(sorted(assignment.items())).encode()).hexdigest()
    hsv = FC.hsv_opinions(root, samples)
    return {"root": root, "data": data, "build": data["build"], "samples": samples,
            "assignment": assignment, "split": split, "split_digest": digest,
            "subset_of": subset_of, "margin": margin, "hsv_current": hsv,
            "cache": data["cache"]}


def indices(ctx, subset) -> list:
    return [i for i, s in enumerate(ctx["samples"]) if ctx["subset_of"][s.original] == subset]


def composition(ctx) -> dict:
    """Fotos y recortes por combinación × subconjunto, exclusiones y sesión 11.

    Fuente de las fotos: ``items`` (asignadas) y ``excluded_margin`` de la división;
    con recorte = el localizador (``training.data.locate``) encontró la figura.
    """
    build, split = ctx["build"], ctx["split"]
    reason_of = {}
    for reason, originals in build.excluded.items():
        for original in originals:
            reason_of[original] = reason
    crops_of = Counter(s.original for s in ctx["samples"])
    photos = []
    for item in split.get("items") or []:
        photos.append((item["original"], item["session"], combo_of(item["shape"], item["color"]),
                       item["subset"]))
    for item in split.get("excluded_margin") or []:
        photos.append((item["original"], item["session"], combo_of(item["shape"], item["color"]),
                       MARGIN))
    table = defaultdict(lambda: defaultdict(Counter))
    s11 = defaultdict(Counter)
    for original, session, combo, subset in photos:
        cell = table[combo][subset]
        cell["fotos"] += 1
        if crops_of[original]:
            cell["fotos_con_recorte"] += 1
            cell["recortes"] += crops_of[original]
        else:
            reason = reason_of.get(original, "desconocido")
            key = "sin_recorte" if reason.startswith("sin_recorte") else "otra_exclusion"
            cell[key] += 1
            cell["motivo:" + reason] += 1
        if session == "sesion_11":
            s11[combo]["fotos"] += 1
            s11[combo]["con_recorte"] += int(bool(crops_of[original]))
    in_split = {p[0] for p in photos}
    outside = sorted({s.original for s in ctx["samples"]} - in_split)
    order = D.combos_order()
    out_table = {c: {k: dict(table[c][k]) for k in (*SUBSETS, MARGIN) if table[c][k]}
                 for c in order}
    few = []
    for c in order:
        n = table[c]["train"]["fotos_con_recorte"]
        if n < FEW_TRAIN_PHOTOS:
            few.append({"combinacion": c, "fotos_entrenamiento_con_recorte": int(n)})
    totals = defaultdict(Counter)
    for c in order:
        for k, v in table[c].items():
            totals[k].update(v)
    return {
        "por_combinacion_y_subconjunto": out_table,
        "totales_por_subconjunto": {k: dict(v) for k, v in totals.items()},
        "sesion_11": {c: dict(v) for c, v in s11.items()},
        "sesion_11_nota": ("Revisada por la operadora (aceptada en bloque, sin auditoría "
                           "independiente). Según la división M0d solo está en train; nunca "
                           "en la prueba reservada."),
        "combinaciones_con_pocas_fotos_de_entrenamiento": few,
        "muestras_fuera_de_la_division": outside,
        "exclusiones_del_dataset_completo": {k: len(v) for k, v in build.excluded.items()},
        "sesiones_excluidas_por_revision_incompleta": list(build.unreviewed_sessions),
        "division": {"mode": split.get("mode"), "training_ready": split.get("training_ready"),
                     "reserved_test": split.get("reserved_test"),
                     "session_subsets": split.get("session_subsets"),
                     "parameters": split.get("parameters"),
                     "corrections_digest_division": split.get("corrections_digest"),
                     "corrections_digest_actual": build.corrections_digest,
                     "split_digest": ctx["split_digest"]},
    }


# ---------------------------------------------------------------------------
# HSV: dos estimadores (el actual y lab_seg_kmeans de M8)
# ---------------------------------------------------------------------------


def lab_estimator(train_samples):
    """``lab_seg_kmeans`` calibrado SOLO con los positivos de entrenamiento."""
    from ai.color_robusto import RobustColorConfig, estimate_color, fit_calibration

    config = RobustColorConfig(space="lab", seg_mode="lab_kmeans", white_balance="none",
                               clahe_v=False)
    crops = {c: [s.crop for s in train_samples if s.label in SHAPES and s.color == c]
             for c in COLORS}
    calibration = fit_calibration(crops, seg_mode=config.seg_mode, white_balance="none",
                                  clahe_v=False, border_frac=config.border_frac)

    def opinion(samples):
        return [estimate_color(s.crop, calibration=calibration, config=config).color
                for s in samples]

    info = {"estimador": LAB_ESTIMATOR, "config": {"space": "lab", "seg_mode": "lab_kmeans",
                                                   "white_balance": "none", "clahe_v": False},
            "calibrado_con": {c: len(v) for c, v in crops.items()},
            "nota": "calibración ajustada solo con recortes positivos del subconjunto train"}
    return opinion, info


def agreement_argmax(samples, color_probs, hsv) -> dict:
    """Acuerdo CNN–HSV en TODOS los positivos, con el color argmax de la CNN.

    La tabla «a umbrales» solo cuenta los recortes cuya forma Y color se aceptan
    (pocos); esta mide la segunda opinión HSV en cada positivo. ``vetados``:
    filas que el veto por defecto bloquearía; ``vetados_con_cnn_correcta``: de
    ellas, en las que la CNN tenía el color correcto (veto que estorba).
    """
    from ai.color_check import ColorVetoPolicy, check_color

    policy = ColorVetoPolicy()
    counts = {c: Counter() for c in COLORS}
    for s, pc, h in zip(samples, color_probs, hsv):
        if s.label not in SHAPES:
            continue
        cnn = COLORS[int(np.argmax(pc))]
        check = check_color(cnn, h, policy)
        counts[cnn][check.agreement] += 1
        counts[cnn]["cnn_correcta"] += int(cnn == s.color)
        if check.vetoed:
            counts[cnn]["vetados"] += 1
            counts[cnn]["vetados_con_cnn_correcta"] += int(cnn == s.color)
    out = {}
    for color, c in counts.items():
        n = c["coincide"] + c["desacuerdo"] + c["sin_opinion_hsv"]
        out[color] = {"n": n, "cnn_correcta": FM.rate(c["cnn_correcta"], n),
                      "coincide": FM.rate(c["coincide"], n),
                      "desacuerdo": FM.rate(c["desacuerdo"], n),
                      "sin_opinion_hsv": FM.rate(c["sin_opinion_hsv"], n),
                      "vetados": int(c["vetados"]),
                      "vetados_con_cnn_correcta": int(c["vetados_con_cnn_correcta"])}
    return out


def complement_agreement(ctx, result, pred_folder) -> dict:
    """Añade ``acuerdo_argmax`` a un resultado ya guardado SIN volver a inferir la CNN.

    Usa las probabilidades de color guardadas (``predicciones_<subconjunto>.csv``
    del mismo modelo) y recalcula las dos opiniones HSV (deterministas; la del
    estimador ``lab_seg_kmeans`` con la calibración de los positivos de train).
    """
    import csv

    by_key = {(s.original, int(s.index_in_photo)): s for s in ctx["samples"]}
    train_s = [ctx["samples"][i] for i in indices(ctx, "train")]
    lab_opinion, _ = lab_estimator(train_s)
    for subset in ("validation", "test"):
        path = Path(pred_folder) / f"predicciones_{subset}.csv"
        with open(path, encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        samples = [by_key[(r["original"], int(r["indice"]))] for r in rows]
        probs = np.array([[float(r[f"pc_{c}"]) for c in COLORS] for r in rows])
        current = [r["hsv"] or None for r in rows]
        section = result[subset]["hsv"]
        section["actual"]["acuerdo_argmax"] = agreement_argmax(samples, probs, current)
        section[LAB_ESTIMATOR]["acuerdo_argmax"] = agreement_argmax(samples, probs,
                                                                    lab_opinion(samples))
        section["acuerdo_argmax_origen"] = (
            "calculado después con las probabilidades guardadas del mismo modelo (sin nueva "
            "inferencia de la CNN ni ajuste alguno)")
    return result


def hsv_section(samples, shape_probs, color_probs, thresholds, hsv) -> dict:
    """Acuerdo CNN–HSV por color y compuesta con el veto por defecto (DEFAULT_VETO)."""
    from ai.color_check import DEFAULT_VETO, ColorVetoPolicy

    y_shape, y_color, _ = D.targets(samples)
    sp, cp = FM.compound_predictions(shape_probs, color_probs, thresholds["shape"],
                                     thresholds["color"])
    agreement, vetoed = FM.agreement_by_color(y_shape, y_color, cp, hsv, ColorVetoPolicy())
    vsp, vcp = FM.apply_veto(sp, cp, vetoed)
    opinions = Counter(h or "sin_opinion" for h in hsv)
    truth = defaultdict(Counter)
    for s, h in zip(samples, hsv):
        if s.label in SHAPES:
            truth[s.color][h or "sin_opinion"] += 1
    hsv_correct = sum(truth[c][c] for c in COLORS)
    positives = sum(sum(v.values()) for v in truth.values())
    return {"veto": dict(DEFAULT_VETO), "opiniones": dict(opinions),
            "hsv_frente_a_color_verdadero": {c: dict(v) for c, v in truth.items()},
            "hsv_exactitud_positivos": FM.rate(hsv_correct, positives),
            "acuerdo_por_color": agreement,
            "acuerdo_argmax": agreement_argmax(samples, color_probs, hsv),
            "compuesta_con_veto": {"counts": FM.compound_counts(y_shape, y_color, vsp, vcp),
                                   "per_combo": FM.per_combo(y_shape, y_color, vsp, vcp)}}


# ---------------------------------------------------------------------------
# Exactitudes con intervalo
# ---------------------------------------------------------------------------


def accuracies(samples, shape_probs, color_probs) -> dict:
    """Exactitud argmax de forma (todas), color (positivos) y compuesta (todas), con Wilson."""
    y_shape, y_color, mask = D.targets(samples)
    ps, pc = np.argmax(shape_probs, 1), np.argmax(color_probs, 1)
    positive = mask > 0
    shape_ok = ps == y_shape
    color_ok = pc == y_color
    compound_ok = np.where(positive, shape_ok & color_ok, shape_ok)
    by_color = {}
    for i, c in enumerate(COLORS):
        rows = positive & (y_color == i)
        by_color[c] = {"forma": FM.rate(int(shape_ok[rows].sum()), int(rows.sum())),
                       "color": FM.rate(int(color_ok[rows].sum()), int(rows.sum())),
                       "compuesta": FM.rate(int(compound_ok[rows].sum()), int(rows.sum()))}
    return {"forma": FM.rate(int(shape_ok.sum()), len(samples)),
            "color_positivos": FM.rate(int(color_ok[positive].sum()), int(positive.sum())),
            "compuesta": FM.rate(int(compound_ok.sum()), len(samples)),
            "por_color_verdadero": by_color,
            "definicion": ("argmax sin rechazo; compuesta = forma y color correctos en positivos, "
                           "forma (no_objetivo) correcta en negativos")}


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------


def make_monitor(sets: dict):
    """Exactitud argmax de forma y color (positivos) por época, sin aumentos.

    Solo predice (modo inferencia): no cambia pesos ni estadísticos de BN.
    """
    from training.fc_model import predict_fc

    arrays = {}
    for name, samples in sets.items():
        if samples:
            y_shape, y_color, mask = D.targets(samples)
            arrays[name] = (FC._x(samples), y_shape, y_color, mask > 0)

    def monitor(model):
        row = {}
        for name, (x, ys, yc, pos) in arrays.items():
            ps, pc = predict_fc(model, x)
            row[f"acc_forma_{name}"] = float(np.mean(ps.argmax(1) == ys))
            row[f"acc_color_{name}"] = (float(np.mean(pc[pos].argmax(1) == yc[pos]))
                                        if pos.any() else None)
        return row
    return monitor


def train(samples, val_samples, seed, epochs, *, patience=FC.PATIENCE, color_weight=1.0,
          monitor_sets=None, log=print, tag=""):
    from training.fc_model import train_fc

    stats = {}
    started = time.monotonic()
    model, history, best, weights = train_fc(
        samples, seed=seed, epochs=epochs, augment_fn=FC._augmenter(stats),
        val_samples=val_samples, patience=patience, color_weight=color_weight,
        input_shape=(FC.FC_SPEC.size, FC.FC_SPEC.size, FC.FC_SPEC.num_channels),
        guard=R.guard(), monitor=make_monitor(monitor_sets or {}), log=log)
    seconds = round(time.monotonic() - started, 1)
    log(f"{tag}: {len(history)} épocas, mejor {best}, {seconds} s")
    return model, {"history": history, "best_epoch": best, "epochs_run": len(history),
                   "class_weights": weights, "augment_crops": stats, "seconds": seconds}


# ---------------------------------------------------------------------------
# A / D — evaluación con la división oficial
# ---------------------------------------------------------------------------


def _ledger_entries(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def run_evaluation(ctx, seed, ledger_path, *, max_epochs=FC.MAX_EPOCHS, patience=FC.PATIENCE,
                   color_weight=1.0, reuse_reason=None, log=print) -> tuple:
    """Experimento A (o D con otra semilla). Devuelve ``(modelo, resultado, predicciones)``."""
    from training.fc_model import predict_fc

    samples = ctx["samples"]
    tr, va, te = (indices(ctx, k) for k in SUBSETS)
    if not (tr and va and te):
        raise PreconditionError(f"División sin muestras: train {len(tr)}, validation "
                                f"{len(va)}, test {len(te)}")
    train_s, val_s, test_s = ([samples[i] for i in ix] for ix in (tr, va, te))
    test_sessions = sorted({s.session for s in test_s})
    if "sesion_11" in test_sessions:
        raise PreconditionError("La sesión 11 no puede ser prueba reservada")
    previous = [e for e in _ledger_entries(ledger_path)
                if e.get("split_digest") == ctx["split_digest"]]
    if previous and reuse_reason is None:
        raise RuntimeError(f"La prueba de esta división ya se evaluó ({previous[0]['utc']}); "
                           "solo se admite como reutilización declarada (semillas extra).")
    memory = [R.check_before(f"entrenar A (semilla {seed})", log)]
    model, info = train(train_s, val_s, seed, max_epochs, patience=patience,
                        color_weight=color_weight,
                        monitor_sets={"train": train_s, "val": val_s}, log=log,
                        tag=f"A semilla {seed}")
    lab_opinion, lab_info = lab_estimator(train_s)
    hsv_cur = ctx["hsv_current"]
    val_hsv = [hsv_cur[i] for i in va]
    test_hsv = [hsv_cur[i] for i in te]
    val_ps, val_pc = predict_fc(model, FC._x(val_s))
    val_ev = FC.evaluate(val_s, val_ps, val_pc, val_hsv)  # umbrales SOLO con validación
    val_ev["accuracies"] = accuracies(val_s, val_ps, val_pc)
    val_ev["hsv"] = {"actual": hsv_section(val_s, val_ps, val_pc, val_ev["thresholds"], val_hsv),
                     LAB_ESTIMATOR: hsv_section(val_s, val_ps, val_pc, val_ev["thresholds"],
                                                lab_opinion(val_s))}
    entry = {"split_digest": ctx["split_digest"], "version": f"A-semilla-{seed}", "seed": seed,
             "utc": utc_now(), "reuse_flag": bool(previous), "valid_as_holdout": not previous,
             "preregistered_seeds": list(PREREGISTERED_SEEDS),
             "thresholds_from_validation": val_ev["thresholds"],
             "best_epoch_from_validation": info["best_epoch"],
             "motivo": reuse_reason or "evaluación principal (primera vez)"}
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as stream:  # ANTES de mirar la prueba
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    test_ps, test_pc = predict_fc(model, FC._x(test_s))
    test_ev = FC.evaluate(test_s, test_ps, test_pc, test_hsv, thresholds=val_ev["thresholds"])
    test_ev["accuracies"] = accuracies(test_s, test_ps, test_pc)
    test_ev["hsv"] = {"actual": hsv_section(test_s, test_ps, test_pc, val_ev["thresholds"],
                                            test_hsv),
                      LAB_ESTIMATOR: hsv_section(test_s, test_ps, test_pc, val_ev["thresholds"],
                                                 lab_opinion(test_s))}
    result = {
        "etapa": "A" if not previous else "D", "seed": seed, "created_utc": utc_now(),
        "label": EVAL_LABEL, "split_digest": ctx["split_digest"],
        "test_valid_as_holdout": not previous, "reuse_reason": reuse_reason,
        "subsets": {"train": {"recortes": len(tr), "fotos": len({s.original for s in train_s})},
                    "validation": {"recortes": len(va),
                                   "fotos": len({s.original for s in val_s})},
                    "test": {"recortes": len(te), "fotos": len({s.original for s in test_s}),
                             "sesiones": test_sessions}},
        "hyper": hyperparameters(max_epochs, patience, color_weight),
        "training": {k: v for k, v in info.items() if k != "history"},
        "history": info["history"],
        "best_epoch": info["best_epoch"],
        "lab_estimator": lab_info,
        "validation": val_ev, "test": test_ev,
        "memory": memory,
    }
    predictions = {"validation": (val_s, val_ps, val_pc, val_hsv),
                   "test": (test_s, test_ps, test_pc, test_hsv)}
    return model, result, predictions


def hyperparameters(max_epochs, patience, color_weight) -> dict:
    from training import model as K
    from training.augment import FC_PARAMS
    from training.fc_model import DEFAULT_LAMBDA

    return {"optimizador": "Adam", "tasa_aprendizaje": K.LEARNING_RATE,
            "lote": K.BATCH_SIZE, "max_epocas": max_epochs, "paciencia": patience,
            "min_epocas": K.MIN_EPOCHS, "criterio_parada": "pérdida total ponderada de validación",
            "lambda_color": color_weight, "lambda_por_defecto": DEFAULT_LAMBDA,
            "filtros": list(K.FILTERS), "dropout": K.DROPOUT, "bn_momentum": K.BN_MOMENTUM,
            "bn_epsilon": K.BN_EPSILON, "aumentos": dict(FC_PARAMS),
            "preprocesado": FC.FC_SPEC.to_jsonable(),
            "pesos_de_clase": "inversos a la frecuencia por cabeza (color solo en positivos)"}


# ---------------------------------------------------------------------------
# B — modelo final de entrega (todas las fotos aceptadas)
# ---------------------------------------------------------------------------


def run_final(ctx, evaluation, *, seed=PRIMARY_SEED, color_weight=1.0, log=print) -> tuple:
    """Reentrena con TODAS las muestras durante las épocas fijadas en A (sin mirar la prueba)."""
    epochs = int(evaluation["best_epoch"])
    if evaluation["seed"] != seed:
        raise ValueError("El modelo final usa la semilla del experimento A principal")
    samples = ctx["samples"]
    memory = [R.check_before("entrenar el modelo final (B)", log)]
    model, info = train(samples, None, seed, epochs, color_weight=color_weight,
                        monitor_sets={"train": samples}, log=log, tag="B final")
    by_subset = Counter(ctx["subset_of"][s.original] for s in samples)
    result = {"etapa": "B", "seed": seed, "created_utc": utc_now(), "label": FINAL_LABEL,
              "epochs": epochs, "epochs_source": f"mejor época de validación de A (semilla {seed})",
              "thresholds": evaluation["validation"]["thresholds"],
              "thresholds_source": f"validación de A (semilla {seed}); la prueba no se miró",
              "min_crop": evaluation["validation"]["selection"]["min_crop"],
              "samples": len(samples), "originals": len({s.original for s in samples}),
              "recortes_por_subconjunto_de_origen": dict(by_subset),
              "training": {k: v for k, v in info.items() if k != "history"},
              "history": info["history"], "hyper": hyperparameters(epochs, None, color_weight),
              "memory": memory}
    return model, result


# ---------------------------------------------------------------------------
# C — exportación
# ---------------------------------------------------------------------------


def _heads(out):
    from training.fc_model import COLOR_HEAD, SHAPE_HEAD

    if isinstance(out, dict):
        return np.asarray(out[SHAPE_HEAD], np.float64), np.asarray(out[COLOR_HEAD], np.float64)
    first, second = out
    return np.asarray(first, np.float64), np.asarray(second, np.float64)


def keras_formats(model, folder, probe_x) -> dict:
    """``modelo.keras``, ``pesos.weights.h5`` y ``modelo.h5`` con su paridad de recarga."""
    import keras

    from training.fc_model import build_fc_model, predict_fc

    folder = Path(folder)
    reference = predict_fc(model, probe_x)
    out = {}

    def delta(other):
        return float(max(np.max(np.abs(reference[0] - other[0])),
                         np.max(np.abs(reference[1] - other[1]))))

    model.save(str(folder / "modelo.keras"))
    loaded = keras.models.load_model(str(folder / "modelo.keras"), compile=False)
    out["modelo.keras"] = {"max_abs_delta_recarga": delta(_heads(loaded.predict(probe_x,
                                                                                verbose=0)))}
    model.save_weights(str(folder / "pesos.weights.h5"))
    fresh = build_fc_model(input_shape=tuple(probe_x.shape[1:]))
    fresh.load_weights(str(folder / "pesos.weights.h5"))
    out["pesos.weights.h5"] = {"max_abs_delta_recarga": delta(predict_fc(fresh, probe_x)),
                               "uso": "training.fc_model.build_fc_model(...).load_weights(...)"}
    try:
        model.save(str(folder / "modelo.h5"))
        loaded_h5 = keras.models.load_model(str(folder / "modelo.h5"), compile=False)
        out["modelo.h5"] = {"max_abs_delta_recarga": delta(_heads(loaded_h5.predict(probe_x,
                                                                                    verbose=0))),
                            "formato": "HDF5 heredado de Keras (legacy)"}
    except Exception as exc:  # noqa: BLE001 - se informa, no se oculta
        (folder / "modelo.h5").unlink(missing_ok=True)
        out["modelo.h5"] = {"error": f"no admitido por esta versión de Keras: {exc}"}
    for name in ("modelo.keras", "pesos.weights.h5", "modelo.h5"):
        path = folder / name
        if path.is_file():
            out[name]["bytes"] = path.stat().st_size
            out[name]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def architecture(model, folder, title) -> dict:
    """``arquitectura.txt`` (``model.summary()`` + tabla + diagrama ASCII) y PNG."""
    from training.fc_plots import plot_architecture

    lines = []
    model.summary(print_fn=lambda text, *args, **kwargs: lines.append(str(text)),
                  line_length=110)
    layers = []
    for layer in model.layers:
        shape = getattr(layer, "output", None)
        shape = tuple(shape.shape) if shape is not None and hasattr(shape, "shape") else "?"
        layers.append((layer.name, type(layer).__name__, str(shape).replace("None", "N"),
                       int(layer.count_params())))
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    total = int(model.count_params())
    ascii_diagram = [
        "entrada 64x64x6 [R,G,B en 0-1 | luminancia normalizada por recorte | Sobel-x | Sobel-y]",
        "   |",
        "   +-- conv0 3x3 (16, sin sesgo) -> bn0 -> relu0 -> pool0 2x2   => 32x32x16",
        "   +-- conv1 3x3 (32, sin sesgo) -> bn1 -> relu1 -> pool1 2x2   => 16x16x32",
        "   +-- conv2 3x3 (64, sin sesgo) -> bn2 -> relu2 -> pool2 2x2   =>  8x8x64",
        "   +-- gap (promedio global) => 64 -> dropout 0,3",
        "          |                                   |",
        "   dense: Dense(4, softmax)          color_dense: Dense(3, softmax)",
        "   'forma' (cubo, cilindro,          'color' (rojo, verde, azul)",
        "    prisma_triangular, no_objetivo)   enmascarada (peso 0) en no_objetivo",
        "",
        "Pérdida = CE(forma) + lambda * CE(color), lambda = 1; pesos de clase por cabeza.",
    ]
    text = [title, "=" * len(title), "", "## model.summary()", "", *lines, "",
            f"Parámetros totales: {total}", f"Parámetros entrenables: {trainable}",
            f"Parámetros no entrenables (medias/varianzas móviles de BN): {total - trainable}",
            "Nota: el «Total params» de model.summary() suma además los estados del optimizador "
            "Adam (momentos), que no forman parte del modelo desplegado.",
            "Pesos preentrenados: ninguno (inicialización aleatoria con semilla).", "",
            "## Capas (nombre | tipo | forma de salida | parámetros)", ""]
    text += [f"{n:<12} | {k:<20} | {s:<22} | {p}" for n, k, s, p in layers]
    text += ["", "## Diagrama", "", *ascii_diagram, ""]
    (Path(folder) / "arquitectura.txt").write_text("\n".join(text), encoding="utf-8")
    plot_architecture(layers, Path(folder) / "arquitectura.png", title, total, trainable)
    return {"total": total, "trainable": trainable, "non_trainable": total - trainable,
            "layers": layers}


def _backup_current(out_models, log) -> str | None:
    current = Path(out_models) / "current"
    if not current.exists():
        return None
    backup = Path(out_models) / f"current_respaldo_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    current.rename(backup)  # se renombra, nunca se borra
    log(f"models/current anterior renombrado a {backup.name}")
    return str(backup)


def export_package(model, samples, out_models, version, *, kind, thresholds, min_crop, seed,
                   history, best_epoch, fingerprint, split_digest, extra_meta, make_current,
                   build=None, log=print) -> dict:
    """Paquete del modelo (C). ``kind``: ``final`` (B) o ``evaluacion`` (A)."""
    from training.fc_plots import plot_training_curves

    flags = {"exploratory": False, "final": True, "test_used": True}
    label = FINAL_LABEL if kind == "final" else EVAL_LABEL
    extra = {"modelo_tipo": ("final_sin_datos_retenidos" if kind == "final"
                             else "evaluacion_con_prueba_reservada"),
             "rotulo": label, "split_digest": split_digest,
             "dataset_fingerprint_sha256": fingerprint["sha256"], **extra_meta}
    meta, parity = FC.export_fc(model, samples, out_models, version, flags, thresholds,
                                min_crop, FC.CONSENSUS, extra, seed, False, log, build)
    folder = Path(out_models) / version
    probe = FC._x(samples[:: max(1, len(samples) // 80)][:80])
    formats = keras_formats(model, folder, probe)
    arch = architecture(model, folder, f"CNN forma+color {version}")
    plot_training_curves(history, folder / "curvas_entrenamiento.png",
                         f"{version} - curvas", marker_epoch=best_epoch)
    classes = {
        "version": version, "rotulo": label, "modelo_tipo": extra["modelo_tipo"],
        "clases_forma": list(CLASS_LABELS), "clases_color": list(COLORS),
        "entrada": {"alto": FC.FC_SPEC.size, "ancho": FC.FC_SPEC.size,
                    "canales": FC.FC_SPEC.num_channels,
                    "orden_canales": ["R", "G", "B", "luminancia_normalizada_por_recorte",
                                      "sobel_x", "sobel_y"],
                    "layout_keras": "NHWC", "layout_onnx": "NCHW"},
        "preprocesado": FC.FC_SPEC.to_jsonable(), "crop_margin": meta["crop_margin"],
        "salidas": {"keras": ["forma", "color"], "onnx": ["probs", "color_probs"]},
        "umbrales": {"forma": meta["thresholds"], "color": meta["color_thresholds"],
                     "min_crop_px": meta["min_crop_px"],
                     "origen": "elegidos con validación (experimento A, semilla 42)"},
        "consenso_recomendado": meta["consensus_recommended"],
        "veto_hsv_por_defecto": meta["color_check"]["veto_default"],
        "huella_dataset_sha256": fingerprint["sha256"], "huella_datos_entrenamiento":
            meta["data_digest"], "split_digest": split_digest, "semilla": seed,
        "fecha_utc": meta["created_utc"], "parametros": arch["total"],
        "archivos": {"onnx": "model.onnx", "numpy": "weights.npz", "keras": "modelo.keras",
                     "pesos_h5": "pesos.weights.h5",
                     "keras_h5": "modelo.h5" if (folder / "modelo.h5").is_file() else None},
    }
    (folder / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    with open(folder / "README.md", "a", encoding="utf-8") as stream:
        stream.write(f"\n**{label}.**\n\nArchivos: `model.onnx` (aplicación), `weights.npz` "
                     "(respaldo NumPy), `modelo.keras`, `pesos.weights.h5`, `modelo.h5`, "
                     "`classes.json`, `arquitectura.txt`/`arquitectura.png`, "
                     "`curvas_entrenamiento.png`. Ver `docs/CNN_FORMA_COLOR.md`.\n")
    backup = None
    if make_current:
        backup = _backup_current(out_models, log)
        shutil.copytree(folder, Path(out_models) / "current")  # copia, no enlace (Windows)
    files = {p.name: p.stat().st_size for p in sorted(folder.iterdir()) if p.is_file()}
    return {"version": version, "folder": str(folder), "meta": meta, "parity": parity,
            "keras_formats": formats, "architecture": {k: v for k, v in arch.items()
                                                      if k != "layers"},
            "files": files, "current": make_current, "current_backup": backup}


def verify_app_loads(models_dir, version=None) -> dict:
    """Carga con el cargador y el proveedor de la aplicación (configuración por defecto)."""
    from ai.cnn_classifier import CNNClassifier
    from ai.cnn_provider import load_shape_provider
    from app import autonomy_config

    folder = Path(models_dir) / (version or "current")
    clf = CNNClassifier.load(folder)
    cfg = autonomy_config.defaults()
    cfg["classifier"]["model_dir"] = str(folder)
    provider, note = load_shape_provider(cfg, Path(models_dir).parent)
    return {"folder": str(folder), "version": clf.identity.version, "has_color": clf.has_color,
            "exploratory": clf.exploratory, "backend": type(clf.backend).__name__,
            "provider": type(provider).__name__, "note": note}


# ---------------------------------------------------------------------------
# Figuras y predicciones de una evaluación
# ---------------------------------------------------------------------------


def evaluation_figures(result, folder, prefix) -> list:
    from training.fc_plots import plot_confusion, plot_training_curves

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = [plot_training_curves(result["history"], folder / f"{prefix}_curvas.png",
                                f"Experimento {result['etapa']} - semilla {result['seed']}",
                                marker_epoch=result["best_epoch"])]
    shape_cols = list(CLASS_LABELS) + ["desconocido"]
    color_cols = list(COLORS) + ["desconocido"]
    for subset in ("validation", "test"):
        report = result[subset]["report"]
        name = "prueba" if subset == "test" else "validacion"
        out.append(plot_confusion(report["shape_argmax"]["confusion"], CLASS_LABELS,
                                  shape_cols, folder / f"{prefix}_{name}_forma_argmax.png",
                                  f"Forma (argmax) - {name} - semilla {result['seed']}"))
        out.append(plot_confusion(report["shape_at_thresholds"]["confusion"], CLASS_LABELS,
                                  shape_cols, folder / f"{prefix}_{name}_forma_umbrales.png",
                                  f"Forma (a umbrales) - {name} - semilla {result['seed']}"))
        out.append(plot_confusion(report["color"]["argmax"]["confusion"], COLORS, color_cols,
                                  folder / f"{prefix}_{name}_color_argmax.png",
                                  f"Color (argmax, positivos) - {name} - semilla "
                                  f"{result['seed']}"))
        out.append(plot_confusion(report["color"]["umbrales"]["confusion"], COLORS, color_cols,
                                  folder / f"{prefix}_{name}_color_umbrales.png",
                                  f"Color (a umbrales) - {name} - semilla {result['seed']}"))
    return [str(p) for p in out]


def write_predictions(predictions, folder) -> list:
    """CSV por recorte (sin píxeles). Van a ``models/`` (ignorado): son listas por foto."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for subset, (samples, ps, pc, hsv) in predictions.items():
        path = folder / f"predicciones_{subset}.csv"
        FC.write_predictions(path, samples, ps, pc, hsv)
        paths.append(str(path))
    return paths


def environment() -> dict:
    import os

    out = {"plataforma": platform.platform(), "procesador": platform.processor(),
           "cpu_logicos": os.cpu_count(), "python": platform.python_version()}
    try:
        from training.pipeline import versions
        out["versiones"] = versions()
    except Exception as exc:  # noqa: BLE001
        out["versiones"] = f"no disponible: {exc}"
    try:
        import tensorflow as tf
        out["tf_hilos"] = {"intra": tf.config.threading.get_intra_op_parallelism_threads(),
                           "inter": tf.config.threading.get_inter_op_parallelism_threads()}
    except Exception as exc:  # noqa: BLE001
        out["tf_hilos"] = f"no disponible: {exc}"
    return out


def save_json(obj, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return path
