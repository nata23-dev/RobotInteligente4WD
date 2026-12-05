"""M2e, Etapa 4: evaluación de un modelo en UNA sesión externa (solo ``.venv``).

Una sesión «externa» es una que NO participó ni en el entrenamiento ni en la
selección del modelo (p. ej. la que capture la operadora con la luz de la
demostración). El evaluador:

* Lee el dataset en SOLO LECTURA (``training.forma_color.prepare`` → caché de
  recortes en ``models/_cache_recortes``) y toma los recortes aceptados de la
  sesión pedida; no necesita ``split_sessions.json``.
* Comprueba con ``metadata.json`` del modelo que la sesión no está en
  ``sesiones_entrenamiento`` ni en ``sesiones_seleccion``. Si está, se niega
  (salvo ``permitir_no_externa``, que rotula el informe como «NO es una prueba»).
  Si el modelo no declara esas listas (modelos anteriores a M2e), el informe dice
  que la independencia NO es verificable.
* Clasifica con el cargador y el backend de la APLICACIÓN (mismo preprocesado y
  margen de recorte que en vivo) y aplica los umbrales, ``min_crop_px`` y el
  veto de color por defecto (``lab_seg_kmeans``) del modelo.
* Informa: forma (exactitud y macro-F1 argmax, matriz), color (positivos),
  falsas confirmaciones compuestas a umbrales con IC de Wilson, recobrado,
  matrices a umbrales y n por combinación figura×color.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from app.contracts import CLASS_LABELS, COLORS, SHAPES
from training import fc_data as D
from training import fc_metrics as FM
from training import metrics as M

NOT_A_TEST = ("COMPROBACIÓN DEL EVALUADOR, NO ES UNA PRUEBA: la sesión participó en el "
              "entrenamiento o en la selección de este modelo, o ya fue consumida")


UNVERIFIABLE = ("INDEPENDENCIA NO VERIFICABLE: el modelo no declara sus sesiones de "
                "entrenamiento/selección (anterior a M2e); no presentar como prueba sin "
                "comprobarlo por otra vía")


class NotExternalError(RuntimeError):
    """La sesión pedida participó en el entrenamiento o la selección del modelo."""


def independence(meta, session) -> dict:
    train = meta.get("sesiones_entrenamiento")
    selection = meta.get("sesiones_seleccion")
    consumed = meta.get("sesiones_consumidas") or []
    if train is None and selection is None:
        return {"verificable": False, "externa": None,
                "motivo": "el modelo no declara sus sesiones de entrenamiento/selección "
                          "(anterior a M2e): independencia NO verificable"}
    used = set(train or ()) | set(selection or ()) | set(consumed)
    return {"verificable": True, "externa": session not in used,
            "motivo": (f"{session} no aparece en las sesiones de entrenamiento, selección ni "
                       "consumidas del modelo") if session not in used else
                      (f"{session} SÍ participó (entrenamiento: {session in (train or ())}, "
                       f"selección: {session in (selection or ())}, consumida: "
                       f"{session in consumed})")}


def session_samples(dataset_root, cache_root, session, log=print):
    from training.forma_color import prepare

    data = prepare(dataset_root, cache_root, reserved=(), log=log)
    build = data["build"]
    samples = [s for s in data["all_samples"] if s.session == session]
    return samples, build


def evaluate_samples(samples, model_dir, *, use_veto=True) -> dict:
    """Clasifica ``samples`` con el modelo de ``model_dir`` como lo haría la aplicación."""
    from ai.cnn_classifier import CNNClassifier
    from ai.color_check import ColorVetoPolicy, check_color, make_veto_estimator
    from ai.preprocess import classifier_input
    from training.fc_loso import crop_for

    clf = CNNClassifier.load(model_dir)
    meta = clf.metadata
    spec = clf.spec  # la misma especificación que usa la aplicación en vivo
    margin = float(meta["crop_margin"])
    crops = [crop_for(s, margin) for s in samples]
    x = np.stack([classifier_input(c, spec) for c in crops]).astype(np.float32)
    shape_probs, color_probs = clf.backend.predict_heads(x)
    if color_probs is None:
        raise ValueError("El modelo no tiene cabeza de color (no es de forma y color)")
    shape_thr = {"confidence": float(meta["thresholds"]["confidence"]),
                 "margin": float(meta["thresholds"]["margin"])}
    color_thr = {"confidence": float(meta["color_thresholds"]["confidence"]),
                 "margin": float(meta["color_thresholds"]["margin"])}
    min_crop = int(meta["min_crop_px"])
    y_shape, y_color, mask = D.targets(samples)
    small = np.array([s.crop_px < min_crop for s in samples])
    sp, cp = FM.compound_predictions(shape_probs, color_probs, shape_thr, color_thr)
    sp = np.where(small, M.UNKNOWN, sp)  # la app no clasifica recortes < min_crop_px
    cp = np.where(small, M.UNKNOWN, cp)
    veto_rows = np.zeros(len(samples), bool)
    estimator_name = None
    if use_veto:
        policy = ColorVetoPolicy()
        estimator_name = policy.estimator
        estimator = make_veto_estimator(policy.estimator)
        for i, (crop, c) in enumerate(zip(crops, cp)):
            if c == M.UNKNOWN:
                continue
            color, _, _ = estimator(crop, None, policy)
            veto_rows[i] = check_color(COLORS[int(c)], color, policy).vetoed
        sp_v, cp_v = FM.apply_veto(sp, cp, veto_rows)
    else:
        sp_v, cp_v = sp, cp
    argmax_shape = np.argmax(shape_probs, 1)
    positive = mask > 0
    from training.fc_loso import macro_f1

    counts = FM.compound_counts(y_shape, y_color, sp_v, cp_v)
    return {
        "modelo": {"carpeta": str(model_dir), "version": meta.get("version"),
                   "rotulo": meta.get("rotulo"), "umbrales_forma": shape_thr,
                   "umbrales_color": color_thr, "min_crop_px": min_crop,
                   "crop_margin": margin, "preprocessing_id": spec.preprocessing_id},
        "n": len(samples),
        "n_por_combinacion": {c: sum(1 for s in samples if D.combo(s) == c)
                              for c in D.combos_order()},
        "recortes_bajo_min_crop": int(small.sum()),
        "forma_argmax": {"exactitud": FM.rate(int(np.sum(argmax_shape == y_shape)),
                                              len(samples)),
                         "macro_f1": macro_f1(y_shape, argmax_shape),
                         "matriz": M.confusion(y_shape, argmax_shape).tolist()},
        "color_argmax_positivos": FM.rate(int(np.sum(np.argmax(color_probs, 1)[positive]
                                                     == y_color[positive])),
                                          int(positive.sum())),
        "a_umbrales": {
            "veto": {"activo": use_veto, "estimador": estimator_name,
                     "vetados": int(veto_rows.sum())},
            "compuesta": counts,
            "falsas_confirmaciones_ic95": FM.rate(counts["false_confirmations"],
                                                  counts["total"]),
            "recobrado_compuesto_ic95": FM.rate(counts["correct_compound"],
                                                counts["positives"]),
            "matriz_forma": M.confusion(y_shape, sp_v).tolist(),
            "por_combinacion": FM.per_combo(y_shape, y_color, sp_v, cp_v),
        },
    }


def markdown(report) -> str:
    """Informe corto en Markdown (sin porcentajes que no salgan de los recuentos)."""
    def pct(r):
        if r["n"] == 0 or r["p"] is None:
            return "n = 0"
        low, high = r["ic95"]
        return f"{r['k']}/{r['n']} = {100 * r['p']:.1f} % [IC95 {100 * low:.1f}–{100 * high:.1f} %]"

    ind = report["independencia"]
    m = report["resultado"]["modelo"]
    r = report["resultado"]
    lines = [f"# Evaluación en sesión externa: {report['sesion']}", ""]
    if report.get("rotulo_no_prueba"):
        lines += [f"> **{report['rotulo_no_prueba']}**", ""]
    lines += [f"- Modelo: `{m['version']}` ({m['carpeta']})",
              f"- Independencia: {ind['motivo']}",
              f"- Huella del dataset al empezar/terminar: `{report['huella_inicio']}` / "
              f"`{report['huella_fin']}` ({'idénticas' if report['huella_identica'] else 'DISTINTAS'})",
              f"- Recortes evaluados: {r['n']} (bajo `min_crop_px` = {m['min_crop_px']}: "
              f"{r['recortes_bajo_min_crop']})",
              f"- Umbrales del modelo: forma {m['umbrales_forma']}, color {m['umbrales_color']}; "
              f"veto de color: {r['a_umbrales']['veto']}", "",
              "## Forma y color (argmax, sin rechazo)", "",
              f"- Forma: {pct(r['forma_argmax']['exactitud'])}; macro-F1 "
              f"{'n/d' if r['forma_argmax']['macro_f1'] is None else round(r['forma_argmax']['macro_f1'], 3)}",
              f"- Color (positivos): {pct(r['color_argmax_positivos'])}", "",
              "Matriz de forma (filas verdad, columnas predicción):", "",
              "| | " + " | ".join(list(CLASS_LABELS) + ["desconocido"]) + " |",
              "|---" * (len(CLASS_LABELS) + 2) + "|"]
    for name, row in zip(CLASS_LABELS, r["forma_argmax"]["matriz"]):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    c = r["a_umbrales"]["compuesta"]
    lines += ["", "## A los umbrales del modelo (con veto de color)", "",
              f"- **Falsas confirmaciones compuestas: {pct(r['a_umbrales']['falsas_confirmaciones_ic95'])}** "
              f"(negativo como figura {c['fc_negative_as_figure']}, forma equivocada "
              f"{c['fc_wrong_shape']}, solo color {c['fc_only_color']})",
              f"- Recobrado compuesto: {pct(r['a_umbrales']['recobrado_compuesto_ic95'])}",
              f"- Desconocidas: {c['unknown']}; negativos rechazados: {c['negatives_rejected']}",
              "", "Matriz de forma a umbrales:", "",
              "| | " + " | ".join(list(CLASS_LABELS) + ["desconocido"]) + " |",
              "|---" * (len(CLASS_LABELS) + 2) + "|"]
    for name, row in zip(CLASS_LABELS, r["a_umbrales"]["matriz_forma"]):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## n por combinación figura×color", "", "| combinación | n | recobrado | FC |",
              "|---|---|---|---|"]
    for combo, n in r["n_por_combinacion"].items():
        pc = r["a_umbrales"]["por_combinacion"].get(combo, {})
        rec, fc = pc.get("recall"), pc.get("false_confirmations")
        lines.append(f"| {combo} | {n} | {pct(rec) if isinstance(rec, dict) else '—'} | "
                     f"{pct(fc) if isinstance(fc, dict) else '—'} |")
    lines += ["", "_n pequeños ⇒ intervalos anchos. Nada de esto es una prueba física "
                  "(sin vídeo en vivo ni robot)._", ""]
    return "\n".join(lines)


def run(dataset_root, cache_root, session, model_dir, *, permitir_no_externa=False,
        fingerprint=None, log=print) -> dict:
    from training.fc_fase2 import dataset_fingerprint

    meta = json.loads((Path(model_dir) / "metadata.json").read_text(encoding="utf-8"))
    ind = independence(meta, session)
    if ind["verificable"] and not ind["externa"] and not permitir_no_externa:
        raise NotExternalError(f"{ind['motivo']}: no es una sesión externa para este modelo")
    fingerprint = fingerprint or dataset_fingerprint
    fp_start = fingerprint(dataset_root)
    samples, build = session_samples(dataset_root, cache_root, session, log)
    if not samples:
        reason = ("sesión con revisión incompleta (revísala en Dataset Studio)"
                  if session in build.unreviewed_sessions else
                  "sin recortes aceptados de esta sesión")
        raise SystemExit(f"{session}: {reason}")
    result = evaluate_samples(samples, model_dir)
    fp_end = fingerprint(dataset_root)
    label = None
    if ind["externa"] is False:
        label = NOT_A_TEST
    elif ind["externa"] is None:
        label = UNVERIFIABLE
    return {"sesion": session, "independencia": ind, "rotulo_no_prueba": label,
            "huella_inicio": fp_start["sha256"], "huella_fin": fp_end["sha256"],
            "huella_identica": fp_start["sha256"] == fp_end["sha256"],
            "fotos": len({s.original for s in samples}),
            "excluidas_del_perfil": {k: len(v) for k, v in build.excluded.items()},
            "resultado": result}
