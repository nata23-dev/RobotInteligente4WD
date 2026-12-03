"""Informe de la fase 2 de M2d (``INFORME_FASE2.md``) desde los JSON de las etapas.

Solo presenta lo guardado por ``scripts/train_forma_color_fase2.py``; no calcula
métricas nuevas ni redondea a favor. Cada cifra lleva su ``n`` y, donde aplica,
el intervalo de Wilson al 95 %, y su nivel de evidencia.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.contracts import COLORS
from training.fc_report import _counts_block, _evaluation, _pct, _rate

LAB = "lab_seg_kmeans"


def _load(folder, name):
    path = Path(folder) / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _composition(comp) -> list:
    lines = ["## 1. Composición real de los datos", "",
             "Fotos de la división oficial (M0d, modo `bloques`) por combinación y subconjunto. "
             "«con recorte» = el localizador `training.data.locate` (perfil HSV Original) "
             "encontró la figura; sin recorte la foto no entra en ningún conjunto. `margen` = "
             "fotos aceptadas que M0d aparta en las fronteras entre subconjuntos (solo entran "
             "en el modelo final B).", "",
             "| combinación | train fotos | train con recorte (recortes) | train sin_recorte | "
             "validation fotos | val con recorte | val sin_recorte | test fotos | "
             "test con recorte | test sin_recorte | margen fotos | margen con recorte |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for combo, cells in comp["por_combinacion_y_subconjunto"].items():
        row = [combo]
        for subset in ("train", "validation", "test"):
            c = cells.get(subset, {})
            row.append(str(c.get("fotos", 0)))
            if subset == "train":
                row.append(f"{c.get('fotos_con_recorte', 0)} ({c.get('recortes', 0)})")
            else:
                row.append(str(c.get("fotos_con_recorte", 0)))
            row.append(str(c.get("sin_recorte", 0) + c.get("otra_exclusion", 0)))
        m = cells.get("margen", {})
        row += [str(m.get("fotos", 0)), str(m.get("fotos_con_recorte", 0))]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Totales por subconjunto: `" + json.dumps(comp["totales_por_subconjunto"],
                                                            ensure_ascii=False) + "`", ""]
    few = comp["combinaciones_con_pocas_fotos_de_entrenamiento"]
    if few:
        lines += ["> **AVISO — pocas fotos de entrenamiento (< 10 con recorte):** " +
                  ", ".join(f"{f['combinacion']} ({f['fotos_entrenamiento_con_recorte']})"
                            for f in few) +
                  ". Sus resultados son muy inciertos.", ""]
    lines += ["**Sesión 11** (" + comp["sesion_11_nota"] + "): `" +
              json.dumps(comp["sesion_11"], ensure_ascii=False) + "`.", "",
              "Exclusiones en el dataset completo (fotos): `" +
              json.dumps(comp["exclusiones_del_dataset_completo"], ensure_ascii=False) + "`. "
              "Sesiones excluidas por revisión incompleta: "
              f"{comp['sesiones_excluidas_por_revision_incompleta'] or 'ninguna'}. Muestras "
              f"fuera de la división: {len(comp['muestras_fuera_de_la_division'])}.", "",
              "División: `" + json.dumps(comp["division"], ensure_ascii=False) + "`", ""]
    return lines


def _accuracy_table(title, acc) -> list:
    lines = [f"**{title}** (argmax, sin rechazo; {acc['definicion']})", "",
             "| | forma | color (positivos) | compuesta |", "|---|---|---|---|",
             f"| global | {_rate(acc['forma'])} | {_rate(acc['color_positivos'])} | "
             f"{_rate(acc['compuesta'])} |"]
    for color, v in acc["por_color_verdadero"].items():
        lines.append(f"| {color} | {_rate(v['forma'])} | {_rate(v['color'])} | "
                     f"{_rate(v['compuesta'])} |")
    return lines + [""]


def _hsv_tables(title, hsv) -> list:
    lines = [f"### {title}", "",
             "| estimador | exactitud HSV en positivos [IC95] | opiniones | "
             "FC compuesta con veto | recobrado compuesto con veto |", "|---|---|---|---|---|"]
    for name in ("actual", LAB):
        h = hsv[name]
        c = h["compuesta_con_veto"]["counts"]
        lines.append(f"| {name} | {_rate(h['hsv_exactitud_positivos'])} | {h['opiniones']} | "
                     f"{c['false_confirmations']} ({_pct(c['fc_rate'])}) | "
                     f"{_pct(c['compound_recall'])} |")
    lines += ["", "Acuerdo CNN–HSV por color de la CNN (aceptado a umbrales); veto por defecto "
                  f"`{hsv['actual']['veto']}` (sin cambiar `DEFAULT_VETO`):", "",
              "| estimador | color CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | "
              "HSV sin opinión [IC95] | vetadas |", "|---|---|---|---|---|---|---|"]
    for name in ("actual", LAB):
        for color in COLORS:
            v = hsv[name]["acuerdo_por_color"][color]
            lines.append(f"| {name} | {color} | {v['cnn_accepted']} | {_rate(v['coincide'])} | "
                         f"{_rate(v['desacuerdo'])} | {_rate(v['sin_opinion_hsv'])} | "
                         f"{v['vetados']} |")
    if all("acuerdo_argmax" in hsv[name] for name in ("actual", LAB)):
        lines += ["", "Acuerdo CNN–HSV en TODOS los positivos (color argmax de la CNN, sin "
                      "compuerta de forma)" + (f"; {hsv['acuerdo_argmax_origen']}"
                                              if hsv.get("acuerdo_argmax_origen") else "") + ":",
                  "", "| estimador | color CNN (argmax) | n | CNN correcta [IC95] | coincide "
                      "[IC95] | desacuerdo [IC95] | HSV sin opinión [IC95] | vetadas (con CNN "
                      "correcta) |", "|---|---|---|---|---|---|---|---|"]
        for name in ("actual", LAB):
            for color in COLORS:
                v = hsv[name]["acuerdo_argmax"][color]
                lines.append(f"| {name} | {color} | {v['n']} | {_rate(v['cnn_correcta'])} | "
                             f"{_rate(v['coincide'])} | {_rate(v['desacuerdo'])} | "
                             f"{_rate(v['sin_opinion_hsv'])} | {v['vetados']} "
                             f"({v['vetados_con_cnn_correcta']}) |")
    return lines + [""]


def _run_section(title, result, level) -> list:
    tr = result["training"]
    lines = [f"## {title}", "", f"**Nivel de evidencia:** {level}", "",
             f"- Rótulo: {result['label']}.",
             f"- Semilla {result['seed']}; épocas ejecutadas {tr['epochs_run']}, mejor época "
             f"(validación) **{result['best_epoch']}**; {tr['seconds']} s de entrenamiento.",
             f"- Subconjuntos: `{json.dumps(result['subsets'], ensure_ascii=False)}`.",
             f"- Pesos de clase: `{json.dumps(tr['class_weights'], ensure_ascii=False)}`.",
             f"- Prueba válida como reservada: **{result['test_valid_as_holdout']}**"
             + (f" (reutilización declarada: {result['reuse_reason']})"
                if result.get("reuse_reason") else "") + ".", ""]
    lines += _accuracy_table("Exactitudes en la PRUEBA RESERVADA", result["test"]["accuracies"])
    lines += _accuracy_table("Exactitudes en VALIDACIÓN", result["validation"]["accuracies"])
    lines += [x.replace("## ", "### ", 1) if x.startswith("## ") else
              (x.replace("### ", "#### ", 1) if x.startswith("### ") else x)
              for x in _evaluation("Prueba reservada (umbrales de validación)", result["test"])]
    lines += _hsv_tables("HSV en la prueba reservada: dos estimadores", result["test"]["hsv"])
    lines += [x.replace("## ", "### ", 1) if x.startswith("## ") else
              (x.replace("### ", "#### ", 1) if x.startswith("### ") else x)
              for x in _evaluation("Validación (donde se eligieron época y umbrales)",
                                   result["validation"])]
    lines += _hsv_tables("HSV en validación: dos estimadores", result["validation"]["hsv"])
    lines += [f"Estimador `{LAB}`: `{json.dumps(result['lab_estimator'], ensure_ascii=False)}`.",
              ""]
    return lines


def _final_section(final) -> list:
    ex = final["export"]
    lines = ["## 3. Modelo final de entrega (B) y exportación (C)", "",
             f"**{final['label']}.**", "",
             f"- Entrenado con {final['samples']} recortes de {final['originals']} fotos "
             f"aceptadas (origen: `{final['recortes_por_subconjunto_de_origen']}`), "
             f"{final['epochs']} épocas ({final['epochs_source']}), semilla {final['seed']}, "
             f"{final['training']['seconds']} s.",
             f"- Umbrales: `{json.dumps(final['thresholds'], ensure_ascii=False)}` "
             f"({final['thresholds_source']}); `min_crop_px` = "
             f"{final['min_crop']['min_crop_px']}.",
             f"- Carpeta: `{ex['folder']}`; copia operativa en `models/current`: {ex['current']}"
             + (f" (anterior renombrada a `{ex['current_backup']}`)" if ex.get("current_backup")
                else "") + ".",
             f"- Parámetros: {ex['architecture']['total']} (entrenables "
             f"{ex['architecture']['trainable']}).",
             f"- Paridad Keras ↔ aplicación en {ex['parity']['n_crops']} recortes: ONNX "
             f"{ex['parity']['onnx']['max_abs_delta']:.2e}, NumPy "
             f"{ex['parity']['npz']['max_abs_delta']:.2e} (≤ 1e-6: "
             f"{ex['parity']['target_met']}).",
             "- Recarga de formatos Keras (máx |Δp| frente al modelo entrenado): `" +
             json.dumps({k: v.get("max_abs_delta_recarga", v.get("error"))
                         for k, v in ex["keras_formats"].items()}, ensure_ascii=False) + "`.",
             "", "| archivo | bytes |", "|---|---|"]
    lines += [f"| `{name}` | {size} |" for name, size in ex["files"].items()]
    lines += ["", "Verificación de carga con el cargador y el proveedor de la aplicación: `" +
              json.dumps(final.get("verificacion_carga"), ensure_ascii=False) + "`.", ""]
    return lines


def _variability(results) -> list:
    lines = ["## 4. Semillas extra (D): variabilidad", "",
             "Misma división, mismo protocolo; cada semilla elige su época y sus umbrales con "
             "validación. La prueba ya se había mirado con la semilla 42: estas cifras miden "
             "variabilidad, no son una segunda prueba independiente.", "",
             "| semilla | mejor época | forma (prueba) | color (prueba) | compuesta (prueba) | "
             "FC compuesta a umbrales (prueba) | recobrado compuesto (prueba) | forma (val) | "
             "color (val) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        t, v = r["test"]["accuracies"], r["validation"]["accuracies"]
        c = r["test"]["report"]["compound_at_thresholds"]["counts"]
        lines.append(f"| {r['seed']} | {r['best_epoch']} | {_rate(t['forma'])} | "
                     f"{_rate(t['color_positivos'])} | {_rate(t['compuesta'])} | "
                     f"{c['false_confirmations']}/{c['total']} ({_pct(c['fc_rate'])}) | "
                     f"{_pct(c['compound_recall'])} | {_rate(v['forma'])} | "
                     f"{_rate(v['color_positivos'])} |")
    return lines + [""]


def write_report(folder) -> Path:
    folder = Path(folder)
    comp = _load(folder, "composicion.json")
    state = _load(folder, "estado_fase2.json") or {}
    main = _load(folder, state.get("A", "A_semilla42.json"))
    final = _load(folder, state.get("B", "B_final.json"))
    extra = [_load(folder, n) for n in state.get("D", [])]
    lines = ["# M2d fase 2 — CNN de forma y color: informe de entrenamiento y evaluación", "",
             "Generado por `scripts/train_forma_color_fase2.py --etapa informe` desde los JSON "
             "de esta carpeta. Nada de este informe es una prueba física (sin vídeo en vivo ni "
             "robot).", ""]
    if comp:
        lines += _composition(comp)
    if main:
        lines += _run_section("2. Experimento A — evaluación honesta (semilla "
                              f"{main['seed']})", main,
                              "medido sobre la prueba reservada (sesión 10, evaluada una vez) y "
                              "sobre validación (misma luz que entrenamiento: optimista)")
        lines += _counts_block("Compuesta en la prueba, a umbrales de validación",
                               main["test"]["report"]["compound_at_thresholds"]["counts"])
    if final:
        lines += _final_section(final)
    if [r for r in extra if r]:
        all_runs = ([main] if main else []) + [r for r in extra if r]
        lines += _variability(all_runs)
        for r in extra:
            if r:
                lines += _run_section(f"Anexo D — semilla {r['seed']}", r,
                                      "variabilidad; prueba reutilizada (declarado)")
    path = folder / "INFORME_FASE2.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
