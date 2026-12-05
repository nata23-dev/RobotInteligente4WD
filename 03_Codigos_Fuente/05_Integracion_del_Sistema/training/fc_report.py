"""Informe de la CNN de FORMA y COLOR (M2d): ``informe.md`` + ``informe.json``.

Solo presenta lo que trae el resultado (``training.forma_color``); no calcula ni
inventa cifras. Todos los porcentajes van con su n y, donde aplica, con el
intervalo de Wilson al 95 %.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.contracts import CLASS_LABELS, COLORS

LEVEL = ("**Nivel de evidencia:** fotos reales *offline* (predicciones fuera de pliegue o "
         "prueba), **no validado físicamente** (sin vídeo en vivo ni robot).")
LEVEL_SYNTHETIC = ("**Nivel de evidencia:** datos SINTÉTICOS de prueba (figuras dibujadas). "
                   "No mide nada del robot ni del dataset real.")


def _pct(value):
    return "—" if value is None else f"{100 * value:.1f} %"


def _rate(r):
    if not r or r.get("n", 0) == 0:
        return "n = 0"
    low, high = r["ic95"]
    return f"{r['k']}/{r['n']} = {_pct(r['p'])} [{_pct(low)}–{_pct(high)}]"


def _matrix(title, labels_rows, labels_cols, matrix):
    lines = [f"**{title}** (filas: verdad; columnas: predicción)", "",
             "| | " + " | ".join(labels_cols) + " |",
             "|---|" + "---|" * len(labels_cols)]
    for name, row in zip(labels_rows, matrix):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    return lines + [""]


def _counts_block(title, c):
    return [f"**{title}**", "",
            f"- Positivos {c['positives']} · negativos {c['negatives']} · total {c['total']}",
            f"- «forma color» aceptadas: {c['accepted_compound']}; correctas "
            f"{c['correct_compound']} → recobrado compuesto {_pct(c['compound_recall'])}",
            f"- **Falsas confirmaciones compuestas: {c['false_confirmations']} "
            f"({_pct(c['fc_rate'])})** = negativo como figura {c['fc_negative_as_figure']} + forma "
            f"equivocada {c['fc_wrong_shape']} + solo color equivocado {c['fc_only_color']}",
            f"- Negativos rechazados {c['negatives_rejected']} · desconocidas {c['unknown']}", ""]


def _combo_table(per_combo):
    lines = ["| combinación | n | recobrado [IC95] | falsas confirmaciones [IC95] | "
             "aceptadas como esta | de ellas erróneas [IC95] |", "|---|---|---|---|---|---|"]
    for name, r in per_combo.items():
        lines.append(f"| {name} | {r['n']} | {_rate(r['recall'])} | "
                     f"{_rate(r['false_confirmations'])} | {r['accepted_as_this']} | "
                     f"{_rate(r['accepted_as_this_wrong'])} |")
    return lines + ["", "_Los n son pequeños (sobre todo verde y azul): los intervalos son "
                        "anchos y una diferencia de pocos puntos no es significativa._", ""]


def _evaluation(title, ev):
    r = ev["report"]
    thr = ev["thresholds"]
    lines = [f"## {title}", "",
             f"Umbrales — forma: confianza {thr['shape']['confidence']:.2f} · margen "
             f"{thr['shape']['margin']:.2f}; color: confianza {thr['color']['confidence']:.2f} · "
             f"margen {thr['color']['margin']:.2f}.", ""]
    sel = ev.get("selection")
    if sel:
        lines += [f"- Regla forma: {sel['shape']['rule']} (objetivo cumplido: "
                  f"{sel['shape']['target_met']}).",
                  f"- Regla color: {sel['color']['rule']} (objetivo cumplido: "
                  f"{sel['color']['target_met']}).",
                  f"- `min_crop_px` = {sel['min_crop']['min_crop_px']} "
                  f"({sel['min_crop']['reason']}).", ""]
    cols = list(CLASS_LABELS) + ["desconocido"]
    lines += ["### Forma", "",
              f"Exactitud argmax {_pct(r['shape_argmax']['accuracy_argmax_or_accepted'])} "
              f"(n = {r['shape_argmax']['total']}).", ""]
    lines += _matrix("Matriz de forma (argmax)", CLASS_LABELS, cols,
                     r["shape_argmax"]["confusion"])
    lines += _matrix("Matriz de forma (a umbrales)", CLASS_LABELS, cols,
                     r["shape_at_thresholds"]["confusion"])
    color = r["color"]
    ccols = list(COLORS) + ["desconocido"]
    lines += ["### Color (solo positivos)", "",
              f"n = {color['n_positives']}; exactitud argmax {_pct(color['argmax']['accuracy'])}.",
              ""]
    lines += _matrix("Matriz de color (argmax)", COLORS, ccols, color["argmax"]["confusion"])
    if "umbrales" in color:
        lines += _matrix("Matriz de color (a umbrales de color)", COLORS, ccols,
                         color["umbrales"]["confusion"])
        lines += ["| color | recobrado [IC95] | aceptado con otro color [IC95] |", "|---|---|---|"]
        for name, v in color["umbrales"]["per_color"].items():
            lines.append(f"| {name} | {_rate(v['recall'])} | {_rate(v['accepted_wrong'])} |")
        lines.append("")
    lines += ["### Compuesta («forma color»)", ""]
    lines += _counts_block("Argmax (sin rechazo)", r["compound_argmax"]["counts"])
    lines += _counts_block("A umbrales", r["compound_at_thresholds"]["counts"])
    lines += ["Por combinación (a umbrales):", ""]
    lines += _combo_table(r["compound_at_thresholds"]["per_combo"])
    if "hsv_agreement_by_color" in r:
        lines += ["### Acuerdo CNN–HSV por color (veto por defecto: rojo sí, verde/azul no)", "",
                  "| color de la CNN | aceptadas | coincide [IC95] | desacuerdo [IC95] | "
                  "HSV sin opinión [IC95] | vetadas | HSV frente al color verdadero |",
                  "|---|---|---|---|---|---|---|"]
        for name, v in r["hsv_agreement_by_color"].items():
            lines.append(f"| {name} | {v['cnn_accepted']} | {_rate(v['coincide'])} | "
                         f"{_rate(v['desacuerdo'])} | {_rate(v['sin_opinion_hsv'])} | "
                         f"{v['vetados']} | {v['hsv_vs_true_color']} |")
        lines += [""]
        lines += _counts_block("Compuesta a umbrales CON veto HSV",
                               r["compound_with_hsv_veto"]["counts"])
    cons = r.get("consensus_simulation")
    if cons:
        lines += ["### Consenso N/M simulado (votos forma+color)", "",
                  f"{cons['consensus_n']}/{cons['consensus_m']}: {cons['windows']} ventanas; "
                  f"estados {cons['states']}; tasa de confirmación errónea "
                  f"{_pct(cons['track_fc_rate'])}; confirmación correcta "
                  f"{_pct(cons['track_confirm_rate'])}. {cons['nota']}.", ""]
    return lines


def render(result: dict) -> list:
    data = result["data"]
    lines = [f"# Informe CNN de forma y color (M2d) — `{result['version']}`", "",
             LEVEL_SYNTHETIC if result.get("synthetic") else LEVEL, "",
             f"Protocolo: **{result['protocol']}**. {result['protocol_text']}", ""]
    for warning in result.get("warnings") or []:
        lines += [f"> **AVISO:** {warning}", ""]
    if result.get("split_not_used_because"):
        lines += ["`split_sessions.json` no usado: " + "; ".join(result["split_not_used_because"]),
                  ""]
    lines += ["## Datos", "",
              f"{data['samples']} recortes de {data['originals']} originales (perfil "
              f"`{data['profile']}`). Sesiones reservadas pedidas {data['reserved_requested']}; "
              f"encontradas y NO usadas: {data['reserved_found_and_untouched']}. Sesiones "
              f"excluidas por revisión incompleta: {data['sessions_excluded_unreviewed']}.", "",
              "| combinación | n |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in data["by_combo"].items()]
    lines += ["", f"Por sesión: {data['by_session']}. Origen de la caja: {data['by_box_source']}. "
                  f"Opinión HSV del recorte: {data['hsv_opinion']}. Exclusiones: "
                  f"{data['excluded']}.", ""]
    if result.get("blocks"):
        b = result["blocks"]
        lines += [f"Bloques: {b['blocks']} (tamaño objetivo {b['block_size_target']}, real "
                  f"{b['block_sizes']}), margen {b['gap_photos']} fotos; fotos por pliegue "
                  f"{b['photos_per_fold']}.", ""]
    lines += [f"Parámetros del modelo: **{result['params']}** (≤ 100 000; desde cero). "
              f"λ (peso de la pérdida de color) = {result['lambda']}.", ""]
    lines += _evaluation("Evaluación (validación)" if result["protocol"] == "bloques_m0d"
                         else "Evaluación fuera de pliegue (semilla principal "
                              f"{result['primary_seed']})", result["evaluation"])
    if result.get("test_evaluation"):
        lines += _evaluation("Prueba independiente (una sola vez)", result["test_evaluation"])
    var = result.get("seed_variability")
    if var:
        lines += ["## Variabilidad entre semillas", "",
                  "| semilla | forma argmax | color argmax | recobrado compuesto | FC compuesta |",
                  "|---|---|---|---|---|"]
        for row in var["per_seed"]:
            lines.append(f"| {row['seed']} | {_pct(row['shape_argmax_accuracy'])} | "
                         f"{_pct(row['color_argmax_accuracy'])} | {_pct(row['compound_recall'])} | "
                         f"{_pct(row['compound_fc_rate'])} |")
        lines.append("")
    if result.get("model"):
        par = result["parity"]
        lines += ["## Modelo exportado (exploratorio salvo protocolo M0d)", "",
                  f"`{result['model']['version']}` · artefacto `{result['model']['artifact']['file']}`"
                  f" · preprocesado `{result['model']['preprocessing']['preprocessing_id']}`.",
                  f"Paridad Keras ↔ aplicación en {par['n_crops']} recortes: ONNX "
                  f"{par['onnx']['max_abs_delta']:.2e}, NumPy {par['npz']['max_abs_delta']:.2e} "
                  f"(objetivo ≤ 1e-6 cumplido: {par['target_met']}).", ""]
        if result.get("inference_timing"):
            t = result["inference_timing"]
            lines += [f"Inferencia en la aplicación ({t['backend']}): mediana {t['median_ms']} ms, "
                      f"p95 {t['p95_ms']} ms (n = {t['n']}).", ""]
        lines += ["Fragmento para `autonomy.local.json → classifier` (copiar a mano; la "
                  "aplicación nunca escribe ese archivo):", "", "```json",
                  json.dumps(result.get("config_fragment"), ensure_ascii=False, indent=2), "```",
                  ""]
    lines += ["## Límites y lo que NO se probó", ""]
    lines += [f"- {text}" for text in (result.get("model") or {}).get("limits", [])]
    lines += ["- Vídeo en vivo, robot, iluminación distinta: no probados.",
              f"- Memoria: {result.get('memory')}.", f"- Duración: {result.get('elapsed_s')} s.", ""]
    return lines


def write_report(result: dict, folder) -> Path:
    from training.report import plot_curves

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "informe.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                    default=str), encoding="utf-8")
    if result.get("histories"):
        plot_curves(result["histories"], folder / "curvas_perdida.png")
    path = folder / "informe.md"
    path.write_text("\n".join(render(result)) + "\n", encoding="utf-8")
    return path
