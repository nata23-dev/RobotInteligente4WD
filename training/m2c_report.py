"""Informe comparativo de M2c (V0–V4) en Markdown + JSON (presentación pura).

Las cifras salen tal cual de los ``resumen.json`` de cada variante (predicciones
fuera de pliegue). No se redondea a favor ni se omiten avisos: los límites, lo
no probado y el sesgo optimista de elegir entre variantes con 5 sesiones se
escriben siempre.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.contracts import CLASS_LABELS
from training.report import LIMITS, confusion_table, pct, safety_table, table
from training.variants import TIE_DECIMALS, V4_MIN_GAIN

ORDER = ("V0", "V1", "V2", "V3", "V4")
BRIGHTNESS_ORDER = ("0-59", "60-99", "100-139", "140-255")
CROP_ORDER = ("0-15", "16-23", "24-31", "32-47", "48-63", "64-95", "≥96")
BOX_ORDER = ("percepcion", "percepcion_dominante", "hsv_ampliado")

NOT_TESTED = (
    "Figuras azules y verdes: solo hay rojo en el perfil `inicial_rojo`; la independencia "
    "del color sigue sin demostrar.",
    "Otras arquitecturas, tamaños de entrada (p. ej. 96 px), tasas de aprendizaje, "
    "épocas o regularización: fuera del pre-registro (solo cambian entrada y aumentos).",
    "Ecualización local (CLAHE), relleno replicado en lugar de negro, márgenes de recorte "
    "distintos de 0,12 y cajas del detector en vivo para las sesiones 03–05 (siguen saliendo "
    "de la máscara HSV ampliada).",
    "Pesos preentrenados o redes de terceros: prohibidos por la tarea; todo se entrena desde cero.",
    "Conjuntos de más de 3 redes, destilación o calibración de probabilidades (temperatura).",
    "Clasificación en vídeo en vivo o en el robot: nada de esto es una prueba física.",
    "Conjunto de prueba independiente: no existe todavía (`split_sessions.json` sin "
    "`training_ready`); todo es validación cruzada por sesión.",
)


def _acc(v):
    return "—" if v is None else f"{100 * v:.1f} %"


def _per_class_recall(summary):
    return {k: v["recall"] for k, v in summary["argmax"]["per_class"].items()}


def variants_table(sums, sessions, not_executed=None):
    headers = (["variante", "macro (5 ses.)", "global"] + sessions +
               ["redes", "parámetros", "épocas mejores (pliegues)"])
    rows = []
    for name in ORDER:
        s = sums.get(name)
        if s is None:
            reason = (not_executed or {}).get(name)
            text = f"**no ejecutada por límite de recursos** ({reason})" if reason else "sin ejecutar"
            rows.append([name, text] + [""] * (len(headers) - 2))
            continue
        rows.append([f"**{name}**", _acc(s["macro_accuracy"]), _acc(s["pooled_accuracy"])] +
                    [_acc(s["by_session"].get(g, {}).get("accuracy_argmax")) for g in sessions] +
                    [s["nets"], s["params"], ", ".join(str(e) for e in s["fold_best_epochs"])])
    return table(headers, rows)


def class_table(sums):
    headers = ["variante"] + [f"recobrado {c}" for c in CLASS_LABELS]
    rows = [[name] + [_acc(_per_class_recall(s)[c]) for c in CLASS_LABELS]
            for name, s in ((n, sums[n]) for n in ORDER if n in sums)]
    return table(headers, rows)


def bins_table(sums, key, order):
    seen = [b for b in order if any(b in sums[n].get(key, {}) for n in sums)]
    headers = ["variante"] + [f"{b} (n={next(sums[n][key][b]['n'] for n in sums if b in sums[n].get(key, {}))})"
                              for b in seen]
    rows = [[name] + [_acc(sums[name].get(key, {}).get(b, {}).get("accuracy_argmax")) for b in seen]
            for name in ORDER if name in sums]
    return table(headers, rows)


def safety_by_variant(sums):
    headers = ["variante", "umbrales (conf · margen)", "FC", "tasa FC", "recobrado formas",
               "negativos rechazados", "consenso 3/5: confirmaciones correctas",
               "consenso: confirmaciones erróneas", "min_crop_px"]
    rows = []
    for name in ORDER:
        s = sums.get(name)
        if s is None:
            continue
        a, sel, cons = s["at_thresholds"], s["thresholds_selection"], s["consensus_simulation"]
        rows.append([name, f"{sel['confidence']:.2f} · {sel['margin']:.2f}",
                     a["false_confirmations"], pct(a["fc_rate"]), pct(a["shape_recall"]),
                     f"{a['negatives_rejected']}/{a['negatives_total']}",
                     pct(cons["track_shape_confirm_rate"]),
                     cons["states"].get("confirmada_erronea", 0),
                     s["min_crop_selection"]["min_crop_px"]])
    return table(headers, rows)


def min_crop_table(sel):
    rows = [[p["min_crop_px"], p["n_kept"], p["n_band"], pct(p["fc_rate"]), pct(p["shape_recall"]),
             pct(p["accuracy_argmax"])] for p in sel["curve"]]
    return table(["min_crop_px", "n conservadas", "n en banda", "tasa FC", "recobrado",
                  "exactitud argmax"], rows)


def render(r: dict) -> list:
    sums, choice = r["summaries"], r["choice"]
    sessions = sorted({g for s in sums.values() for g in s["by_session"]})
    chosen = choice["chosen"]
    c = sums[chosen]
    out = [f"# M2c — CNN de formas desde cero: variantes pre-registradas V0–V4 (`{r['run']}`)", "",
           f"Fecha (UTC): {r['created_utc']} · Perfil `inicial_rojo` (solo rojo) · semilla base 42", "",
           "> **Nivel de evidencia: offline con fotos reales** (predicciones fuera de pliegue, "
           "validación cruzada dejando una sesión fuera). No es una prueba física ni en vídeo "
           "en vivo. Modelo **exploratorio**, sin versionar. Sin pesos preentrenados ni redes "
           "de terceros: todas las redes se entrenaron desde cero.", "",
           "> ⚠ **Elegir entre 5 variantes con solo 5 sesiones es optimista**: la exactitud de "
           "la elegida está sesgada al alza (se elige el máximo de varias estimaciones ruidosas "
           "sobre las mismas sesiones). Además, los hiperparámetros base se ajustaron el 30/11 "
           "mirando el pliegue sin sesion_05. La cifra honesta exige una prueba independiente "
           "(modo `final`).", ""]
    out += ["## 1. Resultado y elección", "",
            "Regla fijada ANTES de ver resultados (`training/variants.py`): mayor exactitud "
            "argmax **media macro** sobre las 5 sesiones excluidas; empate (iguales a "
            f"{TIE_DECIMALS - 2} decimal en puntos) ⇒ menos parámetros. V3 parte de la mejor entre "
            f"V1 y V2 con la misma regla. V4 solo se adopta si supera a V3 en ≥ "
            f"{100 * V4_MIN_GAIN:.0f} puntos, es la mejor y es empaquetable sin cambiar contratos "
            "v1 ni la validación de modelo de la aplicación.", "",
            variants_table(sums, sessions, r.get("not_executed")), "",
            f"* V3 parte de **{r['v3_base']}**.",
            f"* Mejor entre V0–V3: **{choice['best_v0_v3']}**. V4: {choice['v4_reason']}.",
            f"* **Elegida: {chosen}** ({c['description']}).", ""]
    base = r.get("base_reference")
    if base:
        v0 = sums.get("V0")
        out += ["### 1.1 Control V0 frente a la corrida base", "",
                table(["", "base (M2, 30/11)", "V0 (esta corrida)"],
                      [["exactitud global", _acc(base["pooled_accuracy"]),
                        _acc(v0["pooled_accuracy"] if v0 else None)],
                       ["exactitud macro", _acc(base["macro_accuracy"]),
                        _acc(v0["macro_accuracy"] if v0 else None)],
                       ["mismas muestras (data_digest)", base["data_digest"][:12] + "…",
                        r["data_digest"][:12] + "… " + ("✔ iguales" if base["data_digest"] ==
                                                         r["data_digest"] else "✘ DISTINTAS")]]),
                "", r.get("v0_note", ""), ""]
    seed_rows = []
    for name in ORDER:
        s = sums.get(name)
        if s is None or len(s.get("members", [])) < 2:
            continue
        for mb in s["members"]:
            accs = [f["accuracy_argmax"] for f in mb["folds"]]
            seed_rows.append([f"{name} semilla {mb['seed']}", _acc(sum(accs) / len(accs))] +
                             [_acc(a) for a in accs])
    if seed_rows:
        macros = [float(r[1].rstrip(" %")) for r in seed_rows]
        out += ["### 1.2 Variabilidad por semilla (información; NO cambia la selección)", "",
                table(["red", "macro"] + [f"sin {g}" for g in sessions], seed_rows), "",
                f"La MISMA configuración varía entre {min(macros):.1f} % y {max(macros):.1f} % de "
                "exactitud macro solo por la semilla. V0–V2 se midieron con una sola semilla, así "
                "que las diferencias entre variantes de unos pocos puntos están dentro de este "
                "ruido: la elección por la regla es la pre-registrada, pero su ventaja no está "
                "demostrada.", ""]
    out += ["## 2. Por clase (argmax, fuera de pliegue)", "", class_table(sums), "",
            "## 3. Por brillo medio del recorte y por tamaño (exactitud argmax)", "",
            bins_table(sums, "by_brightness", BRIGHTNESS_ORDER), "",
            bins_table(sums, "by_crop_px", CROP_ORDER), "",
            "**Por origen de la caja** (`percepcion` = detector de la aplicación, sesiones "
            "01–02; `hsv_ampliado` = máscara ampliada solo para entrenar, sesiones 03–05). "
            "Solo la columna `percepcion` se parece a lo que verá la aplicación en vivo hoy.", "",
            bins_table(sums, "by_box_source", BOX_ORDER), "",
            "## 4. Seguridad por variante (umbrales elegidos por la regla de M2 en las "
            "predicciones fuera de pliegue de CADA variante)", "",
            "Regla de umbrales (`training/metrics.py`, sin cambios): máximo recobrado de formas "
            "con tasa de FC ≤ 2 %; empates ⇒ umbrales más altos. FC = forma equivocada aceptada "
            "+ negativo aceptado como forma.", "", safety_by_variant(sums), "",
            f"## 5. Variante elegida ({chosen}) en detalle", "",
            "**Matriz de confusión argmax**", "", confusion_table(c["argmax"]), "",
            f"**Con umbrales de la regla** (confianza {c['thresholds_selection']['confidence']:.2f}, "
            f"margen {c['thresholds_selection']['margin']:.2f})", "",
            confusion_table(c["at_thresholds"]), "", safety_table(c["at_thresholds"]), "",
            table(["clase", "soporte", "precisión", "recobrado"],
                  [[k, v["support"], pct(v["precision"]), pct(v["recall"])]
                   for k, v in c["at_thresholds"]["per_class"].items()]), "",
            f"Recobrado de formas: {pct(c['argmax']['shape_recall'])} (argmax) → "
            f"{pct(c['at_thresholds']['shape_recall'])} (con umbrales); FC: "
            f"{c['argmax']['false_confirmations']} → {c['at_thresholds']['false_confirmations']}.", ""]
    cons = c["consensus_simulation"]
    out += [f"**Consenso 3/5 simulado**: {cons['windows']} ventanas; estados {cons['states']}; "
            f"tasa de confirmación errónea por ventana {pct(cons['track_fc_rate'])}; confirmación "
            f"correcta de formas {pct(cons['track_shape_confirm_rate'])}. {cons['nota']}; las "
            "fotos son tomas distintas, no fotogramas de vídeo.", ""]
    mc = c["min_crop_selection"]
    out += ["**Curva de `min_crop_px`**", "",
            f"Criterio explícito: el menor corte candidato cuyo conjunto conservado (crop_px ≥ "
            f"corte) tenga tasa de FC ≤ 2 % con los umbrales elegidos, sin bajar del percentil 5 "
            f"observado (p5 = {mc['observed_p5']:.1f} px ⇒ suelo {mc['floor_no_extrapolation']} px; "
            f"no se extrapola a tamaños sin datos). Resultado: **{mc['min_crop_px']} px** "
            f"({mc['reason']}).", "", min_crop_table(mc), ""]
    exp = r.get("export")
    if exp:
        meta = exp["metadata"]
        t = exp["inference_timing"]
        out += ["## 6. Modelo exportado (exploratorio, no versionado)", "",
                f"* Versión `{exp['version']}` en `models/` del worktree (ignorado por git) y copia "
                "`models/current/` del worktree. Entrenado con TODAS las sesiones durante la "
                f"mediana de las mejores épocas ({exp['final_epochs']}), "
                f"{exp['final_seconds']} s.",
                f"* Preprocesado `{meta['preprocessing']['preprocessing_id']}` "
                f"({meta['preprocessing']}); entrada {meta['input_shape']}.",
                f"* Parámetros: {meta['architecture']['params']} (límite 100 000).",
                f"* Artefacto desplegado `{meta['artifact']['file']}`; paridad Keras ↔ aplicación "
                f"({exp['parity']['n_crops']} recortes reales): ONNX máx |Δp| "
                f"{exp['parity']['onnx']['max_abs_delta']:.2e}, NumPy "
                f"{exp['parity']['npz']['max_abs_delta']:.2e} (tolerancia 1e-3).",
                f"* Validado con `CNNClassifier.load` (el cargador de la aplicación).",
                f"* **Tiempo de inferencia** en la aplicación (`classify`, incluye preprocesado; "
                f"{t['n']} recortes, backend {t['backend']}): mediana {t['median_ms']} ms, p95 "
                f"{t['p95_ms']} ms, máx {t['max_ms']} ms.",
                f"* Diagnóstico de color (no es criterio): {exp['color_diagnostic']['text']}", "",
                "Fragmento propuesto para `autonomy.local.json → classifier` (no se escribe "
                "automáticamente; el usuario debe copiarlo y confirmarlo):", "", "```json",
                json.dumps(exp["config_fragment"], ensure_ascii=False, indent=2), "```", ""]
    else:
        out += ["## 6. Modelo exportado", "", "No se exportó modelo en esta corrida.", ""]
    out += ["## 7. Datos y caché", "",
            f"* Muestras: {r['n_samples']} recortes de {r['n_originals']} originales aceptados, 5 "
            f"sesiones; `data_digest` `{r['data_digest'][:16]}…`; `corrections_digest` "
            f"`{str(r['corrections_digest'])[:16]}…`.",
            f"* Caché de recortes: `{r['cache']['cache']}` (huella `{r['cache']['fingerprint'][:16]}…`), "
            "contexto con margen 0,30. El dataset se leyó en solo lectura.",
            "* Recortes aumentados que necesitaron salir del contexto guardado (se recortan al "
            "contexto): " + ", ".join(
                f"{n} {s['augment_crops_outside_context']['clipped']}/"
                f"{s['augment_crops_outside_context']['crops']}" for n, s in sums.items()) + ".", ""]
    out += ["## 8. Qué NO se probó", ""] + [f"- {x}" for x in NOT_TESTED] + [""]
    out += ["## 9. Límites declarados", ""] + [f"- {x}" for x in LIMITS] + [
        "- Las sesiones 03–05 usan cajas de la máscara HSV ampliada (no las del detector en vivo): "
        "cualquier mejora en ellas no se traslada a la aplicación hasta calibrar el HSV rojo.", ""]
    out += ["## 10. Niveles de evidencia", "",
            "- **Implementado y probado con fixtures sintéticos**: modos de preprocesado, paridad "
            "entrenamiento ↔ aplicación, caché, aumentos desde la caché, ejecutor reanudable, "
            "carga en la aplicación de modelos con el nuevo preprocesado.",
            "- **Offline con fotos reales**: todas las cifras de este informe.",
            "- **Pendiente**: prueba independiente (modo final), vídeo en vivo, robot, azul/verde, "
            "calibración HSV rojo con el montaje definitivo.", ""]
    return out


def write(result: dict, folder) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "informe.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                    default=str), encoding="utf-8")
    path = folder / "informe.md"
    path.write_text("\n".join(render(result)) + "\n", encoding="utf-8")
    return path
