"""Informe Markdown + JSON y curvas PNG de una corrida (lógica de presentación pura).

Nada se redondea hacia arriba ni se omite: las cifras salen tal cual de
``training.metrics`` (con 3–4 decimales) y los límites declarados se escriben
siempre, también cuando las métricas parecen buenas.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.contracts import CLASS_LABELS

LIMITS = (
    "Solo se entrenó y evaluó con figuras ROJAS: la independencia del color NO está "
    "demostrada (la entrada en grises la favorece, pero no se probó con azul/verde salvo "
    "el diagnóstico cualitativo indicado).",
    "Una única superficie de fondo/iluminación por sesión y un solo entorno (la casa del "
    "usuario): la generalización a otros entornos NO está demostrada.",
    "No se comparó entrada RGB + aumentos de tono frente a grises: con datos de un solo "
    "color la comparación no es informativa; queda pendiente del perfil final_nueve.",
    "Nada de esto es una prueba física: no hay clasificación en el robot real ni en video "
    "en vivo; las tasas a nivel de track son una simulación sobre fotos sueltas.",
)


def fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value):
    return "—" if value is None else f"{100 * value:.2f} %"


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def confusion_table(evaluation) -> str:
    labels = evaluation["confusion_labels"]
    rows = [[f"**{CLASS_LABELS[i]}**"] + list(row) for i, row in enumerate(evaluation["confusion"])]
    return table(["verdad \\ predicción"] + labels, rows)


def safety_table(s) -> str:
    rows = [
        ["Muestras", s["total"]],
        ["Falsas confirmaciones (FC)", s["false_confirmations"]],
        ["· forma equivocada aceptada", s["wrong_shape_accepted"]],
        ["· negativo aceptado como forma", s["negative_accepted_as_shape"]],
        ["Tasa de FC (FC / muestras)", pct(s["fc_rate"])],
        ["FC / formas aceptadas", pct(s["fc_per_accepted_shape"])],
        ["Recobrado de formas (aceptadas correctas / formas)", pct(s["shape_recall"])],
        ["Negativos rechazados como no_objetivo", f"{s['negatives_rejected']} / {s['negatives_total']}"],
        ["Desconocido (no aceptadas)", s["unknown"]],
    ]
    return table(["Métrica", "Valor"], rows)


def breakdown_table(data, title) -> str:
    rows = [[k, v["n"], pct(v["accuracy_argmax"]), v["false_confirmations"], pct(v["fc_rate"]),
             pct(v["shape_recall"]), v["unknown"]] for k, v in data.items()]
    return f"**{title}**\n\n" + table(
        ["grupo", "n", "exactitud argmax", "FC", "tasa FC", "recobrado formas", "desconocido"], rows)


def counts_table(by_class_session) -> str:
    sessions = sorted({s for v in by_class_session.values() for s in v})
    rows = []
    for label in CLASS_LABELS:
        counts = by_class_session.get(label, {})
        rows.append([label] + [counts.get(s, 0) for s in sessions] + [sum(counts.values())])
    return table(["clase"] + sessions + ["total"], rows)


def plot_curves(histories: dict, path) -> None:
    """Curvas de pérdida (entrenamiento y validación) por pliegue en un PNG."""
    width, height, pad = 900, 420, 50
    image = np.full((height, width, 3), 255, np.uint8)
    series = []
    for name, history in histories.items():
        for key in ("loss", "val_loss"):
            values = [h[key] for h in history if key in h]
            if values:
                series.append((f"{name}:{key}", values))
    if not series:
        return
    top = max(max(v) for _, v in series) or 1.0
    longest = max(len(v) for _, v in series)
    colors = [(200, 80, 40), (40, 140, 40), (40, 40, 200), (160, 40, 160), (0, 150, 170),
              (120, 120, 0), (90, 90, 90)]
    cv2.rectangle(image, (pad, pad // 2), (width - pad, height - pad), (0, 0, 0), 1)
    for i, (name, values) in enumerate(series):
        color = colors[(i // 2) % len(colors)]
        pts = np.array([
            [pad + int((width - 2 * pad) * j / max(1, longest - 1)),
             height - pad - int((height - 1.5 * pad) * v / top)]
            for j, v in enumerate(values)], np.int32)
        thickness = 1 if name.endswith("val_loss") else 2
        cv2.polylines(image, [pts], False, color, thickness, cv2.LINE_AA)
    cv2.putText(image, "perdida por epoca (grueso: entrenamiento; fino: validacion interna)",
                (pad, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(image, f"max {top:.2f}", (5, pad), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(image, f"{longest} epocas", (width - pad - 60, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.imwrite(str(path), image)


def write_report(result: dict, folder) -> Path:
    """Escribe ``informe.md`` e ``informe.json`` en ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "informe.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines = render(result)
    path = folder / "informe.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def hsv_mismatch_note(data: dict) -> list:
    """Hallazgo HSV: recortes obtenidos con la máscara roja ampliada (solo entrenamiento)."""
    by_source = data.get("by_box_source") or {}
    wide = by_source.get("hsv_ampliado", 0)
    if not wide:
        return []
    total = sum(by_source.values()) or 1
    return [
        "### 1.1 Hallazgo HSV: desajuste con la aplicación en vivo", "",
        f"**{wide} de {total} recortes ({100 * wide / total:.0f} %)** salieron con una máscara "
        "de rojo **ampliada** (tono 0–12 y 140–179, S y V ≥ 50), no con el detector de la "
        "aplicación. Bajo la luz azulada de las sesiones 03–05 el rojo de las figuras aparece "
        "con **tono ≈ 150–165**, fuera del HSV rojo por defecto (170–179 / 0–10): el detector "
        "en vivo **no encuentra** esas figuras.", "",
        "La máscara ampliada se usa **solo para construir el dataset de entrenamiento**; la "
        "visión de la aplicación no cambia. Por tanto existe un **desajuste entrenamiento ↔ "
        "aplicación en vivo**: en esa iluminación la CNN no recibirá recortes (y los recortes "
        "de esas cajas pueden diferir de los del detector real) **hasta que el usuario calibre "
        "el HSV rojo** con el montaje definitivo (pendiente físico). Las métricas se desglosan "
        "por origen de la caja en §3.", "",
    ]


def render(r: dict) -> list:
    mode = r["mode"]
    meta = r["model"]
    data = r["data"]
    ev = r["evaluation"]
    lines = [
        f"# Informe CNN de formas — modo `{mode}` — `{meta['version']}`",
        "",
        f"Fecha (UTC): {r['created_utc']} · Perfil: `{data['profile']}` · Semilla: {r['seed']}",
        "",
    ]
    if mode == "exploratorio":
        lines += [
            "> **MODELO EXPLORATORIO.** Sirve para demostrar la CNN en sombra/simulación; "
            "**no** es una estimación definitiva de exactitud. Métricas = predicciones "
            "**fuera de pliegue** con validación cruzada dejando una sesión fuera "
            "(sin conjunto de prueba). `exploratory: true`, `final: false`, `test_used: false`.",
            "",
        ]
    else:
        lines += [
            "> **MODELO FINAL.** Umbrales elegidos en validación; el conjunto de prueba se "
            f"evaluó una vez. Reutilización de prueba: **{r.get('test_reused', False)}**.",
            "",
        ]
    for warning in r.get("warnings", []):
        lines.append(f"- ⚠ {warning}")
    if r.get("warnings"):
        lines.append("")
    lines += ["## 1. Datos (lectura del dataset, sin escribir)", "",
              f"Raíz: `{data['root']}` · `corrections_digest`: `{data['corrections_digest']}`",
              "", counts_table(data["by_class_session"]), "",
              f"Muestras: {data['samples']} (de {data['originals']} originales). "
              f"Origen de la caja: {data['by_box_source']}. Estados de revisión: "
              f"{data['review_states']}. Marcas: {data['flags']}.", "",
              f"Excluidos (originales): {data['excluded']}. Fuera de perfil (azul/verde): "
              f"{data['out_of_profile_originals']} originales, {data['out_of_profile_crops']} "
              "con recorte utilizable para el diagnóstico; no entran al entrenamiento ni se borran.",
              "", f"Grupos independientes (sesiones unidas por duplicados exactos): "
              f"{data['groups']} · duplicados exactos: {data['duplicates_exact']}",
              f"Margen de recorte usado: {data['crop_margin_values']}", ""]
    lines += hsv_mismatch_note(data)
    lines += ["## 2. Protocolo", "", r["protocol"], ""]
    lines += ["## 3. Resultados", ""]
    lines += [f"Conjunto evaluado: **{ev['name']}**", "",
              "**Sin umbrales (argmax)**", "", confusion_table(ev["argmax"]), "",
              safety_table(ev["argmax"]), "",
              f"**Con umbrales elegidos** (confianza {ev['thresholds']['confidence']}, "
              f"margen {ev['thresholds']['margin']})", "",
              confusion_table(ev["at_thresholds"]), "", safety_table(ev["at_thresholds"]), ""]
    per_class = ev["at_thresholds"]["per_class"]
    lines += [table(["clase", "soporte", "precisión", "recobrado"],
                    [[k, v["support"], pct(v["precision"]), pct(v["recall"])]
                     for k, v in per_class.items()]), ""]
    for key, title in (("by_session", "Por sesión (peor caso visible)"),
                       ("by_brightness", "Por brillo medio del recorte (gris 0–255)"),
                       ("by_crop_px", "Por crop_px (lado menor del recorte original)"),
                       ("by_box_source", "Por origen de la caja")):
        if key in ev:
            lines += [breakdown_table(ev[key], title), ""]
    sel = r["thresholds_selection"]
    lines += ["## 4. Umbrales y `min_crop_px`", "",
              f"Regla (fijada antes de ver resultados): {sel['rule']}. Objetivo de FC por "
              f"muestra ≤ {pct(sel['target_fc_rate'])}; alcanzado: **{sel['target_met']}**.", "",
              f"Elegidos: confianza **{sel['confidence']}**, margen **{sel['margin']}**. "
              f"Recobrado de formas: {pct(sel['baseline_argmax']['shape_recall'])} (argmax) → "
              f"{pct(sel['at_choice']['shape_recall'])} (con umbrales); FC: "
              f"{sel['baseline_argmax']['false_confirmations']} → "
              f"{sel['at_choice']['false_confirmations']}.", ""]
    mc = r["min_crop_selection"]
    lines += [f"`min_crop_px` recomendado: **{mc['min_crop_px']}** ({mc['reason']}; p5 observado "
              f"{fmt(mc['observed_p5'], 1)} px).", "",
              table(["min_crop_px", "n conservadas", "n en banda", "tasa FC", "recobrado",
                     "exactitud argmax"],
                    [[p["min_crop_px"], p["n_kept"], p["n_band"], pct(p["fc_rate"]),
                      pct(p["shape_recall"]), pct(p["accuracy_argmax"])] for p in mc["curve"]]),
              ""]
    cons = r.get("consensus_simulation")
    if cons:
        lines += [f"**Consenso N/M simulado** (N={cons['consensus_n']}, M={cons['consensus_m']}): "
                  f"{cons['windows']} ventanas; estados {cons['states']}; tasa de FC por track "
                  f"{pct(cons['track_fc_rate'])}; confirmación correcta de formas "
                  f"{pct(cons['track_shape_confirm_rate'])}. Nota: {cons['nota']}.", ""]
    if r.get("test_evaluation"):
        t = r["test_evaluation"]
        lines += ["## 5. Prueba (una sola vez)", "", confusion_table(t["at_thresholds"]), "",
                  safety_table(t["at_thresholds"]), ""]
    diag = r.get("color_diagnostic")
    lines += ["## 6. Diagnóstico de color (no es criterio de selección)", "",
              diag["text"] if diag else "No ejecutado.", ""]
    lines += ["## 7. Modelo, exportación y paridad", "",
              f"Arquitectura: {meta['architecture']} · parámetros: {meta['architecture']['params']}",
              f"Entrenamiento: {r['training']}",
              f"Artefacto desplegado: `{meta['artifact']['file']}` (SHA-256 `{meta['artifact']['sha256']}`); "
              f"alternativa: `{meta.get('alternate_artifact', {}).get('file')}`.",
              f"Paridad Keras ↔ aplicación ({r['parity']['n_crops']} recortes reales): "
              f"ONNX/cv2.dnn {r['parity']['onnx']} · NumPy {r['parity']['npz']}. Tolerancia "
              f"{r['parity']['tolerance']}.",
              f"Inferencia en la aplicación: {r.get('inference_timing')}",
              f"Versiones: {r['versions']}", f"Duración total: {r['elapsed_s']} s", ""]
    lines += ["## 8. Límites declarados", ""] + [f"- {x}" for x in LIMITS] + [""]
    lines += ["## 9. Fragmento propuesto para `autonomy.local.json → classifier`", "",
              "No se escribe automáticamente: el usuario debe copiarlo y confirmarlo.", "",
              "```json", json.dumps(r["config_fragment"], ensure_ascii=False, indent=2), "```"]
    return lines
