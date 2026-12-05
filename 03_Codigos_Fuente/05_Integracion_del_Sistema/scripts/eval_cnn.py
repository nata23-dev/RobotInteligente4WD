"""Evaluación OFFLINE de un modelo exportado con la inferencia de la APLICACIÓN (sin TensorFlow).

Recorre el dataset en solo lectura (misma construcción de recortes que el
entrenamiento), clasifica con ``ai.cnn_classifier.CNNClassifier`` (ONNX/cv2.dnn o
NumPy, como en vivo) y resume las métricas de seguridad con los umbrales del
modelo (o los indicados). Es un DIAGNÓSTICO (nivel N3: fotos reales offline):

* Sobre sesiones usadas para entrenar el modelo, las cifras son optimistas
  (el modelo ya las vio) y NO son validación.
* Nunca sustituye al conjunto de prueba del modo final.

    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\eval_cnn.py --model-dir models\\current --dataset-root C:\\RobotInteligente4WD\\dataset --sessions sesion_05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluación offline de la CNN (diagnóstico)")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "04_Dataset_y_Modelo_Entrenado" / "modelo_en_uso")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--sessions", nargs="*", default=None)
    parser.add_argument("--out-of-profile", action="store_true",
                        help="evalúa solo los recortes fuera de perfil (azul/verde)")
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None, help="JSON del diagnóstico")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    import numpy as np

    from ai.cnn_classifier import CNNClassifier, ModelLoadError
    from training import metrics as M
    from training.data import build_samples, brightness_bin

    try:
        clf = CNNClassifier.load(args.model_dir, args.confidence, args.margin)
    except ModelLoadError as exc:
        print(f"Modelo no utilizable: {exc}", file=sys.stderr)
        return 2
    build = build_samples(args.dataset_root, keep_normalized=False)
    samples = build.out_of_profile if args.out_of_profile else build.samples
    if args.sessions:
        samples = [s for s in samples if s.session in set(args.sessions)]
    if not samples:
        print("Sin muestras para evaluar con esos filtros.", file=sys.stderr)
        return 2
    x = np.stack([s.x for s in samples]).astype(np.float32)
    y = np.asarray([s.y for s in samples])
    probs = clf.predict_inputs(x)
    c, m = clf.confidence_threshold, clf.margin_threshold
    trained_on = set(clf.metadata.get("groups") or [])
    overlap = sorted({s.session for s in samples} & trained_on) if trained_on else "desconocido"
    result = {
        "nivel_de_evidencia": "diagnóstico offline (N3) con la inferencia de la aplicación",
        "modelo": clf.identity.version,
        "exploratorio": clf.exploratory,
        "backend": clf.backend.name,
        "sesiones_evaluadas": sorted({s.session for s in samples}),
        "sesiones_vistas_al_entrenar": overlap,
        "advertencia": "Si el modelo vio estas sesiones al entrenar, las cifras son optimistas "
                       "y NO son validación.",
        "argmax": M.evaluate(y, probs, 0.0, 0.0),
        "con_umbrales": M.evaluate(y, probs, c, m),
        "por_sesion": M.breakdown([s.session for s in samples], y, probs, c, m),
        "por_brillo": M.breakdown([brightness_bin(s.brightness) for s in samples], y, probs, c, m),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
