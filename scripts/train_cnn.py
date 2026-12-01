"""Entrena la CNN de formas (módulo M2). Ejecutar con el intérprete de ``.venv-train``.

Ejemplos (PowerShell, desde la raíz del repositorio o del worktree):

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_cnn.py --mode exploratorio --dataset-root C:\\RobotInteligente4WD\\dataset
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_cnn.py --mode final --dataset-root C:\\RobotInteligente4WD\\dataset

El dataset se lee en modo estrictamente de solo lectura. Se escribe en
``--models-dir`` (``models/<versión>/`` y la copia ``models/current/``) y en
``--evidence-dir`` (informe). Códigos de salida: 0 bien, 2 modo final rechazado
(datos no listos o prueba ya usada), 3 TensorFlow no disponible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento de la CNN de formas (M2)")
    parser.add_argument("--mode", choices=("exploratorio", "final"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "evidencias" / "fase05_M2")
    parser.add_argument("--ledger", type=Path, default=None,
                        help="registro de usos del conjunto de prueba (modo final)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--consensus-n", type=int, default=3)
    parser.add_argument("--consensus-m", type=int, default=5)
    parser.add_argument("--version", default=None)
    parser.add_argument("--no-current", action="store_true",
                        help="no copiar el modelo a models/current")
    parser.add_argument("--reevaluar-test-invalida", action="store_true",
                        help="permite evaluar OTRA VEZ la prueba; queda registrado y el "
                             "resultado deja de ser una estimación de prueba válida")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    try:
        from training import pipeline
    except ImportError as exc:
        print(f"TensorFlow/Keras no disponible en este intérprete ({exc}). "
              "Usa C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe "
              "(créalo con scripts\\train_env_probe.py).", file=sys.stderr)
        return 3
    try:
        import tensorflow  # noqa: F401
    except ImportError as exc:
        print(f"TensorFlow no disponible: {exc}", file=sys.stderr)
        return 3
    root = args.dataset_root.resolve()
    if args.models_dir.resolve().is_relative_to(root) or args.evidence_dir.resolve().is_relative_to(root):
        print("Las salidas no pueden ir dentro del dataset (solo lectura).", file=sys.stderr)
        return 2
    common = dict(seed=args.seed, consensus=(args.consensus_n, args.consensus_m),
                  version=args.version, make_current=not args.no_current)
    if args.max_epochs:
        common["max_epochs"] = args.max_epochs
    try:
        if args.mode == "exploratorio":
            result = pipeline.run_exploratory(root, args.models_dir, args.evidence_dir, **common)
        else:
            ledger = args.ledger or (args.evidence_dir / "test_ledger.jsonl")
            result = pipeline.run_final(root, args.models_dir, args.evidence_dir,
                                        ledger_path=ledger,
                                        allow_test_reuse=args.reevaluar_test_invalida, **common)
    except (pipeline.FinalNotReady, pipeline.TestAlreadyUsed) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    sel = result["thresholds_selection"]
    print(json.dumps({
        "modo": result["mode"],
        "version": result["model"]["version"],
        "informe": str(args.evidence_dir / result["model"]["version"] / "informe.md"),
        "umbrales": {"confianza": sel["confidence"], "margen": sel["margin"]},
        "min_crop_px": result["min_crop_selection"]["min_crop_px"],
        "falsas_confirmaciones": result["evaluation"]["at_thresholds"]["false_confirmations"],
        "avisos": result["warnings"],
        "segundos": result["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
