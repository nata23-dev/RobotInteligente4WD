"""Entrena la CNN de formas (módulo M2). Ejecutar con el intérprete de ``.venv-train``.

Ejemplos (PowerShell, desde la raíz del repositorio o del worktree):

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_cnn.py --mode exploratorio --dataset-root C:\\RobotInteligente4WD\\dataset
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_cnn.py --mode final --dataset-root C:\\RobotInteligente4WD\\dataset
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_cnn.py --modo forma_color --dataset-root C:\\RobotInteligente4WD\\dataset

``--modo forma_color`` (M2d): CNN desde cero con dos salidas (forma y color); ver
``docs/CNN.md`` §14. Reanudable: repetir el MISMO comando continúa. Código de
salida 4: corrida detenida por memoria (reanudable).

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
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Entrenamiento de la CNN de formas (M2)")
    parser.add_argument("--mode", "--modo", dest="mode",
                        choices=("exploratorio", "final", "forma_color"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--evidence-dir", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase05_M2")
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
    # M2d (solo --modo forma_color)
    parser.add_argument("--semillas", type=int, nargs="+", default=None,
                        help="forma_color: semillas (la primera es la principal)")
    parser.add_argument("--sin-exportar", action="store_true",
                        help="forma_color: solo validación cruzada, sin modelo exportado")
    parser.add_argument("--reservar-sesion", nargs="*", default=None,
                        help="forma_color: sesiones apartadas como prueba (por defecto sesion_10)")
    parser.add_argument("--lambda-color", type=float, default=1.0,
                        help="forma_color: peso (lambda) de la pérdida de color")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--current", action="store_true",
                        help="forma_color: copiar el modelo exportado a models/current")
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
    if args.mode == "forma_color" and args.evidence_dir == REPO_ROOT / "05_Evidencias" / "fase05_M2":
        args.evidence_dir = REPO_ROOT / "05_Evidencias" / "fase05d_M2"
    if args.models_dir.resolve().is_relative_to(root) or args.evidence_dir.resolve().is_relative_to(root):
        print("Las salidas no pueden ir dentro del dataset (solo lectura).", file=sys.stderr)
        return 2
    if args.mode == "forma_color":
        return _forma_color(args, root)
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


def _forma_color(args, root) -> int:
    """Modo M2d: CNN de forma y color (training/forma_color.py)."""
    from training.fc_data import DEFAULT_RESERVED_SESSIONS
    from training.forma_color import run_forma_color
    from training.resources import MemoryLimit

    try:
        result = run_forma_color(
            root, args.models_dir, args.evidence_dir, seeds=tuple(args.semillas or (args.seed,)),
            max_epochs=args.max_epochs or 80, consensus=(args.consensus_n, args.consensus_m),
            version=args.version, make_current=args.current, export=not args.sin_exportar,
            reserved=(DEFAULT_RESERVED_SESSIONS if args.reservar_sesion is None
                      else tuple(args.reservar_sesion)),
            cache_root=args.cache_dir, color_weight=args.lambda_color, ledger_path=args.ledger,
            allow_test_reuse=args.reevaluar_test_invalida)
    except MemoryLimit as exc:
        print(str(exc), file=sys.stderr)
        return 4
    ev = result["evaluation"]
    print(json.dumps({
        "modo": "forma_color", "protocolo": result["protocol"], "version": result["version"],
        "informe": str(args.evidence_dir / result["version"] / "informe.md"),
        "umbrales": ev["thresholds"], "parametros": result["params"],
        "fc_compuesta": ev["report"]["compound_at_thresholds"]["counts"]["false_confirmations"],
        "segundos": result["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
