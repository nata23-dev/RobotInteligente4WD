"""M2e: diagnóstico y mejora de la generalización de la CNN de forma (LOSO por sesión).

Todas las etapas leen la INSTANTÁNEA de solo lectura del dataset (``--dataset-root``,
por defecto ``.tools/snapshot_dataset``) y comprueban su huella SHA-256 al empezar
y al terminar. La sesión 10 (prueba de M2d, ya consumida) no entra en LOSO.

    # .venv (sin TensorFlow)
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\m2e_forma.py --etapa diagnostico
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\m2e_forma.py --etapa resumen
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\m2e_forma.py --etapa umbrales --config <nombre>
    # .venv-train (TensorFlow/Keras), 3 hilos
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\m2e_forma.py --etapa loso --config base
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\m2e_forma.py --etapa final --config <nombre>

Resultados LOSO (probabilidades por pliegue, sin píxeles) en ``models/_m2e/loso``
(fuera de Git); tablas y figuras en ``evidencias/fase05e``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SNAPSHOT = ROOT / ".tools" / "snapshot_dataset"


def _log(message) -> None:
    text = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    enc = sys.stdout.encoding or "utf-8"
    print(text.encode(enc, "replace").decode(enc), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etapa", required=True,
                        choices=("diagnostico", "loso", "resumen", "umbrales", "final"))
    parser.add_argument("--dataset-root", type=Path, default=SNAPSHOT)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--evidence-dir", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase05e")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--config", nargs="+", default=["base"])
    parser.add_argument("--semillas", type=int, nargs="+", default=None)
    parser.add_argument("--solo", nargs="+", default=None, help="loso: solo estos pliegues")
    parser.add_argument("--epoca", type=int, default=None, help="resumen/umbrales: checkpoint")
    parser.add_argument("--hilos", type=int, default=3)
    parser.add_argument("--modelo-eval", type=Path,
                        default=REPO_ROOT / "04_Dataset_y_Modelo_Entrenado" / "modelos_anteriores" / "m2d-20261203-eval-s42-forma-color")
    parser.add_argument("--nombre", default=None, help="final: prefijo del modelo")
    parser.add_argument("--sin-current", action="store_true")
    args = parser.parse_args(argv)

    from training.resources import limit_threads

    threads = limit_threads(args.hilos)  # ANTES de importar TensorFlow
    from training import fc_fase2 as F2
    from training import fc_loso as L

    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    root = Path(args.dataset_root)
    if not (root / "metadata" / "split_sessions.json").is_file():
        raise SystemExit(f"Falta split_sessions.json en {root}: se detiene (prompt M2e §3)")
    started = time.monotonic()
    fp_start = F2.dataset_fingerprint(root)
    _log(f"hilos {threads}; huella de la instantánea al empezar: {fp_start['sha256']} "
         f"({fp_start['files']} archivos)")
    cache = args.cache_dir or (Path(args.models_dir) / "_cache_recortes")
    ctx = F2.load_context(root, cache, log=_log)
    samples = ctx["samples"]
    folds = L.loso_folds(samples)
    seeds = tuple(args.semillas or L.PREREGISTERED_SEEDS)
    store_root = Path(args.models_dir) / "_m2e" / "loso"
    from training.forma_color import data_digest

    digest = data_digest([s for s in samples if s.session not in L.EXCLUDED_SESSIONS])
    result_name = None
    result = None

    if args.etapa == "diagnostico":
        from training import m2e_diag

        result = m2e_diag.run(ctx, args.modelo_eval, evidence, log=_log)
        result_name = "diagnostico.json"
    elif args.etapa == "loso":
        from training import resources as R

        for name in args.config:
            cfg = L.CONFIGS[name]
            L.run_loso(samples, cfg, seeds, store_root, digest, folds=folds, guard=R.guard(),
                       log=_log, only=args.solo)
        _log("LOSO terminado")
    elif args.etapa == "resumen":
        from training import m2e_report

        result = m2e_report.loso_summary(samples, folds, store_root, digest, seeds,
                                         names=None if args.config == ["base"] else args.config,
                                         epoch=args.epoca, log=_log)
        result_name = "loso_resumen.json"
    elif args.etapa == "umbrales":
        from training import m2e_report

        result = m2e_report.thresholds_from_oof(samples, folds, store_root, digest, seeds,
                                                args.config[0], epoch=args.epoca)
        result_name = "umbrales_oof.json"
    else:  # final
        from training import m2e_final

        result = m2e_final.run_final(ctx, args.config[0], evidence, Path(args.models_dir),
                                     name=args.nombre, make_current=not args.sin_current,
                                     fingerprint=fp_start, log=_log)
        result_name = "final.json"

    fp_end = F2.dataset_fingerprint(root)
    same = fp_end["sha256"] == fp_start["sha256"]
    _log(f"huella al terminar: {fp_end['sha256']} ({'IDÉNTICA' if same else 'DISTINTA'})")
    run = {"etapa": args.etapa, "config": args.config, "semillas": list(seeds),
           "inicio_huella": fp_start, "fin_huella": fp_end, "huella_identica": same,
           "segundos": round(time.monotonic() - started, 1), "hilos": threads,
           "comando": " ".join([Path(sys.executable).name, *sys.argv])}
    if result is not None:
        result["run"] = run
        F2.save_json(result, evidence / result_name)
    runs = evidence / "corridas.jsonl"
    with open(runs, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({k: v for k, v in run.items()
                                 if k not in ("inicio_huella", "fin_huella")}
                                | {"huella": fp_end["sha256"]}, ensure_ascii=False) + "\n")
    return 0 if same else 3


if __name__ == "__main__":
    raise SystemExit(main())
