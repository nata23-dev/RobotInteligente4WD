"""CNN de forma y color, fase 2 (M2d): A evaluación · B final · D semillas · informe.

Solo con el intérprete de entrenamiento (TensorFlow/Keras), en este orden:

    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_forma_color_fase2.py --etapa A
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_forma_color_fase2.py --etapa B
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_forma_color_fase2.py --etapa D
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\train_forma_color_fase2.py --etapa informe

* A: división oficial por bloques (M0d), semilla 42, época y umbrales con validación,
  prueba reservada una vez (registro previo en el libro de la prueba). Exporta el
  modelo de EVALUACIÓN en ``models/<nombre>-eval-s42-forma-color`` (no ``current``).
* B (+C): modelo FINAL con todas las fotos aceptadas y las épocas de A; exporta
  ``models/<nombre>-final-forma-color`` y la copia operativa ``models/current``
  (la anterior se renombra), y comprueba que la aplicación lo carga.
* D: semillas extra (0 y 1) del experimento A, sin exportar; reutilización
  declarada de la prueba (solo variabilidad).
* acuerdo-A: añade a A el acuerdo CNN–HSV en todos los positivos (color argmax)
  con las probabilidades ya guardadas (sin volver a inferir la CNN).
* informe: ``<evidencias>/INFORME_FASE2.md`` desde los JSON de las etapas.

Límite de hilos: TensorFlow y OpenCV a ``--hilos`` (3 por defecto) para no
saturar el equipo mientras la aplicación y la cámara se usan en paralelo.
Huella SHA-256 del contenido del dataset al empezar y al terminar cada etapa.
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


def _log(message) -> None:
    text = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    print(text.encode(sys.stdout.encoding or "utf-8", "replace").decode(
        sys.stdout.encoding or "utf-8"), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--etapa", choices=("A", "B", "D", "acuerdo-A", "informe"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "04_Dataset_y_Modelo_Entrenado" / "dataset")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--evidence-dir", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase05d")
    parser.add_argument("--nombre", default=None,
                        help="prefijo de los modelos (por defecto m2d-AAAAMMDD)")
    parser.add_argument("--semilla", type=int, default=42, help="A y B: semilla principal")
    parser.add_argument("--semillas", type=int, nargs="+", default=[0, 1],
                        help="D: semillas extra")
    parser.add_argument("--hilos", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--sin-current", action="store_true",
                        help="B: no copiar el modelo final a models/current")
    args = parser.parse_args(argv)

    from training.resources import limit_threads

    threads = limit_threads(args.hilos)  # ANTES de que TensorFlow ejecute nada
    _log(f"hilos limitados: {threads}")

    from training import fc_fase2 as F2
    from training import forma_color as FC

    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    state_path = evidence / "estado_fase2.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    name = args.nombre or state.get("nombre") or f"m2d-{datetime.now().strftime('%Y%m%d')}"
    state["nombre"] = name
    if args.etapa == "informe":
        from training.fc_fase2_report import write_report

        path = write_report(evidence)
        _log(f"informe: {path}")
        return 0

    started = time.monotonic()
    fp_start = F2.dataset_fingerprint(args.dataset_root)
    _log(f"huella del dataset al empezar: {fp_start['sha256']} ({fp_start['files']} archivos)")
    cache = args.cache_dir or (Path(args.models_dir) / "_cache_recortes")
    ctx = F2.load_context(args.dataset_root, cache, log=_log)
    max_epochs = args.max_epochs or FC.MAX_EPOCHS
    ledger = evidence / FC.LEDGER_NAME
    models = Path(args.models_dir)
    run = {"etapa": args.etapa, "nombre": name, "inicio_utc": F2.utc_now(),
           "huella_inicio": fp_start, "entorno": F2.environment(), "hilos": threads,
           "cache": ctx["cache"], "comando": " ".join([Path(sys.executable).name, *sys.argv])}

    if args.etapa == "A":
        comp = F2.composition(ctx)
        F2.save_json(comp, evidence / "composicion.json")
        model, result, predictions = F2.run_evaluation(ctx, args.semilla, ledger,
                                                       max_epochs=max_epochs, log=_log)
        result["figuras"] = F2.evaluation_figures(result, evidence, f"A_s{args.semilla}")
        version = f"{name}-eval-s{args.semilla}-forma-color"
        train_s = [ctx["samples"][i] for i in F2.indices(ctx, "train")]
        export = F2.export_package(
            model, train_s, models, version, kind="evaluacion",
            thresholds=result["validation"]["thresholds"],
            min_crop=result["validation"]["selection"]["min_crop"], seed=args.semilla,
            history=result["history"], best_epoch=result["best_epoch"], fingerprint=fp_start,
            split_digest=ctx["split_digest"], build=ctx["build"], make_current=False,
            extra_meta={"test_compound": result["test"]["report"]["compound_at_thresholds"]
                        ["counts"], "lambda": 1.0}, log=_log)
        result["export"] = export
        result["predicciones"] = F2.write_predictions(predictions, models / version)
        out_name = f"A_semilla{args.semilla}.json"
        state["A"] = out_name
    elif args.etapa == "B":
        source = evidence / state.get("A", f"A_semilla{args.semilla}.json")
        if not source.is_file():
            raise SystemExit(f"Falta el resultado de A ({source}): ejecuta --etapa A primero")
        evaluation = json.loads(source.read_text(encoding="utf-8"))
        model, result = F2.run_final(ctx, evaluation, seed=args.semilla, log=_log)
        version = f"{name}-final-forma-color"
        export = F2.export_package(
            model, ctx["samples"], models, version, kind="final",
            thresholds=result["thresholds"], min_crop=result["min_crop"], seed=args.semilla,
            history=result["history"], best_epoch=None, fingerprint=fp_start,
            split_digest=ctx["split_digest"], build=ctx["build"],
            make_current=not args.sin_current,
            extra_meta={"epochs_fixed_from_A": result["epochs"],
                        "thresholds_source": result["thresholds_source"],
                        "metrics_of_this_model": None, "lambda": 1.0}, log=_log)
        result["export"] = export
        result["verificacion_carga"] = {"version": F2.verify_app_loads(models, version)}
        if not args.sin_current:
            result["verificacion_carga"]["current"] = F2.verify_app_loads(models)
        from training.fc_plots import plot_training_curves

        plot_training_curves(result["history"], evidence / "B_final_curvas.png",
                             f"Modelo final (B) - {result['epochs']} epocas fijadas en A, "
                             "sin validacion")
        out_name = "B_final.json"
        state["B"] = out_name
    elif args.etapa == "acuerdo-A":
        # Acuerdo CNN–HSV a nivel argmax para A, con las probabilidades YA guardadas
        # (sin nueva inferencia de la CNN; no cuenta como otra mirada a la prueba).
        out_name = state.get("A", f"A_semilla{args.semilla}.json")
        result = json.loads((evidence / out_name).read_text(encoding="utf-8"))
        version = f"{name}-eval-s{args.semilla}-forma-color"
        result = F2.complement_agreement(ctx, result, models / version)
    else:  # D
        outs = []
        for seed in args.semillas:
            if seed == args.semilla:
                continue
            reason = (f"semilla de variabilidad pre-registrada ({seed}); la prueba ya se miró "
                      "con la semilla principal; no se ajusta nada con ella")
            model, result, predictions = F2.run_evaluation(ctx, seed, ledger,
                                                           max_epochs=max_epochs,
                                                           reuse_reason=reason, log=_log)
            result["figuras"] = F2.evaluation_figures(result, evidence, f"D_s{seed}")
            result["predicciones"] = F2.write_predictions(
                predictions, models / "_m2d_fase2" / f"{name}-D-s{seed}")
            del model
            result["huella_fin"] = F2.dataset_fingerprint(args.dataset_root)
            result["run"] = run
            F2.save_json(result, evidence / f"D_semilla{seed}.json")
            outs.append(f"D_semilla{seed}.json")
        state["D"] = outs
        result = None
        out_name = None
    fp_end = F2.dataset_fingerprint(args.dataset_root)
    run.update(fin_utc=F2.utc_now(), segundos=round(time.monotonic() - started, 1),
               huella_fin=fp_end, huella_identica=fp_end["sha256"] == fp_start["sha256"])
    _log(f"huella del dataset al terminar: {fp_end['sha256']} "
         f"({'IDÉNTICA' if run['huella_identica'] else 'DISTINTA'})")
    if result is not None:
        result["run_acuerdo" if args.etapa == "acuerdo-A" else "run"] = run
        F2.save_json(result, evidence / out_name)
    state.setdefault("corridas", []).append({k: run[k] for k in (
        "etapa", "inicio_utc", "fin_utc", "segundos", "huella_identica")})
    F2.save_json(state, state_path)
    _log(f"etapa {args.etapa} terminada en {run['segundos']} s")
    return 0 if run["huella_identica"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
