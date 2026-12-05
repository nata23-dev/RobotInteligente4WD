"""M2c: variantes pre-registradas V0–V4 de la CNN de formas (entrenada desde cero).

Una variante a la vez; cada pliegue se guarda al terminar y repetir el mismo
comando reanuda. Órdenes (PowerShell, desde la raíz del worktree):

    # 1) Caché de recortes (lectura del dataset; no necesita TensorFlow)
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\m2c_variantes.py cache --dataset-root C:\\RobotInteligente4WD\\dataset
    # 2) Variantes, EN ESTE ORDEN (V3 depende de V1/V2 y V4 de V3)
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\m2c_variantes.py run V0 --dataset-root C:\\RobotInteligente4WD\\dataset
    ...  run V1 / run V2 / run V3 / run V4
    # 3) Elección con la regla pre-registrada, exportación de la elegida e informe
    C:\\RobotInteligente4WD\\.venv-train\\Scripts\\python.exe scripts\\m2c_variantes.py informe --exportar --dataset-root C:\\RobotInteligente4WD\\dataset

El dataset se lee en modo estrictamente de solo lectura. Escribe en
``models/_cache_recortes/`` y ``models/_reanudacion/m2c/`` (ignorados por git),
``models/<versión>/`` + ``models/current/`` (exploratorio, ignorado) y
``evidencias/fase05c_M2/<corrida>/``. Códigos de salida: 0 bien, 2 argumentos o
dependencias de variantes incorrectos, 3 TensorFlow no disponible.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

BASE_RUN = REPO_ROOT / "05_Evidencias" / "fase05_M2" / "cnn-inicial_rojo-explo-20261130-1938" / "informe.json"


def base_reference(path=BASE_RUN):
    """Cifras de la corrida base de M2 (para el control V0), o ``None``."""
    if not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_session = data["evaluation"]["by_session"]
    return {"source": str(Path(path).relative_to(ROOT)),
            "pooled_accuracy": data["evaluation"]["argmax"]["accuracy_argmax_or_accepted"],
            "macro_accuracy": sum(v["accuracy_argmax"] for v in by_session.values()) / len(by_session),
            "by_session": {k: v["accuracy_argmax"] for k, v in by_session.items()},
            "data_digest": data["model"]["data_digest"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M2c: variantes pre-registradas de la CNN")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("cache", "run", "informe"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-root", type=Path, required=True)
        p.add_argument("--models-dir", type=Path, default=ROOT / "models")
        p.add_argument("--evidence-dir", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase05c_M2")
        p.add_argument("--corrida", default="m2c-variantes-20261130")
        if name == "run":
            p.add_argument("variant", choices=("V0", "V1", "V2", "V3", "V4"))
            p.add_argument("--max-epochs", type=int, default=None)
        if name == "informe":
            p.add_argument("--v4-no-ejecutada", metavar="MOTIVO", default=None,
                           help="V4 no se ejecutó (p. ej. por límite de recursos): se informa "
                                "así, sin resultados, y se elige entre V0–V3")
            p.add_argument("--exportar", action="store_true",
                           help="entrena y empaqueta la variante elegida (exploratoria)")
            p.add_argument("--version", default=None)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    root = args.dataset_root.resolve()
    for out in (args.models_dir, args.evidence_dir):
        if out.resolve().is_relative_to(root):
            print("Las salidas no pueden ir dentro del dataset (solo lectura).", file=sys.stderr)
            return 2
    from training.crop_cache import cached_build

    def log(msg):
        print(msg, flush=True)

    build, cache_info = cached_build(root, args.models_dir / "_cache_recortes", log=log)
    if args.cmd == "cache":
        print(json.dumps({"muestras": len(build.samples), **cache_info}, ensure_ascii=False))
        return 0
    try:
        import tensorflow  # noqa: F401
    except ImportError as exc:
        print(f"TensorFlow no disponible ({exc}): usa .venv-train", file=sys.stderr)
        return 3
    from training import experiment as E

    run_dir = args.evidence_dir / args.corrida
    store = args.models_dir / "_reanudacion" / "m2c"
    if args.cmd == "run":
        try:
            kwargs = {"max_epochs": args.max_epochs} if args.max_epochs else {}
            E.run_variant(args.variant, build, run_dir, store, log=log, **kwargs)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    # informe
    from training import m2c_report
    from training.pipeline import data_digest, utc_now
    from training.variants import choose_v3_base, final_choice

    sums = {n: s for n in E.VARIANT_ORDER if (s := E.load_summary(run_dir, n)) is not None}
    not_executed = {}
    if "V4" not in sums and args.v4_no_ejecutada:
        not_executed["V4"] = args.v4_no_ejecutada
    missing = [n for n in E.VARIANT_ORDER if n not in sums and n not in not_executed]
    if missing:
        print(f"Faltan variantes por ejecutar: {missing}", file=sys.stderr)
        return 2
    # Empaquetar un conjunto exigiría un artefacto con varias redes, que hoy no existe.
    # Si V4 cumpliera la ganancia exigida NO se declara "no empaquetable" sin más: la
    # orden se detiene para implementar y verificar ese empaquetado antes de decidir.
    if final_choice(sums, v4_packagable=True)["chosen"] == "V4":
        print("V4 cumple la regla de ganancia: hay que implementar y verificar el empaquetado "
              "del conjunto (ONNX único validado por la aplicación) antes de decidir.",
              file=sys.stderr)
        return 2
    choice = final_choice(sums, v4_packagable=False)
    if "V4" in not_executed:
        choice["v4_reason"] = f"no ejecutada por límite de recursos ({not_executed['V4']}); sin resultados"
    (run_dir / "eleccion_previa.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    export = None
    if args.exportar:
        version = args.version or (f"cnn-inicial_rojo-explo-m2c-{choice['chosen']}-"
                                   f"{datetime.now():%Y%m%d-%H%M}")
        export = E.export_choice(choice["chosen"], build, run_dir, store, args.models_dir,
                                 version=version, log=log)
    ref = base_reference()
    v0 = sums["V0"]
    note = ""
    if ref:
        same = all(abs(v0["by_session"][k]["accuracy_argmax"] - v) < 1e-9
                   for k, v in ref["by_session"].items())
        note = ("V0 reproduce EXACTAMENTE la exactitud por sesión de la base." if same else
                "V0 NO reproduce exactamente la base por sesión (ver tabla 1): " + ", ".join(
                    f"{k} {100 * v:.1f} → {100 * v0['by_session'][k]['accuracy_argmax']:.1f}"
                    for k, v in ref["by_session"].items()) + ".")
    result = {
        "run": args.corrida,
        "created_utc": utc_now(),
        "summaries": sums,
        "choice": choice,
        "not_executed": not_executed,
        "v3_base": choose_v3_base(sums),
        "base_reference": ref,
        "v0_note": note,
        "export": export,
        "n_samples": len(build.samples),
        "n_originals": len({s.original for s in build.samples}),
        "data_digest": data_digest(build.samples),
        "corrections_digest": build.corrections_digest,
        "cache": cache_info,
        "data_summary": build.summary(),
    }
    path = m2c_report.write(result, run_dir)
    (run_dir / "eleccion.json").write_text(json.dumps(choice, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps({"informe": str(path), "elegida": choice["chosen"],
                      "macro": {n: round(s["macro_accuracy"], 4) for n, s in sums.items()}},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
