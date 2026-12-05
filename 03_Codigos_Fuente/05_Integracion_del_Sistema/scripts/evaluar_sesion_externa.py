"""Evalúa un modelo de forma y color en UNA sesión externa (M2e, Etapa 4).

La sesión NO debe haber participado en el entrenamiento ni en la selección del
modelo (se comprueba con ``metadata.json``: ``sesiones_entrenamiento``,
``sesiones_seleccion`` y ``sesiones_consumidas``). Solo lectura del dataset;
solo ``.venv`` (backend de la aplicación, sin TensorFlow).

    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\evaluar_sesion_externa.py ^
        --sesion sesion_12 --modelo models\\current

Escribe ``<salida>/externa_<sesion>_<versión>.md`` y ``.json``. Para comprobar que
la herramienta funciona con una sesión que el modelo ya usó o que ya se consumió,
añade ``--permitir-no-externa``: el informe queda rotulado «NO ES UNA PRUEBA».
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sesion", required=True, help="p. ej. sesion_12")
    parser.add_argument("--modelo", required=True, type=Path, help="carpeta del modelo")
    parser.add_argument("--dataset-root", type=Path, default=REPO_ROOT / "04_Dataset_y_Modelo_Entrenado" / "dataset")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models" / "_cache_recortes")
    parser.add_argument("--salida", type=Path, default=REPO_ROOT / "05_Evidencias" / "fase05e")
    parser.add_argument("--permitir-no-externa", action="store_true",
                        help="solo para comprobar la herramienta: rotula el informe como NO prueba")
    parser.add_argument("--hilos", type=int, default=3)
    args = parser.parse_args(argv)

    from training.resources import limit_threads

    limit_threads(args.hilos)
    from training import m2e_external as X

    model = args.modelo if args.modelo.is_absolute() else ROOT / args.modelo
    try:
        report = X.run(args.dataset_root, args.cache_dir, args.sesion, model,
                       permitir_no_externa=args.permitir_no_externa, log=print)
    except X.NotExternalError as exc:
        print(f"RECHAZADO: {exc}. Usa una sesión nueva (o --permitir-no-externa solo para "
              "comprobar la herramienta).", file=sys.stderr)
        return 2
    version = report["resultado"]["modelo"]["version"]
    args.salida.mkdir(parents=True, exist_ok=True)
    stem = args.salida / f"externa_{args.sesion}_{version}"
    stem.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    stem.with_suffix(".md").write_text(X.markdown(report), encoding="utf-8")
    print(f"Informe: {stem.with_suffix('.md')}")
    return 0 if report["huella_identica"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
