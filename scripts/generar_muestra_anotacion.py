"""Genera la muestra estratificada de solo lectura para el anotador de cajas (M18).

Uso:
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\generar_muestra_anotacion.py ^
        --dataset-root C:\\RobotInteligente4WD_wt\\Datos\\dataset ^
        --salida evidencias\\fase18_anotaciones\\muestra_anotacion.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.anotador_cajas import EXTERNAL_SESSIONS  # noqa: E402
from tools.anotador_cajas.muestra import (  # noqa: E402
    build_stratified_sample,
    directory_sha256,
    write_manifest_atomic,
)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="Genera el manifiesto de muestra estratificada (solo lectura del dataset)."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Ruta al dataset de solo lectura.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones" / "muestra_anotacion.json",
        help="Ruta de salida para el manifiesto JSON.",
    )
    parser.add_argument(
        "--positivos",
        type=int,
        default=216,
        help="Número objetivo de fotos positivas (por defecto 216, >=200).",
    )
    parser.add_argument(
        "--negativos",
        type=int,
        default=36,
        help="Número objetivo de fotos negativas (por defecto 36, >=30).",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=42,
        help="Semilla fija para reproducibilidad.",
    )
    parser.add_argument(
        "--verificar-huella",
        action="store_true",
        help="Comprueba el SHA-256 del dataset antes y después de leerlo.",
    )
    args = parser.parse_args(argv)

    if args.positivos < 200 or args.negativos < 30:
        print(
            "AVISO: el objetivo recomendado es >=200 positivos y >=30 negativos.",
            file=sys.stderr,
        )

    before_hash = directory_sha256(args.dataset_root) if args.verificar_huella else None

    manifest = build_stratified_sample(
        args.dataset_root,
        positives_target=args.positivos,
        negatives_target=args.negativos,
        seed=args.semilla,
        external_sessions=EXTERNAL_SESSIONS,
        include_external=True,
    )
    write_manifest_atomic(manifest, args.salida)

    if args.verificar_huella:
        after_hash = directory_sha256(args.dataset_root)
        if before_hash != after_hash:
            print("ERROR: cambió la huella del dataset durante la lectura.", file=sys.stderr)
            return 3

    summary = manifest["summary"]
    print(f"Manifiesto guardado en: {args.salida}")
    print(
        f"Total: {summary['total']} (positivos={summary['positives']}, "
        f"negativos={summary['negatives']}, semilla={args.semilla})"
    )
    print("Por rol:", json.dumps(summary["by_rol"], ensure_ascii=False))
    print("Por forma:", json.dumps(summary["by_shape"], ensure_ascii=False))
    print("Por color:", json.dumps(summary["by_color"], ensure_ascii=False))
    print("Por sesión:", json.dumps(summary["by_session"], ensure_ascii=False))
    print("Por brillo:", json.dumps(summary["by_brightness_bin"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
