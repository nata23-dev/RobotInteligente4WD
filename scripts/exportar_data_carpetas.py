"""Genera Data y ZIP para Colab sin escribir en los originales (M11 / M11b)."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.colab_export import export, fingerprint, snapshot


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--dataset-root', '--dataset', dest='dataset_root', type=Path,
        default=Path(r'C:\RobotInteligente4WD_wt\Integracion\dataset'),
        help='Raíz del dataset real (solo lectura; nunca se escribe en él)',
    )
    p.add_argument('--salida', type=Path, default=ROOT / 'exportacion_colab')
    p.add_argument('--snapshot', type=Path, default=ROOT / '.tools/snapshot_m11b')
    p.add_argument('--evidencia', type=Path, default=ROOT / 'evidencias/fase13b_recorte')
    p.add_argument('--min-crop-px', type=int, default=24)
    p.add_argument('--semilla', type=int, default=42)
    p.add_argument(
        '--recuperar-robusto', action='store_true',
        help='Activa recuperación opt-in de recortes positivos sin caja usando ai/color_robusto (lab_seg_kmeans)',
    )
    p.add_argument(
        '--externa', type=str, default=None,
        help='Sesión de prueba externa apartada (p. ej. sesion_11 -> Data/externa_s11/; nunca entra a train/val)',
    )
    args = p.parse_args(argv)

    before = fingerprint(args.dataset_root)
    if args.snapshot.exists():
        if fingerprint(args.snapshot) != before:
            raise RuntimeError('La instantánea existente no coincide con el origen; usa otra ruta --snapshot')
    else:
        snapshot(args.dataset_root, args.snapshot)

    result = export(
        args.snapshot,
        args.salida,
        args.evidencia,
        args.min_crop_px,
        args.semilla,
        recover_robust=args.recuperar_robusto,
        external_session=args.externa,
    )
    after = fingerprint(args.dataset_root)
    if before != after:
        raise RuntimeError('El origen cambió: revisar concurrencia; no se modifica ni restaura')
    args.evidencia.mkdir(parents=True, exist_ok=True)
    (args.evidencia / 'huella_origen.json').write_text(
        json.dumps({'before': before, 'after': after, 'identical': before == after}, indent=2),
        encoding='utf-8',
    )
    print(json.dumps({
        'zip': result['zip'],
        'counts': result['counts'],
        'recovery': result['recovery'],
        'external_test': result['external_test'],
        'scarce_combos': result['scarce_combos'],
        'random_leakage': result['random_leakage'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
