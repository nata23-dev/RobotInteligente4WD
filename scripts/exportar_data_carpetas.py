"""Genera Data y ZIP para Colab sin escribir en los originales."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.colab_export import export, snapshot, fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path(r'C:\RobotInteligente4WD_wt\Integracion\dataset'))
    p.add_argument('--salida', type=Path, default=ROOT/'exportacion_colab')
    p.add_argument('--snapshot', type=Path, default=ROOT/'.tools/snapshot_m11')
    p.add_argument('--min-crop-px', type=int, default=24)
    args = p.parse_args()
    before = fingerprint(args.dataset)
    if args.snapshot.exists():
        if fingerprint(args.snapshot) != before:
            raise RuntimeError('La instantánea existente no coincide; usa otra ruta --snapshot')
    else:
        snapshot(args.dataset, args.snapshot)
    result = export(args.snapshot, args.salida, ROOT/'evidencias/fase13_colab', args.min_crop_px)
    after = fingerprint(args.dataset)
    if before != after:
        raise RuntimeError('El origen cambió: revisar concurrencia; no se modifica ni restaura')
    (ROOT/'evidencias/fase13_colab/huella_origen.json').write_text(
        json.dumps({'before':before,'after':after,'identical':before==after},indent=2),encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
