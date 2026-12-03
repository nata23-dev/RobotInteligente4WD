"""Convierte y activa un resultado de Colab tras comprobar paridad y procedencia."""
import os
for key in ('OMP_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
    os.environ.setdefault(key,'3')
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('carpeta',type=Path)
    p.add_argument('--nombre',required=True)
    p.add_argument('--zip',type=Path,default=ROOT/'exportacion_colab/Data_colab.zip')
    p.add_argument('--models',type=Path,default=ROOT/'models')
    args=p.parse_args()
    from training.colab_import import import_model
    print(import_model(args.carpeta,args.models,args.nombre,args.zip))


if __name__=='__main__':
    main()
