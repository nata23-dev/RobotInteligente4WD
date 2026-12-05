"""Sondeo del entorno de entrenamiento de la CNN (módulo M2).

Uso (desde la raíz del repositorio o del worktree, con CUALQUIER Python 3.12):

    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\train_env_probe.py
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\train_env_probe.py --make-fixture

1. Crea (o reutiliza) ``C:\\RobotInteligente4WD\\.venv-train`` con el Python 3.12
   de ``.runtime`` e instala ``requirements-train.txt`` si falta TensorFlow
   (``--no-install`` lo impide). El entorno de la APLICACIÓN no se toca.
2. Se re-ejecuta dentro de ``.venv-train`` y comprueba Python/TensorFlow/Keras/
   ONNX/OpenCV/NumPy, ``pip check``, una mini-corrida de entrenamiento con datos
   SINTÉTICOS, la exportación (NPZ y ONNX) y la paridad Keras ↔ ``cv2.dnn`` y
   Keras ↔ NumPy sobre ≥ 50 recortes.
3. Árbol de decisión (docs/CNN.md §3): ONNX + ``cv2.dnn`` si su paridad cumple
   máx |Δp| ≤ 1e-3; si no, ``weights.npz`` + NumPy si cumple; si ninguna, se
   detiene y lo informa (no cambia de biblioteca).

Escribe ``evidencias/fase05_M2/sondeo_entorno.json``. ``tensorflow``/``tf2onnx``
nunca se instalan en el entorno de la aplicación; ``tf2onnx`` no se usa (el ONNX
se construye con ``onnx.helper`` a partir de los pesos de Keras).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; la raíz del
# repositorio (carpetas de entrega 01–06) está dos niveles más arriba.
REPO_ROOT = ROOT.parents[1]
MAIN = Path(r"C:\RobotInteligente4WD")
VENV = MAIN / ".venv-train"
RUNTIME = MAIN / ".runtime" / "python.exe"
TIME_LIMIT_S = 30 * 60


def venv_python(venv=VENV) -> Path:
    return venv / "Scripts" / "python.exe"


def outer(args) -> int:
    started = time.monotonic()
    py = venv_python(args.venv)
    if not py.exists():
        base = args.base_python or (RUNTIME if RUNTIME.exists() else Path(sys.executable))
        print(f"Creando {args.venv} con {base} …")
        subprocess.run([str(base), "-m", "venv", str(args.venv)], check=True)
    has_tf = subprocess.run([str(py), "-c", "import tensorflow"],
                            capture_output=True).returncode == 0
    if not has_tf:
        if args.no_install:
            print("TensorFlow no está instalado en .venv-train y se pidió --no-install.")
            return 3
        print("Instalando requirements-train.txt en .venv-train (puede tardar) …")
        result = subprocess.run([str(py), "-m", "pip", "install", "-r",
                                 str(ROOT / "requirements-train.txt")])
        if result.returncode != 0:
            print("La instalación falló: ver el error de pip arriba. No se cambia de biblioteca.")
            return 3
    env = dict(os.environ, PYTHONPATH=str(ROOT), TF_CPP_MIN_LOG_LEVEL="2")
    command = [str(py), str(Path(__file__).resolve()), "--inner",
               "--output", str(args.output), "--outer-elapsed", f"{time.monotonic() - started:.1f}"]
    if args.make_fixture:
        command.append("--make-fixture")
    return subprocess.run(command, env=env, cwd=str(ROOT)).returncode


def inner(args) -> int:
    started = time.monotonic()
    sys.path.insert(0, str(ROOT))
    import platform

    import numpy as np

    report = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "venv": sys.prefix, "python": platform.python_version()}
    try:
        import cv2
        import keras
        import onnx
        import tensorflow as tf

        report["versions"] = {"tensorflow": tf.__version__, "keras": keras.__version__,
                              "onnx": onnx.__version__, "numpy": np.__version__,
                              "opencv": cv2.__version__}
    except ImportError as exc:
        report["error"] = f"Importación fallida: {exc}"
        _write(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 3
    try:
        import tf2onnx  # noqa: F401

        report["tf2onnx"] = "instalado (no se usa)"
    except ImportError:
        report["tf2onnx"] = "no instalado: no hace falta (ONNX con onnx.helper desde los pesos)"
    pip = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    report["pip_check"] = (pip.stdout or pip.stderr).strip()
    from ai.cnn_classifier import NumpyBackend, OnnxBackend
    from training.model import (build_model, count_params, folded_weights, parity, predict,
                                save_npz, save_onnx, seed_everything)
    from training.synthetic import synthetic_inputs
    import tempfile

    seed_everything(0)
    x, y = synthetic_inputs(40, seed=0)
    t0 = time.monotonic()
    model = build_model()
    model.fit(x, y, epochs=8, batch_size=32, verbose=0)
    report["mini_training"] = {"samples": int(len(x)), "epochs": 8,
                               "seconds": round(time.monotonic() - t0, 1),
                               "params": count_params(model)}
    test_x, _ = synthetic_inputs(16, seed=1)  # 64 recortes sintéticos
    with tempfile.TemporaryDirectory() as folder:
        weights = folded_weights(model)
        save_npz(weights, Path(folder) / "weights.npz")
        try:
            save_onnx(weights, Path(folder) / "model.onnx")
            onnx_backend = OnnxBackend(Path(folder) / "model.onnx")
            t1 = time.perf_counter()
            onnx_probs = onnx_backend.predict(test_x)
            onnx_ms = (time.perf_counter() - t1) * 1000 / len(test_x)
            report["onnx_export"] = "ok"
        except Exception as exc:
            onnx_probs, onnx_ms = None, None
            report["onnx_export"] = f"fallo: {exc}"
        npz_backend = NumpyBackend(Path(folder) / "weights.npz")
        t1 = time.perf_counter()
        npz_probs = npz_backend.predict(test_x[:1])
        for i in range(1, len(test_x)):
            npz_probs = np.vstack([npz_probs, npz_backend.predict(test_x[i:i + 1])])
        npz_ms = (time.perf_counter() - t1) * 1000 / len(test_x)
    reference = predict(model, test_x)
    report["parity"] = {
        "n_crops": int(len(test_x)),
        "tolerance": 1e-3,
        "onnx_cv2_dnn": parity(reference, onnx_probs) if onnx_probs is not None else None,
        "numpy_npz": parity(reference, npz_probs),
        "ms_per_crop": {"onnx_cv2_dnn": onnx_ms and round(onnx_ms, 3), "numpy_npz": round(npz_ms, 3)},
    }
    onnx_ok = onnx_probs is not None and report["parity"]["onnx_cv2_dnn"]["max_abs_delta"] <= 1e-3
    npz_ok = report["parity"]["numpy_npz"]["max_abs_delta"] <= 1e-3
    report["decision"] = (
        "onnx_cv2_dnn (preferente)" if onnx_ok else
        "npz_numpy (alternativa: ONNX/cv2.dnn no supera la paridad)" if npz_ok else
        "NINGUNA: detenerse y reportar (no cambiar de biblioteca sin el usuario)")
    if args.make_fixture:
        from training.fixture import make_fixture

        report["fixture"] = make_fixture(ROOT / "tests" / "fixtures" / "cnn_fixture")
    elapsed = float(args.outer_elapsed or 0) + (time.monotonic() - started)
    report["elapsed_s"] = round(elapsed, 1)
    report["within_30_min"] = elapsed <= TIME_LIMIT_S
    _write(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if (onnx_ok or npz_ok) else 4


def _write(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Sondeo del entorno de entrenamiento (M2)")
    parser.add_argument("--venv", type=Path, default=VENV)
    parser.add_argument("--base-python", type=Path, default=None)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--make-fixture", action="store_true",
                        help="regenera tests/fixtures/cnn_fixture (sintético)")
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "05_Evidencias" / "fase05_M2" / "sondeo_entorno.json")
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--outer-elapsed", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    return inner(args) if args.inner else outer(args)


if __name__ == "__main__":
    raise SystemExit(main())
