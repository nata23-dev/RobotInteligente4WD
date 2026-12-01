"""Fixture SINTÉTICO de modelo para las pruebas de la aplicación (requiere TensorFlow).

Genera ``tests/fixtures/cnn_fixture/`` con ``model.onnx``, ``weights.npz``,
``metadata.json`` (``profile: "fixture_prueba"``) y ``reference.npz`` (entradas
sintéticas en ``uint8`` + probabilidades de Keras precalculadas) para que las
pruebas del entorno de la aplicación comprueben la paridad SIN TensorFlow.

No es un modelo del proyecto: se entrena unos segundos con cuadrados, círculos,
triángulos y negativos dibujados. Nunca ve el dataset real.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FIXTURE_VERSION = "fixture-sintetico-1"


def make_fixture(out_dir, seed=7, epochs=25, n_reference=60) -> dict:
    from ai.cnn_classifier import self_check_input, sha256_file
    from ai.preprocess import PreprocessSpec
    from app.contracts import CLASS_LABELS
    from training.model import (build_model, folded_weights, parity, predict, save_npz,
                                save_onnx, seed_everything)
    from training.synthetic import synthetic_inputs

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    x, y = synthetic_inputs(60, seed=seed)
    model = build_model()
    model.fit(x, y, epochs=epochs, batch_size=32, verbose=0, shuffle=True)
    weights = folded_weights(model)
    save_npz(weights, out / "weights.npz")
    save_onnx(weights, out / "model.onnx")
    ref_x, ref_y = synthetic_inputs(n_reference // 4 + 1, seed=seed + 1)
    ref_x, ref_y = ref_x[:n_reference], ref_y[:n_reference]
    ref_u8 = np.round(ref_x * 255).astype(np.uint8)
    ref_x = ref_u8.astype(np.float32) / np.float32(255.0)
    probs = predict(model, ref_x)
    np.savez_compressed(out / "reference.npz", inputs_u8=ref_u8, labels=ref_y, probs=probs)
    spec = PreprocessSpec()
    check = predict(model, self_check_input()[None])[0]
    meta = {
        "schema_version": 1,
        "version": FIXTURE_VERSION,
        "created_utc": "fixture",
        "classes": list(CLASS_LABELS),
        "preprocessing": spec.to_jsonable(),
        "input_shape": [spec.size, spec.size, 1],
        "crop_margin": 0.12,
        "artifact": {"format": "onnx", "file": "model.onnx",
                     "sha256": sha256_file(out / "model.onnx")},
        "alternate_artifact": {"format": "npz", "file": "weights.npz",
                               "sha256": sha256_file(out / "weights.npz")},
        "thresholds": {"confidence": 0.6, "margin": 0.2},
        "min_crop_px": 16,
        "profile": "fixture_prueba",
        "exploratory": True,
        "final": False,
        "test_used": False,
        "self_check": {"input": "ai.cnn_classifier.self_check_input(64, 1)",
                       "probs": (check / check.sum()).tolist()},
        "nota": "FIXTURE SINTÉTICO de pruebas; no es un modelo del proyecto ni mide nada real",
        "train_accuracy_synthetic": float(np.mean(np.argmax(predict(model, x), 1) == y)),
        "reference_accuracy_synthetic": float(np.mean(np.argmax(probs, 1) == ref_y)),
    }
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    (out / "README.md").write_text(
        "# Fixture sintético de la CNN (pruebas)\n\nGenerado por "
        "`scripts/train_env_probe.py --make-fixture`. NO es un modelo del proyecto: pesos "
        "entrenados unos segundos con figuras dibujadas. `reference.npz` guarda entradas y "
        "probabilidades de Keras precalculadas para la prueba de paridad sin TensorFlow.\n",
        encoding="utf-8")
    from ai.cnn_classifier import NumpyBackend, OnnxBackend

    return {
        "onnx": parity(probs, OnnxBackend(out / "model.onnx").predict(ref_x)),
        "npz": parity(probs, NumpyBackend(out / "weights.npz").predict(ref_x)),
        "reference_accuracy_synthetic": meta["reference_accuracy_synthetic"],
    }
