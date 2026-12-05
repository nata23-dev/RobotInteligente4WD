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


# ---------------------------------------------------------------------------
# M2d: fixture SINTÉTICO de dos cabezas (forma y color)
# ---------------------------------------------------------------------------

FC_FIXTURE_VERSION = "fixture-forma-color-1"


def synthetic_fc_units(n_per_combo: int, seed: int = 0):
    """``(unidades RGB uint8 64×64×3, y_forma, y_color)`` sintéticas, equilibradas.

    ``unit_input`` es ``uint8 / 255`` tras ``cv2.resize`` (INTER_AREA conserva el
    tipo), así que guardar la unidad en ``uint8`` permite recomputar EXACTAMENTE
    la entrada de 6 canales en el entorno de la aplicación (sin TensorFlow).
    """
    from ai.preprocess import crop_from_box, unit_input
    from app.contracts import CLASS_LABELS, COLORS
    from training.synthetic import synthetic_image

    from training.forma_color import FC_SPEC

    rng = np.random.default_rng(seed)
    units, ys, yc = [], [], []
    for _ in range(n_per_combo):
        for si, label in enumerate(CLASS_LABELS):
            for ci, color in enumerate(COLORS):
                image, box = synthetic_image(label, rng, color=color)
                crop, _ = crop_from_box(image, box, 0.12)
                unit = unit_input(crop, FC_SPEC.unit_spec)
                units.append(np.round(unit * 255).astype(np.uint8))
                ys.append(si)
                yc.append(ci)
    return np.stack(units), np.asarray(ys, int), np.asarray(yc, int)


def fc_inputs_from_units(units_u8):
    """Entradas de 6 canales a partir de unidades ``uint8`` (mismo código que la app)."""
    from ai.preprocess import finish_input
    from training.forma_color import FC_SPEC

    return np.stack([finish_input(u.astype(np.float32) / np.float32(255.0), FC_SPEC)
                     for u in units_u8]).astype(np.float32)


def make_fc_fixture(out_dir, seed=11, epochs=30, n_train=12, n_reference=4) -> dict:
    """Escribe ``tests/fixtures/cnn_forma_color_fixture/`` (requiere TensorFlow).

    Pesos entrenados unos segundos con figuras DIBUJADAS de los tres colores; los
    negativos llevan peso 0 en la cabeza de color (como en M2d). No es un modelo
    del proyecto ni mide nada real.
    """
    from ai.cnn_classifier import (COMPOUND_CONFIDENCE, NumpyBackend, OnnxBackend,
                                   self_check_input, sha256_file)
    from app.contracts import CLASS_LABELS, COLORS
    from training.fc_model import (build_fc_model, folded_weights_fc, parity_fc, predict_fc,
                                   save_onnx_fc)
    from training.forma_color import FC_SPEC
    from training.model import save_npz, seed_everything

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    units, ys, yc = synthetic_fc_units(n_train, seed=seed)
    x = fc_inputs_from_units(units)
    neg = ys == CLASS_LABELS.index("no_objetivo")
    model = build_fc_model()
    model.fit(x, {"forma": ys, "color": yc},
              sample_weight={"forma": np.ones(len(ys), np.float32),
                             "color": (~neg).astype(np.float32)},
              epochs=epochs, batch_size=16, verbose=0, shuffle=True)
    weights = folded_weights_fc(model)
    save_npz(weights, out / "weights.npz")
    save_onnx_fc(weights, out / "model.onnx", FC_SPEC.size, FC_SPEC.num_channels)
    ref_units, ref_s, ref_c = synthetic_fc_units(n_reference, seed=seed + 1)
    ref_x = fc_inputs_from_units(ref_units)
    ref = predict_fc(model, ref_x)
    np.savez_compressed(out / "reference.npz", units_u8=ref_units, labels=ref_s, colors=ref_c,
                        probs=ref[0], color_probs=ref[1])
    check_s, check_c = predict_fc(model, self_check_input(FC_SPEC.size, FC_SPEC.num_channels)[None])
    meta = {
        "schema_version": 1, "version": FC_FIXTURE_VERSION, "created_utc": "fixture",
        "classes": list(CLASS_LABELS), "color_classes": list(COLORS),
        "compound_confidence": COMPOUND_CONFIDENCE,
        "preprocessing": FC_SPEC.to_jsonable(),
        "input_shape": [FC_SPEC.size, FC_SPEC.size, FC_SPEC.num_channels],
        "crop_margin": 0.12,
        "artifact": {"format": "onnx", "file": "model.onnx",
                     "sha256": sha256_file(out / "model.onnx")},
        "alternate_artifact": {"format": "npz", "file": "weights.npz",
                               "sha256": sha256_file(out / "weights.npz")},
        "thresholds": {"confidence": 0.5, "margin": 0.1},
        "color_thresholds": {"confidence": 0.5, "margin": 0.1},
        "min_crop_px": 16, "profile": "fixture_prueba",
        "exploratory": True, "final": False, "test_used": False,
        "self_check": {"input": "ai.cnn_classifier.self_check_input(64, 6)",
                       "probs": (check_s[0] / check_s[0].sum()).tolist(),
                       "color_probs": (check_c[0] / check_c[0].sum()).tolist()},
        "nota": "FIXTURE SINTÉTICO de pruebas (M2d); no es un modelo del proyecto ni mide nada real",
        "reference_shape_accuracy_synthetic": float(np.mean(np.argmax(ref[0], 1) == ref_s)),
        "reference_color_accuracy_synthetic": float(np.mean(
            np.argmax(ref[1], 1)[ref_s != CLASS_LABELS.index("no_objetivo")]
            == ref_c[ref_s != CLASS_LABELS.index("no_objetivo")])),
    }
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8", newline="\n")
    (out / "README.md").write_text(
        "# Fixture sintético de la CNN de forma y color (pruebas, M2d)\n\nGenerado por "
        "`scripts/make_fc_fixture.py`. NO es un modelo del proyecto: pesos "
        "entrenados unos segundos con figuras dibujadas de tres colores. `reference.npz` guarda "
        "unidades RGB uint8 y probabilidades de Keras de las dos cabezas para la paridad sin "
        "TensorFlow.\n", encoding="utf-8", newline="\n")
    return {
        "onnx": parity_fc(ref, OnnxBackend(out / "model.onnx").predict_heads(ref_x)),
        "npz": parity_fc(ref, NumpyBackend(out / "weights.npz").predict_heads(ref_x)),
        "shape_accuracy": meta["reference_shape_accuracy_synthetic"],
        "color_accuracy": meta["reference_color_accuracy_synthetic"],
    }
