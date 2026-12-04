"""Motor autónomo del cuaderno M11/M11b (se copia en el ZIP; TensorFlow solo en Colab).

No importa el repositorio.
- ``referencia_s10`` (consumida) nunca participa en selección.
- ``externa_s11`` nunca participa en entrenamiento, validación, parada temprana,
  selección de hiperparámetros ni umbrales; solo se evalúa una vez al final del
  modelo de cuadrícula, y opcionalmente entra únicamente en el entrenamiento
  final «sin datos retenidos» después de haber evaluado el modelo previo.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['cubo', 'cilindro', 'prisma_triangular', 'no_objetivo']
COLORS = ['rojo', 'verde', 'azul']
_CHANNEL_PERMS = ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def _load_subset_rows(root, subsets):
    from preproceso_compartido import PreprocessSpec, classifier_input
    root = Path(root)
    config = json.loads((root / 'exportacion.json').read_text(encoding='utf-8'))
    spec = PreprocessSpec(**{k: v for k, v in config['preprocessing'].items() if k != 'preprocessing_id'})
    with (root / 'manifiesto.csv').open(encoding='utf-8') as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [
        r for r in all_rows
        if r.get('archivo') and not r.get('motivo_exclusion') and r.get('subconjunto') in subsets
    ]
    if not rows:
        return [], [], np.empty((0, 64, 64, 6), np.float32), spec, config
    images = [cv2.imread(str(root / r['archivo'])) for r in rows]
    if any(i is None for i in images):
        raise ValueError(f'Imágenes ilegibles en subconjuntos {subsets}')
    x = np.stack([classifier_input(i, spec) for i in images])
    return rows, images, x, spec, config


def load_data(root):
    """Carga únicamente entrenamiento y validación (excluye externa_s11 y referencia_s10)."""
    rows, images, x, spec, config = _load_subset_rows(root, {'entrenamiento', 'validacion'})
    if not images:
        raise ValueError('Data vacío o sin muestras de entrenamiento/validación')
    return rows, images, x, spec, config


def load_external_data(root):
    """Carga la sesión externa apartada (p. ej. externa_s11) si fue exportada."""
    root = Path(root)
    config = json.loads((root / 'exportacion.json').read_text(encoding='utf-8'))
    ext = config.get('external_test')
    if not ext or not ext.get('folder'):
        return [], [], np.empty((0, 64, 64, 6), np.float32), ext
    rows, images, x, _, _ = _load_subset_rows(root, {ext['folder']})
    return rows, images, x, ext


def wilson(k, n):
    if n == 0:
        return [0., 1.]
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(center - half), float(center + half)]


def metrics(y, p):
    y = np.asarray(y, int)
    predicted = np.argmax(p, axis=1)
    labels = CLASSES if p.shape[1] == 4 else COLORS
    cm = np.zeros((len(labels), len(labels)), int)
    np.add.at(cm, (y, predicted), 1)
    precision = np.diag(cm) / np.maximum(1, cm.sum(0))
    recall = np.diag(cm) / np.maximum(1, cm.sum(1))
    f1 = 2 * precision * recall / np.maximum(1e-12, precision + recall)
    return {
        'accuracy': float(np.mean(y == predicted)) if len(y) else 0.0,
        'macro_f1': float(f1.mean()),
        'per_class': {
            c: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'n': int(cm[i].sum()),
                'recall_wilson95': wilson(int(cm[i, i]), int(cm[i].sum())),
            }
            for i, c in enumerate(labels)
        },
        'confusion': cm.tolist(),
        'n': int(len(y)),
        'accuracy_wilson95': wilson(int(np.sum(y == predicted)), int(len(y))),
    }


def breakdown(rows, y, p):
    """Desglose por sesión, color, tamaño y origen_recorte."""
    result = {}
    for field in ('sesion', 'color', 'tamano', 'origen_recorte'):
        if field == 'tamano':
            values = [
                '<48' if int(r[field]) < 48 else '48-96' if int(r[field]) < 96 else '>=96'
                for r in rows
            ]
        elif field == 'origen_recorte':
            values = [r.get('origen_recorte') or 'localizador_original' for r in rows]
        else:
            values = [r[field] for r in rows]
        arr = np.array(values)
        result[field] = {v: metrics(y[arr == v], p[arr == v]) for v in sorted(set(values))}
    return result


def evaluate_at_threshold(y, p, confidence, margin):
    """Evalúa tasa de falsas confirmaciones de forma a un par de umbrales fijo."""
    y = np.asarray(y, int)
    pred = p.argmax(1)
    ordered = np.sort(p, axis=1)
    accepted = (pred != 3) & (ordered[:, -1] >= confidence) & ((ordered[:, -1] - ordered[:, -2]) >= margin)
    n = int(accepted.sum())
    errors = int(((pred != y) & accepted).sum())
    positives = int((y != 3).sum())
    correct_pos = int(((pred == y) & accepted & (y != 3)).sum())
    return {
        'confidence': float(confidence),
        'margin': float(margin),
        'confirmed': n,
        'false_confirmations': errors,
        'rate': (errors / n) if n else None,
        'wilson95': wilson(errors, n),
        'positive_coverage': (correct_pos / positives) if positives else None,
        'positive_coverage_wilson95': wilson(correct_pos, positives),
    }


def choose_threshold(y, p):
    """Tasa = confirmaciones de forma errónea / todas las confirmaciones de forma.

    Selección exploratoria en la misma validación; no garantiza tasa poblacional.
    Sin confirmaciones no se afirma cumplir el objetivo.
    """
    pred = p.argmax(1)
    ordered = np.sort(p, axis=1)
    candidates = []
    for confidence in np.arange(.5, 1., .025):
        for margin in (0., .1, .2, .3):
            accepted = (pred != 3) & (ordered[:, -1] >= confidence) & ((ordered[:, -1] - ordered[:, -2]) >= margin)
            n = int(accepted.sum())
            errors = int(((pred != y) & accepted).sum())
            if n and errors / n <= .02:
                candidates.append((-n, errors / n, confidence, margin, errors))
    if not candidates:
        return {
            'confidence': 1., 'margin': 1., 'target_met': False, 'confirmed': 0,
            'false_confirmations': 0, 'wilson95': [0., 1.], 'rate': None, 'target': .02,
        }
    neg_n, rate_v, confidence, margin, errors = min(candidates)
    return {
        'confidence': float(confidence), 'margin': float(margin), 'target_met': True,
        'confirmed': -neg_n, 'false_confirmations': errors, 'rate': rate_v,
        'wilson95': wilson(errors, -neg_n), 'target': .02,
    }


def build_model(capacity=1, with_color=True):
    import keras
    from keras import layers
    inputs = keras.Input((64, 64, 6), name='entrada')
    x = inputs
    for i, f in enumerate((16, 32, 64)):
        x = layers.Conv2D(f * capacity, 3, padding='same', use_bias=False, name=f'conv{i}')(x)
        x = layers.BatchNormalization(epsilon=.001, momentum=.9, name=f'bn{i}')(x)
        x = layers.ReLU(name=f'relu{i}')(x)
        x = layers.MaxPooling2D(2, name=f'pool{i}')(x)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dropout(.3, name='dropout')(x)
    shape = layers.Dense(4, activation='softmax', name='dense')(x)
    outputs = {'forma': layers.Identity(name='forma')(shape)}
    if with_color:
        color = layers.Dense(3, activation='softmax', name='color_dense')(x)
        outputs['color'] = layers.Identity(name='color')(color)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(.001),
        loss={k: 'sparse_categorical_crossentropy' for k in outputs},
    )
    return model


def break_color_transform(image, rng):
    """Rompe la correlación color→forma (permutación de canales, cambio de tono o grises)."""
    mode = int(rng.integers(0, 3))
    if mode == 0:
        perm = _CHANNEL_PERMS[int(rng.integers(0, len(_CHANNEL_PERMS)))]
        return image[:, :, perm].copy()
    if mode == 1:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        delta = int(rng.integers(25, 156))
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + delta) % 180).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def augment(image, rng, *, break_color=False):
    """Fotometría + geometría antes del preprocesado; ``break_color`` rompe el color para forma."""
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), rng.uniform(.9, 1.1))
    mat[:, 2] += [rng.uniform(-.07, .07) * w, rng.uniform(-.07, .07) * h]
    out = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101).astype(np.float32) / 255
    out = np.clip((out - .5) * rng.uniform(.8, 1.2) + .5 + rng.uniform(-.12, .12), 0, 1)
    out = out ** rng.uniform(.8, 1.25)
    out = np.clip(out * rng.uniform(.80, 1.25, (1, 1, 3)), 0, 1)
    if rng.random() < .3:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(.3, 1.))
    if rng.random() < .3:
        eh, ew = max(1, int(.08 * h)), max(1, int(.08 * w))
        yy, xx = rng.integers(0, max(1, h - eh + 1)), rng.integers(0, max(1, w - ew + 1))
        out[yy : yy + eh, xx : xx + ew] = .5
    out_u8 = np.rint(out * 255).astype(np.uint8)
    if break_color:
        out_u8 = break_color_transform(out_u8, rng)
    return out_u8


def fit_one(
    images,
    x,
    rows,
    spec,
    train,
    val,
    *,
    seed=42,
    capacity=1,
    epochs=80,
    augmentation=True,
    with_color=True,
    color_break_prob=None,
):
    """Entrena un modelo.

    Si ``augmentation=True``, aplica aumentos rompe-color (permutación de canales,
    rotación de tono o grises) en ``color_break_prob`` de las muestras de cada época
    para independizar la cabeza de forma del color; cuando ``with_color=True``, esas
    muestras tienen peso 0 en la cabeza de color para no introducir etiquetas de tono
    falsas. Si ``val is None`` (modo final sin datos retenidos), entrena ``epochs``
    épocas completas sin parada temprana.
    """
    import keras
    from preproceso_compartido import classifier_input
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(seed)
    model = build_model(capacity, with_color)
    train = np.asarray(train, int)
    y = np.array([CLASSES.index(r['forma']) for r in rows])
    cy = np.array([COLORS.index(r['color']) if r['color'] in COLORS else 0 for r in rows])
    counts = np.bincount(y[train], minlength=4)
    cw = len(train) / (np.maximum(1, counts) * max(1, np.count_nonzero(counts)))
    positive = y[train] != 3
    cc = np.bincount(cy[train][positive], minlength=3)
    ccw = positive.sum() / (np.maximum(1, cc) * max(1, np.count_nonzero(cc)))
    targets = {'forma': y}
    weights = {'forma': cw[y].astype(np.float32)}
    if with_color:
        targets['color'] = cy
        weights['color'] = (ccw[cy] * (y != 3)).astype(np.float32)

    if color_break_prob is None:
        cb_prob = 0.50 if not with_color else 0.35
    else:
        cb_prob = float(color_break_prob)

    history, best, patience = [], (float('inf'), None, 0), 0
    for epoch in range(epochs):
        model.reset_metrics()
        if augmentation:
            broken_flags = rng.random(len(train)) < cb_prob
            tx = np.stack([
                classifier_input(augment(images[int(i)], rng, break_color=bool(brk)), spec)
                for i, brk in zip(train, broken_flags)
            ])
        else:
            broken_flags = np.zeros(len(train), dtype=bool)
            tx = x[train]

        # Train-on-batch evita crear un tf.data threadpool por época en equipos pequeños.
        order = rng.permutation(len(train))
        epoch_loss = None
        for start in range(0, len(train), 32):
            batch = order[start : start + 32]
            idx = train[batch]
            batch_weights = {k: v[idx].copy() for k, v in weights.items()}
            if with_color and augmentation:
                # Nunca entrenar la cabeza de color con muestras cuyo tono/canales se alteraron
                batch_weights['color'] = batch_weights['color'] * (~broken_flags[batch]).astype(np.float32)
            result = model.train_on_batch(
                tx[batch],
                {k: v[idx] for k, v in targets.items()},
                sample_weight=batch_weights,
                return_dict=True,
            )
            epoch_loss = float(result['loss'])

        if val is None or len(val) == 0:
            history.append({'epoch': epoch + 1, 'loss': epoch_loss, 'val_forma_loss': None})
            continue

        # Monitor solo CE de FORMA para comparar con/sin color de forma justa.
        probabilities = np.asarray(model(x[val], training=False)['forma'])
        loss = float(-np.log(np.clip(probabilities[np.arange(len(val)), y[val]], 1e-8, 1)).mean())
        history.append({'epoch': epoch + 1, 'loss': epoch_loss, 'val_forma_loss': loss})
        if loss < best[0] - 1e-4:
            best, patience = (loss, model.get_weights(), epoch + 1), 0
        else:
            patience += 1
        if patience >= 12:
            break

    if val is None or len(val) == 0:
        return model, history, None, None
    model.set_weights(best[1])
    p = np.asarray(model(x[val], training=False)['forma'])
    return model, history, metrics(y[val], p), p


def _evaluate_external(model, root, threshold, with_color):
    """Evalúa el modelo ya elegido sobre la sesión externa apartada (p. ej. externa_s11)."""
    ext_rows, _, ext_x, ext_meta = load_external_data(root)
    if not ext_rows:
        return None
    y_ext = np.array([CLASSES.index(r['forma']) for r in ext_rows])
    pred_out = model(ext_x, training=False)
    p_ext = np.asarray(pred_out['forma'])
    ext_report = {
        'session': ext_meta.get('session') if ext_meta else None,
        'folder': ext_meta.get('folder') if ext_meta else None,
        'n': len(ext_rows),
        'metrics': metrics(y_ext, p_ext),
        'breakdown': breakdown(ext_rows, y_ext, p_ext),
        'at_validation_thresholds': evaluate_at_threshold(
            y_ext, p_ext, threshold['confidence'], threshold['margin']
        ),
        'limitations': (
            ext_meta.get('note') if ext_meta else
            'Evaluación externa; revisar cobertura de colores y negativos.'
        ),
        'cannot_evaluate_blue': bool(ext_meta.get('cannot_evaluate_blue')) if ext_meta else None,
        'cannot_evaluate_false_positives': bool(ext_meta.get('cannot_evaluate_false_positives')) if ext_meta else None,
    }
    if with_color and 'color' in pred_out:
        pos_idx = np.where(y_ext != 3)[0]
        if len(pos_idx):
            cy_ext = np.array([COLORS.index(ext_rows[i]['color']) for i in pos_idx])
            cp_ext = np.asarray(pred_out['color'])[pos_idx]
            ext_report['color_metrics'] = metrics(cy_ext, cp_ext)
    return ext_report


def run_grid(
    root,
    output,
    zip_path,
    seeds=(42, 43, 44),
    capacities=(1, 2, 3),
    epochs=(60, 120),
    augmentations=(False, True),
    smoke=False,
):
    """Cuadrícula exhaustiva pequeña declarada: 72 ajustes por defecto; humo aparte."""
    import itertools
    import matplotlib.pyplot as plt
    rows, images, x, spec, config = load_data(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = np.array([i for i, r in enumerate(rows) if r['subconjunto'] == 'entrenamiento'])
    val = np.array([i for i, r in enumerate(rows) if r['subconjunto'] == 'validacion'])
    if not len(train) or not len(val):
        raise ValueError('Se requieren entrenamiento y validación')
    if smoke:
        return fit_one(images, x, rows, spec, train[:32], val[:16], epochs=2, augmentation=True)[2]
    if len(seeds) < 3:
        raise ValueError('La comparación requiere al menos tres semillas')
    results = []
    for capacity, n_epochs, aug, color, seed in itertools.product(capacities, epochs, augmentations, (False, True), seeds):
        model, history, score, p = fit_one(
            images, x, rows, spec, train, val,
            seed=seed, capacity=capacity, epochs=n_epochs, augmentation=aug, with_color=color,
        )
        row = {
            'capacity': capacity, 'epochs': n_epochs, 'augmentation': aug,
            'with_color': color, 'seed': seed, **score,
        }
        results.append(row)
        print({k: row[k] for k in ('capacity', 'epochs', 'augmentation', 'with_color', 'seed', 'macro_f1', 'accuracy')})
        (output / 'cuadricula.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

    # Regla pareada: color se conserva solo si mejora más que la variabilidad
    # entre semillas de las diferencias. En empate o perjuicio se usa sin color.
    candidates = []
    comparisons = []
    for cap, ep, aug in itertools.product(capacities, epochs, augmentations):
        matched = [r for r in results if (r['capacity'], r['epochs'], r['augmentation']) == (cap, ep, aug)]
        a = np.array([next(r['macro_f1'] for r in matched if r['seed'] == s and not r['with_color']) for s in seeds])
        b = np.array([next(r['macro_f1'] for r in matched if r['seed'] == s and r['with_color']) for s in seeds])
        delta = b - a
        variability = max(a.std(ddof=1), b.std(ddof=1), delta.std(ddof=1))
        keep = bool(delta.mean() > variability)
        comparisons.append({
            'capacity': cap, 'epochs': ep, 'augmentation': aug,
            'delta_mean': float(delta.mean()), 'delta_std': float(delta.std(ddof=1)),
            'variability_max': float(variability), 'keep_color': keep,
        })
        candidates.append((float((b if keep else a).mean()), cap, ep, aug, keep))
    _, cap, ep, aug, color = max(candidates)
    seed = seeds[0]  # fijada de antemano; no se selecciona la mejor semilla
    model, history, score, p = fit_one(
        images, x, rows, spec, train, val,
        seed=seed, capacity=cap, epochs=ep, augmentation=aug, with_color=color,
    )
    best_epoch = min(history, key=lambda h: h['val_forma_loss'])['epoch'] if history else ep
    y = np.array([CLASSES.index(r['forma']) for r in rows])
    threshold = choose_threshold(y[val], p)
    color_threshold = None
    color_score = None
    if color:
        positive = y[val] != 3
        cy = np.array([COLORS.index(rows[i]['color']) for i in val[positive]])
        cp = np.asarray(model(x[val][positive], training=False)['color'])
        color_threshold = choose_threshold(cy, cp)
        color_score = metrics(cy, cp)
    model.save(output / 'modelo.keras')
    (output / 'classes.json').write_text(json.dumps(CLASSES), encoding='utf-8')
    # Paridad sobre entradas reales de validación, sin fotos originales.
    np.savez_compressed(output / 'paridad.npz', x=x[val][:50])
    plt.figure()
    plt.plot([h['loss'] for h in history], label='entrenamiento')
    plt.plot([h['val_forma_loss'] for h in history], label='validación forma')
    plt.legend()
    plt.savefig(output / 'curvas.png')
    plt.close()
    plt.figure()
    plt.imshow(score['confusion'])
    plt.xticks(range(4), CLASSES, rotation=30)
    plt.yticks(range(4), CLASSES)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output / 'matriz.png')
    plt.close()

    # Comparación aleatoria: misma configuración, semilla y red; jamás elige modelo ni toca externa.
    originals = sorted({r['foto_original'] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(originals)
    held = set(originals[:max(1, round(.2 * len(originals)))])
    rv = np.array([i for i, r in enumerate(rows) if r['foto_original'] in held])
    rt = np.array([i for i, r in enumerate(rows) if r['foto_original'] not in held])
    _, _, random_score, _ = fit_one(
        images, x, rows, spec, rt, rv,
        seed=seed, capacity=cap, epochs=ep, augmentation=aug, with_color=color,
    )

    # Evaluación en externa_s11 SOLO AL FINAL, una vez elegido y guardado el modelo.
    external_eval = _evaluate_external(model, root, threshold, color)

    report = {
        'source': 'Google Colab',
        'training_mode': 'cuadricula_validacion_bloques',
        'no_holdout': False,
        'seed': seed,
        'data_zip_sha256': hashlib.sha256(Path(zip_path).read_bytes()).hexdigest(),
        'config': {
            'capacity': cap, 'epochs': ep, 'best_epoch': int(best_epoch),
            'augmentation': aug, 'with_color': color,
            'color_break_augmentation': bool(aug),
        },
        'splits': 'bloques M2d, margen 2 fotos; referencia s10 consumida; externa_s11 apartada (evaluada al final)',
        'export_config': config,
        'validation': score,
        'breakdown': breakdown([rows[i] for i in val], y[val], p),
        'thresholds': threshold,
        'color_thresholds': None if color_threshold is None else {k: color_threshold[k] for k in ('confidence', 'margin')},
        'color_validation': color_score,
        'color_threshold_selection': color_threshold,
        'color_thresholds_note': 'Elegidos solo en positivos de validación; sin validación de consenso temporal ni aceptación compuesta.',
        'color_comparison': comparisons,
        'grid': results,
        'history': history,
        'external_s11': external_eval,
        'baseline_M2d': {'validation_accuracy': .604, 'consumed_s10_accuracy': .335, 'comparable_protocol': False},
        'random_comparison': {
            'label': 'OPTIMISTA, con fuga; no se usa para elegir',
            'metrics': random_score,
            'structural': config['random_leakage'],
        },
        'status': (
            'exploratorio; evaluado en externa_s11 (sin azul ni negativos); '
            'cero validación física; intervalos por recorte no corrigen correlación temporal'
        ),
    }

    # Referencia consumida solo después de elegir y guardar el modelo.
    reference = []
    from preproceso_compartido import classifier_input
    for path in sorted((Path(root) / 'referencia_s10').glob('*/*.png')):
        reference.append((CLASSES.index(path.parent.name), classifier_input(cv2.imread(str(path)), spec)))
    if reference:
        rp = np.asarray(model(np.stack([v for _, v in reference]), training=False)['forma'])
        report['consumed_s10'] = metrics(np.array([y_i for y_i, _ in reference]), rp)

    (output / 'metricas.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def run_final_no_holdout(
    root,
    output,
    zip_path,
    *,
    grid_report_path,
    include_external=True,
    seed=None,
    epochs_override=None,
):
    """Entrenamiento FINAL con TODAS las sesiones («sin datos retenidos») para la demostración.

    Requisitos de honestidad:
    - Solo debe ejecutarse DESPUÉS de ``run_grid`` (lee su configuración ganadora y
      umbrales de validación de ``grid_report_path``).
    - Incluye ``entrenamiento`` + ``validacion`` (+ ``externa_s11`` si ``include_external=True``),
      por lo que NO produce una nueva evaluación independiente y queda rotulado
      explícitamente como «sin datos retenidos».
    """
    import matplotlib.pyplot as plt

    grid_report = json.loads(Path(grid_report_path).read_text(encoding='utf-8'))
    zip_sha = hashlib.sha256(Path(zip_path).read_bytes()).hexdigest()
    if grid_report.get('data_zip_sha256') != zip_sha:
        raise ValueError('El ZIP no coincide con el usado en la cuadrícula previa')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'modelo.keras').exists():
        raise FileExistsError(f'No se sobrescribe {output / "modelo.keras"}; usa otra carpeta SALIDA_FINAL')

    rows, images, x, spec, config = load_data(root)
    ext_rows, ext_images, ext_x, ext_meta = load_external_data(root) if include_external else ([], [], np.empty((0, 64, 64, 6), np.float32), None)

    all_rows = list(rows)
    all_images = list(images)
    all_x = x
    seen_ids = {r['id'] for r in all_rows}
    if ext_rows:
        new_ext = [(r, im, xi) for r, im, xi in zip(ext_rows, ext_images, ext_x) if r['id'] not in seen_ids]
        if new_ext:
            all_rows.extend(r for r, _, _ in new_ext)
            all_images.extend(im for _, im, _ in new_ext)
            all_x = np.concatenate([all_x, np.stack([xi for _, _, xi in new_ext])], axis=0)

    cfg = grid_report['config']
    cap = int(cfg['capacity'])
    aug = bool(cfg['augmentation'])
    color = bool(cfg['with_color'])
    use_seed = int(grid_report['seed'] if seed is None else seed)
    final_epochs = int(epochs_override if epochs_override is not None else max(15, int(cfg.get('best_epoch') or cfg['epochs'])))

    train_all = np.arange(len(all_rows))
    model, history, _, _ = fit_one(
        all_images, all_x, all_rows, spec, train_all, None,
        seed=use_seed, capacity=cap, epochs=final_epochs, augmentation=aug, with_color=color,
    )
    model.save(output / 'modelo.keras')
    (output / 'classes.json').write_text(json.dumps(CLASSES), encoding='utf-8')
    # 50 muestras reales para paridad Keras ↔ ONNX ↔ NumPy al importar
    step = max(1, len(all_x) // 50)
    np.savez_compressed(output / 'paridad.npz', x=all_x[::step][:50])
    plt.figure()
    plt.plot([h['loss'] for h in history], label='entrenamiento (todas las sesiones)')
    plt.legend()
    plt.savefig(output / 'curvas_final.png')
    plt.close()

    included_sessions = sorted({r['sesion'] for r in all_rows})
    report = {
        'source': 'Google Colab',
        'training_mode': 'entrenamiento_final_sin_datos_retenidos',
        'no_holdout': True,
        'label': 'SIN DATOS RETENIDOS — entrenado con todas las sesiones tras evaluar el modelo previo',
        'seed': use_seed,
        'data_zip_sha256': zip_sha,
        'config': {
            'capacity': cap, 'epochs': final_epochs, 'augmentation': aug,
            'with_color': color, 'color_break_augmentation': bool(aug),
        },
        'splits': (
            f'SIN DATOS RETENIDOS: entrenamiento+validacion'
            f'{"+" + ext_meta["folder"] if ext_rows and ext_meta else ""} '
            f'(n={len(all_rows)}, sesiones={included_sessions})'
        ),
        'included_sessions': included_sessions,
        'included_external': bool(ext_rows),
        'n_samples_total': len(all_rows),
        'export_config': config,
        'thresholds': grid_report['thresholds'],
        'color_thresholds': grid_report.get('color_thresholds'),
        'thresholds_note': 'Heredados de la validación de la cuadrícula previa (sin datos retenidos para re-calibrar).',
        'previous_model_validation': grid_report.get('validation'),
        'previous_model_external_s11': grid_report.get('external_s11'),
        'history': history,
        'status': (
            'sin_datos_retenidos; sin evaluación independiente adicional; '
            'métricas de referencia corresponden al modelo previo antes de incluir validación y externa_s11; '
            'cero validación física'
        ),
    }
    (output / 'metricas.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
