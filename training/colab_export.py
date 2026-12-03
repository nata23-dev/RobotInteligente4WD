"""Exportación M11: derivados locales, grupos M2d y auditoría de solo lectura."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import zipfile

import cv2
import numpy as np

from ai.preprocess import classifier_input, crop_from_box
from training.forma_color import FC_SPEC
from training.data import build_samples
from training.fc_data import make_blocks, assign_folds, fold_split

LIMIT = 1_000_000_000


def fingerprint(root):
    """Huella del contenido y rutas; nunca recupera ni repara el dataset."""
    root = Path(root)
    files = sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    total = sum(p.stat().st_size for p in files)
    if total > LIMIT:
        raise ValueError(f'Dataset de {total} bytes supera el límite de 1 GB')
    rows = [(p.relative_to(root).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()
    return {'sha256': digest, 'bytes': total, 'files': len(rows)}


def snapshot(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ValueError('La instantánea debe estar fuera del dataset')
    before = fingerprint(source)
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    if fingerprint(target) != before:
        raise RuntimeError('La copia no coincide con el origen')
    for p in target.rglob('*'):
        if p.is_file():
            p.chmod(0o444)
    return before


def split_groups(samples, seed=42, minimum=15):
    """Elige el pliegue ~20% más próximo; no usa imágenes ni métricas del modelo."""
    blocks, block_of, neighbors = make_blocks(samples)
    folds = assign_folds(samples, blocks, k=5, seed=seed)
    candidates = []
    for fold in range(5):
        train, val, purged = fold_split(samples, block_of, folds, neighbors, fold)
        counts = Counter(samples[i].label for i in val)
        deficit = sum(max(0, minimum - counts[c]) for c in ('cubo', 'cilindro', 'prisma_triangular'))
        train_counts = Counter(samples[i].label for i in train)
        missing = sum(train_counts[c] == 0 for c in ('cubo', 'cilindro', 'prisma_triangular', 'no_objetivo'))
        candidates.append(((missing, deficit, abs(len(val)/max(1, len(train)+len(val))-.2), fold), train, val, purged))
    score, train, val, purged = min(candidates)
    assignment = {i: subset for subset, indices in [('entrenamiento', train), ('validacion', val), ('purgado', purged)] for i in indices}
    return assignment, block_of, {'fold': score[-1], 'minimum_deficit': score[1], 'missing_train_classes': score[0], 'margin_photos': 2}


def audit_split(samples, assignment, block_of):
    """Falla ante cualquier fuga o revisión no aceptada; solo devuelve agregados."""
    groups = {subset: [s for i,s in enumerate(samples) if assignment[i] == subset]
              for subset in ('entrenamiento','validacion')}
    for field in ('original','sha256'):
        if {getattr(s,field) for s in groups['entrenamiento']} & {getattr(s,field) for s in groups['validacion']}:
            raise ValueError(f'Fuga por {field}')
    train_blocks = {block_of[s.original] for s in groups['entrenamiento']}
    val_blocks = {block_of[s.original] for s in groups['validacion']}
    if train_blocks & val_blocks:
        raise ValueError('Fuga de bloque o ráfaga')
    _,_,neighbors = make_blocks(samples)
    forbidden = {o for b in val_blocks for o in neighbors.get(b,())}
    if forbidden & {s.original for s in groups['entrenamiento']}:
        raise ValueError('Fuga por margen temporal')
    if any(s.review_state != 'aceptada' for s in samples):
        raise ValueError('Muestra sin aceptar')
    return {'original_overlap':0, 'sha256_overlap':0, 'block_overlap':0,
            'temporal_margin_overlap':0, 'only_accepted':True}


def quality(sample, min_crop_px=24):
    x, y, w, h = sample.box
    height, width = sample.image_shape
    if x <= 0 or y <= 0 or x+w >= width or y+h >= height:
        return 'caja_toca_borde'
    _, bounds = crop_from_box(np.zeros((height, width, 3), np.uint8), sample.box, sample.crop_margin)
    if bounds[0] == 0 or bounds[1] == 0 or bounds[2] == width or bounds[3] == height:
        return 'recorte_toca_borde'
    if not .35 <= w / max(1, h) <= 2.85:
        return 'aspecto_invalido'
    # Relleno geométrico: área de caja / área del cuadrado previo a resize.
    # No es ocupación de una máscara; no modifica ni reinterpreta el detector.
    fill = (w*h) / max(sample.crop.shape[:2])**2
    if fill < .18:
        return 'relleno_geometrico_invalido'
    if sample.crop_px < min_crop_px:
        return 'menor_min_crop_px'
    return ''


def export(source, output, evidence, min_crop_px=24, seed=42):
    """Evita sobresuscripción de OpenCV offline sin cambiar límites de frescura."""
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(seed)
        return _export(source, output, evidence, min_crop_px, seed)
    finally:
        cv2.setNumThreads(threads)


def _export(source, output, evidence, min_crop_px=24, seed=42):
    source, output, evidence = map(Path, (source, output, evidence))
    for target in (output.resolve(), evidence.resolve()):
        if target == source.resolve() or source.resolve() in target.parents:
            raise ValueError('Las salidas deben quedar fuera del dataset')
    if not 8 <= min_crop_px <= 1024:
        raise ValueError('min_crop_px debe estar entre 8 y 1024')
    before = fingerprint(source)
    if output.exists():
        raise FileExistsError(f'No se sobrescribe {output}')
    data = output / 'Data'
    data.mkdir(parents=True)
    evidence.mkdir(parents=True, exist_ok=True)
    build = build_samples(source, 'final_nueve', FC_SPEC, keep_normalized=False,
                          with_out_of_profile=False, accepted_only=True,
                          exclude_unreviewed_sessions=False, context_margin=.12)
    # Copia autónoma del código exacto de la app: sustituye solo crop_bounds,
    # función que classifier_input no utiliza. Se quita el helper de recorte.
    original_code = (Path(__file__).resolve().parents[1]/'ai/preprocess.py').read_text(encoding='utf-8')
    start = original_code.index('def crop_from_box(')
    end = original_code.index('@dataclass(frozen=True)', start)
    shared_code = original_code[:start] + original_code[end:]
    shared_code = shared_code.replace('from ai.transforms import crop_bounds', '# Autónomo: sin imports del repositorio')
    (data / 'preproceso_compartido.py').write_text(shared_code, encoding='utf-8')
    shutil.copyfile(Path(__file__).with_name('colab_runtime.py'), data / 'colab_runtime.py')
    import sys
    spec = importlib.util.spec_from_file_location('m11_shared', data / 'preproceso_compartido.py')
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)
    shared_spec = shared.spec_from_jsonable(FC_SPEC.to_jsonable())
    accepted, rows, seen, deltas = [], [], set(), []
    for sample in build.samples:
        reason = quality(sample, min_crop_px)
        crop_sha = hashlib.sha256(sample.crop.tobytes() + str(sample.crop.shape).encode()).hexdigest()
        if not reason and crop_sha in seen:
            reason = 'duplicado_exacto_recorte'
        if not reason:
            seen.add(crop_sha)
            accepted.append(sample)
        gray = cv2.cvtColor(sample.crop, cv2.COLOR_BGR2GRAY)
        rows.append({'id': sample.key, 'foto_original': sample.original, 'sesion': sample.session,
                     'bloque': '', 'forma': sample.label, 'color': sample.color, 'subconjunto': '',
                     'caja': json.dumps(sample.box), 'tamano': sample.crop_px,
                     'brillo': sample.brightness, 'nitidez': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                     'motivo_exclusion': reason, 'archivo': '', 'sha256_original': sample.sha256})
    assignment, blocks, split_info = split_groups(accepted, seed)
    margins = sorted({s.crop_margin for s in accepted})
    if len(margins) != 1:
        raise ValueError(f'Márgenes de recorte incompatibles: {margins}')
    audit = audit_split(accepted, assignment, blocks)
    if split_info['minimum_deficit'] or split_info['missing_train_classes']:
        raise ValueError(f'No hay bloques suficientes para ≥15 recortes por forma y todas las clases en entrenamiento: {split_info}')
    by_key = {s.key: i for i, s in enumerate(accepted)}
    counts = {k: {'clase': Counter(), 'forma_color': Counter(), 'sesion': Counter()} for k in ('entrenamiento', 'validacion', 'referencia_s10')}
    for row in rows:
        if row['motivo_exclusion']:
            continue
        i = by_key[row['id']]
        s = accepted[i]
        subset = assignment[i]
        row.update(bloque=blocks[s.original], subconjunto=subset)
        if subset == 'purgado':
            row['motivo_exclusion'] = 'margen_temporal'
        else:
            name = hashlib.sha256(s.key.encode()).hexdigest()[:24] + '.png'
            row['archivo'] = f'{subset}/{s.label}/{name}'
            path = data / row['archivo']
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), s.crop):
                raise IOError(path)
            for key, value in [('clase', s.label), ('forma_color', f'{s.label} {s.color}'), ('sesion', s.session)]:
                counts[subset][key][value] += 1
            if len(deltas) < 50:
                deltas.append(float(np.max(np.abs(classifier_input(s.crop, FC_SPEC) - shared.classifier_input(s.crop, shared_spec)))))
        if s.session == 'sesion_10':
            # Duplicación deliberada para referencia CONSUMIDA, nunca selección.
            path = data / 'referencia_s10' / s.label / (hashlib.sha256(s.key.encode()).hexdigest()[:24]+'.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), s.crop)
            for key, value in [('clase', s.label), ('forma_color', f'{s.label} {s.color}'), ('sesion', s.session)]:
                counts['referencia_s10'][key][value] += 1
    from dataset.labels import resolve
    records = {r['original']: r for r in resolve(source).records}
    for reason, originals in build.excluded.items():
        for original in originals:
            record = records.get(original,{})
            rows.append({'id':original, 'foto_original': original, 'sesion':record.get('session',''),
                         'forma':record.get('shape',''), 'color':record.get('color',''),
                         'motivo_exclusion': reason})
    fields = ['id','foto_original','sesion','bloque','forma','color','subconjunto','caja','tamano','brillo','nitidez','motivo_exclusion','archivo','sha256_original']
    with (data / 'manifiesto.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Comparación estructural aleatoria foto a foto (sin entrenar localmente).
    rng = np.random.default_rng(seed)
    originals = sorted({s.original for i,s in enumerate(accepted) if assignment[i] != 'purgado'})
    rng.shuffle(originals)
    val_o = set(originals[:max(1, round(.2*len(originals)))])
    train_blocks = {blocks[o] for o in originals if o not in val_o}
    contaminated = sum(blocks[o] in train_blocks for o in val_o)
    summary = {'counts': counts, 'exclusions': dict(Counter(r['motivo_exclusion'] for r in rows if r.get('motivo_exclusion'))),
               'split': split_info, 'audit':audit, 'seed': seed, 'min_crop_px': min_crop_px, 'crop_margin': margins[0],
               'preprocessing': FC_SPEC.to_jsonable(), 'dataset_before': before,
               'parity': {'n': len(deltas), 'max_abs_delta': max(deltas, default=None)},
               'random_leakage': {'label': 'OPTIMISTA, con fuga; no se usa para elegir', 'validation_originals': len(val_o),
                                  'validation_originals_sharing_training_block': contaminated,
                                  'fraction': contaminated/max(1,len(val_o)), 'training_metrics': 'pendiente de Colab'},
               'reference': 's10 consumida, incluida también en el pool; NO independiente',
               'quality_policy': {'aspect': [.35,2.85], 'min_geometric_fill': .18, 'reject_border': True},
               'future_external_test': 'sesión A: no disponible ni utilizada'}
    if len(deltas) < 50 or max(deltas) > 1e-6:
        raise RuntimeError(f'Paridad de preprocesado insuficiente: {summary["parity"]}')
    summary['dataset_after'] = fingerprint(source)
    if summary['dataset_after'] != before:
        raise RuntimeError('El dataset cambió durante la exportación')
    (data / 'exportacion.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    archive = output / 'Data_colab.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(data.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p, p.relative_to(output))
    summary['zip'] = {'bytes': archive.stat().st_size, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}
    if summary['zip']['bytes'] > 60_000_000:
        raise RuntimeError('El ZIP supera el objetivo de 60 MB; revisar sin borrar derivados')
    (evidence / 'exportacion_resumen.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
