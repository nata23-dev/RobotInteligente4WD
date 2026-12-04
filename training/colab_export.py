"""Exportación M11/M11b: derivados locales, recuperación robusta opt-in, grupos M2d y auditoría."""
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time
import zipfile

import cv2
import numpy as np

from ai.preprocess import classifier_input, crop_from_box
from app.contracts import COLORS, SHAPES
from training.forma_color import FC_SPEC
from training.data import Sample, _sidecar, build_samples, vision_config_for
from training.fc_data import assign_folds, fold_split, make_blocks, read_block_split
from training.recorte_robusto import (
    build_contact_sheet,
    load_default_calibration,
    locate_robust,
)

LIMIT = 1_000_000_000
ZIP_LIMIT_BYTES = 80_000_000
ORIGIN_ORIGINAL = "localizador_original"
ORIGIN_ROBUST = "recuperado_robusto"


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


def external_folder_name(session_name: str) -> str:
    """Normaliza ``sesion_11`` → ``externa_s11`` para carpetas y manifiesto."""
    clean = str(session_name).strip()
    if clean.startswith('sesion_'):
        return 'externa_s' + clean[len('sesion_'):]
    return 'externa_' + clean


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


def audit_split(samples, assignment, block_of, external_samples=()):
    """Falla ante cualquier fuga, mezcla de externa o revisión no aceptada; solo devuelve agregados."""
    groups = {subset: [s for i, s in enumerate(samples) if assignment[i] == subset]
              for subset in ('entrenamiento', 'validacion')}
    for field in ('original', 'sha256'):
        if {getattr(s, field) for s in groups['entrenamiento']} & {getattr(s, field) for s in groups['validacion']}:
            raise ValueError(f'Fuga por {field}')
    train_blocks = {block_of[s.original] for s in groups['entrenamiento']}
    val_blocks = {block_of[s.original] for s in groups['validacion']}
    if train_blocks & val_blocks:
        raise ValueError('Fuga de bloque o ráfaga')
    _, _, neighbors = make_blocks(samples)
    forbidden = {o for b in val_blocks for o in neighbors.get(b, ())}
    if forbidden & {s.original for s in groups['entrenamiento']}:
        raise ValueError('Fuga por margen temporal')
    if any(s.review_state != 'aceptada' for s in list(samples) + list(external_samples)):
        raise ValueError('Muestra sin aceptar')
    ext_sessions = {s.session for s in external_samples}
    ext_originals = {s.original for s in external_samples}
    ext_shas = {s.sha256 for s in external_samples}
    pool_tv = groups['entrenamiento'] + groups['validacion']
    if ext_sessions & {s.session for s in pool_tv}:
        raise ValueError('Sesión externa mezclada en entrenamiento o validación')
    if ext_originals & {s.original for s in pool_tv}:
        raise ValueError('Foto externa mezclada en entrenamiento o validación')
    if ext_shas & {s.sha256 for s in pool_tv}:
        raise ValueError('Duplicado SHA-256 de foto externa en entrenamiento o validación')
    return {
        'original_overlap': 0,
        'sha256_overlap': 0,
        'block_overlap': 0,
        'temporal_margin_overlap': 0,
        'external_overlap': 0,
        'only_accepted': True,
    }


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


def _recover_missing_samples(source: Path, build, records: dict, *, calibration=None):
    """Recupera recortes positivos sin caja del localizador original usando ``locate_robust``.

    No toca ``training.data.locate`` ni ``ai/perception.py``. Devuelve
    ``(muestras_recuperadas, exclusiones_actualizadas, estadisticas)``.
    """
    from ai.perception import Perception
    from app.models import Frame

    cal, cal_source = (calibration, 'custom') if calibration is not None else load_default_calibration()
    sidecar = _sidecar(source)
    recovered: list[Sample] = []
    updated_excluded: dict[str, list[str]] = {}
    stats = {
        'enabled': True,
        'calibration_source': cal_source,
        'attempted': 0,
        'recovered_raw': 0,
        'still_missing': 0,
        'attempted_by_color': Counter(),
        'attempted_by_session': Counter(),
        'attempted_by_prev_reason': Counter(),
        'recovered_raw_by_color': Counter(),
        'recovered_raw_by_session': Counter(),
        'recovered_raw_by_prev_reason': Counter(),
        'still_missing_by_reason': Counter(),
        'still_missing_by_color_reason': Counter(),
    }

    for reason, originals in build.excluded.items():
        if not reason.startswith('sin_recorte:'):
            updated_excluded.setdefault(reason, []).extend(originals)
            continue
        prev_reason = reason[len('sin_recorte:'):]
        for original in originals:
            rec = records.get(original) or {}
            label = rec.get('shape')
            color = rec.get('color')
            # Solo positivos aceptados de cámara real con color válido; los negativos
            # sin candidato en locate no tienen figura a recuperar.
            if (
                rec.get('source') != 'camara_real'
                or rec.get('review_state') != 'aceptada'
                or label not in SHAPES
                or color not in COLORS
            ):
                updated_excluded.setdefault(reason, []).append(original)
                continue
            path = source / original
            if not path.is_file():
                updated_excluded.setdefault('archivo_ausente', []).append(original)
                continue
            data = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                updated_excluded.setdefault('no_decodificable', []).append(original)
                continue
            session = str(rec.get('session'))
            stats['attempted'] += 1
            stats['attempted_by_color'][color] += 1
            stats['attempted_by_session'][session] += 1
            stats['attempted_by_prev_reason'][prev_reason] += 1

            tr = (sidecar.get(original) or {}).get('transform') or {}
            cfg = vision_config_for(tr)
            margin = float(tr.get('crop_margin', cfg['crop_margin']))
            normalized = Perception(cfg).process(
                Frame(0, time.monotonic(), image, 0.0, 'offline', 'camara_real')
            ).normalized
            rr = locate_robust(normalized, cfg, color, calibration=cal, crop_margin=margin)
            if rr.box is None:
                stats['still_missing'] += 1
                stats['still_missing_by_reason'][rr.reason] += 1
                stats['still_missing_by_color_reason'][f'{color}:{rr.reason}'] += 1
                updated_excluded.setdefault(f'{reason}|robusto:{rr.reason}', []).append(original)
                continue

            crop, _ = crop_from_box(normalized, rr.box, margin)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            digest = hashlib.sha256(data).hexdigest()
            sample = Sample(
                original=original,
                session=session,
                label=label,
                color=str(color),
                box=rr.box,
                box_source=ORIGIN_ROBUST,
                crop_margin=margin,
                crop_px=int(min(crop.shape[:2])),
                brightness=float(gray.mean()),
                sha256=digest,
                captured_utc=rec.get('captured_utc'),
                review_state=str(rec.get('review_state')),
                flags=tuple(rec.get('flags') or ()),
                index_in_photo=0,
                normalized=None,
                x=classifier_input(crop, FC_SPEC),
                crop=crop,
                image_shape=tuple(int(v) for v in normalized.shape[:2]),
            )
            recovered.append(sample)
            stats['recovered_raw'] += 1
            stats['recovered_raw_by_color'][color] += 1
            stats['recovered_raw_by_session'][session] += 1
            stats['recovered_raw_by_prev_reason'][prev_reason] += 1

    return recovered, updated_excluded, stats


def _origin_of(sample) -> str:
    return ORIGIN_ROBUST if getattr(sample, 'box_source', '') == ORIGIN_ROBUST else ORIGIN_ORIGINAL


def _empty_bucket() -> dict:
    return {
        'clase': Counter(),
        'forma_color': Counter(),
        'sesion': Counter(),
        'origen_recorte': Counter(),
        'color_por_origen': Counter(),
    }


def _record_bucket(bucket: dict, sample) -> None:
    orig = _origin_of(sample)
    bucket['clase'][sample.label] += 1
    bucket['forma_color'][f'{sample.label} {sample.color}'] += 1
    bucket['sesion'][sample.session] += 1
    bucket['origen_recorte'][orig] += 1
    bucket['color_por_origen'][f'{sample.color}|{orig}'] += 1


def _freeze_counts(counts: dict) -> dict:
    return {
        subset: {k: dict(sorted(v.items())) for k, v in bucket.items()}
        for subset, bucket in counts.items()
    }


def export(
    source,
    output,
    evidence,
    min_crop_px=24,
    seed=42,
    *,
    recover_robust=False,
    external_session=None,
    calibration=None,
    contact_sheet=True,
):
    """Evita sobresuscripción de OpenCV offline sin cambiar límites de frescura."""
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(seed)
        return _export(
            source,
            output,
            evidence,
            min_crop_px,
            seed,
            recover_robust=recover_robust,
            external_session=external_session,
            calibration=calibration,
            contact_sheet=contact_sheet,
        )
    finally:
        cv2.setNumThreads(threads)


def _export(
    source,
    output,
    evidence,
    min_crop_px=24,
    seed=42,
    *,
    recover_robust=False,
    external_session=None,
    calibration=None,
    contact_sheet=True,
):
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
    build = build_samples(
        source,
        'final_nueve',
        FC_SPEC,
        keep_normalized=False,
        with_out_of_profile=False,
        accepted_only=True,
        exclude_unreviewed_sessions=False,
        context_margin=.12,
    )

    from dataset.labels import resolve
    records = {r['original']: r for r in resolve(source).records}

    all_samples = list(build.samples)
    excluded_map = dict(build.excluded)
    recovery_stats = {'enabled': False}
    if recover_robust:
        recovered_samples, excluded_map, recovery_stats = _recover_missing_samples(
            source, build, records, calibration=calibration
        )
        all_samples.extend(recovered_samples)

    # Copia autónoma del código exacto de la app: sustituye solo crop_bounds,
    # función que classifier_input no utiliza. Se quita el helper de recorte.
    original_code = (Path(__file__).resolve().parents[1] / 'ai/preprocess.py').read_text(encoding='utf-8')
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

    # Aplicar filtros de calidad idénticos a M11 (separando externa si se indicó)
    ext_name = external_folder_name(external_session) if external_session else None
    accepted_pool, accepted_ext, rows, seen, deltas = [], [], [], set(), []
    quality_by_origin = defaultdict(Counter)
    recovered_accepted_all = []
    for sample in all_samples:
        origin = _origin_of(sample)
        reason = quality(sample, min_crop_px)
        crop_sha = hashlib.sha256(sample.crop.tobytes() + str(sample.crop.shape).encode()).hexdigest()
        if not reason and crop_sha in seen:
            reason = 'duplicado_exacto_recorte'
        if not reason:
            seen.add(crop_sha)
            quality_by_origin[origin]['aceptado'] += 1
            if external_session and sample.session == external_session:
                accepted_ext.append(sample)
            else:
                accepted_pool.append(sample)
            if origin == ORIGIN_ROBUST:
                recovered_accepted_all.append(sample)
        else:
            quality_by_origin[origin][reason] += 1
        gray = cv2.cvtColor(sample.crop, cv2.COLOR_BGR2GRAY)
        rows.append({
            'id': sample.key,
            'foto_original': sample.original,
            'sesion': sample.session,
            'bloque': '',
            'forma': sample.label,
            'color': sample.color,
            'origen_recorte': origin,
            'subconjunto': '',
            'caja': json.dumps(sample.box),
            'tamano': sample.crop_px,
            'brillo': sample.brightness,
            'nitidez': float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            'motivo_exclusion': reason,
            'archivo': '',
            'sha256_original': sample.sha256,
        })

    # Comprobar si existe división oficial M0d por bloques habilitada
    m0d_assignment, m0d_reasons = read_block_split(source)
    if m0d_assignment is not None:
        m0d_map = {'train': 'entrenamiento', 'validation': 'validacion', 'test': 'purgado'}
        blocks_list, blocks, _ = make_blocks(accepted_pool)
        assignment = {
            i: m0d_map.get(m0d_assignment.get(s.original, 'purgado'), 'purgado')
            for i, s in enumerate(accepted_pool)
        }
        val_counts = Counter(accepted_pool[i].label for i, sub in assignment.items() if sub == 'validacion')
        train_counts = Counter(accepted_pool[i].label for i, sub in assignment.items() if sub == 'entrenamiento')
        split_info = {
            'source': 'split_sessions_m0d',
            'fold': None,
            'minimum_deficit': sum(max(0, 15 - val_counts[c]) for c in ('cubo', 'cilindro', 'prisma_triangular')),
            'missing_train_classes': sum(train_counts[c] == 0 for c in ('cubo', 'cilindro', 'prisma_triangular', 'no_objetivo')),
            'margin_photos': 2,
        }
    else:
        assignment, blocks, split_info = split_groups(accepted_pool, seed)
        split_info['source'] = 'bloques_m2d'
        split_info['split_sessions_not_used_reasons'] = m0d_reasons

    margins = sorted({s.crop_margin for s in accepted_pool + accepted_ext})
    if len(margins) != 1:
        raise ValueError(f'Márgenes de recorte incompatibles: {margins}')
    audit = audit_split(accepted_pool, assignment, blocks, external_samples=accepted_ext)
    if split_info['minimum_deficit'] or split_info['missing_train_classes']:
        raise ValueError(f'No hay bloques suficientes para ≥15 recortes por forma y todas las clases en entrenamiento: {split_info}')

    by_key_pool = {s.key: i for i, s in enumerate(accepted_pool)}
    by_key_ext = {s.key: s for s in accepted_ext}
    bucket_names = ['entrenamiento', 'validacion', 'referencia_s10']
    if ext_name:
        bucket_names.append(ext_name)
    counts = {k: _empty_bucket() for k in bucket_names}

    for row in rows:
        if row['motivo_exclusion']:
            continue
        key = row['id']
        if key in by_key_ext:
            s = by_key_ext[key]
            name = hashlib.sha256(s.key.encode()).hexdigest()[:24] + '.png'
            row.update(bloque=f'EXTERNA|{s.session}', subconjunto=ext_name, archivo=f'{ext_name}/{s.label}/{name}')
            path = data / row['archivo']
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), s.crop):
                raise IOError(path)
            _record_bucket(counts[ext_name], s)
            continue

        i = by_key_pool[key]
        s = accepted_pool[i]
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
            _record_bucket(counts[subset], s)
            if len(deltas) < 50:
                deltas.append(float(np.max(np.abs(classifier_input(s.crop, FC_SPEC) - shared.classifier_input(s.crop, shared_spec)))))
        if s.session == 'sesion_10':
            # Duplicación deliberada para referencia CONSUMIDA, nunca selección.
            path = data / 'referencia_s10' / s.label / (hashlib.sha256(s.key.encode()).hexdigest()[:24] + '.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), s.crop)
            _record_bucket(counts['referencia_s10'], s)

    for reason, originals in excluded_map.items():
        for original in originals:
            record = records.get(original, {})
            rows.append({
                'id': original,
                'foto_original': original,
                'sesion': record.get('session', ''),
                'bloque': '',
                'forma': record.get('shape', ''),
                'color': record.get('color', ''),
                'origen_recorte': '',
                'subconjunto': '',
                'caja': '',
                'tamano': '',
                'brillo': '',
                'nitidez': '',
                'motivo_exclusion': reason,
                'archivo': '',
                'sha256_original': '',
            })

    fields = [
        'id', 'foto_original', 'sesion', 'bloque', 'forma', 'color',
        'origen_recorte', 'subconjunto', 'caja', 'tamano', 'brillo', 'nitidez',
        'motivo_exclusion', 'archivo', 'sha256_original',
    ]
    with (data / 'manifiesto.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Hoja de contacto obligatoria de validación visual si hubo recuperación robusta
    contact_sheet_info = None
    if recover_robust and contact_sheet and recovered_accepted_all:
        contact_sheet_info = build_contact_sheet(
            recovered_accepted_all,
            evidence / 'hoja_contacto_recuperados.png',
            seed=seed,
            total=90,
            min_green=35,
            min_blue=35,
        )

    # Comparación estructural aleatoria foto a foto (solo pool, sin externa; sin entrenar localmente).
    rng = np.random.default_rng(seed)
    originals = sorted({s.original for i, s in enumerate(accepted_pool) if assignment[i] != 'purgado'})
    rng.shuffle(originals)
    val_o = set(originals[:max(1, round(.2 * len(originals)))])
    train_blocks = {blocks[o] for o in originals if o not in val_o}
    contaminated = sum(blocks[o] in train_blocks for o in val_o)

    frozen_counts = _freeze_counts(counts)
    # Declaración explícita de combinaciones forma×color escasas (<15 en val o <30 en train)
    scarce_combos = {}
    for sh in SHAPES:
        for col in COLORS:
            combo_key = f'{sh} {col}'
            n_tr = frozen_counts['entrenamiento']['forma_color'].get(combo_key, 0)
            n_va = frozen_counts['validacion']['forma_color'].get(combo_key, 0)
            if n_va < 15 or n_tr < 30:
                scarce_combos[combo_key] = {'entrenamiento': n_tr, 'validacion': n_va}

    if recover_robust:
        rec_accepted_by_color = Counter(s.color for s in recovered_accepted_all)
        rec_accepted_by_ses = Counter(s.session for s in recovered_accepted_all)
        recovery_summary = {
            'enabled': True,
            'calibration_source': recovery_stats['calibration_source'],
            'attempted': recovery_stats['attempted'],
            'recovered_raw': recovery_stats['recovered_raw'],
            'recovered_quality_ok': len(recovered_accepted_all),
            'still_missing': recovery_stats['still_missing'],
            'attempted_by_color': dict(sorted(recovery_stats['attempted_by_color'].items())),
            'attempted_by_session': dict(sorted(recovery_stats['attempted_by_session'].items())),
            'attempted_by_prev_reason': dict(sorted(recovery_stats['attempted_by_prev_reason'].items())),
            'recovered_raw_by_color': dict(sorted(recovery_stats['recovered_raw_by_color'].items())),
            'recovered_raw_by_session': dict(sorted(recovery_stats['recovered_raw_by_session'].items())),
            'recovered_raw_by_prev_reason': dict(sorted(recovery_stats['recovered_raw_by_prev_reason'].items())),
            'recovered_quality_ok_by_color': dict(sorted(rec_accepted_by_color.items())),
            'recovered_quality_ok_by_session': dict(sorted(rec_accepted_by_ses.items())),
            'still_missing_by_reason': dict(sorted(recovery_stats['still_missing_by_reason'].items())),
            'still_missing_by_color_reason': dict(sorted(recovery_stats['still_missing_by_color_reason'].items())),
            'quality_by_origin': {k: dict(sorted(v.items())) for k, v in quality_by_origin.items()},
            'contact_sheet': contact_sheet_info,
            'bias_risk': (
                'Los recortes con origen_recorte=recuperado_robusto se obtuvieron con segmentación '
                'CIELAB/k-means y prior de etiqueta humana; sus encuadres o iluminación podrían diferir '
                'de los que produzca el detector HSV en vivo durante la demostración.'
            ),
        }
    else:
        recovery_summary = {
            'enabled': False,
            'quality_by_origin': {k: dict(sorted(v.items())) for k, v in quality_by_origin.items()},
        }

    if ext_name:
        ext_colors = Counter(s.color for s in accepted_ext if s.label != 'no_objetivo')
        ext_neg = sum(1 for s in accepted_ext if s.label == 'no_objetivo')
        missing_colors = [c for c in COLORS if ext_colors.get(c, 0) == 0]
        ext_info = {
            'session': external_session,
            'folder': ext_name,
            'n_crops': len(accepted_ext),
            'by_class': dict(sorted(Counter(s.label for s in accepted_ext).items())),
            'by_color_positives': {c: ext_colors.get(c, 0) for c in COLORS},
            'n_negatives': ext_neg,
            'by_origin': dict(sorted(Counter(_origin_of(s) for s in accepted_ext).items())),
            'missing_colors': missing_colors,
            'cannot_evaluate_blue': ext_colors.get('azul', 0) == 0,
            'cannot_evaluate_false_positives': ext_neg == 0,
            'note': (
                f'Prueba externa ({external_session}) apartada de entrenamiento, validación y selección. '
                f'Limitación honesta: faltan colores {missing_colors} y negativos={ext_neg}; '
                'no evalúa azul ni tasa de falsos positivos.'
            ),
        }
    else:
        ext_info = None

    summary = {
        'counts': frozen_counts,
        'scarce_combos': scarce_combos,
        'exclusions': dict(sorted(Counter(r['motivo_exclusion'] for r in rows if r.get('motivo_exclusion')).items())),
        'split': split_info,
        'audit': audit,
        'seed': seed,
        'min_crop_px': min_crop_px,
        'crop_margin': margins[0],
        'preprocessing': FC_SPEC.to_jsonable(),
        'dataset_before': before,
        'parity': {'n': len(deltas), 'max_abs_delta': max(deltas, default=None)},
        'recovery': recovery_summary,
        'external_test': ext_info,
        'random_leakage': {
            'label': 'OPTIMISTA, con fuga; no se usa para elegir',
            'validation_originals': len(val_o),
            'validation_originals_sharing_training_block': contaminated,
            'fraction': contaminated / max(1, len(val_o)),
            'training_metrics': 'pendiente de Colab',
        },
        'reference': 's10 consumida, incluida también en el pool; NO independiente',
        'quality_policy': {'aspect': [.35, 2.85], 'min_geometric_fill': .18, 'reject_border': True},
        'future_external_test': (
            f'{external_session} apartada en Data/{ext_name}/ (sin azul ni negativos)'
            if ext_name else 'sesión externa: no configurada'
        ),
    }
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
    if summary['zip']['bytes'] > ZIP_LIMIT_BYTES:
        raise RuntimeError(
            f'El ZIP ({summary["zip"]["bytes"]} B) supera el objetivo de {ZIP_LIMIT_BYTES // 1_000_000} MB; '
            'revisar sin borrar derivados'
        )
    (evidence / 'exportacion_resumen.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
