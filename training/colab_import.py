"""Importación M11 transaccional; exportadores M2/M2d y cargador real de la app."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def import_model(source, models, name, zip_path, verifier=True):
    from ai.cnn_classifier import CNNClassifier, NumpyBackend, OnnxBackend, self_check_input, sha256_file, COMPOUND_CONFIDENCE
    from app.contracts import CLASS_LABELS, COLORS
    from training.forma_color import FC_SPEC
    from training.model import folded_weights, save_onnx
    from training.fc_model import folded_weights_fc, save_onnx_fc
    import keras

    source, models, zip_path = map(Path, (source, models, zip_path))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name) or name in ('current','current_prev_antes_colab'):
        raise ValueError('Nombre de versión inválido o reservado')
    if (models/name).exists():
        raise FileExistsError(models/name)
    classes = json.loads((source/'classes.json').read_text(encoding='utf-8'))
    report = json.loads((source/'metricas.json').read_text(encoding='utf-8'))
    if classes != list(CLASS_LABELS):
        raise ValueError('Orden de clases distinto al contrato de la app')
    if report['source'] != 'Google Colab' or report['data_zip_sha256'] != sha256_file(zip_path):
        raise ValueError('La procedencia o la huella del ZIP no coincide')
    if report['export_config']['preprocessing'] != FC_SPEC.to_jsonable():
        raise ValueError('Preprocesado distinto del de la app')
    if not report.get('splits') or not isinstance(report.get('seed'),int):
        raise ValueError('Falta semilla o protocolo de división')
    model = keras.models.load_model(source/'modelo.keras',compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (64,64,6):
        raise ValueError('Se espera entrada 64×64×6')
    with_color = bool(report['config']['with_color'])
    with np.load(source/'paridad.npz', allow_pickle=False) as f:
        px = np.asarray(f['x'],np.float32)
    if px.ndim != 4 or px.shape[1:] != (64,64,6) or len(px)<50 or not np.isfinite(px).all():
        raise ValueError('Paridad requiere al menos 50 entradas finitas 64×64×6')
    px = px[:50]
    # Solo admite el grafo declarado: evita exportar silenciosamente una red distinta.
    expected = build_expected(model,with_color)
    for a,b in zip(model.get_weights(),expected.get_weights()):
        if a.shape != b.shape:
            raise ValueError('Arquitectura fuera del contrato M2d')
    expected.set_weights(model.get_weights())
    for head in ('forma','color') if with_color else ('forma',):
        if not np.allclose(model(px,training=False)[head],expected(px,training=False)[head],atol=1e-7,rtol=0):
            raise ValueError('El grafo no coincide con M2d')
    models.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='m11_',dir=models) as temp:
        staging = Path(temp)
        folder = staging/'current'
        folder.mkdir()
        weights = folded_weights_fc(model) if with_color else folded_weights(model)
        np.savez(folder/'weights.npz',**weights)
        (save_onnx_fc if with_color else save_onnx)(weights,folder/'model.onnx',64,6)
        reference = model(px,training=False)
        parity = {}
        for backend_name,backend in [('npz',NumpyBackend(folder/'weights.npz')),('onnx',OnnxBackend(folder/'model.onnx'))]:
            shape,color = backend.predict_heads(px)
            delta = float(np.max(np.abs(np.asarray(reference['forma'])-shape)))
            if with_color:
                delta = max(delta,float(np.max(np.abs(np.asarray(reference['color'])-color))))
            parity[backend_name] = delta
        if any(not np.isfinite(d) or d>1e-6 for d in parity.values()):
            raise ValueError(f'Exportación rechazada: paridad >1e-6: {parity}')
        check = model(self_check_input(64,6)[None],training=False)
        config = report['export_config']
        sessions = config['counts']
        no_holdout = bool(report.get('no_holdout') or report.get('training_mode') == 'entrenamiento_final_sin_datos_retenidos')
        train_sessions = (
            sorted(report['included_sessions'])
            if no_holdout and report.get('included_sessions')
            else sorted(sessions['entrenamiento']['sesion'])
        )
        limits = [
            'Sin validación física en hardware real. s10 consumida.',
            'Los umbrales por recorte no validan falsas confirmaciones temporales.',
        ]
        if no_holdout:
            limits.insert(
                0,
                'SIN DATOS RETENIDOS: entrenado con todas las sesiones (incluida externa_s11 tras evaluar el modelo previo); '
                'no tiene evaluación independiente adicional.',
            )
        else:
            limits.insert(
                0,
                'Prueba externa externa_s11 sin azul ni negativos (no evalúa azul ni falsos positivos).',
            )
        meta = {'schema_version':1,'version':name,'created_utc':datetime.now(timezone.utc).isoformat(),
                'classes':classes,'preprocessing':FC_SPEC.to_jsonable(),'input_shape':[64,64,6],
                'crop_margin':config['crop_margin'],'min_crop_px':config['min_crop_px'],
                'artifact':{'format':'onnx','file':'model.onnx','sha256':sha256_file(folder/'model.onnx')},
                'alternate_artifact':{'format':'npz','file':'weights.npz','sha256':sha256_file(folder/'weights.npz')},
                'thresholds':{k:report['thresholds'][k] for k in ('confidence','margin')},
                'profile':'final_nueve','exploratory':True,'final':False,'test_used':False,
                'no_holdout':no_holdout,
                'training_mode':report.get('training_mode','cuadricula_validacion_bloques'),
                'self_check':{'probs':np.asarray(check['forma'])[0].tolist()},
                'provenance':{'source':'Google Colab','seed':report['seed'],'data_zip_sha256':report['data_zip_sha256'],
                              'splits':report['splits'],'config':report['config'],'consumed_s10':True,
                              'no_holdout':no_holdout},
                'parity':parity,'consensus_recommended':{'n':3,'m':5},
                'sesiones_entrenamiento':train_sessions,
                'sesiones_seleccion':sorted(sessions['validacion']['sesion']),
                'sesiones_consumidas':['sesion_10'],
                'architecture':{'filters':[model.get_layer(f'conv{i}').filters for i in range(3)],
                                'pretrained':False,'params':int(model.count_params())},
                'limits':limits}
        if with_color:
            meta.update(color_classes=list(COLORS),compound_confidence=COMPOUND_CONFIDENCE,
                        color_thresholds=report['color_thresholds'])
            meta['self_check']['color_probs'] = np.asarray(check['color'])[0].tolist()
        (folder/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        for file in ('modelo.keras','classes.json','metricas.json'):
            shutil.copyfile(source/file,folder/file)
        CNNClassifier.load(folder)
        if verifier:
            root = Path(__file__).resolve().parents[1]
            subprocess.run([sys.executable,str(root/'scripts/verificar_modelo_forma_color.py'),
                            '--models-dir',str(staging),'--solo-carga','--out',str(folder/'verificacion_app.json')],check=True,cwd=root)
        # No tocar current hasta superar conversión, paridad, carga y honestidad.
        shutil.copytree(folder,models/name)
        ready = staging/'ready'
        shutil.copytree(folder,ready)
        current = models/'current'
        backup = models/'current_prev_antes_colab'
        if current.exists():
            index=1
            while backup.exists():
                backup=models/f'current_prev_antes_colab_{index:03d}'
                index+=1
            current.rename(backup)
        else:
            backup=None
        try:
            ready.rename(current)
        except Exception:
            if backup is not None:
                backup.rename(current)
            raise
    return {'version':name,'parity':parity,'backup':str(backup) if backup else None,'metadata':meta}


def build_expected(model, with_color):
    """Reconstrucción estricta de la arquitectura, incluida capacidad configurable."""
    from training.fc_model import build_fc_model
    import keras
    filters=tuple(model.get_layer(f'conv{i}').filters for i in range(3))
    expected=build_fc_model(filters=filters)
    if not with_color:
        expected=keras.Model(expected.input,{'forma':expected.get_layer('forma').output})
    return expected
