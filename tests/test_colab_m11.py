"""M11: fixtures sintéticos temporales; no se abre el dataset real."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from training.colab_export import fingerprint, quality, split_groups, export
from training.colab_runtime import choose_threshold, metrics, wilson
from training.data import Sample
from app.contracts import CLASS_LABELS


def fixtures():
    rng=np.random.default_rng(7)
    samples=[]
    for label in CLASS_LABELS:
        for i in range(80):
            image=rng.integers(10,240,(40,40,3),dtype=np.uint8)
            samples.append(Sample(original=f'images/{label}/{i}.png',session='sesion_fixture',label=label,
                color='rojo',box=(30,30,32,32),box_source='percepcion',crop_margin=.12,crop_px=40,
                brightness=float(image.mean()),sha256=f'{label}_{i}',
                captured_utc=(datetime(2026,1,1,tzinfo=timezone.utc)+timedelta(seconds=i*10)).isoformat(),
                review_state='aceptada',flags=(),crop=image,image_shape=(100,100)))
    return samples


class ExportTests(unittest.TestCase):
    def test_groups_no_original_block_or_digest_leakage(self):
        samples=fixtures()
        samples[80].sha256=samples[0].sha256
        assignment,blocks,info=split_groups(samples)
        for key in ('original','sha256'):
            groups={subset:{getattr(samples[i],key) for i in assignment if assignment[i]==subset} for subset in ('entrenamiento','validacion')}
            self.assertFalse(groups['entrenamiento'] & groups['validacion'])
        train={blocks[samples[i].original] for i in assignment if assignment[i]=='entrenamiento'}
        val={blocks[samples[i].original] for i in assignment if assignment[i]=='validacion'}
        self.assertFalse(train & val)
        self.assertEqual(info['minimum_deficit'],0)
        self.assertEqual(split_groups(samples)[0],assignment)

    def test_burst_and_derivatives_stay_together(self):
        samples=fixtures()
        for s in samples:
            s.captured_utc='2026-01-01T00:00:00+00:00'
        _,blocks,_=split_groups(samples)
        for label in CLASS_LABELS:
            self.assertEqual(len({blocks[s.original] for s in samples if s.label==label}),1)

    def test_quality_reasons(self):
        s=fixtures()[0]
        self.assertEqual(quality(s),'')
        s.box=(0,5,32,32)
        self.assertEqual(quality(s),'caja_toca_borde')
        s.box=(30,30,32,32);s.crop_px=8
        self.assertEqual(quality(s),'menor_min_crop_px')

    def test_export_parity_50_immutable_and_exclusions(self):
        samples=fixtures()
        # Duplicado exacto de recorte detectado y declarado.
        samples[-1].crop=samples[0].crop.copy()
        build=SimpleNamespace(samples=samples,excluded={'rechazada':['rechazada.png'],'no_aceptada:sin_revisar':['pendiente.png']})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'dataset';root.mkdir();(root/'original').write_bytes(b'NO TOCAR')
            before=fingerprint(root)
            with patch('training.colab_export.build_samples',return_value=build) as mocked:
                result=export(root,Path(temp)/'salida',Path(temp)/'evidencia')
            self.assertEqual(fingerprint(root),before)
            self.assertEqual(result['parity'],{'n':50,'max_abs_delta':0.0})
            self.assertEqual(result['exclusions']['duplicado_exacto_recorte'],1)
            self.assertTrue(mocked.call_args.kwargs['accepted_only'])
            self.assertFalse(mocked.call_args.kwargs['exclude_unreviewed_sessions'])
            data=Path(temp)/'salida/Data'
            self.assertTrue((data/'colab_runtime.py').is_file())
            self.assertNotIn('from ai.',(data/'preproceso_compartido.py').read_text(encoding='utf-8'))
            with self.assertRaises(FileExistsError):
                export(root,Path(temp)/'salida',Path(temp)/'evidencia')

    def test_wilson_and_no_confirmations(self):
        self.assertGreater(wilson(0,10)[1],.02)
        result=choose_threshold(np.array([0,1]),np.ones((2,4))*.25)
        self.assertFalse(result['target_met'])
        self.assertEqual(result['confirmed'],0)
        score=metrics(np.array([0,1,2,3]),np.eye(4))
        self.assertEqual(score['macro_f1'],1.)


try:
    import keras
    HAS_KERAS=True
except ImportError:
    HAS_KERAS=False


@unittest.skipUnless(HAS_KERAS,'Solo .venv-train: Keras/ONNX')
class ImportTests(unittest.TestCase):
    def test_runtime_toy_one_epoch_both_head_modes(self):
        import sys
        from ai import preprocess
        from training.forma_color import FC_SPEC
        from training.colab_runtime import fit_one
        images=[np.random.default_rng(i).integers(0,256,(40,40,3),dtype=np.uint8) for i in range(8)]
        rows=[{'forma':CLASS_LABELS[i%4],'color':'rojo'} for i in range(8)]
        x=np.stack([preprocess.classifier_input(im,FC_SPEC) for im in images])
        with patch.dict(sys.modules,{'preproceso_compartido':preprocess}):
            for color in (False,True):
                model,history,score,p=fit_one(images,x,rows,FC_SPEC,np.arange(4),np.arange(4,8),
                                            epochs=1,with_color=color,augmentation=True)
                self.assertEqual(len(history),1)
                self.assertEqual(p.shape,(4,4))
                self.assertTrue(np.isfinite(p).all())

    def make_package(self,temp,with_color):
        from training.fc_model import build_fc_model
        from training.forma_color import FC_SPEC
        from ai.cnn_classifier import sha256_file
        source=Path(temp)/'resultado';source.mkdir()
        model=build_fc_model(filters=(2,4,8))
        if not with_color:
            model=keras.Model(model.input,{'forma':model.get_layer('forma').output})
        model.save(source/'modelo.keras')
        (source/'classes.json').write_text(json.dumps(list(CLASS_LABELS)),encoding='utf-8')
        zip_path=Path(temp)/'Data_colab.zip';zip_path.write_bytes(b'fixture, no dataset real')
        report={'source':'Google Colab','seed':42,'data_zip_sha256':sha256_file(zip_path),
                'config':{'with_color':with_color},'splits':'fixtures por bloques',
                'export_config':{'preprocessing':FC_SPEC.to_jsonable(),'crop_margin':.12,'min_crop_px':24,
                                 'counts':{'entrenamiento':{'sesion':{'fixture_train':40}},'validacion':{'sesion':{'fixture_val':50}}}},
                'thresholds':{'confidence':.9,'margin':.2},'color_thresholds':{'confidence':1.,'margin':1.}}
        (source/'metricas.json').write_text(json.dumps(report),encoding='utf-8')
        np.savez(source/'paridad.npz',x=np.random.default_rng(3).random((50,64,64,6),dtype=np.float32))
        return source,zip_path

    def test_toy_both_heads_backup_and_app(self):
        from training.colab_import import import_model
        from ai.cnn_classifier import CNNClassifier
        for with_color in (False,True):
            with self.subTest(with_color=with_color),tempfile.TemporaryDirectory() as temp:
                source,zip_path=self.make_package(temp,with_color)
                models=Path(temp)/'models';(models/'current').mkdir(parents=True)
                (models/'current/anterior.txt').write_text('original')
                (models/'current_prev_antes_colab').mkdir()
                (models/'current_prev_antes_colab/conservar.txt').write_text('previo')
                result=import_model(source,models,'fixture_colab',zip_path)
                self.assertEqual((models/'current_prev_antes_colab_001/anterior.txt').read_text(),'original')
                self.assertEqual((models/'current_prev_antes_colab/conservar.txt').read_text(),'previo')
                loaded=CNNClassifier.load(models/'current')
                self.assertEqual(loaded.has_color,with_color)
                self.assertLessEqual(max(result['parity'].values()),1e-6)
                self.assertTrue((models/'current/verificacion_app.json').is_file())
                self.assertEqual(result['metadata']['sesiones_entrenamiento'],['fixture_train'])
                self.assertEqual(result['metadata']['sesiones_seleccion'],['fixture_val'])
                self.assertEqual(result['metadata']['sesiones_consumidas'],['sesion_10'])

    def test_wrong_zip_does_not_change_current(self):
        from training.colab_import import import_model
        with tempfile.TemporaryDirectory() as temp:
            source,zip_path=self.make_package(temp,False)
            models=Path(temp)/'models';(models/'current').mkdir(parents=True)
            (models/'current/marcador').write_bytes(b'conservar')
            before=fingerprint(models)
            zip_path.write_bytes(b'otro ZIP')
            with self.assertRaises(ValueError):
                import_model(source,models,'fixture_colab',zip_path)
            self.assertEqual(fingerprint(models),before)
