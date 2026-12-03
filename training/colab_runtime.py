"""Motor autónomo del cuaderno M11 (se copia en el ZIP; TensorFlow solo en Colab).

No importa el repositorio. La referencia consumida nunca participa en selección.
"""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ['cubo', 'cilindro', 'prisma_triangular', 'no_objetivo']
COLORS = ['rojo', 'verde', 'azul']


def load_data(root):
    from preproceso_compartido import PreprocessSpec, classifier_input
    root = Path(root)
    config = json.loads((root/'exportacion.json').read_text(encoding='utf-8'))
    spec = PreprocessSpec(**{k: v for k, v in config['preprocessing'].items() if k != 'preprocessing_id'})
    rows = list(csv.DictReader((root/'manifiesto.csv').open(encoding='utf-8')))
    rows = [r for r in rows if r['archivo'] and not r['motivo_exclusion']]
    images = [cv2.imread(str(root/r['archivo'])) for r in rows]
    if not images or any(i is None for i in images):
        raise ValueError('Data vacío o imágenes ilegibles')
    x = np.stack([classifier_input(i, spec) for i in images])
    return rows, images, x, spec, config


def wilson(k, n):
    if n == 0:
        return [0., 1.]
    z = 1.959963984540054
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-half), float(center+half)]


def metrics(y, p):
    y = np.asarray(y, int)
    predicted = np.argmax(p, axis=1)
    labels = CLASSES if p.shape[1] == 4 else COLORS
    cm = np.zeros((len(labels),len(labels)), int)
    np.add.at(cm, (y, predicted), 1)
    precision = np.diag(cm)/np.maximum(1, cm.sum(0))
    recall = np.diag(cm)/np.maximum(1, cm.sum(1))
    f1 = 2*precision*recall/np.maximum(1e-12, precision+recall)
    return {'accuracy': float(np.mean(y == predicted)), 'macro_f1': float(f1.mean()),
            'per_class': {c: {'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i]),
                             'n': int(cm[i].sum()), 'recall_wilson95': wilson(cm[i,i],cm[i].sum())} for i,c in enumerate(labels)},
            'confusion': cm.tolist(), 'n': len(y), 'accuracy_wilson95': wilson(int(np.sum(y == predicted)),len(y))}


def breakdown(rows, y, p):
    result = {}
    for field in ('sesion','color','tamano'):
        values = [r[field] if field != 'tamano' else ('<48' if int(r[field]) < 48 else '48-96' if int(r[field]) < 96 else '>=96') for r in rows]
        result[field] = {v: metrics(y[np.array(values)==v], p[np.array(values)==v]) for v in sorted(set(values))}
    return result


def choose_threshold(y, p):
    """Tasa = confirmaciones de forma errónea / todas las confirmaciones de forma.

    Selección exploratoria en la misma validación; no garantiza tasa poblacional.
    Sin confirmaciones no se afirma cumplir el objetivo.
    """
    pred = p.argmax(1)
    ordered = np.sort(p, axis=1)
    candidates = []
    for confidence in np.arange(.5,1.,.025):
        for margin in (0.,.1,.2,.3):
            accepted = (pred != 3) & (ordered[:,-1] >= confidence) & ((ordered[:,-1]-ordered[:,-2]) >= margin)
            n = int(accepted.sum())
            errors = int(((pred != y) & accepted).sum())
            if n and errors/n <= .02:
                candidates.append((-n, errors/n, confidence, margin, errors))
    if not candidates:
        return {'confidence': 1., 'margin': 1., 'target_met': False, 'confirmed': 0,
                'false_confirmations': 0, 'wilson95': [0.,1.], 'rate': None, 'target': .02}
    neg_n, rate, confidence, margin, errors = min(candidates)
    return {'confidence': float(confidence), 'margin': float(margin), 'target_met': True,
            'confirmed': -neg_n, 'false_confirmations': errors, 'rate': rate,
            'wilson95': wilson(errors,-neg_n), 'target': .02}


def build_model(capacity=1, with_color=True):
    import keras
    from keras import layers
    inputs = keras.Input((64,64,6), name='entrada')
    x = inputs
    for i,f in enumerate((16,32,64)):
        x = layers.Conv2D(f*capacity,3,padding='same',use_bias=False,name=f'conv{i}')(x)
        x = layers.BatchNormalization(epsilon=.001,momentum=.9,name=f'bn{i}')(x)
        x = layers.ReLU(name=f'relu{i}')(x)
        x = layers.MaxPooling2D(2,name=f'pool{i}')(x)
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.Dropout(.3,name='dropout')(x)
    shape = layers.Dense(4,activation='softmax',name='dense')(x)
    outputs = {'forma': layers.Identity(name='forma')(shape)}
    if with_color:
        color = layers.Dense(3,activation='softmax',name='color_dense')(x)
        outputs['color'] = layers.Identity(name='color')(color)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(.001),
                  loss={k:'sparse_categorical_crossentropy' for k in outputs})
    return model


def augment(image, rng):
    """Fotometría sin rotación de tono; transformaciones antes del preprocesado."""
    h,w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w/2,h/2),rng.uniform(-15,15),rng.uniform(.9,1.1))
    mat[:,2] += [rng.uniform(-.07,.07)*w,rng.uniform(-.07,.07)*h]
    out = cv2.warpAffine(image,mat,(w,h),borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)/255
    out = np.clip((out-.5)*rng.uniform(.8,1.2)+.5+rng.uniform(-.12,.12),0,1)
    out = out**rng.uniform(.8,1.25)
    out = np.clip(out*rng.uniform(.80,1.25,(1,1,3)),0,1)
    if rng.random() < .3:
        out = cv2.GaussianBlur(out,(3,3),rng.uniform(.3,1.))
    if rng.random() < .3:
        eh,ew = max(1,int(.08*h)),max(1,int(.08*w))
        yy,xx = rng.integers(0,max(1,h-eh+1)),rng.integers(0,max(1,w-ew+1))
        out[yy:yy+eh,xx:xx+ew] = .5
    return np.rint(out*255).astype(np.uint8)


def fit_one(images, x, rows, spec, train, val, *, seed=42, capacity=1, epochs=80, augmentation=True, with_color=True):
    import keras
    from preproceso_compartido import classifier_input
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(seed)
    model = build_model(capacity, with_color)
    y = np.array([CLASSES.index(r['forma']) for r in rows])
    cy = np.array([COLORS.index(r['color']) if r['color'] in COLORS else 0 for r in rows])
    counts = np.bincount(y[train],minlength=4)
    cw = len(train)/(np.maximum(1,counts)*max(1,np.count_nonzero(counts)))
    positive = y[train] != 3
    cc = np.bincount(cy[train][positive],minlength=3)
    ccw = positive.sum()/(np.maximum(1,cc)*max(1,np.count_nonzero(cc)))
    targets = {'forma': y}
    weights = {'forma':cw[y].astype(np.float32)}
    if with_color:
        targets['color'] = cy
        weights['color'] = (ccw[cy]*(y != 3)).astype(np.float32)
    vy = {k:v[val] for k,v in targets.items()}
    vw = {k:v[val] for k,v in weights.items()}
    history, best, patience = [], (float('inf'),None), 0
    for epoch in range(epochs):
        model.reset_metrics()
        tx = np.stack([classifier_input(augment(images[i],rng),spec) for i in train]) if augmentation else x[train]
        # Train-on-batch evita crear un tf.data threadpool por época en equipos pequeños.
        order = rng.permutation(len(train))
        epoch_loss=None
        for start in range(0,len(train),32):
            batch = order[start:start+32]
            idx = np.asarray(train)[batch]
            result = model.train_on_batch(tx[batch], {k:v[idx] for k,v in targets.items()},
                                           sample_weight={k:v[idx] for k,v in weights.items()},return_dict=True)
            epoch_loss=float(result['loss'])
        # Monitor solo CE de FORMA para comparar con/sin color de forma justa.
        probabilities = np.asarray(model(x[val],training=False)['forma'])
        loss = float(-np.log(np.clip(probabilities[np.arange(len(val)),y[val]],1e-8,1)).mean())
        history.append({'epoch':epoch+1,'loss':epoch_loss,'val_forma_loss':loss})
        if loss < best[0]-1e-4:
            best,patience = (loss,model.get_weights()),0
        else:
            patience += 1
        if patience >= 12:
            break
    model.set_weights(best[1])
    p = np.asarray(model(x[val],training=False)['forma'])
    return model, history, metrics(y[val],p), p


def run_grid(root, output, zip_path, seeds=(42,43,44), capacities=(1,2,3), epochs=(60,120), augmentations=(False,True), smoke=False):
    """Cuadrícula exhaustiva pequeña declarada: 72 ajustes por defecto; humo aparte."""
    import itertools
    import matplotlib.pyplot as plt
    rows,images,x,spec,config = load_data(root)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    train = np.array([i for i,r in enumerate(rows) if r['subconjunto']=='entrenamiento'])
    val = np.array([i for i,r in enumerate(rows) if r['subconjunto']=='validacion'])
    if not len(train) or not len(val):
        raise ValueError('Se requieren entrenamiento y validación')
    if smoke:
        return fit_one(images,x,rows,spec,train[:32],val[:16],epochs=2,augmentation=True)[2]
    if len(seeds)<3:
        raise ValueError('La comparación requiere al menos tres semillas')
    results=[]
    for capacity,n_epochs,aug,color,seed in itertools.product(capacities,epochs,augmentations,(False,True),seeds):
        model,history,score,p = fit_one(images,x,rows,spec,train,val,seed=seed,capacity=capacity,epochs=n_epochs,augmentation=aug,with_color=color)
        row={'capacity':capacity,'epochs':n_epochs,'augmentation':aug,'with_color':color,'seed':seed,**score}
        results.append(row)
        print({k:row[k] for k in ('capacity','epochs','augmentation','with_color','seed','macro_f1','accuracy')})
        (output/'cuadricula.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    # Regla pareada: color se conserva solo si mejora más que la variabilidad
    # entre semillas de las diferencias. En empate o perjuicio se usa sin color.
    candidates=[]
    comparisons=[]
    for cap,ep,aug in itertools.product(capacities,epochs,augmentations):
        matched=[r for r in results if (r['capacity'],r['epochs'],r['augmentation'])==(cap,ep,aug)]
        a=np.array([next(r['macro_f1'] for r in matched if r['seed']==s and not r['with_color']) for s in seeds])
        b=np.array([next(r['macro_f1'] for r in matched if r['seed']==s and r['with_color']) for s in seeds])
        delta=b-a
        variability=max(a.std(ddof=1),b.std(ddof=1),delta.std(ddof=1))
        keep=bool(delta.mean()>variability)
        comparisons.append({'capacity':cap,'epochs':ep,'augmentation':aug,'delta_mean':float(delta.mean()),
                            'delta_std':float(delta.std(ddof=1)),'variability_max':float(variability),'keep_color':keep})
        candidates.append((float((b if keep else a).mean()),cap,ep,aug,keep))
    _,cap,ep,aug,color=max(candidates)
    seed=seeds[0]  # fijada de antemano; no se selecciona la mejor semilla
    model,history,score,p=fit_one(images,x,rows,spec,train,val,seed=seed,capacity=cap,epochs=ep,augmentation=aug,with_color=color)
    y=np.array([CLASSES.index(r['forma']) for r in rows])
    threshold=choose_threshold(y[val],p)
    color_threshold = None
    color_score = None
    if color:
        positive = y[val] != 3
        cy = np.array([COLORS.index(rows[i]['color']) for i in val[positive]])
        cp = np.asarray(model(x[val][positive],training=False)['color'])
        color_threshold = choose_threshold(cy,cp)
        color_score = metrics(cy,cp)
    model.save(output/'modelo.keras')
    (output/'classes.json').write_text(json.dumps(CLASSES),encoding='utf-8')
    # Paridad sobre entradas reales de validación, sin fotos originales.
    np.savez_compressed(output/'paridad.npz',x=x[val][:50])
    plt.figure(); plt.plot([h['loss'] for h in history],label='entrenamiento'); plt.plot([h['val_forma_loss'] for h in history],label='validación forma'); plt.legend(); plt.savefig(output/'curvas.png'); plt.close()
    plt.figure(); plt.imshow(score['confusion']); plt.xticks(range(4),CLASSES,rotation=30); plt.yticks(range(4),CLASSES); plt.colorbar(); plt.tight_layout(); plt.savefig(output/'matriz.png'); plt.close()
    # Comparación aleatoria: misma configuración, semilla y red; jamás elige modelo.
    originals=sorted({r['foto_original'] for r in rows})
    rng=np.random.default_rng(seed); rng.shuffle(originals)
    held=set(originals[:max(1,round(.2*len(originals)))])
    rv=np.array([i for i,r in enumerate(rows) if r['foto_original'] in held]); rt=np.array([i for i,r in enumerate(rows) if r['foto_original'] not in held])
    _,_,random_score,_=fit_one(images,x,rows,spec,rt,rv,seed=seed,capacity=cap,epochs=ep,augmentation=aug,with_color=color)
    report={'source':'Google Colab','seed':seed,'data_zip_sha256':hashlib.sha256(Path(zip_path).read_bytes()).hexdigest(),
            'config':{'capacity':cap,'epochs':ep,'augmentation':aug,'with_color':color},
            'splits':'bloques M2d, margen 2 fotos; referencia s10 consumida; sesión A pendiente',
            'export_config':config,'validation':score,'breakdown':breakdown([rows[i] for i in val],y[val],p),
            'thresholds':threshold,'color_thresholds':None if color_threshold is None else {k:color_threshold[k] for k in ('confidence','margin')},
            'color_validation':color_score,'color_threshold_selection':color_threshold,
            'color_thresholds_note':'Elegidos solo en positivos de validación; sin validación de consenso temporal ni aceptación compuesta.',
            'color_comparison':comparisons,'grid':results,'history':history,
            'baseline_M2d':{'validation_accuracy':.604,'consumed_s10_accuracy':.335,'comparable_protocol':False},
            'random_comparison':{'label':'OPTIMISTA, con fuga; no se usa para elegir','metrics':random_score,'structural':config['random_leakage']},
            'status':'exploratorio; sin prueba externa; intervalos por recorte no corrigen correlación temporal'}
    # Referencia consumida solo después de elegir y guardar el modelo.
    reference=[]
    from preproceso_compartido import classifier_input
    for path in sorted((Path(root)/'referencia_s10').glob('*/*.png')):
        reference.append((CLASSES.index(path.parent.name),classifier_input(cv2.imread(str(path)),spec)))
    if reference:
        rp=np.asarray(model(np.stack([v for _,v in reference]),training=False)['forma'])
        report['consumed_s10']=metrics(np.array([y for y,_ in reference]),rp)
    (output/'metricas.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
