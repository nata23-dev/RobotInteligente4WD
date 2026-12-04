"""Regenera el cuaderno M11/M11b en formato Jupyter v4.5; no ejecuta entrenamiento."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _split_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _cell_id(kind: str, index: int, text: str) -> str:
    return hashlib.sha256(f'{kind}:{index}:{text}'.encode('utf-8')).hexdigest()[:8]


def _md_cell(index: int, text: str) -> dict:
    return {
        'cell_type': 'markdown',
        'id': _cell_id('md', index, text),
        'metadata': {},
        'source': _split_lines(text),
    }


def _code_cell(index: int, code: str) -> dict:
    ast.parse(code)  # garantiza sintaxis Python válida en todas las celdas
    return {
        'cell_type': 'code',
        'execution_count': None,
        'id': _cell_id('code', index, code),
        'metadata': {},
        'outputs': [],
        'source': _split_lines(code),
    }


def generate():
    cells = []

    def section(title: str, explanation: str, code: str) -> None:
        cells.append(_md_cell(len(cells), f'## {title}\n\n{explanation}'))
        cells.append(_code_cell(len(cells), code))

    cells.append(_md_cell(
        0,
        '# CNN de forma y color desde cero — M11b\n\n'
        'Ejecuta en orden. En **Entorno de ejecución → Cambiar tipo → GPU** selecciona una GPU. '
        'No hay resultados precargados.\n\n'
        '- **s10** es referencia consumida y aparece también en el pool (no se usa para elegir).\n'
        '- **externa_s11** (capturada con luz de la demo) queda completamente apartada de '
        'entrenamiento, validación y selección; se evalúa **una sola vez al final** del modelo de cuadrícula '
        'con IC de Wilson. Limitación honesta: contiene **0 azul y 0 negativos (`no_objetivo`)**, '
        'por lo que no evalúa azul ni falsos positivos.\n'
        '- La **Sección 6** permite el **entrenamiento final «sin datos retenidos»** con todas las '
        'sesiones (incluyendo validación y `externa_s11`) para la demostración, ejecutable únicamente '
        'después de haber elegido la configuración y evaluado el modelo previo en la Sección 4.',
    ))

    section(
        '1. Drive y rutas',
        'Autoriza tu Drive. Sube `Data_colab.zip` a la ruta indicada antes de continuar.',
        '''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
ZIP = Path('/content/drive/MyDrive/RobotInteligente/Data_colab.zip')
SALIDA = Path('/content/drive/MyDrive/RobotInteligente/resultado_colab_m11b')
SALIDA_FINAL = Path('/content/drive/MyDrive/RobotInteligente/resultado_colab_m11b_final_sin_retenidos')
EXTRAIDO = Path('/content/m11b')
SEMILLAS = (42, 43, 44)
CAPACIDADES = (1, 2, 3)
EPOCAS = (60, 120)
AUMENTOS = (False, True)
# Ambas opciones (con/sin cabeza de color) se comparan obligatoriamente; la regla pareada decide.
assert ZIP.is_file(), f'Falta subir {ZIP}'
assert not (SALIDA / 'modelo.keras').exists(), 'Usa una SALIDA nueva para preservar resultados previos.'
''',
    )

    section(
        '2. Extraer y comprobar',
        'El ZIP lleva todo el código autónomo; no necesitas clonar GitHub ni instalar la app. '
        'Comprueba los conteos por subconjunto, por `origen_recorte` y la separación estricta de `externa_s11`.',
        '''import zipfile, sys, hashlib
from collections import Counter
with zipfile.ZipFile(ZIP) as archive:
    total = sum(i.file_size for i in archive.infolist())
    assert total < 1_000_000_000, 'ZIP demasiado grande'
    for item in archive.infolist():
        target = (EXTRAIDO / item.filename).resolve()
        assert target.is_relative_to(EXTRAIDO.resolve()), 'Ruta insegura en ZIP'
    archive.extractall(EXTRAIDO)
DATA = EXTRAIDO / 'Data'
sys.path.insert(0, str(DATA))
import tensorflow as tf
print('GPU:', tf.config.list_physical_devices('GPU'))
print('SHA-256 ZIP:', hashlib.sha256(ZIP.read_bytes()).hexdigest())
from colab_runtime import load_data, load_external_data, run_grid, run_final_no_holdout
filas, imagenes, x, especificacion, configuracion = load_data(DATA)
ext_filas, _, ext_x, ext_meta = load_external_data(DATA)
print('Pool entrenamiento/validación:', Counter(r['subconjunto'] for r in filas))
print('Por origen_recorte (pool):', Counter(r.get('origen_recorte', 'localizador_original') for r in filas))
print('Externa apartada:', len(ext_filas), ext_meta)
print('Entrada:', x.shape, especificacion.preprocessing_id)
assert configuracion['parity']['n'] >= 50
assert configuracion['parity']['max_abs_delta'] <= 1e-6
assert configuracion['audit']['external_overlap'] == 0
''',
    )

    section(
        '3. Humo: dos épocas',
        'Debe terminar sin errores antes de lanzar la cuadrícula. Incluye aumentos rompe-color. '
        'Sus métricas no eligen el modelo.',
        '''humo = run_grid(DATA, SALIDA / 'humo', ZIP, smoke=True)
print(humo)
''',
    )

    section(
        '4. Experimentos, selección y evaluación final en externa_s11',
        '72 ajustes por defecto (3 capacidades × 2 épocas × 2 aumentos × 2 cabezas × 3 semillas). '
        'Con aumentos activados se aplican transformaciones rompe-color (permutación de canales, '
        'cambio de tono o grises) para independizar la cabeza de forma del color; en la cabeza de color '
        'esas muestras llevan peso 0 para no alterar etiquetas cromáticas.\n\n'
        'Se selecciona por macro-F1 medio de forma en validación. Color solo se conserva si la mejora '
        'media pareada supera la variabilidad entre semillas. Solo al final, tras guardar el modelo ganador, '
        'se evalúa una vez sobre `externa_s11` (con IC de Wilson; 0 azul y 0 negativos) y se corre la '
        'comparación aleatoria rotulada **«OPTIMISTA, con fuga; no se usa para elegir»**.',
        '''resultado = run_grid(
    DATA, SALIDA, ZIP,
    seeds=SEMILLAS, capacities=CAPACIDADES, epochs=EPOCAS, augmentations=AUMENTOS,
)
import pandas as pd
display(pd.DataFrame(resultado['grid'])[['capacity', 'epochs', 'augmentation', 'with_color', 'seed', 'accuracy', 'macro_f1']])
print('Elección:', resultado['config'])
print('Umbrales validación:', resultado['thresholds'])
print('Desglose validación por origen_recorte:', {
    k: {m: v[m] for m in ('n', 'accuracy', 'macro_f1', 'accuracy_wilson95')}
    for k, v in resultado['breakdown']['origen_recorte'].items()
})
if resultado.get('external_s11'):
    ext = resultado['external_s11']
    print('\\n--- Evaluación externa s11 (solo al final) ---')
    print('Limitación:', ext['limitations'])
    print('Exactitud:', ext['metrics']['accuracy'], 'Wilson 95%:', ext['metrics']['accuracy_wilson95'], 'Macro-F1:', ext['metrics']['macro_f1'])
    print('Por clase:', ext['metrics']['per_class'])
    print('Por origen_recorte:', {
        k: {m: v[m] for m in ('n', 'accuracy', 'accuracy_wilson95')}
        for k, v in ext['breakdown']['origen_recorte'].items()
    })
    print('A umbrales de validación:', ext['at_validation_thresholds'])
print('\\nBase histórica M2d (protocolo distinto):', resultado['baseline_M2d'])
print('Referencia CONSUMIDA s10:', resultado.get('consumed_s10'))
print('Comparación aleatoria:', resultado['random_comparison'])
''',
    )

    section(
        '5. Revisar gráficas y descargar resultado de cuadrícula',
        'Revisa curvas, matriz y evaluación en `externa_s11`. Puedes importar esta carpeta o continuar '
        'a la Sección 6 para el modelo final sin datos retenidos destinado a la demostración.',
        '''from IPython.display import display, Image
display(Image(filename=str(SALIDA / 'curvas.png')))
display(Image(filename=str(SALIDA / 'matriz.png')))
print('Carpeta de cuadrícula en Drive:', SALIDA)
''',
    )

    section(
        '6. Entrenamiento final «sin datos retenidos» (para la demostración)',
        'Ejecuta esta celda **únicamente después de completar la Sección 4** y revisar `externa_s11`. '
        'Entrena la configuración ganadora con **todas las sesiones** (`entrenamiento` + `validacion` + '
        '`externa_s11`), usando el número de épocas elegido por parada temprana y heredando los umbrales '
        'de validación. El modelo queda rotulado **«SIN DATOS RETENIDOS»** (no tiene nueva prueba independiente '
        'ni validación física). Descarga `SALIDA_FINAL` a Windows para importarlo con '
        '`scripts/importar_modelo_colab.py`.',
        '''assert (SALIDA / 'metricas.json').is_file(), 'Ejecuta primero la Sección 4 (cuadrícula + externa_s11).'
assert not (SALIDA_FINAL / 'modelo.keras').exists(), 'Usa una SALIDA_FINAL nueva para no sobrescribir.'
resultado_final = run_final_no_holdout(
    DATA, SALIDA_FINAL, ZIP,
    grid_report_path=SALIDA / 'metricas.json',
    include_external=True,
)
print('Modo:', resultado_final['training_mode'])
print('Rótulo:', resultado_final['label'])
print('Sesiones incluidas:', resultado_final['included_sessions'], 'Total muestras:', resultado_final['n_samples_total'])
print('Épocas entrenadas:', resultado_final['config']['epochs'], 'Umbrales heredados:', resultado_final['thresholds'])
from IPython.display import display, Image
display(Image(filename=str(SALIDA_FINAL / 'curvas_final.png')))
print('Descarga desde Drive:', SALIDA_FINAL)
print('Siguiente paso local: consulta docs/CNN_COLAB.md')
''',
    )

    book = {
        'cells': cells,
        'metadata': {
            'accelerator': 'GPU',
            'colab': {'name': 'entrenar_cnn_forma_color.ipynb'},
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    target = ROOT / 'colab/entrenar_cnn_forma_color.ipynb'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'{target} ({len(cells)} celdas, sintaxis AST verificada)')


if __name__ == '__main__':
    generate()
