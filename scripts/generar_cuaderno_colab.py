"""Regenera el cuaderno M11 con nbformat; no ejecuta entrenamiento."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def generate():
    book = nbf.v4.new_notebook()
    cells = []
    def section(title, explanation, code):
        cells.extend([nbf.v4.new_markdown_cell(f'## {title}\n\n{explanation}'), nbf.v4.new_code_cell(code)])
    cells.append(nbf.v4.new_markdown_cell('# CNN de forma y color desde cero — M11\n\n'
        'Ejecuta en orden. En **Entorno de ejecución → Cambiar tipo → GPU** selecciona una GPU. '
        'No hay resultados precargados. s10 es referencia consumida y aparece también en el pool. '
        'La sesión A futura será la prueba externa. La cuadrícula completa puede tardar; '
        'sus resultados se guardan en Drive después de cada ajuste.'))
    section('1. Drive y rutas', 'Autoriza tu Drive. Sube el ZIP a la ruta indicada antes de continuar.', '''from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
ZIP = Path('/content/drive/MyDrive/RobotInteligente/Data_colab.zip')
SALIDA = Path('/content/drive/MyDrive/RobotInteligente/resultado_colab')
EXTRAIDO = Path('/content/m11')
SEMILLAS = (42, 43, 44)
CAPACIDADES = (1, 2, 3)
EPOCAS = (60, 120)
AUMENTOS = (False, True)
# Ambas opciones se comparan obligatoriamente; la regla pareada decide CON_COLOR.
assert ZIP.is_file(), f'Falta subir {ZIP}'
assert not (SALIDA / 'modelo.keras').exists(), 'Usa una SALIDA nueva para preservar resultados previos.'
''')
    section('2. Extraer y comprobar', 'El ZIP lleva todo el código autónomo; no necesitas clonar GitHub ni instalar la app.', '''import zipfile, sys, hashlib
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
from colab_runtime import load_data, run_grid
filas, imagenes, x, especificacion, configuracion = load_data(DATA)
from collections import Counter
print(Counter(r['subconjunto'] for r in filas))
print('Entrada:', x.shape, especificacion.preprocessing_id)
assert configuracion['parity']['n'] >= 50
assert configuracion['parity']['max_abs_delta'] <= 1e-6
''')
    section('3. Humo: dos épocas', 'Debe terminar sin errores antes de lanzar la cuadrícula. Sus métricas no eligen el modelo.', '''humo = run_grid(DATA, SALIDA / 'humo', ZIP, smoke=True)
print(humo)
''')
    section('4. Experimentos y selección', '72 ajustes por defecto (3 capacidades × 2 épocas × 2 aumentos × 2 cabezas × 3 semillas). '
        'Se selecciona por macro-F1 medio de forma en validación. Color solo se conserva si la mejora media pareada '
        'supera la desviación entre semillas. Se vuelve a entrenar la configuración elegida con la primera semilla fijada. '
        'Los umbrales usan solo validación; consulta también el intervalo de Wilson y el número de confirmaciones. '
        'La comparación aleatoria usa la misma red y semilla, está contaminada y no elige nada.', '''resultado = run_grid(DATA, SALIDA, ZIP, seeds=SEMILLAS, capacities=CAPACIDADES,
                     epochs=EPOCAS, augmentations=AUMENTOS)
import pandas as pd
display(pd.DataFrame(resultado['grid'])[['capacity','epochs','augmentation','with_color','seed','accuracy','macro_f1']])
print('Elección:', resultado['config'])
print('Umbrales:', resultado['thresholds'])
print('Base histórica M2d (protocolo distinto):', resultado['baseline_M2d'])
print('Referencia CONSUMIDA:', resultado.get('consumed_s10'))
print(resultado['random_comparison'])
''')
    section('5. Revisar y descargar', 'Descarga la carpeta resultado_colab completa: modelo.keras, classes.json, metricas.json, '
        'paridad.npz, cuadricula.json y PNG. No exportes ONNX aquí. El importador local hace esa conversión y '
        'comprueba la paridad antes de reemplazar current. Sin prueba externa no es validación definitiva.', '''from IPython.display import display, Image
display(Image(filename=str(SALIDA / 'curvas.png')))
display(Image(filename=str(SALIDA / 'matriz.png')))
print('Descarga desde Drive:', SALIDA)
print('Siguiente paso local: consulta docs/CNN_COLAB.md')
''')
    book.cells = cells
    book.metadata = {'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'},
                     'language_info': {'name':'python'}, 'colab': {'name':'entrenar_cnn_forma_color.ipynb'}, 'accelerator':'GPU'}
    nbf.validate(book)
    target = ROOT/'colab/entrenar_cnn_forma_color.ipynb'
    target.parent.mkdir(exist_ok=True)
    nbf.write(book, target)
    print(target)


if __name__ == '__main__':
    generate()
