# Entrenar la CNN en Google Colab (M11)

Este flujo produce derivados nuevos, entrena desde cero en Colab y convierte el
resultado localmente con los exportadores de M2/M2d. No requiere cambiar el
firmware, el localizador, el detector HSV ni la percepción. El modelo decide
forma; el estimador de color de la aplicación mantiene su configuración vigente.

## 1. Preparar Data en Windows

Desde PowerShell, situado en `C:\RobotInteligente4WD_wt\Colab`:

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/exportar_data_carpetas.py
```

La primera ejecución copia el dataset de Integracion a `.tools/snapshot_m11`,
verifica su SHA-256 y marca los archivos de la copia como solo lectura. Las
ejecuciones siguientes solo reutilizan una instantánea si coincide con el origen.
El programa nunca recupera, repara ni guarda etiquetas en el dataset. No se
sobrescribe una exportación existente: para una nueva captura utiliza nuevas
rutas `--snapshot` y `--salida`. Los archivos creados no pueden superar 1 GB; el
ZIP tiene un máximo de 60 MB. No se instalan dependencias en la aplicación.

El resultado local es `exportacion_colab/Data_colab.zip`. Dentro encontrarás:

```text
Data/
  entrenamiento/<clase>/*.png
  validacion/<clase>/*.png
  referencia_s10/<clase>/*.png
  manifiesto.csv
  exportacion.json
  preproceso_compartido.py
  colab_runtime.py
```

Las clases y su orden son `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`.
El manifiesto contiene las rutas originales, caja, sesión, bloque, etiquetas,
tamaño, brillo, nitidez y motivo de exclusión. No se publica en Git: es una lista
por foto. Si el localizador no produce caja, sus medidas quedan vacías.

Se reutiliza `training.data.build_samples` → `locate` → `Perception` con el perfil
Original y la transformación guardada por foto; se conserva el fallback rojo
ampliado que ya usaba M2d. No se cambia su comportamiento. Solo entran fotos
aceptadas; una sesión parcialmente revisada puede aportar sus fotos aceptadas,
pero nunca se admiten `sin_revisar` ni `rechazada`.

El filtro explícito rechaza cajas o recortes con margen que toquen el borde,
aspecto fuera de 0,35–2,85, relleno geométrico inferior a 0,18, recorte mínimo
menor de 24 px y duplicados exactos de recortes. El relleno geométrico significa
área de caja / área del cuadrado previo al reescalado; no se presenta como
ocupación de una máscara del objeto. La nitidez se mide, pero no se usa para
excluir. Cada exclusión se conserva con su motivo.

La división usa bloques de M2d de ocho fotos por sesión×forma×color, alargados
para mantener ráfagas a ≤3 segundos y vinculados por originales duplicados.
Se purgan dos fotos vecinas por cada bloque de validación. Entre cinco pliegues
se escoge, solo por conteos, el que conserve todas las clases en entrenamiento,
minimice el déficit de 15 positivos por forma en validación y se aproxime al
20 %. No se consultan predicciones para dividir. La exportación se detiene si
no logra esos mínimos; no inventa muestras para satisfacerlos.

**s10 está consumida e incluida en el pool por decisión de este módulo.** Su
carpeta de referencia repite deliberadamente esos recortes para inspección. La
prohibición de fugas se verifica entre entrenamiento y validación; la referencia
no constituye una tercera partición independiente. Tampoco se usan sus métricas
para elegir. La sesión A futura, con luz de la demostración, será la prueba
externa; no está disponible en esta entrega.

## 2. Subir los dos archivos

1. En Google Drive crea `Mi unidad/RobotInteligente`.
2. Sube `exportacion_colab/Data_colab.zip` a esa carpeta.
3. Abre Google Colab y usa **Archivo → Subir cuaderno** para abrir
   `colab/entrenar_cnn_forma_color.ipynb` de este repositorio.
4. En **Entorno de ejecución → Cambiar tipo de entorno de ejecución** elige GPU.

Los nombres `MyDrive` y `Mi unidad` corresponden a la misma unidad; el código
usa `/content/drive/MyDrive/RobotInteligente/Data_colab.zip`.

## 3. Ejecutar las celdas en orden

1. **Drive y rutas:** autoriza tu cuenta. Revisa ZIP y SALIDA. Usa una carpeta de
   salida nueva si ya guardaste otro resultado.
2. **Extraer y comprobar:** debe mostrar una GPU, conteos y una entrada de seis
   canales. Si no aparece GPU, cambia el entorno antes de seguir. El ZIP lleva
   código autónomo NumPy/OpenCV; no necesitas clonar el repositorio.
3. **Humo:** ejecuta solo dos épocas con una porción pequeña. Sirve para detectar
   errores; no selecciona el modelo ni demuestra calidad.
4. **Experimentos:** la cuadrícula predeterminada son 72 ajustes: capacidades
   ×1/×2/×3, máximos de 60/120 épocas, aumentos desactivados/activados, con/sin
   cabeza de color y tres semillas (42, 43, 44). Se guardan las filas terminadas
   en `cuadricula.json`. Interrumpir no permite reanudar automáticamente el ajuste
   en curso; conserva otra SALIDA para no mezclar resultados.
5. **Revisar y descargar:** mira curvas, matriz, macro-F1 y sus desgloses. Descarga
   la carpeta completa `resultado_colab` desde Drive a Windows.

La CNN usa tres bloques Conv3×3+BN+ReLU+MaxPool, GAP, dropout y cabeza de forma;
la cabeza opcional de color usa el mismo vector. No hay preentrenados. La entrada
conserva RGB y añade luminancia normalizada, Sobel X y Sobel Y (64×64×6). La copia
autónoma del preprocesado se deriva del archivo de la app; la exportación exige
paridad en 50 recortes con diferencia máxima ≤1e-6.

Los aumentos se aplican antes del preprocesado: brillo, contraste, gamma, balance
de blancos 0,80–1,25, desenfoque, giro ±15°, escala, traslación y borrado pequeño.
No se rota el tono. El balance de blancos sí puede mover el color aparente y es
una limitación a vigilar. Los pesos de clase salen únicamente de entrenamiento;
los negativos tienen peso cero para la cabeza de color. La parada temprana
observa la CE de forma de **validación**, nunca la referencia s10.

La selección usa macro-F1 medio de forma. Para una misma configuración se comparan
las mismas semillas con y sin color. Se conserva color únicamente si la mejora
media supera la mayor desviación entre semillas (de cada alternativa y de las
diferencias pareadas); en empate, variabilidad excesiva o perjuicio, se escoge
sin color. La configuración ganadora vuelve a entrenarse con la primera semilla
fijada, sin escoger la semilla más favorable. No se añade validación al ajuste
final: los umbrales siguen evaluando datos no usados para ajustar pesos.

Las métricas incluyen exactitud, precisión/recall/F1 por clase, macro-F1, matriz,
sesión, color y tamaño (<48, 48–<96, ≥96 px). Wilson al 95 % se reporta para
exactitud, recall y falsas confirmaciones. La tasa de falsas confirmaciones es
confirmaciones erróneas de forma / confirmaciones de forma; se escogen umbrales
que permitan una tasa observada ≤2 %, maximizando la cobertura. Sin candidatos
válidos, el estado es `target_met: false` y se abstiene con umbrales 1/1. El
intervalo puede superar ampliamente el 2 % aunque la tasa observada sea cero.
Esto no valida la tasa del consenso temporal 3/5 ni corrige correlación de fotos.
La cabeza de color, si se conserva, calibra sus umbrales solo en los positivos
de validación y reporta por separado su tasa e intervalo.

Macro-F1 usa el conjunto fijo de clases de la cabeza; una clase ausente en un
desglose tiene F1 cero y soporte cero. Por eso los desgloses de una sola forma
no deben compararse directamente con los de cuatro formas; revisa sus soportes
y F1 por clase. Los intervalos de Wilson no son intervalos de macro-F1.

La comparación aleatoria mantiene la misma red, semilla, presupuesto y aumentos,
pero reparte originales foto a foto. Lleva el rótulo **«OPTIMISTA, con fuga; no se
usa para elegir»**. Las métricas históricas M2d (60,4 % val y 33,5 % s10 consumida)
solo se muestran como contexto: los filtros y la división cambiaron, por lo que
no son una comparación controlada de mejora.

## 4. Importar a la aplicación

Conserva el ZIP original: su huella debe coincidir con la del entrenamiento.
La carpeta descargada debe contener `modelo.keras`, `classes.json`,
`metricas.json`, `paridad.npz`, `cuadricula.json`, `curvas.png` y `matriz.png`.
`paridad.npz` contiene únicamente 50 entradas preprocesadas de validación para
comparar inferencias; no es un modelo NumPy ni contiene pesos. El cuaderno no
exporta ONNX ni pesos para el respaldo NumPy.

```powershell
Set-Location 'C:\RobotInteligente4WD_wt\Colab'
& 'C:\RobotInteligente4WD\.venv-train\Scripts\python.exe' scripts/importar_modelo_colab.py 'C:\Users\barre\Downloads\resultado_colab' --nombre colab-forma-s42-v1
```

Si usaste otro ZIP, añade `--zip 'ruta\Data_colab.zip'`. El importador limita
TensorFlow a tres hilos, comprueba procedencia, clases, arquitectura, semilla,
divisiones y preprocesado. Usa los exportadores existentes de M2/M2d para plegar
BN y generar `weights.npz` y `model.onnx`. Conserva `.keras`, clases y métricas y
genera `metadata.json` con huellas y procedencia. Exige paridad ≤1e-6 de ONNX y
NumPy con Keras sobre 50 entradas reales exportadas desde la validación. Si no
cumple, falla antes de tocar `current`.

El cargador real de la app y `scripts/verificar_modelo_forma_color.py --solo-carga`
comprueban después la carga y los textos sin consenso mediante un único
fotograma sintético. Se conserva «Forma sin confirmar» sin porcentajes. Esta
verificación no abre Tk, cámara, red ni robot. La opción existente sin
`--solo-carga` sigue permitiendo revisar recortes locales de M2d si existe su
caché. Se amplió ese script de otro módulo porque dependía de una caché que no
forma parte de la descarga Colab; no se modificó la interfaz de producción.

Solo después de todas las comprobaciones, el modelo queda en `models/<nombre>`
y se activa en `models/current`. El anterior se mueve a
`models/current_prev_antes_colab`; si existe, se usa un sufijo `_001`, `_002`, etc.
Nunca se pisa un respaldo. Una activación fallida restaura la ubicación de
`current`. Los dos formatos ya admiten ausencia de cabeza de color: no se añade
una salida falsa y se omiten sus campos en metadatos. El modelo permanece
**exploratorio**, `final: false`, `test_used: false`, hasta una prueba externa.

Después de importar, abre la app normalmente y revisa cámara y presentación.
Ese paso con vídeo real y el uso físico quedan pendientes de la operadora y de
las compuertas de seguridad del proyecto. Entrenar no autoriza movimiento.

## 5. Evidencia y límites

Los conteos y huellas concretos están en `evidencias/fase13_colab/`. El manifiesto,
los PNG, ZIP, instantáneas, modelos y listas por foto permanecen fuera de Git.
Los originales no se modifican. Las pruebas usan exclusivamente fixtures
sintéticos temporales; el entrenamiento real del cuaderno no se ejecuta aquí.

La exportación entregada obtuvo 404 recortes para entrenamiento, 102 para
validación y 87 como referencia s10 consumida. No quedó ningún positivo azul
utilizable; el verde es escaso y su reparto desigual. Se necesita recapturar
esa cobertura; esta entrega no demuestra independencia de color, mejora de H3,
exactitud de entrenamiento ni calidad física. El filtro de calidad puede retirar
casos difíciles; sus métricas serán condicionales a la población filtrada.

En las exportaciones de comprobación con la misma huella se observaron pequeñas
variaciones de recorte (402–404 entrenamiento y 102–103 validación). `locate`
conserva la caducidad del tracker real y puede recurrir al fallback rojo si el
procesamiento se retrasa por carga. Se limita OpenCV offline a un hilo, sin
alterar esa caducidad ni las funciones protegidas. No se garantiza que una
reexportación produzca el mismo Data: para comparar semillas/configuraciones
debes usar exactamente el ZIP entregado y verificar su SHA-256. Los conteos
definitivos se refieren a ese archivo, no a las corridas preliminares.

La auditoría de cierre distingue el árbol del paquete de los datos: se
observaron cambios externos en `Integracion/dataset/burst.py` y `capture.py`
después de exportar. Las fotos, derivados y metadatos siguen idénticos a la
instantánea. Consulta `integridad_cierre.json` para las dos huellas y sus
alcances; M11 no modificó ni restauró esos archivos externos.

Para regenerar el cuaderno se utiliza `scripts/generar_cuaderno_colab.py` con
`nbformat`. No está instalado en los entornos del proyecto: en esta entrega se
descargaron sus ruedas y se extrajeron en `.tools/nbformat_lib`, sin instalar
nada en `.venv` ni `.venv-train`. El cuaderno ya generado no necesita ese paso.
