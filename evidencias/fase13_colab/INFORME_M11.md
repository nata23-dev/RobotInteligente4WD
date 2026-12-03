# Informe M11 — flujo CNN en carpetas y Google Colab

Rama `feat/fase-13-colab`, worktree `C:\RobotInteligente4WD_wt\Colab`, base
`6c044fc`. No se integra en `main`. Se leyó completo `CLAUDE.md`, el prompt M11
de Downloads, el índice del plan y el relevo/diagnóstico de M2e.

## Entregables y nivel de evidencia

- **Implementado y revisado por código:** exportador, copia autónoma del
  preprocesado, división con bloques M2d, auditoría y filtro explícito.
- **Ejecutado offline sobre datos reales:** instantánea de solo lectura,
  exportación a PNG y ZIP, paridad del preprocesado en 50 recortes y auditoría de
  cruces. No se entrenó una CNN con estos datos en esta máquina.
- **Implementado; estructura validada con nbformat y sintaxis comprobada:**
  cuaderno numerado con humo, semillas, cuadrícula, selección, métricas,
  intervalos, umbrales y comparación aleatoria. **Pendiente de ejecución en
  Colab**; no contiene salidas inventadas.
- **Implementado y probado con fixtures:** importación Keras → ONNX/NumPy,
  paridad ≤1e-6, carga por la app, abstención sin consenso, dos cabezas o solo
  forma, preservación de respaldos y rechazo de ZIP equivocado.
- **Pendiente:** descargar e importar un modelo real de Colab y comprobar la
  aplicación con vídeo real. Sin prueba física ni validación definitiva.

La única ampliación a un archivo de otro módulo es
`scripts/verificar_modelo_forma_color.py`: `--solo-carga` permite verificar el
proveedor real y los textos con un fotograma sintético sin depender de la caché
M2d. La interfaz de producción y sus pruebas existentes permanecen intactas.
La app ya admitía modelos sin color; no se añadió una salida artificial.

## Artefacto concreto entregado

`exportacion_colab/Data_colab.zip`: 2 639 340 bytes (aproximadamente 2,64 MB).
SHA-256:

`811ce44ff022ca7ad827dc4db4d04af803ce7d307c346a91b47c4d1103509262`

Conteos por subconjunto y clase:

- Entrenamiento: **404 recortes**, 399 originales; cubo 119, cilindro 115,
  prisma triangular 117, no objetivo 53.
- Validación: **102 recortes**, 101 originales; cubo 30, cilindro 36,
  prisma triangular 23, no objetivo 13. Las tres formas superan 15.
- Referencia s10: **87 recortes**; cubo 30, cilindro 28, prisma triangular 18,
  no objetivo 11. Es una copia consumida, incluida también en el pool; no es
  una prueba independiente.

Forma×color, con orden **rojo / verde / azul**:

- Entrenamiento: cubo 95/24/0; cilindro 96/19/0; prisma 115/2/0;
  no objetivo 40/2/11.
- Validación: cubo 30/0/0; cilindro 32/4/0; prisma 16/7/0;
  no objetivo 13/0/0.
- Referencia s10: cubo 17/13/0; cilindro 13/15/0; prisma 16/2/0;
  no objetivo 0/0/11.

No hay positivos azules utilizables. El verde es escaso y no cubre todas las
combinaciones en validación. No se demuestra generalización de color.

Sesiones (las omitidas tienen cero):

- Entrenamiento: s01 12; s02 55; s03 27; s04 92; s05 44; s06 19; s08 11;
  s09 21; s10 77; s11 46.
- Validación: s01 17; s02 24; s04 8; s05 34; s08 11; s10 8.
- Referencia: s10 87. No hay s07 utilizable después del filtro.

Se usa el pliegue 0 de cinco, con dos fotos de margen, elegido por conteos y
no por resultados de CNN. Los originales, bloques, duplicados de original y
PNG exactos compartidos entre entrenamiento y validación son **cero**.
El margen temporal se comprueba antes de exportar. Se aceptan únicamente
fotos revisadas como `aceptada`.

Exclusiones de **recortes**: 116 por caja al borde, 17 por recorte con margen
al borde, 82 por tamaño menor de 24 px y 16 por aspecto inválido. Además se
purgan 28 recortes por margen temporal. Cero duplicados exactos de recorte
adicionales y cero exclusiones por relleno geométrico en esta corrida.
Exclusiones de **originales** anteriores al recorte: 317 rechazados, 127 con
varios candidatos sin dominante y 94 sin candidato. Estas unidades no se
suman como si todas fueran fotos distintas. Los motivos por fila están en el
manifiesto local; no se publica ninguna lista por foto.

## Fuga aleatoria y alcance de los resultados

La división aleatoria foto a foto de comprobación deja **100/100 originales de
validación compartiendo bloque con entrenamiento (100 %)**. Rótulo:
**OPTIMISTA, con fuga; no se usa para elegir**. La división entregada por bloques
tiene cero bloques compartidos. La comparación de exactitud/macro-F1 con la
misma red y semilla está implementada en el cuaderno, **pendiente de Colab**.
No se inventa una ventaja numérica de entrenamiento.

Las cifras históricas M2d (60,4 % val y 33,5 % s10 consumida) se muestran solo
como contexto, pues cambiaron filtros/población/protocolo. La sesión A no se
ha capturado y no se usa para selección, parada temprana ni umbrales.

Se observaron variaciones pequeñas entre exportaciones con idéntica huella
(402–404 entrenamiento, 102–103 validación), compatibles con la caducidad del
tracker durante `locate` bajo carga y el fallback rojo posterior. Se conserva
esa protección; solo se limita OpenCV offline a un hilo. No se promete
identidad entre reexportaciones. La comparación de configuraciones y semillas
debe usar **el mismo ZIP congelado**, cuya identidad sí se verifica al importar.

## Integridad y verificaciones

Árbol completo del dataset al iniciar y al terminar la exportación: 1768
archivos, 101 560 840 bytes; se excluyen solamente directorios `__pycache__` de
esa huella de contenido/rutas. Huella idéntica en esos dos momentos:

`f38aa09c8020727e66b760183f4e970aac9595a340b1ea5ad5f70913cd792883`

La instantánea de `.tools/snapshot_m11` conserva esa huella y sus archivos son
de solo lectura. `huella_origen.json` conserva la comprobación del momento de
exportar. Al cierre se detectó un cambio externo posterior, exclusivamente en
las fuentes `Integracion/dataset/burst.py` y `capture.py` de otro worktree. La
huella completa de origen pasó a
`3e5ef1e09425d54b0b345c3903dee768f20c543b045afdb29e428a2354fbad62`.
M11 no modificó ni restauró esos archivos.

Se comprobó por separado el contenido de los **datos** (1758 archivos,
101 330 631 bytes, excluyendo fuentes `.py` y `__pycache__`): fotos, derivados y
metadatos permanecen idénticos entre la instantánea inicial y el cierre. Su
SHA-256 inicial/final es
`52a22c2f4a78b6b62fb0ae4d5f1281b9c8953681c59cba8f563064e5eea223f2`.
`integridad_cierre.json` distingue ambos alcances. No se modificaron los
originales, sus etiquetas ni `dataset/metadata/manifest.csv` o `vision_v2.jsonl`.

Paridad del preprocesado con la app: **50 recortes reales, diferencia máxima
0,0**. El motor autónomo incluido en el ZIP coincide byte a byte con
`training/colab_runtime.py`. El cuaderno fue generado con `nbformat`, validado y
sus celdas Python se analizaron sintácticamente; todas carecen de salidas.
`nbformat` se usó desde ruedas extraídas en `.tools`, sin instalar dependencias
en los entornos del proyecto.

Las cifras finales de la suite y los commits se registran en
`validacion_software.json` al finalizar las comprobaciones. Los modelos de
juguete y los datasets de fixtures se crean exclusivamente en temporales.

Resultados observados:

- Suite inicial iniciada antes de editar (terminó después): **1081 pruebas,
  8 fallos, 4 errores, 18 omitidas**, 1710,797 s. La cifra histórica de 764 del
  documento base no era el tamaño actual de esta rama.
- Suite posterior con las mismas pruebas y guardas, salida incremental y
  OpenCV limitado a un hilo: **1089 pruebas, 5 fallos, 3 errores, 21 omitidas**,
  1214,797 s. No está en verde. Los fallos incluyen pérdida de sesión en ciclos
  simulados y cancelación de interfaz; los errores incluyen caducidad durante
  captura y timeout HTTP loopback de 0,18 s.
- Fixtures M11 en `.venv`: **5 aprobadas, 3 omitidas** por requerir Keras.
- Fixtures M11 en `.venv-train`, tres hilos: **8/8 aprobadas** en 74,098 s,
  incluyendo una época de entrenamiento sintético con ambas variantes y la
  importación de modelos de juguete con/sin color.
- Repeticiones aisladas de la unión de casos afectados y las dos pruebas
  inestables citadas por el prompt: **15/15 aprobadas al primer intento
  aislado**. No hicieron falta los intentos segundo/tercero previstos para las
  dos inestables. Se mantuvieron las guardas físicas/red, los límites y las
  aserciones. OpenCV y BLAS se limitaron a un hilo. Esto no borra los fallos de
  las ejecuciones completas; es evidencia de sensibilidad al entorno/carga.

No se tocó ningún archivo de control, seguridad, firmware, percepción,
localización ni pruebas existentes para obtener esos resultados. Queda
pendiente una suite general completamente verde en condiciones estables.

## Operación y pendientes

Consulta `docs/CNN_COLAB.md` para el procedimiento completo. Sube únicamente el
ZIP a `MyDrive/RobotInteligente/Data_colab.zip`, abre el cuaderno con GPU y ejecuta
las cinco secciones en orden. Descarga la carpeta completa de resultados.

```powershell
& 'C:\RobotInteligente4WD\.venv-train\Scripts\python.exe' scripts/importar_modelo_colab.py 'C:\Users\barre\Downloads\resultado_colab' --nombre colab-forma-s42-v1
```

La importación real queda pendiente de ese resultado. `models/current` real
no se ha reemplazado. El importador conserva los respaldos previos y mantiene
el modelo exploratorio. Sus metadatos declaran sesiones de entrenamiento,
selección y consumidas para el evaluador externo de M2e. Los umbrales se
seleccionan solo en validación con la tasa observada y su IC de Wilson; no
demuestran un límite poblacional del 2 % ni la tasa de consenso temporal.

No hay resultados de entrenamiento real de M11, mejora demostrada de H3,
independencia del color ni validación física. P0, pulsos, latencia y el resto de
las compuertas físicas del proyecto siguen pendientes; no se autoriza movimiento.
