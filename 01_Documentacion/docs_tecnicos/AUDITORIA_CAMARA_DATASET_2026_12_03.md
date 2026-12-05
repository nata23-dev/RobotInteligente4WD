# Auditoría de video y captura — 03/12/2026

## 1. Estado inicial y alcance

Base local auditada: `6c044fc`, `feat/fase-09-integracion`, en
`C:\RobotInteligente4WD_wt\Integracion`. Corrección aislada en
`fix/auditoria-camara-dataset`, worktree `C:\RobotInteligente4WD_wt\CamaraDataset`.
`main` permanece en `4bd6ba6`. No se hizo push ni integración en otras ramas.

La carpeta `C:\RobotInteligente4WD` está en `feat/fase-04-base` @ `e3bd85a`:
**no es el mismo código que Integración**. El índice del plan y partes de la
bitácora conservaban descripciones históricas anteriores a M2. El código local
contiene M0, M0b, M0c/M0d, M1, M2, M3, M4, M5 y M6, calibraciones M7a, auditoría
HSV M8 y giros M9. M2c/M2d incorporan variantes y CNN de forma/color; M2e está
parcialmente implementado y su entrenamiento sigue en otro proceso. M10 está
en el worktree Parametros, no se incorporó a esta corrección.

Se leyeron AGENTS/CLAUDE, bitácora, plan v2/addenda v3, prompts de integración y
CNN, documentación de comunicaciones, validación 03.4-R, integración, CNN,
forma/color y relevo M2e; se contrastaron con código e historial. No se supone
que los refs locales de `origin` representen el estado remoto en tiempo real.

Integración tenía cambios previos en `dataset/metadata/manifest.csv` y
`vision_v2.jsonl`, y galerías sin versionar en `evidencias/fase05e/galerias/`.
Se conservaron. No se compartió su árbol de trabajo ni se detuvo el proceso
de entrenamiento preexistente. Las modificaciones cruzan propietarios M2/M6
y video/dataset por necesidad de esta auditoría; no se modificaron archivos
de etiquetas, entrenamiento, control, contratos ni firmware.

## 2. Causa reproducida del rechazo de captura

El literal plural «Fotogramas atrasados» no aparece en los fuentes revisados.
Los mensajes concretos son:

- `hardware/camera.py::Camera.snapshot`: **Video atrasado** cuando existe un
  frame que ya no satisface la frescura.
- `dataset/capture.py::DatasetCapture._validate`: **Fotograma atrasado;
  capture uno nuevo**, cuando la edad no pertenece a `[0, frame_max_age_s]`.
- `_write_capture` y `Burst` también rechazan video no fresco y cambios de sesión.

La captura ejecutaba `dataset.tools.review()` para obtener únicamente las
huellas de calidad anteriores. Esa función lee revisiones y manifiesto y,
por cada registro, resuelve su ruta y comprueba su existencia. En Windows,
con un historial de 1.250 registros sintéticos, ese recorrido agotó los
**0,8 s** antes de escribir. La validación dentro de la transacción rechazó
correctamente una imagen que había envejecido durante el trabajo de disco.
No es una incompatibilidad segundos/milisegundos ni una inferencia CNN
necesaria para capturar.

Se confirmó además sobre el historial vivo **en solo lectura**, sin ejecutar
`review`, `recover` ni `consistent`: parsear CSV/JSONL y repetir sus consultas
de rutas para los 1251 originales existentes tomó 5038,802 / 3766,863 /
2360,940 ms. Es el coste de consulta histórica, no una captura real ni una
medición de cámara; la evidencia está en `historial_real_lectura.json`.

Se reprodujo con la implementación anterior importada desde Integración,
sin modificarla, y con almacenamiento temporal. Es una **causa demostrada
en fixtures del rechazo**, no una prueba de que explique todos los atrasos
del stream físico del operador.

La corrección consulta solo el sidecar JSONL para las huellas, conservando
la última entrada por original y el mismo criterio SHA/dHash. No inspecciona
cada foto histórica. Sigue habiendo lectura y actualización del JSONL/CSV,
sin caché persistente que pudiera quedar desfasada tras una revisión.

## 3. Relojes, identidades y flujo

`received_at` usa `time.monotonic()` en **segundos**, justo después de
`VideoCapture.read()`. Es el instante en que OpenCV devuelve una imagen ya
decodificada en la PC. No es el instante de exposición del sensor, ni el
primer byte recibido del MJPEG. `processing_ms` y las muestras terminadas
en `_ms` usan `perf_counter()` convertido explícitamente a milisegundos.
No se halló mezcla de unidades en esta ruta. El límite local efectivo leído
en ambas configuraciones es `frame_max_age_s=0.8`; no se modificó.

Otros valores efectivos, sin divulgar direcciones ni claves: control HTTP
0,30 s, heartbeat 0,25 s, lease de controlador 0,65 s, timeout de cámara
1500 ms y reintento 1,5 s. Las dos configuraciones apuntan a los mismos
orígenes de cámara y control. `age_at_save_s` del CSV se toma al preparar el
manifiesto; la métrica `capture_total_ms` mide hasta completar el commit.

ESP32-CAM → Wi-Fi/MJPEG → FFmpeg/read/decodificación → `Camera.latest` →
`VisionWorker` → HSV/morfología/contornos → tracking/ArUco/overlays → UI.
La CNN se ejecuta desde `VisionObservationPort` en el consumidor de autonomía,
con un `Percept` memoizado por generación/ID/revisión. Dataset toma la imagen
original más reciente directamente de Camera y hace su propio análisis para
calidad/recorte; no depende de `VisionWorker` ni de la CNN.

- Camera conserva **un frame**, sin cola Python de video.
- Vision procesa una identidad una vez, y al terminar toma el último frame
  disponible. Descarta resultados caducados, cancelados o de otra generación/revisión.
- La UI actualiza solo la pestaña visible, aproximadamente cada 80 ms, y
  evita reconvertir/renderizar una misma combinación generación/ID/tamaño.
- Original usa una caché de orientación, no la imagen digital con overlays.
- CSV y JSONL conservan ID, generación, procedencia y recepción; el recorte
  conserva su relación con el original y su transformación.
- Jobs, eventos y comandos existentes tienen capacidad limitada; STOP
  mantiene su ruta independiente. No se cambiaron sus límites.

Los IDs y generaciones son locales a la recepción/conexión de la PC; no son
contadores de exposición proporcionados por la ESP32-CAM.

La ausencia de cola Python **no prueba ausencia de búferes internos de
FFmpeg, TCP o la cámara**. OpenCV no expone en esta ruta un tiempo de sensor
fiable ni una cuenta separada de imágenes MJPEG recibidas y decodificadas.
No se añadió un `CAP_PROP_BUFFERSIZE` que FFmpeg pudiera ignorar ni se
atribuyó a un cambio de umbral una solución de latencia.

## 4. Causas secundarias y correcciones

1. `CNNShapeProvider.__call__` mantenía el mismo cerrojo durante inferencia y
   consultas `track_text`/`agreement_summary` de la UI. Una inferencia lenta
   podía bloquear Tk. Ahora la inferencia tiene su propio mutex y las
   instantáneas se publican bajo un bloqueo breve. La regresión retiene una
   inferencia con un evento y comprueba que la consulta UI termina antes de liberarla.
2. El consenso usaba el reloj tomado **antes** de inferir. Ahora usa el instante
   de terminación de cada track: un voto que envejece durante inferencia no cuenta.
3. Un redimensionamiento del visor reutilizaba el `fresh` almacenado con una
   instantánea. Ahora recalcula su edad y oculta una imagen que caducó desde entonces.
4. Camera aceptaba un timestamp futuro si la resta era negativa. Camera y
   Vision exigen edad no negativa. No se amplió ningún margen.
5. Un error de `cap.release()` podía terminar el hilo fuera del bloque de
   recuperación. Se maneja sin conservar imagen válida ni impedir reintentos.
6. Los botones de Dataset se deshabilitaban sin expresar el motivo. Ahora
   muestran video/edad, captura en curso o el interlock remoto concreto en la
   franja inferior. El detalle completo, calidad y destino están en su ayuda
   emergente, y la calidad sigue en el diálogo de ráfagas. No se quita altura
   a la miniatura en ventanas compactas.
7. `Burst._run` cancelaba inmediatamente al cumplir el intervalo si no había
   otro ID, aunque el siguiente frame llegara fresco poco después. Ahora el
   intervalo es un mínimo: espera un ID distinto, con un plazo adicional
   acotado por `frame_max_age_s`, comprobando seguridad, frescura, cancelación
   y generación en cada espera. No reutiliza el ID previo ni amplía la
   antigüedad admitida. Reproducción: video de unos 3 FPS, intervalo 0,2 s;
   antes solo guardaba el primer frame, ahora completa los dos distintos.
8. La suite reveló una carrera de cierre de Tk: el tick podía destruir la
   ventana y luego su propietario volver a destruirla. `MainWindow.destroy`
   es ahora idempotente; una regresión invoca el cierre dos veces sin error.
9. `_write_capture` calculaba `dataset.counts()` dentro de la reserva de
   captura aunque `DatasetTab.show_saved` ya ignoraba ese valor. Se elimina
   ese recorrido redundante; el segundo campo del evento privado queda en
   `None` y la UI obtiene sus números reales mediante su resumen.
   `dataset_summary` retenía el bloqueo de almacenamiento durante el
   recorrido de rutas y la decodificación de la miniatura. Ahora toma el
   texto del manifiesto bajo `consistent`, libera el bloqueo y procesa esa
   instantánea fuera de él. Es seguro por el contrato de originales
   inmutables. `request_summary` agrupa solicitudes: una pendiente y una
   actualización posterior si hubo cambios, sin crear hilos ni una cola extra.

Archivos responsables/modificados: `dataset/capture.py`, `dataset/burst.py`, `hardware/camera.py`,
`ai/vision.py`, `ai/perception.py`, `ai/cnn_provider.py`,
`app/application.py`, `app/video_diagnostics.py`,
`ui/components/widgets.py`, `ui/main_window.py`,
`ui/tabs/automatico.py`, `ui/tabs/dataset.py`, `ui/dataset_view.py` y
el registro de evidencias de `scripts/validate_phase03.py`.

## 5. CNN, concurrencia y autonomía

El modelo se carga en la composición/reconfiguración de Application, no por
fotograma. La clasificación se limita a los tres tracks válidos de mayor
área por defecto; los recortes menores que `min_crop_px` no se infieren.
El presupuesto de 90 ms se revisa entre tracks: **no interrumpe** una llamada
individual lenta. No existe una cola ilimitada de inferencias. La memoización
de `VisionObservationPort` evita repetir el mismo frame desde ese puerto.

La ruta actual de CNN sigue siendo síncrona respecto al consumidor de
autonomía. No se reconstruyó como otro trabajador: Camera/Vision ya están
separadas y el fallo demostrado era el cerrojo de la UI. Tampoco hay un
limitador general de 5 Hz en el proveedor; la frecuencia depende del Runner,
del video y del coste de inferencia. Esto difiere del diseño propuesto en
el plan, y queda explícito. El diagnóstico mide llamadas e inferencias.

Una CNN muy lenta puede atrasar o abortar el Runner; sus compuertas, lease,
presupuestos, identidad, fuentes y caducidad continúan vigentes. La corrección
no convierte una clasificación tardía en autorización de movimiento. El
modelo operativo se ensaya sobre **imágenes sintéticas** para medir coste,
sin afirmar precisión con el robot ni corregir los problemas de generalización
ya declarados por M2d/M2e.

## 6. Admisión y almacenamiento del dataset

**Seguridad:** cierre/reconfiguración/fallo de ciclo de vida; conexión ESP32
verificada, trabajador vivo, estado remoto de 0…0,75 s, `armed`,
`motor_activo`, `brazo_ocupado` y `maintenance` explícitamente falsos; sin
sesión local, órdenes pendientes ni actuación en curso. El mutex de captura
sigue compartido con el despachador. No se habilita un modo «solo cámara»
para eludir estas condiciones con hardware integrado.

**Técnico:** sin frame fresco, timestamp futuro, generación/cámara sustituida,
procedencia inválida, etiquetas o sesión inválidas, incompatibilidad del
manifiesto, sidecar inválido, fallo de codificación, falta de permisos/espacio,
fallo de transacción o ráfaga cancelada. Los errores de escritura se propagan
y el journal conserva el rollback. No se comprobó físicamente el disco del
operador bajo apagón ni un escritor concurrente de otro proceso.

**Calidad:** luz, nitidez, resolución, objeto pequeño/ausente, similitud y
ambigüedad de candidatos siguen siendo advertencias. La falta de candidato
único omite el recorte, **no bloquea el original**. Un duplicado exacto solo
rechaza si el operador habilitó esa opción. No se modificaron umbrales,
etiquetas, revisiones ni el mecanismo aditivo de M0b.

Se revalida frescura y seguridad durante la transacción. Un disco tan lento
que supere el margen todavía puede provocar un rechazo seguro; no se cambió
esa política para conseguir un resultado favorable.

## 7. Métricas antes/después

Mismo benchmark de cinco destinos temporales independientes, 1.250 registros,
transformaciones y huellas sintéticas, límite de 0,8 s; entrenamiento ajeno
activo en la PC. Evidencias `benchmark_before.json` y `benchmark_after.json`.

| Resultado | Antes | Después |
|---|---:|---:|
| Capturas guardadas | 0/5 | 5/5 |
| Tiempo mínimo, ms | 1043,265 | 147,918 |
| Media, ms | 1427,710 | 232,206 |
| p50, ms | 1634,294 | 192,562 |
| p95, ms | 1723,298 | 346,206 |
| p99, ms | 1734,152 | 355,955 |
| Máximo, ms | 1736,866 | 358,392 |

Los percentiles se interpolan sobre **solo cinco muestras**; p95/p99 no son
una estimación robusta de colas de larga duración. La mejora de media fue
aproximadamente 83,7 %. El tiempo de un rechazo y el de un commit completo
son resultados de extremo a extremo diferentes; se muestran para explicar
el bloqueo, no como un benchmark universal de almacenamiento.

La matriz JSON registra tiempos HSV/tracking/inferencia, recepción decodificada,
procesamiento, descartes, CPU del proceso y memoria. Sus valores corresponden
a fixtures bajo carga de entrenamiento, no a FPS de ESP32-CAM ni a latencia de radio.
La prueba inicial de 30 s observó descarte de un resultado que caducó: **no se
publicó como fresco**. Una escena sintética estática no prueba detección de
congelamiento físico; la autonomía dispone de su comprobación de contenido
cuando espera un cambio después de actuar.

Matriz final, ventanas independientes: A 31,67 FPS decodificados; C 30,31
decodificados y 13,15 procesados; D 28,15 y 10,03; K 28,64 y 9,09.
Son imágenes de un productor sintético (pausa de 30 ms), **no FPS reales
de cámara**. Se descartan IDs intermedios en vez de acumularlos.
El modelo operativo `models/current`, leído sin modificarlo, hizo 14
inferencias sobre recortes sintéticos: media 14,089 ms, p50 10,284,
p95 32,181, p99 36,725, mínimo 3,485 y máximo 37,861 ms. Incluye
preprocesamiento, consenso y verificación de color del proveedor, no solo
la red. El ensayo solicitó aproximadamente 5 Hz (observados 4,50), sin
atribuir ese límite al proveedor de producción. No es evaluación de exactitud.
En J avanzaron 834 frames en 30 s y se publicaron 323 resultados; memoria
del proceso al final 72.380.416 bytes. Esa observación breve no prueba
ausencia de fugas durante horas. Los JSON incluyen CPU/working set y todos
los percentiles de HSV y tracking, con muestras/carga explícitas.

## 8. Instrumentación

Muestras acotadas a 300 por etapa y 50 rechazos; cálculo de mínimos/máximos,
media y p50/p95/p99 solo al consultar. Sin grabar imágenes ni hacer E/S por frame.
Se registran read+decode, HSV/detección, seguimiento, proceso, inferencias,
edad procesada/mostrada/candidata, preparación/commit, saltos de IDs y descartes.
El FPS de visualización cuenta identidades nuevas renderizadas, no cada tick de Tk.
CPU es consumo del proceso relativo al tiempo transcurrido y puede superar
100 % si usa varios núcleos; memoria es working set Windows cuando está disponible.

Configuración → Mantenimiento → Exportar registros añade `video.json` a
`comunicaciones.json`. Incluye edad actual y tamaño de las colas de trabajos
y comandos; los buzones de video no tienen backlog. No exporta imágenes,
URLs, claves, sesiones de control ni respuestas HTTP arbitrarias.
La medición recibida en PC **no se presenta como latencia sensor→PC**.

## 9. Pruebas y matriz A–L

Línea base real: **1081 ejecutadas; 1061 aprobadas; 1 fallo; 1 error;
18 omitidas; 862,406 s**. Las omisiones corresponden a TensorFlow ausente
en el entorno de aplicación. No se instaló ni se utilizó el entorno de
entrenamiento ocupado por otro proceso.

El fallo base fue `OriginalIndependenceUITests.test_original_survives_perception_failure_and_expires`:
su frame único puede caducar mientras Tk inicializa/navega bajo carga. El
error base fue la caducidad al construir un dataset temporal en
`AuditReadOnlyAndSuspectsCsvTest`. La tanda enfocada de 104 pruebas tuvo
otra caducidad en duplicados y el mismo caso UI. Se conservaron los resultados
fallidos y las aserciones. La repetición perfilada del caso UI pasó.

Regresiones añadidas en `tests/test_video_capture_audit.py`: historial grande
sin recorrer originales; rollback por caducidad durante commit; tiempo futuro;
redimensionamiento de imagen caducada; recuperación de excepción en release;
UI libre durante inferencia retenida; caducidad del voto al terminar inferencia;
muestras acotadas/percentiles y categorías de rechazo; espera de nuevo frame
con intervalo menor que el periodo del video y destrucción doble de ventana.
Se añadieron también el resumen lento sin bloquear almacenamiento, la
eliminación del conteo inútil y la agrupación de solicitudes sin perder la
última actualización. Son **trece pruebas**, con fixtures y temporales,
sin dataset real.

La corrida intermedia de 1089 pruebas terminó con 1069 aprobadas, dos fallos
y 18 omitidas: el caso UI intermitente y un recorte real introducido por
añadir dos líneas dentro de la tarjeta de captura. Este último se corrigió
reutilizando la franja inferior y se revalidó con la prueba compacta existente
sin modificar sus aserciones. Once pruebas enfocadas (incluidos ambos casos
UI y las nueve regresiones) pasaron después. El registro intermedio se conserva;
sus 5604,781 s incluyen una interrupción del canal de herramientas y no deben
usarse como métrica de rendimiento normal.

La validación gráfica independiente completó 20 layouts sin recortes y
con STOP visible. Los contadores 1/10 y 5/10 de `ui_report.json` y
`ui_report_final.json` se tomaron antes de esperar la finalización de la
ráfaga: **son cuentas parciales, no demuestran ni éxito ni fallo del lote**.
Se corrigió el validador para esperar de forma acotada y registrar también
el estado final y los rechazos. La repetición secuencial guardó 10 imágenes
y registró 10 commits sin rechazos (`ui_report_secuencial.json`), aunque
su texto UI se muestreó todavía en 9/10; el registro definitivo se toma
después de procesar los eventos finales. Media 388,023 ms, p95 653,136 ms,
máximo 656,788 ms por captura; edad candidata máxima 0,094 s. Se conservó
el margen de 0,8 s. La matriz separada completó 3/3 y la regresión de video
lento completó 2/2.

El ensayo alternado de OpenCV con cuatro/un hilos no mostró una ventaja
consistente bajo carga variable (`opencv_threads.json`); por ello no se
cambió globalmente el número de hilos de la aplicación. No se confunde
limitación de recursos con un error de unidades o una razón para ampliar
los umbrales de seguridad.

Otra corrida completa, con contención y validaciones gráficas simultáneas,
ejecutó 1090 pruebas: 1064 aprobadas, cinco fallos (incluidos subcasos),
tres errores y 18 omitidas en 816,985 s. Además del frame único caducado,
hubo timeout HTTP de loopback, rechazo seguro de un fixture por edad,
abortos del simulador por sesión/retroalimentación y el cierre doble de Tk
corregido arriba. No se eliminaron pruebas ni se relajaron las aserciones.
La comprobación de cierre se ejecuta secuencialmente con OpenCV/BLAS a un
hilo y prioridad **AboveNormal solo del proceso de pruebas**, manteniendo
el entrenamiento ajeno. Esa es una condición de validación explícita, no
un cambio de configuración de la aplicación ni una garantía de operación
bajo cualquier carga del sistema.

La corrida de 1091 pruebas con esas condiciones pasó: 1073 aprobadas,
0 fallos, 0 errores y 18 omitidas, 450,609 s (`suite_1091.json`). Tras
corregir los recorridos estadísticos adicionales, la **suite final actual
de 1094 pruebas pasó: 1076 aprobadas, 0 fallos, 0 errores, 18 omitidas,
431,562 s** (`final_suite.json` y `condiciones_validacion.json`).
No se modificó ninguna prueba existente; las 13 añadidas usan datos temporales.

**Límite residual demostrado:** el validador que sí espera la finalización
observó una ráfaga 1/10 cancelada por edad (`ui_report_definitivo.json`).
Después de retirar el bloqueo del resumen, otra corrida normal con el
entrenamiento ajeno activo terminó 4/10 con el mismo rechazo explícito
(`ui_report_sin_bloqueo_resumen.json`). Las cuatro capturas completas
tardaron 112,464–146,024 ms, pero la siguiente tuvo 948,619 ms de pared
en percepción y 1498,588 ms de preparación. El guard la rechazó y no dejó
una muestra parcial. Esos tiempos incluyen la planificación del sistema:
no aíslan consumo de CPU puro ni permiten atribuir causa a hardware/red.
No se certifican ráfagas estables bajo esa carga concurrente. El éxito
secuencial anterior de diez commits y el ensayo 3/3 no ocultan esta limitación.

**Cierre gráfico con recursos acotados:** con las mismas condiciones de la
suite final (un hilo OpenCV/BLAS y AboveNormal solo en ese proceso), la UI
terminó **10/10 · Completada**, sin ráfaga pendiente, sin timeout y sin
rechazos. Tiempo de captura: media 149,191 ms, p50 153,736 ms,
p95 174,728 ms, p99 179,580 ms y máximo 180,792 ms; edad candidata máxima
0,094 s. Se verificaron nuevamente 20 layouts sin problemas y STOP visible.
Evidencia: `ui_report_condiciones_acotadas.json`. No equivale a un ensayo
físico ni elimina los resultados desfavorables a prioridad normal bajo carga.

Validación final de la suite y layouts: consultar el cierre de este informe
y los resúmenes en `evidencias/auditoria_camara_20261203/`.

- **A:** Camera sin proceso, fixture de adquisición a intervalos de 30 ms.
- **B:** HSV se mide como etapa; no existe un modo operativo separado de HSV
  sin tracking. No se inventó una configuración de la aplicación para compararlo.
- **C:** Vision real con HSV, seguimiento, ArUco y overlays sobre fixture.
- **D:** modelo CNN local cargado una vez, sobre imágenes sintéticas, con video activo.
- **E/H:** Tk real con feeder sintético, Dataset, vistas y cambios de pestaña;
  casos existentes, regresión de resize y validador de layouts.
- **F:** original guardado con la inferencia artificialmente retenida.
- **G:** tres capturas de ráfaga, IDs distintos, eventos de completada.
- **I:** parar/reiniciar e invalidar video; reconexión por pérdida y por release
  en las pruebas de Camera. Recuperación Wi-Fi física pendiente.
- **J:** estabilidad sintética de 30 s; no es una prueba de horas ni de fuga lenta.
- **K:** inferencia retenida por evento, recepción/percepción/captura continúan.
- **L:** caducidad y congelamiento en pruebas existentes de cámara/Runner y las
  regresiones nuevas. No se confunde imagen estática con video congelado.

## 10. Integridad

Se usó `dataset.inventory.snapshot`, de solo lectura, sin `consistent()` ni
`recover()` sobre el dataset vivo. Inicial: carpeta principal e Integración,
cada una con **1758 archivos de datos** (1251 originales, 500 recortes,
5 metadatos y 2 marcadores Git); worktree nuevo con 415 archivos (250
originales y 161 recortes versionados). No se alteraron metadatos previos,
fotografías, etiquetas, modelos ni configuraciones locales.

Las instantáneas completas se guardan fuera del repositorio, en
`C:\RobotInteligente4WD_wt\auditoria_camera_evidencias\dataset_before.json`
y `dataset_after.json`; el resumen de comparación se incorpora como evidencia.
No se inició ninguna operación escritora sobre el dataset real y por ello
no se necesitó restaurarlo ni generar un respaldo nuevo para esta auditoría.
La comparación final es **idéntica en las tres copias**, incluyendo SHA-256,
tamaños y `mtime_ns`, sin añadidos, ausentes, modificados ni errores de lectura.
Antes de abrir la aplicación operativa o capturar realmente, se requiere el
respaldo verificable del apartado siguiente, pues su constructor puede recuperar journals.

## 11. Comunicaciones físicas y límites de la evidencia

El operador autorizó lecturas y video y confirmó actuadores sin alimentación.
Se hicieron solo GET de `state` y apertura del stream; no se instanció un
Dispatcher operativo ni se enviaron STOP, armado, movimientos, servos o heartbeat.
El intento produjo **0/10 estados** por connect timeout y **0 frames** en
12 s con cuatro fallos de apertura. Después el operador explicó que conectarse
al Wi-Fi del robot interrumpe Internet y la sesión. No se cambiaron redes.

Esto demuestra **falta de conectividad desde la red de esta sesión**; no
demuestra daño, alimentación deficiente, pérdida porcentual de paquetes ni
fallo de los ESP32. No se obtuvieron FPS, latencia, estabilidad ni concurrencia
HTTP/video físicos. No hay base para cambiar firmware, topología Wi-Fi ni timeouts.

## 12. Procedimiento local para el operador

Mantener motores y servos físicamente sin alimentación durante todas estas
pruebas. Los comandos de diagnóstico no usan Internet ni la aplicación de
control. Ejecutarlos después de guardar esta conversación y conectarse al
Wi-Fi del robot. No abrir dos lectores/escritores de dataset en paralelo.

```powershell
$py = 'C:\RobotInteligente4WD\.venv\Scripts\python.exe'
$fix = 'C:\RobotInteligente4WD_wt\CamaraDataset'
$operativo = 'C:\RobotInteligente4WD_wt\Integracion'
$salida = 'C:\RobotInteligente4WD_wt\auditoria_camera_evidencias\operador'
# A: 60 s de video sin procesamiento, más 10 GET de estado con video abierto.
& $py "$fix\scripts\diagnose_video.py" --project-root $operativo --seconds 60 --state --actuators-off --output "$salida\A.json"
# C: mismo backend, con HSV/tracking/ArUco.
& $py "$fix\scripts\diagnose_video.py" --project-root $operativo --seconds 60 --processing --state --actuators-off --output "$salida\C.json"
# Estabilidad (30 minutos, cancelable con Ctrl+C; no escribe fotografías).
& $py "$fix\scripts\diagnose_video.py" --project-root $operativo --seconds 1800 --processing --actuators-off --output "$salida\prolongada.json"
```

Comprobar primero que se reciben frames y que los GET confirman reposo. Con
video en marcha, cambiar brevemente de red o apagar solo la cámara y volver:
debe invalidarse la imagen y recuperarse una generación nueva. No medir
latencia física con `age_s`: grabar conjuntamente un cronómetro/evento visible
ante el sensor y su imagen en la PC para estimar sensor→pantalla.

Para la captura operativa: esperar a que termine el entrenamiento/edición
ajenos, integrar **este commit** en una rama de integración con la aplicación
cerrada y conservar los archivos privados de esa carpeta. **No cambiar
simplemente a esta carpeta nueva para operar**: no contiene configuración,
modelo ni todas las fotos vivas. No sobrescribirla copiando todo el proyecto.

Antes de abrir Application sobre datos reales, con todos los escritores cerrados:

```powershell
& $py "$fix\scripts\dataset_inventory.py" backup --project-root $operativo
# Sustituir la ruta por el ZIP concreto que acaba de indicar «Respaldo correcto».
$zip = 'RUTA_COMPLETA_DEL_ZIP_INDICADO_POR_BACKUP'
& $py "$fix\scripts\dataset_inventory.py" verify $zip --project-root $operativo --against-live
```

Después de verificar el respaldo: abrir la aplicación corregida en esa rama,
verificar el ESP32 sin armar, entrar a Dataset y comprobar el motivo visible
de admisión. Elegir etiquetas/sesión nuevas válidas; guardar una foto y una
ráfaga de tres. Confirmar PNG original, fila CSV, registro JSONL, ID,
generación/procedencia y relación del recorte; advertencias de calidad no
deben bloquear el original salvo la opción explícita de duplicados. Cambiar
Automático/Manual/Dataset; no iniciar autonomía ni armar. Cortar el video:
deben bloquearse captura y ráfaga, ocultarse la imagen vieja y requerirse un
frame válido nuevo al recuperar. Exportar registros y comparar los hashes
de los originales anteriores contra el respaldo.

## 13. Cierre, riesgos y entrega

Comprobaciones finales de software: suite vigente **1094 / 1076 aprobadas /
18 omitidas / 0 fallos / 0 errores**, `compileall` correcto y `pip check`
sin dependencias rotas. Las condiciones de recursos del proceso de pruebas
están explicitadas en §9 y en su JSON; la aplicación conserva sus defaults.

Para reproducir exactamente la comprobación acotada en este equipo, sin
modificar el ejecutor ni el entorno instalado:

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' 'C:\RobotInteligente4WD_wt\auditoria_camera_evidencias\run_release_checks.py'
```

El driver externo únicamente fija los hilos/prioridad de su proceso, duplica
el log incremental y ejecuta `scripts/check_software.py` con sus protecciones
de red/cámara intactas. Los logs completos y drivers permanecen fuera de Git
en `C:\RobotInteligente4WD_wt\auditoria_camera_evidencias\`; los JSON
saneados, captura sintética inspeccionada y este informe sí se entregan.

Publicación: Gitleaks redactado sin hallazgos. El auditor con credenciales
locales conocidas produjo cinco coincidencias preexistentes en tres blobs
históricos y en índice/árbol de `ai/cnn_classifier.py`. La revisión por AST
confirmó que todas están dentro del alfabeto hexadecimal estándar del
validador de hashes, no en material de autenticación. Se conserva el informe
original y la revisión, sin suprimir reglas ni valores de credenciales.
Los archivos nuevos/modificados no coinciden con los secretos locales.

**Implementado y revisado por código:** corrección del historial de captura,
mutex de CNN, reloj de consenso, frescura del visor y métricas/mensajes.
**Probado con fixtures:** reproducción antes/después, captura/ráfagas,
CNN lenta, edades, rollback y recuperación de backend.
**Simulado:** escenarios de autonomía de la suite; no son movimientos físicos.
**Físico validado:** ninguno nuevo. **Validación definitiva:** pendiente de
las pruebas del operador en su red.

Riesgos abiertos: búferes de cámara/FFmpeg y latencia sensor-PC sin medir;
carga de entrenamiento y Tk bajo CPU compartida; disco lento que exceda el
margen; presupuesto CNN que no interrumpe inferencias; prueba prolongada
real y generalización CNN pendientes. Las compuertas físicas y P0 conservan
su estado previo, sin resolverlas ni debilitarlas desde esta auditoría.

La corrección se entrega en un commit local de `fix/auditoria-camara-dataset`.
El SHA se obtiene con `git log -1` y se comunica al cerrar. No se integra en
`main`, no se publica y no modifica el worktree ocupado por M2e.
