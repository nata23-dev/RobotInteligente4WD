# FASE 03.1-R — Correcciones derivadas de la revisión externa

Trabaja sobre el proyecto C:\RobotInteligente4WD, en la rama feat/fase-03-vision.

Repositorio:
https://github.com/nata23-dev/RobotInteligente4WD

Commit revisado:
bd91084c3e07cbbf6827c0ac1e66e0b11e25b2f4

La Fase 03 reporta 96/96 pruebas satisfactorias. ChatGPT ha revisado directamente el código publicado en GitHub y ha identificado los siguientes puntos de mejora.

No reconstruyas módulos que funcionen correctamente. Realiza correcciones puntuales, conserva la arquitectura, la interfaz y las funcionalidades implementadas.

## 1. Independencia de la visualización original

Revisa ui/tabs/automatico.py, especialmente update_video(), y ui/tabs/dataset.py.

Actualmente, la vista Original depende de que VisionWorker produzca un resultado válido.

Corrige este comportamiento:

- La vista Original debe poder mostrar directamente un fotograma fresco de Camera.
- Aplica la orientación configurada sin overlays.
- Si falla la percepción, conserva el video original mientras siga siendo fresco.
- Las vistas Procesada y Máscara sí deben depender de resultados válidos de percepción.
- El contexto de IA deberá indicar que no existe una observación vigente.
- No reutilices imágenes antiguas para aparentar continuidad.
- Evita duplicar procesamiento innecesariamente.

Agrega pruebas que simulen una cámara operativa con un trabajador de percepción que falla.

## 2. Seguridad durante captura

Revisa app/application.py, especialmente capture_guard(), command(), start_burst() y _write_capture().

Actualmente, la ausencia de datos remotos puede interpretarse implícitamente como ausencia de movimiento.

Diferencia explícitamente:

- Robot conectado y desarmado.
- Robot armado.
- Robot con actuadores activos.
- Estado remoto desconocido.
- Simulación.
- Modo de captura exclusivamente con cámara, si se implementa posteriormente.

En el modo hardware real integrado, exige confirmación lógica reciente de estado desarmado y actuadores en reposo.

No confundas una desconexión con confirmación de seguridad.

Asegura que el armado no pueda coincidir con una escritura de captura y que una ráfaga se cancele inmediatamente al cambiar las condiciones de seguridad.

Revisa posibles condiciones de carrera entre la cola del despachador, capture_lock y las órdenes en ejecución.

STOP GLOBAL nunca debe esperar por un bloqueo de captura.

Mantén la autonomía deshabilitada.

## 3. Integridad de las capturas

Revisa dataset/capture.py.

Actualmente save_record() guarda el original y el manifiesto CSV antes de terminar el recorte y los metadatos complementarios.

Implementa un mecanismo seguro de registro completo o recuperación explícita ante fallos parciales.

Simula:

- Fallo de escritura del PNG.
- Fallo del manifiesto.
- Fallo del recorte.
- Fallo del JSONL.
- Cierre durante almacenamiento.

Evita entradas duplicadas, recortes huérfanos y originales contabilizados incorrectamente.

No elimines originales previamente existentes.

Comprueba que las regiones de interés correspondan a la figura etiquetada por el operador. Si aparecen varias figuras del mismo color y no es posible identificar inequívocamente la correcta, registra una advertencia y permite revisión humana.

## 4. Revisión y división del dataset

Revisa dataset/tools.py y las herramientas disponibles desde la interfaz Dataset.

Asegura que el operador pueda distinguir:

- Muestras sin revisar.
- Muestras aceptadas.
- Muestras rechazadas.

Implementa un mecanismo persistente de aceptación y rechazo si todavía no existe.

Las muestras rechazadas no deben ingresar al conjunto de entrenamiento.

Identifica duplicados exactos entre sesiones y evita que terminen en conjuntos diferentes.

La división debe:

- Conservar sesiones completas.
- Mantener originales y derivados juntos.
- Evitar fuga de información.
- Comprobar representación de las tres clases.
- Informar cantidades reales por conjunto, clase y color.
- Ser reproducible.
- Validar que los archivos utilizados existen.

No entrenes todavía ninguna CNN.

## 5. Configuración y ciclo de vida

Revisa los casos en los que la cola de trabajos se encuentra llena o un trabajador no consigue detenerse.

Evita que reconfiguring permanezca activado indefinidamente si no fue posible programar el trabajo de configuración.

Conserva los parámetros privados existentes.

No cambies timeout, heartbeat, patrones, pines ni límites de servos.

## 6. Validación

Conserva las 96 pruebas anteriores y agrega pruebas de regresión para los problemas corregidos.

Ejecuta:

- scripts/check_software.py.
- scripts/validate_phase03.py.
- compileall.
- pip check.
- INICIAR_APLICACION.bat --smoke-ui.

Utiliza exclusivamente simulación, mocks y fixtures.

No contactes al hardware físico.

No modifiques ni cargues firmware.

No implementes nuevas capacidades remotas de cámara sin evidencia del firmware original.

## 7. Documentación y Git

Actualiza ESTADO_PROYECTO_ROBOT_INTELIGENTE.md y el informe de validación de la Fase 03.

Registra:

- Hallazgos de revisión externa.
- Problemas confirmados.
- Correcciones.
- Pruebas nuevas.
- Limitaciones.
- Pendientes físicos.

Realiza un commit con mensaje:

fix: corregir regresiones y robustecer vision y dataset

Ejecuta la auditoría de publicación y Gitleaks antes de publicar.

Publica los cambios en feat/fase-03-vision.

No integres todavía la rama en main.

No utilices force push.

Entrega el SHA final, resultados de pruebas, archivos modificados y explicación de cada corrección.

No avances a la Fase 04. No amplíes innecesariamente el alcance de esta revisión. Prioriza la estabilidad y la proximidad de la entrega académica.