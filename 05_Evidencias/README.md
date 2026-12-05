# Evidencias compartidas

Índice añadido el 29/11/2026. Cada informe conserva su fecha y resultado original. La publicación de un archivo no convierte una simulación en una prueba física ni implica que sus resultados hayan sido repetidos hoy.

- `ui_*.png`, `ui_fase01_1/`: capturas históricas de la interfaz; las ventanas muestran simulación o estado desconectado.
- `fase03/`, `fase03_1R/`, `fase03_3C/`, `fase03_4R/`: validaciones de software, fixtures geométricas, pruebas loopback, perfiles de rendimiento y capturas Tk reales alimentadas por `fixture_prueba`. Los informes que dicen cero imágenes reales se refieren a su destino temporal de pruebas, no al dataset real actual.
- `consolidacion_2026_11_24/`: auditorías/publicación y evidencias históricas de esa fecha.
- `registros/robot_saneado.log`: copia compartible del registro local; los errores históricos no se presentan como nuevos fallos de esta consolidación. El registro activo `logs/robot.log` continúa ignorado.
- `consolidacion_2026_11_29/`: inventarios y validaciones de la consolidación actual. Las ejecuciones efímeras van a `ejecuciones_locales/` y se mantienen ignoradas; los informes revisados se comparten.

Las **capturas físicas de cámara** son las 134 fotografías en `../dataset/images/`, con `source=camara_real` en el manifiesto y 59 derivados. Las observaciones físicas comunicadas por el operador están documentadas en la bitácora; no se encontró una grabación física adicional de esas pruebas para incorporar. No atribuir latencia de fixtures a la radio del robot.

Se inspeccionaron hojas de contacto de todas las capturas PNG históricas y originales del dataset. No se observaron caras, documentos de identidad o claves visibles en ellas; algunas imágenes contienen manos, objetos personales o fondo del espacio de trabajo, preservados conforme a la autorización de publicar el dataset. Las pantallas de configuración inspeccionadas muestran campos vacíos o datos de simulación. Las fuentes textuales se revisan mediante los auditores de credenciales. Estas comprobaciones no equivalen a OCR exhaustivo ni a detección de secretos desconocidos en binarios.
