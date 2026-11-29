# FASE 03.4-R — Calibración avanzada de visión artificial y perfeccionamiento del control manual

## 1. Contexto del proyecto

Continúa trabajando sobre el proyecto existente RobotInteligente4WD.

- Directorio: `C:\RobotInteligente4WD`
- Repositorio: https://github.com/nata23-dev/RobotInteligente4WD
- Rama: `feat/fase-03-vision`
- Último commit revisado: `7c158295e1ef7b9576ef5863ccb53cbe4f21aa61`
- Última regresión: 141/141 pruebas satisfactorias.
- Fecha límite del proyecto: 30 de noviembre de 2026.

Antes de modificar cualquier archivo, revisa el estado actual del repositorio, la configuración privada, la bitácora, la arquitectura y los posibles avances posteriores legítimos.

No reconstruyas la aplicación desde cero.

## 2. Resultados de las pruebas físicas realizadas por el operador

Durante las pruebas físicas del 25 de noviembre de 2026, el operador confirmó:

- La aplicación establece comunicación con el ESP32 principal.
- Ya no se presentan las desconexiones recurrentes observadas anteriormente.
- La cámara transmite video correctamente.
- El carro responde correctamente a los movimientos manuales en todas las direcciones probadas.
- La garra abre y cierra correctamente.
- El servo de giro horizontal de la base funciona correctamente.
- El operador ha comenzado a capturar imágenes reales para el dataset.

Configuración física actual:

| Actuador | GPIO | Límites |
|---|---|---|
| Garra | 21 | 35°–60° |
| Base horizontal | 18 | 35°–115° |

Centro de la base: 75°.

Problemas pendientes observados:

- La imagen de la cámara está girada lateralmente y requiere una rotación de 90° hacia la izquierda.
- La segmentación detecta objetos del fondo que no corresponden a las figuras.
- La detección debe admitir diferentes tonalidades de rojo, verde y azul.
- Los controles manuales del brazo pueden mejorarse.
- Todavía no existe un modelo CNN entrenado con el dataset real.
- Continúa pendiente la incidencia independiente del movimiento inesperado de una rueda al encender el robot.

Registra estos resultados como pruebas comunicadas por el operador. No afirmes haber ejecutado personalmente las pruebas físicas.

## 3. Objetivos de esta fase

Implementar integralmente:

1. Corrección de orientación de cámara.
2. Calibración avanzada de colores HSV.
3. Reconocimiento de distintas tonalidades.
4. Reducción de falsas detecciones.
5. Región de búsqueda configurable.
6. Calibración visual interactiva.
7. Seguimiento temporal más robusto.
8. Mejoras en Dataset Studio.
9. Perfeccionamiento del control manual del brazo.
10. Preparación de la interfaz para la futura clasificación neuronal.
11. Conservación de todas las funciones y mecanismos de seguridad existentes.

## 4. Corrección de orientación de cámara

El operador solicita girar la imagen 90° hacia la izquierda.

La implementación actual utiliza:

- 90°: rotación horaria.
- 180°: inversión completa.
- 270°: rotación antihoraria de 90°.

Verifica la orientación actualmente guardada en la configuración privada.

Si permanece en 0°, establece 270°. Si ya tiene otra orientación, evita aplicar una rotación duplicada y determina el ajuste correcto.

Conserva opciones claramente identificadas:

- Original.
- 90° izquierda.
- 90° derecha.
- 180°.
- Inversión horizontal.
- Inversión vertical.

La corrección debe aplicarse coherentemente a:

- Visualización original normalizada.
- Imagen procesada.
- Máscaras HSV.
- Detecciones.
- Seguimiento.
- Coordenadas.
- Marcadores ArUco.
- Región de búsqueda.
- Región de recogida.
- Capturas del dataset.
- Recortes destinados a entrenamiento.

No deformar la imagen ni alterar su relación de aspecto.

No recortar innecesariamente el campo visual.

Mantén los ajustes digitales neutrales inicialmente, salvo que existan valores previamente calibrados por el operador.

No modificar el firmware de la ESP32-CAM.

## 5. Protección del dataset existente

El operador ya comenzó a capturar fotografías reales.

Antes de implementar cualquier cambio:

- Inspecciona la estructura del dataset.
- Registra la cantidad de originales y derivados existentes.
- Comprueba su integridad.
- Conserva sus etiquetas, sesiones y metadatos.
- Realiza un respaldo local verificable.
- Registra hashes de los archivos originales existentes.

Está prohibido:

- Eliminar fotografías.
- Sobrescribir originales.
- Reiniciar el dataset.
- Modificar etiquetas automáticamente.
- Publicar fotografías privadas en GitHub.
- Inventar imágenes capturadas.

Si existen imágenes con orientación incorrecta, identifica la transformación que tenían al guardarse.

Implementa, si es necesario, una herramienta no destructiva para generar versiones normalizadas y nuevos recortes.

No aplicar indiscriminadamente 270° a todas las imágenes anteriores: algunas podrían haber sido corregidas previamente.

Cuando no pueda determinarse la orientación correcta mediante metadatos, dejar la imagen pendiente de revisión manual.

Mantener trazabilidad entre original y derivado.

## 6. Detección de múltiples tonalidades de color

El sistema no debe limitarse a rojo, verde y azul puros.

Debe reconocer, dentro de límites calibrados:

### Rojo

- Rojo oscuro.
- Rojo intenso.
- Rojo claro.
- Rojo carmesí.
- Tonalidades rojizas válidas bajo sombras e iluminación variable.

### Verde

- Verde oscuro.
- Verde intenso.
- Verde claro.
- Verde lima.
- Tonalidades verdes bajo diferentes condiciones de iluminación.

### Azul

- Azul oscuro.
- Azul marino.
- Azul intenso.
- Azul claro.
- Azul cielo.
- Tonalidades cercanas al azul celeste.

Todas las tonalidades deben agruparse en las tres categorías principales:

- Rojo.
- Verde.
- Azul.

No crear clases neuronales independientes por tonalidad.

Utiliza HSV como espacio principal de segmentación.

Recuerda que OpenCV utiliza:

- H: 0–179.
- S: 0–255.
- V: 0–255.

Evalúa como perfil inicial ampliado los siguientes intervalos:

| Color | H mínimo–máximo | S mínimo–máximo | V mínimo–máximo |
|---|---|---|---|
| Rojo 1 | 0–15 | 55–255 | 35–255 |
| Rojo 2 | 165–179 | 55–255 | 35–255 |
| Verde | 35–89 | 45–255 | 35–255 |
| Azul | 90–135 | 45–255 | 35–255 |

Estos valores son exclusivamente un punto de partida experimental, no una calibración física validada.

Conserva el perfil anterior y permite comparar resultados.

Evita ampliar indiscriminadamente los intervalos, ya que esto puede incrementar las falsas detecciones.

## 7. Múltiples intervalos HSV configurables

Actualmente el sistema utiliza una cantidad fija de intervalos por color.

Modifica esa limitación para permitir varios intervalos independientes por categoría.

Por ejemplo, dentro de azul:

- Azul oscuro.
- Azul estándar.
- Azul claro.

Cada intervalo debe tener:

- Nombre descriptivo.
- H mínimo y máximo.
- S mínimo y máximo.
- V mínimo y máximo.
- Estado habilitado o deshabilitado.

Las máscaras de intervalos correspondientes al mismo color deben combinarse mediante operaciones OR.

Implementa:

- Validación de límites.
- Protección contra configuraciones inválidas.
- Detección de solapamientos entre categorías.
- Resolución de candidatos ambiguos.
- Migración compatible de configuraciones anteriores.
- Restauración de valores originales.

No permitir que un mismo objeto genere duplicados por pertenecer a varios intervalos del mismo color.

Si un candidato resulta ambiguo entre categorías diferentes, indicar incertidumbre en lugar de asignar arbitrariamente un color.

## 8. Calibración interactiva sobre la imagen

Implementa una herramienta integrada en la aplicación denominada Calibrador de colores.

Debe permitir que el operador seleccione directamente una figura visible en la cámara.

Flujo:

1. Seleccionar rojo, verde o azul.
2. Seleccionar una región de la imagen que contenga el color deseado.
3. Obtener muestras HSV de los píxeles seleccionados.
4. Mostrar estadísticas robustas de dichas muestras.
5. Proponer un intervalo HSV.
6. Mostrar una previsualización de la máscara resultante.
7. Permitir ajustar sus límites.
8. Agregar la tonalidad al perfil existente.
9. Guardar únicamente mediante confirmación explícita.

Utiliza regiones de muestra, no depender exclusivamente de un píxel.

Considera:

- Mediana.
- Percentiles.
- Dispersión.
- Exclusión de reflejos.
- Exclusión de píxeles con saturación insuficiente.
- Tratamiento circular del matiz rojo.

Permite agregar varias muestras del mismo color bajo diferentes iluminaciones.

La previsualización debe actualizarse en tiempo real sin reconstruir toda la aplicación ni interrumpir innecesariamente la comunicación con el ESP32.

Los ajustes experimentales no deben modificar la configuración permanente hasta que el operador confirme.

Incluir opciones:

- Aplicar.
- Cancelar.
- Restaurar.
- Agregar muestra.
- Eliminar muestra.
- Restablecer perfil.

Las coordenadas seleccionadas deben corresponder correctamente a la imagen original normalizada, considerando escalado, rotación y espacios laterales del visor.

## 9. Región de búsqueda configurable

Actualmente se analizan regiones coloreadas de prácticamente toda la imagen, provocando detecciones de objetos del fondo.

Implementa una región de búsqueda independiente de la región de recogida.

Debe permitir:

- Seleccionar una región rectangular mediante interacción visual.
- Ajustar sus límites.
- Visualizarla sobre la imagen.
- Habilitarla y deshabilitarla.
- Restaurar el análisis de la imagen completa.
- Guardarla mediante coordenadas normalizadas.

La región de búsqueda debe utilizarse para restringir la segmentación o admisión de candidatos.

No modificar la región de recogida existente, que tiene una finalidad diferente.

Permite excluir:

- Paredes.
- Personas del fondo.
- Muebles.
- Mochilas.
- Ropa.
- Componentes visibles del propio robot.
- Otras zonas irrelevantes.

No imponer una región inferior fija sin comprobar el montaje real de la cámara.

La configuración debe adaptarse al campo visual y al espacio de trabajo.

Verifica que las coordenadas de detección sigan siendo correctas respecto a la imagen completa.

## 10. Reducción de falsas detecciones

Mejora el procesamiento de candidatos utilizando criterios configurables como:

- Área mínima absoluta o normalizada.
- Área máxima relativa.
- Dimensiones mínimas.
- Relación de aspecto.
- Solidez.
- Extensión del contorno.
- Proporción de píxeles del color detectado.
- Contacto con los bordes de la región de búsqueda.
- Coherencia temporal.

Conserva las operaciones morfológicas de apertura y cierre.

Permite configurar los kernels y previsualizar sus efectos.

No utilizar filtros geométricos tan restrictivos que eliminen figuras válidas vistas desde diferentes perspectivas.

Especialmente:

- Un cilindro puede presentar una silueta rectangular.
- Un cubo puede presentar contornos de cuatro, cinco o seis vértices aparentes.
- Un prisma triangular cambia considerablemente su apariencia con la orientación.

No clasificar una figura tridimensional únicamente por la cantidad de vértices del contorno.

Distingue entre:

- Región coloreada.
- Candidato válido.
- Objeto seguido.
- Figura clasificada por un modelo neuronal.

## 11. Seguimiento temporal

Mejora el seguimiento para reducir detecciones intermitentes.

Implementa:

- Confirmación configurable durante varios fotogramas.
- Asociación por proximidad, color y tamaño.
- Estabilidad de centroides.
- Identificadores temporales de seguimiento.
- Tolerancia limitada a pérdidas de fotogramas.
- Eliminación de objetivos obsoletos.
- Selección consistente del objetivo principal.

Como configuración experimental inicial, evaluar confirmación en tres fotogramas consecutivos o un criterio equivalente.

No mantener un objetivo como válido si los fotogramas están congelados o dejan de recibirse.

No convertir automáticamente un objeto seguido en una figura clasificada.

Conserva la arquitectura de procesamiento mediante el fotograma más reciente, evitando acumulaciones de trabajo.

## 12. Perfiles de calibración

Permite guardar diferentes perfiles de visión, por ejemplo:

- Iluminación natural.
- Iluminación artificial.
- Ambiente oscuro.
- Perfil personalizado.

Cada perfil debe poder conservar:

- Intervalos HSV.
- Ajustes digitales.
- Filtros geométricos.
- Región de búsqueda.
- Parámetros morfológicos.
- Parámetros de seguimiento.

Incluir opciones para:

- Crear.
- Seleccionar.
- Duplicar.
- Renombrar.
- Eliminar perfiles personalizados.
- Restaurar valores predeterminados.

No eliminar el perfil original.

No inventar perfiles físicamente calibrados. Los perfiles de ejemplo deben identificarse como experimentales.

## 13. Mejoras de Dataset Studio

Conserva la meta inicial:

| Figura | Rojo | Verde | Azul | Total |
|---|---:|---:|---:|---:|
| Cubo | 50 | 50 | 50 | 150 |
| Cilindro | 50 | 50 | 50 | 150 |
| Prisma triangular | 50 | 50 | 50 | 150 |
| Total | 150 | 150 | 150 | 450 |

Permite superar estas cantidades sin establecer límites artificiales.

Agrega una guía visual de captura para cada combinación:

- 10 imágenes cercanas.
- 15 imágenes a distancia intermedia.
- 10 imágenes lejanas.
- 10 imágenes desde diferentes ángulos.
- 5 imágenes con diferente iluminación.

Esta distribución constituye una guía flexible, no una restricción que impida guardar fotografías válidas.

Mejora:

- Selección de figura.
- Selección de color.
- Progreso por combinación.
- Progreso por figura.
- Progreso por color.
- Total general.
- Previsualización del original.
- Previsualización del recorte.
- Revisión de calidad.
- Detección de imágenes repetidas.
- Confirmación, rechazo y revisión pendiente.
- Identificación de sesión de captura.

Permite opcionalmente registrar:

- Distancia aproximada.
- Perspectiva.
- Condiciones de iluminación.
- Tonalidad.
- Perfil de visión utilizado.

Estos metadatos no deben convertirse en requisitos innecesarios para cada captura.

Prepara soporte para una categoría adicional de rechazo:

`no_objetivo`

Debe admitir fotografías o recortes de objetos que la segmentación pueda confundir con figuras válidas:

- Mochilas.
- Ropa.
- Muebles.
- Objetos de colores similares.
- Regiones del fondo.
- Otras formas geométricas.

Establece como objetivo adicional orientativo entre 100 y 150 negativos variados.

Los negativos deben contabilizarse por separado y no sustituir las 450 imágenes de las tres figuras.

Diferencia negativos de candidatos coloreados y fotografías completas sin candidatos.

Conserva las reglas de integridad, agrupación por sesiones, revisión y prevención de fugas entre entrenamiento, validación y prueba.

No iniciar entrenamiento automáticamente.

## 14. Preparación de la clasificación de figuras

La arquitectura definitiva deberá combinar:

### Procesamiento de imágenes

- Segmentación HSV.
- Identificación de color.
- Localización del candidato.
- Extracción de recortes.

### Red neuronal convolucional

- Cubo.
- Cilindro.
- Prisma triangular.
- No objetivo o rechazo, según la estrategia de entrenamiento validada.

### Seguimiento y control

- Posición de la figura.
- Centroide.
- Error horizontal normalizado.
- Tamaño aparente.
- Estabilidad temporal.
- Identificación de la estación correspondiente.

Prepara las estructuras de datos para incorporar posteriormente:

- Clase predicha.
- Confianza del modelo.
- Estado de clasificación.
- Color detectado.
- Identificador de seguimiento.
- Destino correspondiente.

La interfaz deberá estar preparada para mostrar resultados como:

- Cubo azul.
- Cilindro verde.
- Prisma triangular rojo.
- Objeto no reconocido.

Mientras no exista un modelo entrenado y validado, mostrar:

`Azul — figura pendiente de clasificación CNN`

o un estado equivalente.

No inventar predicciones, porcentajes de confianza ni resultados de clasificación.

No sustituir silenciosamente la CNN por reglas geométricas.

No utilizar modelos externos que no hayan sido autorizados.

## 15. Perfeccionamiento del control manual del brazo

El operador confirmó que ambos servos funcionan físicamente.

Conserva:

- Garra: GPIO 21.
- Base: GPIO 18.
- Garra: 35°–60°.
- Base: 35°–115°.
- HOME de la base: 75°.

No modificar los pines ni ampliar los límites.

Mejora los controles manuales de la base incluyendo:

- Activar.
- Centro 75°.
- Desplazamiento hacia ambos sentidos.
- Ajustes de 1° y 5°.
- Campo de ángulo absoluto.
- Slider de objetivo angular.
- Botón Enviar.
- Liberación con confirmación.
- STOP accesible.

Los movimientos mediante slider deben enviarse únicamente cuando el operador confirme el objetivo, no generar una orden por cada píxel desplazado.

Presenta controles rápidos dentro de los límites:

- 35°.
- 55°.
- 75°.
- 95°.
- 115°.

No ejecutar automáticamente estos movimientos.

No asumir que el aumento angular corresponde físicamente a la derecha: permite identificar el sentido durante la calibración real.

Revisa el problema de los controles incrementales introducido al suspender la telemetría durante sesiones armadas.

Implementa un ajuste del objetivo angular local, explícitamente diferenciado de la posición física.

Solo actualizar el registro de objetivo aceptado cuando el firmware confirme la orden.

Si no existe una referencia válida para un ajuste incremental, permite editar el objetivo absoluto sin inferir la posición del servo.

Invalidar las referencias cuando exista:

- STOP.
- Desconexión.
- Reconexión.
- Cambio de sesión.
- Liberación del servo.
- Error de ejecución.
- Cambio de configuración.

No presentar los ángulos solicitados como mediciones físicas.

No comprometer el heartbeat para recuperar telemetría continua.

Conserva los mecanismos de autorización, interlocks y seguridad.

## 16. Interfaz y experiencia de usuario

Mantén la identidad visual limpia, profesional y consistente de la aplicación.

En la pestaña Automático, presenta:

- Visor principal de cámara.
- Vista original.
- Vista procesada.
- Máscara seleccionable.
- Región de búsqueda.
- Candidatos detectados.
- Objetivo seguido.
- Información de clasificación, cuando esté disponible.

Evita saturar el visor con etiquetas innecesarias.

Diferencia visualmente:

- Candidatos descartados.
- Candidatos válidos.
- Objetivo seleccionado.
- Figura clasificada.
- Región de búsqueda.
- Región de recogida.
- Marcadores de estaciones.

Permite activar y desactivar superposiciones.

Agrupa las herramientas avanzadas dentro de Configuración o un panel de calibración independiente.

Mantén el espacio de cámara como elemento central.

No introducir una migración a otro framework gráfico.

No eliminar controles existentes.

Verifica la interfaz al menos en:

- 1280 × 720.
- 1366 × 768.
- 1920 × 1080.

## 17. Rendimiento

Conserva la capacidad de trabajar con el video real de la ESP32-CAM, actualmente observado en 320 × 240.

Evita:

- Procesamiento repetido del mismo fotograma.
- Colas crecientes.
- Bloqueo de la interfaz.
- Trabajadores duplicados.
- Reinicios innecesarios de cámara.
- Reconexiones provocadas por ajustes visuales.
- Bloqueo de heartbeat.
- Escrituras excesivas de configuración.

Mide el rendimiento sintético con:

- QVGA 320 × 240.
- VGA 640 × 480.

Registra:

- Tiempo de procesamiento.
- p50.
- p95.
- FPS de procesamiento.
- Consumo aproximado de recursos.
- Impacto de las nuevas máscaras y filtros.

Diferencia FPS de recepción, procesamiento y presentación.

No afirmar que la cámara transmite en VGA si no se ha comprobado físicamente.

## 18. Seguridad y restricciones

Está prohibido:

- Reprogramar el ESP32 principal.
- Reprogramar la ESP32-CAM.
- Modificar GPIO.
- Alterar los patrones de locomoción validados por el operador.
- Modificar credenciales.
- Aumentar los límites físicos de los servos.
- Debilitar los mecanismos de STOP.
- Aumentar la caducidad del firmware.
- Introducir rearmado automático.
- Reintentar automáticamente movimientos.
- Habilitar autonomía prematuramente.
- Activar hardware durante las pruebas de software.
- Publicar el dataset real o archivos privados.

Conserva íntegramente las mejoras de recuperación de comunicaciones de la Fase 03.3-C.

Las herramientas de calibración y captura real deben respetar los requisitos existentes de desarmado y frescura del estado.

La incidencia de la rueda que gira durante el encendido permanece pendiente de diagnóstico físico independiente.

No considerarla resuelta por cambios en Python.

## 19. Pruebas automatizadas

Conserva las 141 pruebas anteriores.

Agrega pruebas específicas para:

### Orientación

- Rotación antihoraria de 90°.
- Rotación horaria.
- Rotación de 180°.
- Inversiones.
- Correspondencia de coordenadas.
- Detecciones sobre imágenes rotadas.

### Colores

- Diferentes tonalidades de rojo.
- Diferentes tonalidades de verde.
- Diferentes tonalidades de azul.
- Matiz circular del rojo.
- Múltiples intervalos por color.
- Solapamientos.
- Clasificación ambigua.
- Sombras.
- Variaciones de iluminación.
- Rechazo de píxeles no saturados.

### Segmentación

- Región de búsqueda.
- Exclusión del fondo fuera de la región.
- Filtros configurables.
- Contornos válidos.
- Eliminación de detecciones duplicadas.
- Conservación de figuras válidas con distintas perspectivas.

### Seguimiento

- Confirmación temporal.
- Pérdida de objetivos.
- Recuperación.
- Fotogramas obsoletos.
- Identificadores consistentes.

### Dataset

- Conservación de originales.
- Migración no destructiva.
- Orientación de derivados.
- Metadatos.
- Categoría negativa.
- Progreso de captura.
- Prevención de fugas.
- Compatibilidad con imágenes ya existentes.

### Control manual

- Envío de ángulos absolutos.
- Ajuste de objetivos locales.
- Límites angulares.
- Invalidación de referencias.
- STOP durante ajustes.
- Reconexión sin rearmado.
- Ausencia de envío continuo desde sliders.

### Integración

- Funcionamiento independiente de cámara y comunicación.
- Calibración sin reinicios innecesarios.
- Conservación de la recuperación automática.
- Ausencia de trabajadores duplicados.
- Cierre seguro.
- Configuración inválida.
- Restauración de perfiles.

Las imágenes sintéticas deben utilizarse exclusivamente como fixtures de prueba.

No incorporarlas al dataset real ni presentarlas como fotografías obtenidas del robot.

## 20. Evidencias

Genera evidencias locales de la aplicación realmente ejecutada con fixtures controlados:

- Visor con orientación corregida.
- Calibrador de colores.
- Selección visual de muestras.
- Máscaras de distintas tonalidades.
- Región de búsqueda.
- Filtrado de candidatos.
- Dataset Studio actualizado.
- Control manual de la base.
- Diagnóstico de rendimiento.

Guarda las evidencias en:

`evidencias/fase03_4R/`

Identifica claramente las evidencias sintéticas.

No inventar capturas ni afirmar que representan pruebas físicas.

## 21. Validación final

Ejecuta:

- `scripts/check_software.py`
- `scripts/validate_phase03.py`
- Todas las pruebas automatizadas.
- `compileall`
- `pip check`
- `INICIAR_APLICACION.bat --smoke-ui`

Comprueba que:

- Las 141 pruebas anteriores permanecen aprobadas.
- Las nuevas pruebas pasan.
- La aplicación abre correctamente.
- No existen regresiones de comunicación.
- No se modificaron los originales del dataset.
- No existen cambios accidentales en credenciales.
- La orientación se guardó correctamente.
- La configuración anterior puede migrarse.
- La interfaz conserva su funcionalidad.
- El firmware permanece intacto.

No debilites ni elimines pruebas para conseguir resultados satisfactorios.

## 22. Documentación y publicación

Actualiza:

- `README.md`
- `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`
- `docs/VALIDACION_FASE03.md`
- Documentación de visión artificial.
- Guía de calibración HSV.
- Guía de captura del dataset.
- Documentación del control manual.

Incluye un procedimiento sencillo, paso a paso, para que el operador pueda:

1. Corregir la cámara.
2. Calibrar el rojo.
3. Calibrar el verde.
4. Calibrar el azul.
5. Agregar nuevas tonalidades.
6. Configurar la región de búsqueda.
7. Comprobar el filtrado.
8. Continuar la captura de imágenes.
9. Utilizar los nuevos controles de la base.

Realiza un commit independiente:

`feat: mejorar calibracion visual y control manual del brazo`

Ejecuta Gitleaks y el auditor de publicación.

Publica los cambios en `feat/fase-03-vision`.

No integrar en main.

No utilizar force push.

No publicar configuraciones privadas, claves, fotografías reales ni respaldos locales.

## 23. Informe final obligatorio

Entrega un informe que incluya:

- Diagnóstico inicial.
- Funcionalidades implementadas.
- Configuración final de orientación.
- Arquitectura de calibración HSV.
- Tratamiento de múltiples tonalidades.
- Método de reducción de falsas detecciones.
- Implementación del seguimiento.
- Mejoras de Dataset Studio.
- Cantidad de imágenes existentes antes y después.
- Verificación de integridad de originales.
- Mejoras del control manual.
- Archivos modificados.
- Pruebas anteriores y nuevas.
- Resultados de rendimiento.
- Evidencias.
- Limitaciones.
- Problemas pendientes.
- SHA del commit.
- URL del commit publicado.
- Confirmación de que main permanece intacta.
- Instrucciones exactas para la validación física posterior.

Completa esta fase integralmente antes de avanzar al entrenamiento de la CNN.

Nuestro objetivo inmediato es disponer de una aplicación estable, con visión correctamente orientada, detección de colores calibrable, reducción de falsos positivos y herramientas eficientes para construir el dataset real.

No avances todavía a la lógica difusa, heurística autónoma ni ejecución automática del robot.