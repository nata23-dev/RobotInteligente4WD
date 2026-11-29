# FASE 03 — Visión artificial, optimización de cámara, rediseño de Automático y herramientas de dataset

## 1. Contexto y objetivo general

Trabaja sobre el proyecto existente:

- Directorio: `C:\RobotInteligente4WD`
- Repositorio: `https://github.com/nata23-dev/RobotInteligente4WD`
- Rama estable: `main`
- Commit base: `4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43`
- Fecha límite académica: 30 de noviembre de 2026.
- Plataforma: robot móvil ESP32 4WD con ruedas Mecanum, brazo robótico de altura fija, base giratoria y garra.
- Cámara: ESP32-CAM con sensor OV5640.
- Aplicación central: Python, Tkinter, Pillow y OpenCV.
- Firmware principal: Robot4WD 1.0.0 / API 1.
- Última regresión reportada: 65/65 pruebas satisfactorias.

La Fase 02.1 está completada y publicada. Conserva todos los avances.

El objetivo es implementar completamente el software correspondiente a las siguientes subfases:

- 03.1: Optimización de cámara.
- 03.2: Rediseño del modo Automático.
- 03.3: Procesamiento de imágenes.
- 03.4: Herramientas avanzadas para construir el dataset.

El resultado debe ser una aplicación funcional, profesional, eficiente y preparada para comenzar la captura real de imágenes cuando el hardware vuelva a estar disponible.

No simules como terminadas las pruebas que requieran el robot físico.

## 2. Restricciones obligatorias

- No reconstruir la aplicación desde cero.
- Conservar Python y Tkinter.
- Conservar la identidad visual clara de la Fase 01.1.
- Mantener una sola aplicación integrada.
- No crear aplicaciones externas para realizar tareas que correspondan a la aplicación principal.
- No modificar el firmware instalado.
- No cambiar pines.
- No modificar los patrones de movimiento.
- No cargar código en los ESP32.
- No contactar ni accionar el robot físico durante esta sesión.
- No activar motores o servomotores.
- No implementar todavía movimientos autónomos.
- No entrenar una CNN con imágenes ficticias.
- No implementar todavía la lógica difusa ni la máquina de estados autónoma definitiva.
- No modificar ni debilitar los mecanismos de seguridad.
- No introducir dependencias pesadas sin justificación.
- No eliminar documentación, código o evidencias existentes.
- No publicar credenciales, configuraciones privadas ni datasets reales.
- No cambiar la visibilidad actual del repositorio.
- No usar force push.
- No inventar resultados físicos.

Las baterías se encuentran en proceso de carga. Existe una incidencia de movimiento inesperado de una rueda desde la energización.

La autonomía física permanece expresamente bloqueada.

## 3. Auditoría inicial y preservación del proyecto

Antes de modificar archivos:

1. Comprueba el estado de Git y sincronización con GitHub.
2. Revisa el commit base y cualquier avance posterior legítimo.
3. Lee README.md.
4. Lee ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.
5. Lee docs/ARQUITECTURA.md.
6. Lee docs/CONTRATO_API.md.
7. Lee docs/DESIGN_SYSTEM.md.
8. Lee docs/PLAN_FASE03.md.
9. Lee docs/CONSOLIDACION_FASE02_1.md.
10. Revisa las pruebas existentes.
11. Ejecuta la suite de pruebas protegida mediante scripts/check_software.py.
12. Registra los resultados iniciales reales.
13. Revisa la configuración local sin mostrar credenciales.
14. Crea una rama de trabajo denominada `feat/fase-03-vision`.

No sobrescribas cambios locales del propietario.

Preserva la configuración funcional del robot y realiza una copia local segura cuando sea necesario.

Trabaja mediante cambios incrementales y commits identificables.

## 4. Hallazgos de la revisión realizada desde ChatGPT

Utiliza los siguientes hallazgos como punto de partida y verifícalos contra el código local.

### hardware/camera.py

Actualmente existe:

- Un trabajador independiente de captura.
- Captura mediante OpenCV y FFmpeg.
- Timeouts de apertura y lectura.
- Reconexión automática.
- Almacenamiento de un único fotograma reciente.
- Identificador incremental de fotogramas.
- Marca temporal monotónica de recepción.
- Estimación de FPS.
- Estado de frescura.
- Bloqueos de sincronización.

Preserva esta infraestructura. No crees múltiples conexiones simultáneas al stream.

### ai/vision.py

Actualmente contiene el protocolo Vision y un buzón LatestObservation.

Todavía no realiza procesamiento de imágenes.

Utiliza este módulo como punto de integración para el nuevo sistema de percepción, dividiendo responsabilidades en módulos auxiliares cuando sea conveniente.

### ui/tabs/automatico.py

La distribución actual asigna pesos 8:5 a la cámara y al panel de inteligencia artificial.

También existen:

- Tres tarjetas superiores de métricas.
- Cuatro tarjetas de inteligencia artificial.
- Indicador del ciclo autónomo.
- Registro de decisiones.
- Controles de inicio, pausa y detención.

Esta distribución reduce innecesariamente el espacio de la cámara.

Debe reorganizarse.

### ui/components/widgets.py

El componente Video utiliza actualmente `image.thumbnail(size)`.

Esta operación no amplía imágenes pequeñas.

Corrige el escalado para permitir ampliación y reducción proporcionales, conservando la relación de aspecto.

### app/models.py

Contiene los contratos Frame, Observation y Command.

Amplía los contratos necesarios de forma compatible, sin duplicar innecesariamente estructuras de datos ni romper los consumidores existentes.

### app/application.py

Contiene:

- Composición de módulos.
- Gestión de trabajos fuera del hilo de Tkinter.
- Actualización de configuración.
- Captura individual.
- Gestión de eventos.
- Cierre de trabajadores.
- Despachador y controlador de seguridad.

Integra los nuevos trabajadores respetando su ciclo de vida.

### app/config.py

Utiliza validación estricta de campos.

Cualquier extensión de configuración deberá contemplar migración de archivos anteriores, valores predeterminados y validación.

No pierdas ni restablezcas las configuraciones locales existentes.

### dataset/capture.py

Ya almacena originales PNG y manifiesto CSV.

Existen etiquetas:

- cubo
- cilindro
- prisma_triangular

Colores:

- rojo
- verde
- azul

Extiende el sistema existente conservando las imágenes originales y los registros anteriores.

### ui/tabs/dataset.py

Ya contiene captura individual, contadores, metas y previsualización.

El botón de ráfagas todavía está deshabilitado.

Implementa esa funcionalidad de forma real.

# SUBFASE 03.1 — OPTIMIZACIÓN DE CÁMARA

## 5. Investigación de capacidades de la ESP32-CAM

Investiga primero los recursos locales disponibles:

- ZIP original del fabricante.
- Firmware original de la ESP32-CAM, si está disponible.
- Código fuente.
- Documentación.
- Recursos de la interfaz web original.
- Implementación de controles de cámara.

Si es necesario, consulta documentación oficial de Espressif y del fabricante.

Identifica qué funciones admite realmente el firmware instalado.

No asumas que todas las capacidades del sensor OV5640 están disponibles a través del firmware.

No inventes endpoints HTTP.

Si encuentras endpoints de estado o configuración en la fuente, documenta exactamente cuáles son, sus parámetros y sus limitaciones.

Si no dispones del código original, prepara la infraestructura de adaptación y deja las capacidades remotas como no verificadas.

No contactes la cámara física durante esta sesión.

## 6. Configuración de cámara

Implementa una sección clara y funcional dentro de Configuración → Visión artificial o una categoría de cámara apropiada.

Debe permitir configurar:

### Orientación

- 0°.
- 90°.
- 180°.
- 270°.
- Inversión horizontal opcional.
- Inversión vertical opcional.

La orientación deberá utilizarse coherentemente en:

- Modo Automático.
- Modo Dataset.
- Procesamiento de imágenes.
- Detección de marcadores.
- Coordenadas visuales.
- Regiones de interés.

Conserva el fotograma original recibido sin modificar.

No sobrescribas imágenes originales.

### Calidad de captura real

Prepara soporte para los ajustes confirmados del firmware:

- Resolución.
- Calidad JPEG.
- Brillo.
- Contraste.
- Saturación.
- Exposición.
- Balance de blancos.
- Nitidez.
- Otros ajustes realmente disponibles.

No presentes controles remotos ficticios como funcionales.

Si alguna capacidad no está confirmada, indica claramente «Pendiente de verificar con cámara real».

La primera resolución que se evaluará físicamente será VGA, 640 × 480.

Conserva también QVGA, 320 × 240, como opción de rendimiento.

No cambies automáticamente la resolución del hardware.

No prometas autofocus ni capacidad de enfoque remoto sin evidencia.

### Ajustes digitales de Python

Implementa ajustes locales moderados y opcionales:

- Brillo.
- Contraste.
- Saturación.
- Gamma.
- Nitidez moderada.

Todos deberán tener valores neutros y un botón para restablecerlos.

Diferencia visualmente ajustes de captura real y ajustes digitales.

Los ajustes digitales no deben presentarse como incremento de resolución física.

Permite visualizar el resultado sin destruir el fotograma original.

Evita filtros excesivos que modifiquen los colores necesarios para la segmentación HSV.

## 7. Escalado y visualización

Corrige el componente Video.

Requisitos:

- Ampliar imágenes pequeñas.
- Reducir imágenes grandes.
- Mantener relación de aspecto.
- Aprovechar el máximo espacio disponible.
- No estirar.
- No deformar.
- No recortar involuntariamente.
- Centrar correctamente.
- Utilizar un método de interpolación adecuado para ampliación y otro apropiado para reducción cuando corresponda.
- Evitar recrear imágenes innecesariamente.
- Adaptarse al redimensionamiento de ventana.
- Evitar parpadeos.
- Mantener todas las operaciones Tkinter en su hilo principal.

El escalado es exclusivamente de visualización.

La resolución reportada deberá corresponder a la imagen recibida, diferenciándola de la resolución de presentación.

## 8. Arquitectura de fotogramas

Mantén claramente diferenciados:

1. Fotograma original recibido.
2. Fotograma normalizado mediante orientación.
3. Fotograma utilizado para procesamiento.
4. Máscaras de segmentación.
5. Fotograma con superposiciones visuales.
6. Recortes de regiones de interés.

Cada resultado de percepción debe estar asociado a:

- Identificador del fotograma original.
- Marca temporal.
- Dimensiones.
- Configuración de transformación.
- Estado de frescura.
- Tiempo de procesamiento.
- Generación o identidad de la sesión de cámara cuando corresponda.

No combines superposiciones de un fotograma antiguo con uno nuevo.

No permitas que resultados atrasados se presenten como observaciones actuales.

# SUBFASE 03.2 — REDISEÑO DEL MODO AUTOMÁTICO

## 9. Filosofía de diseño

La cámara debe ser el elemento visual protagonista.

La interfaz debe parecer un centro de control moderno de un sistema de visión artificial, no un formulario técnico saturado.

Mantén el diseño claro de la Fase 01.1.

Conserva la paleta existente y su sistema de componentes.

Utiliza:

- Fondos claros.
- Superficies blancas.
- Bordes discretos.
- Tipografía legible.
- Azul como color principal.
- Verde para estados correctos.
- Rojo para alertas y STOP.
- Espaciado consistente.
- Jerarquía visual clara.

No introduzcas decoración innecesaria.

No utilices tarjetas grandes para mostrar una sola variable secundaria.

No llenes espacios vacíos con información irrelevante.

## 10. Distribución del modo Automático

Reorganiza la pantalla con la siguiente jerarquía:

### Encabezado compacto

Debe contener:

- Nombre de la pantalla.
- Estado general.
- Estado de armado.
- STOP GLOBAL.

STOP GLOBAL debe permanecer visible y accesible.

### Visor principal

Debe ocupar aproximadamente entre 70 % y 75 % del ancho del área principal de supervisión, sin contar la navegación lateral, cuando el tamaño de la ventana lo permita.

Debe ocupar la mayor parte del espacio vertical.

El video debe aprovechar efectivamente el visor.

Elimina las tarjetas superiores innecesarias que reducen su altura.

Implementa un selector compacto:

- Original.
- Procesada.
- Máscara.

La opción Original mostrará el fotograma con la orientación normalizada, sin overlays ni filtros de análisis. El original recibido se conservará por separado.

La opción Procesada mostrará los resultados reales de la visión artificial.

La opción Máscara mostrará las máscaras reales de segmentación.

Permite seleccionar qué máscara visualizar cuando resulte necesario.

No muestres paneles duplicados de video.

### Vista ampliada

Implementa un modo de cámara ampliada que aproveche casi toda la ventana.

STOP GLOBAL deberá seguir visible.

Mantén la función de seguridad asociada a Escape.

No reasignes Escape de forma que interfiera con STOP.

### Panel lateral de información

Debe ser compacto y contextual.

Mostrar únicamente:

- Estado actual.
- Objetivo seleccionado.
- Color identificado.
- Forma reconocida por CNN cuando exista un modelo válido.
- Confianza real cuando exista.
- Destino.
- Acción actual.
- Decisión resumida.
- Piezas clasificadas.

Cuando un componente no exista, indica su estado de forma breve.

Evita repetir «Pendiente», «No disponible» o guiones en numerosas tarjetas.

Agrupa información relacionada.

No inventes clasificaciones, porcentajes, distancias ni decisiones autónomas.

### Indicador del ciclo autónomo

Conserva las etapas existentes:

- Buscar.
- Detectar.
- Alinear.
- Aproximar.
- Recoger.
- Transportar.
- Depositar.
- Verificar.

Preséntalas en una franja compacta, adaptable al tamaño de ventana.

No simules progreso autónomo real.

### Controles

Mantén:

- Iniciar.
- Pausar.
- Detener.

Iniciar y Pausar deberán continuar deshabilitados para autonomía física hasta que se implemente y valide el sistema correspondiente.

STOP debe seguir funcionando mediante el despachador existente.

### Barra de estado

Resume:

- Conexión ESP32.
- Conexión cámara.
- Armado.
- FPS.
- Resolución.
- Latencia HTTP.
- Alertas relevantes.

Evita duplicar métricas que ya estén presentes en otra sección.

## 11. Diagnósticos avanzados

Integra un panel desplegable o una vista secundaria de detalles técnicos.

Debe permitir consultar la información académica de los cuatro parciales:

### Procesamiento de imágenes

- Objetos detectados.
- Color.
- Contornos.
- Centroides.
- Área.
- Error lateral.
- Marcadores.

### CNN

- Estado del modelo.
- Clase.
- Confianza.
- Probabilidades.

Mantener pendiente hasta implementar el modelo.

### Lógica difusa

- Variables de entrada.
- Pertenencias.
- Reglas.
- Resultados.

Mantener pendiente hasta su implementación.

### Heurística

- Estado.
- Condición.
- Acción.
- Destino.

Mantener pendiente hasta su implementación.

### Rendimiento

- FPS de recepción.
- FPS de procesamiento.
- Edad del fotograma.
- Tiempo de procesamiento.
- Latencia HTTP.
- Errores.

### Eventos

Conserva el registro existente.

Permite consultarlo sin reducir permanentemente el tamaño del visor.

No elimines información técnica necesaria para la exposición académica; organízala en niveles de detalle.

## 12. Diseño adaptable

Comprueba visualmente la interfaz al menos en:

- 1024 × 768.
- 1280 × 720.
- 1366 × 768.
- 1600 × 900.
- 1920 × 1080.

Si la resolución es inferior al mínimo admitido, documenta la limitación.

No debe haber:

- Elementos superpuestos.
- Botones cortados.
- Texto ilegible.
- Desbordamientos.
- Visores pequeños por asignación incorrecta de pesos.
- Scroll horizontal innecesario.
- STOP oculto.

Prueba maximización, restauración y redimensionamiento.

Revisa las cuatro secciones existentes para detectar regresiones visuales.

# SUBFASE 03.3 — PROCESAMIENTO DE IMÁGENES

## 13. Arquitectura de percepción

Implementa un trabajador independiente de procesamiento.

Puede utilizar módulos dentro de ai/ o una subestructura coherente con la arquitectura existente.

No introduzcas una cola creciente de fotogramas.

Utiliza exclusivamente el fotograma más reciente disponible.

No proceses indefinidamente el mismo fotograma.

Descarta resultados caducados.

Conserva el vínculo exacto entre Frame y Observation.

Asegura:

- Inicio controlado.
- Detención controlada.
- Reconexión.
- Cierre correcto.
- Cancelación.
- Reconfiguración segura.
- Ausencia de trabajadores duplicados.
- Ausencia de referencias a cámaras anteriores tras cambiar la configuración.

No bloquees el hilo de Tkinter, el heartbeat ni el despachador.

## 14. Segmentación HSV

Implementa detección inicial de:

- Rojo.
- Verde.
- Azul.

Convierte correctamente de BGR a HSV utilizando OpenCV.

Considera que el rojo requiere normalmente dos intervalos de tonalidad por la representación circular del canal H de OpenCV.

Los límites deberán ser configurables.

Los valores predeterminados serán únicamente perfiles iniciales para pruebas.

No los presentes como calibración física definitiva.

Implementa:

- Máscara por color.
- Máscara combinada.
- Apertura morfológica.
- Cierre morfológico.
- Eliminación de ruido.
- Filtrado por área mínima y máxima.
- Parámetros configurables.

Todos los parámetros deben tener límites válidos.

## 15. Herramientas de calibración HSV

Dentro de Configuración → Visión artificial, implementa una herramienta de calibración integrada.

Permite:

- Seleccionar color.
- Ajustar H mínimo y máximo.
- Ajustar S mínimo y máximo.
- Ajustar V mínimo y máximo.
- Configurar los dos intervalos del rojo.
- Ajustar filtros morfológicos.
- Ajustar área mínima.
- Visualizar la máscara resultante.
- Seleccionar un píxel o región para consultar sus valores.
- Guardar perfiles.
- Restablecer valores.

Los ajustes deben persistir correctamente.

Utiliza un único stream.

No conviertas la pantalla Automático en la pantalla de calibración.

## 16. Detección de objetos

Obtén contornos de las máscaras.

Para cada candidato válido calcula:

- Color.
- Bounding box.
- Centroide.
- Área en píxeles.
- Área relativa al fotograma.
- Ancho.
- Alto.
- Posición normalizada.
- Error lateral normalizado.
- Tamaño aparente.
- Calidad o validez de segmentación.

Utiliza convenciones matemáticas documentadas.

El error lateral normalizado debe tener una interpretación consistente.

Por ejemplo:

- -1: extremo izquierdo.
- 0: centro.
- +1: extremo derecho.

Si se utiliza una región de agarre desplazada, documenta la referencia empleada.

No utilices estos valores para mover el robot todavía.

No identifiques definitivamente la forma mediante aproximaciones de contorno como sustituto de la futura CNN.

La clasificación de forma permanecerá desconocida mientras no exista un modelo válido.

## 17. Selección y seguimiento de objetivo

Implementa un mecanismo simple, determinista y configurable para seleccionar un objeto.

Considera:

- Validez de segmentación.
- Tamaño aparente.
- Cercanía al centro.
- Continuidad respecto a observaciones anteriores.
- Pérdida temporal de detección.

Evita cambiar constantemente de objetivo entre fotogramas.

Implementa estados explícitos de:

- Sin objetivo.
- Objetivo detectado.
- Objetivo seguido.
- Objetivo perdido.

No mantengas como válida una detección obsoleta.

La selección de objetivo es exclusivamente visual en esta fase.

No debe generar comandos de movimiento.

## 18. Estimación relativa de proximidad

Utiliza tamaño aparente y posición visual como observaciones iniciales.

No presentes distancia en centímetros ni metros sin calibración suficiente.

La proximidad deberá identificarse como relativa, visual o no calibrada.

Prepara estructuras que puedan ser utilizadas posteriormente por la lógica difusa.

Documenta las limitaciones de una sola cámara, especialmente con figuras de formas y tamaños diferentes.

## 19. Detección ArUco

Implementa detección mediante OpenCV contrib.

Diccionario:

`DICT_4X4_50`

Correspondencias:

| ID | Estación |
|---|---|
| 0 | Cubos |
| 1 | Cilindros |
| 2 | Prismas triangulares |

Para cada marcador:

- ID.
- Esquinas.
- Centro.
- Tamaño aparente.
- Posición normalizada.
- Error lateral.
- Validez.
- Estación correspondiente.

Los identificadores desconocidos deben distinguirse de las estaciones configuradas.

No utilizar ArUco para clasificar la forma de las piezas.

No afirmar distancia métrica ni pose tridimensional sin parámetros intrínsecos, distorsión y dimensiones físicas verificados.

Genera recursos imprimibles de los tres marcadores con:

- Marcador válido.
- Fondo blanco.
- Margen de seguridad.
- Nombre de estación fuera del marcador.
- Dimensiones físicas documentadas.

Utiliza inicialmente 10 cm de lado para el patrón del marcador, como propuesta pendiente de comprobación física.

Genera un PDF de impresión al 100 %, sin credenciales ni información privada, utilizando una herramienta disponible y apropiada.

Verifica automáticamente que los tres marcadores generados puedan detectarse y que sus IDs sean correctos.

La validación digital no sustituye una prueba con marcadores impresos.

## 20. Región de agarre

Implementa una región de interés configurable dentro de la imagen que represente la posición visual aproximada de la garra.

Debe permitir ajustar:

- Posición X.
- Posición Y.
- Ancho.
- Alto.

Utiliza coordenadas normalizadas.

Permite visualizar sus límites.

Documenta que su ubicación física definitiva requiere calibración con el robot real.

No interpretes la presencia de una figura dentro de la región como confirmación de agarre.

El robot no dispone de sensores que confirmen físicamente la sujeción.

## 21. Superposiciones visuales

La vista procesada deberá mostrar:

- Bounding boxes.
- Etiquetas de color.
- Centroides.
- Objetivo seleccionado.
- Eje de alineación.
- Región de agarre.
- Marcadores ArUco.
- Etiquetas de estaciones.

Usa colores, grosor de líneas y tipografía legibles.

Evita superposiciones excesivas.

Permite activar o desactivar grupos de overlays desde los ajustes avanzados.

Los overlays nunca se almacenarán dentro de las imágenes originales del dataset.

# SUBFASE 03.4 — HERRAMIENTAS DEL DATASET

## 22. Objetivo del dataset

Preparar la construcción de un conjunto de datos para entrenar una CNN que clasifique tres formas:

- Cubos.
- Cilindros.
- Prismas triangulares.

Cada forma podrá presentarse en:

- Rojo.
- Verde.
- Azul.

La CNN clasificará la forma.

El procesamiento HSV identificará el color.

ArUco identificará la estación.

No mezcles estas responsabilidades.

Meta inicial:

- 150 originales por forma.
- Aproximadamente 50 originales por combinación forma/color.
- 450 originales totales.

La cantidad final se ajustará posteriormente.

No inventes imágenes capturadas.

## 23. Captura individual

Conserva la funcionalidad existente y comprueba que:

- Guarda originales.
- Respeta etiquetas.
- Registra metadatos.
- Rechaza fotogramas atrasados.
- Rechaza captura durante movimiento o con sesión armada.
- No cuenta fixtures como imágenes reales.
- No guarda overlays dentro de originales.

## 24. Captura por ráfagas

Implementa el botón de captura por ráfagas.

Permite configurar:

- Cantidad de imágenes.
- Intervalo entre capturas.
- Forma.
- Color.
- Sesión.

Propuesta inicial:

- 10 imágenes por ráfaga.
- Intervalo de 1 segundo.

Estos valores deberán ser configurables dentro de límites razonables.

Cada captura debe corresponder a un fotograma nuevo y fresco.

Implementa:

- Inicio.
- Progreso.
- Cancelación.
- Resultado final.
- Motivo de imágenes rechazadas.

Comprueba las condiciones de seguridad durante toda la ráfaga, no únicamente al iniciarla.

Cancela ante:

- Pérdida de cámara.
- Fotograma atrasado.
- Armado.
- Movimiento.
- Reconfiguración.
- Cierre de aplicación.
- Cambio de sesión incompatible.

No bloquees el hilo de Tkinter ni el mecanismo de STOP.

## 25. Control de calidad

Implementa indicadores objetivos de calidad:

- Resolución.
- Brillo medio.
- Exposición insuficiente o excesiva.
- Nitidez aproximada mediante una métrica documentada.
- Duplicados exactos.
- Similitud perceptual cuando resulte viable.
- Detección de objeto.
- Tamaño aparente insuficiente.

Los umbrales deberán ser configurables y provisionales.

Diferencia advertencias de rechazos obligatorios.

No elimines automáticamente imágenes originales existentes.

Permite revisar los resultados.

Una imagen no debe declararse válida únicamente porque tenga una resolución determinada.

## 26. Recortes para CNN

Prepara la generación de regiones de interés basadas en las detecciones de objetos.

Cada recorte deberá:

- Corresponder a una imagen original.
- Conservar trazabilidad.
- Utilizar coordenadas válidas.
- Evitar recortes fuera de límites.
- Permitir margen alrededor de la figura.
- No incluir overlays.
- Mantener su etiqueta humana.
- Guardarse como archivo derivado, separado del original.

No utilices la futura CNN para generar etiquetas que todavía no existen.

No reemplaces los originales por sus recortes.

## 27. Metadatos y compatibilidad

Conserva la compatibilidad con el manifiesto existente.

Si necesitas nuevos campos, implementa una migración segura o un manifiesto complementario versionado.

Incluye cuando corresponda:

- Identificador.
- Ruta.
- Forma.
- Color.
- Sesión.
- Fecha.
- Identificador de fotograma.
- Fuente.
- Resolución.
- Transformación.
- Configuración visual.
- Resultado de calidad.
- Identificador del original asociado.
- Región de interés.
- Estado de revisión.

No conviertas datos desconocidos en valores inventados.

No corrompas manifests anteriores.

## 28. Prevención de fuga de información

Prepara una herramienta para organizar el dataset por sesiones.

División inicial propuesta:

- Entrenamiento: 70 %.
- Validación: 15 %.
- Prueba: 15 %.

La separación deberá realizarse por grupos o sesiones completas.

No distribuyas fotogramas vecinos de una misma ráfaga entre distintos conjuntos.

Conserva juntos los originales y sus derivados.

Si no existen suficientes sesiones para una división válida, informa del impedimento.

No generes automáticamente divisiones incorrectas para alcanzar porcentajes exactos.

Los aumentos de datos se realizarán en la fase de entrenamiento y únicamente después de la separación.

No contabilices imágenes aumentadas como capturas originales.

# INTEGRACIÓN Y VALIDACIÓN

## 29. Configuración y migración

Amplía app/config.py y config.example.json según sea necesario.

Requisitos:

- Validación estricta.
- Valores predeterminados seguros.
- Migración de configuraciones anteriores.
- Persistencia atómica.
- Preservación de datos locales.
- Compatibilidad con configuración existente.
- Errores comprensibles.
- Pruebas automatizadas de migración.

No alteres automáticamente:

- Timeout HTTP existente.
- Heartbeat.
- API KEY.
- Direcciones.
- Patrones de movimiento.
- Límites de servos.
- Límites de pulsos.

El timeout local reportado es 0.18 s, aunque anteriormente se propuso 0.30 s. Registra esta discrepancia y conserva la configuración efectiva hasta que el operador autorice un ajuste.

## 30. Rendimiento

Prioriza el funcionamiento en la computadora actual del propietario.

Objetivos preliminares:

- Mantener interfaz fluida.
- Procesamiento fuera del hilo gráfico.
- Sin colas crecientes.
- Sin acumulación indefinida de fotogramas.
- Sin conexiones duplicadas.
- Sin interferencia con heartbeat.
- Sin retrasar STOP.
- Sin fugas evidentes de recursos.
- Sin crecimiento continuo de memoria.

Mide, utilizando fixtures claramente identificados:

- Tiempo de procesamiento promedio.
- Tiempo p95.
- FPS de procesamiento.
- Uso de CPU cuando sea viable.
- Consumo de memoria.
- Comportamiento a QVGA.
- Comportamiento a VGA.
- Comportamiento durante redimensionamiento.
- Comportamiento durante captura por ráfagas.

Diferencia las mediciones de software local de las futuras mediciones de la cámara real.

No inventes rendimiento de hardware.

No sacrifiques seguridad para alcanzar mayor velocidad.

## 31. Seguridad obligatoria

Conserva y verifica:

- STOP GLOBAL.
- Escape como STOP.
- Armado explícito.
- Sesiones.
- Heartbeat.
- Timeouts.
- Exclusión de modos.
- Invalidación de comandos.
- Cierre seguro.
- Reconexión sin rearme automático.
- Desactivación de autonomía.

El nuevo trabajador de percepción no podrá enviar comandos al despachador.

La selección de objetos no podrá activar ruedas ni servos.

La pérdida de video debe invalidar las observaciones visuales.

No hagas que el trabajador de cámara renueve permisos de control de forma independiente e incondicional.

Conserva el bloqueo de red de scripts/check_software.py para las pruebas.

No ejecutes pruebas que puedan contactar direcciones físicas del robot.

## 32. Pruebas automatizadas

Conserva las 65 pruebas existentes y agrega las necesarias.

Cubre al menos:

### Cámara

- Rotaciones.
- Inversiones.
- Escalado proporcional.
- Imagen pequeña ampliada.
- Imagen grande reducida.
- Cambio de dimensiones.
- Desconexión.
- Caducidad.
- Reconexión simulada.
- Cierre del trabajador.

### Visión

- Segmentación de rojo en ambos intervalos.
- Segmentación verde.
- Segmentación azul.
- Escenas sin objetos.
- Objetos múltiples.
- Ruido.
- Contornos.
- Centroides.
- Bounding boxes.
- Error lateral.
- Selección de objetivo.
- Pérdida de objetivo.
- Resultados atrasados.
- Asociación correcta de identificadores.
- Concurrencia y reemplazo del fotograma más reciente.

### ArUco

- ID 0.
- ID 1.
- ID 2.
- IDs desconocidos.
- Marcadores rotados.
- Ausencia de marcadores.
- Marcadores múltiples.
- Generación de recursos imprimibles.

### Dataset

- Captura individual.
- Ráfagas.
- Fotogramas distintos.
- Cancelación.
- Rechazo de imágenes antiguas.
- Rechazo durante armado.
- Rechazo durante movimiento.
- Original sin overlays.
- Compatibilidad de manifiestos.
- Duplicados.
- Recortes.
- Metadatos.
- Separación por sesiones.
- Ausencia de fuga de datos.

### Configuración

- Migración.
- Persistencia.
- Campos inválidos.
- Valores predeterminados.
- Conservación de configuraciones anteriores.

### Interfaz

- Visor ampliable.
- Selector funcional de vistas.
- Redimensionamiento.
- Panel de diagnóstico.
- Vista ampliada.
- STOP siempre accesible.
- Autonomía bloqueada.
- Ausencia de datos inventados.

No elimines ni debilites pruebas existentes para hacer pasar la suite.

## 33. Fixtures y evidencias

Genera fixtures sintéticos exclusivamente para pruebas de software.

Identifícalos claramente como:

`fixture_prueba`

No deben incorporarse al dataset real ni contabilizarse como originales.

Utilízalos para comprobar:

- Segmentación de colores.
- Detección de figuras coloreadas.
- Visualización de overlays.
- Marcadores ArUco.
- Funcionamiento de la interfaz.
- Gestión de fotogramas.

Captura evidencias reales de la aplicación ejecutándose con fixtures.

Indica claramente que corresponden a simulación o pruebas de software.

No presentes imágenes sintéticas como video capturado por el robot.

No muestres resultados CNN ficticios.

## 34. Documentación

Actualiza:

- README.md.
- ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.
- docs/ARQUITECTURA.md.
- docs/PLAN_FASE03.md.
- docs/DESIGN_SYSTEM.md.

Crea documentación específica cuando sea necesaria:

- Arquitectura de percepción.
- Configuración de cámara.
- Calibración HSV.
- Uso de marcadores ArUco.
- Construcción del dataset.
- Validación de la Fase 03.
- Procedimiento de pruebas físicas pendientes.

Registra las decisiones técnicas y las limitaciones.

Conserva el historial anterior.

Actualiza el estado de las subfases individualmente.

Diferencia:

- Implementado.
- Verificado con pruebas de software.
- Pendiente de comprobar físicamente.
- Bloqueado por hardware.
- Pendiente de fases posteriores.

No marques como terminada la validación física de cámara.

## 35. Control de versiones

Realiza commits separados y comprensibles, según el trabajo efectivamente completado.

Mensajes orientativos:

- `feat: optimizar captura y visualizacion de camara`
- `feat: redisenar supervision automatica centrada en video`
- `feat: implementar percepcion HSV y deteccion ArUco`
- `feat: ampliar herramientas de captura y calidad del dataset`
- `test: validar vision interfaz y seguridad`
- `docs: documentar fase 03 y pruebas fisicas pendientes`

No es obligatorio utilizar exactamente esos commits si la implementación requiere otra división coherente.

Ejecuta la regresión después de cada subfase.

Mantén main estable.

Publica la rama de trabajo únicamente después de completar la auditoría de seguridad.

Conserva el repositorio público según la decisión actual del propietario.

No publiques:

- Credenciales.
- Configuración local.
- Logs sensibles.
- Capturas privadas.
- Dataset real.
- Modelos pesados.
- Respaldos.
- Entornos virtuales.

Ejecuta Gitleaks y el auditor específico del proyecto sobre todas las referencias nuevas que se pretenda publicar.

Verifica la rama y el commit remoto.

No utilices force push.

No integres todavía la rama de trabajo en main; quedará disponible para revisión desde ChatGPT.

## 36. Informe final obligatorio

Al finalizar, entrega un informe con:

### A. Estado general

- Rama.
- Commit base.
- Último commit.
- URL de la rama publicada.
- Estado de sincronización.

### B. Implementación

- Funciones terminadas por subfase.
- Archivos creados.
- Archivos modificados.
- Arquitectura resultante.
- Decisiones técnicas.
- Limitaciones.

### C. Interfaz

- Capturas reales de la aplicación ejecutada.
- Modo Automático.
- Vista original.
- Vista procesada.
- Vista máscara.
- Vista ampliada.
- Diagnósticos.
- Configuración de visión.
- Modo Dataset.

Incluye ejemplos con fixtures identificados.

### D. Rendimiento

- Resoluciones probadas.
- FPS de procesamiento.
- Tiempo promedio.
- Tiempo p95.
- Comportamiento de CPU y memoria cuando se haya medido.
- Resultados de estabilidad.

### E. Pruebas

- Total ejecutado.
- Aprobadas.
- Fallidas.
- Omitidas.
- Tiempo.
- Pruebas nuevas.
- Resultados de regresión.
- Verificación de seguridad.
- Comandos reproducibles.

### F. Cámara física

- Capacidades confirmadas mediante documentación o código fuente.
- Capacidades no verificadas.
- Ajustes disponibles.
- Configuración que se recomienda probar físicamente.
- Procedimiento exacto para hacerlo cuando las baterías estén cargadas.

### G. Dataset

- Funciones disponibles.
- Metadatos.
- Procedimiento de captura.
- Organización por sesiones.
- Control de calidad.
- Cantidad real de imágenes capturadas, que deberá permanecer sin cambios si no se utilizó la cámara física.

### H. Pendientes

- Diagnóstico de alimentación.
- Movimiento inesperado al encender.
- Validación física de ruedas.
- Calibración de brazo.
- Prueba física de cámara.
- Calibración HSV real.
- Validación de marcadores impresos.
- Captura del dataset.
- CNN.
- Lógica difusa.
- Heurística.
- Autonomía.
- Entrega académica.

### I. Seguridad de publicación

- Resultado de auditoría.
- Referencias examinadas.
- Secretos detectados, sin mostrar valores.
- Archivos privados excluidos.
- Confirmación de publicación.
- Limitaciones de la auditoría.

## 37. Criterios de aceptación

La implementación de software de la Fase 03 se considerará satisfactoria cuando:

- La cámara sea visualmente protagonista.
- El visor aproveche realmente el espacio.
- La orientación sea configurable.
- La imagen no se deforme.
- Los ajustes reales y digitales estén diferenciados.
- La interfaz sea limpia, ordenada y adaptable.
- Existan vistas original, procesada y máscara.
- La segmentación HSV funcione.
- Los contornos y centroides sean correctos.
- Exista selección de objetivo.
- ArUco detecte las tres estaciones.
- Los marcadores imprimibles estén disponibles.
- Exista región de agarre configurable.
- La captura por ráfagas funcione.
- Los originales estén protegidos.
- Los metadatos sean trazables.
- Las pruebas sean satisfactorias.
- La seguridad existente permanezca intacta.
- No se haya contactado ni accionado hardware.
- La documentación esté actualizada.
- La rama esté publicada para revisión.
- Las verificaciones físicas pendientes estén explícitamente registradas.

Ejecuta la implementación completa de software de la Fase 03.

No te limites a redactar un plan.

No solicites confirmaciones para decisiones menores que puedas resolver respetando estas instrucciones.

Si alguna capacidad depende de hardware no disponible, implementa la parte comprobable y registra exactamente qué falta.

No avances a la Fase 04 de captura masiva ni entrenes la CNN.

Al finalizar, deja la aplicación preparada para las pruebas físicas de cámara, calibración visual y construcción del dataset.