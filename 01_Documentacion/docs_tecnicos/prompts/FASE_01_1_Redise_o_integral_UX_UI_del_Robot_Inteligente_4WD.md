# FASE 01.1 — Rediseño integral UX/UI del Robot Inteligente 4WD

Actúa como un ingeniero senior de software y diseñador especializado en UX/UI, aplicaciones de escritorio, sistemas de supervisión industrial, robótica y visualización de inteligencia artificial.

Trabaja directamente sobre el proyecto existente en C:\RobotInteligente4WD.

La Fase 01 ya fue implementada y validada localmente a nivel de software. El commit de referencia es 68ebbe0, con 50 pruebas automatizadas aprobadas.

El objetivo de esta fase es transformar la interfaz actual en una aplicación de escritorio profesional, moderna, elegante, clara, intuitiva y preparada para la integración posterior de los cuatro parciales de Inteligencia Artificial.

No estamos construyendo otra aplicación. Estamos perfeccionando la capa de presentación del sistema existente.

## 1. Análisis previo obligatorio

Antes de realizar modificaciones:

- Lee completamente ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.
- Revisa README.md y la documentación técnica de la Fase 01.
- Analiza la arquitectura actual y todos los componentes del directorio ui/.
- Revisa las capturas existentes en evidencias/.
- Localiza y analiza las imágenes conceptuales disponibles en referencias_ui/.
- Comprueba el estado de Git.
- Ejecuta las pruebas automatizadas existentes para establecer una línea base.
- Identifica las funciones, callbacks y contratos que deben conservarse.

Utiliza las imágenes conceptuales como referencia de composición, estilo, jerarquía, navegación y organización visual, no como capturas de una aplicación funcional.

No reproduzcas datos de ejemplo de las imágenes como valores reales.

## 2. Alcance y restricciones

Esta fase corresponde exclusivamente al rediseño UX/UI.

Conserva:

- Arquitectura modular.
- Comunicación HTTP con el ESP32.
- Protocolo Robot4WD 1.0.0 / API 1.
- Despachador de comandos.
- Heartbeat.
- Autenticación.
- Gestión de sesiones.
- Protecciones de seguridad.
- Recepción concurrente de video.
- Configuración persistente.
- Simulador.
- Control manual.
- Captura de imágenes.
- Registro de operaciones.
- Pruebas automatizadas existentes.

No modifiques el firmware.

No desarrolles todavía la CNN, lógica difusa, heurística autónoma ni navegación mediante ArUco.

No envíes instrucciones al robot físico durante esta fase.

No elimines controles funcionales únicamente para mejorar la apariencia.

No introduzcas funciones falsas, métricas inventadas ni estados de conexión simulados como si fueran reales.

## 3. Tecnología de interfaz

Mantén Python 3.12, Tkinter y ttk como base tecnológica.

Prioriza una personalización avanzada de la interfaz existente utilizando:

- ttk.Style.
- Componentes reutilizables.
- Layouts responsivos.
- Canvas cuando aporte una mejora visual real.
- Pillow para recursos gráficos.
- Iconografía lineal consistente.
- Controles personalizados cuando sean necesarios.

Evita la apariencia predeterminada y anticuada de Tkinter.

No migres a PySide6, Electron, aplicaciones web u otros frameworks sin una justificación técnica indispensable.

Si se necesita una dependencia visual adicional, evalúa primero su compatibilidad, mantenimiento, impacto y riesgo para el plazo de entrega.

## 4. Identidad visual definitiva

La aplicación debe utilizar un tema claro obligatorio.

El estilo deberá estar inspirado en aplicaciones profesionales de automatización industrial, análisis de datos, ingeniería y supervisión robótica.

Características:

- Diseño minimalista.
- Superficies blancas y grises azuladas claras.
- Colores suaves, sobrios y profesionales.
- Bordes discretos.
- Esquinas moderadamente redondeadas.
- Tipografía legible.
- Sombras muy sutiles, únicamente cuando sean viables.
- Iconografía lineal.
- Espacios correctamente distribuidos.
- Jerarquía visual clara.
- Sin degradados innecesarios.
- Sin efectos luminosos.
- Sin colores neón.
- Sin apariencia infantil.
- Sin efectos visuales que afecten al rendimiento.

### Paleta cromática obligatoria

Define los colores como tokens reutilizables en un único sistema de diseño.

| Token | Color |
|---|---|
| background | #F5F7FA |
| surface | #FFFFFF |
| surface_secondary | #EDF2F7 |
| border | #DCE4ED |
| primary | #426FA8 |
| primary_soft | #E7EFF9 |
| text_primary | #243247 |
| text_secondary | #64748B |
| success | #398575 |
| warning | #B58A42 |
| danger | #C34848 |
| neural_accent | #7976B1 |

Puedes incorporar variaciones tonales para estados hover, pressed, focus, disabled y fondos informativos, conservando la identidad cromática establecida.

Comprueba el contraste de los textos. La legibilidad prevalece sobre el uso de tonos excesivamente suaves.

### Tipografía

Utiliza Segoe UI como tipografía principal en Windows.

- Títulos principales: 22–26 puntos.
- Títulos de secciones: 14–17 puntos.
- Texto general: 10–11 puntos.
- Etiquetas secundarias: 9–10 puntos.
- Datos técnicos: Consolas o una fuente monoespaciada equivalente.

Establece un sistema consistente de espaciado basado en incrementos de 4 y 8 píxeles.

## 5. Estructura general de navegación

Sustituye la apariencia actual de pestañas tradicionales por una navegación lateral moderna y compacta.

La barra lateral contendrá:

- Identidad visual Robot Inteligente 4WD.
- Automático.
- Manual.
- Dataset.
- Configuración.
- Estado general de conexión.

Utiliza iconos y texto, con una indicación azul suave para la sección seleccionada.

La navegación debe conservar la separación operativa entre modos.

No permitas que un cambio puramente visual invalide las protecciones existentes de cambio de modo, desarmado y parada.

El contenido principal ocupará el espacio restante de la ventana.

Incorpora una barra superior con título de sección, modo de funcionamiento y estado de seguridad.

El botón STOP GLOBAL deberá permanecer visible y accesible desde todas las secciones, independientemente del desplazamiento o tamaño de la ventana.

## 6. Pantalla principal — Automático

Esta debe ser la pantalla más importante y visualmente más cuidada de la aplicación.

Debe transmitir la idea de un centro de supervisión inteligente.

Utiliza una composición de escritorio de dos columnas:

### Columna principal, aproximadamente 60–65 % del espacio

Incluye:

- Panel de visión del robot.
- Video en tiempo real.
- Visualización original y procesada mediante un selector.
- Resolución.
- FPS.
- Estado de la cámara.
- Identificador de fotograma.
- Antigüedad desde la recepción.
- Espacio preparado para contornos, centroides, zonas de agarre y marcadores ArUco.

La visualización debe mantener la relación de aspecto del video.

No deformes la imagen.

Cuando la cámara esté desconectada, muestra un estado vacío elegante con icono, mensaje y acceso a la configuración.

### Columna secundaria, aproximadamente 35–40 % del espacio

Organiza la información de inteligencia artificial en cuatro paneles claramente diferenciados:

1. Procesamiento de imágenes:
   - Objeto detectado.
   - Color.
   - Posición.
   - Tamaño aparente.

2. Red neuronal:
   - Clase predicha.
   - Confianza.
   - Estado del modelo.
   - Probabilidades por clase.

3. Lógica difusa:
   - Error horizontal.
   - Proximidad estimada.
   - Reglas activas.
   - Movimiento seleccionado.
   - Duración de pulso.

4. Heurística:
   - Estado actual.
   - Condición evaluada.
   - Acción.
   - Destino seleccionado.

### Área inferior

Incluye:

- Indicador horizontal del ciclo autónomo.
- Buscar.
- Detectar.
- Alinear.
- Aproximar.
- Recoger.
- Transportar.
- Depositar.
- Verificar.

Agrega un registro de decisiones compacto, con marcas temporales y categorías.

Incluye los controles Iniciar, Pausar y Detener.

En esta fase, Iniciar y Pausar permanecerán deshabilitados hasta que la autonomía esté implementada.

La aplicación debe diferenciar claramente los estados pendientes, desconectados, activos y con error.

Evita repetir constantemente la frase “No disponible · pendiente de implementación”. Utiliza estados breves y contextuales.

La información esencial debe quedar visible simultáneamente, sin necesidad de desplazarse verticalmente a una resolución de 1366 × 768.

## 7. Pantalla Manual

Rediseña completamente la distribución de controles.

Utiliza paneles independientes para locomoción, brazo robótico, diagnóstico de motores y conexión.

### Locomoción

- Control direccional compacto.
- Ocho direcciones.
- Giro izquierdo y derecho.
- Botón central de parada.
- Duración configurable del impulso.
- Indicador del movimiento solicitado.
- Acceso a las funciones existentes.

No agregues repetición automática de órdenes ni movimiento continuo si altera el modelo de seguridad actual.

### Brazo robótico

Presenta dos controles independientes:

- Garra.
- Base giratoria.

Cada uno debe mostrar:

- GPIO correspondiente.
- Estado de activación.
- Ángulo ordenado.
- Límites permitidos.
- Control de ajuste fino.
- Activación.
- Liberación bajo confirmación.

Conserva los botones de apertura, cierre provisional y posición central.

Incorpora una representación esquemática sencilla del brazo de altura fija si aporta claridad.

No simules articulaciones activas que el robot no posee.

No presentes los ángulos ordenados como posiciones físicas medidas.

### Diagnóstico de motores

Incluye un esquema compacto de las cuatro ruedas, identificadas según su posición física:

- FL.
- FR.
- RL.
- RR.

Conserva las pruebas individuales en ambos sentidos.

Muestra estados ordenados por el controlador, sin afirmar que existe medición física de giro.

### Seguridad y conexión

Conserva:

- Verificación de conexión.
- Armado explícito.
- STOP y desarmado.
- Estado de sesión.
- Advertencias.

Las funciones principales de locomoción y brazo deben poder verse simultáneamente en 1366 × 768.

## 8. Pantalla Dataset

Diseña un estudio de captura de imágenes profesional e intuitivo.

Debe mostrar:

- Video de la cámara.
- Forma seleccionada.
- Color seleccionado.
- Identificador de sesión.
- Captura individual.
- Captura por ráfaga, deshabilitada hasta implementarse.
- Última imagen capturada.
- Directorio de almacenamiento.
- Total de imágenes originales.
- Progreso por clase.
- Distribución por color.

Objetivo inicial configurable:

- 150 imágenes por clase.
- 450 imágenes originales en total.

Los contadores deben obtenerse del dataset real.

No generes muestras ficticias ni imágenes de entrenamiento.

Organiza la pantalla para que la captura repetida sea cómoda y requiera el mínimo número de interacciones.

## 9. Pantalla Configuración

Elimina el editor JSON como interfaz principal de configuración.

El archivo JSON seguirá existiendo internamente, conservando su estructura y validaciones.

Construye formularios visuales organizados por categorías:

### Conectividad

- Dirección del ESP32.
- URL de video.
- Clave de autenticación oculta.
- Timeouts.
- Heartbeat.
- Simulación o hardware real.
- Verificación de conexión.

### Hardware

- Patrones de movimiento.
- Identificación de ruedas.
- Intercambio de izquierda y derecha.
- Parámetros recuperados de la V7.

### Calibración

- Pulsos.
- Ángulos.
- Límites seguros.
- Posiciones iniciales.
- Registro de mediciones.

### Visión artificial

- Configuración disponible de cámara.
- Espacio preparado para HSV y regiones de interés.

### Inteligencia artificial

- Estado de los módulos.
- Configuración futura del modelo CNN.
- Configuración futura de lógica difusa.

### Estaciones de clasificación

- Diccionario DICT_4X4_50.
- ID de cubos.
- ID de cilindros.
- ID de prismas triangulares.

### Mantenimiento

- Exportación de registros.
- Restauración de configuración.
- Información de versión.
- Diagnóstico.

Los campos correspondientes a funcionalidades futuras deberán identificarse y deshabilitarse cuando proceda.

No elimines configuraciones existentes.

Conserva opcionalmente un editor JSON avanzado dentro de una sección secundaria, nunca como método principal de configuración.

Todos los cambios deberán pasar por las validaciones existentes.

No permitas aplicar cambios de control mientras el robot esté armado.

## 10. Componentes reutilizables

Construye un sistema de diseño modular.

Crea o mejora componentes reutilizables para:

- Paneles.
- Botones primarios y secundarios.
- Botones de emergencia.
- Indicadores de conexión.
- Tarjetas de métricas.
- Etiquetas de estado.
- Campos de formulario.
- Selectores.
- Controles numéricos.
- Barras de progreso.
- Visor de cámara.
- Registro de eventos.
- Navegación lateral.
- Estados vacíos.
- Mensajes de error.
- Cuadros de confirmación.

Evita duplicar estilos entre pantallas.

Centraliza colores, tipografía, dimensiones y espaciados en el sistema de diseño.

## 11. Experiencia de usuario y adaptabilidad

Verifica como mínimo:

- 1280 × 720.
- 1366 × 768.
- 1600 × 900.
- 1920 × 1080.

Comprueba el funcionamiento con escalados habituales de Windows cuando el entorno permita hacerlo.

No utilices posicionamiento absoluto rígido como solución general.

Utiliza grid y pack de forma consistente dentro de sus respectivos contenedores.

Los paneles deberán expandirse y contraerse correctamente.

Evita:

- Desbordamientos horizontales.
- Texto cortado.
- Botones inaccesibles.
- Paneles superpuestos.
- Barras de desplazamiento innecesarias.
- Controles desproporcionados.
- Espacios vacíos excesivos.
- Cambios bruscos de distribución.

Conserva estados hover, focus, pressed y disabled claramente distinguibles.

Mantén navegación mediante teclado donde sea posible.

No sacrifiques los controles de seguridad para adaptar el contenido a pantallas pequeñas.

## 12. Rendimiento

El rediseño no debe afectar negativamente a:

- Recepción de video.
- Comunicación HTTP.
- Heartbeat.
- Supervisión de seguridad.
- Tiempo de respuesta de STOP.
- Fluidez general.
- Gestión de memoria.

No realices operaciones bloqueantes desde el hilo de interfaz.

Evita recrear todos los widgets con cada fotograma.

Actualiza solamente los elementos cuyos valores hayan cambiado.

Limita razonablemente la frecuencia de actualización de telemetría y registros visuales sin afectar al funcionamiento de los trabajadores.

No agregues animaciones ornamentales.

## 13. Pruebas y auditoría

Después del rediseño:

1. Ejecuta todas las 50 pruebas existentes.
2. Corrige cualquier regresión.
3. Agrega pruebas para los componentes y comportamientos nuevos.
4. Comprueba la apertura de las cuatro pantallas.
5. Verifica el funcionamiento contra el simulador.
6. Comprueba STOP GLOBAL.
7. Comprueba el desarmado por cambio de modo.
8. Comprueba que no se envían órdenes involuntarias al iniciar.
9. Verifica persistencia de formularios.
10. Comprueba que las credenciales permanezcan protegidas.
11. Verifica los estados desconectados y deshabilitados.
12. Comprueba la distribución en todas las resoluciones previstas.

Ejecuta compileall, pip check y las pruebas de interfaz disponibles.

Genera capturas reales de las cuatro pantallas en 1366 × 768.

Si es posible, captura también las cuatro pantallas en 1920 × 1080.

Si alguna resolución solo puede comprobarse virtualmente mediante geometría, indícalo explícitamente.

Guarda las evidencias en evidencias/ui_fase01_1/.

Inspecciona las capturas resultantes y corrige los problemas visuales antes de finalizar.

No consideres suficiente que una ventana simplemente pueda abrirse.

## 14. Control de cambios

Mantén intacta la base estable de la Fase 01.

Realiza los cambios en una rama identificable de rediseño visual.

No modifiques ni elimines pruebas existentes para ocultar regresiones.

No alteres módulos de comunicación o seguridad salvo que sea imprescindible para corregir una integración visual, y documenta cualquier excepción.

Actualiza:

- README.md.
- ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.
- Documentación de arquitectura, si corresponde.

Crea docs/DESIGN_SYSTEM.md con:

- Paleta.
- Tipografía.
- Espaciado.
- Componentes.
- Estados visuales.
- Reglas de composición.
- Criterios de adaptabilidad.

Crea un commit local al finalizar, únicamente si las verificaciones resultan satisfactorias.

## 15. Criterios de aceptación

La fase se considerará terminada cuando:

- La aplicación utilice una identidad visual clara, suave y profesional.
- Las cuatro secciones tengan una composición consistente.
- La pantalla Automático sea un centro de supervisión visual.
- La pantalla Manual conserve todos los controles funcionales.
- Dataset muestre datos reales.
- Configuración utilice formularios visuales.
- STOP GLOBAL esté siempre accesible.
- No existan desbordamientos relevantes en 1366 × 768.
- Las 50 pruebas anteriores continúen aprobándose.
- Las nuevas pruebas estén documentadas.
- La arquitectura funcional y los mecanismos de seguridad permanezcan intactos.
- Existan capturas reales de la aplicación rediseñada.

## 16. Informe final

Entrega un informe con:

- Resumen de cambios.
- Archivos modificados.
- Componentes visuales creados.
- Decisiones de diseño.
- Comparación antes y después.
- Pruebas ejecutadas.
- Resultados.
- Capturas.
- Limitaciones.
- Commit realizado.

No avances a la Fase 02.

No implementes funcionalidades ajenas al rediseño.

Ejecuta el trabajo completo sobre el proyecto existente. No te limites a describir propuestas.

El objetivo es obtener una aplicación que visualmente parezca un producto profesional de ingeniería y robótica, manteniendo toda la estabilidad, seguridad y funcionalidad alcanzadas durante la Fase 01.