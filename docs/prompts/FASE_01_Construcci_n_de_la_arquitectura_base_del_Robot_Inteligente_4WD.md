# FASE 01 — Construcción de la arquitectura base del Robot Inteligente 4WD

Actúa como un ingeniero senior de software especializado en robótica, sistemas embebidos, visión artificial, inteligencia artificial y aplicaciones de escritorio en Python.

Vamos a desarrollar desde cero una aplicación profesional para controlar, supervisar, calibrar y automatizar un robot móvil inteligente. El proyecto debe tener una arquitectura modular, mantenible, escalable, segura, eficiente y preparada para su entrega académica final el 30 de noviembre de 2026.

Trabaja directamente sobre la carpeta actual de Visual Studio Code. No te limites a explicar cómo construir el proyecto: crea los archivos, implementa el código, configura el entorno, ejecuta las pruebas y verifica los resultados que sea posible comprobar localmente.

## 1. Análisis obligatorio antes de programar

Localiza y analiza completamente los siguientes archivos disponibles en la carpeta del proyecto:

- Robot4WD_Firmware_V1.zip.
- Robot4WD_Aplicacion_Unificada_V7.zip.
- ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.

Descomprime los archivos de referencia cuando sea necesario.

Estudia especialmente:

- El firmware Robot4WD_Firmware_V1.ino.
- Su archivo LEEME.txt y el contrato de comunicación API 1.
- La aplicación Python V7.
- Su archivo de configuración.
- Las calibraciones y patrones de movimiento anteriores.
- Las decisiones arquitectónicas registradas en la bitácora.

El nuevo firmware 1.0.0 será la fuente de verdad respecto al protocolo de comunicación, las restricciones de seguridad y los límites físicos.

La V7 será únicamente una referencia técnica. No reutilices su interfaz como base ni conviertas el nuevo proyecto en una modificación improvisada del programa anterior.

Construye una aplicación nueva, aprovechando las funciones, configuraciones y conocimientos previamente validados.

No modifiques el firmware ni los archivos originales durante esta fase. Si detectas una incompatibilidad o defecto, documéntalo antes de proponer cambios.

## 2. Contexto y objetivo final del proyecto

El proyecto consiste en un robot móvil inteligente capaz de detectar, reconocer, recoger, transportar y clasificar figuras geométricas de manera autónoma.

El hardware disponible es:

- ESP32 principal.
- ESP32-CAM con sensor OV5640.
- Cuatro motores de corriente continua.
- Cuatro ruedas omnidireccionales Mecanum.
- Dos controladores L298N.
- Dos servomotores funcionales.
- Brazo de altura fija con movimiento horizontal.
- Garra con apertura y cierre.
- Baterías y sistema de alimentación existentes.
- Computadora Windows encargada de ejecutar la inteligencia artificial.

El robot deberá reconocer tres formas geométricas:

- Cubo.
- Cilindro.
- Prisma triangular.

Las figuras estarán disponibles en rojo, verde y azul. La clasificación principal será por forma, no por color.

El robot trabajará directamente sobre el piso, dentro de un entorno controlado. Las zonas de depósito estarán delimitadas mediante cinta negra e identificadas por carteles verticales con marcadores ArUco.

Utilizaremos el diccionario DICT_4X4_50:

- ID 0: cubos.
- ID 1: cilindros.
- ID 2: prismas triangulares.

La versión final deberá integrar funcionalmente los conocimientos de los cuatro parciales de Inteligencia Artificial:

1. Heurística.
2. Procesamiento de imágenes.
3. Redes neuronales convolucionales.
4. Lógica difusa.

Estos cuatro componentes deberán participar realmente en las decisiones y movimientos físicos del robot.

Sin embargo, esta primera fase estará limitada a construir y validar la infraestructura sobre la cual se implementarán posteriormente.

## 3. Principios arquitectónicos obligatorios

Respeta los siguientes principios durante todo el desarrollo:

- Una sola aplicación para el usuario.
- Arquitectura interna modular.
- Separación entre interfaz, comunicación, hardware, percepción, inteligencia artificial y control.
- Una sola fuente autorizada de órdenes para los actuadores.
- Configuración editable sin modificar constantemente el código.
- Funcionamiento local, sin dependencia de Internet durante la operación.
- Procesamiento concurrente.
- Interfaz gráfica no bloqueante.
- Seguridad prioritaria.
- Registro de operaciones y errores.
- Pruebas automatizadas.
- Código organizado, documentado y comentado en español.
- Dependencias justificadas y controladas.
- Ninguna contraseña real almacenada en archivos públicos.
- Ninguna evidencia, métrica o resultado físico inventado.

No introduzcas microservicios, servidores externos, bases de datos, frameworks web ni tecnologías innecesarias.

La aplicación debe poder iniciarse desde un único punto de entrada.

## 4. Tecnologías establecidas

Utiliza:

- Python 3.12 de 64 bits.
- Tkinter y ttk para la interfaz gráfica.
- OpenCV para visión artificial.
- NumPy para operaciones numéricas.
- Pillow para visualización de imágenes.
- Requests o un cliente HTTP equivalente con conexiones reutilizables cuando sea posible.
- Threading para trabajadores concurrentes.
- Queue para comunicación entre trabajadores.
- Dataclasses y anotaciones de tipos para estructuras de datos.
- JSON para configuración.
- CSV para calibración y evidencias.
- Logging para registros.
- Unittest para pruebas automatizadas.
- Git para control de versiones.

Prepara la arquitectura para incorporar TensorFlow/Keras posteriormente, pero no es necesario instalar TensorFlow ni entrenar modelos durante esta fase.

Para OpenCV, selecciona una distribución compatible con la detección de marcadores ArUco. Evita instalar simultáneamente paquetes OpenCV que compartan y puedan generar conflictos en el módulo cv2.

Verifica las versiones disponibles y compatibles con el entorno real antes de fijarlas en requirements.txt.

Crea un entorno virtual .venv independiente. No modifiques innecesariamente la instalación global de Python.

## 5. Estructura del proyecto

Construye una estructura equivalente a la siguiente:

```text
RobotInteligente4WD/
├── main.py
├── app/
│   ├── application.py
│   ├── config.py
│   └── models.py
├── ui/
│   ├── main_window.py
│   ├── theme.py
│   ├── components/
│   └── tabs/
│       ├── automatico.py
│       ├── manual.py
│       ├── dataset.py
│       └── configuracion.py
├── hardware/
│   ├── bridge.py
│   ├── camera.py
│   ├── protocol.py
│   └── simulator.py
├── control/
│   ├── controller.py
│   ├── safety.py
│   └── command_dispatcher.py
├── ai/
│   ├── vision.py
│   ├── classifier.py
│   ├── fuzzy.py
│   └── heuristics.py
├── dataset/
│   ├── capture.py
│   ├── images/
│   └── metadata/
├── training/
├── models/
├── calibration/
├── logs/
├── evidencias/
├── firmware/
├── docs/
├── tests/
├── config.example.json
├── requirements.txt
├── INSTALAR.bat
├── INICIAR_APLICACION.bat
├── README.md
├── ESTADO_PROYECTO_ROBOT_INTELIGENTE.md
└── .gitignore
```

Puedes realizar ajustes menores a esta estructura si existe una razón técnica justificada.

No implementes funciones ficticias de inteligencia artificial únicamente para llenar los módulos pendientes. Utiliza interfaces, contratos y estados explícitos de funcionalidad no implementada cuando corresponda.

## 6. Comunicación con el ESP32 principal

Implementa un cliente HTTP completamente compatible con el firmware Robot4WD 1.0.0 / API 1.

No utilices el protocolo anterior de PythonBridge V6.

El contrato incluye:

- GET /api/health.
- GET /api/state.
- POST /api/arm.
- POST /api/heartbeat.
- POST /api/drive.
- POST /api/servo/enable.
- POST /api/servo.
- POST /api/stop.
- POST /api/release.

Analiza el código original para confirmar los parámetros, métodos, cabeceras, respuestas y condiciones de cada ruta.

Considera obligatoriamente:

- Cabecera X-Robot-Key en las solicitudes autenticadas.
- Rearme mediante challenge obtenido desde state.
- Identificador de sesión devuelto al armar el robot.
- Números de secuencia crecientes.
- Heartbeat aproximadamente cada 250 ms.
- Caducidad de sesión de 1200 ms.
- Prohibición de rearmar automáticamente.
- Prohibición de reenviar automáticamente órdenes de movimiento.
- Tratamiento adecuado de errores HTTP.
- Invalidación de sesión al detener.
- Exclusión mutua entre fuentes de órdenes.
- Timeouts de comunicación cortos y configurables.

Las solicitudes que modifican el estado deberán utilizar POST y los parámetros que realmente admite el firmware.

Implementa un despachador centralizado que serialice las órdenes de movimiento y los heartbeat, de manera que no existan conflictos entre los números de secuencia.

No permitas que un heartbeat siga renovando la sesión indefinidamente si el controlador principal deja de funcionar correctamente.

Implementa la parada prioritaria de modo que pueda cancelar operaciones pendientes sin esperar a que se vacíe una cola de movimientos.

El STOP debe enviarse mediante una ruta de comunicación independiente cuando sea necesario, invalidando inmediatamente la autorización local para emitir nuevas órdenes.

Comprueba el estado real del firmware después de una parada. Si no existe comunicación, presenta un estado de parada no confirmada.

## 7. Configuración física del robot

Conserva los siguientes pines:

| Componente | GPIO |
|---|---|
| Rueda delantera izquierda | 26, 25 |
| Rueda delantera derecha | 33, 32 |
| Rueda trasera izquierda | 13, 12 |
| Rueda trasera derecha | 14, 27 |
| Garra | 21 |
| Base giratoria | 18 |

Los valores de configuración son:

- Garra abierta: 60°.
- Garra cerrada provisional: 35°.
- Base giratoria central: 75°.
- Base mínima: 35°.
- Base máxima: 115°.
- Duración mínima del pulso: 50 ms.
- Duración máxima del pulso: 700 ms.
- Duración inicial propuesta para pruebas manuales: 150 ms.

Los L298N conservan sus jumpers ENA/ENB, por lo que no existe control PWM independiente de velocidad.

El control debe realizarse mediante patrones de dirección y pulsos de duración configurable.

Recupera los patrones de movimiento de la V7, incluyendo las correcciones anteriores de izquierda y derecha.

No los consideres físicamente certificados hasta volver a validarlos. Permite modificarlos desde la pestaña de configuración sin necesidad de cargar otro firmware.

Respeta los límites duros del firmware. La aplicación puede establecer límites más conservadores, pero nunca ampliarlos más allá de lo permitido.

Los ángulos reportados por el ESP32 son posiciones ordenadas por software, no mediciones físicas de los servomotores.

## 8. Arquitectura de comunicación inalámbrica

La computadora y el ESP32 principal deberán compartir la red proporcionada por la ESP32-CAM, siempre que la topología real lo permita.

Configuración prevista:

- Red principal: ESP32CAM-CARRO.
- Dirección prevista de la cámara: 192.168.4.1.
- Dirección del ESP32 principal: asignada por DHCP.
- Red de diagnóstico: Robot4WD_Diagnostico.
- Dirección de diagnóstico: 192.168.10.1.

No asumas que el ESP32 principal tendrá siempre la dirección 192.168.4.200.

Permite configurar desde la aplicación:

- Dirección HTTP del ESP32 principal.
- URL del flujo de video.
- Clave local de la API.
- Tiempo de espera de comunicación.
- Intervalo de heartbeat.
- Parámetros de reconexión.

No almacenes contraseñas reales en config.example.json.

Crea un archivo local de configuración privado, excluido de Git, o un mecanismo equivalente de configuración segura.

La conexión debe verificarse antes de permitir cualquier movimiento.

## 9. Gestión de la cámara

Implementa un módulo independiente para recibir el flujo de video de la ESP32-CAM mediante OpenCV.

Debe contemplar:

- URL configurable.
- Inicio y detención de captura.
- Captura mediante trabajador independiente.
- Reconexión controlada.
- Detección de pérdida de video.
- Identificador de fotograma.
- Marca temporal monotónica de recepción.
- Medición de FPS.
- Resolución recibida.
- Detección de fotogramas atrasados.
- Almacenamiento del último fotograma disponible.
- Liberación correcta de recursos.
- Protección contra múltiples trabajadores de cámara simultáneos.

Utiliza un búfer acotado que priorice el fotograma más reciente.

Evita acumular imágenes que provoquen retrasos progresivos.

La interfaz deberá poder mostrar video sin bloquearse durante solicitudes HTTP, errores de red o procesamiento de imágenes.

No asumas que la URL del flujo utiliza necesariamente el puerto 81. Permite introducir y verificar la URL real.

Si la cámara no está disponible, muestra claramente el estado desconectado.

No generes imágenes falsas como sustitución de una cámara física en modo real.

## 10. Interfaz gráfica profesional

Construye una aplicación de escritorio visualmente profesional, limpia, moderna, fluida y organizada.

Utiliza un tema oscuro tecnológico con:

- Azul marino.
- Gris oscuro.
- Blanco para textos.
- Azul para acciones principales.
- Verde para conexiones y estados correctos.
- Amarillo para advertencias.
- Rojo para errores y parada.

Mantén consistencia visual en toda la aplicación.

La ventana debe ser redimensionable y adaptarse correctamente a diferentes tamaños de pantalla, particularmente 1366 × 768 y 1920 × 1080.

Evita elementos superpuestos, controles cortados, fuentes demasiado pequeñas y espacios innecesarios.

La aplicación tendrá cuatro pestañas principales.

### Pestaña 1 — Automático

Será la pantalla principal y se abrirá por defecto.

Organízala como centro de supervisión del robot autónomo.

Incluye espacios para:

- Video en tiempo real.
- Imagen procesada.
- Objeto detectado.
- Color.
- Clasificación neuronal.
- Confianza de la predicción.
- Estado heurístico.
- Reglas difusas activadas.
- Error de alineación.
- Proximidad estimada.
- Movimiento seleccionado.
- Destino de clasificación.
- Etapa del ciclo autónomo.
- Contador de piezas clasificadas.
- Historial de decisiones.
- Métricas de rendimiento.
- Botones Iniciar, Pausar y Detener.

Durante esta fase, implementa la estructura visual y los contratos de datos.

Los valores que todavía no puedan obtenerse deberán mostrar “No disponible”, “Pendiente de implementación” o un estado equivalente.

El inicio del modo autónomo permanecerá deshabilitado hasta que las fases posteriores estén implementadas y validadas.

No simules predicciones, confianza neuronal ni razonamientos como si fueran resultados reales.

### Pestaña 2 — Manual

Implementa completamente esta pestaña durante la primera fase.

Debe incluir:

- Avanzar.
- Retroceder.
- Desplazamiento lateral izquierdo.
- Desplazamiento lateral derecho.
- Cuatro movimientos diagonales.
- Giro hacia la izquierda.
- Giro hacia la derecha.
- Prueba individual de cada rueda.
- Duración configurable de los movimientos.
- Activación individual de los servomotores.
- Apertura de garra.
- Cierre de garra.
- Ajuste fino de la garra.
- Giro horizontal de la base.
- Regreso a posición central.
- Ajustes finos por grados.
- Liberación individual de los servomotores bajo confirmación.
- Visualización del estado lógico de los actuadores.
- Botón de parada claramente visible.

El movimiento de un servo no debe bloquear la interfaz mientras se completa.

Utiliza el estado del firmware para determinar si los actuadores están ocupados.

Respeta los interbloqueos y tiempos de asentamiento del firmware.

No envíes órdenes automáticamente al iniciar la aplicación, conectar el robot o cambiar de pestaña.

El armado debe ser una acción explícita del operador.

### Pestaña 3 — Dataset

Prepara la interfaz que utilizaremos para obtener las imágenes de entrenamiento desde la cámara real del robot.

Incluye:

- Vista de cámara.
- Selección de forma.
- Selección de color.
- Identificación de la sesión de captura.
- Captura individual.
- Captura por ráfaga.
- Contadores por clase.
- Vista previa de imágenes guardadas.
- Estado de almacenamiento.
- Directorio de destino.

Implementa, como mínimo, la captura individual de imágenes originales con etiquetas y metadatos si la cámara está disponible.

La captura avanzada, limpieza del dataset, recortes y división por sesiones podrán completarse en la siguiente fase.

No generes imágenes artificiales para hacer parecer que el dataset ya existe.

### Pestaña 4 — Configuración

Incluye:

- Configuración de red.
- Dirección del ESP32.
- URL de cámara.
- Configuración de autenticación.
- Verificación de conexión.
- Estado del firmware.
- Diagnóstico de la API.
- Configuración de patrones de movimiento.
- Límites y posiciones de los servomotores.
- Duraciones de pulsos.
- Calibración de desplazamientos.
- Configuración de los destinos ArUco.
- Exportación de registros.
- Restauración de valores predeterminados.

Las modificaciones deberán guardarse de forma persistente y validarse antes de aplicarse.

Los cambios de configuración de control deberán realizarse con el robot desarmado.

## 11. Barra general de estado

La ventana principal debe incluir una barra de estado persistente, visible independientemente de la pestaña seleccionada.

Mostrará:

- Estado de conexión del ESP32.
- Estado de conexión de la cámara.
- Versión del firmware.
- Versión de API.
- Robot armado o desarmado.
- Modo de operación.
- Estado de seguridad.
- FPS de cámara.
- Latencia de comunicación.
- Botón STOP global.

La barra debe reflejar valores realmente disponibles.

No presentes indicadores verdes si la conexión o el estado correspondiente no han sido comprobados.

## 12. Seguridad

Implementa un controlador central de seguridad.

Debe garantizar a nivel lógico que:

- El robot arranque desarmado.
- No se permitan movimientos sin conexión verificada y autorización explícita.
- No exista rearme automático.
- Los movimientos manuales y automáticos nunca compitan.
- El cambio de modo operativo detenga y desarme el sistema.
- Las órdenes pendientes se cancelen al detener.
- Una pérdida de comunicación invalide la autorización local.
- El controlador no renueve heartbeat si deja de estar saludable.
- El cierre de la aplicación intente detener el robot.
- Las restricciones del firmware sean respetadas.
- El movimiento autónomo quede bloqueado si se pierde el video.
- Los comandos se validen antes de enviarse.
- La liberación de servos requiera confirmación explícita.

Diferencia entre parada solicitada, parada confirmada y pérdida de comunicación.

No confundas la parada de software con un corte eléctrico físico.

No afirmes que el sistema puede detectar atascos, sobrecorriente, colisiones, posición física o agarre sin sensores que realmente proporcionen esa información.

## 13. Rendimiento y concurrencia

Implementa una arquitectura que separe:

1. Hilo principal de interfaz gráfica.
2. Trabajador de recepción de video.
3. Trabajador de comunicación y despacho de órdenes.
4. Supervisión de seguridad.
5. Infraestructura para procesamiento futuro de imágenes e inferencia.
6. Registro de operaciones.

Tkinter solo debe actualizarse desde su hilo principal.

No ejecutes operaciones bloqueantes de red o cámara dentro de los callbacks gráficos.

Utiliza colas acotadas, sincronización adecuada y cancelación de tareas.

Implementa mecanismos para medir:

- FPS recibidos.
- Tiempo de respuesta HTTP.
- Latencia p50 y p95.
- Antigüedad del último fotograma recibido.
- Errores de conexión.
- Tiempo de respuesta del controlador.

Los objetivos iniciales serán:

- Video: 10–15 FPS.
- Latencia HTTP p95: inferior o igual a 150 ms.
- Inferencia neuronal futura p95: inferior o igual a 100 ms.
- Observación recibida a envío de orden futura: inferior o igual a 300 ms.

Son objetivos, no resultados garantizados.

No confundas la antigüedad medida desde la recepción del fotograma con la latencia completa de captura y transmisión de la cámara.

## 14. Simulador de hardware

Construye un simulador que permita probar la aplicación sin conectar físicamente el robot.

Debe simular el contrato de la API 1:

- Health.
- State.
- Challenge.
- Rearme.
- Sesión.
- Heartbeat.
- Caducidad.
- Secuencias.
- Motores.
- Servomotores.
- Interbloqueos.
- STOP.
- Errores de comunicación.

El modo de simulación debe estar claramente identificado en toda la interfaz.

No debe existir una transición automática entre simulación y hardware real.

El modo de simulación no sustituye las pruebas físicas.

## 15. Pruebas automatizadas

Implementa y ejecuta pruebas para comprobar:

- Carga y validación de configuración.
- Persistencia de ajustes.
- Validación de los patrones de movimiento.
- Validación de pulsos.
- Límites de los servomotores.
- Construcción de solicitudes HTTP.
- Autenticación.
- Challenge y creación de sesión.
- Secuencias crecientes.
- Heartbeat.
- Expiración de sesión.
- Parada enclavada.
- Cancelación de órdenes pendientes.
- Rechazo de movimientos no autorizados.
- Interbloqueos.
- Pérdida de comunicación.
- Exclusión entre modos de operación.
- Gestión de fotogramas recientes.
- Cierre correcto de trabajadores.
- Captura y almacenamiento de imágenes etiquetadas.
- Exclusión de credenciales reales de archivos públicos.

Ejecuta todas las pruebas que puedan realizarse sin hardware.

Prueba el arranque de la interfaz en modo de simulación si el entorno gráfico lo permite.

No envíes órdenes de movimiento al robot físico durante el desarrollo automatizado. Las pruebas físicas serán realizadas posteriormente por el operador, siguiendo un procedimiento controlado.

Corrige los errores encontrados antes de considerar terminada esta fase.

## 16. Instalación y ejecución

Crea un archivo INSTALAR.bat que:

- Compruebe la disponibilidad de Python 3.12.
- Cree el entorno virtual.
- Instale las dependencias.
- Muestre claramente los errores.
- No cierre inmediatamente la consola si falla alguna operación.

Crea INICIAR_APLICACION.bat para iniciar la aplicación utilizando el entorno virtual.

El usuario debe poder ejecutar todo el sistema con un solo archivo de inicio.

Documenta también los comandos equivalentes para PowerShell.

## 17. Control de versiones

Inicializa un repositorio Git si todavía no existe.

Antes de realizar el primer commit, comprueba que no se incluyan:

- Credenciales reales.
- Configuraciones privadas.
- Entornos virtuales.
- Cachés.
- Archivos temporales.
- Archivos históricos que contengan contraseñas.
- Registros privados innecesarios.

Conserva los archivos originales como referencias locales sin modificarlos.

Realiza un commit de la fase únicamente después de verificar los resultados disponibles y documentar las limitaciones pendientes.

## 18. Documentación y bitácora

Actualiza el archivo:

ESTADO_PROYECTO_ROBOT_INTELIGENTE.md

No elimines el historial existente.

Registra:

- Fecha.
- Fase actual.
- Arquitectura implementada.
- Archivos creados.
- Dependencias y versiones.
- Decisiones técnicas.
- Protocolo de comunicación.
- Cambios realizados.
- Pruebas ejecutadas.
- Resultados reales.
- Problemas encontrados.
- Limitaciones.
- Funcionalidades pendientes.
- Próxima etapa exacta.

Genera también:

- README.md.
- docs/ARQUITECTURA.md.
- docs/CONTRATO_API.md.
- docs/PLAN_DE_PRUEBAS_FISICAS.md.

El plan de pruebas físicas debe incluir la comprobación de conexión, cámara, parada, expiración de sesión, ruedas individuales, patrones de desplazamiento, servomotores, alimentación y control con video simultáneo.

Organiza la documentación considerando que posteriormente se utilizará para elaborar el informe académico final.

## 19. Alcance estricto de esta fase

Durante esta fase debes construir:

- Arquitectura modular.
- Configuración persistente.
- Cliente HTTP compatible con API 1.
- Seguridad y despacho de comandos.
- Recepción de video.
- Interfaz gráfica de cuatro pestañas.
- Control manual funcional.
- Infraestructura de captura del dataset.
- Simulador.
- Pruebas automatizadas.
- Instaladores y ejecutables de inicio.
- Documentación técnica.

Todavía no debes desarrollar completamente:

- Entrenamiento de CNN.
- Inferencia neuronal definitiva.
- Lógica difusa definitiva.
- Heurística autónoma completa.
- Navegación autónoma mediante ArUco.
- Recolección y clasificación autónoma.

La infraestructura deberá quedar preparada para incorporar esos componentes sin reconstruir el sistema.

## 20. Criterios de aceptación

La fase se considerará completa a nivel de software cuando:

1. Exista una aplicación modular funcional.
2. La aplicación pueda instalarse e iniciarse correctamente.
3. Las cuatro pestañas estén disponibles.
4. La pestaña Automático sea la principal.
5. El control manual esté implementado.
6. La comunicación respete exactamente el firmware API 1.
7. La cámara pueda configurarse y gestionarse correctamente.
8. La interfaz no realice tareas bloqueantes.
9. El simulador permita verificar el comportamiento sin hardware.
10. Las pruebas automatizadas se ejecuten correctamente.
11. Las credenciales estén protegidas.
12. La documentación y la bitácora estén actualizadas.
13. El sistema permanezca desarmado al iniciar.
14. Los componentes de autonomía pendientes estén claramente identificados y deshabilitados.

La validación física será una puerta de aceptación posterior. No declares que el robot real funciona si todavía no se ha comprobado.

## 21. Informe al finalizar

Al terminar, presenta un informe técnico que contenga:

- Resumen del trabajo realizado.
- Arquitectura implementada.
- Árbol de archivos.
- Dependencias utilizadas.
- Funcionalidades terminadas.
- Pruebas ejecutadas y resultados.
- Errores corregidos.
- Limitaciones pendientes.
- Instrucciones exactas para instalar.
- Instrucciones exactas para iniciar.
- Procedimiento de primera conexión física.
- Commit realizado, si corresponde.
- Próximo paso recomendado.

No avances a la Fase 02 sin autorización.

Comienza analizando los archivos de referencia y posteriormente ejecuta la construcción completa de esta primera fase. Prioriza la calidad, estabilidad, seguridad y funcionamiento real por encima de la cantidad de funcionalidades.