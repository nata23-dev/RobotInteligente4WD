# FASE 02.1 — Consolidación, auditoría y publicación segura del proyecto en GitHub

Trabaja directamente sobre el proyecto existente:

- Directorio local: `C:\RobotInteligente4WD`
- Repositorio remoto: `https://github.com/nata23-dev/RobotInteligente4WD`
- Propietario: `nata23-dev`
- Nombre: `RobotInteligente4WD`
- Visibilidad requerida: PRIVATE
- Fecha límite del proyecto académico: 30 de noviembre de 2026.

El repositorio remoto ya fue creado manualmente por el propietario. No debes crear otro repositorio.

## 1. Objetivo general

Consolidar el estado actual del proyecto Robot Inteligente 4WD, preservar todos los avances realizados, actualizar la documentación, verificar la integridad del software y publicar de forma segura el código fuente en el repositorio existente.

El repositorio servirá como fuente central de información para que ChatGPT pueda consultar directamente la implementación, revisar el código y planificar las siguientes fases del desarrollo.

Ejecuta esta tarea de principio a fin. No te limites a proporcionar instrucciones o recomendaciones: realiza las operaciones que sean posibles desde el entorno local.

## 2. Restricciones obligatorias

- No reconstruyas el proyecto desde cero.
- No cambies la arquitectura existente.
- No implementes todavía la Fase 03.
- No realices modificaciones funcionales innecesarias.
- No cambies los pines de conexión del hardware.
- No modifiques el comportamiento del firmware.
- No cargues firmware en los ESP32.
- No envíes comandos al robot físico.
- No actives motores ni servomotores.
- No elimines avances, evidencias ni documentación existente.
- No publiques credenciales reales.
- No conviertas el repositorio en público.
- No crees repositorios adicionales.
- No utilices force push.
- No sobrescribas cambios existentes en el repositorio remoto.
- No inventes resultados de pruebas.
- No elimines ni reescribas el historial de Git sin autorización expresa.

El robot se encuentra temporalmente fuera de servicio debido a un probable problema de descarga de baterías. Todas las pruebas de software deben realizarse mediante simulación, mocks o mecanismos que no puedan accionar el hardware real.

## 3. Auditoría inicial del proyecto

Antes de modificar cualquier archivo, analiza completamente el proyecto existente.

Revisa:

- Estructura de directorios.
- Estado actual de Git.
- Rama actual.
- Historial de commits.
- Ramas locales.
- Etiquetas.
- Remotos existentes.
- Archivos rastreados.
- Archivos sin seguimiento.
- Cambios pendientes.
- Dependencias de Python.
- Entorno virtual.
- Scripts de instalación.
- Scripts de inicio.
- Código de la aplicación.
- Firmware.
- Configuraciones.
- Pruebas automatizadas.
- Documentación.
- Evidencias.
- Bitácora `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`.

Identifica el estado real de las fases 01, 01.1 y 02.

Comprueba que la implementación existente corresponde con la documentación. Si encuentras diferencias, regístralas.

No sustituyas módulos existentes por implementaciones nuevas sin una necesidad justificada.

## 4. Verificación de la aplicación existente

Comprueba el estado de los siguientes componentes:

### Arquitectura general

- Aplicación central desarrollada en Python.
- Interfaz gráfica.
- Comunicación HTTP con ESP32.
- Autenticación mediante API KEY.
- Gestión de sesiones.
- Heartbeat.
- Despachador de comandos.
- Parada global.
- Mecanismos de seguridad.
- Comunicación con ESP32-CAM.
- Recepción de video.
- Configuración persistente.
- Modo de simulación.
- Sistema de registros.
- Captura de imágenes para dataset.

### Interfaz gráfica

Verifica las cuatro secciones principales:

- Automático.
- Manual.
- Dataset.
- Configuración.

Comprueba que el rediseño visual de la Fase 01.1 esté presente y que se conserve la identidad visual clara, profesional y consistente.

No realices todavía el nuevo rediseño de la pantalla Automático. Únicamente documenta su estado actual.

### Pruebas automatizadas

Ejecuta todas las pruebas existentes con el entorno Python del proyecto.

La Fase 01 reportó anteriormente 50 pruebas satisfactorias. Utiliza ese resultado como referencia histórica, no como resultado garantizado de la versión actual.

Registra:

- Número total de pruebas ejecutadas.
- Pruebas aprobadas.
- Pruebas fallidas.
- Pruebas omitidas.
- Tiempo de ejecución.
- Errores encontrados.
- Comandos utilizados.

No elimines ni debilites pruebas para conseguir resultados satisfactorios.

Si existen fallos, analiza sus causas. Corrige únicamente problemas directamente relacionados con la consolidación, configuración o protección de credenciales, siempre que no alteres el comportamiento funcional existente.

## 5. Actualización de la bitácora del proyecto

Actualiza el archivo:

`ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`

Este archivo debe mantenerse como fuente central del estado del proyecto.

Conserva todo el historial anterior y agrega una entrada correspondiente al 24 de noviembre de 2026.

Registra los siguientes avances comunicados y observados por el operador.

### 5.1. Firmware y comunicación inalámbrica

- Firmware Robot4WD 1.0.0 / API 1 compilado e instalado correctamente.
- Arranque inicialmente reportado como desarmado.
- Corrección del nombre de la red de la cámara.
- SSID correcto: `ESP32-CAM-CARRO`.
- Red de diagnóstico del ESP32 principal: `Robot4WD_Diagnostico`.
- Comunicación inalámbrica entre ambos ESP32 confirmada.
- Dirección DHCP observada del ESP32 principal: `192.168.4.2`.
- Dirección de la ESP32-CAM: `192.168.4.1`.
- Dirección del servidor de diagnóstico: `192.168.10.1`.
- Comunicación HTTP autenticada confirmada.
- Aplicación Python conectada al hardware real.

Las direcciones DHCP observadas no deben tratarse como direcciones permanentemente garantizadas.

### 5.2. Cámara

- Transmisión MJPEG verificada mediante:

`http://192.168.4.1:81/stream`

- Recepción del video desde la aplicación Python confirmada.
- Comunicación de control y recepción de video simultáneas.
- Resolución observada: 320 × 240 píxeles.
- Velocidad observada: aproximadamente 10–12 FPS.
- Imagen con orientación incorrecta de aproximadamente 90 grados.
- Calidad de imagen insuficiente para establecer todavía una detección confiable de figuras pequeñas.
- Necesidad de evaluar resolución, iluminación, enfoque, contraste, saturación, calidad JPEG y otros parámetros disponibles.

### 5.3. Rendimiento y conectividad

- Timeout HTTP configurado en 0.30 segundos, según el procedimiento realizado. Verifica si este valor quedó efectivamente guardado en la configuración local.
- Heartbeat de 0.25 segundos.
- Latencias HTTP p95 observadas de aproximadamente 32–47 ms durante algunas pruebas estables.
- Algunas desconexiones fueron provocadas deliberadamente por el operador al cambiar de red Wi-Fi para compartir capturas.
- No deben interpretarse todos los errores acumulados como fallos espontáneos del sistema.

### 5.4. Seguridad

- Armado explícito verificado a nivel lógico.
- Sesión autorizada correctamente.
- STOP GLOBAL verificado a nivel lógico.
- Invalidación de sesión confirmada mediante el estado mostrado por la aplicación.
- Reconexión después de interrumpir el Wi-Fi con firmware desarmado.
- La validación exacta del tiempo de desarmado y de la parada física bajo movimiento continúa pendiente.

No confundas la confirmación de estados lógicos con una validación física completa de los mecanismos de seguridad.

### 5.5. Pruebas individuales de ruedas

Registra las pruebas realizadas por el operador.

| Rueda | Comando -1 | Comando +1 |
|---|---|---|
| FL — Delantera izquierda | Adelante, pendiente de confirmación | Atrás, pendiente de confirmación |
| FR — Delantera derecha | Atrás | Adelante |
| RL — Trasera izquierda | Adelante | Atrás |
| RR — Trasera derecha | Atrás | Adelante |

La rueda delantera izquierda requiere una confirmación adicional debido a una ambigüedad en el reporte verbal del operador.

Patrones provisionales compatibles con las observaciones:

- Adelante: FL=-1, FR=+1, RL=-1, RR=+1.
- Atrás: FL=+1, FR=-1, RL=+1, RR=-1.

No cambies automáticamente los patrones existentes a partir de estos resultados.

La validación de las ocho pruebas individuales y de la detención automática permanece pendiente de cierre formal.

### 5.6. Problema de alimentación

Durante las pruebas físicas se produjo una interrupción de la comunicación inalámbrica.

Observaciones del operador:

- Desaparecieron ambas redes Wi-Fi.
- El LED del ESP32 continuaba encendido.
- Una rueda que habitualmente gira brevemente durante el encendido presentó una pérdida considerable de potencia.
- La rueda giraba lentamente y después se detenía.
- Las baterías llevaban aproximadamente una semana sin utilizarse.

Hipótesis principal:

- Baterías descargadas o caída de voltaje en el sistema de alimentación.

Hipótesis alternativas:

- Regulación de voltaje insuficiente.
- Problemas de alimentación compartida.
- Conexiones eléctricas deficientes.
- Reinicios de los microcontroladores.

La causa no ha sido confirmada mediante mediciones eléctricas.

El operador procederá a cargar las baterías antes de continuar las pruebas físicas.

### 5.7. Movimiento inesperado durante el encendido

El operador reporta que una rueda gira brevemente al encender el robot, incluso antes de utilizar la aplicación.

Este comportamiento debe registrarse como una incidencia de seguridad prioritaria.

Posibles causas pendientes de investigación:

- Estados transitorios de los GPIO durante el arranque.
- Pines de configuración de arranque del ESP32.
- Entradas del L298N sin un estado eléctrico definido.
- Habilitación permanente de los canales mediante jumpers.
- Secuencia de alimentación de los componentes.

No afirmes que alguna de estas causas ha sido confirmada.

La solución deberá garantizar que los motores permanezcan detenidos desde la energización del sistema, incluso antes de que el firmware complete su inicialización.

No implementes todavía cambios eléctricos ni de firmware.

No consideres el robot autorizado para funcionamiento autónomo hasta resolver y verificar físicamente esta incidencia.

### 5.8. Estado del brazo robótico

- Validación física pendiente.
- Calibración definitiva pendiente.
- Pruebas de agarre pendientes.
- Pruebas de transporte pendientes.
- Pruebas de depósito pendientes.

Conserva las configuraciones y límites existentes hasta realizar las pruebas físicas correspondientes.

## 6. Documentación de la siguiente fase

Actualiza la planificación del proyecto para registrar los objetivos de la Fase 03.

No implementes todavía estos cambios.

### Fase 03.1 — Optimización de la cámara

Objetivos:

- Investigar las capacidades reales del firmware instalado en la ESP32-CAM.
- Aprovechar las funciones disponibles del sensor OV5640.
- Evaluar el aumento de resolución de captura real.
- Probar preferentemente VGA, 640 × 480 píxeles.
- Evaluar el equilibrio entre resolución, calidad JPEG, FPS y latencia.
- Implementar orientación configurable de 0°, 90°, 180° y 270°.
- Evaluar ajustes de brillo, contraste y saturación.
- Evaluar enfoque y nitidez.
- Evaluar exposición y balance de blancos, si están disponibles.
- Mantener una reproducción de video estable.
- Evitar la acumulación de fotogramas antiguos.
- Mantener separadas las imágenes originales, las transformaciones de procesamiento y las superposiciones visuales.

No confundir ampliación digital con aumento de resolución real.

No establecer como garantizadas funciones que dependan del firmware de cámara hasta comprobarlas.

### Fase 03.2 — Rediseño del modo Automático

El propietario solicita que la cámara sea la protagonista de la pantalla principal.

Requisitos de diseño:

- Mantener la identidad visual clara y profesional de la aplicación.
- Aprovechar el espacio disponible de la ventana.
- Dar aproximadamente entre 70 % y 75 % del área principal al visor de cámara cuando las dimensiones lo permitan.
- Adaptar la distribución al redimensionamiento.
- Mantener la relación de aspecto original.
- Evitar deformaciones, recortes involuntarios y superposiciones innecesarias.
- Permitir una vista ampliada o pantalla completa.
- Evitar paneles duplicados.
- Evitar información redundante.
- Evitar llenar la pantalla de controles que no aporten información esencial.
- Utilizar un único visor con selección entre imagen original, procesada y máscara.
- Mostrar únicamente información contextual relevante.
- Mantener STOP GLOBAL siempre visible y accesible.
- Mantener la separación entre controles manuales y autónomos.
- No permitir movimientos autónomos mientras no estén habilitados los mecanismos correspondientes.

La pantalla Automático deberá mostrar prioritariamente:

- Video del robot.
- Estado actual del sistema.
- Figura detectada, cuando exista.
- Color detectado.
- Clasificación de la CNN, cuando esté implementada.
- Nivel de confianza, cuando exista una predicción real.
- Destino correspondiente.
- Acción actual.
- Decisión resumida del sistema.
- Progreso del ciclo autónomo.
- Cantidad de piezas clasificadas.
- Estado de conexión.
- Estado de armado.
- Alertas de seguridad.

Las métricas técnicas detalladas deberán ubicarse en paneles secundarios, desplegables o herramientas de diagnóstico.

Nunca mostrar valores inventados como si fueran resultados reales de la inteligencia artificial.

Si un módulo todavía no está implementado, indicar claramente su disponibilidad.

### Fase 03.3 — Procesamiento de imágenes

Objetivos previstos:

- Segmentación mediante espacio de color HSV.
- Identificación de colores.
- Operaciones morfológicas.
- Detección de contornos.
- Cálculo de centroides.
- Bounding boxes.
- Estimación del error lateral.
- Medición del tamaño aparente.
- Estimación relativa de proximidad.
- Selección y seguimiento del objetivo.
- Detección de marcadores ArUco.
- Identificación de estaciones de clasificación.
- Calibración de la región de agarre.
- Visualización de los resultados del procesamiento.

Estaciones previstas:

| Marcador | Destino |
|---|---|
| ArUco ID 0 | Cubos |
| ArUco ID 1 | Cilindros |
| ArUco ID 2 | Prismas triangulares |

Diccionario previsto: `DICT_4X4_50`.

### Fase 03.4 — Herramientas para construcción del dataset

Objetivos:

- Captura individual.
- Captura por ráfagas.
- Etiquetado de figuras.
- Etiquetado de colores.
- Registro de sesiones de captura.
- Almacenamiento de metadatos.
- Previsualización de imágenes.
- Control de calidad.
- Recortes de regiones de interés.
- Prevención de duplicados.
- Separación posterior del dataset en entrenamiento, validación y prueba, evitando fuga de información entre sesiones.

Las imágenes utilizadas para entrenar la CNN deberán provenir principalmente de la cámara real del robot.

La planificación inicial contempla aproximadamente 450 imágenes originales balanceadas entre cubos, cilindros y prismas triangulares. La cantidad definitiva deberá ajustarse según los resultados obtenidos.

## 7. Auditoría de seguridad antes de publicar

Esta sección es obligatoria y debe completarse antes de realizar cualquier push.

Analiza:

- Archivos rastreados por Git.
- Archivos preparados en staging.
- Archivos pendientes de seguimiento.
- Historial de commits.
- Ramas.
- Etiquetas.
- Objetos históricos alcanzables desde las referencias que se pretenden publicar.
- Configuraciones.
- Firmware.
- Documentación.
- Registros.
- Evidencias.
- Archivos comprimidos que se pretendan publicar.

Busca información sensible, incluyendo:

- Contraseñas Wi-Fi reales.
- Contraseñas de redes de diagnóstico.
- API KEY del robot.
- Contraseña OTA.
- Tokens.
- Cabeceras de autenticación.
- Credenciales de GitHub.
- Archivos de configuración privados.
- Archivos `.env`.
- Claves de acceso incluidas directamente en el código.
- Capturas de pantalla donde puedan observarse credenciales.

Utiliza una herramienta de detección de secretos, como Gitleaks, si está disponible y puede utilizarse de forma segura.

Complementa la detección automatizada con una revisión específica de los archivos del proyecto que puedan contener credenciales del robot, ya que estas podrían no coincidir con los patrones de detección genéricos.

No imprimas los valores de los secretos encontrados.

Los informes únicamente deberán identificar:

- Archivo afectado.
- Tipo de información sensible.
- Ubicación aproximada.
- Estado de resolución.

### Tratamiento del firmware

El firmware publicado debe conservar su funcionalidad y el contrato API 1.

Las credenciales reales deberán quedar excluidas del repositorio.

Utiliza, si resulta necesario, una configuración local ignorada por Git y una plantilla pública con valores de ejemplo.

Conserva una copia local de la configuración funcional existente.

No pierdas las credenciales necesarias para seguir utilizando el robot.

No recompiles ni cargues el firmware en el dispositivo físico como parte de esta tarea.

### Tratamiento del historial

Si detectas credenciales reales en commits históricos que serían publicados:

1. Detén la publicación.
2. Conserva el proyecto local.
3. Identifica las referencias afectadas sin mostrar valores sensibles.
4. Propón un procedimiento seguro de saneamiento del historial.
5. Informa si es necesario rotar las credenciales afectadas.
6. Solicita autorización antes de ejecutar modificaciones destructivas del historial.

Eliminar un secreto del archivo actual no es suficiente si permanece en commits anteriores.

No realices el push mientras exista información sensible en el historial que se pretende publicar.

## 8. Revisión del archivo .gitignore

Revisa y mejora el archivo `.gitignore` existente según las rutas reales del proyecto.

Excluye, cuando corresponda:

- `.venv/`
- `.runtime/`
- `__pycache__/`
- `*.pyc`
- `.pytest_cache/`
- Archivos temporales.
- Configuraciones locales con credenciales.
- `.env` y variantes privadas.
- Archivos locales de secretos del firmware.
- Registros de ejecución que contengan información sensible.
- Cachés.
- Archivos compilados.
- Archivos comprimidos de respaldo innecesarios.
- Datasets sin procesar de gran tamaño.
- Modelos pesados que no deban versionarse directamente.
- Evidencias privadas innecesarias.
- Archivos generados por el entorno de desarrollo que no sean indispensables.

Conserva los archivos de ejemplo necesarios para reproducir el proyecto.

Ten presente que `.gitignore` no excluye automáticamente archivos que ya se encuentran rastreados por Git.

Revisa el índice y el historial por separado.

No ignores carpetas completas que contengan código fuente indispensable.

No elimines archivos locales únicamente porque deban quedar excluidos del repositorio.

## 9. Organización del repositorio

Conserva la arquitectura existente y verifica que se incluyan los archivos necesarios para comprender y reproducir el proyecto.

Como referencia, el repositorio debería contener los siguientes componentes, adaptados a las rutas reales existentes:

```text
RobotInteligente4WD/
├── main.py
├── app/
├── ui/
├── hardware/
├── control/
├── ai/
├── dataset/
├── training/
├── models/
├── calibration/
├── firmware/
├── docs/
├── tests/
├── evidencias/
├── config.example.json
├── requirements.txt
├── requirements-lock.txt
├── INSTALAR.bat
├── INICIAR_APLICACION.bat
├── ESTADO_PROYECTO_ROBOT_INTELIGENTE.md
├── README.md
└── .gitignore
```

Esta estructura es orientativa.

No crees directorios vacíos, archivos duplicados o módulos ficticios únicamente para hacer coincidir la estructura.

Si un componente se encuentra organizado de otra manera y funciona correctamente, consérvalo.

Verifica que el código fuente esté completo y que no dependa innecesariamente de rutas absolutas específicas de la computadora del propietario.

Los datasets, modelos y evidencias pesadas podrán mantenerse localmente o gestionarse posteriormente mediante mecanismos apropiados.

## 10. Actualización del README.md

Revisa y actualiza el README principal.

Debe contener:

- Nombre del proyecto.
- Descripción general.
- Objetivo académico.
- Objetivo funcional.
- Arquitectura del sistema.
- Componentes físicos.
- Tecnologías utilizadas.
- Distribución de responsabilidades entre Python, ESP32 principal y ESP32-CAM.
- Estructura del proyecto.
- Requisitos de instalación.
- Procedimiento de inicio.
- Configuración de ejemplo.
- Explicación de los cuatro modos de la aplicación.
- Funcionamiento del modo de simulación.
- Estado actual del desarrollo.
- Instrucciones para ejecutar pruebas automatizadas.
- Advertencias de seguridad.
- Enlace relativo a la bitácora.
- Enlace relativo a la documentación técnica disponible.

El README debe aclarar que la autonomía completa todavía no está implementada ni validada.

No incluyas credenciales reales.

## 11. Preparación de GitHub

El repositorio remoto ya existe:

`https://github.com/nata23-dev/RobotInteligente4WD.git`

No crees otro repositorio.

### 11.1. Verificación de herramientas

Comprueba:

```powershell
git --version
gh --version
gh auth status
```

Si GitHub CLI no está instalado, utiliza Git y los mecanismos de autenticación disponibles, o informa al operador de los pasos necesarios.

Si no existe una sesión autenticada, utiliza el procedimiento oficial de autenticación de GitHub.

No solicites al operador pegar tokens, contraseñas o credenciales sensibles dentro del chat.

Comprueba que la cuenta autenticada tenga permiso de escritura sobre el repositorio indicado.

### 11.2. Verificación del repositorio existente

Consulta sus metadatos mediante GitHub CLI, si está disponible:

```powershell
gh repo view nata23-dev/RobotInteligente4WD --json nameWithOwner,visibility,url,defaultBranchRef
```

Comprueba:

- Que el repositorio existe.
- Que pertenece a `nata23-dev`.
- Que su nombre es `RobotInteligente4WD`.
- Que su visibilidad es `PRIVATE`.
- Cuál es su rama principal.
- Si contiene commits iniciales.

Si la visibilidad no es privada, detén la publicación e informa al propietario.

No cambies la visibilidad del repositorio automáticamente.

### 11.3. Configuración del remoto

Revisa:

```powershell
git remote -v
```

Si `origin` no existe, configúralo:

```powershell
git remote add origin https://github.com/nata23-dev/RobotInteligente4WD.git
```

Si `origin` ya apunta al repositorio correcto, consérvalo.

Si apunta a otro repositorio, registra esa situación antes de modificarlo. Preserva la referencia anterior mediante un remoto con otro nombre cuando sea pertinente.

Comprueba la configuración final.

### 11.4. Inspección del contenido remoto

Consulta las referencias remotas:

```powershell
git ls-remote --heads origin
```

Si existen ramas remotas, realiza una consulta mediante:

```powershell
git fetch origin
```

Determina si el repositorio remoto:

- Está completamente vacío.
- Contiene un README inicial.
- Contiene un `.gitignore` inicial.
- Contiene una licencia.
- Contiene otros archivos o commits.

Si está vacío, prepara la publicación de la rama estable local.

Si contiene archivos iniciales, analiza las diferencias y realiza una integración segura que preserve ambos historiales y contenidos pertinentes.

Si existen cambios remotos importantes, conflictos o historiales divergentes que no puedan integrarse de forma segura, detén la publicación e informa del problema.

No utilices force push para resolver conflictos.

No elimines archivos ni commits remotos de manera automática.

## 12. Consolidación de la versión local

Después de actualizar la documentación, proteger las credenciales y revisar la estructura:

1. Revisa las diferencias de todos los archivos modificados.
2. Comprueba que no se introdujeron cambios funcionales innecesarios.
3. Ejecuta nuevamente las pruebas automatizadas.
4. Comprueba la integridad de los scripts de instalación e inicio.
5. Verifica el funcionamiento básico de la interfaz mediante simulación.
6. Comprueba que las funciones de seguridad existentes permanecen intactas.
7. Revisa los archivos que serán agregados a Git.
8. Realiza una última auditoría de secretos sobre el contenido preparado para el commit.

Crea un commit de consolidación si existen cambios pertinentes.

Mensaje sugerido:

`chore: consolidar fase 02 y preparar repositorio seguro`

Conserva el historial existente.

No generes commits vacíos o artificiales.

Si existen ramas adicionales correspondientes al rediseño visual u otros avances, identifica cuál contiene la versión funcional más reciente.

Determina la estrategia de publicación según el estado real del proyecto.

No publiques ramas experimentales innecesarias.

La rama principal deberá representar la versión estable más completa disponible.

## 13. Publicación en el repositorio existente

Realiza la publicación únicamente cuando se cumplan todas estas condiciones:

- Repositorio remoto correcto.
- Visibilidad privada confirmada.
- Autenticación válida.
- Permisos de escritura confirmados.
- Auditoría de secretos satisfactoria.
- Historial que será publicado libre de credenciales conocidas.
- Archivos privados correctamente excluidos.
- Estado de las pruebas documentado.
- Historial local y remoto compatibles.
- Ausencia de problemas críticos introducidos durante esta consolidación.

Publica la rama estable mediante `git push`, configurando el upstream correspondiente.

Si la rama estable local es `main` y el repositorio remoto es compatible:

```powershell
git push -u origin main
```

Adapta el comando a la rama real si corresponde.

No utilices:

```powershell
git push --force
git push --force-with-lease
git push --mirror
```

No publiques indiscriminadamente todas las ramas o etiquetas.

Las referencias adicionales deberán publicarse únicamente si son necesarias y han superado la auditoría de seguridad.

## 14. Verificación posterior a la publicación

Después del push, comprueba:

- URL del repositorio.
- Propietario.
- Visibilidad privada.
- Rama principal.
- Ramas efectivamente publicadas.
- Hash del último commit local.
- Hash del último commit remoto.
- Coincidencia entre los hashes correspondientes.
- Estado de Git.
- Estado del upstream.
- Presencia del código fuente.
- Presencia del README.
- Presencia de la bitácora.
- Presencia de las pruebas.
- Presencia de la documentación.
- Presencia de las configuraciones de ejemplo.
- Ausencia de archivos privados publicados.
- Ausencia de entornos virtuales publicados.
- Ausencia de credenciales conocidas en las referencias publicadas.

Consulta nuevamente GitHub mediante GitHub CLI para comprobar que los archivos realmente estén disponibles en el remoto.

No consideres la publicación completada únicamente porque el comando push terminó sin errores.

## 15. Preparación para revisión desde ChatGPT

El propósito de publicar el proyecto es permitir que ChatGPT pueda consultar directamente el código.

Asegúrate de que el repositorio remoto contenga la información necesaria para que una revisión externa pueda comprender:

- Qué se ha construido.
- Cómo funciona la aplicación.
- Cómo está organizada.
- Qué módulos existen.
- Qué módulos todavía no están implementados.
- Qué pruebas se han realizado.
- Qué pruebas físicas continúan pendientes.
- Cuáles son los problemas conocidos.
- Cuáles son las decisiones de arquitectura.
- Qué se desarrollará en las siguientes fases.

Indica al operador que deberá autorizar el acceso al repositorio privado desde la integración de GitHub de ChatGPT si todavía no lo ha hecho.

No intentes modificar automáticamente los permisos de aplicaciones externas ni conceder acceso a terceros.

## 16. Informe final obligatorio

Al terminar, proporciona un informe completo, ordenado y verificable.

Incluye:

### A. Estado del repositorio

- URL.
- Propietario.
- Visibilidad.
- Rama principal.
- Ramas publicadas.
- Hash del último commit.
- Mensaje del último commit.
- Estado de sincronización local/remoto.

### B. Estado del proyecto

- Fase 01.
- Fase 01.1.
- Fase 02.
- Fase 02.1.
- Componentes implementados.
- Componentes pendientes.

### C. Pruebas

- Total ejecutado.
- Total aprobado.
- Total fallido.
- Total omitido.
- Tiempo de ejecución.
- Errores encontrados.
- Resultados de regresión.

### D. Seguridad

- Herramientas de auditoría utilizadas.
- Alcance de la auditoría.
- Resultado de detección de secretos.
- Archivos privados excluidos.
- Estado del historial.
- Confirmación de publicación privada, únicamente si se verificó.
- Limitaciones de la auditoría.

### E. Cambios realizados

- Archivos creados.
- Archivos modificados.
- Cambios de configuración.
- Cambios en documentación.
- Actualizaciones de la bitácora.
- Cambios en `.gitignore`.
- Justificación de cualquier modificación adicional.

### F. Problemas pendientes

- Probable descarga de baterías.
- Diagnóstico de alimentación eléctrica.
- Movimiento inesperado de una rueda durante el encendido.
- Confirmación de sentidos de giro.
- Validación de parada física.
- Calibración de desplazamientos.
- Calibración del brazo.
- Pruebas de agarre.
- Pruebas de transporte.
- Calidad de imagen.
- Orientación de la cámara.
- Rediseño del modo Automático.
- Procesamiento de imágenes.
- Dataset.
- CNN.
- Lógica difusa.
- Heurística.
- Integración autónoma.

### G. Siguiente paso recomendado

Indica si el proyecto está preparado para comenzar la Fase 03.

Proporciona el enlace directo al repositorio y al commit publicado para que ChatGPT pueda revisar la implementación.

Si existe algún impedimento para completar la publicación, explica exactamente cuál es y qué debe hacer el operador para resolverlo.

## 17. Criterios de finalización

La Fase 02.1 se considerará completada cuando:

- Se haya preservado todo el trabajo existente.
- Se hayan ejecutado las pruebas automatizadas.
- La documentación esté actualizada.
- La bitácora refleje los avances físicos reales.
- Los problemas pendientes estén correctamente identificados.
- Las credenciales estén protegidas.
- El repositorio privado existente contenga el código fuente correspondiente.
- El commit local y remoto coincidan.
- El proyecto esté preparado para una revisión externa.
- No se haya modificado el firmware instalado.
- No se haya accionado el hardware físico.
- No se haya comenzado prematuramente la Fase 03.

Ejecuta toda la Fase 02.1 ahora.

No te limites a describir cómo realizarla.

No inventes verificaciones.

No avances a la Fase 03 hasta recibir nuevas instrucciones.