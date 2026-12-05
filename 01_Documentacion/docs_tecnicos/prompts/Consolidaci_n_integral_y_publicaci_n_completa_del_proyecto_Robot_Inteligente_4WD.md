# Consolidación integral y publicación completa del proyecto Robot Inteligente 4WD

## 1. Objetivo

Quiero consolidar y publicar en GitHub todos los materiales necesarios para continuar el proyecto Robot Inteligente 4WD desde cualquier computadora.

GitHub será la fuente central del proyecto para todos los integrantes del equipo y agentes de inteligencia artificial.

Cualquier integrante deberá poder clonar el repositorio, instalar las dependencias y disponer del código, dataset, calibraciones, documentación, evidencias y avances existentes.

Anteriormente se excluyeron numerosos archivos mediante `.gitignore`. Quiero modificar esa política para compartir todos los materiales relevantes del proyecto escolar.

## 2. Contexto

Directorio principal:

`C:\RobotInteligente4WD`

Repositorio oficial:

https://github.com/nata23-dev/RobotInteligente4WD

Rama de desarrollo vigente conocida:

`feat/fase-03-vision`

Último commit publicado conocido:

`d32efa3be24721df3cd68014c6e320122dd9d2e9`

Rama estable conocida:

`main` — `4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43`

Fase conocida: 03.4-R.

Consulta el estado real antes de actuar. Si existen avances posteriores, consérvalos.

## 3. Restricciones

Esta tarea es exclusivamente de consolidación, respaldo, portabilidad y publicación.

No debes:

- Reconstruir la aplicación.
- Cambiar su funcionamiento.
- Modificar el firmware instalado.
- Accionar motores o servomotores.
- Conectarte físicamente al robot.
- Entrenar todavía la CNN.
- Implementar lógica difusa o heurística.
- Eliminar fotografías.
- Modificar destructivamente el dataset.
- Corregir automáticamente las etiquetas.
- Eliminar pruebas existentes.
- Descartar cambios locales.
- Utilizar force push.
- Reescribir el historial.

Conserva todas las funcionalidades actuales.

## 4. Auditoría completa del equipo anterior

Inspecciona el directorio principal y determina qué información existe localmente pero no está publicada.

Ejecuta y analiza:

- `git status`
- `git status --ignored`
- `git branch -avv`
- `git worktree list`
- `git stash list`
- `git remote -v`
- `git log --all --oneline --decorate`
- Diferencias entre ramas locales y remotas.

Identifica archivos modificados, no rastreados, ignorados, commits sin publicar, ramas locales, worktrees, stashes, documentación, dataset, calibraciones, evidencias, firmware, herramientas, respaldos, prompts y configuraciones.

No te limites a examinar los archivos rastreados por Git.

Si existen ramas o worktrees correspondientes a M0, M1 u otros módulos, conserva su trabajo y publícalos en sus respectivas ramas cuando sea seguro. No mezcles implementaciones incompletas.

## 5. Respaldo previo obligatorio

Antes de realizar cambios:

- Crea un respaldo local del estado actual.
- Incluye los archivos ignorados importantes.
- Conserva las modificaciones sin commit.
- Preserva los originales del dataset y sus metadatos.
- Identifica posibles datasets almacenados fuera del directorio principal.
- Calcula hashes SHA-256 de los archivos importantes.
- Comprueba la integridad del respaldo.
- No sobrescribas respaldos anteriores.

Si existen transacciones pendientes del dataset, identifícalas y preserva su contenido. No ejecutes recuperaciones ni alteres los datos durante la auditoría.

## 6. Publicación completa del dataset

El dataset real deberá quedar disponible para todos los integrantes.

Identifica su ubicación efectiva mediante `dataset_dir` en la configuración local.

Incluye:

- Fotografías originales.
- Fotografías positivas y negativas.
- Todas las figuras y colores disponibles.
- Sesiones de captura.
- Recortes.
- Imágenes normalizadas.
- Derivados.
- Manifiestos CSV.
- Metadatos JSON y JSONL.
- Etiquetas.
- Registros de revisión.
- Información de calidad.
- Contexto de captura.
- Historial de normalización.
- Divisiones existentes de entrenamiento, validación y prueba.

Actualmente existen aproximadamente 100 fotografías capturadas, aunque la cantidad exacta deberá comprobarse.

Algunas fotografías pueden tener etiquetas incorrectas, principalmente cilindros guardados como cubos. También existen fotografías con iluminación deficiente.

No corrijas todavía las etiquetas, no elimines imágenes y no descartes fotografías por calidad. Estas actividades se realizarán posteriormente durante la preparación formal del dataset.

Preserva íntegramente la información existente.

Nuestra estrategia futura será entrenar una primera CNN utilizando las tres figuras rojas, y posteriormente incorporar las figuras azules y verdes. La ausencia de estas fotografías no constituye un error de esta consolidación.

Comprueba que todas las rutas de los manifiestos puedan funcionar desde otra computadora. Si contienen rutas absolutas dependientes del equipo anterior, prepara una estrategia portable sin alterar silenciosamente los registros originales.

Si el dataset está fuera del repositorio, cópialo de forma verificable a una estructura portable.

Genera un inventario con cantidades, tamaños y hashes antes y después de la publicación.

## 7. Calibraciones y configuraciones compartidas

Publica toda la información técnica necesaria para reproducir el funcionamiento del robot:

- Patrones de movimiento.
- Pines.
- Direcciones de las ruedas.
- Límites de pulsos.
- Límites angulares.
- Ángulos de apertura y cierre.
- Configuración de cámara.
- Orientación efectiva.
- Ajustes digitales.
- Perfiles HSV.
- Intervalos de colores.
- Filtros.
- ROI de búsqueda.
- ROI de agarre.
- Parámetros de seguimiento.
- Configuración de comunicaciones.
- Timeout efectivo.
- Heartbeat.
- Mediciones físicas.
- Archivos CSV de calibración.
- Preferencias de interfaz relevantes.

Examina:

- `config.local.json`
- `vision_profiles.local.json`
- `ui.local.json`
- `calibration/`

Preserva los valores efectivos de configuración utilizados en el equipo anterior.

Crea configuraciones compartidas, portables y completas, sin incluir credenciales reales.

La clave API y las contraseñas Wi-Fi deberán poder introducirse mediante el mecanismo existente de configuración.

No publiques tokens de GitHub, contraseñas personales, claves SSH ni secretos de acceso.

El repositorio deberá incluir instrucciones sencillas para reproducir la configuración real sin tener que recalibrar todo desde cero.

No habilites automáticamente el hardware real al iniciar una instalación nueva.

## 8. Firmware y electrónica

Revisa todos los archivos relacionados con el hardware:

- Firmware del ESP32 principal.
- Firmware de ESP32-CAM, si está disponible.
- Archivos `.ino`.
- Versiones anteriores relevantes.
- Diagramas de conexiones.
- Tablas de pines.
- Esquemáticos.
- Documentación electrónica.
- Materiales originales del fabricante.
- Manuales.
- Fotografías del montaje.
- Referencias técnicas.

Incluye las versiones relevantes que estén disponibles localmente y cuya redistribución esté permitida.

Organízalas diferenciando claramente firmware vigente, histórico, código del fabricante y versiones experimentales.

No presentes una versión recuperada como el firmware actualmente instalado si no existe evidencia suficiente.

Conserva las fuentes sin credenciales y no cargues ningún firmware al robot.

## 9. Evidencias y resultados

Publica todos los materiales relevantes para la entrega académica:

- Capturas de pantalla.
- Fotografías del montaje.
- Pruebas físicas.
- Resultados de comunicación.
- Mediciones de latencia.
- Informes de validación.
- Resultados de pruebas automatizadas.
- Validaciones de interfaz.
- Gráficas.
- Registros de errores relevantes.
- Pruebas sintéticas.
- Evidencias de simulación.
- Documentos PDF.
- Diagramas.
- Marcadores ArUco.
- Recursos visuales.

Revisa `evidencias/`, `logs/`, `referencias_locales/` y demás ubicaciones relevantes.

No confundir evidencias físicas con fixtures o simulaciones.

Excluye o sanea información personal y credenciales que pudieran aparecer accidentalmente en capturas o registros.

## 10. Documentación y continuidad entre agentes

Publica toda la documentación importante disponible localmente.

Incluye README, bitácora maestra, arquitectura, contrato API, planes de desarrollo, informes de fases, guías de instalación, calibración, dataset, pruebas físicas, planificaciones de inteligencia artificial, prompts e informes de revisión.

Busca especialmente:

- `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`
- `PLAN_TECNICO_INTEGRADO_FASES_04_09.md`
- `PROMPT_M0_INVENTARIO_DATASET.md`
- `PROMPT_M1_CONTRATOS.md`

Conserva la versión más reciente de cada documento.

Si alguno solamente existe en el contexto de Claude o ChatGPT y no está disponible localmente, regístralo como pendiente de incorporación. No inventes su contenido.

No implementes todavía los módulos de estos documentos.

## 11. Revisión de `.gitignore`

Modifica `.gitignore` para permitir versionar los materiales relevantes.

Deja de excluir indiscriminadamente:

- Dataset real.
- Recortes y derivados.
- Metadatos.
- Calibraciones.
- Evidencias.
- Documentación.
- Modelos entrenados futuros.
- Recursos gráficos.
- Firmware relevante.
- Informes y archivos académicos.

Mantén excluidos:

- `.venv/`
- `.venv-train/`
- `.runtime/`
- `__pycache__/`
- Cachés.
- Archivos temporales.
- Dependencias instaladas.
- Binarios de compilación reproducibles.
- Credenciales reales.
- Tokens.
- Contraseñas.
- Claves privadas.
- Configuraciones con secretos.
- Respaldos redundantes de gran tamaño que no aporten información adicional.

No uses `git add -f .` indiscriminadamente.

Revisa individualmente los materiales que se incorporarán.

Actualiza los auditores existentes para reflejar la nueva política de publicación, conservando la detección de credenciales y secretos.

El objetivo es compartir todos los materiales útiles, no excluir información académica o técnica innecesariamente.

## 12. Archivos grandes y Git LFS

Calcula el tamaño total del repositorio y de los nuevos materiales.

Identifica archivos individuales grandes, videos, modelos entrenados, respaldos comprimidos, fotografías y archivos binarios.

Consulta los límites vigentes de GitHub antes de publicar.

Si es necesario, configura Git LFS para los archivos que realmente lo requieran, comprobando las cuotas disponibles.

No conviertas indiscriminadamente todo el dataset a LFS.

Si utilizas LFS:

- Publica los objetos reales, no solamente los punteros.
- Verifica la descarga de los objetos.
- Incluye los comandos correspondientes en el README.
- Comprueba que un integrante nuevo pueda recuperar los archivos.

No descartes materiales importantes por su tamaño sin informarlo.

Si algún archivo no puede publicarse mediante Git o LFS, conserva una copia verificada y documenta el procedimiento alternativo de distribución.

## 13. Portabilidad entre computadoras

El proyecto debe poder instalarse en otra computadora Windows sin depender de rutas, usuarios o instalaciones privadas del equipo anterior.

Revisa rutas absolutas, dependencias, configuración de Python, scripts BAT, instalador, directorios de datos, recursos, referencias a documentos, carga de imágenes y acceso a metadatos.

Mantén Python 3.12 x64 y las dependencias actualmente verificadas.

No instales TensorFlow en el entorno principal durante esta tarea.

Conserva:

- `INSTALAR.bat`
- `INICIAR_APLICACION.bat`
- `requirements.txt`
- `requirements-lock.txt`

Documenta los pasos mínimos para que otro integrante pueda:

1. Clonar el repositorio.
2. Descargar archivos LFS si corresponde.
3. Instalar las dependencias.
4. Abrir la aplicación.
5. Acceder al dataset completo.
6. Consultar las calibraciones.
7. Ejecutar las pruebas.
8. Configurar localmente el acceso al robot.

No copies entornos virtuales entre computadoras.

## 14. Validación integral

Antes de publicar:

- Ejecuta las pruebas existentes.
- Conserva las 184 pruebas de referencia y cualquier prueba posterior.
- Ejecuta `scripts/check_software.py`.
- Ejecuta `compileall`.
- Ejecuta `pip check`.
- Comprueba el inicio de la aplicación en simulación.
- Comprueba la integridad del dataset.
- Comprueba los hashes de originales y derivados.
- Comprueba los enlaces entre documentos.
- Revisa los archivos preparados para commit.
- Ejecuta Gitleaks y los auditores de secretos.
- Comprueba que no se han incorporado credenciales.

No ocultes fallos ni modifiques las pruebas para conseguir resultados satisfactorios.

No accedas al robot físico.

## 15. Publicación en GitHub

Publica la consolidación en la rama de desarrollo vigente:

`feat/fase-03-vision`

Utiliza un commit independiente con un mensaje descriptivo:

`chore: consolidar dataset evidencias y recursos para trabajo colaborativo`

Publica también las ramas locales relevantes que contengan avances seguros y que todavía no estén disponibles remotamente.

No realices force push.

No reescribas commits anteriores.

Conserva `main` sin cambios durante esta tarea para evitar integrar avances incompletos.

Verifica el SHA local, SHA remoto, estado del push, rama publicada, integridad de objetos, disponibilidad de archivos y disponibilidad de objetos LFS si corresponde.

La publicación no se considera completada únicamente porque Git informe que el push fue exitoso.

## 16. Prueba mediante clonación limpia

Después de publicar, realiza una clonación nueva en un directorio temporal independiente.

Por ejemplo:

`C:\RobotInteligente4WD_Verificacion`

Desde esa clonación:

- Comprueba que está disponible el dataset.
- Comprueba las cantidades de fotografías.
- Comprueba los metadatos.
- Comprueba los derivados.
- Comprueba las calibraciones.
- Comprueba las evidencias.
- Comprueba los documentos.
- Comprueba los archivos de firmware.
- Comprueba los objetos LFS.
- Instala las dependencias.
- Ejecuta las pruebas.
- Inicia la aplicación en simulación.
- Comprueba que se pueden cargar y consultar las muestras del dataset sin modificar los originales.

Compara los hashes con el inventario original.

Esta prueba debe demostrar que otro integrante puede descargar el repositorio y continuar trabajando sin depender de los archivos privados de la laptop anterior.

## 17. Documentación final de instalación

Actualiza el README para convertirlo en una guía sencilla y completa para nuevos integrantes.

Incluye:

- Objetivo del proyecto.
- Estado actual.
- Requisitos.
- Instalación.
- Comandos de Git.
- Ejecución.
- Configuración.
- Dataset.
- Arquitectura.
- Pruebas.
- Organización de ramas.
- Procedimiento de colaboración.
- Ubicación de evidencias.
- Documentación.
- Limitaciones conocidas.

Actualiza también `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md` con la información comprobada durante esta consolidación, preservando el historial.

## 18. Informe final obligatorio

Al terminar, entrega un informe que incluya:

1. Estado inicial del repositorio.
2. Archivos locales importantes encontrados.
3. Documentos recuperados.
4. Cambios locales preservados.
5. Ramas publicadas.
6. Cantidad de fotografías originales.
7. Cantidad de derivados.
8. Distribución del dataset por clase y color.
9. Tamaño total del dataset.
10. Cantidad de archivos incorporados.
11. Tamaño final del repositorio.
12. Uso de Git LFS, si corresponde.
13. Resultados de las pruebas.
14. Verificación de integridad.
15. Resultado de la clonación limpia.
16. Archivos que permanecen excluidos y motivo.
17. Documentos pendientes de incorporar.
18. Commit final.
19. URL del repositorio y rama.
20. Comandos exactos para instalar y continuar el proyecto desde otra computadora.

No inventes resultados ni declares completada una comprobación que no hayas realizado.

## 19. Criterio de aceptación final

La tarea se considera completada cuando cualquier integrante del equipo puede descargar el repositorio y recuperar todos los materiales necesarios para continuar el proyecto, incluyendo código, fotografías, metadatos, calibraciones, evidencias, documentación y recursos.

Únicamente deberán instalarse las dependencias reproducibles e introducirse las credenciales locales necesarias.

No elimines la carpeta original ni los respaldos.

Ejecuta la tarea completa, realiza las comprobaciones, publica los cambios y entrega el informe final.

No comiences todavía la implementación de M0, M1 ni los demás módulos. Primero necesitamos establecer una base común, completa y reproducible para todos los dispositivos.