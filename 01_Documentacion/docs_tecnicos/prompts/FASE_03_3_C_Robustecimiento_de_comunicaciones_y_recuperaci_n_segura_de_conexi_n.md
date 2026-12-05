# FASE 03.3-C — Robustecimiento de comunicaciones y recuperación segura de conexión

Trabaja sobre el proyecto existente:

- Directorio: `C:\RobotInteligente4WD`
- Repositorio: `https://github.com/nata23-dev/RobotInteligente4WD`
- Rama de trabajo: `feat/fase-03-vision`
- Último commit revisado: `a69eb0334620dae3f18cf0e9fbee0610b2de2960`
- Regresión anterior: 115/115 pruebas satisfactorias.

Comprueba si existen avances posteriores legítimos antes de comenzar.

## 1. Contexto del problema

Durante las pruebas físicas del 25 de noviembre de 2026 se identificó un comportamiento recurrente: la aplicación consigue conectarse al ESP32 principal, permanece conectada aproximadamente 20 segundos y posteriormente pierde la comunicación.

El ESP32 puede volver a responder inmediatamente después del fallo, pero la aplicación permanece desconectada hasta que el operador verifica manualmente la conexión.

El problema ocurre:

- Con video activo.
- Con video detenido.
- A través de la red ESP32-CAM-CARRO.
- Mediante la conexión directa Robot4WD_Diagnostico.
- Con las baterías recién cargadas.

La causa física de la inestabilidad inalámbrica todavía no está confirmada.

## 2. Evidencias obtenidas por el operador

### Conexión mediante ESP32-CAM

Dirección del ESP32 principal: `192.168.4.2`.

Primera prueba ICMP:

- 20 solicitudes.
- 20 respuestas correctas.
- Media: 42 ms.
- Máximo: 134 ms.

Segunda prueba ICMP:

- 20 solicitudes.
- 17 respuestas válidas del ESP32.
- 3 mensajes de destino inaccesible.
- Máximo: 366 ms.

API health:

- 15/15 respuestas satisfactorias.
- Máximo observado: aproximadamente 297 ms.

API state con timeout de 0.30 s:

- 20/20 satisfactorias.
- Máximo: 453 ms.

API state con timeout de 1.0 s, exclusivamente diagnóstico:

- 20/20 satisfactorias.
- Máximo: 937 ms.

### Conexión directa

Red: Robot4WD_Diagnostico.

Dirección: `192.168.10.1`.

Ping:

- 29/30 respuestas.
- Media: 42 ms.
- Máximo: 151 ms.

Primera prueba HTTP:

- 30/30 respuestas.
- Máximo: 157 ms.

Prueba prolongada de 200 consultas autenticadas a /api/state:

- Timeout: 0.30 s.
- 197 respuestas satisfactorias.
- 3 errores communication_lost.
- Tasa de éxito: 98.5 %.
- p50: 94 ms.
- p95: 312 ms.
- Mayor latencia satisfactoria: 422 ms.
- Errores en consultas 1, 44 y 73.
- Las consultas inmediatamente posteriores fueron satisfactorias.

Estas mediciones fueron realizadas por el operador sobre hardware real. No afirmar que fueron reproducidas durante esta sesión de desarrollo.

## 3. Hallazgo de la revisión externa

Revisa especialmente:

- `hardware/bridge.py`
- `control/command_dispatcher.py`
- `control/safety.py`
- `control/controller.py`
- `app/application.py`
- `ui/main_window.py`
- `app/config.py`

El despachador consulta periódicamente el estado remoto mientras safety.connected permanece verdadero.

Cuando ocurre un APIError de comunicación, invalida la conexión y solicita STOP.

Posteriormente, al quedar safety.connected en falso, deja de ejecutar las consultas periódicas.

No existe una recuperación automática suficiente para restablecer la supervisión desarmada.

Verifica este diagnóstico contra la implementación actual antes de corregirlo.

## 4. Objetivo

Implementar una recuperación robusta de comunicación que permita tolerar interrupciones transitorias de red sin perder permanentemente la supervisión del robot.

No confundir tolerancia a fallos de red con tolerancia a fallos durante movimientos.

Ante un fallo de comunicación durante una sesión armada, debe mantenerse el comportamiento conservador de parada e invalidación inmediata.

## 5. Estados de comunicación

Implementa estados explícitos y coherentes, equivalentes a:

- Sin verificar.
- Conectando.
- Conectado.
- Conexión inestable.
- Comunicación perdida.
- Reconectando.
- Conexión recuperada.
- Estado remoto desconocido.

Mantén separados:

- Disponibilidad de comunicación.
- Frescura del estado remoto.
- Autorización local de movimiento.
- Estado de armado remoto.
- Confirmación lógica de STOP.

Una conexión recuperada no implica que el robot esté autorizado para moverse.

No presentar estados desconocidos como confirmados.

## 6. Reconexión automática segura

Implementa recuperación automática mediante consultas de lectura a health y state.

Requisitos:

- Reintentos espaciados y acotados.
- Evitar saturación del servidor HTTP.
- Evitar trabajadores duplicados.
- No crear colas crecientes.
- Cancelar reintentos durante cierre o reconfiguración.
- Validar autenticación y versión API.
- Obtener un estado remoto reciente.
- Invalidar respuestas pertenecientes a generaciones anteriores.

Como perfil inicial, evaluar intervalos de reconexión entre 0.5 y 3 segundos, utilizando espera progresiva.

Si la conexión se recupera:

- Mantener la sesión local invalidada.
- Descartar comandos anteriores.
- Confirmar que el firmware está desarmado y los actuadores en reposo lógico.
- Si el estado es incierto o el firmware sigue armado, solicitar STOP mediante el mecanismo prioritario existente y comprobar su resultado.
- Mantener bloqueado el armado mientras el estado remoto sea desconocido.
- Exigir armado explícito del operador.

No reintentar automáticamente comandos de movimiento, activación de servos ni armado.

No reproducir órdenes almacenadas.

## 7. Timeouts y seguridad

Analiza la conveniencia de separar:

- Timeout de diagnóstico y lectura durante recuperación desarmada.
- Timeout de control.
- Timeout de heartbeat.
- Timeout del transporte STOP.

Podrá evaluarse un timeout de lectura más amplio exclusivamente durante recuperación desarmada, sin bloquear los mecanismos de seguridad.

Conserva inicialmente:

- Timeout de control: 0.30 s, si es el valor guardado actualmente.
- Heartbeat: 0.25 s.
- Caducidad del firmware: 1200 ms.
- Límites de pulsos.
- Límites de servos.

No aumentar los tiempos de seguridad del firmware.

Los timeouts de conexión y lectura de Requests son independientes y no representan necesariamente un límite total de duración.

Comprueba que las consultas de telemetría no retrasen peligrosamente el heartbeat.

No introducir una segunda fuente independiente de autorización de movimiento.

Mantén el STOP prioritario con su transporte separado.

## 8. Captura de dataset

Conserva las protecciones de la revisión 03.1-R.

La captura real debe requerir estado remoto reciente, desarmado y en reposo.

No permitir capturas durante comunicación perdida o estado desconocido.

No tratar una respuesta muy lenta como evidencia reciente suficiente: considerar también la antigüedad desde el inicio de la solicitud.

Cancelar las ráfagas cuando se pierdan las condiciones de seguridad.

No relajar el límite de frescura existente para solucionar artificialmente las desconexiones.

## 9. Métricas y diagnóstico

Amplía el diagnóstico de comunicaciones para registrar:

- Peticiones satisfactorias.
- Peticiones fallidas.
- Errores consecutivos.
- Tiempo desde la última respuesta válida.
- Tiempo de respuesta p50.
- Tiempo de respuesta p95.
- Latencia máxima.
- Reconexiones.
- Duración de interrupciones.
- Motivo del último fallo.
- Estado de STOP.
- Estado remoto.

Diferencia errores de conexión, timeout de lectura, autenticación, protocolo y respuestas inválidas, sin revelar información sensible.

No registrar claves API ni cabeceras privadas.

Utiliza ventanas recientes de medición para que los errores históricos no representen incorrectamente la calidad actual.

## 10. Interfaz

Conserva la identidad visual actual.

Presenta estados comprensibles y compactos:

- Conectado.
- Conexión inestable.
- Reconectando.
- Conexión recuperada / desarmado.
- Sin comunicación.

La información técnica detallada debe permanecer en Diagnóstico.

Mantén disponible el video aunque falle la comunicación de control, siempre que los fotogramas continúen siendo frescos.

No presentar la conexión de cámara como evidencia de conexión del ESP32 principal.

Mantener STOP GLOBAL visible y accesible.

Evita notificaciones repetitivas que saturen el registro durante una interrupción.

## 11. Herramienta reproducible de diagnóstico

Crea un script de diagnóstico de red exclusivamente de lectura.

Debe permitir seleccionar:

- Dirección local del ESP32.
- Cantidad de consultas.
- Intervalo.
- Timeout.
- Endpoint health o state.

Debe generar:

- Resultados individuales.
- Resumen estadístico.
- CSV o JSON para evidencias.
- Conteo de errores.
- Tiempo de respuesta.
- Duración de interrupciones.

Debe cargar las credenciales desde la configuración privada existente sin mostrarlas.

No ejecutar este script contra hardware real durante la implementación.

## 12. Pruebas automatizadas

Conserva las 115 pruebas existentes.

Agrega regresiones para:

- Fallo aislado seguido de recuperación.
- Tres fallos no consecutivos en una secuencia prolongada.
- Fallos consecutivos.
- Desconexión prolongada.
- Recuperación automática desarmada.
- Firmware todavía armado después de reconectar.
- STOP no confirmado.
- Fallo durante una sesión armada.
- Invalidación de comandos pendientes.
- Prohibición de rearme automático.
- Prohibición de reenvío automático de movimientos.
- Respuestas atrasadas.
- Cambio de generación.
- Cambio de configuración durante reconexión.
- Cierre durante reconexión.
- Bloqueo de captura con estado desconocido.
- Conservación del funcionamiento independiente de la cámara.
- Ausencia de trabajadores duplicados.
- STOP durante una consulta de lectura lenta.
- Conservación de los límites de heartbeat.

Utiliza mocks, simulación y servidores HTTP locales controlados.

Reproduce mediante pruebas sintéticas un patrón equivalente a los tres errores observados en 200 peticiones.

No afirmes que estas pruebas sustituyen una validación física.

## 13. Restricciones

- No contactar al robot físico.
- No activar motores ni servos.
- No cargar firmware.
- No modificar pines.
- No modificar la arquitectura inalámbrica todavía.
- No cambiar el firmware de la ESP32-CAM.
- No reducir los mecanismos de seguridad.
- No habilitar autonomía.
- No modificar credenciales.
- No publicar archivos privados.
- No reconstruir la aplicación.
- No introducir cambios visuales ajenos a esta corrección.

La incidencia de una rueda que gira durante el encendido sigue pendiente y constituye una condición de seguridad independiente.

## 14. Validación y publicación

Ejecuta:

- `scripts/check_software.py`
- `scripts/validate_phase03.py`
- `compileall`
- `pip check`
- `INICIAR_APLICACION.bat --smoke-ui`

Conserva las pruebas anteriores sin debilitarlas.

Actualiza:

- README.md, si corresponde.
- ESTADO_PROYECTO_ROBOT_INTELIGENTE.md.
- Documentación de comunicaciones.
- Informe de validación.

Registra los resultados físicos comunicados por el operador y las limitaciones del diagnóstico.

Realiza un commit independiente:

`fix: implementar recuperacion segura de comunicaciones`

Ejecuta Gitleaks y el auditor de publicación.

Publica la rama de trabajo después de superar las validaciones.

No integrar en main.

No utilizar force push.

## 15. Informe final

Entrega:

- Diagnóstico confirmado mediante revisión de código.
- Solución implementada.
- Máquina de estados de comunicación.
- Política de reconexión.
- Tratamiento de timeouts.
- Garantías y limitaciones de seguridad.
- Archivos modificados.
- Pruebas anteriores y nuevas.
- Resultados de regresión.
- SHA final.
- URL del commit.
- Procedimiento para validar físicamente la recuperación.
- Problemas pendientes.

No avances a la siguiente fase hasta terminar esta corrección.