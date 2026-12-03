# Puerta posterior — pruebas físicas controladas

Fecha de preparación: 24/11/2026. **Todas las pruebas de esta lista están pendientes.** Ejecuta el operador, nunca el desarrollo automatizado. El software se validó con simulador y loopback; no demuestra resultados del robot real. No continuar a autonomía ni Fase 02 sin autorización.

**Actualización de consolidación del 24/11/2026:** el párrafo anterior describe el estado al preparar este plan. El operador reportó después firmware instalado, enlace HTTP/video, estados lógicos de armado/STOP y sentidos parciales de ruedas; se registran en la sección 16 de la bitácora. No cierran formalmente las pruebas de seguridad física. Antes de continuar, resolver la pérdida de alimentación/red y el giro inesperado desde energización. No ejecutar pruebas de movimiento en esta consolidación; la siguiente fase de implementación es la 03, todavía sin autorización.

## Preparación y registro

Ruedas suspendidas de forma estable, brazo y carga apoyados, zona despejada, operador con acceso al interruptor físico. Confirmar polaridad, baterías, capacidad de la fuente regulada de servos, tierra común y ausencia de realimentación entre USB y fuentes. Verificar especificaciones del montaje real: no aplicar batería 2S directamente a un servo que no la admita ni alimentarlo desde 3V3. Comprobar jumpers ENA/ENB; no hay control PWM de velocidad. No conectar/desconectar mecanismos energizados. Detener y cortar energía ante ruido, atasco, reinicio, calentamiento anormal o pérdida de control.

Crear una sesión de evidencia con fotos del cableado, firmware instalado, IP, fecha, operador, configuración sin clave, videos y CSV. Campos sugeridos: `fecha,id_prueba,firmware,modo,accion,pulso_ms,medicion_humana,unidad,estado_logico,resultado_observado,fallo,evidencia`. Registrar fallos y repeticiones, no solo éxitos. Los antecedentes históricos no se reutilizan como mediciones actuales.

## Secuencia de aceptación

1. **F01 — Identidad y arranque.** Con actuadores sin alimentación, confirmar que el ESP32 principal ejecuta 1.0.0/API 1; si requiere carga, seguir el LEEME original en una copia privada con credenciales correctas. ESP32-CAM se conserva. Comprobar inicio desarmado y servos sin PWM; después verificar físicamente ausencia de movimiento al energizar. Revisar el riesgo de strapping de GPIO12. No asumir garantía antes de `setup()`.
2. **F02 — Red sin movimiento.** Encender cámara y principal. PC y principal sobre ESP32CAM-CARRO cuando sea posible; obtener IP DHCP por serie a 115200. Health y state deben corresponder a la versión esperada, autenticación correcta y estado desarmado. Confirmar que clave incorrecta rechaza state. Diagnóstico 192.168.10.1 se prueba por separado; no inferir video desde esa red.
3. **F03 — Cámara real.** Confirmar URL/ruta/puerto, resolución, orientación, campo visual y zona ciega cercana a la garra. Iniciar/detener varias veces sin trabajadores duplicados. Interrumpir video para verificar desconectado/stale y reconexión controlada. No generar imagen sustituta. Medir FPS durante 60 s; un reloj o evento visible externo permite estudiar latencia completa, que no equivale a edad desde recepción.
4. **F04 — STOP sin carga.** Primero desarmado, luego armado explícitamente con ruedas suspendidas. Solicitar un pulso mínimo y STOP. Confirmar estado lógico desarmado, ruedas apagadas y objetivos de servos congelados; observar físicamente. Comprobar que otra orden se rechaza y exige nuevo armado. No confundir ACK con prueba de parada física ni STOP con corte de electricidad.
5. **F05 — Caducidad y pérdida de enlace.** Con ruedas suspendidas y mecanismo apoyado, armar y cortar enlace o cerrar/bloquear controladamente la aplicación. Verificar que la sesión caduca sin heartbeat, las ruedas dejan de recibir órdenes y no hay rearme al recuperar red. El límite nominal de sesión es 1200 ms y de pulso 700 ms; medir con evidencia externa, sin prometer exactitud de tiempo real. El corte de alimentación debe estar disponible si no se cumple.
6. **F06 — Ruedas individuales.** Armar explícitamente en Manual. Probar FL, FR, RL y RR por separado, signo +1/-1, inicialmente 50–150 ms. Confirmar físicamente pines/ubicación y registrar giro observado. Esperar motor apagado y 50 ms adicionales entre pulsos. No inferir avance solo del signo.
7. **F07 — Patrones.** Probar diez patrones V7 con ruedas suspendidas; después en piso despejado y pulsos conservadores. Validar laterales corregidos y cuatro diagonales. Si hay inversión, STOP, confirmar desarmado, editar patrón y guardar; volver a verificar/armar. Registrar deriva y distancias con regla. No certificar patrones hasta observación repetida.
8. **F08 — Servos por separado.** Apoyar brazo. Activar garra explícitamente; esperar `brazo_ocupado=false` tras asentamiento de 800 ms. Probar pasos de 1° dentro de 35–60°, apertura 60° y cierre provisional 35° solo si la mecánica/pieza lo permite. Repetir base dentro de 35–90° y centro 75° (tope físico observado 02/12/2026; firmware admite 115°, no ensayarlo en este montaje). Ángulo mayor: hacia la izquierda. No forzar topes. El estado reporta órdenes, no posición medida.
9. **F09 — Interlocks y alimentación.** Intentar de forma controlada una orden durante ocupación lógica y comprobar rechazo, sin reenvíos. Activar segundo servo después de asentamiento, observar estabilidad. Solo con alimentación aprobada probar ruedas con servos manteniendo PWM fijo. Registrar reinicios o caída de tensión con instrumento si existe. El software no detecta corriente ni atasco.
10. **F10 — Liberación.** STOP y estado desarmado confirmado, sujetar brazo/carga y confirmar liberar un servo. Verificar que la liberación sin confirmación o estando armado se rechaza. No liberar automáticamente al cerrar ni por fallo de red.
11. **F11 — Control con video simultáneo.** Registrar 60 s de stream y pulsos manuales supervisados en red compartida. Guardar FPS, p50/p95 HTTP, errores, edad desde recepción, resolución y respuestas de controlador. Objetivos: 10–15 FPS y p95 HTTP ≤150 ms; anotar valores reales aun si no se cumplen. No medir inferencia mientras no exista. Repetir pérdida de enlace, STOP y reconexión; no debe rearmarse.
12. **F12 — Dataset y cierre.** Robot desarmado; capturar una imagen de cada etiqueta real disponible y comprobar PNG original, color/forma/sesión y CSV. Probar rechazo de captura sin video fresco. Cerrar con conexión verificada: comprobar STOP, estado del robot y liberación del recurso de cámara, sin quitar PWM de servos bajo carga. Reabrir: debe permanecer sin autorización local.

## Criterio de aprobación

### M7a — sentidos posteriores a la corrección del 02/12/2026 (obligatoria, pendiente)

Ejecuta el operador: primero con ruedas en el aire, zona despejada, corte físico accesible
y P0 contenido; después, si es seguro, en superficie plana. Registrar fecha, responsable,
configuración aplicada, pulso y video visto desde arriba. `Giro izquierdo`: el frente gira
antihorario; `Giro derecho`: horario; `izquierda`: desplazamiento hacia su izquierda;
`derecha`: hacia su derecha. Un ACK no demuestra estos movimientos. Revisar los avisos
de migración antes de armar; una combinación parcial o personalizada exige revisar ambos giros.
Hasta registrar esta prueba: **corregido en código, no validado físicamente**.
Confirmar también la reasignación M7a-FIX de las mediciones antiguas: el arreglo
antihorario es `girar_izquierda` (estimación por conteo: 9° por pulso de 50 ms) y
el horario es `girar_derecha` (10° a 50 ms). Primero comprobar los sentidos con
ruedas en el aire; solo después, en piso y bajo las condiciones seguras del plan,
comprobar la coherencia de esas estimaciones con pulsos de **200 y 350 ms** para
`girar_derecha` y `girar_izquierda`. Ruedas suspendidas no miden el ángulo
real del chasis; registrar resultado, condiciones y evidencia, sin darlo por validado.
Las diagonales y los sentidos laterales (`izquierda`/`derecha`), así como la deriva
de `atras`, quedan pendientes de comprobación física antes de usarse en hardware real.

Cada prueba requiere resultado, condiciones, responsable y evidencia real. Una prueba fallida bloquea avanzar a acciones que dependan de ella. Antes de cualquier recolección autónoma deben estar confirmados agarre/deposito de las tres formas a altura fija, suministro eléctrico, dirección real de patrones, campo visual, estabilidad de enlace y funcionamiento de parada/caducidad. Esta fase no afirma capacidad de elevación, detección de colisión, atasco, agarre o posición física.

La siguiente acción exacta es F01–F03 sin movimiento: confirmar binario instalado, red común y cámara; después el operador decide iniciar las pruebas escalonadas de actuadores.
