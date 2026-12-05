from pathlib import Path
import hashlib
root = Path.cwd()
original = (root/'referencias_locales/ESTADO_PROYECTO_ORIGINAL.md').read_bytes()
path = root/'ESTADO_PROYECTO_ROBOT_INTELIGENTE.md'
assert path.read_bytes() == original, 'La bitácora cambió durante la construcción; conciliar antes de escribir'
entry = '''

## 14. Fase 01 — arquitectura base nueva y validación local (24/11/2026)

**Registro de continuidad v1.5.** Esta entrada aplica la solicitud actual y la decisión de la sección 13: aplicación nueva modular sobre Robot4WD 1.0.0/API 1; no ampliar la interfaz V7. Las decisiones anteriores se conservan como historial. Entrega académica: 30/11/2026. Fase 02 no iniciada.

### Arquitectura y archivos

Se crearon main.py; app/{application,config,models}.py; ui/main_window.py, theme.py, components/widgets.py y tabs/{automatico,manual,dataset,configuracion}.py; hardware/{bridge,protocol,camera,simulator}.py; control/{controller,safety,command_dispatcher}.py; ai/{vision,classifier,fuzzy,heuristics}.py; dataset/capture.py; pruebas de configuración, aplicación, HTTP, simulador, despacho, cámara/dataset y validación gráfica; instalador, lanzador, configuración pública y privada; requirements.txt y requirements-lock.txt; README y documentación técnica. Se reservaron training/, models/, calibration/, logs/ y evidencias/. Firmware oficial del ZIP copiado sin cambios y con credenciales vacías a firmware/; originales y copias históricas privadas en referencias_locales/ fuera de Git.

Interfaz oscura con cuatro pestañas, Automático principal y autonomía deshabilitada. Manual incluye diez patrones V7, ruedas individuales, pulsos, activación individual de servos, ángulos y pasos finos, HOME y liberación confirmada. Configuración persistente en JSON validado, editor de patrones/red/tiempos/límites, intercambio de laterales, calibración humana CSV y exportación de logs. Dataset captura originales PNG, etiquetas de forma/color/sesión y manifiesto CSV con recepción monotónica; ráfaga pendiente. Cámara separada con último frame, FPS, resolución, edad, pérdida y reconexión; sin imágenes sustitutas.

Despacho único de sesiones/secuencias y heartbeat; cola acotada, descarte de órdenes atrasadas y generación de cancelación. STOP invalida permiso inmediatamente y usa transporte independiente; confirma desarmado y objetivos congelados mediante state. Se distingue parada solicitada, confirmada lógicamente y no confirmada/pérdida. Salud del controlador principal con vencimiento de 650 ms; no heartbeat incondicional si se bloquea UI/control. Cambio entre Manual/Dataset/Automático detiene y desarma si había conexión; Configuración conserva propietario para diagnóstico. No hay órdenes al iniciar ni al cambiar pestañas sin conexión. Armado siempre explícito; no repetición automática de movimiento ni rearme.

### Protocolo, dependencias y referencias

GET health público y state autenticado; POST arm/challenge, heartbeat, drive, servo/enable, servo, stop público y release autenticado con confirm=1. X-Robot-Key, formularios, session/seq uint32 positivos, heartbeat 250 ms, sesión 1200 ms, pulso 50–700 ms, deadtime 50 ms, servo 2°/65 ms, asentamiento 800/200 ms. Garra 35–60°/HOME60; base 35–115°/HOME75; sin PWM de velocidad. No hay sensores físicos de posición, corriente o agarre.

Python 3.12.10 x64 instalado localmente bajo .runtime/ con instalador oficial firmado; .venv independiente, sin pip global. Tk 8.6. Dependencias verificadas: opencv-contrib-python 4.12.0.88, NumPy 2.2.6, Pillow 12.0.0 y Requests 2.32.5; transitivas exactas en lock. Una sola distribución de cv2. TensorFlow no instalado. Se consultó el índice real, se resolvieron ruedas x64 compatibles y se verificó ArUco DICT_4X4_50 para IDs 0/1/2 mediante fixtures. No es navegación ni validación de carteles físicos.

V7 se revisó completa y su calibración estaba vacía. Los diez patrones y laterales corregidos se conservaron sin certificación física nueva. Se encontró primero una copia preconfigurada del firmware con una API_KEY demasiado corta para validSecrets(); no se modificó. El ZIP oficial recibido después tiene claves vacías intencionalmente y el mismo código operativo. SHA-256 sketch oficial: a4ca67346103487ca02e28da7caf10967dcf15aad5a11a7f4e70bf9b2b306cd6. SHA-256 V7: 7d1d47c8f8a2e807f2aec4bcd121780443ff7b1a20559cfc3b80aae5bfd3d559. No se registran valores privados de claves en esta entrada.

### Pruebas y resultados reales

50 pruebas unittest aprobadas en la ejecución final (5.758 s), sin hardware. Cubren carga/validación/persistencia, patrones/pulsos/límites, formularios HTTP reales mediante loopback, autenticación, challenge/sesión/secuencias, heartbeat/caducidad, interlocks, STOP/cancelación, rechazo sin permiso, pérdida de red, exclusión de modos, frames recientes, cierre y originales/metadatos del dataset temporal. Incluyen carreras de STOP durante respuesta de arm y con transporte ordinario bloqueado. No se enviaron solicitudes al robot ni cámara físicos.

compileall y pip check correctos. INSTALAR.bat ejecutado con éxito; INICIAR_APLICACION.bat --smoke-ui abrió y cerró la interfaz simulada con cuatro pestañas e inicio desarmado. Validación gráfica programática: ocho combinaciones de pestaña/tamaño (1366x768 y 1920x1080) sin desbordamiento horizontal detectado; monitor físico 1366x768, capturas locales inspeccionadas; 1920x1080 solo comprobación geométrica, no otro monitor físico. Un pulso manual simulado y STOP por cambio a Dataset aprobados. Evidencias locales en evidencias/, excluidas de Git. Sin dataset real ni métricas físicas inventadas.

Se corrigieron carreras de autorización tardía, solicitudes involuntarias al primer cambio de pestaña, referencias antiguas a despachador tras configurar, sincronización de cierre/configuración, validación de estado remoto, contadores HTTP y tamaño inicial que invadía barra de tareas. Cierre incompleto informa error y deja evidencia en log.

### Límites y siguiente puerta

Fase 01 implementada y validada localmente en software. Pendiente validación de cámara/URL/red común, binario realmente cargado, seguridad temporal física, alimentación, pines/strapping, patrones, servos, agarre y depósito. No compilación/carga de firmware, pruebas eléctricas ni movimientos físicos desde esta sesión. Simulador lógico no representa fenómenos eléctricos ni garantiza tiempo real; timeouts de cámara dependen de FFmpeg. STOP no corta energía y ángulos reportados no son mediciones. CNN, inferencia, difusa, heurística y navegación autónoma siguen sin implementar y bloqueadas.

Documentación: README.md, docs/ARQUITECTURA.md, docs/CONTRATO_API.md, docs/PLAN_DE_PRUEBAS_FISICAS.md y docs/VALIDACION_FASE01.md. Git inicializado; commit de la fase se realiza tras revisión de pruebas, límites y auditoría del índice contra credenciales históricas, con configuración privada, ZIPs, entornos, cachés y logs excluidos. Consultar git log -1 para identificador.

**Próxima acción exacta:** operador realiza F01–F03 del plan físico sin movimiento: confirmar firmware instalado 1.0.0/API1, IP DHCP y red compartida, state autenticado desarmado y stream real. Después ejecutar secuencia controlada de STOP/caducidad, ruedas individuales, patrones, servos y alimentación con video. No avanzar a Fase 02 sin autorización.
'''
with path.open('ab') as stream:
    stream.write(entry.encode('utf-8'))
assert path.read_bytes().startswith(original)
print('Bitácora ampliada; historial previo preservado byte por byte')
