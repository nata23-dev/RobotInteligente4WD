# Objetivos locales del brazo — Fase 03.4-R

Actualizado el 02/12/2026 con referencias del operador. Se conservan GPIO21 para garra,
GPIO18 para base y HOME base 75°. Garra 35°–60°; base por defecto 35°–90°: el brazo
topa físicamente en 90°, aunque el firmware sigue admitiendo hasta 115°. Centro/posición
planeada de recogida 75°; tope derecho 35° despeja la cámara. Ángulo mayor significa
más a la izquierda. Son ángulos ordenados observados por el operador, no posiciones
medidas por sensores. El firmware permanece intacto; la ejecución posterior está pendiente.

En Manual → Base → **Objetivo…**, prepare un ángulo absoluto con el campo, slider,
presets (35/55/75/90 con la configuración por defecto) o pasos ±1°/±5°. Los presets
se acotan al rango configurado. Slider, pasos y presets solo editan el borrador:
**Enviar** solicita el movimiento. Centro 75° y Abrir/Cerrar conservan su solicitud
directa. Abrir el diálogo no envía órdenes.

Primero verifique conexión y arme explícitamente con la zona despejada. Activar requiere confirmación y puede ir a HOME según firmware. Espere a que termine el asentamiento antes de solicitar otro objetivo: un rechazo `actuators_busy` no se reintenta. Enviar registra el objetivo aceptado solo después de un ACK en la sesión y generación vigentes. Activar por sí mismo no se toma como una medición ni como un ACK de objetivo HOME: podría ser una activación idempotente de un servo ya conectado.

El texto **ACK objetivo** expresa la última orden aceptada, nunca posición medida, movimiento terminado o agarre. La telemetría sigue suspendida durante sesiones armadas. Los pasos usan un borrador introducido explícitamente o una referencia ACK vigente; sin referencia requieren escribir un ángulo o elegir preset. Un error invalida la referencia aceptada, al igual que STOP, pérdida de conexión, recuperación, cambio de sesión, liberación o configuración. Un ACK tardío después de STOP no puede restaurarla. Después de invalidación vuelva a establecer un objetivo explícito.

El operador observó el 02/12/2026 que incrementar grados lleva la base hacia la izquierda.
La anotación del diálogo sigue siendo local y no modifica límites. Al cargar un archivo,
solo el máximo antiguo exacto 115° se migra en memoria a 90° con advertencia; un valor
personalizado se respeta (si supera el límite físico observado, se advierte). La carga
no reescribe archivos; solo Guardar persiste los cambios. La validación sigue admitiendo
un máximo explícito hasta 115° por compatibilidad con firmware; eso no certifica seguridad
mecánica en este montaje. No fuerce topes.

STOP GLOBAL y Escape están disponibles en el diálogo. STOP conserva la política anterior del firmware; no desconecta alimentación ni garantiza que el PWM del servo se libere. Para Liberar, desarme, espere reposo, sujete brazo/carga y confirme. No se amplían límites ni se ejecutan barridos automáticos.

## Actualización 03/12/2026 — nota M10 (parámetros de garra y base)

Desde M10 (`feat/fase-12-parametros`, ver [PARAMETROS_GARRA_Y_MOVIMIENTO.md](PARAMETROS_GARRA_Y_MOVIMIENTO.md)):

- **Límite lógico obligatorio en Python:** `app/config.py::servo_limits` y `check_servo_target` imponen la intersección del rango configurado con el rango lógico **base 35°–90°** y **garra 35°–60°** tanto en la interfaz manual (`ui/tabs/manual.py`) como en el despachador (`control/command_dispatcher.py`) y `RunnerSettings` (`control/autonomy.py`). Aunque un `config.local.json` conserve un `servos.base.max` personalizado mayor que 90° (el firmware sigue admitiendo hasta 115°), Python rechaza cualquier objetivo de base fuera de 35°–90° con un mensaje claro y sin recortarlo.
- **Atajos manuales actualizados:** en Manual → Garra se añaden atajos medidos por figura (**Cubo 45°**, **Cilindro 48°**, **Prisma 47°**) y el antiguo botón «Cerrar provisional» pasa a llamarse **Total 35°** (sin pieza). En Manual → Base se añade el botón **Detección 35°** y la sección de configuración `arm` (`base_detect_deg = 35`, `base_grasp_deg = 75`).
- **Evidencia:** implementado y probado con fixtures; **no probado físicamente** sobre el robot real. Los ángulos siguen siendo órdenes de PWM, no posiciones medidas ni confirmación de agarre.
