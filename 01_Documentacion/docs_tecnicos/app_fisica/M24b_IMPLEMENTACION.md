# M24b — Implementación del comportamiento físico

> Rama `feat/app-fisica` · 04/12/2026. Especificación: [COMPORTAMIENTO_FISICO.md](COMPORTAMIENTO_FISICO.md)
> (Anexo A); análisis: [ANALISIS_PARA_M24b.md](ANALISIS_PARA_M24b.md).
> **Nivel de evidencia de todo lo de este documento: implementado, revisado por código y probado con
> dobles sintéticos / simulador de firmware. Nada está probado físicamente.**

## 1. Contrato v2 (Etapa 1)

Ver el recuadro inicial de [CONTRATOS_INTEGRACION.md](../CONTRATOS_INTEGRACION.md). Resumen:
`ActionKind.PULSE` (pulso fijo `girar_derecha`/`atras`/`adelante`, nunca laterales),
`BehaviorStage.BUSCAR_ESTACION`, `Decision.alternatives`, lector de telemetría v1/v2. El Runner
revalida cada pulso fijo (tabla medida sin extrapolar, `global_max_ms`, `min_effective_ms`,
presupuestos, aprobación, compuertas y sesión justo antes de enviar).

## 2. Máquina de comportamiento (Etapa 2) — `ai/comportamiento.py`

`BehaviorMachine(cfg, pulse_table)` es el `DecidePort` de la aplicación (en lugar de
`HeuristicMachine`, que se conserva hasta M24c) y va envuelta por `ArmSequencer`, único dueño de la base.
Es pura: sin E/S, sin reloj propio, sin azar.

| Paso del Anexo A | Cómo se implementa |
|---|---|
| 1. Inicio | `ArmSequencer`: activar base → 35°. Máquina: `ENABLE_SERVO garra` → `SERVO garra 60`. |
| 2. Observar | `observe_frames` cuadros nuevos recibidos después de la última actuación. Figura reconocida (consenso CNN válido) no descartada ⇒ la de mayor `size_norm` (desempate menor `|ex|`). Sin confirmar ⇒ espera de consenso (`pending_wait_frames`) y hasta `recognition_max_approaches` `PULSE adelante` de `recognition_pulse_ms`; agotados ⇒ descarte. Nada ⇒ `PULSE girar_derecha` de 45° (interpolación inversa de la tabla: hoy 200 ms; si superase `global_max_ms`, dos pulsos de 22,5°). `max_search_turns` giros ⇒ fin `sin_figuras`. |
| 3. Acercarse | `MOVE` difuso (`alineacion` → `aproximacion`/`final`), patrones sin laterales; `ArmSequencer` lleva la base a 75° antes de `final`. |
| 4. Agarrar | Cierre al ángulo de la forma (`grip_contact_deg − grip_squeeze_deg`: 45/48/47°) ⇒ cuadro «antes» ⇒ `PULSE atras verify_back_ms` ⇒ `verify_frames` cuadros ⇒ `sujeta` / `no_sujeta_cerca` / `no_sujeta_lejos`. Cerca ⇒ abrir y volver a cerrar; lejos ⇒ abrir y acercarse con la difusa; `grip_max_attempts` fallos ⇒ abrir, descartar, base a 35° y seguir buscando. |
| 5. Buscar estación | `BUSCAR_ESTACION` con la base a 35°: ArUco de la forma (cubo 0, cilindro 1, prisma 2, vía `destination_for_shape`). Sin él ⇒ giro de 45°; `max_search_turns` ⇒ fin `estacion_no_encontrada` **sin abrir la garra**. |
| 6. Acercarse a la estación | `TRANSPORTAR` (base 35°) con `MOVE marcador` hasta `marker_size_norm_deposit` y `|ex| ≤ ex_tolerance`. Sin la guarda `in_grip_roi` (la pieza ya no está en el centro con la base a 35°). |
| 7. Soltar | `DEPOSITAR`: `ArmSequencer` base → 75°; abrir 60°; `PULSE atras release_back_ms`; fin `completado`. |

**Verificación de agarre (estimación visual).** Se asocia la pieza del cuadro «después» por color y
cercanía a (`ex`, `size_norm`) del cuadro «antes». `sujeta` si `|after/before − 1| ≤ verify_size_ratio_tol`
y `|Δex| ≤ verify_ex_tol`; `no_sujeta_cerca` si `size_after ≥ verify_near_ratio · size_norm_grip`, está
en `grip_roi` y alineada; si no, `no_sujeta_lejos` (también si no se ve). Mientras
`comportamiento.calibrated` sea `false` la clasificación «sujeta» se **propone** con una orden inocua
(mantener la garra en su ángulo) y alternativas «NO sujeta (cerca/lejos)». Cerrar la garra no confirma
agarre y un ACK no confirma movimiento: los textos lo rotulan así.

**Descartes.** Memoria angular ligera por ciclo: rumbo acumulado estimado con la tabla (giros
ejecutados, horario positivo) + ángulo en imagen (`ex → grados` con `camera_hfov_deg`) + color + tamaño
(razón entre `discard_size_ratio_min` y `_max`). Sin `camera_hfov_deg` usa rumbo + color + tamaño con
`discard_angle_tol_no_hfov_deg` y lo registra. Tope `max_discarded_per_cycle` ⇒ fin `sin_figuras`.

**Calibración faltante ⇒ espera** («Falta calibrar: …», nunca aborta): geometría de agarre al
acercarse; ángulo de cierre, `marker_size_norm_far/deposit`, pulsos de verificación/soltar y giro de 45°
**antes de cerrar** (nunca se sujeta una pieza que no se podría depositar); modelo CNN.

**No ejecutadas.** Rechazo/caducidad/revalidación de propuesta y reposicionamiento de la base liberan
la orden sin contar fallo. Difusa «zona muerta/en rango» = ya alineado; repetir sin avanzar o
«sin datos/precisión insuficiente» cuenta en `heuristic.max_no_motion`. Rechazo, timeout o cancelación
del firmware ⇒ fin `abortado` (nunca se reenvía).

### Parámetros nuevos (`autonomy.local.json` → sección opcional `comportamiento`)

Todos tienen valor por defecto en código y son **no calibrados** (diseño, no medición). La aplicación
nunca escribe este archivo.

| Clave | Por defecto | Uso |
|---|---|---|
| `calibrated` | `false` | Umbrales de verificación de agarre medidos; con `false` la clasificación se propone. |
| `observe_frames` | 3 | Cuadros nuevos con el robot quieto antes de decidir (observar, buscar estación). |
| `pending_wait_frames` | 8 | Cuadros esperando el consenso CNN antes de acercarse para ver mejor. |
| `search_turn_deg` | 45,0 | Giro de búsqueda horario (`girar_derecha`). |
| `max_search_turns` | 8 | Giros (≈360°) antes de `sin_figuras` / `estacion_no_encontrada`. |
| `recognition_max_approaches` | 3 | Acercamientos cortos para reconocer. |
| `recognition_pulse_ms` | 100 | `adelante` de cada acercamiento (≈6,3 cm según la tabla). |
| `grip_max_attempts` | 3 | Intentos de agarre por pieza. |
| `verify_back_ms` | 100 | `atras` de la verificación (≈4,8 cm según la tabla). |
| `verify_frames` | 2 | Cuadros «después» antes de clasificar. |
| `verify_size_ratio_tol` | 0,12 | Cambio relativo de tamaño admitido como «sujeta». |
| `verify_ex_tol` | 0,15 | Cambio de `ex` admitido como «sujeta». |
| `verify_near_ratio` | 0,9 | `size_after ≥ ratio · size_norm_grip` ⇒ «cerca». |
| `release_back_ms` | 100 | `atras` tras soltar. |
| `max_discarded_per_cycle` | 6 | Tope de descartes por ciclo. |
| `discard_angle_tol_deg` | 20,0 | Tolerancia angular del descarte con HFOV medido. |
| `discard_angle_tol_no_hfov_deg` | 40,0 | Tolerancia del descarte sin HFOV. |
| `discard_size_ratio_min` / `_max` | 0,5 / 2,0 | Razón de tamaños compatible con una pieza descartada. |
| `max_wait_frames` | 60 | Cota anti-bloqueo (cuadros) para acercamientos sin progreso. |
| `outcome_timeout_s` | 10,0 | Plazo para recibir el resultado de una orden propia. |

### Presupuestos que conviene revisar antes de la prueba física

Los límites del Runner (`limits.max_pulses_per_stage = 20`, `max_ms_per_stage = 3000`,
`cycle_timeout_s = 300`) no se han cambiado. Un ciclo con descartes puede necesitar más de 8 giros de
200 ms en `buscar` (1 600 ms cada vuelta) y, en «Paso a paso», más de 300 s: si se agotan, el Runner
**aborta de forma segura**. Ajustarlos es decisión de la operadora en `autonomy.local.json`.

## 3. «Paso a paso» con alternativas (Etapa 3)

* Cada decisión de actuación lleva su **motivo** y hasta 5 **alternativas seguras** ordenadas
  (`Decision.alternatives`). Ejemplos: acercamiento de reconocimiento ⇒ girar 45° para buscar otra;
  `MOVE` ⇒ mismo perfil con el pulso más corto medido, ir a otra figura reconocida, girar y buscar;
  verificación de agarre ⇒ las otras dos clasificaciones.
* Runner (`control/autonomy.py`): prepara la acción concreta (difusa, validación, presupuesto) y la
  propone; **Rechazar** propone la siguiente alternativa preparable con la imagen más reciente
  («Alternativa i de k»); agotadas ⇒ la orden se informa como no ejecutada (`propuesta_rechazada`) y la
  máquina vuelve a decidir con una imagen nueva. Caducada ⇒ `propuesta_caducada` y se vuelve a proponer
  con una imagen nueva. **Ni rechazar ni caducar detienen el ciclo ni cuentan como fallo de movimiento.**
  La aprobación es de un solo uso y se revalida (imagen fresca, mismo objetivo) antes de enviar; el
  latido y el informe de actividad siguen durante la espera; STOP/Esc cancelan al instante. Aprobar una
  alternativa la adopta mediante `on_alternative`; si la máquina no la reconoce, el Runner aborta sin
  enviar.
* `ArmSequencer`: conserva solo alternativas que no exigen mover la base y cumplen las reglas de
  cierre; una orden de base rechazada/caducada se vuelve a proponer (no se envió: no es reenvío).
* `limits.approval_ttl_s` por defecto pasa de 5 s a **30 s** (rango validado 0,5–60 s).
* Pestaña Automático: cámara primero; franja de etapas con «Buscar estación»; propuesta con etapa,
  acción, **motivo**, «Alternativa i de k», caducidad y botones Aprobar/Rechazar; **último resultado** del
  ciclo (`completado`, `sin_figuras`, `estacion_no_encontrada`, `abortado` con su motivo); recordatorio
  del procedimiento P0 en el panel y en la confirmación de inicio.

## 4. Registro por ciclo (Etapa 4)

* `app/registro_ciclos.py`: al terminar cada ejecución del Runner (registro final «estado:motivo»)
  se escribe `logs/ciclos/ciclo_<fecha>_<id>.json` (escritura atómica, nunca sobrescribe; `logs/*`
  está fuera de Git) con resultado y motivo, forma, duración, pulsos y ms por patrón, órdenes de servo,
  propuestas rechazadas/caducadas, giros, acercamientos, intentos de agarre, verificaciones y agarres,
  correcciones de la operadora, descartes, tiempos por etapa y eventos de la máquina. `resumen.json`
  se recalcula a partir de esos archivos. Un fallo de disco se registra en `robot.log` y no detiene el
  control.
* `scripts/resumen_ciclos.py [--dir logs/ciclos] [--json]`: métricas acumuladas y sugerencias de
  ajuste en texto. **Solo lectura: nunca escribe configuración.**

## 5. Asistente de calibración (Etapa 5) — `tools/asistente_calibracion/`

Independiente de la aplicación y **sin mover el robot** (`python tools/asistente_calibracion/asistente.py
--modo cli`). Menú nuevo:

* **6) Campo de visión (`motion_policy.camera_hfov_deg`)**: la operadora escribe el ancho real de un
  objeto rojo plano y la distancia lente–objeto medida con regla; se toman 5 capturas con el objeto
  centrado y se calcula `HFOV = 2·atan(W / (2·f))`, `f = ancho_px · distancia / ancho_real` (mediana
  robusta; rechazo si está descentrado, con dispersión > 3° o fuera de 20–120°).
* **7) Tamaño del ArUco (`heuristic.marker_size_norm_far` / `_deposit`)**: con el robot colocado a mano
  (desarmado) y la base a 35°, 5 capturas en el punto más lejano del área y 5 justo donde debe soltar.
  El tamaño se mide igual que la aplicación (perímetro/4 dividido por `sqrt(W·H)`); exige el mismo
  marcador, dispersión ≤ 0,03 y `far < deposit`.
* **5) Aplicar**: la misma escritura segura de M19 (resumen con incertidumbre y procedencia, confirmación
  `SI`, respaldo con fecha, validación con `autonomy_config` y con `ai.heuristics.validate_config`,
  escritura atómica). Nunca cambia `hardware_allowed`, `mode` ni el archivo de P0.
