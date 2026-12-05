# Guía de la primera prueba física (M24b)

> **Rutas desde M24c (04/12/2026):** ejecute los comandos de esta guía desde
> `03_Codigos_Fuente\05_Integracion_del_Sistema` (con `..\..\.venv\Scripts\python.exe`);
> `docs/` ahora es `01_Documentacion/docs_tecnicos/`. Ver
> [M24c_ESTRUCTURA_ENTREGA.md](M24c_ESTRUCTURA_ENTREGA.md).

Guía corta para hacer el primer ciclo completo con el robot real: buscar, agarrar, llevar y soltar
una figura roja. Los tiempos son **estimaciones** (no se han cronometrado). Nada de lo que hace la
aplicación está **validado físicamente** todavía: esta prueba es la que empieza a validarlo.

> **Tenga siempre a mano el STOP GLOBAL** (botón rojo arriba a la derecha o tecla `Esc`) y el
> interruptor físico del robot. Si algo no le parece bien, pulse STOP. Rechazar o detener nunca daña
> nada.

## 0. Antes de empezar (≈ 5 min, estimación)

* Batería cargada; área despejada de unos 2 × 2 m; suelo plano.
* **Luz y fondo:** luz pareja sin sol directo ni reflejos; fondo y suelo que **no** sean rojos.
  Retire objetos rojos que no sean figuras.
* Las tres estaciones con su ArUco a la vista: **cubo → 0, cilindro → 1, prisma triangular → 2**.
* La cámara está fija; no la mueva después de calibrar.

## 1. Encender con P0 contenido (≈ 2 min)

La rueda que gira al encender (P0) sigue **sin diagnosticar**. El procedimiento que la contiene es:

1. Ponga el robot **con las ruedas en el aire** (sobre un soporte).
2. Enciéndalo y **espere a que la rueda se detenga sola**.
3. Solo entonces apóyelo en el suelo y abra la aplicación (`INICIAR_APLICACION.bat`).

La aplicación también exige su archivo privado de P0 (`autonomy.local.p0.json`), que **solo usted**
crea; la aplicación nunca lo escribe. La pestaña Automático le recuerda este procedimiento antes de
cada inicio.

## 2. Giros con las ruedas en el aire (≈ 5 min)

En **Control manual**, arme la sesión y pruebe pulsos cortos (≤ 100 ms) con el robot en el aire.
El sentido de giro **ya está verificado**: `Giro derecho` (`girar_derecha`) gira en sentido horario.
Aquí solo compruebe que todo responde y que STOP lo detiene al instante.

## 3. Giro de 45° en el suelo (≈ 10 min)

Con el robot en el suelo, marque su frente con cinta y envíe `Giro derecho` de **200 ms** (lo que la
aplicación usa para 45° según la tabla medida). Repita unas 5 veces y anote cuánto gira (la tabla dice
45° ± 12°). Si gira claramente más o menos, hay que volver a medir la tabla de pulsos antes de seguir.

## 4. Calibraciones con el asistente (≈ 60–75 min en total, estimación)

Abra el asistente **sin mover el robot** (detalles en `docs/GUIA_CALIBRACION_FISICA.md`):

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/asistente.py --modo cli
```

| Orden | Opción del menú | Qué mide | Tiempo (estimación) |
|---:|---|---|---:|
| 1 | 2) Latencia de cámara | `camera_latency_ms` | ~5 min |
| 2 | 3) Reposo visual | `rest_epsilon` | ~5 min |
| 3 | 6) Campo de visión | `camera_hfov_deg` (objeto rojo de ancho conocido, regla) | ~10 min |
| 4 | 1) Agarre | `x_target`, `size_norm_grip`, `size_norm_far` | ~15 min |
| 5 | 7) Marcador ArUco | `marker_size_norm_far` y `_deposit` (robot colocado a mano) | ~15 min |
| 6 | 4) Asentamiento | `settle_ms` (pulsos desde la aplicación) | ~15 min |
| 7 | 5) Aplicar | escribe lo medido con respaldo; pide `SI` | ~3 min |

Sin estas mediciones la aplicación **espera** y muestra «Falta calibrar: …»; no inventa valores.

**Recomendado para «Paso a paso»:** cada aprobación puede tardar hasta 30 s, así que el tiempo total
del ciclo (`limits.cycle_timeout_s`, hoy 300 s) puede quedarse corto. Si quiere, súbalo en su
`autonomy.local.json` (máximo 3600 s). También `limits.max_pulses_per_stage` (20) y
`limits.max_ms_per_stage` (3000 ms) cuentan por etapa durante todo el ciclo: si se agotan, el robot se
detiene de forma segura y lo verá como «abortado».

## 5. Primer ciclo en «Paso a paso» (≈ 15–20 min)

1. Coloque **una** figura roja a 40–80 cm del robot, y su estación con el ArUco visible desde el área.
2. Pestaña **Supervisión autónoma** → modo **Paso a paso** → **Iniciar** y confirme.
3. Cada acción aparece como propuesta con su **motivo** y «Alternativa i de k»:
   * **Aprobar** la ejecuta una sola vez.
   * **Rechazar** propone la siguiente alternativa; si no quedan, el robot vuelve a mirar y decide
     otra vez. Rechazar **no** detiene el ciclo.
   * Si no responde en 30 s, la propuesta caduca y se vuelve a proponer con una imagen nueva.
4. Lo que debería ver, en orden: base a 35°, garra abierta a 60°; observar; giros de 45° si no ve
   nada; acercarse; base a 75°; cerrar la garra; **retroceder un poco para comprobar si la lleva**;
   base a 35° y buscar la estación; acercarse; base a 75°; abrir; retroceder; «Completado».
5. **Verificación del agarre:** como sus umbrales aún no están calibrados, la aplicación le propone lo
   que cree ver («SUJETA» o «NO sujeta»). Mire el robot: si se equivoca, **rechace** y apruebe la
   alternativa correcta. Recuerde: cerrar la garra no confirma el agarre; la comprobación es visual.

## 6. Después: varias figuras (≈ 20–30 min)

Ponga dos o tres figuras rojas. La aplicación elige la más cercana y, si no puede reconocer una o
falla 3 veces al agarrarla, la descarta y sigue con otra. Si da una vuelta completa (8 giros de 45°)
sin ver figuras, termina con «Sin figuras». Si no encuentra la estación, termina con «Estación no
encontrada» **sujetando la pieza** (no la suelta).

## 7. Qué observar y qué hacer si falla

| Si ve… | Haga… |
|---|---|
| Algo inesperado o peligroso | **STOP** (botón o `Esc`). |
| «Falta calibrar: …» | Haga esa calibración con el asistente (sección 4). |
| Gira mucho más o menos de 45° | Vuelva a medir la tabla de pulsos (sección 3). |
| No reconoce la figura | Mejore la luz o el fondo; acerque la figura. |
| Verificación de agarre equivocada a menudo | Corrija en «Paso a paso»; luego revise los umbrales con el resumen. |
| «Abortado» por presupuesto o tiempo | Suba los límites de la sección 4 si el área lo justifica. |
| Se pierde la conexión | El robot se detiene solo; **no se rearma automáticamente**. Vuelva a iniciar. |

Al terminar, revise el resumen de los ciclos (solo lectura; no cambia nada):

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts/resumen_ciclos.py
```

Cada ciclo queda en `logs/ciclos/` (fuera de Git). Anote también fecha, condiciones y lo que vio:
esa es la evidencia física que todavía falta.
