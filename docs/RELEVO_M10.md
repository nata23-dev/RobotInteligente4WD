# Relevo M10 — parámetros de garra/brazo y movimiento fino (03/12/2026)

- Rama: `feat/fase-12-parametros`
- Worktree: `C:\RobotInteligente4WD_wt\Parametros`
- Base: `f5c2d54` (`origin/feat/fase-09-integracion`)
- Prompt de origen: `PROMPT_M10_PARAMETROS_GARRA_Y_MOVIMIENTO.md`
- Intérprete: `C:\RobotInteligente4WD\.venv\Scripts\python.exe`

Todo el trabajo está en un único commit `wip(M10)`. El trabajo está **sin cerrar**: la suite completa no ha terminado y la documentación final no se ha escrito.

## a) Hecho y verificado

**Línea base antes de editar.** 1024 pruebas ejecutadas: 1010 aprobadas, 14 omitidas y 0 fallos, en 684 s. El informe estaba en el scratchpad de la sesión anterior y no se publicó.

**Diagnóstico §2.** Las líneas se refieren a la base `f5c2d54`.

- **Límites de base y garra.**
  - En `app/config.py`, la línea 21 define `BASE_FIRMWARE_MAX = 115` y la línea 54 la garra `{35, 60, home 60, closed 35}`.
  - Con base.max > 90 (líneas 185–191), un valor personalizado solo producía un aviso.
  - En `control/command_dispatcher.py:423-425`, el despachador solo comprobaba los valores min/max de la configuración.
  - En `control/autonomy.py:185-189`, el Runner usaba la configuración tal cual.
- **Ángulos por figura y posiciones del brazo.**
  - Los ángulos por figura **ya existían** como `heuristic.grip_contact_deg`. Su valor por defecto procede de `calibration/medidas_fisicas.json` mediante `with_physical_defaults`, y se aplica en `ai/heuristics.py:1093-1108` (`_recoger`).
  - **No existían** posiciones de base para detectar y agarrar, ni secuencia de base: la heurística nunca ordena la base.
- **"Cierre provisional 35°".**
  - Es el botón de `ui/tabs/manual.py:206` y el campo de `ui/tabs/configuracion.py:212`.
  - `grip_plan.cerrar` 38 es un ejemplo de simulación (`app/autonomy_integration.py:55`).
- **Laterales.**
  - Los perfiles de la heurística incluyen laterales (`ai/heuristics.py:126-135`).
  - La difusa tiene reglas `lateral_*` (`ai/fuzzy_rules.py:153-158`), y el perfil `final` usa laterales sin giros (`:96`).

**Implementado.** Está probado con fixtures o en simulación; no hay nada probado físicamente.

1. **Límites y configuración**, en `app/config.py`.
   - Rango lógico de Python: base 35–90 y garra 35–60.
   - Funciones nuevas: `servo_limits()` (configuración ∩ rango lógico) y `check_servo_target()`, con mensajes claros.
   - Sección nueva `arm {base_detect_deg 35, base_grasp_deg 75}`. Si falta o está incompleta, se completa en memoria con un aviso; nunca se reescribe el archivo ni se pisan valores personalizados.
   - La comprobación se usa en el despachador, en `RunnerSettings` y en la interfaz manual.
   - La sección `arm` se añadió a `config.example.json` y a `calibration/config.compartida.json`.
2. **Ángulo de cierre por figura.** **No se duplicó** `grip_close_angle_by_shape`: se reutiliza `heuristic.grip_contact_deg` (cubo 45, cilindro 48, prisma 47).
   - En la interfaz manual hay botones "Cubo 45°", "Cilindro 48°" y "Prisma 47°".
   - El antiguo botón pasó a llamarse "Total 35°".
3. **Secuencia del brazo**, en `control/arm_sequence.py` (`ArmSequencer`, lógica pura que envuelve la heurística).
   - Orden: ENABLE base → 35° → la heurística observa → 75° antes del perfil `final` o de cualquier orden de garra → nuevo ciclo en 35°.
   - Antes de avanzar espera un fotograma posterior a ACK + asentamiento + latencia de cámara.
   - Nunca reintenta: un fallo aborta.
   - Guarda de cierre:
     - exige RECOGER y una forma confirmada;
     - exige el ángulo exacto de la figura;
     - prohíbe 35°;
     - con cámara real y sin ángulo para la figura, aborta.
   - Se conecta en `app/application.py`.
4. **Movimiento**, en `app/motion_policy.py`.
   - Se retiran los laterales de todos los perfiles automáticos. Además, el Runner aborta con `patron_lateral_prohibido_en_automatico`.
   - Zona muerta angular por defecto: **5,5°** más 2° de histéresis. Se convierte a `ex` solo si `motion_policy.camera_hfov_deg` está medido; ahora vale `null`, así que queda inactiva y se registra una nota.
   - `realign_ex` y `grip_ex_tolerance` se ajustan porque `final` ya no tiene corrección lateral.
5. **Simulación.** El código está en `simulation/alignment.py` y el barrido en `scripts/sim_alineacion_zona_muerta.py`. Evidencia: `evidencias/fase12_parametros/alineacion_zona_muerta.{json,md}`.
   - Condiciones: tabla medida, 60 ángulos iniciales × 20 semillas.
   - Con 5,5° convergen 1200/1200 casos, 3 tienen un sobrepaso (≤ 2 cambios de signo) y el máximo es 4 pulsos.
   - Sin zona muerta convergen 286/1200 y hay 407 con oscilación.
   - **Limitación:** el simulador interpola linealmente la tabla y no refleja fielmente 200 ms ni 350 ms.
6. **Distancia de agarre.** `app/grip_geometry.py` junto con `scripts/proponer_agarre_desde_capturas.py`.
   - Proponen `x_target`, `grip_roi` y `size_norm_grip` a partir de capturas medidas.
   - No usan ninguna conversión de píxeles a cm y no escriben configuración.
7. **Pruebas.** `tests/test_m10_parametros.py`: **44 pruebas, todas OK** (40 y 4, ejecutadas por separado).
   - Lotes afectados que pasaron tras las correcciones: integration_cycle 19, dispatcher, ui_redesign y config/runner/autonomy_config.
   - Se adaptaron 2 pruebas de `tests/test_integration_cycle.py`, que es de otro dueño:
     - el ciclo feliz ahora empieza en "buscar";
     - en la de forma incierta, la única orden de servo permitida es la base a 35°.

## b) A medias

- **Suite completa sin terminar.** Se lanzó en segundo plano el comando `python scripts/check_software.py --output C:/Users/barre/AppData/Local/Temp/claude/s/939898965710/scratchpad/m10_checks`.
  - El registro está en `.../scratchpad/m10_checks.log`.
  - Cuando se escribió este relevo **seguía corriendo** y no había resumen.
  - **Muere al cerrar la sesión**, y el scratchpad es temporal: hay que repetir la ejecución.
- **Documentación final sin escribir:** `docs/PARAMETROS_GARRA_Y_MOVIMIENTO.md` y `docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`. Este segundo archivo ya se cita en los docstrings de `app/grip_geometry.py`, `scripts/proponer_agarre_desde_capturas.py` y `app/motion_policy.py`.
- **Faltan notas M10** en documentos de otros dueños: `CONTROL_MANUAL_BRAZO.md`, `CONTRATOS_INTEGRACION.md` (línea 159, base 35–115), `INTEGRACION_AUTONOMIA.md` (3.4d, dead_zone 0,14/0,20, ya sustituido) y `HEURISTICA_Y_SIMULACION.md` (perfiles con laterales).

## c) Falta, en orden

```powershell
cd C:\RobotInteligente4WD_wt\Parametros
$py = "C:\RobotInteligente4WD\.venv\Scripts\python.exe"
& $py -m unittest tests.test_m10_parametros          # 44 OK esperadas
& $py scripts\check_software.py --output evidencias\fase12_parametros\suite   # ~12 min
# Si fallan test_window_close_stops_runner o test_original_survives_perception_failure_and_expires:
& $py -m unittest tests.test_integration_app   # reintentar hasta 3 veces; reportar
```

1. Revisar el resumen de la suite (`unittest_summary.json`). La línea base es 1024 ejecutadas sin fallos; ahora se esperan unas 1068.
2. Escribir los dos documentos del apartado b. El procedimiento: base a 75°, figura en la punta de la garra, capturar un fotograma y anotar el bbox (y `area_ratio`), 3 veces por figura; después ejecutar `scripts/proponer_agarre_desde_capturas.py`. Añadir también la medición del HFOV.
3. Añadir las notas M10 a los documentos del apartado b y declararlos como archivos de otros dueños.
4. Hacer commits finales en español con rutas explícitas y `git push origin feat/fase-12-parametros`.
5. Redactar el informe final (§5 del prompt) con niveles de evidencia.

## d) Decisiones y restricciones

- **No tocar** `ai/`, `training/` ni `models/` (los usa M2e), ni el firmware ni el dataset.
- Nunca `git add .`. Sin force push. Sin merge a `main`.
- `grip_close_angle_by_shape` = `heuristic.grip_contact_deg`; no se crea una clave duplicada.
- Sin HFOV medido no se inventa la conversión: la zona muerta angular queda inactiva y se conserva `fuzzy.dead_zone`.
- Los laterales quedan solo para el modo manual.
- El archivo puede conservar base.max > 90, pero Python nunca ordena más de 90.
- Archivos editados de otros dueños, a declarar en el informe: `app/config.py`, `app/autonomy_config.py`, `app/autonomy_integration.py`, `app/application.py`, `control/autonomy.py`, `control/command_dispatcher.py`, `ui/tabs/manual.py`, `ui/tabs/configuracion.py`, los dos JSON de ejemplo y `tests/test_integration_cycle.py`.

## e) Riesgos y lo que NO puede afirmarse

- Nada de M10 está probado físicamente: ni la secuencia 35→75, ni el agarre, ni la zona muerta en el robot real.
- El asentamiento es evidencia de tiempo, no de posición. Cerrar la garra no confirma el agarre.
- `grip_roi`, `x_target`, `size_norm_grip` y `camera_hfov_deg` siguen sin medir; sin ellos no hay autonomía en hardware.
- El resultado de la simulación depende de un HFOV ficticio de 60° y de interpolar la tabla linealmente.
- La suite completa posterior a los cambios **no se ha verificado**.
- P0 (rueda al encender) sigue abierto.
