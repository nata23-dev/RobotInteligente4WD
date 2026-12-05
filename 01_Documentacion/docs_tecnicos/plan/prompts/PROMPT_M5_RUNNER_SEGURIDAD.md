# PROMPT M5 — Runner de autonomía, propietario de sesión y seguridad del despachador

> Un agente = un worktree = una rama. **Este es el módulo más sensible del proyecto: toca el despachador y la seguridad.** Prioriza seguridad y pruebas sobre funcionalidad.

---

## 0. Rol y regla de oro

Eres un ingeniero sénior de Python, sistemas concurrentes y seguridad de robots. En **Robot Inteligente 4WD** vas a implementar el **Runner de autonomía** (único módulo autónomo con E/S) y el **mecanismo de propietario exclusivo de sesión** en el despachador existente.

**Regla de oro:** nada de lo que hagas puede debilitar STOP global, desarmado, heartbeat, watchdog, caducidad de sesiones, límites de movimiento/servos, interlocks, recuperación 03.3-C ni la exclusión de órdenes manuales. No se reenvía ninguna orden de movimiento fallida. No se rearma automáticamente. Una orden aceptada no prueba movimiento físico; un ángulo solicitado no es una posición medida; cerrar la garra no confirma agarre. Si una prueba existente choca con tu diseño, **no la debilites**: conserva su propósito con una prueba más estricta y documéntalo.

## 1. Contexto

- Repo y base: rama **`feat/fase-04-base`** (contiene M1 contratos, M0 y M0b; SHA vigente `ff98dfd`, repórtalo). Rama nueva: `feat/fase-07b-autonomia`. Worktree `C:\RobotInteligente4WD_wt\M5`:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M5 -b feat/fase-07b-autonomia origin/feat/fase-04-base
```
- Lee **antes de programar** (son tu especificación): `CLAUDE.md`; `docs/CONTRATOS_INTEGRACION.md` (normativo, **contratos congelados v1**; no los cambies); `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` secciones **3.5, 4.1–4.5 y 5·M5**; `docs/COMUNICACIONES_Y_RECUPERACION.md`; `docs/CONTRATO_API.md`.
- Estrategia v3: primera versión con figuras rojas; no afecta a este módulo (el destino sale de la forma, no del color).
- Python 3.12, sin dependencias nuevas. Intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe`, sin `pip install`. Suite `unittest` con `scripts/check_software.py`. Verifica la cifra base antes de editar (**447 pruebas en verde** en la base fusionada; si no ves 447 en verde, detente y repórtalo). Comentarios y mensajes en español.
- **No leas `config.local.json`**; las pruebas usan configuraciones y datos temporales o sintéticos. **No hay hardware ni robot:** todo se prueba con simuladores/espías del firmware (ya existen en `tests/` los patrones de loopback; reutilízalos).

## 2. Propiedad de archivos

Eres **único dueño** de: `control/autonomy.py` (nuevo), `control/command_dispatcher.py`, `control/safety.py`, `control/controller.py`, `app/models.py` **solo para añadir campos opcionales con valor por defecto a `Command`**, `tests/test_autonomy*.py` (excepto `tests/test_autonomy_config.py` y `tests/test_autonomy_publication_audit.py`, que son de M1; no los edites), `tests/test_dispatcher.py` (modificaciones documentadas), `docs/AUTONOMIA_RUNNER.md`.
**Prohibido:** `app/application.py`, `ui/**`, `app/contracts.py`, `app/autonomy_config.py`, `app/pulse_table.py`, `ai/**`, `dataset/**`, firmware, `hardware/**` (salvo lectura), `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`. Si necesitas un cambio en un archivo ajeno, **repórtalo** en el informe; no lo hagas.

## 3. Verificación previa obligatoria (comprueba y reporta; el plan v2 §4.1 lo describe pero verifícalo en el código)

1. `Dispatcher._execute("arm")` solo arma si `safety.mode == "manual"`.
2. El heartbeat sale de `Dispatcher._run` como `Command("heartbeat")` (propietario `manual`) y pasa por `Safety.require`.
3. `Safety.require` exige `owner == self.mode` **y** `owner == "manual"`.
4. `Dispatcher.seq` es el único contador (se reinicia al armar). STOP no pasa por la cola ni por `require`.
5. `Controller.change_mode` hace `stop()/invalidate()`; `Controller.tick` renueva `controller_at`; `Controller.start_autonomous` lanza `NotImplementedError`.
6. `tests/test_dispatcher.py::test_modes_are_exclusive` exige que en modo `dataset` no se arme y que `start_autonomous()` lance `NotImplementedError`. **Conserva su propósito** (ver 4.6).
7. Cómo se identifican y validan los patrones (`config["patterns"]`, diez patrones, seis básicos) y los límites de servos.
8. Cómo consumen hoy `Command.owner` los llamadores (UI, `Controller.drive`).

## 4. Qué implementar

### 4.1 Propietario exclusivo de sesión (despachador/seguridad/controlador) — plan v2 §4.2
Implementa **exactamente** ese diseño: `Safety.session_owner` (fijado solo al aceptarse un `arm`; `None` en **todas** las rutas de `invalidate()`), mapa `OWNER_FOR_MODE` (`manual→manual`, `automatico→autonomo`, `dataset→ninguno`), `Safety.require` con `owner == session_owner` y `OWNER_FOR_MODE[mode] == owner`, exclusión mutua manual/autónomo con STOP siempre operativo, heartbeat con el propietario de la sesión (mismo `seq` único), campo opcional `Command.authorization`, cambio de modo que cancela autorización y Runner **antes** de cambiar el modo, y sin rearmado automático tras pérdida de enlace/recuperación 03.3-C.

### 4.2 Autorización de armado autónomo (un solo uso)
`Controller.authorize_autonomous_arm(...)` emite una autorización **de un solo uso**, ligada a la generación vigente, con caducidad (`limits.arm_authorization_ttl_s`), que la UI solicita tras confirmación explícita del operador. El despachador la **consume** al armar. Para armar como `autonomo` se exige además `gate_report(...)` con `allowed=True` (usa `app/autonomy_config.py` tal cual, con las **claves de runtime normativas** de `docs/CONTRATOS_INTEGRACION.md` §5.1: `sesion_armada`, `estado_remoto_fresco`, `video_fresco_camara_real`, `sin_captura_dataset`, `sin_stop_pendiente`, `confirmacion_ui`, `p0_contenido`; falla cerrada). **El Runner nunca recibe la capacidad de armar ni de emitir autorizaciones**; tampoco `verify` ni `release`.

### 4.3 Salud del Runner
Durante una sesión autónoma, `Controller.tick` solo renueva `controller_at` si el Runner reportó actividad en los últimos ≤ 1 s (el Runner reporta también mientras espera, cada ≤ 100 ms). Un Runner colgado deja caducar el lease y el supervisor existente detiene la sesión.

### 4.4 Runner (`control/autonomy.py`)
Un hilo, cancelable, **con E/S solo a través de `MotionPort`/`ObservationPort` de `app/contracts.py`**. **La heurística y la difusa se inyectan** (ellas las desarrollan M4 y M3 en paralelo; no existen aún):
```python
decide: Callable[[Percept | None, ActuationOutcome | None, float], Decision]      # M4 (BehaviorStage/Decision de contracts)
fuzzy:  Callable[[FuzzyInput], FuzzyOutput]                                       # M3
```
Define en tu módulo los `Protocol` de ambos y prueba con **dobles deterministas** (guiones de decisiones y salidas). No importes `ai/heuristics.py` ni `ai/fuzzy.py`.

Ciclo por pulso: obtener `Percept` fresco (`max_percept_age_s`, misma generación/procedencia) → `decide` → si `MOVE`: construir `FuzzyInput` (con `min_effective_ms` de `PulseTable`, `caps`, `last`) → `fuzzy` → si `status == "mover"`: resolver el patrón **por nombre desde `config["patterns"]`** (única fuente de verdad; solo los seis `CORE_PATTERNS` en v1), validar `ms` contra `caps.max_ms`, `limits.global_max_ms` y los presupuestos por etapa → `submit_drive` → esperar fin lógico → **retroalimentación visual** (4.5) → `ActuationOutcome` → volver a `decide`. Estados `zona_muerta`/`en_rango`/`precision_insuficiente`/`sin_datos` ⇒ **no se mueve** y se informa a `decide`. Servo: `ENABLE_SERVO`/`SERVO` con las esperas del firmware (≤ 2° por 65 ms, 200 ms final, 800 ms de activación; peor caso si no hay referencia aceptada); evidencia siempre `solo_tiempo`; **nunca** se declara agarre. Presupuestos: `max_pulses_per_stage`, `max_ms_per_stage`, `cycle_timeout_s`, `max_no_effect`, `max_consecutive_rejections` (2 rechazos ⇒ aborto), `max_lost_frames`. **No hay reenvío automático** de una orden rechazada o con tiempo agotado.

### 4.5 Retroalimentación visual (plan v2 §3.5) — un pulso se observa solo si el frame cumple TODO
1. **Tiempo:** `received_at ≥ t_ack + ms + settle + L_cam` (valores de `visual_feedback`; marcados no calibrados mientras no lo estén).
2. **Identidad:** misma generación y revisión visual, `frame_id` mayor, track reasociado explícitamente.
3. **No congelado:** `content_digest` distinto del previo cuando se esperaba movimiento; ≥ `frozen_frames` idénticos ⇒ `video_congelado` y aborto.
4. **Reposo visual:** dos frames válidos consecutivos con desplazamiento del objetivo < `rest_epsilon`.
Sin esos requisitos no se ordena otro movimiento. Si alguna calibración visual sigue en `warnings` del `gate_report` (modo `propuesta`), añade la nota **`retroalimentacion_no_calibrada`** (`UNCALIBRATED_FEEDBACK_NOTE`, decidido por `needs_uncalibrated_note`) a **todo** `ActuationOutcome` producido. Un ACK sin desplazamiento ⇒ `sin_efecto`; objetivo perdido ⇒ `objetivo_perdido`; una estimación visual no se presenta como medición física.

### 4.6 Modos (plan v2 §4.4)
`off`, `sombra` (puerto de **solo lectura**; cero llamadas a `submit_*` y a `stop`; no toca `controller_at`; no afecta a una sesión manual ajena; solo registra "habría abortado"), `simulacion` (solo con `config["simulation"] = True`), `propuesta` (un pulso **por confirmación humana**; **justo antes de enviar** se revalidan percepción, generación, estado remoto, STOP, modo y compuertas; la aprobación es de un solo uso, caduca en `approval_ttl_s` y no autoriza el siguiente pulso), `hardware` (compuertas completas). Un aborto jamás actúa sobre una sesión que no pertenece al Runner; todo aborto es **terminal** y no se reanuda tras reconexión.

### 4.7 `start_autonomous` y la prueba existente
Mantén el comportamiento por defecto bloqueado con `autonomy.mode = "off"`. Si cambias el tipo de excepción, **conserva el propósito de `test_modes_are_exclusive`**: en modo `dataset` no se arma ni se inicia autonomía, y añade pruebas más estrictas. Documenta cada modificación de `tests/test_dispatcher.py` en el informe.

### 4.8 Telemetría
`CycleRecord` (de `app/contracts.py`) en JSONL bajo `logs/` con modo, procedencia, etapa, resumen de decisión/traza difusa/resultado y tiempos; sin credenciales, sin imágenes.

## 5. Pruebas obligatorias (plan v2 §4.5, todas con simulador de firmware/espías, sin hardware)
**Armado y propietario:** arm manual idéntico al actual; arm autónomo rechazado sin autorización / caducada / reutilizada / de otra generación / con modo incompatible / sin `hardware_allowed` / con `gate_report` bloqueado; el Runner no puede armar (el puerto no lo expone y un despachador espía no recibe `arm`/`verify`/`release`); heartbeat con propietario correcto y `seq` estrictamente creciente sin reinicio; exclusión manual↔autónomo con STOP operativo; cambio de modo ⇒ parada inmediata, `session_owner = None`, Runner cancelado, autorización invalidada; sin rearmado tras pérdida de enlace; lease caducado por Runner colgado; STOP durante la espera del Runner sin órdenes posteriores.
**Retroalimentación:** latencia variable; frames atrasados; frames congelados; cambio de generación y de revisión visual; pérdida del objetivo; clasificación atrasada; ACK sin desplazamiento; orden rechazada (no se reenvía; 2 rechazos consecutivos abortan); `actuators_busy`; caducidad de heartbeat; asentamiento de servo y ausencia de retroalimentación de posición; nota `retroalimentacion_no_calibrada`.
**Modos:** sombra con cero llamadas a `submit` y a `stop`; propuesta con revalidación posterior a la confirmación y aprobación de un solo uso; simulación solo con simulación activa; hardware bloqueado por defecto.
**Propiedades:** con secuencias aleatorias de percepciones/salidas difusas, nunca se emite una orden con percepción obsoleta o de otra generación (I1), nunca una segunda orden sin `ActuationOutcome` válido (I2), todo `ms` ≤ tope y acumulado ≤ presupuesto (I7), todo aborto es terminal (I5), la reconexión no reanuda (I6).
**Regresión:** las pruebas existentes pasan; las modificadas se justifican una por una.

## 6. Restricciones y casos límite
Sin dependencias nuevas; sin red; sin hardware; no cambiar firmware, protocolo ni pines. Condiciones de carrera: cambio de modo durante un pulso, STOP simultáneo a `submit`, doble confirmación humana, autorización duplicada, reloj monótono, excepciones en `decide`/`fuzzy` (⇒ aborto seguro, no reintento), `Future` que nunca completa (⇒ timeout y aborto), cierre de la aplicación con Runner activo (⇒ stop y hilo terminado sin bloquear el cierre).

## 7. Evidencias, documentación y Git
- Suite completa **antes** y **después** (`scripts\check_software.py --output evidencias\fase07b_M5\final_checks`), `compileall`, `pip check`, `scripts/audit_publication.py`, Gitleaks si está disponible.
- `docs/AUTONOMIA_RUNNER.md` en español: diagrama del ciclo, estados, compuertas, puertos inyectados (`decide`/`fuzzy`) para que M6 los cablee, y tabla de pruebas.
- Un solo commit en español (sugerido: `feat: runner de autonomia y propietario exclusivo de sesion`), sin force push, sin tocar `main`. Publica solo `feat/fase-07b-autonomia` si todo pasa; si no puedes publicar, déjala local e indícalo (el usuario ejecuta el `git push`).

## 8. Criterios de aceptación
- [ ] Propietario exclusivo, autorización de un solo uso y exclusión manual↔autónomo probados; STOP intacto.
- [ ] El Runner no puede armar, verificar ni liberar (probado con espía).
- [ ] Retroalimentación visual con las cuatro condiciones y la nota de no calibrado.
- [ ] Modos `off`/`sombra`/`simulacion`/`propuesta`/`hardware` con la semántica exacta; sombra no emite nada.
- [ ] Sin reenvío automático; abortos terminales; sin rearmado.
- [ ] Heurística y difusa inyectadas (ninguna importada); contratos de M1 sin cambios.
- [ ] Pruebas existentes verdes (modificaciones justificadas) + nuevas; `compileall`/`pip check`/auditor limpios.
- [ ] `git diff` solo en tus archivos (y los campos opcionales de `Command`).

## 9. Informe final obligatorio
1. SHA base, SHA del commit, rama, worktree, `git status`. 2. Archivos creados/modificados y **líneas exactas** en `app/models.py`, `control/*.py` y `tests/test_dispatcher.py`. 3. Suite antes/después, `compileall`, `pip check`, auditor, Gitleaks. 4. Resultado de cada verificación previa (§3) y discrepancias. 5. Decisiones y desviaciones justificadas. 6. Nivel de evidencia de cada afirmación (*implementado / revisado por código / probado con simulador de firmware / pendiente*); **no afirmes nada físico**. 7. Interfaces que M6 debe cablear. 8. Riesgos de seguridad residuales y qué comprobaciones físicas (P0–P6) siguen pendientes.
