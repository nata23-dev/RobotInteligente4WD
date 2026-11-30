# PROMPT M6 — Integración: Runner + difusa + heurística + percepción en la aplicación, pestaña Automático y bitácora

> Un agente = un worktree = una rama. **Este módulo une M3, M4 y M5.** Es el que se verá en la demostración. Prioridad: (1) que el ciclo completo corra de extremo a extremo **en simulación** con los componentes reales; (2) que la pestaña Automático lo muestre con honestidad; (3) que la bitácora quede al día. Seguridad por encima de funcionalidad.

---

## 0. Rol y regla de oro

Eres un ingeniero sénior de Python, integración de sistemas, concurrencia e interfaces Tkinter. Ya existen, probados **solo en simulación o con fixtures**, estos módulos: contratos v1 (M1), difusa (M3), heurística + percepción fusionada + mundo simulado (M4) y Runner + propietario de sesión (M5). Tu trabajo es **cablearlos en la aplicación real**, corregir los fallos de integración conocidos y dejar una demostración ejecutable.

Reglas de oro: no debilites ningún mecanismo de seguridad (STOP global, desarmado, heartbeat, watchdog, lease, propietario de sesión, autorización de un solo uso, compuertas); **nunca** presentes simulación como evidencia física; **nunca** inventes clasificaciones, confianzas ni calibraciones; el modo `hardware` **no se expone en la interfaz** en esta fase; con `autonomy.local.json` ausente el sistema queda en `mode: "off"`.

## 1. Contexto y punto de partida

- Rama **`feat/fase-08a-integracion`**, worktree `C:\RobotInteligente4WD_wt\M6`. **Ya contiene** las fusiones locales de `feat/fase-06-difusa`, `feat/fase-07b-autonomia` y `feat/fase-07a-heuristica` sobre `feat/fase-04-base` (suite verificada por el usuario: **699 pruebas en verde**). Comprueba con `git log --oneline --graph -8` que existen los tres merges; **repite la suite antes de editar** y reporta la cifra (si no son 699 en verde, detente y repórtalo). La rama aún **no está publicada**: se publica al final con `git push -u origin feat/fase-08a-integracion:feat/fase-08a-integracion`.
- Lee **antes de programar**: `CLAUDE.md`; `docs/CONTRATOS_INTEGRACION.md`; `docs/AUTONOMIA_RUNNER.md` (**§7 es tu especificación de cableado**); `docs/LOGICA_DIFUSA.md` (§8 configuración); `docs/HEURISTICA_Y_SIMULACION.md`; `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` (M6, §3.5, §4); `app/application.py` (`Application._compose`, `command`, cierre, `vision_guard`); `ai/vision.py` (`VisionWorker.latest`, `revision`); `ai/percept.py` (`PerceptBuilder`); `control/controller.py` (`configure_autonomy`, `start_autonomous`, `autonomy_snapshot`, `gate_report`); `ui/tabs/automatico.py` (pestaña actual, solo percepción), `ui/main_window.py`, `ui/theme.py`, `ui/components/widgets.py`.
- Estado de la estrategia (v3): primera versión funcional **solo con figuras rojas**. **La CNN (M2) todavía no existe**: con cámara real no hay modelo, así que todo `TrackShape` de la cámara real es `sin_modelo` y **la heurística no puede llegar a RECOGER**. Eso es correcto y debe mostrarse como tal ("Sin modelo CNN"). En simulación, el `SimulatedShapeSource` de M4 aporta las clasificaciones (rotulado como doble de prueba, no como resultado de la CNN). Deja el punto de enganche para M2 (sección 4.3).
- Python 3.12; intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe`; sin dependencias nuevas; `unittest`. Comentarios y mensajes en español. No leas `config.local.json` ni `autonomy.local.json`; las pruebas usan configuraciones temporales y sintéticas.

## 2. Propiedad de archivos y excepciones autorizadas

**Único dueño de:** `app/application.py`, `ui/**` **excepto** `ui/dataset_review.py` y el gancho de `ui/dataset_advanced.py` (de M0b), `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`, `docs/plan/README.md`, `docs/ARQUITECTURA.md`, `docs/INTEGRACION_AUTONOMIA.md` (nuevo), `scripts/run_simulated_cycle.py` (nuevo), `tests/test_integration_*.py` (nuevos) y los archivos de pruebas de UI que necesites.

**Excepciones autorizadas, mínimas y justificadas en el informe (cada una con prueba propia y sin tocar nada más del archivo):**
- E1. `control/autonomy.py`: **proximidad de marcadores** (ver 3.1). Hoy `_find` devuelve `proximity=None` para marcadores y la difusa responde `sin_datos` en el perfil `marcador`, bloqueando TRANSPORTAR y DEPOSITAR.
- E2. `ai/heuristics.py`: **solo** añadir a `default_config`/`validate_config` la clave opcional `marker_size_norm_far` (valor por defecto `None`) y exponerla para E1. Nada más de ese archivo.

**Prohibido:** `app/contracts.py` (contratos v1 congelados), `app/autonomy_config.py`, `control/safety.py`, `control/command_dispatcher.py` y el resto de `control/**`, `ai/fuzzy*.py`, `ai/percept.py`, `simulation/**`, `dataset/**`, firmware, `hardware/**`. Si necesitas un cambio ahí, **repórtalo con propuesta**; no lo hagas.

## 3. Correcciones de integración conocidas (hazlas primero, cada una con prueba)

**3.1 Proximidad de marcadores (E1+E2).** Define la proximidad de un marcador como `clamp((size_norm − marker_size_norm_far) / (marker_deposit_size_norm − marker_size_norm_far), 0, 1)`, usando la clave de **rango de depósito del marcador** que M4 definió (compruébala en `ai/heuristics.py::default_config`; el informe de M4 la llama «rango de depósito del marcador») y la nueva `marker_size_norm_far`. Si cualquiera es `None` o `far ≥ deposit` ⇒ proximidad `None` (con cámara real eso deja la difusa en `sin_datos`: **bloqueo correcto hasta calibrar**, igual que `grip`). Pruebas: la proximidad crece al acercarse el marcador; valores límite; configuración inválida; `None` sin calibrar.

**3.2 Valores de ejemplo para simulación.** Crea un constructor `simulation_autonomy_config()` (en tu código de integración, **no** en `app/autonomy_config.py`) que produzca una configuración de autonomía válida para el modo `simulacion` con valores de ejemplo de `grip` (`size_norm_far`, `size_norm_grip`, `x_target`), de `heuristic` (plan de garra, plan de depósito, rango del marcador, `marker_size_norm_far`) y de `classifier` (`min_crop_px`), **marcados `ejemplo_simulacion`** y coherentes entre sí. Nunca se escribe en `autonomy.local.json` y nunca se usa con `provenance="camara_real"`. Con cámara real y estos valores en `None`, el sistema debe quedarse en `WAIT`/`sin_datos` (ya es el comportamiento de M4/M5; añade la prueba de integración que lo demuestre).

**3.3 Gancho `on_not_executed` y PAUSADO.** M4.1 ya implementó el gancho y `PAUSADO ⇒ ABORT`. Comprueba en una prueba de integración con el Runner real que (a) una difusa que no mueve (`zona_muerta`) no deja al ciclo en espera indefinida, (b) un cambio de generación termina el ciclo de inmediato con un solo STOP propio y **sin reanudar**.

**3.4 Coherencia de umbrales.** Verifica y documenta que los umbrales de alineación de M4 (|ex| ≤ 0,15 y banda ampliada) son compatibles con la zona muerta de M3 (entrada 0,06 / salida 0,12) y con `grip.x_target`; si detectas un ciclo que oscila o se queda parado por incompatibilidad, **repórtalo con el caso reproducible** y ajusta solo valores de ejemplo de simulación (no los de M3/M4).

## 4. Cableado en `app/application.py`

**4.1 Configuración.** En `_compose`: `autonomy_config.load(app_simulation=config["simulation"])` (ausente ⇒ `off`); tabla de pulsos: `PulseTable.load(ruta)` si el archivo existe y es válido, `PulseTable.placeholder()` **solo** con `config["simulation"] is True`, y en otro caso `None` (sin tabla medida no hay movimiento autónomo real; ya lo bloquea la compuerta). `controller.configure_autonomy(autonomy, pulse_table, runtime_probe, telemetry)` con una `runtime_probe` que devuelve **únicamente** los hechos que la aplicación conoce y que M5 acepta: `video_fresco_camara_real` (video vivo, `Frame.source == "camara_real"` y frescura), `sin_captura_dataset` (`capture_lock` libre y modo ≠ dataset) y `p0_contenido` (**siempre `False`** hasta que el usuario lo marque tras diagnosticar P0 físicamente: expón la bandera como configuración privada explícita, nunca por defecto). Un fallo de configuración debe degradar a `off` con un evento claro, **nunca** impedir que la aplicación abra ni relajar nada.

**4.2 Puerto de observación (`ObservationPort`).** Implementa un adaptador `VisionObservationPort` que: toma `VisionWorker.latest` (el último `Result`), construye el `Percept` con **`PerceptBuilder`** (una vez por `(generation, frame_id)`, memoizado y seguro entre hilos; el constructor tiene estado, no lo llames dos veces con el mismo fotograma), calcula `content_digest` (huella corta de una miniatura en grises del fotograma normalizado; sin ella M5 trata el video como no verificable), usa `time.monotonic()` (mismo reloj que `received_at`) y la procedencia vía `provenance_from_frame_source(frame.source)`. Los `TrackShape` vienen de un proveedor inyectable `shapes_provider(percept_inputs) -> Mapping[int, TrackShape]` (ver 4.3).

**4.3 Enganche para la CNN (M2) y proveedor de formas.** Define el `Protocol` `ShapeProvider` con una implementación por defecto `NoModelShapes` (todo `sin_modelo`, **sin inventar nada**) y otra de **simulación** que envuelve `SimulatedShapeSource` de M4. M2 sustituirá la primera por el consenso real. No implementes ningún clasificador.

**4.4 Ciclo de vida.** `Application.start_autonomy(mode_request)` / `stop_autonomy()` (los usa la UI): construye `FuzzyController(autonomy["fuzzy"])`, `HeuristicMachine(autonomy["heuristic"])`, el puerto adecuado y llama a `controller.start_autonomous(...)`. **Simulación:** puertos `SimulatedPorts` de M4 conectados al **mismo Runner real**, al mismo `Dispatcher`+`Simulator` de firmware que usa la app cuando `config["simulation"]` está activo, de modo que se ejercite también el propietario de sesión y las compuertas; si el mundo simulado necesita sus propios puertos para el movimiento, **documenta exactamente qué parte del lazo es real y cuál simulada**. **Sombra** (cámara real): puerto de solo lectura; cero `submit`/`stop`. **Propuesta**: un pulso por confirmación humana (M5). **`hardware`: no se ofrece en la UI** y `start_autonomy("hardware")` lanza `AutonomyBlocked` (se activa por archivo con compuertas, fuera del alcance de esta fase). El cierre de la aplicación detiene el Runner (`close_hooks` de M5) sin bloquearse. Cambiar de pestaña o de modo cancela el Runner (M5 ya lo hace; no lo dupliques, compruébalo).

## 5. Prueba de extremo a extremo en simulación (lo más importante para la demo)

`tests/test_integration_cycle.py` y `scripts/run_simulated_cycle.py` (este último ejecuta un ciclo y escribe `evidencias/fase08a_M6/simulacion/ciclo_<forma>_<color>.json` con la telemetría `CycleRecord`, rotulado **simulación**). Con **componentes reales**: `Controller`+`Dispatcher`+`Simulator`, `Runner`, `FuzzyController`, `HeuristicMachine`, `PerceptBuilder`, mundo simulado y `SimulatedShapeSource`:
- Ciclo completo feliz para **cada una de las tres formas** (y al menos rojo, además de una verificación de que verde/azul no cambian el destino): BUSCAR→…→VERIFICAR→COMPLETADO; el destino depende solo de la forma; STOP propio único al terminar; sin órdenes con percepción obsoleta.
- Escenarios de fallo con el Runner real: objetivo perdido; forma incierta que nunca se confirma (no se recoge); clasificación errónea inyectada (el sistema sigue sus reglas y el escenario documenta la consecuencia); cambio de generación (aborta sin reanudar); video congelado; STOP del operador a mitad (sin órdenes posteriores); compuerta bloqueada (`hardware_allowed=False`, modo `off`); rechazo del firmware (sin reenvío; 2 rechazos abortan); presupuestos agotados.
- Sombra con cámara simulada: cero `submit` y cero `stop`.
- Con cámara real simulada por fixture **sin** valores calibrados: el sistema no se mueve y explica por qué (`geometria_de_agarre_sin_calibrar`, `sin_datos`…).
- Tiempo máximo razonable por prueba (usa reloj simulado donde puedas; las esperas reales de M5 son cortas). Si una prueba es lenta, divídela, no la debilites.
Si el ciclo feliz no completa por una incompatibilidad real entre módulos, **no ajustes los parámetros a ciegas**: reproduce, diagnostica la causa, corrige donde corresponda dentro de tu propiedad (o repórtalo) y deja el caso como prueba.

## 6. Pestaña Automático (`ui/tabs/automatico.py` y componentes)

Estilo vigente (claro, profesional, `ui/theme.py`); **la cámara sigue siendo el protagonista**; lo avanzado va a "Detalles técnicos" y a Configuración/Diagnóstico. **No inventes información** para embellecer. Contenido mínimo:
- **Selector de modo** `off / sombra / simulación / propuesta` (sin `hardware`). Cambiarlo con autonomía activa la detiene primero. `simulación` solo habilitado con la aplicación en simulación; `propuesta` solo si las compuertas no lo bloquean.
- **Panel de estado:** etapa actual (la franja "1 Buscar … 8 Verificar" resalta la etapa vigente), objetivo y su **forma/confianza solo si existe `TrackShape` confirmada con modelo válido; si no, "Sin modelo CNN"** (nunca una forma o porcentaje inventado), última decisión (`reason`), salida difusa (patrón, ms, estado) y presupuestos consumidos, `procedencia` visible (cámara real / simulación) y el nivel de la evidencia ("Simulación" rotulado en modo simulación).
- **Compuertas:** `gate_report` con bloqueos y avisos en español claro (por ejemplo "Sin tabla de pulsos medida", "Geometría de agarre sin calibrar", "P0 sin diagnosticar"), y la nota `retroalimentacion_no_calibrada` cuando aplique.
- **Acciones:** `Iniciar` (según modo; en `propuesta` exige la confirmación explícita y usa `authorize_autonomous_arm(True)`/`arm_autonomous`), `Aprobar`/`Rechazar` propuesta (un pulso por aprobación), `Pausar` (si no hay semántica segura, deshabilítalo con tooltip; no lo finjas) y **`Detener` = STOP global siempre operativo**, también durante cualquier espera. Los botones reflejan el estado real (`autonomy_snapshot`), no un estado supuesto.
- **Telemetría en vivo** no bloqueante del hilo de Tkinter (actualización por eventos de la cola de la aplicación, como el resto de pestañas); mensajes de error claros; sin excepciones sin capturar.
- **Opcional (solo si el resto está listo):** vista cenital minimalista del mundo simulado (un `Canvas`, sin dependencias) mientras corre la simulación.
Pruebas de UI en la línea de las existentes (sin ventana real cuando sea posible): creación sin errores; botones deshabilitados según estado; texto "Sin modelo CNN" cuando no hay `TrackShape` confirmada; `hardware` ausente del selector; STOP llama al despachador; el cierre de la ventana detiene el Runner.

## 7. Documentación y bitácora

- **`ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`:** **conserva todo el conocimiento anterior** y **añade** una sección nueva con: fases y módulos M0–M6 (qué hace cada uno, commit y nivel de evidencia: *implementado / revisado por código / probado en simulación / probado con fixtures / probado físicamente / pendiente*), suites (447 → 699 → la tuya), decisiones (rojo incremental, grises, propietario de sesión, difusa, heurística sin barrido a ciegas, VERIFICAR visual, hardware fuera de la UI), configuración nueva (`autonomy.local.json`, secciones `fuzzy`/`heuristic`), limitaciones y **pendientes físicos P0–P6 sin cambios** (no marques nada como resuelto), estado de la CNN (M2 pendiente), y el plan restante. No afirmes nada físico.
- `docs/INTEGRACION_AUTONOMIA.md`: diagrama del lazo integrado, qué parte es real y cuál simulada, cómo ejecutar `scripts/run_simulated_cycle.py`, cómo se enchufará M2, y la tabla de correcciones de integración 3.1–3.4 con su prueba.
- `docs/plan/README.md`: tabla de estado actualizada (M0, M0b, M1, M3, M4 [17b0759 + 79e3164], M5 [8d67768], M6 con tu SHA).
- `docs/ARQUITECTURA.md`: actualiza la mención obsoleta a `FuzzyControl`.
- Registra en el informe qué comandos usar para la demostración (modo simulación y modo sombra).

## 8. Restricciones y casos límite

Sin dependencias nuevas; sin red; sin tocar hardware real ni firmware; no cambiar contratos. Condiciones de carrera: cierre de la aplicación con Runner activo; cambio de modo/pestaña durante un pulso; reconfiguración de visión (`vision_revision`) a mitad de ciclo (⇒ aborto sin reanudar); doble clic en Iniciar/Aprobar; STOP simultáneo a la aprobación; cámara que se reconecta (nueva `generation`); `content_digest` ausente. Un fallo en la UI jamás debe dejar el robot armado sin supervisión: ante cualquier excepción del lado de la aplicación, STOP.

## 9. Git y evidencias

Suite completa **antes** y **después** (`scripts\check_software.py --output evidencias\fase08a_M6\final_checks`), `compileall`, `pip check`, `scripts/audit_publication.py`. **Dos commits** en español para poder entregar parcialmente si falta tiempo: (1) correcciones de integración + cableado + prueba extremo a extremo + scripts; (2) UI + documentación + bitácora. Sin force push, sin tocar `main`. Publica con `git push -u origin feat/fase-08a-integracion:feat/fase-08a-integracion` (el refspec es obligatorio: la rama sigue a `feat/fase-04-base`); si no puedes publicar, deja la rama local e indícalo.

## 10. Criterios de aceptación
- [ ] 699 pruebas verificadas antes de editar; suite final en verde con las nuevas; `compileall`/`pip check`/auditor limpios.
- [ ] Correcciones 3.1–3.4 hechas y probadas; E1/E2 acotadas; contratos y archivos prohibidos intactos.
- [ ] Ciclo completo en simulación con Runner, difusa, heurística, percepción y firmware simulado **reales**, para las tres formas; escenarios de fallo; evidencia JSON rotulada *simulación*.
- [ ] Sombra sin `submit`/`stop`; cámara real sin calibraciones ⇒ sin movimiento y con explicación.
- [ ] Pestaña Automático honesta: "Sin modelo CNN" sin modelo; `hardware` no ofrecido; STOP siempre operativo; compuertas visibles.
- [ ] Bitácora, README del plan y documentación actualizados sin perder historial; pendientes físicos intactos.
- [ ] `git diff` solo en archivos propios y en las dos excepciones autorizadas.

## 11. Informe final obligatorio
1. SHA base (merge de M3/M4/M5), SHAs de tus commits, rama, worktree, `git status`. 2. Suite antes/después, `compileall`, `pip check`, auditor. 3. Archivos creados/modificados con líneas (incluidas E1 y E2). 4. Qué parte del ciclo simulado es real y cuál simulada. 5. Resultado de cada escenario del punto 5 y las incompatibilidades que encontraste y cómo las resolviste. 6. Capturas o descripción de la pestaña Automático y comandos de demostración. 7. Nivel de evidencia de cada afirmación (**no afirmes nada físico**). 8. Qué debe aportar M2 (proveedor de formas) y qué queda pendiente físicamente (P0–P6, tabla de pulsos, geometría de agarre, plan de garra/depósito). 9. Riesgos residuales.
