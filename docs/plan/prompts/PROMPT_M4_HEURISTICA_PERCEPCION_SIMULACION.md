# PROMPT M4 — Heurística (máquina de estados), percepción fusionada y mundo simulado

> Un agente = un worktree = una rama. Módulo de **lógica pura** + un simulador numérico. Sin E/S, sin hardware, sin OpenCV en la lógica de decisión. Se desarrolla en paralelo con M3 (difusa) y M5 (Runner); no depende de ellos.

---

## 0. Rol y propósito

Eres un ingeniero sénior de Python, robótica móvil, máquinas de estados y simulación. En **Robot Inteligente 4WD** implementarás tres cosas que juntas cubren el tema de **heurística** de la materia y la parte de **procesamiento de imágenes** que alimenta la decisión:

1. **`ai/percept.py`** — fusiona lo que ve la visión (detecciones HSV con seguimiento, marcadores ArUco) y el consenso de forma de la CNN en un **`Percept`** de contratos v1 (un fotograma, una identidad).
2. **`ai/heuristics.py`** — máquina de estados pura que decide la **etapa** y emite un **`Decision`** (sin duraciones: eso lo hace la difusa).
3. **`simulation/`** — mundo simulado **numérico, sin renderizado**, que permite probar el ciclo completo sin robot (nivel de evidencia: *simulación*, nunca física).

Regla de oro: **nunca se recoge una figura cuya forma no esté confirmada** (defensa en profundidad), y **nunca se ordena una segunda acción sin resultado de la anterior**. Todo aborto es terminal.

## 1. Contexto

- Rama nueva: **`feat/fase-07a-heuristica`**, desde `origin/feat/fase-04-base` (SHA `ff98dfd` o posterior; repórtalo). Worktree:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M4 -b feat/fase-07a-heuristica origin/feat/fase-04-base
```
- Lee **antes de programar**: `CLAUDE.md`; `docs/CONTRATOS_INTEGRACION.md` (normativo, **contratos v1 congelados**; no los cambies); `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` **§3.1–3.5 y M4**; `docs/plan/PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md` (primera versión solo rojo); `app/contracts.py` (`Percept`, `TargetEstimate`, `MarkerEstimate`, `TrackShape`, `ObservationIdentity`, `Decision`, `BehaviorStage`, `ActionKind`, `MotionCaps`, `ServoIntent`, `ActuationOutcome`, `PROFILES`); `app/contract_adapters.py::destination_for_shape`; `ai/perception.py` (`ObjectDetection`, `Marker`, `Tracker`, `Perception.process`); `app/models.py` (`Observation`, `Frame`); `app/pulse_table.py` (`PulseTable.placeholder()` y `predict`, para el simulador); `app/autonomy_config.py` (secciones `heuristic`, `grip`, `classifier`, `limits`); `app/config.py` (`servos`, `grip_roi`, `aruco`).
- `ai/heuristics.py` hoy solo contiene un `Stage` enum de marcador de posición; los contratos v1 ya definen `BehaviorStage`. Comprueba con `git grep` quién usa `ai.heuristics.Stage` (según `docs/CONTRATOS_INTEGRACION.md` nadie salvo menciones) y deja `Stage` solo si hay consumidor; si no, retíralo y explícalo.
- Python 3.12; intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe`; **sin dependencias nuevas** (stdlib + NumPy; `cv2` solo se usa para tipos ya existentes de `ai/perception.py`, y la lógica de decisión no lo importa). Suite `unittest`; **línea base 447 pruebas en verde en `feat/fase-04-base`**: verifícala antes de editar. Comentarios y mensajes en español. No leas `config.local.json`; todo con datos sintéticos.

## 2. Propiedad de archivos

Eres **único dueño** de: `ai/heuristics.py`, `ai/percept.py` (nuevo), `simulation/**` (nuevo paquete), `tests/test_heuristics.py`, `tests/test_percept.py`, `tests/test_simulation_*.py`, `docs/HEURISTICA_Y_SIMULACION.md` (nuevo).
**Prohibido tocar:** `app/**`, `ai/fuzzy*.py`, `ai/perception.py` (solo lectura), `ai/classifier.py`, `control/**`, `ui/**`, `dataset/**`, firmware, `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`. Cambios ajenos: **repórtalos**.

## 3. `ai/percept.py` — percepción fusionada (lógica pura, reloj como argumento)

```python
class PerceptBuilder:                       # con estado mínimo para contar frames consecutivos por track
    def __init__(self, x_target: float = 0.5, grip_roi: tuple = ..., min_confirmed_frames: int = ...): ...
    def build(self, observation: Observation, provenance: str, shapes: Mapping[int, TrackShape],
              content_digest: str | None = None) -> Percept: ...
    def reset(self) -> None
```
- **Identidad:** `ObservationIdentity(generation=observation.generation, frame_id, vision_revision, received_at=observation.received_at, provenance, content_digest)`. `received_at` es el de **recepción en la PC**, no el de captura. La procedencia viene del llamador (usa `provenance_from_frame_source` de contratos si te dan `Frame.source`).
- **`TargetEstimate`** por cada `ObjectDetection` con `track_id` no nulo y `valid`: `ex = (cx − x_target·W) / (W/2)` con `W` = ancho de `observation.dimensions` y `x_target` configurable (por defecto 0,5 = centro; está **sin calibrar** y la compuerta de configuración ya lo avisa), recortado a [−2, 2]; `size_norm = sqrt(area_ratio)` (= `apparent_size`) recortado a [0, 1,5]; `bottom_y = (y + h)/H` en [0, 1]; `in_grip_roi` = centroide dentro de `grip_roi` (rectángulo normalizado de `config["grip_roi"]`); `confirmed_frames` = fotogramas **consecutivos** que el track lleva visible y `confirmed` (lo cuenta tu `PerceptBuilder` por `(generation, vision_revision, provenance, track_id)`; se reinicia al cambiar el ámbito o perder el track); `color` = el del detector HSV (informativo; **no interviene en el destino**).
- **`TrackShape`:** se recibe de fuera (consenso de la CNN, módulo M2/M6). Para un track sin consenso, `build` crea un `TrackShape` de estado **`sin_modelo`** (modelo y etiqueta nulos, `sources=()`, `frames_seen=0`) en el ámbito del fotograma. **Jamás inventes etiquetas ni confianzas.** Si el `TrackShape` recibido pertenece a otro ámbito o track que el del fotograma, se descarta y se sustituye por `sin_modelo` (registra el motivo en un campo de diagnóstico devuelto aparte, no en el contrato).
- **`MarkerEstimate`:** de cada `Marker`: `id`, `station`, `ex` análogo (con `x_target`), `size_norm` normalizado a [0, 1,5] (documenta la fórmula a partir de `apparent_size` y el tamaño de imagen), `valid` = `Marker.valid`.
- `perception_ms` = `observation.processing_ms`. Entrada inválida (dimensiones nulas, NaN) ⇒ `ValueError`/`TypeError` en español; **nunca** un `Percept` con valores inventados.
- Entradas de prueba: construye `Observation`, `ObjectDetection` y `Marker` sintéticos (los dataclasses ya existen); no necesitas imágenes.

## 4. `ai/heuristics.py` — máquina de estados pura

```python
@dataclass(frozen=True)
class HeuristicState: ...                      # etapa, contadores, lista negra, objetivo actual, presupuestos, plan de garra
def initial_state(config: Mapping | None = None) -> HeuristicState
def step(state, percept: Percept | None, last_outcome: ActuationOutcome | None, now: float, params: HeuristicParams) -> tuple[HeuristicState, Decision]
class HeuristicMachine:                         # envoltorio con estado para inyectar en el Runner (M5)
    def __init__(self, config: Mapping | None = None): ...
    def __call__(self, percept, last_outcome, now) -> Decision
    def reset(self)
def default_config() -> dict; def validate_config(cfg) -> dict   # sección opaca 'heuristic'; valores "sin calibrar"
```
`step` es una función **pura** (mismo estado y entradas ⇒ misma salida; sin reloj propio, sin I/O, sin `random`). `HeuristicMachine.__call__` es la firma exacta que el Runner espera: `decide(Percept | None, ActuationOutcome | None, float) -> Decision`.

**Etapas** (`BehaviorStage`): `INACTIVO → BUSCAR → RECONOCER → ALINEAR → APROXIMAR → RECOGER → TRANSPORTAR → DEPOSITAR → VERIFICAR → COMPLETADO | ABORTADO` (+ `PAUSADO`). Cada etapa emite `Decision` con `kind`, `profile` (uno de `PROFILES`: `busqueda`, `reconocimiento`, `alineacion`, `aproximacion`, `final`, `marcador`), `caps` (`MotionCaps`: `max_ms` y `allowed_patterns` por etapa, ambos configurables y **más conservadores al acercarse**), `track_id`/`marker_id`, `reason` en español y, para garra/base, `ServoIntent`. **Sin duraciones de pulso.**

**Comportamiento por etapa:**
- **BUSCAR:** espera un candidato (track confirmado por el seguimiento). **Limitación de contratos v1 que debes respetar y documentar:** `Decision(MOVE)` exige `track_id` o `marker_id`, así que **no existe barrido a ciegas**. Sin candidatos ⇒ `WAIT` con motivo `sin_candidatos`; al agotar el presupuesto de espera configurable ⇒ `ABORT` (`abort_reason="busqueda_agotada"`). Un barrido ciego requeriría ampliar el contrato (propuesta a documentar, **no implementar**). La demostración parte con la figura a la vista.
- **RECONOCER:** requiere un candidato con `confirmed_frames ≥` umbral. Si su `TrackShape` no está `confirmada`: **acercamiento de reconocimiento** (solo permitido con procedencia `simulacion` en esta fase) — patrón de avance corto, **únicamente** cuando `crop_px < classifier.min_crop_px` (si `min_crop_px` es `None`, no hay acercamiento y se espera/abandona), con presupuesto de pulsos y de milisegundos propio y cancelación estricta (objetivo perdido, ambigüedad entre tracks, estado `rechazada`/`incierta` estable, presupuesto agotado, percepción obsoleta). Un track `rechazada` entra en **lista negra** durante el ciclo. **Este acercamiento nunca autoriza `RECOGER`.** Con `provenance == "camara_real"` el acercamiento queda deshabilitado (decisión explícita de seguridad hasta que existan pruebas físicas).
- **ALINEAR:** `MOVE` con perfil `alineacion` sobre el track elegido hasta que la difusa informe `zona_muerta`/`en_rango` (el estado de la difusa llega en `last_outcome` o por la evolución de `ex`; documenta qué señal usas) y `|ex| ≤ tolerancia`.
- **APROXIMAR:** perfil `aproximacion` y luego `final` según `size_norm`/`bottom_y` frente a `grip.size_norm_far`/`grip.size_norm_grip` (si son `None` ⇒ solo simulación con valores de ejemplo marcados; con cámara real ⇒ `WAIT` `geometria_de_agarre_sin_calibrar`, **nunca** valores inventados).
- **RECOGER:** **solo si** `TrackShape.state == "confirmada"`, etiqueta ∈ `SHAPES`, **mismo `track_id`** que el objetivo elegido, `TrackShape.is_valid_for(identity, track_id, model, now, max_age_s)` verdadero, `in_grip_roi` y alineación dentro de tolerancia. Secuencia de servos (`ENABLE_SERVO` garra → `SERVO` abrir → `SERVO` cerrar) con los ángulos del **plan de garra** de la sección `heuristic` (rango real de garra 35–60°, base 35–115°; el Runner valida contra `config["servos"]`). **El plan de garra por defecto es `None`**: con `provenance == "simulacion"` se usa un plan de ejemplo marcado; con cámara real ⇒ `WAIT` `plan_de_garra_sin_calibrar`. **Cerrar la garra no confirma agarre**: tras cerrar se pasa a TRANSPORTAR solo como acción lógica, y la verificación posterior es visual (VERIFICAR).
- **TRANSPORTAR:** destino **solo por forma**: `destination_for_shape(label)` ⇒ estación ⇒ marcador cuyo `station` coincide; `MOVE` con perfil `marcador` y `marker_id`. Un marcador de otra estación **nunca** se acepta. El color no interviene en ningún punto.
- **DEPOSITAR:** al alcanzar el rango del marcador, secuencia de servo de apertura según el plan de depósito (misma regla que el plan de garra).
- **VERIFICAR:** comprobación **visual** (el objeto ya no está en la garra/ROI y/o aparece en la zona de la estación según el percepto); el resultado se declara como *verificación visual*, no física. `COMPLETADO` o nuevo ciclo según configuración (`cycles` máximo; por defecto 1).

**Invariantes obligatorias (se verifican con secuencias aleatorias de percepciones y resultados):**
I1 ninguna decisión de movimiento a partir de percepción obsoleta (`identity.age(now) > max_percept_age_s`) o de otra generación/procedencia/revisión visual que la del objetivo;
I2 ninguna segunda acción sin `ActuationOutcome` válido de la anterior (devuelve `WAIT`);
I3 `RECOGER` solo con `TrackShape` confirmada, etiqueta objetivo, mismo `track_id`, `is_valid_for(...)` verdadero e `in_grip_roi`;
I4 presupuesto de reconocimiento agotado ⇒ abandono (`ABORT` o regreso a BUSCAR con lista negra, según configuración documentada);
I5 todo `ABORT` es terminal (la máquina permanece en `ABORTADO` hasta `reset()` explícito, nunca se reanuda sola);
I6 la reconexión/cambio de generación **no reanuda** un ciclo (cambio de generación en mitad de un ciclo ⇒ `ABORT` o `PAUSADO` según etapa, documentado, jamás continuar);
I7 `caps.max_ms` ≤ tope de la etapa y la suma de `max_ms` ordenados por etapa ≤ presupuesto;
I8 el destino depende solo de la forma.
Excepciones o entradas inválidas dentro de `step` ⇒ `ABORT` seguro con motivo, nunca reintento.

**Resultados de actuación:** interpreta `ActuationOutcome.status`: `ok`; `sin_efecto` (contador; al superar `max_no_effect_heuristic` ⇒ ABORT); `sobrepaso` (permite `atras` en `caps`); `objetivo_perdido` (vuelve a RECONOCER/BUSCAR con límite de pérdidas); `rechazada`/`timeout`/`cancelada`/`video_congelado`/`frame_invalido` ⇒ ABORT o espera según la tabla que documentes (`rechazada`/`video_congelado` ⇒ siempre ABORT). **No reenvía** nada: la heurística solo decide; el Runner ejecuta.

## 5. `simulation/` — mundo simulado mínimo (numérico, sin gráficos)

Paquete `simulation/` con (nombres orientativos): `world.py`, `ports.py`, `scenarios.py`, `__init__.py`.
- **Mundo:** pose del robot 2D (x, y, θ), objetos con forma, color, tamaño y estado (en suelo / en garra / depositado), estaciones/marcadores, distractores (objetos que la CNN debería rechazar), semilla fija (`random.Random(seed)`), **reloj simulado inyectable** (`SimClock`; nunca `time.sleep`).
- **Cámara simulada:** proyección pinhole aproximada que produce `ObjectDetection`/`Marker`/`Observation` **sintéticos** (los mismos dataclasses reales) y los pasa por `PerceptBuilder`, de modo que `ai/percept.py` se ejercita igual que con visión real. Identidad con `provenance="simulacion"`, `generation` configurable (permite simular reconexión), latencia de cámara en fotogramas, fotogramas perdidos, **atrasados**, **congelados** (`content_digest` repetido) y distractores.
- **Clasificador simulado** (`SimulatedShapeSource`): produce `TrackShape` de estado `confirmada`/`incierta`/`rechazada` a partir de la verdad terreno con **tasa de error configurable**. Es un doble de prueba rotulado como tal; **no es evidencia de rendimiento de la CNN**.
- **Efecto de los pulsos:** `PulseTable.placeholder().predict(pattern, ms)` (solo dentro del rango medido, **sin extrapolar**) con ruido gaussiano y deriva de la propia tabla; pulsos por debajo del mínimo efectivo no mueven. Marca toda salida de simulación con el origen `placeholder`.
- **Puertos simulados:** `SimulatedPorts` que implementan `ObservationPort` y `MotionPort` de `app/contracts.py` (`submit_drive`/`submit_servo`/`enable_servo` devuelven `Future` completados con el reloj simulado; `stop` cancela). Así M6 podrá conectar el Runner real al mundo sin cambiar nada. **No implementes un Runner** (es de M5): para tus pruebas de lazo cerrado escribe un **conductor mínimo dentro de `tests/`** que combine tu `HeuristicMachine`, un **doble determinista de la difusa** (controlador proporcional que devuelve `FuzzyOutput` válido) y los puertos simulados.
- **Escenarios** parametrizados (cada uno con prueba): ciclo feliz con las tres formas (el destino cambia con la forma y no con el color), objetivo perdido a mitad, distractor rechazado, forma incierta que nunca llega a confirmarse (no se recoge), cambio de generación a mitad (no se reanuda), fotograma congelado/atrasado, error de clasificación inyectado (cubo etiquetado como cilindro ⇒ el sistema sigue sus reglas, pero el escenario documenta la consecuencia), presupuesto agotado, `ABORT` terminal.
- Sus resultados son evidencia de **simulación**. Cada informe y cada salida lo rotula.

## 6. Pruebas obligatorias
- `tests/test_percept.py`: fórmulas de `ex`/`size_norm`/`bottom_y`/`in_grip_roi` con casos límite (bordes, imagen mínima, `x_target` distinto de 0,5), `confirmed_frames` por ámbito y reinicio, `sin_modelo` por defecto, descarte de `TrackShape` ajeno, `Percept` válido por contratos (los propios validadores), entradas inválidas (NaN, tipos), independencia: el color nunca altera `ex`/`size_norm`/destino.
- `tests/test_heuristics.py`: transiciones de cada etapa; I1–I8 con **secuencias aleatorias deterministas** (≥ 1 000 pasos por semilla, varias semillas); `RECOGER` imposible sin consenso válido (matriz de todas las condiciones, quitando una a la vez); acercamiento de reconocimiento (permitido solo en simulación, presupuesto, cancelaciones, lista negra); `WAIT` en vez de valores inventados con cámara real; terminalidad del aborto y `reset()`; cambio de generación; `HeuristicMachine` con la firma del Runner; configuración válida/inválida; pureza (mismas entradas ⇒ misma `Decision`; no muta sus entradas).
- `tests/test_simulation_*.py`: determinismo por semilla, proyección coherente (objeto a la derecha ⇒ `ex > 0`), latencia/pérdida/congelado/atraso, tabla `placeholder` sin extrapolar, puertos cumplen los `Protocol`, escenarios de la sección 5.
- Independencia: `ai/heuristics.py` y `ai/percept.py` no importan `hardware`, `control`, `ui`, `ai.fuzzy`; `simulation/` no importa `control` ni `ui`.
- Regresión: suite existente intacta (447) + nuevas; no elimines ni debilites pruebas.

## 7. Documentación (`docs/HEURISTICA_Y_SIMULACION.md`, español)
Diagrama de estados y tabla de transiciones (condición → etapa → `Decision`), fórmulas de `Percept`, invariantes y cómo se prueban, qué **no** está calibrado (`x_target`, `min_crop_px`, geometría de agarre, plan de garra/depósito: todo `None` hasta medición), limitación de BUSCAR (sin barrido a ciegas; propuesta de ampliación del contrato), alcance y límites del simulador (**no es evidencia física**; la CNN simulada no mide nada), y qué debe cablear M6 (`PerceptBuilder`, `HeuristicMachine`, `SimulatedPorts`).

## 8. Restricciones
Sin dependencias nuevas; sin red; sin hardware; sin firmware; contratos v1 sin cambios (si algo no cabe, **repórtalo** con una propuesta, no lo cambies). No inventes distancias, ángulos físicos ni confianzas. No asumas que la figura será roja en la lógica: el color es informativo; las pruebas deben pasar igual con `azul` y `verde` (el sistema no filtra por color, solo la CNN y la forma deciden).

## 9. Git y evidencias
Suite completa antes y después (`scripts\check_software.py --output evidencias\fase07a_M4\final_checks`), `compileall`, `pip check`, `scripts/audit_publication.py`. Un solo commit en español (sugerido: `feat: heuristica, percepcion fusionada y mundo simulado`), sin force push, sin tocar `main`. Publica solo `feat/fase-07a-heuristica` si todo pasa; si no puedes publicar, déjala local e indícalo (el usuario ejecuta el `git push`).

## 10. Criterios de aceptación
- [ ] `PerceptBuilder` produce `Percept` válidos desde `Observation` sintética; sin etiquetas ni confianzas inventadas; color irrelevante para el destino.
- [ ] Máquina de estados pura con todas las etapas, I1–I8 verificadas con secuencias aleatorias, `RECOGER` imposible sin consenso válido.
- [ ] Acercamiento de reconocimiento solo en simulación, con presupuesto y cancelaciones; nunca autoriza `RECOGER`.
- [ ] Con cámara real, parámetros sin calibrar ⇒ `WAIT` explícito, nunca valores de ejemplo.
- [ ] Simulador determinista con latencia, pérdidas, congelados, distractores, clasificador simulado y puertos que cumplen `ObservationPort`/`MotionPort`; escenarios probados; todo rotulado *simulación*.
- [ ] Contratos sin cambios; suite 447 + nuevas en verde; `compileall`/`pip check`/auditor limpios; `git diff` solo en tus archivos.

## 11. Informe final obligatorio
1. SHA base, SHA del commit, rama, worktree, `git status`. 2. Archivos creados/modificados con líneas. 3. Suite antes/después, `compileall`, `pip check`, auditor. 4. Resultado del `git grep` sobre `ai.heuristics.Stage`. 5. Tabla de transiciones y parámetros por defecto. 6. Decisiones y desviaciones justificadas (señal usada para saber que la difusa terminó de alinear; tratamiento del cambio de generación; limitación de BUSCAR). 7. Nivel de evidencia de cada afirmación (*implementado / revisado por código / probado en simulación / pendiente*); **no afirmes nada físico**. 8. Interfaces para M5/M6 (`HeuristicMachine`, `PerceptBuilder`, `SimulatedPorts`) y propuestas de ampliación de contrato (si las hay), sin aplicarlas. 9. Riesgos residuales y pendientes físicos (P0–P6, geometría de agarre, plan de garra y depósito).
