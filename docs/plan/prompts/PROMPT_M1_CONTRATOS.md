# PROMPT M1 — Contratos de integración, configuración de autonomía y tabla de pulsos

> Copia este prompt completo en el agente de programación. Un agente = un worktree = una rama. M1 es el cuello de botella de la paralelización: mantén el alcance estrictamente el descrito.
> **Estrategia v3 (rojo incremental): este prompt no cambia.** `COLORS` conserva los tres colores y `PreprocessSpec.channels` (`rgb|gray`) ya soporta el entrenamiento en grises. SHA base vigente: `ce1fcaf`.

---

## 0. Rol

Eres un ingeniero sénior de Python y de arquitectura de software de robots. En el proyecto **Robot Inteligente 4WD** vas a definir **los contratos de datos** que permitirán desarrollar en paralelo, en ramas independientes, la CNN, la lógica difusa, la heurística y el Runner de autonomía, sin incompatibilidades. No implementas ninguno de esos módulos: solo los **tipos compartidos, validaciones, la configuración privada de autonomía, el esquema de la tabla de pulsos y el preprocesado compartido de recortes**.

## 1. Contexto y fase

- Repositorio: https://github.com/nata23-dev/RobotInteligente4WD · rama base: `feat/fase-03-vision` (SHA vigente `ce1fcaf836f690f650fb60d8a81530b00606e323`; si el SHA local es posterior, repórtalo y trabaja sobre él).
- Fase: **M1 del plan técnico integrado v2**. Las ramas M2 (CNN), M3 (difusa), M4 (heurística + `ai/percept.py`), M5 (Runner + despachador + seguridad) y M7a (calibración de pulsos) empezarán **después** de que el usuario revise y fusione tu trabajo en una rama base común.
- Entorno: Windows, PowerShell, Python 3.12, OpenCV contrib 4.12, NumPy 2.2.6. **Sin dependencias nuevas** (solo biblioteca estándar, NumPy y OpenCV). Pruebas con `unittest` en `tests/`. Estado inicial documentado: 184/184 (190 tras la consolidación del 29/11; verifica la cifra base). Comentarios y mensajes en español.
- Principio de arquitectura: una sola aplicación Python; la percepción, la CNN, la difusa y la heurística son **lógica pura**; solo el Runner (M5) hará E/S y solo mediante un `MotionPort` restringido. Existe un único despachador y un único contador de secuencias; **no los toques**.

### Aislamiento (worktree)
Trabaja **solo** en `C:\RobotInteligente4WD_wt\M1` (rama `feat/fase-04-contratos`). Si no existe:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M1 -b feat/fase-04-contratos feat/fase-03-vision
```
No modifiques `C:\RobotInteligente4WD`. Ejecuta con `C:\RobotInteligente4WD\.venv\Scripts\python.exe` sin `pip install`. **No leas** `config.local.json`; las pruebas usan datos sintéticos temporales.

## 2. Verificación previa obligatoria (hechos que debes comprobar antes de escribir código)

Lee y confirma estos puntos; si algo difiere, **repórtalo y adapta con el cambio mínimo**:

1. `app/models.py`: `Frame(id, received_at, image, fps, generation, source)` con `source` por defecto `"camara_real"`; `Observation` ya tiene `generation`, `vision_revision`, `classification_state`, `predicted_class`, `destination`, `confidence`, `shape`. **No modifiques `app/models.py`** (lo hará M5 solo en `Command`).
2. `app/config.py::validate` exige `set(c) == set(defaults())`: cualquier clave nueva dentro de `config.local.json` **rompe la carga**. Por eso la configuración de autonomía va en un **archivo propio**, y **no debes cambiar `app/config.py` ni el schema 3 de visión**.
3. `ai/transforms.py::crop_bounds(box, dimensions, margin)` es la función con la que `dataset/capture.py` deriva los recortes (`result.normalized[y1:y2, x1:x2]` con `config["vision"]["crop_margin"]`). Verifica el orden de `dimensions` (ancho, alto) leyendo cómo lo pasa `capture.py` y cómo lo rellena `ai/perception.py`.
4. `ai/perception.py`: `Tracker` se reinicia cuando cambia `frame.generation`; los `track_id` solo son válidos dentro de una generación. `ObjectDetection` tiene `color, box, centroid, area, area_ratio, position, error_x, apparent_size, quality, track_id, confirmed, …`.
5. Valores de `Frame.source` en uso: `"camara_real"` y `"fixture_prueba"` (busca otros, p. ej. el simulador de cámara).
6. `ai/classifier.py`, `ai/fuzzy.py`, `ai/heuristics.py` son contratos mínimos sin usuarios externos. **No los modifiques** (los poseen M2, M3 y M4).
7. `.gitignore` ignora `config.local.json`, `ui.local.json`, `vision_profiles.local.json`; `autonomy.local.json` **no** está ignorado. `scripts/audit_publication.py::private_path` lista nombres privados.
8. `servos` en `app/config.py` ya define `garra.closed = 35`, límites 35–60 y 35–115 y HOME 60/75; `PATTERNS` define los diez patrones por nombre (seis básicos: `adelante, atras, izquierda, derecha, girar_izquierda, girar_derecha`).

## 3. Entregables

Crear (todo nuevo; ningún archivo existente se modifica salvo los dos indicados):

| Archivo | Contenido |
|---|---|
| `app/contracts.py` | Contratos de la sección 4 |
| `app/contract_adapters.py` | Adaptador `Percept`/`TrackShape` → `Observation` |
| `app/autonomy_config.py` | Configuración privada de autonomía (sección 5) |
| `app/pulse_table.py` | Esquema, carga y consulta de la tabla de pulsos (sección 6) |
| `ai/preprocess.py` | Recorte y entrada de clasificador compartidos (sección 7) |
| `docs/CONTRATOS_INTEGRACION.md` | Especificación normativa para los demás agentes |
| `tests/test_contracts.py`, `tests/test_contract_adapters.py`, `tests/test_autonomy_config.py`, `tests/test_pulse_table.py`, `tests/test_preprocess.py`, `tests/test_autonomy_publication_audit.py` | Pruebas |

Modificar, únicamente: `.gitignore` (añadir `autonomy.local.json` y `autonomy.local.*`) y `scripts/audit_publication.py` (añadir esos nombres a la lista de privados; cambio mínimo). **No edites tests existentes**; las pruebas de la auditoría van en un archivo nuevo.

**Prohibido tocar:** `app/config.py`, `app/models.py`, `app/vision_config.py`, `app/application.py`, `control/**`, `hardware/**`, `ui/**`, `firmware/**`, `ai/perception.py`, `ai/vision.py`, `ai/transforms.py`, `ai/classifier.py`, `ai/fuzzy.py`, `ai/heuristics.py`, `dataset/**`, `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`, y cualquier prueba existente.

## 4. Especificación normativa de `app/contracts.py`

Versión: `CONTRACT_VERSION = 1`. Todos los tipos son `@dataclass(frozen=True)` con validación estricta en `__post_init__` (lanzar `ValueError`/`TypeError` con mensaje claro en español). Sin importar `cv2`, `hardware`, `control` ni `ui` (solo `numpy`, biblioteca estándar y, para tipos, `concurrent.futures`).

### 4.1 Política de propiedad de datos (obligatoria)
`frozen=True` no vuelve inmutables diccionarios ni arrays. Implementa y aplica en todos los contratos:
- `freeze_array(a) -> np.ndarray`: **copia** C-contigua con `flags.writeable = False`.
- `freeze_value(v)`: `dict`/`Mapping` → `types.MappingProxyType` sobre **copia profunda** (recursiva); `list`/`tuple`/`set` → `tuple` (recursiva); `np.ndarray` → `freeze_array`; escalares tal cual; cualquier otro tipo → `TypeError`.
- La normalización usa `object.__setattr__` dentro de `__post_init__`.
- Los contratos **no portan imágenes completas** (solo `CropRequest.crop`, pequeño). Quien necesite modificar, copia.
- `to_jsonable(obj)`: convierte a estructuras JSON; **omite arrays** (los resume por forma, dtype y huella corta) y no incluye credenciales.
- Pruebas: mutar un recorte, un mapeo anidado o una tupla debe fallar; modificar el original tras construir **no** altera el contrato.

### 4.2 Constantes
```python
PROVENANCES = ("camara_real", "simulacion", "fixture_prueba")
SHAPES = ("cubo", "cilindro", "prisma_triangular")
CLASS_LABELS = SHAPES + ("no_objetivo",)
COLORS = ("rojo", "verde", "azul")
CORE_PATTERNS = ("adelante", "atras", "izquierda", "derecha", "girar_izquierda", "girar_derecha")
TRACK_STATES = ("sin_modelo", "pendiente", "insuficiente", "incierta", "rechazada", "confirmada")
PROFILES = ("busqueda", "reconocimiento", "alineacion", "aproximacion", "final", "marcador")
FUZZY_STATUSES = ("mover", "zona_muerta", "en_rango", "precision_insuficiente", "sin_datos")
EVIDENCE = ("visual", "solo_tiempo", "ninguna")
OUTCOME_STATUSES = ("ok", "sin_efecto", "sobrepaso", "objetivo_perdido", "rechazada",
                    "timeout", "cancelada", "video_congelado", "frame_invalido")
```
Función `provenance_from_frame_source(source: str) -> str`: mapea los valores reales de `Frame.source` (verificados en 2.5) a `PROVENANCES`; **valor desconocido → `ValueError` (falla cerrada)**.

### 4.3 Identidad de observación
```python
@dataclass(frozen=True)
class ObservationIdentity:
    generation: str          # Frame.generation
    frame_id: int            # >= 0
    vision_revision: int     # >= 0 (Observation.vision_revision)
    received_at: float       # time.monotonic() de RECEPCIÓN en la PC (no de captura); finito, >= 0
    provenance: str          # en PROVENANCES
    content_digest: str | None = None   # huella corta (<= 64 hex) del contenido, para detectar video congelado
    # propiedades: scope -> (generation, vision_revision, provenance); age(now) -> float (>=0)
```

### 4.4 Modelo y clasificación
```python
@dataclass(frozen=True)
class ModelIdentity:
    version: str; sha256: str (64 hex); preprocessing_id: str   # id estable de ai.preprocess.PreprocessSpec

@dataclass(frozen=True)
class CropRequest:           # percepción -> CNN. NO incluye el color (independencia de color por construcción)
    identity: ObservationIdentity; track_id: int; box: tuple[int,int,int,int]
    crop: np.ndarray         # BGR uint8 HxWx3, congelado
    crop_px: int             # lado menor del recorte original antes de reescalar (> 0)

@dataclass(frozen=True)
class ShapeClassification:   # un frame
    identity: ObservationIdentity; track_id: int
    label: str               # en CLASS_LABELS o "desconocido"
    probs: Mapping[str,float]  # claves en CLASS_LABELS, cada valor en [0,1], suma ~1 (tolerancia 1e-3)
    confidence: float; margin: float   # en [0,1]
    accepted: bool; reason: str
    model: ModelIdentity; inference_ms: float
```

### 4.5 Consenso temporal y reutilización
```python
@dataclass(frozen=True)
class TrackShape:
    track_id: int
    generation: str; vision_revision: int; provenance: str
    model: ModelIdentity | None
    state: str                 # en TRACK_STATES
    label: str | None          # solo en 'confirmada' (en SHAPES) o 'rechazada' ('no_objetivo')
    confidence: float | None   # media de los frames concordantes
    frames_agree: int; frames_seen: int; crop_px: int
    sources: tuple[ObservationIdentity, ...]   # identidades de los frames que originaron el consenso
    # propiedades: newest_received_at, oldest_received_at (de sources)
    def is_valid_for(self, identity: ObservationIdentity, track_id: int,
                     model: ModelIdentity | None, now: float, max_age_s: float) -> tuple[bool, str]: ...
```
Invariantes en construcción: `sin_modelo` ⇒ `model/label/confidence` nulos; `confirmada` ⇒ `label ∈ SHAPES`, `model` no nulo, `frames_agree ≥ 1`, `sources` no vacío y todas con la **misma** `generation`, `vision_revision` y `provenance` que el `TrackShape`; `frames_agree ≤ frames_seen`.

`is_valid_for` devuelve `(False, código)` en este orden de comprobación: `sin_modelo`, `track_distinto`, `generacion_distinta`, `revision_visual_distinta`, `procedencia_distinta`, `modelo_distinto` (compara `sha256` y `preprocessing_id`), `sin_fuentes`, `obsoleta` (`now - newest_received_at > max_age_s`). Solo si todo coincide, `(True, "ok")`. **Nunca se reutiliza una clasificación de otro track, generación, revisión visual, modelo o fotograma obsoleto.**

### 4.6 Fusión: lo que ve la heurística
```python
@dataclass(frozen=True)
class TargetEstimate:
    track_id: int; color: str (en COLORS); box: tuple[int,int,int,int]
    ex: float            # (cx - x_objetivo)/(W/2); finito en [-2, 2]; ex<0: objeto a la izquierda
    size_norm: float     # sqrt(area_ratio), [0, 1.5]
    bottom_y: float      # [0, 1]
    in_grip_roi: bool
    confirmed_frames: int
    shape: TrackShape

@dataclass(frozen=True)
class MarkerEstimate: id: int; station: str | None; ex: float; size_norm: float; valid: bool

@dataclass(frozen=True)
class Percept:
    identity: ObservationIdentity
    targets: tuple[TargetEstimate, ...]
    markers: tuple[MarkerEstimate, ...]
    perception_ms: float
```
`Percept.__post_init__` **debe rechazar** (ValueError) cualquier `TargetEstimate` cuyo `shape` no coincida con `identity` en `generation`, `vision_revision` y `provenance`, o cuyo `shape.track_id != track_id`. La edad **no se almacena**: se calcula al consumir con `identity.age(now)`.

### 4.7 Decisión de la heurística
```python
class BehaviorStage(str, Enum):  # NUEVO; no sustituye a ai.heuristics.Stage
    INACTIVO; PAUSADO; BUSCAR; RECONOCER; ALINEAR; APROXIMAR; RECOGER; TRANSPORTAR; DEPOSITAR; VERIFICAR; COMPLETADO; ABORTADO
class ActionKind(str, Enum): MOVE; SERVO; ENABLE_SERVO; WAIT; ABORT; DONE

@dataclass(frozen=True)
class MotionCaps: max_ms: int (50..700); allowed_patterns: tuple[str,...] (no vacía)
@dataclass(frozen=True)
class ServoIntent: name: str ('garra'|'base'); degrees: int    # solo valores del conjunto calibrado/permitido; el rango lo valida el Runner con config
@dataclass(frozen=True)
class Decision:
    stage: BehaviorStage; kind: ActionKind; profile: str | None; track_id: int | None; marker_id: int | None
    caps: MotionCaps | None; servo: ServoIntent | None; reason: str; abort_reason: str | None = None
```
Invariantes: `MOVE` ⇒ `profile ∈ PROFILES`, `caps` y (`track_id` o `marker_id`); `SERVO`/`ENABLE_SERVO` ⇒ `servo`; `ABORT` ⇒ `abort_reason`. La heurística **no** define duraciones ni arreglos `[-1,0,1]`.

### 4.8 Difusa (Mamdani + centroide)
```python
@dataclass(frozen=True)
class LastMotion: pattern: str; ms: int; ex_before: float; ex_after: float | None; proximity_before: float | None; proximity_after: float | None
@dataclass(frozen=True)
class FuzzyInput:
    profile: str; ex: float; proximity: float | None   # [0,1]; None = desconocida
    caps: MotionCaps; min_effective_ms: Mapping[str,int]   # por patrón, de la tabla medida
    last: LastMotion | None
@dataclass(frozen=True)
class RuleFiring: rule_id: str; antecedents: Mapping[str,float]; strength: float; consequent: str
@dataclass(frozen=True)
class FuzzyTrace:
    memberships: Mapping[str, Mapping[str,float]]    # variable -> término -> grado
    fired_rules: tuple[RuleFiring, ...]
    pattern_scores: Mapping[str,float]
    centroid_ms: float | None                        # resultado crudo de la defuzzificación
    aggregated_summary: Mapping[str,float]
    adjustments: tuple[str,...]                      # p. ej. "elevado_a_minimo_efectivo", "limitado_por_tope"
@dataclass(frozen=True)
class MotionRequest: pattern: str; ms: int            # 50..700
@dataclass(frozen=True)
class FuzzyOutput: status: str (en FUZZY_STATUSES); motion: MotionRequest | None; trace: FuzzyTrace
```
Invariante: `status == "mover"` ⇔ `motion is not None`. **Nunca** se representa un pulso de 0 ms; "no mover" es `motion=None` con un estado explícito (`zona_muerta`, `en_rango`, `precision_insuficiente`, `sin_datos`). Documenta en `CONTRATOS_INTEGRACION.md` la semántica: si el pulso mínimo efectivo supera el tope permitido por etapa/proximidad, la duración **no se infla**: `precision_insuficiente`.

### 4.9 Resultado de actuación y puertos
```python
@dataclass(frozen=True)
class ActuationOutcome:
    kind: str                        # 'drive' | 'servo' | 'enable'
    accepted: bool                   # ACK del firmware; NO prueba movimiento físico
    status: str                      # en OUTCOME_STATUSES
    evidence: str                    # en EVIDENCE
    pattern: str | None; ms: int | None; servo: ServoIntent | None
    submitted_at: float; ack_at: float | None
    observed: ObservationIdentity | None   # frame posterior validado; obligatorio si evidence == 'visual'
    ex_delta: float | None; proximity_delta: float | None
    notes: tuple[str,...]
```
Invariantes: `evidence == "visual"` ⇒ `observed` no nulo; `kind in ("servo","enable")` ⇒ `evidence != "visual"` (la v1 no admite estimación visual como medición de posición de servo); `accepted=False` ⇒ `status ∈ {"rechazada","timeout","cancelada"}`.

```python
class ObservationPort(Protocol):   # solo lectura (modo sombra)
    def latest_percept(self) -> Percept | None: ...
    def now(self) -> float: ...
class MotionPort(Protocol):        # modos con sesión propia. NO existen arm, verify ni release.
    def submit_drive(self, pattern: str, ms: int) -> Future: ...
    def submit_servo(self, name: str, degrees: int) -> Future: ...
    def enable_servo(self, name: str) -> Future: ...
    def stop(self, reason: str) -> None: ...
```
`CycleRecord` (telemetría JSONL): modo, procedencia, etapa, resumen de decisión, de traza difusa y de resultado, tiempos; con `to_jsonable()`.

## 5. `app/autonomy_config.py` — configuración privada

Archivo `autonomy.local.json` en la raíz del proyecto (`ROOT = Path(__file__).resolve().parents[1]`), **ignorado por Git**. API: `defaults()`, `validate(c)`, `load(path=LOCAL, app_simulation: bool | None = None)`, `save(c, path=LOCAL)` (escritura atómica con archivo temporal, **solo bajo llamada explícita**), `gate_report(cfg, app_config, pulse_table, runtime=None) -> GateReport(blockers: tuple[str,...], allowed: bool)` pura.

Reglas:
- **Archivo ausente ⇒ `defaults()` con `mode: "off"` y `hardware_allowed: false`. `load` jamás escribe ni crea el archivo.**
- Claves desconocidas, tipos incorrectos o valores fuera de rango ⇒ `ValueError` (estilo de `app/config.py`).
- Esquema `schema_version: 1`:
```json
{
 "schema_version": 1,
 "mode": "off",                    // off | sombra | simulacion | propuesta | hardware
 "hardware_allowed": false,
 "pulse_table_path": "calibration/pulse_table.json",
 "limits": {                       // políticas iniciales NO calibradas; no son mediciones
   "global_max_ms": 200, "max_pulses_per_stage": 20, "max_ms_per_stage": 3000,
   "cycle_timeout_s": 300, "max_no_effect": 2, "max_consecutive_rejections": 2,
   "max_lost_frames": 5, "max_percept_age_s": 0.8, "approval_ttl_s": 5.0, "arm_authorization_ttl_s": 5.0
 },
 "visual_feedback": {              // valores conservadores marcados como no calibrados
   "settle_ms": 500, "settle_calibrated": false,
   "camera_latency_ms": 500, "camera_latency_calibrated": false,
   "rest_epsilon": 0.02, "rest_calibrated": false, "frozen_frames": 3
 },
 "classifier": { "model_dir": "models/current", "min_crop_px": null, "consensus_n": 3, "consensus_m": 5,
                 "confidence_threshold": null, "margin_threshold": null, "max_age_s": 0.8 },
 "grip": { "x_target": null, "size_norm_far": null, "size_norm_grip": null, "calibrated": false },
 "fuzzy": {}, "heuristic": {}      // secciones opacas (mapeos); las validará cada módulo propietario
}
```
- Coherencia con la aplicación: `mode == "simulacion"` solo si `app_simulation is True`; `mode == "hardware"` solo si `app_simulation is False` **y** `hardware_allowed is True` (si no, `ValueError` al cargar con `app_simulation` conocido o bloqueo en `gate_report`). `propuesta` es válido en ambos casos, pero con hardware real exige tabla `measured`.
- `gate_report` devuelve **todas** las razones de bloqueo, por ejemplo: tabla de pulsos `placeholder` con hardware real; `settle`/`L_cam`/reposo sin calibrar; `grip.calibrated` falso o `x_target` nulo; `min_crop_px` nulo; `hardware_allowed` falso; modo incompatible con la simulación. En simulación (`app_simulation=True`) se admiten tabla `placeholder` y parámetros sin calibrar.
- No incluir secretos en esta configuración. No tocar `config.local.json`.

## 6. `app/pulse_table.py` — tabla de pulsos

Archivo de datos: `calibration/pulse_table.json` (lo generará M7a a partir de mediciones manuales; **no lo crees ni lo commitees**). Esquema `schema_version: 1`:
```json
{
 "schema_version": 1, "source": "placeholder|measured", "date": "AAAA-MM-DD",
 "operator": null, "surface": null, "battery_note": null,
 "effect_threshold": {"cm": 0.5, "deg": 2.0}, "measurement_resolution": {"cm": 0.5, "deg": 1.0},
 "patterns": { "adelante": {"unit": "cm", "min_effective_ms": 100,
     "points": [{"ms": 100, "n": 3, "mean": 2.1, "std": 0.3, "drift_mean": 0.4, "drift_std": 0.2}]},
   "...": "los SEIS CORE_PATTERNS son obligatorios e independientes" }
}
```
`unit`: `cm` para traslaciones, `deg` para giros (la deriva siempre en cm).
Validación: los seis patrones presentes; `ms` estrictamente crecientes en 50–700; `n ≥ 1` (**`n ≥ 3` si `source == "measured"`**); desviaciones ≥ 0; `min_effective_ms` en 50–700 o `null` (patrón "no utilizable"; `measured` sin `min_effective_ms` marca ese patrón como no utilizable, no inventa uno).
API: `PulseTable.load(path)`, `PulseTable.placeholder()` (constantes **arbitrarias y rotuladas como ficticias**, solo para simulación y pruebas; `source == "placeholder"`), `.source`, `.min_effective_ms(pattern)`, `.usable_patterns()`, `.measured_range(pattern) -> (ms_min, ms_max)`, `.predict(pattern, ms) -> Prediction | None` (interpolación lineal **solo dentro del rango medido**; fuera de él, `None`; **nunca extrapola**), `.allowed_for(app_simulation: bool) -> bool` (`placeholder` solo con simulación activa).

## 7. `ai/preprocess.py` — recorte y entrada compartidos

- `crop_from_box(normalized_bgr, box, margin) -> (crop_bgr, bounds)` que **usa `ai.transforms.crop_bounds`** y devuelve `normalized[y1:y2, x1:x2]`, idéntico a la derivación de `dataset/capture.py`. Si el recorte queda vacío ⇒ `ValueError`.
- `PreprocessSpec(size: int = 64, channels: str = "rgb" | "gray", pad: str = "constant", interpolation: str = "area")` (congelado) con `preprocessing_id` estable (hash determinista de sus campos).
- `classifier_input(crop_bgr, spec) -> np.ndarray` `float32`, forma `(size, size, C)`, valores en `[0, 1]`; **relleno a cuadrado conservando la proporción** y reescalado; determinista; sin aleatoriedad, sin overlays, sin dependencia del color más allá de `channels`.
- Pruebas de paridad: `crop_from_box` produce el mismo recorte y límites que la derivación del dataset para un fixture (reproduce el cálculo de `capture.py` en la prueba, no importes `capture.py`); misma entrada ⇒ misma salida; aspecto conservado; recorte diminuto y vacío tratados; `preprocessing_id` cambia si cambia cualquier campo.

## 8. `app/contract_adapters.py`

`observation_with_classification(observation: Observation, target_shape: TrackShape | None, valid: bool) -> Observation` (usa `dataclasses.replace`; **no modifica `app/models.py`**). Reglas: sin modelo o inválido ⇒ `shape=None`, `confidence=None`, `predicted_class=None`, `classification_state="sin_modelo"` (o el estado real que dicte `TrackShape.state` si es válido), `destination=None`. Solo con estado `confirmada` y válido se rellenan `shape`, `predicted_class`, `confidence` y `destination` (**destino determinado únicamente por la forma**, nunca por el color; usa los nombres de estación ya definidos en `ai/perception.py::STATIONS`/`config["aruco"]` sin duplicarlos). No inventar datos.

## 9. Restricciones

- Cero dependencias nuevas; sin red, sin hardware, sin cámara; no tocar firmware, protocolo ni el despachador.
- No cambiar el comportamiento de ningún módulo existente ni la apariencia de la UI.
- No implementar CNN, difusa, heurística, Runner ni percepción fusionada (`ai/percept.py` es de M4).
- No debilitar ni eliminar pruebas existentes; deben seguir pasando.
- No publicar `autonomy.local.json`, datos reales ni rutas privadas.
- Si detectas una inconsistencia en este prompt, **repórtala** en el informe en lugar de improvisar un contrato distinto. Los contratos quedan congelados al aprobarse; cualquier ampliación posterior exigirá subir `CONTRACT_VERSION` y la aprobación del usuario.

## 10. Pruebas (`unittest`)

Como mínimo:
1. **Inmutabilidad:** recortes, mapeos anidados y tuplas no se pueden mutar; modificar la fuente después no altera el contrato; `to_jsonable` omite arrays y serializa con `json.dumps`.
2. **Validaciones:** cada contrato rechaza valores fuera de rango, NaN/inf, etiquetas desconocidas, procedencia inválida, probabilidades incoherentes y todas las violaciones de invariantes de 4.5–4.9.
3. **`TrackShape.is_valid_for`:** una prueba por cada código (`track_distinto`, `generacion_distinta`, `revision_visual_distinta`, `procedencia_distinta`, `modelo_distinto`, `obsoleta`, `sin_modelo`, `sin_fuentes`) y el caso válido; el orden de comprobación.
4. **`Percept`:** rechaza `TargetEstimate` con `shape` de otra generación, revisión, procedencia o `track_id`.
5. **`provenance_from_frame_source`:** valores conocidos y falla cerrada con desconocidos.
6. **Adaptador:** sin modelo ⇒ campos nulos y `classification_state="sin_modelo"`; confirmada y válida ⇒ forma, confianza y destino por forma; color no influye en el destino.
7. **`autonomy_config`:** archivo ausente ⇒ defaults (`off`, `hardware_allowed=false`) y **no se crea archivo**; clave desconocida/tipo/rango inválido ⇒ error; `simulacion` con app real ⇒ rechazo; `hardware` con simulación activa o sin `hardware_allowed` ⇒ rechazo/bloqueo; `save` atómico; `gate_report` lista todos los bloqueos y se relaja en simulación; no lee ni escribe `config.local.json`.
8. **`pulse_table`:** validación de los seis patrones, `n ≥ 3` en `measured`, monotonía de `ms`, patrón no utilizable, interpolación dentro del rango, **`None` fuera del rango (no extrapola)**, `placeholder` solo en simulación.
9. **`preprocess`:** apartado 7.
10. **Auditoría de publicación:** `autonomy.local.json` queda ignorado por `.gitignore` (`git check-ignore`) y reconocido como privado por `audit_publication.private_path`.
11. **Sin dependencias nuevas:** análisis estático de importaciones de los módulos nuevos (solo `stdlib`, `numpy`, `cv2` únicamente en `ai/preprocess.py`).
12. **Regresión:** las pruebas existentes siguen pasando.

## 11. Evidencias y documentación

- Ejecuta la suite completa **antes de editar** y anota el resultado base. Al final: `C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\check_software.py --output evidencias\fase04_M1\final_checks`, además de `compileall`, `pip check`, el auditor `scripts/audit_publication.py` y Gitleaks si está disponible.
- `docs/CONTRATOS_INTEGRACION.md`: documento **normativo** en español para los agentes de M2–M5: cada contrato con productor, consumidor, invariantes, ejemplos de uso, política de datos, códigos de rechazo y reglas de reutilización, la semántica de `FuzzyOutput` y `ActuationOutcome`, y qué módulo es dueño de qué archivo. Incluye la tabla de propiedad de archivos del plan v2 (con la fila M0b de v3).
- No edites la bitácora maestra (la actualizará M6); incluye en el informe una entrada propuesta.

## 12. Criterios de aceptación

- [ ] Todos los contratos de la sección 4 implementados con las validaciones indicadas y política de propiedad de datos probada.
- [ ] `autonomy.local.json` ignorado y auditado; `load` nunca escribe; modo por defecto `off`; hardware bloqueado por defecto.
- [ ] `config.local.json`, `app/config.py` y el schema 3 intactos.
- [ ] Tabla de pulsos con seis patrones independientes, sin extrapolación y con `placeholder` restringido a simulación.
- [ ] `ai/preprocess.py` con paridad demostrada respecto a la derivación del dataset.
- [ ] Pruebas existentes + nuevas verdes; sin dependencias nuevas; `pip check`/`compileall` limpios.
- [ ] `git diff` solo contiene los archivos de la sección 3 (más `.gitignore` y el auditor).

## 13. Git

Rama `feat/fase-04-contratos` en `C:\RobotInteligente4WD_wt\M1`. **Un único commit**, en español, sin force push, sin tocar `main` ni otras ramas. Mensaje sugerido: `feat: definir contratos de integracion y configuracion de autonomia`. Antes de publicar: pruebas, auditor y Gitleaks; verifica `git status` y `git diff --stat`. Publica solo esta rama (`git push -u origin feat/fase-04-contratos`) si todo pasa; si no puedes publicar, déjala local e infórmalo.

## 14. Informe final obligatorio

1. SHA base, SHA del commit, rama, worktree, `git status`.
2. Archivos creados y modificados (confirmar que no se tocó nada prohibido).
3. Resultados de la suite **antes** y **después** (cifras exactas), `compileall`, `pip check`, auditor y Gitleaks.
4. Resultado de cada verificación previa de la sección 2 y cualquier discrepancia con este prompt.
5. Decisiones de diseño y desviaciones, con justificación.
6. Nivel de evidencia de cada afirmación (*implementado / revisado por código / probado con fixtures / pendiente*). No afirmes pruebas físicas ni uso de datos reales.
7. Inconsistencias o ambigüedades detectadas en los contratos para que el usuario decida antes de congelarlos.
8. Entrada propuesta para la bitácora y limitaciones conocidas.
