"""Integración de la autonomía en la aplicación (módulo M6).

Piezas puras o casi puras que ``app/application.py`` compone:

* ``simulation_autonomy_config``: configuración de autonomía **de ejemplo** para el
  mundo simulado. Todos sus valores de geometría, planes y rangos están rotulados
  ``ejemplo_simulacion`` (``SIMULATION_EXAMPLES``): **no son mediciones**, nunca se
  escriben en ``autonomy.local.json`` y nunca se combinan con ``camara_real``.
* ``ShapeProvider`` (enganche para la CNN de M2), ``NoModelShapes`` (por defecto:
  todo ``sin_modelo``, sin inventar nada) y ``SimulationShapes`` (envuelve el doble
  de prueba ``SimulatedShapeSource`` de M4; no mide la CNN).
* ``VisionObservationPort``: ``ObservationPort`` sobre ``VisionWorker`` +
  ``PerceptBuilder`` con ``content_digest`` y reloj ``time.monotonic``.
* ``frame_digest``: huella corta de una miniatura en grises del fotograma normalizado.
* ``make_runtime_probe`` / ``load_p0_flag``: hechos de runtime para las compuertas.

Nada aquí arma, verifica, libera ni mueve el robot.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Protocol

import numpy as np

from app import autonomy_config, motion_policy
from app.contracts import ObservationIdentity, provenance_from_frame_source

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
# Bandera privada de P0 (rueda que gira al encender). Ignorada por Git
# (patrón ``autonomy.local.*``). Ausente ⇒ P0 NO contenido.
P0_FLAG_PATH = ROOT / "autonomy.local.p0.json"

SIMULATION_EXAMPLE_LABEL = "ejemplo_simulacion"

# EJEMPLOS DE SIMULACIÓN (NO son mediciones). Coherentes con la geometría
# FICTICIA de ``simulation/camera.py`` (320×240, 60°, cámara a 5,5 cm) y con
# ``ai.heuristics.SIMULATION_EXAMPLES``. Ver docs/INTEGRACION_AUTONOMIA.md §4.
SIMULATION_EXAMPLES: Mapping[str, Any] = {
    "grip.x_target": 0.5,
    "grip.size_norm_far": 0.16,
    "grip.size_norm_grip": 0.30,
    "classifier.min_crop_px": 16,
    "heuristic.grip_plan": {"abrir": 60, "cerrar": 38},
    "heuristic.deposit_plan": {"abrir": 60},
    "heuristic.marker_size_norm_deposit": 0.40,
    "heuristic.marker_size_norm_far": 0.20,
    # Tiempos de retroalimentación más cortos que los conservadores por defecto
    # para que la demostración no tarde minutos. Siguen marcados como NO calibrados.
    "visual_feedback.settle_ms": 120,
    "visual_feedback.camera_latency_ms": 60,
    # Corrección 3.4: con rest_epsilon 0,02 (valor de M1) un pulso mínimo lejos del
    # objeto cambia size_norm ≈ 0,01 y el Runner lo clasifica como ``sin_efecto``
    # (dos seguidos abortan). En el mundo simulado el ruido es ≈ 0,002.
    "visual_feedback.rest_epsilon": 0.005,
    # Topes de etapa holgados (la geometría simulada exige más pulsos). Políticas.
    "limits.max_pulses_per_stage": 40,
    "limits.max_ms_per_stage": 8000,
    "limits.cycle_timeout_s": 240,
    # Corrección 3.4 (ver docs): con la tabla placeholder (mínimo efectivo 100 ms)
    # el tope de ``alineacion`` (150 ms) reducido por la difusa queda por debajo del
    # mínimo efectivo cerca del objeto ⇒ ``precision_insuficiente`` repetida. En
    # simulación se sube el tope de etapa (no se tocan los valores de M3/M4).
    "heuristic.profiles.alineacion.max_ms": 200,
    "heuristic.profiles.final.max_ms": 200,
    # Corrección 3.4: la difusa declara ``en_rango`` desde proximidad ≈ 0,83 mientras la
    # heurística exige ``size_norm ≥ grip`` (proximidad 1). Solo en simulación se
    # desplaza el término ``en_rango`` hacia 1 para que el último avance se ordene.
    "fuzzy.proximity_terms": {
        "lejos": [0.0, 0.0, 0.2, 0.45],
        "media": [0.2, 0.45, 0.45, 0.72],
        "cerca": [0.45, 0.72, 0.99, 1.0],
        "en_rango": [0.995, 1.0, 1.0, 1.0],
    },
    "fuzzy.profiles.marcador.proximity_reduction": 0.5,
    # Corrección 3.4: cerca del objeto el centroide (≈ 12 ms) queda por debajo de
    # 0,25 × mínimo efectivo (100 ms, tabla placeholder) ⇒ ``zona_muerta`` aunque la
    # heurística aún no esté en rango de agarre ⇒ aborto por difusa sin movimiento.
    "fuzzy.negligible_fraction": 0.05,
    # M10: la zona muerta del ejemplo ya no se fija aquí en unidades de ``ex``
    # (antes 0,14/0,20 por el pulso LATERAL mínimo, que la autonomía ya no usa): sale
    # de la zona muerta ANGULAR de ``app/motion_policy.py`` (5,5° + 2° de histéresis)
    # con el campo de visión de la cámara SIMULADA (60°, geometría ficticia de
    # ``simulation/camera.py``) ⇒ ≈ 0,17/0,23. No es el HFOV de la cámara real.
    "motion_policy.camera_hfov_deg": 60.0,
    # Corrección 3.4: el sobrepaso (ii) de M3 (cambio de signo de ex con proximidad
    # previa ≥ 0,75) se dispara con una corrección lateral cerca del objeto y
    # deshabilita ``adelante`` ⇒ sin avance posible. Solo en simulación se exige ≥ 0,98.
    "fuzzy.overshoot": {"min_proximity": 0.98, "min_drop": 0.05},
}


def _set_path(config: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    node = config
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = copy.deepcopy(value)


def simulation_autonomy_config(mode: str = "simulacion", overrides: Mapping | None = None) -> dict:
    """Configuración de autonomía válida para el **mundo simulado**.

    Parte de ``autonomy_config.defaults()`` (no lee ``autonomy.local.json``) y aplica
    ``SIMULATION_EXAMPLES``. ``mode``: ``simulacion`` (por defecto), ``propuesta`` o
    ``sombra`` sobre el mundo simulado. ``overrides``: mapeo ``"seccion.clave" →
    valor`` para escenarios de prueba. Se valida con la aplicación en simulación.
    Nunca se guarda en disco.
    """
    if mode not in ("simulacion", "propuesta", "sombra"):
        raise ValueError("simulation_autonomy_config: modo simulacion, propuesta o sombra")
    from ai import fuzzy_rules, heuristics  # validación de las secciones opacas

    config = autonomy_config.defaults()
    config["mode"] = mode
    config["fuzzy"] = fuzzy_rules.default_config()
    for key, value in SIMULATION_EXAMPLES.items():
        _set_path(config, key, value)
    for key, value in (overrides or {}).items():
        _set_path(config, key, value)
    # M10: la política de movimiento respeta lo fijado por el escenario (``overrides``).
    explicit = {section: {key.split(".")[1] for key in (overrides or {})
                          if key.startswith(section + ".") and key.count(".") >= 1}
                for section in ("fuzzy", "heuristic")}
    config, _notes = motion_policy.apply(config, explicit["fuzzy"], explicit["heuristic"])
    config = with_physical_defaults(config)
    config = autonomy_config.validate(config, app_simulation=True)
    heuristics.validate_config(config["heuristic"])
    fuzzy_rules.validate_config(config["fuzzy"])
    return config


def with_physical_defaults(config, path=None):
    """Los valores privados explícitos mandan; no calibra la geometría de agarre."""
    from app.physical_measurements import PATH, load
    result = copy.deepcopy(config)
    if "grip_contact_deg" not in result["heuristic"]:
        result["heuristic"]["grip_contact_deg"] = dict(load(PATH if path is None else path)["grip_contact_deg"])
    return result




def simulation_grip_overrides(base, overrides=None):
    """La configuración privada de contacto/apriete también manda en simulación."""
    result = {f"heuristic.{key}": copy.deepcopy(value)
              for key, value in base["heuristic"].items()
              if key in ("grip_contact_deg", "grip_squeeze_deg")}
    result.update(overrides or {})
    return result


def with_motion_policy(config):
    """M10: aplica ``app/motion_policy.py`` a una configuración PRIVADA cargada.

    Las claves presentes en sus secciones ``fuzzy``/``heuristic`` son explícitas y
    mandan; los laterales se retiran siempre de los perfiles automáticos. Las notas
    van al registro (no cambian el archivo).
    """
    explicit_fuzzy = set(config.get("fuzzy") or {})
    explicit_heuristic = set(config.get("heuristic") or {})
    result, notes = motion_policy.apply(config, explicit_fuzzy, explicit_heuristic)
    for note in notes:
        log.info("Política de movimiento (M10): %s", note)
    return result


def load_autonomy_with_measurements(path, app_simulation):
    from ai.fuzzy_rules import validate_config as validate_fuzzy
    from ai.heuristics import validate_config
    result = with_physical_defaults(with_motion_policy(
        autonomy_config.load(path, app_simulation=app_simulation)))
    validate_config(result["heuristic"])
    validate_fuzzy(result["fuzzy"])
    return result


def example_keys(config: Mapping) -> tuple:
    """Claves de ``config`` cuyo valor coincide con un ejemplo de simulación."""
    keys = []
    for dotted, value in SIMULATION_EXAMPLES.items():
        node = config
        try:
            for part in dotted.split("."):
                node = node[part]
        except (KeyError, TypeError):
            continue
        if node == value:
            keys.append(dotted)
    return tuple(keys)


# ---------------------------------------------------------------------------
# Proveedor de formas (enganche de la CNN, M2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShapeInputs:
    """Lo que un proveedor de formas puede usar para un fotograma.

    ``frame``/``normalized``: imagen real (para la CNN de M2). ``track_to_object``:
    solo en simulación (verdad terreno del mundo simulado).
    """

    identity: ObservationIdentity
    observation: Any
    frame: Any = None
    normalized: Any = None
    track_to_object: Mapping | None = None


class ShapeProvider(Protocol):
    """``ShapeInputs → {track_id: TrackShape}`` del mismo ámbito.

    ``source`` describe el origen para la interfaz: ``sin_modelo``,
    ``simulado_no_cnn`` o (M2) ``cnn``. Un track ausente del mapeo recibe en
    ``PerceptBuilder`` un ``TrackShape`` ``sin_modelo``: jamás se inventa nada.
    """

    source: str

    def __call__(self, inputs: ShapeInputs) -> Mapping: ...


class NoModelShapes:
    """Implementación por defecto mientras M2 no exista: ninguna clasificación.

    Devuelve un mapeo vacío ⇒ todos los tracks quedan ``sin_modelo`` y la
    heurística espera en RECONOCER (``figura_pendiente_de_clasificacion_cnn``).
    """

    source = "sin_modelo"

    def __call__(self, inputs: ShapeInputs) -> Mapping:
        return {}


class SimulationShapes:
    """Envuelve ``SimulatedShapeSource`` (M4). **Doble de prueba**: no es la CNN."""

    source = "simulado_no_cnn"

    def __init__(self, source):
        self._source = source

    def __call__(self, inputs: ShapeInputs) -> Mapping:
        if inputs.track_to_object is None or inputs.identity.provenance != "simulacion":
            return {}  # nunca se aplica a fotogramas que no sean del mundo simulado
        return self._source.update(inputs.identity, inputs.observation, inputs.track_to_object)


# ---------------------------------------------------------------------------
# Huella de contenido y puerto de observación con visión real
# ---------------------------------------------------------------------------

DIGEST_THUMBNAIL = (64, 48)


def frame_digest(image) -> str | None:
    """Huella corta (24 hex) de una miniatura 64×48 en grises de ``image``.

    Detecta video congelado (contenido idéntico repetido). Sin imagen ⇒ ``None``
    (el Runner trata entonces el video como no verificable y aborta).
    """
    if not isinstance(image, np.ndarray) or image.size == 0 or image.ndim not in (2, 3):
        return None
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, DIGEST_THUMBNAIL, interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(np.ascontiguousarray(thumb).tobytes(), digest_size=12).hexdigest()


class VisionObservationPort:
    """``ObservationPort`` sobre el último ``Result`` de ``VisionWorker``.

    * Construye el ``Percept`` con ``PerceptBuilder`` **una vez** por
      ``(generation, frame_id, vision_revision)`` (memoizado y con cerrojo: el
      constructor tiene estado y no debe recibir dos veces el mismo fotograma).
    * ``content_digest`` = ``frame_digest(result.normalized)``.
    * Procedencia: ``provenance_from_frame_source(frame.source)``.
    * ``now()`` = ``time.monotonic()``, el mismo reloj que ``Frame.received_at``.
    """

    def __init__(self, vision, builder, shapes: ShapeProvider | None = None,
                 clock=time.monotonic):
        self._vision = vision
        self._builder = builder
        self.shapes = shapes or NoModelShapes()
        self._clock = clock
        self._lock = threading.Lock()
        self._key = None
        self._percept = None
        self._error = None

    def now(self) -> float:
        return float(self._clock())

    def _result(self):
        snapshot = getattr(self._vision, "snapshot", None)
        if snapshot is not None:
            return snapshot()["result"]
        return getattr(self._vision, "latest", None)

    def latest_percept(self):
        with self._lock:
            result = self._result()
            if result is None:
                return None
            frame, observation = result.frame, result.observation
            key = (frame.generation, frame.id, observation.vision_revision)
            if key == self._key:
                if self._error is not None:
                    raise self._error
                return self._percept
            self._key, self._percept, self._error = key, None, None
            try:
                provenance = provenance_from_frame_source(frame.source)
                digest = frame_digest(getattr(result, "normalized", None))
                identity = ObservationIdentity(
                    observation.generation, observation.frame_id, observation.vision_revision,
                    observation.received_at, provenance, digest,
                )
                shapes = self.shapes(ShapeInputs(identity, observation, frame,
                                                 getattr(result, "normalized", None)))
                self._percept = self._builder.build(observation, provenance, shapes, digest)
            except Exception as exc:
                # Se recuerda el fallo de ESTE fotograma: no se reconstruye con él.
                self._error = exc
                raise
            return self._percept

    def reset(self):
        with self._lock:
            self._builder.reset()
            self._key, self._percept, self._error = None, None, None


# ---------------------------------------------------------------------------
# Sonda de runtime y bandera P0
# ---------------------------------------------------------------------------


def load_p0_flag(path=P0_FLAG_PATH) -> tuple:
    """Lee la bandera privada de P0. Devuelve ``(contenido, nota)``.

    Solo ``{"p0_contenido": true, "nota": "<diagnóstico físico>"}`` con nota no
    vacía la activa. Archivo ausente, ilegible o con otro contenido ⇒ ``False``.
    El usuario la crea a mano tras diagnosticar P0 físicamente; la app nunca la
    escribe.
    """
    path = Path(path)
    if not path.exists():
        return False, "P0 sin diagnosticar (sin bandera privada)"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False, "Bandera P0 ilegible: se considera NO contenido"
    if (
        not isinstance(data, dict)
        or set(data) != {"p0_contenido", "nota"}
        or data["p0_contenido"] is not True
        or not isinstance(data["nota"], str)
        or not data["nota"].strip()
    ):
        return False, "Bandera P0 inválida: se considera NO contenido"
    return True, data["nota"].strip()[:200]


def make_runtime_probe(app):
    """Sonda rápida y sin bloqueo para ``Controller.configure_autonomy``.

    Solo informa los hechos que la aplicación conoce y M5 acepta:
    ``video_fresco_camara_real``, ``sin_captura_dataset`` y ``p0_contenido``.
    No llama al ``Controller`` (se invoca desde los hilos del despachador y del
    Runner).
    """

    def probe():
        snap = app.camera.snapshot()
        frame = snap.get("frame")
        age = snap.get("age_s")
        video = bool(
            snap.get("fresh")
            and frame is not None
            and getattr(frame, "source", None) == "camara_real"
            and age is not None
            and 0 <= age <= app.config["frame_max_age_s"]
        )
        burst = getattr(app, "burst", None)
        # El despachador retiene ``capture_lock`` (mismo objeto que ``capture_gate``)
        # mientras ejecuta una orden, incluido el propio armado autónomo que evalúa
        # estas compuertas. Esa retención NO es una captura de dataset: como la
        # captura y el despachador se excluyen mutuamente, si el despachador está
        # activo el candado es suyo. Una captura real sigue bloqueando.
        dispatcher_active = getattr(app.dispatcher, "active", False) is True
        lock_is_capture = app.capture_lock.locked() and not dispatcher_active
        capture_free = not lock_is_capture and not (burst is not None and burst.running)
        return {
            "video_fresco_camara_real": video,
            "sin_captura_dataset": bool(
                capture_free and app.dispatcher.safety.mode != "dataset"
            ),
            "p0_contenido": getattr(app, "p0_contained", False) is True,
        }

    return probe


# ---------------------------------------------------------------------------
# Textos para la interfaz (español claro; sin inventar)
# ---------------------------------------------------------------------------

GATE_TEXT = {
    "modo_off": "Autonomía apagada (modo off)",
    "modo_simulacion_con_aplicacion_real": "Simulación solo con la aplicación en modo simulación",
    "modo_hardware_con_simulacion_activa": "Hardware no disponible con la simulación activa",
    "tabla_pulsos_ausente": "Sin tabla de pulsos medida",
    "tabla_pulsos_placeholder_con_hardware_real": "Tabla de pulsos ficticia: no vale con robot real",
    "tabla_pulsos_sin_patrones_utilizables": "Tabla de pulsos sin patrones utilizables",
    "hardware_no_permitido": "Hardware no permitido en la configuración",
    "settle_sin_calibrar": "Asentamiento (settle) sin calibrar",
    "latencia_camara_sin_calibrar": "Latencia de cámara sin calibrar",
    "reposo_visual_sin_calibrar": "Reposo visual sin calibrar",
    "x_objetivo_nulo": "x objetivo de la garra sin calibrar",
    "agarre_sin_calibrar": "Geometría de agarre sin calibrar",
    "min_crop_px_nulo": "Recorte mínimo de la CNN sin definir",
    "estado_de_ejecucion_no_evaluado": "Estado de ejecución no evaluado",
    "estado_de_ejecucion_invalido": "Estado de ejecución inválido",
    "estado_de_ejecucion_con_claves_desconocidas": "Estado de ejecución con claves desconocidas",
    "sesion_no_armada": "Sesión no armada (se arma al iniciar, con confirmación)",
    "estado_remoto_no_fresco_o_en_movimiento": "Estado remoto no fresco o en movimiento",
    "video_no_fresco_o_no_camara_real": "Sin video fresco de la cámara real",
    "captura_de_dataset_activa": "Captura de dataset activa",
    "stop_pendiente": "STOP pendiente de confirmación",
    "sin_confirmacion_explicita_en_ui": "Falta confirmación explícita en la interfaz",
    "p0_no_resuelto_ni_contenido": "P0 sin diagnosticar (rueda al encender)",
    "configuracion_autonomia_invalida": "Configuración de autonomía inválida",
    "configuracion_aplicacion_sin_simulation": "Configuración de la aplicación incompleta",
    "retroalimentacion_no_calibrada": "Retroalimentación visual no calibrada",
}


def gate_text(code: str) -> str:
    return GATE_TEXT.get(code, code.replace("_", " "))


# Bloqueos de compuerta que solo se resuelven al iniciar (armado con autorización
# de un solo uso y estado remoto leído en ese instante). La UI los lista aparte.
GATES_CHECKED_AT_START = (
    "sesion_no_armada",
    "sin_confirmacion_explicita_en_ui",
    "estado_remoto_no_fresco_o_en_movimiento",
)


def describe_shape(shape) -> str:
    """Texto honesto de la forma de un track para la interfaz.

    Solo se muestra forma (y confianza, si existe) con un ``TrackShape``
    ``confirmada`` y con modelo. El doble de simulación se rotula como tal. Sin
    consenso ⇒ "Sin modelo CNN" (nunca una forma o porcentaje inventado).
    """
    if shape is None or shape.state == "sin_modelo" or shape.model is None:
        return "Sin modelo CNN"
    simulated = shape.model.version == "simulado-no-cnn"
    origin = "clasificador simulado (no es la CNN)" if simulated else f"CNN {shape.model.version}"
    if shape.state != "confirmada" or shape.label is None:
        return f"Forma sin confirmar ({shape.state}) · {origin}"
    confidence = (
        "confianza no disponible" if shape.confidence is None
        else f"confianza {shape.confidence:.0%}"
    )
    return f"{shape.label.replace('_', ' ')} · {confidence} · {origin}"


def summarize_record(record) -> dict:
    """Resumen plano de un ``CycleRecord`` para la interfaz y las evidencias."""
    d, f, o = record.decision, record.fuzzy, record.outcome
    return {
        "stage": record.stage.value,
        "cycle": record.cycle,
        "provenance": record.provenance,
        "kind": d.kind.value if d else None,
        "reason": (d.abort_reason or d.reason) if d else None,
        "profile": d.profile if d else None,
        "track_id": d.track_id if d else None,
        "marker_id": d.marker_id if d else None,
        "caps_max_ms": d.caps.max_ms if d and d.caps else None,
        "fuzzy_status": f.status if f else None,
        "pattern": f.motion.pattern if f and f.motion else None,
        "ms": f.motion.ms if f and f.motion else None,
        "outcome": o.status if o else None,
        "evidence": o.evidence if o else None,
        "notes": tuple(record.notes) + (tuple(o.notes) if o else ()),
    }


class AutonomySession:
    """Una ejecución autónoma iniciada por la aplicación (para la UI y evidencias)."""

    MAX_RECORDS = 5000

    def __init__(self, mode, source, config, observation, live, setup, decide,
                 scenario=None, shape=None, color=None, seed=None):
        self.mode, self.source, self.config = mode, source, config
        self.observation, self.live, self.setup, self.decide = observation, live, setup, decide
        self.scenario, self.shape, self.color, self.seed = scenario, shape, color, seed
        self.runner = None
        self.error = None
        self.started_at = time.monotonic()
        self.shape_source = getattr(getattr(observation, "shapes", None), "source", "sin_modelo")
        self.records = []
        self._fired = set()
        self._lock = threading.Lock()

    def on_record(self, record):
        with self._lock:
            if len(self.records) < self.MAX_RECORDS:
                self.records.append(record)
            events = getattr(self.setup, "stage_events", None) or {}
            action = events.get(record.stage)
            fire = action is not None and record.stage not in self._fired
            if fire:
                self._fired.add(record.stage)
        if fire and self.live is not None:
            # Evento del escenario de M4 (p. ej. reconexión de cámara): mundo bloqueado.
            self.live.run_locked(action)

    def latest_percept(self):
        try:
            return self.observation.latest_percept()
        except Exception:
            return None

    def target_view(self, last):
        """Objetivo actual a partir de la última decisión y del último ``Percept``."""
        percept = self.latest_percept()
        if percept is None:
            return None
        track_id = (last or {}).get("track_id")
        marker_id = (last or {}).get("marker_id")
        view = {"provenance": percept.identity.provenance, "frame_id": percept.identity.frame_id,
                "targets": len(percept.targets), "markers": len(percept.markers)}
        target = percept.target(track_id) if track_id is not None else None
        if target is None and percept.targets and marker_id is None:
            target = max(percept.targets, key=lambda t: t.size_norm)
        if target is not None:
            view.update(track_id=target.track_id, color=target.color, ex=target.ex,
                        size_norm=target.size_norm, in_grip_roi=target.in_grip_roi,
                        shape_text=describe_shape(target.shape))
        else:
            view["shape_text"] = "Sin objetivo a la vista"
        if marker_id is not None:
            marker = next((m for m in percept.markers if m.id == marker_id), None)
            if marker is not None:
                view.update(marker_id=marker.id, station=marker.station, marker_ex=marker.ex,
                            marker_size_norm=marker.size_norm)
        return view
