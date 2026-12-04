"""Contratos de integración v1 (módulo M1) entre percepción, CNN, difusa,
heurística y Runner.

Normativo: ``docs/CONTRATOS_INTEGRACION.md``. Reglas generales:

* Todos los contratos son ``@dataclass(frozen=True)`` y se validan en
  ``__post_init__`` (``TypeError`` por tipo, ``ValueError`` por valor), con
  mensajes en español. Una instancia que existe es una instancia válida.
* Política de propiedad de datos: mapeos → ``MappingProxyType`` sobre copia
  profunda propia; secuencias → ``tuple``; arrays → copia C-contigua de solo
  lectura. Modificar el objeto original después de construir no altera el
  contrato.
* Este módulo es lógica pura: solo biblioteca estándar y NumPy (no importa
  ``cv2``, ``hardware``, ``control`` ni ``ui``). No define duraciones, órdenes
  de motor ni arreglos ``[-1, 0, 1]``: los patrones se nombran y el Runner los
  resuelve desde ``config["patterns"]``.

Ampliar o cambiar un contrato exige subir ``CONTRACT_VERSION`` y la aprobación
del usuario.

Excepción M2d (autorizada por el usuario el 01/12/2026, mínima y retrocompatible,
SIN subir ``CONTRACT_VERSION``): campos opcionales al final, con valor por defecto
``None``, ``ShapeClassification.color`` y ``ModelIdentity.color_classes``. Todo
consumidor v1 y todo modelo de solo forma funcionan igual que antes (pruebas en
``tests/test_m2d_contracts.py``).

Versión 2 (M24b, aprobada por la operadora el 04/12/2026), ampliación aditiva:

* ``ActionKind.PULSE``: «pulso fijo» con ``Decision.motion = MotionRequest(pattern,
  ms)`` obligatorio y ``MotionCaps`` validado. Solo ``PULSE_PATTERNS``
  (``girar_derecha``, ``atras``, ``adelante``; nunca laterales). La duración sale
  de la tabla de pulsos medida sin extrapolar (lo revalida el Runner). ``MOVE``
  queda intacto.
* ``BehaviorStage.BUSCAR_ESTACION``: búsqueda del ArUco de destino con la pieza
  sujeta (base del brazo en detección).
* ``Decision.alternatives``: alternativas seguras ordenadas para «Paso a paso».
  Solo se ofrecen si la operadora rechaza la principal; cada una pasa por las
  mismas validaciones que una decisión normal.
* Los campos nuevos van al final y con valor por defecto: la construcción
  posicional v1 sigue funcionando. ``read_telemetry_line`` lee registros v1 y v2.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
import dataclasses
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import numbers
import re
import types
from typing import Protocol

import numpy as np

CONTRACT_VERSION = 2
# Versiones de telemetría (CycleRecord JSONL) que se siguen leyendo.
READABLE_CONTRACT_VERSIONS = (1, 2)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

PROVENANCES = ("camara_real", "fixture_prueba")
SHAPES = ("cubo", "cilindro", "prisma_triangular")
CLASS_LABELS = SHAPES + ("no_objetivo",)
UNKNOWN_LABEL = "desconocido"
COLORS = ("rojo", "verde", "azul")
CORE_PATTERNS = (
    "adelante",
    "atras",
    "izquierda",
    "derecha",
    "girar_izquierda",
    "girar_derecha",
)
TRACK_STATES = (
    "sin_modelo",
    "pendiente",
    "insuficiente",
    "incierta",
    "rechazada",
    "confirmada",
)
PROFILES = ("busqueda", "reconocimiento", "alineacion", "aproximacion", "final", "marcador")
FUZZY_STATUSES = ("mover", "zona_muerta", "en_rango", "precision_insuficiente", "sin_datos")
EVIDENCE = ("visual", "solo_tiempo", "ninguna")
OUTCOME_STATUSES = (
    "ok",
    "sin_efecto",
    "sobrepaso",
    "objetivo_perdido",
    "rechazada",
    "timeout",
    "cancelada",
    "video_congelado",
    "frame_invalido",
)
# Modos de autonomía (los valida app/autonomy_config.py; CycleRecord los usa).
AUTONOMY_MODES = ("off", "propuesta", "hardware")
SERVO_NAMES = ("garra", "base")
OUTCOME_KINDS = ("drive", "servo", "enable")
# Duraciones de pulso admitidas por la aplicación (app/config.py: 50–700 ms).
PULSE_MS_MIN = 50
PULSE_MS_MAX = 700
# v2: patrones admitidos en un «pulso fijo» (ActionKind.PULSE). Nunca laterales.
PULSE_PATTERNS = ("girar_derecha", "atras", "adelante")
# v2: máximo de alternativas que acompañan a una decisión en «Paso a paso».
MAX_ALTERNATIVES = 5
VALIDITY_CODES = (
    "ok",
    "sin_modelo",
    "track_distinto",
    "generacion_distinta",
    "revision_visual_distinta",
    "procedencia_distinta",
    "modelo_distinto",
    "sin_fuentes",
    "obsoleta",
)

# Valores reales de Frame.source verificados en el código (29/11/2026):
# hardware/camera.py usa el valor por defecto "camara_real"; los fixtures y
# scripts de validación usan "fixture_prueba". "simulacion" queda reservado
# para el mundo simulado de M4.
_FRAME_SOURCES = {
    "camara_real": "camara_real",
    "fixture_prueba": "fixture_prueba",
}

_HEX = re.compile(r"[0-9a-f]+")
_SECRET_KEY = re.compile(r"password|passwd|api_?key|secret|token|ssid", re.I)


def provenance_from_frame_source(source: str) -> str:
    """Traduce ``Frame.source`` a ``PROVENANCES``; desconocido ⇒ ValueError."""
    if not isinstance(source, str):
        raise TypeError("Frame.source debe ser texto")
    try:
        return _FRAME_SOURCES[source]
    except KeyError:
        raise ValueError(f"Procedencia de fotograma desconocida: {source!r}") from None


# ---------------------------------------------------------------------------
# Política de propiedad de datos
# ---------------------------------------------------------------------------


def freeze_array(a) -> np.ndarray:
    """Copia C-contigua con ``flags.writeable = False``."""
    if not isinstance(a, np.ndarray):
        raise TypeError("Se esperaba un np.ndarray")
    frozen = np.array(a, copy=True, order="C")
    frozen.flags.writeable = False
    return frozen


def freeze_value(v):
    """Congela recursivamente datos opacos de un contrato.

    ``dict``/``Mapping`` → ``MappingProxyType`` sobre copia; ``list``/``tuple``/
    ``set`` → ``tuple``; ``np.ndarray`` → ``freeze_array``; escalares (None,
    bool, int, float, str, Enum, escalares NumPy) tal cual; instancias de
    contratos (ya congeladas) tal cual; cualquier otro tipo → ``TypeError``.
    """
    if v is None or isinstance(v, (bool, str, Enum)):
        return v
    if isinstance(v, Contract):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, np.ndarray):
        return freeze_array(v)
    if isinstance(v, Mapping):
        return types.MappingProxyType(
            {_freeze_key(k): freeze_value(item) for k, item in v.items()}
        )
    if isinstance(v, (list, tuple)):
        return tuple(freeze_value(item) for item in v)
    if isinstance(v, (set, frozenset)):
        return tuple(freeze_value(item) for item in sorted(v, key=repr))
    raise TypeError(f"Tipo no admitido en un contrato: {type(v).__name__}")


def _freeze_key(key):
    if isinstance(key, (str, int, Enum)) and not isinstance(key, bool):
        return key
    raise TypeError(f"Clave de mapeo no admitida: {key!r}")


def _array_summary(a: np.ndarray) -> dict:
    digest = hashlib.sha256(np.ascontiguousarray(a).tobytes() + str(a.shape).encode())
    return {
        "array": {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256_16": digest.hexdigest()[:16],
        }
    }


def to_jsonable(obj):
    """Estructura apta para ``json.dumps``: arrays resumidos, sin credenciales."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, np.ndarray):
        return _array_summary(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = {}
        for f in dataclasses.fields(obj):
            if _SECRET_KEY.search(f.name):
                continue
            out[f.name] = to_jsonable(getattr(obj, f.name))
        return out
    if isinstance(obj, Mapping):
        return {
            str(to_jsonable(k)): to_jsonable(v)
            for k, v in obj.items()
            if not _SECRET_KEY.search(str(k))
        }
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    raise TypeError(f"No serializable en telemetría: {type(obj).__name__}")


class Contract:
    """Base común: serialización para telemetría."""

    __slots__ = ()

    def to_jsonable(self):
        return to_jsonable(self)


# ---------------------------------------------------------------------------
# Validadores
# ---------------------------------------------------------------------------


def _set(obj, name, value):
    object.__setattr__(obj, name, value)


def _int(obj, name, low=None, high=None, optional=False):
    value = getattr(obj, name)
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name}: se esperaba un entero")
    value = int(value)
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name}: entero fuera de rango [{low}, {high}]: {value}")
    _set(obj, name, value)


def _float(obj, name, low=None, high=None, optional=False):
    value = getattr(obj, name)
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name}: se esperaba un número")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito (NaN o infinito)")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name}: valor fuera de rango [{low}, {high}]: {value}")
    _set(obj, name, value)


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name}: se esperaba un número")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito (NaN o infinito)")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name}: valor fuera de rango [{low}, {high}]: {value}")
    return value


def _bool(obj, name):
    if type(getattr(obj, name)) is not bool:
        raise TypeError(f"{name}: se esperaba booleano")


def _text(obj, name, optional=False, choices=None, max_len=200):
    value = getattr(obj, name)
    if value is None and optional:
        return
    if not isinstance(value, str):
        raise TypeError(f"{name}: se esperaba texto")
    if choices is not None:
        if value not in choices:
            raise ValueError(f"{name}: valor no admitido {value!r}; opciones {choices}")
        return
    if not value.strip():
        raise ValueError(f"{name}: texto vacío")
    if len(value) > max_len:
        raise ValueError(f"{name}: texto de más de {max_len} caracteres")


def _instance(obj, name, kind, optional=False):
    value = getattr(obj, name)
    if value is None and optional:
        return
    if not isinstance(value, kind):
        raise TypeError(f"{name}: se esperaba {kind.__name__}")


def _tuple_of(obj, name, kind, nonempty=False):
    value = getattr(obj, name)
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{name}: se esperaba una secuencia de {kind.__name__}")
    value = tuple(value)
    if any(not isinstance(item, kind) for item in value):
        raise TypeError(f"{name}: todos los elementos deben ser {kind.__name__}")
    if nonempty and not value:
        raise ValueError(f"{name}: no puede estar vacía")
    _set(obj, name, value)


def _box(obj, name="box"):
    value = getattr(obj, name)
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise TypeError(f"{name}: (x, y, ancho, alto) de cuatro enteros")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise TypeError(f"{name}: (x, y, ancho, alto) de cuatro enteros")
        out.append(int(item))
    x, y, w, h = out
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise ValueError(f"{name}: x, y ≥ 0 y ancho, alto > 0")
    _set(obj, name, tuple(out))


def _probability_map(obj, name, keys=None):
    value = getattr(obj, name)
    if not isinstance(value, Mapping):
        raise TypeError(f"{name}: se esperaba un mapeo")
    out = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name}: claves de texto")
        if keys is not None and key not in keys:
            raise ValueError(f"{name}: clave desconocida {key!r}")
        out[key] = _number(item, f"{name}[{key}]", 0.0, 1.0)
    _set(obj, name, types.MappingProxyType(out))


def _ex(obj, name, optional=False):
    _float(obj, name, -2.0, 2.0, optional)


# ---------------------------------------------------------------------------
# 4.3 Identidad de observación
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObservationIdentity(Contract):
    """Identidad de un fotograma procesado; todo lo fusionado la comparte."""

    generation: str  # Frame.generation (cambia con cada reconexión de cámara)
    frame_id: int  # >= 0
    vision_revision: int  # >= 0 (Observation.vision_revision)
    received_at: float  # time.monotonic() de RECEPCIÓN en la PC, no de captura
    provenance: str  # en PROVENANCES
    content_digest: str | None = None  # ≤ 64 hex; detecta video congelado

    def __post_init__(self):
        _text(self, "generation", max_len=128)
        _int(self, "frame_id", 0)
        _int(self, "vision_revision", 0)
        _float(self, "received_at", 0.0)
        _text(self, "provenance", choices=PROVENANCES)
        digest = self.content_digest
        if digest is not None:
            if not isinstance(digest, str):
                raise TypeError("content_digest: texto hexadecimal")
            if not 1 <= len(digest) <= 64 or not _HEX.fullmatch(digest):
                raise ValueError("content_digest: de 1 a 64 caracteres hex en minúscula")

    @property
    def scope(self) -> tuple:
        """Ámbito en el que un ``track_id`` tiene sentido."""
        return (self.generation, self.vision_revision, self.provenance)

    def age(self, now: float) -> float:
        """Antigüedad (≥ 0) respecto a ``now`` (mismo reloj monotónico)."""
        now = _number(now, "now", 0.0)
        return max(0.0, now - self.received_at)


# ---------------------------------------------------------------------------
# 4.4 Modelo y clasificación
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelIdentity(Contract):
    version: str
    sha256: str  # 64 hex en minúscula del artefacto del modelo
    preprocessing_id: str  # ai.preprocess.PreprocessSpec.preprocessing_id
    # M2d (excepción autorizada, opcional): clases de la cabeza de COLOR del modelo,
    # subconjunto ordenado de COLORS. ``None`` = modelo de solo forma (M2/M2c).
    color_classes: tuple | None = None

    def __post_init__(self):
        _text(self, "version", max_len=64)
        if not isinstance(self.sha256, str):
            raise TypeError("sha256: texto")
        if len(self.sha256) != 64 or not _HEX.fullmatch(self.sha256):
            raise ValueError("sha256: 64 caracteres hexadecimales en minúscula")
        _text(self, "preprocessing_id", max_len=64)
        if self.color_classes is not None:
            _tuple_of(self, "color_classes", str, nonempty=True)
            if any(c not in COLORS for c in self.color_classes):
                raise ValueError(f"color_classes: solo colores de {COLORS}")
            if len(set(self.color_classes)) != len(self.color_classes):
                raise ValueError("color_classes: sin repetidos")

    @property
    def has_color(self) -> bool:
        """True si el modelo tiene cabeza de color (M2d)."""
        return self.color_classes is not None

    def same_as(self, other) -> bool:
        return (
            isinstance(other, ModelIdentity)
            and other.sha256 == self.sha256
            and other.preprocessing_id == self.preprocessing_id
        )


@dataclass(frozen=True)
class CropRequest(Contract):
    """Percepción → CNN. NO incluye el color: independencia de color por construcción."""

    identity: ObservationIdentity
    track_id: int
    box: tuple  # (x, y, ancho, alto) en la imagen normalizada, como ObjectDetection.box
    crop: np.ndarray  # BGR uint8 HxWx3, congelado (copia propia, solo lectura)
    crop_px: int  # lado menor del recorte original antes de reescalar (> 0)

    def __post_init__(self):
        _instance(self, "identity", ObservationIdentity)
        _int(self, "track_id", 1)
        _box(self)
        crop = self.crop
        if not isinstance(crop, np.ndarray):
            raise TypeError("crop: np.ndarray BGR uint8")
        if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError("crop: BGR uint8 de forma (alto, ancho, 3)")
        if crop.shape[0] == 0 or crop.shape[1] == 0:
            raise ValueError("crop: recorte vacío")
        _set(self, "crop", freeze_array(crop))
        _int(self, "crop_px", 1)


@dataclass(frozen=True)
class ShapeClassification(Contract):
    """Resultado de la CNN para un fotograma y un track."""

    identity: ObservationIdentity
    track_id: int
    label: str  # en CLASS_LABELS o "desconocido"
    probs: Mapping  # claves ⊆ CLASS_LABELS, valores en [0, 1], suma ≈ 1 (±1e-3)
    confidence: float  # [0, 1]
    margin: float  # [0, 1]
    accepted: bool
    reason: str
    model: ModelIdentity
    inference_ms: float
    # M2d (excepción autorizada, opcional): color que da la CNN de forma y color.
    # Solo con una forma de SHAPES y un modelo con cabeza de color; ``None`` en
    # cualquier otro caso (modelos de solo forma, no_objetivo, desconocido).
    color: str | None = None

    def __post_init__(self):
        _instance(self, "identity", ObservationIdentity)
        _int(self, "track_id", 1)
        _text(self, "label", choices=CLASS_LABELS + (UNKNOWN_LABEL,))
        _probability_map(self, "probs", CLASS_LABELS)
        if not self.probs:
            raise ValueError("probs: al menos una clase")
        total = sum(self.probs.values())
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"probs: la suma debe ser 1 (±1e-3); es {total:.6f}")
        _float(self, "confidence", 0.0, 1.0)
        _float(self, "margin", 0.0, 1.0)
        _bool(self, "accepted")
        _text(self, "reason")
        _instance(self, "model", ModelIdentity)
        _float(self, "inference_ms", 0.0)
        if self.label in CLASS_LABELS and self.label not in self.probs:
            raise ValueError("label: la etiqueta debe figurar en probs")
        if self.accepted and self.label == UNKNOWN_LABEL:
            raise ValueError("accepted: una clasificación aceptada no puede ser 'desconocido'")
        _text(self, "color", optional=True, choices=COLORS)
        if self.color is not None:
            if self.label not in SHAPES:
                raise ValueError("color: solo acompaña a una forma (no_objetivo/desconocido sin color)")
            if not self.model.has_color or self.color not in self.model.color_classes:
                raise ValueError("color: el modelo no declara esa clase de color")

    @property
    def compound_label(self) -> str:
        """Etiqueta compuesta para la interfaz: «cubo rojo», «no_objetivo», «desconocido»."""
        if self.color is None:
            return self.label
        return f"{self.label} {self.color}"


# ---------------------------------------------------------------------------
# 4.5 Consenso temporal y reutilización
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackShape(Contract):
    """Consenso temporal de forma para un track dentro de un ámbito."""

    track_id: int
    generation: str
    vision_revision: int
    provenance: str
    model: ModelIdentity | None
    state: str  # en TRACK_STATES
    label: str | None  # solo 'confirmada' (SHAPES) o 'rechazada' ('no_objetivo')
    confidence: float | None  # media de los frames concordantes
    frames_agree: int
    frames_seen: int
    crop_px: int
    sources: tuple  # ObservationIdentity de los frames que originaron el consenso

    def __post_init__(self):
        _int(self, "track_id", 1)
        _text(self, "generation", max_len=128)
        _int(self, "vision_revision", 0)
        _text(self, "provenance", choices=PROVENANCES)
        _instance(self, "model", ModelIdentity, optional=True)
        _text(self, "state", choices=TRACK_STATES)
        _text(self, "label", optional=True, choices=CLASS_LABELS)
        _float(self, "confidence", 0.0, 1.0, optional=True)
        _int(self, "frames_agree", 0)
        _int(self, "frames_seen", 0)
        _int(self, "crop_px", 0)
        _tuple_of(self, "sources", ObservationIdentity)
        if self.frames_agree > self.frames_seen:
            raise ValueError("frames_agree no puede superar frames_seen")
        for source in self.sources:
            if source.scope != (self.generation, self.vision_revision, self.provenance):
                raise ValueError(
                    "sources: todas las fuentes deben compartir generación, revisión "
                    "visual y procedencia con el TrackShape"
                )
        if self.state == "sin_modelo":
            if self.model is not None or self.label is not None or self.confidence is not None:
                raise ValueError("sin_modelo: model, label y confidence deben ser nulos")
            return
        if self.model is None:
            raise ValueError(f"{self.state}: requiere la identidad del modelo")
        if self.state == "confirmada":
            if self.label not in SHAPES:
                raise ValueError("confirmada: label debe ser una forma de SHAPES")
            if self.frames_agree < 1 or not self.sources:
                raise ValueError("confirmada: requiere frames_agree ≥ 1 y fuentes")
        elif self.state == "rechazada":
            if self.label not in (None, "no_objetivo"):
                raise ValueError("rechazada: label solo puede ser 'no_objetivo' o nulo")
        elif self.label is not None:
            raise ValueError(f"{self.state}: label debe ser nulo")

    @property
    def scope(self) -> tuple:
        return (self.generation, self.vision_revision, self.provenance)

    @property
    def newest_received_at(self) -> float | None:
        return max((s.received_at for s in self.sources), default=None)

    @property
    def oldest_received_at(self) -> float | None:
        return min((s.received_at for s in self.sources), default=None)

    def is_valid_for(
        self,
        identity: ObservationIdentity,
        track_id: int,
        model: ModelIdentity | None,
        now: float,
        max_age_s: float,
    ) -> tuple[bool, str]:
        """¿Puede reutilizarse este consenso para ``identity``/``track_id``?

        Orden de comprobación (el primer fallo gana): sin_modelo, track_distinto,
        generacion_distinta, revision_visual_distinta, procedencia_distinta,
        modelo_distinto, sin_fuentes, obsoleta.
        """
        if not isinstance(identity, ObservationIdentity):
            raise TypeError("identity: ObservationIdentity")
        if model is not None and not isinstance(model, ModelIdentity):
            raise TypeError("model: ModelIdentity o None")
        now = _number(now, "now", 0.0)
        max_age_s = _number(max_age_s, "max_age_s", 0.0)
        if self.state == "sin_modelo" or self.model is None:
            return False, "sin_modelo"
        if track_id != self.track_id:
            return False, "track_distinto"
        if identity.generation != self.generation:
            return False, "generacion_distinta"
        if identity.vision_revision != self.vision_revision:
            return False, "revision_visual_distinta"
        if identity.provenance != self.provenance:
            return False, "procedencia_distinta"
        if not self.model.same_as(model):
            return False, "modelo_distinto"
        if not self.sources:
            return False, "sin_fuentes"
        if now - self.newest_received_at > max_age_s:
            return False, "obsoleta"
        return True, "ok"


# ---------------------------------------------------------------------------
# 4.6 Fusión: lo que ve la heurística
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetEstimate(Contract):
    track_id: int
    color: str  # en COLORS (detección HSV); no interviene en el destino
    box: tuple  # (x, y, ancho, alto)
    ex: float  # (cx - x_objetivo)/(W/2) en [-2, 2]; ex < 0: objeto a la izquierda
    size_norm: float  # sqrt(area_ratio) en [0, 1.5]
    bottom_y: float  # [0, 1]
    in_grip_roi: bool
    confirmed_frames: int
    shape: TrackShape

    def __post_init__(self):
        _int(self, "track_id", 1)
        _text(self, "color", choices=COLORS)
        _box(self)
        _ex(self, "ex")
        _float(self, "size_norm", 0.0, 1.5)
        _float(self, "bottom_y", 0.0, 1.0)
        _bool(self, "in_grip_roi")
        _int(self, "confirmed_frames", 0)
        _instance(self, "shape", TrackShape)


@dataclass(frozen=True)
class MarkerEstimate(Contract):
    id: int
    station: str | None
    ex: float
    size_norm: float
    valid: bool

    def __post_init__(self):
        _int(self, "id", 0)
        _text(self, "station", optional=True)
        _ex(self, "ex")
        _float(self, "size_norm", 0.0, 1.5)
        _bool(self, "valid")


@dataclass(frozen=True)
class Percept(Contract):
    """Percepción fusionada de UN fotograma. La edad no se almacena:
    se calcula al consumir con ``identity.age(now)``."""

    identity: ObservationIdentity
    targets: tuple
    markers: tuple
    perception_ms: float

    def __post_init__(self):
        _instance(self, "identity", ObservationIdentity)
        _tuple_of(self, "targets", TargetEstimate)
        _tuple_of(self, "markers", MarkerEstimate)
        _float(self, "perception_ms", 0.0)
        seen = set()
        for target in self.targets:
            if target.shape.track_id != target.track_id:
                raise ValueError(
                    f"track {target.track_id}: su TrackShape pertenece al track "
                    f"{target.shape.track_id}"
                )
            if target.shape.generation != self.identity.generation:
                raise ValueError(f"track {target.track_id}: TrackShape de otra generación")
            if target.shape.vision_revision != self.identity.vision_revision:
                raise ValueError(f"track {target.track_id}: TrackShape de otra revisión visual")
            if target.shape.provenance != self.identity.provenance:
                raise ValueError(f"track {target.track_id}: TrackShape de otra procedencia")
            if target.track_id in seen:
                raise ValueError(f"track {target.track_id} repetido en el Percept")
            seen.add(target.track_id)

    def target(self, track_id: int) -> TargetEstimate | None:
        return next((t for t in self.targets if t.track_id == track_id), None)


# ---------------------------------------------------------------------------
# 4.7 Decisión de la heurística
# ---------------------------------------------------------------------------


class BehaviorStage(str, Enum):
    """Etapas del comportamiento autónomo (NUEVO; no sustituye a ai.heuristics.Stage)."""

    INACTIVO = "inactivo"
    PAUSADO = "pausado"
    BUSCAR = "buscar"
    RECONOCER = "reconocer"
    ALINEAR = "alinear"
    APROXIMAR = "aproximar"
    RECOGER = "recoger"
    TRANSPORTAR = "transportar"
    # v2 (M24b): buscar el ArUco de la estación con la pieza sujeta.
    BUSCAR_ESTACION = "buscar_estacion"
    DEPOSITAR = "depositar"
    VERIFICAR = "verificar"
    COMPLETADO = "completado"
    ABORTADO = "abortado"


class ActionKind(str, Enum):
    MOVE = "move"
    # v2 (M24b): pulso fijo medido (patrón y ms decididos por el comportamiento).
    PULSE = "pulse"
    SERVO = "servo"
    ENABLE_SERVO = "enable_servo"
    WAIT = "wait"
    ABORT = "abort"
    DONE = "done"


@dataclass(frozen=True)
class MotionCaps(Contract):
    """Topes de la etapa para la difusa (no es una duración)."""

    max_ms: int  # 50..700
    allowed_patterns: tuple  # no vacía, ⊆ CORE_PATTERNS, sin repetidos

    def __post_init__(self):
        _int(self, "max_ms", PULSE_MS_MIN, PULSE_MS_MAX)
        _tuple_of(self, "allowed_patterns", str, nonempty=True)
        unknown = [p for p in self.allowed_patterns if p not in CORE_PATTERNS]
        if unknown:
            raise ValueError(f"allowed_patterns: patrones no admitidos {unknown}")
        if len(set(self.allowed_patterns)) != len(self.allowed_patterns):
            raise ValueError("allowed_patterns: patrones repetidos")


@dataclass(frozen=True)
class ServoIntent(Contract):
    """Intención de servo. El rango real (35–60 garra, 35–115 base) lo valida
    el Runner con ``config["servos"]``; aquí solo el dominio 0–180°."""

    name: str  # 'garra' | 'base'
    degrees: int

    def __post_init__(self):
        _text(self, "name", choices=SERVO_NAMES)
        _int(self, "degrees", 0, 180)


@dataclass(frozen=True)
class Decision(Contract):
    stage: BehaviorStage
    kind: ActionKind
    profile: str | None
    track_id: int | None
    marker_id: int | None
    caps: MotionCaps | None
    servo: ServoIntent | None
    reason: str
    abort_reason: str | None = None
    # v2: pulso fijo (solo PULSE) y alternativas ordenadas («Paso a paso»).
    motion: "MotionRequest | None" = None
    alternatives: tuple = ()

    def __post_init__(self):
        _instance(self, "stage", BehaviorStage)
        _instance(self, "kind", ActionKind)
        _text(self, "profile", optional=True, choices=PROFILES)
        _int(self, "track_id", 1, optional=True)
        _int(self, "marker_id", 0, optional=True)
        _instance(self, "caps", MotionCaps, optional=True)
        _instance(self, "servo", ServoIntent, optional=True)
        _text(self, "reason")
        _text(self, "abort_reason", optional=True)
        _instance(self, "motion", MotionRequest, optional=True)
        if self.kind is ActionKind.MOVE:
            if self.profile is None or self.caps is None:
                raise ValueError("MOVE: requiere profile y caps")
            if self.track_id is None and self.marker_id is None:
                raise ValueError("MOVE: requiere track_id o marker_id")
        elif self.kind is ActionKind.PULSE:
            if self.profile is not None:
                raise ValueError("PULSE: sin profile (la difusa no interviene)")
            if self.caps is None or self.motion is None:
                raise ValueError("PULSE: requiere caps y motion (patrón y ms)")
            if self.motion.pattern not in PULSE_PATTERNS:
                raise ValueError(f"PULSE: patrón no admitido {self.motion.pattern!r}; "
                                 f"solo {PULSE_PATTERNS} (nunca laterales)")
            if self.motion.pattern not in self.caps.allowed_patterns:
                raise ValueError("PULSE: el patrón no está en caps.allowed_patterns")
            if self.motion.ms > self.caps.max_ms:
                raise ValueError("PULSE: motion.ms supera caps.max_ms")
        elif self.profile is not None or self.caps is not None:
            raise ValueError("profile y caps solo se admiten en MOVE o PULSE")
        if self.kind is not ActionKind.PULSE and self.motion is not None:
            raise ValueError("motion solo se admite en PULSE")
        if self.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO):
            if self.servo is None:
                raise ValueError(f"{self.kind.name}: requiere servo")
        elif self.servo is not None:
            raise ValueError("servo solo se admite en SERVO o ENABLE_SERVO")
        if self.kind is ActionKind.ABORT:
            if self.abort_reason is None:
                raise ValueError("ABORT: requiere abort_reason")
        elif self.abort_reason is not None:
            raise ValueError("abort_reason solo se admite en ABORT")
        _tuple_of(self, "alternatives", Decision)
        if self.alternatives:
            if self.kind not in ACTUATION_KINDS:
                raise ValueError("alternatives: solo acompañan a una decisión de actuación")
            if len(self.alternatives) > MAX_ALTERNATIVES:
                raise ValueError(f"alternatives: como máximo {MAX_ALTERNATIVES}")
            for alt in self.alternatives:
                if alt.kind not in ACTUATION_KINDS:
                    raise ValueError("alternatives: cada alternativa debe ser una actuación")
                if alt.alternatives:
                    raise ValueError("alternatives: una alternativa no lleva alternativas")

    @property
    def options(self) -> tuple:
        """Principal seguida de sus alternativas (orden de propuesta)."""
        return (self,) + tuple(self.alternatives)


# Decisiones que ordenan algo al robot (las únicas que admiten alternativas).
ACTUATION_KINDS = (ActionKind.MOVE, ActionKind.PULSE, ActionKind.SERVO, ActionKind.ENABLE_SERVO)


# ---------------------------------------------------------------------------
# 4.8 Difusa (Mamdani + centroide)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LastMotion(Contract):
    pattern: str
    ms: int
    ex_before: float
    ex_after: float | None
    proximity_before: float | None
    proximity_after: float | None

    def __post_init__(self):
        _text(self, "pattern", choices=CORE_PATTERNS)
        _int(self, "ms", PULSE_MS_MIN, PULSE_MS_MAX)
        _ex(self, "ex_before")
        _ex(self, "ex_after", optional=True)
        _float(self, "proximity_before", 0.0, 1.0, optional=True)
        _float(self, "proximity_after", 0.0, 1.0, optional=True)


@dataclass(frozen=True)
class FuzzyInput(Contract):
    profile: str
    ex: float
    proximity: float | None  # [0, 1]; None = desconocida
    caps: MotionCaps
    min_effective_ms: Mapping  # patrón → ms de la tabla medida (solo utilizables)
    last: LastMotion | None

    def __post_init__(self):
        _text(self, "profile", choices=PROFILES)
        _ex(self, "ex")
        _float(self, "proximity", 0.0, 1.0, optional=True)
        _instance(self, "caps", MotionCaps)
        value = self.min_effective_ms
        if not isinstance(value, Mapping):
            raise TypeError("min_effective_ms: mapeo patrón → ms")
        out = {}
        for key, ms in value.items():
            if key not in CORE_PATTERNS:
                raise ValueError(f"min_effective_ms: patrón desconocido {key!r}")
            if isinstance(ms, bool) or not isinstance(ms, numbers.Integral):
                raise TypeError(f"min_effective_ms[{key}]: entero")
            if not PULSE_MS_MIN <= int(ms) <= PULSE_MS_MAX:
                raise ValueError(f"min_effective_ms[{key}]: entre 50 y 700 ms")
            out[key] = int(ms)
        _set(self, "min_effective_ms", types.MappingProxyType(out))
        _instance(self, "last", LastMotion, optional=True)


@dataclass(frozen=True)
class RuleFiring(Contract):
    rule_id: str
    antecedents: Mapping  # variable/término → grado [0, 1]
    strength: float  # [0, 1]
    consequent: str

    def __post_init__(self):
        _text(self, "rule_id", max_len=64)
        _probability_map(self, "antecedents")
        _float(self, "strength", 0.0, 1.0)
        _text(self, "consequent")


@dataclass(frozen=True)
class FuzzyTrace(Contract):
    memberships: Mapping  # variable → término → grado [0, 1]
    fired_rules: tuple
    pattern_scores: Mapping  # patrón → puntuación ≥ 0
    centroid_ms: float | None  # resultado crudo de la defuzzificación
    aggregated_summary: Mapping  # resumen numérico del consecuente agregado
    adjustments: tuple  # p. ej. "elevado_a_minimo_efectivo", "limitado_por_tope"

    def __post_init__(self):
        if not isinstance(self.memberships, Mapping):
            raise TypeError("memberships: mapeo variable → término → grado")
        out = {}
        for variable, terms in self.memberships.items():
            if not isinstance(variable, str) or not isinstance(terms, Mapping):
                raise TypeError("memberships: variable → mapeo de términos")
            out[variable] = types.MappingProxyType(
                {str(t): _number(g, f"memberships[{variable}][{t}]", 0.0, 1.0)
                 for t, g in terms.items()}
            )
        _set(self, "memberships", types.MappingProxyType(out))
        _tuple_of(self, "fired_rules", RuleFiring)
        if not isinstance(self.pattern_scores, Mapping):
            raise TypeError("pattern_scores: mapeo patrón → puntuación")
        scores = {}
        for key, score in self.pattern_scores.items():
            if key not in CORE_PATTERNS:
                raise ValueError(f"pattern_scores: patrón desconocido {key!r}")
            scores[key] = _number(score, f"pattern_scores[{key}]", 0.0)
        _set(self, "pattern_scores", types.MappingProxyType(scores))
        _float(self, "centroid_ms", 0.0, optional=True)
        if not isinstance(self.aggregated_summary, Mapping):
            raise TypeError("aggregated_summary: mapeo")
        _set(self, "aggregated_summary", types.MappingProxyType(
            {str(k): _number(v, f"aggregated_summary[{k}]")
             for k, v in self.aggregated_summary.items()}
        ))
        _tuple_of(self, "adjustments", str)


@dataclass(frozen=True)
class MotionRequest(Contract):
    pattern: str
    ms: int  # 50..700; nunca 0

    def __post_init__(self):
        _text(self, "pattern", choices=CORE_PATTERNS)
        _int(self, "ms", PULSE_MS_MIN, PULSE_MS_MAX)


@dataclass(frozen=True)
class FuzzyOutput(Contract):
    """``status == "mover"`` ⇔ ``motion is not None``. No mover es
    ``motion=None`` con estado explícito; nunca un pulso de 0 ms."""

    status: str
    motion: MotionRequest | None
    trace: FuzzyTrace

    def __post_init__(self):
        _text(self, "status", choices=FUZZY_STATUSES)
        _instance(self, "motion", MotionRequest, optional=True)
        _instance(self, "trace", FuzzyTrace)
        if (self.status == "mover") != (self.motion is not None):
            raise ValueError("status 'mover' si y solo si hay motion")


# ---------------------------------------------------------------------------
# 4.9 Resultado de actuación y puertos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActuationOutcome(Contract):
    """Resultado de una actuación. ``accepted`` es el ACK del firmware y NO
    prueba movimiento físico; cerrar la garra no confirma agarre."""

    kind: str  # 'drive' | 'servo' | 'enable'
    accepted: bool
    status: str  # en OUTCOME_STATUSES
    evidence: str  # en EVIDENCE
    pattern: str | None
    ms: int | None
    servo: ServoIntent | None
    submitted_at: float
    ack_at: float | None
    observed: ObservationIdentity | None  # obligatorio si evidence == "visual"
    ex_delta: float | None
    proximity_delta: float | None
    notes: tuple

    def __post_init__(self):
        _text(self, "kind", choices=OUTCOME_KINDS)
        _bool(self, "accepted")
        _text(self, "status", choices=OUTCOME_STATUSES)
        _text(self, "evidence", choices=EVIDENCE)
        _text(self, "pattern", optional=True, choices=CORE_PATTERNS)
        _int(self, "ms", PULSE_MS_MIN, PULSE_MS_MAX, optional=True)
        _instance(self, "servo", ServoIntent, optional=True)
        _float(self, "submitted_at", 0.0)
        _float(self, "ack_at", 0.0, optional=True)
        _instance(self, "observed", ObservationIdentity, optional=True)
        _float(self, "ex_delta", -4.0, 4.0, optional=True)
        _float(self, "proximity_delta", -1.0, 1.0, optional=True)
        _tuple_of(self, "notes", str)
        if self.ack_at is not None and self.ack_at < self.submitted_at:
            raise ValueError("ack_at no puede ser anterior a submitted_at")
        if self.kind == "drive":
            if self.pattern is None or self.ms is None or self.servo is not None:
                raise ValueError("drive: requiere pattern y ms, sin servo")
        elif self.servo is None or self.pattern is not None or self.ms is not None:
            raise ValueError(f"{self.kind}: requiere servo, sin pattern ni ms")
        if self.evidence == "visual" and self.observed is None:
            raise ValueError("evidence 'visual' exige un fotograma posterior observado")
        if self.kind in ("servo", "enable") and self.evidence == "visual":
            raise ValueError("servo/enable: sin retroalimentación de posición; evidencia no visual")
        if not self.accepted and self.status not in ("rechazada", "timeout", "cancelada"):
            raise ValueError("accepted=False solo con status rechazada, timeout o cancelada")


class ObservationPort(Protocol):
    """Puerto de solo lectura (modo sombra): no envía órdenes ni detiene."""

    def latest_percept(self) -> Percept | None: ...

    def now(self) -> float: ...


class MotionPort(Protocol):
    """Puerto de movimiento del Runner. NO existen arm, verify ni release:
    el armado lo autoriza el operador fuera del Runner."""

    def submit_drive(self, pattern: str, ms: int) -> Future: ...

    def submit_servo(self, name: str, degrees: int) -> Future: ...

    def enable_servo(self, name: str) -> Future: ...

    def stop(self, reason: str) -> None: ...


@dataclass(frozen=True)
class CycleRecord(Contract):
    """Registro de un ciclo para la telemetría JSONL (``logs/``)."""

    mode: str  # en AUTONOMY_MODES
    provenance: str  # en PROVENANCES
    stage: BehaviorStage
    cycle: int  # índice ≥ 0
    started_at: float
    finished_at: float
    decision: Decision | None = None
    fuzzy: FuzzyOutput | None = None
    outcome: ActuationOutcome | None = None
    notes: tuple = ()

    def __post_init__(self):
        _text(self, "mode", choices=AUTONOMY_MODES)
        _text(self, "provenance", choices=PROVENANCES)
        _instance(self, "stage", BehaviorStage)
        _int(self, "cycle", 0)
        _float(self, "started_at", 0.0)
        _float(self, "finished_at", 0.0)
        if self.finished_at < self.started_at:
            raise ValueError("finished_at no puede ser anterior a started_at")
        _instance(self, "decision", Decision, optional=True)
        _instance(self, "fuzzy", FuzzyOutput, optional=True)
        _instance(self, "outcome", ActuationOutcome, optional=True)
        _tuple_of(self, "notes", str)

    def to_jsonable(self):
        data = to_jsonable(self)
        data["contract_version"] = CONTRACT_VERSION
        data["duration_ms"] = round((self.finished_at - self.started_at) * 1000, 3)
        return data

    def to_json_line(self) -> str:
        return json.dumps(self.to_jsonable(), ensure_ascii=False, sort_keys=True)


def read_telemetry_line(line: str) -> dict:
    """Lee una línea JSONL de ``CycleRecord`` (v1 o v2) como diccionario plano.

    Los registros v1 no tienen ``decision.motion`` ni ``decision.alternatives``:
    se completan con ``None`` y ``[]`` para que un lector trate ambas versiones
    igual. Una versión desconocida o un JSON inválido ⇒ ``ValueError``.
    """
    if not isinstance(line, str):
        raise TypeError("line: texto JSON")
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Telemetría: JSON inválido ({exc.msg})") from None
    if not isinstance(data, dict):
        raise ValueError("Telemetría: se esperaba un objeto")
    version = data.get("contract_version")
    if isinstance(version, bool) or version not in READABLE_CONTRACT_VERSIONS:
        raise ValueError(f"Telemetría: versión de contrato no soportada {version!r}")
    decision = data.get("decision")
    if isinstance(decision, dict):
        decision.setdefault("motion", None)
        decision.setdefault("alternatives", [])
    return data
