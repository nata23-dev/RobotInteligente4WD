"""Percepción fusionada (módulo M4): ``Observation`` + consenso CNN → ``Percept``.

Lógica pura: no importa ``cv2``, ``hardware``, ``control``, ``ui`` ni la difusa,
y no lee el reloj (todos los instantes llegan dentro de la ``Observation``).
Acepta como detecciones y marcadores cualquier objeto con los atributos de
``ai.perception.ObjectDetection`` y ``ai.perception.Marker`` (no se importa ese
módulo para no arrastrar OpenCV a la lógica de decisión).

Fórmulas (``W``, ``H`` = ``observation.dimensions``):

* ``ex = (cx − x_target·W) / (W/2)`` recortado a [−2, 2]; ``cx`` es el centroide
  (suavizado por el seguimiento) en píxeles. ``ex < 0``: objeto a la izquierda.
* ``size_norm = sqrt(area_ratio)`` (= ``apparent_size`` de la detección)
  recortado a [0, 1,5].
* ``bottom_y = (y + h) / H`` recortado a [0, 1].
* ``in_grip_roi``: el centroide normalizado ``(cx/W, cy/H)`` cae dentro del
  rectángulo normalizado ``grip_roi = (x, y, ancho, alto)`` (bordes incluidos).
* Marcadores: ``ex`` con la misma fórmula sobre ``Marker.center``;
  ``size_norm = apparent_size / sqrt(W·H)`` recortado a [0, 1,5].
  ``Marker.apparent_size`` es el lado medio en píxeles (perímetro/4), así que
  ``size_norm ≈ sqrt(área_del_marcador / área_de_imagen)``, análogo al de los
  objetos.

``x_target`` (0,5 por defecto = centro de la imagen) está **sin calibrar**
mientras ``autonomy.grip.x_target`` sea nulo; la compuerta de configuración ya
lo avisa (``x_objetivo_nulo``).

El consenso de forma (``TrackShape``) llega de fuera (M2/M6). Un track sin
consenso, o con un consenso de otro ámbito/track, recibe un ``TrackShape``
``sin_modelo``: **jamás** se inventan etiquetas ni confianzas. Los motivos de
descarte se devuelven aparte (``PerceptBuilder.last_diagnostics``), nunca
dentro del contrato.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import numbers

from app.contracts import (
    COLORS,
    MarkerEstimate,
    ObservationIdentity,
    Percept,
    TargetEstimate,
    TrackShape,
)

# Valor por defecto de config["vision"]["grip_roi"] (app/vision_config.py).
DEFAULT_GRIP_ROI = (0.35, 0.65, 0.30, 0.30)


def _finite(value, name) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name}: se esperaba un número")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}: valor no finito (NaN o infinito)")
    return value


def _clip(value, low, high):
    return min(high, max(low, value))


def _pair(value, name):
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"{name}: se esperaba un par (x, y)")
    return _finite(value[0], f"{name}[0]"), _finite(value[1], f"{name}[1]")


def _dimensions(observation):
    dims = observation.dimensions
    if not isinstance(dims, (tuple, list)) or len(dims) < 2:
        raise ValueError("observation.dimensions: se esperaba (ancho, alto)")
    out = []
    for value, name in zip(dims[:2], ("ancho", "alto")):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"observation.dimensions: {name} debe ser entero")
        if int(value) <= 0:
            raise ValueError(f"observation.dimensions: {name} debe ser > 0")
        out.append(int(value))
    return out[0], out[1]


def validate_grip_roi(roi) -> tuple:
    """Valida un rectángulo normalizado ``(x, y, ancho, alto)`` dentro de [0, 1]."""
    if isinstance(roi, (str, bytes)) or not isinstance(roi, (tuple, list)) or len(roi) != 4:
        raise TypeError("grip_roi: (x, y, ancho, alto) normalizados")
    x, y, w, h = (_finite(v, "grip_roi") for v in roi)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1 + 1e-9 or y + h > 1 + 1e-9:
        raise ValueError("grip_roi: rectángulo dentro de [0, 1] con ancho y alto > 0")
    return (x, y, w, h)


def horizontal_error(cx: float, width: int, x_target: float) -> float:
    """``ex = (cx − x_target·W)/(W/2)`` recortado a [−2, 2]."""
    return _clip((cx - x_target * width) / (width / 2.0), -2.0, 2.0)


class PerceptBuilder:
    """Construye ``Percept`` y cuenta fotogramas consecutivos confirmados por track.

    El único estado es el contador ``confirmed_frames`` por
    ``(generation, vision_revision, provenance, track_id)`` y el último
    ``frame_id`` contado. Al cambiar el ámbito se reinicia todo; al perder un
    track (no aparece en un fotograma nuevo) su contador se borra. Un fotograma
    repetido o atrasado (``frame_id`` ≤ último contado) no incrementa nada.
    """

    def __init__(
        self,
        x_target: float = 0.5,
        grip_roi: tuple = DEFAULT_GRIP_ROI,
        min_confirmed_frames: int = 0,
    ):
        x_target = _finite(x_target, "x_target")
        if not 0.0 <= x_target <= 1.0:
            raise ValueError("x_target: fracción del ancho en [0, 1]")
        if isinstance(min_confirmed_frames, bool) or not isinstance(min_confirmed_frames, int):
            raise TypeError("min_confirmed_frames: entero")
        if min_confirmed_frames < 0:
            raise ValueError("min_confirmed_frames: entero ≥ 0")
        self.x_target = x_target
        self.grip_roi = validate_grip_roi(grip_roi)
        # 0 = se incluyen todos los tracks válidos; N > 0 omite los que llevan
        # menos de N fotogramas confirmados (y lo anota en el diagnóstico).
        self.min_confirmed_frames = min_confirmed_frames
        self.last_diagnostics: tuple = ()
        self.reset()

    def reset(self) -> None:
        self._scope = None
        self._last_frame_id = None
        self._counts: dict[int, int] = {}
        self.last_diagnostics = ()

    # -- API ---------------------------------------------------------------

    def build(
        self,
        observation,
        provenance: str,
        shapes: Mapping,
        content_digest: str | None = None,
    ) -> Percept:
        percept, _ = self.build_with_diagnostics(observation, provenance, shapes, content_digest)
        return percept

    def build_with_diagnostics(self, observation, provenance, shapes, content_digest=None):
        """Como ``build``, pero devuelve también la tupla de diagnósticos."""
        if shapes is None:
            shapes = {}
        if not isinstance(shapes, Mapping):
            raise TypeError("shapes: mapeo track_id → TrackShape")
        if observation.frame_id is None:
            raise ValueError("observation.frame_id: requerido para la identidad")
        identity = ObservationIdentity(
            generation=observation.generation,
            frame_id=observation.frame_id,
            vision_revision=observation.vision_revision,
            received_at=observation.received_at,
            provenance=provenance,
            content_digest=content_digest,
        )
        width, height = _dimensions(observation)
        perception_ms = _finite(observation.processing_ms, "observation.processing_ms")
        if perception_ms < 0:
            raise ValueError("observation.processing_ms: debe ser ≥ 0")
        diagnostics = []

        # Contadores de fotogramas confirmados (se calculan sin mutar hasta el final).
        if identity.scope != self._scope:
            counts, last_frame = {}, None
            if self._scope is not None:
                diagnostics.append("ambito_cambiado: contadores reiniciados")
        else:
            counts, last_frame = self._counts, self._last_frame_id
        is_new = last_frame is None or identity.frame_id > last_frame
        if not is_new:
            diagnostics.append(f"fotograma_no_nuevo: frame_id {identity.frame_id} ≤ {last_frame}")

        targets, new_counts = [], {}
        for detection in observation.objects:
            track_id = getattr(detection, "track_id", None)
            if track_id is None or getattr(detection, "valid", False) is not True:
                continue
            target, confirmed = self._target(
                detection, identity, width, height, shapes, counts, is_new, diagnostics
            )
            if target is None:
                continue
            new_counts[target.track_id] = target.confirmed_frames if confirmed else 0
            if target.confirmed_frames < self.min_confirmed_frames:
                diagnostics.append(
                    f"track {target.track_id}: omitido ({target.confirmed_frames} fotogramas "
                    f"confirmados < {self.min_confirmed_frames})"
                )
                continue
            targets.append(target)

        markers = tuple(self._marker(m, width, height) for m in observation.markers)
        percept = Percept(identity, tuple(targets), markers, perception_ms)

        # Solo ahora (todo validado) se actualiza el estado del constructor.
        if is_new:
            self._scope = identity.scope
            self._last_frame_id = identity.frame_id
            self._counts = new_counts
        self.last_diagnostics = tuple(diagnostics)
        return percept, self.last_diagnostics

    # -- Internos -------------------------------------------------------------

    def _target(self, detection, identity, width, height, shapes, counts, is_new, diagnostics):
        track_id = detection.track_id
        if isinstance(track_id, bool) or not isinstance(track_id, numbers.Integral):
            raise TypeError("ObjectDetection.track_id: entero")
        track_id = int(track_id)
        color = detection.color
        if color not in COLORS:
            raise ValueError(f"track {track_id}: color HSV no admitido {color!r}")
        cx, cy = _pair(detection.centroid, f"track {track_id}: centroid")
        area_ratio = _finite(detection.area_ratio, f"track {track_id}: area_ratio")
        if area_ratio < 0:
            raise ValueError(f"track {track_id}: area_ratio negativo")
        box = tuple(detection.box)
        if len(box) != 4:
            raise TypeError(f"track {track_id}: box (x, y, ancho, alto)")
        bottom = (_finite(box[1], "box.y") + _finite(box[3], "box.alto")) / height
        rx, ry, rw, rh = self.grip_roi
        nx, ny = cx / width, cy / height
        confirmed = getattr(detection, "confirmed", False) is True
        if confirmed:
            # Fotograma repetido/atrasado: se conserva la cuenta vigente, sin sumar.
            frames = counts.get(track_id, 0) + 1 if is_new else counts.get(track_id, 0)
        else:
            frames = 0
        shape = shapes.get(track_id)
        if shape is not None and not isinstance(shape, TrackShape):
            raise TypeError(f"track {track_id}: se esperaba TrackShape")
        if shape is not None and (shape.track_id != track_id or shape.scope != identity.scope):
            diagnostics.append(
                f"track {track_id}: TrackShape descartado (pertenece a track "
                f"{shape.track_id}, ámbito {shape.scope}); se usa sin_modelo"
            )
            shape = None
        if shape is None:
            shape = TrackShape(
                track_id, identity.generation, identity.vision_revision, identity.provenance,
                None, "sin_modelo", None, None, 0, 0, 0, (),
            )
        target = TargetEstimate(
            track_id=track_id,
            color=color,
            box=box,
            ex=horizontal_error(cx, width, self.x_target),
            size_norm=_clip(math.sqrt(area_ratio), 0.0, 1.5),
            bottom_y=_clip(bottom, 0.0, 1.0),
            in_grip_roi=(rx <= nx <= rx + rw) and (ry <= ny <= ry + rh),
            confirmed_frames=frames,
            shape=shape,
        )
        return target, confirmed

    def _marker(self, marker, width, height):
        cx, _ = _pair(marker.center, f"marcador {marker.id}: center")
        side = _finite(marker.apparent_size, f"marcador {marker.id}: apparent_size")
        if side < 0:
            raise ValueError(f"marcador {marker.id}: apparent_size negativo")
        return MarkerEstimate(
            id=marker.id,
            station=marker.station,
            ex=horizontal_error(cx, width, self.x_target),
            size_norm=_clip(side / math.sqrt(width * height), 0.0, 1.5),
            valid=marker.valid is True,
        )
