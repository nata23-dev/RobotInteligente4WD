"""Consenso temporal N/M de la forma de cada track (módulo M2). Lógica PURA.

Convierte la secuencia de ``ShapeClassification`` de un track en un
``TrackShape`` (contratos v1) con los estados de ``TRACK_STATES``:

* ``insuficiente``: el recorte actual es menor que ``min_crop_px`` (no se clasifica).
* ``pendiente``: aún no hay ``M`` fotogramas clasificados en la ventana.
* ``confirmada``: ≥ ``N`` votos **aceptados** coinciden en una forma de ``SHAPES``
  y esa forma es la única más votada.
* ``rechazada``: ídem con ``no_objetivo``.
* ``incierta``: ventana llena (``M`` fotogramas) sin mayoría de ``N``.

Ventana (decisión de seguridad documentada en ``docs/CNN.md`` §7): son los
**últimos M fotogramas clasificados** del mismo ámbito, aceptados o no; solo los
aceptados votan. Así, una racha de fotogramas dudosos (``desconocido``) diluye
los votos en lugar de ignorarse: es más conservador que contar solo las M
últimas aceptadas, que confirmaría con 3 aceptadas entre 100 dudosas.

Ámbito: ``(generation, vision_revision, provenance)`` + ``track_id``. Un cambio
de ámbito reinicia TODOS los tracks; un track que desaparece se olvida
(``forget_missing``); un cambio de modelo exige un consenso nuevo. Los votos
caducan con ``max_age_s`` (reloj monotónico explícito, el mismo que
``ObservationIdentity.received_at``). Sin E/S, sin reloj propio, sin hilos.

M2d (modelos de forma Y color): el voto de un fotograma aceptado es el PAR
``(forma, color)``; un mismo track que pasa de «cubo rojo» a «cubo azul» son
dos votos distintos (el cambio de color cuenta como desacuerdo). Con un modelo
de solo forma el color es ``None`` y todo funciona exactamente como antes. El
color consensuado del track se consulta con ``color_of(track_id)`` (el contrato
``TrackShape`` no lleva color). Un fotograma **vetado** por la segunda opinión
HSV (``veto=True``) entra en la ventana como NO aceptado (no vota) y el
resultado de ESE fotograma es ``incierta``: no confirma.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
import numbers

from app.contracts import (
    SHAPES,
    ModelIdentity,
    ObservationIdentity,
    ShapeClassification,
    TrackShape,
)


def _positive_int(value, name, low=1):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < low:
        raise ValueError(f"{name}: entero ≥ {low}")
    return int(value)


def vote(accepted_labels, consensus_n: int, consensus_m: int, window_len: int):
    """Regla N/M sobre una ventana ya recortada (función pura, la usa también M2
    para simular el consenso al evaluar).

    ``accepted_labels``: etiquetas de los fotogramas ACEPTADOS de la ventana. M2d:
    también pares ``(forma, color)``; la clase del par es su primer elemento y
    se devuelve el par completo.
    ``window_len``: fotogramas clasificados en la ventana (aceptados o no).
    Devuelve ``(estado, etiqueta, votos_de_la_mas_votada)`` con estado en
    ``confirmada``/``rechazada``/``pendiente``/``incierta``.
    """
    counts = Counter(accepted_labels)
    ranked = counts.most_common()
    best, agree = (ranked[0] if ranked else (None, 0))
    unique = len(ranked) < 2 or ranked[1][1] < agree
    if agree >= consensus_n and unique:
        base = best[0] if isinstance(best, tuple) else best
        if base in SHAPES:
            return "confirmada", best, agree
        if base == "no_objetivo":
            return "rechazada", best, agree
    if window_len < consensus_m:
        return "pendiente", None, agree
    return "incierta", None, agree


@dataclass(frozen=True)
class _Vote:
    identity: ObservationIdentity
    label: str
    accepted: bool
    confidence: float
    color: str | None = None  # M2d: color aceptado por la CNN (None en modelos de solo forma)

    @property
    def key(self):
        """Lo que se vota: la forma, o el par (forma, color) si el modelo da color."""
        return self.label if self.color is None else (self.label, self.color)


class ShapeConsensus:
    """Consenso N/M por track para UN modelo. Ver docstring del módulo."""

    def __init__(self, model: ModelIdentity, consensus_n: int, consensus_m: int,
                 min_crop_px: int, max_age_s: float):
        if not isinstance(model, ModelIdentity):
            raise TypeError("model: ModelIdentity")
        self.model = model
        self.consensus_n = _positive_int(consensus_n, "consensus_n")
        self.consensus_m = _positive_int(consensus_m, "consensus_m")
        if self.consensus_n > self.consensus_m:
            raise ValueError("consensus_n no puede superar consensus_m")
        self.min_crop_px = _positive_int(min_crop_px, "min_crop_px")
        if isinstance(max_age_s, bool) or not isinstance(max_age_s, numbers.Real):
            raise ValueError("max_age_s: número > 0")
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s: número > 0")
        self.max_age_s = float(max_age_s)
        self._scope = None
        self._tracks: dict[int, deque] = {}
        self._colors: dict[int, str | None] = {}

    # -- gestión del estado ---------------------------------------------------

    def reset(self) -> None:
        self._scope = None
        self._tracks = {}
        self._colors = {}

    def color_of(self, track_id) -> str | None:
        """Color del ÚLTIMO consenso confirmado del track (M2d) o ``None``."""
        return self._colors.get(track_id)

    def forget_missing(self, scope: tuple, track_ids) -> None:
        """Olvida los tracks del ámbito ``scope`` que ya no están en ``track_ids``."""
        if scope != self._scope:
            self.reset()
            self._scope = scope
            return
        keep = set(track_ids)
        for track_id in list(self._tracks):
            if track_id not in keep:
                del self._tracks[track_id]
                self._colors.pop(track_id, None)

    def _enter_scope(self, scope):
        if scope != self._scope:
            self._tracks = {}
            self._colors = {}
            self._scope = scope

    def _window(self, track_id, now):
        window = self._tracks.setdefault(track_id, deque(maxlen=self.consensus_m))
        # Caducidad: un voto más viejo que max_age_s deja de contar.
        while window and now - window[0].identity.received_at > self.max_age_s:
            window.popleft()
        return window

    # -- actualización --------------------------------------------------------

    def update(self, identity: ObservationIdentity, track_id: int, crop_px: int,
               classification: ShapeClassification | None, now: float,
               veto: bool = False) -> TrackShape:
        """Incorpora el fotograma ``identity`` del track y devuelve su ``TrackShape``.

        ``classification`` es ``None`` cuando no se clasificó (recorte insuficiente).
        ``veto`` (M2d): la segunda opinión HSV vetó este fotograma; no vota y el
        resultado de este fotograma es ``incierta`` (nunca confirma).
        """
        if type(veto) is not bool:
            raise TypeError("veto: booleano")
        if not isinstance(identity, ObservationIdentity):
            raise TypeError("identity: ObservationIdentity")
        track_id = _positive_int(track_id, "track_id")
        crop_px = _positive_int(crop_px, "crop_px", low=0)
        if isinstance(now, bool) or not isinstance(now, numbers.Real) or not math.isfinite(now):
            raise ValueError("now: número finito")
        now = float(now)
        self._enter_scope(identity.scope)
        window = self._window(track_id, now)
        insufficient = crop_px < self.min_crop_px
        if not insufficient:
            if not isinstance(classification, ShapeClassification):
                raise TypeError("classification: ShapeClassification con recorte suficiente")
            if classification.identity != identity or classification.track_id != track_id:
                raise ValueError("classification: pertenece a otro fotograma o track")
            if not self.model.same_as(classification.model):
                raise ValueError("classification: producida por otro modelo")
            if window and window[-1].identity.frame_id == identity.frame_id:
                window.pop()  # el mismo fotograma no vota dos veces
            accepted_now = classification.accepted and not veto
            window.append(_Vote(identity, classification.label, accepted_now,
                                classification.confidence,
                                classification.color if accepted_now else None))
            # El fotograma recién añadido puede ser ya viejo respecto a now.
            window = self._window(track_id, now)
        accepted = [v for v in window if v.accepted]
        state, key, agree = vote([v.key for v in accepted], self.consensus_n,
                                 self.consensus_m, len(window))
        if insufficient:
            state, key = "insuficiente", None
        elif veto and state == "confirmada":
            # Desacuerdo CNN–HSV con veto activo en ESTE fotograma: no confirma.
            state, key = "incierta", None
        if state in ("confirmada", "rechazada"):
            agreeing = [v for v in accepted if v.key == key]
            sources = tuple(v.identity for v in agreeing)
            confidence = sum(v.confidence for v in agreeing) / len(agreeing)
        else:
            sources = tuple(v.identity for v in window)
            confidence = None
        label, color = (key if isinstance(key, tuple) else (key, None))
        if state == "confirmada":
            self._colors[track_id] = color
        else:
            self._colors.pop(track_id, None)
        generation, revision, provenance = identity.scope
        return TrackShape(
            track_id=track_id,
            generation=generation,
            vision_revision=revision,
            provenance=provenance,
            model=self.model,
            state=state,
            label=label,
            confidence=None if confidence is None else min(1.0, max(0.0, confidence)),
            frames_agree=agree,
            frames_seen=len(window),
            crop_px=crop_px,
            sources=sources,
        )
