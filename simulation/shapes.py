"""Clasificador simulado: ``TrackShape`` a partir de la verdad terreno.

**Doble de prueba rotulado como tal.** No ejecuta ninguna red, no produce
confianzas (``confidence`` siempre nulo: no se inventan) y **no es evidencia del
rendimiento de la CNN**. Reproduce el consenso temporal N/M de forma
esquemática para que la heurística vea los mismos estados que verá con M2:

* menos de ``consensus_frames`` fotogramas nuevos del track ⇒ ``pendiente``;
* recorte menor que ``min_crop_px`` (si se fija) ⇒ ``insuficiente``;
* distractor ⇒ ``rechazada`` (``no_objetivo``);
* objeto marcado como incierto ⇒ ``incierta`` para siempre;
* en otro caso ⇒ ``confirmada`` con la forma real, salvo error inyectado
  (``confusion`` explícita por objeto o ``error_rate`` con semilla fija).
"""

from __future__ import annotations

from collections import deque
import hashlib
import random

from app.contracts import SHAPES, ModelIdentity, ObservationIdentity, TrackShape

# Identidad de modelo FICTICIA: deja claro en cualquier traza que no es una CNN.
SIMULATED_MODEL = ModelIdentity(
    version="simulado-no-cnn",
    sha256=hashlib.sha256(b"clasificador simulado M4 - no es un modelo").hexdigest(),
    preprocessing_id="simulado",
)


class SimulatedShapeSource:
    def __init__(
        self,
        world,
        consensus_frames: int = 3,
        error_rate: float = 0.0,
        confusion: dict | None = None,
        uncertain: set | frozenset = frozenset(),
        min_crop_px: int | None = None,
        model: ModelIdentity = SIMULATED_MODEL,
        seed: int = 0,
    ):
        if not 0.0 <= error_rate <= 1.0:
            raise ValueError("error_rate en [0, 1]")
        if type(consensus_frames) is not int or consensus_frames < 1:
            raise ValueError("consensus_frames: entero ≥ 1")
        confusion = dict(confusion or {})
        for label in confusion.values():
            if label not in SHAPES:
                raise ValueError(f"confusion: forma desconocida {label!r}")
        self.world = world
        self.consensus_frames = consensus_frames
        self.error_rate = error_rate
        self.confusion = confusion
        self.uncertain = frozenset(uncertain)
        self.min_crop_px = min_crop_px
        self.model = model
        self.rng = random.Random(seed + 104729)
        self._tracks = {}  # (scope, track_id) → {"sources": deque, "label": str|None}
        self._last_frame = {}  # scope → último frame_id consumido

    def update(self, identity: ObservationIdentity, observation, track_to_object: dict) -> dict:
        """Consenso para el fotograma ``identity``; devuelve ``track_id → TrackShape``."""
        scope = identity.scope
        is_new = identity.frame_id > self._last_frame.get(scope, -1)
        if is_new:
            self._last_frame[scope] = identity.frame_id
        shapes = {}
        for detection in observation.objects:
            track_id = detection.track_id
            oid = track_to_object.get(track_id)
            if track_id is None or oid is None:
                continue
            obj = self.world.object(oid)
            entry = self._tracks.setdefault((scope, track_id), {
                "sources": deque(maxlen=self.consensus_frames), "label": None, "oid": oid,
            })
            if entry["oid"] != oid:  # el id de track se reutilizó para otro objeto
                entry.update(sources=deque(maxlen=self.consensus_frames), label=None, oid=oid)
            if is_new:
                entry["sources"].append(identity)
            crop_px = min(detection.box[2], detection.box[3])
            shapes[track_id] = self._shape(track_id, scope, obj, entry, crop_px)
        return shapes

    def _true_label(self, obj):
        if obj.oid in self.confusion:
            return self.confusion[obj.oid]
        if self.error_rate and self.rng.random() < self.error_rate:
            return self.rng.choice([s for s in SHAPES if s != obj.shape])
        return obj.shape

    def _shape(self, track_id, scope, obj, entry, crop_px):
        generation, revision, provenance = scope
        sources = tuple(entry["sources"])
        seen = len(sources)

        def make(state, label=None, agree=0):
            return TrackShape(track_id, generation, revision, provenance, self.model, state,
                              label, None, agree, seen, crop_px, sources)

        if self.min_crop_px is not None and crop_px < self.min_crop_px:
            entry["sources"].clear()
            return TrackShape(track_id, generation, revision, provenance, self.model,
                              "insuficiente", None, None, 0, 0, crop_px, ())
        if seen < self.consensus_frames:
            return make("pendiente")
        if obj.shape == "distractor":
            return make("rechazada", "no_objetivo", seen)
        if obj.oid in self.uncertain:
            return make("incierta")
        if entry["label"] is None:
            entry["label"] = self._true_label(obj)  # una vez por track (determinista)
        return make("confirmada", entry["label"], seen)
