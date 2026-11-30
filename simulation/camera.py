"""Cámara simulada: proyección pinhole aproximada → ``Observation`` sintética.

Produce los mismos dataclasses reales (``ai.perception.ObjectDetection`` y
``Marker``, ``app.models.Observation``) para que ``ai/percept.py`` se ejercite
igual que con visión real. Geometría FICTICIA (no medida): 320×240 px, campo
horizontal de 60°, horizonte al 42 % de la altura, cámara a 5,5 cm del suelo.
Con esa geometría ``size_norm ≈ sqrt(relleno)·tamaño_cm/distancia_cm``.

Fallos inyectables: latencia (en fotogramas), pérdida, fotogramas atrasados
(``frame_id`` anterior), video congelado (``content_digest`` repetido) y
reconexión (nueva ``generation``; el seguimiento se reinicia).

El seguimiento simulado asocia por verdad terreno (identificador del objeto):
**no** es el ``Tracker`` real (que usa ``time.monotonic`` y no admite un reloj
simulado). Un track se confirma tras ``confirm_frames`` fotogramas seguidos y se
pierde tras ``lost_frames`` fotogramas sin verse.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import hashlib
import math
import random

from ai.perception import Marker, ObjectDetection
from app.models import Observation
from simulation.world import HELD_FORWARD, World

# ROI de agarre coherente con esta geometría simulada (no es config["grip_roi"]).
SIM_GRIP_ROI = (0.30, 0.58, 0.40, 0.37)
FILL = {"cubo": 1.0, "cilindro": 0.85, "prisma_triangular": 0.75, "distractor": 0.9}


@dataclass(frozen=True)
class Snapshot:
    objects: tuple  # ObjectDetection con track_id
    markers: tuple
    track_to_object: tuple  # ((track_id, oid), ...)
    content: str  # resumen determinista del contenido


@dataclass(frozen=True)
class SimFrame:
    observation: Observation
    track_to_object: dict
    content_digest: str
    late: bool = False
    frozen: bool = False


class SimCamera:
    def __init__(
        self,
        world: World,
        width: int = 320,
        height: int = 240,
        hfov_deg: float = 60.0,
        horizon_frac: float = 0.42,
        camera_height_cm: float = 5.5,
        latency_frames: int = 0,
        drop_rate: float = 0.0,
        late_rate: float = 0.0,
        jitter_px: float = 0.3,
        confirm_frames: int = 2,
        lost_frames: int = 4,
        generation: str = "sim-g1",
        vision_revision: int = 0,
        seed: int = 0,
    ):
        if not (0 <= drop_rate < 1 and 0 <= late_rate < 1):
            raise ValueError("SimCamera: tasas en [0, 1)")
        if type(latency_frames) is not int or latency_frames < 0:
            raise ValueError("SimCamera: latency_frames entero ≥ 0")
        self.world = world
        self.width, self.height = width, height
        self.focal = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.horizon = horizon_frac * height
        self.camera_height = camera_height_cm
        self.latency_frames = latency_frames
        self.drop_rate, self.late_rate = drop_rate, late_rate
        self.jitter_px = jitter_px
        self.confirm_frames, self.lost_frames = confirm_frames, lost_frames
        self.vision_revision = vision_revision
        self.rng = random.Random(seed + 7919)
        self.frame_id = 0
        self.frozen_remaining = 0
        self._frozen_frame = None
        self.generation = generation
        self._reset_tracking()

    # -- Control de fallos -------------------------------------------------------

    def reconnect(self, generation: str) -> None:
        """Simula una reconexión: nueva generación y seguimiento reiniciado."""
        if not generation or generation == self.generation:
            raise ValueError("reconnect: generación nueva y no vacía")
        self.generation = generation
        self._reset_tracking()

    def freeze(self, frames: int) -> None:
        """Los próximos ``frames`` fotogramas repiten contenido y digest."""
        self.frozen_remaining = int(frames)

    def _reset_tracking(self):
        self.tracks = {}  # oid → {"id", "hits", "misses"}
        self.next_track = 1
        self.history = deque(maxlen=self.latency_frames + 1)
        self.delivered = deque(maxlen=10)  # (frame_id, SimFrame) entregados en esta generación
        self._frozen_frame = None

    # -- Proyección --------------------------------------------------------------

    def _project_object(self, obj):
        if obj.hidden:
            return None
        if obj.state == "garra":
            forward, left = HELD_FORWARD, 0.0
        else:
            forward, left = self.world.relative(obj.x, obj.y)
        if forward <= 3.0:
            return None
        f, size = self.focal, obj.size_cm
        u = self.width / 2 - f * left / forward
        w = f * size / forward
        bottom = self.horizon + f * self.camera_height / forward
        top = self.horizon + f * (self.camera_height - size) / forward
        x0, x1 = u - w / 2, u + w / 2
        if w < 4 or x0 < 0 or top < 0 or x1 > self.width - 1 or bottom > self.height - 1:
            return None  # fuera de imagen o en contacto con el borde (la visión lo descartaría)
        return x0, top, w, bottom - top

    def _project_marker(self, station):
        forward, left = self.world.relative(station.x, station.y)
        if forward <= 5.0:
            return None
        f = self.focal
        side = f * station.size_cm / forward
        u = self.width / 2 - f * left / forward
        v = self.horizon
        half = side / 2
        if u - half < 0 or u + half > self.width - 1 or v - half < 0 or v + half > self.height - 1:
            return None
        corners = ((u - half, v - half), (u + half, v - half), (u + half, v + half),
                   (u - half, v + half))
        position = (u / (self.width - 1), v / (self.height - 1))
        return Marker(station.marker_id, corners, (u, v), side, position,
                      2 * position[0] - 1, station.name)

    def _render(self) -> Snapshot:
        seen = set()
        detections, mapping = [], []
        area_total = self.width * self.height
        for obj in sorted(self.world.objects, key=lambda o: o.oid):
            box = self._project_object(obj)
            if box is None:
                continue
            seen.add(obj.oid)
            track = self.tracks.get(obj.oid)
            if track is None:
                track = {"id": self.next_track, "hits": 0, "misses": 0}
                self.next_track += 1
                self.tracks[obj.oid] = track
            track["hits"] = track["hits"] + 1 if track["misses"] == 0 else 1
            track["misses"] = 0
            x0, y0, w, h = box
            cx = x0 + w / 2 + self.rng.gauss(0.0, self.jitter_px)
            cy = y0 + h / 2 + self.rng.gauss(0.0, self.jitter_px)
            bx, by = int(math.floor(x0)), int(math.floor(y0))
            bw, bh = max(1, int(round(w))), max(1, int(round(h)))
            area = FILL[obj.shape] * w * h
            ratio = area / area_total
            position = (cx / (self.width - 1), cy / (self.height - 1))
            detections.append(ObjectDetection(
                color=obj.color, box=(bx, by, bw, bh), centroid=(cx, cy), area=area,
                area_ratio=ratio, position=position, error_x=2 * position[0] - 1,
                apparent_size=math.sqrt(ratio), quality=1.0, track_id=track["id"],
                confirmed=track["hits"] >= self.confirm_frames, stable_centroid=(cx, cy),
                valid=True, reason="", extent=FILL[obj.shape], fill_ratio=FILL[obj.shape],
            ))
            mapping.append((track["id"], obj.oid))
        for oid in list(self.tracks):
            if oid not in seen:
                self.tracks[oid]["misses"] += 1
                self.tracks[oid]["hits"] = 0
                if self.tracks[oid]["misses"] > self.lost_frames:
                    del self.tracks[oid]
        markers = tuple(m for m in (self._project_marker(s) for s in self.world.stations) if m)
        content = "|".join(
            f"{d.track_id}:{d.box}" for d in detections
        ) + "#" + "|".join(f"{m.id}:{m.center[0]:.1f}:{m.apparent_size:.1f}" for m in markers)
        return Snapshot(tuple(detections), markers, tuple(mapping), content)

    # -- Captura -------------------------------------------------------------------

    def capture(self, now: float) -> SimFrame | None:
        """Un periodo de cámara. Devuelve el fotograma ENTREGADO o ``None`` (perdido)."""
        self.history.append(self._render())
        self.frame_id += 1
        if self.frozen_remaining > 0 and self._frozen_frame is not None:
            self.frozen_remaining -= 1
            base = self._frozen_frame
            obs = replace(base.observation, frame_id=self.frame_id, received_at=now)
            frame = SimFrame(obs, base.track_to_object, base.content_digest, frozen=True)
            self.delivered.append((self.frame_id, frame))
            return frame
        if self.rng.random() < self.drop_rate:
            return None
        if self.delivered and self.rng.random() < self.late_rate:
            # Fotograma atrasado: llega ahora uno con frame_id anterior al último.
            # El más antiguo retenido (hasta ~10 fotogramas atrás): contenido viejo con
            # received_at actual, el peligro real de un fotograma atrasado.
            old_id, old = self.delivered[0]
            obs = replace(old.observation, received_at=now)
            return SimFrame(obs, old.track_to_object, old.content_digest, late=True)
        snapshot = self.history[0]  # latencia: contenido de hace N fotogramas
        digest = hashlib.sha256(
            f"{self.generation}:{self.frame_id}:{snapshot.content}".encode()
        ).hexdigest()[:32]
        obs = Observation(
            frame_id=self.frame_id,
            generation=self.generation,
            received_at=now,
            dimensions=(self.width, self.height),
            processing_ms=0.0,
            objects=snapshot.objects,
            markers=snapshot.markers,
            vision_revision=self.vision_revision,
            stage="Simulación",
        )
        frame = SimFrame(obs, dict(snapshot.track_to_object), digest)
        self.delivered.append((self.frame_id, frame))
        self._frozen_frame = frame
        return frame
