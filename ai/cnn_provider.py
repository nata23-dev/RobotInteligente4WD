"""Proveedor de formas con la CNN (módulo M2) para ``VisionObservationPort``.

``CNNShapeProvider`` implementa el ``ShapeProvider`` de M6
(``app/autonomy_integration.py``): por cada track válido con caja del fotograma
recorta la imagen normalizada con ``ai.preprocess.crop_from_box`` (la MISMA
función y el MISMO margen con que se entrenó: ``metadata.json → crop_margin``),
construye un ``CropRequest``, clasifica, aplica el consenso N/M y devuelve
``{track_id: TrackShape}`` del ámbito del fotograma.

Garantías:

* Nunca lanza hacia el Runner: cualquier error ⇒ ``{}`` (todos los tracks quedan
  ``sin_modelo`` en ``PerceptBuilder``) y un evento de diagnóstico.
* Solo fotogramas ``camara_real``/``fixture_prueba`` con imagen normalizada; en
  el mundo simulado no hay imagen y se devuelve ``{}``.
* Límite de tracks por fotograma (``max_tracks``, los de mayor área) y
  presupuesto de tiempo por llamada (``budget_ms``): al agotarse, los tracks
  restantes no se clasifican en ese fotograma (quedan ``sin_modelo`` y su
  consenso no avanza ni se inventa).

``load_shape_provider`` es lo que usa ``Application._compose`` (excepción E3):
modelo válido ⇒ ``CNNShapeProvider``; cualquier otro caso ⇒ ``NoModelShapes``
con una nota que explica por qué.
"""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import threading
import time

import numpy as np

from ai.cnn_classifier import CNNClassifier, ModelLoadError
from ai.preprocess import crop_from_box
from ai.shape_consensus import ShapeConsensus
from app.contracts import CropRequest

log = logging.getLogger(__name__)

# Fuentes en las que la CNN tiene una imagen real que clasificar.
CNN_PROVENANCES = ("camara_real", "fixture_prueba")
DEFAULT_MAX_TRACKS = 3
DEFAULT_BUDGET_MS = 90.0


class CNNShapeProvider:
    """``ShapeInputs → {track_id: TrackShape}`` con la CNN y consenso N/M."""

    source = "cnn"

    def __init__(self, classifier: CNNClassifier, consensus: ShapeConsensus, *,
                 max_tracks: int = DEFAULT_MAX_TRACKS, budget_ms: float = DEFAULT_BUDGET_MS,
                 clock=time.monotonic, perf_clock=time.perf_counter, on_event=None):
        if not classifier.identity.same_as(consensus.model):
            raise ValueError("El consenso pertenece a otro modelo")
        if type(max_tracks) is not int or max_tracks < 1:
            raise ValueError("max_tracks: entero ≥ 1")
        if not budget_ms > 0:
            raise ValueError("budget_ms: > 0")
        self.classifier = classifier
        self.consensus = consensus
        self.max_tracks = max_tracks
        self.budget_ms = float(budget_ms)
        self._clock = clock
        self._perf = perf_clock
        self._on_event = on_event
        self._lock = threading.Lock()
        self.events = deque(maxlen=50)
        self.last_error = None
        self.last_stats = {}

    # -- información para la interfaz ---------------------------------------

    @property
    def model(self):
        return self.classifier.identity

    @property
    def exploratory(self) -> bool:
        return self.classifier.exploratory

    @property
    def profile(self) -> str:
        return str(self.classifier.metadata.get("profile"))

    def describe(self) -> str:
        tag = " · modelo exploratorio" if self.exploratory else ""
        return f"CNN {self.model.version} ({self.profile}){tag}"

    def _event(self, kind, text):
        self.events.append((kind, text))
        if kind == "error":
            self.last_error = text
            log.warning("CNN: %s", text)
        if self._on_event is not None:
            try:
                self._on_event(kind, text)
            except Exception:  # un oyente defectuoso no rompe la percepción
                pass

    # -- protocolo ShapeProvider ---------------------------------------------

    def __call__(self, inputs) -> dict:
        try:
            with self._lock:
                return self._classify(inputs)
        except Exception as exc:  # jamás hacia el Runner
            self._event("error", f"clasificación omitida en este fotograma: {exc}")
            try:
                with self._lock:
                    self.consensus.reset()
            except Exception:
                pass
            return {}

    def _classify(self, inputs) -> dict:
        identity = inputs.identity
        if identity.provenance not in CNN_PROVENANCES:
            return {}
        image = inputs.normalized
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            return {}
        objects = getattr(inputs.observation, "objects", ()) or ()
        tracks = [
            o for o in objects
            if getattr(o, "valid", False) is True and getattr(o, "track_id", None) is not None
        ]
        tracks.sort(key=lambda o: -float(o.area))
        tracks = tracks[: self.max_tracks]
        self.consensus.forget_missing(identity.scope, [int(o.track_id) for o in tracks])
        started = self._perf()
        now = float(self._clock())
        shapes, classified, skipped = {}, 0, 0
        for detection in tracks:
            if (self._perf() - started) * 1000.0 > self.budget_ms:
                skipped += 1
                continue
            track_id = int(detection.track_id)
            box = tuple(int(v) for v in detection.box)
            crop, _ = crop_from_box(image, box, self.classifier.crop_margin)
            crop_px = int(min(crop.shape[0], crop.shape[1]))
            classification = None
            if crop_px >= self.consensus.min_crop_px:
                request = CropRequest(identity, track_id, box, crop, crop_px)
                classification = self.classifier.classify(request)
                classified += 1
            shapes[track_id] = self.consensus.update(identity, track_id, crop_px,
                                                     classification, now)
        if skipped:
            self._event("aviso", f"presupuesto de {self.budget_ms:.0f} ms agotado: "
                                 f"{skipped} track(s) sin clasificar en el fotograma "
                                 f"{identity.frame_id}")
        self.last_stats = {
            "frame_id": identity.frame_id,
            "tracks": len(tracks),
            "classified": classified,
            "skipped": skipped,
            "elapsed_ms": round((self._perf() - started) * 1000.0, 3),
        }
        return shapes


# ---------------------------------------------------------------------------
# Carga desde la configuración de autonomía (excepción E3)
# ---------------------------------------------------------------------------


def build_provider(model_dir, classifier_cfg, **kwargs) -> CNNShapeProvider:
    """Carga el modelo de ``model_dir`` con la sección ``classifier`` de la
    configuración de autonomía. Lanza ``ModelLoadError``/``ValueError``.

    Umbrales y ``min_crop_px``: el valor de la configuración del usuario si no es
    ``None``; si es ``None``, el recomendado del modelo (``metadata.json``). La
    compuerta ``min_crop_px_nulo`` de M1 sigue mirando la CONFIGURACIÓN: el
    valor recomendado no la levanta (ver docs/CNN.md §8).
    """
    classifier = CNNClassifier.load(
        model_dir,
        confidence_threshold=classifier_cfg.get("confidence_threshold"),
        margin_threshold=classifier_cfg.get("margin_threshold"),
    )
    min_crop = classifier_cfg.get("min_crop_px")
    consensus = ShapeConsensus(
        classifier.identity,
        classifier_cfg["consensus_n"],
        classifier_cfg["consensus_m"],
        classifier.recommended_min_crop_px if min_crop is None else min_crop,
        classifier_cfg["max_age_s"],
    )
    return CNNShapeProvider(classifier, consensus, **kwargs)


def load_shape_provider(autonomy_cfg, root, on_event=None):
    """``(proveedor, nota)``: ``CNNShapeProvider`` si hay un modelo válido en
    ``root / classifier.model_dir``; si no, ``NoModelShapes`` y el motivo.

    Nunca lanza: un fallo no impide abrir la aplicación ni cambia la autonomía.
    """
    from app.autonomy_integration import NoModelShapes

    try:
        classifier_cfg = autonomy_cfg["classifier"]
        model_dir = Path(classifier_cfg["model_dir"])
        model_dir = model_dir if model_dir.is_absolute() else Path(root) / model_dir
        if not (model_dir / "metadata.json").is_file():
            return NoModelShapes(), f"Sin modelo CNN en {model_dir}"
        provider = build_provider(model_dir, classifier_cfg, on_event=on_event)
    except ModelLoadError as exc:
        return NoModelShapes(), f"Modelo CNN rechazado: {exc}"
    except Exception as exc:  # configuración inesperada, error de E/S, etc.
        return NoModelShapes(), f"Modelo CNN no cargado: {exc}"
    return provider, f"Modelo cargado: {provider.describe()}"
