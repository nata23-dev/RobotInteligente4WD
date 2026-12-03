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

M2d (modelo de forma Y color): cada fotograma con color de la CNN pasa por la
segunda opinión HSV independiente (``ai.color_check``) con los rangos de la
configuración de visión EN USO (``vision_config``, una función que la devuelve;
sin ella se usa el color que el propio detector HSV asignó al track). El veto
por desacuerdo es configurable por color (``classifier.color_veto``); un
fotograma vetado no vota y su resultado es ``incierta``.

M2e: el ESTIMADOR de esa segunda opinión es configurable
(``classifier.color_veto_estimator``): ``lab_seg_kmeans`` por defecto (robusto a
la luz azulada; no usa los rangos HSV) o ``hsv_rangos`` (el histórico, con
``vision_config``). Si el estimador falla, se usa el color del detector.

El acuerdo CNN–color se cuenta SIEMPRE por color (``agreement_summary``) y el
texto por track para la interfaz sale de ``track_text`` (sin porcentajes
inventados; «HSV: …» o «Lab: …» según el estimador).
"""

from __future__ import annotations

from collections import Counter, deque
import logging
from pathlib import Path
import threading
import time

import numpy as np

from ai.cnn_classifier import CNNClassifier, ModelLoadError
from ai.color_check import ColorVetoPolicy, check_color, crop_check, make_veto_estimator
from ai.preprocess import crop_from_box
from ai.shape_consensus import ShapeConsensus
from app.contracts import COLORS, CropRequest
from app.video_diagnostics import VideoDiagnostics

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
                 clock=time.monotonic, perf_clock=time.perf_counter, on_event=None,
                 color_policy: ColorVetoPolicy | None = None, vision_config=None):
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
        # La UI solo consulta instantáneas; jamás espera al modelo/estimador.
        self._inference_lock = threading.Lock()
        self.events = deque(maxlen=50)
        self.last_error = None
        self.last_stats = {}
        # M2d: segunda opinión HSV y su estadística por color.
        if color_policy is not None and not isinstance(color_policy, ColorVetoPolicy):
            raise TypeError("color_policy: ColorVetoPolicy")
        if vision_config is not None and not callable(vision_config):
            raise TypeError("vision_config: función que devuelve la configuración de visión")
        self.color_policy = color_policy or ColorVetoPolicy()
        self._vision_config = vision_config
        # M2e: invocable del estimador del veto (None ⇒ rangos HSV históricos).
        self._veto_estimator = make_veto_estimator(self.color_policy.estimator)
        self.agreement = {color: Counter() for color in COLORS}
        self.track_info = {}
        self.diagnostics = VideoDiagnostics()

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

    @property
    def has_color(self) -> bool:
        return self.classifier.has_color

    def describe(self) -> str:
        tag = " · modelo exploratorio" if self.exploratory else ""
        kind = " · forma y color" if self.has_color else ""
        return f"CNN {self.model.version} ({self.profile}){kind}{tag}"

    def agreement_summary(self) -> dict:
        """Acuerdo CNN–HSV contado por color de la CNN desde que se cargó el modelo."""
        with self._lock:
            return {color: dict(counts) for color, counts in self.agreement.items()}

    def track_text(self, track_id) -> str | None:
        """Texto honesto del track para la interfaz, o ``None`` si no hay datos.

        Etiqueta compuesta solo con consenso ``confirmada`` («cubo rojo (CNN,
        exploratorio)»); en cualquier otro caso, el estado. Siempre añade la
        segunda opinión HSV del último fotograma clasificado.
        """
        with self._lock:
            info = self.track_info.get(track_id)
        if info is None:
            return None
        tag = "CNN, exploratorio" if self.exploratory else "CNN"
        if info["state"] == "confirmada" and info["label"]:
            name = info["label"].replace("_", " ")
            if info["color"]:
                name = f"{name} {info['color']}"
            head = f"{name} ({tag})"
        else:
            head = f"forma sin confirmar ({info['state']}) ({tag})"
        check = info.get("check")
        return head if check is None else f"{head} · {check.text}"

    def _hsv_check(self, crop, cnn_color, detection):
        """Segunda opinión de color (independiente de la CNN) para el color de la CNN."""
        if self._veto_estimator is not None:  # M2e: lab_seg_kmeans (no usa vision_config)
            try:
                return crop_check(crop, cnn_color, None, self.color_policy,
                                  estimator=self._veto_estimator)
            except Exception as exc:  # estimador fallido: color del detector
                self._event("aviso", f"estimador de color {self.color_policy.estimator} no "
                                     f"disponible ({exc}); se usa el color del detector")
        elif self._vision_config is not None:
            try:
                return crop_check(crop, cnn_color, self._vision_config(), self.color_policy)
            except Exception as exc:  # sin configuración válida: color del detector
                self._event("aviso", f"HSV del recorte no disponible ({exc}); se usa el "
                                     "color del detector")
        detected = getattr(detection, "color", None)
        detected = detected if detected in COLORS else None
        return check_color(cnn_color, detected, self.color_policy, None,
                           "color asignado por el detector HSV" if detected else
                           "el detector no asignó un color único")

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
        with self._inference_lock:
            try:
                return self._classify(inputs)
            except Exception as exc:  # jamás hacia el Runner
                self._event("error", f"clasificación omitida en este fotograma: {exc}")
                try:
                    self.consensus.reset()
                    with self._lock:
                        self.track_info = {}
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
        present = {int(o.track_id) for o in tracks}
        with self._lock:
            track_info = {k: v for k, v in self.track_info.items() if k in present}
        agreements = []
        started = self._perf()
        shapes, classified, skipped = {}, 0, 0
        for detection in tracks:
            if (self._perf() - started) * 1000.0 > self.budget_ms:
                skipped += 1
                continue
            track_id = int(detection.track_id)
            box = tuple(int(v) for v in detection.box)
            crop, _ = crop_from_box(image, box, self.classifier.crop_margin)
            crop_px = int(min(crop.shape[0], crop.shape[1]))
            classification, check, veto = None, None, False
            if crop_px >= self.consensus.min_crop_px:
                request = CropRequest(identity, track_id, box, crop, crop_px)
                classification = self.classifier.classify(request)
                classified += 1
                if self.classifier.has_color and classification.color is not None:
                    check = self._hsv_check(crop, classification.color, detection)
                    veto = check.vetoed
                    agreements.append((classification.color, check.agreement, veto))
            shape = self.consensus.update(identity, track_id, crop_px, classification, float(self._clock()),
                                          veto=veto)
            shapes[track_id] = shape
            if self.classifier.has_color:
                track_info[track_id] = {
                    "state": shape.state, "label": shape.label,
                    "color": self.consensus.color_of(track_id), "check": check,
                    "frame_id": identity.frame_id,
                }
        if skipped:
            self._event("aviso", f"presupuesto de {self.budget_ms:.0f} ms agotado: "
                                 f"{skipped} track(s) sin clasificar en el fotograma "
                                 f"{identity.frame_id}")
        with self._lock:
            self.track_info = track_info
            for color, agreement, veto in agreements:
                self.agreement[color][agreement] += 1
                if veto:
                    self.agreement[color]["vetados"] += 1
        self.last_stats = {
            "frame_id": identity.frame_id,
            "tracks": len(tracks),
            "classified": classified,
            "skipped": skipped,
            "elapsed_ms": round((self._perf() - started) * 1000.0, 3),
        }
        self.diagnostics.sample('cnn_call_ms', self.last_stats['elapsed_ms'])
        self.diagnostics.event('cnn_calls')
        self.diagnostics.event('inferences', classified)
        return shapes


# ---------------------------------------------------------------------------
# Carga desde la configuración de autonomía (excepción E3)
# ---------------------------------------------------------------------------


def build_provider(model_dir, classifier_cfg, **kwargs) -> CNNShapeProvider:
    """Carga el modelo de ``model_dir`` con la sección ``classifier`` de la
    configuración de autonomía. Lanza ``ModelLoadError``/``ValueError``.

    M2d: ``classifier.color_veto`` (opcional, un booleano por color) define el
    veto por desacuerdo CNN–HSV; ausente ⇒ rojo sí, verde y azul no.
    M2e: ``classifier.color_veto_estimator`` (opcional) elige el estimador de la
    segunda opinión; ausente ⇒ ``lab_seg_kmeans``.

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
    kwargs.setdefault("color_policy", ColorVetoPolicy.from_config(
        classifier_cfg.get("color_veto"), classifier_cfg.get("color_veto_estimator")))
    return CNNShapeProvider(classifier, consensus, **kwargs)


def load_shape_provider(autonomy_cfg, root, on_event=None, vision_config=None):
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
        provider = build_provider(model_dir, classifier_cfg, on_event=on_event,
                                  vision_config=vision_config)
    except ModelLoadError as exc:
        return NoModelShapes(), f"Modelo CNN rechazado: {exc}"
    except Exception as exc:  # configuración inesperada, error de E/S, etc.
        return NoModelShapes(), f"Modelo CNN no cargado: {exc}"
    return provider, f"Modelo cargado: {provider.describe()}"
