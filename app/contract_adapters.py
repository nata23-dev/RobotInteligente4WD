"""Adaptadores de contratos (módulo M1): ``TrackShape`` → ``Observation``.

Permite que la UI y el resto del código existente sigan consumiendo
``app.models.Observation`` sin modificar ``app/models.py``. Reglas:

* Sin consenso (``None``) o sin modelo (``model is None``) ⇒ ``shape``,
  ``confidence``, ``predicted_class`` y ``destination`` nulos y
  ``classification_state = "sin_modelo"``.
* Con modelo pero no reutilizable (``valid=False``: obsoleto, otro modelo…, o
  de otro ámbito que la observación) ⇒ campos nulos y ``"pendiente"``: hay
  modelo, pero hace falta un consenso nuevo (M1.1).
* Consenso válido pero no confirmado ⇒ campos nulos y el estado real del
  ``TrackShape`` (``pendiente``, ``incierta``…).
* Solo ``confirmada`` y válida rellena forma, clase, confianza y destino.
* El destino se decide **únicamente por la forma**, con las tablas ya
  existentes (``config["aruco"]`` forma → id y ``ai.perception.STATIONS`` id →
  estación). El color HSV de la observación no interviene.
"""

from __future__ import annotations

import dataclasses

from app.config import defaults as _config_defaults
from app.contracts import SHAPES, TrackShape
from app.models import Observation


def destination_for_shape(shape: str) -> str:
    """Estación de destino de una forma (nunca depende del color)."""
    from ai.perception import STATIONS  # importación diferida: evita cargar OpenCV al importar

    if shape not in SHAPES:
        raise ValueError(f"Forma sin destino: {shape!r}")
    # app/config.py::validate exige que aruco coincida con sus valores por
    # defecto, así que defaults() es la única fuente de verdad del mapeo.
    marker_id = _config_defaults()["aruco"][shape]
    return STATIONS[marker_id]


def _cleared(observation, state):
    return dataclasses.replace(
        observation,
        shape=None,
        confidence=None,
        predicted_class=None,
        destination=None,
        classification_state=state,
    )


def observation_with_classification(
    observation: Observation, target_shape: TrackShape | None, valid: bool
) -> Observation:
    """Devuelve una NUEVA ``Observation`` con la clasificación (o su ausencia).

    ``valid`` es el resultado de ``TrackShape.is_valid_for(...)`` evaluado por
    el llamador; además se exige, por seguridad, que el consenso pertenezca a
    la misma generación, revisión visual y track que la observación.
    """
    if not isinstance(observation, Observation):
        raise TypeError("observation: app.models.Observation")
    if target_shape is not None and not isinstance(target_shape, TrackShape):
        raise TypeError("target_shape: TrackShape o None")
    if type(valid) is not bool:
        raise TypeError("valid: booleano")
    # TrackShape garantiza: state == "sin_modelo" ⇔ model is None.
    if target_shape is None or target_shape.model is None:
        return _cleared(observation, "sin_modelo")
    if not valid:
        return _cleared(observation, "pendiente")
    same_scope = (
        target_shape.generation == observation.generation
        and target_shape.vision_revision == observation.vision_revision
        and observation.track_id == target_shape.track_id
    )
    if not same_scope:
        return _cleared(observation, "pendiente")
    if target_shape.state != "confirmada":
        return _cleared(observation, target_shape.state)
    return dataclasses.replace(
        observation,
        shape=target_shape.label,
        predicted_class=target_shape.label,
        confidence=target_shape.confidence,
        destination=destination_for_shape(target_shape.label),
        classification_state="confirmada",
    )
