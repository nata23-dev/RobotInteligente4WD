"""Contratos del clasificador; no carga TensorFlow.

* ``Classifier``/``PendingClassifier``: contrato histórico de la fase 01
  (``Frame → Observation``). ``PendingClassifier`` sigue siendo el valor por
  defecto donde se use ese contrato.
* ``ShapeClassifier`` (M2): ``CropRequest → ShapeClassification`` (contratos v1).
  Lo implementa ``ai.cnn_classifier.CNNClassifier``; la aplicación lo consume
  mediante ``ai.cnn_provider.CNNShapeProvider``.
"""
from typing import Protocol
from app.models import Observation, Frame


class Classifier(Protocol):
    def predict(self, frame: Frame) -> Observation: ...


class ShapeClassifier(Protocol):
    """Clasificador de forma por recorte (M2). Puro y determinista."""

    def classify(self, request): ...  # CropRequest -> ShapeClassification


class PendingClassifier:
    available = False

    def predict(self, frame: Frame) -> Observation:
        raise NotImplementedError('CNN pendiente de entrenamiento y validación')
