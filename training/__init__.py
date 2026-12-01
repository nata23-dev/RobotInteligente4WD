"""Tubería de entrenamiento y evaluación de la CNN de formas (módulo M2).

* ``data``, ``augment``, ``metrics``, ``report``, ``synthetic``: NumPy/OpenCV;
  importables también desde el entorno de la aplicación (pruebas).
* ``model`` y ``pipeline``: requieren TensorFlow/Keras (solo ``.venv-train``).

Nada de este paquete escribe bajo el dataset: lo lee con
``dataset.labels.resolve`` (solo lectura) y ``cv2.imread``.
"""
