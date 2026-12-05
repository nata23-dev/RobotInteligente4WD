"""Asistente de calibración física guiada (M19).

Proporciona cálculos puros, asistente guiado (CLI/Tkinter), análisis de
asentamiento sin emisión de órdenes de movimiento y escritura segura de
``autonomy.local.json``.
"""

from tools.asistente_calibracion.calculos import (
    ErrorCalibracion,
    PropuestaAgarre,
    PropuestaAsentamiento,
    PropuestaLatencia,
    PropuestaReposoVisual,
    calcular_agarre,
    calcular_asentamiento,
    calcular_latencia_aruco,
    calcular_reposo_visual,
    id_reloj_aruco,
)

__all__ = [
    "ErrorCalibracion",
    "PropuestaAgarre",
    "PropuestaAsentamiento",
    "PropuestaLatencia",
    "PropuestaReposoVisual",
    "calcular_agarre",
    "calcular_asentamiento",
    "calcular_latencia_aruco",
    "calcular_reposo_visual",
    "id_reloj_aruco",
]
