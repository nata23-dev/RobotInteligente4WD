"""Mundo simulado numérico (módulo M4), sin renderizado ni hardware.

Todo lo que sale de aquí es **evidencia de simulación**, nunca física: la tabla
de pulsos es ``placeholder`` (valores ficticios), la cámara es una proyección
pinhole aproximada, el seguimiento usa la verdad terreno y el clasificador es
un doble de prueba (``SimulatedShapeSource``) que **no mide el rendimiento de
la CNN**. No importa ``control`` ni ``ui``.
"""

from simulation.world import SimClock, SimObject, Station, World, MotionEffect
from simulation.camera import SimCamera, SIM_GRIP_ROI
from simulation.shapes import SimulatedShapeSource, SIMULATED_MODEL
from simulation.ports import SimulatedPorts, SimAck
from simulation.scenarios import SCENARIOS, SimSetup, build_scenario, sim_autonomy_config

SIMULATION_LABEL = "simulacion"
EVIDENCE_LABEL = (
    "Evidencia de SIMULACIÓN (no física): tabla de pulsos placeholder, cámara pinhole "
    "aproximada y clasificador simulado que no mide la CNN."
)

__all__ = [
    "SimClock", "SimObject", "Station", "World", "MotionEffect", "SimCamera", "SIM_GRIP_ROI",
    "SimulatedShapeSource", "SIMULATED_MODEL", "SimulatedPorts", "SimAck", "SCENARIOS",
    "SimSetup", "build_scenario", "sim_autonomy_config", "SIMULATION_LABEL", "EVIDENCE_LABEL",
]
