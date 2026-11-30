"""Escenarios parametrizados del mundo simulado (evidencia de SIMULACIÓN).

Cada escenario arma mundo, cámara, clasificador simulado, puertos y una
configuración de autonomía en modo ``simulacion``. Los eventos se disparan por
etapa (``stage_events``: la primera vez que la heurística entra en esa etapa;
los aplica el conductor de pruebas) o por instante (``events`` de los puertos).
La disposición es ficticia: robot en el origen mirando a +x, figura a ~45 cm y
tres estaciones ArUco a ~95 cm (ids y nombres de ``ai.perception.STATIONS``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ai.perception import STATIONS
from app import autonomy_config
from app.contracts import BehaviorStage, SHAPES
from simulation.camera import SimCamera
from simulation.ports import SimulatedPorts
from simulation.shapes import SimulatedShapeSource
from simulation.world import SimClock, SimObject, Station, World


def sim_autonomy_config(heuristic=None, limits=None, classifier=None) -> dict:
    """Configuración de autonomía para simulación (validada con la app en simulación).

    Los límites son algo más holgados que los por defecto porque la geometría
    simulada exige más pulsos; siguen siendo políticas, no mediciones.
    """
    c = autonomy_config.defaults()
    c["mode"] = "simulacion"
    c["limits"].update({"max_pulses_per_stage": 40, "max_ms_per_stage": 8000,
                        "cycle_timeout_s": 600})
    c["limits"].update(limits or {})
    c["classifier"].update(classifier or {})
    c["heuristic"] = {"verify_retreat_pulses": 3, "verify_retreat_max_ms": 150}
    c["heuristic"].update(heuristic or {})
    return autonomy_config.validate(c, app_simulation=True)


def default_stations(x: float = 95.0):
    # STATIONS: 0 Cubos, 1 Cilindros, 2 Prismas triangulares (config["aruco"]).
    return [
        Station(0, STATIONS[0], x, 22.0),
        Station(1, STATIONS[1], x, 0.0),
        Station(2, STATIONS[2], x, -22.0),
    ]


@dataclass
class SimSetup:
    name: str
    description: str
    world: World
    clock: SimClock
    camera: SimCamera
    shapes: SimulatedShapeSource
    ports: SimulatedPorts
    config: dict
    target_oid: int
    stage_events: dict = field(default_factory=dict)
    evidence: str = "simulacion"


def _hide(oid):
    def action(ports):
        ports.world.object(oid).hidden = True
    return action


def _reconnect(ports):
    ports.camera.reconnect(ports.camera.generation + "-reconectada")


def _freeze(frames):
    def action(ports):
        ports.camera.freeze(frames)
    return action


SCENARIOS = {
    "ciclo_feliz": "Figura confirmada a la vista: alinear, aproximar, recoger, transportar a "
                   "la estación de su FORMA, depositar y verificar visualmente.",
    "objetivo_perdido": "La figura desaparece al empezar a aproximarse: se vuelve a BUSCAR y, "
                        "sin candidatos, se aborta por búsqueda agotada.",
    "distractor_rechazado": "Un distractor más cercano es rechazado por el clasificador "
                            "simulado (lista negra) y se recoge la figura real.",
    "forma_incierta": "La forma nunca se confirma (incierta estable): no se recoge y se aborta.",
    "cambio_de_generacion": "Reconexión de cámara a mitad del ciclo: ABORT, no se reanuda.",
    "video_congelado": "La cámara repite contenido: ABORT por video congelado.",
    "fotograma_atrasado": "Llegan fotogramas atrasados (frame_id anterior): se ignoran.",
    "error_clasificacion": "Cubo etiquetado como cilindro por el doble: el sistema sigue sus "
                           "reglas y lo lleva a Cilindros (consecuencia documentada).",
    "presupuesto_agotado": "Presupuesto de pulsos por etapa mínimo: ABORT por presupuesto.",
    "acercamiento_reconocimiento": "Figura lejana con recorte menor que min_crop_px: "
                                   "acercamiento de reconocimiento y luego ciclo normal.",
    "latencia_y_perdidas": "Latencia de 2 fotogramas y 10 % de fotogramas perdidos.",
}


def build_scenario(name: str, seed: int = 0, shape: str = "cubo", color: str = "rojo",
                   lateral_cm: float = 6.0) -> SimSetup:
    if name not in SCENARIOS:
        raise ValueError(f"Escenario desconocido: {name!r}")
    if shape not in SHAPES:
        raise ValueError(f"shape: una de {SHAPES}")
    clock = SimClock()
    objects = [SimObject(1, shape, color, 45.0, lateral_cm)]
    camera_kw, shape_kw = {}, {}
    heuristic, limits, classifier = {}, {}, {}
    stage_events = {}
    stations_x = 95.0
    if name == "distractor_rechazado":
        objects.append(SimObject(2, "distractor", color, 35.0, -8.0, size_cm=6.0))
    elif name == "objetivo_perdido":
        stage_events[BehaviorStage.APROXIMAR] = _hide(1)
        heuristic["search_timeout_s"] = 3.0
    elif name == "forma_incierta":
        shape_kw["uncertain"] = {1}
    elif name == "cambio_de_generacion":
        stage_events[BehaviorStage.APROXIMAR] = _reconnect
    elif name == "video_congelado":
        stage_events[BehaviorStage.APROXIMAR] = _freeze(20)
    elif name == "fotograma_atrasado":
        camera_kw["late_rate"] = 0.15
    elif name == "error_clasificacion":
        shape_kw["confusion"] = {1: "cilindro" if shape != "cilindro" else "cubo"}
    elif name == "presupuesto_agotado":
        limits.update({"max_pulses_per_stage": 2, "max_ms_per_stage": 400})
    elif name == "acercamiento_reconocimiento":
        objects = [SimObject(1, shape, color, 68.0, 2.0)]
        stations_x = 125.0  # estaciones más lejos para que sigan en el campo visual
        shape_kw["min_crop_px"] = 22
        classifier["min_crop_px"] = 22
    elif name == "latencia_y_perdidas":
        camera_kw.update(latency_frames=2, drop_rate=0.10)
    world = World(objects=objects, stations=default_stations(stations_x), seed=seed)
    camera = SimCamera(world, seed=seed, **camera_kw)
    shapes = SimulatedShapeSource(world, seed=seed, **shape_kw)
    ports = SimulatedPorts(world, camera, shapes, clock)
    config = sim_autonomy_config(heuristic, limits, classifier)
    return SimSetup(name, SCENARIOS[name], world, clock, camera, shapes, ports, config, 1,
                    stage_events)
