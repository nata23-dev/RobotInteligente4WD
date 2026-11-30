"""Pruebas del mundo simulado (M4): determinismo, proyección, fallos y puertos.

Evidencia de SIMULACIÓN: tabla placeholder ficticia y cámara aproximada.
"""

import ast
from concurrent.futures import Future
import inspect
from pathlib import Path
import unittest

from ai.perception import Marker, ObjectDetection
from app.contracts import CORE_PATTERNS, MotionPort, ObservationPort, Percept
from app.models import Observation
from app.pulse_table import PulseTable
from simulation import (
    SIMULATED_MODEL,
    SimCamera,
    SimClock,
    SimObject,
    SimulatedPorts,
    SimulatedShapeSource,
    Station,
    World,
    build_scenario,
)

ROOT = Path(__file__).resolve().parents[1]


def setup(objects=None, seed=0, camera_kw=None, shape_kw=None, stations=None):
    clock = SimClock()
    world = World(objects=objects or [SimObject(1, "cubo", "rojo", 45.0, 0.0)],
                  stations=stations if stations is not None else [Station(1, "Cilindros",
                                                                          95.0, 0.0)],
                  seed=seed)
    camera = SimCamera(world, seed=seed, **(camera_kw or {}))
    shapes = SimulatedShapeSource(world, seed=seed, **(shape_kw or {}))
    return world, clock, camera, SimulatedPorts(world, camera, shapes, clock)


class WorldTest(unittest.TestCase):
    def test_clock_never_goes_back(self):
        clock = SimClock(5.0)
        clock.advance(0.5)
        self.assertEqual(clock.now(), 5.5)
        for bad in (-1.0, float("nan")):
            with self.assertRaises(ValueError):
                clock.advance(bad)

    def test_pulse_table_no_extrapolation(self):
        world = World(objects=[], stations=[], seed=1)
        self.assertEqual(world.table.source, "placeholder")
        for ms, note in ((60, "por_debajo_del_minimo_efectivo"),):
            effect = world.apply_drive("adelante", ms)
            self.assertFalse(effect.moved)
            self.assertEqual(effect.note, note)
        # Tabla con rango medido 100–400: 700 ms queda fuera y no se extrapola.
        data = PulseTable.placeholder().to_jsonable()
        for entry in data["patterns"].values():
            entry["points"] = [p for p in entry["points"] if 100 <= p["ms"] <= 400]
        world = World(objects=[], stations=[], seed=1, table=PulseTable(data))
        effect = world.apply_drive("adelante", 700)
        self.assertFalse(effect.moved)
        self.assertIn("no se extrapola", effect.note)
        self.assertEqual((world.pose.x, world.pose.y), (0.0, 0.0))
        effect = world.apply_drive("adelante", 200)
        self.assertTrue(effect.moved)
        self.assertEqual(effect.source, "placeholder")
        self.assertAlmostEqual(world.pose.x, 4.0, delta=1.0)  # 2 cm/100 ms ficticios ± ruido

    def test_patterns_directions(self):
        expectations = {
            "adelante": lambda w: w.pose.x > 0, "atras": lambda w: w.pose.x < 0,
            "izquierda": lambda w: w.pose.y > 0, "derecha": lambda w: w.pose.y < 0,
            "girar_izquierda": lambda w: 0 < w.pose.theta_deg < 180,
            "girar_derecha": lambda w: w.pose.theta_deg > 180,
        }
        self.assertEqual(set(expectations), set(CORE_PATTERNS))
        for pattern, check in expectations.items():
            world = World(objects=[], stations=[], seed=2)
            world.apply_drive(pattern, 200)
            self.assertTrue(check(world), pattern)

    def test_determinism_by_seed(self):
        def trace(seed):
            world = World(objects=[], stations=[], seed=seed)
            for pattern in ("adelante", "girar_izquierda", "derecha") * 5:
                world.apply_drive(pattern, 150)
            return (world.pose.x, world.pose.y, world.pose.theta_deg)

        self.assertEqual(trace(3), trace(3))
        self.assertNotEqual(trace(3), trace(4))

    def test_gripper_grabs_only_inside_zone_and_deposits(self):
        world = World(objects=[SimObject(1, "cubo", "rojo", 15.0, 0.0),
                               SimObject(2, "cilindro", "azul", 40.0, 0.0)],
                      stations=[Station(0, "Cubos", 26.0, 0.0)], seed=0)
        world.enable_servo("garra")
        world.set_servo("garra", 38)
        self.assertEqual(world.held().oid, 1)
        world.set_servo("garra", 60)
        self.assertEqual(world.deliveries(), {1: "Cubos"})
        world2 = World(objects=[SimObject(1, "cubo", "rojo", 40.0, 0.0)], stations=[], seed=0)
        world2.enable_servo("garra")
        world2.set_servo("garra", 38)
        self.assertIsNone(world2.held())  # cerrar la garra no garantiza agarre
        with self.assertRaises(RuntimeError):
            World(objects=[], stations=[]).set_servo("garra", 40)

    def test_invalid_objects(self):
        for kw in ({"shape": "esfera"}, {"color": "amarillo"}, {"state": "volando"}):
            args = dict(oid=1, shape="cubo", color="rojo", x=1.0, y=0.0)
            args.update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                SimObject(**args)
        with self.assertRaises(ValueError):
            World(objects=[SimObject(1, "cubo", "rojo", 1, 0), SimObject(1, "cubo", "rojo", 2, 0)],
                  stations=[])


class CameraTest(unittest.TestCase):
    def test_projection_coherent(self):
        world, clock, camera, ports = setup(
            objects=[SimObject(1, "cubo", "rojo", 45.0, -8.0), SimObject(2, "cubo", "verde",
                                                                         45.0, 8.0)])
        frame = camera.capture(clock.now())
        obs = frame.observation
        self.assertIsInstance(obs, Observation)
        self.assertTrue(all(isinstance(o, ObjectDetection) for o in obs.objects))
        self.assertTrue(all(isinstance(m, Marker) for m in obs.markers))
        by_oid = {frame.track_to_object[o.track_id]: o for o in obs.objects}
        self.assertGreater(by_oid[1].centroid[0], 160)  # a la derecha (y < 0) ⇒ ex > 0
        self.assertLess(by_oid[2].centroid[0], 160)
        percept = ports.latest_percept()
        exs = {t.color: t.ex for t in percept.targets}
        self.assertGreater(exs["rojo"], 0)
        self.assertLess(exs["verde"], 0)

    def test_size_grows_when_closer_and_roi(self):
        sizes = []
        for x in (60.0, 40.0, 16.0):
            world, clock, camera, ports = setup(objects=[SimObject(1, "cubo", "rojo", x, 0.0)])
            sizes.append(ports.latest_percept().targets[0])
        self.assertLess(sizes[0].size_norm, sizes[1].size_norm)
        self.assertLess(sizes[1].size_norm, sizes[2].size_norm)
        self.assertAlmostEqual(sizes[2].size_norm, 5.0 / 16.0, delta=0.02)
        self.assertTrue(sizes[2].in_grip_roi)
        self.assertFalse(sizes[0].in_grip_roi)

    def test_out_of_view_and_behind(self):
        for x, y in ((-20.0, 0.0), (40.0, 60.0), (2.0, 0.0)):
            world, clock, camera, ports = setup(objects=[SimObject(1, "cubo", "rojo", x, y)])
            self.assertEqual(ports.latest_percept().targets, ())

    def test_tracking_confirms_and_resets_on_reconnect(self):
        world, clock, camera, ports = setup()
        first = ports.latest_percept().targets[0]
        self.assertEqual(first.confirmed_frames, 0)  # confirm_frames = 2
        ports.advance(0.1)
        self.assertEqual(ports.latest_percept().targets[0].confirmed_frames, 1)
        camera.reconnect("sim-g2")
        ports.advance(0.1)
        p = ports.latest_percept()
        self.assertEqual(p.identity.generation, "sim-g2")
        self.assertEqual(p.targets[0].confirmed_frames, 0)
        with self.assertRaises(ValueError):
            camera.reconnect("sim-g2")

    def test_latency_frames(self):
        world, clock, camera, ports = setup(camera_kw={"latency_frames": 2})
        x0 = ports.latest_percept().targets[0].size_norm
        world.pose.x = 20.0  # salto instantáneo hacia la figura
        ports.advance(0.1)
        self.assertAlmostEqual(ports.latest_percept().targets[0].size_norm, x0, places=6)
        ports.advance(0.2)
        self.assertGreater(ports.latest_percept().targets[0].size_norm, x0 * 1.5)

    def test_drops_late_and_frozen(self):
        world, clock, camera, ports = setup(camera_kw={"drop_rate": 0.5}, seed=3)
        ports.advance(3.0)
        self.assertLess(ports.frames, 31)
        self.assertGreater(ports.frames, 5)
        world, clock, camera, ports = setup(camera_kw={"late_rate": 0.5}, seed=3)
        ids = []
        for _ in range(30):
            ports.advance(0.1)
            ids.append(ports.latest_percept().identity.frame_id)
        self.assertTrue(any(b < a for a, b in zip(ids, ids[1:])))  # llegan atrasados
        world, clock, camera, ports = setup()
        ports.advance(0.1)
        camera.freeze(3)
        digests = []
        for _ in range(3):
            ports.advance(0.1)
            digests.append(ports.latest_percept().identity.content_digest)
        self.assertEqual(len(set(digests)), 1)
        ports.advance(0.1)
        self.assertNotEqual(ports.latest_percept().identity.content_digest, digests[0])

    def test_digest_changes_without_motion(self):
        world, clock, camera, ports = setup()
        a = ports.latest_percept().identity.content_digest
        ports.advance(0.1)
        self.assertNotEqual(a, ports.latest_percept().identity.content_digest)

    def test_markers(self):
        world, clock, camera, ports = setup(stations=[Station(1, "Cilindros", 95.0, 0.0)])
        m = ports.latest_percept().markers[0]
        self.assertEqual((m.id, m.station, m.valid), (1, "Cilindros", True))
        self.assertAlmostEqual(m.size_norm, 10.0 / 95.0, delta=0.01)
        self.assertAlmostEqual(m.ex, 0.0, delta=0.02)


class ShapeSourceTest(unittest.TestCase):
    def shapes_after(self, frames, **kw):
        world, clock, camera, ports = setup(
            objects=[SimObject(1, "cubo", "rojo", 45.0, 0.0),
                     SimObject(2, "distractor", "rojo", 45.0, 10.0)], shape_kw=kw)
        ports.advance(0.1 * (frames - 1))
        return {ports.camera.delivered[-1][1].track_to_object[t.track_id]: t.shape
                for t in ports.latest_percept().targets}

    def test_states(self):
        s = self.shapes_after(2)
        self.assertEqual(s[1].state, "pendiente")
        s = self.shapes_after(4)
        self.assertEqual((s[1].state, s[1].label), ("confirmada", "cubo"))
        self.assertEqual((s[2].state, s[2].label), ("rechazada", "no_objetivo"))
        self.assertIsNone(s[1].confidence)  # nunca inventa confianzas
        self.assertEqual(s[1].model, SIMULATED_MODEL)
        self.assertIn("simulado", SIMULATED_MODEL.version)
        s = self.shapes_after(6, uncertain={1})
        self.assertEqual(s[1].state, "incierta")
        s = self.shapes_after(6, confusion={1: "cilindro"})
        self.assertEqual(s[1].label, "cilindro")
        s = self.shapes_after(6, min_crop_px=200)
        self.assertEqual(s[1].state, "insuficiente")

    def test_error_rate_deterministic(self):
        def labels(seed):
            out = []
            for oid in range(1, 30):
                world = World(objects=[SimObject(1, "cubo", "rojo", 45.0, 0.0)], stations=[],
                              seed=seed + oid)
                source = SimulatedShapeSource(world, error_rate=0.5, seed=seed + oid)
                out.append(source._true_label(world.object(1)))
            return out

        self.assertEqual(labels(1), labels(1))
        self.assertTrue(any(label != "cubo" for label in labels(1)))
        with self.assertRaises(ValueError):
            SimulatedShapeSource(None, error_rate=1.5)


class PortsTest(unittest.TestCase):
    def test_protocols(self):
        _, _, _, ports = setup()
        for proto in (ObservationPort, MotionPort):
            for name, member in inspect.getmembers(proto, inspect.isfunction):
                if name.startswith("_"):
                    continue
                self.assertTrue(callable(getattr(ports, name, None)), name)
                expected = list(inspect.signature(member).parameters)
                actual = ["self"] + list(inspect.signature(getattr(ports, name)).parameters)
                self.assertEqual(actual, expected, name)
        for forbidden in ("arm", "verify", "release"):
            self.assertFalse(hasattr(ports, forbidden))
        self.assertIsInstance(ports.latest_percept(), Percept)
        self.assertEqual(ports.latest_percept().identity.provenance, "simulacion")

    def test_futures_completed_with_sim_clock(self):
        world, clock, camera, ports = setup()
        t0 = ports.now()
        future = ports.submit_drive("adelante", 200)
        self.assertIsInstance(future, Future)
        self.assertTrue(future.done())
        ack = future.result()
        self.assertTrue(ack.accepted)
        self.assertEqual((ack.submitted_at, ack.ack_at), (t0, t0 + 0.2))
        self.assertIn("placeholder", ack.source)
        self.assertGreater(world.pose.x, 0)
        self.assertFalse(ports.submit_servo("garra", 40).result().accepted)  # no activado
        self.assertTrue(ports.enable_servo("garra").result().accepted)
        self.assertTrue(ports.submit_servo("garra", 40).result().accepted)
        for args in (("garra", 30), ("garra", 61), ("base", 120), ("brazo", 50)):
            self.assertFalse(ports.submit_servo(*args).result().accepted, args)
        for args in (("diagonal_frente_izquierda", 100), ("adelante", 49), ("adelante", 701),
                     ("adelante", 100.0)):
            self.assertFalse(ports.submit_drive(*args).result().accepted, args)

    def test_stop_cancels_following_orders(self):
        world, clock, camera, ports = setup()
        ports.stop("prueba")
        x = world.pose.x
        self.assertFalse(ports.submit_drive("adelante", 200).result().accepted)
        self.assertFalse(ports.enable_servo("garra").result().accepted)
        self.assertEqual(world.pose.x, x)
        ports.clear_stop()
        self.assertTrue(ports.submit_drive("adelante", 200).result().accepted)

    def test_scenario_determinism(self):
        a = build_scenario("ciclo_feliz", seed=5)
        b = build_scenario("ciclo_feliz", seed=5)
        for s in (a, b):
            s.ports.submit_drive("adelante", 200)
            s.ports.advance(1.0)
        pa, pb = a.ports.latest_percept(), b.ports.latest_percept()
        self.assertEqual(pa, pb)
        self.assertEqual(a.config["mode"], "simulacion")
        with self.assertRaises(ValueError):
            build_scenario("inexistente")

    def test_static_imports(self):
        for path in (ROOT / "simulation").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    for bad in ("control", "ui", "hardware", "time"):
                        self.assertFalse(name == bad or name.startswith(bad + "."),
                                         f"{path.name}: {name}")


if __name__ == "__main__":
    unittest.main()
