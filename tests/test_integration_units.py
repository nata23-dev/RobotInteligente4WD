"""Correcciones de integración de M6 (3.1–3.4) y piezas de cableado, sin red ni cámara.

Evidencia: *probado con fixtures* (datos sintéticos en memoria / temporales).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from ai import fuzzy_rules
from ai import heuristics as hz
from ai.fuzzy import FuzzyController
from ai.heuristics import HeuristicMachine
from ai.percept import PerceptBuilder
from app import autonomy_config
from app.autonomy_integration import (
    GATE_TEXT,
    SIMULATION_EXAMPLE_LABEL,
    SIMULATION_EXAMPLES,
    NoModelShapes,
    SimulationShapes,
    VisionObservationPort,
    describe_shape,
    example_keys,
    frame_digest,
    gate_text,
    load_p0_flag,
    simulation_autonomy_config,
)
from app.contracts import (
    ActionKind,
    FuzzyInput,
    MarkerEstimate,
    MotionCaps,
    ModelIdentity,
    ObservationIdentity,
    Percept,
    TargetEstimate,
    TrackShape,
)
from app.config import defaults as app_defaults
from app.live_simulation import WorldCoupledSimulator
from app.models import Frame, Observation
from control.autonomy import RunnerSettings
from hardware.simulator import Simulator

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 3.1 Proximidad del marcador (E1/E2)
# ---------------------------------------------------------------------------


class MarkerProximityTest(unittest.TestCase):
    def settings(self, far, deposit):
        return SimpleNamespace(marker_size_norm_far=far, marker_size_norm_deposit=deposit)

    def proximity(self, far, deposit, size):
        from control.autonomy import AutonomyRunner

        fake = type("R", (), {"settings": self.settings(far, deposit)})()
        return AutonomyRunner._marker_proximity(fake, size)

    def test_formula_clamped(self):
        self.assertAlmostEqual(self.proximity(0.2, 0.4, 0.3), 0.5)
        self.assertEqual(self.proximity(0.2, 0.4, 0.1), 0.0)
        self.assertEqual(self.proximity(0.2, 0.4, 0.9), 1.0)
        self.assertAlmostEqual(self.proximity(0.2, 0.4, 0.4), 1.0)

    def test_none_when_not_calibrated_or_incoherent(self):
        self.assertIsNone(self.proximity(None, 0.4, 0.3))
        self.assertIsNone(self.proximity(0.2, None, 0.3))
        self.assertIsNone(self.proximity(0.4, 0.4, 0.3))
        self.assertIsNone(self.proximity(0.5, 0.4, 0.3))

    def test_runner_settings_read_heuristic_keys(self):
        cfg = simulation_autonomy_config("simulacion")
        settings = RunnerSettings.from_configs(cfg, app_defaults())
        self.assertEqual(settings.marker_size_norm_far,
                         SIMULATION_EXAMPLES["heuristic.marker_size_norm_far"])
        self.assertEqual(settings.marker_size_norm_deposit,
                         SIMULATION_EXAMPLES["heuristic.marker_size_norm_deposit"])
        base = RunnerSettings.from_configs(autonomy_config.defaults(), app_defaults())
        self.assertIsNone(base.marker_size_norm_far)
        self.assertIsNone(base.marker_size_norm_deposit)

    def test_heuristic_validates_far_key(self):
        cfg = hz.default_config()
        self.assertIsNone(cfg["marker_size_norm_far"])
        self.assertIsNone(hz.validate_config(cfg)["marker_size_norm_far"])
        bad = dict(cfg, marker_size_norm_far=0.5, marker_size_norm_deposit=0.4)
        with self.assertRaises(ValueError):
            hz.validate_config(bad)
        with self.assertRaises(ValueError):
            hz.validate_config(dict(cfg, marker_size_norm_far=-1))
        good = dict(cfg, marker_size_norm_far=0.2, marker_size_norm_deposit=0.4)
        self.assertEqual(hz.validate_config(good)["marker_size_norm_far"], 0.2)

    def test_runner_does_not_import_ai(self):
        source = (ROOT / "control" / "autonomy.py").read_text(encoding="utf-8")
        self.assertNotIn("from ai", source)
        self.assertNotIn("import ai", source)


# ---------------------------------------------------------------------------
# 3.2 Configuración de simulación (ejemplos) y cámara real sin calibrar
# ---------------------------------------------------------------------------


MODEL = ModelIdentity("v1", "a" * 64, "pp1-0011223344556677")


def scene(provenance, *, ex=0.0, size=0.2, shape_state="confirmada"):
    identity = ObservationIdentity("g1", 7, 0, 10.0, provenance, "d" * 24)
    g, r, p = identity.scope
    shape = TrackShape(1, g, r, p, MODEL, shape_state, "cubo" if shape_state == "confirmada"
                       else None, None, 3, 3, 40, (identity,))
    target = TargetEstimate(1, "rojo", (150, 100, 30, 30), ex, size, 0.6, False, 5, shape)
    marker = MarkerEstimate(0, "Cubos", 0.0, 0.2, True)
    return Percept(identity, (target,), (marker,), 1.0)


class SimulationConfigTest(unittest.TestCase):
    def test_examples_are_labelled_and_valid_for_every_mode(self):
        self.assertEqual(SIMULATION_EXAMPLE_LABEL, "ejemplo_simulacion")
        for mode in ("simulacion", "propuesta", "sombra"):
            cfg = simulation_autonomy_config(mode)
            self.assertEqual(cfg["mode"], mode)
            self.assertEqual(set(example_keys(cfg)), set(SIMULATION_EXAMPLES))
            hz.validate_config(cfg["heuristic"])
            fuzzy_rules.validate_config(cfg["fuzzy"])
            FuzzyController(cfg["fuzzy"])
            HeuristicMachine(cfg)

    def test_rejects_hardware_and_off(self):
        for mode in ("hardware", "off", "x"):
            with self.assertRaises(ValueError):
                simulation_autonomy_config(mode)

    def test_examples_never_written_to_disk(self):
        with tempfile.TemporaryDirectory() as temp:
            before = sorted(Path(temp).rglob("*"))
            simulation_autonomy_config("simulacion")
            self.assertEqual(sorted(Path(temp).rglob("*")), before)
        self.assertFalse((ROOT / "autonomy.local.json").exists()
                         and SIMULATION_EXAMPLE_LABEL in
                         (ROOT / "autonomy.local.json").read_text(encoding="utf-8"))

    def test_defaults_are_untouched(self):
        before = copy.deepcopy(autonomy_config.defaults())
        simulation_autonomy_config("simulacion", {"limits.max_pulses_per_stage": 3})
        self.assertEqual(autonomy_config.defaults(), before)
        self.assertFalse(before["heuristic"])  # sección opaca: sin planes de garra
        self.assertIsNone(before["grip"]["size_norm_far"])
        self.assertEqual(before["mode"], "off")

    def test_examples_are_refused_with_real_camera(self):
        """Los ejemplos SOLO valen con procedencia simulación: con ``camara_real``
        la heurística no los usa y espera (o aborta) por calibración ausente."""
        machine = HeuristicMachine(simulation_autonomy_config("simulacion"))
        reasons = set()
        for i in range(6):
            decision = machine(scene("camara_real", size=0.25), None, 10.0 + i * 0.1)
            reasons.add(decision.abort_reason or decision.reason)
            if decision.kind is ActionKind.MOVE and decision.caps:
                self.assertNotEqual(decision.stage.value, "aproximar")
        self.assertTrue(any("sin_calibrar" in r for r in reasons if r), reasons)

    def test_real_camera_with_null_values_waits_and_fuzzy_has_no_data(self):
        cfg = autonomy_config.validate(dict(autonomy_config.defaults(), mode="sombra"))
        machine = HeuristicMachine(cfg)
        fuzzy = FuzzyController(fuzzy_rules.default_config())
        decisions = [machine(scene("camara_real", size=0.25), None, 10.0 + i * 0.1)
                     for i in range(8)]
        kinds = {d.kind for d in decisions}
        self.assertNotIn(ActionKind.SERVO, kinds)
        self.assertNotIn(ActionKind.ENABLE_SERVO, kinds)
        approach = [d for d in decisions if d.stage.value == "aproximar"]
        for decision in approach:
            self.assertIn(decision.kind, (ActionKind.WAIT, ActionKind.ABORT))
            self.assertIn("geometria_de_agarre_sin_calibrar",
                          decision.abort_reason or decision.reason)
        # La difusa sin proximidad (proximity None ⇒ sin calibrar) no inventa duración.
        out = fuzzy(FuzzyInput("aproximacion", 0.0, None, MotionCaps(300, ("adelante",)),
                               {"adelante": 100}, None))
        self.assertEqual(out.status, "sin_datos")
        self.assertIsNone(out.motion)


# ---------------------------------------------------------------------------
# 4.2 / 4.3 Puerto de observación y proveedores de forma
# ---------------------------------------------------------------------------


class FakeResult:
    def __init__(self, frame, observation, normalized):
        self.frame, self.observation, self.normalized = frame, observation, normalized


class FakeVision:
    def __init__(self):
        self.result = None

    def snapshot(self):
        return {"result": self.result}

    def publish(self, frame_id, generation="g1", source="camara_real", revision=0, seed=0):
        image = np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)
        frame = Frame(frame_id, 5.0 + frame_id * 0.05, image, 20.0, generation, source)
        observation = Observation(frame_id=frame_id, generation=generation, dimensions=(64, 48),
                                  received_at=frame.received_at, vision_revision=revision)
        self.result = FakeResult(frame, observation, image)


class CountingBuilder(PerceptBuilder):
    def __init__(self):
        super().__init__(x_target=0.5, grip_roi=(0.3, 0.6, 0.4, 0.35))
        self.calls = 0

    def build(self, *args, **kwargs):
        self.calls += 1
        return super().build(*args, **kwargs)


class VisionObservationPortTest(unittest.TestCase):
    def setUp(self):
        self.vision = FakeVision()
        self.builder = CountingBuilder()
        self.port = VisionObservationPort(self.vision, self.builder, NoModelShapes(),
                                          clock=lambda: 42.0)

    def test_no_result_gives_none(self):
        self.assertIsNone(self.port.latest_percept())
        self.assertEqual(self.port.now(), 42.0)

    def test_memoized_per_frame_with_digest_and_provenance(self):
        self.vision.publish(1)
        first = self.port.latest_percept()
        again = self.port.latest_percept()
        self.assertIs(first, again)
        self.assertEqual(self.builder.calls, 1)
        self.assertEqual(first.identity.provenance, "camara_real")
        self.assertEqual(first.identity.content_digest, frame_digest(self.vision.result.normalized))
        self.assertEqual(len(first.identity.content_digest), 24)
        self.vision.publish(2, seed=1)
        second = self.port.latest_percept()
        self.assertEqual(self.builder.calls, 2)
        self.assertNotEqual(first.identity.content_digest, second.identity.content_digest)

    def test_same_content_same_digest(self):
        image = np.zeros((48, 64, 3), np.uint8)
        self.assertEqual(frame_digest(image), frame_digest(image.copy()))
        self.assertIsNone(frame_digest(None))

    def test_generation_and_revision_change_rebuild(self):
        self.vision.publish(1)
        self.port.latest_percept()
        self.vision.publish(1, generation="g2")
        self.assertEqual(self.port.latest_percept().identity.generation, "g2")
        self.vision.publish(1, generation="g2", revision=3)
        self.assertEqual(self.port.latest_percept().identity.vision_revision, 3)
        self.assertEqual(self.builder.calls, 3)

    def test_unknown_source_error_is_remembered_not_rebuilt(self):
        self.vision.publish(1, source="desconocida")
        with self.assertRaises(ValueError):
            self.port.latest_percept()
        with self.assertRaises(ValueError):
            self.port.latest_percept()
        self.assertEqual(self.builder.calls, 0)

    def test_concurrent_reads_build_once(self):
        self.vision.publish(1)
        out = []
        threads = [threading.Thread(target=lambda: out.append(self.port.latest_percept()))
                   for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(self.builder.calls, 1)
        self.assertEqual(len({id(p) for p in out}), 1)

    def test_waiting_reader_does_not_restore_an_old_frame(self):
        self.vision.publish(1)
        waiting = threading.Event()
        resume = threading.Event()
        lock = self.port._lock
        test_thread = threading.current_thread()

        @contextmanager
        def controlled_lock():
            if threading.current_thread() is not test_thread:
                waiting.set()
                if not resume.wait(3):
                    raise TimeoutError("Lector de prueba no retomado")
            with lock:
                yield

        class LockAtEntry:
            def __enter__(self):
                context = controlled_lock()
                self.contexts.context = context
                return context.__enter__()

            def __exit__(self, *args):
                return self.contexts.context.__exit__(*args)

            contexts = threading.local()

        self.port._lock = LockAtEntry()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self.port.latest_percept)
            try:
                self.assertTrue(waiting.wait(2))
                self.vision.publish(2, seed=1)
                new = self.port.latest_percept()
            finally:
                resume.set()
            delayed = future.result(2)

        self.assertEqual(new.identity.frame_id, 2)
        self.assertIs(delayed, new)
        self.assertEqual(self.builder.calls, 1)

    def test_shape_providers_never_invent(self):
        self.assertEqual(NoModelShapes()(None), {})
        self.assertEqual(NoModelShapes().source, "sin_modelo")
        provider = SimulationShapes(object())
        self.assertEqual(provider.source, "simulado_no_cnn")
        self.vision.publish(1)
        port = VisionObservationPort(self.vision, CountingBuilder(), provider)
        port.latest_percept()  # camara_real: el proveedor simulado no aporta nada

    def test_describe_shape(self):
        self.assertEqual(describe_shape(None), "Sin modelo CNN")
        identity = ObservationIdentity("g", 1, 0, 1.0, "camara_real", None)
        g, r, p = identity.scope
        none = TrackShape(1, g, r, p, None, "sin_modelo", None, None, 0, 0, 0, ())
        self.assertEqual(describe_shape(none), "Sin modelo CNN")
        uncertain = TrackShape(1, g, r, p, MODEL, "incierta", None, None, 0, 2, 40, (identity,))
        self.assertIn("sin confirmar", describe_shape(uncertain))
        confirmed = TrackShape(1, g, r, p, MODEL, "confirmada", "cubo", None, 3, 3, 40,
                               (identity,))
        text = describe_shape(confirmed)
        self.assertIn("cubo", text)
        self.assertIn("confianza no disponible", text)  # nunca un porcentaje inventado
        self.assertNotIn("%", text)


# ---------------------------------------------------------------------------
# Bandera P0, textos de compuertas
# ---------------------------------------------------------------------------


class P0FlagAndGateTextTest(unittest.TestCase):
    def write(self, temp, content):
        path = Path(temp) / "p0.json"
        path.write_text(content, encoding="utf-8")
        return path

    def test_p0_flag_requires_explicit_note(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(load_p0_flag(Path(temp) / "no.json")[0])
            cases = ("{", "[]", json.dumps({"p0_contenido": True}),
                     json.dumps({"p0_contenido": "true", "nota": "x"}),
                     json.dumps({"p0_contenido": True, "nota": "  "}),
                     json.dumps({"p0_contenido": 1, "nota": "x"}))
            for content in cases:
                with self.subTest(content=content):
                    ok, reason = load_p0_flag(self.write(temp, content))
                    self.assertFalse(ok)
                    self.assertTrue(reason)
            ok, _ = load_p0_flag(self.write(temp, json.dumps(
                {"p0_contenido": True, "nota": "rueda trasera aislada, 30/11"})))
            self.assertTrue(ok)

    # Códigos de autonomy_config.gate_report y del Controller (M5).
    GATE_CODES = (
        "modo_off", "modo_simulacion_con_aplicacion_real", "modo_hardware_con_simulacion_activa",
        "tabla_pulsos_ausente", "tabla_pulsos_placeholder_con_hardware_real",
        "tabla_pulsos_sin_patrones_utilizables", "hardware_no_permitido", "settle_sin_calibrar",
        "latencia_camara_sin_calibrar", "reposo_visual_sin_calibrar", "x_objetivo_nulo",
        "agarre_sin_calibrar", "min_crop_px_nulo", "estado_de_ejecucion_no_evaluado",
        "estado_de_ejecucion_invalido", "estado_de_ejecucion_con_claves_desconocidas",
        "configuracion_autonomia_invalida", "configuracion_aplicacion_sin_simulation",
        "sesion_no_armada", "estado_remoto_no_fresco_o_en_movimiento",
        "sin_confirmacion_explicita_en_ui",
    )

    def test_every_gate_code_has_spanish_text(self):
        source = (ROOT / "app" / "autonomy_config.py").read_text(encoding="utf-8")
        for code in self.GATE_CODES[:18]:
            self.assertIn(f'"{code}"', source)  # la lista sigue al código real
        for code in self.GATE_CODES:
            self.assertIn(code, GATE_TEXT)
            self.assertNotEqual(gate_text(code), code)
        self.assertIn("retroalimentacion_no_calibrada", GATE_TEXT)
        self.assertEqual(gate_text("codigo_nuevo"), "codigo nuevo")  # legible, sin inventar


# ---------------------------------------------------------------------------
# Discrepancia del firmware simulado (reportada; corregida solo en la subclase)
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def settle_time(cls, degrees=22, poll=0.25):
    """Tiempo hasta ``busy() == False`` girando la garra ``degrees`` con consultas
    cada ``poll`` s (cadencia del heartbeat), como ocurre con el despachador."""
    clock = FakeClock()
    sim = cls(clock=clock)
    sim.armed, sim.heartbeat_at = True, 0.0
    sim.attached["garra"] = True
    sim.angle["garra"], sim.target["garra"] = 60, 60 - degrees
    sim.settle_until["garra"] = 0.0
    sim.last_step = 0.0
    while clock.t < 5:
        clock.t = round(clock.t + poll, 6)
        sim.heartbeat_at = clock.t
        with sim.lock:
            sim._tick()
            if not sim.busy():
                return clock.t
    return None


class SimulatorStepClockTest(unittest.TestCase):
    CONTRACT_S = 11 * 0.065 + 0.2  # ceil(22/2) pasos × 65 ms + 200 ms (Runner M5)

    def test_original_simulator_exceeds_the_servo_contract(self):
        # Hallazgo de M6 (se informa con propuesta; hardware/simulator.py no se toca).
        self.assertGreater(settle_time(Simulator), self.CONTRACT_S + 0.25)

    def test_world_coupled_simulator_meets_the_contract(self):
        self.assertLessEqual(settle_time(WorldCoupledSimulator), self.CONTRACT_S + 0.25)

    def test_without_world_it_behaves_like_the_firmware_simulator(self):
        sim = WorldCoupledSimulator()
        self.assertIsNone(sim.world_link)
        self.assertEqual(sim.request("state")["armed"], False)


if __name__ == "__main__":
    unittest.main()
