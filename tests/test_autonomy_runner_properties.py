"""Propiedades del Runner (M5) con secuencias aleatorias deterministas.

Con percepciones (obsoletas, congeladas, sin objetivo, cambio de generación),
salidas difusas y respuestas del firmware aleatorias se comprueba:

* I1: nunca se emite una orden con percepción obsoleta o de otra generación.
* I2: nunca una segunda orden sin ``ActuationOutcome`` de la anterior.
* I5: todo aborto es terminal (nada se envía después; no se reanuda).
* I6: un cambio de generación no se reanuda aunque vuelva la original.
* I7: todo ``ms`` ≤ tope y el acumulado ≤ presupuesto por etapa.

Evidencia: *probado con dobles sintéticos* (sin hardware).
"""

import random
import threading
import unittest
from unittest.mock import patch

from app.contracts import (
    BehaviorStage,
    FuzzyOutput,
    MotionCaps,
    MotionRequest,
)
from control import autonomy
from tests.test_autonomy_runner_support import (
    TRACE,
    FakeWorld,
    SpyMotion,
    abort,
    autonomy_cfg,
    build_runner,
    done,
    move,
    servo,
    wait,
)

SEEDS = (1, 2, 3, 5, 8, 13, 21, 34)
STAGES = (BehaviorStage.ALINEAR, BehaviorStage.APROXIMAR)
PATTERNS = ("girar_izquierda", "girar_derecha", "adelante")


class EventLog:
    """Registro único y ordenado de eventos de todos los hilos."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events = []

    def add(self, *event):
        with self.lock:
            self.events.append(event)


class RandomWorld(FakeWorld):
    def __init__(self, rng, log, **kw):
        super().__init__(**kw)
        self.rng, self.log = rng, log
        self.flipped = False
        self.frozen_left = 0

    def _publish(self):
        r = self.rng.random()
        with self.lock:
            self.stale_offset = self.rng.uniform(1.0, 3.0) if r < 0.05 else 0.0
            # Episodios de congelación raros y cortos (1–4 fotogramas).
            if self.frozen_left:
                self.frozen_left -= 1
            elif self.rng.random() < 0.004:
                self.frozen_left = self.rng.randint(1, 4)
            self.frozen = bool(self.frozen_left)
            self.target_visible = self.rng.random() > 0.02
            if not self.flipped and self.frame_id > 20 and self.rng.random() < 0.003:
                self.generation, self.flipped = "g2", True
                self.flip_pending = True
            elif self.flipped and self.generation == "g2" and self.rng.random() < 0.05:
                self.generation = "g1"  # vuelve la original: no debe reanudarse
        super()._publish()
        with self.lock:
            if getattr(self, "flip_pending", False):
                self.flip_pending = False
                self.log.add("flip", self.percept)


class RandomDecide:
    def __init__(self, rng, log):
        self.rng, self.log = rng, log
        self.not_executed = []

    def __call__(self, percept, outcome, now):
        r = self.rng.random()
        caps = MotionCaps(self.rng.choice((100, 150, 200)), PATTERNS)
        stage = self.rng.choice(STAGES)
        if r < 0.80:
            decision = move(stage=stage, caps=caps)
        elif r < 0.93:
            decision = wait()
        elif r < 0.96:
            # Garra: peor caso de asentamiento corto (25° de rango).
            decision = servo("garra", self.rng.randint(35, 60))
        elif r < 0.985:
            decision = done()
        else:
            decision = abort("aleatorio")
        self.log.add("decide", percept, outcome, decision, now)
        return decision

    def on_not_executed(self, decision, reason, now):
        self.not_executed.append(reason)


class RandomFuzzy:
    def __init__(self, rng):
        self.rng = rng

    def __call__(self, fi):
        r = self.rng.random()
        if r < 0.15:
            status = self.rng.choice(("zona_muerta", "en_rango", "precision_insuficiente", "sin_datos"))
            return FuzzyOutput(status, None, TRACE)
        pattern = self.rng.choice(fi.caps.allowed_patterns)
        if r < 0.99:
            ms = self.rng.randint(fi.min_effective_ms[pattern], fi.caps.max_ms)
        else:
            ms = self.rng.choice((fi.caps.max_ms + 50, 60))  # fuera de contrato ⇒ aborto
        return FuzzyOutput("mover", MotionRequest(pattern, min(700, ms)), TRACE)


class LoggedMotion(SpyMotion):
    def __init__(self, log, **kw):
        super().__init__(**kw)
        self.log = log

    def _respond(self, action, args):
        self.log.add("submit", action, args)
        return super()._respond(action, args)

    def stop(self, reason):
        self.log.add("stop", reason)
        super().stop(reason)


def run_seed(seed, mode="simulacion"):
    rng = random.Random(seed)  # lógica: heurística, difusa y firmware
    log = EventLog()
    # El mundo usa su propio generador: su hilo no altera la secuencia lógica.
    world = RandomWorld(random.Random(seed * 1000 + 7), log, period=0.015)
    script = rng.choices(("ok", "busy", "perm", "never"), weights=(90, 7, 1, 2), k=500)
    motion = LoggedMotion(log, world=world, script=script)
    cfg = autonomy_cfg(mode, limits={"cycle_timeout_s": 4, "max_pulses_per_stage": 8,
                                     "max_ms_per_stage": 1000, "max_lost_frames": 3,
                                     "max_no_effect": 3})
    decide = RandomDecide(rng, log)
    runner = build_runner(mode=mode, world=world, motion=motion if mode != "sombra" else None,
                          decide=decide, fuzzy=RandomFuzzy(rng), cfg=cfg)
    world.start()
    try:
        with patch.object(autonomy, "ACK_TIMEOUT_S", 0.15), \
                patch.object(autonomy, "OBSERVATION_TIMEOUT_S", 0.5):
            runner.start()
            runner.join(8)
    finally:
        runner.cancel()
        runner.join(2)
        world.close()
    return runner, log.events, cfg, motion


class PropertyTests(unittest.TestCase):
    def check_invariants(self, seed, runner, events, cfg):
        limits = cfg["limits"]
        max_age = limits["max_percept_age_s"]
        self.assertTrue(runner.terminal, f"semilla {seed}: no terminó")
        self.assertFalse(runner.alive)
        bound = None
        last_decide = None
        outcome_since_submit = True
        last_submit = None
        stage_ms, stage_pulses = {}, {}
        stopped = False
        flip_frame = None
        for event in events:
            kind = event[0]
            if kind == "flip":
                flip_frame = event[1].identity.frame_id
            elif kind == "decide":
                _, percept, outcome, decision, now = event
                # I6: ningún fotograma publicado desde el cambio de generación
                # se usa para decidir, aunque después vuelva la original.
                self.assertFalse(flip_frame is not None and percept.identity.frame_id >= flip_frame,
                                 f"semilla {seed}: decidió tras el cambio de generación")
                self.assertFalse(stopped, f"semilla {seed}: decidió tras terminar")
                if bound is None:
                    bound = percept.identity.scope
                self.assertEqual(percept.identity.scope, bound, f"semilla {seed}: I1 ámbito")
                self.assertLessEqual(percept.identity.age(now), max_age + 1e-6)
                if outcome is not None and last_submit is not None:
                    action, args = last_submit
                    expected = {"drive": "drive", "servo": "servo", "enable": "enable"}[action]
                    self.assertEqual(outcome.kind, expected)
                    if action == "drive":
                        self.assertEqual((outcome.pattern, outcome.ms), args)
                    outcome_since_submit = True
                last_decide = (percept, decision, now)
            elif kind == "submit":
                _, action, args = event
                # I5: nada después de terminar.
                self.assertFalse(stopped, f"semilla {seed}: orden tras terminar")
                # I2: la orden anterior tuvo su resultado entregado.
                self.assertTrue(outcome_since_submit, f"semilla {seed}: I2 violada")
                percept, decision, now = last_decide
                # I1: percepción fresca y del ámbito fijado.
                self.assertEqual(percept.identity.scope, bound)
                if action == "drive":
                    pattern, ms = args
                    # I7: tope por decisión y global; presupuesto por etapa.
                    self.assertLessEqual(ms, decision.caps.max_ms)
                    self.assertLessEqual(ms, limits["global_max_ms"])
                    self.assertIn(pattern, decision.caps.allowed_patterns)
                    stage_ms[decision.stage] = stage_ms.get(decision.stage, 0) + ms
                    self.assertLessEqual(stage_ms[decision.stage], limits["max_ms_per_stage"])
                stage_pulses[decision.stage] = stage_pulses.get(decision.stage, 0) + 1
                self.assertLessEqual(stage_pulses[decision.stage], limits["max_pulses_per_stage"])
                outcome_since_submit = False
                last_submit = (action, args)
            elif kind == "stop":
                stopped = True
        # Toda terminación de un modo con movimiento detiene su sesión una vez.
        self.assertEqual([e[0] for e in events].count("stop"), 1, f"semilla {seed}")
        with self.assertRaises(RuntimeError):
            runner.start()  # I5: no se reanuda

    def test_random_sequences_preserve_invariants(self):
        submitted = 0
        reasons = set()
        for seed in SEEDS:
            with self.subTest(seed=seed):
                runner, events, cfg, motion = run_seed(seed)
                self.check_invariants(seed, runner, events, cfg)
                submitted += len(motion.calls)
                reasons.add(runner.finish_reason.split(":")[0])
        # Las semillas ejercitan órdenes reales y varios motivos de término.
        self.assertGreater(submitted, 15)
        self.assertGreaterEqual(len(reasons), 3)

    def test_random_shadow_never_submits_or_stops(self):
        for seed in SEEDS[:3]:
            with self.subTest(seed=seed):
                runner, events, cfg, motion = run_seed(seed, mode="sombra")
                self.assertTrue(runner.terminal)
                self.assertEqual([e for e in events if e[0] in ("submit", "stop")], [])
                self.assertEqual(motion.calls, [])


if __name__ == "__main__":
    unittest.main()
