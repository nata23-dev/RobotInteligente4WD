"""Conductor mínimo de lazo cerrado para las pruebas de simulación (M4).

NO es el Runner (M5): combina ``HeuristicMachine``, un **doble determinista de
la difusa** (controlador proporcional que devuelve ``FuzzyOutput`` válido) y
``SimulatedPorts``. Construye ``ActuationOutcome`` con evidencia visual del
fotograma posterior y, como el Runner de M5, llama a ``on_not_executed`` cuando
una ``Decision`` no se ejecuta (``notify=False`` ejercita solo el respaldo).
Todo lo que produce es evidencia de SIMULACIÓN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import unittest

from ai.heuristics import SIMULATION_EXAMPLES, HeuristicMachine
from app.contracts import (
    ActionKind,
    ActuationOutcome,
    BehaviorStage,
    FuzzyInput,
    FuzzyOutput,
    FuzzyTrace,
    LastMotion,
    MotionRequest,
)

SETTLE_S = 0.3
TRACE = FuzzyTrace({}, (), {}, None, {}, ("doble_de_prueba_no_es_M3",))


def fuzzy_double(inp: FuzzyInput) -> FuzzyOutput:
    """Proporcional y determinista; respeta caps y mínimos efectivos (doble de M3)."""
    allowed = [p for p in inp.caps.allowed_patterns if p in inp.min_effective_ms]
    if not allowed:
        return FuzzyOutput("sin_datos", None, TRACE)
    ex, cap = inp.ex, inp.caps.max_ms

    def move(pattern, ms):
        low = inp.min_effective_ms[pattern]
        if low > cap:
            return FuzzyOutput("precision_insuficiente", None, TRACE)
        return FuzzyOutput("mover", MotionRequest(pattern, int(min(cap, max(low, ms)))), TRACE)

    if allowed == ["atras"]:
        return move("atras", cap)
    turn = "girar_izquierda" if ex < 0 else "girar_derecha"
    side = "izquierda" if ex < 0 else "derecha"
    angle = math.degrees(math.atan(abs(ex) / 1.732))
    if abs(ex) > 0.3 and turn in allowed:
        return move(turn, round(angle / 8.0 * 100))
    if abs(ex) > 0.08 and side in allowed:
        return move(side, round(abs(ex) * 250))
    if abs(ex) > 0.08 and turn in allowed:
        return move(turn, round(angle / 8.0 * 100))
    if inp.profile == "alineacion":
        return FuzzyOutput("zona_muerta", None, TRACE)
    if "adelante" in allowed and (inp.proximity is None or inp.proximity < 1.0):
        return move("adelante", cap)
    return FuzzyOutput("en_rango", None, TRACE)


@dataclass
class Run:
    decisions: list = field(default_factory=list)
    outcomes: list = field(default_factory=list)
    stages: list = field(default_factory=list)
    final: object = None
    steps: int = 0
    grips: list = field(default_factory=list)  # (Decision, Percept, track) de cada servo en RECOGER
    machine: object = None
    not_executed: list = field(default_factory=list)  # motivos informados con on_not_executed


class Conductor:
    def __init__(self, setup, machine=None, fuzzy=fuzzy_double, max_steps=1500, notify=True):
        self.setup = setup
        self.ports = setup.ports
        self.machine = machine or HeuristicMachine(setup.config)
        self.fuzzy = fuzzy
        self.max_steps = max_steps
        self.table = setup.world.table
        self.min_effective = {p: self.table.min_effective_ms(p) for p in self.table.usable_patterns()}
        self.last_motion = None
        self.notify = notify
        self.not_executed = []

    def _not_executed(self, decision, reason):
        # Mismo gancho y firma que el Runner de M5 (NotExecutedListener).
        self.not_executed.append(reason)
        if self.notify:
            self.machine.on_not_executed(decision, reason, self.ports.now())

    def _subject(self, percept, decision):
        if percept is None:
            return None, None
        if decision.track_id is not None:
            t = percept.target(decision.track_id)
            if t is None:
                return None, None
            grip = self.machine.params.size_norm_grip or SIMULATION_EXAMPLES["size_norm_grip"]
            return t.ex, min(1.0, t.size_norm / grip)
        m = next((m for m in percept.markers if m.id == decision.marker_id), None)
        if m is None:
            return None, None
        return m.ex, min(1.0, m.size_norm / SIMULATION_EXAMPLES["marker_size_norm_deposit"])

    def run(self) -> Run:
        run = Run()
        outcome = None
        fired = set()
        for i in range(self.max_steps):
            run.steps = i + 1
            percept, now = self.ports.latest_percept(), self.ports.now()
            decision = self.machine(percept, outcome, now)
            run.decisions.append(decision)
            stage = self.machine.stage
            run.stages.append(stage)
            hook = self.setup.stage_events.get(stage)
            if hook is not None and stage not in fired:
                fired.add(stage)
                hook(self.ports)
            if decision.kind in (ActionKind.ABORT, ActionKind.DONE):
                if decision.kind is ActionKind.ABORT:
                    self.ports.stop(decision.abort_reason)
                break
            if decision.kind is ActionKind.MOVE:
                new = self._drive(percept, decision)
                if new is None:
                    self.ports.advance(0.1)  # la difusa no movió: nueva imagen sin resultado
                else:
                    outcome = new
                    run.outcomes.append(new)
            elif decision.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO):
                if decision.kind is ActionKind.SERVO and decision.stage is BehaviorStage.RECOGER:
                    run.grips.append((decision, percept, self.machine.state.target_track))
                outcome = self._servo(decision)
                run.outcomes.append(outcome)
            else:
                self.ports.advance(0.1)
        run.final = self.machine.stage
        run.machine = self.machine
        run.not_executed = list(self.not_executed)
        return run

    def _drive(self, percept, decision):
        ex, proximity = self._subject(percept, decision)
        if ex is None:
            self._not_executed(decision, "objetivo_ausente_en_percepcion")
            return None
        out = self.fuzzy(FuzzyInput(decision.profile, ex, proximity, decision.caps,
                                    self.min_effective, self.last_motion))
        if out.motion is None:
            self._not_executed(decision, f"difusa:{out.status}")
            return None
        ack = self.ports.submit_drive(out.motion.pattern, out.motion.ms).result()
        if not ack.accepted:
            return ActuationOutcome("drive", False, "rechazada", "ninguna", out.motion.pattern,
                                    out.motion.ms, None, ack.submitted_at, ack.ack_at, None,
                                    None, None, (ack.detail,))
        self.ports.advance(SETTLE_S)
        after = self.ports.latest_percept()
        ex_after, prox_after = self._subject(after, decision)
        self.last_motion = LastMotion(out.motion.pattern, out.motion.ms, ex, ex_after,
                                      proximity, prox_after)
        if ex_after is None:
            status, delta, pdelta = "objetivo_perdido", None, None
        else:
            delta = max(-4.0, min(4.0, ex_after - ex))
            pdelta = max(-1.0, min(1.0, prox_after - proximity))
            status = "ok" if ack.effect.moved else "sin_efecto"
        return ActuationOutcome("drive", True, status, "visual" if after else "solo_tiempo",
                                out.motion.pattern, out.motion.ms, None, ack.submitted_at,
                                ack.ack_at, after.identity if after else None, delta, pdelta,
                                ("simulacion", f"tabla_{self.table.source}"))

    def _servo(self, decision):
        intent = decision.servo
        if decision.kind is ActionKind.ENABLE_SERVO:
            ack = self.ports.enable_servo(intent.name).result()
            kind = "enable"
        else:
            ack = self.ports.submit_servo(intent.name, intent.degrees).result()
            kind = "servo"
        status = "ok" if ack.accepted else "rechazada"
        return ActuationOutcome(kind, ack.accepted, status, "solo_tiempo", None, None, intent,
                                ack.submitted_at, ack.ack_at, None, None, None,
                                ("simulacion", "cerrar_no_confirma_agarre"))


class ConductorSelfTest(unittest.TestCase):
    def test_fuzzy_double_respects_caps(self):
        from app.contracts import MotionCaps

        mins = {p: 100 for p in ("adelante", "atras", "izquierda", "derecha",
                                 "girar_izquierda", "girar_derecha")}
        for ex in (-1.5, -0.5, -0.1, 0.0, 0.1, 0.5, 1.5):
            for caps in (MotionCaps(150, ("girar_izquierda", "girar_derecha")),
                         MotionCaps(200, ("adelante", "izquierda", "derecha"))):
                out = fuzzy_double(FuzzyInput("aproximacion", ex, 0.2, caps, mins, None))
                if out.motion is not None:
                    self.assertIn(out.motion.pattern, caps.allowed_patterns)
                    self.assertTrue(100 <= out.motion.ms <= caps.max_ms)
        out = fuzzy_double(FuzzyInput("final", 0.0, 0.5, MotionCaps(60, ("adelante",)), mins, None))
        self.assertEqual(out.status, "precision_insuficiente")


if __name__ == "__main__":
    unittest.main()
