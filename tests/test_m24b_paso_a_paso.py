"""M24b · Etapa 3: «Paso a paso» con alternativas en el Runner (M5).

Evidencia: *probado con dobles sintéticos* (``FakeWorld``/``SpyMotion``); la tabla
de pulsos real solo se LEE. Nada de esto es evidencia física.
"""

from pathlib import Path
import time
import unittest

from app.config import defaults as app_defaults
from app.contracts import ActionKind, BehaviorStage, Decision, MotionCaps, MotionRequest
from app.pulse_table import PulseTable
from control.autonomy import AutonomyRunner, ProposalBox, RunnerSettings, RunnerState
from tests.test_autonomy_runner_support import (
    AlignDecide,
    FakeWorld,
    ProportionalFuzzy,
    SpyMotion,
    autonomy_cfg,
    gate_ok,
    wait,
    wait_until,
)

ROOT = Path(__file__).resolve().parents[1]
TABLE = PulseTable.load(ROOT / "calibration" / "pulse_table.json")
CAPS = MotionCaps(200, ("girar_derecha", "atras", "adelante"))


def pulse(pattern, ms, reason=None, **kw):
    return Decision(BehaviorStage.BUSCAR, ActionKind.PULSE, None, None, None, CAPS, None,
                    reason or f"{pattern} {ms}", motion=MotionRequest(pattern, ms), **kw)


class AltDecide(AlignDecide):
    """Doble de la heurística que acepta alternativas (``on_alternative``)."""

    def __init__(self, decisions, accept=True):
        super().__init__(decisions=decisions)
        self.adopted = []
        self.accept = accept

    def on_alternative(self, decision, now):
        self.adopted.append(decision)
        return self.accept


class PasoAPasoAlternativesTest(unittest.TestCase):
    def setUp(self):
        self.worlds, self.runners = [], []

    def tearDown(self):
        for r in self.runners:
            r.cancel("fin de prueba")
            r.join(3)
        for w in self.worlds:
            w.close()

    def build(self, decisions, decide_cls=AltDecide, ttl=30.0, **kw):
        w = FakeWorld().start()
        self.worlds.append(w)
        m = SpyMotion(world=w)
        d = decide_cls(decisions, **kw)
        cfg = autonomy_cfg("propuesta", limits={"approval_ttl_s": ttl})
        r = AutonomyRunner(
            settings=RunnerSettings.from_configs(cfg, app_defaults()), decide=d,
            fuzzy=ProportionalFuzzy(), observation=w, pulse_table=TABLE, motion=m,
            gate=gate_ok(), session_ok=lambda: True, proposals=ProposalBox(),
        )
        self.runners.append(r)
        return m, d, r

    def next_proposal(self, r, previous=None):
        wait_until(lambda: r.proposals.pending() is not None
                   and (previous is None or r.proposals.pending().id != previous.id))
        return r.proposals.pending()

    def test_default_approval_ttl_is_about_30_s(self):
        from app import autonomy_config
        self.assertEqual(autonomy_config.defaults()["limits"]["approval_ttl_s"], 30.0)

    def test_reject_proposes_next_alternative_and_approval_adopts_it(self):
        primary = pulse("girar_derecha", 200, "buscar: girar",
                        alternatives=(pulse("adelante", 100, "alternativa: acercarse"),
                                      pulse("atras", 100, "alternativa: retroceder")))
        m, d, r = self.build([primary] + [wait()] * 10000)
        r.start()
        p1 = self.next_proposal(r)
        self.assertEqual((p1.index, p1.total, p1.pattern), (0, 3, "girar_derecha"))
        self.assertTrue(r.proposals.reject(p1.id))
        p2 = self.next_proposal(r, p1)
        self.assertEqual((p2.index, p2.total, p2.pattern, p2.ms), (1, 3, "adelante", 100))
        self.assertEqual(p2.reason, "alternativa: acercarse")
        self.assertEqual(m.calls, [])  # nada enviado sin aprobación
        self.assertTrue(r.proposals.approve(p2.id, 5.0))
        wait_until(lambda: len(d.outcomes()) == 1)
        self.assertEqual([c[2] for c in m.drives()], [("adelante", 100)])
        self.assertEqual([x.motion.pattern for x in d.adopted], ["adelante"])
        self.assertEqual(d.outcomes()[0].pattern, "adelante")
        self.assertEqual(d.not_executed, [])  # rechazar no cuenta como fallo

    def test_rejecting_every_option_never_stops_the_cycle(self):
        primary = pulse("girar_derecha", 200, alternatives=(pulse("atras", 100),))
        again = pulse("girar_derecha", 200)
        m, d, r = self.build([primary, again] + [wait()] * 10000)
        r.start()
        p1 = self.next_proposal(r)
        r.proposals.reject(p1.id)
        p2 = self.next_proposal(r, p1)
        r.proposals.reject(p2.id)
        # Agotadas: se informa como no ejecutada y se vuelve a decidir con imagen nueva.
        p3 = self.next_proposal(r, p2)
        self.assertEqual((p3.index, p3.total), (0, 1))
        self.assertEqual(d.not_executed, ["propuesta_rechazada"])
        self.assertFalse(r.terminal)
        self.assertEqual(m.calls, [])
        self.assertGreater(d.calls[-1][0].identity.frame_id, p1.frame_id)

    def test_expired_proposal_is_proposed_again_with_a_new_image(self):
        m, d, r = self.build([pulse("girar_derecha", 200)] * 3 + [wait()] * 10000, ttl=0.5)
        r.start()
        p1 = self.next_proposal(r)
        p2 = self.next_proposal(r, p1)
        self.assertGreaterEqual(p2.frame_id, p1.frame_id)
        self.assertIn("propuesta_caducada", d.not_executed)
        self.assertFalse(r.terminal)
        self.assertEqual(m.calls, [])

    def test_approval_is_single_use(self):
        primary = pulse("girar_derecha", 200, alternatives=(pulse("atras", 100),))
        m, d, r = self.build([primary] + [wait()] * 10000)
        r.start()
        p1 = self.next_proposal(r)
        r.proposals.reject(p1.id)
        p2 = self.next_proposal(r, p1)
        self.assertFalse(r.proposals.approve(p1.id, 5.0))  # la rechazada ya no vale
        self.assertTrue(r.proposals.approve(p2.id, 5.0))
        self.assertFalse(r.proposals.approve(p2.id, 5.0))
        wait_until(lambda: len(m.drives()) == 1)
        time.sleep(0.2)
        self.assertEqual(len(m.drives()), 1)

    def test_without_on_alternative_hook_alternatives_are_not_offered(self):
        primary = pulse("girar_derecha", 200, alternatives=(pulse("atras", 100),))
        m, d, r = self.build([primary] + [wait()] * 10000, decide_cls=lambda ds: AlignDecide(decisions=ds))
        r.start()
        p1 = self.next_proposal(r)
        self.assertEqual(p1.total, 1)
        r.proposals.reject(p1.id)
        wait_until(lambda: d.not_executed == ["propuesta_rechazada"])
        self.assertEqual(m.calls, [])

    def test_alternative_not_recognized_by_behavior_aborts_without_sending(self):
        primary = pulse("girar_derecha", 200, alternatives=(pulse("atras", 100),))
        m, d, r = self.build([primary] + [wait()] * 10000, accept=False)
        r.start()
        p1 = self.next_proposal(r)
        r.proposals.reject(p1.id)
        p2 = self.next_proposal(r, p1)
        r.proposals.approve(p2.id, 5.0)
        r.join(5)
        self.assertIs(r.state, RunnerState.ABORTADO)
        self.assertEqual(r.finish_reason, "alternativa_no_reconocida_por_la_heuristica")
        self.assertEqual(m.calls, [])

    def test_stop_cancels_immediately_while_waiting_for_approval(self):
        m, d, r = self.build([pulse("girar_derecha", 200)] + [wait()] * 10000)
        r.start()
        self.next_proposal(r)
        started = time.monotonic()
        r.cancel("STOP del operador")
        r.join(2)
        self.assertFalse(r.alive)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(m.calls, [])
        self.assertIsNone(r.proposals.pending())


if __name__ == "__main__":
    unittest.main()
