"""Runner de autonomía (M5) con dobles deterministas: ciclo, retroalimentación
visual, rechazos, servos, modos sombra/propuesta y telemetría.

Evidencia: *probado con dobles sintéticos* (sin hardware, sin M3/M4 reales).
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.autonomy_config import UNCALIBRATED_FEEDBACK_NOTE
from app.contracts import FuzzyOutput, MotionCaps, MotionRequest
from control import autonomy
from control.autonomy import (
    NOTE_GRIP_NOT_CONFIRMED,
    NOTE_NO_POSITION,
    NOTE_WORST_CASE_SETTLE,
    JsonlTelemetry,
    ReadOnlyObservation,
    RunnerState,
)
from app.autonomy_config import GateReport
from tests.test_autonomy_runner_support import (
    TRACE,
    AlignDecide,
    FakeWorld,
    ProportionalFuzzy,
    SpyMotion,
    abort,
    autonomy_cfg,
    build_runner,
    done,
    move,
    servo,
    wait,
    wait_until,
)


class RunnerTestCase(unittest.TestCase):
    def setUp(self):
        self.worlds = []
        self.runners = []

    def tearDown(self):
        for runner in self.runners:
            runner.cancel("fin de prueba")
            runner.join(3)
        for world in self.worlds:
            world.close()

    def world(self, **kw):
        w = FakeWorld(**kw).start()
        self.worlds.append(w)
        return w

    def runner(self, **kw):
        r = build_runner(**kw)
        self.runners.append(r)
        return r

    def run_to_end(self, runner, timeout=10):
        runner.start()
        runner.join(timeout)
        self.assertFalse(runner.alive, "El Runner no terminó")
        return runner


class CycleTests(RunnerTestCase):
    def test_closed_loop_completes_with_visual_evidence(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()
        records = []
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d, records=records))
        self.assertIs(r.state, RunnerState.COMPLETADO)
        self.assertGreaterEqual(len(m.drives()), 2)
        # Toda terminación detiene la sesión propia (una sola vez).
        self.assertEqual(len(m.stops), 1)
        for outcome in d.outcomes():
            self.assertEqual(outcome.evidence, "visual")
            self.assertEqual(outcome.status, "ok")
            self.assertIn(autonomy.NOTE_VISUAL_ESTIMATE, outcome.notes)
            # Retroalimentación sin calibrar (valores por defecto) ⇒ nota.
            self.assertIn(UNCALIBRATED_FEEDBACK_NOTE, outcome.notes)
            self.assertGreater(outcome.observed.frame_id, 0)
        self.assertTrue(records)

    def test_one_outcome_per_order_and_delivered_once(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()
        self.run_to_end(self.runner(world=w, motion=m, decide=d))
        delivered = d.outcomes()
        self.assertEqual(len(delivered), len(m.drives()))
        self.assertEqual(len({id(o) for o in delivered}), len(delivered))

    def test_wait_decision_never_moves(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide(decisions=[wait(), wait(), done()])
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertIs(r.state, RunnerState.COMPLETADO)
        self.assertEqual(m.calls, [])
        # Cada decisión usa un fotograma nuevo.
        ids = [p.identity.frame_id for p, _, _ in d.calls]
        self.assertEqual(ids, sorted(set(ids)))

    def test_heuristic_abort_is_terminal_and_stops_own_session(self):
        w = self.world()
        m = SpyMotion(world=w)
        r = self.run_to_end(self.runner(world=w, motion=m, decide=AlignDecide(decisions=[abort()])))
        self.assertIs(r.state, RunnerState.ABORTADO)
        self.assertEqual(r.finish_reason, "heuristica:prueba")
        self.assertEqual(len(m.stops), 1)
        with self.assertRaises(RuntimeError):
            r.start()  # I5: no se reanuda

    def test_exceptions_in_decide_and_fuzzy_abort_without_retry(self):
        def boom(*_):
            raise ZeroDivisionError("fallo")

        w = self.world()
        m = SpyMotion(world=w)
        r = self.run_to_end(self.runner(world=w, motion=m, decide=AlignDecide(decisions=[boom])))
        self.assertTrue(r.finish_reason.startswith("excepcion_en_decide"))
        m2 = SpyMotion(world=w)
        r2 = self.run_to_end(self.runner(world=w, motion=m2, fuzzy=ProportionalFuzzy(override=[boom])))
        self.assertTrue(r2.finish_reason.startswith("excepcion_en_difusa"))
        self.assertEqual(m.calls + m2.calls, [])

    def test_fuzzy_non_move_states_do_not_move_and_inform_decide(self):
        w = self.world()
        m = SpyMotion(world=w)
        statuses = ["zona_muerta", "en_rango", "precision_insuficiente", "sin_datos"]
        d = AlignDecide(decisions=[move()] * 4 + [done()])
        f = ProportionalFuzzy(override=[FuzzyOutput(s, None, TRACE) for s in statuses])
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d, fuzzy=f))
        self.assertIs(r.state, RunnerState.COMPLETADO)
        self.assertEqual(m.calls, [])
        self.assertEqual(d.not_executed, [f"difusa:{s}" for s in statuses])
        # No se fabrica un ActuationOutcome para lo que no se ejecutó.
        self.assertEqual(d.outcomes(), [])

    def test_fuzzy_output_outside_contract_aborts_without_clamping(self):
        cases = [
            MotionRequest("girar_derecha", 300),  # > caps.max_ms (200)
            MotionRequest("izquierda", 150),  # patrón no permitido por caps
            MotionRequest("girar_derecha", 60),  # < mínimo efectivo (100)
        ]
        for request in cases:
            w = self.world()
            m = SpyMotion(world=w)
            f = ProportionalFuzzy(override=[FuzzyOutput("mover", request, TRACE)])
            r = self.run_to_end(self.runner(world=w, motion=m, fuzzy=f))
            self.assertIs(r.state, RunnerState.ABORTADO, request)
            self.assertIn(r.finish_reason, ("duracion_fuera_de_tope", "patron_no_permitido"))
            self.assertEqual(m.calls, [])

    def test_global_max_ms_caps_every_pulse(self):
        w = self.world()
        m = SpyMotion(world=w)
        cfg = autonomy_cfg("simulacion", limits={"global_max_ms": 150, "max_ms_per_stage": 3000})
        f = ProportionalFuzzy(override=[FuzzyOutput("mover", MotionRequest("girar_derecha", 180), TRACE)])
        r = self.run_to_end(self.runner(world=w, motion=m, fuzzy=f, cfg=cfg))
        self.assertEqual(r.finish_reason, "duracion_fuera_de_tope")
        self.assertEqual(m.calls, [])

    def test_stage_budgets(self):
        w = self.world(ex=1.5)
        m = SpyMotion(world=w)
        cfg = autonomy_cfg("simulacion", limits={"max_pulses_per_stage": 3})
        r = self.run_to_end(self.runner(world=w, motion=m, cfg=cfg))
        self.assertEqual(r.finish_reason, "presupuesto_de_pulsos_agotado")
        self.assertEqual(len(m.drives()), 3)
        w2 = self.world(ex=1.5)
        m2 = SpyMotion(world=w2)
        cfg2 = autonomy_cfg("simulacion", limits={"max_ms_per_stage": 450, "global_max_ms": 200})
        r2 = self.run_to_end(self.runner(world=w2, motion=m2, cfg=cfg2))
        self.assertEqual(r2.finish_reason, "presupuesto_de_ms_agotado")
        self.assertLessEqual(sum(args[1] for _, _, args in m2.drives()), 450)

    def test_cycle_timeout_aborts(self):
        w = self.world()
        m = SpyMotion(world=w)
        cfg = autonomy_cfg("simulacion", limits={"cycle_timeout_s": 1})
        d = AlignDecide(decisions=[wait()] * 1000)
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d, cfg=cfg), timeout=5)
        self.assertEqual(r.finish_reason, "tiempo_de_ciclo_agotado")


class FeedbackTests(RunnerTestCase):
    def test_observed_frame_respects_settle_and_latency(self):
        w = self.world(latency=0.12)
        m = SpyMotion(world=w)
        d = AlignDecide()
        cfg = autonomy_cfg("simulacion", visual_feedback={"settle_ms": 80, "camera_latency_ms": 150})
        self.run_to_end(self.runner(world=w, motion=m, decide=d, cfg=cfg))
        outcomes = d.outcomes()
        self.assertTrue(outcomes)
        for o in outcomes:
            threshold = o.ack_at + (o.ms + 80 + 150) / 1000
            self.assertGreaterEqual(o.observed.received_at, threshold)
            # Con la latencia cubierta, el efecto completo ya es visible.
            self.assertAlmostEqual(abs(o.ex_delta), o.ms / 1000, places=6)

    def test_variable_latency_without_margin_never_counts_old_frames(self):
        # La cámara entrega contenido atrasado 120 ms pero la configuración no
        # lo cubre: los fotogramas atrasados pueden mostrar efecto parcial; el
        # Runner nunca usa uno recibido antes del umbral temporal.
        w = self.world(latency=0.12)
        m = SpyMotion(world=w)
        d = AlignDecide()
        self.run_to_end(self.runner(world=w, motion=m, decide=d))
        for o in d.outcomes():
            self.assertGreaterEqual(o.observed.received_at, o.ack_at + o.ms / 1000)

    def test_stale_percepts_are_never_used(self):
        w = FakeWorld()
        w.stale_offset = 5.0  # todos los fotogramas llegan "viejos", también el primero
        w.start()
        self.worlds.append(w)
        m = SpyMotion(world=w)
        d = AlignDecide()
        cfg = autonomy_cfg("simulacion", limits={"max_lost_frames": 2, "max_percept_age_s": 0.1})
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d, cfg=cfg))
        self.assertEqual(r.finish_reason, "percepcion_perdida")
        self.assertEqual(d.calls, [])
        self.assertEqual(m.calls, [])

    def test_frozen_video_aborts(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()

        def freeze_then_move(percept, outcome, now):
            w.frozen = True
            return move()

        d.decisions = [freeze_then_move]
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "video_congelado")
        self.assertEqual(len(m.drives()), 1)
        self.assertEqual(len(d.calls), 1)  # no hubo otra decisión tras el aborto

    def test_missing_content_digest_is_invalid_frame(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()
        original = w._publish

        def no_digest():
            original()
            with w.lock:
                p = w.percept
                ident = p.identity.__class__(p.identity.generation, p.identity.frame_id,
                                             p.identity.vision_revision, p.identity.received_at,
                                             p.identity.provenance, None)
                w.percept = p.__class__(ident, p.targets, p.markers, p.perception_ms)

        def strip_then_move(percept, outcome, now):
            w._publish = no_digest
            return move()

        d.decisions = [strip_then_move]
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "frame_invalido")
        self.assertEqual(len(m.drives()), 1)

    def test_generation_and_revision_change_abort_and_never_resume(self):
        for attribute, value, reason in (
            ("generation", "g2", "cambio_de_generacion"),
            ("revision", 1, "cambio_de_revision_visual"),
        ):
            w = self.world()
            m = SpyMotion(world=w)
            d = AlignDecide()

            def change_then_move(percept, outcome, now, attribute=attribute, value=value):
                setattr(w, attribute, value)
                return move()

            d.decisions = [change_then_move]
            r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
            self.assertEqual(r.finish_reason, reason)
            calls = len(m.calls)
            # I6: aunque vuelva la generación original, no se reanuda.
            setattr(w, attribute, "g1" if attribute == "generation" else 0)
            time.sleep(0.2)
            self.assertEqual(len(m.calls), calls)
            self.assertTrue(r.terminal)

    def test_target_lost_after_pulse(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()

        def hide_then_move(percept, outcome, now):
            w.target_visible = False
            return move()

        d.decisions = [hide_then_move, abort("objetivo_perdido")]
        self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(d.outcomes()[0].status, "objetivo_perdido")
        self.assertEqual(d.outcomes()[0].evidence, "visual")
        self.assertIsNone(d.outcomes()[0].ex_delta)

    def test_ack_without_displacement_is_no_effect_and_repeats_abort(self):
        w = self.world()
        w.effect_scale = 0.0  # el firmware acepta pero nada se mueve
        m = SpyMotion(world=w)
        d = AlignDecide()
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual([o.status for o in d.outcomes()], ["sin_efecto"])
        self.assertEqual(r.finish_reason, "sin_efecto_repetido")
        self.assertEqual(len(m.drives()), 2)  # max_no_effect = 2

    def test_overshoot_is_reported(self):
        w = self.world(ex=0.05)
        m = SpyMotion(world=w)
        d = AlignDecide(decisions=[move(), done()], tol=0.0)
        f = ProportionalFuzzy(override=[FuzzyOutput("mover", MotionRequest("girar_derecha", 200), TRACE)])
        self.run_to_end(self.runner(world=w, motion=m, decide=d, fuzzy=f))
        self.assertEqual(d.outcomes()[0].status, "sobrepaso")

    def test_no_observation_means_timeout_and_abort(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()

        def pause_then_move(percept, outcome, now):
            w.paused = True
            return move()

        d.decisions = [pause_then_move]
        with patch.object(autonomy, "OBSERVATION_TIMEOUT_S", 0.3):
            r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "sin_retroalimentacion_visual_valida")
        self.assertEqual(len(m.drives()), 1)


class RejectionTests(RunnerTestCase):
    def test_rejected_order_is_never_resent_and_two_abort(self):
        w = self.world()
        m = SpyMotion(world=w, script=["busy", "busy"])
        d = AlignDecide()
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "rechazos_consecutivos")
        self.assertEqual(len(m.drives()), 2)
        first = d.outcomes()[0]
        self.assertFalse(first.accepted)
        self.assertEqual(first.status, "rechazada")
        self.assertEqual(first.evidence, "ninguna")
        self.assertIn("motivo:actuators_busy", first.notes)
        # Entre ambas órdenes la heurística recibió el rechazo (I2).
        t_second = m.drives()[1][0]
        self.assertIs(d.calls[1][1], first)
        self.assertLessEqual(d.calls[1][2], t_second)  # resolución del reloj en Windows

    def test_single_rejection_then_success_resets_counter(self):
        w = self.world()
        m = SpyMotion(world=w, script=["busy", "ok", "busy", "ok"])
        r = self.run_to_end(self.runner(world=w, motion=m))
        self.assertIs(r.state, RunnerState.COMPLETADO)

    def test_permission_error_aborts_immediately(self):
        w = self.world()
        m = SpyMotion(world=w, script=["perm"])
        r = self.run_to_end(self.runner(world=w, motion=m))
        self.assertEqual(r.finish_reason, "orden_rechazada_por_seguridad")
        self.assertEqual(len(m.drives()), 1)

    def test_future_that_never_completes_times_out_and_aborts(self):
        w = self.world()
        m = SpyMotion(world=w, script=["never"])
        d = AlignDecide()
        with patch.object(autonomy, "ACK_TIMEOUT_S", 0.2):
            r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "orden_timeout")
        self.assertTrue(m.pending[0].cancelled())
        self.assertEqual(len(m.drives()), 1)
        self.assertEqual(len(m.stops), 1)

    def test_session_loss_during_wait_stops_without_more_orders(self):
        w = self.world()
        m = SpyMotion(world=w)
        session = {"ok": True}
        d = AlignDecide()

        def lose_then_move(percept, outcome, now):
            threading.Timer(0.05, lambda: session.update(ok=False)).start()
            return move()

        d.decisions = [lose_then_move]
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d, session=session))
        self.assertEqual(r.finish_reason, "sesion_perdida_o_stop")
        self.assertEqual(len(m.drives()), 1)

    def test_gate_blocked_before_pulse_aborts_without_sending(self):
        w = self.world()
        m = SpyMotion(world=w)
        gate = lambda facts: GateReport(("stop_pendiente",), False)
        r = self.run_to_end(self.runner(world=w, motion=m, gate=gate))
        self.assertEqual(r.finish_reason, "compuertas_bloqueadas:stop_pendiente")
        self.assertEqual(m.calls, [])

    def test_cancel_during_wait_terminates_quickly(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide(decisions=[wait()] * 10000)
        r = self.runner(world=w, motion=m, decide=d)
        r.start()
        time.sleep(0.1)
        t0 = time.monotonic()
        r.cancel("prueba")
        r.join(1)
        self.assertFalse(r.alive)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertIs(r.state, RunnerState.CANCELADO)
        self.assertEqual(m.calls, [])

    def test_cancel_during_ack_is_cancelled_not_aborted(self):
        w = self.world()
        m = SpyMotion(world=w, script=["never"])
        r = self.runner(world=w, motion=m)
        r.start()
        wait_until(lambda: m.calls)
        r.cancel("operador")
        r.join(1)
        self.assertIs(r.state, RunnerState.CANCELADO)
        self.assertEqual(len(m.stops), 1)  # detiene su propia sesión
        self.assertTrue(m.pending[0].cancelled())

    def test_terminal_state_is_published_after_own_stop(self):
        w = self.world()
        m = SpyMotion(world=w)
        seen = []
        holder = {}
        m.stop = lambda reason: seen.append(holder["runner"].terminal)
        r = self.runner(world=w, motion=m, decide=AlignDecide(decisions=[abort()]))
        holder["runner"] = r
        r.start()
        r.join(2)
        self.assertEqual(seen, [False])
        self.assertTrue(r.terminal)

    def test_activity_is_reported_while_waiting(self):
        w = self.world()
        m = SpyMotion(world=w)
        stamps = []
        d = AlignDecide(decisions=[wait()] * 10000)
        r = self.runner(world=w, motion=m, decide=d, activity=lambda: stamps.append(time.monotonic()))
        r.start()
        time.sleep(0.6)
        r.cancel()
        r.join(1)
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        self.assertTrue(gaps)
        self.assertLessEqual(max(gaps), 0.1)


class ServoTests(RunnerTestCase):
    def test_servo_settle_without_position_feedback(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide(decisions=[servo("garra", 60, enable=True), servo("garra", 35),
                                   servo("garra", 45), done()])
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d), timeout=10)
        self.assertIs(r.state, RunnerState.COMPLETADO)
        enable, close, partial = d.outcomes()
        for o in (enable, close, partial):
            self.assertEqual(o.evidence, "solo_tiempo")
            self.assertIsNone(o.observed)
            self.assertIn(NOTE_NO_POSITION, o.notes)
            self.assertIn(NOTE_GRIP_NOT_CONFIRMED, o.notes)  # nunca agarre confirmado
        # Activación: ≥ 800 ms. Primer SERVO sin referencia: peor caso del rango.
        self.assertGreaterEqual(close.submitted_at - enable.ack_at, 0.8)
        self.assertIn(NOTE_WORST_CASE_SETTLE, close.notes)
        worst = 13 * 0.065 + 0.2  # (60-35)/2 → 13 pasos
        self.assertGreaterEqual(partial.submitted_at - close.ack_at, worst)
        # Con referencia aceptada (35°) el asentamiento se calcula: 5 pasos.
        self.assertNotIn(NOTE_WORST_CASE_SETTLE, partial.notes)
        calls = [c[1:] for c in m.calls]
        self.assertEqual(calls, [("enable", ("garra",)), ("servo", ("garra", 35)),
                                 ("servo", ("garra", 45))])

    def test_servo_out_of_calibrated_range_aborts_without_sending(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide(decisions=[servo("garra", 20)])  # válido en contrato, no en config
        r = self.run_to_end(self.runner(world=w, motion=m, decide=d))
        self.assertEqual(r.finish_reason, "angulo_fuera_de_limites")
        self.assertEqual(m.calls, [])


class ShadowTests(RunnerTestCase):
    def test_shadow_sends_nothing_and_never_stops(self):
        w = self.world()
        d = AlignDecide(decisions=[move(), servo("base", 80), move(), abort("prueba")])
        r = self.run_to_end(self.runner(mode="sombra", world=w, decide=d))
        self.assertIs(r.state, RunnerState.ABORTADO)
        self.assertIn("habria_abortado:heuristica:prueba", r.notes)
        self.assertEqual(d.not_executed, ["sombra_sin_envio"] * 3)
        self.assertIsNone(r._motion)
        self.assertIsInstance(r._observation, ReadOnlyObservation)
        for name in ("submit_drive", "submit_servo", "enable_servo", "stop"):
            self.assertFalse(hasattr(r._observation, name))

    def test_shadow_rejects_motion_port(self):
        from control.autonomy import AutonomyRunner
        from tests.test_autonomy_runner_support import settings
        with self.assertRaises(ValueError):
            AutonomyRunner(settings=settings("sombra"), decide=AlignDecide(),
                           fuzzy=ProportionalFuzzy(), observation=FakeWorld(),
                           pulse_table=None, motion=SpyMotion())


class ProposalTests(RunnerTestCase):
    def proposal_runner(self, world, motion, decide, warnings=("settle_sin_calibrar",)):
        from tests.test_autonomy_runner_support import gate_ok
        return self.runner(mode="propuesta", world=world, motion=motion, decide=decide,
                           gate=gate_ok(warnings))

    def test_nothing_is_sent_without_approval(self):
        w = self.world()
        m = SpyMotion(world=w)
        r = self.proposal_runner(w, m, AlignDecide())
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        time.sleep(0.3)
        self.assertEqual(m.calls, [])
        self.assertIs(r.state, RunnerState.ESPERANDO_APROBACION)

    def test_approval_is_single_use_and_does_not_authorize_next_pulse(self):
        w = self.world(ex=1.0)
        m = SpyMotion(world=w)
        d = AlignDecide()
        r = self.proposal_runner(w, m, d)
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        first = r.proposals.pending()
        self.assertTrue(r.proposals.approve(first.id, 5.0))
        self.assertFalse(r.proposals.approve(first.id, 5.0))  # doble confirmación
        wait_until(lambda: len(m.drives()) == 1)
        wait_until(lambda: r.proposals.pending() is not None and r.proposals.pending().id != first.id)
        time.sleep(0.3)
        self.assertEqual(len(m.drives()), 1)  # el siguiente pulso exige otra aprobación
        self.assertFalse(r.proposals.approve(first.id, 5.0))  # aprobación vieja no sirve
        self.assertEqual(m.drives()[0][2], (first.pattern, first.ms))
        outcome = d.outcomes()[0]
        self.assertIn(UNCALIBRATED_FEEDBACK_NOTE, outcome.notes)

    def test_expired_or_rejected_proposal_is_not_sent(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()
        cfg = autonomy_cfg("propuesta", limits={"approval_ttl_s": 0.5})
        from tests.test_autonomy_runner_support import gate_ok
        r = self.runner(mode="propuesta", world=w, motion=m, decide=d, gate=gate_ok(), cfg=cfg)
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        first = r.proposals.pending()
        wait_until(lambda: "propuesta_caducada" in d.not_executed, timeout=3)
        self.assertFalse(r.proposals.approve(first.id, 0.5))
        wait_until(lambda: r.proposals.pending() is not None)
        self.assertTrue(r.proposals.reject(r.proposals.pending().id))
        wait_until(lambda: "propuesta_rechazada" in d.not_executed)
        self.assertEqual(m.calls, [])

    def test_revalidation_after_approval_blocks_changed_scene(self):
        w = self.world()
        m = SpyMotion(world=w)
        d = AlignDecide()
        r = self.proposal_runner(w, m, d)
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        proposal = r.proposals.pending()
        with w.lock:
            w.ex += 0.3  # la escena cambió mientras el operador miraba
            w.history.append((w.clock(), w.ex, w.size))
        time.sleep(0.1)
        self.assertTrue(r.proposals.approve(proposal.id, 5.0))
        wait_until(lambda: "propuesta_invalidada_por_revalidacion" in d.not_executed)
        self.assertEqual(m.calls, [])

    def test_revalidation_detects_lost_session_after_approval(self):
        w = self.world()
        m = SpyMotion(world=w)
        session = {"ok": True}
        from tests.test_autonomy_runner_support import gate_ok
        r = self.runner(mode="propuesta", world=w, motion=m, gate=gate_ok(), session=session)
        r.start()
        wait_until(lambda: r.proposals.pending() is not None)
        proposal = r.proposals.pending()
        session["ok"] = False  # STOP entre la confirmación y el envío
        r.proposals.approve(proposal.id, 5.0)
        r.join(2)
        self.assertEqual(r.finish_reason, "sesion_perdida_o_stop")
        self.assertEqual(m.calls, [])


class TelemetryTests(RunnerTestCase):
    def test_jsonl_records_without_images_or_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logs" / "ciclos.jsonl"
            w = self.world()
            m = SpyMotion(world=w)
            r = build_runner(world=w, motion=m)
            r._telemetry = JsonlTelemetry(path)
            self.runners.append(r)
            self.run_to_end(r)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 2)
            for line in lines:
                data = json.loads(line)
                self.assertEqual(data["mode"], "simulacion")
                self.assertEqual(data["provenance"], "simulacion")
                self.assertEqual(data["contract_version"], 1)
                self.assertNotIn("api_key", line)
                self.assertNotIn("image", line)
            last = json.loads(lines[-1])
            self.assertEqual(last["stage"], "completado")

    def test_telemetry_failure_never_affects_runner(self):
        w = self.world()
        m = SpyMotion(world=w)

        def broken(record):
            raise OSError("disco lleno")

        r2 = build_runner(world=w, motion=SpyMotion(world=w))
        r2._telemetry = broken
        self.runners.append(r2)
        with self.assertLogs("control.autonomy", level="WARNING"):
            self.run_to_end(r2)
        self.assertIs(r2.state, RunnerState.COMPLETADO)


class ConstructionTests(unittest.TestCase):
    def test_off_mode_cannot_build_runner(self):
        with self.assertRaises(ValueError):
            build_runner(mode="off", world=FakeWorld())

    def test_motion_modes_require_ports(self):
        w = FakeWorld()
        r = build_runner(world=w, motion=SpyMotion())
        with self.assertRaises(ValueError):
            r.__class__(settings=r.settings, decide=AlignDecide(), fuzzy=ProportionalFuzzy(),
                        observation=w, pulse_table=None)

    def test_runner_and_controller_do_not_import_m3_m4(self):
        import ast
        from control import controller
        for module in (autonomy, controller):
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.add(node.module or "")
            self.assertFalse([n for n in names if n == "ai" or n.startswith("ai.")], module)


if __name__ == "__main__":
    unittest.main()
