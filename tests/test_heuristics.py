"""Pruebas de ai/heuristics.py (M4): transiciones, invariantes I1–I8 y pureza.

Datos sintéticos (Percept/ActuationOutcome construidos a mano o al azar con
semilla fija). Nada de hardware, imágenes ni dataset real.
"""

import ast
import copy
import dataclasses
import inspect
from pathlib import Path
import random
import unittest

from ai import heuristics as hz
from ai.heuristics import (
    SIMULATION_EXAMPLES,
    HeuristicMachine,
    HeuristicState,
    default_config,
    initial_state,
    not_executed,
    params_from_config,
    step,
    validate_config,
)
from ai.perception import STATIONS
from app import autonomy_config
from app.contract_adapters import destination_for_shape
from app.contracts import (
    SHAPES,
    TRACK_STATES,
    ActionKind,
    ActuationOutcome,
    BehaviorStage as S,
    Decision,
    MarkerEstimate,
    ModelIdentity,
    ObservationIdentity,
    Percept,
    ServoIntent,
    TargetEstimate,
    TrackShape,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ModelIdentity("v1", "a" * 64, "pp1-0011223344556677")
OTHER_MODEL = ModelIdentity("v2", "b" * 64, "pp1-0011223344556677")
ACTIONS = (ActionKind.MOVE, ActionKind.SERVO, ActionKind.ENABLE_SERVO)


def ident(fid, t, prov="simulacion", gen="g1", rev=0, digest=None):
    return ObservationIdentity(gen, fid, rev, t, prov, digest)


def tshape(idn, tid=1, state="confirmada", label="cubo", model=MODEL, crop=40, sources=None):
    g, r, p = idn.scope
    if state == "sin_modelo":
        return TrackShape(tid, g, r, p, None, "sin_modelo", None, None, 0, 0, 0, ())
    if state == "confirmada":
        lab = label
    elif state == "rechazada":
        lab = "no_objetivo"
    else:
        lab = None
    src = (idn,) if sources is None else sources
    agree = len(src) if state in ("confirmada", "rechazada") else 0
    return TrackShape(tid, g, r, p, model, state, lab, None, agree, len(src), crop, src)


def tgt(idn, tid=1, ex=0.0, size=0.1, roi=False, frames=5, state="confirmada", label="cubo",
        color="rojo", box=(150, 100, 30, 30), crop=40, shape=None):
    return TargetEstimate(tid, color, box, ex, size, min(1.0, 0.4 + size), roi, frames,
                          shape or tshape(idn, tid, state, label, crop=crop))


def mk(mid, ex=0.0, size=0.2, station="auto", valid=True):
    return MarkerEstimate(mid, STATIONS.get(mid) if station == "auto" else station, ex, size,
                          valid)


def pct(idn, targets=(), markers=()):
    return Percept(idn, tuple(targets), tuple(markers), 1.0)


def drive_outcome(decision, at, status="ok", pattern=None, ms=None, accepted=True):
    pattern = pattern or decision.caps.allowed_patterns[0]
    ms = ms or decision.caps.max_ms
    return ActuationOutcome("drive", accepted, status, "solo_tiempo", pattern, ms, None, at,
                            at + 0.01, None, None, None, ())


def servo_outcome(decision, at, status="ok", accepted=True):
    kind = "enable" if decision.kind is ActionKind.ENABLE_SERVO else "servo"
    return ActuationOutcome(kind, accepted, status, "solo_tiempo", None, None, decision.servo,
                            at, at + 0.01, None, None, None, ())


def auto_outcome(decision, at):
    if decision.kind is ActionKind.MOVE:
        return drive_outcome(decision, at)
    return servo_outcome(decision, at)


def sim_config(**heuristic):
    c = autonomy_config.defaults()
    c["heuristic"] = heuristic
    return c


class Harness:
    """Alimenta la máquina con fotogramas nuevos y resultados ``ok`` automáticos."""

    def __init__(self, config=None, prov="simulacion", model=None):
        self.params = params_from_config(config, model)
        self.state = initial_state()
        self.t, self.fid, self.prov, self.gen = 100.0, 0, prov, "g1"
        self.decision = None
        self.history = []

    def frame(self, dt=0.2, **kw):
        self.t += dt
        self.fid += 1
        return ident(self.fid, self.t, kw.pop("prov", self.prov), kw.pop("gen", self.gen), **kw)

    def tick(self, build, outcome="auto", dt=0.2):
        idn = self.frame(dt)
        targets, markers = build(idn)
        now = self.t + 0.05
        if outcome == "auto":
            d = self.decision
            outcome = auto_outcome(d, self.t - dt + 0.06) if d is not None and d.kind in ACTIONS \
                else None
        self.state, self.decision = step(self.state, pct(idn, targets, markers), outcome, now,
                                         self.params)
        self.history.append(self.decision)
        return self.decision


def happy_scene(h, label="cubo", color="rojo"):
    """Escena guionizada por etapa para recorrer todo el ciclo."""

    def build(idn):
        stage = h.state.stage
        sh = lambda tid=1: tshape(idn, tid, "confirmada", label)  # noqa: E731
        moves = sum(1 for d in h.history if d.kind is ActionKind.MOVE and d.stage is stage)
        if stage in (S.INACTIVO, S.BUSCAR, S.RECONOCER):
            return [tgt(idn, ex=0.4, size=0.1, color=color, shape=sh())], [mk(0), mk(1), mk(2)]
        if stage is S.ALINEAR:
            ex = 0.4 if moves == 0 else 0.05
            return [tgt(idn, ex=ex, size=0.1, color=color, shape=sh())], []
        if stage is S.APROXIMAR:
            size = (0.1, 0.2, 0.32)[min(moves, 2)]
            return [tgt(idn, ex=0.05, size=size, roi=size > 0.3, color=color, shape=sh())], []
        if stage is S.RECOGER:
            return [tgt(idn, ex=0.05, size=0.32, roi=True, color=color, shape=sh())], []
        held = [tgt(idn, ex=0.0, size=0.35, roi=True, color=color, shape=sh())]
        markers = [mk(m, ex=0.1, size=0.5) for m in range(3) if m != hz_marker(label)]
        if stage is S.TRANSPORTAR:
            size = 0.2 if moves == 0 else 0.45
            return held, markers + [mk(hz_marker(label), ex=0.05, size=size)]
        if stage is S.DEPOSITAR:
            return held, [mk(hz_marker(label), ex=0.0, size=0.45)]
        # VERIFICAR en el sitio, sin moverse: la figura sigue delante (en la ROI).
        obj = tgt(idn, ex=0.02, size=0.25, roi=True, color=color, shape=sh())
        return [obj], [mk(hz_marker(label), ex=0.0, size=0.4)]

    return build


def hz_marker(label):
    return next(i for i, name in STATIONS.items() if name == destination_for_shape(label))


class TransitionTest(unittest.TestCase):
    def test_full_cycle_each_shape(self):
        for label in SHAPES:
            with self.subTest(label=label):
                h = Harness()
                build = happy_scene(h, label)
                for _ in range(80):
                    d = h.tick(build)
                    if d.kind in (ActionKind.DONE, ActionKind.ABORT):
                        break
                self.assertIs(d.kind, ActionKind.DONE, h.history[-1].reason)
                # BUSCAR y RECONOCER se encadenan sin actuar en el primer paso (la figura
                # ya está confirmada); el resto emite al menos una Decision propia.
                stages = [d.stage for d in h.history]
                for stage in (S.ALINEAR, S.APROXIMAR, S.RECOGER,
                              S.TRANSPORTAR, S.DEPOSITAR, S.VERIFICAR, S.COMPLETADO):
                    self.assertIn(stage, stages)
                kinds = [(d.stage, d.kind, d.profile) for d in h.history if d.kind in ACTIONS]
                self.assertIn((S.ALINEAR, ActionKind.MOVE, "alineacion"), kinds)
                self.assertIn((S.APROXIMAR, ActionKind.MOVE, "aproximacion"), kinds)
                self.assertIn((S.APROXIMAR, ActionKind.MOVE, "final"), kinds)
                servos = [d for d in h.history if d.kind in (ActionKind.SERVO,
                                                             ActionKind.ENABLE_SERVO)]
                self.assertEqual([(d.kind, d.servo.degrees) for d in servos[:3]], [
                    (ActionKind.ENABLE_SERVO, 60), (ActionKind.SERVO, 60), (ActionKind.SERVO, 38)])
                self.assertTrue(all("[ejemplo_simulacion]" in d.reason for d in servos))
                markers = {d.marker_id for d in h.history if d.stage is S.TRANSPORTAR
                           and d.kind is ActionKind.MOVE}
                self.assertEqual(markers, {hz_marker(label)})
                # DEPOSITAR y VERIFICAR no ordenan ningún movimiento (verificación en el sitio).
                self.assertFalse([d for d in h.history if d.kind is ActionKind.MOVE
                                  and d.stage in (S.DEPOSITAR, S.VERIFICAR)])
                self.assertIn("no física", h.history[-1].reason)
                self.assertIn("sin movimiento", h.history[-1].reason)
                # Etapa terminal: sigue DONE.
                self.assertIs(h.tick(build).kind, ActionKind.DONE)

    def test_buscar_waits_then_aborts(self):
        h = Harness(sim_config(search_timeout_s=1.0))
        d = h.tick(lambda idn: ([], []))
        self.assertEqual((d.stage, d.kind), (S.BUSCAR, ActionKind.WAIT))
        self.assertTrue(d.reason.startswith("sin_candidatos"))
        for _ in range(10):
            d = h.tick(lambda idn: ([], []))
        self.assertEqual(d.abort_reason.split(":")[0], "busqueda_agotada")

    def test_unconfirmed_tracks_are_not_candidates(self):
        h = Harness()
        d = h.tick(lambda idn: ([tgt(idn, frames=0)], []))
        self.assertTrue(d.reason.startswith("sin_candidatos"))

    def test_reconocer_requires_confirmed_frames(self):
        h = Harness()
        d = h.tick(lambda idn: ([tgt(idn, frames=1, ex=0.5)], []))
        self.assertTrue(d.reason.startswith("confirmando_candidato"))
        d = h.tick(lambda idn: ([tgt(idn, frames=3, ex=0.5)], []))
        self.assertEqual((d.stage, d.kind, d.profile), (S.ALINEAR, ActionKind.MOVE, "alineacion"))
        self.assertEqual(d.track_id, 1)
        self.assertIsNone(d.servo)

    def test_selection_prefers_larger_then_centered(self):
        h = Harness()
        d = h.tick(lambda idn: ([tgt(idn, 1, ex=0.5, size=0.1), tgt(idn, 2, ex=0.6, size=0.2)],
                                []))
        self.assertEqual(h.state.target_track, 2)
        self.assertEqual(d.track_id, 2)

    def test_rejected_goes_to_blacklist(self):
        h = Harness()
        h.tick(lambda idn: ([tgt(idn, 1, state="pendiente", size=0.3)], []))
        self.assertIs(h.state.stage, S.RECONOCER)
        d = h.tick(lambda idn: ([tgt(idn, 1, state="rechazada", size=0.3),
                                 tgt(idn, 2, ex=0.5, size=0.1)], []))
        self.assertIn(1, h.state.blacklist)
        self.assertEqual(h.state.target_track, 2)
        self.assertEqual(d.track_id, 2)

    def test_lost_target_returns_to_search(self):
        h = Harness(sim_config(max_target_losses=1))
        h.tick(lambda idn: ([tgt(idn, ex=0.5)], []))
        self.assertIs(h.state.stage, S.ALINEAR)
        for i in range(h.params.max_lost_frames):
            d = h.tick(lambda idn: ([], []), outcome=None if i else "auto")
            self.assertTrue(d.reason.startswith("objetivo_no_visible"), d.reason)
        d = h.tick(lambda idn: ([], []))
        self.assertIs(h.state.stage, S.BUSCAR)
        self.assertEqual(h.state.losses, 1)

    def test_label_change_aborts(self):
        h = Harness()
        h.tick(lambda idn: ([tgt(idn, ex=0.5, label="cubo")], []))
        d = h.tick(lambda idn: ([tgt(idn, ex=0.5, label="cilindro")], []))
        self.assertEqual(d.kind, ActionKind.ABORT)
        self.assertTrue(d.abort_reason.startswith("forma_inconsistente"))

    def test_realign_from_approach(self):
        h = Harness()
        h.tick(lambda idn: ([tgt(idn, ex=0.0)], []))
        self.assertIs(h.state.stage, S.APROXIMAR)
        d = h.tick(lambda idn: ([tgt(idn, ex=0.9)], []))
        self.assertEqual((d.stage, d.profile), (S.ALINEAR, "alineacion"))
        self.assertEqual(h.state.realigns, 1)


def recoger_state(idn, label="cubo", **kw):
    base = dict(stage=S.RECOGER, cycle_started_at=idn.received_at - 1,
                stage_started_at=idn.received_at - 0.5, last_now=idn.received_at - 0.1,
                scope=idn.scope, target_track=1, target_label=label, target_model=MODEL,
                actions=3, last_action_at=idn.received_at - 0.3)
    base.update(kw)
    return HeuristicState(**base)


class GripMatrixTest(unittest.TestCase):
    """RECOGER imposible sin consenso válido: se quita una condición cada vez."""

    def setUp(self):
        self.params = params_from_config(None)
        self.idn = ident(10, 200.0)

    def decide(self, targets, state=None, params=None, now=200.05):
        state = state or recoger_state(self.idn)
        return step(state, pct(self.idn, targets), None, now, params or self.params)

    def test_all_conditions_met(self):
        _, d = self.decide([tgt(self.idn, ex=0.05, size=0.32, roi=True)])
        self.assertIs(d.kind, ActionKind.ENABLE_SERVO)
        self.assertEqual(d.servo, ServoIntent("garra", SIMULATION_EXAMPLES["grip_plan"]["abrir"]))

    def test_each_missing_condition_blocks(self):
        idn = self.idn
        good = dict(ex=0.05, size=0.32, roi=True)
        old = ident(1, 190.0)
        cases = {
            "sin_roi": [tgt(idn, ex=0.05, size=0.32, roi=False)],
            "desalineado": [tgt(idn, ex=0.3, size=0.32, roi=True)],
            "otro_track": [tgt(idn, tid=2, **good)],
            "sin_objetivo": [],
            "etiqueta_distinta": [tgt(idn, label="cilindro", **good)],
            "obsoleta": [tgt(idn, shape=TrackShape(1, "g1", 0, "simulacion", MODEL, "confirmada",
                                                   "cubo", None, 1, 1, 40, (old,)), **good)],
            "otro_modelo": [tgt(idn, shape=tshape(idn, model=OTHER_MODEL), **good)],
            "sin_fuentes_sin_modelo": [tgt(idn, state="sin_modelo", **good)],
        }
        for state in TRACK_STATES:
            if state not in ("confirmada", "sin_modelo"):
                cases[f"estado_{state}"] = [tgt(idn, state=state, **good)]
        for name, targets in cases.items():
            with self.subTest(name):
                _, d = self.decide(targets)
                self.assertNotIn(d.kind, ACTIONS, d.reason)

    def test_expected_model_mismatch_blocks(self):
        params = params_from_config(None, OTHER_MODEL)
        _, d = self.decide([tgt(self.idn, ex=0.05, size=0.32, roi=True)], params=params)
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertIn("modelo_distinto", d.reason)

    def test_recognition_approach_flag_does_not_matter(self):
        # Aunque haya habido acercamiento de reconocimiento, sin consenso no se recoge.
        state = recoger_state(self.idn, approach_pulses=4, approach_ms=480)
        _, d = self.decide([tgt(self.idn, state="pendiente", ex=0.0, size=0.32, roi=True)],
                           state=state)
        self.assertIs(d.kind, ActionKind.WAIT)


class RecognitionApproachTest(unittest.TestCase):
    def cfg(self, min_crop=30, **heuristic):
        c = sim_config(**heuristic)
        c["classifier"]["min_crop_px"] = min_crop
        return c

    def test_only_in_simulation_with_small_crop(self):
        h = Harness(self.cfg())
        d = h.tick(lambda idn: ([tgt(idn, state="insuficiente", crop=20)], []))
        self.assertEqual((d.stage, d.kind, d.profile), (S.RECONOCER, ActionKind.MOVE,
                                                         "reconocimiento"))
        self.assertEqual(d.caps.allowed_patterns, ("adelante",))
        self.assertLessEqual(d.caps.max_ms, 120)
        for prov in ("camara_real", "fixture_prueba"):
            h = Harness(self.cfg(), prov=prov)
            d = h.tick(lambda idn: ([tgt(idn, state="insuficiente", crop=20)], []))
            self.assertIs(d.kind, ActionKind.WAIT, prov)
            self.assertIn("cámara real", d.reason)
        h = Harness(self.cfg(min_crop=None))
        d = h.tick(lambda idn: ([tgt(idn, state="pendiente", crop=20)], []))
        self.assertIs(d.kind, ActionKind.WAIT)
        h = Harness(self.cfg())
        d = h.tick(lambda idn: ([tgt(idn, state="pendiente", crop=30)], []))
        self.assertIs(d.kind, ActionKind.WAIT)
        h = Harness(self.cfg())
        d = h.tick(lambda idn: ([tgt(idn, state="sin_modelo", crop=20)], []))
        self.assertIn("pendiente_de_clasificacion", d.reason)

    def test_crop_from_box_when_shape_has_none(self):
        h = Harness(self.cfg())
        d = h.tick(lambda idn: ([tgt(idn, state="pendiente", crop=0, box=(0, 0, 25, 12))], []))
        self.assertIs(d.kind, ActionKind.MOVE)

    def test_budget_and_abandon(self):
        for policy, expected in (("abortar", S.ABORTADO), ("lista_negra", S.BUSCAR)):
            with self.subTest(policy):
                h = Harness(self.cfg(on_recognition_exhausted=policy,
                                     recognition_approach={"max_pulses": 3}))
                moves = 0
                for _ in range(10):
                    d = h.tick(lambda idn: ([tgt(idn, state="insuficiente", crop=20)], []))
                    moves += d.kind is ActionKind.MOVE
                    if h.state.stage is not S.RECONOCER:
                        break
                self.assertEqual(moves, 3)
                self.assertIs(h.state.stage, expected)
                if policy == "lista_negra":
                    self.assertIn(1, h.state.blacklist)
                    d = h.tick(lambda idn: ([tgt(idn, state="insuficiente", crop=20)], []))
                    self.assertTrue(d.reason.startswith("sin_candidatos"))
                else:
                    self.assertIn("(I4)", d.abort_reason)

    def test_ms_budget(self):
        h = Harness(self.cfg(recognition_approach={"max_ms_total": 200, "max_pulses": 10}))
        caps = []
        for _ in range(6):
            d = h.tick(lambda idn: ([tgt(idn, state="insuficiente", crop=20)], []))
            if d.kind is ActionKind.MOVE:
                caps.append(d.caps.max_ms)
        self.assertLessEqual(sum(caps), 200)
        self.assertIs(h.state.stage, S.ABORTADO)

    def test_cancellations(self):
        h = Harness(self.cfg())
        d = h.tick(lambda idn: ([tgt(idn, 1, state="insuficiente", crop=20, size=0.1),
                                 tgt(idn, 2, state="insuficiente", crop=20, size=0.095)], []))
        self.assertIn("ambiguedad", d.reason)
        h = Harness(self.cfg(uncertain_stable_frames=3))
        for _ in range(3):
            d = h.tick(lambda idn: ([tgt(idn, state="incierta", crop=20)], []))
        self.assertIs(h.state.stage, S.ABORTADO)
        self.assertIn("incierta_estable", d.abort_reason)
        # Percepción obsoleta: espera, no mueve.
        h = Harness(self.cfg())
        idn = h.frame()
        state, d = step(h.state, pct(idn, [tgt(idn, state="insuficiente", crop=20)]), None,
                        idn.received_at + 5.0, h.params)
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertIn("obsoleta", d.reason)

    def test_approach_never_authorizes_grip(self):
        h = Harness(self.cfg(recognition_approach={"max_pulses": 4}))
        for _ in range(8):
            d = h.tick(lambda idn: ([tgt(idn, state="pendiente", crop=20, size=0.35, roi=True)],
                                    []))
            self.assertNotIn(d.kind, (ActionKind.SERVO, ActionKind.ENABLE_SERVO))
            self.assertNotIn(h.state.stage, (S.RECOGER, S.ALINEAR, S.APROXIMAR))


class RealCameraWaitTest(unittest.TestCase):
    """Con cámara real, lo no calibrado da WAIT explícito, nunca valores de ejemplo."""

    def run_until(self, h, build, stage, n=20):
        for _ in range(n):
            d = h.tick(build)
            if h.state.stage is stage:
                return d
        return d

    def test_uncalibrated_geometry(self):
        for prov in ("camara_real", "fixture_prueba"):
            h = Harness(prov=prov)
            d = self.run_until(h, lambda idn: ([tgt(idn, ex=0.0)], []), S.APROXIMAR)
            self.assertIs(d.kind, ActionKind.WAIT)
            self.assertTrue(d.reason.startswith("geometria_de_agarre_sin_calibrar"))
        cfg = autonomy_config.defaults()
        cfg["grip"].update(size_norm_far=0.16, size_norm_grip=0.3)  # sin calibrated
        h = Harness(cfg, prov="camara_real")
        d = self.run_until(h, lambda idn: ([tgt(idn, ex=0.0)], []), S.APROXIMAR)
        self.assertTrue(d.reason.startswith("geometria_de_agarre_sin_calibrar"))

    def test_uncalibrated_plans_and_deposit(self):
        idn = ident(10, 200.0, prov="camara_real")
        params = params_from_config(None)
        _, d = step(recoger_state(idn), pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]),
                    None, 200.05, params)
        self.assertTrue(d.reason.startswith("plan_de_garra_sin_calibrar"))
        base = dict(target_marker=0)
        st = dataclasses.replace(recoger_state(idn, **base), stage=S.TRANSPORTAR)
        held = [tgt(idn, ex=0.0, size=0.35, roi=True)]
        _, d = step(st, pct(idn, held, [mk(0, size=0.5)]), None, 200.05, params)
        self.assertTrue(d.reason.startswith("rango_de_deposito_sin_calibrar"))
        st = dataclasses.replace(st, stage=S.DEPOSITAR)
        _, d = step(st, pct(idn, held, [mk(0, size=0.5)]), None, 200.05, params)
        self.assertTrue(d.reason.startswith("plan_de_deposito_sin_calibrar"))
        for decision in (d,):
            self.assertNotIn("ejemplo", decision.reason)

    def test_calibrated_values_are_used_with_real_camera(self):
        cfg = autonomy_config.defaults()
        cfg["grip"].update(x_target=0.5, size_norm_far=0.16, size_norm_grip=0.3, calibrated=True)
        cfg["heuristic"] = {"grip_plan": {"abrir": 58, "cerrar": 40}}
        idn = ident(10, 200.0, prov="camara_real")
        _, d = step(recoger_state(idn), pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]),
                    None, 200.05, params_from_config(cfg))
        self.assertEqual((d.kind, d.servo.degrees), (ActionKind.ENABLE_SERVO, 58))
        self.assertNotIn("ejemplo", d.reason)


class OutcomeTableTest(unittest.TestCase):
    def aligned(self, config=None):
        h = Harness(config)
        d = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []))
        self.assertEqual(d.profile, "alineacion")
        return h, d

    def test_statuses(self):
        for status in ("rechazada", "video_congelado", "timeout", "cancelada"):
            with self.subTest(status):
                h, d = self.aligned()
                accepted = status not in ("rechazada", "timeout", "cancelada")
                out = drive_outcome(d, h.t + 0.06, status, accepted=accepted)
                d2 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=out)
                self.assertIs(d2.kind, ActionKind.ABORT)
        h, d = self.aligned()
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []),
                    outcome=drive_outcome(d, h.t + 0.06, "sobrepaso"))
        self.assertIn("atras", d2.caps.allowed_patterns)
        h, d = self.aligned()
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []),
                    outcome=drive_outcome(d, h.t + 0.06, "objetivo_perdido"))
        # BUSCAR → RECONOCER → ALINEAR encadenados: reelige el track visible y confirmado.
        self.assertEqual((h.state.stage, h.state.losses, d2.profile), (S.ALINEAR, 1, "alineacion"))

    def test_no_effect_and_invalid_frame_limits(self):
        for status, key in (("sin_efecto", "max_no_effect"), ("frame_invalido",
                                                                "max_invalid_frames")):
            with self.subTest(status):
                h, d = self.aligned(sim_config(**{key: 2}))
                for i in range(3):
                    d = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []),
                               outcome=drive_outcome(d, h.t + 0.06, status))
                    if i < 2:
                        self.assertIs(d.kind, ActionKind.MOVE)
                self.assertIs(d.kind, ActionKind.ABORT)

    def test_inconsistent_outcomes_abort(self):
        h, d = self.aligned()
        bad = drive_outcome(d, h.t + 0.06, pattern="adelante")  # no permitido en alineación
        self.assertIs(h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=bad).kind,
                      ActionKind.ABORT)
        h, d = self.aligned()
        wrong_kind = ActuationOutcome("servo", True, "ok", "solo_tiempo", None, None,
                                      ServoIntent("garra", 40), h.t + 0.06, None, None, None,
                                      None, ())
        self.assertIs(h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=wrong_kind).kind,
                      ActionKind.ABORT)
        h = Harness()
        stray = ActuationOutcome("drive", True, "ok", "solo_tiempo", "adelante", 100, None,
                                 50.0, None, None, None, None, ())
        self.assertIs(h.tick(lambda idn: ([], []), outcome=stray).kind, ActionKind.ABORT)

    def test_duplicate_and_stale_outcomes_are_ignored(self):
        h, d = self.aligned()
        out = drive_outcome(d, h.t + 0.06)
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=out)
        self.assertIs(d2.kind, ActionKind.MOVE)
        # El Runner repite el mismo resultado: no cuenta como resultado del nuevo MOVE,
        # y como llega un fotograma nuevo se interpreta como "difusa sin movimiento".
        d3 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=out)
        self.assertEqual(h.state.no_motion, 1)
        self.assertIs(d3.kind, ActionKind.MOVE)

    def test_servo_requires_outcome(self):
        idn = ident(10, 200.0)
        params = params_from_config(None)
        state, d = step(recoger_state(idn), pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]),
                        None, 200.05, params)
        self.assertIs(d.kind, ActionKind.ENABLE_SERVO)
        for i in range(1, 5):
            idn = ident(10 + i, 200.0 + i)
            state, d = step(state, pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]), None,
                            200.05 + i, params)
            self.assertIs(d.kind, ActionKind.WAIT)
            self.assertTrue(d.reason.startswith("esperando_resultado"))
        idn = ident(30, 211.0)
        state, d = step(state, pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]), None, 211.0,
                        params)
        self.assertEqual(d.abort_reason.split(":")[0], "sin_resultado_de_actuacion")

    def test_servo_failure_aborts(self):
        idn = ident(10, 200.0)
        params = params_from_config(None)
        state, d = step(recoger_state(idn), pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]),
                        None, 200.05, params)
        idn2 = ident(11, 200.3)
        state, d2 = step(state, pct(idn2, [tgt(idn2, ex=0.0, size=0.32, roi=True)]),
                         servo_outcome(d, 200.1, "timeout", accepted=False), 200.35, params)
        self.assertIs(d2.kind, ActionKind.ABORT)

    def test_drive_release_is_bounded(self):
        h, d = self.aligned(sim_config(max_no_motion=2))
        for _ in range(2):
            d = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=None)
            self.assertIs(d.kind, ActionKind.MOVE)
        d = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []), outcome=None)
        self.assertEqual(d.abort_reason.split(":")[0], "difusa_sin_movimiento_repetido")

    def test_no_motion_widens_alignment_band(self):
        h, d = self.aligned()
        d = h.tick(lambda idn: ([tgt(idn, ex=0.25)], []), outcome=None)
        self.assertIs(h.state.stage, S.APROXIMAR)

    def test_same_frame_without_outcome_waits(self):
        h, d = self.aligned()
        idn = ident(h.fid, h.t)  # el mismo fotograma de la decisión anterior
        state, d2 = step(h.state, pct(idn, [tgt(idn, ex=0.5)]), None, h.t + 0.1, h.params)
        self.assertIs(d2.kind, ActionKind.WAIT)
        self.assertTrue(d2.reason.startswith("esperando_resultado"))


class TerminalAndScopeTest(unittest.TestCase):
    def test_abort_is_terminal_until_reset(self):
        machine = HeuristicMachine(sim_config(search_timeout_s=0.5))
        idn = ident(1, 100.0)
        machine(pct(idn), None, 100.0)
        d = machine(pct(ident(2, 101.0)), None, 101.0)
        self.assertIs(d.kind, ActionKind.ABORT)
        rng = random.Random(3)
        for i in range(60):
            idn = ident(3 + i, 102.0 + i)
            targets = [tgt(idn, ex=rng.uniform(-1, 1), size=0.32, roi=True)]
            d2 = machine(pct(idn, targets, [mk(0, size=0.5)]), None, 102.0 + i)
            self.assertIs(d2.kind, ActionKind.ABORT)
            self.assertEqual(d2.abort_reason, d.abort_reason)
            self.assertIs(machine.stage, S.ABORTADO)
        machine.reset()
        self.assertIs(machine.stage, S.INACTIVO)
        d3 = machine(pct(ident(100, 200.0)), None, 200.0)
        self.assertEqual((d3.stage, d3.kind), (S.BUSCAR, ActionKind.WAIT))

    def test_generation_change(self):
        # Antes de actuar ⇒ PAUSADO (terminal); después ⇒ ABORT. Jamás continuar.
        h = Harness()
        h.tick(lambda idn: ([], []))
        h.gen = "g2"
        d = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []))
        self.assertIs(h.state.stage, S.PAUSADO)
        # PAUSADO emite ABORT explícito para que el Runner termine de inmediato.
        self.assertIs(d.kind, ActionKind.ABORT)
        self.assertIs(d.stage, S.PAUSADO)
        self.assertTrue(d.abort_reason.startswith("pausa_por_cambio_de_ambito: "
                                                  "cambio_de_generacion"))
        h.gen = "g1"
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.5)], []))
        self.assertIs(h.state.stage, S.PAUSADO)
        self.assertEqual((d2.kind, d2.abort_reason), (ActionKind.ABORT, d.abort_reason))
        for change in ({"gen": "g2"}, {"rev": 1}, {"prov": "fixture_prueba"}):
            with self.subTest(change):
                h = Harness()
                h.tick(lambda idn: ([tgt(idn, ex=0.5)], []))
                self.assertIs(h.decision.kind, ActionKind.MOVE)

                def build(idn, change=change):
                    return [tgt(idn, ex=0.5)], []

                idn = ident(h.fid + 1, h.t + 0.2, prov=change.get("prov", "simulacion"),
                            gen=change.get("gen", "g1"), rev=change.get("rev", 0))
                state, d = step(h.state, pct(idn, [tgt(idn, ex=0.5)]),
                                drive_outcome(h.decision, h.t + 0.06), h.t + 0.25, h.params)
                self.assertIs(d.kind, ActionKind.ABORT)
                # Volver a la generación original no reanuda.
                idn = ident(h.fid + 2, h.t + 0.4)
                state, d = step(state, pct(idn, [tgt(idn, ex=0.5)]), None, h.t + 0.45, h.params)
                self.assertIs(d.kind, ActionKind.ABORT)

    def test_clock_and_cycle_timeout(self):
        h = Harness()
        h.tick(lambda idn: ([], []))
        idn = h.frame()
        _, d = step(h.state, pct(idn), None, 50.0, h.params)
        self.assertEqual(d.abort_reason, "reloj_no_monotonico")
        h = Harness(sim_config(search_timeout_s=3600.0))
        h.tick(lambda idn: ([], []))
        idn = ident(99, 500.0)
        _, d = step(h.state, pct(idn), None, 500.0, h.params)
        self.assertTrue(d.abort_reason.startswith("ciclo_agotado"))

    def test_frozen_and_late_frames(self):
        h = Harness()
        h.tick(lambda idn: ([], []))
        state = h.state
        for i in range(1, 4):
            idn = ident(10 + i, 101.0 + i * 0.1, digest="abc")
            state, d = step(state, pct(idn), None, idn.received_at, h.params)
        self.assertEqual(d.abort_reason.split(":")[0], "video_congelado")
        h = Harness()
        h.tick(lambda idn: ([], []))
        h.tick(lambda idn: ([], []))
        idn = ident(1, h.t + 0.1)
        _, d = step(h.state, pct(idn), None, h.t + 0.15, h.params)
        self.assertTrue(d.reason.startswith("percepcion_atrasada"))

    def test_none_and_invalid_inputs(self):
        state, d = step(initial_state(), None, None, 1.0, params_from_config(None))
        self.assertEqual((d.kind, d.stage), (ActionKind.WAIT, S.BUSCAR))
        for bad in ((initial_state(), "x", None, 1.0), (initial_state(), None, "x", 1.0),
                    (initial_state(), None, None, float("nan")), ("estado", None, None, 1.0),
                    (initial_state(), None, None, True)):
            with self.subTest(bad=bad):
                s, d = step(*bad, params_from_config(None))
                self.assertIs(d.kind, ActionKind.ABORT)
                self.assertIs(s.stage, S.ABORTADO)
        s, d = step(initial_state(), None, None, 1.0, "params")
        self.assertIs(d.kind, ActionKind.ABORT)

    def test_internal_exception_aborts_safely(self):
        broken = dataclasses.replace(params_from_config(None), heuristic={})
        idn = ident(1, 1.0)
        state, d = step(initial_state(), pct(idn, [tgt(idn)]), None, 1.0, broken)
        self.assertIs(d.kind, ActionKind.ABORT)
        self.assertTrue(d.abort_reason.startswith("error_interno"))
        state2, d2 = step(state, pct(idn, [tgt(idn)]), None, 1.1, params_from_config(None))
        self.assertIs(d2.kind, ActionKind.ABORT)  # no se reintenta


class DestinationTest(unittest.TestCase):
    def test_destination_only_by_shape_and_wrong_station_rejected(self):
        for label in SHAPES:
            for color in ("rojo", "verde", "azul"):
                idn = ident(10, 200.0)
                st = dataclasses.replace(recoger_state(idn, label=label), stage=S.TRANSPORTAR)
                held = [tgt(idn, ex=0.0, size=0.35, roi=True, label=label, color=color)]
                right = hz_marker(label)
                wrong = [mk(m, size=0.2) for m in range(3) if m != right]
                _, d = step(st, pct(idn, held, wrong), None, 200.05, params_from_config(None))
                self.assertIs(d.kind, ActionKind.WAIT)
                self.assertIn("marcador_destino_no_visible", d.reason)
                impostor = [mk(right + 10, size=0.3, station=STATIONS[(right + 1) % 3])]
                _, d = step(st, pct(idn, held, wrong + impostor + [mk(right, size=0.2)]), None,
                            200.05, params_from_config(None))
                self.assertEqual((d.kind, d.marker_id), (ActionKind.MOVE, right))


class ConfigTest(unittest.TestCase):
    def test_defaults_and_merge(self):
        self.assertEqual(validate_config({}), validate_config(None))
        self.assertFalse(default_config()["calibrated"])
        for key in ("grip_plan", "deposit_plan", "marker_size_norm_deposit"):
            self.assertIsNone(default_config()[key])
        c = validate_config({"cycles": 2, "profiles": {"final": {"max_ms": 80}}})
        self.assertEqual(c["profiles"]["final"]["max_ms"], 80)
        self.assertEqual(c["profiles"]["final"]["patterns"],
                         default_config()["profiles"]["final"]["patterns"])
        validate_config({"grip_plan": {"abrir": 60, "cerrar": 35}, "deposit_plan": {"abrir": 55}})

    def test_invalid(self):
        bad = [
            {"desconocida": 1}, {"cycles": 0}, {"cycles": True}, {"ex_tolerance": float("nan")},
            {"ex_tolerance": "0.1"}, {"on_recognition_exhausted": "seguir"},
            {"profiles": {"final": {"max_ms": 300}}},
            {"profiles": {"alineacion": {"patterns": ["diagonal_frente_izquierda"]}}},
            {"profiles": {"alineacion": {"patterns": []}}},
            {"profiles": {"reconocimiento": {"patterns": ["adelante", "girar_derecha"]}}},
            {"profiles": {"busqueda": {}}}, {"grip_plan": {"abrir": 61, "cerrar": 40}},
            {"grip_plan": {"abrir": 50, "cerrar": 55}}, {"grip_plan": {"abrir": 50}},
            {"deposit_plan": {"abrir": 20}}, {"marker_size_norm_deposit": 0.0},
            {"recognition_approach": {"enabled": "si"}}, {"grip_ex_tolerance": 0.05},
            {"realign_ex": 0.2}, [],
        ]
        for cfg in bad:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                validate_config(cfg)

    def test_params_from_config_forms(self):
        full = autonomy_config.defaults()
        full["heuristic"] = {"cycles": 2}
        self.assertEqual(params_from_config(full).h("cycles"), 2)
        self.assertEqual(params_from_config({"cycles": 3}).h("cycles"), 3)
        self.assertEqual(params_from_config(None).h("cycles"), 1)
        broken = autonomy_config.defaults()
        broken["limits"]["global_max_ms"] = 5
        with self.assertRaises(ValueError):
            params_from_config(broken)
        with self.assertRaises(ValueError):
            HeuristicMachine({"cycles": 0})
        with self.assertRaises(TypeError):
            params_from_config(None, model="modelo")

    def test_machine_signature(self):
        machine = HeuristicMachine()
        sig = inspect.signature(machine.__call__)
        self.assertEqual(list(sig.parameters), ["percept", "last_outcome", "now"])
        d = machine(None, None, 1.0)
        self.assertIsInstance(d, Decision)
        self.assertIs(machine.stage, S.BUSCAR)


class PurityTest(unittest.TestCase):
    def test_same_inputs_same_output_and_no_mutation(self):
        h = Harness()
        build = happy_scene(h)
        for _ in range(30):
            idn = h.frame()
            targets, markers = build(idn)
            percept = pct(idn, targets, markers)
            d = h.decision
            outcome = auto_outcome(d, h.t - 0.14) if d is not None and d.kind in ACTIONS else None
            before = copy.deepcopy(h.state)
            snapshot = percept.to_jsonable()
            s1, d1 = step(h.state, percept, outcome, h.t + 0.05, h.params)
            s2, d2 = step(h.state, percept, outcome, h.t + 0.05, h.params)
            self.assertEqual((s1, d1), (s2, d2))
            self.assertEqual(h.state, before)
            self.assertEqual(percept.to_jsonable(), snapshot)
            h.state, h.decision = s1, d1
            h.history.append(d1)

    def test_static_imports(self):
        tree = ast.parse((ROOT / "ai/heuristics.py").read_text(encoding="utf-8"))
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots.add(node.module or "")
        for name in roots:
            for bad in ("hardware", "control", "ui", "ai.fuzzy", "cv2", "time", "random",
                        "ai.perception", "simulation"):
                self.assertFalse(name == bad or name.startswith(bad + "."), name)

    def test_legacy_stage_kept_for_m1_test(self):
        self.assertIsNot(hz.Stage, S)
        self.assertEqual(hz.Stage.IDLE.value, "Inactivo")


# ---------------------------------------------------------------------------
# Invariantes I1–I8 con secuencias aleatorias deterministas
# ---------------------------------------------------------------------------


class RandomWorld:
    """Generador de percepciones/resultados al azar, con sesgo para avanzar etapas."""

    def __init__(self, seed, colors=("rojo", "verde", "azul"), color_map=None):
        self.rng = random.Random(seed)
        self.colors = colors
        self.color_map = color_map or {}
        self.t, self.fid = 100.0, 0
        self.gen, self.rev, self.prov = "g1", 0, "simulacion"
        self.labels = {}

    def color(self, tid):
        base = self.colors[tid % len(self.colors)]
        return self.color_map.get(base, base)

    def percept(self, stage):
        r = self.rng
        self.t += r.choice((0.05, 0.1, 0.2, 0.3))
        if r.random() < 0.01:
            self.gen = r.choice(("g1", "g2"))
        if r.random() < 0.005:
            self.rev = r.choice((0, 1))
        if r.random() < 0.004:
            self.prov = r.choice(("simulacion", "camara_real"))
        if r.random() < 0.04:
            return None
        late = r.random() < 0.03
        self.fid += 0 if late else 1
        fid = max(0, self.fid - (3 if late else 0))
        digest = r.choice((None, "aa", "bb", f"{fid:x}"))
        received = self.t - (r.choice((0.0, 0.0, 0.0, 1.5)) if r.random() < 0.1 else 0.0)
        idn = ident(fid, max(0.0, received), self.prov, self.gen, self.rev, digest)
        late_stage = stage in (S.RECOGER, S.TRANSPORTAR, S.DEPOSITAR, S.VERIFICAR, S.APROXIMAR)
        targets = []
        for tid in sorted(r.sample((1, 2, 3), r.choice((0, 1, 1, 2, 3)))):
            state = r.choices(TRACK_STATES, weights=(1, 1, 1, 1, 1, 8))[0]
            label = self.labels.setdefault((idn.scope, tid), r.choice(SHAPES))
            if r.random() < 0.03:
                label = r.choice(SHAPES)
            src = idn if r.random() < 0.9 else ident(fid, max(0.0, received - 2.0), self.prov,
                                                      self.gen, self.rev)
            model = MODEL if r.random() < 0.95 else OTHER_MODEL
            shape = tshape(idn, tid, state, label, model=model, crop=r.choice((0, 10, 40)),
                           sources=(src,) if state != "sin_modelo" else None)
            size = r.uniform(0.25, 0.4) if late_stage and r.random() < 0.6 else r.uniform(0, 0.5)
            ex = r.uniform(-0.2, 0.2) if r.random() < 0.6 else r.uniform(-1.5, 1.5)
            targets.append(TargetEstimate(
                tid, self.color(tid), (r.randint(0, 300), r.randint(0, 200), r.randint(1, 60),
                                       r.randint(1, 60)), ex, size, r.random(),
                r.random() < (0.7 if late_stage else 0.3), r.choice((0, 1, 3, 5)), shape))
        markers = []
        for mid in r.sample((0, 1, 2), r.choice((0, 1, 2, 3))):
            station = STATIONS[mid] if r.random() < 0.85 else STATIONS[(mid + 1) % 3]
            markers.append(MarkerEstimate(mid, station, r.uniform(-0.3, 0.3),
                                          r.uniform(0.1, 0.6), r.random() < 0.9))
        return pct(idn, targets, markers)

    def outcome(self, decision, decided_at):
        r = self.rng
        if decision is None or decision.kind not in ACTIONS or r.random() < 0.12:
            return None
        at = decided_at + 0.01 if r.random() < 0.95 else decided_at - 1.0
        if decision.kind is ActionKind.MOVE:
            status = r.choices(
                ("ok", "sin_efecto", "sobrepaso", "objetivo_perdido", "frame_invalido",
                 "rechazada", "timeout", "cancelada", "video_congelado"),
                weights=(40, 3, 2, 2, 2, 0.5, 0.5, 0.5, 0.5))[0]
            accepted = status not in ("rechazada", "timeout", "cancelada")
            pattern = (decision.caps.allowed_patterns[0] if r.random() < 0.98 else "atras")
            return ActuationOutcome("drive", accepted, status, "solo_tiempo", pattern,
                                    decision.caps.max_ms, None, at, None, None, None, None, ())
        status = "ok" if r.random() < 0.97 else "timeout"
        kind = "enable" if decision.kind is ActionKind.ENABLE_SERVO else "servo"
        return ActuationOutcome(kind, status == "ok", status, "solo_tiempo", None, None,
                                decision.servo, at, None, None, None, None, ())


NOT_EXECUTED_REASONS = ("difusa:zona_muerta", "difusa:en_rango", "difusa:precision_insuficiente",
                        "objetivo_ausente_en_percepcion", "sombra_sin_envio",
                        "propuesta_rechazada", "propuesta_invalidada_por_revalidacion")


def run_random(seed, steps=1200, config=None, color_map=None, hook_rate=0.1):
    params = params_from_config(config or sim_config(search_timeout_s=5.0,
                                                     recognition_timeout_s=5.0,
                                                     stage_timeout_s=10.0))
    world = RandomWorld(seed, color_map=color_map)
    state, decision, decided_at = initial_state(), None, None
    log = []
    for _ in range(steps):
        percept = world.percept(state.stage)
        notified = (decision is not None and decision.kind in ACTIONS
                    and world.rng.random() < hook_rate)
        if notified:
            # Gancho on_not_executed del Runner (M5): la orden no se ejecutó.
            reason = world.rng.choice(NOT_EXECUTED_REASONS)
            state = not_executed(state, decision, reason, decided_at + 0.01, params)
            outcome = None
        else:
            outcome = world.outcome(decision, decided_at)
        now = world.t + world.rng.choice((0.0, 0.02, 0.05))
        new_state, new_decision = step(state, percept, outcome, now, params)
        log.append((state, percept, outcome, now, new_state, new_decision, notified))
        state, decision, decided_at = new_state, new_decision, now
        if state.stage in (S.ABORTADO, S.COMPLETADO, S.PAUSADO) and world.rng.random() < 0.05:
            state, decision = initial_state(), None  # reset() explícito
            world.gen, world.rev, world.prov = "g1", 0, "simulacion"
    return params, log


class InvariantsTest(unittest.TestCase):
    SEEDS = (1, 2, 3, 4, 5, 6)

    def test_invariants_random_sequences(self):
        reached, profiles = set(), set()
        approach = sim_config(search_timeout_s=5.0, recognition_timeout_s=5.0,
                              stage_timeout_s=10.0)
        approach["classifier"]["min_crop_px"] = 30
        runs = [(seed, None) for seed in self.SEEDS] + [(seed, approach) for seed in (21, 22, 23)]
        for seed, config in runs:
            params, log = run_random(seed, config=config)
            self.assertGreaterEqual(len(log), 1000)
            self.check(params, log)
            reached |= {entry[5].stage for entry in log}
            profiles |= {entry[5].profile for entry in log}
        self.assertIn("reconocimiento", profiles)  # el acercamiento también se ejercita
        self.assertTrue(any(entry[6] for entry in log))  # el gancho también se ejercita
        # Las secuencias deben ejercitar las etapas profundas para que I3/I8 signifiquen algo.
        for stage in (S.RECONOCER, S.ALINEAR, S.APROXIMAR, S.RECOGER, S.TRANSPORTAR,
                      S.ABORTADO, S.PAUSADO):
            self.assertIn(stage, reached)

    def check(self, params, log):
        pending = None  # (tipo, instante) de la última actuación sin resultado
        aborted_reason = None
        stage_ms = {}
        stage_pulses = {}
        cycle_scope = None
        for before, percept, outcome, now, after, d, notified in log:
            if before.stage is S.INACTIVO:
                pending, aborted_reason, stage_ms, stage_pulses = None, None, {}, {}
                cycle_scope = None
            # I5: aborto terminal.
            if aborted_reason is not None:
                self.assertIs(d.kind, ActionKind.ABORT)
                self.assertEqual(d.abort_reason, aborted_reason)
            if d.kind is ActionKind.ABORT:
                self.assertIn(d.stage, (S.ABORTADO, S.PAUSADO))
                if d.stage is S.PAUSADO:
                    # Pausa solo si nada se actuó; ABORT explícito para el Runner.
                    self.assertTrue(d.abort_reason.startswith("pausa_por_cambio_de_ambito"))
                    self.assertEqual((after.actions, after.cycle), (0, 0))
                aborted_reason = d.abort_reason
            # I2: resolución de la actuación pendiente.
            if notified:
                pending = None  # on_not_executed: la orden no se ejecutó (no hubo pulso)
            if pending is not None:
                kind, issued = pending
                if outcome is not None and outcome.kind == kind and outcome.submitted_at >= issued:
                    pending = None
                elif (kind == "drive" and percept is not None and before.scope is not None
                      and percept.identity.scope == before.scope
                      and percept.identity.received_at > issued):
                    pending = None  # MOVE no ejecutado (difusa sin movimiento)
            if d.kind in ACTIONS:
                self.assertIsNone(pending, f"I2: segunda actuación sin resultado: {d}")
                # I1: percepción fresca y del ámbito del ciclo.
                self.assertIsNotNone(percept)
                self.assertLessEqual(percept.identity.age(now), params.max_percept_age_s)
                if cycle_scope is None:
                    cycle_scope = after.scope
                self.assertEqual(percept.identity.scope, cycle_scope)  # I1/I6
                self.assertEqual(after.scope, cycle_scope)
                kind = {ActionKind.MOVE: "drive", ActionKind.SERVO: "servo",
                        ActionKind.ENABLE_SERVO: "enable"}[d.kind]
                pending = (kind, now)
            if d.kind is ActionKind.MOVE:
                # I7: topes por perfil/global y acumulados por etapa.
                cap = d.caps.max_ms
                # DEPOSITAR y VERIFICAR nunca mueven (verificación en el sitio).
                self.assertNotIn(d.stage, (S.DEPOSITAR, S.VERIFICAR))
                self.assertLessEqual(cap, params.h("profiles")[d.profile]["max_ms"])
                self.assertLessEqual(cap, params.global_max_ms)
                stage_ms[d.stage] = stage_ms.get(d.stage, 0) + cap
                stage_pulses[d.stage] = stage_pulses.get(d.stage, 0) + 1
                self.assertLessEqual(stage_ms[d.stage], params.max_ms_per_stage)
                self.assertLessEqual(stage_pulses[d.stage], params.max_pulses_per_stage)
                if d.profile == "reconocimiento":
                    # Acercamiento: solo simulación, recorte pequeño, nunca otra forma.
                    self.assertEqual(percept.identity.provenance, "simulacion")
                    self.assertLessEqual(after.approach_pulses,
                                         params.h("recognition_approach")["max_pulses"])
                    self.assertLessEqual(after.approach_ms,
                                         params.h("recognition_approach")["max_ms_total"])
                if d.stage is S.TRANSPORTAR:
                    # I8: el marcador pertenece a la estación de la forma.
                    marker = next(m for m in percept.markers if m.id == d.marker_id)
                    self.assertEqual(marker.station, destination_for_shape(after.target_label))
                    self.assertTrue(marker.valid)
            if d.kind in (ActionKind.SERVO, ActionKind.ENABLE_SERVO) and d.stage is S.RECOGER:
                self.check_grip(params, before, after, percept, now)
            if d.kind in ACTIONS:
                self.assertNotIn(after.stage, (S.ABORTADO, S.COMPLETADO, S.PAUSADO))

    def check_grip(self, params, before, after, percept, now):
        # I3 re-implementada de forma independiente.
        t = percept.target(after.target_track)
        self.assertIsNotNone(t)
        self.assertEqual(t.shape.state, "confirmada")
        self.assertIn(t.shape.label, SHAPES)
        self.assertEqual(t.shape.label, after.target_label)
        model = params.expected_model or after.target_model
        self.assertEqual(t.shape.is_valid_for(percept.identity, t.track_id, model, now,
                                              params.classifier_max_age_s), (True, "ok"))
        self.assertTrue(t.in_grip_roi)
        self.assertLessEqual(abs(t.ex), params.h("grip_ex_tolerance"))

    def test_color_never_changes_decisions(self):
        # I8 / independencia de color: permutar los colores no cambia ninguna decisión.
        for seed in (11, 12):
            _, log_a = run_random(seed, steps=1000)
            _, log_b = run_random(seed, steps=1000,
                                  color_map={"rojo": "azul", "verde": "rojo", "azul": "verde"})
            self.assertEqual([e[5] for e in log_a], [e[5] for e in log_b])

    def test_determinism(self):
        _, a = run_random(7, steps=1000)
        _, b = run_random(7, steps=1000)
        self.assertEqual([e[5] for e in a], [e[5] for e in b])
        self.assertEqual([e[4] for e in a], [e[4] for e in b])


# ---------------------------------------------------------------------------
# M4.1: gancho on_not_executed (Protocol NotExecutedListener de M5)
# ---------------------------------------------------------------------------


class NotExecutedTest(unittest.TestCase):
    def aligned(self, config=None):
        h = Harness(config)
        d = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []))
        self.assertEqual((d.kind, d.profile), (ActionKind.MOVE, "alineacion"))
        return h, d

    def test_signature_matches_m5_protocol(self):
        sig = inspect.signature(HeuristicMachine.on_not_executed)
        self.assertEqual(list(sig.parameters), ["self", "decision", "reason", "now"])
        self.assertIsNone(HeuristicMachine(None).on_not_executed(
            Decision(S.ALINEAR, ActionKind.WAIT, None, None, None, None, None, "x"),
            "difusa:zona_muerta", 1.0))

    def test_releases_pending_and_records_no_pulse(self):
        h, d = self.aligned()
        h.state = not_executed(h.state, d, "difusa:precision_insuficiente", h.t + 0.1, h.params)
        self.assertIsNone(h.state.pending)
        self.assertTrue(h.state.released)
        self.assertEqual(h.state.not_executed_reason, "difusa:precision_insuficiente")
        self.assertEqual((h.state.no_motion, h.state.not_executed_count), (1, 1))
        self.assertIn("no_ejecutada:difusa:precision_insuficiente", h.state.notes)
        # Imagen nueva sin resultado: actúa de nuevo (no espera un resultado inexistente) y la
        # banda NO se amplía, porque 'precision_insuficiente' no significa "ya alineado".
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.25)], []), outcome=None)
        self.assertEqual((d2.kind, d2.profile), (ActionKind.MOVE, "alineacion"))
        self.assertEqual(h.state.no_motion, 1)  # el respaldo no volvió a contar

    def test_dead_zone_widens_alignment_band(self):
        for reason, stage in (("difusa:zona_muerta", S.APROXIMAR),
                              ("difusa:en_rango", S.APROXIMAR),
                              ("objetivo_ausente_en_percepcion", S.ALINEAR),
                              ("sombra_sin_envio", S.ALINEAR)):
            with self.subTest(reason):
                h, d = self.aligned()
                h.state = not_executed(h.state, d, reason, h.t + 0.1, h.params)
                h.tick(lambda idn: ([tgt(idn, ex=0.25)], []), outcome=None)
                self.assertIs(h.state.stage, stage)

    def test_still_needs_new_frame(self):
        h, d = self.aligned()
        h.state = not_executed(h.state, d, "difusa:zona_muerta", h.t + 0.1, h.params)
        idn = ident(h.fid, h.t)  # misma imagen con la que se decidió
        _, d2 = step(h.state, pct(idn, [tgt(idn, ex=0.6)]), None, h.t + 0.15, h.params)
        self.assertIs(d2.kind, ActionKind.WAIT)
        self.assertTrue(d2.reason.startswith("esperando_imagen_nueva"))

    def test_foreign_or_duplicate_notification_ignored(self):
        h, d = self.aligned()
        other = Decision(S.ALINEAR, ActionKind.MOVE, "alineacion", 7, None, d.caps, None, "x")
        state = not_executed(h.state, other, "difusa:zona_muerta", h.t + 0.1, h.params)
        self.assertIsNotNone(state.pending)
        self.assertIn("no_ejecutada_ignorada(sin_orden):difusa:zona_muerta", state.notes)
        early = not_executed(h.state, d, "difusa:zona_muerta", h.t - 5.0, h.params)
        self.assertIsNotNone(early.pending)  # anterior a la orden: no puede ser suya
        once = not_executed(h.state, d, "difusa:zona_muerta", h.t + 0.1, h.params)
        twice = not_executed(once, d, "difusa:zona_muerta", h.t + 0.1, h.params)
        self.assertEqual((twice.no_motion, twice.not_executed_count), (1, 1))

    def test_repetition_aborts(self):
        for reason, code in (("difusa:zona_muerta", "difusa_sin_movimiento_repetido"),
                             ("propuesta_rechazada", "orden_no_ejecutada_repetida")):
            with self.subTest(reason):
                h, d = self.aligned(sim_config(max_no_motion=2))
                for _ in range(3):
                    h.state = not_executed(h.state, d, reason, h.t + 0.1, h.params)
                    if h.state.stage is S.ABORTADO:
                        break
                    d = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []), outcome=None)
                    self.assertIs(d.kind, ActionKind.MOVE)
                self.assertIs(h.state.stage, S.ABORTADO)
                d = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []), outcome=None)
                self.assertEqual(d.abort_reason.split(":")[0], code)

    def test_shadow_mode_does_not_count_as_failure(self):
        h, d = self.aligned(sim_config(max_no_motion=2))
        for _ in range(6):
            h.state = not_executed(h.state, d, "sombra_sin_envio", h.t + 0.1, h.params)
            d = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []), outcome=None)
            self.assertIs(d.kind, ActionKind.MOVE)
        self.assertEqual((h.state.no_motion, h.state.not_executed_count), (0, 6))

    def test_servo_not_executed_does_not_advance_grip(self):
        idn = ident(10, 200.0)
        params = params_from_config(None)
        state, d = step(recoger_state(idn), pct(idn, [tgt(idn, ex=0.0, size=0.32, roi=True)]),
                        None, 200.05, params)
        self.assertIs(d.kind, ActionKind.ENABLE_SERVO)
        state = not_executed(state, d, "propuesta_caducada", 200.2, params)
        self.assertEqual((state.pending, state.servo_step), (None, 0))
        # I3 se vuelve a comprobar antes de reemitir: la figura salió de la ROI ⇒ no se actúa.
        idn2 = ident(11, 200.3)
        state2, d2 = step(state, pct(idn2, [tgt(idn2, ex=0.0, size=0.32, roi=False)]), None,
                          200.35, params)
        self.assertIs(d2.kind, ActionKind.WAIT)
        self.assertTrue(d2.reason.startswith("recoger_no_autorizado"))
        idn3 = ident(12, 200.5)
        _, d3 = step(state, pct(idn3, [tgt(idn3, ex=0.0, size=0.32, roi=True)]), None,
                     200.55, params)
        self.assertEqual((d3.kind, d3.servo), (ActionKind.ENABLE_SERVO, d.servo))

    def test_late_outcome_after_not_executed_aborts(self):
        h, d = self.aligned()
        h.state = not_executed(h.state, d, "difusa:zona_muerta", h.t + 0.1, h.params)
        d2 = h.tick(lambda idn: ([tgt(idn, ex=0.6)], []),
                    outcome=drive_outcome(d, h.t + 0.06))
        self.assertEqual(d2.abort_reason.split(":")[0], "resultado_sin_orden_pendiente")

    def test_invalid_calls_abort_without_raising(self):
        wait = Decision(S.ALINEAR, ActionKind.WAIT, None, None, None, None, None, "x")
        same = object()  # la Decision real pendiente
        for decision, reason, now in ((wait, "difusa:zona_muerta", 1.0),
                                      (None, "difusa:zona_muerta", 1.0),
                                      ("move", "difusa:zona_muerta", 1.0),
                                      (same, "", 1.0), (same, None, 1.0),
                                      (same, "x", float("nan")), (same, "x", -1.0)):
            with self.subTest(decision=decision, reason=reason, now=now):
                h, d = self.aligned()
                machine = HeuristicMachine(None)
                machine.state = h.state
                machine.on_not_executed(d if decision is same else decision, reason, now)
                self.assertIs(machine.stage, S.ABORTADO)
                d2 = machine(pct(ident(h.fid + 1, h.t + 0.2)), None, h.t + 0.25)
                self.assertTrue(d2.abort_reason.startswith("entrada_invalida"))

    def test_terminal_states_ignore_hook(self):
        h, d = self.aligned()
        aborted, _ = hz._abort(h.state, "prueba", h.t)
        after = not_executed(aborted, d, "difusa:zona_muerta", h.t + 0.1, h.params)
        self.assertEqual((after.stage, after.abort_reason), (S.ABORTADO, "prueba"))
        self.assertIn("no_ejecutada_ignorada(terminal):difusa:zona_muerta", after.notes)

    def test_machine_hook_and_fallback(self):
        # Con el gancho no hace falta inferir; sin él, el respaldo sigue funcionando.
        for use_hook in (True, False):
            with self.subTest(use_hook=use_hook):
                h = Harness()
                machine = HeuristicMachine(None)
                idn = h.frame()
                d = machine(pct(idn, [tgt(idn, ex=0.6)]), None, h.t + 0.05)
                self.assertIs(d.kind, ActionKind.MOVE)
                if use_hook:
                    machine.on_not_executed(d, "difusa:zona_muerta", h.t + 0.1)
                    self.assertIsNone(machine.state.pending)
                idn = h.frame()
                machine(pct(idn, [tgt(idn, ex=0.25)]), None, h.t + 0.05)
                self.assertIs(machine.stage, S.APROXIMAR)
                self.assertEqual(machine.state.notes[-1], "no_ejecutada:" + (
                    "difusa:zona_muerta" if use_hook else hz.INFERRED_NOT_EXECUTED))


# ---------------------------------------------------------------------------
# M4.1: VERIFICAR en el sitio, puramente visual y sin movimiento
# ---------------------------------------------------------------------------


def run_to_verificar(h, label="cubo"):
    build = happy_scene(h, label)
    for _ in range(80):
        h.tick(build)
        if h.state.stage is S.VERIFICAR:
            return build
    raise AssertionError("no se llegó a VERIFICAR")


class VerifyInPlaceTest(unittest.TestCase):
    def finish(self, h, build, limit=40):
        for _ in range(limit):
            d = h.tick(build)
            self.assertNotIn(d.kind, (ActionKind.MOVE, ActionKind.SERVO, ActionKind.ENABLE_SERVO))
            if d.kind in (ActionKind.DONE, ActionKind.ABORT):
                return d
        raise AssertionError("VERIFICAR no terminó")

    def test_in_place_success_without_motion(self):
        for roi, text in ((True, "fuera de la ROI de agarre: no observado"),
                          (False, "fuera de la ROI de agarre: sí")):
            with self.subTest(roi=roi):
                h = Harness()
                run_to_verificar(h)
                marker = hz_marker("cubo")
                d = self.finish(h, lambda idn: (
                    [tgt(idn, ex=0.1, size=0.25, roi=roi)], [mk(marker, ex=0.0, size=0.4)]))
                self.assertIs(d.kind, ActionKind.DONE)
                self.assertIn("no física", d.reason)
                self.assertIn(text, d.reason)

    def test_not_confirmed_aborts_without_inventing_success(self):
        marker = hz_marker("cubo")
        scenes = {
            "sin_figura": lambda idn: ([], [mk(marker, ex=0.0, size=0.4)]),
            "lejos_del_marcador": lambda idn: ([tgt(idn, ex=0.9, size=0.25)],
                                               [mk(marker, ex=0.0, size=0.4)]),
            "sin_marcador": lambda idn: ([tgt(idn, ex=0.0, size=0.25, roi=True)], []),
            "otra_forma": lambda idn: ([tgt(idn, ex=0.0, size=0.25, label="cilindro")],
                                       [mk(marker, ex=0.0, size=0.4)]),
            "marcador_de_otra_estacion": lambda idn: (
                [tgt(idn, ex=0.0, size=0.25)], [mk(hz_marker("cilindro"), ex=0.0, size=0.4)]),
        }
        for name, build in scenes.items():
            with self.subTest(name):
                h = Harness(sim_config(verify_frames=2, verify_max_frames=6,
                                       verify_timeout_s=100.0))
                run_to_verificar(h)
                d = self.finish(h, build)
                self.assertIs(d.kind, ActionKind.ABORT)
                self.assertTrue(d.abort_reason.startswith("verificacion_visual_no_confirmada"))
                self.assertLessEqual(h.state.verify_frames_seen, 6)
                self.assertIs(h.state.abort_stage, S.VERIFICAR)
                # Terminal: nunca se convierte en éxito.
                self.assertIs(h.tick(scenes["sin_figura"]).kind, ActionKind.ABORT)

    def test_interrupted_confirmation_restarts(self):
        h = Harness(sim_config(verify_frames=3, verify_max_frames=10))
        run_to_verificar(h)
        marker = hz_marker("cubo")
        good = lambda idn: ([tgt(idn, ex=0.0, size=0.25)], [mk(marker, size=0.4)])  # noqa: E731
        bad = lambda idn: ([], [mk(marker, size=0.4)])  # noqa: E731
        h.tick(bad)
        self.assertEqual(h.state.verify_ok, 0)
        h.tick(good)
        h.tick(good)
        self.assertIs(h.state.stage, S.VERIFICAR)
        self.assertIs(h.tick(good).kind, ActionKind.DONE)

    def test_timeout(self):
        h = Harness(sim_config(verify_timeout_s=1.0, verify_max_frames=50))
        run_to_verificar(h)
        d = None
        for _ in range(3):
            d = h.tick(lambda idn: ([], [mk(hz_marker("cubo"), size=0.4)]), dt=0.6)
        self.assertTrue(d.abort_reason.startswith("verificacion_visual_no_confirmada: venció"))

    def test_same_frame_counts_once(self):
        h = Harness(sim_config(verify_frames=3))  # el fotograma de la apertura ya cuenta 1
        run_to_verificar(h)
        marker = hz_marker("cubo")
        idn = h.frame()
        percept = pct(idn, [tgt(idn, ex=0.0, size=0.25)], [mk(marker, size=0.4)])
        state, d = step(h.state, percept, None, h.t + 0.05, h.params)
        seen = state.verify_frames_seen
        self.assertEqual((d.kind, state.verify_ok), (ActionKind.WAIT, 2))
        state, d = step(state, percept, None, h.t + 0.1, h.params)
        self.assertIs(d.kind, ActionKind.WAIT)  # repetido: ni DONE ni una cuenta más
        self.assertEqual((state.verify_frames_seen, state.verify_ok), (seen, 2))

    def test_config(self):
        self.assertEqual(default_config()["verify_max_frames"], 8)
        with self.assertRaises(ValueError):
            validate_config({"verify_frames": 5, "verify_max_frames": 4})
        for old in ("verify_retreat_pulses", "verify_retreat_max_ms"):
            with self.assertRaises(ValueError):
                validate_config({old: 1})  # el retroceso ya no existe


if __name__ == "__main__":
    unittest.main()
