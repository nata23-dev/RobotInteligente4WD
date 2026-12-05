"""M24b · Etapa 2: máquina de comportamiento físico (``ai/comportamiento.py``).

Evidencia: *probado con dobles sintéticos*. ``SceneWorld`` es un doble de prueba
NUMÉRICO (no un modo de simulación de la aplicación): piezas con un rumbo,
cámara con 60° de campo, estaciones ArUco y una respuesta simplificada a los
pulsos. La tabla de pulsos real (``calibration/pulse_table.json``) solo se LEE.
Nada de esto es evidencia física.
"""

import math
from pathlib import Path
import unittest

from ai import comportamiento as B
from ai.comportamiento import BehaviorMachine, ms_for_effect, turn_plan, validate_config
from ai.perception import STATIONS
from app import autonomy_config
from app.contracts import (
    ACTUATION_KINDS,
    ActionKind,
    ActuationOutcome,
    BehaviorStage as S,
    MarkerEstimate,
    ModelIdentity,
    ObservationIdentity,
    Percept,
    TargetEstimate,
    TrackShape,
)
from app.pulse_table import PulseTable
from control.arm_sequence import ArmSequencer, ArmSettings, base_settle_s

ROOT = Path(__file__).resolve().parents[1]
TABLE = PulseTable.load(ROOT / "calibration" / "pulse_table.json")
MODEL = ModelIdentity("v1", "a" * 64, "pp1-0011223344556677")
CLOSES = {"cubo": 45, "cilindro": 48, "prisma_triangular": 47}
HFOV = 60.0
MARKER_OF = {"cubo": 0, "cilindro": 1, "prisma_triangular": 2}


def config(hfov=HFOV, grip=True, markers=True, **behavior):
    c = autonomy_config.defaults()
    if grip:
        c["grip"] = {"x_target": 0.5, "size_norm_far": 0.16, "size_norm_grip": 0.30,
                     "calibrated": True}
    c["heuristic"] = {"grip_contact_deg": dict(CLOSES)}
    if markers:
        c["heuristic"].update(marker_size_norm_far=0.10, marker_size_norm_deposit=0.40)
    c["motion_policy"]["camera_hfov_deg"] = hfov
    c["comportamiento"] = dict(behavior)
    return autonomy_config.validate(c)


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


class SceneWorld:
    """Doble numérico de la escena. ``grab``: 'siempre', 'nunca', 'cerca'."""

    def __init__(self, pieces=(), stations=(), grab="siempre", hfov=HFOV):
        # pieza: dict(id, bearing, size, color, state, label)
        self.pieces = [dict(p) for p in pieces]
        self.stations = {mid: dict(bearing=b, size=s) for mid, b, s in stations}
        self.grab = grab
        self.hfov = hfov
        self.heading = 0.0
        self.epoch = 0  # cambia en cada giro: el track_id cambia al girar
        self.held = None
        self.gripper = 60
        self.show_held = True

    def _ex(self, bearing):
        rel = wrap(bearing - self.heading)
        if abs(rel) >= self.hfov / 2:
            return None
        return math.tan(math.radians(rel)) / math.tan(math.radians(self.hfov / 2))

    def view(self, idn):
        g, r, p = idn.scope
        targets, markers = [], []
        for piece in self.pieces:
            if piece is self.held:
                if not self.show_held:
                    continue
                ex, size = piece["held_ex"], piece["held_size"]
            else:
                ex, size = self._ex(piece["bearing"]), piece["size"]
                if ex is None:
                    continue
            tid = piece["id"] + 100 * self.epoch
            state = piece.get("state", "confirmada")
            if state == "confirmada":
                shape = TrackShape(tid, g, r, p, MODEL, "confirmada", piece["label"], 0.9, 3,
                                   3, 40, (idn,))
            elif state == "sin_modelo":
                shape = TrackShape(tid, g, r, p, None, "sin_modelo", None, None, 0, 0, 0, ())
            else:
                shape = TrackShape(tid, g, r, p, MODEL, state, None, None, 0, 1, 20, (idn,))
            roi = size >= 0.25 and abs(ex) <= 0.2
            targets.append(TargetEstimate(tid, piece.get("color", "rojo"), (100, 100, 30, 30),
                                          max(-2.0, min(2.0, ex)), size, 0.8, roi, 5, shape))
        for mid, st in self.stations.items():
            ex = self._ex(st["bearing"])
            if ex is not None:
                markers.append(MarkerEstimate(mid, STATIONS[mid], ex, st["size"], True))
        return targets, markers

    def _visible(self):
        return [pc for pc in self.pieces if pc is not self.held
                and self._ex(pc["bearing"]) is not None]

    def drive(self, pattern, ms):
        if pattern in ("girar_derecha", "girar_izquierda"):
            delta = TABLE.predict(pattern, ms).mean
            self.heading = (self.heading + (delta if pattern == "girar_derecha" else -delta)) % 360
            if ms >= 150:
                self.epoch += 1
        elif pattern == "adelante":
            for pc in self._visible():
                if abs(self._ex(pc["bearing"])) < 0.5:
                    pc["size"] = min(1.2, pc["size"] + 0.04 * ms / 100)
            for st in self.stations.values():
                if self._ex(st["bearing"]) is not None:
                    st["size"] = min(1.2, st["size"] + 0.08 * ms / 100)
        elif pattern == "atras":
            for pc in self._visible():
                pc["size"] = max(0.02, pc["size"] * (0.85 if self.grab == "cerca" else 0.7))
            for st in self.stations.values():
                st["size"] = max(0.02, st["size"] - 0.02)

    def servo(self, name, degrees):
        if name != "garra":
            return
        if degrees < self.gripper and self.grab == "siempre":
            near = [pc for pc in self._visible() if pc["size"] >= 0.28
                    and abs(self._ex(pc["bearing"])) <= 0.2]
            if near:
                self.held = near[0]
                self.held["held_ex"] = self._ex(self.held["bearing"])
                self.held["held_size"] = self.held["size"]
        if degrees >= 60 and self.held is not None:
            self.held["bearing"] = self.heading
            self.held = None
        self.gripper = degrees


def fuzzy_motion(decision, percept):
    """Doble de la difusa para el driver (no es M3)."""
    caps = decision.caps
    if decision.kind is ActionKind.PULSE:
        return decision.motion.pattern, decision.motion.ms
    if decision.marker_id is not None:
        thing = next((m for m in percept.markers if m.id == decision.marker_id), None)
    else:
        thing = percept.target(decision.track_id)
    ex = thing.ex if thing is not None else 0.0
    turns = [p for p in caps.allowed_patterns if p.startswith("girar")]
    if abs(ex) > 0.15 and turns:
        pattern = "girar_derecha" if ex > 0 else "girar_izquierda"
        return pattern, 50
    if "adelante" in caps.allowed_patterns:
        return "adelante", min(100, caps.max_ms)
    return caps.allowed_patterns[0], 50


def ident(fid, t):
    return ObservationIdentity("g1", fid, 0, t, "camara_real", f"{fid:08x}")


class Driver:
    """Alimenta la máquina (o ArmSequencer+máquina) con cuadros nuevos y
    resultados ``ok`` sintéticos, aplicando cada orden al ``SceneWorld``."""

    def __init__(self, world, cfg=None, table=TABLE, arm=False):
        self.world = world
        self.machine = BehaviorMachine(cfg or config(), table)
        self.decide = (ArmSequencer(self.machine, ArmSettings(35, 75, 0.0, dict(CLOSES)))
                       if arm else self.machine)
        self.t, self.fid = 100.0, 0
        self.outcome = None
        self.log = []  # (decision, base_ordenada)
        self.base = None

    def step(self, dt=0.1):
        self.t += dt
        self.fid += 1
        idn = ident(self.fid, self.t)
        targets, markers = self.world.view(idn)
        percept = Percept(idn, tuple(targets), tuple(markers), 1.0)
        d = self.decide(percept, self.outcome, self.t)
        self.outcome = None
        self.log.append((d, self.base))
        if d.kind in ACTUATION_KINDS:
            self.outcome = self._execute(d, percept)
        return d

    def _execute(self, d, percept):
        at = self.t + 0.01
        if d.kind in (ActionKind.MOVE, ActionKind.PULSE):
            pattern, ms = fuzzy_motion(d, percept)
            self.world.drive(pattern, ms)
            return ActuationOutcome("drive", True, "ok", "solo_tiempo", pattern, ms, None, at,
                                    at + 0.01, None, None, None, ())
        if d.servo.name == "base":
            self.base = d.servo.degrees if d.kind is ActionKind.SERVO else 75
        else:
            self.world.servo("garra", d.servo.degrees)
        kind = "enable" if d.kind is ActionKind.ENABLE_SERVO else "servo"
        return ActuationOutcome(kind, True, "ok", "solo_tiempo", None, None, d.servo, at,
                                at + 0.01, None, None, None, ())

    def run(self, limit=3000, stop=None):
        for _ in range(limit):
            d = self.step()
            if stop is not None and stop(d):
                return d
            if d.kind in (ActionKind.DONE, ActionKind.ABORT):
                return d
        raise AssertionError("el ciclo no terminó")

    def decisions(self, kind=None):
        return [d for d, _ in self.log if kind is None or d.kind is kind]

    def all_options(self):
        return [o for d, _ in self.log for o in d.options]


def cube(bearing=0.0, size=0.2, pid=1, **kw):
    return dict(id=pid, bearing=bearing, size=size, color="rojo", label="cubo", **kw)


# ---------------------------------------------------------------------------


class TableHelpersTest(unittest.TestCase):
    def test_45_degrees_from_the_real_table_is_200_ms_without_extrapolation(self):
        self.assertEqual(ms_for_effect(TABLE, "girar_derecha", 45.0), 200)
        self.assertEqual(turn_plan(TABLE, 45.0, 200), (200,))
        self.assertIsNone(ms_for_effect(TABLE, "girar_derecha", 200.0))  # fuera de lo medido
        self.assertIsNone(ms_for_effect(None, "girar_derecha", 45.0))

    def test_turn_is_split_in_two_instead_of_raising_global_max(self):
        plan = turn_plan(TABLE, 45.0, 150)
        self.assertEqual(plan, (100, 100))  # 2 × 22,5° medidos
        self.assertIsNone(turn_plan(TABLE, 45.0, 60))

    def test_config_defaults_and_validation(self):
        c = validate_config(None)
        self.assertFalse(c["calibrated"])
        self.assertEqual((c["max_search_turns"], c["grip_max_attempts"],
                          c["recognition_max_approaches"]), (8, 3, 3))
        self.assertEqual(c["search_turn_deg"], 45.0)
        for bad in ({"desconocida": 1}, {"max_search_turns": 0}, {"verify_back_ms": 20},
                    {"calibrated": "si"}, {"discard_size_ratio_min": 3.0}):
            with self.assertRaises(ValueError):
                validate_config(bad)

    def test_autonomy_files_without_section_still_load(self):
        c = autonomy_config.defaults()
        del c["comportamiento"]
        self.assertEqual(autonomy_config.validate(c)["comportamiento"], {})


class StartAndSearchTest(unittest.TestCase):
    def test_start_enables_and_opens_gripper_then_waits_still_frames(self):
        drv = Driver(SceneWorld())
        d1, d2 = drv.step(), drv.step()
        self.assertEqual((d1.kind, d1.servo.name, d1.servo.degrees),
                         (ActionKind.ENABLE_SERVO, "garra", 60))
        self.assertEqual((d2.kind, d2.servo.degrees), (ActionKind.SERVO, 60))
        waits = [drv.step() for _ in range(2)]
        self.assertTrue(all(w.kind is ActionKind.WAIT for w in waits))
        self.assertIn("robot quieto", waits[0].reason)
        turn = drv.step()
        self.assertEqual((turn.kind, turn.motion.pattern, turn.motion.ms),
                         (ActionKind.PULSE, "girar_derecha", 200))

    def test_360_without_figures_stops_with_sin_figuras(self):
        drv = Driver(SceneWorld())
        end = drv.run()
        self.assertIs(end.kind, ActionKind.DONE)
        self.assertEqual(drv.machine.result, "sin_figuras")
        turns = [d for d in drv.decisions(ActionKind.PULSE)]
        self.assertEqual(len(turns), 8)
        self.assertTrue(all(d.motion.pattern == "girar_derecha" for d in turns))
        self.assertAlmostEqual(drv.world.heading % 360, 0.0, places=6)  # 8 × 45° medidos

    def test_split_turn_counts_as_one_search_turn(self):
        cfg = autonomy_config.defaults()
        cfg["limits"].update(global_max_ms=150)
        cfg["motion_policy"]["camera_hfov_deg"] = HFOV
        drv = Driver(SceneWorld(), cfg=autonomy_config.validate(cfg))
        drv.run()
        pulses = drv.decisions(ActionKind.PULSE)
        self.assertEqual(len(pulses), 16)
        self.assertTrue(all(d.motion.ms == 100 for d in pulses))
        self.assertEqual(drv.machine.state.turns, 8)

    def test_no_pulse_table_waits_with_clear_reason(self):
        drv = Driver(SceneWorld(), table=None)
        for _ in range(6):
            d = drv.step()
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertTrue(d.reason.startswith("Falta calibrar"))
        self.assertIsNone(drv.machine.result)


class RecognitionTest(unittest.TestCase):
    def test_three_unconfirmed_approaches_then_discard_and_keep_searching(self):
        world = SceneWorld([cube(bearing=0.0, state="incierta")])
        drv = Driver(world)
        drv.run()
        forward = [d for d in drv.decisions(ActionKind.PULSE) if d.motion.pattern == "adelante"]
        self.assertEqual(len(forward), 3)
        self.assertTrue(all(d.stage is S.RECONOCER and d.motion.ms == 100 for d in forward))
        self.assertEqual(drv.machine.result, "sin_figuras")
        self.assertEqual([x.reason for x in drv.machine.state.discarded],
                         ["reconocimiento_agotado"])
        # Tras el descarte no se vuelve a acercar a la misma pieza (aunque cambie el track).
        self.assertEqual(len(forward), 3)

    def test_pending_consensus_waits_before_approaching(self):
        world = SceneWorld([cube(state="pendiente")])
        drv = Driver(world)
        for _ in range(8):
            drv.step()
        self.assertFalse([d for d in drv.decisions(ActionKind.PULSE)
                          if d.motion.pattern == "adelante"])
        self.assertIn("consenso", drv.log[-1][0].reason)

    def test_without_cnn_model_waits(self):
        drv = Driver(SceneWorld([cube(state="sin_modelo")]))
        for _ in range(8):
            d = drv.step()
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertIn("modelo CNN", d.reason)

    def test_closest_recognized_is_chosen_tie_by_center(self):
        world = SceneWorld([cube(bearing=-10, size=0.15, pid=1),
                            cube(bearing=12, size=0.22, pid=2),
                            cube(bearing=3, size=0.22, pid=3)])
        drv = Driver(world)
        drv.run(stop=lambda d: d.kind is ActionKind.MOVE)
        self.assertEqual(drv.machine.state.target_track, 3)  # mismo tamaño, más centrada

    def test_discard_memory_survives_track_change_with_and_without_hfov(self):
        for hfov in (HFOV, None):
            with self.subTest(hfov=hfov):
                world = SceneWorld([cube(bearing=0.0, state="incierta")])
                drv = Driver(world, cfg=config(hfov=hfov))
                drv.run()
                forward = [d for d in drv.decisions(ActionKind.PULSE)
                           if d.motion.pattern == "adelante"]
                # 8 giros completan 360°: la pieza reaparece con otro track_id y no se
                # vuelve a intentar.
                self.assertEqual(len(forward), 3)
                memory = [e for e in drv.machine.events if e["evento"] == "descarte"]
                self.assertIn("sin HFOV" if hfov is None else "posicion", memory[0]["memoria"])


class FullCycleTest(unittest.TestCase):
    def full_world(self, grab="siempre", stations=True):
        st = ((0, 90.0, 0.12),) if stations else ()
        return SceneWorld([cube(bearing=8.0, size=0.18)], stations=st, grab=grab)

    def test_complete_cycle_with_arm_sequence(self):
        world = self.full_world()
        drv = Driver(world, arm=True)
        end = drv.run()
        self.assertIs(end.kind, ActionKind.DONE, end.reason)
        self.assertEqual(drv.machine.result, "completado")
        garra = [d.servo.degrees for d in drv.decisions() if d.servo and d.servo.name == "garra"]
        self.assertIn(45, garra)  # cierre al ángulo del cubo
        self.assertTrue(all(g > 35 for g in garra))  # nunca cierre total
        self.assertEqual(garra[-1], 60)  # suelta en la estación
        last = drv.decisions(ActionKind.PULSE)[-1]
        self.assertEqual((last.motion.pattern, last.stage), ("atras", S.DEPOSITAR))

    def test_base_position_in_each_stage(self):
        world = self.full_world()
        drv = Driver(world, arm=True)
        drv.run()
        for d, base in drv.log:
            if d.kind not in ACTUATION_KINDS or (d.servo and d.servo.name == "base"):
                continue
            if d.servo is not None and d.servo.degrees < 60:  # cerrar
                self.assertEqual(base, 75, d.reason)
            if d.stage in (S.BUSCAR, S.RECONOCER, S.BUSCAR_ESTACION, S.TRANSPORTAR):
                self.assertEqual(base, 35, f"{d.stage}: {d.reason}")
            if d.stage in (S.RECOGER, S.DEPOSITAR):
                self.assertEqual(base, 75, f"{d.stage}: {d.reason}")
            if d.kind is ActionKind.MOVE and d.profile == "final":
                self.assertEqual(base, 75)

    def test_never_a_lateral_in_any_decision_or_alternative(self):
        drv = Driver(self.full_world(), arm=True)
        drv.run()
        for option in drv.all_options():
            if option.caps is not None:
                self.assertFalse(set(option.caps.allowed_patterns) & {"izquierda", "derecha"},
                                 option.reason)

    def test_uncalibrated_verification_is_proposed_with_alternatives(self):
        drv = Driver(self.full_world())
        drv.run()
        held = [d for d in drv.decisions(ActionKind.SERVO) if "SUJETA" in d.reason]
        self.assertTrue(held)
        self.assertIn("umbrales sin calibrar", held[0].reason)
        self.assertEqual(len(held[0].alternatives), 2)
        self.assertTrue(all("NO sujeta" in a.reason for a in held[0].alternatives))

    def test_calibrated_verification_goes_straight_to_station(self):
        drv = Driver(self.full_world(), cfg=config(calibrated=True))
        drv.run()
        self.assertEqual(drv.machine.result, "completado")
        self.assertFalse([d for d in drv.decisions(ActionKind.SERVO) if "SUJETA" in d.reason])

    def test_station_not_found_stops_holding_the_piece(self):
        world = self.full_world(stations=False)
        drv = Driver(world, arm=True)
        end = drv.run()
        self.assertIs(end.kind, ActionKind.DONE)
        self.assertEqual(drv.machine.result, "estacion_no_encontrada")
        station_turns = [d for d in drv.decisions(ActionKind.PULSE)
                         if d.stage is S.BUSCAR_ESTACION]
        self.assertEqual(len(station_turns), 8)
        garra = [d.servo.degrees for d in drv.decisions() if d.servo and d.servo.name == "garra"]
        self.assertEqual(garra[-1], 45)  # nunca se abrió tras sujetarla
        self.assertIsNotNone(world.held)

    def test_three_grip_failures_far_then_discard_and_continue(self):
        world = self.full_world(grab="nunca")
        drv = Driver(world, arm=True)
        end = drv.run()
        self.assertIs(end.kind, ActionKind.DONE)
        closes = [d for d in drv.decisions(ActionKind.SERVO)
                  if d.servo.name == "garra" and d.servo.degrees == 45 and "intento" in d.reason]
        self.assertEqual(len(closes), 3)
        self.assertEqual([x.reason for x in drv.machine.state.discarded], ["agarre_agotado"])
        far = [e for e in drv.machine.events if e["evento"] == "verificacion"]
        self.assertTrue(all(e["clasificacion"] == "no_sujeta_lejos" for e in far))
        self.assertEqual(drv.machine.result, "sin_figuras")
        # Tras descartar: base a 35° y búsqueda (giros) desde donde está.
        after = drv.log[[d for d, _ in drv.log].index(next(
            d for d, _ in drv.log if "descartar" in d.reason)) + 1:]
        turns = [(d, b) for d, b in after if d.kind is ActionKind.PULSE]
        self.assertTrue(turns and all(b == 35 for _, b in turns))

    def test_grip_failure_near_reopens_and_recloses(self):
        # Umbral «cerca» más amplio que el valor por defecto (no calibrado).
        world = self.full_world(grab="cerca")
        drv = Driver(world, cfg=config(verify_near_ratio=0.8), arm=True)
        drv.run()
        events = [e["clasificacion"] for e in drv.machine.events if e["evento"] == "verificacion"]
        self.assertIn("no_sujeta_cerca", events)
        tags = [e.get("tag") for e in drv.machine.events if e["evento"] == "decision"]
        self.assertIn("abrir_cerca", tags)
        self.assertLessEqual(events.count("no_sujeta_cerca") + events.count("no_sujeta_lejos"), 3)


class OperatorCorrectionTest(unittest.TestCase):
    def test_operator_corrects_held_to_not_held_near_through_arm_sequencer(self):
        # Etapa 3: con umbrales sin calibrar la verificación se propone; la operadora
        # elige la alternativa «NO sujeta, cerca» y la máquina abre y vuelve a cerrar.
        world = SceneWorld([cube(bearing=8.0, size=0.18)], stations=((0, 90.0, 0.12),))
        drv = Driver(world, arm=True)
        d = drv.run(stop=lambda x: "SUJETA" in x.reason)
        drv.outcome = None
        near = next(a for a in d.alternatives if "cerca" in a.reason)
        self.assertTrue(drv.decide.on_alternative(near, drv.t))
        drv.outcome = drv._execute(near, None)
        drv.log.append((near, drv.base))
        drv.run()
        events = [e for e in drv.machine.events if e["evento"] == "agarre"]
        self.assertEqual(events[0]["clasificacion"], "no_sujeta_cerca")
        closes = [x for x, _ in drv.log if x.servo and x.servo.name == "garra"
                  and x.servo.degrees == 45 and "intento" in x.reason]
        self.assertEqual(len(closes), 2)
        self.assertEqual(drv.machine.result, "completado")

    def test_sequencer_drops_alternatives_that_need_a_base_change(self):
        world = SceneWorld([cube(bearing=8.0, size=0.18)], stations=((0, 90.0, 0.12),))
        drv = Driver(world, arm=True)
        drv.run()
        for d, base in drv.log:
            for alt in d.alternatives:
                if d.stage in (S.RECOGER, S.DEPOSITAR):
                    self.assertNotIn(alt.stage, (S.BUSCAR, S.RECONOCER, S.BUSCAR_ESTACION))


class MissingCalibrationTest(unittest.TestCase):
    def test_missing_grip_geometry_waits_without_aborting(self):
        drv = Driver(SceneWorld([cube()]), cfg=config(grip=False))
        for _ in range(40):
            d = drv.step()
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertIn("Falta calibrar: grip.size_norm_far", d.reason)
        self.assertIsNone(drv.machine.result)

    def test_missing_marker_size_waits_before_closing(self):
        drv = Driver(SceneWorld([cube(bearing=0.0, size=0.18)]), cfg=config(markers=False))
        for _ in range(200):
            d = drv.step()
        self.assertIs(d.kind, ActionKind.WAIT)
        self.assertIn("heuristic.marker_size_norm_deposit", d.reason)
        closes = [x for x in drv.decisions(ActionKind.SERVO) if x.servo.degrees < 60]
        self.assertEqual(closes, [])  # nunca sujeta una pieza que no podría depositar


class NotExecutedTest(unittest.TestCase):
    def test_rejection_and_expiry_release_without_failure(self):
        drv = Driver(SceneWorld())
        first = drv.step()
        drv.outcome = None
        for reason in ("propuesta_rechazada", "propuesta_caducada",
                       "propuesta_invalidada_por_revalidacion", "brazo:reposicionando_base"):
            drv.machine.on_not_executed(first, reason, drv.t)
            self.assertIsNone(drv.machine.state.pending)
            again = drv.step()
            drv.outcome = None
            self.assertEqual((again.kind, again.servo), (first.kind, first.servo))
            first = again
        self.assertIsNone(drv.machine.result)
        self.assertEqual(drv.machine.state.no_motion, 0)

    def test_alternative_becomes_the_pending_order(self):
        drv = Driver(SceneWorld([cube(state="incierta")]))
        d = drv.run(stop=lambda x: x.kind is ActionKind.PULSE and x.alternatives)
        drv.outcome = None
        alt = d.alternatives[0]
        self.assertTrue(drv.machine.on_alternative(alt, drv.t))
        self.assertIs(drv.machine.state.pending.option.decision, alt)
        self.assertFalse(drv.machine.on_alternative(B.Decision(
            S.BUSCAR, ActionKind.WAIT, None, None, None, None, None, "x"), drv.t))

    def test_firmware_rejection_aborts_without_resend(self):
        drv = Driver(SceneWorld())
        d = drv.step()
        rejected = ActuationOutcome("enable", False, "rechazada", "ninguna", None, None,
                                    d.servo, drv.t, None, None, None, None, ())
        drv.outcome = rejected
        end = drv.step()
        self.assertIs(end.kind, ActionKind.ABORT)
        self.assertIs(drv.step().kind, ActionKind.ABORT)  # terminal


class SummaryTest(unittest.TestCase):
    def test_summary_has_counts_and_times(self):
        drv = Driver(SceneWorld())
        drv.run()
        summary = drv.machine.summary()
        self.assertEqual(summary["resultado"], "sin_figuras")
        self.assertEqual(summary["giros_busqueda"], 8)
        self.assertIn("buscar", summary["tiempos_por_etapa_s"])
        self.assertFalse(summary["verificacion_calibrada"])

    def test_module_is_pure(self):
        source = (ROOT / "ai" / "comportamiento.py").read_text(encoding="utf-8")
        for forbidden in ("import time", "import random", "import cv2", "from control",
                          "from hardware", "from ui", "open(", "datetime"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
