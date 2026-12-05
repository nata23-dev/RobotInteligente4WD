"""M24d · Modo «solo agarre» (``comportamiento.solo_agarre``).

Evidencia: *probado con dobles sintéticos* (``SceneWorld`` de M24b). Nada de esto
es evidencia física.
"""

import unittest

from ai.comportamiento import validate_config
from app.contracts import ActionKind, BehaviorStage as S
from tests.test_m24b_comportamiento import Driver, SceneWorld, config, cube


def world(grab="siempre"):
    # Sin estaciones ArUco en la escena.
    return SceneWorld([cube(bearing=8.0, size=0.18)], stations=(), grab=grab)


class SoloAgarreTest(unittest.TestCase):
    def test_default_is_off_and_still_requires_markers_before_closing(self):
        drv = Driver(world(), cfg=config(markers=False))
        end = drv.run(stop=lambda d: "marker_size_norm" in d.reason)
        self.assertIn("Falta calibrar", end.reason)
        garra = [d.servo.degrees for d in drv.decisions() if d.servo and d.servo.name == "garra"]
        self.assertTrue(all(g == 60 for g in garra))  # nunca cerró

    def test_closes_verifies_and_ends_holding_without_markers(self):
        drv = Driver(world(), cfg=config(markers=False, solo_agarre=True), arm=True)
        end = drv.run()
        self.assertIs(end.kind, ActionKind.DONE, end.reason)
        self.assertEqual(drv.machine.result, "agarre_completado")
        garra = [d.servo.degrees for d in drv.decisions() if d.servo and d.servo.name == "garra"]
        self.assertIn(45, garra)  # cerró al ángulo del cubo
        self.assertEqual(garra[-1], 45)  # termina con la garra cerrada (sujetando)
        pulses = [(d.motion.pattern, d.stage) for d in drv.decisions(ActionKind.PULSE)]
        self.assertIn(("atras", S.RECOGER), pulses)  # retrocedió para verificar
        self.assertFalse([d for d in drv.decisions() if d.stage is S.BUSCAR_ESTACION])
        held = [d for d in drv.decisions(ActionKind.SERVO) if "SUJETA" in d.reason]
        self.assertIn("terminar (modo solo agarre)", held[0].reason)

    def test_calibrated_verification_also_ends(self):
        drv = Driver(world(), cfg=config(markers=False, solo_agarre=True, calibrated=True))
        drv.run()
        self.assertEqual(drv.machine.result, "agarre_completado")

    def test_failed_grip_still_retries_and_discards(self):
        drv = Driver(world(grab="nunca"), cfg=config(markers=False, solo_agarre=True))
        drv.run()
        closes = [d for d in drv.decisions(ActionKind.SERVO)
                  if d.servo.name == "garra" and d.servo.degrees < 60]
        self.assertEqual(len(closes), 3)  # 3 intentos, como en el ciclo normal
        self.assertNotEqual(drv.machine.result, "agarre_completado")

    def test_invalid_value_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_config({"solo_agarre": "si"})
        self.assertFalse(validate_config({})["solo_agarre"])


if __name__ == "__main__":
    unittest.main()


class NewIdEachPulseWorld(SceneWorld):
    """El rastreador real cambia el ``track_id`` cuando la pieza salta en la imagen
    (giro, base del brazo, oclusión de la garra). Aquí cambia tras CADA avance."""

    def drive(self, pattern, ms):
        super().drive(pattern, ms)
        if pattern == "adelante":
            self.epoch += 1


class HiddenWhenNearWorld(SceneWorld):
    """Al acercarse, la garra tapa la pieza unos cuadros (más que ``max_lost_frames``)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hide = 0
        self.hidden_once = False

    def drive(self, pattern, ms):
        super().drive(pattern, ms)
        piece = self.pieces[0]
        if pattern == "adelante" and piece["size"] >= 0.24 and not self.hidden_once:
            self.hidden_once = True
            self.hide = 12
            self.epoch += 1

    def view(self, idn):
        targets, markers = super().view(idn)
        if self.hide > 0:
            self.hide -= 1
            return [], markers
        return targets, markers


class ReengancheTest(unittest.TestCase):
    def test_new_track_id_after_each_pulse_does_not_lose_the_piece(self):
        w = NewIdEachPulseWorld([cube(bearing=0.0, size=0.18)], stations=())
        drv = Driver(w, cfg=config(markers=False, solo_agarre=True), arm=True)
        drv.run()
        self.assertEqual(drv.machine.result, "agarre_completado")
        events = [e["evento"] for e in drv.machine.events]
        self.assertIn("reenganche", events)
        motives = [e.get("motivo") for e in drv.machine.events if e["evento"] == "transicion"]
        self.assertNotIn("objetivo perdido", motives)

    def test_other_color_is_never_reacquired(self):
        w = NewIdEachPulseWorld([cube(bearing=0.0, size=0.18),
                                 cube(bearing=0.0, size=0.18, pid=2)], stations=())
        w.pieces[1]["color"] = "azul"
        drv = Driver(w, cfg=config(markers=False, solo_agarre=True))
        drv.run()
        for e in drv.machine.events:
            if e["evento"] == "reenganche":
                self.assertEqual(e["a"] % 100, 1)  # siempre la pieza roja (id 1)


class BaseNoBarreLaPiezaTest(unittest.TestCase):
    def test_base_stays_in_grasp_when_the_near_piece_is_lost(self):
        w = HiddenWhenNearWorld([cube(bearing=0.0, size=0.18)], stations=())
        drv = Driver(w, cfg=config(markers=False, solo_agarre=True), arm=True)
        drv.run()
        self.assertTrue(w.hidden_once)
        bases = [d.servo.degrees for d, _ in drv.log
                 if d.servo is not None and d.servo.name == "base" and d.kind is ActionKind.SERVO]
        first_grasp = bases.index(75)
        self.assertNotIn(35, bases[first_grasp:], bases)  # nunca vuelve a barrer a 35°
        self.assertEqual(drv.machine.result, "agarre_completado")

    def test_far_piece_lost_still_returns_base_to_detection(self):
        # Pieza lejos (< size_norm_far): la búsqueda sigue usando 35°.
        w = SceneWorld([cube(bearing=0.0, size=0.10)], stations=())
        drv = Driver(w, cfg=config(markers=False, solo_agarre=True), arm=True)
        drv.run()
        bases = [d.servo.degrees for d, _ in drv.log
                 if d.servo is not None and d.servo.name == "base" and d.kind is ActionKind.SERVO]
        self.assertEqual(bases[0], 35)
