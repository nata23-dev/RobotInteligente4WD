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
