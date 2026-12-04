"""M2d: excepción mínima de contratos (color opcional) y compatibilidad v1.

Los consumidores v1 y los modelos de solo forma (M2/M2c) deben funcionar igual:
los campos nuevos son opcionales, al final y con valor por defecto ``None``.
"""

import dataclasses
import unittest

from app import contracts as C
from app.contracts import ModelIdentity, ObservationIdentity, ShapeClassification

SHA = "a" * 64


def identity():
    return ObservationIdentity("g1", 1, 0, 10.0, "fixture_prueba")


def classification(model, **changes):
    values = dict(identity=identity(), track_id=1, label="cubo",
                  probs={"cubo": 0.7, "cilindro": 0.1, "prisma_triangular": 0.1,
                         "no_objetivo": 0.1},
                  confidence=0.7, margin=0.6, accepted=True, reason="prueba", model=model,
                  inference_ms=1.0)
    values.update(changes)
    return ShapeClassification(**values)


class ContractCompatibilityTest(unittest.TestCase):
    def test_version_not_bumped_and_fields_appended_last(self):
        # M2d no subió la versión; M24b la subió a 2 (aprobada el 04/12/2026).
        self.assertEqual(C.CONTRACT_VERSION, 2)
        names = [f.name for f in dataclasses.fields(ModelIdentity)]
        self.assertEqual(names, ["version", "sha256", "preprocessing_id", "color_classes"])
        names = [f.name for f in dataclasses.fields(ShapeClassification)]
        self.assertEqual(names[-1], "color")
        self.assertEqual(names[:-1], ["identity", "track_id", "label", "probs", "confidence",
                                      "margin", "accepted", "reason", "model", "inference_ms"])

    def test_v1_positional_construction_still_works(self):
        model = ModelIdentity("v", SHA, "pp1-x")  # como en M2/M2c
        self.assertIsNone(model.color_classes)
        self.assertFalse(model.has_color)
        result = classification(model)
        self.assertIsNone(result.color)
        self.assertEqual(result.compound_label, "cubo")
        self.assertIn("color", result.to_jsonable())

    def test_same_as_ignores_color_classes_field(self):
        a = ModelIdentity("v", SHA, "pp1-x")
        b = ModelIdentity("v2", SHA, "pp1-x", ("rojo", "verde", "azul"))
        self.assertTrue(a.same_as(b))  # identidad = artefacto + preprocesado, como en v1

    def test_color_classes_validation(self):
        for bad in (("rojo", "rojo"), ("amarillo",), (), ("rojo", 3)):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                ModelIdentity("v", SHA, "pp1-x", bad)
        ok = ModelIdentity("v", SHA, "pp1-x", ["rojo", "azul"])
        self.assertEqual(ok.color_classes, ("rojo", "azul"))

    def test_color_only_with_shape_and_color_model(self):
        plain = ModelIdentity("v", SHA, "pp1-x")
        colored = ModelIdentity("v", SHA, "pp1-x", ("rojo", "verde", "azul"))
        self.assertEqual(classification(colored, color="rojo").compound_label, "cubo rojo")
        with self.assertRaises(ValueError):
            classification(plain, color="rojo")  # modelo de solo forma: sin color
        with self.assertRaises(ValueError):
            classification(colored, label="no_objetivo", color="rojo")  # negativo sin color
        with self.assertRaises(ValueError):
            classification(colored, label="desconocido", accepted=False, color="azul")
        with self.assertRaises(ValueError):
            classification(colored, color="amarillo")
        only_red = ModelIdentity("v", SHA, "pp1-x", ("rojo", "verde"))
        with self.assertRaises(ValueError):
            classification(only_red, color="azul")  # color no declarado por el modelo

    def test_track_shape_unchanged(self):
        names = [f.name for f in dataclasses.fields(C.TrackShape)]
        self.assertNotIn("color", names)


if __name__ == "__main__":
    unittest.main()
