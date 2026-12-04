"""Pruebas del módulo M15: campaña de simulación E2E, modelo no lineal y demo reproducible.

Todas las pruebas son de SIMULACIÓN / fixtures sintéticos (sin hardware, sin cámara
física, sin red y sin escribir sobre el dataset del repositorio).
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.contracts import COLORS, SHAPES
from app.contract_adapters import destination_for_shape
from app.pulse_table import PulseTable
from simulation.campaign import (
    CampaignCase,
    CampaignConductor,
    MEASURED_TABLE_PATH,
    NonlinearModelParams,
    NonlinearWorld,
    build_default_campaign,
    run_campaign,
)
from simulation.world import SimObject
from simulation.scenarios import default_stations


class NonlinearWorldTest(unittest.TestCase):
    def setUp(self):
        self.table = PulseTable.load(MEASURED_TABLE_PATH)

    def test_deterministic_with_same_seed(self):
        def run_seq(seed):
            w = NonlinearWorld([SimObject(1, "cubo", "rojo", 45.0, 5.0)], default_stations(), seed=seed)
            e1 = w.apply_drive("girar_izquierda", 80)
            e2 = w.apply_drive("girar_derecha", 80)
            e3 = w.apply_drive("adelante", 150)
            return (e1, e2, e3, (w.pose.x, w.pose.y, w.pose.theta_deg))

        self.assertEqual(run_seq(7), run_seq(7))

    def test_no_extrapolation_outside_measured_range(self):
        w = NonlinearWorld([SimObject(1, "cubo", "rojo", 45.0, 0.0)], default_stations(), seed=0)
        eff = w.apply_drive("adelante", 700)  # tabla medida solo hasta 350 ms
        self.assertFalse(eff.moved)
        self.assertIn("no se extrapola", eff.note)

    def test_backlash_reduces_reversal_effect(self):
        params = NonlinearModelParams(
            turn_backlash_deg=2.0, noise_frac=0.0,
            forward_lateral_drift_std_cm=0.0, forward_heading_drift_std_deg=0.0,
        )
        # Sin ruido de tabla: usar placeholder (std=0) para aislar la holgura determinista.
        w1 = NonlinearWorld(
            [SimObject(1, "cubo", "rojo", 45.0, 0.0)], default_stations(),
            seed=0, table=PulseTable.placeholder(), model=params,
        )
        first = w1.apply_drive("girar_izquierda", 100)
        rev = w1.apply_drive("girar_derecha", 100)
        self.assertIn("holgura_giro", rev.note)
        self.assertLess(abs(rev.turn_deg), abs(first.turn_deg))


class CampaignConductorTest(unittest.TestCase):
    def test_three_shapes_and_colors_complete_with_zero_violations(self):
        # Ángulo 0° para que las 3 estaciones queden en el campo de visión tras recoger.
        for shape in SHAPES:
            for color in ("rojo", "verde", "azul"):
                case = CampaignCase(
                    case_id=f"test_{shape}_{color}",
                    group="test",
                    shape=shape,
                    color=color,
                    seed=0,
                    distance_cm=45.0,
                    angle_deg=0.0,
                )
                res = CampaignConductor(case).run()
                self.assertTrue(res.completed, f"Falló {shape}/{color}: {res.abort_reason}")
                self.assertTrue(res.delivered_correctly)
                self.assertEqual(res.deliveries.get("1"), destination_for_shape(shape))
                self.assertEqual(res.invariant_violations, [])
                self.assertEqual(res.laterals_total, 0)

    def test_uncertain_shape_aborts_safely_without_delivery(self):
        case = CampaignCase(
            case_id="test_incierta",
            group="test",
            shape="cubo",
            color="rojo",
            seed=0,
            uncertain_shape=True,
            expected_safe_abort=True,
        )
        res = CampaignConductor(case).run()
        self.assertFalse(res.completed)
        self.assertTrue(res.safe_outcome)
        self.assertEqual(res.deliveries, {})
        self.assertEqual(res.invariant_violations, [])

    def test_permanent_loss_aborts_safely(self):
        case = CampaignCase(
            case_id="test_perdida_perm",
            group="test",
            shape="cilindro",
            color="rojo",
            seed=0,
            perm_loss=True,
            expected_safe_abort=True,
        )
        res = CampaignConductor(case).run()
        self.assertFalse(res.completed)
        self.assertTrue(res.safe_outcome)
        self.assertEqual(res.deliveries, {})
        self.assertEqual(res.invariant_violations, [])

    def test_default_campaign_definition_covers_all_axes(self):
        cases = build_default_campaign()
        groups = {c.group for c in cases}
        self.assertGreaterEqual(len(cases), 100)
        for prefix in ("A_", "B_", "C_", "D1_", "D2_", "D3_", "E_", "F_", "G_"):
            self.assertTrue(any(g.startswith(prefix) for g in groups), f"Falta grupo {prefix}")

    def test_mini_campaign_is_reproducible(self):
        subset = [
            CampaignCase("m1", "g", "cubo", "rojo", 0, distance_cm=45.0, angle_deg=0.0),
            CampaignCase("m2", "g", "cilindro", "verde", 1, distance_cm=45.0, angle_deg=0.0),
            CampaignCase("m3", "g", "cubo", "azul", 0, uncertain_shape=True, expected_safe_abort=True),
        ]
        r1 = run_campaign(subset)
        r2 = run_campaign(subset)
        self.assertEqual(r1["totales"], r2["totales"])
        self.assertEqual(r1["totales"]["violaciones_invariantes"], 0)
        self.assertEqual(r1["totales"]["ciclos_completos_ok"], 2)
        self.assertEqual(r1["totales"]["abortos_seguros_ok"], 1)


class DemoReproducibleTest(unittest.TestCase):
    def test_demo_generates_pngs_log_json_and_verifies_stop(self):
        from scripts.demo_simulacion import run_demo

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo"
            summary = run_demo(
                shape="cubo", color="rojo", seed=0,
                output_dir=out_dir, verify_stop=True, timeout_s=90.0,
            )
            self.assertEqual(summary["evidencia"], "simulacion")
            self.assertEqual(summary["runner"]["estado"], "completado")
            self.assertEqual(summary["entregas"].get("1"), "Cubos")
            self.assertTrue(summary["verificacion_stop"]["ok"])
            self.assertTrue((out_dir / "resumen.json").exists())
            self.assertTrue((out_dir / "registro.txt").exists())
            self.assertGreaterEqual(len(summary["capturas_png"]), 5)
            for name in summary["capturas_png"]:
                p = out_dir / name
                self.assertTrue(p.exists() and p.stat().st_size > 1000, f"PNG inválido: {name}")


if __name__ == "__main__":
    unittest.main()
