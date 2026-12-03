"""Referencias físicas: validación y decisiones con fixtures, nunca agarre confirmado."""
import copy
import dataclasses
import json
from pathlib import Path
import tempfile
import unittest

from ai import heuristics
from app import autonomy_config
from app.autonomy_integration import (with_physical_defaults, load_autonomy_with_measurements,
                                      simulation_grip_overrides, simulation_autonomy_config)
from app.physical_measurements import load, PATH
from app.pulse_table import PulseTable
from simulation.world import World, SimObject
from tests.test_heuristics import ident, pct, tgt, recoger_state, sim_config


class PhysicalTest(unittest.TestCase):
    def test_file_readonly_and_errors(self):
        before = PATH.read_bytes()
        data = load()
        self.assertEqual(dict(data['grip_contact_deg']), {'cubo': 45, 'cilindro': 48, 'prisma_triangular': 47})
        self.assertEqual(PATH.read_bytes(), before)
        with self.assertRaises(TypeError):
            data['base']['center_deg'] = 80
        raw = json.loads(before)
        mutations = [lambda d: d.update(extra=1), lambda d: d.update(schema_version=True),
                     lambda d: d.update(source='placeholder'), lambda d: d.update(evidence='posición'),
                     lambda d: d.update(date=2), lambda d: d.update(date='mal'),
                     lambda d: d['grip_contact_deg'].update(cubo=61),
                     lambda d: d['grip_contact_deg'].update(cubo=True),
                     lambda d: d['base'].update(left_limit_deg=91),
                     lambda d: d['base'].update(center_deg=80),
                     lambda d: d['base'].update(increasing_angle_direction='derecha'),
                     lambda d: d['reach_cm'].update(from_camera=float('nan')),
                     lambda d: d['reach_cm'].pop('from_camera')]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'medidas.json'
            with self.assertRaisesRegex(ValueError, 'medidas_fisicas'):
                load(p)
            p.write_text('{', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'JSON inválido'):
                load(p)
            for mutate in mutations:
                d = copy.deepcopy(raw)
                mutate(d)
                p.write_text(json.dumps(d), encoding='utf-8')
                with self.subTest(data=d), self.assertRaisesRegex(ValueError, 'medidas_fisicas'):
                    load(p)

    def test_shape_closing_in_heuristic_and_simulator(self):
        contacts = dict(load()['grip_contact_deg'])
        for shape, contact in contacts.items():
            with self.subTest(shape=shape):
                idn = ident(10, 200)
                p = pct(idn, [tgt(idn, label=shape, size=.32, roi=True)])
                state = recoger_state(idn, label=shape, servo_step=2)
                for squeeze in (0, 2):
                    params = heuristics.params_from_config(sim_config(
                        grip_contact_deg=contacts, grip_squeeze_deg=squeeze))
                    _, decision = heuristics.step(state, p, None, 200.05, params)
                    self.assertEqual(decision.servo.degrees, contact-squeeze)
                    self.assertNotIn('agarre confirmado', decision.reason.lower())
                world = World([SimObject(1, shape, 'rojo', 15, 0)], [])
                world.enable_servo('garra')
                world.set_servo('garra', contact+1)
                self.assertIsNone(world.held())
                world.set_servo('garra', contact)
                self.assertEqual(world.held().shape, shape)
                world.set_servo('garra', 60)
                world.set_servo('garra', 38)  # ejemplo histórico sigue cerrando
                self.assertIsNotNone(world.held())
        _, legacy = heuristics.step(state, p, None, 200.05, heuristics.params_from_config(None))
        self.assertEqual(legacy.servo.degrees, 38)
        real = dataclasses.replace(p, identity=ident(10, 200, prov='camara_real'), targets=())
        # Plan nulo en real exige espera explícita incluso con contactos conocidos.
        _, decision = heuristics.step(dataclasses.replace(state, scope=real.identity.scope), real,
                                     None, 200.05, heuristics.params_from_config(sim_config(grip_contact_deg=contacts)))
        self.assertIn('grip_plan nulo', decision.reason)

    def test_strict_value_errors(self):
        for config, field in (({'grip_squeeze_deg': -1}, 'grip_squeeze_deg'),
                              ({'grip_squeeze_deg': 6}, 'grip_squeeze_deg'),
                              ({'grip_squeeze_deg': True}, 'grip_squeeze_deg'),
                              ({'grip_contact_deg': {'cubo': 34}}, 'grip_contact_deg.cubo'),
                              ({'grip_contact_deg': {'cubo': 61}}, 'grip_contact_deg.cubo'),
                              ({'grip_contact_deg': {'cubo': 45.0}}, 'grip_contact_deg.cubo'),
                              ({'grip_contact_deg': {'esfera': 45}}, 'grip_contact_deg'),
                              ({'grip_contact_deg': {'cubo': 35}, 'grip_squeeze_deg': 1}, 'grip_contact_deg.cubo'),
                              ({'grip_contact_deg': {'cubo': 60}, 'grip_plan': {'abrir': 60, 'cerrar': 38}}, 'grip_contact_deg.cubo')):
            with self.subTest(config=config):
                try:
                    heuristics.validate_config(config)
                except Exception as exc:
                    self.assertIs(type(exc), ValueError)
                    self.assertIn(field, str(exc))
                else:
                    self.fail('Se esperaba ValueError')

    def test_private_precedence_missing_measurements_and_gates(self):
        base = autonomy_config.defaults()
        cfg = with_physical_defaults(base)
        self.assertNotIn('grip_contact_deg', base['heuristic'])
        self.assertEqual(cfg['heuristic']['grip_contact_deg']['cilindro'], 48)
        for value in (None, {}, {'cubo': 44}):
            private = copy.deepcopy(base)
            private['heuristic']['grip_contact_deg'] = value
            self.assertEqual(with_physical_defaults(private)['heuristic']['grip_contact_deg'], value)
        result = simulation_autonomy_config(overrides=simulation_grip_overrides(private))
        self.assertEqual(result['heuristic']['grip_contact_deg'], {'cubo': 44})
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'fixture.json'
            p.write_text(json.dumps(private), encoding='utf-8')
            self.assertEqual(load_autonomy_with_measurements(p, True)['heuristic']['grip_contact_deg'], {'cubo': 44})
            with self.assertRaisesRegex(ValueError, 'medidas_fisicas'):
                with_physical_defaults(base, Path(directory)/'ausente.json')
        cfg.update(mode='propuesta')
        report = autonomy_config.gate_report(cfg, {'simulation': False},
                                            PulseTable.load(PATH.parent/'pulse_table.json'))
        self.assertIn('x_objetivo_nulo', report.warnings)
        self.assertIn('agarre_sin_calibrar', report.warnings)
        self.assertFalse(cfg['grip']['calibrated'])
        self.assertIsNone(cfg['grip']['x_target'])
