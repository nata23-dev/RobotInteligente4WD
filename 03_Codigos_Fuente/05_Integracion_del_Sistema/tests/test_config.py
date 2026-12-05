import copy
import json
from pathlib import Path
import tempfile
import unittest
from app.config import defaults, validate, save, load, pattern
from hardware.protocol import validate_command


class ConfigTests(unittest.TestCase):
    def test_defaults_and_persistence(self):
        c = defaults()
        c['pulse_ms'] = 200
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'config.local.json'
            save(c, p)
            self.assertEqual(load(p), c)
            self.assertFalse(p.with_suffix('.tmp').exists())

    def test_absent_private_file(self):
        self.assertEqual(load(Path('no-existe.local.json')), defaults())

    def test_turn_migration_branches_idempotence_and_no_write(self):
        from app.config import PATTERNS, ROOT
        for left, right, migrated, warning in (
            ([-1]*4, [1]*4, True, True),
            ([1]*4, [-1]*4, False, False),
            ([-1]*4, [-1]*4, False, True),
            ([1, 0, 1, 0], [0, -1, 0, -1], False, True),
        ):
            with self.subTest(left=left, right=right), tempfile.TemporaryDirectory() as directory:
                p = Path(directory)/'fixture.json'
                c = defaults()
                c['patterns'].update(girar_izquierda=left, girar_derecha=right)
                save(c, p)
                before = p.read_bytes()
                if warning:
                    with self.assertLogs('app.config', level='WARNING') as logs:
                        result = load(p)
                    self.assertIn('patterns.girar_izquierda/girar_derecha', logs.output[0])
                else:
                    with self.assertNoLogs('app.config', level='WARNING'):
                        result = load(p)
                self.assertEqual(p.read_bytes(), before)
                expected = PATTERNS if migrated else c['patterns']
                for name in ('girar_izquierda', 'girar_derecha'):
                    self.assertEqual(result['patterns'][name], expected[name])
                save(result, p)
                self.assertEqual(load(p), result)
        # Los dos ejemplos públicos deben reflejar los nombres físicos corregidos.
        for path in (ROOT/'config.example.json', ROOT/'calibration/config.compartida.json'):
            c = json.loads(path.read_text(encoding='utf-8-sig'))
            self.assertEqual(c['patterns']['girar_izquierda'], [1]*4)
            self.assertEqual(c['patterns']['girar_derecha'], [-1]*4)

    def test_invalid_pulses(self):
        for v in (49, 701, True, 150.1):
            c = defaults()
            c['pulse_ms'] = v
            with self.subTest(v=v), self.assertRaises(ValueError):
                validate(c)

    def test_base_defaults_firmware_cap_and_migration(self):
        self.assertEqual(defaults()['servos']['base'], {'min': 35, 'max': 90, 'home': 75})
        for maximum in (115, 90, 85, 100):
            with self.subTest(maximum=maximum), tempfile.TemporaryDirectory() as directory:
                c = defaults()
                c['servos']['base']['max'] = maximum
                self.assertEqual(validate(c)['servos']['base']['max'], maximum)
                p = Path(directory)/'fixture.json'
                save(c, p)
                before = p.read_bytes()
                if maximum in (115, 100):
                    with self.assertLogs('app.config', level='WARNING'):
                        result = load(p)
                else:
                    with self.assertNoLogs('app.config', level='WARNING'):
                        result = load(p)
                self.assertEqual(result['servos']['base']['max'], 90 if maximum == 115 else maximum)
                self.assertEqual(p.read_bytes(), before)
                save(result, p)
                self.assertEqual(load(p), result)

    def test_patterns(self):
        for p in ([0, 0, 0, 0], [1, 1], [True, 1, 0, 0], [2, 0, 1, 1]):
            with self.subTest(p=p), self.assertRaises(ValueError):
                pattern(p)
        pattern([-1, 1, -1, 1])
        self.assertEqual(defaults()['patterns']['izquierda'], [1, 1, -1, -1])

    def test_servo_hard_limits_and_home(self):
        for name, field, value in [('garra', 'min', 34), ('garra', 'max', 61),
                                    ('base', 'max', 116), ('base', 'home', 80), ('garra', 'max', 55)]:
            c = defaults()
            c['servos'][name][field] = value
            with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                validate(c)

    def test_network_and_times(self):
        for field, value in [('robot_url', 'http://user:pass@robot'), ('robot_url', 'ftp://robot'),
                              ('timeout_s', 5), ('heartbeat_s', .8), ('api_key', 'corta'),
                              ('controller_lease_s', float('nan')), ('camera_url', 'http://robot:99999/stream')]:
            c = defaults()
            c[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(c)

    def test_unknown_fields_and_missing_patterns(self):
        c = defaults()
        c['extra'] = 1
        with self.assertRaises(ValueError):
            validate(c)
        c = defaults()
        del c['patterns']['izquierda']
        with self.assertRaises(ValueError):
            validate(c)

    def test_public_example_and_ignore(self):
        from app.config import ROOT
        c = json.loads((ROOT / 'config.example.json').read_text(encoding='utf-8'))
        self.assertEqual(c['api_key'], '')
        self.assertNotIn('simulation', c)
        ignore = (ROOT / '.gitignore').read_text()
        for value in ('config.local.json', 'referencias_locales/', '.venv/', '*.zip', 'Robot4WD_Firmware_V1.ino'):
            self.assertIn(value, ignore)

    def test_protocol_rejects_incorrect_fields(self):
        with self.assertRaises(ValueError):
            validate_command('drive', {'ms': 100})
        with self.assertRaises(ValueError):
            validate_command('release', {'nombre': 'base', 'confirm': 0})
        with self.assertRaises(ValueError):
            validate_command('heartbeat', {'session': 1, 'seq': 0})
