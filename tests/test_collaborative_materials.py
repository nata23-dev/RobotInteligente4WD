"""New collaborative policy and portable materials; no physical hardware."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from app.config import ROOT,validate
from scripts.audit_publication import private_path
from scripts.verify_materials import safe,verify

class CollaborativeMaterialsTests(unittest.TestCase):
    def test_academic_data_allowed_in_active_policy(self):
        for name in ('dataset/images/cubo/s/a.png','dataset/metadata/manifest.csv','evidencias/captura.png','models/futuro.keras','calibration/mediciones.csv'):
            self.assertFalse(private_path(name,policy='collaborative'),name)
    def test_secrets_and_environments_still_forbidden(self):
        for name in ('config.local.json','vision_profiles.local.json','ui.local.json','.venv-train/a.py','.tools/backups/a.json','firmware/secrets.h','.env','respaldo.zip'):
            self.assertTrue(private_path(name,policy='collaborative'),name)
    def test_shared_config_valid_safe_and_relative(self):
        c=validate(json.loads((ROOT/'calibration/config.compartida.json').read_text(encoding='utf-8-sig')));self.assertNotIn('simulation',c);self.assertEqual(c['api_key'],'');self.assertFalse(Path(c['dataset_dir']).is_absolute());self.assertEqual(c['vision']['rotation'],270)
    def test_shared_profiles_have_original(self):
        from ai.profiles import Profiles
        c=json.loads((ROOT/'calibration/config.compartida.json').read_text(encoding='utf-8-sig'));p=Profiles(c['vision'],ROOT/'calibration/vision_profiles.compartidos.json');self.assertIn('Original',p.data);self.assertTrue(p.data['Original']['protected'])
    def test_verifier_detects_missing_and_modified_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'original.png';p.write_bytes(b'original');m={'files':[{'path':'original.png','bytes':8,'sha256':hashlib.sha256(b'original').hexdigest()}]}
            self.assertTrue(verify(d,m)['success']);p.write_bytes(b'alterado');self.assertFalse(verify(d,m)['success']);p.unlink();self.assertFalse(verify(d,m)['success'])
    def test_portable_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('../outside.png',str(Path(d).resolve()/'absolute.png')):
                with self.assertRaises(ValueError):safe(d,name)
