"""M1: autonomy.local.json queda fuera de Git y el auditor lo reconoce como privado."""

from pathlib import Path
import shutil
import subprocess
import unittest

from scripts import audit_publication

ROOT = Path(__file__).resolve().parents[1]
# M24c: la app vive en 03_Codigos_Fuente/05_Integracion_del_Sistema; el .git está en la
# raíz del repositorio, dos niveles arriba. Las rutas se siguen comprobando desde ROOT.
REPO_ROOT = ROOT.parents[1]


@unittest.skipUnless(shutil.which("git") and (REPO_ROOT / ".git").exists(), "requiere git")
class GitIgnoreTest(unittest.TestCase):
    def check_ignore(self, name):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", name], cwd=ROOT,
                              capture_output=True).returncode

    def test_autonomy_local_is_ignored(self):
        for name in ("autonomy.local.json", "autonomy.local.json.tmp", "autonomy.local.bak",
                     "sub/autonomy.local.json"):
            with self.subTest(name=name):
                self.assertEqual(self.check_ignore(name), 0)

    def test_new_sources_are_not_ignored(self):
        for name in ("app/autonomy_config.py", "app/contracts.py", "app/pulse_table.py",
                     "ai/preprocess.py",
                     "../../01_Documentacion/docs_tecnicos/CONTRATOS_INTEGRACION.md"):
            with self.subTest(name=name):
                self.assertEqual(self.check_ignore(name), 1)

    def test_existing_private_files_still_ignored(self):
        for name in ("config.local.json", "ui.local.json", "vision_profiles.local.json"):
            with self.subTest(name=name):
                self.assertEqual(self.check_ignore(name), 0)


class PrivatePathTest(unittest.TestCase):
    def test_autonomy_local_is_private_in_both_policies(self):
        for policy in ("legacy", "collaborative"):
            for name in ("autonomy.local.json", "sub/autonomy.local.json",
                         "autonomy.local.json.tmp", "autonomy.local.bak"):
                with self.subTest(policy=policy, name=name):
                    self.assertTrue(audit_publication.private_path(name, policy=policy))

    def test_previous_private_names_unchanged(self):
        for name in ("config.local.json", "ui.local.json", "vision_profiles.local.json",
                     "secrets.h", ".env"):
            self.assertTrue(audit_publication.private_path(name, policy="collaborative"))

    def test_new_modules_are_publishable(self):
        for name in ("app/autonomy_config.py", "app/contracts.py", "docs/CONTRATOS_INTEGRACION.md",
                     "tests/test_autonomy_config.py"):
            self.assertFalse(audit_publication.private_path(name, policy="collaborative"))


if __name__ == "__main__":
    unittest.main()
