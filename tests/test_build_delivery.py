"""Pruebas unitarias del empaquetador de entrega (scripts/build_delivery.py).

Usa exclusivamente repositorios Git sintéticos y árboles de dataset/modelos
temporales; nunca lee ni modifica el dataset real ni archivos locales privados.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_delivery as bd  # noqa: E402


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _create_synthetic_repo(base: Path) -> Path:
    """Crea un repositorio Git sintético mínimo pero completo para probar el empaquetador."""
    repo = base / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test Bot")

    files = {
        "main.py": "def main():\n    return 0\n",
        "README.md": "# Robot Inteligente 4WD\n",
        "ESTADO_PROYECTO_ROBOT_INTELIGENTE.md": "# Estado\n",
        "requirements.txt": "numpy==2.2.6\n",
        "requirements-lock.txt": "numpy==2.2.6\nrequests==2.32.5\n",
        "requirements-train.txt": "tensorflow==2.18.0\n",
        "INSTALAR.bat": "@echo off\necho ok\n",
        "INICIAR_APLICACION.bat": "@echo off\necho ok\n",
        "config.example.json": json.dumps({"simulation": True, "api_key": ""}, indent=2),
        "ai/__init__.py": "",
        "ai/heuristics.py": "STAGE = 'BUSCAR'\n",
        "ai/percept.py": "PERCEPT = True\n",
        "ai/vision.py": "VISION = True\n",
        "ai/perception.py": "PERCEPTION = True\n",
        "ai/profiles.py": "PROFILES = {}\n",
        "ai/calibration.py": "CAL = True\n",
        "ai/transforms.py": "TRANS = True\n",
        "ai/preprocess.py": "PREP = True\n",
        "ai/color_robusto.py": "COLOR_ROBUSTO = True\n",
        "ai/color_check.py": "COLOR_CHECK = True\n",
        "ai/cnn_classifier.py": "CNN = True\n",
        "ai/classifier.py": "CLF = True\n",
        "ai/cnn_provider.py": "PROV = True\n",
        "ai/shape_consensus.py": "CONS = True\n",
        "ai/fuzzy.py": "FUZZY = True\n",
        "ai/fuzzy_rules.py": "RULES = []\n",
        "app/__init__.py": "",
        "app/vision_config.py": "VC = True\n",
        "app/motion_policy.py": "MP = True\n",
        "app/grip_geometry.py": "GG = True\n",
        "control/__init__.py": "",
        "control/autonomy.py": "AUTO = True\n",
        "control/safety.py": "SAFE = True\n",
        "control/arm_sequence.py": "ARM = True\n",
        "hardware/__init__.py": "",
        "ui/__init__.py": "",
        "dataset/__init__.py": "",
        "dataset/capture.py": "CAPTURE = True\n",
        "simulation/__init__.py": "",
        "simulation/world.py": "WORLD = True\n",
        "training/__init__.py": "",
        "training/model.py": "MODEL = True\n",
        "scripts/train_cnn.py": "TRAIN = True\n",
        "scripts/eval_cnn.py": "EVAL = True\n",
        "scripts/export_fuzzy_curves.py": "CURVES = True\n",
        "scripts/demo_simulacion.py": "DEMO = True\n",
        "scripts/campana_simulacion.py": "CAMP = True\n",
        "scripts/run_simulated_cycle.py": "CYCLE = True\n",
        "tests/__init__.py": "",
        "calibration/hardware.compartido.json": json.dumps({"servo_pins": {"garra": 21}}),
        "firmware/README.md": "# Firmware\n",
        "firmware/Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino": (
            'const char* CAMERA_SSID = "RED_CAMARA_DEFAULT";\n'
            'const char* CAMERA_PASSWORD = "ClaveWifiSecreta123";\n'
            'const char* API_KEY = "";\n'
            "void setup() {}\n"
        ),
        "docs/ARQUITECTURA.md": "# Arq\n",
        "docs/CALIBRACION_FISICA_2026_12_02.md": "# Cal\n",
        "docs/CONTRATO_API.md": "# API\n",
        "docs/PLAN_DE_PRUEBAS_FISICAS.md": "# Plan\n",
        "docs/HEURISTICA_Y_SIMULACION.md": "# Heur\n",
        "docs/AUTONOMIA_RUNNER.md": "# Runner\n",
        "docs/CALIBRACION_HSV.md": "# HSV\n",
        "docs/VISION_Y_DATASET_FASE03.md": "# Vis\n",
        "docs/HSV_MEJORES_PRACTICAS.md": "# HSV BP\n",
        "docs/CNN.md": "# CNN\n",
        "docs/CNN_FORMA_COLOR.md": "# CNN FC\n",
        "docs/LOGICA_DIFUSA.md": "# Fuzzy\n",
        "docs/SIMULACION_E2E_FINAL.md": "# Sim E2E\n",
        "docs/PARAMETROS_GARRA_Y_MOVIMIENTO.md": "# Param\n",
        "docs/ENTREGA.md": "# Entrega\n",
        "evidencias/README.md": "# Evidencias\n",
        "evidencias/fase15_M15/campana_base.md": "# Sim\n",
        "evidencias/fase15_M15/gigante.json": "x" * 2048,
        "evidencias/fase12_parametros/resumen.md": "# M10\n",
        "evidencias/fase05e/galerias/no_incluir.png": "fake-png",
        "evidencias/respaldo.zip": "fake-zip",
        "recursos/historico/viejo.py": "OLD = True\n",
        "firmware/historico_recuperado/old.ino": "void setup() {}\n",
    }

    for rel, content in files.items():
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    # Copiar mapa y plantilla reales del repo para validar compatibilidad real
    (repo / "entrega").mkdir(parents=True, exist_ok=True)
    mapa_data = json.loads((ROOT / "entrega" / "mapa_entrega.json").read_text(encoding="utf-8"))
    mapa_data["evidencias_max_file_bytes"] = 1024  # tope bajo para probar omisión de gigante.json
    (repo / "entrega" / "mapa_entrega.json").write_text(
        json.dumps(mapa_data, indent=2), encoding="utf-8"
    )
    (repo / "entrega" / "README_plantilla.txt").write_text(
        (ROOT / "entrega" / "README_plantilla.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Archivo local privado NO versionado (debe excluirse siempre)
    (repo / "config.local.json").write_text(
        json.dumps({"api_key": "SuperSecretLocalKey99999"}), encoding="utf-8"
    )
    (repo / "autonomy.local.json").write_text('{"armed": false}', encoding="utf-8")

    _git(repo, "add", "-A")
    # Des-indexar archivos locales para simular estado real (y también probar exclusión si estuvieran)
    _git(repo, "reset", "--", "config.local.json", "autonomy.local.json")
    _git(repo, "commit", "-m", "init sintético")
    return repo


def _create_synthetic_data_root(
    base: Path,
    *,
    include_keras: bool = True,
    include_h5: bool = True,
    include_split: bool = True,
) -> tuple[Path, Path, Path]:
    """Crea un data-root sintético con dataset/ y models/current/."""
    data_root = base / "data_root"
    ds = data_root / "dataset"
    (ds / "images" / "cubo" / "sesion_01").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "cilindro" / "sesion_11").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "cubo" / "sesion_12").mkdir(parents=True, exist_ok=True)
    (ds / "images" / "no_objetivo" / "sesion_01").mkdir(parents=True, exist_ok=True)
    (ds / "derived" / "cubo" / "sesion_01").mkdir(parents=True, exist_ok=True)
    (ds / "metadata").mkdir(parents=True, exist_ok=True)

    img1 = "images/cubo/sesion_01/foto_01.png"
    img2 = "images/cilindro/sesion_11/foto_02.png"
    img3 = "images/cubo/sesion_12/foto_03.png"  # sesión nueva no presente en split_sessions.json
    img_neg = "images/no_objetivo/sesion_01/neg_01.png"
    img_rej = "images/cubo/sesion_01/rechazada_01.png"
    crop1 = "derived/cubo/sesion_01/crop_01.png"

    for rel, payload in (
        (img1, b"\x89PNG\r\n\x1a\nCUBO_ROJO"),
        (img2, b"\x89PNG\r\n\x1a\nCILINDRO_ROJO"),
        (img3, b"\x89PNG\r\n\x1a\nCUBO_AZUL"),
        (img_neg, b"\x89PNG\r\n\x1a\nNEGATIVO"),
        (img_rej, b"\x89PNG\r\n\x1a\nRECHAZADA"),
        (crop1, b"\x89PNG\r\n\x1a\nDERIVADO"),
    ):
        (ds / rel).write_bytes(payload)

    manifest_rows = [
        {"image": img1, "source": "camara_real", "shape": "cubo", "color": "rojo", "session": "sesion_01", "captured_utc": "2026-11-30T00:00:00Z"},
        {"image": img2, "source": "camara_real", "shape": "cilindro", "color": "rojo", "session": "sesion_11", "captured_utc": "2026-12-02T00:00:00Z"},
        {"image": img3, "source": "camara_real", "shape": "cubo", "color": "azul", "session": "sesion_12", "captured_utc": "2026-12-03T00:00:00Z"},
        {"image": img_neg, "source": "camara_real", "shape": "no_objetivo", "color": "sin_color", "session": "sesion_01", "captured_utc": "2026-11-30T00:01:00Z"},
        {"image": img_rej, "source": "camara_real", "shape": "cubo", "color": "rojo", "session": "sesion_01", "captured_utc": "2026-11-30T00:02:00Z"},
    ]
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(manifest_rows[0]))
    w.writeheader()
    w.writerows(manifest_rows)
    (ds / "metadata" / "manifest.csv").write_text(buf.getvalue(), encoding="utf-8")

    sidecar = [
        {"original": img1, "source": "camara_real", "shape": "cubo", "color": "rojo", "session": "sesion_01", "review": "aceptada", "crop": crop1},
        {"original": img2, "source": "camara_real", "shape": "cilindro", "color": "rojo", "session": "sesion_11", "review": "aceptada", "crop": None},
        {"original": img3, "source": "camara_real", "shape": "cubo", "color": "azul", "session": "sesion_12", "review": "aceptada", "crop": None},
        {"original": img_neg, "source": "camara_real", "shape": "no_objetivo", "color": "sin_color", "negative_kind": "fondo", "session": "sesion_01", "review": "aceptada", "crop": None},
        {"original": img_rej, "source": "camara_real", "shape": "cubo", "color": "rojo", "session": "sesion_01", "review": "rechazada", "crop": None},
    ]
    (ds / "metadata" / "vision_v2.jsonl").write_text(
        "\n".join(json.dumps(x) for x in sidecar) + "\n", encoding="utf-8"
    )
    reviews = {
        img1: {"state": "aceptada"},
        img2: {"state": "aceptada"},
        img3: {"state": "aceptada"},
        img_neg: {"state": "aceptada"},
        img_rej: {"state": "rechazada"},
    }
    (ds / "metadata" / "reviews.json").write_text(json.dumps(reviews), encoding="utf-8")

    if include_split:
        split_payload = {
            "schema_version": 2,
            "valid": True,
            "training_ready": True,
            "mode": "bloques",
            "sessions": {"sesion_01": "train", "sesion_11": "test_externa"},
            "items": [
                {"image": img1, "subset": "train"},
                {"image": img_neg, "subset": "train"},
            ],
        }
        (ds / "metadata" / "split_sessions.json").write_text(
            json.dumps(split_payload), encoding="utf-8"
        )

    modelo_dir = data_root / "models" / "current"
    modelo_dir.mkdir(parents=True, exist_ok=True)
    if include_keras:
        (modelo_dir / "modelo.keras").write_bytes(b"FAKE_KERAS_MODEL_BYTES")
    if include_h5:
        (modelo_dir / "pesos.weights.h5").write_bytes(b"FAKE_H5_WEIGHTS_BYTES")
    (modelo_dir / "model.onnx").write_bytes(b"FAKE_ONNX_BYTES")
    (modelo_dir / "classes.json").write_text(
        json.dumps({"shapes": ["cubo", "cilindro", "prisma_triangular", "no_objetivo"]}),
        encoding="utf-8",
    )
    # Archivos que deben quedar excluidos aunque existan dentro de modelo_dir
    (modelo_dir / "_cache_recortes").mkdir(exist_ok=True)
    (modelo_dir / "_cache_recortes" / "cache.npy").write_bytes(b"CACHE")
    (modelo_dir / "backup.zip").write_bytes(b"ZIP")

    return data_root, ds, modelo_dir


class TestBuildDelivery(unittest.TestCase):
    def test_build_structure_copies_extras_missing_determinism_and_oversize(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _create_synthetic_repo(base)
            data_root, ds, modelo_dir = _create_synthetic_data_root(base)
            out1 = base / "out1" / "RobotInteligente4WD.zip"
            out2 = base / "out2" / "RobotInteligente4WD.zip"
            extras = base / "aportes_vacios"

            res1 = bd.build_delivery(
                code_root=repo,
                dataset_root=ds,
                modelo_dir=modelo_dir,
                extras_dir=extras,
                out_path=out1,
                mapa_path=repo / "entrega" / "mapa_entrega.json",
            )
            res2 = bd.build_delivery(
                code_root=repo,
                dataset_root=ds,
                modelo_dir=modelo_dir,
                extras_dir=extras,
                out_path=out2,
                mapa_path=repo / "entrega" / "mapa_entrega.json",
            )

            # Determinismo exacto: mismo SHA-256 del ZIP en dos corridas consecutivas
            self.assertEqual(res1.zip_sha256, res2.zip_sha256)
            self.assertTrue(out1.is_file())
            self.assertTrue(res1.report_path.is_file())

            with zipfile.ZipFile(out1, "r") as zf:
                names = set(zf.namelist())
                top_dirs = sorted({n.split("/", 1)[0] for n in names if "/" in n})
                self.assertEqual(tuple(top_dirs), bd.RUBRIC_TOP_DIRS)

                code_subs = sorted(
                    {
                        n.split("/", 2)[1]
                        for n in names
                        if n.startswith("03_Codigos_Fuente/") and len(n.split("/")) >= 3
                    }
                )
                self.assertEqual(tuple(code_subs), bd.RUBRIC_CODE_SUBDIRS)
                self.assertIn("README.txt", names)
                self.assertIn("MANIFEST_ENTREGA.json", names)
                self.assertIn("SHA256SUMS.txt", names)

                # Copias 01..04 idénticas por SHA-256 a 05
                for sub in bd.RUBRIC_CODE_SUBDIRS[:4]:
                    self.assertIn(f"03_Codigos_Fuente/{sub}/LEEME_PARCIAL.txt", names)
                    prefix = f"03_Codigos_Fuente/{sub}/"
                    for name in names:
                        if name.startswith(prefix) and not name.endswith("LEEME_PARCIAL.txt"):
                            rel = name[len(prefix):]
                            orig_05 = f"03_Codigos_Fuente/05_Integracion_del_Sistema/{rel}"
                            self.assertIn(orig_05, names)
                            self.assertEqual(
                                hashlib.sha256(zf.read(name)).hexdigest(),
                                hashlib.sha256(zf.read(orig_05)).hexdigest(),
                            )

                # Exclusiones de seguridad, históricos, galerías, zips y cachés
                self.assertFalse(any("config.local.json" in n for n in names))
                self.assertFalse(any("autonomy.local.json" in n for n in names))
                self.assertFalse(any("fase05e/galerias" in n for n in names))
                self.assertFalse(any(n.endswith(".zip") for n in names))
                self.assertFalse(any("_cache_recortes" in n for n in names))
                self.assertFalse(any("recursos/historico" in n for n in names))
                self.assertFalse(any("firmware/historico_recuperado" in n for n in names))

                # Tope de tamaño en evidencias: gigante.json omitido, campana_base.md incluido
                self.assertIn("05_Evidencias/fase15_M15/campana_base.md", names)
                self.assertNotIn("05_Evidencias/fase15_M15/gigante.json", names)

                # Firmware saneado en el ZIP sin modificar el repo original
                fw_zip = zf.read(
                    "03_Codigos_Fuente/05_Integracion_del_Sistema/firmware/Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino"
                ).decode("utf-8")
                self.assertIn("<<PON_AQUI_TU_CAMERA_SSID>>", fw_zip)
                self.assertIn("<<PON_AQUI_TU_CAMERA_PASSWORD>>", fw_zip)
                self.assertNotIn("ClaveWifiSecreta123", fw_zip)
                self.assertIn(
                    "03_Codigos_Fuente/05_Integracion_del_Sistema/firmware/Robot4WD_Firmware_V1/LEEME_FIRMWARE.txt",
                    names,
                )
                fw_disk = (
                    repo / "firmware" / "Robot4WD_Firmware_V1" / "Robot4WD_Firmware_V1.ino"
                ).read_text(encoding="utf-8")
                self.assertIn("ClaveWifiSecreta123", fw_disk)

                # Dataset: solo aceptadas camara_real (4 de 5; rechazada y derivado excluidos)
                self.assertEqual(res1.dataset_counts["total_aceptadas"], 4)
                self.assertFalse(any("rechazada_01" in n for n in names))
                self.assertFalse(any("crop_01" in n for n in names))

                # CSV efectivo: sesion_12 sin división queda vacía sin fallar
                csv_text = zf.read("04_Dataset_y_Modelo_Entrenado/etiquetas_efectivas.csv").decode("utf-8")
                rows = list(csv.DictReader(io.StringIO(csv_text)))
                self.assertEqual(len(rows), 4)
                s12_rows = [r for r in rows if r["sesion"] == "sesion_12"]
                self.assertEqual(len(s12_rows), 1)
                self.assertEqual(s12_rows[0]["subconjunto_division"], "")

                readme_ds = zf.read("04_Dataset_y_Modelo_Entrenado/README_DATASET.txt").decode("utf-8")
                self.assertIn("sesion_11", readme_ds)
                self.assertIn("sesion_10", readme_ds)
                self.assertIn("sesion_12", readme_ds)

                # Marcadores FALTA_* cuando no hay aportes externos
                for marker in (
                    "01_Documentacion/FALTA_DOCUMENTACION_PDF.txt",
                    "02_Diagramas_y_Esquematicos/FALTA_DIAGRAMAS.txt",
                    "06_Presentacion/FALTA_PRESENTACION.txt",
                    "05_Evidencias/FALTA_EVIDENCIAS_FISICAS.txt",
                    "05_Evidencias/FALTA_LINK_VIDEO.txt",
                    "05_Evidencias/LINK_VIDEO.txt",
                ):
                    self.assertIn(marker, names)
                self.assertEqual(len(res1.missing_extras), 5)

    def test_fails_when_keras_or_h5_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _create_synthetic_repo(base)
            _, ds, modelo_no_keras = _create_synthetic_data_root(base / "a", include_keras=False, include_h5=True)
            with self.assertRaises(bd.DeliveryError) as ctx1:
                bd.build_delivery(
                    code_root=repo,
                    dataset_root=ds,
                    modelo_dir=modelo_no_keras,
                    extras_dir=base / "extras",
                    out_path=base / "out1.zip",
                    mapa_path=repo / "entrega" / "mapa_entrega.json",
                )
            self.assertIn(".keras", str(ctx1.exception))

            _, ds2, modelo_no_h5 = _create_synthetic_data_root(base / "b", include_keras=True, include_h5=False)
            with self.assertRaises(bd.DeliveryError) as ctx2:
                bd.build_delivery(
                    code_root=repo,
                    dataset_root=ds2,
                    modelo_dir=modelo_no_h5,
                    extras_dir=base / "extras",
                    out_path=base / "out2.zip",
                    mapa_path=repo / "entrega" / "mapa_entrega.json",
                )
            self.assertIn(".h5", str(ctx2.exception))

    def test_scanner_detects_secrets_without_printing_values(self):
        secret_api = "MI_CLAVE_SECRETA_REAL_987654321"
        secret_wifi = "ContrasenaWifiSuperSecreta42"
        secret_ssid = "MiRedPrivadaCasa"

        findings_py = bd.scan_text_for_secrets(
            f'CONFIG = {{"api_key": "{secret_api}"}}\n',
            "app/leaked.py",
        )
        self.assertTrue(any(f["type"] == "api_key_no_vacia" for f in findings_py))
        self.assertNotIn(secret_api, json.dumps(findings_py))

        findings_ino = bd.scan_text_for_secrets(
            f'const char* CAMERA_SSID = "{secret_ssid}";\n'
            f'const char* CAMERA_PASSWORD = "{secret_wifi}";\n',
            "firmware/test.ino",
        )
        self.assertEqual(len(findings_ino), 2)
        self.assertTrue(all(f["type"] == "firmware_ssid_o_credencial" for f in findings_ino))
        serialized = json.dumps(findings_ino)
        self.assertNotIn(secret_wifi, serialized)
        self.assertNotIn(secret_ssid, serialized)

        # Ruta de usuario Windows real debe detectarse; placeholder <usuario> no
        fake_user = "juan" + "perez"
        win_prefix = "C:\\" + "Users\\"
        findings_path = bd.scan_text_for_secrets(
            f"Ruta real: {win_prefix}{fake_user}\\Documents\\x.txt\n"
            f"Ruta ejemplo: {win_prefix}<usuario>\\Documents\\x.txt\n",
            "docs/nota.md",
        )
        self.assertEqual(len(findings_path), 1)
        self.assertEqual(findings_path[0]["line"], 1)
        self.assertEqual(findings_path[0]["type"], "ruta_usuario_windows")
        self.assertNotIn(fake_user, json.dumps(findings_path))

    def test_rejects_zip_when_secret_seeded_in_tracked_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = _create_synthetic_repo(base)
            leaked_value = "ClaveRealFiltradaEnCodigo123456"
            (repo / "app" / "secreto_filtrado.py").write_text(
                f'DATA = {{"api_key": "{leaked_value}"}}\n',
                encoding="utf-8",
            )
            _git(repo, "add", "app/secreto_filtrado.py")
            _git(repo, "commit", "-m", "sembrar secreto")

            _, ds, modelo_dir = _create_synthetic_data_root(base)
            out_zip = base / "out" / "RobotInteligente4WD.zip"

            with self.assertRaises(bd.SecurityRejectionError) as ctx:
                bd.build_delivery(
                    code_root=repo,
                    dataset_root=ds,
                    modelo_dir=modelo_dir,
                    extras_dir=base / "extras",
                    out_path=out_zip,
                    mapa_path=repo / "entrega" / "mapa_entrega.json",
                )

            self.assertFalse(out_zip.exists())
            self.assertIsNotNone(ctx.exception.rejected_path)
            self.assertTrue(ctx.exception.rejected_path.is_file())
            rejected_content = ctx.exception.rejected_path.read_text(encoding="utf-8")
            self.assertNotIn(leaked_value, rejected_content)
            self.assertIn("api_key_no_vacia", rejected_content)


if __name__ == "__main__":
    unittest.main()
