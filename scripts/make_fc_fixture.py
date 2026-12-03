r"""Regenera el fixture SINTÉTICO de la CNN de forma y color (M2d). Solo ``.venv-train``.

    C:\RobotInteligente4WD\.venv-train\Scripts\python.exe scripts\make_fc_fixture.py

Escribe ``tests/fixtures/cnn_forma_color_fixture/`` (figuras dibujadas; nunca el
dataset real) e imprime la paridad Keras ↔ ONNX/NumPy de las dos cabezas.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from training.fixture import make_fc_fixture

    report = make_fc_fixture(ROOT / "tests" / "fixtures" / "cnn_forma_color_fixture")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = report["onnx"]["max_abs_delta"] <= 1e-6 and report["npz"]["max_abs_delta"] <= 1e-6
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
