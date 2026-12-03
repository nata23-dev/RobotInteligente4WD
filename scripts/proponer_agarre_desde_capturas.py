"""Propone ``x_target``, ``grip_roi`` y ``size_norm_grip`` desde capturas medidas (M10).

Lee un JSON con las capturas del procedimiento
``docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`` (cada figura en la punta de
la garra, base a 75°, 3 capturas por figura) y muestra la propuesta. **No
modifica ninguna configuración**: los valores se revisan y se guardan a mano.

Uso::

    python scripts/proponer_agarre_desde_capturas.py capturas_agarre.json [--margen 0.03]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.grip_geometry import propose  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capturas", type=Path, help="JSON: {\"capturas\": [...]} o lista")
    parser.add_argument("--margen", type=float, default=0.03)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = json.loads(args.capturas.read_text(encoding="utf-8-sig"))
    captures = data["capturas"] if isinstance(data, dict) else data
    print(json.dumps(propose(captures, args.margen), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
