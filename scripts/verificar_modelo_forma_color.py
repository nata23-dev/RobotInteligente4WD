"""Verifica que la APLICACIÓN carga el modelo de forma y color y qué muestra la pestaña.

Entorno de la aplicación (sin TensorFlow):

    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe scripts\\verificar_modelo_forma_color.py

1. Carga ``models/current`` con ``ai.cnn_provider.load_shape_provider`` y la
   configuración de autonomía POR DEFECTO (no lee ni escribe ``autonomy.local.json``).
2. Pasa al proveedor real unos recortes de la caché local de recortes
   (``models/_cache_recortes``, ignorada por Git) como fotogramas consecutivos
   del mismo track (consenso 3/5) y recoge el texto que la pestaña Automático
   mostraría (``AutomaticTab.cnn_text``/``target_shape_text``, sin Tk).
3. Muestra el caso sin modelo («Sin modelo CNN») y un caso con pocos fotogramas
   (consenso aún no alcanzado: sin etiqueta compuesta).

No es una evaluación: el modelo final se entrenó con TODAS las fotos aceptadas
(incluidas estas). Solo comprueba la capa de presentación. Sin vídeo en vivo,
sin robot y sin conexión de red. Escribe un JSON pequeño sin rutas de fotos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tab(provider):
    from ui.tabs.automatico import AutomaticTab

    tab = AutomaticTab.__new__(AutomaticTab)  # solo los métodos de texto, sin Tk
    tab.app = SimpleNamespace(shape_provider=provider)
    return tab


def _frames(provider, sample, frames, generation):
    """``frames`` fotogramas del mismo recorte (contexto de la caché) para el track 1."""
    from app.autonomy_integration import ShapeInputs
    from app.contracts import ObservationIdentity

    image = sample.context
    cx, cy = sample.context_origin
    x, y, w, h = sample.box
    box = (int(x - cx), int(y - cy), int(w), int(h))
    shape = None
    for fid in range(1, frames + 1):
        ident = ObservationIdentity(generation, fid, 0, time.monotonic(), "camara_real")
        det = SimpleNamespace(box=box, track_id=1, valid=True, area=float(w * h),
                              color=sample.color if sample.color != "sin_color" else None)
        shape = provider(ShapeInputs(ident, SimpleNamespace(objects=(det,)), None, image))
        shape = shape.get(1)
    return shape


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verificación de carga y textos (M2d)")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "evidencias" / "fase05d" / "verificacion_app.json")
    parser.add_argument("--sesion", default="sesion_10")
    parser.add_argument("--solo-carga", action="store_true",
                        help="Carga y textos sin consenso, sin necesitar caché ni fotos")
    args = parser.parse_args(argv)

    from ai.cnn_provider import load_shape_provider
    from app import autonomy_config
    from app.autonomy_integration import NoModelShapes
    from app.vision_config import defaults as vision_defaults
    from training.crop_cache import load_cache

    cfg = autonomy_config.defaults()
    cfg["classifier"]["model_dir"] = str(Path(args.models_dir) / "current")
    provider, note = load_shape_provider(cfg, ROOT, vision_config=vision_defaults)
    out = {"nota_carga": note, "proveedor": type(provider).__name__,
           "nivel_de_evidencia": ("probado offline con el proveedor y los textos de la pestaña "
                                  "Automático (sin Tk, sin vídeo en vivo, sin robot); NO es una "
                                  "evaluación: el modelo final vio estas fotos"),
           "sin_modelo": {"cnn_text": _tab(NoModelShapes()).cnn_text(),
                          "target_shape_text": _tab(NoModelShapes()).target_shape_text(
                              "Sin modelo CNN", 1)}}
    if provider.source != "cnn":
        out["error"] = "la aplicación no cargó el modelo"
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 2
    out["describe"] = provider.describe()
    out["cnn_text"] = _tab(provider).cnn_text()
    if args.solo_carga:
        out['nivel_de_evidencia'] = ('Carga del proveedor real y textos sin consenso, sin caché, '
                                    'sin cámara, sin robot; no evalúa exactitud ni consenso con video')
        provider.consensus.reset()
        # Un fotograma sintético nunca alcanza el consenso 3/5. Recorre la vía
        # real de presentación también en modelos sin cabeza de color.
        import numpy as np
        from app.autonomy_integration import describe_shape
        sample = SimpleNamespace(context=np.full((96, 96, 3), 100, np.uint8),
                                 context_origin=(0, 0), box=(24, 24, 40, 40), color='rojo')
        shape = _frames(provider, sample, 1, 'm11-fixture-sin-consenso')
        text = _tab(provider).target_shape_text(describe_shape(shape), 1)
        out["sin_consenso"] = text
        if "%" in text or "sin confirmar" not in text.lower():
            raise RuntimeError(f"Texto sin consenso incoherente: {text}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False))
        return 0
    caches = sorted((Path(args.models_dir) / "_cache_recortes").glob("*/muestras.json"),
                    key=lambda p: p.stat().st_mtime)
    if not caches:
        out["error"] = "sin caché de recortes local"
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 2
    build = load_cache(caches[-1].parent)
    wanted = ["cubo rojo", "cilindro verde", "prisma_triangular azul", "cilindro azul",
              "no_objetivo"]
    casos = []
    for combo in wanted:
        pool = [s for s in build.samples if s.session == args.sesion and
                (("no_objetivo" if s.label == "no_objetivo" else f"{s.label} {s.color}") == combo)]
        if not pool:
            casos.append({"combinacion": combo, "resultado": "sin recortes en la sesión"})
            continue
        sample = pool[len(pool) // 2]
        provider.consensus.reset()
        shape = _frames(provider, sample, 5, f"verif-{combo}")
        casos.append({"combinacion_verdadera": combo, "fotogramas": 5,
                      "estado_consenso": getattr(shape, "state", None),
                      "texto_pestana": _tab(provider).target_shape_text(
                          f"{getattr(shape, 'label', '')} · CNN {provider.model.version}", 1)})
    provider.consensus.reset()
    sample = next(s for s in build.samples if s.session == args.sesion and s.label == "cubo")
    shape = _frames(provider, sample, 2, "verif-pocos")
    casos.append({"combinacion_verdadera": "cubo (2 fotogramas: consenso 3/5 no alcanzado)",
                  "estado_consenso": getattr(shape, "state", None),
                  "texto_pestana": _tab(provider).target_shape_text("", 1)})
    out["casos"] = casos
    out["acuerdo_cnn_hsv"] = provider.agreement_summary()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
