# Evidencias M3 — Lógica difusa (29/11/2026)

Todo es **software**: datos sintéticos, sin hardware, sin red y sin dataset. Nada de esta carpeta
es una prueba física ni una calibración.

- `baseline_checks/`: suite completa antes de editar (`scripts/check_software.py`), 447/447, base
  `e3bd85a`.
- `final_checks/`: suite completa después (497/497 = 447 previas + 50 de `tests/test_fuzzy.py`),
  `compileall.txt` (vacío = sin errores) y `pip_check.txt`. La auditoría de publicación se guarda
  como `auditoria_publicacion.json`.
- `curvas/`: salida de `scripts/export_fuzzy_curves.py` con la configuración por defecto (valores
  iniciales **sin calibrar**) y topes/mínimos **sintéticos de ilustración** (`caps.max_ms = 700`,
  `min_effective_ms = 50` para todos los patrones). Reproducible byte a byte; `manifiesto.json`
  lista el SHA-256 de cada archivo. Los CSV son la vista tabular de cada SVG.

Reproducir:

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\export_fuzzy_curves.py
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\check_software.py --output evidencias\fase06_M3\final_checks
```

Documento normativo del módulo: `docs/LOGICA_DIFUSA.md`.
