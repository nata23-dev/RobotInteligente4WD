# Evidencias M0b — revisión no destructiva de etiquetas

| Carpeta / archivo | Qué demuestra | Nivel de evidencia |
|---|---|---|
| `baseline_checks/` | Suite base **antes** de editar: 190/190 | ejecutado |
| `final_checks/unittest_summary.json`, `unittest.txt` | Suite completa después: 190 base + 68 nuevas | ejecutado |
| `final_checks/auditoria_publicacion.json` | `scripts/audit_publication.py --ref feat/fase-04-revision-etiquetas` (historial + árbol de trabajo) sin hallazgos | ejecutado |
| `equivalencia_split/resultado.json` | `split_sessions.json` **byte a byte idéntico** entre el código base (`git show 73a0ce9:dataset/tools.py`) y el nuevo sin archivo de correcciones (datos sintéticos); mismo resultado en una copia del dataset real; `effective_records` = `review()` en los 250 originales; dataset del worktree intacto (hash + `mtime_ns`) | probado con fixtures sintéticos y sobre copia temporal |
| `demo_copia_temporal/DEMO_COPIA_TEMPORAL.md` | `summary`, `suspects`, `export-template --only-suspects`, `apply` (simulación) sobre una **copia temporal** del dataset del worktree, con el `sospechosas.csv` real de M0 | demostrado sobre copia temporal |
| `capturas_sinteticas/*.png` | Pestaña con **datos sintéticos** (figuras dibujadas): vista general, cola de sospechosas, captura en curso (bloqueo) | probado con fixtures sintéticos |
| `scripts_evidencia/` | Scripts que regeneran lo anterior | — |

Notas:

- El `sospechosas.csv` usado en la demo lo generó M0 sobre este mismo dataset. Se
  comprobó con la instantánea de M0: las 415 entradas de datos coinciden por
  SHA-256 (`instantanea_m0_coincide: true`).
- La demo solo lee y simula (`apply` sin `--yes`). La simulación "mecánica"
  (marca `duplicada_rafaga` en los 4 originales de los pares cubo↔cilindro)
  ilustra el formato del plan: **no es una decisión de etiquetado**.
- **No se revisó ni corrigió ninguna etiqueta real.** La revisión de las 250
  fotos queda pendiente del usuario.

Regenerar (desde la raíz del worktree, con el intérprete del proyecto):

```powershell
$py = "C:\RobotInteligente4WD\.venv\Scripts\python.exe"
& $py evidencias\fase04_M0B\scripts_evidencia\evidencia_m0b.py --base-sha 73a0ce9 `
    --suspects <sospechosas.csv de M0> --snapshot <instantanea.json de M0> --output evidencias\fase04_M0B
& $py evidencias\fase04_M0B\scripts_evidencia\captura_ui_sintetica.py evidencias\fase04_M0B\capturas_sinteticas
& $py scripts\check_software.py --output evidencias\fase04_M0B\final_checks
```
