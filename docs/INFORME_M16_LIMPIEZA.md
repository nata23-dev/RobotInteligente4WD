# Informe M16 — Limpieza segura y orden del repositorio

**Fecha:** 03/12/2026 · **Rama:** `feat/fase-16-limpieza` (base `origin/feat/fase-09-integracion`, commit `1c44dea`) · **Entorno:** PC2 sin dataset real local adicional, Python 3.12.13 (`.venv`).

> **Alcance conservador:** sin cambios de lógica, seguridad, firmware, configuración, dependencias ni pruebas existentes. No se tocaron `ai/vision.py`, `ai/perception*`, `app/vision_config.py`, `training/`, `colab/`, `README.md`, `scripts/build_delivery.py` ni `entrega/`.

---

## 1. Qué se retiró y evidencia de cero referencias activas

Se retiraron únicamente los **3 archivos** de la sección «Seguro de retirar» de `docs/INFORME_CODIGO_NO_USADO.md` (M15) autorizados en el alcance de M16:

1. `ai/classifier.py`
2. `scripts/benchmark_capture_audit.py`
3. `scripts/validate_video_pipeline.py`

### Comandos de verificación previos al retiro y resultados

- `git grep -n -E "ai[/\.]classifier|classifier\.py|benchmark_capture_audit|validate_video_pipeline|PendingClassifier|ShapeClassifier" -- .`
- `git grep -n -E "classifier\.py|ai/classifier|benchmark_capture|validate_video" -- docs/ README.md *.bat *.json tests/`

Resultados:
- **`ai/classifier.py`** (`Classifier`, `PendingClassifier`, `ShapeClassifier`): **0** importaciones o referencias en código de producción (`app/`, `ai/`, `control/`, `hardware/`, `ui/`, `simulation/`), **0** en `scripts/`, **0** en `training/`, **0** en `tests/`, **0** en `*.bat` y **0** en `*.json`. Las únicas menciones en texto corresponden a registros históricos (`ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`, `docs/INFORME_CODIGO_NO_USADO.md`, `docs/plan/`, `docs/prompts/`, `recursos/historico/`, `recursos/herramientas_historicas/`) y la tabla histórica de propiedad del plan v2 §6 reproducida en `docs/CONTRATOS_INTEGRACION.md:418`, los cuales se conservaron intactos como registro.
- **`scripts/benchmark_capture_audit.py`**: **0** referencias en todo el repositorio fuera de `docs/INFORME_CODIGO_NO_USADO.md:21`.
- **`scripts/validate_video_pipeline.py`**: **0** referencias en todo el repositorio fuera de `docs/INFORME_CODIGO_NO_USADO.md:22`.

---

## 2. Qué se dejó y por qué

- **`ai/vision.py::Vision` y `LatestObservation`:** aunque figuran como «seguro de retirar» en M15, `ai/vision.py` está explícitamente prohibido en M16 para evitar conflictos con agentes en paralelo.
- **Todo lo clasificado en M15 como «Retirar después de validar en físico»:** `hardware/camera_controls.py`, `scripts/diagnose_video.py`, `scripts/diagnose_communications.py`, `app/grip_geometry.py`, `scripts/proponer_agarre_desde_capturas.py`, `scripts/calibrar_hsv_dataset.py`, `scripts/audit_hsv_dataset.py`, `scripts/pulse_calibration.py` y los perfiles heredados en `ai/heuristics.py` (dependen de validación física pendiente).
- **Todo lo clasificado en M15 como «Conservar (evidencia/pruebas)»:** `ai/heuristics.py::Stage`, `app/contract_adapters.py::observation_with_classification`, `simulation/alignment.py`, `simulation/campaign.py`, `scripts/run_simulated_cycle.py`, `scripts/demo_simulacion.py`, `scripts/validate_phase03*.py`, `scripts/export_fuzzy_curves.py`, `scripts/check_software.py`, `scripts/audit_publication.py`, `training/**`, utilidades de dataset y materiales.
- **Documentación histórica:** `docs/historico/`, `docs/prompts/`, `docs/plan/`, bitácoras y relevos se conservan como trazabilidad.

---

## 3. Hallazgos de higiene del repositorio (solo lectura)

### 3.1 Auditoría automatizada (`scripts/audit_publication.py`)
- Resultado: `success: true`, `commits_scanned: 84`, `unique_blobs_scanned: 1515`, `findings: []`.
- Limitación declarada: al ejecutarse en PC2 sin archivos `*.local.json` presentes, no dispone de la lista local de credenciales conocidas de PC1; sí valida rutas privadas y reglas de la política colaborativa vigente (`docs/consolidacion/POLITICA_PUBLICACION.md`).

### 3.2 Revisión de `git ls-files` (1232 archivos antes del retiro; 44,14 MB totales rastreados)
- **Secretos y credenciales:** 0 tokens/claves reales detectados en archivos rastreados. Los literales en `firmware/**` y `recursos/historico/**` son placeholders saneados (`""` o `"CREDENCIAL_LOCAL_NO_PUBLICADA"`) o SSIDs genéricos (`ESP32CAM-CARRO`, `Robot4WD_Diagnostico`); en `tests/` solo hay cadenas sintéticas de prueba.
- **Archivos privados locales (`*.local.*`, `.venv*`, `.tools/`, `referencias_locales/`, `.env`, `*.zip`):** 0 archivos rastreados en Git.
- **Modelos en `models/`:** solo `models/.gitkeep` (sin modelos exploratorios ni `models/current/`). Los únicos `.onnx`/`.npz` rastreados son los fixtures sintéticos en `tests/fixtures/cnn_fixture/` y `tests/fixtures/cnn_forma_color_fixture/`.
- **Dataset y evidencias versionados (autorizados por política colaborativa vigente desde 29/11/2026):**
  - `evidencias/`: 458 archivos (22,67 MB). El archivo más grande del repositorio es `evidencias/fase04_M0/inventario_real/contactos/sesion_01__cubo.png` (1,69 MB); todos muy por debajo del aviso de 50 MiB de GitHub.
  - `dataset/`: 425 archivos (16,61 MB), incluyendo `dataset/images/` (251), `dataset/derived/` (161) y `dataset/metadata/` (3). Conviene tener presente que estas sesiones de dataset están dentro del repositorio Git según `docs/consolidacion/POLITICA_PUBLICACION.md`.
- **Rutas absolutas de usuario encontradas en texto rastreado (no modificadas):**
  - `docs/RELEVO_M10.md:73` (ruta bajo `C:/Users/...` en un comando de scratchpad).
  - `docs/RELEVO_M2e.md:4` (ruta bajo `C:\Users\...` al prompt de origen en Downloads).

### 3.3 Propuestas para `.gitignore` (no aplicadas)
`.gitignore` cubre adecuadamente los archivos locales conocidos, entornos `.venv/`/`.venv-train/`, `.tools/`, `referencias_locales/`, `*.zip` y carpetas exploratorias de `models/`. Como mejora opcional futura (a validar antes de aplicar):
- `*.local.json` (patrón genérico adicional a `config/ui/vision_profiles/autonomy.local.json`).
- `.venv*/` (patrón genérico adicional a `.venv/` y `.venv-train/`).
- `entrega/` (solo si los artefactos empaquetados por `scripts/build_delivery.py` deben quedar siempre fuera de Git; confirmar con la rama de entrega).
- `*.bak`, `*.orig`, `*~`, `Thumbs.db`, `.DS_Store`.

---

## 4. Coherencia de comandos en `.bat` y `docs/`

Comprobación sobre `INICIAR_APLICACION.bat`, `INSTALAR.bat` y todos los `.md` de `docs/`:
- **`INICIAR_APLICACION.bat`:** coherente (`main.py %*` acepta `--simulacion`, `--real`, `--smoke-ui`). Verificado en ejecución con `--simulacion --smoke-ui`.
- **`INSTALAR.bat`:** coherente con `requirements.txt` y Python 3.12 x64 vía `py -3.12` o `.runtime\python.exe`. *Observación de entorno:* en máquinas donde Python 3.12 esté gestionado únicamente por `uv` (sin instalador de python.org registrado en el lanzador `py`), `py -3.12` no lo detecta y se requiere `python -m venv .venv` + instalación de `requirements.txt`.
- **Scripts y banderas citados en `docs/`:** 0 banderas inexistentes en scripts del repositorio; 0 enlaces Markdown rotos en `docs/*.md` (y 50/50 enlaces válidos en el nuevo `docs/INDICE.md`).
- **Comando/ruta no reproducible fuera de PC1 encontrado (sin modificar código funcional):**
  - `docs/AUDITORIA_CAMARA_DATASET_2026_12_03.md:475`: cita `& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' 'C:\RobotInteligente4WD_wt\auditoria_camera_evidencias\run_release_checks.py'`, un driver externo fuera de Git que no existe en el repositorio (documentado allí como externo a Git, pero roto como comando portable). En esa misma sección (líneas 420–430, 447–450) y en `docs/CALIBRACION_FISICA_2026_12_02.md` (líneas 146, 158) se usan rutas absolutas de PC1 (`C:\RobotInteligente4WD\...`).

---

## 5. Verificación (antes / después)

| Comprobación | Antes del retiro | Después del retiro | Nivel de evidencia |
|---|---|---|---|
| `scripts/check_software.py` | 1147 ejecutadas, 1129 pasadas, 0 fallos, 0 errores, 18 omitidas (`424,36 s`) | 1147 ejecutadas, 1129 pasadas, 0 fallos, 0 errores, 18 omitidas (`443,42 s`) | Probado con fixtures y simulación (sin hardware real) |
| `python -m compileall -q -x "(\.venv\|\.git)" .` | — | Código de salida `0` | Revisado / compilado |
| `INICIAR_APLICACION.bat --simulacion --smoke-ui` | — | Código de salida `0` (`GUI: cuatro pestañas, Automático principal, inicio desarmado; simulación`) | Probado en simulación |
| `scripts/demo_simulacion.py` | — | Código de salida `0` (`estado=completado`, `entregas={1: 'Cubos'}`, `13,95 s`, STOP GLOBAL `OK`) | Probado en simulación |

---

## 6. Riesgos y qué NO se hizo

- **Riesgos residuales:** muy bajos respecto a los cambios de M16 (solo retiro de 3 archivos sin consumidores y alta de documentación). Persisten los pendientes físicos del robot (P0, calibración de agarre/HFOV/settle, validación en hardware real), que están fuera del alcance de M16.
- **Qué NO se hizo deliberadamente:** no se reescribió historial Git; no se borraron archivos fuera del punto A (ni dataset, ni evidencias, ni archivos clasificados para esperar validación física); no se editó `.gitignore`, `README.md`, `ai/vision.py`, `ai/perception*`, `app/vision_config.py`, `training/`, `colab/`, `scripts/build_delivery.py`, `entrega/`, firmware, configuración ni pruebas; no se tocó `main`.
