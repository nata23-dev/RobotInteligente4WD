# M24c · Estructura oficial de entrega

> Rama `feat/app-fisica` · 04/12/2026. Solo se movieron archivos y se ajustaron rutas,
> documentación, arranque y migración. **Sin cambios de lógica, firmware ni parámetros de
> seguridad** (latido 0,25 s, caducidad 1 200 ms, supervisor 0,75 s, límites de servos,
> pulsos ≤ 200 ms en automático, `hardware_allowed`).

## 1. Árbol

| Carpeta | Contenido |
|---|---|
| `01_Documentacion/` | bitácora `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md` y `docs_tecnicos/` (antes `docs/`; el README anterior queda como `docs_tecnicos/README_anterior_29nov.md`) |
| `02_Diagramas_y_Esquematicos/` | diagramas existentes (copias) y `LEEME.md` |
| `03_Codigos_Fuente/01…04/` | solo `LEEME.md` por tema: la rúbrica admite no separar el código si está integrado e identificado; no se duplica código |
| `03_Codigos_Fuente/05_Integracion_del_Sistema/` | la aplicación completa (antes en la raíz), con su paquete `dataset/*.py`, pruebas, firmware, calibración y `logs/` |
| `04_Dataset_y_Modelo_Entrenado/` | archivos reales de `origin/data/dataset-2026-12-04` (ver §3) |
| `05_Evidencias/` | antes `evidencias/` |
| `06_Presentacion/` | `LEEME.md` (falta el PDF) |
| raíz | `README.txt`, `INSTALAR.bat`, `INICIAR_APLICACION.bat`, `MOVER_ARCHIVOS_LOCALES.bat`, `.gitignore`, `.gitattributes`, `AGENTS.md`, `CLAUDE.md` |

**Archivos de agentes.** `AGENTS.md` y `CLAUDE.md` se quedan en la raíz: las herramientas
de agentes los cargan solo desde ahí, y moverlos dejaría sin contexto a los próximos
agentes. `CLAUDE.md` gana una tabla «antes → ahora». Los prompts (`docs/prompts/`,
`docs/plan/`) se movieron junto con `docs/` a `01_Documentacion/docs_tecnicos/` para no
romper sus enlaces relativos.

## 2. Rutas

- `ROOT` de cada módulo sigue siendo la carpeta de la app (no cambió porque todo se movió
  junto). Nuevo `REPO_ROOT = ROOT.parents[1]` en `app/config.py` y en los scripts que
  escriben evidencias; `EVIDENCIAS_DIR = REPO_ROOT / "05_Evidencias"`.
- **Modelo (opción a).** `classifier.model_dir` por defecto =
  `04_Dataset_y_Modelo_Entrenado/modelo_en_uso`, **relativo a la raíz del repositorio**:
  `Application.model_root = REPO_ROOT`. Sigue validado por `_relative_path` (sin `..` ni
  rutas absolutas). No se copia el modelo.
- **Dataset.** `dataset_dir` por defecto = `../../04_Dataset_y_Modelo_Entrenado/dataset`.
  Se sigue resolviendo desde la carpeta de la app, igual que antes, para no tocar los
  resolutores de `dataset/inventory.py` ni de `scripts/dataset_review.py` (y sus pruebas).
  Esas herramientas leen `dataset_dir` de `config.local.json`; sin él usan `dataset`
  (el paquete de código) y conviene pasar `--dataset-root`.
- Scripts: evidencias en `05_Evidencias/…`; `eval_cnn`, `evaluar_sesion_externa`,
  `train_forma_color_fase2`, `m2e_forma` y `generate_markers` apuntan a `04_…`/`01_…`.
  Los modelos **de trabajo** del entrenamiento siguen en `models/` de la app (ignorado).
- `audit_publication.py`: Git siempre desde la raíz del repositorio (`toplevel`); excepción
  acotada para `04_Dataset_y_Modelo_Entrenado/datos_entrenamiento_cnn/*.zip`.
- `.gitignore`: el de la raíz usa reglas válidas a cualquier nivel (`**/logs/*`,
  `*.local*`, `.venv*/`…) y una excepción `!/04_Dataset_y_Modelo_Entrenado/**` colocada
  al final, tras la cual se reaplican las reglas privadas. La app tiene su propio
  `.gitignore` (mismas reglas que antes, relativas a su carpeta).
- `.gitattributes`: mismas reglas con las rutas nuevas; `04_…/** -text` guarda los datos
  byte a byte.
- `.bat`: el `.venv` vive en la raíz; `INICIAR_APLICACION.bat` ejecuta `main.py` con el
  directorio de trabajo en la carpeta de la app.

No se tocaron (históricos): `recursos/herramientas_historicas/`, los scripts dentro de
`05_Evidencias/` y `scripts/verify_materials.py` (su inventario del 29/11 usa las rutas de
entonces).

## 3. Dataset y modelos (`04_…`)

`git checkout origin/data/dataset-2026-12-04 -- dataset models colab` y `git mv`:
`dataset/` → `dataset/`; `models/current` → `modelo_en_uso/`; `colab/m11b_evaluado` →
`modelo_evaluado/`; `colab/m11b_final_sin_retenidos` → `modelo_final_entrenamiento/`;
`colab/Data_colab.zip` → `datos_entrenamiento_cnn/`; el resto de `models/` →
`modelos_anteriores/`. Se omitió `models/colab-m11b-final-v1` (idéntico a `current`) y
`models/.gitkeep`. **Integridad:** 3 009 archivos con el mismo blob que la rama de datos
(`git ls-tree -r` comparado archivo por archivo) y bytes del árbol = blob
(`git hash-object --no-filters`). Las 415 fotos que ya estaban en la rama conservan su
historia (renombradas).

## 4. Migración de las laptops (`MOVER_ARCHIVOS_LOCALES.bat`)

`tools/migracion/mover_archivos_locales.py` (solo biblioteca estándar): mueve de la raíz
antigua a la carpeta de la app los archivos `config.local*`, `ui.local*`,
`vision_profiles.local*`, `autonomy.local*` (incluye `autonomy.local.p0.json` y respaldos)
y los archivos de `logs/`, **solo si el destino no existe**; imprime MOVIDO / OMITIDO /
AVISO; no borra, no usa Git y no lee contenidos, salvo `classifier.model_dir` de
`autonomy.local.json` para avisar (nunca lo reescribe). `models/` y `dataset/` antiguos
solo se informan. Pruebas: `tests/test_m24c_migracion.py` (árbol sintético temporal,
incluye una carrera simulada) y el `.bat` real ejecutado dos veces sobre un árbol
sintético.

## 5. Evidencia (niveles)

- Implementado y revisado por código: todo lo anterior.
- Probado: suite completa antes y después (mismo resultado), `INSTALAR.bat` real (pip),
  `INICIAR_APLICACION.bat --smoke-ui`, carga del clasificador con el modelo real desde
  `modelo_en_uso`, `.bat` de migración sobre árbol sintético.
- Pendiente: materiales de la operadora (`materiales_entrega`: reporte, PDF de temas,
  diagramas de conexión, `medir_*_app.py`, 5 gráficas de la CNN y presentación) y la
  ejecución de la migración en las laptops reales.
