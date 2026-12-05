# PROMPT M0 — Inventario real del dataset y respaldo no destructivo

> Copia este prompt completo en el agente de programación (Codex o Claude Code). Un agente = un worktree = una rama.
> **Desde el 29/11/2026 debe leerse junto con `PROMPT_M0_ADENDA_PERFILES_ROJO.md`, que prevalece donde se contradicen** (SHA base `ce1fcaf`, dataset versionado, perfiles de cobertura, sospechosas).

---

## 0. Rol y regla de oro

Eres un ingeniero sénior de Python y de sistemas de datos. Trabajas en el proyecto **Robot Inteligente 4WD** (robot móvil con ESP32, visión artificial y CNN). Vas a implementar **una herramienta de línea de comandos de solo lectura** que inventaría el dataset real de imágenes y crea un respaldo verificable **sin modificar jamás el dataset**.

**Regla de oro:** los originales fotográficos reales del proyecto son insustituibles. Ninguna parte de tu código, de tus pruebas o de tu ejecución debe poder eliminar, sobrescribir, renombrar, reorientar, recuperar, "reparar" ni reescribir un solo byte del dataset real.

## 1. Contexto y fase

- Repositorio: https://github.com/nata23-dev/RobotInteligente4WD · rama base: `feat/fase-03-vision` (SHA esperado `d32efa3be24721df3cd68014c6e320122dd9d2e9` al redactar; **vigente `ce1fcaf836f690f650fb60d8a81530b00606e323`**; si el SHA local es posterior, repórtalo y trabaja sobre él).
- Fase: **M0 de las fases 04–09** (plan técnico integrado v2). Es la primera implementación; no depende de ningún otro módulo y no modifica ninguno.
- Entorno: Windows, PowerShell, Python 3.12 (entorno histórico del proyecto), OpenCV contrib 4.12, NumPy 2.2.6, Pillow, Requests. **No instales ni actualices paquetes. No añadas dependencias.** Solo biblioteca estándar, NumPy y OpenCV.
- Suite de pruebas: `unittest` (se descubre en `tests/`). Estado inicial documentado: 184/184 pruebas satisfactorias (190 tras la consolidación del 29/11; verifica la cifra base).
- Comentarios y mensajes en **español**.

### Aislamiento obligatorio (worktree)
Trabaja **exclusivamente** en el worktree `C:\RobotInteligente4WD_wt\M0` (rama `feat/fase-04-inventario-dataset`). Si no existe, créalo:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M0 -b feat/fase-04-inventario-dataset feat/fase-03-vision
```
No hagas cambios en `C:\RobotInteligente4WD` (árbol principal del usuario). Usa el intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe` solo para ejecutar (sin `pip install`). Los archivos ignorados del usuario (`config.local.json`, `.venv`, `.tools`) no existen en el worktree.

### Privacidad (prohibido)
**No abras, listes, copies ni leas** `C:\RobotInteligente4WD\config.local.json`. Las pruebas usan datos **temporales sintéticos** creados por ti en directorios temporales. (La adenda levanta la restricción de lectura sobre el dataset versionado del worktree; las pruebas siguen siendo sintéticas.) El usuario ejecutará la herramienta sobre su dataset real local y te enviará el informe.

## 2. Diagnóstico (hechos verificados en el código; compruébalos tú antes de implementar)

1. **Ruta del dataset.** `app/config.py` define `dataset_dir` (por defecto `"dataset"`). `app/application.py` lo resuelve como `Path(dataset_dir)` si es absoluto, o `ROOT / dataset_dir` si es relativo. El valor por defecto `dataset` es **la misma carpeta que el paquete Python `dataset/`** (contiene `capture.py`, `storage.py`, `tools.py`, …). Los datos reales viven en subcarpetas: `images/`, `metadata/`, `derived/`. El usuario puede haber configurado otra ruta. **No asumas `dataset`.**
2. **Estructura.** Originales: `images/<forma>/<sesión>/<id>.png`. Recortes del candidato: `derived/<forma>/<sesión>/<id>.png`. Derivados normalizados: `derived/normalized/<id>.png` y `<id>_crop.png`. Metadatos: `metadata/manifest.csv` (campos: `image, shape, color, session, captured_utc, frame_id, received_monotonic, age_at_save_s, width, height, source`), `metadata/vision_v2.jsonl` (sidecar con calidad, `capture_context`, `crop`, `roi`, `negative_kind`…), `metadata/reviews.json`, `metadata/normalizations.jsonl`, `metadata/split_sessions.json`, `metadata/transactions/`.
3. **Funciones que NO puedes usar (escriben o recuperan):**
   - `dataset/storage.py::consistent()` y `recover()`: `recover` reescribe archivos desde copias, elimina artefactos y **borra los journals** en `metadata/transactions/`.
   - `dataset/tools.py::originals()`, `review()` y `split_sessions()` usan `consistent()`; `split_sessions()` además llama a `commit()` y **persiste `split_sessions.json`**.
   - `DatasetCapture(...)` ejecuta `consistent()` al construirse.
   - `commit()`, `atomic_bytes()`.
   Tu módulo no debe importar ni invocar `consistent`, `recover`, `commit`, `atomic_bytes`, `split_sessions`, `originals`, `review`, `DatasetCapture`, `Burst`, ni nada de `dataset/capture.py`, `dataset/burst.py`, `dataset/normalize.py` que escriba.
4. La aplicación ya ejecuta `recover()` cada vez que arranca (comportamiento existente y legítimo). Por eso el inventario y el respaldo deben poder hacerse **antes** de abrir la aplicación; la herramienta no debe provocar esa recuperación.
5. Duplicados: `dataset/tools.py::image_digest` calcula SHA-256 de `image.tobytes() + str(image.shape)` tras `cv2.imread(..., IMREAD_UNCHANGED)`. El sidecar puede incluir `sha256` y `dhash` generados por `dataset/quality.py::measure`. Reproduce **exactamente** esos algoritmos de forma independiente (sin importar módulos con efectos de escritura) y comprueba la paridad con pruebas.
6. Umbrales de calidad provisionales: `app/vision_config.py::dataset_defaults()` (importar ese módulo es seguro: es puro).
7. `.gitignore` ignoraba `.tools/`, `evidencias/*`, `logs/*`, `dataset/images/*`, `dataset/metadata/*`, `dataset/derived/` y `*.zip` **al redactar este prompt; desde el 29/11 el dataset está versionado (ver adenda)**. Compruébalo con `git check-ignore -v`.
8. Anotaciones de contexto de captura permitidas (`validate_context`): `distance`, `perspective`, `lighting`, `shade`.

## 3. Objetivo

Entregar `scripts/dataset_inventory.py` (CLI) respaldado por `dataset/inventory.py` (lógica), con tres subcomandos de **solo lectura sobre el dataset**:

1. `inventory` — inventario, calidad, distribución, sesiones, duplicados y diagnóstico de viabilidad de la división, con instantánea de integridad.
2. `backup` — respaldo ZIP nuevo, con manifiesto SHA-256 y verificación.
3. `verify` — verificación de un respaldo (y comparación opcional con el dataset vivo o con una instantánea anterior).

## 4. Requisitos funcionales

### 4.1 Resolución de rutas (común)
- Argumentos: `--project-root` (por defecto, la raíz del repositorio donde reside el script), `--dataset-root` (opcional; tiene prioridad), `--config` (por defecto `<project-root>/config.local.json`).
- Si no hay `--dataset-root`: leer **únicamente la clave `dataset_dir`** del JSON de configuración (parseando el JSON y extrayendo esa sola clave; **nunca** imprimir, registrar ni copiar ninguna otra clave, en particular `api_key`, URLs ni SSID). Si el archivo no existe o la clave falta, usar `"dataset"` y **advertirlo**. Resolver relativos contra `project-root` (igual que `app/application.py`).
- Mostrar al inicio la ruta resuelta y su procedencia (`--dataset-root` / `config.local.json` / valor por defecto).
- Sondear solo los subárboles de datos (`images/`, `derived/`, `metadata/`). Cualquier otro elemento de la raíz que no sea código (`*.py`, `__pycache__`, `__init__.py`) se lista como "elemento no reconocido", sin tocarlo.
- Rechazar con error claro si la raíz no existe o no es un directorio.

### 4.2 `inventory`
Lee directamente CSV/JSON/JSONL con `open(..., 'r')` y las imágenes con `cv2.imread`. Nunca abre archivos en modo escritura dentro del dataset. Tolera archivos malformados: los **reporta**, no se detiene ni "repara".

Informe (JSON `schema_version: 1` + resumen Markdown legible), con procedencia explícita ("inventario de solo lectura de datos reales; no es una división ni una validación de entrenamiento"):
- **Estado transaccional:** número y nombres de journals en `metadata/transactions/`. Si hay journals, marcar `consistencia: "incierta (transacción pendiente)"`, **continuar** el inventario sobre el estado actual en disco, advertir que las cifras son provisionales y **no ejecutar recuperación**.
- **Conteos:** originales (por `shape × color`, por sesión, por estado de revisión `sin_revisar|aceptada|rechazada` tomado de `reviews.json`, sin inventar estados), derivados normalizados, recortes del candidato, negativos (`no_objetivo`) por `negative_kind` y color/`sin_color`.
- **Coherencia disco ↔ metadatos:** filas del manifiesto sin archivo; archivos sin fila (huérfanos); PNG ilegibles o corruptos; filas con `source != camara_real` (fixtures u otras): contarlas aparte y **excluirlas de los conteos de positivos reales**; dimensiones del manifiesto vs. reales.
- **Calidad** por clase (mín/mediana/máx): resolución, brillo medio, nitidez (varianza del Laplaciano), tamaño del candidato si el sidecar lo trae. Número de imágenes que superan cada umbral provisional de `dataset_defaults()`.
- **Duplicados:** exactos (hash de píxeles idéntico al de `image_digest`) y similares por dHash (algoritmo de `quality.measure` y distancia de `dataset_defaults()["similarity_distance"]`); relación original ↔ recorte ↔ derivado normalizado. Distinguir duplicados dentro de la misma sesión (ráfagas) de duplicados entre sesiones.
- **Diversidad:** distribución de `distance`, `perspective`, `lighting`, `shade` (contando "sin dato"). Alertas de: sesiones con una sola forma o un solo color, forma ↔ sesión casi confundidas, clases con una sola sesión, fondo o posición correlacionados si el contexto lo permite.
- **Viabilidad de división en seco** (diagnóstico, **no** la división): número de sesiones independientes; grupos de sesiones tras unir las que comparten duplicados (unión-búsqueda en memoria); matriz clase × grupo; qué clases (incluidas `no_objetivo`) quedarían sin representación en `train`/`validation`/`test` por falta de grupos; si se cumple el requisito de ≥ 3 sesiones/grupos independientes que usa el proyecto. **No reproduzcas ni llames `split_sessions` ni escribas `split_sessions.json`.** Si ya existe uno, solo informa de su existencia, fecha y `training_ready` leyéndolo como JSON.
- **Referencia a las metas** — *sustituido por la sección B de la adenda (perfiles `inicial_rojo` / `final_nueve`)*.
- **Instantánea de integridad:** SHA-256 de **cada archivo** de los subárboles de datos (ruta relativa, tamaño, `mtime_ns`, hash). `--snapshot RUTA` la guarda como JSON; `--compare RUTA` compara con una instantánea anterior e informa archivos añadidos, ausentes y modificados. **Cualquier original modificado o ausente se marca como ALERTA CRÍTICA** y el código de salida es distinto de cero.
- Salida por defecto en `<project-root>/evidencias/inventario_<UTC>/` (ignorada por Git): `inventario.json`, `inventario.md`, `instantanea.json`. No escribas nunca dentro de la raíz del dataset. Rechaza una `--output` que esté dentro de la raíz del dataset.
- El informe puede contener rutas locales; no debe contener claves, URLs del robot ni SSID.

### 4.3 `backup`
- Destino por defecto: `<project-root>/.tools/backups/dataset_<UTC AAAAMMDDTHHMMSSZ>.zip`. **Nunca** sobrescribe ni elimina respaldos previos: si el nombre existe, añade un sufijo numérico; la creación debe ser exclusiva (`open(..., 'xb')` o equivalente).
- El destino debe estar **fuera** de la raíz del dataset y **no ser publicable**: comprobar con `git check-ignore` cuando Git esté disponible; si no lo está, exigir que quede bajo `.tools/` o que se pase `--confirmo-destino-privado`. Rechazar destinos dentro de directorios versionados.
- Contenido: todos los archivos bajo `images/`, `derived/` y `metadata/` (incluidos `metadata/transactions/` si existen, **tal cual**, y archivos `.tmp` marcados en el manifiesto), con rutas relativas conservadas bajo el prefijo `dataset/`. **Excluir** código (`*.py`), `__pycache__` y `*.pyc`.
- Proceso: (1) listar y hashear el origen (pasada A, con tamaño y `mtime_ns`); (2) escribir el ZIP en un archivo temporal `….zip.partial` calculando el SHA-256 mientras se lee cada archivo; (3) incluir `BACKUP_MANIFEST.json` dentro del ZIP (versión de herramienta, fecha UTC, ruta resuelta, procedencia de la ruta, lista de archivos con tamaño/hash/`mtime_ns`, recuentos por tipo); (4) **releer el ZIP** y comparar cada entrada con el hash de origen; (5) hashear de nuevo el origen (pasada B) y exigir que sea idéntica a la pasada A (detecta un escritor concurrente, p. ej. la aplicación abierta); (6) solo si todo coincide, publicar el nombre final (nunca sobrescribir) y escribir un manifiesto externo `<zip>.manifest.json`.
- Si algo falla o el origen cambió durante la copia: **conservar** lo producido renombrándolo a `….fallido` (no borrarlo), explicar la causa, salida distinta de cero. Cero cambios en el origen en todos los casos.
- Aviso al inicio: "cierre la aplicación Robot Inteligente antes de respaldar".
- El respaldo es privado: la herramienta imprime que **no debe publicarse ni añadirse a Git**.

### 4.4 `verify`
- `verify <zip>`: relee el ZIP, comprueba cada entrada contra `BACKUP_MANIFEST.json` y reporta integridad (CRC y SHA-256), entradas faltantes o sobrantes.
- `verify <zip> --against-live`: además compara con el dataset actual (solo lectura): añadidos, ausentes, modificados desde el respaldo; **originales modificados = alerta crítica**.

## 5. Restricciones

- Cero escrituras en el dataset real; cero `os.remove/unlink/rename/replace/truncate/chmod/utime` sobre rutas del dataset; cero modos `w/a/x/+` sobre ellas. Las únicas escrituras permitidas son el informe, la instantánea y el respaldo, fuera de la raíz del dataset.
- No importar/llamar las funciones prohibidas del apartado 2.3.
- Sin dependencias nuevas; sin red; sin cámara; sin hardware; no tocar firmware, `app/`, `control/`, `hardware/`, `ui/`, `ai/` ni `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`.
- No debilitar ni eliminar ninguna prueba existente. Las existentes deben seguir pasando.
- No publicar rutas privadas en archivos versionados ni credenciales.
- Rendimiento razonable para unos miles de imágenes pequeñas; mostrar progreso en consola sin ruido excesivo; apto para consola Windows (UTF-8 seguro).

## 6. Arquitectura propuesta

- `dataset/inventory.py`: funciones puras y de solo lectura: `resolve_root`, `scan_tree`, `read_manifest`, `read_sidecar`, `read_reviews`, `analyze`, `snapshot`, `compare_snapshots`, `backup`, `verify_backup`. Sin estado global. Todo error de lectura se convierte en un hallazgo del informe.
- `scripts/dataset_inventory.py`: CLI con `argparse` y subcomandos `inventory`, `backup`, `verify`; códigos de salida: 0 correcto, 1 hallazgos críticos o fallo, 2 uso incorrecto.
- `docs/INVENTARIO_DATASET.md`: procedimiento operativo en español, orden recomendado (cerrar la app → `backup` → `verify` → `inventory`), interpretación del informe y limitaciones.

## 7. Casos límite que debes cubrir

Dataset vacío; sin manifiesto; manifiesto con filas sin archivo; archivos huérfanos; PNG corrupto o de 0 bytes; JSONL con una línea inválida; CSV con codificación o columnas inesperadas; `reviews.json` ausente o inválido; journals pendientes en `metadata/transactions/` (comprobar que **siguen intactos byte a byte**); `source` distinto de `camara_real`; duplicados exactos entre sesiones y dentro de una sesión; sesión con una sola forma; menos de 3 sesiones; `dataset_dir` relativo, absoluto, inexistente, con espacios y con caracteres no ASCII; `--output` o destino de respaldo dentro del dataset (debe rechazarse); respaldo con nombre ya existente (no sobrescribe); origen que cambia durante el respaldo (debe detectarse); archivos de solo lectura; rutas largas de Windows; interrupción por Ctrl+C (no deja el origen alterado y conserva el `.partial` marcado).

## 8. Seguridad de la ejecución

- Antes de cualquier lectura, mostrar la ruta resuelta y avisar que la herramienta es de solo lectura.
- Si detecta archivos `*.tmp` en `metadata/` o journals, avisarlo claramente y recomendar abrir la aplicación **solo después** de decidir (la aplicación recuperará al arrancar).
- Nunca imprimir contenido del archivo de configuración salvo la ruta `dataset_dir` ya resuelta.

## 9. Pruebas automatizadas (`tests/test_dataset_inventory.py`, `unittest`)

Crea los datasets de prueba con `tempfile` escribiendo PNG sintéticos y metadatos a mano (puedes usar `cv2.imwrite`; **no** uses la clase `DatasetCapture` para leer, solo si necesitas generar un fixture válido, y siempre en un directorio temporal). Los fixtures son sintéticos y no se mezclan con datos reales.

Debe haber pruebas de, como mínimo:
1. **Solo lectura:** hash de contenido, lista de archivos y `mtime_ns` de todo el árbol idénticos antes y después de `inventory`, `backup` y `verify`; ejecución con archivos marcados de solo lectura.
2. **Guardia estática (AST):** `dataset/inventory.py` y `scripts/dataset_inventory.py` no importan ni invocan `consistent`, `recover`, `commit`, `atomic_bytes`, `split_sessions`, `originals`, `review`, `DatasetCapture`, `Burst`, ni usan modos de escritura sobre rutas del dataset.
3. **Journals pendientes:** el directorio `metadata/transactions/` queda idéntico byte a byte; el informe marca consistencia incierta.
4. **Resolución de ruta:** `--dataset-root`; `dataset_dir` relativo/absoluto desde un `config.local.json` temporal que contiene una clave `api_key` y una URL falsas (verifica que **no aparecen** en ninguna salida ni archivo); ausencia de configuración → valor por defecto con advertencia.
5. **Conteos y coherencia:** por forma × color × sesión × revisión; negativos por `negative_kind`; filas sin archivo; huérfanos; PNG corrupto; JSONL malformado; fixtures `source != camara_real` excluidos de positivos.
6. **Paridad de algoritmos:** hash de píxeles idéntico al de `dataset.tools.image_digest` y dHash idéntico al de `dataset.quality.measure` sobre las mismas imágenes.
7. **Duplicados y grupos:** exactos y similares; unión de sesiones; diagnóstico de viabilidad con clases sin representación; menos de 3 sesiones.
8. **Instantánea y comparación:** detecta añadidos, ausentes y modificados; original modificado → alerta crítica y salida ≠ 0.
9. **Respaldo:** creación exclusiva (la segunda ejecución no sobrescribe); excluye `*.py` y `__pycache__`; manifiesto interno y externo; verificación correcta; **detección de origen alterado durante la copia** (simulado con un gancho); destino dentro del dataset rechazado; destino no ignorado por Git rechazado; resultado fallido conservado como `.fallido`.
10. **`verify`:** respaldo íntegro, respaldo con una entrada manipulada, `--against-live` con originales modificados.
11. **No filtra datos:** el informe no contiene claves, URLs del robot ni SSID.
12. Regresión: las pruebas existentes siguen pasando.

## 10. Evidencias y documentación

- Ejecuta primero la suite completa **antes de editar** y anota el resultado base. Al final, ejecuta `C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\check_software.py --output evidencias\fase04_M0\final_checks` (desde el worktree) y conserva el resumen.
- Ejecuta una demostración **sobre un dataset sintético temporal** y guarda su salida en `evidencias/fase04_M0/demo_sintetica/` rotulada como "datos sintéticos, no reales".
- Ejecuta `python -m compileall`, `pip check` y el auditor `scripts/audit_publication.py` (consulta `--help`) y, si está disponible localmente, Gitleaks. No publiques informes que contengan rutas privadas.
- Escribe `docs/INVENTARIO_DATASET.md` y una sección breve en el informe final con la entrada propuesta para la bitácora (no edites `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`: lo actualizará la integración M6).

## 11. Criterios de aceptación

- [ ] Las tres subórdenes funcionan sobre datasets sintéticos con y sin anomalías.
- [ ] Demostrado por pruebas que el dataset no cambia (contenido, lista y `mtime_ns`).
- [ ] Guardia estática verde; ninguna función prohibida importada ni invocada.
- [ ] `config.local.json` se usa solo para leer `dataset_dir`; ningún secreto aparece en salidas.
- [ ] El respaldo nunca sobrescribe, se verifica por hash y detecta cambios concurrentes.
- [ ] El informe compara contra los perfiles de la adenda y no afirma suficiencia estadística.
- [ ] Pruebas existentes + nuevas verdes; sin dependencias nuevas; `pip check` y `compileall` sin errores.
- [ ] Documentación y evidencia sintética entregadas y rotuladas.

## 12. Git

- Rama `feat/fase-04-inventario-dataset` en el worktree indicado. **Un único commit** al terminar, en español, sin force push, sin tocar `main` ni otras ramas.
- Mensaje sugerido: `feat: inventario y respaldo no destructivo del dataset real`.
- Antes de publicar: pruebas, auditor y Gitleaks; verifica con `git status` y `git diff --stat` que solo cambian los archivos de este módulo. Publica **solo esta rama** (`git push -u origin feat/fase-04-inventario-dataset`) si todas las comprobaciones pasan; si no puedes publicar, déjala local e infórmalo.

## 13. Informe final obligatorio

Entrega, en este orden:
1. SHA base, SHA del commit, rama, ruta del worktree, estado de `git status`.
2. Lista de archivos creados/modificados (confirma que ningún archivo existente fue modificado, salvo que lo declares).
3. Resultado de la suite **antes** y **después** (cifras exactas) y de `compileall`, `pip check`, auditor y Gitleaks.
4. Evidencia de solo lectura (cómo se probó) y evidencia de la guardia estática.
5. Decisiones de diseño y desviaciones respecto a este prompt, con justificación.
6. Nivel de evidencia de cada afirmación: *implementado / revisado por código / probado con fixtures sintéticos / pendiente de ejecución real por el usuario*. **No afirmes haber inspeccionado el dataset real ni la configuración real** (salvo lo permitido por la adenda, indicándolo).
7. Comando exacto que el usuario debe ejecutar en `C:\RobotInteligente4WD` (con `--project-root`), orden recomendado (cerrar la app → `backup` → `verify` → `inventory`) y cómo interpretar las alertas.
8. Limitaciones conocidas y riesgos.
