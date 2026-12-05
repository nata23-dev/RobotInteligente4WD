# PROMPT M0b — Herramienta de revisión y corrección de etiquetas (no destructiva)

> Copia este prompt completo en el agente (Codex o Claude Code). Un agente = un worktree = una rama.

---

## 0. Rol y regla de oro

Eres un ingeniero sénior de Python, datos y Tkinter. Trabajas en **Robot Inteligente 4WD**. Vas a añadir a Dataset Studio una **herramienta sencilla de revisión y corrección de etiquetas** y de marcado de problemas de iluminación, **sin tocar jamás los originales**.

**Regla de oro:** `images/`, `derived/`, `metadata/manifest.csv` y el sidecar `metadata/vision_v2.jsonl` **no se modifican, renombran, mueven ni eliminan** por esta herramienta. Las correcciones viven en una **capa aditiva** de metadatos (solo se agregan eventos; deshacer = otro evento). Si eliminas o alteras una foto original, la tarea ha fallado.

## 1. Contexto y fase

- Repo: https://github.com/nata23-dev/RobotInteligente4WD · base: `feat/fase-03-vision` @ `ce1fcaf836f690f650fb60d8a81530b00606e323` (o posterior; repórtalo).
- Rama nueva `feat/fase-04-revision-etiquetas`; worktree `C:\RobotInteligente4WD_wt\M0B`:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M0B -b feat/fase-04-revision-etiquetas feat/fase-03-vision
```
- No modifiques el árbol principal. Intérprete: `C:\RobotInteligente4WD\.venv\Scripts\python.exe`, **sin instalar paquetes**. Solo biblioteca estándar, NumPy, OpenCV, Tkinter, Pillow (ya presentes). Comentarios y mensajes en **español**.
- Estrategia de proyecto: primera versión solo con figuras **rojas**; clases CNN `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`. Hay etiquetas incorrectas y fotos con mala iluminación. Fotos azules/verdes existentes se **conservan** (reservadas para el perfil final).
- El dataset real (250 originales) está versionado en el worktree. **Las pruebas usan solo datos sintéticos temporales.** No ejecutes comandos de escritura sobre el dataset del worktree; si quieres una demostración real, usa una **copia** en un directorio temporal.

## 2. Qué debes leer y verificar antes de diseñar (no lo supongas)

1. `dataset/storage.py` (`consistent`, `recover`, `commit`, `safe_path`, `atomic_bytes`): cómo se escribe de forma journaled y atómica.
2. `dataset/tools.py` (`originals`, `review`, `set_review`, `STATES`, `split_sessions`, `image_digest`): cómo se leen etiquetas (¿del manifiesto?, ¿de la ruta?) y cómo `set_review` invalida `split_sessions.json` (`{"valid": False, "reason": ...}`). `reviews.json` = `{original: {state, updated_utc}}`.
3. `dataset/capture.py`: `FIELDS` del manifiesto, `SHAPES`, `CAPTURE_SHAPES` (incluye `no_objetivo`), `validate_context`, cómo se determina `negative_kind`.
4. `ui/dataset_advanced.py`, `ui/dataset_view.py`, `ui/tabs/dataset.py`: patrón de pestañas, `submit()`/`poll()` para tareas en segundo plano, tema (`ui/theme.py`) y cómo se previsualiza la orientación.
5. `tests/` existentes de dataset y UI (patrón de pruebas Tk y de directorios temporales).
6. Dónde se infiere la forma/color de una imagen **por su ruta** (carpeta) frente al manifiesto: **la foto no cambiará de carpeta**, por lo que la etiqueta efectiva nunca debe derivarse de la ruta.
Documenta en el informe lo que encontraste (confirmando o corrigiendo estos supuestos).

## 3. Objetivos

1. Capa de correcciones aditiva + resolución de **etiqueta efectiva** en un único lugar.
2. Integración mínima con `split_sessions` y con la revisión existente (`reviews.json`).
3. CLI por lotes (CSV editable) y **pestaña "Revisión de etiquetas"** sencilla.
4. Importar las **sospechosas** generadas por M0 (`sospechosas.csv`).
5. No reconstruir nada de lo existente.

## 4. Diseño

### 4.1 Modelo de datos (`dataset/labels.py`, puro y sin E/S de escritura)

Archivo **`metadata/label_corrections.jsonl`**, una línea JSON por evento, solo anexado lógicamente (se reescribe completo con `commit()` incluyendo todos los eventos previos intactos y en orden; nunca se edita ni borra una línea).

Campos de evento: `event_id` (uuid4 hex), `utc`, `original` (ruta relativa, igual que en `reviews.json`), `original_sha256` (hash de bytes del archivo: ata la corrección a la imagen exacta), `kind ∈ {label, flags, review, revert}`, `reviewer` (texto local opcional, por defecto `operador`), `tool_version`, y según el tipo:
- `label`: `shape` (`cubo|cilindro|prisma_triangular|no_objetivo`), `color` (`rojo|verde|azul|sin_color`), `negative_kind` (solo si `no_objetivo`; vocabulario: `objeto_rojo_ajeno`, `figura_parcial_o_ocluida`, `mano_o_persona`, `fondo`, `otro`), `reason` (texto breve), `from` (etiqueta efectiva anterior: shape/color).
- `flags`: `set` y `clear` (listas) del vocabulario `iluminacion_deficiente`, `sobreexpuesta`, `desenfocada`, `objeto_ausente_o_parcial`, `ocluida_por_mano`, `fondo_confuso`, `orientacion_dudosa`, `duplicada_rafaga`.
- `review`: `state ∈ {aceptada, rechazada, sin_revisar}` (se refleja además en `reviews.json` mediante la función existente `set_review`; el evento deja historial).
- `revert`: `target_event_id` (deshace ese evento: la etiqueta/flags/estado efectivos vuelven al valor previo a él).

Función pura `effective_records(root)` → lista inmutable de registros con: `original`, `derived` (ruta del recorte si existe), `session`, `captured_utc`, `source`, **`shape`, `color`** efectivos, `negative_kind`, `flags`, `review_state`, `corrected` (bool), `original_label` (la del manifiesto), `history_len`. Reglas: último evento válido gana por campo; un `revert` anula su objetivo; un evento cuyo `original_sha256` no coincide con el archivo actual se marca `desfasado` y **no se aplica** (se reporta). Sin archivo de correcciones ⇒ resultado idéntico a lo que hoy devuelven las funciones existentes. Lectura tolerante: línea inválida = hallazgo, no excepción fatal.

### 4.2 Escritura (`dataset/review_tool.py`)

- `apply_label(root, original, shape, color, negative_kind=None, reason="", reviewer=...)`, `set_flags(...)`, `set_review_state(...)` (delegando en `set_review` existente y registrando evento), `revert(root, event_id)`, `apply_batch(root, rows, dry_run=True)`.
- Toda escritura bajo `with consistent(root):` y `commit(root, {...})` (journaled, atómico) **solo** de `metadata/label_corrections.jsonl` y, cuando corresponda, `metadata/reviews.json` (vía `set_review`). No usar `DatasetCapture` ni `Burst`.
- Cualquier cambio invalida `split_sessions.json` con la **misma convención** existente (`{"valid": false, "reason": "Etiquetas modificadas; regenerar división"}`).
- Validaciones: forma/color/`negative_kind`/flags dentro del vocabulario; `original` registrado en el manifiesto y existente; `safe_path`; `no_objetivo` exige `negative_kind`; una forma positiva no admite `negative_kind`.
- Antes de la **primera** corrección de una sesión de uso, crea una copia de seguridad de `metadata/` (solo los archivos de metadatos pequeños) en `<project-root>/.tools/backups/metadata_<UTC>/` (ignorada), sin sobrescribir. Si falla, aborta sin escribir.

### 4.3 Integración con lo existente (edición mínima, compatible)

- `dataset/tools.py::split_sessions`: leer etiquetas mediante `effective_records` **solo cuando exista** `label_corrections.jsonl`; excluir `rechazada` como ya hace. Incluir en el resultado el **hash del archivo de correcciones** (`corrections_digest`) para trazabilidad. Con el archivo ausente, **el resultado debe ser byte a byte idéntico** al actual (pruébalo con una comparación de salida). No reescribas `split_sessions`.
- Una imagen **corregida a otra forma** se agrupa por **sesión** como siempre; la sesión no cambia.
- No cambies el formato de `manifest.csv`, del sidecar ni de `reviews.json`.
- La capa de correcciones **no** cambia la ruta física: el consumidor (M2, entrenamiento) debe usar `effective_records`, no la carpeta.

### 4.4 CLI (`scripts/dataset_review.py`)

Subcomandos (todos con `--project-root` / `--dataset-root` como M0; ruta resuelta por `dataset_dir` leyendo **solo esa clave** de `config.local.json`; nunca imprimir otras claves):
- `summary`: por forma/color/sesión/estado, corregidas, con marcas, desfasadas.
- `export-template --output plantilla.csv [--only-suspects sospechosas.csv] [--session X]`: CSV UTF-8 con BOM, columnas `original,session,shape_actual,color_actual,new_shape,new_color,negative_kind,flags_set,flags_clear,review,reason`. Solo lectura del dataset.
- `apply plantilla.csv [--dry-run (por defecto)] [--yes]`: valida todo el archivo antes de escribir; `--dry-run` muestra el plan; con `--yes` aplica **todo o nada**.
- `history [--original RUTA]`, `revert EVENT_ID --yes`.
Códigos de salida: 0 correcto, 1 error/validación, 2 uso.

### 4.5 Interfaz: pestaña "Revisión de etiquetas" (`ui/dataset_review.py`)

Sencilla, clara, en el estilo claro y profesional existente (`ui/theme.py`). Añadir con **un gancho mínimo** en la UI de Dataset Studio (un solo punto de registro de la pestaña). No rediseñes Dataset Studio.
- **Barra de filtros:** sesión, forma, color, estado (`sin_revisar/aceptada/rechazada`), "solo sospechosas" (tras importar `sospechosas.csv` de M0), "solo corregidas", "con marcas".
- **Cuadrícula de miniaturas** (carga perezosa en segundo plano, caché en memoria acotada, sin escribir miniaturas en disco), con insignias: etiqueta actual, ✔/✖ de estado, marca de corrección.
- **Panel de detalle:** imagen grande (con la misma orientación de visualización que usa la app; solo lectura), recorte si existe, métricas (brillo, nitidez, sesión, fecha), etiqueta del manifiesto vs. efectiva, historial resumido.
- **Controles:** forma (cubo / cilindro / prisma / **no objetivo**), color, tipo de negativo, casillas de marcas, botones **Aplicar**, **Aceptar**, **Rechazar**, **Deshacer última**, **Siguiente sin revisar**. **Atajos:** `1` cubo, `2` cilindro, `3` prisma, `0` no objetivo, `A` aceptar, `R` rechazar, `L` marcar/desmarcar iluminación deficiente, `Z` deshacer, `←/→` navegar.
- **Selección múltiple** con aplicación por lote (misma etiqueta/marcas) y confirmación con resumen.
- Contador de progreso (`revisadas / total`) y resumen por clase para ver la cobertura de aceptadas.
- Las tareas largas no bloquean la UI; no se puede usar mientras haya una captura de dataset en curso (deshabilitar con mensaje).
- Mensajes claros; **no mostrar etiquetas de CNN ni confianzas** (no existen). Ninguna acción modifica originales.

### 4.6 Política sobre iluminación

Las marcas de iluminación/desenfoque son **metadatos** y **no excluyen** por sí mismas (las fotos con luz difícil aportan robustez). Solo `rechazada` excluye. La UI ofrece el atajo "Rechazar y marcar" para el caso en que el operador quiera excluir una foto inservible. Los conteos por marca se muestran en `summary` para que el usuario decida.

## 5. Restricciones

- Cero modificaciones en `images/`, `derived/`, `manifest.csv`, `vision_v2.jsonl`; cero `remove/unlink/rename/replace` sobre ellos; verificado por prueba (hash y `mtime_ns` del árbol, excepto `label_corrections.jsonl` y `reviews.json`).
- Sin dependencias nuevas; sin red; sin hardware; no tocar `control/`, `hardware/`, `app/` (salvo lectura), `ai/`, firmware.
- No eliminar ni debilitar pruebas existentes. Las 190 pruebas de referencia siguen pasando (confirma la cifra base ejecutándolas **antes** de editar).
- No publicar claves ni rutas privadas.
- Propiedad de archivos: **solo** `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py`, `tests/test_labels.py`, `tests/test_review_tool.py`, `tests/test_review_ui.py`, `docs/REVISION_ETIQUETAS.md`, la edición mínima de `dataset/tools.py::split_sessions` y el gancho de registro de pestaña. Declara exactamente qué líneas tocaste fuera de tus archivos.

## 6. Casos límite

Original inexistente o no registrado; ruta con `..`; vocabulario inválido; `no_objetivo` sin `negative_kind`; forma positiva con `negative_kind`; corrección sobre imagen cuyo hash cambió (`desfasado`); evento `revert` de un evento inexistente o ya revertido; revertir en cadena; línea JSONL inválida; archivo de correcciones vacío; dos eventos del mismo original en orden; lote con una fila inválida (nada se aplica); transacción pendiente (journal) al abrir; escritura interrumpida (el archivo anterior queda íntegro); caracteres no ASCII y espacios en rutas; imágenes de 0 bytes o corruptas (se muestran como ilegibles sin romper la UI); más de 1000 miniaturas; CSV con BOM y con finales de línea Windows; reloj retrasado; `split_sessions.json` ausente o ya invalidado.

## 7. Pruebas automatizadas (`unittest`, datos sintéticos temporales)

1. **No destructiva:** tras cualquier secuencia de operaciones, hash/`mtime_ns` de `images/`, `derived/`, `manifest.csv`, sidecar idénticos.
2. **Equivalencia sin correcciones:** `effective_records` y `split_sessions` idénticos a los actuales cuando no existe el archivo.
3. Resolución: último gana; flags set/clear; revert simple y encadenado; evento desfasado no se aplica y se reporta.
4. Validaciones del vocabulario y de reglas de `negative_kind`.
5. Invalidación de `split_sessions.json` tras cada cambio y `corrections_digest` presente cuando hay correcciones.
6. Una imagen reetiquetada de `cubo` a `no_objetivo` entra a la clase efectiva correcta en `split_sessions`; las `rechazada` salen.
7. Lote CSV: `--dry-run` no escribe; todo o nada ante fila inválida; reaplicar la misma plantilla no duplica efectos (idempotencia por contenido).
8. Atomicidad: simular fallo a mitad de `commit`; el archivo previo queda íntegro y `recover` lo gestiona sin pérdida.
9. Copia de seguridad de metadatos creada antes de la primera corrección y nunca sobrescrita.
10. Importación de `sospechosas.csv` (encabezado exacto: `original,reason,detail,severity,session,shape,color,review_state`); archivo con columnas distintas → error claro.
11. UI (patrón de pruebas Tk existente): construcción de la pestaña, filtros, atajos (`1/2/3/0/A/R/L/Z`), aplicar y deshacer, bloqueo con captura activa, selección múltiple. Sin ventanas visibles si el patrón existente lo permite.
12. **Guardia estática (AST):** ninguno de los archivos nuevos abre en modo escritura rutas de `images/`, `derived/` ni del manifiesto; no importa `DatasetCapture`/`Burst`.
13. No filtra claves ni URLs del robot en ninguna salida.
14. Regresión: las 190 pruebas base siguen verdes.

## 8. Evidencias y documentación

- Suite base **antes** y **después** (`C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\check_software.py --output evidencias\fase04_M0B\final_checks`), `compileall`, `pip check`, `scripts/audit_publication.py`.
- Demostración sobre **copia temporal** del dataset real del worktree (no sobre el worktree): ejecutar `summary`, `export-template`, `apply --dry-run`; capturas de la pestaña con datos sintéticos si es viable, rotuladas "datos sintéticos".
- `docs/REVISION_ETIQUETAS.md` en español: esquema de eventos, vocabulario, flujo recomendado (importar sospechosas → revisar por sesión → aceptar/rechazar → regenerar división), cómo consumir `effective_records` desde el entrenamiento y limitaciones.

## 9. Criterios de aceptación

- [ ] Originales, recortes, manifiesto y sidecar intactos (probado).
- [ ] Capa aditiva con historial, deshacer y verificación por hash de imagen.
- [ ] `effective_records` es el único punto de resolución; `split_sessions` idéntico sin correcciones.
- [ ] CLI por lotes con `--dry-run`, todo-o-nada e idempotencia.
- [ ] Pestaña simple con atajos, selección múltiple y deshacer; no bloquea la UI.
- [ ] Importa `sospechosas.csv` de M0; no define umbrales propios.
- [ ] Marcas de iluminación no excluyen; solo `rechazada` excluye.
- [ ] 190 + nuevas pruebas verdes; sin dependencias nuevas; auditor y `compileall` sin errores.
- [ ] Documentación entregada.

## 10. Git

- Rama `feat/fase-04-revision-etiquetas`, **un solo commit** en español (sugerido: `feat: revisión no destructiva de etiquetas y marcas de iluminación del dataset`), sin force push, sin tocar `main`. Verifica con `git status` y `git diff --stat` que solo cambian tus archivos y las ediciones mínimas declaradas. Publica solo esta rama (`git push -u origin feat/fase-04-revision-etiquetas`) si todo pasa; si no puedes, déjala local e infórmalo.

## 11. Informe final obligatorio

1. SHA base, SHA del commit, rama, worktree, `git status`.
2. Archivos creados/modificados; **líneas exactas** modificadas en `dataset/tools.py` y en el gancho de UI.
3. Resultado de la suite antes/después, `compileall`, `pip check`, auditor.
4. Hallazgos de la sección 2 (confirmaciones o correcciones de los supuestos).
5. Evidencia de no destructividad y de equivalencia sin correcciones.
6. Decisiones de diseño y desviaciones con justificación.
7. Nivel de evidencia: *implementado / revisado por código / probado con fixtures sintéticos / demostrado sobre copia temporal / pendiente de uso real por el usuario*. **No afirmes haber revisado ni corregido etiquetas reales.**
8. Cómo usarla (comandos exactos y flujo recomendado) y cómo la consumirá M2.
9. Limitaciones y riesgos.
