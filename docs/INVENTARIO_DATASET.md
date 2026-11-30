# Inventario y respaldo no destructivo del dataset (módulo M0)

Herramienta de línea de órdenes **de solo lectura** sobre el dataset real: inventario, calidad, duplicados, perfiles de cobertura (`inicial_rojo` / `final_nueve`), sospechosas para M0b, instantánea de integridad, respaldo ZIP verificado y verificación de respaldos.

- Código: `dataset/inventory.py` (lógica) y `scripts/dataset_inventory.py` (CLI).
- Pruebas: `tests/test_dataset_inventory.py` (51 pruebas, solo datos sintéticos en directorios temporales).
- Prompts de origen: `docs/plan/prompts/PROMPT_M0_INVENTARIO_DATASET.md` + `PROMPT_M0_ADENDA_PERFILES_ROJO.md` (la adenda prevalece).

> El informe es un **inventario de datos reales**, no una división ni una validación de entrenamiento. Las metas de los perfiles son objetivos de captura decididos por el usuario, **no garantía de suficiencia estadística**.

## 1. Regla de oro y cómo se garantiza

Ninguna orden escribe, renombra, elimina, recupera ni "repara" nada dentro de la raíz del dataset.

- No se importa `dataset.storage`, `dataset.tools`, `dataset.capture`, `dataset.burst` ni `dataset.normalize` (sus rutas ejecutan `consistent()`/`recover()`/`commit()`, que escriben). Los algoritmos de huella se reproducen de forma independiente: hash de píxeles idéntico a `tools.image_digest` y dHash idéntico a `quality.measure` (prueba de paridad).
- Todas las escrituras (informe, instantánea, respaldo) pasan por cuatro ayudantes (`_open_exclusive`, `_write_exclusive`, `_make_dir`, `_rename_outside`) que **primero** comprueban que el destino está fuera del dataset y **nunca sobrescriben** (modo `xb`, renombrado sin reemplazo).
- Git solo en lectura (`rev-parse`, `ls-files`, `status`, `check-ignore`, `diff`), con `GIT_OPTIONAL_LOCKS=0` para que `git status` no reescriba el índice.
- Verificado por pruebas: árbol idéntico (contenido, lista y `mtime_ns`) tras `inventory`, `backup` y `verify`; guardia **estática** (AST) de importaciones y llamadas; guardia **dinámica** que intercepta `open`/`rename`/`unlink`/`makedirs`/`chmod`/`utime` durante la ejecución.

## 2. Procedimiento recomendado (Windows, PowerShell)

Desde la raíz del repositorio del usuario (`C:\RobotInteligente4WD`). **Cierre la aplicación Robot Inteligente antes de empezar**: al arrancar ejecuta `recover()` sobre el dataset y podría deshacer transacciones pendientes.

```powershell
cd C:\RobotInteligente4WD
$py = "C:\RobotInteligente4WD\.venv\Scripts\python.exe"

# 1) Respaldo (destino por defecto: .tools\backups\dataset_<UTC>.zip, ignorado por Git)
& $py scripts\dataset_inventory.py backup --project-root C:\RobotInteligente4WD

# 2) Verificación del respaldo recién creado, comparándolo además con el dataset vivo
$zip = (Get-ChildItem .tools\backups\dataset_*.zip | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
& $py scripts\dataset_inventory.py verify $zip --against-live --project-root C:\RobotInteligente4WD

# 3) Inventario con ambos perfiles y hojas de contactos
& $py scripts\dataset_inventory.py inventory --project-root C:\RobotInteligente4WD --contactos
```

Opcional, más tarde, para comprobar que nada cambió desde el inventario anterior:

```powershell
& $py scripts\dataset_inventory.py inventory --project-root C:\RobotInteligente4WD `
    --compare .tools\inventarios\inventario_<UTC>\instantanea.json
```

Códigos de salida: **0** correcto · **1** hallazgos críticos o respaldo fallido · **2** uso incorrecto (ruta inexistente, destino rechazado, perfil inválido, archivo de salida ya existente).

## 3. Resolución de la raíz del dataset

1. `--dataset-root RUTA` (prioridad; relativa al directorio actual).
2. Si no, la clave `dataset_dir` de `--config` (por defecto `<project-root>\config.local.json`). Del JSON **solo** se extrae esa clave; nunca se imprime, registra ni copia ninguna otra (clave API, URL del robot, SSID). Valores relativos se resuelven contra `--project-root`, igual que `app/application.py`.
3. Si el archivo no existe, no es JSON o no tiene `dataset_dir`: se usa `dataset` y se **advierte**.

Al inicio se muestran la ruta resuelta y su procedencia. Solo se recorren `images/`, `derived/` y `metadata/`; cualquier otro elemento de la raíz que no sea código se lista como "elemento no reconocido", sin tocarlo. Rutas con espacios, no ASCII y largas de Windows (> 260) están soportadas (prefijo `\\?\`; las imágenes se decodifican desde bytes con `cv2.imdecode`).

## 4. Salidas de `inventory`

Por defecto en `<project-root>\.tools\inventarios\inventario_<UTC>\` (ignorado por Git). `--output` permite otra carpeta; se rechaza si está dentro del dataset y nunca se sobrescribe un archivo existente.

| Archivo | Contenido |
|---|---|
| `inventario.json` | Informe completo (`schema_version: 1`), incluida la lista de originales con métricas |
| `inventario.md` | Resumen legible en español |
| `instantanea.json` | SHA-256, tamaño y `mtime_ns` de cada archivo de datos (para `--compare`) |
| `sospechosas.csv` | Sugerencias de revisión para M0b (formato fijo, §6) |
| `contactos/` | Con `--contactos`: hojas PNG por sesión×forma (miniaturas ≤ 120 px, 8 columnas) e `indice.csv` (hoja, posición, original) |

Las rutas del informe son relativas a la raíz del dataset; la raíz se muestra como `<project-root>/…`. Si el dataset está fuera del proyecto se muestra su ruta absoluta, salvo con `--ocultar-rutas`.

**Cambio respecto al prompt:** el prompt fijaba la salida en `evidencias/`, "ignorada por Git". Desde la política del 29/11 `evidencias/` es publicable y no está ignorada; por eso la salida por defecto pasa a `.tools/inventarios/`. Para compartir un informe, cópielo a `evidencias/` tras revisarlo.

### Secciones del informe

- **Estado transaccional**: journals en `metadata/transactions/` y archivos `*.tmp`. Con journals, `consistencia = "incierta (transacción pendiente)"`, las cifras y niveles se marcan *provisionales* y **no se ejecuta recuperación**. Decida antes de abrir la aplicación (que sí recuperará).
- **Conteos**: originales reales (`source = camara_real`) por forma·color, sesión y revisión (`sin_revisar|aceptada|rechazada`, tomado de `reviews.json`; valores desconocidos → `estado_invalido`, nunca se inventan), recortes del candidato, derivados normalizados y negativos por `negative_kind` y color.
- **Coherencia**: filas sin archivo, originales huérfanos, recortes/normalizados huérfanos o ausentes, PNG ilegibles o de 0 bytes, filas con otra `source` (excluidas de los positivos), dimensiones distintas a las del manifiesto, hallazgos de CSV/JSONL/JSON malformados. Los `.gitkeep` se clasifican como marcadores, no como muestras.
- **Calidad por clase** (mín/mediana/máx): resolución, brillo medio, contraste (desviación), nitidez (varianza del Laplaciano), tamaño del candidato (ROI del sidecar) y cuántas imágenes superan cada umbral provisional de `app/vision_config.py::dataset_defaults()`.
- **Iluminación** por sesión y por forma; razón mediana de sesión / mediana global (atípica fuera de [0,75; 1,33]) y diferencia máxima entre sesiones.
- **Duplicados**: exactos (hash de píxeles) y similares (dHash ≤ `similarity_distance` = 4), en la misma sesión o entre sesiones.
- **Diagnóstico en seco de la división**: sesiones, grupos tras unir sesiones que comparten duplicados exactos (originales, recortes y normalizados, como `split_sessions`), matriz forma × grupo y si existe una asignación de grupos completos a train/validación/prueba con las proporciones de `split_sessions`. Si ya existe `split_sessions.json` solo se informa su existencia, fecha, `valid` y `training_ready`. **No llama a `split_sessions` ni escribe nada.**
- **Perfiles** (§5), **sospechosas** (§6), **Git** (versionado y modificado respecto a HEAD por original) e **integridad** (instantánea; estable durante el inventario; comparación con `--compare`).

## 5. Perfiles de cobertura y niveles C1/C2/C3

Los perfiles son datos (`DEFAULT_PROFILES` en `dataset/inventory.py`), sobrescribibles con `--profile-file perfiles.json` (`{nombre: perfil}`; las claves dadas reemplazan a las del perfil del mismo nombre y `negativos` se fusiona). `--profile inicial_rojo|final_nueve|ambos` (por defecto `ambos`).

| | `inicial_rojo` | `final_nueve` |
|---|---|---|
| Positivos | cubo·rojo, cilindro·rojo, prisma_triangular·rojo | las 9 combinaciones forma×color |
| Meta por clase | 50 efectivas aceptadas | 50 |
| Negativos `no_objetivo` | colores rojo/sin_color; meta orientativa 45; ≥ 3 sesiones | rojo/verde/azul/sin_color; 100; ≥ 3 |
| Grupos independientes mínimos | 3 | 3 |

Por perfil se informa: matriz clase × (aceptadas / sin revisar / rechazadas / sospechosas) y por sesión; **crudas** y **efectivas** (tras agrupar ráfagas), también solo aceptadas; nivel global y por clase; `fuera_de_perfil` (p. ej. azul/verde en `inicial_rojo`: "reservado para el perfil final", **no cuenta como brecha ni exceso y nunca se propone borrarlo**); confusión forma↔sesión; plan de captura derivado (informativo).

- **C1 · captura_incompleta**: no se cumple C2. `captura_completa` distingue si falta captura (clase ausente o < grupos mínimos) o solo revisión.
- **C2 · entrenable**: ≥ grupos mínimos por clase (incluida `no_objetivo`), en total ≥ grupos mínimos, cada clase presente en train/validación/prueba en el diagnóstico en seco, sin originales sin revisar ni sospechosas pendientes, sin registrados ausentes ni ilegibles.
- **C3 · meta_inicial_cumplida**: C2 + efectivas aceptadas ≥ meta por clase positiva + negativos en ≥ `sesiones_minimas` sesiones.

Cada nivel enumera la condición que falla, p. ej. `prisma_triangular·rojo: 1 grupo independiente, faltan 2`.

### Criterio de ráfaga (efectivas)

Dos originales de la misma sesión son "la misma toma" si su hash de píxeles es idéntico, o si su dHash difiere ≤ 4 bits **y** además el candidato está en la misma posición (IoU de ROI ≥ 0,8) o, sin ROI, se capturaron con ≤ 3 s de diferencia (sin ROI ni hora basta el dHash, criterio conservador). Se agrupa contra un representante en orden de captura, **sin encadenamiento transitivo**. Motivo: en el dataset real el dHash 8×8 lo domina el fondo y marca 4126 pares en la misma sesión; usado solo, reduciría el prisma a 1 imagen "efectiva".

## 6. `sospechosas.csv` (contrato con M0b — no cambiar sin avisar)

UTF-8 **con BOM**, separador coma, columnas exactas:

```
original,reason,detail,severity,session,shape,color,review_state
```

`reason ∈ {color_discrepante, iluminacion_atipica, duplicado_ráfaga, forma_confundida_con_sesion}`; `severity ∈ {alta, media, baja}`. Son **sugerencias**; la herramienta nunca aplica cambios.

- `color_discrepante`: color dominante del candidato por HSV con rangos fijos (los de `vision_config.defaults()`: rojo con envoltura de matiz 0–10 y 170–179, verde 35–85, azul 90–135; excluye baja saturación/valor) sobre el recorte derivado, si no la ROI del sidecar (solo sin rotación ni espejo), si no "sin dato". Dominante = color con ≥ 5 % de píxeles. `alta` si el color etiquetado ocupa < 2 % del candidato. Extensión: si no hay recorte ni ROI y el color etiquetado ocupa < 0,5 % de la **imagen completa**, se sugiere revisar con severidad `baja` (el resultado del candidato sigue siendo "sin dato").
- `iluminacion_atipica`: brillo medio fuera de `[dark_mean, bright_mean]` (`media`) o < 0,6× / > 1,67× la mediana de su sesión (`baja`).
- `duplicado_ráfaga`: no representante de un grupo de ráfaga (`baja`).
- `forma_confundida_con_sesion`: la forma tiene todas (o ≥ 90 %) sus imágenes en una sola sesión (`media`).

**Limitación importante del color:** el recorte derivado se creó porque existía un candidato del color etiquetado, así que el análisis sobre recortes tiende a "coincidir". Las etiquetas erróneas suelen aparecer como fotos **sin recorte** (columna "sin dato"), de ahí la extensión de severidad baja. La revisión visual de M0b sigue siendo necesaria.

## 7. `backup` y `verify`

`backup` (avisa: "cierre la aplicación"):

1. Destino por defecto `<project-root>\.tools\backups\dataset_<UTC AAAAMMDDTHHMMSSZ>.zip`; `--destino` acepta un ZIP o una carpeta. Si el nombre (o sus `.partial`/`.fallido`/`.manifest.json`) existe, se añade `_1`, `_2`…; la creación es exclusiva.
2. El destino debe estar fuera del dataset y no ser publicable: con Git, cada archivo que se va a crear debe estar ignorado (`git check-ignore`) y la carpeta destino no puede contener archivos versionados; sin Git, debe quedar bajo `.tools/` o pasar `--confirmo-destino-privado`. La comprobación se hace **antes** de crear carpetas.
3. Pasada A (hash del origen) → ZIP en `….zip.partial` hasheando mientras se lee → `BACKUP_MANIFEST.json` interno (versión, fecha, ruta y procedencia, archivos con tamaño/SHA-256/`mtime_ns`, recuentos por tipo) → relectura del ZIP (CRC y SHA-256) → pasada B, que debe ser idéntica a la A (detecta la aplicación abierta) → publicación del nombre final sin sobrescribir → manifiesto externo `<zip>.manifest.json` con el SHA-256 del ZIP.
4. Incluye todo lo de `images/`, `derived/` y `metadata/` (journals y `*.tmp` tal cual) bajo el prefijo `dataset/`; excluye `*.py`, `*.pyc` y `__pycache__`.
5. Si algo falla o se interrumpe (Ctrl+C), lo producido se **conserva** como `….zip.fallido` y la salida es 1. El origen no cambia en ningún caso.

El respaldo es **privado**: no lo publique ni lo añada a Git (`.tools/` y `*.zip` están ignorados).

`verify <zip>` comprueba cada entrada contra el manifiesto interno (CRC y SHA-256), faltantes y sobrantes, y el SHA-256 del ZIP contra el manifiesto externo si existe. `--against-live` compara además con el dataset actual: añadidos, ausentes, modificados; **original ausente o modificado = ALERTA CRÍTICA** (salida 1).

## 8. Cómo interpretar las alertas

| Aviso | Significado | Acción |
|---|---|---|
| ALERTA CRÍTICA `original_versionado_modificado` | Un original versionado difiere de HEAD | No abra la aplicación; compare con el respaldo y con Git antes de decidir |
| ALERTA CRÍTICA `original_modificado` / `original_ausente` | Cambió o falta un original respecto a la instantánea o al respaldo | Restaurar desde el respaldo verificado tras confirmar la causa |
| Consistencia incierta / `*.tmp` | Transacción interrumpida | Respaldar; abrir la aplicación solo cuando se acepte su recuperación |
| El dataset cambió durante el inventario/respaldo | Hay un escritor concurrente | Cerrar la aplicación y repetir |
| `fuera_de_perfil` | Datos de otro perfil | Ninguna; se conservan para el perfil final |
| Sospechosas | Sugerencias de revisión | Revisar en M0b; nada se aplica automáticamente |

## 9. Limitaciones conocidas

- Los umbrales (HSV, iluminación, ráfagas, dominancia de sesión) son provisionales y documentados como constantes al inicio de `dataset/inventory.py`; no están calibrados con revisión humana.
- El diagnóstico en seco usa duplicados **exactos** para unir sesiones (paridad con `split_sessions`); los pares similares entre sesiones se informan como alerta, no se unen.
- La revisión efectiva de M0b (`metadata/label_corrections.jsonl`) aún no existe; cuando exista, este inventario seguirá leyendo `reviews.json` y el manifiesto (se deberá actualizar para leer la etiqueta efectiva).
- El contexto de captura no registra fondo; solo se informa la posición mediana del candidato por clase.
- El rendimiento está pensado para miles de imágenes pequeñas (el dataset versionado: ~5 s por inventario).

## 10. Evidencias

- `evidencias/fase04_M0/inventario_real/`: inventario **ejecutado en lectura sobre el dataset versionado del worktree** (no sobre la copia local del usuario), con `VERIFICACION_NO_MODIFICACION.txt` (instantánea antes/después y `git status`/`git diff` limpios).
- `evidencias/fase04_M0/demo_sintetica/`: demostración sobre un dataset **sintético** temporal con anomalías deliberadas (datos sintéticos, no reales).
- `evidencias/fase04_M0/final_checks/`: suite completa con `scripts/check_software.py`.
