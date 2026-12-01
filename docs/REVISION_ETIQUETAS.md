# Revisión y corrección de etiquetas (módulo M0b)

Herramienta **no destructiva** para corregir etiquetas, marcar problemas de
iluminación y aceptar/rechazar originales del dataset. Las fotos **no se
mueven, renombran ni modifican**: las correcciones viven en una capa aditiva de
metadatos.

| Qué | Dónde |
|---|---|
| Resolución de la etiqueta efectiva (solo lectura) | `dataset/labels.py` |
| Escritura (journaled, atómica, todo o nada) | `dataset/review_tool.py` |
| CLI por lotes | `scripts/dataset_review.py` |
| Pestaña "Revisión de etiquetas" | `ui/dataset_review.py` (Dataset → Herramientas → Cobertura, contexto y orientación por archivo…) |

## Regla de oro

`images/`, `derived/`, `metadata/manifest.csv` y `metadata/vision_v2.jsonl`
**nunca** se escriben. La herramienta solo escribe:

- `metadata/label_corrections.jsonl` (eventos; solo se agregan),
- `metadata/reviews.json` (mismo formato que `dataset.tools.set_review`),
- `metadata/split_sessions.json` (únicamente para invalidarlo),
- una copia de seguridad de `metadata/` en `<proyecto>/.tools/backups/metadata_<UTC>/`
  (ignorada por Git) antes de la **primera** escritura de cada sesión de uso
  (proceso). Si la copia falla, no se escribe nada.

Toda escritura pasa por `consistent()` + `commit()` de `dataset/storage.py`
(journal + reemplazo atómico): una interrupción deja el archivo anterior íntegro
y `recover()` lo restaura en la siguiente escritura.

## Esquema de eventos (`metadata/label_corrections.jsonl`)

Una línea JSON por evento. El archivo se reescribe completo con `commit()`
conservando **intactas y en orden** todas las líneas previas (también las
inválidas). Deshacer es otro evento.

Campos comunes:

| Campo | Descripción |
|---|---|
| `event_id` | uuid4 hex |
| `utc` | hora UTC (informativa; el orden válido es el del archivo) |
| `original` | ruta relativa, igual que en `reviews.json` |
| `original_sha256` | SHA-256 de los **bytes** del archivo: ata el evento a la imagen exacta |
| `kind` | `label`, `flags`, `review`, `revert` |
| `reviewer` | texto local (por defecto `operador`) |
| `tool_version` | `m0b-1` |
| `group_id` | agrupa los eventos de una misma acción (lote, "Aplicar"); "Deshacer última" revierte el grupo completo |
| `reason` | motivo breve (opcional, ≤ 200 caracteres) |

Por tipo:

- `label`: `shape`, `color`, `negative_kind` (solo `no_objetivo`), `from` (etiqueta efectiva previa).
- `flags`: `set` y `clear` (listas).
- `review`: `state` y `from` (estado previo). Se refleja en `reviews.json` **en la misma transacción**.
- `revert`: `target_event_id` y `target_kind`.

### Vocabulario

- Formas: `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`.
- Colores: `rojo`, `verde`, `azul` para formas positivas; además `sin_color` solo para `no_objetivo` (misma regla que la captura).
- `negative_kind` (obligatorio con `no_objetivo`, prohibido en formas positivas): `objeto_rojo_ajeno`, `figura_parcial_o_ocluida`, `mano_o_persona`, `fondo`, `otro`.
- Marcas: `iluminacion_deficiente`, `sobreexpuesta`, `desenfocada`, `objeto_ausente_o_parcial`, `ocluida_por_mano`, `fondo_confuso`, `orientacion_dudosa`, `duplicada_rafaga`.
- Estados de revisión: `sin_revisar`, `aceptada`, `rechazada`.

### Reglas de resolución (`dataset.labels.resolve` / `effective_records`)

1. Último evento aplicado gana, campo por campo, en **orden de archivo** (no se confía en relojes).
2. Un `revert` aplicado anula su objetivo; revertir un `revert` lo reactiva (cadenas).
3. Un evento cuyo `original_sha256` no coincide con el archivo actual queda **desfasado**: no se aplica y se reporta.
4. Líneas inválidas, `event_id` repetidos o `revert` a eventos inexistentes son **hallazgos**, no errores fatales.
5. `review_state` lo dicta `reviews.json` (lo usa el resto del sistema). Si alguien lo cambia fuera de la herramienta, se reporta la discrepancia.
6. Sin archivo de correcciones, el resultado coincide con `dataset.tools.review()`.
7. La lectura **no escribe**: si hay una transacción pendiente, muestra el estado que dejaría `recover()` leyendo las copias del journal.

## Política de iluminación

Las marcas son metadatos y **no excluyen**: las fotos con luz difícil aportan
robustez. **Solo `rechazada` excluye.** Para descartar una foto inservible usa
"Rechazar y marcar". `summary` muestra los conteos por marca para que decidas.

## Flujo recomendado

1. **Importar sospechosas** de M0 (`sospechosas.csv`, encabezado exacto
   `original,reason,detail,severity,session,shape,color,review_state`):
   - `forma_confundida_con_sesion` se muestra como **aviso global** (es un
     problema por forma, se arregla con sesiones nuevas) y **no** entra en la
     cola por imagen.
   - La cola se ordena así: 1) pares **cubo↔cilindro de la misma toma**
     (`duplicado_ráfaga` cuyo representante tiene otra forma efectiva: una de
     las dos etiquetas es incorrecta); 2) `color_discrepante` (alta → media →
     baja); 3) otros pares de formas distintas; 4) `iluminacion_atipica`;
     5) `duplicado_ráfaga` de la misma forma. M0b no define umbrales propios.
2. **Revisar por sesión** con la pestaña (filtro de sesión + "Siguiente sin revisar").
3. **Aceptar / rechazar** cada original; corregir la forma o el color si hace falta.
4. **Regenerar la división** (Herramientas → Preparar división 70/15/15). Toda
   corrección invalida `split_sessions.json`.

### Pestaña

- Filtros: sesión, forma, color, estado, "Solo sospechosas", "Solo corregidas", "Con marcas".
- Cuadrícula de miniaturas virtualizada (solo se dibujan y cargan las celdas
  visibles; caché en memoria acotada; nada en disco). Insignias: etiqueta
  efectiva, ✔/✖ de estado, ✎ corregida, ⚑ con marcas.
- Detalle: imagen con la orientación registrada en el sidecar (o sin rotar si no
  hay registro), recorte, brillo/nitidez, fecha, etiqueta del manifiesto frente a
  la efectiva, historial resumido y la sospecha de M0, si la hay.
- Atajos: `1` cubo · `2` cilindro · `3` prisma · `0` no objetivo (usa el tipo de
  negativo seleccionado) · `A` aceptar · `R` rechazar · `L` poner/quitar poca luz ·
  `Z` deshacer · `←/→` navegar. No actúan mientras escribes en un campo de texto ni si
  la pestaña no está visible.
- Selección múltiple con Ctrl+clic, Mayús+clic o "Seleccionar vista": la acción
  se aplica a todas tras confirmar con un resumen. "Deshacer última" revierte el
  lote completo.
- Se deshabilita mientras hay una captura o ráfaga en curso; si una captura
  empieza durante una escritura, la escritura se aborta.
- No muestra etiquetas ni confianzas de CNN (no hay modelo válido).

### CLI

```powershell
$py = "C:\RobotInteligente4WD\.venv\Scripts\python.exe"
& $py scripts\dataset_review.py summary
& $py scripts\dataset_review.py suspects ruta\a\sospechosas.csv
& $py scripts\dataset_review.py export-template --output ..\plantilla.csv --only-suspects ruta\a\sospechosas.csv
#   (edita new_shape/new_color/negative_kind/flags_set/flags_clear/review/reason)
& $py scripts\dataset_review.py apply ..\plantilla.csv          # simulación (por defecto)
& $py scripts\dataset_review.py apply ..\plantilla.csv --yes    # aplica todo o nada
& $py scripts\dataset_review.py history --original images/cubo/sesion_01/x.png
& $py scripts\dataset_review.py revert <event_id> --yes
```

- La raíz del dataset se toma de `--dataset-root` o de `dataset_dir` en
  `config.local.json` (solo esa clave; nunca se imprime otra).
- Plantilla: CSV UTF-8 con BOM y CRLF; columnas
  `original,session,shape_actual,color_actual,new_shape,new_color,negative_kind,flags_set,flags_clear,review,reason`.
  Celda vacía = sin cambio. Las marcas se separan con `;`. La plantilla no puede
  escribirse dentro del dataset ni sobrescribe un archivo existente sin `--overwrite`.
- `apply` valida **todo** el archivo antes de escribir; una fila inválida ⇒ no se
  aplica nada. Reaplicar la misma plantilla no duplica efectos (solo se registra
  lo que difiere del estado efectivo).
- Códigos de salida: 0 correcto, 1 error o validación, 2 uso incorrecto.

## Consumo desde el entrenamiento (M2)

**No derives la clase de la carpeta.** Usa la capa efectiva:

```python
from dataset.labels import effective_records

for r in effective_records(dataset_root):
    if r["source"] != "camara_real" or r["review_state"] == "rechazada":
        continue
    clase = r["shape"]           # cubo | cilindro | prisma_triangular | no_objetivo
    ruta = r["original"]         # la ruta física no cambia
    recorte = r["derived"]       # puede ser None
    marcas = r["flags"]          # metadatos; no excluyen por sí mismos
```

`split_sessions` ya usa `effective_records` cuando existe
`label_corrections.jsonl` y añade `corrections_digest` (SHA-256 del archivo de
correcciones) para trazar qué versión de etiquetas produjo cada división. Sin
archivo de correcciones, su salida es byte a byte la de antes. Una imagen
reetiquetada sigue en su **sesión** original.

### Cobertura de negativos en la división (30/11/2026)

- Si al menos **tres grupos independientes** (sesiones unidas por duplicados)
  contienen `no_objetivo`, `split_sessions` revisa los 512 barajados y elige,
  entre los que tienen las tres formas positivas **y** ≥ 1 negativo en
  train/validation/test, el mejor según este orden: 1) **máximo del mínimo de
  negativos entre los tres conjuntos** (train incluido); 2) máximo de
  min(validation, test); 3) el primero en el orden de barajado (depende solo de
  la semilla y los datos). Si ninguno cumple, se queda con el primer candidato
  válido para las formas positivas (comportamiento anterior) y `training_ready=False`.
- Sin negativos (o con menos de tres grupos con negativos) la asignación es la
  misma que antes; sin negativos, `split_sessions.json` es idéntico byte a byte.
- Advertencias separadas: "Negativos sin cobertura…", "Nuevas normalizaciones
  pendientes…" y "Hay muestras sin revisar…"; esta última **solo** si hay
  originales no aceptados o no decodificables (antes salía siempre que
  `training_ready` era `False`).
- Si hay negativos y train tiene menos de 10 (`MIN_TRAIN_NEGATIVES`):
  `training_ready=False` con el aviso "Pocos negativos en entrenamiento…"
  (**bloqueante**).
- Aviso informativo, **no bloqueante**, si validation o test tienen menos de 10
  negativos (`MIN_EVAL_NEGATIVES`).
- El diagnóstico en seco de `dataset/inventory.py::dry_split` no se modificó:
  sigue evaluando solo las clases de su perfil.

### Modo "bloques": división por bloques de tiempo con cobertura de color (M0d, 01/12/2026)

**Motivo.** Las sesiones 06–09 se tomaron en el mismo lugar y con la misma luz,
y cada color nuevo quedó en una sola sesión (06 rojo, 07 azul, 08 verde, 09
negativos). Repartiendo sesiones completas es imposible tener los tres colores
en train, validation y test. `split_sessions(root, mode="bloques")` reparte
**bloques de tiempo** dentro de cada sesión sin perder las garantías contra fugas.

`split_sessions(root)` sin `mode` sigue siendo el modo **"sesiones"** y su salida
es byte a byte la de antes (comprobado con fixtures sintéticos frente al código
anterior). En la UI (Dataset → Herramientas) el selector viene en **"bloques"**
por defecto y el botón se llama "Preparar división".

**Algoritmo** (`dataset/tools.py::_split_blocks`):

1. Registros efectivos (`dataset.labels`), solo `camara_real` registrados en el
   manifiesto y no rechazados (misma población que el modo sesiones).
2. Por (sesión, forma, color), orden por `captured_utc` y cortes de
   `BLOQUE_FOTOS = 8` fotos consecutivas; si el último bloque queda con menos de
   `BLOQUE_MIN_FOTOS = 4`, se une al anterior. Los bloques son indivisibles.
3. Union-find de bloques: **duplicados exactos** (huella de píxeles del original,
   del recorte o de un normalizado; mismo criterio y mismos errores que el modo
   sesiones) y **ráfagas**: dos fotos consecutivas del mismo flujo separadas
   ≤ `RAFAGA_VENTANA_S = 1.5 s` (parámetro `burst_window_s`). Cada grupo unido
   va entero a un subconjunto.
4. **Sesión reservada para test** (`reserved_test`, lista de ids). Por defecto,
   la sesión más reciente que tenga positivos de las 3 formas y de los 3 colores.
   Todo grupo que toque una sesión reservada va a test (también las fotos de
   otras sesiones duplicadas con ella; se avisa). Si no existe ninguna sesión
   así: aviso "Sin sesión independiente de prueba…" y `training_ready=False`.
5. El resto se reparte train/validation (~80/20 en fotos) **estratificado por
   clase** (forma+color; los negativos, por su color, incluido `sin_color`) con
   la semilla. Toda clase con ≥ 2 grupos tiene al menos uno en validation y al
   menos uno en train.
6. **Margen**: `MARGEN_FOTOS = 2` fotos a cada lado de cada frontera temporal
   entre subconjuntos distintos del mismo flujo se excluyen y se listan en
   `excluded_margin` (con su bloque, grupo, subconjunto previsto y frontera).
   Se aplica a cualquier frontera (train|validation y, si un duplicado arrastra
   un grupo a test, también a la de test), no solo a train|validation.

**`training_ready=True` solo si** (cada causa tiene su advertencia con color,
subconjunto y cantidad): cada color rojo/verde/azul, **contando solo
positivos**, tiene fotos en train, validation y test; las 3 formas positivas
están en cada subconjunto; train tiene ≥ 10 negativos; todos los `captured_utc`
son válidos; hay sesión reservada; y, como en el modo sesiones, no hay muestras
sin revisar ni normalizaciones pendientes. **Informativos** (no bloquean):
< 10 positivos de un color en validation o test, < 30 en train, sesión
reservada sin negativos, fotos arrastradas a test por duplicado, bloques unidos
por ráfaga/duplicado y el resumen del margen. Los negativos (con o sin color)
**nunca** cuentan para la cobertura de color.

**Esquema de `metadata/split_sessions.json` (versión 3, `"mode": "bloques"`).**
Campos nuevos: `mode`, `scope`, `parameters`, `reserved_test`,
`session_subsets`, `groups` (id, subconjunto, clase, fotos, sesiones, bloques
con primera/última hora y `linked_by`), `excluded_margin`; cada item lleva
además `block`, `group` y `captured_utc`; cada resumen añade
`positive_colors` y `shape_color`. Se mantienen `valid`, `training_ready`,
`seed`, `items[].subset`, `summary` (`total`/`shapes`/`colors`) y `warnings`.
Se sube la versión porque **`sessions` deja de describir la asignación**: queda
vacío a propósito. Un lector del esquema 2 que asigne por `sessions` (p. ej.
`training/pipeline.py` de la rama M2) no encuentra ninguna sesión y **rechaza**
la división ("Sesiones con muestras que no están en el split"), en vez de
mezclar subconjuntos. `inventory.read_split_info` y `describe_split` leen ambos
esquemas. **Pendiente para M2**: leer `items[].subset` cuando `mode == "bloques"`
(no se tocó su código). Cualquier corrección de etiquetas, revisión o captura
sigue invalidando el archivo (`{"valid": false, ...}`) como hasta ahora.

**Límites honestos.**

- Este modo **valida dentro de la misma configuración** (misma luz, mismo lugar,
  mismas figuras físicas). Bloques vecinos de una misma sesión se parecen mucho
  aunque haya margen: las métricas de validation serán optimistas. La **única
  prueba independiente es la sesión reservada**, y solo en la medida en que se
  tomó otro día. **No prueba robustez ante luz distinta**; para eso hace falta
  capturar con otra iluminación.
- El criterio de ráfaga es solo temporal (no hay id de ráfaga en el manifiesto).
  1,5 s es una heurística **no calibrada con el dataset real**: si las capturas
  manuales se hicieron a menos de 1,5 s, un flujo entero puede quedar en un solo
  grupo (se avisa: "Clase …: N bloques unidos en un solo grupo…"). Los
  near-duplicates por dHash **no** se unen; solo los duplicados exactos.
- Con bloques de 8 y margen de 2, un bloque de validation rodeado de train
  pierde la mitad de sus fotos. En el fixture sintético de las pruebas (24 fotos
  por forma y color) el margen excluye 72 de 280 fotos (26 %); con el dataset
  real la proporción dependerá de cuántos bloques tenga cada flujo.
- Probado solo con fixtures sintéticos; **no se ha ejecutado sobre el dataset
  real** (escribiría en `metadata/`).

## Limitaciones

- La "sesión de uso" de la copia de seguridad es el proceso: la UI y la CLI
  respaldan una vez por ejecución.
- Deshacer un evento `review` restaura el estado previo que registró el propio
  evento; si `reviews.json` se cambió por otra vía entre medias, manda `reviews.json`.
- La orientación mostrada es la registrada en el sidecar; los originales legados
  sin sidecar se muestran sin rotar.
- `cv2.imread` en Windows no abre rutas con caracteres no ASCII. Esto afecta a
  `split_sessions` (código previo a M0b); la herramienta lee bytes y decodifica
  en memoria, así que no lo sufre.
- La herramienta no decide etiquetas: **la revisión real de las 250 fotos queda
  pendiente del usuario.**
