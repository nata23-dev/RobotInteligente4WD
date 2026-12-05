# Plan técnico v3 — Estrategia incremental con figuras rojas (addenda al plan v2)

**Versión:** 3 · domingo 29/11/2026, ~17:30 (México centro) · **Base revisada:** `feat/fase-03-vision` @ `ce1fcaf` · **Entrega:** lunes 30/11/2026
**Relación con v2:** este documento **no reconstruye** `PLAN_TECNICO_INTEGRADO_FASES_04_09.md`. Donde se contradicen, **prevalece este documento**. Todo lo no mencionado aquí (contratos, difusa Mamdani/centroide, propietario de sesión, compuertas físicas P0–P6, niveles N0–N8, modos de autonomía) **sigue vigente sin cambios**.
**Prompts asociados (en `prompts/`):** `PROMPT_M0_ADENDA_PERFILES_ROJO.md` (se pega a continuación de `PROMPT_M0_INVENTARIO_DATASET.md`) · `PROMPT_M0B_REVISION_ETIQUETAS.md` (nuevo) · `PROMPT_M1_CONTRATOS.md` (**sin cambios**).

## 1. Decisión de estrategia

La primera versión funcional se construye **solo con las tres figuras rojas** (cubo, cilindro, prisma triangular). Azul y verde se incorporan después **ampliando el dataset y reentrenando con la misma arquitectura**. La ausencia de azul/verde **no bloquea** el entrenamiento inicial ni la lógica difusa, la heurística, el simulador, el Runner ni la integración.

Por qué es viable sin rediseñar nada:
- El color y la forma ya son características independientes: la detección por color es HSV (existente) y la CNN **no recibe el color** (contrato `CropRequest`, M1). Los contratos conservan `COLORS = (rojo, verde, azul)`.
- El destino de depósito se decide **por forma**, no por color (invariante I8 de M4).
- Las clases de la CNN son las mismas en ambos perfiles: `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`. Ampliar a nueve tipos de pieza cambia **los datos**, no la arquitectura.

## 2. Estado real del dataset (verificado en lectura sobre `ce1fcaf`; la copia local puede tener más)

| Concepto | Valor |
|---|---|
| Originales | 250 (todos `camara_real`, 320×240), 161 recortes derivados; sin negativos, sin revisiones, sin `split_sessions.json` |
| `cubo` rojo | 90 (sesion_01: 55 · sesion_02: 35) |
| `cilindro` rojo | 50 (sesion_01: 19 · sesion_02: 31) |
| `prisma_triangular` rojo | 50 (**solo sesion_02**) |
| `cubo` azul | 59 (solo sesion_01) · `cubo` verde: 1 (sesion_01) |
| Sesiones independientes | **2** (el proyecto exige ≥ 3 grupos independientes con cada clase en train/validación/prueba) |

Coincide con el inventario de la consolidación del 29/11 (134 originales en sesion_01: cubo rojo 55, cubo azul 59, cubo verde 1, cilindro rojo 19) más 116 añadidos en `ce1fcaf` (sesion_02).

**Observaciones de calidad** (medidas en lectura; revisión visual parcial: 3 hojas de contactos de 24 miniaturas, no exhaustiva):
- **Iluminación muy distinta entre sesiones:** brillo medio mediano ≈ 118 (cubo rojo s01) y 150 (cilindro rojo s01) frente a ≈ 75–82 (todas las figuras de s02). Nitidez mediana ≈ 32–51 en s01 y 73–78 en s02.
- **Forma ↔ sesión confundidas:** el prisma existe solo en s02, con un único fondo y una única iluminación. Una CNN podría aprender "fondo oscuro = prisma". Es el riesgo principal del dataset actual y condiciona cómo se capturan las sesiones nuevas (sección 3.3).
- **Etiquetas dudosas confirmadas visualmente:** en `cubo/rojo/sesion_01` hay al menos un cubo **azul claro** etiquetado como rojo; hay fotos con un **brazo/mano**, **prendas rojas y negras** y objetos de fondo. Las prendas rojas sirven como candidatos a **negativos de objeto rojo** (siempre que se etiquete el recorte/objeto correcto; ver M0b).
- Las 59 fotos de `cubo azul` muestran un cubo azul real: no son basura. Se **conservan** y quedan **fuera del perfil inicial** (reservadas para el perfil final). No se borran ni se reetiquetan por ser azules.
- Miniaturas de originales con orientación aparentemente girada: es coherente con que la orientación se aplique en los derivados; **no se afirma**, se comprueba con la revisión existente de orientación/recorte.

Nada de esto es validación de entrenamiento ni medida física.

## 3. Perfiles de cobertura

### 3.1 Definición (los perfiles son datos configurables, no constantes en el código)

| | `inicial_rojo` (ahora) | `final_nueve` (después) |
|---|---|---|
| Clases positivas | cubo·rojo, cilindro·rojo, prisma_triangular·rojo | las 9 combinaciones forma×color |
| Meta por clase (decidida por el usuario) | **50** fotos aceptadas | 50 por combinación (450 en total) |
| Negativos (`no_objetivo`) | **objetos rojos ajenos**; meta orientativa ≈ 45–60 repartida en ≥ 3 sesiones | 100–150 orientativo, con objetos rojos, verdes y azules |
| Grupos independientes (requisito de `split_sessions`) | ≥ 3 por clase, incluida `no_objetivo` | ≥ 3 por clase |
| Fotos azules/verdes existentes | `fuera_de_perfil`: se informan, no cuentan como brecha ni se eliminan | cuentan |
| Entrena CNN | sí (3 formas + `no_objetivo`) | sí (mismas clases, más datos) |

Las metas de 50 y de negativos son **objetivos de captura, no garantía estadística**. Reportes futuros deben decir "meta inicial", nunca "cantidad suficiente".

### 3.2 Niveles de preparación (se calculan, no se declaran)

- **C1 · captura incompleta:** falta alguna clase del perfil o hay < 3 grupos independientes.
- **C2 · entrenable:** ≥ 3 grupos independientes por clase, cada clase presente en train/validación/prueba (`training_ready` real), etiquetas revisadas sin sospechosas pendientes y sin originales `rechazada` contados.
- **C3 · meta inicial cumplida:** C2 + ≥ 50 aceptadas por forma (contando solo imágenes **efectivas**: sin duplicados de ráfaga) + negativos en ≥ 3 sesiones.

### 3.3 Lo que falta hoy y cómo capturarlo (acción del usuario, ~1 h)

Brecha actual: cubo 2 sesiones, cilindro 2, **prisma 1**, **negativos 0**. Mínimo para C2: **3 sesiones nuevas** (`sesion_03`, `sesion_04`, `sesion_05`), y cada una debe cumplir:
1. **Las tres figuras y los negativos en la misma sesión** (misma luz y fondo), para que la forma no se confunda con la sesión.
2. **Luz y fondo distintos entre sesiones** (una clara, una media, una con sombra/lateral) para que la CNN vea variedad real.
3. ≈ 10–15 fotos por forma y ≈ 15–20 negativos por sesión, **reposicionando** la figura entre disparos (distancia, perspectiva, posición, giro). Las ráfagas casi idénticas cuentan poco.
4. Negativos (etiqueta `no_objetivo`, con `negative_kind`): objetos rojos que no son figura (prenda, vaso, marcador, cinta, bola), figura **parcial/ocluida**, mano sosteniendo objeto rojo, fondo con rojo.
5. Capturar con las herramientas existentes de Dataset Studio. No hace falta esperar a M0b para capturar.

Resultado esperado: prisma pasa a 4 sesiones, cubo y cilindro a 5, negativos a 3. Con solo 3 grupos por clase la prueba será **una sola sesión**: sirve para detectar fugas, no para estimar precisión fina; reportar con esa salvedad.

## 4. Estrategia de la CNN (modifica M2)

- **Perfil `inicial_rojo`:** clases `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`. Se guarda `profile: "inicial_rojo"` en `metadata.json` del modelo, y la aplicación lo muestra.
- **Escala de grises como estrategia por defecto.** Entrenar solo con rojo y entrada RGB induce a usar "rojo" como señal; los grises más aumentos de brillo/contraste/gamma lo evitan. Los **negativos rojos** obligan además a distinguir por forma y no por color. Se compara en **validación** contra RGB con aumentos de tono/permutación de canales/grises aleatorios; gana la mejor en validación y se justifica en el reporte. `PreprocessSpec.channels` (`rgb|gray`) de M1 ya lo soporta: **M1 no cambia**.
- Aumentos fotométricos amplios (brillo/contraste/gamma), porque la iluminación entre sesiones difiere mucho.
- **Qué no se puede afirmar con datos solo rojos:** independencia de color demostrada. Con rojo solamente no existe la validación dejando un color fuera. El informe dirá "modelo del perfil inicial; independencia de color pendiente del perfil final". Diagnóstico permitido, solo tras elegir modelo y umbrales y nunca como selección: evaluar las 59 fotos azules **ya revisadas** del cubo como prueba cualitativa de color, informándolo como diagnóstico limitado a una forma.
- Todo lo demás de M2 sigue: ONNX+`cv2.dnn` con paridad, `.venv-train`, umbrales en validación, prueba una sola vez, `min_crop_px`, rechazo, consenso N/M. M2 debe leer **etiquetas efectivas** (`dataset/labels.py`, M0b), no la carpeta.
- **Ampliación futura:** agregar sesiones azul/verde → `final_nueve` → reentrenar con el mismo script, mismo `PreprocessSpec` y clases. Un modelo nuevo es un paquete `models/<versión>/` distinto; el inicial se conserva.
- El Runner solo usa un modelo con `metadata.json` válido; sin él sigue "Figura pendiente de clasificación CNN". No se inventan confianzas.

## 5. Herramienta de revisión y corrección de etiquetas (nuevo módulo M0b)

Necesaria porque hay etiquetas erróneas y problemas de iluminación **y** la CNN no puede entrenarse con ellas. Diseño completo en `prompts/PROMPT_M0B_REVISION_ETIQUETAS.md`. Resumen:
- **Capa de correcciones aditiva** (`metadata/label_corrections.jsonl`, solo se añaden eventos; deshacer = evento nuevo). `images/`, `derived/`, `manifest.csv` y el sidecar **nunca** se modifican; las fotos no cambian de carpeta.
- Resolución de la **etiqueta efectiva** en un único punto (`dataset/labels.py`); `split_sessions` y el entrenamiento la usan. Sin correcciones el comportamiento es idéntico al actual.
- Pestaña "Revisión de etiquetas" en Dataset Studio (cuadrícula, vista grande, atajos de teclado, aceptar/rechazar, marcas de iluminación/desenfoque/oclusión, deshacer) y CLI por lotes (CSV editable).
- Consume la lista de sospechosas que produce M0 (color dominante ≠ color etiquetado, iluminación atípica).
- Las marcas de iluminación **no excluyen por sí solas**: las fotos con luz difícil aportan robustez. Solo `rechazada` excluye; decide el usuario.

## 6. Cambios por módulo

| Módulo | Cambio |
|---|---|
| M0 | Adenda: perfiles, sospechosas, estadísticas de iluminación por sesión, dataset versionado en Git. Puede ejecutar `inventory` sobre el dataset del worktree |
| **M0b (nuevo)** | Rama `feat/fase-04-revision-etiquetas`. Dueño: `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py`, tests, doc; edición mínima en `dataset/tools.py::split_sessions` y un gancho en la UI de Dataset Studio |
| M1 | **Sin cambios** |
| M2 | Perfil inicial, grises por defecto, lee etiquetas efectivas (`dataset/labels.py`), `profile` en `metadata.json` |
| M3, M4, M5 | **Sin cambios.** El simulador usa las tres formas; el color no interviene en la decisión |
| M6 | Muestra el perfil del modelo; **no** es dueño de `ui/dataset_review.py` ni del gancho de M0b (resolver al fusionar) |
| M7a | Sin cambios |

Propiedad de archivos actualizada: añadir la fila M0b y excluir esos archivos de `ui/**` de M6.

## 7. Ciclo completo con solo rojo

El objetivo sigue siendo detección → clasificación → alineación → aproximación → recogida → transporte → depósito → verificación, **condicionado a P0–P6** (sin cambios). Con figuras rojas basta para probarlo todo: el destino depende de la forma, los marcadores/estaciones son independientes del color y la difusa/heurística no usan el color. Azul y verde solo ampliarán la detección HSV y el dataset del perfil final.

## 8. Calendario real (ahora: domingo 29, ~17:30; entrega lunes 30)

El calendario del v2 (viernes→lunes) queda obsoleto, y M0–M5 **no están ejecutados ni publicados**. Orden realista por dependencia, sin prometer resultados físicos:

| Cuándo | Software (agentes) | Usuario |
|---|---|---|
| Ahora | Lanzar **M0b** (necesario para limpiar etiquetas), **M1** y la adenda de **M0**; **M3** y **M4** pueden arrancar en cuanto M1 esté fusionada | **Capturar sesiones 03–05** (sección 3.3) |
| Esta noche | M2 en cuanto haya C2 (entrenar y exportar ONNX); M5 | Revisar etiquetas con M0b; P0 sin energía de motores |
| Lunes mañana | M6; N2 (simulación) y N3 (fotos reales offline) | Pulsos manuales (P1) solo si P0 contenido |
| Lunes, punto de control | **Decidir con evidencia el alcance de la demostración**: N3 offline + N2 simulación + N4 sombra son alcanzables; N5 en adelante dependen de P0/P1/P2 y de tiempo | Reporte, ZIP, video |

Con las horas restantes **no es razonable prometer el ciclo físico completo**; la meta se conserva y el nivel alcanzado se informa con su nivel de evidencia.

## 9. Riesgos nuevos

| Riesgo | Mitigación |
|---|---|
| Prisma en una sola sesión/fondo: la CNN aprende el fondo | Sesiones 03–05 con las tres figuras y negativos en la misma luz/fondo |
| Etiquetas erróneas en `cubo/rojo` | M0b + sospechosas de M0; sin C2 hasta revisar |
| Brecha de iluminación entre sesiones | Aumentos fotométricos; sesiones nuevas con luz variada; informe por sesión |
| Solo rojo ⇒ la CNN usa el color | Grises por defecto + negativos rojos; informe sin afirmar independencia de color |
| Test de una sola sesión | Reportar la limitación; ampliar sesiones si hay tiempo |
| Dataset ahora versionado (política colaborativa del 29/11) | Backups siguen privados en `.tools/`; M0 informa estado Git de los originales |

## 10. Pendientes del usuario

1. Capturar sesiones 03–05 y avisar cuando estén en el repositorio local para fijar el SHA base.
2. Indicar la hora real límite de entrega del lunes.
3. P0 (rueda al encender), baterías, medidas de figuras, método de sujeción y de depósito.
4. Confirmar si las 59 fotos del cubo azul se conservan tal cual para el perfil final (propuesta: sí, fuera del perfil inicial).
