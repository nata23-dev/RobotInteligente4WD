# 05 — Inventario de datos y modelos (CNN), reproducibilidad y gobernanza de artefactos

**Agente:** M21 · **Fecha:** 2026-12-04 · **Fuente de datos auditada (solo lectura):** `C:\RobotInteligente4WD_wt\Datos` (`origin/data/dataset-2026-12-04` @ `61c17b2`)

> **Integridad de datos (inicio de sesión, [verificado ejecutando]):**
> - `dataset\` (2 824 archivos): `4F49BAD632E88EC4BC57009C82240596DF5462032A83BED1E77A823D87F8F61E`
> - `dataset\metadata\` (6 archivos): `95E2BED435CB0A803B9C459B31E81D5F0AB32B7EE7189EBCC999F11AFC9E1794`
> - `models\` (180 archivos): `862D04A5C628610E314CF4E4F134C77FEC31430D749D1E466F295287D49E8EBC`
> - Nota: no existe `metadata\` en la raíz de `Datos`; los metadatos residen en `dataset\metadata\`.

---

## 1. Inventario del dataset real (`Datos/dataset/`)

Basado en la matriz de cobertura generada por M18 sobre `Datos/dataset/` (**[reportado por otro agente sin verificar]**, verificado en `origin/feat/fase-18-anotador-y-captura:evidencias/fase18_anotaciones/matriz_cobertura.md`) y conteo directo de archivos (**[verificado ejecutando]**):

- **Total aceptado de cámara real:** **1 834 fotos** (**1 633 positivas** + **201 negativas** `no_objetivo`) distribuidas en **13 sesiones** (`sesion_01` a `sesion_13`).
- **Cobertura por forma × color (positivos):**
  - `cubo`: 551 (210 rojo, 152 verde, 189 azul)
  - `cilindro`: 532 (244 rojo, 148 verde, 140 azul)
  - `prisma_triangular`: 550 (271 rojo, 145 verde, 134 azul)
- **Cobertura por sesión × color:**
  - Rojo: 10 sesiones (`s01..s06`, `s10..s13`).
  - Verde: 5 sesiones (`s08`, `s10..s13`).
  - Azul: 5 sesiones (`s01`, `s07`, `s10`, `s12`, `s13`). **Ausente en `s11` (luz de demo).**
  - Negativos (`no_objetivo`, n=201): presentes en 8 sesiones (`s03:1, s04:30, s05:20, s06:1, s09:18, s10:54, s12:44, s13:33`). **Ausentes en `s11` (luz de demo).**
- **Huecos críticos en forma × color × distancia × brillo (M18):**
  - **59 de 108 celdas están vacías (`n = 0`)** y **16 celdas son pobres (`1 ≤ n ≤ 9`)**.
  - **Sesgo severo de distancia en azul y verde:** prácticamente **100% de las fotos azules** (`461/463`) son «cerca» (`≥ 120 px`), con **0 fotos lejos (`< 60 px`)** y solo 2 a distancia media. En verde, >80% son «cerca».
  - **Sesgo de iluminación:** 0 fotos en luz `media_alta` para verde (todas las formas) y para cilindro/prisma azul; casi 0 fotos en luz `oscura` fuera de cubo rojo (12) y cilindro rojo (1).
  - **Anotaciones de cajas (verdad-terreno):** **0 cajas anotadas** todavía por la operadora (la muestra estratificada y el anotador existen en M18 sin ejecutar).

---

## 2. Inventario completo de modelos y artefactos de Colab (`Datos/models/` y `Datos/colab/`)

Inspeccionado directamente en `C:\RobotInteligente4WD_wt\Datos` (**[verificado ejecutando]** y **[verificado leyendo código]**):

| Artefacto / Carpeta | Arquitectura y parámetros | Sesiones usadas | Pesos disponibles | ¿Métricas reproducibles? | Hallazgo clave |
|---|---|---|---|---|---|
| `models/current/` (= `models/colab-m11b-final-v1/`) | 3×Conv `[48,96,192]` + BN + GAP + Dense(4), **212 068 params**, solo forma, `(64,64,6)` | `s01..s13` (`n=1025`, **`no_holdout=true`**) | `modelo.keras`, `model.onnx`, `weights.npz` (**falta `.h5`**) | **NO** (0 sesiones retenidas en `Datos`; prohibido evaluar con datos de entrenamiento) | **`thresholds: {confidence: 1.0, margin: 1.0}`** — bloquea toda confirmación en vivo por defecto. |
| `models/m2d-20261203-eval-s42-forma-color/` | 3×Conv `[16,32,64]` + BN + GAP + 2 cabezas (forma+color), **24 807 params**, `(64,64,6)` | Train `s01..s08` (bloques), eval `s10`, no vistas `s12..s13` | `.keras`, `.h5`, `.weights.h5`, `.onnx`, `.npz` + CSVs | **SÍ** (paridad CSV ≤ 9.9e-7, M20) | Exactitud en `val`: 60.4%; `s10`: 33.5%; **`s12+s13`: 35.5%** (ECE 0.318). |
| `models/m2d-20261203-final-forma-color/` (= `current_prev_antes_colab/`) | Igual que `m2d-eval-s42` (24 807 params, 2 cabezas) | `s01..s11`, no vistas `s12..s13` | `.keras`, `.h5`, `.weights.h5`, `.onnx`, `.npz` | **SÍ** (solo en `s12+s13`, sin val propia) | Exactitud en **`s12+s13`: 39.6%** (macro-F1 0.389, ECE 0.335). |
| `models/_m2d_fase2/` y `models/_m2e/loso/` | Experimentos exploratorios y LOSO (`s01..s09` + `s11`) | `s01..s09` + `s11` | Solo predicciones OOF / logs (**sin pesos** en LOSO) | Parcial (solo OOF guardados, no re-inferible en vivo) | En `oof_s01_s09`: 55.4%; `s11`: 61.5%. Calibración temperatura `T*=1.823` reduce ECE a la mitad (`0.184 → 0.105`). |
| **`colab/m11b_evaluado/`** *(hallazgo directo de M21)* | 3×Conv `[48,96,192]`, `capacity=3`, `best_epoch=42`, solo forma, `seed=42` | Train/Val bloques + **`externa_s11` retenida** | **`modelo.keras` (2.61 MB)**, `paridad.npz`, `metricas.json`, `curvas.png`, `matriz.png`, `cuadricula.json` | **SÍ (recuperable)** — los pesos SÍ existen aquí aunque no fueron copiados a `models/`! | **`val (n=200)`: 74.5% acc / 0.713 macro-F1**; **`externa_s11 (n=56)`: 78.6% acc** (**88.4% en rojo**, `n=43`: cubo 100%, prisma 100%, cilindro 64.3%; verde 46.2%; 0 azul/neg). También tiene `thresholds=1.0/1.0` porque no alcanzó ≤2% FP. |
| `colab/m11b_final_sin_retenidos/` | Origen crudo de `models/colab-m11b-final-v1` | `s01..s13` (`no_holdout`) | `modelo.keras` (2.61 MB), `paridad.npz`, `metricas.json`, `curvas_final.png` | **NO** (sin holdout) | Misma corrida ya importada a `models/current`. |
| `colab/Data_colab.zip` | Paquete de recortes de entrada a Colab (5.50 MB) | `s01..s13` (localizador M11b) | ZIP de recortes PNG | — | **Incompatible** con recortes M14 (`48.6%` cambio de clase si se mezclan). |

> **Nota crítica sobre M20:** M20 auditó `Datos` en el commit anterior `42174b08`, antes de que se subiera `colab/` en `61c17b2`, por lo que reportó como ausentes los pesos de `m11b_evaluado`. **M21 confirma ejecutando que `Datos/colab/m11b_evaluado/modelo.keras` SÍ está presente**, aunque aún **no** está exportado a `model.onnx`/`weights.npz` ni validado en `s12+s13` o en una sesión nueva completa con azul y negativos.

---

## 3. Qué falta en datos y modelos

1. **Sesión(es) de prueba independiente real (`sesion_14` / `sesion_15`)**: capturada bajo la **iluminación y montaje definitivos de la demo**, con las 3 formas, los colores del alcance elegido (al menos rojo; idealmente rojo+verde+azul a distancias lejos/media/cerca) **y negativos reales del fondo de exposición**. Esta sesión **jamás** debe tocar entrenamiento ni selección de hiperparámetros.
2. **Anotaciones manuales de cajas (M18)**: etiquetar la muestra estratificada para medir IoU real del localizador (M14 vs. HSV base).
3. **Reentrenamiento coherente con el localizador en vivo**:
   - Si en vivo se usa `hsv_rangos` con `enabled_colors=["rojo"]`: exportar recortes generados con ese mismo localizador y entrenar en `colab_v2` (M20).
   - Si en vivo se usa `robusto` + `crop_refine` (M14): usar `exportacion_colab_m14/Data_recortes_m14.zip` y entrenar en `colab_v2`.
4. **Calibración de temperatura `T*` y umbrales operativos reales**: nunca dejar `thresholds = 1.0 / 1.0`. Elegir `(confidence, margin, N/M)` con trade-off explícito entre tasa de falsas confirmaciones y cobertura en la partición de validación cross-sesión, y congelarlos antes de tocar la sesión de prueba independiente.
5. **Paquete completo de entrega del modelo**: asegurar que el modelo final en `models/current/` incluya **simultáneamente** `.keras`, `.h5` (exigido por `build_delivery.py`), `model.onnx`, `weights.npz`, `classes.json`, `metadata.json`, `metricas.json`, `curvas.png` y `matriz.png`.

---

## 4. Gobernanza: dónde debe vivir cada artefacto y convención de nombres/versiones

### 4.1 Dónde vive cada artefacto

| Tipo de artefacto | Destino oficial | Motivo |
|---|---|---|
| **Originales del dataset** (`dataset/images/**`) y **metadatos** (`dataset/metadata/*`) | **Rama `data/dataset-YYYY-MM-DD` en Git** (solo lectura para agentes) + respaldo en Drive | Inmutabilidad, trazabilidad por SHA-256 y reproducibilidad del entregable. |
| **Anotaciones manuales de cajas** (`anotaciones_*.json`) | **Rama `data/*` en Git** | Verdad-terreno liviana y reutilizable para evaluar cualquier detector futuro. |
| **Modelos candidatos evaluados y modelo oficial `current/`** (`modelo.keras`, `modelo.h5`, `model.onnx`, `weights.npz`, `metadata.json`, `metricas.json`, `curvas.png`, `matriz.png`) | **Rama `data/*` en Git** (solo versiones promovidas/evaluadas, ≤ ~10 MB c/u) + ZIP final | Garantiza que **toda métrica publicada tenga sus pesos en el mismo directorio**. |
| **Paquetes ZIP de exportación a Colab** (`Data_*.zip`), checkpoints intermedios, corridas descartadas de cuadrícula y **videos largos** | **Google Drive** (o carpeta local `.tools/` ignorada por Git) | Evita inflar Git con binarios temporales o regenerables. |
| **Derivados temporales, cachés de recortes, logs de pruebas locales** | **Descartables** (`.gitignore`, regenerables desde originales + script) | Nunca mezclar con originales ni versionar. |

### 4.2 Convención obligatoria de nombres y versiones (regla «sin pesos no hay métrica»)

Formato único de carpeta de modelo:
```text
cnn_<localizador>_<alcance>_<AAAAMMDD>_v<N>_<rol>
```
Ejemplos:
- `cnn_m14robusto_rojo_20261205_v1_eval` (evaluado con holdout estricto; se reportan sus métricas en el PDF)
- `cnn_m14robusto_rojo_20261205_v1_prod` (copiado a `models/current/` solo si supera criterios y conserva referencia SHA-256 al `eval`)

**Invariantes de registro:**
1. Prohibido guardar `metricas.json` sin `modelo.keras`, `modelo.h5`, `model.onnx`, `weights.npz` y `metadata.json` en la **misma** carpeta.
2. Todo `metadata.json` debe registrar: `detector_origen` (`hsv_rangos` o `m14_robusto`), `preprocessing_id`, `sesiones_train`, `sesiones_val`, `sesiones_test_holdout`, `sha256` de cada peso y `thresholds` reales (si `target_met=false`, bloquear promoción automática a `current/`).
3. Nunca promover un modelo `no_holdout=true` a `models/current/` si no existe al lado el directorio `*_eval` completo con pesos y métricas reproducibles.
