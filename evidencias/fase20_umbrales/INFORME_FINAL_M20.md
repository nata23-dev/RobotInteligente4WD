# Informe Final M20 — Evaluación honesta de la CNN, calibración de umbrales y Colab v2

**Rama:** `feat/fase-20-umbrales-cnn` (base: `origin/feat/fase-09-integracion` @ `355fdd1`)  
**Worktree de trabajo:** `C:\RobotInteligente4WD_wt\Umbrales`  
**Worktree de datos (solo lectura):** `C:\RobotInteligente4WD_wt\Datos` (`origin/data/dataset-2026-12-04` @ `42174b08f21adf8316f80ca919d06e598150a36a`)  
**Restricciones cumplidas:** solo archivos nuevos; sin escribir en `Datos`; sin modificar `models/`, `ai/perception.py`, `app/vision_config.py`, `autonomy.local.json`, ni archivos de M11b; sin TensorFlow instalado.

---

## 1. Tabla modelo × partición válida sin fuga

| Modelo (`Datos/models/`) | Estado de evaluación | Partición válida sin fuga | n | Exactitud [IC95 boot] | Macro-F1 [IC95 boot] | ECE bruto [IC95] | T* (solo val) | ECE post-T [IC95] | NLL bruto → post-T |
|---|---|---|---:|---|---|---|---:|---|---|
| **`current`** (= `colab-m11b-final-v1`) | **NO EVALUABLE hoy** (`no_holdout=true`, entrenado con `s01..s13`) | Ninguna en `Datos` | 0 | — (prohibido evaluar con datos de entrenamiento) | — | — | — | — | — |
| `m2d-20261203-eval-s42-forma-color` | Evaluable (paridad CSV `máx |Δp| ≤ 9.9e-7`) | `validation` (bloques `s01..s08`, misma luz; ajuste de T*) | 96 | `0.604` `[0.500, 0.708]` | `0.623` `[0.525, 0.711]` | `0.151` `[0.100, 0.243]` | `0.963` | `0.146` `[0.089, 0.233]` | `0.849 → 0.849` |
| `m2d-20261203-eval-s42-forma-color` | Evaluable (paridad CSV `máx |Δp| ≤ 8.3e-7`) | `test_s10` (ya consumida en M2d; sin ajuste) | 164 | `0.335` `[0.262, 0.403]` | `0.337` `[0.263, 0.404]` | `0.194` `[0.150, 0.264]` | `0.963` | `0.202` `[0.158, 0.272]` | `1.329 → 1.341` |
| `m2d-20261203-eval-s42-forma-color` | Evaluable (capturada 6 h después; sin ajuste) | `unseen_sesion_12` (casi sin verde con HSV base) | 263 | `0.331` `[0.274, 0.392]` | `0.321` `[0.259, 0.381]` | `0.512` `[0.468, 0.583]` | `0.963` | `0.512` `[0.467, 0.581]` | `3.930 → 4.063` |
| `m2d-20261203-eval-s42-forma-color` | Evaluable (capturada 6 h después; sin ajuste) | `unseen_sesion_13` (casi sin verde con HSV base) | 247 | `0.381` `[0.320, 0.449]` | `0.374` `[0.315, 0.439]` | `0.132` `[0.107, 0.193]` | `0.963` | `0.153` `[0.120, 0.209]` | `1.223 → 1.228` |
| `m2d-20261203-eval-s42-forma-color` | Evaluable | `unseen_sesion_12_13` combinadas | 510 | `0.355` `[0.310, 0.394]` | `0.350` `[0.307, 0.387]` | `0.318` `[0.284, 0.369]` | `0.963` | `0.329` `[0.291, 0.375]` | `2.619 → 2.690` |
| `m2d-20261203-final-forma-color` (= `current_prev_antes_colab`) | Evaluable solo en `s12/s13` (entrenado con `s01..s11`) | `unseen_sesion_12_13` combinadas (sin validación propia → sin T*) | 510 | `0.396` `[0.351, 0.439]` | `0.389` `[0.347, 0.429]` | `0.335` `[0.302, 0.389]` | — | — | `2.575` |
| `_m2e/loso/base-8fd99271c6/s42` (OOF guardado, sin pesos) | Predicciones OOF guardadas (época 60) | `oof_s01_s09` (ajuste de T* cross-sesión) | 549 | `0.554` `[0.512, 0.597]` | `0.552` `[0.508, 0.594]` | `0.109` `[0.080, 0.154]` | **`1.823`** | **`0.052`** `[0.036, 0.096]` | `1.164 → 1.067` |
| `_m2e/loso/base-8fd99271c6/s42` (OOF guardado) | **Prueba externa `s11` (medida una vez; sin azul ni negativos)** | `oof_externa_s11` (limitada: 0 azul, 0 `no_objetivo`) | 52 | `0.615` `[0.481, 0.731]` | `0.376` `[0.317, 0.419]` | `0.184` `[0.133, 0.308]` | **`1.823`** | **`0.105`** `[0.072, 0.233]` | `0.841 → 0.857` |

* **Referencia histórica (no reproducible, pesos ausentes):** `colab-m11b-final-v1/metricas.json` registra para el *modelo previo de Colab* validación `n=200` (`acc=0.745`, `macro-F1=0.713`) y `externa_s11` `n=56` (`acc=0.786`, sin azul ni negativos), con `thresholds = 1.0/1.0` (`target_met=false`).
* **Hallazgo clave de calibración:** ajustar temperatura sobre bloques de la **misma luz** (`T* = 0.963`) no mitiga la sobreconfianza al cambiar de sesión (`ECE = 0.512` en `sesion_12`). En cambio, ajustar temperatura sobre predicciones **LOSO** (`T* = 1.823`) reduce el ECE a la mitad tanto en `s01..s09` (`0.109 → 0.052`) como en `sesion_11` (`0.184 → 0.105`).

---

## 2. Curva de operación: umbrales de confirmación y consenso N/M

**Tipo de evidencia:** calculado sobre secuencias de cuadros consecutivos reales (ráfagas con salto ≤ 5 s en `sesion_12 + sesion_13`: 103 ráfagas, 510 cuadros; simulación offline de `ShapeConsensus` real, sin cámara en vivo ni robot). Cuadrícula predeclarada de 200 combinaciones (`conf ∈ [0.50..0.95]`, `margin ∈ [0.10..0.55]`, `N/M ∈ {(1,1), (2,3), (3,5), (4,5), (4,6)}`).

### Resultado honesto frente al objetivo ≤ 2 % de falsas confirmaciones

* **NINGUNA de las 200 combinaciones cumple el objetivo estricto ≤ 2 % (cota superior Wilson 95 % sobre confirmados) en ninguno de los modelos evaluables (`0 / 200` en tracks y `0 / 200` en ventanas M).**
* Para `current` (`colab-m11b-final-v1`): **no evaluable** (entrenado sin holdout); sus umbrales guardados siguen en `1.0 / 1.0` (`target_met=false`, abstención total).
* **Comportamiento del ajuste manual de demostración `(conf=0.60, margin=0.20, 3 de 5)` sobre ráfagas reales no vistas (`sesion_12 + sesion_13`):**
  * `m2d-eval` (bruto y post-T): confirma `8 / 103` pistas (`7 / 82` positivos = **8.5 %** de cobertura), con **1** falsa confirmación (`12.5 %` sobre confirmados, IC95 `[2.2 %, 47.1 %]`).
  * `m2d-final` (bruto): confirma `18 / 103` pistas (`15 / 82` positivos = **18.3 %** de cobertura), con **3** falsas confirmaciones — **las 3 son confusión `cilindro↔cubo`** (`16.7 %` sobre confirmados, IC95 `[5.8 %, 39.2 %]`).
* **Mejor punto con 0 falsas confirmaciones puntuales (`0 / k`):**
  * `m2d-eval` bruto `(0.60, 0.30, 3/5)`: `6 / 6` correctas (`7.3 %` cobertura), `0` falsas confirmaciones, pero **IC95 Wilson superior = `39.0 %`** (muy lejos de ≤ 2 % por baja cobertura).
* **Comprobación única al final en `sesion_11` (OOF LOSO, `n=52` cuadros en `41` ráfagas; sin azul ni negativos):**
  * A `3 de 5`: confirma `0 / 41` pistas porque `sesion_11` se capturó como tomas aisladas (> 5 s entre fotos), no como ráfagas de ≥ 3 cuadros.
  * A `1 de 1`: `(0.60, 0.20)` confirma `30 / 41` con **6** falsas confirmaciones (**20.0 %**, 3 de ellas `cilindro↔cubo`); `(0.75, 0.55)` confirma `14 / 41` con **3** falsas confirmaciones (**21.4 %**).

---

## 3. Qué falta para una evaluación independiente

Detallado en [`docs/PROTOCOLO_EVALUACION_INDEPENDIENTE.md`](../../docs/PROTOCOLO_EVALUACION_INDEPENDIENTE.md):
1. Capturar una sesión completamente nueva (`sesion_14_externa`) bajo la **luz y fondo reales de la demostración**, con las **9 combinaciones forma×color** y **negativos difíciles** de los 3 colores.
2. Capturar en **ráfagas de 6–8 cuadros** por episodio independiente: mínimo **285 episodios independientes** (225 positivos + 60 negativos) para alcanzar ≥ 189 confirmaciones y poder certificar Wilson 95 % ≤ 2 % con $k = 0$ (o 280 confirmados si $k = 1$).
3. Reentrenar en Colab v2 (`training/colab_v2/entrenamiento_v2.ipynb`) con validación LOSO + temperatura en validación, congelar artefacto y umbrales, y medir **una sola vez** sobre `sesion_14_externa`.

---

## 4. Estado por entregable

| Entregable | Archivo(s) | Estado | Tipo de evidencia |
|---|---|---|---|
| §2.1 Inventario modelos y particiones | `docs/INVENTARIO_CNN_M20.md`, `evidencias/fase20_umbrales/inventario_modelos_datos.json` | **Implementado y verificado** | Calculado sobre datos/metadatos reales (solo lectura) |
| §2.2 Evaluación reproducible y calibración | `scripts/evaluar_calibracion_cnn.py`, `evidencias/fase20_umbrales/evaluacion_calibracion_cnn.json` | **Implementado y ejecutado** | Calculado sobre datos reales (paridad `≤ 1e-6`, bootstrap 1000) |
| §2.3 Umbrales y consenso N/M | `scripts/calibrar_umbrales_confirmacion.py`, `evidencias/fase20_umbrales/calibracion_umbrales_confirmacion.json` | **Implementado y ejecutado** | Calculado sobre secuencias/ráfagas reales (simulación offline de `ShapeConsensus`) |
| §2.4 Cuaderno de Colab v2 | `training/colab_v2/entrenamiento_v2.ipynb`, `training/colab_v2/build_notebook.py`, `docs/COLAB_V2.md` | **Implementado y validado estáticamente; pendiente de ejecución en Colab GPU** | Validación estática (`nbformat` + `ast.parse` + lógica pura en CPU); tiempo T4 es estimación declarada |
| §2.5 Protocolo independiente | `docs/PROTOCOLO_EVALUACION_INDEPENDIENTE.md` | **Implementado** | Cálculos exactos Wilson/Clopper-Pearson con supuestos declarados |
| Pruebas unitarias y estáticas | `tests/test_m20_calibracion_umbrales.py` | **Implementado y en verde (7/7)** | Ejecutado en CPU sin TensorFlow |

---

## 5. Huellas SHA-256 de integridad (`Datos`, inicio vs cierre)

| Carpeta en `C:\RobotInteligente4WD_wt\Datos` | Archivos | SHA-256 inicio | SHA-256 cierre | Idéntica |
|---|---:|---|---|---|
| `dataset/` | 2 824 | `c182d6035a8bd889575768bfe8e8e7accdd7afd5a35c210b08838c38a8c5a54b` | `c182d6035a8bd889575768bfe8e8e7accdd7afd5a35c210b08838c38a8c5a54b` | **SÍ** |
| `dataset/metadata/` | 6 | `5ab0cd925ffa3f27c712fb70c0c0e9fd98fbbc7d1d47414b13476d9ce61ecd68` | `5ab0cd925ffa3f27c712fb70c0c0e9fd98fbbc7d1d47414b13476d9ce61ecd68` | **SÍ** |
| `models/` | 180 | `d1f2612684f6110cf82e9714dd9671b48639856c6a6ae1ffa40890c73af79aae` | `d1f2612684f6110cf82e9714dd9671b48639856c6a6ae1ffa40890c73af79aae` | **SÍ** |
