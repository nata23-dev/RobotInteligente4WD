# Cuaderno de Google Colab v2 — Guía, arquitectura y validaciones (M20, §2.4)

**Ubicación:** [`training/colab_v2/entrenamiento_v2.ipynb`](../training/colab_v2/entrenamiento_v2.ipynb) (generado de forma determinista por [`training/colab_v2/build_notebook.py`](../training/colab_v2/build_notebook.py)).  
**Aislamiento:** es un cuaderno **nuevo**; no modifica ningún archivo de M11b (`colab/entrenar_cnn_forma_color.ipynb` ni `scripts/exportar_data_carpetas.py`).  
**Estado de ejecución:** **pendiente de ejecución en Google Colab GPU** (en el entorno local no hay TensorFlow ni GPU; validado estáticamente y mediante ejecución en CPU de todas las celdas de lógica pura con datos sintéticos en `tests/test_m20_calibracion_umbrales.py`).

---

## 1. Compatibilidad de entrada (ZIP)

El cuaderno lee el archivo `Data.zip` producido por `scripts/exportar_data_carpetas.py` (M11b) y es igualmente compatible con paquetes generados por M14 con recortes nuevos:

* `Data/entrenamiento/<clase>/*.png`
* `Data/validacion/<clase>/*.png`
* `Data/externa_*<id>/<clase>/*.png` (detección automática de cualquier carpeta `externa_*`, p. ej. `externa_s11` o una futura `externa_s14`)
* `Data/manifiesto.csv` (usa las columnas `subset`/`subconjunto`, `session`/`sesion`, `archivo`/`file`)
* `Data/config_exportacion.json` y `Data/preproceso_compartido.py` (preprocesado exacto de la aplicación)

**Auditoría anti-fuga al abrir el ZIP:** `inspect_and_extract_zip` verifica que **ninguna sesión** presente en `externa_*` aparezca en `entrenamiento` ni `validacion`; si hay solapamiento, aborta con `ValueError`.

---

## 2. Qué añade v2 frente a M11b

1. **Validación Leave-One-Session-Out (LOSO) además de la partición fija por bloques:**
   * En M20 se comprobó sobre datos reales que ajustar temperatura sobre bloques de la misma luz (`T* = 0.963`) no corrige la sobreconfianza ante cambio de sesión (`ECE = 0.512` en `sesion_12`), mientras que calibrar sobre predicciones OOF **LOSO** (`T* = 1.823`) reduce el ECE en la sesión externa (`0.184 → 0.105`).
   * `build_loso_folds` deja fuera una sesión de desarrollo completa por pliegue y excluye estrictamente la sesión externa.
2. **Pérdida con pesos por clase** inversos a la frecuencia (`compute_class_weights`).
3. **Múltiples semillas** (`SEEDS = (42, 1337, 2026)`) con reporte de media, desviación estándar, mínimo y máximo (`aggregate_seed_metrics`).
4. **Escalado de temperatura en validación** (`fit_temperature_np`): minimiza NLL exclusivamente en validación (o en OOF LOSO), nunca en la prueba externa.
5. **Selección honesta de umbrales** (`select_thresholds_honest`): exige cota superior Wilson 95 % ≤ 2 % de falsas confirmaciones sobre confirmados; si ninguna combinación lo cumple, devuelve `target_met=False` y `1.0 / 1.0` (abstención segura) sin maquillar cifras.
6. **Evaluación en prueba externa UNA SOLA VEZ** (`ExternalTestGuard`): bloquea con `RuntimeError` cualquier intento de re-evaluar o iterar sobre la prueba externa.
7. **Exportación con comprobación de paridad** contra el ejecutor ligero NumPy (`fold_bn_into_conv` + `lightweight_predict_probs` + `verify_parity`, tolerancia `1e-3`).
8. **Modo «MODELO FINAL SIN DATOS RETENIDOS»** (`ENABLE_FINAL_NO_HOLDOUT = False` por defecto): si el usuario lo activa explícitamente tras cerrar la evaluación, exporta el modelo en `final_sin_datos_retenidos/` con `no_holdout: true`, `metrics_of_this_model: null` y el rótulo explícito de que no tiene evaluación independiente propia.

---

## 3. Estimación declarada de tiempo en GPU NVIDIA T4 (Colab)

> **Declaración explícita:** estos tiempos son **estimaciones declaradas** (no medidos en este entorno local sin GPU ni TensorFlow) para un dataset de ~1 000–1 500 recortes de 64×64×6 y una CNN de ~24 800 parámetros (~2–4 s por corrida de 60 épocas en T4 con `EarlyStopping`):

| Bloque del cuaderno | Carga estimada | Tiempo estimado en GPU T4 |
|---|---|---|
| Extracción ZIP + preprocesado 6 canales (CPU Colab) | ~1 000–1 500 PNGs | 1–2 min |
| Partición fija × 3 semillas (60 épocas c/u) | 3 entrenamientos | 2–4 min |
| Validación LOSO (~10–12 sesiones × 1 semilla × 60 épocas) | 10–12 entrenamientos | 8–15 min |
| Temperatura, umbrales, prueba externa única y paridad | Inferencia + exportación | < 1 min |
| Modo final sin datos retenidos (opcional) | 1 entrenamiento | 1–2 min |
| **Total estimado (con LOSO activado)** | — | **~12–22 min** |

---

## 4. Pruebas estáticas ejecutadas localmente (sin TensorFlow)

Verificadas automáticamente en [`tests/test_m20_calibracion_umbrales.py`](../tests/test_m20_calibracion_umbrales.py):

* Esquema `nbformat` v4.5 (`cells`, `metadata`, `cell_type`, `source`) y sintaxis Python válida (`ast.parse`) en **todas** las celdas de código (incluidas las de TensorFlow).
* Ejecución real en CPU de todas las celdas etiquetadas `config` y `pure_logic` con datos sintéticos: validación de ZIP y detección de fuga, LOSO, pesos por clase, múltiples semillas, ECE/NLL/temperatura, `ExternalTestGuard`, `select_thresholds_honest`, plegado de BN y paridad con el ejecutor ligero NumPy.
