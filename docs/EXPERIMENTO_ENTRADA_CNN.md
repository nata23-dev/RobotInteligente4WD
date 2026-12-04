# Experimento M22 — ¿Imagen completa o recorte? (CNN desde cero, protocolo LOSO, aumento/ruido y Grad-CAM)

## 1. Pregunta experimental e hipótesis

La CNN actual del robot clasifica la forma (`cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`) sobre un **recorte** generado a partir de la caja del detector HSV. Sin embargo, evidencias previas muestran tres debilidades estructurales:
1. La predicción cambia en el **48.6 %** de las fotos al variar el encuadre del recorte (M14).
2. Los recortes defectuosos rinden mucho peor (F1 `0.40` frente a `0.76`).
3. Entre sesiones no vistas (validación *Leave-One-Session-Out*, LOSO), la exactitud cae a `0.55–0.62` (M20), y el detector HSV actual pierde el **41.2 %** de las fotos reales aceptadas (756 de 1 834).

Por otro lado, en clase se trabajó con **imágenes completas y aumento de datos con ruido**. Este experimento controlado responde dos preguntas concretas:
1. **¿Qué representación de entrada generaliza mejor a sesiones no vistas (LOSO)?**
2. **¿La red realmente mira la figura o está memorizando el fondo, los bordes o la estructura del robot?**

---

## 2. Variantes comparadas y cobertura real del dataset

Todas las variantes usan la **misma arquitectura CNN desde cero** (sin redes preentrenadas, base `M11b` con `capacity=3`, 6 canales `RGB + Luminancia normalizada + Sobel X/Y`), el **mismo protocolo LOSO** y los **mismos hiperparámetros predeclarados** en [config_experimento.json](../training/experimento_entrada/config_experimento.json).

| Prioridad | ID variante | Representación de entrada | Tamaño | Aumento / ruido | Parámetros | Cobertura real (aceptadas) | Pérdidas HSV |
|---:|---|---|---:|---|---:|---:|---:|
| 0 | `A_repro_m11b` | Reproducción exacta de `colab/m11b_evaluado/modelo.keras` sobre `Data_colab.zip` | 64×64×6 | N/A | 212 068 | 200 val / 56 s11 | — |
| 1 | `C_completa_64_aug` | Imagen completa orientada como la app, rellena a cuadrado sin deformar | 64×64×6 | **Sí** | 212 068 | **1 834 / 1 834 (100.0 %)** | 0 |
| 2 | `A_recorte_actual_sin_aug` | **Referencia A**: recorte HSV actual (`training.data.locate`, margen 0.12) | 64×64×6 | No | 212 068 | 1 078 / 1 834 (58.8 %) | 756 |
| 3 | `A_recorte_actual_aug` | **Ablación A**: recorte HSV actual con el mismo aumento y ruido | 64×64×6 | **Sí** | 212 068 | 1 078 / 1 834 (58.8 %) | 756 |
| 4 | `C_completa_64_sin_aug` | **Ablación C**: imagen completa 64×64 sin aumento | 64×64×6 | No | 212 068 | 1 834 / 1 834 (100.0 %) | 0 |
| 5 | `E_contexto_64_aug` | Ventana cuadrada centrada en el centroide HSV, lado `k = 2.0 × max(w, h)` | 64×64×6 | **Sí** | 212 068 | 1 078 / 1 834 (58.8 %) | 756 |
| 6 | `B_recorte_m14_aug` | Recorte refinado M14 (`PerceptionRobusta` + `crop_refine`) | 64×64×6 | **Sí** | 212 068 | 1 430 / 1 834 (78.0 %) | 404 |
| 7 | `D_completa_128_aug` | Imagen completa orientada sin deformar, 4 bloques Conv (`48, 96, 192, 192`) | 128×128×6 | **Sí** | 544 580 | **1 834 / 1 834 (100.0 %)** | 0 |

### Subconjunto común para comparación justa
Dado que A, B y E descartan fotos donde su detector no encuentra candidato válido, el exportador marca la columna `in_common_subset = 1` en las **947 fotos** que poseen entrada válida simultáneamente en **A ∩ B ∩ C ∩ D ∩ E**. El cuaderno reporta métricas tanto sobre la **cobertura total de cada variante** como sobre el **subconjunto común exacto** (donde además se calcula la prueba bootstrap pareada contra A).

### Aumento de datos y ruido (variantes con `augmentation = true`)
Aplicado dinámicamente en cada época sobre la imagen BGR antes del preprocesado `RGB+Sobel`:
- **Ruido**: gaussiano (`σ ∈ [0.01, 0.05]`, p=0.50) y sal y pimienta (`p_px ∈ [0.002, 0.015]`, p=0.30).
- **Fotometría**: brillo (`±0.12`), contraste (`[0.80, 1.20]`), gamma (`[0.80, 1.25]`), matiz leve (`±8°` OpenCV), saturación (`[0.85, 1.15]`).
- **Geometría**: rotación (`±12°`), zoom (`[0.90, 1.10]`), desplazamiento (`±6 %`) con **protección explícita de no recorte** (`keep_figure_unclipped = true`): si la caja de la figura se saliera del cuadro, el zoom/desplazamiento se reduce automáticamente.
- **Desenfoque**: gaussiano 3×3 (`σ ∈ [0.3, 1.0]`, p=0.30).

---

## 3. Protocolo experimental (sin fugas y predeclarado)

1. **Fuente de datos**: estrictamente `source == "camara_real"` y `review_state == "aceptada"`, incluyendo negativos `no_objetivo` (`1 834` fotos: `1 750` en desarrollo y `84` en `sesion_11`).
2. **Validación cruzada LOSO**: 12 pliegues (`sesion_01`..`sesion_10`, `sesion_12`, `sesion_13`) × **3 semillas** (`42, 1337, 2026`). En cada pliegue, la sesión dejada fuera **nunca** se usa para parada temprana ni calibración: se reserva un 15 % por bloques de las sesiones de entrenamiento para `EarlyStopping`.
3. **Sesión 10**: rotulada explícitamente como `consumida_en_m2d_m11b` (no es prueba externa virgen).
4. **Sesión 11 (`externa_s11`)**: prueba externa de luz de demostración. **Limitación declarada**: no tiene figuras de color `azul` y tiene `0` negativos (`no_objetivo = 0`). Se evalúa **una sola vez** al final mediante `ExternalTestGuard` y **nunca** se usa para elegir la variante ganadora.
5. **Cero fugas**: se reutiliza `training.fc_data.make_blocks` para agrupar ráfagas y duplicados; tanto el exportador como el cuaderno auditan `0` solapamiento de `original`, `sha256`, `block_id` y `session`.
6. **Presupuesto de cómputo en T4 gratuita**: ~5–7 min por variante 64×64 y ~15 min para D (128×128); total aproximado **52–75 min** si se ejecuta todo. Gracias a los checkpoints en Google Drive, puede ejecutarse por partes en sesiones de 15–20 min.

---

## 4. Interpretabilidad: Grad-CAM y oclusión por parches

Para cada variante se evalúa una muestra fija (semilla `42`) de hasta 3 aciertos y 3 errores por clase:
- **Grad-CAM** sobre la última capa convolucional (`conv2` en 64×64; `conv3` en 128×128).
- **Oclusión por parches** como verificación independiente (parche 8×8 paso 8 en 64×64; 16×16 paso 16 en 128×128).
- **Métrica cuantitativa**:
  - `energy_in_box`: fracción de la energía positiva de Grad-CAM que cae dentro de la caja de la figura.
  - `concentration_ratio`: `energy_in_box / fraccion_area_caja` (> 1.0 indica que la red concentra atención sobre la figura por encima del azar uniforme).
- **Origen de las cajas (declaración obligatoria)**: al momento de generar este experimento, `evidencias/fase18_anotaciones/anotaciones.jsonl` (rama `feat/fase-18-anotador-y-captura`) **no existe aún**. Por tanto, se usan las cajas del detector `hsv_actual` (y `m14_robusto` como respaldo cuando HSV falla), quedando registrado en el campo `box_annotation_source` de cada fila del manifiesto y en cada informe JSON. Si en el futuro se generan anotaciones manuales de M18, el exportador las carga automáticamente con `--anotaciones-m18`.

---

## 5. Guía paso a paso para ejecutar en Google Colab (principiante)

### Paso 1: Subir los archivos a tu Google Drive
Crea una carpeta en tu Google Drive llamada exactamente:
```text
MyDrive/RobotInteligente4WD_Exp22/
```
Sube dentro de esa carpeta **3 elementos**:
1. `exp22_datos_entrada.zip` (generado en tu PC en `C:\RobotInteligente4WD_wt\ExperimentoCNN\salida_experimento_m22\exp22_datos_entrada.zip`, ~69.5 MB).
2. `Data_colab.zip` (copiado desde `C:\RobotInteligente4WD_wt\Datos\colab\Data_colab.zip`).
3. La carpeta completa `m11b_evaluado/` (copiada desde `C:\RobotInteligente4WD_wt\Datos\colab\m11b_evaluado/`, que contiene `modelo.keras` y `metricas.json`).

### Paso 2: Abrir el cuaderno y activar la GPU T4
1. Sube `training/experimento_entrada/experimento_entrada.ipynb` a Colab (`Archivo → Subir cuaderno`).
2. Ve al menú **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4** y guarda.

### Paso 3: Configurar fecha fija y ejecutar por partes
1. En la **Celda 1**, fija `RUN_DATE = "2026-12-04"` (o la fecha del día en que empieces; **mantén la misma fecha** si reanudas al día siguiente para que encuentre tus carpetas en Drive).
2. Ejecuta las **Celdas 1 a 5** en orden (montará Drive y definirá las funciones).
3. Ejecuta la **Celda 6 (Reproducción obligatoria de `m11b_evaluado`)**:
   - Debe imprimir `REPRODUCCIÓN M11b VERIFICADA OK` (validación n=200 acc ≈ 0.745, macro-F1 ≈ 0.713; externa s11 n=56 acc ≈ 0.786, tolerancia ±0.005).
   - **Si lanza error y se detiene**: NO continúes; revisa que subiste el `Data_colab.zip` y `m11b_evaluado/modelo.keras` correctos y repórtalo.
4. En la **Celda 1**, si quieres avanzar por bloques cortos (15–20 min), deja solo 2 variantes en `VARIANTS_TO_RUN` siguiendo el orden de prioridad:
   - Bloque 1: `["C_completa_64_aug", "A_recorte_actual_sin_aug"]`
   - Bloque 2: `["A_recorte_actual_aug", "C_completa_64_sin_aug"]`
   - Bloque 3: `["E_contexto_64_aug", "B_recorte_m14_aug"]`
   - Bloque 4: `["D_completa_128_aug"]`
5. Ejecuta la **Celda 7 (LOSO)** y luego la **Celda 8 (Grad-CAM)**. Si Colab se desconecta a mitad de una variante, simplemente vuelve a conectar, mantén el mismo `RUN_DATE` y ejecuta de nuevo: los pliegues ya guardados en Drive se saltan automáticamente.

### Paso 4: Tabla comparativa final y evaluación única de `sesion_11`
Solo cuando **todas** las variantes deseadas tengan sus archivos `metricas_loso.json` y `gradcam_resumen.json` en Drive:
1. En la **Celda 1**, cambia `RUN_FINAL_COMPARISON_AND_EXTERNAL_S11 = True`.
2. Ejecuta la **Celda 9** **una sola vez**. Se generarán `resumen_comparativo_exp22_<fecha>.json` y `resumen_comparativo_exp22_<fecha>.md` en Drive.

---

## 6. Cómo subir los resultados a la rama de datos (`data/dataset-2026-12-04`)

Una vez completadas las ejecuciones en Colab:
1. Descarga de tu Drive las carpetas `exp22_<variante>_<fecha>/` y los archivos `resumen_comparativo_exp22_<fecha>.json` y `.md`.
2. Cópialos **únicamente** dentro de `C:\RobotInteligente4WD_wt\Datos\colab\` (nunca toques `dataset/` ni `dataset/metadata/`):
   ```powershell
   Copy-Item -Recurse "C:\Users\PC\Downloads\exp22_*" "C:\RobotInteligente4WD_wt\Datos\colab\"
   Copy-Item "C:\Users\PC\Downloads\resumen_comparativo_exp22_*" "C:\RobotInteligente4WD_wt\Datos\colab\"
   ```
3. Verifica que `dataset/` y `metadata/` siguen intactos y haz commit en `Datos`:
   ```powershell
   git -C C:\RobotInteligente4WD_wt\Datos status
   git -C C:\RobotInteligente4WD_wt\Datos add colab/exp22_* colab/resumen_comparativo_exp22_*
   git -C C:\RobotInteligente4WD_wt\Datos commit -m "data(m22): resultados Colab experimento entrada CNN"
   git -C C:\RobotInteligente4WD_wt\Datos push origin data/dataset-2026-12-04
   ```

---

## 7. Cómo interpretar la tabla comparativa, Grad-CAM y la regla de decisión (§6)

- **Efecto «entrada» vs efecto «ruido» (ablaciones)**:
  - Compara `A_recorte_actual_aug` vs `A_recorte_actual_sin_aug` y `C_completa_64_aug` vs `C_completa_64_sin_aug`: si ambas mejoran de forma similar con aumento, la ganancia viene del **ruido/aumento**, no de pasar a imagen completa.
  - Compara `C_completa_64_aug` vs `A_recorte_actual_aug` en el **subconjunto común (n=947)**: aísla el efecto puro de la representación de entrada.
- **Grad-CAM**:
  - Revisa visualmente `gradcam_<variante>.png`: el mapa rojo/amarillo debe caer sobre el cuerpo y aristas de la figura (dentro del rectángulo verde) y coincidir con las zonas donde la oclusión por parches hace caer la probabilidad.
  - Una variante con buena exactitud pero `energy_in_box` baja (foco en mesa, pared o pinza del robot) **queda descalificada automáticamente** porque fallará al cambiar el escenario de demostración.
- **Regla de decisión automática (§6)**:
  Una variante se recomienda **solo si**:
  1. Su `loso_macro_f1_mean` supera a `A_recorte_actual_sin_aug` por un margen mayor que `max(std_A, std_V)` **y** con intervalos de confianza no solapados o `p ≤ 0.05` en la prueba bootstrap pareada.
  2. No empeora la confusión `cilindro↔cubo` en más de `+0.02`.
  3. No empeora las falsas confirmaciones de `no_objetivo` en más de `+0.02`.
  4. Su Grad-CAM se concentra en la figura (`energy_in_box ≥ 0.50` o `concentration_ratio ≥ 1.2` con `energy_in_box ≥ 0.35`).
  - Si ninguna variante cumple los 4 requisitos, la recomendación es **seguir con A/B y priorizar captura de datos nuevos** (plan de captura de M18/M20).

---

## 8. Implicaciones para la aplicación en vivo (diseño, sin implementar)

Si el experimento en Colab recomienda cambiar de entrada, esto es exactamente lo que habría que modificar en la aplicación (NO implementado en esta fase):

### 8.1 Si gana C (imagen completa 64×64)
- **Entrada a la CNN**: `ai/cnn_provider.py` deja de recortar por `crop_from_box` y pasa el cuadro orientado completo (`normalized`) a `pad_to_square` + `classifier_input(..., size=64)` (64×64×6). Se añade `input_mode: "full_frame"` en `metadata.json` del modelo para impedir incompatibilidades silenciosas.
- **Combinación con HSV (alinear y aproximar)**: el detector HSV/M14 **se mantiene** para localización espacial (`centroid`, `error_x`, `apparent_size` y color para la estación de destino). La CNN aporta la etiqueta de forma de la escena; **riesgo clave**: si hay dos figuras distintas en el cuadro a la vez, una CNN de imagen completa solo emite una forma global, por lo que la máquina de estados debe exigir candidato único/dominante o limitar la confirmación cuando haya múltiples objetos.
- **Coste por cuadro**: idéntico al actual (~212k parámetros, 64×64×6 → ~4–8 ms por cuadro en CPU NumPy).
- **Exportación y paridad**: mismo formato `weights.npz` (3 bloques BN-folded + `dense`) y misma prueba de paridad `max |Δp| ≤ 1e-3` contra `ai/cnn_classifier.py`.

### 8.2 Si gana D (imagen completa 128×128)
- **Entrada a la CNN**: cuadro orientado completo relleno a cuadrado a `128×128×6` (`PreprocessSpec(size=128, ...)` con `input_mode: "full_frame"`).
- **Combinación con HSV**: igual que C (HSV localiza y alinea; CNN clasifica forma global con la misma precaución multi-objeto).
- **Coste por cuadro**: 4 bloques convolucionales (~545k parámetros) sobre 4× más píxeles (~4–5× más FLOPs que 64×64). En el ejecutor ligero NumPy de CPU pasaría de ~6 ms a **~20–35 ms por cuadro**: aceptable a 10–15 FPS si la CNN solo corre cuando hay candidato en rango, pero obligatorio medir latencia real antes de desplegar.
- **Exportación y paridad**: el bucle del ejecutor ligero (`while f"conv{i}_kernel" in weights`) ya soporta 4 bloques `conv0..conv3` tras plegar BatchNorm; requiere actualizar la validación de forma de entrada en `metadata.json` y pasar paridad `max |Δp| ≤ 1e-3` sobre muestras reales 128×128.

### 8.3 Si gana E (ventana de contexto `k = 2.0`, 64×64)
- **Entrada a la CNN**: reemplaza `crop_from_box(normalized, box, margin=0.12)` por `extract_context_window(normalized, box, k=2.0)` (cuadrado centrado en el centroide del candidato HSV con relleno negro si sobresale del borde) y luego `classifier_input(..., size=64)`. Se registra `input_mode: "context_window"` y `context_k: 2.0` en `metadata.json`.
- **Combinación con HSV**: integración natural y sin problema multi-objeto: cada candidato HSV tiene su propia ventana centrada en su centroide, tolerando cajas parcialmente cortadas o imprecisas mientras conserva el seguimiento por pista (`track_id`).
- **Coste por cuadro**: idéntico a A (~4–8 ms CPU NumPy, 212k parámetros).
- **Exportación y paridad**: mismo `weights.npz` de 3 bloques + prueba de paridad `max |Δp| ≤ 1e-3` y prueba de no-skew entre `extract_context_window` en entrenamiento y en vivo.

---

## 9. Limitaciones y riesgos

1. **Sin GPU local**: este entorno prepara y valida el código, los datos y las celdas de lógica pura en CPU, pero **no ejecuta el entrenamiento**; todas las métricas reales saldrán de Google Colab (T4) ejecutado por la operadora.
2. **Anotaciones M18 ausentes**: las cajas usadas para medir energía de Grad-CAM provienen de los detectores HSV/M14 y no de anotación manual verdad-terreno (quedan declaradas por muestra).
3. **Sesión 11 incompleta**: `sesion_11` no contiene figuras azules ni negativos `no_objetivo`, por lo que su confirmación final no evalúa color azul ni falsos positivos sobre distractores.
4. **Cobertura desigual**: C y D ven 756 fotos más que A/E (y 404 más que B); por ello toda conclusión debe comprobarse también sobre el **subconjunto común (n=947)**.
