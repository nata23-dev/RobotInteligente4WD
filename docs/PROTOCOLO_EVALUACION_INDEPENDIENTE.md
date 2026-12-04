# Protocolo de evaluación independiente de la CNN (M20, §2.5)

Este protocolo define **qué nueva sesión** debe capturarse para disponer de una prueba externa realmente independiente (p. ej. `sesion_14_externa`), **cuántas muestras mínimas** se requieren según cálculo exacto de intervalos de confianza y **cómo se usa** sin contaminarla.

---

## 1. Por qué ninguna sesión actual sirve como evaluación independiente de `current`

1. El modelo desplegado (`current` = `colab-m11b-final-v1`) fue entrenado con `no_holdout=true` usando **todas** las sesiones existentes (`sesion_01..sesion_13`). Evaluarlo sobre cualquiera de ellas produce fuga de datos.
2. `sesion_11` (n=52/56) tiene dos carencias estructurales: **0 fotos azules** y **0 negativos (`no_objetivo`)**, además de haber sido capturada como tomas sueltas (41 ráfagas en 52 cuadros), lo que impide evaluar el consenso temporal `3 de 5`.
3. `sesion_10` ya fue consumida como prueba reservada en M2d y además entró en el entrenamiento de `colab-m11b-final-v1`.

---

## 2. Requisitos de captura de la nueva sesión independiente (`sesion_14_externa`)

| Eje | Requisito obligatorio | Justificación |
|---|---|---|
| **Iluminación** | Luz real de la demostración (temperatura de color, ángulo y sombras reales del espacio de prueba). | Evita el sobreajuste a la luz fría/azulada de sesiones previas (donde `ECE` saltó a `0.512` en `sesion_12`). |
| **Fondo y superficie** | Superficie y fondo **no vistos** en `sesion_01..sesion_13` (mesa/piso de la demostración, sin repetir encuadres previos). | Evita que la CNN aprenda el fondo junto con el color o la forma. |
| **Clases positivas** | Las **9 combinaciones** completas: `{cubo, cilindro, prisma_triangular} × {rojo, verde, azul}`. | Corrige el hueco de `sesion_11` (sin azul) y `sesion_12/13` con HSV por defecto (sin verde). |
| **Negativos difíciles (`no_objetivo`)** | Objetos distractores **de los mismos colores** (rojo, verde, azul) y objetos neutros/parcialmente ocluidos, manos, bordes de la arena, marcas de cinta. | Mide la tasa real de falsos positivos cuando el localizador propone un candidato coloreado que no es figura. |
| **Formato de ráfagas** | Cada episodio independiente debe capturarse como una **ráfaga continua de 6 a 8 cuadros consecutivos** (separados ≤ 0.5 s entre cuadros) con pequeñas variaciones de ángulo/distancia; **entre episodios**, mover físicamente la figura o cambiar de objeto y dejar > 5 s. | Permite evaluar el consenso temporal real (`3 de 5` o `4 de 5`) contando **episodios independientes**, no cuadros repetidos. |
| **Distancias y ángulos** | Rango operativo real del robot: desde detección lejana (`crop_px ≥ 28`) hasta aproximación previa al agarre, con rotaciones varias (especialmente caras planas de cubo vs cilindro para medir `cilindro↔cubo`). | La confusión `cilindro↔cubo` es el principal fallo medido en M20. |
| **Revisión y congelación** | Revisión independiente (`aceptada`/`rechazada`) completada **antes** de ejecutar cualquier modelo; huella SHA-256 registrada en libro de prueba. | Evita sesgo de selección posterior. |

---

## 3. Cálculo del tamaño mínimo de muestra (intervalos exactos y supuestos declarados)

### Supuesto estadístico declarado
* Cada **episodio / ráfaga** (1 colocación independiente de figura o distractor, compuesto por 6–8 cuadros consecutivos) cuenta como **1 observación independiente** ($n_{\text{eff}} = 1$). Los cuadros dentro de una misma ráfaga están altamente correlacionados y **no** pueden contarse como muestras independientes.
* Nivel de confianza bilateral: **95 %** ($\alpha = 0.05$, $z = 1.96$).
* Objetivo de seguridad del proyecto: **tasa de falsas confirmaciones ≤ 2 %** sobre pistas confirmadas (cota superior del intervalo de confianza al 95 % ≤ 0.02).

### Tamaños mínimos calculados (exactos)

| Objetivo estadístico | Criterio | Mínimo de **episodios independientes** | Notas |
|---|---|---:|---|
| Demostrar tasa de falsas confirmaciones ≤ 2 % si se observan **0 fallos** ($k = 0$) | Clopper-Pearson unilateral 95 % ($1 - 0.05^{1/n} \le 0.02$) | **149** confirmados | Mínimo teórico absoluto (unilateral). |
| Demostrar tasa de falsas confirmaciones ≤ 2 % si se observan **0 fallos** ($k = 0$) | Clopper-Pearson bilateral 95 % ($1 - 0.025^{1/n} \le 0.02$) | **183** confirmados | Equivalente exacto bilateral. |
| Demostrar tasa de falsas confirmaciones ≤ 2 % si se observan **0 fallos** ($k = 0$) | **Wilson 95 % superior ≤ 0.02** (criterio usado en Colab/M20) | **189** confirmados | Si la cobertura de confirmación es ~80 %, exige capturar ~236 episodios positivos. |
| Demostrar tasa de falsas confirmaciones ≤ 2 % si se observa **1 fallo** ($k = 1$) | Wilson 95 % superior ≤ 0.02 | **280** confirmados | Margen realista si ocurre 1 error aislado. |
| Estimar exactitud global ($p \approx 0.80$) con semi-ancho ≤ ±5 % | Wilson 95 % | **183** episodios | Intervalo `[0.74, 0.85]`. |
| Estimar sensibilidad por estrato ($p \approx 0.80$) con semi-ancho ≤ ±10 % | Wilson 95 % | **28** episodios / estrato | Mínimo útil por forma (~30 por forma o por color). |

### Plan concreto de captura recomendado (mínimo operativo útil)

* **Positivos:** **25 episodios independientes** por cada una de las 9 combinaciones forma×color = **225 episodios positivos** (75 por forma, 75 por color).
  * Si el modelo confirma ≥ 85 % de los positivos, se obtienen **~191 confirmaciones**, justo por encima del umbral **189** necesario para que $k = 0$ certifique Wilson 95 % ≤ 2 %.
* **Negativos difíciles (`no_objetivo`):** **60 episodios independientes** (15 rojos, 15 verdes, 15 azules, 15 neutros/fondo difícil). Con $k = 0$ falsas confirmaciones de negativos, la cota superior Wilson 95 % de falsos positivos sobre distractores es ≤ 6.0 %.
* **Total mínimo recomendado:** **285 episodios independientes** × 6 cuadros por ráfaga ≈ **1 710 fotos** (capturables en ~30–45 min con modo ráfaga).

---

## 4. Reglas de uso estricto (medir UNA sola vez, cero ajuste)

1. **Bloqueo previo:** antes de ejecutar el modelo sobre `sesion_14_externa`, deben quedar congelados y registrados en un commit:
   * SHA-256 del paquete del modelo (`model.onnx` / `weights.npz`).
   * Temperatura $T^*$ (ajustada solo en validación / LOSO).
   * Umbrales de confirmación `(confianza, margen)` y consenso `(N, M)`.
   * SHA-256 de `sesion_14_externa`.
2. **Ejecución única:** se ejecuta la evaluación **una sola vez** (en Colab v2, protegida por `ExternalTestGuard`) y se reportan todas las métricas (global, por clase, por color, confusión `cilindro↔cubo`, falsas confirmaciones en negativos, ECE y curvas de fiabilidad) con sus intervalos de confianza.
3. **Prohibición de ajuste posterior:** **no** se ajusta temperatura, **no** se cambian umbrales, **no** se selecciona arquitectura ni se vuelve a entrenar usando resultados de `sesion_14_externa`.
4. **Si el modelo no supera el criterio (≤ 2 %):** se declara **fallo del criterio**, se conserva `sesion_14_externa` como evidencia histórica (o pasa a desarrollo solo tras capturar una **nueva** `sesion_15_externa` virgen), y se itera sobre datos/recorte/entrenamiento sin maquillar métricas.
