# Mejores prácticas de estimación de color y auditoría HSV (M8)

Fecha: 02/12/2026 · Rama de desarrollo: `feat/fase-10-hsv-auditoria`.  
Este documento resume la auditoría de solo lectura del dataset real y la evaluación experimental de técnicas de estimación robusta de color (`ai/color_robusto.py`) frente al estimador HSV actual de la aplicación (`ai/color_check.py`).

> **Alcance y niveles de evidencia:** todas las métricas numéricas de este documento fueron **calculadas sobre el dataset real** en modo estrictamente de solo lectura (sin alterar originales, etiquetas ni revisiones). Las pruebas unitarias de `tests/test_color_robusto.py` son **probadas con fixtures sintéticos**. **Nada de lo reportado aquí constituye validación física** en el robot ni bajo la iluminación definitiva de la demostración.

---

## 1. Diagnóstico inicial (auditoría base, fase 1)

Sobre las **935** fotografías `camara_real` en estado `aceptada` (**811** positivos y **124** `no_objetivo`), utilizando el mismo pipeline de recortes que la CNN M2d (`training/data.py::locate` + `ai/preprocess.py::crop_from_box`) y el estimador HSV actual (`ai.color_check.hsv_fractions` + `hsv_opinion`, perfil `Original`):

- **Recortes obtenidos:** 609 positivos con recorte y **202** positivos en `sin_recorte` (plus 104 negativos con recorte y 20 `sin_recorte`). Los motivos de `sin_recorte` en todo el conjunto fueron `varios_candidatos_sin_dominante` (128) y `sin_candidato` (94).
- **Acuerdo etiqueta↔HSV base (positivos con recorte):** **431/609 (70.8%; IC95 Wilson [67.0%, 74.2%])**:
  - `rojo`: 301/478 (63.0%; IC95 [58.6%, 67.2%]) — **139 desacuerdos** (todos clasificados como `azul`) y 38 `sin_opinion_hsv`.
  - `verde`: 66/67 (98.5%; IC95 [92.0%, 99.7%]) — 0 desacuerdos, 1 `sin_opinion_hsv`, pero **82 `sin_recorte`** (55.0% de las fotos verdes).
  - `azul`: 64/64 (100.0%; IC95 [94.3%, 100.0%]) — 0 desacuerdos, pero **98 `sin_recorte`** (60.5% de las fotos azules).
- **Causa raíz de los 139 falsos desacuerdos en rojo (`sesion_02`..`05`):** bajo luz fría azulada, el rojo de las piezas cae en `H ≈ 149–169`, fuera del rango `Original` (`H = 170–179` y `0–10`). Al quedar `frac_rojo ≈ 0.00`, los píxeles del piso y pared azulados dentro del margen del recorte (`crop_margin = 0.12`) caen dentro del rango azul (`H = 90–135`), haciendo que el HSV base clasifique piezas rojas como azules.
- **Causa raíz de los `sin_recorte` en verde y azul:** el detector `Perception` con perfil `Original` corta el verde en `H = 85` (cuando el verde real bajo luz fría se concentra en `H ≈ 83–89`), y en escenas frías la pared/piso activa múltiples regiones azules que impiden un candidato dominante único.

---

## 2. Técnicas evaluadas y qué funcionó según las mediciones (fase 2)

El protocolo de calibración y validación evitó cualquier fuga de datos:

- **Calibración exclusiva en sesiones 1–9** (`sesion_01`..`sesion_09`, 451 recortes positivos).
- **Validación leave-one-session-out (LOSO)** dentro de sesiones 1–9.
- **Prueba independiente en `sesion_10`** (106 recortes positivos; nunca usada para calibrar ni elegir método).
- **Evaluación informativa aparte en `sesion_11`** (52 recortes positivos; aceptada en lote sin revisión individual, nunca usada para calibrar).

### Resumen medido: qué ayudó y qué NO ayudó

| Técnica | Resultado medido en este dataset | Decisión |
|---|---|---|
| **Tono circular + máscara cromática** (descartar `S < 35`, `V < 25` y reflejos `V ≥ 245, S < 65`; ponderación por saturación) | Llevó la exactitud LOSO de **63.0%** (`base_original`) a **99.6%** (449/451; 2 errores) al capturar el rojo cruzando 0/179 y el rango 149–179 sin contaminar con sombras/reflejos. | **Mantener.** |
| **Segmentación figura vs fondo por k-means (2 grupos en Lab `a*, b*`) + morfología + componente principal + borde** | Eliminó los últimos 2 errores de `hsv_circular_sin_seg` en LOSO: **0 errores** en LOSO (450/451, 99.8%) y **0 errores** en S10 (105/106, 99.1%), con **100.0% de precisión** en los tres colores. | **Mantener (elegida).** |
| **Espacio de color CIELAB `(a*, b*)`** (ángulo de matiz circular y croma) | En sesiones 1–9, verde (`180.0°`) y azul (`251.6°`) quedan separados por **71.57°** en CIELAB frente a solo **18.0 unidades H** (brecha P5–P95 de 9 unidades: `H=89` vs `H=99`) en HSV. En LOSO y S10 obtuvo el mejor resultado (**99.8% LOSO**, **99.1% S10**, **0 errores**), empatado con `combinado_seg_kmeans`. | **Mantener (`lab_seg_kmeans` como final).** |
| **Segmentación figura vs fondo por Otsu en croma+S (`chroma_otsu`)** | Mantuvo 0 errores, pero produjo demasiadas abstenciones en recortes con azul de baja saturación (LOSO 94.0–95.6%, S10 83.0–84.0%). | **Descartada frente a `lab_kmeans`.** |
| **Balance de blancos `gray_world` sobre el recorte** | **Perjudicó gravemente** (LOSO cayó a **74.7%**, Macro-F1 **0.429**; S10 a **50.9%**). En un recorte dominado por una figura de un solo color, el supuesto de media gris anula precisamente el color de la pieza. | **Descartado.** |
| **Balance de blancos `gray_world` sobre fotograma completo y `white_patch` sobre recorte** | No mejoraron respecto a operar sin balance de blancos (LOSO **93.3%** frente a **95.6%** sobre la misma base `combinado_seg_otsu`; S10 **82.1%–83.0%**). El fondo frío tampoco es neutro. | **Descartados.** |
| **CLAHE aplicado solo sobre el canal V** | Ligeramente inferior o neutro respecto a no aplicarlo (LOSO **95.1%** vs **95.6%**; S10 **85.8%** vs **84.0%**). No compensa la complejidad extra. | **Descartado.** |
| **Perfil `Ampliado experimental` con HSV actual** | Empeoró respecto a `Original` en LOSO (**58.3%** vs **63.0%**): bajar `S_min` y `V_min` sin separar figura del fondo incorporó aún más fondo frío en la máscara azul. | **No recomendado sin segmentación.** |
| **Margen explícito y abstención segura** | En `lab_seg_kmeans`, los 3 únicos casos inciertos de todo el dataset con recorte (1 en S01, 1 en S10, 1 en S11) terminaron en abstención (`sin_opinion`), manteniendo **0 clasificaciones erróneas** en 609 recortes. | **Mantener.** |

### Comparativa Base (`Original`) vs Combinación final (`lab_seg_kmeans`)

- **LOSO sesiones 1–9 (`n = 451`):**
  - Base `Original`: **63.0%** (284/451; IC95 [58.4%, 67.3%]), Macro-F1 0.702, 139 errores, 28 abstenciones (`azul` precisión **24.0%**).
  - Final `lab_seg_kmeans`: **99.8%** (450/451; IC95 [98.8%, 100.0%]), Macro-F1 0.996, **0 errores**, 1 abstención (`rojo` 381/381, `verde` 26/26, `azul` 43/44).
- **Prueba independiente `sesion_10` (`n = 106`):**
  - Base `Original`: **98.1%** (104/106; IC95 [93.4%, 99.5%]), Macro-F1 0.992, 0 errores, 2 abstenciones.
  - Final `lab_seg_kmeans`: **99.1%** (105/106; IC95 [94.8%, 99.8%]), Macro-F1 0.995, **0 errores**, 1 abstención (`rojo` 49/49, `verde` 36/37, `azul` 20/20).
- **Evaluación informativa `sesion_11` (`n = 52`, aceptada en lote sin auditar):**
  - Base `Original`: **82.7%** (43/52; IC95 [70.3%, 90.6%]), 0 errores, 9 abstenciones.
  - Final `lab_seg_kmeans`: **98.1%** (51/52; IC95 [89.9%, 99.7%]), **0 errores**, 1 abstención.

Las tablas completas por método, color y matriz de confusión están en `evidencias/fase10_hsv/comparativa_metodos.md` y `evidencias/fase10_hsv/calibracion_resultados.json`, y las distribuciones agregadas de tono en `evidencias/fase10_hsv/histogramas_tono_hsv.png`.

---

## 3. Integración opt-in y perfil propuesto (sin cambiar valores por defecto)

- **Sin cambios por defecto:** `ai/color_check.py` mantiene exactamente las firmas, constantes (`DEFAULT_VETO = {"rojo": True, "verde": False, "azul": False}`, `DEFAULT_MIN_FRACTION = 0.10`, `DEFAULT_AMBIGUITY = 0.5`) y comportamiento previo.
- **Uso opt-in en `crop_check`:** se añadió el argumento opcional `estimator=` (por defecto `None`). Para activar la estimación robusta de forma explícita:
  ```python
  import json
  from pathlib import Path
  from ai.color_check import ColorVetoPolicy, crop_check
  from ai.color_robusto import ColorCalibration, RobustColorConfig, make_color_check_estimator

  data = json.loads(Path("evidencias/fase10_hsv/perfil_propuesto.json").read_text(encoding="utf-8"))
  cal = ColorCalibration.from_jsonable(data["robust_prototypes"])
  est = make_color_check_estimator(cal, RobustColorConfig(space="lab", seg_mode="lab_kmeans"))
  result = crop_check(crop_bgr, cnn_color, vision_cfg, ColorVetoPolicy(), estimator=est)
  ```
- **Perfil HSV propuesto (`evidencias/fase10_hsv/perfil_propuesto.json`):** **NO está activado** ni se agregó a `calibration/vision_profiles.compartidos.json` porque sus cotas superiores de saturación/valor en rojo (`S ≤ 174`, `V ≤ 179`) provienen del percentil 95 de sesiones 1–9 y podrían recortar piezas rojas muy iluminadas bajo otra luz. Si la operadora desea probarlo en local, puede copiar la entrada `profile_entry` dentro de su catálogo privado `vision_profiles.local.json` bajo un nombre propio y validarlo en el calibrador con el robot desarmado.

---

## 4. Recomendación sobre el veto de verde y azul

- **Con el HSV actual (`base_original`):** **NO activar** el veto para verde ni azul (precisión de azul 24.0% en LOSO y alta tasa de `sin_recorte`).
- **Con el estimador robusto (`lab_seg_kmeans`):** aunque en los recortes evaluados alcanza **0 errores** en LOSO y en `sesion_10` (azul pasa de 24.0% a 100.0% de precisión en LOSO y mantiene 20/20 en S10; verde mantiene 36/37 con 100.0% de precisión en S10), **no recomendamos activar el veto por defecto todavía** por tres razones:
  1. `DEFAULT_VETO` solo debe cambiarse tras **comprobación física bajo la iluminación definitiva de la demo**.
  2. El estimador evalúa recortes que ya pasaron el filtro de `locate`/detección HSV aguas arriba (sesgo de selección: 51% de verde y 69% de azul en S10 quedaron en `sin_recorte`).
  3. El tamaño muestral de verde y azul por sesión sigue siendo reducido (1 sola sesión verde en S1–S9, `n=26`; `n=37` verde y `n=20` azul con recorte en S10).
- Si tras la prueba física con la luz de la demo la operadora decide activar el veto para verde/azul, se recomienda hacerlo **únicamente junto con el estimador robusto opt-in** (y nunca con `base_original`).

---

## 5. Limitaciones y riesgos

1. **Sesgo de selección del detector aguas arriba (`sin_recorte`):** 202 de 811 positivos (24.9%) no producen recorte en `training.data.locate` porque `Perception` (`Original`) no segmenta verde frío (`H > 85`) o genera múltiples candidatos azules en el fondo. Mejorar la estimación de color sobre el recorte **no** resuelve por sí solo la detección inicial de candidatos en `ai/perception.py`.
2. **Cobertura por sesión y tamaño muestral (`n`):** en sesiones 1–9, `verde` positivo solo existe en `sesion_08` (`n=26` con recorte), por lo que en LOSO el pliegue de `sesion_08` usa el prototipo `prior` (sin fuga); `azul` solo aparece en `sesion_01` (`n=5`) y `sesion_07` (`n=39`).
3. **Sesión 10 como prueba reservada:** se evaluó solo con el modelo elegido por LOSO S1–S9; sus `n` por color con recorte son moderados (49 rojo, 37 verde, 20 azul) y sus intervalos de Wilson siguen teniendo margen de incertidumbre.
4. **Sesión 11 sin auditar:** sus 84 fotos positivas fueron aceptadas en lote; sus cifras son solo orientativas y 30/34 fotos verdes quedaron en `sin_recorte`.
5. **Luz fría del dataset vs luz de la demo:** las sesiones 03–05 y 08–11 tienen dominante fría marcada; un cambio a luz cálida o natural desplazará tanto H como `(a*, b*)` y exigirá recalibrar antes de confiar en cualquier veto.
6. **Sin prueba física:** ninguna métrica de este módulo proviene de vídeo en vivo ni de movimiento del robot.

---

## 6. Cómo repetir la auditoría y la calibración (solo lectura)

Todos los scripts rechazan escribir dentro del dataset y generan salidas privadas (CSV por foto y hojas de contacto PNG) únicamente bajo `.tools/auditoria_hsv/<UTC>/` (ignorado por Git):

```powershell
# 1) Auditoría base (HSV actual, perfil Original)
python scripts/audit_hsv_dataset.py --dataset-root <ruta-dataset> --profiles-file <ruta-vision_profiles.local.json> --profile Original

# 2) Ablación LOSO (sesiones 1-9) y prueba en sesión 10 -> evidencias agregadas
python scripts/calibrar_hsv_dataset.py --dataset-root <ruta-dataset> --profiles-file <ruta-vision_profiles.local.json> --evidence-dir evidencias/fase10_hsv

# 3) Auditoría con estimador robusto y comparativo contra el CSV base
python scripts/audit_hsv_dataset.py --dataset-root <ruta-dataset> --estimator robusto --calibration-json evidencias/fase10_hsv/perfil_propuesto.json --compare-with .tools/auditoria_hsv/<UTC_BASE>/sospechosas_hsv.csv
```

Para revisar las sospechosas en la interfaz: **Revisión de etiquetas → Importar sospechosas…** y seleccionar el archivo `sospechosas_hsv.csv` o `sospechosas_hsv_robusto.csv` generado en `.tools/auditoria_hsv/<UTC>/`.

---

## 7. Referencias

*(Sección reservada: el equipo redactará por separado las referencias bibliográficas verificadas).*
