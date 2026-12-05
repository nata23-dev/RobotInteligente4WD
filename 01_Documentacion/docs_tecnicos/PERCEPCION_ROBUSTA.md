# Percepción Robusta y Calidad de Recortes (M14)

## 1. Resumen y objetivo
Este documento describe las mejoras de percepción visual y regeneración de recortes implementadas en la rama `feat/fase-14-percepcion-robusta` (M14):

1. **Colores habilitados (`vision.enabled_colors`)**: permite restringir la detección por construcción (por defecto `["rojo", "verde", "azul"]`; para la demostración de una figura roja se recomienda `["rojo"]`).
2. **Detector alternativo `PerceptionRobusta` (`vision.detector = "robusto"`)**: propuesta cromática agnóstica al color (sustracción de tinte de fondo en CIELAB + umbral adaptativo tipo Otsu + morfología) combinada con el estimador robusto `ai/color_robusto.py::estimate_color` (`lab_seg_kmeans`, calibración prior). Valor por defecto conservado en `"hsv_rangos"`.
3. **Filtros opcionales de rechazo de falsos fondos (`vision.reject`)**: pisos de S/V por color, contraste local en Lab ($\Delta E$), rechazo de borde o área excesiva, zona excluida del robot/garra y confirmación temporal reforzada para azul. Todos desactivados por defecto.
4. **Refinamiento de caja y regeneración de recortes (`vision.crop_refine`, Etapa 3b y Etapa 5)**: refinamiento opcional de caja para cubrir la figura completa, métricas proxy de calidad, galerías antiguo vs. nuevo, medición de consistencia con la CNN actual (`models/current`), generación de derivados fuera del dataset original y exportador ZIP para Colab sin fugas.

> **Regla de seguridad:** ningún comportamiento nuevo se activa por defecto hasta que la operadora lo valide físicamente sobre el robot real. El contrato de `Observation`, la frescura de cuadro, la generación y STOP global permanecen intactos.

---

## 2. Parámetros y valores por defecto (`app/vision_config.py`, esquema v3)

Las configuraciones existentes de esquema v2 y v3 sin las claves M14 se migran en memoria sin romper archivos previos ni modificar `schema_version = 3`:

| Clave en `vision` | Valor por defecto | Descripción |
|---|---|---|
| `enabled_colors` | `["rojo", "verde", "azul"]` | Lista no vacía sin duplicados entre `rojo`, `verde`, `azul`. Los colores ausentes se ignoran por completo (sin máscara, candidatos ni cajas). |
| `detector` | `"hsv_rangos"` | `"hsv_rangos"` (detector HSV vigente) o `"robusto"` (`PerceptionRobusta`). |
| `reject.enabled` | `false` | Interruptor maestro de filtros de rechazo de falsos fondos. |
| `reject.sv_floor_enabled` | `false` | Activa pisos de saturación y valor medianos por color (`sv_floors`: rojo `[70,50]`, verde `[60,45]`, azul `[95,70]`). |
| `reject.local_contrast_enabled` | `false` | Exige contraste Lab mínimo (`min_delta_e = 14.0`) entre candidato y anillo de fondo. |
| `reject.border_or_oversize_enabled` | `false` | Rechaza candidatos que tocan el borde del ROI o superan `max_candidate_area_ratio = 0.45`. |
| `reject.exclude_roi_enabled` | `false` | Excluye la zona fija de garra/chasis (`exclude_roi = [0.0, 0.80, 1.0, 0.20]`). |
| `reject.temporal_blue_enabled` | `false` | Exige `blue_confirm_frames = 3` cuadros consecutivos para confirmar candidatos azules sin alterar otros colores. |
| `crop_refine.enabled` | `false` | Activa refinamiento de caja (`pad_ratio = 0.08`, `min_side_px = 16`, `expand_connected = true`). |

---

## 3. Métricas medidas sin robot sobre el dataset real (solo lectura)

Dataset evaluado: `C:\RobotInteligente4WD_wt\Datos\dataset` (**1.834 fotos aceptadas de cámara real**: 1.633 positivos — 725 rojo, 445 verde, 463 azul — y 201 negativos `no_objetivo`).
La cuadrícula de hiperparámetros de `PerceptionRobusta` (6 configuraciones pre-declaradas) se evaluó **exclusivamente sobre las 11 sesiones de entrenamiento** (1.505 fotos), resultando elegida `G0_base`. Las sesiones `sesion_10` (245 fotos) y `sesion_11` (84 fotos, luz de demo; sin azul ni negativos) se midieron **una sola vez al final** con el modelo congelado.

### 3.1 Comparación viejo vs. nuevo y ablación de filtros (§2.3)

| Detector | Configuración | Pos. total | Rojo | Verde | Azul | Neg. FP total | Neg. FP Azul | Neg. FP Rojo | `sesion_10` pos (held-out) | `sesion_10` neg FP | `sesion_11` pos (demo, held-out) | Tiempo med / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hsv_rangos` | `sin_filtros` (defecto) | 48.5% | 61.7% | 15.3% | 59.8% | 97.0% | 195/201 | 36/201 | 55.0% (105/191) | 54/54 | 51.2% (43/84) | 3.59 / 4.92 |
| `hsv_rangos` | `solo_sv_floor` | 49.2% | 61.7% | 15.3% | 62.2% | 92.0% | 185/201 | 36/201 | 72.2% (138/191) | 54/54 | 51.2% (43/84) | 5.35 / 7.70 |
| `hsv_rangos` | `solo_contraste_local` | 42.4% | 49.0% | 8.1% | 65.0% | 91.5% | 184/201 | 26/201 | 50.3% (96/191) | 54/54 | 42.9% (36/84) | 7.73 / 10.59 |
| `hsv_rangos` | `solo_borde_o_grande` | 51.0% | 61.5% | 15.5% | 68.7% | 85.6% | 167/201 | 36/201 | 72.2% (138/191) | 53/54 | 51.2% (43/84) | 4.37 / 5.53 |
| `hsv_rangos` | `solo_exclude_roi` | 47.3% | 61.7% | 15.3% | 55.7% | 96.5% | 194/201 | 36/201 | 64.4% (123/191) | 54/54 | 51.2% (43/84) | 4.25 / 5.68 |
| `hsv_rangos` | `todos_filtros` | 41.2% | 48.8% | 8.1% | 61.1% | 45.3% | 68/201 | 26/201 | 55.0% (105/191) | 23/54 | 42.9% (36/84) | 9.90 / 14.05 |
| `robusto` | `sin_filtros` | 78.1% | 97.1% | 64.0% | 62.0% | 100.0% | 181/201 | 97/201 | 84.3% (161/191) | 54/54 | 76.2% (64/84) | 13.03 / 29.04 |
| `robusto` | `solo_sv_floor` | 81.0% | 96.3% | 60.7% | 76.7% | 90.0% | 141/201 | 82/201 | 79.1% (151/191) | 34/54 | 72.6% (61/84) | 11.88 / 25.57 |
| `robusto` | `solo_contraste_local` | 74.0% | 96.1% | 25.6% | 86.0% | 82.1% | 105/201 | 93/201 | 93.2% (178/191) | 29/54 | 71.4% (60/84) | 14.29 / 26.14 |
| `robusto` | `solo_borde_o_grande` | **85.7%** | 95.0% | 64.0% | **91.8%** | 81.6% | 99/201 | 83/201 | **98.4%** (188/191) | 46/54 | 72.6% (61/84) | 14.53 / 30.29 |
| `robusto` | `solo_exclude_roi` | 78.9% | 97.0% | 60.5% | 68.5% | 99.5% | 161/201 | 100/201 | 98.4% (188/191) | 53/54 | **83.3%** (70/84) | 13.90 / 30.52 |
| `robusto` | `todos_filtros` | 61.3% | 93.4% | 20.2% | 50.5% | 47.8% | **32/201** | 68/201 | 67.5% (129/191) | **8/54** | 61.9% (52/84) | 11.62 / 29.64 |

### 3.2 Efecto de `enabled_colors = ["rojo"]`

| Detector | Rojo correcto dominante | Neg. FP total | Neg. FP Rojo | Neg. FP Verde | Neg. FP Azul |
|---|---:|---:|---:|---:|---:|
| `hsv_rangos` (`enabled_colors=["rojo"]`) | **67.9%** | **18.4%** | 37/201 | **0** | **0** |
| `robusto` (`enabled_colors=["rojo"]`) | **97.1%** | 48.3% | 97/201 | **0** | **0** |

### 3.3 Calidad de recorte (Etapa 3b) y consistencia entrenamiento/servicio

| Variante | Positivos con recorte | Rojo | Verde | Azul | Completitud proxy (med / media) | Cajas en borde | Negativos con recorte |
|---|---:|---:|---:|---:|---:|---:|---:|
| `viejo_locate` (`Perception` + `WIDE_RED`) | 63.8% | 96.1% | 15.3% | 59.8% | 0.963 / 0.685 | 27.2% | 76.1% |
| `nuevo_robusto` (`borde_o_grande`) | 85.7% | 95.0% | 64.0% | 91.8% | 1.000 / 0.924 | 0.0% | 70.2% |
| `nuevo_robusto_refinado` (`+ crop_refine`) | **85.7%** | 95.0% | 64.0% | 91.8% | **1.000 / 0.936** | 0.4% | **70.2%** |

**Advertencia de consistencia con la CNN actual (`models/current`):**
Sobre las **n = 995** fotos positivas con recorte en ambos localizadores, la predicción de la CNN actual coincide solo en **51.4%** de los casos (**48.6% cambian de clase predicha**; exactitud de forma 63.8% en recortes viejos vs. 68.4% en recortes nuevos, $\Delta = +4.62$ pp). Por tanto, **no se recomienda activar `robusto` ni `crop_refine` en vivo sin reentrenar antes la CNN** con el paquete de Etapa 5 (`exportacion_colab_m14/Data_recortes_m14.zip`: 1.078 entrenamiento, 283 validación, 61 externa `sesion_11`, 0 fugas auditadas).

---

## 4. Evidencias visuales para inspección de la operadora
En `evidencias/fase14_percepcion/`:
- `hoja_contacto_aleatorios_64.jpg`: 64 casos aleatorios estratificados (rojo/verde/azul/negativo, semilla 42), viejo a la izquierda vs. nuevo a la derecha.
- `hoja_contacto_peores_30.jpg`: 30 peores fallos (incluye rojo, azul, verde y falsos positivos).
- `galeria_recortes_48.jpg`: 48 pares de recortes (semilla 42), localizador viejo vs. `robusto + crop_refine`.
- `galeria_recortes_peores_30.jpg`: 30 peores casos de completitud o falta de recorte.
- `resumen_etapa3.json`, `resumen_etapa3b_recortes.json`, `resumen_etapa5_export.json`.

---

## 5. Limitaciones declaradas
1. **Sin verdad-terreno de cajas** (`evidencias/fase18_anotaciones/` aún no existe): se usan métricas proxy declaradas; `scripts/regenerar_recortes_m14.py` ya admite `--anotaciones` para calcular IoU real cuando M18 publique las cajas.
2. `sesion_11` (luz de demo) no contiene figuras azules ni fotos negativas.
3. **Latencia de `robusto`**: mediana 13.03 ms (3.6× respecto a 3.59 ms de `hsv_rangos`), superando el objetivo de ~2× en CPU.
4. **Falsos positivos en negativos**: sin filtros, `robusto` no reduce los falsos positivos en negativos respecto a `hsv_rangos`; con `todos_filtros` los reduce a 47.8% (azul baja de 195 a 32), pero a costa de perder cobertura en verde (20.2%).
5. **Sin validación física** sobre el robot real todavía.

---

## 6. Cómo activar y revertir

### 6.1 Colores habilitados (recomendado para la demo: solo rojo)
- **Por interfaz (recomendado):** pestaña **Configuración → Visión artificial → Colores habilitados**, desmarcar *Verde* y *Azul* (dejar solo *Rojo*) y pulsar **Aplicar colores (solo en reposo)** (con el robot desarmado) o **Guardar y aplicar**.
- **Para revertir:** marcar de nuevo *Rojo*, *Verde* y *Azul* y pulsar **Aplicar colores (solo en reposo)**.

### 6.2 Detector alternativo, filtros de rechazo y refinamiento (experimental, solo tras validación física)
En `config.local.json` (solo con la aplicación cerrada o robot desarmado):
- Activar detector robusto: `"detector": "robusto"` (revertir: `"detector": "hsv_rangos"`).
- Activar un filtro individual (p. ej. borde/área): `"reject": { "enabled": true, "border_or_oversize_enabled": true, ... }` (revertir: `"enabled": false`).
- Activar refinamiento de caja (solo tras reentrenar CNN): `"crop_refine": { "enabled": true, ... }` (revertir: `"enabled": false`).

---

## 7. Procedimiento de prueba física para la operadora (luz de la demo)

Ejecutar con el robot **desarmado y quieto** (solo cámara y percepción en vivo, sin mover motores):

1. **Prueba 1 — Solo rojo con `hsv_rangos` (recomendación MVP):**
   - En *Configuración → Visión artificial → Colores habilitados*, dejar marcado únicamente **Rojo** y pulsar **Aplicar colores (solo en reposo)**.
   - Colocar una figura roja frente a la cámara sobre el fondo de la demo (y luego retirar la figura dejando el fondo oscuro/azulado).
   - **Criterio:** caja roja estable sobre la figura; **0 cajas azules o verdes** en todo momento (también con fondo oscuro vacío).
2. **Prueba 2 — Solo rojo con `robusto`:**
   - Cambiar `"detector": "robusto"` y repetir con figura roja y con fondo vacío.
   - Comparar estabilidad de la caja, FPS/latencia en pantalla y ausencia de falsos rojos en el fondo.
3. **Prueba 3 — Todos los colores (`["rojo", "verde", "azul"]`), ambos detectores:**
   - Habilitar los 3 colores y probar primero `hsv_rangos` y luego `robusto` con figuras roja, verde y azul bajo la luz de la demo.
   - Registrar si el verde y azul aparecen estables y si reaparecen cajas azules falsas en el fondo.
4. **Prueba 4 — Fondos oscuros con filtros de rechazo:**
   - Apuntar la cámara a fondos oscuros/azulados sin figuras y activar `reject.enabled = true` probando `border_or_oversize_enabled` y `sv_floor_enabled` (y `temporal_blue_enabled` si se usan todos los colores).
   - Decidir con evidencia qué combinación dejar activa; si hay duda para la demo del 4/12, mantener `detector = "hsv_rangos"`, `enabled_colors = ["rojo"]` y `reject.enabled = false`.
