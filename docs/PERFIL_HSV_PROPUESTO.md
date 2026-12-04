# Perfil HSV propuesto M11b (inactivo — para prueba física bajo luz de demo)

- **Estado:** **INACTIVO** (no aplicado en `app/vision_config.py`, ni en `vision_profiles.local.json`, ni modifica `evidencias/fase10_hsv/perfil_propuesto.json`).
- **Artefacto JSON:** [`evidencias/fase13b_recorte/perfil_hsv_propuesto.json`](../evidencias/fase13b_recorte/perfil_hsv_propuesto.json) (esquema validado con `app.vision_config.validate`).
- **Evidencia numérica completa:** [`evidencias/fase13b_recorte/evaluacion_perfil_hsv.json`](../evidencias/fase13b_recorte/evaluacion_perfil_hsv.json).
- **Script reproducible (solo lectura):** [`scripts/proponer_perfil_hsv_m11b.py`](../scripts/proponer_perfil_hsv_m11b.py).
- **Nivel de evidencia:** **medido sobre el dataset real en solo lectura** (con el detector real `ai.perception.Perception` en memoria); **pendiente de probar físicamente** bajo la luz de la demostración.

---

## 1. Protocolo sin fuga

- **Calibración:** exclusivamente píxeles de figura (segmentación `lab_kmeans` de `ai/color_robusto.py`) extraídos de los **bloques de entrenamiento** de sesiones `01–08`, `12` y `13` (n = 579 recortes: 394 rojo, 111 verde, 74 azul).
- **Excluidos de la calibración:** bloques de validación retenidos de S1–S9 + S12 + S13, `sesion_10` (consumida) y **`sesion_11` (externa, jamás usada para calibrar ni ajustar parámetros; solo medida una vez al final)**.
- **Separación verde↔azul:** 0 unidades de solapamiento HSV (`verde H_max = 96`, `azul H_min = 99`, brecha = 2 unidades H; separación angular de centros en CIELAB = 72,9°).
- **Techos `S_max = 255`, `V_max = 255`:** a diferencia del perfil S1–S9 previo (que cerraba `V_max` en 170–179 y `S_max` en 174–224), se mantienen los techos abiertos en 255 para no recortar figuras bien iluminadas en la demostración.

---

## 2. Comparativa de parámetros HSV

| Color | Perfil «Original» (vigente) | Perfil Fase 10 (S1–S9, inactivo) | **Perfil propuesto M11b (inactivo)** | Cambio principal |
|---|---|---|---|---|
| **Rojo** | `[0,90,60,10,255,255]` y `[170,90,60,179,255,255]` | `[149,69,56,179,174,179]` | **`[0,70,53,10,255,255]` y `[151,70,53,179,255,255]`** | Recupera rojo bajo luz fría (`H 151–179`) conservando rojo cálido (`H 0–10`) y techos en `255`. |
| **Verde** | `[35,70,50,85,255,255]` | `[79,86,48,89,224,170]` | **`[45,62,47,96,255,255]`** | Ampliado hasta `H=96` con `S≥62, V≥47` para capturar verde en luz baja/fría (`s12`/`s13`). |
| **Azul** | `[90,80,50,135,255,255]` | `[99,55,104,108,137,255]` | **`[99,95,55,128,255,255]`** | Sube `H_min` a `99` (deja de invadir el verde frío `90–96`) y sube `S_min` a `95` y `V_min` a `55`. |
| **ROI suelo opcional** | Desactivado | Desactivado | Opcional: `[0.0, 0.42, 1.0, 0.54]` (`y ∈ [0.42, 0.96]`) | Elimina techo, paredes y sillas superiores en la evaluación en vivo. |

---

## 3. Resultados antes / después (solo lectura, `ai.perception.Perception`)

Métrica principal en positivos: **detección dominante del color correcto** (candidato único o dominante `área ≥ 3 × segunda` del color etiquetado, mismo criterio que `training/data.py::locate`), con intervalo de confianza de Wilson al 95 %.

### 3.1 Bloques retenidos no usados para calibrar (validación S1–S9 + S12 + S13; n = 167: 103 rojo, 43 verde, 21 azul)

| Perfil | Global (n=167) | Rojo (n=103) | Verde (n=43) | Azul (n=21) | IoU ≥ 0,20 vs ref. (si dom.) |
|---|---|---|---|---|---|
| **Original (vigente)** | **37,1 %** (62/167) [30,2–44,7 %] | 58,3 % (60/103) | **4,7 %** (2/43) | **0,0 %** (0/21) | 100,0 % (62/62) |
| Propuesto Fase 10 (S1–S9) | 73,7 % (123/167) [66,5–79,7 %] | 73,8 % (76/103) | 72,1 % (31/43) | 76,2 % (16/21) | 75,6 % (93/123) |
| **Propuesto M11b (solo HSV)** | **76,0 %** (127/167) [69,0–81,9 %] | **87,4 %** (90/103) | **69,8 %** (30/43) | 33,3 % (7/21)* | 86,6 % (110/127) |
| **Propuesto M11b (+ ROI suelo)** | **85,0 %** (142/167) [78,8–89,6 %] | **90,3 %** (93/103) | **65,1 %** (28/43) | **100,0 %** (21/21) | 88,0 % (125/142) |

*\*En azul sin ROI de suelo, el perfil M11b detecta el color correcto en 21/21 fotos (`any_correct_color = 100 %`), pero 14/21 quedan como `multi_no_dominant` por fondos azulados en la parte superior de la imagen; al activar el `search_roi` de suelo pasan a **21/21 (100 %)** con **IoU ≥ 0,20 en 21/21 (100 %)**.*

### 3.2 Prueba externa `sesion_11` (solo medida al final, cero ajuste; n = 84: 50 rojo, 34 verde, **0 azul**, **0 negativos**)

> **Limitación honesta:** `sesion_11` tiene **0 figuras azules** y **0 negativos (`no_objetivo`)**. Esta tabla **no evalúa azul ni tasa de falsos positivos** bajo la luz de la demostración.

| Perfil | Global s11 (n=84) | Rojo s11 (n=50) | Verde s11 (n=34) | Azul s11 (n=0) |
|---|---|---|---|---|
| **Original (vigente)** | **51,2 %** (43/84) [40,7–61,6 %] | 78,0 % (39/50) | **11,8 %** (4/34) [4,7–26,6 %] | n=0 (sin datos) |
| Propuesto Fase 10 (S1–S9) | 56,0 % (47/84) [45,3–66,1 %] | 80,0 % (40/50) | 20,6 % (7/34) | n=0 (sin datos) |
| **Propuesto M11b (solo HSV)** | **77,4 %** (65/84) [67,4–85,0 %] | **100,0 %** (50/50) | **44,1 %** (15/34) [28,9–60,5 %] | n=0 (sin datos) |
| **Propuesto M11b (+ ROI suelo)** | **81,0 %** (68/84) [71,3–87,9 %] | **100,0 %** (50/50) | **52,9 %** (18/34) [36,7–68,5 %] | n=0 (sin datos) |

*(En `sesion_11` verde, `any_correct_color` sube de 17,6 % en Original a **64,7 %** en M11b; los 12 verdes restantes de s11 caen en luz muy tenue donde HSV puro aún no los separa del fondo.)*

### 3.3 Falsos positivos sobre los negativos disponibles (`no_objetivo`, n = 201)

De las 201 fotos negativas aceptadas del dataset, **190 contienen objetos distractores coloreados** (108 rojo, 43 verde, 39 azul) capturados para entrenar a la CNN a rechazarlos como `no_objetivo`, y **11 son `sin_color` (fondo sin distractor coloreado)**.

| Perfil | Cualquier detección en 201 negativos | FP en 11 negativos `sin_color` (fondo puro) | Falso **azul** en 190 negativos con distractor (color ajeno) | Detección rojo / verde / azul en 201 neg. |
|---|---|---|---|---|
| **Original (vigente)** | 97,0 % (195/201) | 100,0 % (11/11 — todo azul) | **76,3 %** (145/190) | 17,9 % / 5,5 % / 97,0 % |
| Propuesto Fase 10 (S1–S9) | 98,5 % (198/201) | 100,0 % (11/11 — todo azul) | 78,4 % (149/190) | 25,9 % / 37,8 % / 97,5 % |
| **Propuesto M11b (solo HSV)** | 98,0 % (197/201) | 100,0 % (11/11 — 11 azul, 1 verde) | **76,3 %** (145/190) | 36,3 % / 41,3 % / 97,0 % |
| **Propuesto M11b (+ ROI suelo)** | 100,0 % (201/201) | 100,0 % (11/11 — 11 azul, 1 verde) | **72,1 %** (137/190) | 39,8 % / 42,8 % / 90,5 % |

**Lectura honesta de los falsos positivos:**
1. El aumento en detecciones de rojo (17,9 % → 36,3 %) y verde (5,5 % → 41,3 %) en los 201 negativos refleja principalmente que el perfil ampliado detecta los **distractores rojos y verdes** que antes el perfil Original ignoraba; en los 11 negativos `sin_color` (puro fondo), rojo tiene **0/11 (0 %)** y verde **1/11 (9,1 %)**.
2. **Limitación estructural de HSV en azul:** bajo la luz fría/tenue de la ESP32-CAM, las sombras del suelo y el fondo tienen un tinte azulado (`H ≈ 100–120`, `S ≈ 95–130`, `V ≈ 55–100`) que se solapa con el azul marino oscuro de las figuras (`V p05 = 53`). Elevar más `V_min` (p. ej. > 100) eliminaría falsos azules de sombras pero perdería las figuras azul marino en luz tenue. Por eso:
   - En vivo es muy recomendable activar **`search_roi` de suelo** (`[0.0, 0.42, 1.0, 0.54]`), que elimina techo/sillas y lleva la detección dominante de azul en validación de 33,3 % → **100 %**.
   - El filtro definitivo contra falsos positivos en autonomía es la **CNN de forma** (entrenada con negativos `no_objetivo` de todos los colores y consenso 3/5), nunca HSV solo.

---

## 4. Pasos para la operadora: cómo activar y probar en físico bajo luz de demo

> **Seguridad:** no habilites movimiento autónomo mientras calibras visión. Mantén el robot **desarmado** (motores inactivos) y verifica primero con cámara en vivo.

1. **Abrir la aplicación** normalmente y conectar solo la cámara (robot desarmado).
2. **Ir a la pestaña de Configuración → Visión / Perfiles HSV** y crear un perfil nuevo llamado, por ejemplo, `Demo M11b (prueba)` (sin sobrescribir `Original`).
3. **Introducir los intervalos HSV propuestos** desde [`evidencias/fase13b_recorte/perfil_hsv_propuesto.json`](../evidencias/fase13b_recorte/perfil_hsv_propuesto.json):
   - **Rojo 1:** `H 0..10`, `S 70..255`, `V 53..255`
   - **Rojo 2:** `H 151..179`, `S 70..255`, `V 53..255`
   - **Verde:** `H 45..96`, `S 62..255`, `V 47..255`
   - **Azul:** `H 99..128`, `S 95..255`, `V 55..255`
   - *(Opcional pero recomendado si hay techo/sillas/paredes con tinte frío)*: activar **Región de búsqueda (`search_roi`)** con `x=0.00, y=0.42, w=1.00, h=0.54` (ajustar `y` en vivo para que el borde superior quede justo arriba del horizonte de la mesa/suelo).
4. **Prueba física paso a paso (sin mover motores):**
   - Coloca el escenario vacío (sin figuras) bajo la luz definitiva de la demo: verifica si aparecen cajas falsas azules en sombras. Si aparecen en el suelo, sube gradualmente **`Azul S_min`** (de `95` a `110–125`) y/o **`Azul V_min`** (de `55` a `75–95`) mientras la figura azul real siga detectándose en toda el área de trabajo.
   - Coloca una por una las figuras **roja, verde y azul** (cubo, cilindro, prisma) a distancia corta, media y larga: comprueba que el cuadro encuadra la figura sin fragmentarse ni cambiar de color `verde ↔ azul`, y que la CNN confirma la forma con consenso 3/5.
   - Prueba con distractores o manos/objetos no objetivo: verifica que la CNN abstiene (`Forma sin confirmar` / `no_objetivo`).
5. **Reversión inmediata:** si bajo la luz física real el perfil no mejora el comportamiento, vuelve a seleccionar el perfil **`Original`** en el selector de perfiles (permanece intacto y protegido).

---

## 5. Qué NO puede afirmarse todavía

- **No hay validación física** de este perfil con la cámara en vivo bajo la luz definitiva de la demostración.
- **No se evaluó el color azul ni los falsos positivos en `sesion_11`** (0 azules y 0 negativos en `sesion_11`).
- **Activar un perfil HSV no autoriza movimiento autónomo:** siguen vigentes todas las compuertas físicas pendientes (P0 rueda al encender, tabla de pulsos, latencia/settle, STOP/heartbeat/Wi-Fi, geometría de agarre y depósito).
