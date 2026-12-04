# Procedimiento de calibración de agarre (`grip_roi`, `x_target`, `size_norm_grip`) y HFOV de cámara (M10)

**Estado:** procedimiento documentado; **mediciones físicas pendientes de la operadora**. Ninguno de estos parámetros está calibrado ni probado físicamente.

## 1. Principio y geometría medida de referencia

Datos físicos medidos por la operadora (03/12/2026, robot real; registrados en [`calibration/medidas_fisicas.json`](../calibration/medidas_fisicas.json)):

- **Base (GPIO18):** `75°` = centro / posición de agarre (`arm.base_grasp_deg`); `35°` = extremo derecho / posición de detección con la cámara despejada (`arm.base_detect_deg`); `90°` = tope mecánico izquierdo (límite lógico superior en Python).
- **Garra (GPIO21):** `60°` = abierta / HOME; `35°` = cierre total (nunca sobre una pieza en automático); cierre medido por figura: **cubo 45°**, **cilindro 48°**, **prisma triangular 47°**.
- **Alcance físico del brazo (base a 75°):** punta de la garra a **10 cm de la cámara** y a **16 cm de las ruedas delanteras**.

> [!IMPORTANT]
> **No se inventa ninguna conversión píxel → cm.** La distancia de agarre se define operacionalmente como «la figura colocada físicamente en la punta de la garra con la base a 75°» y se mide directamente sobre los fotogramas de la cámara real. `x_target`, `grip_roi`, `size_norm_grip` y `motion_policy.camera_hfov_deg` permanecen pendientes hasta completar este procedimiento.

## 2. Seguridad y condiciones previas

1. Robot sobre la superficie plana habitual de demostración, con el montaje definitivo de la ESP32-CAM y del brazo (si cambia el ángulo o la fijación de la cámara, hay que repetir estas mediciones).
2. Iluminación representativa de uso y perfil HSV vigente configurado.
3. **P0 (rueda que gira al encender)** contenido (corte físico accesible). Mantener **STOP GLOBAL / Esc** a mano.
4. No mover las ruedas durante las capturas: la figura se coloca a mano en la punta de la garra.
5. Recordar siempre: un ángulo ordenado (`75°`, `60°`) **no es una posición medida por sensor**, y cerrar la garra **no confirma agarre**.

## 3. Procedimiento paso a paso: capturas para `x_target`, `grip_roi` y `size_norm_grip`

### Paso 1 — Colocar la base en posición de agarre (75°)

1. Abrir la aplicación en modo **Manual** con la cámara real activa (sin simulación).
2. Verificar conexión y armar explícitamente con la zona despejada.
3. Activar la **base** (el firmware la lleva a HOME **75°**) y verificar visualmente que quedó en la posición central de agarre. Mantener la **garra** abierta en **60°** (HOME).
4. Desarmar si se va a manipular la figura junto a la garra con la mano, o mantener la zona controlada y las manos fuera mientras el brazo se mueve.

### Paso 2 — Capturar 3 repeticiones por figura (mínimo 9 capturas)

Repetir los puntos 1 a 4 para cada figura (**`cubo`**, **`cilindro`**, **`prisma_triangular`**), al menos **3 veces por figura**:

1. Colocar la figura manualmente justo en la **punta de la garra** (base en **75°**), en la posición exacta donde la garra abierta a 60° puede sujetarla al cerrarse a su ángulo medido (cubo 45°, cilindro 48°, prisma 47°) sin desplazarla ni golpearla.
2. Comprobar que la visión detecta la figura en la imagen normalizada de la aplicación (ancho `W`, alto `H`).
3. Capturar un fotograma y registrar para esa repetición:
   - `figura`: `"cubo"`, `"cilindro"` o `"prisma_triangular"`.
   - `base_deg`: `75` (obligatorio; `app/grip_geometry.py` rechaza cualquier otro valor).
   - `W`, `H`: dimensiones en píxeles de la imagen normalizada (por ejemplo `320` y `240` o `640` y `480`).
   - `bbox`: `[x, y, ancho, alto]` en píxeles de la caja delimitadora (`cv2.boundingRect`, misma convención que `ObjectDetection.box`: esquina superior izquierda y dimensiones, **no** `[x1, y1, x2, y2]`).
   - `area_ratio`: área del contorno dividida entre `W * H` (opcional en el formato, pero **recomendado en todas las capturas**: `app/grip_geometry.py` calcula `size_norm = sqrt(area_ratio)`, idéntico a `ai/perception.py`; si falta en alguna captura, `size_norm_grip` no se propone para no sobrestimar el contorno con el recuadro, especialmente en el prisma triangular).
4. Retirar la figura y volver a colocarla desde cero para la siguiente repetición (en el prisma triangular y el cubo conviene variar ligeramente la orientación realista de llegada).

### Paso 3 — Guardar el archivo local de capturas

Crear un archivo JSON local (por ejemplo `capturas_agarre.json`; no versionar si contiene notas privadas o datos provisionales) con la lista bajo `"capturas"`:

```json
{
  "capturas": [
    {"figura": "cubo", "base_deg": 75, "W": 320, "H": 240, "bbox": [132, 146, 56, 54], "area_ratio": 0.0365},
    {"figura": "cubo", "base_deg": 75, "W": 320, "H": 240, "bbox": [134, 148, 55, 53], "area_ratio": 0.0358},
    {"figura": "cubo", "base_deg": 75, "W": 320, "H": 240, "bbox": [130, 147, 57, 54], "area_ratio": 0.0370},

    {"figura": "cilindro", "base_deg": 75, "W": 320, "H": 240, "bbox": [136, 144, 48, 58], "area_ratio": 0.0312},
    {"figura": "cilindro", "base_deg": 75, "W": 320, "H": 240, "bbox": [135, 145, 49, 57], "area_ratio": 0.0318},
    {"figura": "cilindro", "base_deg": 75, "W": 320, "H": 240, "bbox": [137, 146, 48, 58], "area_ratio": 0.0309},

    {"figura": "prisma_triangular", "base_deg": 75, "W": 320, "H": 240, "bbox": [133, 148, 54, 52], "area_ratio": 0.0245},
    {"figura": "prisma_triangular", "base_deg": 75, "W": 320, "H": 240, "bbox": [135, 149, 53, 52], "area_ratio": 0.0240},
    {"figura": "prisma_triangular", "base_deg": 75, "W": 320, "H": 240, "bbox": [132, 147, 55, 51], "area_ratio": 0.0251}
  ]
}
```

*(Los números del ejemplo son únicamente ilustrativos del formato JSON; **no** son mediciones reales.)*

### Paso 4 — Generar la propuesta con el script (solo lectura)

Ejecutar desde la raíz del repositorio:

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\proponer_agarre_desde_capturas.py capturas_agarre.json --margen 0.03
```

El script usa `app/grip_geometry.py::propose` y muestra un JSON con:

- `x_target`: media de `cx / W` de todas las capturas (candidato a `autonomy.local.json → grip.x_target`).
- `grip_roi`: `[x, y, ancho, alto]` normalizado que envuelve todos los centroides medidos más `--margen` (por defecto `0.03` por lado; candidato a `config.local.json → vision.grip_roi`).
- `size_norm_grip`: el **mínimo entre las tres figuras** de la media de `sqrt(area_ratio)` (candidato a `autonomy.local.json → grip.size_norm_grip`), o `null` si faltó `area_ratio` en alguna captura.
- `por_figura`: número de capturas, `cx_media`, `cx_desviacion`, `cy_media` y `size_norm_media`.
- `advertencias`: avisa si alguna figura tiene `cx_desviacion > 0.05` (> 5 % del ancho de imagen ⇒ conviene repetir las capturas) o si faltó `area_ratio`.
- `geometria.conversion_pixel_cm`: siempre `null`.

### Paso 5 — Revisar, guardar a mano y validar antes de marcar `grip.calibrated`

1. **El script no modifica ningún archivo de configuración.** Revisar el resumen y comprobar que no haya advertencias de dispersión excesiva ni valores fuera de sentido.
2. Si las cifras son coherentes, introducir manualmente en Configuración / archivos privados:
   - `config.local.json` → `vision.grip_roi`
   - `autonomy.local.json` → `grip.x_target` y `grip.size_norm_grip`
   - `autonomy.local.json` → `grip.size_norm_far` (medida aparte en la distancia donde debe entrar la aproximación fina, cumpliendo `size_norm_far < size_norm_grip`).
3. **Mantener `grip.calibrated: false`** hasta ejecutar pruebas físicas controladas en modo `propuesta` (aprobando un pulso cada vez) y verificar el agarre real con cubo, cilindro y prisma triangular.

## 4. Procedimiento complementario: medir el HFOV horizontal de la cámara (`motion_policy.camera_hfov_deg`)

`app/motion_policy.py` define la zona muerta angular de giro por defecto en **5,5°** (con **2,0°** de histéresis) para evitar oscilación con el paso mínimo medido de 9–10°. Para traducir esos grados a unidades normalizadas de imagen (`ex = tan(θ) / tan(HFOV / 2)`), necesita `motion_policy.camera_hfov_deg`. Mientras sea `null`, la zona muerta angular permanece inactiva y no se inventa ningún valor.

### Cómo medir `camera_hfov_deg`

1. Colocar una regla horizontal o dos marcas de contraste bien visibles sobre una superficie plana y **perpendicular** al eje óptico de la ESP32-CAM, a una distancia medida `D` (en cm) desde el frente de la lente (por ejemplo `D = 40 cm` y repetir a `D = 60 cm` para verificar consistencia).
2. Capturar un fotograma con la misma resolución y configuración de recorte/normalización que usa la aplicación.
3. Medir el ancho físico visible `L` (en cm) de extremo izquierdo a extremo derecho del fotograma.
   - Si los bordes muestran distorsión óptica, medir un tramo centrado de ancho físico conocido `L_s` (cm) que ocupe exactamente `dx` píxeles en una imagen de ancho `W` y estimar `L = L_s * (W / dx)` (o directamente `HFOV = 2 * atan((L_s / 2) / (D * (dx / W)))`).
4. Calcular el campo de visión horizontal en grados:
   ```text
   HFOV (grados) = 2 * arctan((L / 2) / D) * (180 / pi)
   ```
5. Repetir al menos 3 veces (o a 2 distancias distintas) y anotar media y dispersión. Comprobar que el valor cae dentro del rango validado (`20°–120°`).
6. Guardar el valor medido en `autonomy.local.json` → `motion_policy.camera_hfov_deg`.

### Limitación geométrica a tener en cuenta

La cámara está adelantada respecto al centro de giro del chasis (la garra queda a 10 cm de la cámara y 16 cm de las ruedas delanteras). La fórmula pinhole `ex = tan(θ) / tan(HFOV / 2)` asume giro alrededor de la cámara y es **aproximada para objetos cercanos**; tras introducir el HFOV medido, validar la alineación angular en modo `propuesta` sobre el robot real antes de usar autonomía en lazo cerrado.
