# Guía de calibración física guiada para la operadora (M19)

**Estado:** herramientas implementadas y probadas con datos sintéticos y en simulación. **Las mediciones físicas sobre el robot real están pendientes de la operadora.** Ningún parámetro calibrado se activa por defecto.

> [!IMPORTANT]
> **Seguridad ante todo:**
> 1. El asistente (`tools/asistente_calibracion/asistente.py`) **nunca abre sesión de movimiento ni envía órdenes al robot**.
> 2. Las tres primeras calibraciones (**latencia de cámara**, **reposo visual** y **agarre**) se hacen con el **robot totalmente inmóvil**.
> 3. Solo la cuarta calibración (**asentamiento**) requiere pulsos de movimiento, y esos pulsos los ejecuta la operadora desde la **aplicación principal** (con armado, heartbeat, STOP GLOBAL / `Esc`, corte físico accesible por **P0**, pulsos `<= 100 ms`, primero ruedas en el aire y luego suelo).
> 4. La escritura de configuración (`escribir_config.py`) **nunca** cambia `hardware_allowed` ni `mode`.

---

## 1. Orden recomendado y tiempos estimados

Los tiempos indicados abajo son **estimaciones aproximadas** (no mediciones cronometradas; pueden variar según iluminación, red Wi-Fi y comodidad de la operadora):

| Orden | Calibración | Parámetros que propone | ¿Mueve el robot? | Tiempo estimado |
|---:|---|---|---|---:|
| 1 | Latencia de cámara (Reloj ArUco) | `visual_feedback.camera_latency_ms` | **No** | ~5 min (estimación) |
| 2 | Reposo visual (ruido estático) | `visual_feedback.rest_epsilon` | **No** | ~3–5 min (estimación) |
| 3 | Agarre (punta de garra y lejos) | `grip.x_target`, `grip.size_norm_grip`, `grip.size_norm_far`, `classifier.min_crop_px` | **No** | ~10–15 min (estimación) |
| 4 | Asentamiento (grabación pasiva + pulsos en la app) | `visual_feedback.settle_ms` | **Sí (desde la app)** | ~10–15 min (estimación) |
| 5 | Revisión y escritura segura | Aplica solo lo medido + `gate_report` | **No** | ~3 min (estimación) |

**¿Por qué en este orden?**
- Primero **latencia** y **reposo visual** porque son rápidos, no requieren mover el robot y sus valores (`camera_latency_ms` y `rest_epsilon`) se usan después para calcular **asentamiento** (`settle_ms`).
- Luego **agarre** (tampoco mueve ruedas; solo colocas la figura a mano).
- Al final **asentamiento**, cuando ya tienes `rest_epsilon` y `camera_latency_ms` medidos.

---

## 2. Cómo iniciar el asistente

Desde la raíz del proyecto en PowerShell:

```powershell
# Con la cámara real (toma camera_url de config.local.json si existe, o pásala explícitamente):
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/asistente.py --modo cli --camera-url http://192.168.X.Y:81/stream

# Interfaz visual simple (Tkinter, un paso por pantalla):
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/asistente.py --modo gui --camera-url http://192.168.X.Y:81/stream

# Práctica previa en simulación (sin cámara ni robot, para familiarizarse):
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/asistente.py --modo cli --simulacion
```

- Cada sesión crea una carpeta nueva en `evidencias/fase19_calibracion/sesion_AAAAMMDD_HHMM/` con `manifiesto.json`. **No son archivos del dataset.**
- El asistente **nunca imprime ni guarda `api_key` ni contraseñas**.

---

## 3. Paso a paso detallado

### Paso 1 — Latencia de cámara (`camera_latency_ms`) · Reloj ArUco

**Objetivo:** medir cuánto tarda una imagen desde que ocurre frente a la cámara hasta que llega a tu computadora.

**Ilustración de colocación (vista superior):**
```text
   +-------------------------------+
   |   Pantalla de la computadora  |
   |   [ Marcador ArUco 4x4_50 ]   |  <-- cambia de ID cada 100 ms
   +-------------------------------+
                  ^
                  |  25 a 45 cm (sin reflejos fuertes)
                  |
             [ ESP32-CAM ]
             [ Robot 4WD ]  (APAGADO o DESARMADO, inmóvil)
```

**Pasos:**
1. Elige la opción **2) Calibrar latencia de cámara** en el asistente.
2. Coloca el robot mirando de frente a la pantalla donde aparecerá el marcador ArUco (`DICT_4X4_50`).
3. Mantén el robot quieto y evita reflejos de luz sobre la pantalla.
4. Pulsa **Enter**. El asistente leerá al menos 10 transiciones válidas, descartando cuadros repetidos y desfases de ciclo.

**Qué resultado esperar y qué significa:**
- `camera_latency_ms` es un entero en milisegundos (típico en ESP32-CAM sobre Wi-Fi: **80–400 ms**).
- Se propone `ceil(p95)` (percentil 95 redondeado hacia arriba) para ser conservador y no leer cuadros viejos tras un pulso.

**Qué hacer si sale mal:**
- *«Cuadros válidos insuficientes»*: acerca o aleja la cámara (25–45 cm), sube el brillo de la pantalla y evita ángulos muy inclinados.
- *«Dispersión excesiva»*: la red Wi-Fi tiene cortes o congestión; acércate al router o cierra descargas pesadas y repite.

**Qué NO prueba esta calibración:**
- Medir la latencia **no prueba** el agarre, ni la detección de figuras, ni que los motores se detengan rápido, ni la estabilidad del enlace HTTP de comandos.

---

### Paso 2 — Reposo visual (`rest_epsilon`) · Ruido estático

**Objetivo:** medir cuánto «tiembla» la detección de una figura quieta por el ruido propio de la cámara y la iluminación.

**Ilustración de colocación (vista superior):**
```text
             [ Figura roja ]  (quieta sobre la mesa)
                   ^
                   |  20 a 35 cm, bien iluminada
                   |
             [ ESP32-CAM ]
             [ Robot 4WD ]  (inmóvil, sin tocar la mesa)
```

**Pasos:**
1. Elige la opción **3) Calibrar reposo visual**.
2. Coloca una figura roja bien visible frente a la cámara (20–35 cm) bajo la iluminación normal de uso.
3. No toques la mesa, el robot ni la figura. Pulsa **Enter**.
4. El asistente tomará ~25 cuadros consecutivos y calculará el desplazamiento máximo entre cuadros (`max(|Δex|, |Δsize_norm|)`).

**Qué resultado esperar y qué significa:**
- Fórmula documentada: `rest_epsilon = 2.0 × P95(ruido entre cuadros)`.
- Valor típico esperado: **0,004 a 0,030** (debe ser menor que `0,15`).
- Significa el umbral por debajo del cual el Runner considera que la imagen ya está quieta.

**Qué hacer si sale mal:**
- *«Video congelado»*: la cámara está enviando siempre la misma imagen; reinicia el stream de la ESP32-CAM.
- *«Ruido excesivo (> 0,15)»*: revisa que no haya luces parpadeantes, reflejos rojos en el fondo o vibraciones en la mesa.

**Qué NO prueba esta calibración:**
- Medir el ruido estático **no prueba** cuánto tarda el robot en frenar tras un pulso ni que un pulso pequeño sea detectable.

---

### Paso 3 — Agarre (`x_target`, `size_norm_grip`, `size_norm_far`, `min_crop_px`)

**Objetivo:** enseñarle al sistema dónde queda exactamente la figura en la imagen cuando está lista para agarrarse (punta de la garra, base en `75°`) y qué tamaño tiene cuando aún está lejos.

**Ilustración de colocación (vista superior):**
```text
   POSICIÓN A: PUNTA DE LA GARRA (base en 75°, garra abierta en 60°)

              [ Figura ]  <-- justo donde la garra puede sujetarla
               \      /   <-- pinzas de la garra (~10 cm de la cámara)
                [Base 75°]
              [ ESP32-CAM ]
              [ Robot 4WD ]  (ruedas quietas)


   POSICIÓN B: DISTANCIA LEJANA (inicio de aproximación fina)

              [ Figura ]  <-- lejos pero completa y nítida en cámara
                  .
                  .  (40 a 70 cm aprox.)
                  .
              [ ESP32-CAM ]
              [ Robot 4WD ]  (ruedas quietas)
```

**Pasos:**
1. Asegúrate de que la base del brazo esté en **75°** (posición central de agarre) y la garra abierta en **60°** (si usas la app para llevar la base a 75°, desarma después antes de acercar las manos).
2. Elige la opción **1) Calibrar agarre**.
3. **Posición A (punta de la garra):** coloca la figura roja en la punta de la garra, retira la mano, no muevas nada y pulsa **Enter (Capturar)**. Repite **5 veces** (puedes retirar y recolocar ligeramente la figura entre capturas; si alguna sale mal, escribe `r` para reintentar).
4. **Posición B (distancia lejana):** coloca la figura roja lejos donde debe empezar la aproximación fina, comprueba que se vea completa y pulsa **Enter** **5 veces**.

**Qué resultado esperar y qué significa:**
- `x_target`: posición horizontal normalizada del centro de la figura en la garra (`0.0` = borde izquierdo, `0.5` = centro, `1.0` = borde derecho; típico **0,40–0,60**).
- `size_norm_grip`: tamaño aparente normalizado (`sqrt(area_contorno / (W*H))`) en la punta de la garra (típico **0,20–0,45**).
- `size_norm_far`: tamaño aparente normalizado a distancia lejana; **siempre debe ser menor que `size_norm_grip`** (típico **0,08–0,20**).
- `min_crop_px`: tamaño mínimo en píxeles de la caja lejana con margen de seguridad (`floor(min_lado * 0.85)`).

**Qué hacer si sale mal:**
- *«Dispersión excesiva»*: la figura cambió demasiado de lugar entre capturas o la detección saltó a otro objeto rojo del fondo. Retira objetos rojos del entorno y repite las 5 capturas.
- *«Inconsistencia geométrica: size_norm_far >= size_norm_grip»*: intercambiaste las posiciones o la figura lejana estaba demasiado cerca. Repite poniendo la Posición B más lejos.

**Qué NO prueba esta calibración:**
- Medir `x_target`, `size_norm_grip` y `size_norm_far` **no prueba el agarre físico real** (ni que los ángulos 45°/48°/47° sujeten sin resbalar), **no mide el HFOV** de la cámara y **no sustituye** las pruebas controladas en modo `propuesta`.

---

### Paso 4 — Asentamiento (`settle_ms`) · Procedimiento seguro con pulsos

**Objetivo:** medir cuánto tarda el robot en dejar de moverse/vibrar tras terminar un pulso corto.

> [!CAUTION]
> **Procedimiento de seguridad obligatorio (P0 y control de movimiento):**
> 1. Ten el **corte físico de energía** al alcance de la mano (por P0: rueda que gira al encender).
> 2. Mantén **STOP GLOBAL / tecla `Esc`** visible y listo en la aplicación principal.
> 3. **Fase 4A (ruedas en el aire):** apoya el chasis sobre un soporte estable con las 4 ruedas libres en el aire. Arma desde la **aplicación principal**, envía **1 o 2 pulsos cortos (`<= 100 ms`, p. ej. 50–80 ms)** y confirma que STOP detiene de inmediato y que no hay giros inesperados.
> 4. **Fase 4B (en el suelo):** baja el robot a la superficie plana despejada frente a una figura roja visible (35–50 cm). El asistente **solo graba cuadros**; tú armas y ejecutas los pulsos desde la aplicación principal.

**Pasos:**
1. En el asistente, elige la opción **4) Analizar asentamiento**.
2. Confirma el `rest_epsilon` y `camera_latency_ms` medidos en los Pasos 1 y 2.
3. Elige **`g` (grabar pasivamente)** (o `a` si ya tienes un archivo `grabacion_asentamiento.json`).
4. Repite **al menos 5 pulsos cortos (`<= 100 ms`)** desde la aplicación principal:
   - Ejecuta un pulso corto en la aplicación (p. ej. `adelante` 60–80 ms o giro 50 ms).
   - Pulsa **Enter** en el asistente justo al terminar el pulso; el asistente grabará ~35 cuadros consecutivos.
   - Espera a que termine el aviso de progreso antes del siguiente pulso.
5. Desarma el robot en la aplicación principal al terminar los 5 pulsos.

**Qué resultado esperar y qué significa:**
- `settle_ms` es el percentil 90 (`ceil(P90)`) del tiempo que tarda la imagen en quedar quieta (`< rest_epsilon`) tras el pulso, descontando `camera_latency_ms`.
- Valor típico esperado: **100–600 ms** (límite seguro aceptado: `<= 3000 ms`).

**Qué hacer si sale mal:**
- *«Pulsos asentados insuficientes»*: la figura salió del encuadre o no alcanzó reposo en la ventana grabada; coloca la figura más centrada y usa pulsos más cortos (50–60 ms).
- *«Dispersión excesiva (> 300 ms)»*: el piso resbala de forma irregular o la batería está baja; revisa batería y superficie antes de repetir.

**Qué NO prueba esta calibración:**
- `settle_ms` es **evidencia de tiempo visual**, **no** mide posición física recorrida ni confirma que el robot haya llegado al destino ni valida la tabla de pulsos.

---

### Paso 5 — Revisión y escritura segura (`escribir_config.py`)

Puedes aplicarlo desde la opción **5** del menú o directamente desde consola pasando el `manifiesto.json` de tu sesión:

```powershell
# Primero en modo solo lectura (--dry-run) para revisar sin tocar nada:
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/escribir_config.py evidencias/fase19_calibracion/sesion_AAAAMMDD_HHMM/manifiesto.json --dry-run

# Para aplicar con respaldo automático y confirmación explícita ('SI'):
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools/asistente_calibracion/escribir_config.py evidencias/fase19_calibracion/sesion_AAAAMMDD_HHMM/manifiesto.json
```

Qué hace exactamente:
1. Muestra cada valor propuesto, su incertidumbre y su procedencia.
2. Rechaza automáticamente cualquier valor fuera de rango, sin evidencia o con dispersión alta.
3. Pide escribir exactamente **`SI`**.
4. Crea un respaldo con marca de tiempo: `autonomy.local.json.bak_AAAAMMDD_HHMMSS`.
5. Escribe atómicamente vía `app/autonomy_config.py::save`, marcando **solo** las banderas `*_calibrated` medidas y **jamás** cambiando `hardware_allowed` ni `mode`.
6. Ejecuta `gate_report` en solo lectura y muestra qué bloqueos desaparecieron y cuáles siguen activos (por ejemplo `modo_off`, `hardware_no_permitido`, `p0_no_resuelto_ni_contenido`, `sesion_no_armada`).

---

## 4. Lista de verificación imprimible

```text
LISTA DE VERIFICACIÓN — CALIBRACIÓN FÍSICA ROBOT 4WD (M19)
Fecha: ____/____/2026    Operadora: ______________________    Batería: ________

SEGURIDAD PREVIA
[ ] Corte físico de energía accesible (P0 contenido)
[ ] Superficie plana despejada e iluminación normal de uso
[ ] Cámara fija en su montaje definitivo (no cambiar ángulo después)
[ ] Sin objetos rojos extraños en el fondo
[ ] Tecla Esc / STOP GLOBAL ubicada en la aplicación principal

CALIBRACIONES SIN MOVIMIENTO DEL ROBOT
[ ] Paso 1 — Latencia de cámara (Reloj ArUco):
    camera_latency_ms = ______ ms   (mediana = ______ ms, p95 = ______ ms)
[ ] Paso 2 — Reposo visual (robot inmóvil):
    rest_epsilon = __________       (P95 ruido = __________, k = 2.0)
[ ] Paso 3 — Agarre (base en 75°, garra abierta en 60°, >= 5 capturas por posición):
    x_target = __________   size_norm_grip = __________   size_norm_far = __________
    min_crop_px = ______    (verificado: size_norm_far < size_norm_grip)

CALIBRACIÓN DE ASENTAMIENTO (PULSOS DESDE LA APP PRINCIPAL)
[ ] Fase 4A completada: 1–2 pulsos <= 100 ms con ruedas en el aire + prueba de STOP
[ ] Fase 4B completada: >= 5 pulsos <= 100 ms en el suelo con grabación pasiva
[ ] Robot desarmado al terminar las grabaciones
    settle_ms = ______ ms           (mediana = ______ ms, P90 = ______ ms)

ESCRITURA SEGURA Y VERIFICACIÓN
[ ] Revisado --dry-run (valores, incertidumbre y procedencia coherentes)
[ ] Respaldo creado: autonomy.local.json.bak________________
[ ] Confirmado: hardware_allowed sigue en false y mode sigue en off
[ ] Anotados los bloqueos que siguen en gate_report: _____________________________
[ ] Carpeta de sesión archivada: evidencias/fase19_calibracion/sesion_____________
```
