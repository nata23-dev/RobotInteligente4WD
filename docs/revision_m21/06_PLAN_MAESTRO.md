# 06 — Plan maestro para hacer el prototipo funcional y entregable

**Agente:** M21 · **Fecha:** 2026-12-04 · **Principio rector:** basado estrictamente en la evidencia verificada; seguridad (P0/STOP/watchdog) antes que movimiento; ninguna métrica sin sus pesos ni ningún éxito físico sin grabación real.

---

## 1. Definición de «terminado» (medible y verificable)

### 1.1 Por cada tema de Inteligencia Artificial

| Tema | Criterio medible de «terminado» | Cómo se graba la evidencia |
|---|---|---|
| **Procesamiento de imágenes (P2)** | Con cámara real y luz de exposición, detección estable (caja sin parpadeo >80% de cuadros) de las 3 formas en el alcance elegido (mínimo rojo; ideal 3 colores), **0 falsos positivos persistentes** en 30 s de fondo vacío, y detección 100% estable de los 3 carteles ArUco impresos (IDs 0, 1, 2) a distancia de trabajo. | Capturas reales de pantalla (Original + Procesada + Máscara + ArUco) y log de `VisionDiagnostics`. |
| **Redes Neuronales — CNN (P3)** | Modelo entrenado **desde cero** con fotos propias y **sesión de prueba independiente retenida** (nunca usada en entrenamiento/selección): exactitud **≥ 80%** en el alcance elegido (meta ideal ≥ 85%, mínimo aceptable documentado si menor), tasa de falsas confirmaciones con consenso `N/M` **≤ 5%** en prueba independiente, `thresholds` operativos reales (≠ `1.0/1.0`), y **≥ 8/9** clasificaciones correctas en vivo con la cámara del robot sobre las piezas reales. | Carpeta completa en `Datos/models/` (`.keras`, `.h5`, `.onnx`, `.npz`, `metadata.json`, `metricas.json`, `curvas.png`, `matriz.png`) + video/log en vivo. |
| **Heurística (P1)** | Máquina de estados y función de selección ejecutando transiciones reales sin intervención manual desde `BUSCAR` hasta `VERIFICAR`, eligiendo correctamente destino `0/1/2` y ángulo de cierre (`45/48/47°`) exclusivamente por forma predicha, y abortando de forma segura ante pérdida de objetivo o baja confianza. | Log JSONL `logs/autonomia_ciclos.jsonl` de corridas físicas reales + tabla de transiciones en el PDF. |
| **Lógica difusa (P4)** | Parámetros calibrados (`calibrated=true`) contra `pulse_table.json` y `camera_hfov_deg` medido; **≥ 4/5 intentos físicos** de alineación + aproximación en lazo cerrado convergiendo a la zona de agarre sin oscilación sostenida ni sobrepaso irrecuperable. | Log JSONL con `(ex, proximidad, grados, reglas, centroide_ms, pulso_enviado)` + gráficas SVG y video del robot. |

### 1.2 Ciclo autónomo completo (meta de demostración física)

- **Definición de éxito físico:** colocar una figura en la zona inicial visible frente al robot, iniciar el ciclo autónomo en la app (sin intervención manual posterior), y que el robot: (1) detecte y clasifique la forma con la CNN, (2) se alinee y aproxime con lógica difusa, (3) posicione el brazo (35°→75°) y cierre la garra sujetando/empujando la pieza de forma controlada, (4) la transporte hacia su estación ArUco (ID 0, 1 o 2 según forma), (5) la libere dentro del cuadrado de la estación y (6) verifique visualmente y termine en `COMPLETADO`.
- **Criterio cuantitativo de «terminado»:**
  - **Nivel mínimo defendible (MVP rojo):** al menos **6 de 9 intentos físicos completos** (3 intentos por forma: cubo, cilindro y prisma triangular rojos), con **al menos 2/3 éxitos en cada forma**, grabados en video continuo (robot + pantalla) con su `autonomia_ciclos.jsonl`.
  - **Nivel óptimo (3 colores):** al menos **7 de 9 intentos** cubriendo las 3 formas y los 3 colores (1 intento por combinación forma × color).

---

## 2. Fases ordenadas por dependencia y valor

> Todas las duraciones son **estimaciones aproximadas** (no mediciones); dependen de la estabilidad del Wi-Fi, carga de baterías y disponibilidad de la operadora.

### Fase A — Consolidación segura de ramas de software y correcciones críticas
- **Quién:** Agente con prompt (sin hardware).
- **Orden exacto de integración sobre `feat/fase-09-integracion` (`355fdd1`):**
  1. **M16 (`feat/fase-16-limpieza`)**: retirar los 3 archivos muertos (`ai/classifier.py`, `benchmark_capture_audit.py`, `validate_video_pipeline.py`) e incorporar `docs/INDICE.md`. (0 conflictos).
  2. **M17 (parches 01, 02, 03, 04, 05 de `audit/m17`)**: aplicar los 5 parches en ese orden exacto (regresión compuerta → `Future` fuera del candado → `latest_percept` bajo candado → masa nula CNN → diagnóstico explícito del supervisor para `sesion_perdida_o_stop`).
  3. **M14 (`feat/fase-14-percepcion-robusta`)**: integrar `vision.enabled_colors`, `PerceptionRobusta`, filtros opcionales, `crop_refine` y exportador de recortes (todos inactivos por defecto).
  4. **M18 (`feat/fase-18-anotador-y-captura`)**, **M19 (`feat/fase-19-asistente-calibracion`)** y **M20 (`feat/fase-20-umbrales-cnn`)**: integrar herramientas nuevas (0 conflictos).
  5. **M09 (`feat/fase-09-entrega`)**: integrar `scripts/build_delivery.py` y actualizar `entrega/mapa_entrega.json` tras las integraciones anteriores.
  6. **Rescate puntual de M13 (`feat/fase-13-colab`)**: traer solo `training/colab_import.py` si `colab_v2` necesita importar `.keras` → `model.onnx`/`weights.npz`/`modelo.h5` (no duplicar cuadernos).
- **Criterio de aceptación:** suite `python -m unittest discover -s tests` pasa **2 veces consecutivas con 0 fallos y 0 errores** tras cada bloque de integración.
- **Riesgo:** bajo (las ramas M18/M19/M20 son 100% archivos nuevos; M14 y M17 no se solapan).
- **Estimación:** ~1–2 horas de agente.

### Fase B — Seguridad física obligatoria (P0 + enlace + sentidos + ArUco)
- **Quién:** Operadora en físico (con baterías cargadas y corte físico accesible).
- **Objetivo:**
  1. Diagnosticar y contener **P0** (rueda que gira al encender: verificar pines strapping/pull-down en L298N o secuencia de encendido con interruptor de potencia de motores) y crear `autonomy.local.p0.json` con el diagnóstico real.
  2. Confirmar sentido físico corregido de `girar_izquierda`/`girar_derecha` tras M7a-FIX y medir `atras` (3 repeticiones a 50/100/200 ms) si se desea habilitar retroceso.
  3. Validar STOP físico bajo movimiento, caducidad de heartbeat (corte Wi-Fi) y ajustar `timeout_s` a `0.30 s` si persiste p95 > 180 ms.
  4. Imprimir `docs/recursos/estaciones_aruco.pdf` al 100%, montar los 3 carteles (IDs 0, 1, 2) y verificar detección con cámara real en la pestaña Automático.
- **Criterio de aceptación:** P0 contenido y documentado; STOP detiene ruedas en movimiento; ArUco 0/1/2 detectados establemente; 0 movimientos involuntarios al arrancar.
- **Riesgo:** alto (si el hardware tiene caída de voltaje con servos+motores, puede reiniciar el ESP32).
- **Estimación:** ~1.5–2 horas físicas.

### Fase C — Calibración física guiada sin autonomía (M19) + perfil visual (M14)
- **Quién:** Operadora en físico usando `tools/asistente_calibracion/asistente.py` (M19) + pestaña Configuración.
- **Objetivo:**
  1. Configurar iluminación fija y fondo uniforme de demostración; verificar `enabled_colors` (`["rojo"]` para MVP o 3 colores) y decidir si `hsv_rangos` calibrado o `robusto` da cajas estables y 0 FP en fondo vacío.
  2. Ejecutar los 4 pasos de M19 en orden: (1) `camera_latency_ms` (Reloj ArUco), (2) `rest_epsilon` (reposo), (3) `x_target`, `size_norm_grip`, `size_norm_far`, `min_crop_px` (agarre), (4) `settle_ms` (asentamiento con pulsos manuales ≤ 100 ms).
  3. Medir `camera_hfov_deg` (procedimiento de `docs/PROCEDIMIENTO_AGARRE_GRIP_ROI_X_OBJETIVO.md`) y `marker_size_norm_far` / `marker_size_norm_deposit` con los carteles ArUco impresos.
  4. Aplicar la configuración con `escribir_config.py` y comprobar en `gate_report` que **0 compuertas de calibración** queden en rojo.
- **Criterio de aceptación:** `autonomy.local.json` con todas las banderas `*_calibrated: true` y `gate_report(mode="propuesta")` limpio (solo bloqueos de inicio de sesión).
- **Estimación:** ~1–1.5 horas físicas.

### Fase D — Captura dirigida (M18), reentrenamiento CNN (Colab v2) y evaluación independiente
- **Quién:** Operadora en físico (captura) + Google Colab (entrenamiento) + Agente (verificación/importación).
- **Objetivo:**
  1. Anotar con M18 al menos 150–200 cajas de la muestra estratificada para medir IoU real del localizador elegido.
  2. Capturar **1–2 sesiones nuevas** (`sesion_14` y `sesion_15`) bajo la luz y montaje definitivos de la demo, cubriendo las 3 formas (en rojo y, si se elige 3 colores, azul/verde a distancias lejos/media/cerca) **+ 40–60 fotos negativas** del fondo real de exposición. **Reservar `sesion_15` intacta como prueba independiente.**
  3. Exportar recortes usando **exactamente** el localizador que correrá en vivo (M14 `exportar_data_recortes_m14.py` si `robusto`, o mismo localizador si `hsv_rangos`).
  4. Entrenar en `training/colab_v2/entrenamiento_v2.ipynb` (M20), calcular temperatura `T*` y elegir umbrales `(confidence, margin, N/M)` **operativos** (jamás `1.0/1.0`) en validación cross-sesión; evaluar **una sola vez** en `sesion_15`.
  5. Importar el modelo con `.keras`, `.h5`, `model.onnx`, `weights.npz`, `metadata.json`, `metricas.json`, `curvas.png` y `matriz.png` a `Datos/models/<version_eval>` y `Datos/models/current`.
- **Criterio de aceptación:** modelo evaluado en `sesion_15` sin fuga, exactitud ≥ 80% en alcance elegido, consenso confirma en vivo ≥ 8/9 intentos con cámara real sin falsas confirmaciones en fondo vacío.
- **Estimación:** ~1 h captura + ~1 h Colab/importación.

### Fase E — Calibración de lógica difusa y pruebas físicas escalonadas por etapa
- **Quién:** Agente (ajuste de parámetros difusos/heurísticos en `autonomy.local.json`) + Operadora en físico.
- **Objetivo:**
  1. Ajustar en `autonomy.local.json` las correcciones de `proximity_terms`, `negligible_fraction`, `overshoot` y `dead_zone` (activada por `camera_hfov_deg` medido) para eliminar los desacoplos detectados en Etapa 2 §4.4.
  2. Probar en modo **`sombra`** (sin movimiento) con cámara real: verificar que `VisionObservationPort` + CNN + Heurística + Difusa proponen decisiones sensatas.
  3. Probar en modo **`propuesta`** (1 pulso por aprobación humana) por etapas:
     - **E1 Alineación:** 5/5 convergencias sin oscilación.
     - **E2 Aproximación:** 5/5 llegadas a `grip_roi`.
     - **E3 Agarre:** validar secuencia base `35° → 75°` y cierre `45°/48°/47°` (+ `grip_squeeze_deg` si hace falta 1–2° de apriete) con cubo, cilindro y prisma.
     - **E4 Transporte y depósito:** avanzar hacia ArUco ID 0/1/2 (con pieza sujeta/deslizada) y liberar a `60°`.
  4. Solo tras pasar E1–E4 en `propuesta`, habilitar `hardware_allowed: true` y ejecutar la campaña de **9 ciclos autónomos completos** grabando video continuo + `autonomia_ciclos.jsonl`.
- **Criterio de aceptación:** cumplir definición de «terminado» de §1.2 (≥ 6/9 ciclos físicos completos, ≥ 2/3 por forma).
- **Estimación:** ~2–3 horas físicas iterativas.

### Fase F — Documentación final, diagramas, presentación, video y ZIP de entrega
- **Quién:** Equipo humano + Agente (redacción técnica asistida y empaquetado con `build_delivery.py`).
- **Objetivo:**
  1. Dibujar esquemáticos eléctricos editables + PNG/PDF (`02_Diagramas_y_Esquematicos/`).
  2. Redactar PDF final respetando literalmente extensión y apartados del Anexo A (Portada, Índice solo temas, Intro 1c, Materiales 2c, Desarrollo 5c, Resultados 2c con datos físicos reales, Mejoras ½–1c, Conclusión **1 único párrafo** ½–1c, Referencias **IEEE**).
  3. Preparar presentación (8–10 diapositivas) y ensayar exposición de todos los integrantes.
  4. Editar/subir video demostrativo real a Google Drive con enlace público verificado en incógnito (`LINK_VIDEO.txt`).
  5. Ejecutar `scripts/build_delivery.py` para generar `RobotInteligente4WD.zip`, comprobar 0 alertas de secretos y probar extracción y ejecución en una carpeta limpia.
- **Criterio de aceptación:** ZIP completo sin archivos `FALTA_*.txt`, 0 secretos, enlace Drive público verificado, ensayo presencial completado.
- **Estimación:** ~4–6 horas de equipo.

---

## 3. Decisiones pendientes que la operadora debe tomar

| # | Decisión | Opciones | Ventajas / Desventajas | Recomendación M21 |
|---|---|---|---|---|
| **D1** | **Alcance de colores para la demo física** | **A)** Solo figuras **rojas** (3 formas: cubo, cilindro, prisma) usando `enabled_colors=["rojo"]`.<br>**B)** Los **3 colores** (9 piezas) con `PerceptionRobusta`. | **A)** Recall rojo 97%, FP negativos cae a 18%, CNN ya logra 88.4% en rojo en `s11`; menor riesgo en demo.<br>**B)** Cumple literalmente «rojo, verde, azul», pero exige capturar azul/verde lejos+media y reentrenar CNN + lidiar con FP en luz fría. | **Opción A (solo rojo) como MVP garantizado primero**, y expandir a **B (3 colores)** en una segunda pasada solo cuando el ciclo rojo ya esté funcionando 6/9. |
| **D2** | **Localizador en vivo (y para reentrenar CNN)** | **A)** `hsv_rangos` calibrado + `enabled_colors=["rojo"]` (3.6 ms).<br>**B)** `PerceptionRobusta` (M14) + `crop_refine` (~14 ms). | **A)** 3.6× más rápido, menos FP en negativos con solo rojo (18.4% vs 48.3%).<br>**B)** Mucho mejor si se usan los 3 colores (85.7% recall vs 48.5%), pero obliga a reentrenar CNN con recortes M14. | **A si se elige solo rojo** (más rápido y menos FP); **B si se eligen los 3 colores** (siempre reentrenando CNN con recortes M14). |
| **D3** | **Método de depósito físico** | **A)** Traslado por chasis hacia 3 carteles ArUco impresos (0, 1, 2) a corta distancia (~40–60 cm).<br>**B)** Depósito por giro de base/chasis corto hacia 3 zonas cercanas si el transporte largo suelta la pieza. | **A)** Ya implementado end-to-end en `HeuristicMachine` + ArUco.<br>**B)** Más confiable mecánicamente si el suelo/garra a altura fija dificulta arrastrar la pieza. | Probar **A** primero en distancia corta (40–60 cm) en Fase E3/E4; caer a **B** solo si la pieza se escapa durante el giro. |
| **D4** | **Manejo de `atras` (retroceso por sobrepaso)** | **A)** Medir `atras` (50/100/200 ms) y regenerar `pulse_table.json`.<br>**B)** Dejar `atras` deshabilitado y documentar la limitación. | **A)** Activa las 3 reglas difusas de sobrepaso (15 min de medición).<br>**B)** Cero esfuerzo extra, pero sin recuperación si el robot se pasa. | **Opción A** (15 minutos de medición física y desbloquea 3 reglas difusas reales). |
| **D5** | **Activación de modo `hardware` en la UI** | **A)** Habilitarlo solo desde `autonomy.local.json` + CLI/botón desbloqueado tras superar compuertas.<br>**B)** Añadir selector `hardware` en `ui/tabs/automatico.py` protegido por `gate_report` + confirmación explícita. | **A)** Mínimo cambio de código.<br>**B)** Más cómodo para operar en la demostración presencial ante la maestra sin editar JSON. | **Opción B** en una fase dedicada **solo después** de superar E1–E4 en modo `propuesta` y con P0 contenido. |

---

## 4. Riesgos que pueden impedir el objetivo y simplificaciones defendibles

| Riesgo | Impacto | Mitigación | Simplificación académicamente defendible (plan B) |
|---|---|---|---|
| **R1. P0 o caída de voltaje al mover ruedas + servos** | Bloquea cualquier prueba física segura | Cargar baterías al 100%, interruptor físico de motores, no accionar servos y ruedas simultáneamente (ya garantizado por interlock del firmware). | Mantener arranque con potencia de motores cortada hasta que ESP32 inicie `setup()`, documentado en el PDF como medida de contención. |
| **R2. Wi-Fi inestable / abortos `sesion_perdida_o_stop`** | Interrumpe ciclos autónomos a mitad | Aplicar M17 Parche #5 para diagnosticar causa; subir `timeout_s` a `0.30 s`; acercar laptop al robot (< 2 m); reducir tráfico/resolución cámara a QVGA si hace falta. | Ejecutar demostración en red local dedicada sin interferencia y con ciclos cortos (distancia inicial 30–50 cm). |
| **R3. La garra a altura fija no sujeta o suelta la pieza al girar** | Falla `RECOGER`/`TRANSPORTAR` | Calibrar `grip_squeeze_deg` (1–3°), usar superficie lisa plana y giros cortos. | Usar **empuje/arrastre controlado** con la garra cerrada alrededor de la pieza en un plano liso (ya contemplado en bitácora §1) y estaciones cercanas (40–50 cm). |
| **R4. CNN con baja exactitud en verde/azul bajo luz del salón** | Clasifica mal y lleva a estación errónea | Capturar `sesion_14/15` en el mismo salón/luz y reentrenar en `colab_v2`. | Demostrar autonomía con las **3 formas en color rojo** (la CNN clasifica forma independientemente del color; se documenta la limitación de iluminación para azul/verde con cifras reales). |
| **R5. Código fuente de ESP32-CAM no recuperado** | Observación menor en rúbrica §2 | Buscar en respaldos locales del equipo; si es el ejemplo oficial `CameraWebServer` de Espressif, incluirlo con atribución y documentación exacta de configuración. | Documentar explícitamente procedencia de firmware de cámara y parámetros observados en el PDF y README. |

---

## 5. Prompts de agentes propuestos para las siguientes fases (no ejecutar aún)

1. **`PROMPT_M22_INTEGRACION_Y_PARCHES.md`**
   - **Alcance:** Fusionar en una nueva rama de integración (desde `feat/fase-09-integracion`) en orden: M16 (limpieza), los 5 parches de M17, M14 (percepción robusta inactiva por defecto), M18 (anotador), M19 (asistente calibración), M20 (umbrales/Colab v2) y M09 (empaquetador), actualizando `entrega/mapa_entrega.json`.
   - **Criterio de aceptación:** 0 conflictos sin resolver, suite `unittest` aprobada **2 veces seguidas** (0 fallos/0 errores), SHA-256 de `Datos` intacto.
2. **`PROMPT_M23_CALIBRACION_DIFUSA_Y_UI_HARDWARE.md`**
   - **Alcance:** Una vez que la operadora entregue `autonomy.local.json` calibrado con M19 (y `camera_hfov_deg` + `marker_size_norm_*` + `atras` en `pulse_table.json`), alinear los parámetros difusos (`proximity_terms`, `negligible_fraction`, `overshoot`, `dead_zone`) con la tabla medida, añadir soporte de temperatura `T*` en `CNNClassifier` (si mejora ECE) y habilitar el modo `hardware` en la UI detrás de `gate_report` + confirmación explícita.
   - **Criterio de aceptación:** simulación E2E con los parámetros reales calibrados pasa sin `sobrepaso` ni `zona_muerta` prematura; pruebas unitarias de compuertas y UI en verde.
3. **`PROMPT_M24_IMPORTACION_Y_VALIDACION_CNN_FINAL.md`**
   - **Alcance:** Tras capturar `sesion_14/15` y entrenar en `colab_v2`, importar el modelo ganador a `Datos/models/<version_eval>` y `current/` con todos los formatos (`.keras`, `.h5`, `.onnx`, `.npz`), verificar paridad ≤ 1e-6, evaluar una sola vez sobre `sesion_15` retenida y generar reporte + matriz de confusión + umbrales operativos (≠ `1.0/1.0`).
   - **Criterio de aceptación:** `verificacion_app.json` y `evaluacion_calibracion_cnn.json` reproducibles con pesos en la misma carpeta, 0 fugas auditadas y confirmación funcional en vivo.
4. **`PROMPT_M25_EMPAQUETADO_Y_DOCUMENTACION_FINAL.md`**
   - **Alcance:** Integrar los aportes del equipo (PDF final, esquemáticos editables + PNG/PDF, presentación, evidencias físicas, `LINK_VIDEO.txt`), ejecutar `scripts/build_delivery.py` y `scripts/audit_publication.py`, y validar la extracción e instalación limpia del ZIP final.
   - **Criterio de aceptación:** `RobotInteligente4WD.zip` válido (`testzip` OK), 0 archivos `FALTA_*.txt`, 0 credenciales/secretos detectados, estructura idéntica al Anexo A.
