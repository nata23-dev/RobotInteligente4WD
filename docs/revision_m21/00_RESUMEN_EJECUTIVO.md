# 00 — Resumen ejecutivo (para la operadora)

**Fecha:** 2026-12-04 · **Revisión:** Agente M21 (diagnóstico y plan maestro; no se modificó el código del robot)

---

## 1. ¿Cómo está el proyecto hoy en realidad?

**La buena noticia:** tienes una base de software muy sólida y ordenada. La aplicación única de Python, la seguridad (STOP, heartbeat, watchdog, sesiones), la simulación completa y los **cuatro temas de la materia** (heurística, procesamiento de imágenes, red neuronal CNN desde cero y lógica difusa Mamdani) **ya están programados** y funcionan juntos en simulación (1 147 pruebas de software aprobadas en la base). Además, ya existen herramientas listas en ramas paralelas para limpiar el código (M16), corregir 5 fallos sutiles (M17), mejorar la cámara (M14), anotar fotos (M18), guiarte paso a paso en la calibración física (M19), entrenar mejor la CNN en Colab (M20) y armar el ZIP final (M09).

**La realidad honesta:** **todavía NO funciona en el robot físico** y **todavía NO están los entregables finales** (documento PDF, diagramas de conexión, presentación y video en Google Drive). Todo lo autónomo que se ha visto hasta hoy ocurrió únicamente en simulación en la computadora, con medidas de ejemplo.

---

## 2. Los 5 problemas más importantes hoy

1. **La CNN instalada (`models/current`) está bloqueada por dentro y no se puede evaluar.**
   Sus umbrales guardados en `metadata.json` son `confidence = 1.0` y `margin = 1.0`: en la práctica, la red **nunca puede confirmar una figura** en vivo. Además, se entrenó usando todas las 13 sesiones juntas (`no_holdout=true`), así que no queda ninguna sesión independiente para medir su acierto real ante la maestra. *(Buena noticia: encontramos los pesos del modelo evaluado de Colab en `Datos/colab/m11b_evaluado/modelo.keras`, que logró 88.4% en rojo en `s11`, pero igual habrá que reentrenar con una sesión nueva reservada).*
2. **La cámara actual (HSV por defecto) falla mucho fuera del rojo ideal.**
   En las 1 834 fotos reales, el detector actual pierde el 85% de las figuras verdes y marca falsos azules en el 97% de los fondos vacíos. M14 ya construyó la solución (`enabled_colors` y detector robusto), pero **todavía no está integrada** en la aplicación principal y, si se activa el detector robusto, **hay que reentrenar la CNN** con los recortes nuevos (si no, el 48.6% de las predicciones cambian).
3. **Faltan todas las mediciones físicas clave y sigue abierto P0.**
   La incidencia **P0** (una rueda gira brevemente al encender el robot) sigue sin diagnosticar y bloquea el movimiento autónomo. También faltan por medir en el robot real: latencia de cámara, reposo visual, asentamiento (`settle`), posición y tamaño de agarre (`x_target`, `grip_roi`, `size_norm_grip`), ángulo de visión (`camera_hfov_deg`), tamaños de los carteles ArUco impresos y la lógica difusa calibrada (`calibrated=false`).
4. **Ramas de trabajo sin integrar y pequeños fallos de concurrencia pendientes.**
   El trabajo valioso de 7 ramas (M09, M14, M16, M17, M18, M19, M20) vive separado y no está unido todavía. En particular, los 5 parches de M17 corrigen bloqueos/carreras reales y añaden el diagnóstico para saber por qué ocurre el aborto `sesion_perdida_o_stop` en el robot real.
5. **Faltan todos los entregables documentales y físicos que exige la rúbrica de la maestra.**
   Aún no existen: el documento final en PDF (11–12 cuartillas exactas con conclusión de un solo párrafo y referencias IEEE), los diagramas esquemáticos de conexión (editables + imagen/PDF), la presentación, el video demostrativo en Google Drive ni la demostración física presencial.

---

## 3. Las 5 decisiones que debes tomar tú

1. **¿Empezamos la demostración física solo con figuras ROJAS o con los 3 colores a la vez?**
   *Recomendación:* **Primero solo ROJO** (cubo, cilindro y prisma rojos) con `enabled_colors=["rojo"]` hasta lograr ciclos físicos completos (6 de 9 intentos). Una vez funcionando, ampliar a verde y azul si da tiempo.
2. **¿Qué detector visual usar en vivo?**
   *Recomendación:* Si eliges solo rojo, usar **`hsv_rangos` calibrado + `enabled_colors=["rojo"]`** (es 3.6× más rápido y da menos falsos positivos en fondos). Si eliges los 3 colores, usar **`PerceptionRobusta` (M14)** y reentrenar la CNN con sus recortes.
3. **¿Cómo depositará físicamente el robot las piezas?**
   *Recomendación:* Probar primero el **traslado corto (40–60 cm) hacia los 3 carteles ArUco impresos** (IDs 0, 1, 2). Si la pieza se escapa de la garra al girar, usar empuje/arrastre controlado sobre suelo liso o estaciones muy cercanas.
4. **¿Medimos el pulso `atras` (retroceso) para activar las 3 reglas difusas de sobrepaso?**
   *Recomendación:* **Sí.** Toma ~15 minutos medir 50/100/200 ms hacia atrás y activa el retroceso real de la lógica difusa.
5. **¿Habilitamos el modo `hardware` directamente en la pestaña Automático de la app?**
   *Recomendación:* **Sí, pero solo después** de resolver P0 y pasar las pruebas paso a paso en modo `propuesta` (un pulso por aprobación tuya).

---

## 4. Tus próximos 3 pasos exactos

1. **Paso 1 (Agente, ~1–2 h, sin robot):** Lanzar el prompt **M22** para integrar en orden limpio las ramas M16 → parches M17 → M14 → M18 → M19 → M20 → M09 y comprobar que todas las pruebas pasen dos veces seguidas.
2. **Paso 2 (Tú con el robot, ~2–3 h):** Resolver/contener **P0** (rueda al encender), imprimir los 3 carteles ArUco (`docs/recursos/estaciones_aruco.pdf`), medir `atras` + confirmar giros, y ejecutar el **asistente de calibración M19** (`tools/asistente_calibracion/asistente.py`) para rellenar automáticamente las calibraciones físicas en `autonomy.local.json`.
3. **Paso 3 (Tú + Colab, ~2 h):** Capturar 2 sesiones nuevas bajo la luz real de exposición (`sesion_14` para entrenar y `sesion_15` **reservada intocable** para evaluar), reentrenar la CNN en **Colab v2 (M20)** con umbrales reales (nunca `1.0/1.0`) y pasar a las pruebas físicas guiadas en modo `propuesta` (alinear → aproximar → agarrar → transportar → depositar).

*Detalle técnico completo en los documentos `01_MAPA_DEL_SISTEMA.md` a `06_PLAN_MAESTRO.md` de esta misma carpeta.*
