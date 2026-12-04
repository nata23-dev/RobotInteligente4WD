# 03 — Calidad del código, pruebas, análisis de inestabilidad y hallazgos M17

**Agente:** M21 · **Fecha:** 2026-12-04 · **Base auditada:** `origin/feat/fase-09-integracion` @ `355fdd1` · **Intérprete:** `C:\RobotInteligente4WD\.venv\Scripts\python.exe` (sin TensorFlow)

> Niveles de evidencia: **[verificado ejecutando]**, **[verificado leyendo código]**, **[reportado por otro agente sin verificar]**, **[hipótesis]**.

---

## 1. Ejecución de la suite completa en la base (dos pasadas independientes)

Comando ejecutado dos veces consecutivas en `C:\RobotInteligente4WD_wt\RevisionM21`:
`& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest discover -s tests -v`

| Corrida | Evidencia | Ejecutadas | Aprobadas | Omitidas (sin TF) | Fallos | Errores | Duración | Estado |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Base #1** | `evidencias/fase21_revision/suite_base_1.txt` | 1 147 | 1 129 | 18 | 0 | 0 | 430.918 s | **OK** **[verificado ejecutando]** |
| **Base #2** | `evidencias/fase21_revision/suite_base_2.txt` | 1 147 | 1 129 | 18 | 0 | 0 | 406.617 s | **OK** **[verificado ejecutando]** |

- **Repeticiones por fallos intermitentes:** **0 necesarias** (0 fallos y 0 errores en ambas pasadas). Las 18 pruebas omitidas corresponden exclusivamente a `tests/train/*` que requieren TensorFlow (ausente por diseño en `.venv`).
- **Coincidencia con M17:** exactamente el mismo conteo (`1147` ejecutadas, `1129` aprobadas, `18` omitidas) reportado en las dos bases oficiales de `audit/m17` (**[verificado leyendo código]**).

---

## 2. Diagnóstico técnico de `sesion_perdida_o_stop` (inestabilidad en pruebas y aborto en robot real)

Este fallo apareció de forma intermitente en suites bajo carga (M14, M7a) y como aborto en intentos físicos. Tras leer directamente `control/autonomy.py:600-609`, `control/command_dispatcher.py:564-579`, `control/controller.py:95-106`, `control/communication.py` y `firmware/Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino:41,105-109` (**[verificado leyendo código]**):

1. **Mecanismo exacto del aborto:** `AutonomyRunner._check()` llama a `self._session_ok()`; si devuelve `False`, aborta inmediatamente con `sesion_perdida_o_stop` (`control/autonomy.py:609`).
2. **Por qué cae la sesión:** el hilo supervisor `Dispatcher._supervise()` revisa cada 50 ms tres condiciones distintas bajo `Safety.lock` (`control/command_dispatcher.py:566-573`):
   - `not self.worker.is_alive()` (hilo de despacho caído),
   - `now - self.safety.controller_at > controller_lease_s` (**0.65 s** por defecto; renovado por `Controller.tick()` desde el `after(80)` de Tkinter y bloqueado si el Runner no reporta actividad en 1.0 s),
   - `now - self.last_heartbeat > HEARTBEAT_CONFIRMATION_LIMIT_S` (**0.75 s**; con `heartbeat_s = 0.25 s`, el margen efectivo desde el instante nominal es solo **0.50 s**).
3. **Defecto de observabilidad en la base:** las tres causas dispares emiten el **mismo texto genérico** `"Controlador sin señal de salud"` (`L575`), impidiendo saber si el aborto fue un congelamiento del hilo UI/Windows (> 0.65 s bajo carga de CPU en pruebas), un pico de latencia Wi-Fi (> 0.50 s; el operador midió p95 = 312 ms y máx = 453 ms en bitácora §19), o la caída del trabajador.
4. **Solución inmediata:** aplicar el **Parche #5 de M17** (`05_diagnostico_supervisor.diff`), que separa las tres causas en el log sin relajar ningún plazo de seguridad, y evaluar en físico subir `timeout_s` a `0.30 s` (el límite superior ya permitido por `app/config.py:200`).

---

## 3. Auditoría de calidad de código y pruebas (**[verificado ejecutando]** + **[verificado leyendo código]**)

Escaneo AST sobre `ai/`, `app/`, `control/`, `hardware/`, `ui/`, `dataset/`:

- **Acoplamiento con la interfaz:** **0 importaciones de `ui` o `tkinter`** en los módulos de dominio (`ai/`, `app/`, `control/`, `hardware/`, `dataset/`). La separación de capas es excelente.
- **Manejo de errores:** **0 `except:` desnudos** y solo **5 `except Exception: pass`** en todo el código (`ai/cnn_provider.py:187,202`, `app/application.py:892`, `control/autonomy.py:597`, `ui/dataset_review.py:100`), todos ellos guardas defensivas documentadas (p. ej. `control/autonomy.py:597` deja caducar el lease si falla el reporte de actividad).
- **Complejidad / funciones extensas:** **43 funciones ≥ 80 líneas**, destacando:
  - `dataset/inventory.py:1181` (`analyze`, **591 L**), `dataset/tools.py:544` (`_split_blocks`, **432 L**), `ui/tabs/manual.py:28` (`__init__`, **296 L**), `dataset/tools.py:248` (`split_sessions`, **254 L**), `ai/perception.py:172` (`process`, **228 L**), `ai/fuzzy.py:232` (`__call__`, **172 L**), `ui/tabs/automatico.py:122` (`__init__`, **165 L**).
- **Código muerto verificado:** `ai/classifier.py` (28 L), `ai/vision.py::Vision` y `LatestObservation` (L13–29), `hardware/camera_controls.py` (33 L, stub en espera de cámara), `scripts/benchmark_capture_audit.py` (50 L) y `scripts/validate_video_pipeline.py` (147 L). *(M16 ya propone retirar los 3 archivos sin consumidores).*
- **Duplicación parcial:** `scripts/run_simulated_cycle.py` (M6) y `scripts/demo_simulacion.py` (M15) comparten arnés headless sobre `Application(simulation=True)`; `training/colab_*` (M13) vs `training/colab_v2/` (M20) + `scripts/exportar_data_recortes_m14.py` (M14) en ramas no integradas.
- **Números mágicos y coherencia de configuración:**
  - `ai/heuristics.py:122-137` mantiene patrones laterales en sus perfiles por defecto aunque `app/motion_policy.py` los elimina siempre en runtime.
  - `app/autonomy_integration.py:80-100` contiene 4 ajustes críticos (`proximity_terms`, `negligible_fraction=0.05`, `overshoot.min_proximity=0.98`, `camera_hfov_deg=60.0`) que **solo** se aplican en simulación y divergen de los defaults reales.
- **Brechas en pruebas existentes (confirmadas también por M17):**
  - `tests/test_integration_units.py:281` probaba 8 lectores concurrentes sobre una sola foto, sin cubrir la inversión temporal entre fotos distintas (corregido en M17 #3).
  - Ninguna prueba de la base verificaba el encadenamiento inmediato `Verificar → Armar` cuando `Future.set_result` se dispara bajo `capture_gate` (corregido en M17 #2).
  - Las 18 pruebas de `tests/train/*` permanecen omitidas en `.venv` (requieren `.venv-train`).

---

## 4. Verificación e integración de los 5 hallazgos de M17

Se leyeron directamente `origin/audit/m17:docs/AUDITORIA_CODIGO_M17.md` y los 5 archivos `.diff` en `evidencias/fase17_auditoria/parches/` (**[verificado leyendo código]**). **Recomendación: aplicar los 5 parches**, en el orden exacto de menor a mayor superficie de cambio:

| Orden | Parche M17 | Qué corrige (verificado en `.diff`) | ¿Aplicar? | Por qué en este orden |
|---:|---|---|:---:|---|
| **1** | `01_regresion_compuerta_captura.diff` | Añade `CaptureGateTests` en `tests/test_autonomy_runner_session.py` validando que `355fdd1` permite armar cuando el despachador retiene `capture_gate` y bloquea si una captura real lo retiene. | **Sí** | Solo pruebas (riesgo 0); blinda la corrección `355fdd1` contra regresiones futuras. |
| **2** | `05_diagnostico_supervisor.diff` | En `control/command_dispatcher.py:564-579`, distingue en el motivo de STOP y en `log.warning` las 3 causas del supervisor (worker caído / lease vencido / heartbeat sin confirmación). | **Sí** | Impacto mínimo, valor diagnóstico inmediato para depurar `sesion_perdida_o_stop` en el robot real. |
| **3** | `04_cnn_masa_nula.diff` | En `ai/cnn_classifier.py:643-658`, lanza `RuntimeError` explícito antes de dividir entre `probs.sum()` si la masa es ≤ 0 (evita `NaN`/`RuntimeWarning` silencioso). | **Sí** | Cambio defensivo aislado de 6 líneas; el proveedor captura la excepción y omite el fotograma de forma segura. |
| **4** | `03_snapshot_en_orden.diff` | En `app/autonomy_integration.py:317-323`, mueve `self._result()` dentro de `with self._lock:` en `VisionObservationPort.latest_percept()`. | **Sí** | Elimina condición de carrera real donde un lector rezagado podía sobreescribir la caché y alimentar el consenso con un fotograma viejo tras uno nuevo. |
| **5** | `02_future_fuera_del_candado.diff` | En `control/command_dispatcher.py:527-552`, mueve `future.set_result()` / `future.set_exception()` fuera del bloque `finally: self.capture_gate.release()`. | **Sí** | Elimina fallo determinista al encadenar `Verificar → Armar` (un callback ejecutado bajo `capture_gate` veía el candado tomado y rechazaba `arm` como falsa captura). |

---

## 5. Tabla consolidada de defectos (priorizada por severidad)

| ID | Severidad | Defecto | Evidencia | Corrección propuesta |
|---|---|---|---|---|
| **DEF-01** | **Bloquea el objetivo** | `Datos/models/current/metadata.json` fija `thresholds: {confidence: 1.0, margin: 1.0}` y `no_holdout: true`. | **[verificado leyendo código]** `Datos/models/current/metadata.json:38-47` | Reentrenar CNN en Colab v2 con sesión independiente retenida (`sesion_15`) y umbrales operativos calibrados (≠ 1.0). |
| **DEF-02** | **Bloquea el objetivo** | Incidencia **P0** (rueda gira al energizar) sin diagnosticar y 100% de compuertas físicas sin calibrar (`settle`, `camera_latency`, `rest_epsilon`, `grip.*`, `min_crop_px`, `marker_size_norm_*`, `camera_hfov_deg`). | **[verificado leyendo código]** `app/autonomy_config.py`, `CLAUDE.md` | Diagnosticar/contener P0 (`autonomy.local.p0.json`) y ejecutar asistente M19 + medición HFOV y ArUco. |
| **DEF-03** | **Bloquea el objetivo** | Detector HSV base tiene 15.3% recall en verde y 97.0% FP en negativos; activar M14 sin reentrenar CNN cambia 48.6% de las predicciones. | **[reportado por otro agente sin verificar]** M14 `PERCEPCION_ROBUSTA.md` | Integrar M14; elegir localizador definitivo (`hsv_rangos` solo rojo o `robusto` 3 colores) y reentrenar CNN con esos mismos recortes. |
| **DEF-04** | **Bloquea el objetivo** | Entregables obligatorios del Anexo A ausentes (PDF final, esquemáticos editables+PDF, presentación, video Drive, demostración física). | **[verificado ejecutando]** búsqueda de archivos en repo | Ejecutar Fase F del Plan Maestro (`06_PLAN_MAESTRO.md`) tras validar el ciclo físico. |
| **DEF-05** | **Degrada** | `Future.set_result` bajo `capture_gate` (M17 #2) y lectura fuera de `_lock` en `VisionObservationPort` (M17 #3). | **[verificado leyendo código]** `command_dispatcher.py:538`, `autonomy_integration.py:317` | Aplicar parches M17 #2 y #3 en M22. |
| **DEF-06** | **Degrada** | `Dispatcher._supervise()` oculta bajo un mismo mensaje las 3 causas de `sesion_perdida_o_stop` (M17 #5). | **[verificado leyendo código]** `command_dispatcher.py:564-579` | Aplicar parche M17 #5 y revisar `timeout_s` en Wi-Fi real (`0.30 s`). |
| **DEF-07** | **Degrada** | Lógica difusa `calibrated=False`, 11/22 reglas inactivas en automático (`atras` sin medir + laterales prohibidos), perfil `final` solo con `adelante` y divergencia de `proximity_terms`/`negligible_fraction` entre simulación y defaults reales. | **[verificado leyendo código]** `ai/fuzzy_rules.py:96,299`, `app/autonomy_integration.py:80-100` | Medir `atras` en `pulse_table.json` y calibrar `autonomy.local.json` en Fase E / M23. |
| **DEF-08** | **Degrada** | `models/current` carece de `modelo.h5` (que `scripts/build_delivery.py` de M09 exige junto a `.keras`). | **[verificado ejecutando]** `Datos/models/current/` + `docs/ENTREGA.md` | Exportar siempre `.keras` + `.h5` + `.onnx` + `.npz` en el reentrenamiento final (M24). |
| **DEF-09** | **Deuda** | División potencial por 0 en `CNNClassifier` si una cabeza devuelve masa nula (M17 #4). | **[verificado leyendo código]** `ai/cnn_classifier.py:646,654` | Aplicar parche M17 #4 en M22. |
| **DEF-10** | **Deuda** | Código muerto (`ai/classifier.py`, `ai/vision.py::Vision/LatestObservation`, 2 scripts) y funciones muy largas (`inventory.py:analyze` 591 L, `tools.py:_split_blocks` 432 L). | **[verificado ejecutando]** AST scan + M15/M16 | Integrar M16 en M22; no refactorizar funciones grandes hasta después de la entrega académica. |
