# Evidencias Fase 10 — Auditoría HSV y estimación robusta de color (M8)

Esta carpeta contiene **únicamente agregados numéricos, tablas, una gráfica de histogramas agregados sin fotos reales y un perfil propuesto sin activar**. No contiene fotos del dataset, miniaturas, hojas de contacto, listas por archivo ni rutas locales privadas (esos artefactos viven localmente en `.tools/auditoria_hsv/<UTC>/`, ignorado por Git).

## Archivos incluidos

| Archivo | Contenido | Nivel de evidencia |
|---|---|---|
| `calibracion_resultados.json` | Métricas completas (precisión, recall, F1, exactitud, intervalos de Wilson 95%, matrices de confusión y pliegues LOSO) de los 13 métodos evaluados en sesiones 1–9 (LOSO), `sesion_10` (prueba) y `sesion_11` (informativa, sin auditar). | Calculado sobre dataset real (solo lectura). Sin validación física. |
| `comparativa_metodos.md` | Tablas resumidas Base vs ablaciones vs combinación final (`lab_seg_kmeans`), matrices de confusión y zona de conflicto verde↔azul. | Calculado sobre dataset real (solo lectura). Sin validación física. |
| `histogramas_tono_hsv.png` | Gráfica agregada (sin fotos) de distribuciones de tono HSV y ángulo de matiz CIELAB en píxeles de figura de sesiones 1–9, con intervalos P5–P95 y brecha verde↔azul. | Calculado sobre dataset real (solo lectura). |
| `perfil_propuesto.json` | Intervalos HSV y prototipos CIELAB derivados exclusivamente de sesiones 1–9 (`active: false`). No activado ni integrado en `calibration/vision_profiles.compartidos.json`. | Derivado de dataset real S1–S9. Pendiente de validación física. |

## Cifras clave y nivel de evidencia

- **Auditoría base (`Original`, fase 1):** 431/609 (70.8%; IC95 [67.0%, 74.2%]) en positivos con recorte; 202 positivos `sin_recorte`; 199 filas sospechosas (139 `color_discrepante`, 60 `iluminacion_atipica`), `read_suspects` con 0 hallazgos. *Evidencia: calculado sobre dataset real.*
- **Validación LOSO sesiones 1–9 (`n = 451`):** `base_original` 63.0% [58.4%, 67.3%] (139 errores) vs `lab_seg_kmeans` 99.8% [98.8%, 100.0%] (0 errores, 1 abstención). *Evidencia: calculado sobre dataset real (nota: `verde` en S1–S9 solo tiene `sesion_08`, por lo que ese pliegue usa el prototipo `prior` sin fuga).*
- **Prueba independiente `sesion_10` (`n = 106`):** `base_original` 98.1% [93.4%, 99.5%] vs `lab_seg_kmeans` 99.1% [94.8%, 99.8%] (0 errores, 1 abstención). *Evidencia: calculado sobre dataset real (prueba reservada, nunca usada para calibrar).*
- **Evaluación informativa `sesion_11` (`n = 52`):** `base_original` 82.7% [70.3%, 90.6%] vs `lab_seg_kmeans` 98.1% [89.9%, 99.7%] (0 errores, 1 abstención). *Evidencia: calculado sobre dataset real (sesión aceptada en lote sin revisión individual; advertencia explícita).*
- **Pruebas automatizadas (`tests/test_color_robusto.py`):** tono circular, máscara cromática, abstención, compatibilidad `color_check`, `read_suspects` y verificación de solo lectura por hash SHA-256. *Evidencia: probado con fixtures sintéticos en directorios temporales.*
- **Desempeño en cámara en vivo / luz de demo / robot físico:** *Pendiente (no medido).*

## Comandos exactos para reproducir

Sustituye `<ruta-dataset>` por la carpeta del dataset local y `<ruta-perfiles>` por el catálogo local `vision_profiles.local.json`:

```powershell
# Auditoría base (Fase 1 -> .tools/auditoria_hsv/<UTC>/)
python scripts/audit_hsv_dataset.py --dataset-root <ruta-dataset> --profiles-file <ruta-perfiles> --profile Original

# Calibración LOSO S1-S9 y evaluación S10/S11 (Fase 2 -> evidencias/fase10_hsv/)
python scripts/calibrar_hsv_dataset.py --dataset-root <ruta-dataset> --profiles-file <ruta-perfiles> --evidence-dir evidencias/fase10_hsv

# Re-auditoría con estimador robusto y comparativo (Fase 2 -> .tools/auditoria_hsv/<UTC>/)
python scripts/audit_hsv_dataset.py --dataset-root <ruta-dataset> --estimator robusto --calibration-json evidencias/fase10_hsv/perfil_propuesto.json --compare-with .tools/auditoria_hsv/<UTC_FASE1>/sospechosas_hsv.csv

# Pruebas unitarias sintéticas de M8 y suite completa
python -m unittest tests.test_color_robusto -v
python -m unittest discover -s tests -q
```

## Cómo probar el perfil propuesto sin alterar el repositorio

El archivo `perfil_propuesto.json` no está activo. Para probarlo localmente con el robot desarmado, copie únicamente el objeto `profile_entry` dentro de su archivo privado `vision_profiles.local.json` bajo la clave `"Calibrado datos S1-S9 (propuesto)"`, ábralo en el Calibrador de colores y verifíquelo con la iluminación real antes de guardar o activar cualquier veto.

Para el análisis técnico completo consulte [`docs/HSV_MEJORES_PRACTICAS.md`](../../docs/HSV_MEJORES_PRACTICAS.md).
