# Relevo M2e: mejora de la forma de la CNN de forma y color (03/12/2026)

- Rama `feat/fase-09-integracion`, worktree `C:\RobotInteligente4WD_wt\Integracion`.
- Prompt de origen: `C:\Users\barre\Downloads\PROMPT_M2e_MEJORA_FORMA.md`.
- La usuaria lo **recortó** el 03/12: Etapa 2 con ≤ 3 configuraciones, una semilla, parada temprana y ≤ 2,5 h. Después mandó **parar** para escribir este relevo.

## a) Hecho y verificado

| Qué | Dónde | Evidencia |
|---|---|---|
| **Etapa 0**: el estimador del veto de color es configurable; por defecto `lab_seg_kmeans`. `DEFAULT_VETO` (rojo sí, verde no, azul no) sin cambios; `hsv_rangos` = comportamiento histórico. | `ai/color_check.py`, `ai/cnn_provider.py`, `app/autonomy_config.py`, `tests/test_m2e_veto.py` | Commit `b465dc4`. Probado con fixtures: 142 pruebas del área (veto, M2d, color robusto, autonomy_config, proveedor, consenso) OK. lab acierta 609/609 en las fotos positivas fuera de s10; HSV acierta 431/609. |
| Cambio en una prueba existente (declarado): `ProviderColorTest.make()` fija `color_veto_estimator="hsv_rangos"`. Las aserciones no cambian. | `tests/test_m2d_forma_color.py` | Incluido en `b465dc4` |
| Texto de la interfaz honesto: «Lab: rojo (coincide)» o «HSV: …» según el estimador. | `ai/color_check.py` (`ColorCheck.source`) | Incluido en `b465dc4` |
| Instantánea de solo lectura del dataset | `.tools\snapshot_dataset\` (fuera de Git) | Huella `33ce8235…2bb69` (1758 archivos), idéntica al empezar y al terminar cada corrida |
| **Etapa 1 (diagnóstico)** del modelo `models\m2d-20261203-eval-s42-forma-color` | `training/m2e_diag.py`, `evidencias/fase05e/diagnostico.json`, `evidencias/fase05e/galerias/*.png` (las galerías NO van en Git: son recortes del dataset) | Hipótesis H1–H5 en la sección e) |
| **LOSO base** (configuración de M2d, semilla 42, 60 épocas, 10 pliegues: s01–s09 y s11; s10 excluida) | Resultados en `models/_m2e/loso/base-8fd99271c6/s42/` (fuera de Git); log en `models/_m2e/logs/loso_base_s42.log` | Terminado; huella idéntica. Tabla abajo. |
| **Etapa 4**: evaluador de sesión externa. Rechaza las sesiones usadas en entrenamiento o selección, o ya consumidas; con `--permitir-no-externa` rotula el informe «NO ES UNA PRUEBA». | `scripts/evaluar_sesion_externa.py`, `training/m2e_external.py` | Probado con fixtures (`tests/test_m2e_report.py`). Ejecutado en s10 con el modelo M2d: reproduce las cifras de M2d (forma 55/164 = 33,5 %; FC 5/164 = 3,0 %). Queda rotulado «independencia NO verificable» porque ese modelo no declara sus sesiones. |

**LOSO base s42, macro-F1 / exactitud de forma por pliegue (n):**

| Época | s01 (54) | s02 (110) | s03 (30) | s04 (135) | s05 (109) | s06 (21)* | s07 (39) | s08 (26)* | s09 (25)* | s11 (52) |
|---|---|---|---|---|---|---|---|---|---|---|
| 45 | 0,67/0,61 | 0,58/0,58 | 0,72/0,73 | 0,65/0,64 | 0,44/0,56 | 0,54/0,67 | 0,11/0,21 | 0,08/0,12 | –/0,20 | 0,49/0,56 |
| 60 | 0,56/0,54 | 0,55/0,55 | 0,79/0,73 | 0,67/0,68 | 0,52/0,63 | 0,59/0,76 | 0,09/0,15 | 0,22/0,19 | –/0,16 | 0,50/0,62 |

- \* n < 30: pliegue no fiable. s09 solo tiene negativos, así que su macro-F1 no está definido.
- Media aproximada en la época 60 (calculada a mano con valores redondeados): ≈ 0,50 en 9 pliegues y ≈ 0,55 sin s07. La cifra exacta sale de `--etapa resumen`.

## b) A medias

- **Sin commit hasta este relevo**: `training/fc_loso.py`, `training/m2e_report.py`, `training/m2e_final.py`, `training/m2e_diag.py`, `training/m2e_external.py`, `scripts/m2e_forma.py`, `scripts/evaluar_sesion_externa.py`, `tests/test_m2e_loso.py`, `tests/test_m2e_report.py`, `tests/train/test_m2e_train.py`, `.gitignore` (+`models/_m2e/`, `models/current_prev_m2d/`), `evidencias/fase05e/{diagnostico.json,corridas.jsonl}`. Van en el commit `wip(M2e)`.
- **Pruebas ejecutadas por módulo, no la suite completa**:
  - `tests.test_m2e_loso`: 27 OK.
  - `tests.test_m2e_report`: 12 OK (la última vez que se ejecutó entero, antes de añadir `session_lists`).
  - `tests.train.test_m2e_train` (.venv-train): 4 OK.
  - `check_software.py`: lanzado y **parado** sin resultado, así que la línea base 764+ queda sin verificar tras los cambios.
- **Configuraciones recortadas ya registradas sin entrenar** (`fc_loso.RECORTADA`). Todas con parada temprana (paciencia 8 sobre la pérdida de entrenamiento, mínimo 20 épocas, máximo 60):
  - `i_iluminacion_bb` (clave `3250ad8600`): brillo, contraste y gamma más amplios, gradiente de iluminación y balance de blancos 0,80–1,25;
  - `r_rgb3n` (`d695cbf6e5`): RGB de 3 canales con normalización global por recorte;
  - `c_iluminacion_bb_rgb3n` (`f7e961122b`).
  La clave del base no cambia (`8fd99271c6`), así que su almacén sigue siendo válido.
- `training/m2e_report.py` y `m2e_final.py` solo se han probado con fixtures. **Ninguno se ha ejecutado con datos reales.**
- **Procesos en segundo plano: ninguno vivo.** El LOSO base terminó a las 13:52. La cadena de 10 configuraciones y la suite se pararon a mano. Nada sigue al cerrar la sesión.

## c) Falta, en orden (desde `C:\RobotInteligente4WD_wt\Integracion`)

```
set PYT=C:\RobotInteligente4WD\.venv-train\Scripts\python.exe
set PYA=C:\RobotInteligente4WD\.venv\Scripts\python.exe
:: 1. Etapa 2 recortada (≈ 25 min por configuración como máximo; una a una; publicar cada resultado a la usuaria)
%PYT% scripts\m2e_forma.py --etapa loso --config i_iluminacion_bb --semillas 42 > models\_m2e\logs\loso_i_s42.log 2>&1
%PYT% scripts\m2e_forma.py --etapa loso --config r_rgb3n --semillas 42 > models\_m2e\logs\loso_r_s42.log 2>&1
:: (c) solo si procede según (a) y (b); si no, decláralo
%PYT% scripts\m2e_forma.py --etapa loso --config c_iluminacion_bb_rgb3n --semillas 42 > models\_m2e\logs\loso_c_s42.log 2>&1
:: 2. Resumen comparado con el base (una semilla)
%PYA% scripts\m2e_forma.py --etapa resumen --config base i_iluminacion_bb r_rgb3n c_iluminacion_bb_rgb3n --semillas 42
:: 3. Etapa 3: umbrales con las predicciones LOSO fuera de muestra de la configuración elegida
%PYA% scripts\m2e_forma.py --etapa umbrales --config <elegida> --semillas 42
:: 4. Modelo final (copia models\current a models\current_prev_m2d antes de reemplazarlo)
%PYT% scripts\m2e_forma.py --etapa final --config <elegida> --semillas 42
%PYA% scripts\verificar_modelo_forma_color.py
:: 5. Suite completa + TF; las inestables, hasta 3 veces
%PYA% scripts\check_software.py
%PYT% -m unittest tests.train.test_m2e_train tests.train.test_m2d_fase2
```

- Comprueba antes que `m2e_report.loso_summary` y `thresholds_from_oof` acepten una sola semilla (están probados con dos).
- Al exportar `rgb3n`, comprueba que `CNNClassifier.load` acepta `channels="rgb"` con `normalization="per_crop"` sin `color_stream`.
- Después:
  - escribir `docs/CNN_FORMA_COLOR.md` (sección v2) y `evidencias/fase05e/INFORME_M2e.md` con los comandos exactos;
  - hacer un commit final con las rutas explícitas;
  - `git push origin feat/fase-09-integracion`.

## d) Decisiones y restricciones

- **s10 está consumida.** No se usa para elegir nada; solo puede citarse como «prueba ya consumida». La selección se hace con LOSO por sesión sobre s01–s09 y s11.
- Métrica de elección: macro-F1 de forma (media entre pliegues).
  - Una mejora solo es «convincente» si Δ supera la mayor desviación entre pliegues.
  - Sensibilidad declarada de antemano: sin s07 y solo con pliegues de n ≥ 30.
  - Si no hay mejora convincente, se conserva el base.
- **No probado**, y debe declararse así: resolución 96, CLAHE, muestreo equilibrado, regularización, capacidad (± filtros), margen 0,20, `a_rgb3` sin normalizar, aumentos `amplio`, semilla 7 y semillas extra. Están registrados en `fc_loso.CONFIGS`, pero no se han entrenado.
- **Excepción declarada a la regla de M2d «sin aumentos de color»**: el balance de blancos (`ExpConfig.balance_blancos`) toca también lo que ve la cabeza de color.
  - Lo pidió la usuaria.
  - Está acotado a 0,80–1,25 con media 1, y una prueba comprueba que el rojo sigue siendo rojo.
  - Debe vigilarse con la exactitud de color LOSO.
  - `check_no_hue` sigue prohibiendo esa clave dentro de los aumentos.
- La parada temprana solo mira la pérdida de entrenamiento, nunca el pliegue evaluado. Ojo: el base usó 60 épocas fijas.
- Sin cambios en `locate`, `ai/perception.py` ni el perfil HSV del detector. Nada de dataset, `models/`, `.tools/` ni galerías en Git. Nunca `git add .`. Sin force push. Sin integrar en `main`.
- Hay que respaldar `models\current` en `models\current_prev_m2d\` antes de reemplazarlo; `m2e_final.backup_current` nunca pisa esa copia.
- Los cambios en `dataset/metadata/manifest.csv` y `vision_v2.jsonl` ya existían antes de M2e y **no son de este módulo**: no se tocan ni se añaden al commit.

## e) Riesgos y lo que NO puede afirmarse

- **No hay ningún modelo M2e.** `models\current` sigue siendo el de M2d. No hay umbrales nuevos ni mejora demostrada.
- **Diagnóstico** (probado con datos reales, modelo de evaluación M2d s42):
  - **H1**: los 39 recortes de s07 son inválidos (fallo del localizador: tocan el borde, aspecto 0,38, relleno ≈ 0,03).
  - **H2**: cubo y cilindro son ambiguos en vista frontal (en entrenamiento, cilindro→cubo 32/115; AUC de silueta 0,50–0,58).
  - **H3**: la vista y la distancia cambian entre sesiones (s10, consumida: 33,5 %; con recortes ≥ 96 px, 2/47).
  - **H4**: poco ajuste (exactitud en entrenamiento 0,77).
  - **H5**: el color va ligado a la sesión (azul solo en s07; verde en s08 y 4 casos en s11).
- La variación entre pliegues es muy grande (0,09–0,79), así que con una sola semilla una diferencia pequeña entre configuraciones **no es concluyente**.
- El pliegue s07 baja la media por un problema que la CNN no puede resolver (H1). Hace falta corregir el localizador o recapturar s07; queda fuera de M2e.
- Ningún resultado es físico: no hay robot ni vídeo en vivo. La P0 y los pendientes físicos de CLAUDE.md siguen abiertos.
