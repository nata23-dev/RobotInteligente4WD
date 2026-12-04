# Empaquetado reproducible de entrega (`scripts/build_delivery.py`)

Esta herramienta construye el archivo comprimido `RobotInteligente4WD.zip` exactamente conforme a la rúbrica oficial del curso, de forma reproducible, verificable y en modo estrictamente de solo lectura sobre el código, el dataset y los modelos.

## Principios y garantías

1. **Solo archivos versionados en Git** para el código fuente (`git ls-files` sobre `--code-root`); nunca se empaqueta el directorio de trabajo a ciegas.
2. **Solo lectura** sobre `--dataset-root` y `--modelo-dir` (nunca ejecuta `recover()`, `consistent()` ni modifica originales del dataset).
3. **Dataset efectivo:** usa `dataset.labels.effective_records` y filtra únicamente `source == "camara_real"` y `review_state == "aceptada"`. Si `metadata/split_sessions.json` no existe o no cubre sesiones nuevas, no falla: deja vacía la columna `subconjunto_division` en `etiquetas_efectivas.csv` y lo documenta en `README_DATASET.txt`.
4. **Modelo obligatorio:** exige al menos un archivo `.keras` y un archivo `.h5` en `--modelo-dir`; si faltan, aborta con mensaje claro.
5. **Copias consistentes:** los archivos en `03_Codigos_Fuente/01_Heuristica`..`04_Logica_Difusa` son copias bit-a-bit idénticas (verificadas por SHA-256) de `05_Integracion_del_Sistema`.
6. **Seguridad a prueba de fallos (fail-closed):**
   - Excluye archivos locales/privados (`*.local.*`, `.venv*`, `.runtime`, `.tools`, `logs/`, cachés, modelos exploratorios `*-explo-*`, `*.zip`, `evidencias/fase05e/galerias/`).
   - Comprueba que `config.example.json` tenga `api_key` vacía.
   - Sanea valores no vacíos de SSID/contraseñas/API_KEY en la copia de `firmware/Robot4WD_Firmware_V1/*.ino` dentro del ZIP (sin modificar el repositorio) y añade `LEEME_FIRMWARE.txt`.
   - Escanea todo contenido textual antes de comprimir y nuevamente tras reabrir el ZIP en busca de claves API, cabeceras de autenticación, URLs con credenciales, rutas de usuario (`C:\Users\<nombre>`) y credenciales de firmware, sin imprimir nunca los valores detectados.
7. **Verificación post-empaquetado y determinismo:** comprueba `testzip()`, estructura exacta de la rúbrica, `py_compile` de todos los `.py`, existencia de rutas citadas en `README.txt`, marcas de tiempo fijas (`2026-12-03 00:00:00`) y genera `MANIFEST_ENTREGA.json`, `SHA256SUMS.txt` y un informe externo.

## Uso en la máquina de la operadora

### Con `--data-root` (atajo cuando `dataset/` y `models/current/` viven bajo la misma raíz)

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts\build_delivery.py `
  --code-root C:\RobotInteligente4WD_wt\Integracion `
  --data-root C:\RobotInteligente4WD
```

### Con `--dataset-root` y `--modelo-dir` separados (recomendado si el dataset está en otro worktree)

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts\build_delivery.py `
  --code-root C:\RobotInteligente4WD_wt\Integracion `
  --dataset-root C:\RobotInteligente4WD_wt\Integracion\dataset `
  --modelo-dir C:\RobotInteligente4WD\models\current `
  --extras-dir C:\RobotInteligente4WD_wt\Integracion\entrega\aportes `
  --out C:\RobotInteligente4WD\.tools\entrega\RobotInteligente4WD.zip
```

## Estructura de `--extras-dir` (aportes externos)

Coloque los materiales preparados fuera del código en las siguientes subcarpetas (si falta alguno, el empaquetador no falla: coloca un archivo `FALTA_<ITEM>.txt` y muestra una advertencia roja al final):

- `documentacion/` → PDF final y apéndices (`01_Documentacion/aportes/`)
- `diagramas/` → Diagramas de conexión en formato editable **y** en imagen/PDF (`02_Diagramas_y_Esquematicos/aportes/`)
- `presentacion/` → Presentación final (`06_Presentacion/`)
- `evidencias/` → Fotos, capturas físicas y tablas (`05_Evidencias/evidencias_fisicas_y_aportes/`)
- `LINK_VIDEO.txt` → Enlace al video demostrativo en Google Drive (`05_Evidencias/LINK_VIDEO.txt`)

## Edición del mapa de archivos

El mapa editable reside en `entrega/mapa_entrega.json`. Permite agregar o ajustar patrones glob por carpeta de rúbrica y configurar `evidencias_max_file_bytes` (tope de tamaño por archivo en `05_Evidencias`). Los patrones que no coincidan con archivos del checkout actual emiten advertencia sin detener la construcción.
