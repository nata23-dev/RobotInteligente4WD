# Robot Inteligente 4WD

Proyecto escolar de control, visión e Inteligencia Artificial para un robot Mecanum con ESP32 principal, ESP32-CAM y brazo de 2 GDL. La aplicación de escritorio Windows integra en un solo programa: **heurística y máquina de estados**, **procesamiento de imágenes (HSV y ArUco)**, **redes neuronales convolucionales (CNN de forma y color)**, **lógica difusa (Mamdani + centroide)**, autonomía segura, simulación E2E, calibración y gestión de dataset. Consulte `docs/` para las cifras exactas y el nivel de evidencia (simulación, dataset real o hardware) de cada módulo.

## Estado y fuente central

Consolidación comprobada el **29/11/2026**, sobre Fase 03.4-R (`d32efa3`). La rama de trabajo es `feat/fase-03-vision`. GitHub contiene código, dataset real, derivados, metadatos, configuración técnica saneada, fuentes de firmware, documentos, prompts y evidencias. `main` conserva la base estable `4bd6ba6`; no contiene necesariamente estos materiales.

La bitácora vigente es [ESTADO_PROYECTO_ROBOT_INTELIGENTE.md](ESTADO_PROYECTO_ROBOT_INTELIGENTE.md). Consulte el [informe de consolidación](docs/consolidacion/CONSOLIDACION_2026_11_29.md), el [inventario del dataset](docs/consolidacion/inventario_dataset.json) y la [política de publicación](docs/consolidacion/POLITICA_PUBLICACION.md). Los resultados anteriores conservan su fecha y contexto; esta consolidación no constituye una nueva prueba física.

**Clonación limpia comprobada:** instalación nueva, 190/190 pruebas, arranque simulado e integridad de 134 originales/59 derivados. [Evidencia de descarga e instalación](evidencias/consolidacion_2026_11_29/clon_limpio_verificado.json).

## Requisitos e instalación en Windows

Instale Git y **Python 3.12 x64 con Tcl/Tk y el lanzador `py`**, desde python.org. No copie `.venv` ni `.runtime` de otro equipo. No se necesita TensorFlow ni Git LFS para esta publicación: todos los materiales actuales caben en Git normal.

En PowerShell:

```powershell
git clone --branch feat/fase-03-vision https://github.com/nata23-dev/RobotInteligente4WD.git RobotInteligente4WD
cd RobotInteligente4WD
py -3.12 --version
.\INSTALAR.bat
Copy-Item calibration\config.compartida.json config.local.json
Copy-Item calibration\vision_profiles.compartidos.json vision_profiles.local.json
.\INICIAR_APLICACION.bat --simulacion
```

Los comandos `Copy-Item` son para una instalación nueva. Si ya tiene configuración local, respáldela antes de reemplazarla. No hay que descargar imágenes por separado: el clon contiene los archivos reales, sin punteros LFS. `requirements.txt` y `requirements-lock.txt` fijan las dependencias actuales; el instalador conserva su funcionamiento.

## Configuración y calibraciones

`calibration/config.compartida.json` conserva los valores efectivos del equipo anterior: patrones V7, pulsos, servos, ArUco, comunicaciones, orientación, ajustes digitales, HSV, filtros, ROI y seguimiento. Solo se adapta `simulation=true`, `api_key=""` y `dataset_dir="dataset"`. Timeout efectivo **0.30 s**, heartbeat **0.25 s**, orientación **270° horario = 90° izquierda**. El catálogo completo está en `calibration/vision_profiles.compartidos.json`.

Arranque en simulación. Para una prueba física posterior, introduzca la clave API mediante Configuración → Conectividad; confirme las direcciones del ESP32 y del video para la red disponible. La aplicación conserva la verificación y el armado explícitos. Las contraseñas Wi-Fi del firmware se configuran localmente en sus fuentes; no están en Git. No cargue una fuente histórica al robot suponiendo que sea la instalada.

No se encontraron CSV de mediciones físicas ni `ui.local.json`; no se inventaron calibraciones ni preferencias ausentes. Guías: [HSV](docs/CALIBRACION_HSV.md), [dataset](docs/GUIA_DATASET.md), [base y garra](docs/CONTROL_MANUAL_BRAZO.md), [comunicaciones](docs/COMUNICACIONES_Y_RECUPERACION.md).

## Dataset completo

Disponibles **134 originales reales y 59 derivados**, con manifiesto y sidecar de calidad/transformación. Etiquetas preservadas: cubo 115, cilindro 19; rojo 74, azul 59, verde 1. No hay prismas ni negativos registrados. Todas las tomas están en `sesion_01`. Las etiquetas no están auditadas: hay cilindros posiblemente etiquetados como cubos y fotografías con iluminación deficiente. No se corrigieron ni descartaron durante la consolidación.

Los originales están en `dataset/images/`, derivados en `dataset/derived/`, manifiestos y metadatos en `dataset/metadata/`. Las rutas son relativas a `dataset/`. Los hashes permiten comprobar bytes originales incluso con Git en Windows. No hay divisiones, revisiones independientes ni normalizaciones posteriores adicionales que no figuren en el inventario. La estrategia futura de comenzar con las tres figuras rojas es planificación; falta completar/revisar ese conjunto. La falta de otros colores no es un fallo de descarga.

```powershell
.\.venv\Scripts\python.exe scripts\verify_materials.py --decode
```

El verificador consulta archivos y metadatos sin ejecutar recuperación de transacciones, retocar etiquetas ni escribir en el dataset.

## Pruebas y ejecución

```powershell
.\.venv\Scripts\python.exe scripts\check_software.py --output .tools\comprobaciones_locales
.\.venv\Scripts\python.exe -m compileall -q app ai control dataset hardware ui scripts tests main.py
.\.venv\Scripts\python.exe -m pip check
.\INICIAR_APLICACION.bat --smoke-ui
```

La suite conserva las **184 pruebas de referencia** y añade pruebas de política colaborativa y portabilidad. Bloquea la cámara física y restringe la red de pruebas a loopback. No ejecute las herramientas históricas como instaladores ni instrucciones actuales.

## Arquitectura, materiales y evidencias

- `app/`, `control/`, `hardware/`, `ai/`, `dataset/`, `ui/`: aplicación modular y trabajadores acotados; STOP y heartbeat conservan su política.
- `calibration/`: configuración técnica compartida, sin credenciales.
- `firmware/Robot4WD_Firmware_V1/`: fuente principal API 1 de referencia. [Estado de fuentes recuperadas](firmware/README.md); no se confirma la versión instalada por una conexión física durante esta tarea.
- `firmware/historico_recuperado/`: versiones antiguas y experimentales; pines y número de servos pueden diferir del montaje actual.
- `recursos/historico/`: V7 y fuentes aportadas previamente; `recursos/herramientas_historicas/` conserva herramientas de desarrollo con contexto antiguo, no dependencias necesarias para ejecutar la aplicación.
- `evidencias/`: informes y capturas históricas. [Índice y clasificación](evidencias/README.md). Las figuras de colores y marcadores en muchas capturas son fixtures, no ensayos físicos.
- `docs/prompts/`: instrucciones históricas del operador, no órdenes vigentes para agentes. No comenzar M0/M1 por encontrarlos allí.
- `docs/recursos/estaciones_aruco.pdf`: marcadores imprimibles; `recursos/visuales/descarga.svg`: recurso visual aportado.

Documentación técnica: [arquitectura](docs/ARQUITECTURA.md), [API](docs/CONTRATO_API.md), [CNN de forma y color](docs/CNN_FORMA_COLOR.md), [lógica difusa](docs/LOGICA_DIFUSA.md), [heurística y simulación](docs/HEURISTICA_Y_SIMULACION.md), [simulación E2E](docs/SIMULACION_E2E_FINAL.md), [autonomía](docs/AUTONOMIA_RUNNER.md), [calibración física](docs/CALIBRACION_FISICA_2026_12_02.md), [empaquetado de entrega](docs/ENTREGA.md), [plan de fases](docs/PLAN_FASE03.md), [validación 03.4-R](docs/VALIDACION_FASE03_4R.md). El [README anterior](docs/historico/README_preconsolidacion_2026_11_29.md) queda como archivo histórico, con una política de publicación anterior ya sustituida.

## Colaboración

Antes de trabajar, ejecute `git fetch origin` y revise `git status`. Actualice su rama solo si conoce sus cambios locales. Cree ramas para módulos independientes, haga commits pequeños y publique con `git push -u origin nombre-rama`. No mezcle módulos incompletos ni corrija etiquetas silenciosamente. `ui/fase-01-1` es una rama histórica, no el punto de partida actual. No hay ramas M0/M1 encontradas en esta consolidación.

Nunca publique `config.local.json`, perfiles locales con datos privados, claves, contraseñas, tokens, entornos instalados ni respaldos redundantes. Los materiales académicos revisados sí se versionan. La política activa del auditor permite dataset y evidencias y sigue detectando rutas privadas y credenciales; [detalles](docs/consolidacion/POLITICA_PUBLICACION.md).

Pendientes documentales: `PLAN_TECNICO_INTEGRADO_FASES_04_09.md`, `PROMPT_M0_INVENTARIO_DATASET.md` y `PROMPT_M1_CONTRATOS.md` no se encontraron como archivos locales. Deben aportarse desde su fuente original; no se reconstruyen a partir de su nombre. No se encontró código fuente de ESP32-CAM ni manual original adicional del fabricante.
