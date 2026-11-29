# Consolidación integral — 29/11/2026

## Alcance y estado inicial

Consolidación, respaldo, portabilidad y publicación de materiales. Base `d32efa3be24721df3cd68014c6e320122dd9d2e9`, rama `feat/fase-03-vision`, sincronizada con origen al inicio. `main` se conserva en `4bd6ba6d0953637f84c83e6d47c7f50bb6a5fc43`.

No había modificaciones sin commit, archivos no rastreados visibles por la política anterior, stashes ni worktrees adicionales. La rama local `ui/fase-01-1` apunta a `46e20f8`, ya antecesor de main; su contenido no son avances inéditos, pero se publica también ese nombre histórico para consulta. No se encontraron ramas M0/M1. Las referencias internas de Codex son snapshots de árboles, no ramas de módulos, y se preservaron en el bundle local sin publicarlas como ramas.

Se inspeccionaron archivos ignorados, directorios externos relevantes, ramas/remotos, historial, worktrees y stashes. Se preservan todas las funcionalidades actuales. No se modifica código de aplicación, control, IA, UI, dependencias, instaladores ni firmware de referencia. No se accede al robot, no se cargan sketches, no se entrenan modelos y no se implementan M0/M1 ni módulos futuros.

## Respaldo e integridad

Respaldo nuevo, sin sobrescribir los anteriores: `.tools/consolidacion_2026_11_29/estado_previo.zip`, 538 archivos de trabajo y materiales ignorados importantes, verificado por SHA-256 entrada por entrada; `repositorio_todas_ramas.bundle`, verificado con `git bundle verify`, preserva referencias e historial. Dependencias instaladas, cachés y respaldos redundantes grandes quedan fuera de ese ZIP, conservados en sus ubicaciones originales. Las fuentes externas y prompts tienen respaldos adicionales verificados `fuentes_externas_y_prompts.zip` y `fuentes_adicionales.zip`.

El dataset efectivo está dentro del repositorio, `dataset/`. No aparecieron otros manifiestos/datasets reales en las ubicaciones inspeccionadas. No se ejecutó recuperación de transacciones: el directorio de transacciones estaba vacío, sin archivos pendientes. Los originales y sus metadatos no se reescriben, renombran, giran, reetiquetan ni filtran por calidad.

Inventario: **134 originales PNG, 59 derivados PNG, 134 filas de manifiesto y 134 registros de captura**, todos con fuente `camara_real`. Los datos ocupan **9,181,341 bytes**, sin contar código Python del paquete `dataset`. Distribución humana preservada:

- Cubo: 115; rojo 55, azul 59, verde 1.
- Cilindro: 19; rojo 19.
- Prisma triangular y no_objetivo: 0 registrados.
- Total por color: rojo 74, azul 59, verde 1.
- Sesión: `sesion_01`, 134 originales.

Las posibles etiquetas erróneas de cilindro/cubo y la iluminación deficiente siguen presentes. No se certifica la verdad de las etiquetas. La primera CNN con tres figuras rojas es una estrategia futura, no un conjunto ya completo. No hay revisiones, normalizaciones adicionales o divisiones fuera de los archivos inventariados. Las rutas del manifiesto y enlaces del sidecar son relativos y existen; las 193 imágenes se decodifican. [Inventario completo](inventario_dataset.json).

## Materiales recuperados y compartidos

Se incorporan dataset y metadatos completos, todas las evidencias históricas revisadas, una copia compartible del registro de software, plantillas técnicas completas y perfiles HSV, fuentes y documentación V7, ocho sketches recuperados de Documentos/Arduino/Descargas y ocho prompts distintos de adjuntos anteriores. Se incluye el SVG aportado por el operador y se conserva el PDF ArUco. No se inventan fotografías de montaje, documentos PDF adicionales ni firmware de ESP32-CAM.

Las copias históricas con credenciales se sanean y separan de los originales privados respaldados. [Procedencia y hashes](procedencia_materiales.json). Los materiales aportados y adaptaciones basadas en patrones Robodacta conservan avisos originales; no se presentan como distribución oficial del fabricante ni como prueba de qué binario está instalado. No se incorporaron SDK o paquetes ajenos sin relación con el proyecto. [Clasificación de firmware](../../firmware/README.md).

Configuración efectiva publicada como `calibration/config.compartida.json`: patrones, pines/servos, pulsos, ArUco, cámara, orientación 270°, digitales, HSV, ROI/filtros/seguimiento, timeout 0.30 s y heartbeat 0.25 s. Se adapta únicamente simulación activada, clave API vacía y directorio relativo `dataset`. La configuración privada y sus credenciales permanecen intactas. El catálogo se publica como `vision_profiles.compartidos.json`. No existía `ui.local.json` ni CSV de mediciones físicas: no se fabrican archivos con resultados supuestos.

Las herramientas de desarrollo de `.tools` que aportan continuidad se guardan saneadas en `recursos/herramientas_historicas/`; no son instaladores ni se ejecutan automáticamente. Los entornos, ejecutables de Python, Gitleaks, formateadores y bibliotecas instaladas no se copian al repositorio. Los ZIP originales son redundantes con fuentes extraídas y pueden contener contraseñas, por lo que permanecen privados.

## Documentación pendiente

No se encontraron como archivos `PLAN_TECNICO_INTEGRADO_FASES_04_09.md`, `PROMPT_M0_INVENTARIO_DATASET.md` ni `PROMPT_M1_CONTRATOS.md`. La búsqueda incluyó proyecto, Documentos, Descargas, Escritorio, carpetas de usuario sin dependencias/cachés y C:/Proyectos. Los ocho prompts recuperados no sustituyen esos documentos. Si solo están en conversaciones externas, falta exportarlos desde su fuente original. No se presume acceso al historial privado de Claude ni a conversaciones no aportadas.

## Política y portabilidad

[Política vigente](POLITICA_PUBLICACION.md): materiales académicos revisados publicables; claves, entornos, fuentes originales con secretos, registros activos y respaldos redundantes privados. Se actualizan ambos auditores. La interfaz histórica del clasificador se mantiene por compatibilidad, mientras `audit()` utiliza explícitamente la política colaborativa. Se mantienen todas las comprobaciones de credenciales y las 184 pruebas anteriores intactas.

No se necesita Git LFS: el material nuevo ronda pocos MB, sin archivos individuales próximos a 50/100 MiB. Los límites oficiales se consultaron el 29/11/2026 y quedan enlazados en la política. No se generan punteros ni se asume una cuota de LFS disponible. Para futuros modelos/videos grandes se requiere una revisión específica, sin migrar el historial existente.

`.gitattributes` preserva bytes de dataset, metadatos y evidencias en Windows. El verificador `scripts/verify_materials.py --decode` consulta y compara hashes sin activar recuperación, tocar originales o conectarse a hardware. [Inventario de materiales](inventario_materiales.json). Los enlaces documentales relativos se comprueban desde la nueva estructura. El README pasa a ser guía de instalación; el anterior se conserva en `../historico/README_preconsolidacion_2026_11_29.md`.

## Validación y publicación

La línea base de **184/184 pruebas** se ejecutó antes de cambios. Se añaden seis pruebas de política activa, rutas, hashes y plantillas: la suite final conserva las anteriores. Los resultados comprobados se guardan en `../../evidencias/consolidacion_2026_11_29/`; no se considera validada una etapa futura por estar descrita aquí.

Se ejecutan antes de publicar suite completa, compileall, pip check, arranque de humo simulado, Gitleaks y auditores, comprobación de dataset y de archivos preparados. La aplicación y el firmware de referencia no cambian. Los informes históricos con fallos durante desarrollos anteriores se conservan: sus fechas/contextos no son resultados de esta consolidación.

El commit de consolidación usa `chore: consolidar dataset evidencias y recursos para trabajo colaborativo`, sin reescritura de historial ni force push. Después se verifica el SHA remoto, objetos Git y archivos de una **clonación nueva**, se crea un entorno virtual desde Python 3.12 ya instalado, se instalan de nuevo dependencias, se ejecutan la suite y el arranque simulado y se comparan todos los hashes. Los resultados de esa etapa solo se registran después de ejecutarla; una posible actualización documental posterior no cambia el código probado ni los materiales inventariados. `main` permanece intacta.

El equipo de verificación dispone de Python 3.12 registrado en `.runtime` del proyecto anterior; utilizar ese intérprete como instalación de Python no copia su entorno virtual ni sus paquetes. La prueba crea `.venv` nuevo en el clon e instala ruedas por pip. En otro equipo debe instalarse Python 3.12 x64 con Tcl/Tk y `py`; el repositorio y sus recursos no requieren rutas del usuario anterior.

## Continuidad

Clonar específicamente `feat/fase-03-vision`, ejecutar `INSTALAR.bat`, copiar las dos plantillas compartidas a los nombres locales en una instalación nueva y abrir con `--simulacion`. Las credenciales se introducen localmente por el mecanismo existente. El dataset puede consultarse desde la aplicación o el verificador. No activar hardware ni iniciar entrenamiento para comprobar la portabilidad. [Pasos exactos](../../README.md).


## Resultado comprobado de la clonación limpia

Se publicó el commit `b566ae211517dafc890c5df4a801cdfcc612828b` y la rama histórica `ui/fase-01-1`. Una clonación nueva desde GitHub en `C:/RobotInteligente4WD_Verificacion_20261129` recuperó el SHA esperado y pasó `git fsck --full`. Se ejecutó el instalador conservado, creando un entorno virtual nuevo e instalando dependencias; no se copiaron `.venv` ni credenciales del equipo anterior. Solo se copiaron dentro del clon las plantillas públicas a sus nombres locales de simulación.

En ese clon pasaron **190/190 pruebas en 71.610 s**, compileall, pip check y `INICIAR_APLICACION.bat --smoke-ui`. El verificador antes y después de las pruebas comprobó 449 materiales y todas las imágenes: **134 originales y 59 derivados**, con los mismos hashes y metadatos. El árbol del clon quedó limpio. No se usó LFS ni se accedió al robot físico.

En la primera publicación se incorporaron 450 archivos y se modificaron seis de política/documentación; el árbol publicado tenía 562 archivos, 15,171,679 bytes de contenido rastreado, y el clon ocupó 10,488,952 bytes en `.git`. Estos tamaños excluyen `.venv`, el intérprete Python instalado, logs locales y respaldos. Una actualización documental posterior incorpora este resultado y sus informes sin cambiar el código ni el dataset ya probado; después se comprueba también la descarga de esa actualización.

[Resultado estructurado del clon](../../evidencias/consolidacion_2026_11_29/clon_limpio_verificado.json) y [suite del clon](../../evidencias/consolidacion_2026_11_29/pruebas_clon_190/unittest_summary.json). Los informes de prepublicación conservan sus propios resultados. Se publican estas evidencias después de ejecutarlas, no como resultados supuestos.
