# Robot Inteligente 4WD — contexto para agentes (Claude Code, Codex y otros)

Lee este archivo completo antes de tocar código. Responde y comenta **en español**.

## Qué es el proyecto

Robot móvil Mecanum 4WD (ESP32 + ESP32-CAM, brazo de 2 GDL: garra GPIO21 35–60°, base GPIO18 35–115°) que debe **buscar, detectar, clasificar (CNN), alinearse, aproximarse, recoger, transportar, depositar y verificar** figuras (cubo, cilindro, prisma triangular). Es el proyecto de la materia de Inteligencia Artificial y debe integrar de forma funcional **heurística, procesamiento de imágenes, redes neuronales y lógica difusa** en **una sola aplicación Python**. **Entrega: 2/12/2026** (antes figuraba 30/11). Prioriza una versión funcional, segura, demostrable y justificable sobre mejoras secundarias.

## Estructura de entrega (M24c, 04/12/2026) — léelo antes de abrir rutas

La rama `feat/app-fisica` tiene la estructura oficial de la rúbrica. Las rutas de este
archivo que empiezan por `docs/`, `ai/`, `app/`, `tests/`, `scripts/`… son **relativas a su
carpeta nueva**:

| Antes (raíz) | Ahora |
|---|---|
| `main.py`, `ai/`, `app/`, `control/`, `hardware/`, `ui/`, `tools/`, `training/`, `scripts/`, `tests/`, `calibration/`, `firmware/`, `recursos/`, `dataset/*.py`, `requirements*.txt`, `config.example.json`, `logs/` | `03_Codigos_Fuente/05_Integracion_del_Sistema/` (directorio de trabajo de la app y de las pruebas) |
| `docs/` | `01_Documentacion/docs_tecnicos/` |
| `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md` | `01_Documentacion/` |
| `evidencias/` | `05_Evidencias/` |
| `dataset/{images,derived,metadata}` | `04_Dataset_y_Modelo_Entrenado/dataset/` |
| `models/current` | `04_Dataset_y_Modelo_Entrenado/modelo_en_uso/` (`classifier.model_dir` es relativo a la **raíz del repositorio**) |

Los archivos privados (`config.local.json`, `autonomy.local*.json`, `logs/`) viven junto a
`main.py`. `.venv` sigue en la raíz. Las carpetas `01…04` de `03_Codigos_Fuente` solo tienen
un `LEEME.md` que señala el código real (no se duplica código).

## Dónde está la verdad

1. `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`: bitácora maestra (historia, hardware, decisiones, pruebas). Es una fotografía a su fecha: contrástala con el código y los commits posteriores. No des por implementado lo que solo está planificado.
2. `docs/plan/README.md`: índice del plan vigente (plan v2 + addenda v3) y de los prompts por módulo (M0, M0b, M1…).
3. `docs/*.md` y `docs/consolidacion/`: contratos de API, comunicaciones, calibración, dataset, política de publicación.

## Estado de la estrategia (29/11/2026)

- **Primera versión funcional solo con figuras ROJAS** (cubo, cilindro, prisma). Azul y verde se añaden después ampliando el dataset y reentrenando **con la misma arquitectura**. Su ausencia **no bloquea** CNN, difusa, heurística ni autonomía.
- La CNN es **independiente del color**: clases `cubo`, `cilindro`, `prisma_triangular`, `no_objetivo`; escala de grises como estrategia por defecto; negativos rojos. El color lo detecta HSV; el destino se decide **por forma**, nunca por color.
- Dataset (`dataset/`): hay etiquetas erróneas y problemas de iluminación; se corrigen con una **capa aditiva** (módulo M0b), nunca modificando originales.
- Módulos M0–M8 y sus dependencias: ver `docs/plan/`. Un módulo solo existe cuando está implementado y revisado; el plan **no** es evidencia de implementación.

## Arquitectura (principios inamovibles)

- IA, percepción, decisión, calibración y control de alto nivel: **una única aplicación Python**. El ESP32 principal es controlador de actuadores y supervisor de seguridad; la ESP32-CAM da el video. **No modifiques el firmware** salvo necesidad demostrada; mejora desde Python.
- Lógica pura (percepción fusionada, difusa, heurística) separada de la E/S. Solo el Runner (M5) hace E/S y solo mediante un `MotionPort` restringido (sin armar, verificar ni liberar).
- **Un solo despachador y un solo contador de secuencias** (`control/command_dispatcher.py`). STOP no pasa por la cola.
- Ciclo de control: Observar → Decidir → **un pulso** → Detener → imagen nueva válida → Corregir. Heurística = etapa; **difusa Mamdani + centroide** = dirección y duración continua; CNN = forma; visión = variables visuales.
- Motores **sin PWM de velocidad**: -1/0/+1 son estados de dirección. El control fino es la duración del pulso. **No extrapoles** distancias sin calibración física.
- Sin dependencias nuevas en la aplicación (stdlib, NumPy, OpenCV). TensorFlow/Keras solo en `.venv-train`.

## Seguridad (prioridad sobre el funcionamiento autónomo)

Respeta STOP global, desarmado, heartbeat, watchdog, caducidad de sesiones, límites de movimiento y de servos, interlocks, recuperación segura de comunicaciones, frescura de imágenes/estados y cancelación de órdenes. Nunca rearmes automáticamente tras una desconexión; nunca reenvíes una orden de movimiento fallida; una orden aceptada **no** prueba movimiento; un ángulo solicitado **no** es una posición medida; cerrar la garra **no** confirma agarre. La rueda que gira al encender (**P0**) está **abierta y sin diagnosticar**. No debilites mecanismos de seguridad ni pruebas para que "pasen".

## Dataset y datos reales

- No elimines, sobrescribas ni modifiques originales. Conserva etiquetas, sesiones, metadatos, historial y relación original↔derivado.
- `dataset/storage.py::recover()` y funciones que llaman `consistent()` **escriben**; no las uses en herramientas de solo lectura.
- División entrenamiento/validación/prueba **por sesión**, sin fugas entre ráfagas, duplicados y derivados. No inventes resultados de entrenamiento ni confianzas sin modelo válido. No mezcles fixtures sintéticos con el dataset real.
- Las pruebas usan datos **sintéticos en directorios temporales**; nunca escribas sobre el dataset del repositorio.
- Política de publicación vigente: `docs/consolidacion/POLITICA_PUBLICACION.md`. **Nunca** publiques credenciales ni `config.local.json`, `vision_profiles.local.json`, `ui.local.json`, `autonomy.local.json`, `.venv*`, `.tools/`.

## Forma de trabajo

- **Ramas y worktrees:** una rama y un worktree por módulo (`C:\RobotInteligente4WD_wt\<M#>`); nunca dos agentes en el mismo árbol. Base desde el 29/11: **`feat/fase-04-base`** (contiene M0, M0b, M1, M3, M4, M5 y M6 desde el 30/11; `feat/fase-03-vision` es la rama histórica). **No integres en `main` sin aprobación del usuario.** Sin force push. Un commit por módulo/corrección, mensaje en español.
- **Un dueño por archivo** (tabla en `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` §6, con los cambios de v3). No edites archivos de otro módulo; si es imprescindible, decláralo en el informe.
- **Pruebas:** `unittest` en `tests/`; intérprete del proyecto `C:\RobotInteligente4WD\.venv\Scripts\python.exe` (sin `pip install`); suite completa con `scripts/check_software.py`. Línea base: 190/190 en `feat/fase-03-vision`; 447 en `feat/fase-04-base` con M0, M0b y M1; **764 en `feat/fase-04-base` desde f6d8a0f** (M0, M0b, M1, M3, M4, M5 y M6 integrados; verifícala antes de editar). No elimines ni debilites pruebas existentes.
- **Cada módulo** entrega: código modular, comentarios útiles en español, manejo de errores, pruebas, documentación `docs/<módulo>.md`, evidencias y un informe final con niveles de evidencia.
- **Niveles de evidencia (distínguelos siempre):** implementado · revisado por código · probado en simulación · probado con fixtures · probado físicamente · validado definitivamente · pendiente. No afirmes haber ejecutado algo que no ejecutaste.
- **Interfaz:** una sola aplicación; estilo claro, profesional y limpio (`ui/theme.py`); la cámara es lo principal en Automático; lo avanzado va en Configuración/Diagnóstico. No inventes información para embellecer.
- Si una instrucción te parece técnicamente problemática, dilo y propón alternativa; no asientas automáticamente.

## Cómo empezar una tarea

1. `git status`, `git log -3`, confirma el SHA base y la rama.
2. Lee el prompt del módulo en `docs/plan/prompts/` y `docs/plan/README.md`.
3. Verifica en el código los hechos que el prompt marca como "verificación previa"; reporta discrepancias.
4. Ejecuta la suite **antes** de editar y anota el resultado.
5. Implementa por etapas; prueba; documenta; informe final obligatorio.

## Pendientes físicos del usuario (no los supongas)

P0 (rueda al encender), tabla de pulsos medida, `settle`/latencia de cámara/reposo visual, `x_objetivo`/`grip_roi`/HSV con montaje definitivo, STOP/heartbeat/recuperación Wi-Fi, geometría de agarre y método de depósito/estaciones. Hasta que existan, no hay movimiento autónomo en hardware real.
