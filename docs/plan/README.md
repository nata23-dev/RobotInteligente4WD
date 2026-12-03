# Plan técnico y prompts por módulo (fases 04–09)

**Contraste local 03/12/2026:** Integración en `6c044fc` contiene CNN M2,
variantes M2c/M2d, M2e parcial, calibraciones M7a y cambios HSV/giros posteriores.
Las cifras históricas inferiores no son la suite vigente: la auditoría ejecutó
1081 pruebas antes de corregir (1061 aprobadas, 1 fallo, 1 error, 18 omitidas).
Corrección aislada en `fix/auditoria-camara-dataset`; diagnóstico, métricas,
pruebas finales y pendientes físicos en
[`AUDITORIA_CAMARA_DATASET_2026_12_03.md`](../AUDITORIA_CAMARA_DATASET_2026_12_03.md).
No se integró en `main` ni se modificaron datos vivos.

Estos documentos provienen de las sesiones de planificación del 27–29/11/2026. Son **planificación**: lo que describen no está implementado salvo que un commit posterior lo demuestre. Orden de lectura:

1. [`PLAN_TECNICO_INTEGRADO_FASES_04_09.md`](PLAN_TECNICO_INTEGRADO_FASES_04_09.md) — plan v2: arquitectura, contratos, sesión/propietario/seguridad, módulos M0–M8, niveles de validación y compuertas físicas.
2. [`PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md`](PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md) — **addenda del 29/11 que prevalece sobre v2** donde se contradicen: primera versión solo con figuras rojas, perfiles de cobertura, CNN en grises, herramienta de revisión de etiquetas y calendario real.

## Prompts por módulo (`prompts/`)

| Módulo | Archivo | Rama | Estado |
|---|---|---|---|
| M0 | `PROMPT_M0_INVENTARIO_DATASET.md` + `PROMPT_M0_ADENDA_PERFILES_ROJO.md` (la adenda prevalece) | `feat/fase-04-inventario-dataset` | **implementado** (31681fb), revisado por código, fusionado en `feat/fase-04-base`; ejecutado sobre la copia local del usuario |
| M0b | `PROMPT_M0B_REVISION_ETIQUETAS.md` | `feat/fase-04-revision-etiquetas` | **implementado** (afaf651), revisado por código, fusionado en `feat/fase-04-base`; uso real pendiente |
| M1 | `PROMPT_M1_CONTRATOS.md` (sin cambios por v3) | `feat/fase-04-contratos` | **implementado** (ef1a0ad + corrección M1.1 4dffc48), contratos v1 congelados, fusionado en `feat/fase-04-base` |
| M3 | `PROMPT_M3_LOGICA_DIFUSA.md` | `feat/fase-06-difusa` | **implementado** (a608b6d), probado por propiedades y modelo numérico; sin calibrar; fusionado en la rama de integración |
| M4 | `PROMPT_M4_HEURISTICA_PERCEPCION_SIMULACION.md` | `feat/fase-07a-heuristica` | **implementado** (17b0759 + corrección M4.1 79e3164), probado en simulación; fusionado en la rama de integración |
| M5 | `PROMPT_M5_RUNNER_SEGURIDAD.md` | `feat/fase-07b-autonomia` | **implementado** (8d67768), probado con simulador de firmware y dobles; fusionado en la rama de integración |
| M6 | `PROMPT_M6_INTEGRACION.md` | `feat/fase-08a-integracion` | **implementado** (18d2792 + f6d8a0f), probado en simulación; publicado también como `feat/fase-04-base` (suite 764 en verde) |
| M2 | `PROMPT_M2_CNN.md` | `feat/fase-05-cnn`, integrado en `feat/fase-09-integracion` | **implementado** (39b2442, 8fde885); variantes M2c/M2d y modelo de forma/color (9ecf813); M2e parcial (6c044fc). Véanse `docs/CNN.md`, `docs/CNN_FORMA_COLOR.md` y `docs/RELEVO_M2e.md`; video físico no validado por la auditoría |
| M7a | plan v2 §5; registros posteriores en `calibration/` y documentación física | `feat/fase-08b-calibracion-hw`, integrado en Integración | **implementado** (1a6e83a y posteriores, 3c886ec); mediciones físicas reportadas por el operador, sin validación física nueva en esta auditoría |

Notas de lectura de los prompts: están redactados para agentes que trabajan en un worktree aislado y con datos sintéticos. El SHA base actual es `ce1fcaf` (o posterior; verifícalo). Donde un prompt dice "no leas el dataset real", la adenda M0 lo relaja solo para lectura del dataset versionado; las **pruebas siguen siendo sintéticas**. Si un agente ejecuta un módulo, actualiza esta tabla en su informe.

## Reglas de propiedad de archivos

Ver plan v2 §6 con el cambio de v3 §6 (M0b es dueño de `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py` y de sus pruebas; M6 no edita esos archivos de `ui/**`).


## Calendario vigente

**Entrega: miércoles 2/12/2026** (corrige el 30/11 de los documentos v2/v3). Base de pruebas verificada tras fusionar M0, M0b y M1: **447 pruebas en verde** en `feat/fase-04-base` (`ff98dfd`). M3, M4 y M5 son independientes entre sí (se comunican solo por los contratos v1) y pueden ejecutarse en paralelo, cada uno en su worktree.
