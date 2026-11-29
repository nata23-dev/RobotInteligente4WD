# Plan técnico y prompts por módulo (fases 04–09)

Estos documentos provienen de las sesiones de planificación del 27–29/11/2026. Son **planificación**: lo que describen no está implementado salvo que un commit posterior lo demuestre. Orden de lectura:

1. [`PLAN_TECNICO_INTEGRADO_FASES_04_09.md`](PLAN_TECNICO_INTEGRADO_FASES_04_09.md) — plan v2: arquitectura, contratos, sesión/propietario/seguridad, módulos M0–M8, niveles de validación y compuertas físicas.
2. [`PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md`](PLAN_V3_ESTRATEGIA_ROJO_INCREMENTAL.md) — **addenda del 29/11 que prevalece sobre v2** donde se contradicen: primera versión solo con figuras rojas, perfiles de cobertura, CNN en grises, herramienta de revisión de etiquetas y calendario real.

## Prompts por módulo (`prompts/`)

| Módulo | Archivo | Rama | Estado |
|---|---|---|---|
| M0 | `PROMPT_M0_INVENTARIO_DATASET.md` + `PROMPT_M0_ADENDA_PERFILES_ROJO.md` (la adenda prevalece) | `feat/fase-04-inventario-dataset` | pendiente de ejecutar |
| M0b | `PROMPT_M0B_REVISION_ETIQUETAS.md` | `feat/fase-04-revision-etiquetas` | pendiente de ejecutar |
| M1 | `PROMPT_M1_CONTRATOS.md` (sin cambios por v3) | `feat/fase-04-contratos` | pendiente de ejecutar |
| M2–M7a | definidos en el plan v2 §5 (+ cambios v3 §4 y §6); prompt por redactar | — | pendiente |

Notas de lectura de los prompts: están redactados para agentes que trabajan en un worktree aislado y con datos sintéticos. El SHA base actual es `ce1fcaf` (o posterior; verifícalo). Donde un prompt dice "no leas el dataset real", la adenda M0 lo relaja solo para lectura del dataset versionado; las **pruebas siguen siendo sintéticas**. Si un agente ejecuta un módulo, actualiza esta tabla en su informe.

## Reglas de propiedad de archivos

Ver plan v2 §6 con el cambio de v3 §6 (M0b es dueño de `dataset/labels.py`, `dataset/review_tool.py`, `scripts/dataset_review.py`, `ui/dataset_review.py` y de sus pruebas; M6 no edita esos archivos de `ui/**`).
