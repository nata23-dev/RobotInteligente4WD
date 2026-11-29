# ADENDA al PROMPT M0 — Perfiles de cobertura (inicial rojo / final nueve) y dataset versionado

> Pega este texto **a continuación** de `PROMPT_M0_INVENTARIO_DATASET.md` en el mismo agente. **Donde se contradiga con el prompt M0, prevalece esta adenda.** Todo lo no mencionado (solo lectura, funciones prohibidas, respaldo, `verify`, pruebas, Git, informe) sigue vigente. No reconstruyas nada.

## A. Cambios de contexto (sustituyen a los apartados indicados de M0)

1. **Base de código (§1):** rama `feat/fase-03-vision` en el SHA **`ce1fcaf836f690f650fb60d8a81530b00606e323`** (o posterior; repórtalo). Antes de crear el worktree ejecuta `git fetch origin` y `git rev-parse`.
2. **El dataset ya está versionado en Git** (decisión del operador, `docs/consolidacion/POLITICA_PUBLICACION.md`, 29/11/2026). Por tanto:
   - §2.7 de M0 ("`.gitignore` ya ignora el dataset") **ya no es cierto**. No lo des por supuesto.
   - §1 "Privacidad": se **levanta** la prohibición de leer `dataset/images`, `metadata` y `derived` **del worktree** (son archivos versionados, `-text`). Sigue prohibido leer `config.local.json` y cualquier archivo ignorado/privado. Las **pruebas siguen usando solo datos sintéticos temporales**.
   - Puedes ejecutar `inventory` sobre el dataset real del worktree (`--dataset-root <worktree>\dataset`) y adjuntar el informe en `evidencias/fase04_M0/inventario_real/`. Demuestra que no cambió nada con la instantánea antes/después **y** `git status --porcelain` limpio.
   - `backup` mantiene su destino bajo `.tools/backups/` (ignorado). **Nunca** escribas respaldos dentro de directorios versionados. Si el dataset está versionado, el respaldo sigue siendo útil: contiene metadatos y estados no confirmados en Git.
3. **Git en solo lectura:** se permiten únicamente `git rev-parse`, `git ls-files`, `git status --porcelain`, `git check-ignore`, `git diff --quiet`. Añade al informe, por original: `versionado` (sí/no) y `modificado_respecto_a_HEAD` (sí/no). **Original versionado y modificado ⇒ ALERTA CRÍTICA.** Sin Git disponible: omitir con advertencia.
4. **§4.2, viñeta "Referencia a las metas iniciales":** se **sustituye** por la sección B. Se elimina la frase "No definas ni sugieras una cantidad mínima definitiva". Ahora la herramienta compara contra metas **definidas por el usuario** (perfiles) y **no afirma que sean estadísticamente suficientes**.

## B. Perfiles de cobertura (nuevo)

Los perfiles son **datos**: un diccionario por defecto en `dataset/inventory.py` y sobrescribible con `--profile-file ruta.json`. Sin números mágicos dispersos.

```json
{
  "inicial_rojo": {
    "positivos": [["cubo","rojo"],["cilindro","rojo"],["prisma_triangular","rojo"]],
    "meta_por_clase": 50,
    "negativos": {"clase": "no_objetivo", "colores_admitidos": ["rojo","sin_color"],
                  "meta_orientativa": 45, "sesiones_minimas": 3},
    "grupos_independientes_minimos": 3
  },
  "final_nueve": {
    "positivos": "producto cartesiano de formas x colores del proyecto",
    "meta_por_clase": 50,
    "negativos": {"clase": "no_objetivo", "colores_admitidos": ["rojo","verde","azul","sin_color"],
                  "meta_orientativa": 100, "sesiones_minimas": 3},
    "grupos_independientes_minimos": 3
  }
}
```
Subcomando `inventory --profile inicial_rojo|final_nueve|ambos` (por defecto `ambos`). Por **cada perfil** reporta:
- **Matriz de cobertura** clase × (aceptadas / sin revisar / rechazadas / sospechosas) y por sesión.
- **Imágenes efectivas** por clase = conteo tras agrupar duplicados exactos y similares de la misma sesión (ráfagas); muestra ambos números.
- **Nivel de preparación calculado** por clase y global:
  - `C1 captura_incompleta`: falta alguna clase del perfil o < grupos independientes mínimos.
  - `C2 entrenable`: ≥ grupos mínimos por clase (incluida `no_objetivo`), cada clase presente en train/validación/prueba en el **diagnóstico en seco**, y sin sospechosas pendientes ni originales sin revisar en el perfil.
  - `C3 meta_inicial_cumplida`: C2 y `efectivas ≥ meta_por_clase` por clase y negativos con ≥ `sesiones_minimas` sesiones.
  Cada nivel enumera **qué condición falla** (p. ej. "prisma_triangular·rojo: 1 grupo independiente, faltan 2").
- **`fuera_de_perfil`:** cuanto exista en el dataset y no pertenezca al perfil evaluado (p. ej. azul/verde en `inicial_rojo`) se lista aparte, **no cuenta como brecha ni como exceso y jamás se propone eliminarlo**. Etiqueta: "reservado para el perfil final".
- **Confusión forma↔sesión:** para cada forma, número de sesiones y fracción de sus imágenes en la sesión principal; alerta si una forma depende de una sola sesión o si una sesión contiene una sola forma.
- **Plan de captura derivado** (informativo, sin cantidades "definitivas"): por clase y perfil, sesiones faltantes hasta C2 y fotos faltantes hasta la meta.

El diagnóstico en seco sigue sin llamar a `split_sessions` ni escribir nada.

## C. Detección de sospechosas y de iluminación (solo informe, nunca aplica cambios)

1. **`color_discrepante`:** color dominante del candidato (recorte derivado si existe; si no, la región del candidato del sidecar; si no, se omite con "sin dato") por HSV con rangos fijos y documentados (rojo con envoltura de matiz, verde, azul; excluye píxeles de baja saturación/valor) frente al color del manifiesto. Reporta fracción de píxeles por color. No usa perfiles privados. Es una **sugerencia**, no una verdad.
2. **`iluminacion_atipica`:** por imagen, brillo medio fuera de los umbrales provisionales de `dataset_defaults()`; por sesión, mediana de brillo comparada con la mediana global (razón) y diferencia máxima entre sesiones. Tabla por sesión y por forma: brillo (mín/mediana/máx de la media), contraste (desviación), nitidez (mediana de varianza del Laplaciano).
3. **`sesion_unica_para_clase`, `forma_confundida_con_sesion`** (sección B).
4. Exporta **`sospechosas.csv`** (UTF-8 con BOM, separador coma) con columnas exactas: `original,reason,detail,severity,session,shape,color,review_state`. `reason ∈ {color_discrepante, iluminacion_atipica, duplicado_ráfaga, forma_confundida_con_sesion}`. El módulo M0b lo importa: **no cambies este formato sin avisar**.
5. Resumen visual opcional: hojas de contactos PNG por sesión×forma en `evidencias/.../contactos/` (miniaturas ≤ 120 px, 8 columnas) solo si OpenCV lo permite sin dependencias nuevas. Si no, omítelo.

## D. Pruebas adicionales (sintéticas, en `tempfile`)

1. Dataset sintético **solo rojo** con prisma en una sesión: `inicial_rojo` = `C1`, mensaje exacto de grupos faltantes; azul/verde en `fuera_de_perfil` sin contar como brecha.
2. Mismo dataset con 3 sesiones por clase y negativos en 3 sesiones: `C2`; con ≥ meta efectiva: `C3`.
3. Ráfagas duplicadas: `efectivas < crudas`.
4. Cubo azul etiquetado como rojo → `color_discrepante`; verde en carpeta azul idem; recorte ausente → "sin dato".
5. Sesión muy oscura frente a otra clara → `iluminacion_atipica` y diferencia entre sesiones.
6. `--profile-file` sobrescribe metas; JSON inválido → error claro.
7. Git: con repositorio temporal inicializado, original versionado y alterado ⇒ alerta crítica y salida ≠ 0; sin Git ⇒ advertencia.
8. `sospechosas.csv` con encabezado exacto y codificación esperada.
9. Regresión: la suite base y las pruebas previas de M0 siguen verdes.

## E. Criterios de aceptación adicionales

- [ ] Informe por perfil con matriz, efectivas, nivel C1/C2/C3 y condiciones incumplidas.
- [ ] `fuera_de_perfil` informado sin penalizar ni sugerir borrado.
- [ ] `sospechosas.csv` con el formato exacto.
- [ ] Inventario real del worktree adjunto y **contrastado** con estos valores esperados (repórtalo si difiere): cubo·rojo 90, cilindro·rojo 50, prisma_triangular·rojo 50, cubo·azul 59, cubo·verde 1; 250 originales; 2 sesiones; 0 negativos.
- [ ] Demostración de no modificación del dataset real (instantánea y `git status`).

## F. Informe final: añade

Valores reales obtenidos por perfil (matriz y nivel), lista de sospechosas por razón, tabla de iluminación por sesión y cualquier discrepancia con los valores esperados. Distingue: *probado con fixtures sintéticos* vs *ejecutado en lectura sobre el dataset versionado del worktree*.
