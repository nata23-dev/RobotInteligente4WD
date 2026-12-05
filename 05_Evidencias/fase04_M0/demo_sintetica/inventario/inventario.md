# Inventario del dataset (solo lectura)

> Inventario de solo lectura de datos reales; no es una división ni una validación de entrenamiento.

- Fecha UTC: 2026-11-30T00:02:53.733588+00:00
- Herramienta: dataset_inventory 1.0.0 (schema 1)
- Raíz: `<project-root>/dataset` (procedencia: config.local.json)
- Consistencia transaccional: incierta (transacción pendiente)

## Advertencias

- Hay 1 journal(s) en metadata/transactions/: transacción pendiente. Las cifras son PROVISIONALES. No se ejecutó recuperación; la aplicación la hará al arrancar: ábrala solo después de respaldar y decidir.
- Consulta Git desactivada (--sin-git).

## Conteos

Originales reales presentes: **27**; recortes del candidato: 27; derivados normalizados: 0 (+0 recortes); negativos: 1.

| clase | s1 | s2 | s3 | total |
|---|---|---|---|---|
| cilindro·rojo | 3 | 3 | 3 | 9 |
| cubo·azul | 1 | 0 | 0 | 1 |
| cubo·rojo | 5 | 3 | 4 | 12 |
| no_objetivo·rojo | 1 | 0 | 0 | 1 |
| prisma_triangular·rojo | 0 | 4 | 0 | 4 |

Revisión: sin_revisar=9, aceptada=18, rechazada=0, estado_invalido=0

Negativos por tipo: {'candidato_coloreado': 1}; por color: {'rojo': 1}

## Coherencia disco ↔ metadatos

- Filas del manifiesto sin archivo: 0
- Originales huérfanos (sin fila): 1
- Recortes huérfanos: 0; registrados sin archivo: 0
- Normalizados huérfanos: 0
- Ilegibles/corruptos: 1
- Fuentes no reales (excluidas de positivos): {'fixture_prueba': 1}
- Dimensiones discrepantes: 0
- Registros del sidecar sin fila: 0
- Hallazgos en metadatos: 0

## Calidad por clase (mín / mediana / máx)

| clase | n | brillo | contraste | nitidez | candidato (ancho) | resolución ok | brillo ok | nitidez ok |
|---|---|---|---|---|---|---|---|---|
| cilindro·rojo | 9 | 118 / 117.9 / 118 | 14 / 14.0 / 14 | 2611 / 2631.1 / 2669 | 78 / 78.0 / 78 | 9 | 9 | 9 |
| cubo·azul | 1 | 117 / 116.8 / 117 | 17 / 16.9 / 17 | 2629 / 2629.4 / 2629 | 78 / 78.0 / 78 | 1 | 1 | 1 |
| cubo·rojo | 11 | 117 / 117.9 / 118 | 14 / 14.0 / 17 | 2607 / 2632.0 / 2650 | 78 / 78.0 / 78 | 11 | 11 | 11 |
| no_objetivo·rojo | 1 | 118 / 117.8 / 118 | 14 / 14.0 / 14 | 2624 / 2623.8 / 2624 | 78 / 78.0 / 78 | 1 | 1 | 1 |
| prisma_triangular·rojo | 4 | 29 / 28.9 / 29 | 19 / 19.0 / 19 | 2654 / 2660.2 / 2673 | 78 / 78.0 / 78 | 4 | 0 | 4 |

## Iluminación por sesión

Mediana global de brillo: 117.861; diferencia máxima entre medianas de sesión: 0.014.

| sesión | n | brillo | razón vs global | contraste (med.) | nitidez (med.) | atípica |
|---|---|---|---|---|---|---|
| s1 | 9 | 117 / 117.9 / 118 | 1.0 | 13.996 | 2631.967 | no |
| s2 | 10 | 29 / 117.9 / 118 | 1.0 | 14.012 | 2642.812 | no |
| s3 | 7 | 117 / 117.9 / 118 | 1.0 | 14.0 | 2631.568 | no |

Por forma:

| forma | n | brillo | contraste (med.) | nitidez (med.) |
|---|---|---|---|---|
| cilindro | 9 | 118 / 117.9 / 118 | 13.996 | 2631.072 |
| cubo | 12 | 117 / 117.9 / 118 | 13.999 | 2631.768 |
| no_objetivo | 1 | 118 / 117.8 / 118 | 13.998 | 2623.776 |
| prisma_triangular | 4 | 29 / 28.9 / 29 | 19.0 | 2660.189 |

## Duplicados

- Pares exactos: 1; similares (dHash ≤ 4): 0
- Misma sesión (ráfagas): 1; entre sesiones: 0; grupos de ráfaga: 1

## Diagnóstico en seco de la división (no es la división)

- Sesiones independientes: 3; grupos tras unir duplicados: 3; requisito ≥ 3: cumple
- Formas reales en train/validación/prueba: NO factible (exhaustivo (6 asignaciones))
- split_sessions.json existente: {'existe': False}

## Perfil `inicial_rojo` — nivel **C1 captura_incompleta** (provisional)

> Metas definidas por el usuario como objetivos de captura; no son garantía de suficiencia estadística.

Condiciones incumplidas para C2:

- cubo·rojo: 3 original(es) sin revisar
- cubo·rojo: 2 sospechosa(s) pendiente(s)
- cubo·rojo: 1 original(es) ilegible(s)
- prisma_triangular·rojo: 1 grupo independiente, faltan 2
- prisma_triangular·rojo: sin representación en train, test (diagnóstico en seco)
- prisma_triangular·rojo: 4 original(es) sin revisar
- prisma_triangular·rojo: 4 sospechosa(s) pendiente(s)
- no_objetivo: 1 grupo independiente, faltan 2
- no_objetivo: sin representación en train, validation (diagnóstico en seco)
- no_objetivo: 1 original(es) sin revisar
- no_objetivo: 1 sospechosa(s) pendiente(s)

Condiciones incumplidas para C3:

- cubo·rojo: 9 efectivas aceptadas, faltan 41 para la meta inicial de 50
- cilindro·rojo: 9 efectivas aceptadas, faltan 41 para la meta inicial de 50
- prisma_triangular·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- no_objetivo: 1 sesión(es), faltan 2 para 3

| clase | aceptadas | sin revisar | rechazadas | sospechosas | crudas | efectivas | efectivas aceptadas | sesiones | grupos | nivel |
|---|---|---|---|---|---|---|---|---|---|---|
| cubo·rojo | 9 | 3 | 0 | 2 | 12 | 11 | 9 | 3 | 3 | C1 |
| cilindro·rojo | 9 | 0 | 0 | 0 | 9 | 9 | 9 | 3 | 3 | C2 |
| prisma_triangular·rojo | 0 | 4 | 0 | 4 | 4 | 4 | 0 | 1 | 1 | C1 |
| no_objetivo | 0 | 1 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | C1 |

Fuera de perfil (No cuenta como brecha ni como exceso; jamás se propone eliminarlo.):

- cubo·azul: 1 — reservado para el perfil final

Confusión forma ↔ sesión:

- cubo: 3 sesión(es), fracción en la principal 0.417
- cilindro: 3 sesión(es), fracción en la principal 0.333
- prisma_triangular: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**
- no_objetivo: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**

Plan de captura derivado (informativo):

- cubo·rojo: sesiones hasta C2 0; fotos efectivas aceptadas faltantes 41 (meta 50; sin contar revisión: 39)
- cilindro·rojo: sesiones hasta C2 0; fotos efectivas aceptadas faltantes 41 (meta 50; sin contar revisión: 41)
- prisma_triangular·rojo: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 46)
- no_objetivo: sesiones hasta C2 2; sesiones hasta la meta 2; fotos orientativas faltantes 45 (meta orientativa 45)

## Perfil `final_nueve` — nivel **C1 captura_incompleta** (provisional)

> Metas definidas por el usuario como objetivos de captura; no son garantía de suficiencia estadística.

Condiciones incumplidas para C2:

- cubo·rojo: 3 original(es) sin revisar
- cubo·rojo: 2 sospechosa(s) pendiente(s)
- cubo·rojo: 1 original(es) ilegible(s)
- cubo·verde: clase ausente (0 grupos independientes, faltan 3)
- cubo·verde: sin representación en train, validation, test (diagnóstico en seco)
- cubo·azul: 1 grupo independiente, faltan 2
- cubo·azul: sin representación en train, validation (diagnóstico en seco)
- cubo·azul: 1 original(es) sin revisar
- cilindro·verde: clase ausente (0 grupos independientes, faltan 3)
- cilindro·verde: sin representación en train, validation, test (diagnóstico en seco)
- cilindro·azul: clase ausente (0 grupos independientes, faltan 3)
- cilindro·azul: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·rojo: 1 grupo independiente, faltan 2
- prisma_triangular·rojo: sin representación en train, test (diagnóstico en seco)
- prisma_triangular·rojo: 4 original(es) sin revisar
- prisma_triangular·rojo: 4 sospechosa(s) pendiente(s)
- prisma_triangular·verde: clase ausente (0 grupos independientes, faltan 3)
- prisma_triangular·verde: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·azul: clase ausente (0 grupos independientes, faltan 3)
- prisma_triangular·azul: sin representación en train, validation, test (diagnóstico en seco)
- no_objetivo: 1 grupo independiente, faltan 2
- no_objetivo: sin representación en train, validation (diagnóstico en seco)
- no_objetivo: 1 original(es) sin revisar
- no_objetivo: 1 sospechosa(s) pendiente(s)

Condiciones incumplidas para C3:

- cubo·rojo: 9 efectivas aceptadas, faltan 41 para la meta inicial de 50
- cubo·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cubo·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·rojo: 9 efectivas aceptadas, faltan 41 para la meta inicial de 50
- cilindro·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- no_objetivo: 1 sesión(es), faltan 2 para 3

| clase | aceptadas | sin revisar | rechazadas | sospechosas | crudas | efectivas | efectivas aceptadas | sesiones | grupos | nivel |
|---|---|---|---|---|---|---|---|---|---|---|
| cubo·rojo | 9 | 3 | 0 | 2 | 12 | 11 | 9 | 3 | 3 | C1 |
| cubo·verde | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| cubo·azul | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | C1 |
| cilindro·rojo | 9 | 0 | 0 | 0 | 9 | 9 | 9 | 3 | 3 | C2 |
| cilindro·verde | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| cilindro·azul | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| prisma_triangular·rojo | 0 | 4 | 0 | 4 | 4 | 4 | 0 | 1 | 1 | C1 |
| prisma_triangular·verde | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| prisma_triangular·azul | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| no_objetivo | 0 | 1 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | C1 |

Confusión forma ↔ sesión:

- cubo: 3 sesión(es), fracción en la principal 0.462
- cilindro: 3 sesión(es), fracción en la principal 0.333
- prisma_triangular: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**
- no_objetivo: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**

Plan de captura derivado (informativo):

- cubo·rojo: sesiones hasta C2 0; fotos efectivas aceptadas faltantes 41 (meta 50; sin contar revisión: 39)
- cubo·verde: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- cubo·azul: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 49)
- cilindro·rojo: sesiones hasta C2 0; fotos efectivas aceptadas faltantes 41 (meta 50; sin contar revisión: 41)
- cilindro·verde: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- cilindro·azul: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- prisma_triangular·rojo: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 46)
- prisma_triangular·verde: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- prisma_triangular·azul: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- no_objetivo: sesiones hasta C2 2; sesiones hasta la meta 2; fotos orientativas faltantes 100 (meta orientativa 100)

## Sospechosas (sugerencias; nunca se aplican cambios)

Total filas: 11; originales afectados: 7; por razón: {'color_discrepante': 1, 'duplicado_ráfaga': 1, 'forma_confundida_con_sesion': 5, 'iluminacion_atipica': 4}. Color dominante: {'coincide': 24, 'discrepante': 1, 'sin dato': 2}.

## Git (solo lectura)

- Consulta Git desactivada (--sin-git).

## Integridad

- Archivos en la instantánea: 60; estable durante el inventario: sí

## Alertas

- Sesión s2 con un solo color (rojo)
- Sesión s3 con un solo color (rojo)
- sesion_unica_para_clase: cubo·azul solo en s1
- sesion_unica_para_clase: no_objetivo·rojo solo en s1
- sesion_unica_para_clase: prisma_triangular·rojo solo en s2
- forma_confundida_con_sesion: no_objetivo tiene 100% de sus imágenes en s1 (1 sesión(es))
- forma_confundida_con_sesion: prisma_triangular tiene 100% de sus imágenes en s2 (1 sesión(es))

