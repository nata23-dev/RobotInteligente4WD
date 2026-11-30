# Inventario del dataset (solo lectura)

> Inventario de solo lectura de datos reales; no es una división ni una validación de entrenamiento.

- Fecha UTC: 2026-11-30T00:02:47.407706+00:00
- Herramienta: dataset_inventory 1.0.0 (schema 1)
- Raíz: `<project-root>/dataset` (procedencia: --dataset-root)
- Consistencia transaccional: sin transacciones pendientes

## Conteos

Originales reales presentes: **250**; recortes del candidato: 161; derivados normalizados: 0 (+0 recortes); negativos: 0.

| clase | sesion_01 | sesion_02 | total |
|---|---|---|---|
| cilindro·rojo | 19 | 31 | 50 |
| cubo·azul | 59 | 0 | 59 |
| cubo·rojo | 55 | 35 | 90 |
| cubo·verde | 1 | 0 | 1 |
| prisma_triangular·rojo | 0 | 50 | 50 |

Revisión: sin_revisar=250, aceptada=0, rechazada=0, estado_invalido=0

## Coherencia disco ↔ metadatos

- Filas del manifiesto sin archivo: 0
- Originales huérfanos (sin fila): 0
- Recortes huérfanos: 0; registrados sin archivo: 0
- Normalizados huérfanos: 0
- Ilegibles/corruptos: 0
- Fuentes no reales (excluidas de positivos): ninguna
- Dimensiones discrepantes: 0
- Registros del sidecar sin fila: 0
- Hallazgos en metadatos: 0

## Calidad por clase (mín / mediana / máx)

| clase | n | brillo | contraste | nitidez | candidato (ancho) | resolución ok | brillo ok | nitidez ok |
|---|---|---|---|---|---|---|---|---|
| cilindro·rojo | 50 | 73 / 83.7 / 152 | 47 / 51.5 / 60 | 43 / 75.2 / 89 | 19 / 55.5 / 96 | 50 | 50 | 48 |
| cubo·azul | 59 | 71 / 96.3 / 168 | 29 / 40.3 / 70 | 19 / 29.0 / 62 | 320 / 320.0 / 320 | 59 | 59 | 2 |
| cubo·rojo | 90 | 56 / 98.2 / 158 | 40 / 51.5 / 85 | 35 / 49.1 / 86 | 15 / 60.0 / 236 | 90 | 90 | 55 |
| cubo·verde | 1 | 148 / 147.9 / 148 | 52 / 51.8 / 52 | 40 / 40.0 / 40 | 66 / 66.0 / 66 | 1 | 1 | 0 |
| prisma_triangular·rojo | 50 | 67 / 79.4 / 82 | 44 / 50.0 / 51 | 63 / 76.1 / 82 | 10 / 30.0 / 85 | 50 | 50 | 50 |

## Iluminación por sesión

Mediana global de brillo: 84.957; diferencia máxima entre medianas de sesión: 20.641.

| sesión | n | brillo | razón vs global | contraste (med.) | nitidez (med.) | atípica |
|---|---|---|---|---|---|---|
| sesion_01 | 134 | 71 / 101.1 / 168 | 1.189 | 44.263 | 38.851 | no |
| sesion_02 | 116 | 56 / 80.4 / 96 | 0.947 | 50.41 | 76.282 | no |

Por forma:

| forma | n | brillo | contraste (med.) | nitidez (med.) |
|---|---|---|---|---|
| cilindro | 50 | 73 / 83.7 / 152 | 51.521 | 75.242 |
| cubo | 150 | 56 / 97.5 / 168 | 45.086 | 40.683 |
| prisma_triangular | 50 | 67 / 79.4 / 82 | 50.03 | 76.103 |

## Duplicados

- Pares exactos: 0; similares (dHash ≤ 4): 4126
- Misma sesión (ráfagas): 4126; entre sesiones: 0; grupos de ráfaga: 26

## Diagnóstico en seco de la división (no es la división)

- Sesiones independientes: 2; grupos tras unir duplicados: 2; requisito ≥ 3: NO cumple
- Formas reales en train/validación/prueba: NO factible (imposible: no hay grupos suficientes para tres conjuntos)
- split_sessions.json existente: {'existe': False}

## Perfil `inicial_rojo` — nivel **C1 captura_incompleta**

> Metas definidas por el usuario como objetivos de captura; no son garantía de suficiencia estadística.

Condiciones incumplidas para C2:

- solo 2 grupo(s) independiente(s) en total; se requieren 3
- cubo·rojo: 2 grupos independientes, falta 1
- cubo·rojo: sin representación en train, validation, test (diagnóstico en seco)
- cubo·rojo: 90 original(es) sin revisar
- cubo·rojo: 12 sospechosa(s) pendiente(s)
- cilindro·rojo: 2 grupos independientes, falta 1
- cilindro·rojo: sin representación en train, validation, test (diagnóstico en seco)
- cilindro·rojo: 50 original(es) sin revisar
- cilindro·rojo: 9 sospechosa(s) pendiente(s)
- prisma_triangular·rojo: 1 grupo independiente, faltan 2
- prisma_triangular·rojo: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·rojo: 50 original(es) sin revisar
- prisma_triangular·rojo: 50 sospechosa(s) pendiente(s)
- no_objetivo: clase ausente (0 grupos independientes, faltan 3)
- no_objetivo: sin representación en train, validation, test (diagnóstico en seco)

Condiciones incumplidas para C3:

- cubo·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- no_objetivo: 0 sesión(es), faltan 3 para 3

| clase | aceptadas | sin revisar | rechazadas | sospechosas | crudas | efectivas | efectivas aceptadas | sesiones | grupos | nivel |
|---|---|---|---|---|---|---|---|---|---|---|
| cubo·rojo | 0 | 90 | 0 | 12 | 90 | 85 | 0 | 2 | 2 | C1 |
| cilindro·rojo | 0 | 50 | 0 | 9 | 50 | 43 | 0 | 2 | 2 | C1 |
| prisma_triangular·rojo | 0 | 50 | 0 | 50 | 50 | 45 | 0 | 1 | 1 | C1 |
| no_objetivo | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |

Fuera de perfil (No cuenta como brecha ni como exceso; jamás se propone eliminarlo.):

- cubo·azul: 59 — reservado para el perfil final
- cubo·verde: 1 — reservado para el perfil final

Confusión forma ↔ sesión:

- cubo: 2 sesión(es), fracción en la principal 0.611
- cilindro: 2 sesión(es), fracción en la principal 0.62
- prisma_triangular: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**
- no_objetivo: 0 sesión(es), fracción en la principal None — **sin imágenes**

Plan de captura derivado (informativo):

- cubo·rojo: sesiones hasta C2 1; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 0)
- cilindro·rojo: sesiones hasta C2 1; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 7)
- prisma_triangular·rojo: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 5)
- no_objetivo: sesiones hasta C2 3; sesiones hasta la meta 3; fotos orientativas faltantes 45 (meta orientativa 45)

## Perfil `final_nueve` — nivel **C1 captura_incompleta**

> Metas definidas por el usuario como objetivos de captura; no son garantía de suficiencia estadística.

Condiciones incumplidas para C2:

- solo 2 grupo(s) independiente(s) en total; se requieren 3
- cubo·rojo: 2 grupos independientes, falta 1
- cubo·rojo: sin representación en train, validation, test (diagnóstico en seco)
- cubo·rojo: 90 original(es) sin revisar
- cubo·rojo: 12 sospechosa(s) pendiente(s)
- cubo·verde: 1 grupo independiente, faltan 2
- cubo·verde: sin representación en train, validation, test (diagnóstico en seco)
- cubo·verde: 1 original(es) sin revisar
- cubo·azul: 1 grupo independiente, faltan 2
- cubo·azul: sin representación en train, validation, test (diagnóstico en seco)
- cubo·azul: 59 original(es) sin revisar
- cubo·azul: 10 sospechosa(s) pendiente(s)
- cilindro·rojo: 2 grupos independientes, falta 1
- cilindro·rojo: sin representación en train, validation, test (diagnóstico en seco)
- cilindro·rojo: 50 original(es) sin revisar
- cilindro·rojo: 9 sospechosa(s) pendiente(s)
- cilindro·verde: clase ausente (0 grupos independientes, faltan 3)
- cilindro·verde: sin representación en train, validation, test (diagnóstico en seco)
- cilindro·azul: clase ausente (0 grupos independientes, faltan 3)
- cilindro·azul: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·rojo: 1 grupo independiente, faltan 2
- prisma_triangular·rojo: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·rojo: 50 original(es) sin revisar
- prisma_triangular·rojo: 50 sospechosa(s) pendiente(s)
- prisma_triangular·verde: clase ausente (0 grupos independientes, faltan 3)
- prisma_triangular·verde: sin representación en train, validation, test (diagnóstico en seco)
- prisma_triangular·azul: clase ausente (0 grupos independientes, faltan 3)
- prisma_triangular·azul: sin representación en train, validation, test (diagnóstico en seco)
- no_objetivo: clase ausente (0 grupos independientes, faltan 3)
- no_objetivo: sin representación en train, validation, test (diagnóstico en seco)

Condiciones incumplidas para C3:

- cubo·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cubo·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cubo·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- cilindro·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·rojo: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·verde: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- prisma_triangular·azul: 0 efectivas aceptadas, faltan 50 para la meta inicial de 50
- no_objetivo: 0 sesión(es), faltan 3 para 3

| clase | aceptadas | sin revisar | rechazadas | sospechosas | crudas | efectivas | efectivas aceptadas | sesiones | grupos | nivel |
|---|---|---|---|---|---|---|---|---|---|---|
| cubo·rojo | 0 | 90 | 0 | 12 | 90 | 85 | 0 | 2 | 2 | C1 |
| cubo·verde | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | C1 |
| cubo·azul | 0 | 59 | 0 | 10 | 59 | 49 | 0 | 1 | 1 | C1 |
| cilindro·rojo | 0 | 50 | 0 | 9 | 50 | 43 | 0 | 2 | 2 | C1 |
| cilindro·verde | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| cilindro·azul | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| prisma_triangular·rojo | 0 | 50 | 0 | 50 | 50 | 45 | 0 | 1 | 1 | C1 |
| prisma_triangular·verde | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| prisma_triangular·azul | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |
| no_objetivo | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | C1 |

Confusión forma ↔ sesión:

- cubo: 2 sesión(es), fracción en la principal 0.767
- cilindro: 2 sesión(es), fracción en la principal 0.62
- prisma_triangular: 1 sesión(es), fracción en la principal 1.0 — **depende de una sola sesión**
- no_objetivo: 0 sesión(es), fracción en la principal None — **sin imágenes**

Plan de captura derivado (informativo):

- cubo·rojo: sesiones hasta C2 1; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 0)
- cubo·verde: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 49)
- cubo·azul: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 1)
- cilindro·rojo: sesiones hasta C2 1; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 7)
- cilindro·verde: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- cilindro·azul: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- prisma_triangular·rojo: sesiones hasta C2 2; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 5)
- prisma_triangular·verde: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- prisma_triangular·azul: sesiones hasta C2 3; fotos efectivas aceptadas faltantes 50 (meta 50; sin contar revisión: 50)
- no_objetivo: sesiones hasta C2 3; sesiones hasta la meta 3; fotos orientativas faltantes 100 (meta orientativa 100)

## Sospechosas (sugerencias; nunca se aplican cambios)

Total filas: 94; originales afectados: 81; por razón: {'color_discrepante': 15, 'duplicado_ráfaga': 29, 'forma_confundida_con_sesion': 50}. Color dominante: {'coincide': 161, 'sin dato': 89}.

## Git (solo lectura)

- Originales versionados: 250; modificados respecto a HEAD: 0

## Integridad

- Archivos en la instantánea: 415; estable durante el inventario: sí

## Alertas

- Duplicado similar con etiquetas distintas: images/cubo/sesion_01/57b05a2874684203a91212b1798bb989.png ↔ images/cilindro/sesion_01/d057c20205284e958da05160a45418a2.png
- Duplicado similar con etiquetas distintas: images/cubo/sesion_02/46da61fc39504f1d9be1fc0412282c87.png ↔ images/cilindro/sesion_02/b6e82882de8648a38a317ba8d1221fba.png
- El dHash global (≤ 4 bits) marca 4126 pares en la misma sesión: el fondo domina la huella. Para las ráfagas se exige además la misma posición del candidato o captura consecutiva.
- Sesión sesion_02 con un solo color (rojo)
- sesion_unica_para_clase: cubo·azul solo en sesion_01
- sesion_unica_para_clase: cubo·verde solo en sesion_01
- sesion_unica_para_clase: prisma_triangular·rojo solo en sesion_02
- forma_confundida_con_sesion: prisma_triangular tiene 100% de sus imágenes en sesion_02 (1 sesión(es))

