# Demostración M0 — DATOS SINTÉTICOS, NO REALES

Dataset generado en un directorio temporal con anomalías deliberadas: PNG
corrupto, huérfano, journal pendiente, ráfaga exacta, cubo azul etiquetado rojo,
prisma en una sola sesión oscura, fixture `fixture_prueba`, config con clave falsa.
El directorio temporal se eliminó al terminar. Nivel: probado con fixtures sintéticos.

## backup (exit 0)

`dataset_inventory.py backup --project-root <temporal>\proyecto_sintetico`

```text
Cierre la aplicación Robot Inteligente antes de respaldar.
Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del dataset.
Raíz del dataset: <temporal>\proyecto_sintetico\dataset  (procedencia: config.local.json)
ADVERTENCIA: 1 archivo(s) de transacción y 0 *.tmp. La aplicación ejecutará recuperación al arrancar: respalde primero y ábrala solo después de decidir.
Pasada A: hash del origen…
Escribiendo dataset_20261130T000252Z.zip.partial…
Releyendo el ZIP y comparando hashes…
Pasada B: hash del origen tras la copia…
Respaldo correcto: <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip
Archivos: 60  SHA-256 del ZIP: 1b65decdfbc789dd2d1f68599c19ec7018474cbc2df7a56eeaa8f7a38fe44956
Manifiesto externo: <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip.manifest.json
El respaldo es PRIVADO: no lo publique ni lo añada a Git.
```

## verify (exit 0)

`dataset_inventory.py verify <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip --against-live --project-root <temporal>\proyecto_sintetico`

```text
Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del dataset.
Raíz del dataset: <temporal>\proyecto_sintetico\dataset  (procedencia: config.local.json)
Respaldo: <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip
Archivos en el manifiesto: 60  (creado 2026-11-30T00:02:52.722168+00:00)
Integridad (CRC y SHA-256): correcta
Contra el dataset vivo: añadidos 0, ausentes 0, modificados 0, solo mtime 0
```

## inventory (exit 0)

`dataset_inventory.py inventory --project-root <temporal>\proyecto_sintetico --output <worktree>\evidencias\fase04_M0\demo_sintetica\inventario --sin-git --contactos`

```text
Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del dataset.
Raíz del dataset: <temporal>\proyecto_sintetico\dataset  (procedencia: config.local.json)
ADVERTENCIA: 1 archivo(s) de transacción y 0 *.tmp. La aplicación ejecutará recuperación al arrancar: respalde primero y ábrala solo después de decidir.
Instantánea inicial (SHA-256 de cada archivo de datos)…
Analizando originales, derivados y metadatos…
Instantánea final para detectar cambios concurrentes…
ADVERTENCIA: Hay 1 journal(s) en metadata/transactions/: transacción pendiente. Las cifras son PROVISIONALES. No se ejecutó recuperación; la aplicación la hará al arrancar: ábrala solo después de respaldar y decidir.
ADVERTENCIA: Consulta Git desactivada (--sin-git).
Informe: <worktree>\evidencias\fase04_M0\demo_sintetica\inventario
Originales reales: 27  por clase: {"cilindro·rojo": 9, "cubo·azul": 1, "cubo·rojo": 12, "no_objetivo·rojo": 1, "prisma_triangular·rojo": 4}
Perfil inicial_rojo: C1 captura_incompleta (provisional)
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
Perfil final_nueve: C1 captura_incompleta (provisional)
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
Sospechosas: 11 {"color_discrepante": 1, "duplicado_ráfaga": 1, "forma_confundida_con_sesion": 5, "iluminacion_atipica": 4}
```

## verify tras alterar un original (exit 1)

`dataset_inventory.py verify <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip --against-live --project-root <temporal>\proyecto_sintetico`

```text
Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del dataset.
Raíz del dataset: <temporal>\proyecto_sintetico\dataset  (procedencia: config.local.json)
ALERTA CRÍTICA: original_modificado images/cilindro/s1/00000000000000000000000000000004.png
Respaldo: <temporal>\proyecto_sintetico\.tools\backups\dataset_20261130T000252Z.zip
Archivos en el manifiesto: 60  (creado 2026-11-30T00:02:52.722168+00:00)
Integridad (CRC y SHA-256): correcta
Contra el dataset vivo: añadidos 0, ausentes 0, modificados 1, solo mtime 0
```

## inventory --compare tras alterar (exit 1)

`dataset_inventory.py inventory --project-root <temporal>\proyecto_sintetico --output <temporal>\cmp --compare <worktree>\evidencias\fase04_M0\demo_sintetica\inventario\instantanea.json --sin-git`

```text
Herramienta de SOLO LECTURA: no escribe, renombra ni recupera nada dentro del dataset.
Raíz del dataset: <temporal>\proyecto_sintetico\dataset  (procedencia: config.local.json)
ADVERTENCIA: 1 archivo(s) de transacción y 0 *.tmp. La aplicación ejecutará recuperación al arrancar: respalde primero y ábrala solo después de decidir.
Instantánea inicial (SHA-256 de cada archivo de datos)…
Analizando originales, derivados y metadatos…
Instantánea final para detectar cambios concurrentes…
ADVERTENCIA: Hay 1 journal(s) en metadata/transactions/: transacción pendiente. Las cifras son PROVISIONALES. No se ejecutó recuperación; la aplicación la hará al arrancar: ábrala solo después de respaldar y decidir.
ADVERTENCIA: Consulta Git desactivada (--sin-git).
ALERTA CRÍTICA: original_modificado images/cilindro/s1/00000000000000000000000000000004.png 
Informe: <temporal>\cmp
Originales reales: 27  por clase: {"cilindro·rojo": 9, "cubo·azul": 1, "cubo·rojo": 12, "no_objetivo·rojo": 1, "prisma_triangular·rojo": 4}
Perfil inicial_rojo: C1 captura_incompleta (provisional)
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
Perfil final_nueve: C1 captura_incompleta (provisional)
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
Sospechosas: 11 {"color_discrepante": 1, "duplicado_ráfaga": 1, "forma_confundida_con_sesion": 5, "iluminacion_atipica": 4}
```
