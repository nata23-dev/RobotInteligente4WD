# Demostración M0b sobre COPIA temporal del dataset del worktree

Solo lectura y simulación (`apply` sin `--yes`). No se revisaron ni corrigieron etiquetas reales.

## Resumen de la etiqueta efectiva

```text
$ dataset_review.py summary
(código 0)
Originales: 250 · revisadas 0/250
Forma: cilindro 50 · cubo 150 · prisma_triangular 50
Color: azul 59 · rojo 190 · verde 1
Sesión: sesion_01 134 · sesion_02 116
Estado: sin_revisar 250
Fuente: camara_real 250
Aceptadas por forma: cilindro 0/50 · cubo 0/150 · prisma_triangular 0/50
Corregidas: 0 · con marcas: 0
Marcas (no excluyen; solo 'rechazada' excluye): ninguna
Eventos: 0 · desfasados: 0
```

## Cola priorizada desde sospechosas.csv de M0

```text
$ dataset_review.py suspects <entrada_m0>\sospechosas.csv --limit 25
(código 0)
AVISO GLOBAL · forma_confundida_con_sesion: prisma_triangular: 100% de sus imágenes en sesion_02 (1 sesión(es)); riesgo de aprender el fondo/la luz (50 imagenes; aviso global, no se revisa imagen por imagen: requiere sesiones nuevas)
Cola de revisión: 46 originales (de 94 filas)
   1. [alta] par_cubo_cilindro_misma_toma · images/cilindro/sesion_01/d057c20205284e958da05160a45418a2.png (cilindro/rojo, sesion_01) · par con images/cubo/sesion_01/57b05a2874684203a91212b1798bb989.png
   2. [alta] par_cubo_cilindro_misma_toma · images/cubo/sesion_01/57b05a2874684203a91212b1798bb989.png (cubo/rojo, sesion_01) · par con images/cilindro/sesion_01/d057c20205284e958da05160a45418a2.png
   3. [alta] par_cubo_cilindro_misma_toma · images/cilindro/sesion_02/b6e82882de8648a38a317ba8d1221fba.png (cilindro/rojo, sesion_02) · par con images/cubo/sesion_02/46da61fc39504f1d9be1fc0412282c87.png
   4. [alta] par_cubo_cilindro_misma_toma · images/cubo/sesion_02/46da61fc39504f1d9be1fc0412282c87.png (cubo/rojo, sesion_02) · par con images/cilindro/sesion_02/b6e82882de8648a38a317ba8d1221fba.png
   5. [baja] color_discrepante · images/cubo/sesion_01/30b4b75310ec4c7486fc9c26919cc76f.png (cubo/rojo, sesion_01)
   6. [baja] color_discrepante · images/cubo/sesion_01/3b3355962b624ff6ac2c551e48f65c44.png (cubo/rojo, sesion_01)
   7. [baja] color_discrepante · images/cubo/sesion_01/7a3a9f80f6cc4ddda7a804fd7fe89028.png (cubo/rojo, sesion_01)
   8. [baja] color_discrepante · images/cubo/sesion_01/884f0ecb194d4bad81faae225686fd72.png (cubo/rojo, sesion_01)
   9. [baja] color_discrepante · images/cubo/sesion_01/98cfee04f4374c5cb72e6f6cae8e2a51.png (cubo/rojo, sesion_01)
  10. [baja] color_discrepante · images/cubo/sesion_01/db27f9a979484f779ec8dbe94ecc2c69.png (cubo/rojo, sesion_01)
  11. [baja] color_discrepante · images/cubo/sesion_01/fa2dc693ccf848138e4f026402a15f82.png (cubo/rojo, sesion_01)
  12. [baja] color_discrepante · images/prisma_triangular/sesion_02/034fbd8ad966411297f29957669573db.png (prisma_triangular/rojo, sesion_02)
  13. [baja] color_discrepante · images/prisma_triangular/sesion_02/11f76061f6bc4356899e18a8dc605fca.png (prisma_triangular/rojo, sesion_02)
  14. [baja] color_discrepante · images/prisma_triangular/sesion_02/5456f252a5704288b6876cf9fb69a72c.png (prisma_triangular/rojo, sesion_02)
  15. [baja] color_discrepante · images/prisma_triangular/sesion_02/938762b88cb34ec89f470bd027ede329.png (prisma_triangular/rojo, sesion_02)
  16. [baja] color_discrepante · images/prisma_triangular/sesion_02/9882901cb3f84be99db553b1ebc84c36.png (prisma_triangular/rojo, sesion_02)
  17. [baja] color_discrepante · images/prisma_triangular/sesion_02/9b4f249512b74a8ebb377bcf6a48a550.png (prisma_triangular/rojo, sesion_02)
  18. [baja] color_discrepante · images/prisma_triangular/sesion_02/ba66b1afb3d346e3ae95c15eeee20f68.png (prisma_triangular/rojo, sesion_02)
  19. [baja] color_discrepante · images/prisma_triangular/sesion_02/c4d6d89e248646c797fc4da895d51ee2.png (prisma_triangular/rojo, sesion_02)
  20. [baja] duplicado_ráfaga · images/cilindro/sesion_01/117d5f631f63468b8e7fdd1702052ffb.png (cilindro/rojo, sesion_01)
  21. [baja] duplicado_ráfaga · images/cilindro/sesion_01/7324ef22004c4582a08ce488becdf9c2.png (cilindro/rojo, sesion_01)
  22. [baja] duplicado_ráfaga · images/cilindro/sesion_01/c2ec01a9519d4563a25212ffb2c06b3d.png (cilindro/rojo, sesion_01)
  23. [baja] duplicado_ráfaga · images/cilindro/sesion_02/20a8bb3e4a31403b812230a592e1b69d.png (cilindro/rojo, sesion_02)
  24. [baja] duplicado_ráfaga · images/cilindro/sesion_02/637a2751c008402baa6ab4e141ecbb07.png (cilindro/rojo, sesion_02)
  25. [baja] duplicado_ráfaga · images/cilindro/sesion_02/c46d4cfcd68a4a03b911cdffc6feb70b.png (cilindro/rojo, sesion_02)
```

## Plantilla solo con sospechosas

```text
$ dataset_review.py export-template --output <copia_temporal>\plantilla_sospechosas.csv --only-suspects <entrada_m0>\sospechosas.csv
(código 0)
Plantilla con 46 filas: <copia_temporal>\plantilla_sospechosas.csv
Edite new_shape/new_color/negative_kind/flags_set/flags_clear/review/reason y
ejecute: apply <plantilla> (simulación) y luego apply <plantilla> --yes
AVISO GLOBAL · forma_confundida_con_sesion: prisma_triangular: 100% de sus imágenes en sesion_02 (1 sesión(es)); riesgo de aprender el fondo/la luz (50 imagenes; aviso global, no se revisa imagen por imagen: requiere sesiones nuevas)
```

## Simulación de la plantilla sin editar (0 eventos)

```text
$ dataset_review.py apply <copia_temporal>\plantilla_sospechosas.csv
(código 0)
Eventos: 0  · sin cambios: 46
SIMULACIÓN: no se escribió nada. Repita con --yes para aplicar.
```

## Simulación MECÁNICA (marca duplicada_rafaga en los pares; NO es una decisión de etiquetado)

```text
$ dataset_review.py apply <copia_temporal>\plantilla_ejemplo_mecanico.csv --dry-run
(código 0)
Eventos: 4 (flags 4) · sin cambios: 42
  images/cilindro/sesion_01/d057c20205284e958da05160a45418a2.png: marcas +duplicada_rafaga
  images/cubo/sesion_01/57b05a2874684203a91212b1798bb989.png: marcas +duplicada_rafaga
  images/cilindro/sesion_02/b6e82882de8648a38a317ba8d1221fba.png: marcas +duplicada_rafaga
  images/cubo/sesion_02/46da61fc39504f1d9be1fc0412282c87.png: marcas +duplicada_rafaga
SIMULACIÓN: no se escribió nada. Repita con --yes para aplicar.
```

## Historial (vacío: no se aplicó nada)

```text
$ dataset_review.py history
(código 0)
Sin eventos.
```
