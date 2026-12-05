# M24d · Modo «solo agarre»

> Rama `feat/app-fisica` · 04/12/2026. Nivel de evidencia: implementado y probado con
> dobles sintéticos (`tests/test_m24d_solo_agarre.py`). **Sin prueba física todavía.**

## Para qué
Demostración pedida por la maestra: que el robot, solo, **reconozca una figura, se acerque,
cierre la garra y retroceda para comprobar** que la sujetó. Sin estaciones ArUco.

## Qué cambia (solo con `comportamiento.solo_agarre = true`)
- Antes de cerrar ya **no se exige** `marker_size_norm_far/deposit`, el pulso de soltar
  ni el giro de búsqueda de estación. Sí se exigen la geometría de agarre, el ángulo de
  cierre de la forma y el pulso de verificación (`atras` de la tabla medida).
- Tras la verificación visual, si la pieza quedó **sujeta**, el ciclo termina con el
  resultado `agarre_completado` y la garra **cerrada**. No se buscan estaciones.
- Si no quedó sujeta, el comportamiento es el mismo de siempre: reabrir y cerrar, volver
  a acercarse, y descartar tras 3 intentos.

Con `false` (valor por defecto) el ciclo completo no cambia, y la regla «nunca sujetar una
pieza sin poder depositarla» sigue vigente.

## Activarlo
En `autonomy.local.json`: `"comportamiento": {"solo_agarre": true}`. El resto de las claves
de esa sección conservan sus valores por defecto.

## Límites
- La verificación visual es una **estimación**, con umbrales sin calibrar. En «Paso a
  paso» la operadora puede corregirla con las alternativas.
- Al terminar, el robot queda con la pieza en la garra. Se abre desde «Control manual».

## M24d.1 · La base no barre la pieza y el objetivo se reengancha
Problema observado en la prueba física del 04/12: cuando la pieza ya estaba cerca, el robot
volvía a la detección y giraba la base a 35°. El brazo golpeaba la figura, la arrastraba
y el robot la perdía de vista.

- **Base:** en las etapas de búsqueda y reconocimiento, la base **ya no vuelve a 35°**
  si la última pieza perseguida estaba cerca (tamaño ≥ `grip.size_norm_far`). Se queda en
  75°. Con la pieza lejos, o después de descartarla, el comportamiento no cambia.
- **Reenganche:** si el `track_id` del objetivo desaparece (el rastreador cambia el id
  cuando la pieza salta en la imagen), la máquina sigue con la pieza **del mismo color**
  más parecida a la última estimación: |Δex| ≤ 0,6, tamaño entre 0,5 y 2 veces y sin forma
  confirmada distinta. Se registra el evento `reenganche`. Así no vuelve a buscar cada vez.

Pruebas: `ReengancheTest` y `BaseNoBarreLaPiezaTest` en `tests/test_m24d_solo_agarre.py`
(dobles sintéticos). Sin prueba física todavía.
