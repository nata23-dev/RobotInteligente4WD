# Heurística

## ¿Qué es?
Una heurística es un conjunto de reglas prácticas para decidir rápido. Por ejemplo: «si no veo
ninguna figura, giro 45° y vuelvo a mirar».

## ¿Para qué lo usa el robot?
Para saber **en qué etapa está** y **qué toca hacer ahora**: buscar, reconocer, acercarse,
agarrar, buscar la estación, acercarse a ella y soltar.

## ¿Cómo lo hicimos?
1. Escribimos con la operadora las reglas de un ciclo completo, paso a paso.
2. Las programamos como una «máquina de etapas»: cada etapa revisa lo que ve la cámara y elige una sola acción.
3. Pusimos límites: máximo 3 intentos de agarre, 8 giros de búsqueda y pulsos cortos medidos.
4. Un ayudante del brazo mueve la base a 35° para que la cámara vea y a 75° para agarrar.
5. En «Paso a paso» cada decisión se muestra con su motivo; si la operadora la rechaza, el robot propone otra.
6. Agregamos el modo «solo agarre»: reconoce, se acerca, cierra la garra y comprueba si la sujetó.

## ¿Dónde está el código?
Rutas dentro de `../05_Integracion_del_Sistema/`:
- `ai/comportamiento.py`: la máquina que usa la app física (`BehaviorMachine`), con sus reglas y el modo «solo agarre».
- `control/arm_sequence.py`: mueve la base del brazo antes de cada etapa.
- `ai/heuristics.py`: le prestamos los parámetros y la revisión «¿ya se puede agarrar?» (`grip_ready`). Su máquina antigua, `HeuristicMachine`, es la versión anterior; la app física ya no la usa.

## Resultados y lo que falta
Todas las reglas pasan sus pruebas con datos simulados. En el robot real todavía no
logramos un agarre autónomo completo. Detalle: `01_Documentacion/docs_tecnicos/app_fisica/`.
