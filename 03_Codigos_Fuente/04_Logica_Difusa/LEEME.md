# Lógica difusa

## ¿Qué es?
La lógica difusa razona con palabras como «un poco a la izquierda» o «bastante cerca», en vez
de sí o no. Por ejemplo: «si la figura está un poco a la izquierda y lejos, gira poquito».

## ¿Para qué lo usa el robot?
Para decidir **hacia dónde moverse y cuánto tiempo** dura cada pulso de motor. Los motores no
tienen control de velocidad: solo encienden o apagan, así que el control fino es la duración.

## ¿Cómo lo hicimos?
1. Elegimos las entradas: qué tan desviada está la figura del centro (`ex`), qué tan cerca está y si ya nos pasamos.
2. A cada entrada le dimos palabras, por ejemplo «izquierda lejos», «centrado» o «en rango», con curvas que se enciman.
3. Escribimos **22 reglas**: 16 de corrección (girar o moverse de lado), 3 de avance y 3 de retroceso.
4. Usamos el método **Mamdani**: cada regla «se enciende» un poco y se juntan todas.
5. La duración final sale del **centroide**, que es como el punto de equilibrio de la figura que forman las reglas.
6. El resultado siempre se recorta a los límites de seguridad (en automático, máximo 200 ms).

## ¿Dónde está el código?
Rutas dentro de `../05_Integracion_del_Sistema/`:
- `ai/fuzzy_rules.py`: las variables, las palabras y las 22 reglas.
- `ai/fuzzy.py`: el motor que evalúa las reglas y calcula el centroide.
- `scripts/export_fuzzy_curves.py`: dibuja las curvas; un ejemplo está en `02_Diagramas_y_Esquematicos/`.

## Resultados y lo que falta
El controlador pasa sus pruebas con datos simulados. Las curvas son valores de diseño:
**todavía no están calibradas** con mediciones del robot real.
