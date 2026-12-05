# Procesamiento de imágenes

## ¿Qué es?
Es preparar y analizar cada foto de la cámara para encontrar las figuras. Por ejemplo: separar
todo lo que es «rojo» del fondo y medir dónde quedó la mancha roja.

## ¿Para qué lo usa el robot?
Para saber **dónde está cada figura** (izquierda, centro o derecha), **qué tan cerca** se ve,
de qué color es y dónde están los carteles ArUco de las estaciones.

## ¿Cómo lo hicimos?
1. Enderezamos la imagen: la cámara está girada y la entrega en espejo, así que la rotamos y la volteamos (`flip_horizontal`).
2. Pasamos la foto a **HSV**, una forma de describir el color por tono, intensidad y brillo; así el rojo sigue siendo rojo aunque cambie la luz.
3. Limpiamos la máscara con morfología (quitar puntitos y rellenar huecos) y filtros de tamaño y forma.
4. Un rastreador le pone un número a cada figura para seguirla entre fotos.
5. Detectamos los marcadores **ArUco** (cuadros blanco y negro con un número) para encontrar las estaciones.
6. Hicimos un calibrador para ajustar los colores frente al robot y guardarlos como perfiles.

## ¿Dónde está el código?
Rutas dentro de `../05_Integracion_del_Sistema/`:
- `ai/perception.py`: HSV, morfología, filtros, rastreador y ArUco.
- `ai/transforms.py`: rotación y espejo de la imagen.
- `ai/vision.py` y `ai/percept.py`: toman la foto y entregan lo que se vio a las demás partes.
- `ui/color_calibrator.py`: calibrador de colores (con `ai/profiles.py`, `ai/color_robusto.py` y `ai/color_check.py`).

## Resultados y lo que falta
Funciona con la cámara real y está probado con imágenes de prueba. Falta calibrar el HSV con
el montaje definitivo. El asistente de calibración aún no aplica la rotación ni el espejo de la app.
