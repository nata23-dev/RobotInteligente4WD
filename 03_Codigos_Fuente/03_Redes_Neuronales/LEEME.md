# Redes neuronales (CNN)

## ¿Qué es?
Una red neuronal convolucional (CNN) es un programa que aprende a reconocer imágenes viendo
muchos ejemplos. Le mostramos cientos de fotos de cubos, cilindros y prismas, y aprendió a
distinguir su **forma**.

## ¿Para qué lo usa el robot?
Para saber **qué figura** tiene enfrente: cubo, cilindro, prisma triangular o «no es una
figura». Con esa forma elige su estación. El color lo da el procesamiento de imágenes, no la red.

## ¿Cómo lo hicimos?
1. Tomamos fotos con la cámara del robot en 13 sesiones y las etiquetamos.
2. Recortamos cada figura a 64 × 64 píxeles, con su color y sus bordes.
3. Entrenamos la red en **Google Colab** y elegimos la mejor versión con fotos que no usó para aprender.
4. La exportamos a ONNX para que la app la use sin TensorFlow.
5. El robot no confía en una sola foto: pide que la red coincida en 3 de 5 fotos seguidas.

## ¿Dónde está el código?
Rutas dentro de `../05_Integracion_del_Sistema/`:
- `ai/cnn_classifier.py` y `ai/cnn_provider.py`: cargan el modelo y clasifican cada recorte.
- `ai/preprocess.py`: prepara el recorte igual que en el entrenamiento.
- `ai/shape_consensus.py`: el voto de 3 de 5 fotos.
- `training/` y `scripts/train_cnn.py`: el entrenamiento (no encontramos el cuaderno de Colab en el repositorio).

## Resultados y lo que falta
El modelo en uso es `colab-m11b-final-v1` (`modelo.keras` y `model.onnx`), guardado en
`04_Dataset_y_Modelo_Entrenado/modelo_en_uso/`. Su gemelo evaluado acertó **74,5 %** en
validación y **78,6 %** con la sesión 11, que nunca vio. Con fotos de días distintos baja a
55–62 %, y a veces confunde el cilindro con el cubo. Detalles en `04_Dataset_y_Modelo_Entrenado/`.
