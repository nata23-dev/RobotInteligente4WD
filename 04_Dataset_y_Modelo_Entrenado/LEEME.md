# Dataset y modelo entrenado

- `dataset/`: fotos originales intactas, recortes y etiquetas.
- `datos_entrenamiento_cnn/Data_colab.zip`: recortes exactos con que entrenamos la red.
- `modelo_en_uso/`: el modelo que usa la app.
- `modelo_evaluado/`: su gemelo evaluado (métricas y gráficas).
- `modelo_final_entrenamiento/`: el modelo en uso tal como salió de Colab.
- `modelos_anteriores/`: historial.

**Fotos:** 2 151 en 13 sesiones (317 descartadas al revisarlas).

| | rojo | azul | verde |
|---|---|---|---|
| cubo | 253 | 220 | 179 |
| cilindro | 273 | 166 | 173 |
| prisma | 299 | 161 | 190 |

Negativos (no figura): 237.

**Entrenamiento:** con los recortes, en Google Colab, la red aprendió a reconocer la forma.

**Resultados:** acierta 74,5 % en validación y 78,6 % con una sesión nueva; con fotos de
días distintos, 55–62 %. Confunde cilindro y cubo. Detalles: `DETALLES_TECNICOS.md`.

## Falta
Las 5 gráficas de `graficas_cnn/`.
