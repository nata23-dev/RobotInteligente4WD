# Modelo CNN de forma y color `m2d-20261203-eval-s42-forma-color` — FINAL

Clases de forma ['cubo', 'cilindro', 'prisma_triangular', 'no_objetivo']; colores ['rojo', 'verde', 'azul']; entrada 64×64×6 (`pp1-8394c7980a18f567`); artefacto `model.onnx` (SHA-256 en metadata.json). Entrenado desde cero (sin pesos preentrenados). No contiene imágenes del dataset. Ver `docs/CNN.md` §14.

**modelo de evaluación (entrenado solo con train; época y umbrales elegidos con validation; prueba reservada evaluada una vez).**

Archivos: `model.onnx` (aplicación), `weights.npz` (respaldo NumPy), `modelo.keras`, `pesos.weights.h5`, `modelo.h5`, `classes.json`, `arquitectura.txt`/`arquitectura.png`, `curvas_entrenamiento.png`. Ver `docs/CNN_FORMA_COLOR.md`.
