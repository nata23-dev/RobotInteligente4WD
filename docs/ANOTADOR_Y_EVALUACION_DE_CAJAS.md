# Guía para la operadora: anotador de cajas y evaluación (M18)

Esta guía explica paso a paso cómo anotar las cajas verdaderas de las figuras en la muestra de 252 fotos y cómo ejecutar después el evaluador para medir la calidad de los detectores.

> **Seguridad del dataset:** ni el generador de muestra, ni el anotador, ni el evaluador modifican jamás `dataset\` ni `metadata\`. Todo el progreso se guarda únicamente en `evidencias\fase18_anotaciones\anotaciones.jsonl`.

---

## 1. Antes de empezar (plan de tandas recomendado)

La muestra oficial ya está generada en [`evidencias/fase18_anotaciones/muestra_anotacion.json`](../evidencias/fase18_anotaciones/muestra_anotacion.json) (**252 fotos**: 216 positivas + 36 negativas, semilla fija `42`).

- **Tamaño recomendado por tanda:** **30 a 40 fotos** por sesión de trabajo.
- **Tiempo estimado por tanda:** **12 a 18 minutos** (~20–25 segundos por foto con práctica).
- **Total para completar las 252 fotos:** 6 a 8 tandas cortas (unos 90–120 minutos repartidos en 2 o 3 días para evitar fatiga visual).
- **Pausar y retomar:** puedes cerrar la ventana en cualquier momento. El programa guarda automáticamente cada foto de forma atómica y, la próxima vez que lo abras, **salta directamente a la primera foto pendiente**.

---

## 2. Cómo abrir el anotador

Abre una terminal (PowerShell) en la carpeta `C:\RobotInteligente4WD_wt\Anotador` y ejecuta:

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe tools\anotador_cajas\anotador.py `
    --muestra evidencias\fase18_anotaciones\muestra_anotacion.json `
    --dataset-root C:\RobotInteligente4WD_wt\Datos\dataset `
    --salida evidencias\fase18_anotaciones\anotaciones.jsonl
```

*(Si necesitas regenerar la muestra con otra semilla o tamaño, usa `scripts\generar_muestra_anotacion.py --verificar-huella`.)*

---

## 3. Reglas visuales para dibujar bien cada caja

La foto ya aparece girada en la **misma orientación que ve la CNN**.

1. **Regla principal:** **«Rodea toda la figura, incluida su base visible, sin incluir sombra.»**
2. **Ajuste ceñido:** deja los bordes de la caja pegados al contorno real del cubo, cilindro o prisma, sin dejar grandes márgenes vacíos ni cortar esquinas.
3. **Sombra proyectada:** si la figura proyecta una sombra oscura o coloreada sobre el suelo/mesa, **déjala fuera** de la caja.
4. **Si NO hay ninguna figura objetivo** (solo fondo, mano, estructura del robot u objetos ajenos): pulsa **`S`** o el botón **«Sin figura»**.
5. **Si la foto es ambigua o la figura está muy cortada/ocluida** y no puedes delimitarla con seguridad: pulsa **`U`** o el botón **«No estoy segura / figura incompleta»**.

---

## 4. Controles del ratón y atajos de teclado

### Ratón
- **Dibujar caja nueva:** haz clic y arrastra sobre la imagen.
- **Mover la caja:** haz clic dentro de la caja y arrastra.
- **Ajustar un borde o esquina:** arrastra cualquiera de los **8 cuadrados blancos** de los bordes.

### Atajos de teclado
| Tecla | Acción |
|---|---|
| `→` / `Enter` / `Espacio` | Guardar la foto actual y pasar a la siguiente |
| `←` | Volver a la foto anterior |
| `S` | Marcar **«Sin figura»**, guardar y avanzar |
| `U` | Marcar **«No estoy segura / incompleta»**, guardar y avanzar |
| `Supr` / `Backspace` / `B` | Borrar la caja de la foto actual |
| `Ctrl+Z` / `Z` | Deshacer el último cambio en la foto actual |
| `Ctrl+S` | Guardar ahora (el guardado automático viene activado por defecto) |

---

## 5. Cómo retomar o corregir después

- Al volver a ejecutar el comando de la Sección 2 con el **mismo** `--salida evidencias\fase18_anotaciones\anotaciones.jsonl`, el anotador carga todo lo guardado y te sitúa en la primera foto sin anotar.
- Puedes usar **«Foto anterior»** para revisar o corregir cualquier foto ya anotada; el archivo guarda siempre la versión más reciente.
- Si se fuera la luz o se cerrara bruscamente el programa, la escritura atómica protege el archivo y, si quedase alguna línea incompleta, el anotador la ignora con un aviso sin perder tus fotos previas.

---

## 6. Evaluar los detectores una vez terminada la anotación

Cuando hayas anotado todas las fotos (o al menos una tanda parcial para una prueba preliminar), ejecuta el evaluador de solo lectura:

### Detector actual (`Perception`)
```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\evaluar_cajas_vs_anotaciones.py `
    --anotaciones evidencias\fase18_anotaciones\anotaciones.jsonl `
    --muestra evidencias\fase18_anotaciones\muestra_anotacion.json `
    --dataset-root C:\RobotInteligente4WD_wt\Datos\dataset `
    --detector perception `
    --verificar-huella
```

### Detector robusto (cuando la rama M14 esté integrada)
```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\evaluar_cajas_vs_anotaciones.py `
    --anotaciones evidencias\fase18_anotaciones\anotaciones.jsonl `
    --muestra evidencias\fase18_anotaciones\muestra_anotacion.json `
    --dataset-root C:\RobotInteligente4WD_wt\Datos\dataset `
    --detector robust `
    --verificar-huella
```

### Qué entrega el evaluador
Genera dos archivos en `evidencias\fase18_anotaciones\`:
- `eval_cajas_<detector>.md`: informe legible con:
  - **IoU medio y mediano** (con IC al 95 % por bootstrap),
  - **Completitud media** (fracción de la figura verdadera cubierta),
  - **Fotos perdidas** (sin candidato, con IC al 95 % de Wilson),
  - **Cajas que tocan el borde**,
  - **Falsos positivos y recortes generados en negativos**,
  - Desglose por **forma, color, sesión y brillo**,
  - Separación estricta entre **desarrollo** y **prueba externa (`sesion_11`)** — nunca se ajustan parámetros con `sesion_11`.
- `eval_cajas_<detector>.json`: detalle completo por foto para análisis posterior o comparación entre detectores.
