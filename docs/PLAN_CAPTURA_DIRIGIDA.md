# Plan de captura dirigida para mejorar la CNN (M18)

Este plan parte de las mediciones reales obtenidas por [`scripts/matriz_cobertura_actual.py`](../scripts/matriz_cobertura_actual.py) sobre el dataset de solo lectura (`C:\RobotInteligente4WD_wt\Datos\dataset`, generado en [`evidencias/fase18_anotaciones/matriz_cobertura.md`](../evidencias/fase18_anotaciones/matriz_cobertura.md) y `.json`).

> **Regla de transparencia:** cada sección distingue explícitamente **lo medido en el dataset actual** de **las recomendaciones del plan de captura**. No se inventan cifras.

---

## 1. Diagnóstico medido sobre el dataset actual

### 1.1 Resumen global (medido)
- **Total de fotos aceptadas de cámara real:** **1.834** (1.633 positivas y 201 negativas `no_objetivo`).
- **Sesiones registradas:** 13 (`sesion_01` a `sesion_13`).
- **Sesiones independientes por color:**
  - **Rojo:** 10 sesiones (`sesion_01`–`sesion_06`, `sesion_10`–`sesion_13`).
  - **Verde:** 5 sesiones (`sesion_08`, `sesion_10`, `sesion_11`, `sesion_12`, `sesion_13`).
  - **Azul:** 5 sesiones (`sesion_01`, `sesion_07`, `sesion_10`, `sesion_12`, `sesion_13`) — **0 fotos en `sesion_11`**, por lo que hoy no existe evaluación externa independiente en azul.
- **Rejilla de cobertura 4D** (3 formas × 3 colores × 3 distancias con caja × 4 tramos de brillo = 108 celdas):
  - **59 celdas vacías (`n = 0`)**.
  - **16 celdas pobres (`1 ≤ n < 10`)**.

### 1.2 Huecos críticos detectados (medido)

| Dimensión | Qué se midió en el dataset actual | Impacto en la CNN y el detector |
|---|---|---|
| **Forma (cilindro)** | 532 cilindros (244 rojo, 148 verde, 140 azul); 20 cilindros rojos quedan `sin_caja` con `Perception`; 0 cilindros azules a distancia media o lejana; 0 cilindros verdes/azules en brillo `media_alta` (100–139). | La CNN confunde **cilindro ↔ cubo**; además, en azul/verde casi solo existen tomas cercanas y en un único rango de brillo. |
| **Color azul** | 463 positivos (189 cubo, 140 cilindro, 134 prisma). En distancia: **0 lejos** en las 3 formas y **0 media** en cilindro y prisma (461 de 463 caen en `cerca_grande ≥ 120 px`). **0 fotos en `sesion_11`**. | Sin evaluación externa en azul y con cajas casi exclusivamente grandes (posible mezcla con fondos oscuros azulados). |
| **Color verde** | 445 positivos (152 cubo, 148 cilindro, 145 prisma). **0 fotos en `media_alta` (100–139)** y **0 en `oscura` (<60)**. Muy pocas fotos en distancia `media` (4 cubo, 2 cilindro, 7 prisma). | Brecha severa en iluminación intermedia y distancia media. |
| **Color rojo** | 725 positivos (210 cubo, 244 cilindro, 271 prisma), pero **58 fotos quedan `sin_caja`** con `Perception` (5 cubo, 20 cilindro, 33 prisma). | Fallos de detección en luces azuladas/frías. |
| **Brillo** | `oscura` (<60) está vacía en 8 de 9 clases (solo 12 cubo rojo y 1 cilindro rojo). `media_alta` (100–139) tiene 0 fotos en verde, cilindro azul y prisma azul. | Sensibilidad alta a cambios de luz entre sesiones y el lugar de demostración. |
| **Negativos (`no_objetivo`)** | 201 fotos aceptadas: 172 etiquetadas como `candidato_coloreado`, solo 1 `sin_color\|fondo`, 6 `fotografia_sin_candidato`, **0 en `sesion_11`**, y solo 11 en `oscura` / 19 en `alta`. | Faltan negativos difíciles realistas (fondos oscuros azulados, objetos de otros colores, estructura/brazo del robot, manos, figuras parciales). |

---

## 2. Principios de captura (qué hacer y qué NO repetir)

### Qué SÍ hacer (recomendación)
1. **Sesiones separadas y limpias:** cada condición de luz o lugar distinto va en una **sesión nueva** con rótulo explícito (p. ej. `sesion_14_demo_cilindro`, `sesion_15_externa_azul`).
2. **Diversidad deliberada entre tomas:** entre una foto y la siguiente, cambia al menos UNA variable:
   - gira la figura 30–45°,
   - acércala o aléjala (lejos / media / cerca),
   - cambia el ángulo lateral (izquierda, centro, derecha del encuadre),
   - cambia la altura o inclinación de la cámara/soporte si aplica.
3. **Dos regímenes de iluminación:**
   - **Luz de la demostración** (la más cercana al entorno real donde se probará el robot).
   - **Otras luces** (luz natural indirecta, luz blanca cálida y luz fría/azulada o sombra suave para cubrir `media_alta` 100–139 y `oscura` <60).
4. **Reserva de evaluación externa intocable:** al menos UNA sesión nueva con azul, cilindro y negativos se reserva exclusivamente como **prueba externa** (nunca entra en entrenamiento ni en ajuste de umbrales).

### Qué NO repetir (recomendación)
- **No hacer ráfagas casi idénticas** con la figura quieta en el mismo sitio: inflan el conteo del dataset sin aportar información nueva y sesgan la validación.
- **No capturar solo de cerca:** ya hay cientos de fotos `cerca_grande` en verde y azul; ahora el valor está en distancia **media** (figura ocupando ~25–45 % del alto) y **lejos** (~12–25 % del alto).
- **No mezclar luces distintas bajo el mismo rótulo de sesión:** dificulta el split por sesión y la auditoría de brillo.

---

## 3. Plan de captura ordenado por prioridad (recomendaciones)

> Todas las cantidades propuestas en esta tabla son **recomendaciones operativas** derivadas de los huecos medidos en la Sección 1.

| Prioridad | Sesión sugerida (rótulo) | Objetivo principal | Cantidades recomendadas (fotos válidas tras revisión) | Distancias y ángulos obligatorios | Iluminación objetivo |
|---|---|---|---|---|---|
| **P1 — Cilindro vs. Cubo (alta)** | `sesion_14_cilindro_cubo_demo` | Reducir la confusión cilindro↔cubo en los 3 colores | **90 cilindros** (30 rojo, 30 verde, 30 azul) + **45 cubos** de contraste (15 por color) | 1/3 lejos, 1/3 media, 1/3 cerca; vistas frontales, oblicuas (30°/60°) y con base visible; cilindro acostado y de pie si aplica al uso real | **Luz de la demostración** (buscar brillo `media_alta` 100–139) |
| **P2 — Azul en distancias media/lejos + otras luces** | `sesion_15_azul_distancias_luz` | Cerrar el hueco de 0 fotos lejos/media en azul y reforzar brillo `media_alta` / `oscura` | **90 azules** (35 cilindro, 30 prisma, 25 cubo) | **≥40 lejos** y **≥35 media**, máx. 15 cerca; fondos neutros y ligeramente oscuros sin fundir el azul | Luz natural indirecta + zona más sombreada (`oscura` <60 y `media_alta` 100–139) |
| **P3 — Negativos difíciles** | `sesion_16_negativos_dificiles` | Bajar falsos positivos del detector y la CNN | **75 negativos** repartidos: 20 fondos oscuros azulados, 15 estructura/brazo/pinza del robot en cuadro, 15 objetos de otros colores (amarillo, naranja, morado, madera), 15 figuras parciales/cortadas en borde, 10 manos o personas en escena | Variando altura, ángulo y distancia de cámara; incluir escenas totalmente vacías | Luz de la demostración + luz fría/azulada + luz tenue (`oscura` <60) |
| **P4 — Huecos de verde y prisma en luz intermedia** | `sesion_17_verde_prisma_media` | Llenar las celdas vacías de verde en brillo `media_alta` (100–139) y distancia `media` | **60 verdes** (25 cilindro, 20 prisma, 15 cubo) + **30 prismas rojos** en luz fría | Prioridad distancia **media** (≥50 %) y **lejos** (≥30 %); giros mostrando aristas y caras planas del prisma | Luz intermedia (`media_alta` 100–139) y luz fría |
| **P5 — Sesión externa independiente (intocable)** | `sesion_18_externa_eval_azul` | Crear la **evaluación externa real** que hoy falta para azul (y completar la de cilindro/negativos) | **90 fotos**: 20 cubo (7R/6V/7A), 25 cilindro (8R/8V/9A), 20 prisma (7R/6V/7A) + 25 negativos variados | Equilibrado lejos / media / cerca; fondos y posiciones nuevas respecto a P1–P4 | **Luz de la demostración** en día/hora distinta a P1 |

**Total recomendado del plan completo:** ~480 fotos nuevas bien repartidas (en 5 sesiones independientes), frente a 1.834 actuales. No hace falta capturarlas todas el mismo día: ejecutar en orden **P1 → P2 → P3 → P4 → P5**, revisando cada sesión antes de pasar a la siguiente.

---

## 4. Lista de verificación imprimible por sesión

Imprime o copia esta ficha para cada sesión nueva (`sesion_14`, `sesion_15`, etc.):

```text
======================================================================
FICHA DE SESIÓN DE CAPTURA — ROBOT INTELIGENTE 4WD
======================================================================
Rótulo de sesión: __________________________   Fecha: ____/____/2026
Prioridad del plan (P1–P5): _____   ¿Es prueba externa? [ ] Sí  [ ] No
Lugar y tipo de luz: _________________________________________________

ANTES DE EMPEZAR
[ ] Cámara limpia y fija con la orientación normal de trabajo (270°).
[ ] Rótulo de sesión escrito correctamente en la app (sin reutilizar
    un nombre anterior).
[ ] Fondo revisado: acorde al objetivo de la sesión (sin basura
    accidental del mismo color salvo en negativos difíciles).
[ ] Comprobar en vista previa que la figura no salga quemada ni negra.

DURANTE LA CAPTURA
[ ] Cambié posición, giro o distancia entre cada foto (SIN ráfagas
    idénticas con la figura quieta).
[ ] Incluí las 3 distancias requeridas:
    [ ] Lejos (figura pequeña en el cuadro)
    [ ] Media (figura a tamaño intermedio)
    [ ] Cerca (figura grande pero completa, sin cortarse)
[ ] En cilindros y cubos: varié ángulo de cámara y rotación para que
    se aprecie la curvatura vs. las aristas.
[ ] En negativos difíciles: anoté el tipo de negativo correcto
    (fondo, objeto ajeno, mano/persona, figura parcial).

AL TERMINAR LA SESIÓN
[ ] Revisé las fotos capturadas (aceptar / rechazar borrosas o mal
    encuadradas).
[ ] Ejecuté scripts/matriz_cobertura_actual.py para comprobar que las
    celdas objetivo subieron.
[ ] Si es sesión de prueba externa (P5): marcada como INTOCABLE para
    entrenamiento y ajuste.

Observaciones: _______________________________________________________
______________________________________________________________________
```

---

## 5. Criterios objetivos para dar una sesión por buena

Una sesión se considera **aprobada** solo si cumple todos estos criterios (medibles tras la captura con los scripts de solo lectura):

1. **Tasa de aceptación ≥ 80 %** (menos del 20 % rechazadas por desenfoque, exposición extrema o encuadre cortado).
2. **Baja redundancia:** sin ráfagas casi idénticas (al menos 85 % de las fotos con variación real de posición, giro o distancia; comprobar con el detector de duplicados perceptuales de `scripts/dataset_inventory.py`).
3. **Cobertura efectiva del objetivo de la sesión:**
   - Al menos el **80 %** de la cuota recomendada en cada celda `forma × color` planificada.
   - En sesiones de distancia (P1, P2, P4, P5), al menos **25 %** de fotos en `lejos_pequeno` y **25 %** en `media` (no todo `cerca_grande`).
4. **Integridad de metadatos:** 100 % de las fotos registradas en `manifest.csv` y `vision_v2.jsonl`, revisadas (`aceptada` o `rechazada`, sin dejar pendientes) y con la orientación (`rotation`) correcta.
5. **Regla de oro para la sesión externa (P5):** ninguna foto ni métrica de esa sesión se utiliza para ajustar umbrales HSV, recortes ni hiperparámetros de la CNN.
