# Lógica difusa — controlador Mamdani con duración continua (módulo M3)

Rama `feat/fase-06-difusa`. Archivos: `ai/fuzzy.py` (inferencia), `ai/fuzzy_rules.py`
(variables, reglas, configuración), `scripts/export_fuzzy_curves.py` (curvas para el informe),
`tests/test_fuzzy.py` (pruebas). Contratos v1 de `app/contracts.py` **sin cambios**.

> **Nada de este módulo está calibrado.** Todos los parámetros son valores iniciales de diseño,
> no mediciones (`default_config()["calibrated"] is False`). El sentido físico real de cada patrón
> se revisó con el operador el 02/12/2026: los giros estaban invertidos en los arreglos de rueda.
> Corregidos en `PATTERNS`; la comprobación física posterior del código corregido sigue pendiente.
> La relación milisegundos ↔ efecto tiene mediciones del operador en M7a, sin validar en lazo cerrado.

## 1. Qué hace

En cada ciclo *Observar → Decidir → un pulso → Detener → imagen nueva → Corregir*, el Runner (M5)
llama a `FuzzyController(config)(fuzzy_input)` y recibe un `FuzzyOutput`:

- `status == "mover"` y `motion = MotionRequest(patrón, ms)` con `ms` entero en
  `[min_efectivo(patrón), tope efectivo] ∩ [50, 700]`; o bien
- `motion = None` con un estado explícito: `zona_muerta`, `en_rango`, `precision_insuficiente`,
  `sin_datos`. **Nunca** se emite un pulso de 0 ms ni un pulso de relleno.

El controlador es **puro**: sin E/S, sin reloj, sin azar, sin hilos y sin estado mutable (la
instancia es inmutable). Todo el contexto temporal llega en `FuzzyInput.last`. Misma entrada ⇒
misma salida bit a bit (probado). Mediana ≈ 0,11 ms por decisión en la PC de desarrollo (la
prueba exige < 5 ms).

## 2. Variables lingüísticas y universos

Todas las funciones son trapezoides `[a, b, c, d]` (triángulo si `b = c`, hombro si `a = b` o
`c = d`). Validación: `a ≤ b ≤ c ≤ d`, dentro del universo, **cobertura completa** (algún grado > 0
en todo punto) y **solapamiento ≥ 0,2** entre términos adyacentes, entendido como la altura de la
intersección `max(min(μa, μb))`.

### 2.1 `ex` ∈ [−2, 2] (negativo = objeto a la izquierda del objetivo de la garra)

| Término | a | b | c | d |
|---|---|---|---|---|
| `izq_lejos` | −2 | −2 | −0,8 | −0,35 |
| `izq_cerca` | −0,8 | −0,45 | −0,25 | −0,03 |
| `centrado` | −0,25 | −0,05 | 0,05 | 0,25 |
| `der_cerca` | 0,03 | 0,25 | 0,45 | 0,8 |
| `der_lejos` | 0,35 | 0,8 | 2 | 2 |

Simétricos respecto a 0. Invariante validado: un término `izq_*` termina en `ex ≤ 0` y uno `der_*`
empieza en `ex ≥ 0` (así ninguna regla puede proponer el lado contrario).

### 2.2 `proximidad` ∈ [0, 1] (0 lejos … 1 en rango)

| Término | a | b | c | d |
|---|---|---|---|---|
| `lejos` | 0 | 0 | 0,2 | 0,45 |
| `media` | 0,2 | 0,45 | 0,45 | 0,7 |
| `cerca` | 0,45 | 0,7 | 0,75 | 0,92 |
| `en_rango` | 0,75 | 0,92 | 1 | 1 |

Con `proximity = None` todos los grados son 0 (desconocida). Forman una partición (suman 1).

### 2.3 Variables nítidas auxiliares

- `signo` (`izq`, `der`): 1 si `ex < 0` / `ex > 0`, 0 en otro caso. Permite la regla fina lateral
  con antecedente `centrado` sin que pueda proponer nunca el lado contrario.
- `sobrepaso` (`no`, `si`): derivado de `last` (§7). Habilita las reglas de retroceso.
- `perfil`: 1 para el perfil de la entrada, 0 para los demás (solo informativo en la traza; el
  perfil filtra reglas por `PROFILE_PATTERNS`).

### 2.4 Salida `duracion` (fracción del tope del universo)

| Término | a | b | c | d |
|---|---|---|---|---|
| `muy_corta` | 0 | 0 | 0,1 | 0,3 |
| `corta` | 0,1 | 0,3 | 0,3 | 0,5 |
| `media` | 0,3 | 0,5 | 0,5 | 0,75 |
| `larga` | 0,5 | 0,75 | 1 | 1 |

Se definen sobre `[0, 1]` y se **escalan al tope** en cada decisión: el universo en ms es
`[0, tope_universo]`, discretizado con `universe_points = 201` puntos (mínimo 141).

`tope_universo = min(caps.max_ms, perfil.max_ms) × (1 − perfil.proximity_reduction × p)`, con `p`
la proximidad (o 1,0 si es desconocida: caso conservador, ajuste
`tope_con_proximidad_desconocida`). Así el tope **decrece con la proximidad**.

| Perfil | `max_ms` | `proximity_reduction` | Patrones que puede disparar | Requiere proximidad |
|---|---|---|---|---|
| `busqueda` | 450 | 0,3 | adelante, laterales, giros | sí |
| `reconocimiento` | 300 | 0,4 | adelante, laterales, giros | no |
| `alineacion` | 300 | 0,4 | laterales, giros | no |
| `aproximacion` | 350 | 0,6 | los seis | sí |
| `final` | 200 | 0,5 | adelante, atrás, laterales (sin giros) | sí |
| `marcador` | 300 | 0,6 | los seis | sí |

`aproximacion` y `final` son más conservadores que `busqueda` (mayor reducción o menor tope).

## 3. Tabla única signo → patrón (`SIGN_TO_PATTERN`)

| Lado (`ex`) | Lateral | Giro |
|---|---|---|
| `izq` (`ex < 0`) | `izquierda` | `girar_izquierda` |
| `der` (`ex > 0`) | `derecha` | `girar_derecha` |

Es la **única** tabla que relaciona el signo con los patrones (constante de código, no editable por
JSON). Supone que para centrar un objeto que está a la izquierda el robot se desplaza o gira a la
izquierda. **Verificado por el operador el 02/12/2026**: los nombres de giro estaban
invertidos respecto al movimiento físico; se corrigieron los arreglos de rueda en
`app/config.py::PATTERNS`. `SIGN_TO_PATTERN` y los nombres permanecen iguales.
La ejecución física posterior a la corrección está pendiente (plan de pruebas M7a).

## 4. Base de reglas (22 reglas, `ai/fuzzy_rules.py::RULES`)

Fuerza de una regla = `peso × min(grados de sus antecedentes)`. Las reglas de **corrección** se
apagan en la zona muerta (§7). Las de *respaldo* (peso < 1) solo ganan si el patrón principal no es
utilizable (no permitido o sin medición).

| `rule_id` | Antecedentes | Consecuente | Peso | Tipo |
|---|---|---|---|---|
| `avance_cerca` | ex/centrado ∧ proximidad/cerca ∧ sobrepaso/no | adelante/muy_corta | 1 | avance |
| `avance_lejos` | ex/centrado ∧ proximidad/lejos ∧ sobrepaso/no | adelante/larga | 1 | avance |
| `avance_media` | ex/centrado ∧ proximidad/media ∧ sobrepaso/no | adelante/corta | 1 | avance |
| `giro_der_lejos` | ex/der_lejos | girar_derecha/larga | 1 | corrección |
| `giro_der_lejos_en_rango` | ex/der_lejos ∧ proximidad/en_rango | girar_derecha/muy_corta | 1 | corrección |
| `giro_der_respaldo` | ex/der_cerca | girar_derecha/muy_corta | 0,4 | corrección |
| `giro_der_transicion` | ex/der_lejos ∧ ex/der_cerca | girar_derecha/corta | 1 | corrección |
| `giro_izq_lejos` | ex/izq_lejos | girar_izquierda/larga | 1 | corrección |
| `giro_izq_lejos_en_rango` | ex/izq_lejos ∧ proximidad/en_rango | girar_izquierda/muy_corta | 1 | corrección |
| `giro_izq_respaldo` | ex/izq_cerca | girar_izquierda/muy_corta | 0,4 | corrección |
| `giro_izq_transicion` | ex/izq_lejos ∧ ex/izq_cerca | girar_izquierda/corta | 1 | corrección |
| `lateral_der_cerca` | ex/der_cerca | derecha/corta | 1 | corrección |
| `lateral_der_en_rango` | ex/der_cerca ∧ proximidad/en_rango | derecha/muy_corta | 1 | corrección |
| `lateral_der_fino` | signo/der ∧ ex/centrado | derecha/muy_corta | 1 | corrección |
| `lateral_der_respaldo` | ex/der_lejos | derecha/media | 0,5 | corrección |
| `lateral_izq_cerca` | ex/izq_cerca | izquierda/corta | 1 | corrección |
| `lateral_izq_en_rango` | ex/izq_cerca ∧ proximidad/en_rango | izquierda/muy_corta | 1 | corrección |
| `lateral_izq_fino` | signo/izq ∧ ex/centrado | izquierda/muy_corta | 1 | corrección |
| `lateral_izq_respaldo` | ex/izq_lejos | izquierda/media | 0,5 | corrección |
| `retroceso_sobrepaso_cerca` | sobrepaso/si ∧ proximidad/cerca | atras/muy_corta | 1 | recuperación |
| `retroceso_sobrepaso_en_rango` | sobrepaso/si ∧ proximidad/en_rango | atras/corta | 1 | recuperación |
| `retroceso_sobrepaso_media` | sobrepaso/si ∧ proximidad/media | atras/muy_corta | 0,5 | recuperación |

Lectura: con |ex| grande se gira (largo); en la transición el giro se acorta; con |ex| pequeño
gana el desplazamiento lateral fino (muy corto → corto al crecer |ex|); centrado se avanza con
duración decreciente al acercarse (`lejos` larga, `media` corta, `cerca` muy corta, `en_rango` sin
movimiento); `atras` solo existe para recuperar un sobrepaso. `check_rules()` comprueba al importar:
`rule_id` únicos y ≤ 64 caracteres, términos existentes, pesos en (0, 1] y que toda regla lateral o
de giro esté anclada a un lado y nunca proponga el contrario.

## 5. Inferencia y duración efectiva

1. **Fuzzificación** de todas las variables (§2).
2. **Entradas suficientes**: proximidad `None` en un perfil que la requiere ⇒ `sin_datos`
   (`sin_proximidad`); patrones utilizables = `PROFILE_PATTERNS[perfil] ∩ caps.allowed_patterns ∩
   min_effective_ms` vacío ⇒ `sin_datos` (`sin_patron_utilizable`).
3. **`en_rango`** (solo `aproximacion`, `final`, `marcador`): grado de `en_rango` ≥ 0,5,
   |ex| ≤ 0,08 y sin sobrepaso ⇒ `en_rango`.
4. **Zona muerta con histéresis** (§7): si |ex| < umbral, las reglas de corrección no se evalúan.
5. **Reglas**: AND = mínimo, fuerza = peso × mínimo. Solo se registran las de fuerza > 0. Ninguna
   ⇒ `zona_muerta`.
6. **Patrón**: `pattern_scores[p]` = suma de fuerzas de las reglas que proponen `p` (activación
   acumulada). Gana el de mayor puntuación entre los utilizables; empate ⇒ orden de
   `CORE_PATTERNS`. Si ninguno es utilizable ⇒ `sin_datos` (`sin_patron_utilizable`).
7. **Resolución observada** (§7): si el error ya es menor que lo que corrige el pulso mínimo
   ⇒ `zona_muerta` (`error_bajo_resolucion`).
8. **Anti-oscilación** (§7): tras un cambio de signo, `tope_efectivo = min(tope_universo,
   max(last.ms × 0,5, min_efectivo))`.
9. **Implicación** (recorte, mínimo) y **agregación** (máximo) de las reglas **del patrón ganador**
   sobre el universo discretizado; **centroide** `Σ u·μ(u) / Σ μ(u)` = `centroid_ms` (crudo).
10. **Duración efectiva**, en este orden, con cada ajuste en `FuzzyTrace.adjustments`:
    1. `ms_crudo = centroide`; si el pulso anterior del mismo patrón no tuvo efecto,
       `ms_crudo = max(centroide, last.ms × 1,5)` (`refuerzo_sin_efecto`).
    2. Si `ms_crudo > tope_efectivo` ⇒ se recorta (`limitado_por_tope`).
    3. (Patrones sin permiso o sin medición ya se descartaron en 2 y 6.)
    4. Si `ms_crudo < 0,25 × min_efectivo` ⇒ `zona_muerta` (`magnitud_despreciable`).
    5. Si `min_efectivo > ⌊tope_efectivo⌋` ⇒ `precision_insuficiente`
       (`minimo_efectivo_supera_tope`): **no se infla** la duración.
    6. Si `ms_crudo < min_efectivo` ⇒ se eleva al mínimo (`elevado_a_minimo_efectivo`).
    7. Redondeo (0,5 hacia arriba), acotado a `[min_efectivo, ⌊tope_efectivo⌋]`, y validación de
       `MotionRequest` (50–700). Nunca 0.

La duración **no** se elige entre valores fijos: es el centroide de un conjunto agregado cuyas
alturas cambian de forma continua con `ex` y la proximidad. En un barrido de 801 valores de `ex`
se obtienen más de tres duraciones distintas en todos los perfiles (probado; con los valores por
defecto, entre 8 en `final` cerca del objeto y más de 100 en `busqueda` lejos).

### 5.1 Ejemplo resuelto a mano

Entrada: perfil `alineacion`, `ex = −0,15`, `proximity = None`, `caps.max_ms = 700` (todos los
patrones), `min_effective_ms = 50` para todos (valor sintético), `last = None`.

1. Grados: `izq_cerca(−0,15) = (−0,03 − (−0,15)) / 0,22 = 0,5455`;
   `centrado(−0,15) = (−0,15 − (−0,25)) / 0,20 = 0,5`; `signo/izq = 1`; resto 0. Proximidad
   desconocida (no bloquea en `alineacion`).
2. |ex| = 0,15 ≥ umbral 0,06 ⇒ reglas de corrección activas.
3. Reglas disparadas: `lateral_izq_fino` = min(1; 0,5) = **0,5** → izquierda/muy_corta;
   `lateral_izq_cerca` = **0,5455** → izquierda/corta; `giro_izq_respaldo` = 0,4 × 0,5455 =
   **0,2182** → girar_izquierda/muy_corta.
4. Puntuaciones: izquierda = 1,0455; girar_izquierda = 0,2182 ⇒ gana **izquierda**.
5. Tope: `min(700, 300) × (1 − 0,4 × 1) = 180 ms` (proximidad desconocida ⇒ caso conservador).
6. Agregado en fracción `f = u/180`: `muy_corta` recortada a 0,5 vale 0,5 en [0; 0,2];
   `corta` recortada a 0,5455 domina desde f = 0,2 (sube hasta 0,5455 en f = 0,2091, meseta hasta
   0,3909 y baja a 0 en 0,5). Por tramos:

   | Tramo (f) | Forma | Área | Momento |
   |---|---|---|---|
   | [0; 0,2] | constante 0,5 | 0,1000 | 0,0100 |
   | [0,2; 0,2091] | rampa 0,5 → 0,5455 | 0,0048 | 0,0010 |
   | [0,2091; 0,3909] | constante 0,5455 | 0,0992 | 0,0298 |
   | [0,3909; 0,5] | rampa 0,5455 → 0 | 0,0298 | 0,0127 |
   | **Total** | | **0,2337** | **0,0534** |

   Centroide = 0,0534 / 0,2337 = 0,2287 × 180 = **41,2 ms** (continuo). El controlador, con 201
   puntos discretos, obtiene **40,94 ms** (`centroid_ms`); la diferencia es la discretización.
7. 40,94 ≥ 0,25 × 50 (no despreciable); 50 ≤ 180 (cabe); 40,94 < 50 ⇒ **se eleva a 50 ms**.
8. Salida: `mover`, `MotionRequest("izquierda", 50)`. Traza (resumen):

```json
{"pattern_scores": {"izquierda": 1.0455, "girar_izquierda": 0.2182},
 "centroid_ms": 40.94,
 "aggregated_summary": {"tope_universo_ms": 180.0, "tope_efectivo_ms": 180.0,
   "umbral_zona_muerta": 0.06, "puntos_universo": 201.0, "area": 42.28,
   "pico": 0.5455, "soporte_min_ms": 0.0, "soporte_max_ms": 89.1},
 "adjustments": ["tope_con_proximidad_desconocida", "elevado_a_minimo_efectivo"]}
```

La prueba `test_centroid_matches_manual_mamdani` recalcula el centroide desde la traza.

## 6. Estados y ajustes

| Estado | Cuándo |
|---|---|
| `mover` | Hay patrón utilizable y `ms` válido (⇔ `motion` no nulo). |
| `zona_muerta` | |ex| bajo el umbral sin avance pendiente; magnitud despreciable; error bajo la resolución observada. |
| `en_rango` | Perfiles `aproximacion`/`final`/`marcador`, proximidad en `en_rango` y |ex| ≤ tolerancia. |
| `precision_insuficiente` | `min_efectivo(patrón) > tope efectivo`: no se infla; decide la heurística. |
| `sin_datos` | Proximidad desconocida donde se necesita, o ningún patrón utilizable. |

| Ajuste (nombre fijo) | Significado |
|---|---|
| `sin_proximidad` | Proximidad `None` en un perfil que la requiere. |
| `tope_con_proximidad_desconocida` | Proximidad `None` en `reconocimiento`/`alineacion`: tope con p = 1. |
| `sin_patron_utilizable` | Ningún patrón ∈ perfil ∩ `allowed_patterns` ∩ `min_effective_ms`. |
| `histeresis_salida_zona_muerta` | Se aplica el umbral de salida (el pulso anterior llegó a zona muerta). |
| `sobrepaso_detectado` | `last` indica sobrepaso (habilita `atras`, deshabilita `adelante`). |
| `anti_oscilacion` | `ex` cambió de signo tras el pulso anterior: tope reducido. |
| `error_bajo_resolucion` | |ex| ≤ 0,5 × cambio producido por el pulso mínimo anterior de la misma familia. |
| `refuerzo_sin_efecto` | El pulso anterior del mismo patrón no tuvo efecto: un escalón más. |
| `limitado_por_tope` | La duración cruda superaba el tope efectivo y se recortó. |
| `magnitud_despreciable` | Centroide < 0,25 × mínimo efectivo. |
| `minimo_efectivo_supera_tope` | Causa de `precision_insuficiente`. |
| `elevado_a_minimo_efectivo` | Centroide < mínimo efectivo ≤ tope: se elevó al mínimo. |

**Sin repliegue automático**: si el patrón ganador da `precision_insuficiente`, no se prueba otro
patrón; la heurística decide (otra etapa, restringir `allowed_patterns` o abortar), como fija el
contrato.

### 6.1 Monotonía con la proximidad: alcance exacto

- **Mismo patrón**: la duración nunca crece con la proximidad (tolerancia 1 ms) en toda la rejilla
  de propiedades (todos los perfiles, topes, conjuntos de patrones y tablas de mínimos).
- **Aunque cambie el patrón**: se cumple cuando los laterales están disponibles y los mínimos
  efectivos son uniformes (probado). Fuera de ese caso hay dos excepciones legítimas, medidas con
  una rejilla de 956 448 combinaciones durante el desarrollo: (a) sin laterales permitidos, en
  |ex| ≈ 0,2 un giro de respaldo lejos puede dar paso a un avance más largo a media distancia;
  (b) con mínimos distintos por patrón, pasar de giro a lateral puede exigir elevar al mínimo medido
  del lateral, mayor que el giro. Comparar milisegundos de patrones físicamente distintos no tiene
  sentido físico; inflar o recortar para forzarlo violaría las reglas de duración efectiva.

## 7. Histéresis, sobrepaso y anti-oscilación (sin estado interno)

Todo se infiere de `FuzzyInput.last` (el último movimiento ejecutado, que aporta el Runner):

- **Zona muerta con histéresis** (|ex|): umbral de entrada 0,06 < umbral de salida 0,12. Se
  considera que el robot *está* en zona muerta si `last.ex_after` existe y |`last.ex_after`| <
  0,06 (el último pulso dejó el error dentro). Entonces hace falta |ex| ≥ 0,12 para volver a
  corregir; si no, basta |ex| ≥ 0,06. Sin `last` o sin `ex_after` se usa el de entrada. Afecta
  solo a las reglas de corrección: el avance pendiente sigue.
- **Sobrepaso**: (i) tras `adelante` con proximidad previa ≥ 0,75 la proximidad cae ≥ 0,05 (el
  objeto pasó bajo la cámara), o (ii) `ex` cambia de signo con proximidad previa ≥ 0,75.
- **Anti-oscilación**: si `last.ex_before` y `last.ex_after` tienen signos opuestos (ambos fuera de
  la banda de entrada, para no reaccionar al ruido en torno a 0), el tope pasa a
  `min(tope_universo, max(last.ms × 0,5, min_efectivo))`. Al ser relativo al **pulso anterior**,
  sobrepasos sucesivos lo reducen geométricamente sin memoria propia; nunca baja del mínimo
  efectivo (por debajo no habría movimiento).
- **Resolución observada**: si el pulso anterior fue de la misma familia (lateral o giro), con
  duración ≤ su mínimo efectivo, y cambió `ex` en Δ, un error |ex| ≤ 0,5 × Δ no puede mejorarse
  (rebotaría al otro lado) ⇒ `zona_muerta`. Solo usa la evidencia observada de ese pulso mínimo;
  **no extrapola** a otras duraciones. Sin esta regla, una planta cuyo pulso mínimo mueve `ex` más
  que el doble de la banda muerta entraría en ciclo límite (lo detectó la prueba de simulación).
- **Refuerzo sin efecto**: si el pulso anterior fue del mismo patrón y `|ex_after − ex_before| <
  0,03` (o `|Δproximidad| < 0,02` para `adelante`/`atras`), la duración cruda sube hasta
  `last.ms × 1,5`, siempre recortada al tope. Repetido, crece geométricamente hasta el tope y se
  queda ahí (probado); el Runner aborta tras `max_no_effect` pulsos sin efecto.

Prueba con modelo numérico **de la propia prueba** (no físico): ganancia constante ms → Δex por
patrón, sin ruido. Con ganancias moderadas converge a `zona_muerta` con ≤ 2 cambios de signo; con
una planta agresiva (pulso mínimo que mueve `ex` 0,2 o 1,5) converge con ≤ 4.

## 8. Configuración (`fuzzy` en `autonomy.local.json`)

`ai.fuzzy_rules.validate_config(cfg)`; `None` o `{}` ⇒ `default_config()`. Las claves de primer
nivel ausentes toman el valor por defecto; dentro de cada sección presente las claves deben ser
exactas (un término que falte se rechaza). Todo valor inválido lanza `ValueError` con la clave
exacta (`fuzzy.profiles.final.max_ms`, `fuzzy.ex_terms.centrado[1]`, …) y nunca se corrige en
silencio. `SIGN_TO_PATTERN`, `PROFILE_PATTERNS` y las reglas son constantes de código.

```json
{
  "schema": 1,
  "calibrated": false,
  "ex_terms": {"izq_lejos": [-2.0, -2.0, -0.8, -0.35], "izq_cerca": [-0.8, -0.45, -0.25, -0.03],
               "centrado": [-0.25, -0.05, 0.05, 0.25], "der_cerca": [0.03, 0.25, 0.45, 0.8],
               "der_lejos": [0.35, 0.8, 2.0, 2.0]},
  "proximity_terms": {"lejos": [0.0, 0.0, 0.2, 0.45], "media": [0.2, 0.45, 0.45, 0.7],
                      "cerca": [0.45, 0.7, 0.75, 0.92], "en_rango": [0.75, 0.92, 1.0, 1.0]},
  "duration_terms": {"muy_corta": [0.0, 0.0, 0.1, 0.3], "corta": [0.1, 0.3, 0.3, 0.5],
                     "media": [0.3, 0.5, 0.5, 0.75], "larga": [0.5, 0.75, 1.0, 1.0]},
  "dead_zone": {"enter": 0.06, "exit": 0.12},
  "negligible_fraction": 0.25,
  "profiles": {"busqueda": {"max_ms": 450, "proximity_reduction": 0.3},
               "reconocimiento": {"max_ms": 300, "proximity_reduction": 0.4},
               "alineacion": {"max_ms": 300, "proximity_reduction": 0.4},
               "aproximacion": {"max_ms": 350, "proximity_reduction": 0.6},
               "final": {"max_ms": 200, "proximity_reduction": 0.5},
               "marcador": {"max_ms": 300, "proximity_reduction": 0.6}},
  "anti_oscillation_factor": 0.5,
  "min_progress": {"ex": 0.03, "proximity": 0.02},
  "reinforcement_factor": 1.5,
  "overshoot": {"min_proximity": 0.75, "min_drop": 0.05},
  "en_rango": {"ex_tolerance": 0.08, "min_degree": 0.5},
  "resolution_fraction": 0.5,
  "universe_points": 201
}
```

| Clave | Rango validado |
|---|---|
| términos | 4 números finitos ordenados dentro del universo, soporte no vacío, cobertura y solapamiento ≥ 0,2; lados de `ex` sin cruzar 0 |
| `dead_zone.enter` < `dead_zone.exit` | [0, 1] |
| `negligible_fraction` | [0, 1) |
| `profiles.*.max_ms` | entero 50–700 |
| `profiles.*.proximity_reduction` | [0; 0,9] |
| `anti_oscillation_factor` | [0,1; 1] |
| `min_progress.ex`, `.proximity` | (0, 1] |
| `reinforcement_factor` | [1, 3] |
| `overshoot.min_proximity` / `.min_drop` | [0, 1] / (0, 1] |
| `en_rango.ex_tolerance` / `.min_degree` | [0, 1] / (0, 1] |
| `resolution_fraction` | (0, 1] |
| `universe_points` | entero 141–2001 |
| `calibrated` | booleano (solo se pone `true` tras calibración física documentada) |

`default_config()` es JSON puro y es una sección `fuzzy` válida para `app/autonomy_config.py`
(probado). La sección no admite claves con nombres de secreto (lo impone `autonomy_config`).

## 9. Conexión con el Runner (M5/M6)

```python
from ai.fuzzy import FuzzyController
fuzzy = FuzzyController(autonomy_cfg["fuzzy"])   # se inyecta en el Runner como `fuzzy`
out = fuzzy(FuzzyInput(profile=decision.profile, ex=target.ex, proximity=proximidad,
                       caps=decision.caps,
                       min_effective_ms={p: tabla.min_effective_ms(p)
                                         for p in tabla.usable_patterns()},
                       last=ultimo_movimiento))
if out.status == "mover":
    port.submit_drive(out.motion.pattern, out.motion.ms)
```

Lo que el Runner debe aportar (no lo hace M3): la proximidad normalizada a partir de
`size_norm`/`grip` (calibración pendiente), el `LastMotion` con `ex_after`/`proximity_after`
observados en un fotograma válido posterior al pulso (o `None` si no hubo evidencia visual), y la
tabla de pulsos con solo los patrones utilizables. Registrar `out.to_jsonable()` en `CycleRecord`.

## 10. Qué NO está calibrado

- **Todos** los parámetros de §2, §7 y §8 (puntos de las funciones, umbrales, topes, factores).
- El **sentido real** de cada patrón (`SIGN_TO_PATTERN`), que depende del montaje de la cámara y
  del cableado de motores (P0, rueda que gira al encender, sigue abierto).
- Las **magnitudes físicas**: este módulo trabaja en `ex` normalizado, proximidad en [0, 1] y
  milisegundos acotados. La relación ms ↔ desplazamiento la aporta la tabla de pulsos medida (M7a);
  no se extrapola linealmente. Ningún resultado de este módulo es una prueba física.

## 11. Curvas para el informe

```powershell
C:\RobotInteligente4WD\.venv\Scripts\python.exe scripts\export_fuzzy_curves.py
# opciones: --output DIR, --config fuzzy.json, --max-ms 700, --min-effective-ms 50
```

Escribe en `evidencias/fase06_M3/curvas/` (solo dentro de ese directorio): `pertenencias_*.csv/.svg`
(ex, proximidad, duración), `superficie_<perfil>.csv/.svg` (estado, patrón, ms y centroide sobre
la rejilla 81 × 41 de ex × proximidad), `superficie.json` y `manifiesto.json` con SHA-256. Es
reproducible byte a byte (sin marcas de tiempo; probado). Las superficies usan topes y mínimos
**sintéticos de ilustración**, no la tabla medida. `--config` nunca acepta `config.local.json`.

## 12. Sustitución del `Protocol` anterior

`ai/fuzzy.py` contenía solo `class FuzzyControl(Protocol): def decide(observation) -> Command`,
que no correspondía a los contratos v1. `git grep FuzzyControl` (29/11/2026, base `e3bd85a`)
mostró que nadie lo usaba: solo lo mencionan `docs/ARQUITECTURA.md` (línea 26) y el prompt de M3.
Se reemplazó por `FuzzyController`. La mención de `docs/ARQUITECTURA.md` queda desactualizada y no
se edita aquí (no es archivo de M3): corresponde a M6 al integrar.

## 13. Niveles de evidencia

| Afirmación | Nivel |
|---|---|
| Mamdani mín/máx + centroide, duración continua | implementado · probado por propiedades |
| Nunca 0 ms, nunca fuera de [50, 700] ni sobre el tope; patrón ∈ permitidos ∩ medidos | probado por propiedades (rejilla de 54 432 combinaciones) |
| Signo nunca invertido (respecto a `SIGN_TO_PATTERN`) | probado por propiedades |
| Duración no creciente con la proximidad (alcance de §6.1) | probado por propiedades |
| Estados y ajustes | probado con casos explícitos |
| Histéresis, anti-oscilación, resolución y convergencia | probado con modelo numérico de prueba |
| Sentido físico de los patrones, magnitudes, convergencia real | **pendiente** (pruebas físicas) |
