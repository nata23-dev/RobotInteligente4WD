# PROMPT M3 — Lógica difusa Mamdani con duración continua de pulso

> Un agente = un worktree = una rama. Módulo de **lógica pura**: sin E/S, sin hardware, sin reloj, sin OpenCV. Se desarrolla en paralelo con M4 (heurística) y M5 (Runner); no depende de ellos.

---

## 0. Rol y propósito

Eres un ingeniero sénior de Python, control difuso y robótica móvil. En **Robot Inteligente 4WD** (proyecto de Inteligencia Artificial; los motores **no tienen PWM de velocidad**, solo giran en un sentido o no giran) vas a implementar el **controlador difuso** que decide **qué patrón de movimiento** y **cuántos milisegundos** debe durar el pulso siguiente, a partir de lo que ve la cámara.

Esto es el tema de **lógica difusa** de la materia: debe participar de verdad en el funcionamiento del robot y ser explicable (reglas, pertenencias, traza, curvas). No es un "if/else" disfrazado: la duración sale del **centroide** de un consecuente agregado y **varía de forma continua** con las entradas.

Regla de oro: **nunca se emite un pulso de 0 ms ni fuera de [50, 700] ms ni por encima del tope de la etapa**, y no moverse es un resultado explícito (`zona_muerta`, `en_rango`, `precision_insuficiente`, `sin_datos`), jamás un pulso de relleno.

## 1. Contexto

- Rama nueva: **`feat/fase-06-difusa`**, desde `origin/feat/fase-04-base` (SHA vigente `ff98dfd` o posterior; repórtalo). Worktree:
```powershell
cd C:\RobotInteligente4WD
git fetch origin
git worktree add C:\RobotInteligente4WD_wt\M3 -b feat/fase-06-difusa origin/feat/fase-04-base
```
- Lee **antes de programar**: `CLAUDE.md`; `docs/CONTRATOS_INTEGRACION.md` (normativo; **contratos v1 congelados**, no los cambies); `docs/plan/PLAN_TECNICO_INTEGRADO_FASES_04_09.md` **§3.4 y M3**; `app/contracts.py` (`FuzzyInput`, `FuzzyOutput`, `FuzzyTrace`, `RuleFiring`, `MotionRequest`, `MotionCaps`, `LastMotion`, `CORE_PATTERNS`, `PROFILES`, `FUZZY_STATUSES`, `PULSE_MS_MIN/MAX`); `app/pulse_table.py` (solo para entender de dónde sale `min_effective_ms`); `app/autonomy_config.py` (sección opaca `fuzzy`).
- Estado actual de `ai/fuzzy.py`: solo un `Protocol` vacío (`FuzzyControl.decide(observation) -> Command`) que **no** corresponde a los contratos v1 y que nadie usa salvo mención en `docs/ARQUITECTURA.md`. Compruébalo con `git grep`. Reemplázalo por la implementación nueva y deja una nota en tu documento; no dejes código muerto que contradiga los contratos.
- Python 3.12; intérprete `C:\RobotInteligente4WD\.venv\Scripts\python.exe`; **sin dependencias nuevas** (se permite NumPy, que ya es dependencia; no se permiten scikit-fuzzy ni similares). Suite `unittest`; **línea base 447 pruebas en verde en `feat/fase-04-base`**: verifícalo antes de editar y repórtalo. Comentarios y mensajes en español. No leas `config.local.json`; todo con datos sintéticos.

## 2. Propiedad de archivos

Eres **único dueño** de: `ai/fuzzy.py`, `ai/fuzzy_rules.py` (nuevo), `scripts/export_fuzzy_curves.py` (nuevo), `tests/test_fuzzy.py` (y `tests/test_fuzzy_*.py`), `docs/LOGICA_DIFUSA.md` (nuevo).
**Prohibido tocar:** `app/**` (contratos, configuración, tabla de pulsos), `ai/heuristics.py`, `ai/percept.py`, `control/**`, `ui/**`, `dataset/**`, `simulation/**`, firmware, `ESTADO_PROYECTO_ROBOT_INTELIGENTE.md`. Si necesitas un cambio ajeno, **repórtalo**, no lo hagas.

## 3. Interfaz (la fija el Runner de M5; no la cambies)

```python
class FuzzyController:
    def __init__(self, config: Mapping | None = None): ...   # sección 'fuzzy' de autonomy.local.json; None/{} ⇒ valores por defecto
    def __call__(self, fuzzy_input: FuzzyInput) -> FuzzyOutput: ...  # pura, determinista, sin estado interno
def default_config() -> dict          # valores iniciales, TODOS marcados "calibrated": False
def validate_config(cfg) -> dict      # ValueError en español con la clave exacta; JSON puro, sin secretos
```
- **Pureza:** misma entrada ⇒ misma salida (bit a bit). Sin `time`, sin `random`, sin I/O, sin hilos, sin variables globales mutables. Todo el contexto temporal viene en `FuzzyInput.last`.
- La sección opaca `fuzzy` ya existe vacía en `app/autonomy_config.py` (`{}`); **tú defines su significado** en `ai/fuzzy_rules.py::validate_config`. No modifiques `autonomy_config.py`.

## 4. Diseño exigido (Mamdani + centroide, plan §3.4)

**Entradas** (de `FuzzyInput`): `ex` ∈ [−2, 2] (negativo = objeto a la izquierda del objetivo de la garra), `proximity` ∈ [0, 1] o `None` (0 lejos … 1 en rango), `profile` (uno de `PROFILES`), `caps` (`max_ms`, `allowed_patterns`), `min_effective_ms` (mapeo patrón→ms **solo de patrones con medición utilizable**), `last` (`LastMotion` o `None`).

**Variables lingüísticas y universos** (valores iniciales sugeridos; todos configurables y "sin calibrar"):
- `ex` (|ex| y signo): `izq_lejos`, `izq_cerca`, `centrado`, `der_cerca`, `der_lejos`; funciones triangulares/trapezoidales con **cobertura completa** del universo [−2, 2] y solapamiento ≥ 0,2 entre términos adyacentes.
- `proximity`: `lejos`, `media`, `cerca`, `en_rango`; cobertura completa de [0, 1].
- Salida `duracion` sobre el universo discretizado **[0, tope efectivo]** (≥ 141 puntos): `muy_corta`, `corta`, `media`, `larga`. Los términos se **escalan al tope** (`caps.max_ms` reducido por perfil y proximidad), no son milisegundos fijos.

**Inferencia:** AND = mínimo, implicación = mínimo (recorte), agregación = máximo, **defuzzificación por centroide** sobre el universo discretizado. El **patrón** se elige por la activación acumulada de las reglas que lo proponen (`pattern_scores`); la **duración** es el centroide del consecuente agregado **del patrón ganador**. No se selecciona entre duraciones fijas. Empates de patrón: criterio determinista documentado (p. ej. orden de `CORE_PATTERNS`).

**Base de reglas** (`ai/fuzzy_rules.py`, con `rule_id` estable, ≤ 64 caracteres, y tabla legible en `docs/LOGICA_DIFUSA.md`; mínimo ~20 reglas):
- Corrección lateral/angular según `ex` y perfil: en `busqueda`/`reconocimiento`/`alineacion` con |ex| grande → giro (`girar_izquierda`/`girar_derecha`); con |ex| pequeño → desplazamiento lateral fino (`izquierda`/`derecha`) **si el patrón está permitido**; el mapeo signo→patrón se declara en **una única tabla** (`SIGN_TO_PATTERN`) y se documenta como **pendiente de verificación física** (el sentido real de cada patrón se comprueba en pruebas físicas, no aquí).
- Avance según proximidad: `lejos`⇒`adelante` con duración mayor; `media`⇒corta; `cerca`⇒muy corta; `en_rango`⇒sin movimiento.
- `atras` solo para recuperar sobrepaso (`last` con proximidad que superó el rango o `ex` que cambia de signo con proximidad alta).
- **Progresividad:** las reglas acortan al aumentar la proximidad; el tope efectivo por perfil **decrece con la proximidad** (perfiles `aproximacion`/`final` más conservadores que `busqueda`). Perfil `marcador` usa los mismos mecanismos con sus propios topes.
- El perfil limita qué patrones pueden dispararse (p. ej. en `final` solo `adelante` corto y correcciones finas).

**Duración efectiva (orden exacto; cada ajuste va a `FuzzyTrace.adjustments` con nombre fijo):**
1. `ms_crudo = centroide`.
2. Se limita a `caps.max_ms` y al tope por perfil/proximidad ⇒ ajuste `limitado_por_tope`.
3. Se descartan patrones que no estén en `caps.allowed_patterns` **o** no figuren en `min_effective_ms` (sin medición no se mueve ese patrón). Si no queda ningún patrón candidato ⇒ `sin_datos` (ajuste `sin_patron_utilizable`).
4. Si `ms_crudo < fracción_despreciable × min_efectivo(patrón)` ⇒ `zona_muerta`.
5. Si `ms_crudo < min_efectivo(patrón)` y `min_efectivo ≤ tope efectivo` ⇒ se **eleva** al mínimo efectivo (ajuste `elevado_a_minimo_efectivo`).
6. Si `min_efectivo > tope efectivo` ⇒ **no se mueve**: `precision_insuficiente` (la duración **nunca se infla** por encima del tope).
7. Redondeo a entero y validación final en `MotionRequest` (50–700). **Nunca 0.**

**Estados de salida (`FUZZY_STATUSES`):** `mover` ⇔ `motion is not None`; `zona_muerta` (error bajo el umbral de entrada y sin avance pendiente); `en_rango` (proximidad en `en_rango` y |ex| dentro de tolerancia, perfiles `aproximacion`/`final`/`marcador`); `precision_insuficiente`; `sin_datos` (`proximity=None` cuando el perfil la necesita, o sin patrón utilizable). En `reconocimiento`/`alineacion` la proximidad desconocida no bloquea (solo se usa `ex`).

**Histéresis y anti-oscilación (sin estado interno; solo con `FuzzyInput.last`):**
- Umbral de **entrada** a zona muerta < umbral de **salida** (si el último movimiento llegó a zona muerta, hace falta un |ex| mayor para volver a mover). Define cómo se infiere eso solo con `last` y documéntalo.
- Si el signo de `ex` se invirtió tras el pulso anterior (`last.ex_before` y `last.ex_after` con signos opuestos, es decir, sobrepaso) ⇒ se reduce el tope siguiente por un factor configurable (ajuste `anti_oscilacion`).
- Si el pulso anterior no produjo cambio apreciable (`|ex_after − ex_before|` por debajo de `min_progress`) ⇒ se permite subir un escalón hasta el siguiente nivel **sin superar nunca el tope** (ajuste `refuerzo_sin_efecto`); documenta el límite para no escalar sin fin (el Runner ya aborta tras `max_no_effect`).

**Traza (`FuzzyTrace`)** completa y reproducible: `memberships` (variable→término→grado de **todas** las variables), `fired_rules` (`RuleFiring` con grados de cada antecedente, fuerza y consecuente, **solo reglas con fuerza > 0**, ordenadas por `rule_id`), `pattern_scores`, `centroid_ms` (crudo, antes de ajustes; `None` si no hubo agregado), `aggregated_summary` (valores numéricos: área, pico, soporte), `adjustments` (tupla de nombres fijos). Debe poder serializarse con `to_jsonable()` sin errores.

## 5. Configuración (`fuzzy` en `autonomy.local.json`)
`validate_config`/`default_config` cubren: puntos de las funciones de pertenencia, umbrales de zona muerta (entrada/salida), `negligible_fraction`, topes por perfil, reducción del tope por proximidad, factor anti-oscilación, `min_progress`, resolución del universo, tolerancia de `en_rango`, y la tabla `SIGN_TO_PATTERN` solo como constante de código (no editable por JSON). Todo valor numérico se valida (tipo, finitud, rango, orden de los puntos de cada función, cobertura completa). `default_config()["calibrated"] is False`; el documento debe decir que **son valores iniciales de diseño, no mediciones**. Una configuración inválida lanza `ValueError` con la clave exacta y nunca se corrige en silencio.

## 6. Pruebas obligatorias (`tests/test_fuzzy.py`)
1. **Pertenencias:** cobertura completa de los universos; suma de grados > 0 en toda la rejilla; solapamiento; valores en [0, 1]; simetría de `ex` donde corresponda.
2. **Reglas:** `rule_id` únicos; toda regla referencia términos existentes; tabla de reglas esperada (un caso por regla clave).
3. **Propiedades sobre rejilla** (ex × proximidad × perfil × caps; ≥ 5 000 combinaciones deterministas, sin `random` o con semilla fija):
   - el patrón siempre ∈ `caps.allowed_patterns` ∩ `min_effective_ms`;
   - signo correcto: `ex < 0` ⇒ patrón del lado izquierdo, `ex > 0` ⇒ derecho (según `SIGN_TO_PATTERN`), nunca el contrario;
   - `ms` ∈ [`min_efectivo`, tope efectivo] ∩ [50, 700] siempre que `status == "mover"`;
   - **la duración no crece con la proximidad** (a igual `ex`, perfil y topes), con tolerancia de redondeo de 1 ms;
   - **continuidad:** a lo largo de una barrido fino de `ex` hay **más de tres** duraciones distintas y la duración es monótona por tramos; ninguna discontinuidad mayor que `salto_max` salvo en los umbrales de estado documentados;
   - determinismo: dos llamadas idénticas dan `FuzzyOutput` iguales; la entrada no se muta;
   - rendimiento: mediana de 200 llamadas < 5 ms (usa mediana, no máximo, para evitar falsos fallos).
4. **Estados:** casos explícitos de `zona_muerta`, `en_rango`, `precision_insuficiente` (con `min_effective_ms` mayor que el tope), `sin_datos` (sin proximidad en perfil que la requiere; sin patrones utilizables).
5. **Ajustes:** `elevado_a_minimo_efectivo`, `limitado_por_tope`, `anti_oscilacion`, `refuerzo_sin_efecto`, cada uno con su caso y comprobando que figura en la traza.
6. **Histéresis:** entrada/salida de zona muerta con `last`; una secuencia simulada de pulsos (modelo numérico trivial del efecto en `ex` definido **dentro de la prueba**) converge sin oscilar más de N cambios de signo.
7. **Traza:** campos completos, reproducible, `to_jsonable()` serializable con `json.dumps`, sin credenciales.
8. **Configuración:** válida por defecto; inválida (NaN, rangos desordenados, términos faltantes, cobertura incompleta) rechazada con la clave.
9. **Independencia:** el módulo **no importa** `cv2`, `hardware`, `control`, `ui`, `ai.heuristics`, `ai.percept` ni `app.autonomy_config` (compruébalo con una prueba que inspeccione las importaciones).
10. **Regresión:** toda la suite existente en verde (447 pruebas + las nuevas); no elimines ni debilites ninguna.

## 7. Script de curvas (`scripts/export_fuzzy_curves.py`)
Genera, sin dependencias nuevas, para el informe de la materia: CSV de las funciones de pertenencia de cada variable; CSV/JSON de la **superficie de control** (duración y patrón sobre la rejilla ex × proximidad para cada perfil); y **SVG escritos como texto** (pertenencias y una vista de la superficie). Salida por defecto en `evidencias/fase06_M3/curvas/` (carpeta que no se versiona si el auditor lo exige; revisa `scripts/audit_publication.py`). Debe ser reproducible y no escribir fuera del directorio indicado.

## 8. Documentación (`docs/LOGICA_DIFUSA.md`, español)
Variables y universos, términos con sus parámetros, tabla de reglas completa, procedimiento de inferencia con un ejemplo numérico resuelto a mano y su traza, tabla de ajustes y de estados, histéresis, **qué NO está calibrado** (todos los parámetros; el sentido real de cada patrón; las magnitudes físicas), cómo se conectará al Runner (`FuzzyController` se inyecta como `fuzzy`) y cómo reproducir las curvas.

## 9. Restricciones
Sin dependencias nuevas, sin red, sin hardware, sin firmware. No inventes mediciones ni distancias físicas: este módulo trabaja en unidades normalizadas y milisegundos acotados; la relación ms↔desplazamiento real la aporta la tabla de pulsos medida (M7a) y su validez física se verifica en pruebas físicas posteriores. No extrapoles linealmente. No cambies los contratos.

## 10. Git y evidencias
Suite completa antes y después (`scripts\check_software.py --output evidencias\fase06_M3\final_checks`), `compileall`, `pip check`, `scripts/audit_publication.py`. Un solo commit en español (sugerido: `feat: controlador difuso Mamdani con duracion continua`), sin force push, sin tocar `main`. Publica solo `feat/fase-06-difusa` si todo pasa; si no puedes publicar, déjala local e indícalo (el usuario ejecuta el `git push`).

## 11. Criterios de aceptación
- [ ] `FuzzyController` puro y determinista; contratos v1 sin cambios.
- [ ] Mamdani (mín/máx) + centroide sobre universo discretizado; duración continua (> 3 valores, monótona por tramos).
- [ ] Nunca 0 ms, nunca fuera de [50, 700], nunca sobre el tope; ajustes registrados en la traza.
- [ ] Estados `zona_muerta`/`en_rango`/`precision_insuficiente`/`sin_datos` probados; patrones restringidos a `allowed_patterns` ∩ `min_effective_ms`.
- [ ] Histéresis y anti-oscilación probadas.
- [ ] Configuración validada; todo marcado "sin calibrar".
- [ ] Curvas exportables; documento completo.
- [ ] Suite 447 + nuevas en verde; `compileall`/`pip check`/auditor limpios; `git diff` solo en tus archivos.

## 12. Informe final obligatorio
1. SHA base, SHA del commit, rama, worktree, `git status`. 2. Archivos creados/modificados con líneas. 3. Suite antes/después, `compileall`, `pip check`, auditor. 4. Verificación de `git grep` sobre `FuzzyControl` y qué hiciste con él. 5. Tabla de reglas final y parámetros por defecto. 6. Decisiones y desviaciones justificadas (histéresis sin estado, mapeo signo→patrón). 7. Nivel de evidencia de cada afirmación (*implementado / probado por propiedades / probado con modelo numérico de prueba / pendiente*); **no afirmes nada físico**: el sentido real de los patrones y las magnitudes están pendientes de pruebas físicas. 8. Interfaz que M5/M6 deben cablear (`FuzzyController(config)(FuzzyInput)`), y qué claves de `fuzzy` se espera en `autonomy.local.json`.
