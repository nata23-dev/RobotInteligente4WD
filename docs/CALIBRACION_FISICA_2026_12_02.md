# Calibración física del 02/12/2026 — M7a

Los datos proceden del operador del proyecto: regla/cinta, una persona, superficie plana sin cuadrícula certificada y baterías recién usadas. No se registró una medida de batería; el JSON dice `battery_note: "no registrada"`. Resolución declarada: 0,5 cm / 1°; umbral del proyecto: 0,5 cm / 2°. No hubo validación física en lazo cerrado. Los motores no tienen PWM de velocidad: los estados −1/0/+1 indican dirección; el control fino es la duración de 50–700 ms. Orden de ruedas: FL, FR, RL, RR.

## Procedimiento y trazabilidad

El operador ordenó pulsos manuales y midió la traslación hacia el lado nombrado y, donde existe cifra, el desvío. Para giros contó cuántos pulsos iguales completaban aproximadamente 90°: no usó transportador. A 380 ms declaró varias repeticiones con 90° por un pulso; el CSV conserva tres registros declarados, sin inventar más repeticiones. A 350 ms solo describió que faltaba para 90°: esas cuatro filas no generan puntos.

El CSV versionado conserva las cifras suministradas. Sus 28 filas de giro se reasignaron a la nomenclatura física corregida el 2026-12-02; cada nota conserva el rótulo original mediante `medido_con_rotulo_antiguo=`. No es una medición nueva. Adelante 350 ms: la entrada con coma 23,5 se había normalizado por el operador a 23.5; adelante 200 ms repetición 1: 13.54 se normalizó a 13.5 por la resolución real declarada. El script rechaza comas decimales nuevas: no las corrige silenciosamente.

`scripts/pulse_calibration.py` valida filas, agrupa por patrón/duración, exige n≥3 y calcula media y desviación muestral. Para giros usa 90/N; la incertidumbre es el máximo entre dispersión y semiancho de cuantización (90/(N−0,5)−90/(N+0,5))/2. Para N=1 con nota de ángulo directo usa 2×resolución=2°. Giro derecho 200 ms es una cota inferior por “se pasa poco”; no un ángulo directo medido. Los mínimos efectivos exigen que ese punto y todos los posteriores tengan media ≥ max(umbral, 2×resolución), es decir 1 cm / 2°. Atrás carece de datos y queda no utilizable. No se extrapola.

El JSON se valida antes de reemplazar, se escribe mediante temporal y reemplazo atómico y se vuelve a cargar con `PulseTable.load`. No se sobrescribe sin `--force`. La prueba de integridad compara los bytes regenerados con el archivo versionado.

## Resultados calculados

Las tablas siguientes se generan desde el CSV con las mismas funciones del script; no son transcripciones manuales. Desviación (`std`) no equivale a error de medida certificado. n=3 y std=0 no demuestran repetibilidad.

| Patrón | ms | n | Media | std | Deriva media ± std (cm) | Mínimo efectivo (ms) |
|---|---:|---:|---:|---:|---|---:|
| adelante (cm) | 50 | 3 | 2.133333 | 0.230940 | no medida | 50 |
| adelante (cm) | 100 | 3 | 6.333333 | 0.288675 | no medida | 50 |
| adelante (cm) | 200 | 3 | 13.500000 | 0.000000 | no medida | 50 |
| adelante (cm) | 350 | 3 | 23.566667 | 0.115470 | no medida | 50 |
| atras | — | — | sin datos | — | no medida | null |
| izquierda (cm) | 50 | 3 | 0.833333 | 0.288675 | 1.000000 ± 0.000000 | 100 |
| izquierda (cm) | 100 | 3 | 1.733333 | 0.461880 | 2.000000 ± 0.500000 | 100 |
| izquierda (cm) | 200 | 3 | 4.166667 | 1.258306 | 5.000000 ± 0.500000 | 100 |
| izquierda (cm) | 350 | 3 | 8.166667 | 1.040833 | 7.500000 ± 1.500000 | 100 |
| derecha (cm) | 50 | 3 | 0.500000 | 0.000000 | no medida | 100 |
| derecha (cm) | 100 | 3 | 1.400000 | 0.655744 | no medida | 100 |
| derecha (cm) | 200 | 3 | 5.000000 | 0.000000 | no medida | 100 |
| derecha (cm) | 350 | 3 | 11.000000 | 0.000000 | no medida | 100 |
| girar_izquierda (deg) | 50 | 3 | 9.000000 | 0.451128 | no medida | 50 |
| girar_izquierda (deg) | 100 | 3 | 22.500000 | 2.857143 | no medida | 50 |
| girar_izquierda (deg) | 200 | 3 | 45.000000 | 12.000000 | no medida | 50 |
| girar_izquierda (deg) | 380 | 3 | 90.000000 | 2.000000 | no medida | 50 |
| girar_derecha (deg) | 50 | 3 | 10.000000 | 0.557276 | no medida | 50 |
| girar_derecha (deg) | 100 | 3 | 22.500000 | 2.857143 | no medida | 50 |
| girar_derecha (deg) | 200 | 3 | 45.000000 | 12.000000 | no medida | 50 |
| girar_derecha (deg) | 380 | 3 | 90.000000 | 2.000000 | no medida | 50 |

La salida textual íntegra está en [calibracion_pulsos.txt](../evidencias/fase08b_M7a/calibracion_pulsos.txt). La deriva no medida permanece `null`; al simular se integra como cero y se registra `deriva_no_medida`, sin cambiar la condición de movimiento efectivo.

## Convención de signos

La medida es positiva hacia el lado nombrado. En adelante y atrás, desvío positivo significa hacia la derecha del robot mirando al frente; negativo, izquierda. En ambos laterales, desvío positivo significa avance; negativo, retroceso. Vacío nunca significa cero.

En `apply_drive`, adelante usa left=drift: la tabla debe guardar −desvío. Atrás usa left=−drift: guarda +desvío. Izquierda y derecha usan forward=drift: guardan +desvío. Cuatro pruebas contra el mundo simulado verifican estas relaciones. Los giros no tienen deriva medida.

## Observaciones y límites del chasis

- Izquierda es diagonal: a 200 ms, avance medio 5 cm frente a lateral medio 4,166667 cm (aproximadamente 1,2 veces); no se aproxima a un lateral puro.
- Derecha a 200/350 ms presenta yaw: la parte delantera gira más. A 350 ms la rueda trasera derecha queda aproximadamente 5 cm atrás; esa cifra no es desvío del centro y no se transforma en deriva.
- Esa rueda coincide con la de P0. No existe evidencia de causalidad y no se atribuye una causa.
- Derecha 200 y 350 ms tienen tres cifras idénticas: hace falta confirmar que fueron mediciones independientes; es advertencia, no error de CSV.
- No se midieron atrás ni la deriva de adelante/derecha. El yaw observado tampoco tiene medida angular.
- Una persona, n=3, una superficie no certificada, resolución limitada y giros por conteo no constituyen validación definitiva ni garantizan comportamiento con otra batería/carga.

## Nombres de giro y diagonales

El operador observó que `girar_izquierda` dejaba el frente mirando a su derecha (horario) y viceversa. Con adelante=[−1,+1,−1,+1], las izquierdas avanzan con −1 y las derechas con +1. El arreglo antiguo [−1,−1,−1,−1] hace avanzar las izquierdas y retroceder las derechas: horario. Se intercambiaron ambos arreglos en Python, configuración compartida y ejemplo público. No se cambiaron firmware, nombres, simulador ni SIGN_TO_PATTERN.

La carga migra solo la pareja antigua completa, en memoria y con advertencia de log. Una pareja parcial/personalizada se conserva con advertencia; la pareja nueva no cambia. No hay escritura hasta Guardar. El log existente de aplicación recoge esos avisos. La observación física del error es del operador; el código corregido exige la prueba posterior de sentidos antes de considerarse validado físicamente.

### Reasignación de las mediciones a los nombres corregidos — M7a-FIX

Las mediciones preceden al intercambio de arreglos del commit `a14ed9e`.
El antiguo `girar_izquierda` usaba [−1,−1,−1,−1] y producía giro horario;
ese mismo arreglo se llama ahora `girar_derecha`. El antiguo `girar_derecha`
usaba [1,1,1,1] y producía giro antihorario; ahora se llama `girar_izquierda`.
Por tanto, las cifras deben seguir al arreglo que las produjo: izquierdo/antihorario
9° por pulso de 50 ms; derecho/horario 10°. La cota inferior de 200 ms
corresponde ahora a `girar_derecha`. Se intercambiaron todas las filas de giro,
incluidas las de 350 ms sin cifra y las de 380 ms, sin alterar sus demás campos;
se antepuso el rótulo antiguo en cada nota. La cota se genera desde las filas
con «se pasa poco», sin fijar en código su patrón o duración.

Esta reasignación es una consecuencia lógica de la observación física previa
del operador y está implementada y probada con fixtures; no requiere inventar
otra medición. La confirmación física posterior del sentido corregido y la
coherencia de 9°/10° a 50 ms **sigue pendiente del operador**, conforme al plan.

**Discrepancia del prompt en diagonales:** los arreglos reales de laterales son izquierda=[1,1,−1,−1] y derecha=[−1,−1,1,1], no los cuatro signos positivos citados en ese apartado. En términos de ruedas que avanzan, un frontal izquierdo usaría FR y RL (máscara [0,1,1,0]); aplicando las polaridades actuales corresponde a [0,1,−1,0], hoy nombrado frontal derecho. El frontal izquierdo actual [−1,0,0,1] usa FL y RR. Es una sospecha de inversión revisada por código, sin medición física; no se alteraron ni se usaron diagonales en autonomía.

## Base, garra y alcance

Las referencias viven en `calibration/medidas_fisicas.json`, con lector validado de solo lectura. Base: centro/HOME 75°, derecho 35° (fuera del campo de cámara, permite despejarla), límite físico izquierdo 90°; mayor ángulo, más a la izquierda. El máximo por defecto y el rango simulado son 90°. La validación conserva el máximo duro de firmware de 115° si se establece explícitamente. Cargar el antiguo valor exacto 115 lo migra en memoria a 90 con log; otros máximos se respetan y los superiores al límite físico observado generan advertencia. Los controles/presets se acotan al rango configurado. No se modificó el firmware.

Contactos ordenados: cubo 45°, cilindro 48°, prisma triangular 47°. Garra de firmware: 35° cierre total, 60° HOME/abierta. Un contacto no confirma agarre ni mide posición. `heuristic.grip_contact_deg` permite configurar un mapa por figura; si falta, la integración carga las referencias versionadas. Los valores privados explícitos (incluido null/mapa vacío) mandan. `grip_squeeze_deg` es entero 0–5, por defecto 0, **no validado físicamente**. Cierre=contacto−apriete, siempre 35–60° y menor que apertura. Sin contacto de la figura se conserva `grip_plan`; en real un plan nulo exige espera explícita. Cerrar 38° sigue siendo un ejemplo de simulación rotulado.

El alcance reportado es 16 cm desde las ruedas delanteras y 10 cm desde la cámara. No se usó para inventar geometría visual. No se modificaron x_target, size_norm_*, grip_roi ni banderas de calibración. Las advertencias `agarre_sin_calibrar` y `x_objetivo_nulo` continúan. El simulador usa el contacto de la figura dentro de su zona de agarre; esa zona, proyección y geometría siguen siendo ficticias. En el diagnóstico ejecutado de error de clasificación, un cubo etiquetado como cilindro recibió 48° y no quedó sujeto (cubo: 45°); el Runner abortó por objeto no visible en garra. El fixture histórico de destinos conserva explícitamente cierre ficticio 38° mediante contacto null para mantener su objetivo y sus aserciones.

## Ensayo N2 — evidencia exclusiva de simulación

Reejecutado tras M7a-FIX, con semilla 0, tabla reasignada y los mismos ejemplos, reglas, topes y compuertas. Los cinco ciclos completaron. El mundo y el controlador usan la misma tabla medida; cámara, geometría y clasificador siguen simulados.

- **cilindro/rojo**: completado, entregas {'1': 'Cilindros'}; pulsos de rueda 15 → 15; sobrepasos 0 → 0; tiempo de ejecución 9.39 → 9.28 s. Actuaciones por etapa: `{"alinear": 1, "aproximar": 5, "recoger": 3, "transportar": 9, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 3, "transportar/derecha": 3, "transportar/adelante": 6}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cilindro_rojo.json).
- **cubo/azul**: completado, entregas {'1': 'Cubos'}; pulsos de rueda 17 → 17; sobrepasos 0 → 0; tiempo de ejecución 10.45 → 10.28 s. Actuaciones por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_azul.json).
- **cubo/rojo**: completado, entregas {'1': 'Cubos'}; pulsos de rueda 17 → 17; sobrepasos 0 → 0; tiempo de ejecución 10.86 → 10.27 s. Actuaciones por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_rojo.json).
- **cubo/verde**: completado, entregas {'1': 'Cubos'}; pulsos de rueda 17 → 17; sobrepasos 0 → 0; tiempo de ejecución 10.36 → 10.3 s. Actuaciones por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_verde.json).
- **prisma_triangular/rojo**: completado, entregas {'1': 'Prismas triangulares'}; pulsos de rueda 19 → 18; sobrepasos 2 → 1; tiempo de ejecución 10.77 → 10.28 s. Actuaciones por etapa: `{"alinear": 1, "aproximar": 6, "recoger": 3, "transportar": 11, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 4, "transportar/girar_derecha": 1, "transportar/girar_izquierda": 1, "transportar/adelante": 7, "transportar/izquierda": 2}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_prisma_triangular_rojo.json).

El campo histórico `pulsos_por_etapa` del Runner incluye tres órdenes de recogida y una de depósito, además de los pulsos de motor. Buscar/reconocer/verificar no emitieron pulsos de rueda en esta escena con objetivo inicialmente visible. No hubo `precision_insuficiente` ni `sin_efecto` en ninguna de las cinco corridas.

La comparación de todos los `MotionEffect` es idéntica para cubos y cilindro: no usaron giros y las traslaciones no cambiaron. Sus diferencias de tiempo son de ejecución en tiempo real; no indican mejora física ni cambio de efecto calibrado. El prisma sí usa ambos giros. Su primera divergencia está en el giro izquierdo de 73 ms: la media interpolada cambia de 15,75° a 15,21°, y el efecto simulado con ruido de 14,195487850614565° a 13,710041192905141°. La modificación de la pose cambia decisiones y duraciones posteriores; transporte pasa de 12 a 11 pulsos de rueda, con un avance menos y sin el segundo sobrepaso lateral de la corrida anterior. La secuencia de muestreo de ruido también cambia después de divergir las órdenes. No se ajustó ningún ejemplo ni regla para obtenerlo.

El único `sobrepaso` actual del prisma ocurre durante transporte tras el giro derecho de 147 ms (delta visual ex=−1,3270046359216172), que ya existía antes. El ciclo completa mediante las correcciones permitidas. Atrás sigue sin datos utilizables: este resultado no prueba recuperación medida mediante retroceso ni robustez física ante otros sobrepasos. Las derivas no medidas se integran como cero solo en simulación y se rotulan `deriva_no_medida`.

La evidencia detallada antes/después está en [comparacion_simulacion.json](../evidencias/fase08b_M7a/fix_giros/comparacion_simulacion.json); las salidas reales del conversor están en [antes.txt](../evidencias/fase08b_M7a/fix_giros/antes.txt) y [despues.txt](../evidencias/fase08b_M7a/fix_giros/despues.txt). La reasignación es lógica y está probada con fixtures; la confirmación del sentido físico corregido sigue pendiente del operador.

## Implementación y niveles de evidencia

- **Implementado / revisado por código / probado con fixtures:** esquema v2 compatible con v1, conversor estricto, tabla regenerable, migraciones idempotentes, límites por defecto y decisión de cierre por figura.
- **Probado físicamente por el operador:** cifras de pulsos, observación de nombres invertidos, topes/sentido de base, ángulos ordenados de contacto y alcance descritos en el prompt del 02/12/2026. Este desarrollo automatizado no accionó el robot.
- **Probado en simulación:** los ensayos N2 indicados arriba, con firmware/cámara/clasificador simulados; no miden la CNN ni el robot físico.
- **Validado definitivamente:** ninguno de estos cambios físicos ni el ciclo autónomo. Un ACK y un cierre nunca se presentan como movimiento o agarre confirmados.
- **Pendiente:** pruebas posteriores de sentidos, geometría de agarre, temporización visual, seguridad física y P0. La tabla medida satisface solo la condición de tabla; no concede permiso de hardware ni calibra settle, L_cam, reposo o agarre.

## Pruebas de software

- `M7a_baseline`: executed=887, passed=880, failures=0, errors=0, skipped=7, elapsed_s=463.031, success=true.
- `M7a_fase1`: executed=896, passed=889, failures=0, errors=0, skipped=7, elapsed_s=339.719, success=true.
- `M7a_fase2`: executed=897, passed=890, failures=0, errors=0, skipped=7, elapsed_s=344.188, success=true.
- `M7a_fase3`: executed=899, passed=889, failures=1, errors=2, skipped=7, elapsed_s=367.391, success=false.
- `M7a_fase3_repeticion`: executed=899, passed=892, failures=0, errors=0, skipped=7, elapsed_s=371.39, success=true.
- `M7a_fase4`: executed=903, passed=893, failures=2, errors=1, skipped=7, elapsed_s=361.625, success=false.
- `M7a_fase4_repeticion`: executed=903, passed=896, failures=0, errors=0, skipped=7, elapsed_s=375.312, success=true.
- `M7a_fase5`: executed=904, passed=897, failures=0, errors=0, skipped=7, elapsed_s=290.656, success=true.

Las siete omisiones corresponden a TensorFlow ausente en el entorno de aplicación. No se instalaron paquetes. La primera suite de cierre de fase 1 se interrumpió al detectar un fixture incompleto y no tiene resultado válido. Se conservan los intentos fallidos de fases 3/4 y sus reejecuciones. Véanse las evidencias aisladas de cada fase. No se debilitaron aserciones ni tiempos de seguridad.

Cierre de la entrega M7a original (9c2286a), anterior a M7a-FIX: `{"executed": 904, "passed": 897, "failures": 0, "errors": 0, "skipped": 7, "elapsed_s": 316.735, "success": true, "network_scope": "solo loopback para pruebas HTTP; cámara física bloqueada", "command": "python scripts/check_software.py --output <directorio de evidencias>"}`. Las 7 pruebas de carga del fixture restaurado pasaron antes de esta suite.

## Verificación de M7a-FIX — reasignación

La reasignación está **implementada, revisada por código y probada con fixtures**;
el sentido físico corregido sigue **pendiente de confirmación por el operador**.
La prueba cinemática usa las polaridades de avance [−1,+1,−1,+1] y comprueba los
seis nombres. Los laterales asumen rodillos Mecanum en X y no están validados
físicamente por esa prueba lógica. No se ejecutó hardware.

Pruebas específicas ejecutadas:

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_pulse_calibration tests.test_pulse_table tests.test_config
```

Resultado literal: `Ran 41 tests in 0.243s` / `OK`. Incluye integridad del JSON,
cota inferior derivada del CSV, detección de pérdida del prefijo de trazabilidad,
CSV con una sola dirección, cinemática, dos ejecuciones CLI con `--force`
idénticas y negativa CLI sin `--force`. También se ejecutaron esas comprobaciones
sobre el JSON versionado: 28 filas de giro reasignadas, 36 traslaciones intactas,
resto de campos conservados; salida 1 sin `--force`, sin alterar el destino.
Véase [verificacion.json](../evidencias/fase08b_M7a/fix_giros/verificacion.json).

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/pulse_calibration.py --force
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/run_simulated_cycle.py --all --output evidencias/fase08b_M7a/simulacion
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fix_giros
```

El comando de simulación terminó con código 0 y cinco ciclos completados.
`docs/CONTRATOS_INTEGRACION.md` no se modifica en este ajuste: no cita cifras
angulares de giro. P0, límites de pulso, reglas difusas, topes y compuertas no cambian.

Suite completa de M7a-FIX: una sola ejecución, 908 ejecutadas, 901 aprobadas, 7 omitidas; cero fallos y errores.

```text
----------------------------------------------------------------------
Ran 908 tests in 301.761s

OK (skipped=7)
```

Las siete omisiones requieren TensorFlow, ausente en el intérprete de la aplicación. No se instalaron paquetes ni fue necesario aislar pruebas inestables. Evidencia: `evidencias/software_checks/M7a_fix_giros/`.

## Comandos de verificación ejecutados — entrega M7a original

Intérprete de todas las ejecuciones: `C:\RobotInteligente4WD\.venv\Scripts\python.exe`.
Los comandos siguientes se ejecutaron desde el worktree M7a, secuencialmente.

```powershell
# Base: 887 ejecutadas, 880 aprobadas, 7 omitidas; success=true.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_baseline
# Fase 1: primera generación (sin --force; destino todavía ausente).
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/pulse_calibration.py
# 25 pruebas, OK; ampliación con readonly/carga: 32 pruebas, OK.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_pulse_table tests.test_pulse_calibration
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_pulse_table tests.test_pulse_calibration tests.test_integration_app.ConfigLoadingTest
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase1
# Fase 2: 70 pruebas, OK.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_config tests.test_contracts tests.test_collaborative_materials
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase2
# Fase 3: 51 pruebas, OK. Intento completo fallido, aisladas y repetición.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_config tests.test_dispatcher tests.test_simulation_world tests.test_collaborative_materials
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase3
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_dataset_advanced.AdvancedDatasetTests.test_duplicates_warning_optional_rejection
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_integration_ui.AutomaticTabIntegrationTest.test_window_close_stops_runner
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_integration_ui.AutomaticTabIntegrationTest.test_proposal_buttons_one_pulse_per_approval
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase3_repeticion
# Fase 4: 126 pruebas, OK. Intento completo fallido; diagnóstico y fixture aislado.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_physical_measurements tests.test_heuristics tests.test_simulation_world tests.test_integration_units tests.test_config
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase4
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_dataset_advanced.AdvancedDatasetTests.test_duplicates_warning_optional_rejection
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_external_review.OriginalIndependenceUITests.test_original_survives_perception_failure_and_expires
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_integration_cycle.HappyCycleTest.test_color_does_not_change_destination_and_misclassification_consequence
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase4_repeticion
# Fase 5: 33 pruebas, OK; cinco ciclos completados, código de salida 0.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_integration_app.ConfigLoadingTest tests.test_pulse_table tests.test_pulse_calibration
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/run_simulated_cycle.py --all --output evidencias/fase08b_M7a/simulacion
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase5
# Fase 6: se preservó la condición de archivo ausente del fixture: 7 pruebas, OK.
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_integration_app.ConfigLoadingTest
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_fase6_final
```

La primera ejecución específica de fase 1 tuvo 2 fallos en fixtures nuevos
(se corrigieron sin relajar validaciones); la revisión de salida de solo lectura
añadió una prueba real en Windows. Una suite inicial de fase 1 y la primera suite
final se interrumpieron durante revisión de fixtures, sin resultado válido.
En fase 6 se restauró expresamente el arranque sin archivo de autonomía en su prueba,
manteniendo el aislamiento por tabla ficticia solo donde corresponde. Los detalles
de ejecuciones aisladas, tiempos literales y diagnóstico están en
`evidencias/software_checks/M7a_fase3/aisladas.txt` y `M7a_fase4/aisladas.txt`.

## Pendientes físicos

1. Repetir/confirmar derecha 200 y 350 ms (valores idénticos).
2. Medir atras (4 duraciones × 3 repeticiones) y la deriva de adelante y derecha; basta añadir filas al CSV y ejecutar scripts/pulse_calibration.py --force.
3. Prueba física de nombres de giro y de sentido de los laterales (§6) con ruedas en el aire.
4. Comprobar si los patrones diagonales están invertidos (§6) antes de usarlos.
5. Validar el agarre real con cada figura (grip_squeeze_deg), x_objetivo, grip_roi y size_norm_*.
6. P0 (rueda al encender) sigue abierta; la tabla medida no la resuelve ni abre compuertas.

## Repetir el flujo

Desde este worktree, sin leer configuraciones privadas ni instalar paquetes:

```powershell
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/pulse_calibration.py --dry-run
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/pulse_calibration.py --force
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' -m unittest tests.test_pulse_table tests.test_pulse_calibration tests.test_physical_measurements tests.test_config
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/run_simulated_cycle.py --all --output evidencias/fase08b_M7a/simulacion
& 'C:\RobotInteligente4WD\.venv\Scripts\python.exe' scripts/check_software.py --output evidencias/software_checks/M7a_repeticion
```

Las regresiones del CSV actual fijan las cifras de esta sesión: si se añaden mediciones, revisar sus expectativas y la documentación con las nuevas cifras justificadas, conservando la trazabilidad; no rebajar aserciones para ocultar cambios. No ejecutar varias suites completas a la vez. Reiniciar la aplicación tras actualizar referencias versionadas; revisar advertencias y guardar solo mediante el flujo normal si se desea persistir una migración.

La deriva parcial sigue siendo null: no completar registros históricos no medidos con ceros ni con observaciones posteriores atribuidas a esas repeticiones.

## Actualización 03/12/2026 — M9: auditoría de giro y mediciones físicas de `atras`

### Auditoría de nombres de giro y consumidores

La auditoría de M9 sobre `origin/feat/fase-09-integracion` confirmó que la inversión de nombres de giro ya fue corregida en un único origen por M7a (`a14ed9e` y `3c886ec`, 2026-12-02): `app/config.py::PATTERNS` define `girar_izquierda = [1, 1, 1, 1]` (ruedas izquierdas atrás, derechas adelante ⇒ antihorario) y `girar_derecha = [-1, -1, -1, -1]` (ruedas izquierdas adelante, derechas atrás ⇒ horario), coherente con `adelante = [-1, 1, -1, 1]` y `atras = [1, -1, 1, -1]`. No existe ninguna inversión compensada en percepción (`ai/percept.py`), difusa (`ai/fuzzy_rules.py::SIGN_TO_PATTERN`), heurística (`ai/heuristics.py`), Runner (`control/autonomy.py`), simulador (`simulation/world.py`, `simulation/camera.py`, `app/live_simulation.py`) ni interfaz (`ui/tabs/manual.py`, `ui/tabs/configuracion.py`). **No se aplicó un segundo intercambio** porque revertiría la corrección de M7a. Los laterales (`izquierda`, `derecha`) siguen sin validación física de sentido y no se modificaron. La validación física posterior de los giros corregidos sigue **pendiente de la operadora**.

### Mediciones físicas de `atras` (`medido_fisicamente`, 2026-12-03, fuente: operadora)

Se incorporaron las 13 mediciones de `atras` en `calibration/mediciones_pulsos_2026-12-02.csv` (trazabilidad `medido_fisicamente;fecha=2026-12-03;fuente=operadora`) y se regeneró `calibration/pulse_table.json` respetando el esquema v2 (`source="measured"`, `date="2026-12-03"`) sin modificar `app/pulse_table.py`.

| Patrón | ms | n | Media (cm) | std (cm) | Mín (cm) | Máx (cm) | Tasa media (cm/100 ms) | Deriva | Mínimo efectivo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| atras (cm) | 50 | 3 | 1.266667 | 0.251661 | 1.0 | 1.5 | 2.53 | no medida (`null`) | 50 |
| atras (cm) | 100 | 4 | 4.825000 | 0.464579 | 4.2 | 5.3 | 4.83 | no medida (`null`) | 50 |
| atras (cm) | 200 | 3 | 12.466667 | 0.152753 | 12.3 | 12.6 | 6.23 | no medida (`null`) | 50 |
| atras (cm) | 350 | 3 | 22.400000 | 0.000000 | 22.4 | 22.4 | 6.40 | no medida (`null`) | 50 |

- **No linealidad:** la respuesta es claramente no lineal en pulsos cortos por arranque e inercia (2,53 cm/100 ms a 50 ms frente a 4,83 cm/100 ms a 100 ms, 6,23 cm/100 ms a 200 ms y 6,40 cm/100 ms a 350 ms; pendiente 50→100 ms = 0,0712 cm/ms vs. tasa 0→50 ms = 0,0253 cm/ms). **No se extrapola fuera de 50–350 ms:** `PulseTable.predict("atras", ms)` interpola de forma lineal y monótona en `[50, 350]` ms y devuelve `None` fuera de ese intervalo.
- **Límites y pendientes:** la deriva lateral de `atras` no fue medida (`drift_mean: null`, `drift_std: null`). A 350 ms las tres repeticiones son idénticas (`22.4 cm`), por lo que el script emite advertencia para confirmar mediciones independientes.
- **Evidencias M9:** ver [evidencias/fase11_giro/](../evidencias/fase11_giro/diagnostico_giro.md).
