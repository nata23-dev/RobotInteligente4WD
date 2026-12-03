# Calibración física del 02/12/2026 — M7a

Los datos proceden del operador del proyecto: regla/cinta, una persona, superficie plana sin cuadrícula certificada y baterías recién usadas. No se registró una medida de batería; el JSON dice `battery_note: "no registrada"`. Resolución declarada: 0,5 cm / 1°; umbral del proyecto: 0,5 cm / 2°. No hubo validación física en lazo cerrado. Los motores no tienen PWM de velocidad: los estados −1/0/+1 indican dirección; el control fino es la duración de 50–700 ms. Orden de ruedas: FL, FR, RL, RR.

## Procedimiento y trazabilidad

El operador ordenó pulsos manuales y midió la traslación hacia el lado nombrado y, donde existe cifra, el desvío. Para giros contó cuántos pulsos iguales completaban aproximadamente 90°: no usó transportador. A 380 ms declaró varias repeticiones con 90° por un pulso; el CSV conserva tres registros declarados, sin inventar más repeticiones. A 350 ms solo describió que faltaba para 90°: esas cuatro filas no generan puntos.

El CSV versionado conserva exactamente los rótulos y cifras suministrados. Adelante 350 ms: la entrada con coma 23,5 se había normalizado por el operador a 23.5; adelante 200 ms repetición 1: 13.54 se normalizó a 13.5 por la resolución real declarada. El script rechaza comas decimales nuevas: no las corrige silenciosamente.

`scripts/pulse_calibration.py` valida filas, agrupa por patrón/duración, exige n≥3 y calcula media y desviación muestral. Para giros usa 90/N; la incertidumbre es el máximo entre dispersión y semiancho de cuantización (90/(N−0,5)−90/(N+0,5))/2. Para N=1 con nota de ángulo directo usa 2×resolución=2°. Izquierdo 200 ms es una cota inferior por “se pasa poco”; no un ángulo directo medido. Los mínimos efectivos exigen que ese punto y todos los posteriores tengan media ≥ max(umbral, 2×resolución), es decir 1 cm / 2°. Atrás carece de datos y queda no utilizable. No se extrapola.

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
| girar_izquierda (deg) | 50 | 3 | 10.000000 | 0.557276 | no medida | 50 |
| girar_izquierda (deg) | 100 | 3 | 22.500000 | 2.857143 | no medida | 50 |
| girar_izquierda (deg) | 200 | 3 | 45.000000 | 12.000000 | no medida | 50 |
| girar_izquierda (deg) | 380 | 3 | 90.000000 | 2.000000 | no medida | 50 |
| girar_derecha (deg) | 50 | 3 | 9.000000 | 0.451128 | no medida | 50 |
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

**Advertencia de correspondencia:** los rótulos del CSV preceden a esta corrección. Se conservaron las cifras solicitadas, sin reasignarlas entre giros. Confirmar/repetir los giros tras la corrección antes de usar esas estimaciones para precisión física.

**Discrepancia del prompt en diagonales:** los arreglos reales de laterales son izquierda=[1,1,−1,−1] y derecha=[−1,−1,1,1], no los cuatro signos positivos citados en ese apartado. En términos de ruedas que avanzan, un frontal izquierdo usaría FR y RL (máscara [0,1,1,0]); aplicando las polaridades actuales corresponde a [0,1,−1,0], hoy nombrado frontal derecho. El frontal izquierdo actual [−1,0,0,1] usa FL y RR. Es una sospecha de inversión revisada por código, sin medición física; no se alteraron ni se usaron diagonales en autonomía.

## Base, garra y alcance

Las referencias viven en `calibration/medidas_fisicas.json`, con lector validado de solo lectura. Base: centro/HOME 75°, derecho 35° (fuera del campo de cámara, permite despejarla), límite físico izquierdo 90°; mayor ángulo, más a la izquierda. El máximo por defecto y el rango simulado son 90°. La validación conserva el máximo duro de firmware de 115° si se establece explícitamente. Cargar el antiguo valor exacto 115 lo migra en memoria a 90 con log; otros máximos se respetan y los superiores al límite físico observado generan advertencia. Los controles/presets se acotan al rango configurado. No se modificó el firmware.

Contactos ordenados: cubo 45°, cilindro 48°, prisma triangular 47°. Garra de firmware: 35° cierre total, 60° HOME/abierta. Un contacto no confirma agarre ni mide posición. `heuristic.grip_contact_deg` permite configurar un mapa por figura; si falta, la integración carga las referencias versionadas. Los valores privados explícitos (incluido null/mapa vacío) mandan. `grip_squeeze_deg` es entero 0–5, por defecto 0, **no validado físicamente**. Cierre=contacto−apriete, siempre 35–60° y menor que apertura. Sin contacto de la figura se conserva `grip_plan`; en real un plan nulo exige espera explícita. Cerrar 38° sigue siendo un ejemplo de simulación rotulado.

El alcance reportado es 16 cm desde las ruedas delanteras y 10 cm desde la cámara. No se usó para inventar geometría visual. No se modificaron x_target, size_norm_*, grip_roi ni banderas de calibración. Las advertencias `agarre_sin_calibrar` y `x_objetivo_nulo` continúan. El simulador usa el contacto de la figura dentro de su zona de agarre; esa zona, proyección y geometría siguen siendo ficticias. En el diagnóstico ejecutado de error de clasificación, un cubo etiquetado como cilindro recibió 48° y no quedó sujeto (cubo: 45°); el Runner abortó por objeto no visible en garra. El fixture histórico de destinos conserva explícitamente cierre ficticio 38° mediante contacto null para mantener su objetivo y sus aserciones.

## Ensayo N2 — evidencia exclusiva de simulación

- **cilindro/rojo**, semilla 0: completado; motivo `heuristica_completada`; entregas {'1': 'Cilindros'}; duración 9.39 s. Pulsos por etapa: `{"alinear": 1, "aproximar": 5, "recoger": 3, "transportar": 9, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 3, "transportar/derecha": 3, "transportar/adelante": 6}`. Difusa: `{"mover": 15}`. Resultados: `{"ok": 19}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cilindro_rojo.json).
- **cubo/azul**, semilla 0: completado; motivo `heuristica_completada`; entregas {'1': 'Cubos'}; duración 10.45 s. Pulsos por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. Difusa: `{"mover": 17}`. Resultados: `{"ok": 21}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_azul.json).
- **cubo/rojo**, semilla 0: completado; motivo `heuristica_completada`; entregas {'1': 'Cubos'}; duración 10.86 s. Pulsos por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. Difusa: `{"mover": 17}`. Resultados: `{"ok": 21}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_rojo.json).
- **cubo/verde**, semilla 0: completado; motivo `heuristica_completada`; entregas {'1': 'Cubos'}; duración 10.36 s. Pulsos por etapa: `{"alinear": 1, "aproximar": 4, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 2, "transportar/izquierda": 7, "transportar/adelante": 5}`. Difusa: `{"mover": 17}`. Resultados: `{"ok": 21}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_cubo_verde.json).
- **prisma_triangular/rojo**, semilla 0: completado; motivo `heuristica_completada`; entregas {'1': 'Prismas triangulares'}; duración 10.77 s. Pulsos por etapa: `{"alinear": 1, "aproximar": 6, "recoger": 3, "transportar": 12, "depositar": 1}`. Patrones aceptados: `{"alinear/izquierda": 1, "aproximar/izquierda": 2, "aproximar/adelante": 4, "transportar/girar_derecha": 1, "transportar/girar_izquierda": 1, "transportar/adelante": 8, "transportar/izquierda": 2}`. Difusa: `{"mover": 19}`. Resultados: `{"ok": 21, "sobrepaso": 2}`. [Registro íntegro](../evidencias/fase08b_M7a/simulacion/ciclo_prisma_triangular_rojo.json).

Los cinco ciclos completaron con tabla `measured` del 02/12/2026; el informe comprueba identidad de instancia entre mundo y tabla del controlador. No aparecieron `precision_insuficiente` ni `sin_efecto`. Cubo rojo: 17 pulsos de motor (alinear 1, aproximar 4, transportar 12); cilindro rojo: 15 (1, 5, 9); prisma rojo: 19 (1, 6, 12). Cada ciclo añadió cuatro órdenes de garra: activar, abrir, cerrar y depositar abriendo; el campo histórico `pulsos_por_etapa` del Runner incluye esas actuaciones de servo y no debe confundirse con pulsos de ruedas. Buscar/reconocer/verificar no emitieron pulsos de motor en este escenario con objetivo inicialmente visible y clasificador simulado.

En el prisma hubo dos resultados `sobrepaso` durante transportar: giro derecho 147 ms (delta visual ex=−1,3270046359216172) y lateral izquierdo 100 ms (delta ex=+0,1725848589290482). El Runner los clasifica por cambio de signo de error horizontal; no son medidas físicas de distancia/ángulo. En el segundo, el centroide de la difusa fue 22,17733217138055 ms y la traza registra `elevado_a_minimo_efectivo` hasta 100 ms. La incertidumbre por conteo y la deriva diagonal medida hacen especialmente importante observar de nuevo tras cada pulso. No se cambió la política de sobrepaso ni se inventó retroceso: el ciclo se completó mediante correcciones admitidas. Atrás continúa sin datos y no ofrece recuperación medida de retroceso; estos cinco éxitos no demuestran robustez frente a otros sobrepasos.

Se conservaron los valores de `SIMULATION_EXAMPLES`: aunque algunos comentarios explican su origen con placeholder, los cinco casos convergen con la tabla medida y no justificaron cambiar sus cifras. Su geometría y parámetros visuales siguen siendo ejemplos ficticios. Para evaluar robustez antes de proponer ajustes hacen falta más escenas/semillas y mediciones de atrás, deriva y yaw; no se tocaron reglas difusas, topes ni compuertas para conseguir estos resultados.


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

Cierre final previo al push: `{"executed": 904, "passed": 897, "failures": 0, "errors": 0, "skipped": 7, "elapsed_s": 316.735, "success": true, "network_scope": "solo loopback para pruebas HTTP; cámara física bloqueada", "command": "python scripts/check_software.py --output <directorio de evidencias>"}`. Las 7 pruebas de carga del fixture restaurado pasaron antes de esta suite.

## Comandos de verificación ejecutados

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
