## Anexo A — Comportamiento físico acordado con la operadora (no editar)

**Un ciclo:**
1. **Inicio.** El robot parte de una posición inicial con varias figuras alrededor. Activa la base del brazo y la lleva a **35°** (despeja la cámara); la garra queda **abierta (60°)**.
2. **Observar.** Con el robot quieto, toma varios cuadros nuevos. El procesamiento de imágenes detecta candidatos y la CNN reconoce la forma (consenso).
   - Si **reconoce** una figura no descartada: elige la más cercana (mayor tamaño aparente; desempate, la más centrada) y pasa a **Acercarse**.
   - Si **ve una figura pero la CNN no está segura**: hasta **3 acercamientos cortos** (pulsos medidos de `adelante`) para verla mejor; si sigue sin reconocerla, la descarta y continúa la búsqueda.
   - Si **no ve ninguna**: gira **45° en sentido horario** y vuelve a observar. Tras **8 giros (360°)** sin encontrar nada, **se detiene** («sin figuras»).
3. **Acercarse.** La lógica difusa calcula los pulsos para alinearse y avanzar hacia la figura. Antes del tramo final, la base vuelve a **75°** (centro, posición de agarre).
4. **Agarrar (máximo 3 intentos).** Cierra la pinza al ángulo de su forma (cubo 45°, cilindro 48°, prisma 47°). **Verificación visual:** retrocede un pulso corto medido y comprueba si la pieza se movió con la garra (sujeta) o quedó en el suelo (no sujeta).
   - Si **no** quedó sujeta: observa dónde quedó la pieza. Si **sigue cerca** (al alcance de la garra), abre y vuelve a cerrar. Si **quedó lejos**, se acerca con **pulsos cortos medidos** y vuelve a intentar.
   - Tras **3 intentos fallidos**: descarta esa pieza, lleva la base a 35° y continúa la búsqueda desde donde está.
5. **Buscar la estación.** Con la pieza sujeta, la base va a **35°** (la pieza se desplaza a un lado y la cámara queda libre) y busca el **ArUco de la estación que corresponde a la forma reconocida por la CNN** (cubo → ID 0, cilindro → ID 1, prisma triangular → ID 2; los carteles ya están impresos). Si no lo ve, gira 45° horario. Tras 360° sin verlo, **se detiene sujetando la pieza**.
6. **Acercarse a la estación** con pulsos de la lógica difusa hasta que el marcador alcance el tamaño de «cerca» (calibrado).
7. **Soltar.** La base vuelve a **75°**, abre la pinza (60°), retrocede un pulso corto y **se detiene**. Fin del ciclo.

**Durante todo el ciclo:**
- **Modo «Paso a paso»:** cada decisión se muestra en pantalla con su motivo; la operadora la aprueba o la rechaza. Si la rechaza, el robot propone **otra alternativa** (otra figura, girar, otro pulso) **sin detenerse**. Si una propuesta caduca, se vuelve a proponer con una imagen nueva.
- **Modo «Automático»:** mismas reglas sin aprobación, solo con todas las calibraciones y compuertas cumplidas.
- **Registro por ciclo:** qué vio, qué decidió, qué resultó, intentos, giros y tiempos; base para mejorar en ciclos siguientes (los ajustes se proponen, no se aplican solos).
- **Seguridad:** STOP GLOBAL/Esc, latido, caducidad de sesión, límites de servos y pulsos, sin rearme ni reenvío automático. Cerrar la garra no confirma agarre; un ACK no confirma movimiento.
