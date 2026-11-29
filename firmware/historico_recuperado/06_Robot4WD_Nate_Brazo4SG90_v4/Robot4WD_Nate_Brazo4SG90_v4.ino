/*
  Robot Nate V4 - Ruedas Mecanum y brazo de 2 servos calibrados
  ESP32 principal (ESP32 Dev Module). NO cargar en la ESP32-CAM.

  Basado en los diez patrones de movimiento del programa de Robodacta:
  F, B, L, R, FL, BR, FR, BL, TR, TL.

  Basado en Robot4WD_Nate_Control_Fabricante_v3.ino.
  Motores: se conservan TODOS los pines y patrones de la V3.
  Servos activos: solo pinza GPIO21 y base giratoria GPIO18.
  Los SG90 de altura y alcance ya no se controlan; fijar las
  articulaciones mecanicamente y desconectar esos dos servos.
  Esta es una VERSION DE CALIBRACION MANUAL del brazo nuevo:
  - No mueve ni activa motores/servos por si sola al arrancar.
  - Cada servo se activa POR SEPARADO mediante la pagina web.
  - Pinza: ABIERTO 60 grados, cierre aun POR CALIBRAR (prueba 15..60).
  - Al activar pinza, inicia ABIERTA en 60 grados y luego se
    cierra solo mediante ordenes manuales, preferentemente de -5.
  - Base: inicio al CENTRO 75 grados, rango 35..115 grados.
  - Solo los limites de base y apertura de garra estan comprobados;
    el cierre minimo de la garra sigue siendo desconocido.
  - Se permite activar UN servo a la vez durante la calibracion.
  - Los servos activos siguen sujetando sus posiciones.
  - Ruedas y brazo no pueden moverse a la vez durante estas pruebas.
  - PARAR congela el objetivo, LIBERAR desconecta la senal de los servos.
  - NO calcula trayectorias ni detecta corriente, colisiones o atascos.

  USO: subir por USB-C al ESP32 principal, desconectar USB, alimentar
  robot con sus baterias, conectar celular a WiFi Robot4WD_Nate,
  contrasena CREDENCIAL_LOCAL_NO_PUBLICADA, abrir http://192.168.4.1

  IMPORTANTE: al activar se envia 60 grados a pinza o 75 a base.
  Si las palancas se montaron a otro angulo, desacoplarlas para centrar.
  Verificar alimentacion adecuada de los SG90 y GND comun.
  Nunca conectar los servos al pin 3V3 del ESP32.
  Sostener el brazo antes de LIBERAR. Si un servo zumba o se atasca,
  cortar la alimentacion de inmediato: el software no mide corriente.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>

const char* WIFI_NOMBRE = "Robot4WD_Nate";
const char* WIFI_CLAVE = "CREDENCIAL_LOCAL_NO_PUBLICADA";
WebServer servidor(80);

// Orden LOGICO: delantera izquierda, delantera derecha,
// trasera izquierda, trasera derecha.
// Corregido con las pruebas de ruedas realizadas por Nate.
const int PIN_FL_A = 26, PIN_FL_B = 25;
const int PIN_FR_A = 33, PIN_FR_B = 32;
const int PIN_RL_A = 13, PIN_RL_B = 12;
const int PIN_RR_A = 14, PIN_RR_B = 27;

// Si una rueda gira al reves en una comprobacion visual, ajustar aqui.
// Por ahora conservamos las polaridades del fabricante.
const bool INVERTIR_FL = false;
const bool INVERTIR_FR = false;
const bool INVERTIR_RL = false;
const bool INVERTIR_RR = false;

// Orden: pinza, base giratoria. Dos articulaciones restantes quedan
// fijadas MECANICAMENTE y sin senal, no mediante servo PWM.
const int NUM_SERVOS = 2;
const int PIN_SERVO[NUM_SERVOS] = {21, 18};
const char* NOMBRE_SERVO[NUM_SERVOS] = {"Pinza", "Base (giro)"};
Servo servos[NUM_SERVOS];
// Garra: 60 abierto confirmado; cierre no verificado. El 15 es solo
// limite inferior de software para pruebas graduales, NO objetivo seguro.
// Base: 75 de centro, limites comprobados 35..115.
const int CENTRO_SERVO[NUM_SERVOS] = {60, 75};
const int MIN_SERVO[NUM_SERVOS] = {15, 35};
const int MAX_SERVO[NUM_SERVOS] = {60, 115};
int anguloServo[NUM_SERVOS] = {60, 75};
int destinoServo[NUM_SERVOS] = {60, 75};
bool servoActivo[NUM_SERVOS] = {false, false};
bool brazoActivo = false;
unsigned long ultimoPasoServo = 0;

// Calibracion de la biblioteca igual a la propuesta por el fabricante.
// No significa que la alimentacion electrica sea mas potente.
const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2400;
const int PASO_GRADOS = 2;
const unsigned long INTERVALO_PASO_SERVO_MS = 80;

// ENA/ENB de los L298N conservan el jumper: no hay PWM de velocidad.
// Por lo tanto, las ruedas giran a la velocidad de la bateria cuando
// cualquiera de estos movimientos esta activo.
const int POTENCIA_PRUEBA = 180;
const unsigned long MOVIMIENTO_MS = 350;
const unsigned long PAUSA_MS = 450;

struct Movimiento {
  const char* codigo;
  const char* nombre;
};

const Movimiento secuencia[] = {
  {"F", "Adelante"},
  {"B", "Atras"},
  {"L", "Izquierda lateral"},
  {"R", "Derecha lateral"},
  {"FL", "Diagonal delantera izquierda"},
  {"BR", "Diagonal trasera derecha"},
  {"FR", "Diagonal delantera derecha"},
  {"BL", "Diagonal trasera izquierda"},
  {"TR", "Giro derecha"},
  {"TL", "Giro izquierda"}
};
const int TOTAL_MOVIMIENTOS = sizeof(secuencia) / sizeof(secuencia[0]);

enum EstadoMotor {MOTOR_QUIETO, MOTOR_UNICO, SECUENCIA_MOVIENDO, SECUENCIA_PAUSA};
EstadoMotor estadoMotor = MOTOR_QUIETO;
unsigned long inicioFaseMotor = 0;
int indiceSecuencia = 0;

const char PAGINA[] PROGMEM = R"HTML(
<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robot Nate V4 - Dos servos calibrados</title>
<style>
body{background:#101927;color:#fff;font-family:Arial,sans-serif;text-align:center;margin:15px}
.panel{background:#223047;max-width:510px;margin:14px auto;padding:15px;border-radius:12px}
button{background:#2778c9;border:0;border-radius:9px;color:white;padding:13px 10px;margin:5px;font-size:16px;cursor:pointer}
button:active{background:#1b5495}button.stop{background:#be3030;font-weight:bold}
.grid{display:grid;grid-template-columns:repeat(3,1fr)}
.servo{margin:12px 0;padding:10px;border:1px solid #566a86;border-radius:9px}
.servo input{width:90%;margin:8px 0}
.servo label{display:block;font-weight:bold}
.servo output{color:#a5edbd}
.secondary{background:#52647b}
.camera-url{width:90%;padding:10px;background:#13213a;color:white;border:1px solid #64748b;border-radius:7px}
.camera-frame{width:100%;max-width:430px;max-height:300px;object-fit:contain;display:none;margin:auto}
#estado{color:#a5edbd;min-height:24px;white-space:pre-wrap}
p{color:#d1dae7;line-height:1.45}small{color:#ffd49c}
</style></head><body>
<h2>Robot 4WD Nate - V4</h2>
<p><small>Basado en la V3. Garra y base giratoria calibradas.</small></p>
<div class="panel">
<h3>1. Ruedas Mecanum</h3>
<p>Levanta las cuatro ruedas del suelo. Cada boton mueve durante 350 ms.
Las ruedas no se activan mientras el brazo esta sujeto por los servos.</p>
<div class="grid">
<button onclick="motor('FL')">↖</button><button onclick="motor('F')">↑</button><button onclick="motor('FR')">↗</button>
<button onclick="motor('L')">←</button><button class="stop" onclick="parar()">PARAR</button><button onclick="motor('R')">→</button>
<button onclick="motor('BL')">↙</button><button onclick="motor('B')">↓</button><button onclick="motor('BR')">↘</button>
</div>
<button onclick="motor('TL')">↶ Girar</button><button onclick="motor('TR')">Girar ↷</button>
<p>Pruebas individuales (una rueda, 350 ms):</p>
<button onclick="motor('TFL')">Del. izq.</button><button onclick="motor('TFR')">Del. der.</button>
<button onclick="motor('TRL')">Tras. izq.</button><button onclick="motor('TRR')">Tras. der.</button>
<p>Secuencia del fabricante: los 10 movimientos, una sola vez.</p>
<button onclick="pedir('/secuencia')">▶ INICIAR SECUENCIA</button>
</div>
<div class="panel">
<h3>2. Garra y giro del brazo</h3>
<p>La base tiene limites confirmados. La garra empieza ABIERTA a 60 grados;
ahora buscaremos el angulo real de cierre paso a paso.
ACTIVA UN SERVO A LA VEZ. Al activar, la garra va a 60 grados
y la base a 75 grados. No ir directamente a 15 grados.</p>
<div class="servo">
<label for="s0">Garra (GPIO21): <output id="v0">60°</output></label>
<input id="s0" type="range" min="15" max="60" value="60" style="display:none">
<div><button onclick="activar(0)">ACTIVAR GARRA</button>
<button class="secondary" onclick="liberarUno(0)">LIBERAR</button></div>
<div><button onclick="paso(0,-5)">CERRAR −5°</button>
<button onclick="paso(0,-2)">−2°</button><button onclick="paso(0,2)">+2°</button>
<button onclick="paso(0,5)">ABRIR +5°</button>
<button onclick="posicion(0,60)">ABRIR 60°</button></div>
<p><small>15 grados es solo un limite de prueba. DETENERSE en cuanto
la garra cierre lo suficiente, antes de forzar el mecanismo.
Usa los botones y espera un segundo entre cada paso de cierre.</small></p>
</div>
<div class="servo">
<label for="s1">Base giratoria (GPIO18): <output id="v1">75°</output></label>
<input id="s1" type="range" min="35" max="115" value="75" oninput="actualizar(1)">
<div><button onclick="activar(1)">ACTIVAR BASE</button>
<button class="secondary" onclick="liberarUno(1)">LIBERAR</button></div>
<div><button onclick="paso(1,-15)">−15°</button><button onclick="paso(1,-5)">−5°</button><button onclick="paso(1,-2)">−2°</button>
<button class="secondary" onclick="centro(1)">CENTRO 75°</button>
<button onclick="paso(1,2)">+2°</button><button onclick="paso(1,5)">+5°</button><button onclick="paso(1,15)">+15°</button></div>
<button onclick="mover(1)">Mover base al angulo elegido</button>
</div>
<button class="stop" onclick="parar()">PARAR MOVIMIENTO (mantiene sujecion)</button>
<button class="secondary" onclick="pedir('/brazo/liberar')">LIBERAR SERVOS (sostener brazo)</button>
<p><small>IMPORTANTE: las articulaciones de altura y alcance deben quedar
fijas mecanicamente. Este firmware NO activa sus servos. La primera
activacion aun puede mover el eje hasta su angulo inicial.
Si zumba, se atora o choca, cortar la alimentacion: PARAR no detecta sobrecarga.</small></p>
</div>
<div class="panel">
<h3>3. Camara ESP32-CAM</h3>
<p>La V3 no traia video integrado. Para mostrarlo aqui, la ESP32-CAM
debe estar accesible desde la misma red, con su propio firmware de video.</p>
<input class="camera-url" id="camurl" type="url" placeholder="http://IP-DE-LA-CAMARA:81/stream">
<div><button onclick="verCamara()">MOSTRAR VIDEO</button>
<button class="secondary" onclick="abrirCamara()">ABRIR URL</button></div>
<img class="camera-frame" id="camara" alt="Vista de la camara">
</div>
<p id="estado">Robot listo. Motores y servos quietos.</p>
<script>
async function pedir(url){
 try {const r=await fetch(url,{cache:'no-store'});const txt=await r.text();
 document.getElementById('estado').textContent=(r.ok?'':'AVISO: ')+txt}
 catch(e){document.getElementById('estado').textContent='Sin respuesta del robot'}
}
function motor(d){pedir('/motor?d='+encodeURIComponent(d))}
function actualizar(id){document.getElementById('v'+id).textContent=document.getElementById('s'+id).value+'°'}
function activar(id){pedir('/brazo/activar-uno?id='+id)}
function liberarUno(id){pedir('/brazo/liberar-uno?id='+id)}
function mover(id){pedir('/brazo/mover?id='+id+'&angulo='+document.getElementById('s'+id).value)}
function paso(id,d){const x=document.getElementById('s'+id);x.value=Math.max(+x.min,Math.min(+x.max,+x.value+d));actualizar(id);mover(id)}
function posicion(id,v){document.getElementById('s'+id).value=v;actualizar(id);mover(id)}
function centro(id){posicion(id,id===0?60:75)}
function verCamara(){const u=document.getElementById('camurl').value.trim();
 if(!/^https?:\/\//i.test(u)){document.getElementById('estado').textContent='Escribe la URL completa de la camara.';return}
 const im=document.getElementById('camara');im.style.display='block';im.src=u}
function abrirCamara(){const u=document.getElementById('camurl').value.trim();
 if(/^https?:\/\//i.test(u))window.open(u,'_blank','noopener');
 else document.getElementById('estado').textContent='Escribe la URL completa de la camara.'}
function parar(){pedir('/parar')}
</script></body></html>
)HTML";

void escribirMotor(int pinA, int pinB, int velocidad, bool invertir) {
  if (invertir) velocidad = -velocidad;
  if (velocidad > 0) {
    digitalWrite(pinA, HIGH);
    digitalWrite(pinB, LOW);
  } else if (velocidad < 0) {
    digitalWrite(pinA, LOW);
    digitalWrite(pinB, HIGH);
  } else {
    digitalWrite(pinA, LOW);
    digitalWrite(pinB, LOW);
  }
}

void escribirRuedas(int fl, int fr, int rl, int rr) {
  escribirMotor(PIN_FL_A, PIN_FL_B, fl, INVERTIR_FL);
  escribirMotor(PIN_FR_A, PIN_FR_B, fr, INVERTIR_FR);
  escribirMotor(PIN_RL_A, PIN_RL_B, rl, INVERTIR_RL);
  escribirMotor(PIN_RR_A, PIN_RR_B, rr, INVERTIR_RR);
}

void detenerMotores() {escribirRuedas(0, 0, 0, 0);}

bool moverCarro(const String& modo) {
  const int v = POTENCIA_PRUEBA;
  // Patrones del programa de Robodacta, con orden de motores corregido.
  if      (modo == "F")   escribirRuedas(-v,  v, -v,  v);
  else if (modo == "B")   escribirRuedas( v, -v,  v, -v);
  else if (modo == "L")   escribirRuedas(-v, -v,  v,  v);
  else if (modo == "R")   escribirRuedas( v,  v, -v, -v);
  else if (modo == "FL")  escribirRuedas(-v,  0,  0,  v);
  else if (modo == "FR")  escribirRuedas( 0,  v, -v,  0);
  else if (modo == "BL")  escribirRuedas( 0, -v,  v,  0);
  else if (modo == "BR")  escribirRuedas( v,  0,  0, -v);
  else if (modo == "TL")  escribirRuedas(-v, -v, -v, -v);
  else if (modo == "TR")  escribirRuedas( v,  v,  v,  v);
  else if (modo == "TFL") escribirRuedas(-v,  0,  0,  0);
  else if (modo == "TFR") escribirRuedas( 0,  v,  0,  0);
  else if (modo == "TRL") escribirRuedas( 0,  0, -v,  0);
  else if (modo == "TRR") escribirRuedas( 0,  0,  0,  v);
  else {detenerMotores(); return false;}
  return true;
}

void detenerMovimiento() {
  detenerMotores();
  estadoMotor = MOTOR_QUIETO;
  // PARAR congela el movimiento, pero mantiene la sujecion del brazo.
  if (brazoActivo) {
    for (int i = 0; i < NUM_SERVOS; ++i) destinoServo[i] = anguloServo[i];
  }
}

void liberarServoIndividual(int id) {
  servos[id].detach();
  digitalWrite(PIN_SERVO[id], LOW);
  pinMode(PIN_SERVO[id], OUTPUT);
  servoActivo[id] = false;
  // Recalcular: liberar un servo inactivo no debe habilitar las ruedas
  // si otra articulacion sigue sujetandose con PWM.
  brazoActivo = false;
  for (int j = 0; j < NUM_SERVOS; ++j) {
    if (servoActivo[j]) brazoActivo = true;
  }
}

void liberarBrazo() {
  for (int i = 0; i < NUM_SERVOS; ++i) liberarServoIndividual(i);
  brazoActivo = false;
}

bool idServoValido(const String& texto) {
  return texto == "0" || texto == "1";
}

void peticionActivarServo() {
  const String idTexto = servidor.arg("id");
  if (!idServoValido(idTexto)) {
    servidor.send(400, "text/plain; charset=utf-8", "Numero de servo invalido.");
    return;
  }
  const int id = idTexto.toInt();
  if (servoActivo[id]) {
    servidor.send(200, "text/plain; charset=utf-8", "Este servo ya esta activo.");
    return;
  }
  if (brazoActivo) {
    servidor.send(409, "text/plain; charset=utf-8",
                  "Primero sostener el brazo y LIBERAR el otro servo activo.");
    return;
  }
  detenerMovimiento();
  anguloServo[id] = CENTRO_SERVO[id];
  destinoServo[id] = CENTRO_SERVO[id];
  servos[id].setPeriodHertz(50);
  servos[id].attach(PIN_SERVO[id], SERVO_MIN_US, SERVO_MAX_US);
  servos[id].write(anguloServo[id]);
  servoActivo[id] = true;
  brazoActivo = true;
  ultimoPasoServo = millis();
  Serial.print("Servo ACTIVO: ");
  Serial.print(NOMBRE_SERVO[id]);
  Serial.print(" a ");
  Serial.println(CENTRO_SERVO[id]);
  servidor.send(200, "text/plain; charset=utf-8",
                String(NOMBRE_SERVO[id]) + " ACTIVADO a " +
                String(CENTRO_SERVO[id]) + " grados.");
}

void peticionLiberarBrazo() {
  detenerMovimiento();
  liberarBrazo();
  servidor.send(200, "text/plain; charset=utf-8",
                "Senal de ambos servos LIBERADA. Sostener el brazo; puede moverse por gravedad.");
}

void peticionLiberarServo() {
  const String idTexto = servidor.arg("id");
  if (!idServoValido(idTexto)) {
    servidor.send(400, "text/plain; charset=utf-8", "Numero de servo invalido.");
    return;
  }
  const int id = idTexto.toInt();
  detenerMovimiento();
  liberarServoIndividual(id);
  servidor.send(200, "text/plain; charset=utf-8",
                String(NOMBRE_SERVO[id]) + " LIBERADO. Sostener el mecanismo.");
}

bool esNumeroEntero(const String& texto) {
  if (texto.length() == 0) return false;
  for (unsigned int i = 0; i < texto.length(); ++i) {
    if (texto.charAt(i) < '0' || texto.charAt(i) > '9') return false;
  }
  return true;
}

void peticionMoverServo() {
  String idTexto = servidor.arg("id");
  String anguloTexto = servidor.arg("angulo");
  if (!idServoValido(idTexto) || !esNumeroEntero(anguloTexto)) {
    servidor.send(400, "text/plain; charset=utf-8", "Servo o angulo invalido.");
    return;
  }
  const int id = idTexto.toInt();
  if (!servoActivo[id]) {
    servidor.send(409, "text/plain; charset=utf-8", "Primero presiona ACTIVAR en este servo.");
    return;
  }
  const int angulo = anguloTexto.toInt();
  if (angulo < MIN_SERVO[id] || angulo > MAX_SERVO[id]) {
    servidor.send(400, "text/plain; charset=utf-8", "Fuera del intervalo de prueba configurado.");
    return;
  }
  // La pinza solo puede cerrarse 5 grados por orden. Esto evita que
  // un toque accidental al deslizador ordene de golpe 60 -> 15.
  // Abrir hacia 60 si se permite: el extremo abierto fue comprobado.
  if (id == 0 && angulo < anguloServo[id] &&
      anguloServo[id] - angulo > 5) {
    servidor.send(409, "text/plain; charset=utf-8",
                  "Cierra la garra de maximo 5 grados por prueba.");
    return;
  }
  detenerMotores();
  estadoMotor = MOTOR_QUIETO;
  destinoServo[id] = angulo;
  Serial.print(NOMBRE_SERVO[id]); Serial.print(" objetivo: "); Serial.println(angulo);
  servidor.send(200, "text/plain; charset=utf-8",
                String(NOMBRE_SERVO[id]) + " va de " + String(anguloServo[id]) +
                " a " + String(destinoServo[id]) + " grados (2 grados / 80 ms).");
}

void actualizarBrazo(unsigned long ahora) {
  if (!brazoActivo || ahora - ultimoPasoServo < INTERVALO_PASO_SERVO_MS) return;
  ultimoPasoServo = ahora;
  bool cambio = false;
  for (int i = 0; i < NUM_SERVOS; ++i) {
    if (!servoActivo[i] || anguloServo[i] == destinoServo[i]) continue;
    const int diferencia = destinoServo[i] - anguloServo[i];
    const int avance = min(PASO_GRADOS, abs(diferencia));
    anguloServo[i] += (diferencia > 0) ? avance : -avance;
    cambio = true;
  }
  if (cambio) {
    // Los servos no se desconectan al terminar el movimiento.
    for (int i = 0; i < NUM_SERVOS; ++i) {
      if (servoActivo[i]) servos[i].write(anguloServo[i]);
    }
  }
}

void iniciarPasoSecuencia() {
  Serial.print("Prueba: ");
  Serial.println(secuencia[indiceSecuencia].nombre);
  moverCarro(secuencia[indiceSecuencia].codigo);
  estadoMotor = SECUENCIA_MOVIENDO;
  inicioFaseMotor = millis();
}

void peticionMotor() {
  if (brazoActivo) {
    servidor.send(409, "text/plain; charset=utf-8",
                  "Brazo activo: apoyar y LIBERAR antes de probar ruedas.");
    return;
  }
  String modo = servidor.arg("d");
  detenerMovimiento();
  if (!moverCarro(modo)) {
    servidor.send(400, "text/plain; charset=utf-8", "Movimiento desconocido");
    return;
  }
  estadoMotor = MOTOR_UNICO;
  inicioFaseMotor = millis();
  Serial.println("Prueba manual de ruedas: " + modo);
  servidor.send(200, "text/plain; charset=utf-8", "Ruedas: " + modo + " (350 ms)");
}

void peticionSecuencia() {
  if (brazoActivo) {
    servidor.send(409, "text/plain; charset=utf-8",
                  "Primero apoyar y LIBERAR el brazo.");
    return;
  }
  detenerMovimiento();
  indiceSecuencia = 0;
  iniciarPasoSecuencia();
  servidor.send(200, "text/plain; charset=utf-8", "Secuencia iniciada: 10 pruebas, una sola vuelta. PARAR disponible.");
}

void setup() {
  Serial.begin(115200);
  delay(200);

  const int pinesMotor[8] = {
    PIN_FL_A, PIN_FL_B, PIN_FR_A, PIN_FR_B,
    PIN_RL_A, PIN_RL_B, PIN_RR_A, PIN_RR_B
  };
  for (int i = 0; i < 8; ++i) {
    digitalWrite(pinesMotor[i], LOW);
    pinMode(pinesMotor[i], OUTPUT);
  }
  detenerMotores();

  for (int i = 0; i < NUM_SERVOS; ++i) {
    digitalWrite(PIN_SERVO[i], LOW);
    pinMode(PIN_SERVO[i], OUTPUT);
  }
  // Intencionalmente SIN attach() de servos en setup().

  WiFi.mode(WIFI_AP);
  bool ok = WiFi.softAP(WIFI_NOMBRE, WIFI_CLAVE);
  Serial.println(ok ? "WiFi creado" : "ERROR: no se pudo crear WiFi");
  Serial.print("IP: "); Serial.println(WiFi.softAPIP());

  servidor.on("/", HTTP_GET, []() {
    servidor.send_P(200, "text/html; charset=utf-8", PAGINA);
  });
  servidor.on("/motor", HTTP_GET, peticionMotor);
  servidor.on("/secuencia", HTTP_GET, peticionSecuencia);
  servidor.on("/brazo/activar-uno", HTTP_GET, peticionActivarServo);
  servidor.on("/brazo/liberar-uno", HTTP_GET, peticionLiberarServo);
  servidor.on("/brazo/liberar", HTTP_GET, peticionLiberarBrazo);
  servidor.on("/brazo/mover", HTTP_GET, peticionMoverServo);
  servidor.on("/brazo/activar", HTTP_GET, []() {
    servidor.send(409, "text/plain; charset=utf-8",
                  "V4: activar pinza o base por separado durante la calibracion.");
  });
  servidor.on("/parar", HTTP_GET, []() {
    detenerMovimiento();
    servidor.send(200, "text/plain; charset=utf-8",
                  "Movimientos detenidos. Los servos siguen sujetando el brazo si estan activos.");
  });
  servidor.onNotFound([]() {
    servidor.send(404, "text/plain; charset=utf-8", "Ruta no encontrada");
  });
  servidor.begin();
  Serial.println("ROBOT V4 LISTO: no hay movimientos automaticos al arrancar.");
  Serial.println("CALIBRACION: pinza 15..60 (inicio ABIERTA 60); base 35..115 (inicio 75).");
  Serial.println("Conecta celular y abre http://192.168.4.1");
}

void loop() {
  servidor.handleClient();
  unsigned long ahora = millis();

  actualizarBrazo(ahora);

  if (estadoMotor == MOTOR_UNICO && ahora - inicioFaseMotor >= MOVIMIENTO_MS) {
    detenerMotores();
    estadoMotor = MOTOR_QUIETO;
  } else if (estadoMotor == SECUENCIA_MOVIENDO &&
             ahora - inicioFaseMotor >= MOVIMIENTO_MS) {
    detenerMotores();
    estadoMotor = SECUENCIA_PAUSA;
    inicioFaseMotor = ahora;
  } else if (estadoMotor == SECUENCIA_PAUSA &&
             ahora - inicioFaseMotor >= PAUSA_MS) {
    ++indiceSecuencia;
    if (indiceSecuencia >= TOTAL_MOVIMIENTOS) {
      estadoMotor = MOTOR_QUIETO;
      Serial.println("Secuencia terminada. Motores detenidos.");
    } else {
      iniciarPasoSecuencia();
    }
  }
}
