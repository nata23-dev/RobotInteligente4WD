/*
  Robodacta KIT-1446 - Prueba de motores y servos ADAPTADA para Nate
  ESP32 principal (ESP32 Dev Module). NO cargar en la ESP32-CAM.

  Basado en los diez patrones de movimiento del programa de Robodacta:
  F, B, L, R, FL, BR, FR, BL, TR, TL.

  Adaptaciones a este robot:
  1) Los motores delanteros y traseros estaban intercambiados respecto
     a las etiquetas usadas en el primer programa de prueba.
  2) Pinza GPIO21, servo derecho GPIO22, servo izquierdo GPIO23.
  3) Nada se mueve automaticamente al encender.
  4) Prueba de ruedas una sola vez, con boton PARAR y sin bucles de delay().
  5) Servos: prueba de UNO a la vez con los centros y la escala de
     angulos del fabricante: pinza 90, derecha 80, izquierda 120;
     attach(500, 2400). Se permite solamente +/-10 grados por ahora.
     No hay barridos automaticos porque el brazo presenta zumbidos.

  USO: subir por USB-C al ESP32 principal, desconectar USB, alimentar
  robot con sus baterias, conectar celular a WiFi Robot4WD_Nate,
  contrasena CREDENCIAL_LOCAL_NO_PUBLICADA, abrir http://192.168.4.1

  IMPORTANTE: colocar ruedas en el aire para la primera prueba. Tener
  acceso al interruptor de apagado. No forzar los engranajes del brazo.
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

// La conexion REAL de Nate, diferente a la asignacion del fabricante.
const int PIN_SERVO[3] = {21, 22, 23};
const char* NOMBRE_SERVO[3] = {"Pinza", "Derecho", "Izquierdo"};
Servo servos[3];
// Centros del codigo original de Robodacta, REORDENADOS para Nate.
// Orden de este arreglo: pinza, derecho, izquierdo.
const int CENTRO_SERVO[3] = {90, 80, 120};
int anguloServo[3] = {90, 80, 120};
int servoActivo = -1;
unsigned long inicioPulsoServo = 0;

// Calibracion de la biblioteca igual a la propuesta por el fabricante.
// No significa que la alimentacion electrica sea mas potente.
const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2400;
const int PASO_GRADOS = 5;
const int LIMITE_DESDE_CENTRO = 10;
const unsigned long TIEMPO_SERVO_MS = 700;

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
<title>Robodacta - prueba Nate</title>
<style>
body{background:#101927;color:#fff;font-family:Arial,sans-serif;text-align:center;margin:15px}
.panel{background:#223047;max-width:510px;margin:14px auto;padding:15px;border-radius:12px}
button{background:#2778c9;border:0;border-radius:9px;color:white;padding:13px 10px;margin:5px;font-size:16px;cursor:pointer}
button:active{background:#1b5495}button.stop{background:#be3030;font-weight:bold}
.grid{display:grid;grid-template-columns:repeat(3,1fr)}
.servo{margin:12px 0;padding:10px;border:1px solid #566a86;border-radius:9px}
#estado{color:#a5edbd;min-height:24px;white-space:pre-wrap}
p{color:#d1dae7;line-height:1.45}small{color:#ffd49c}
</style></head><body>
<h2>Robot 4WD Nate</h2>
<p><small>Prueba adaptada del programa de Robodacta</small></p>
<div class="panel">
<h3>1. Ruedas Mecanum</h3>
<p>Primera prueba: levanta las cuatro ruedas del suelo. Cada boton mueve durante 350 ms.</p>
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
<h3>2. Servos del brazo</h3>
<p>Angulos de Robodacta, un servo a la vez: pinza 90°, derecho 80°,
izquierdo 120°. Pulso de prueba de 700 ms; maximo +/-10° del centro.
Sostener el brazo si fuera necesario, sin forzarlo.</p>
<div class="servo">Pinza (GPIO21) — centro 90°<div><button onclick="servo(0,-1)">−5°</button><button onclick="servo(0,0)">Centro</button><button onclick="servo(0,1)">+5°</button></div></div>
<div class="servo">Derecho (GPIO22) — centro 80°<div><button onclick="servo(1,-1)">−5°</button><button onclick="servo(1,0)">Centro</button><button onclick="servo(1,1)">+5°</button></div></div>
<div class="servo">Izquierdo (GPIO23) — centro 120°<div><button onclick="servo(2,-1)">−5°</button><button onclick="servo(2,0)">Centro</button><button onclick="servo(2,1)">+5°</button></div></div>
<button class="stop" onclick="parar()">DETENER TODO</button>
<p><small>Si un servo zumba sin moverse: detener, apagar el robot y no repetir el esfuerzo.</small></p>
</div>
<p id="estado">Robot listo. Motores y servos quietos.</p>
<script>
async function pedir(url){
 try {const r=await fetch(url,{cache:'no-store'});document.getElementById('estado').textContent=await r.text()}
 catch(e){document.getElementById('estado').textContent='Sin respuesta del robot'}
}
function motor(d){pedir('/motor?d='+encodeURIComponent(d))}
function servo(id,paso){pedir('/servo?id='+id+'&paso='+paso)}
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

void desactivarServo() {
  if (servoActivo >= 0) {
    int pin = PIN_SERVO[servoActivo];
    servos[servoActivo].detach();
    digitalWrite(pin, LOW);
    pinMode(pin, OUTPUT);
  }
  servoActivo = -1;
}

void detenerTodo() {
  detenerMotores();
  estadoMotor = MOTOR_QUIETO;
  desactivarServo();
}

void iniciarPasoSecuencia() {
  Serial.print("Prueba: ");
  Serial.println(secuencia[indiceSecuencia].nombre);
  moverCarro(secuencia[indiceSecuencia].codigo);
  estadoMotor = SECUENCIA_MOVIENDO;
  inicioFaseMotor = millis();
}

void peticionMotor() {
  String modo = servidor.arg("d");
  detenerTodo();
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
  detenerTodo();
  indiceSecuencia = 0;
  iniciarPasoSecuencia();
  servidor.send(200, "text/plain; charset=utf-8", "Secuencia iniciada: 10 pruebas, una sola vuelta. PARAR disponible.");
}

void peticionServo() {
  String idTexto = servidor.arg("id");
  String pasoTexto = servidor.arg("paso");
  if ((idTexto != "0" && idTexto != "1" && idTexto != "2") ||
      (pasoTexto != "-1" && pasoTexto != "0" && pasoTexto != "1")) {
    servidor.send(400, "text/plain; charset=utf-8", "Servo o paso desconocido");
    return;
  }

  int id = idTexto.toInt();
  int paso = pasoTexto.toInt();
  detenerMotores();
  estadoMotor = MOTOR_QUIETO;

  // Al cambiar de servo se quita la senal anterior.
  if (servoActivo != id) desactivarServo();
  if (paso == 0) anguloServo[id] = CENTRO_SERVO[id];
  else anguloServo[id] = constrain(anguloServo[id] + paso * PASO_GRADOS,
                                  CENTRO_SERVO[id] - LIMITE_DESDE_CENTRO,
                                  CENTRO_SERVO[id] + LIMITE_DESDE_CENTRO);

  if (servoActivo != id) {
    servos[id].setPeriodHertz(50);
    servos[id].attach(PIN_SERVO[id], SERVO_MIN_US, SERVO_MAX_US);
    servoActivo = id;
  }
  servos[id].write(anguloServo[id]);
  inicioPulsoServo = millis();

  Serial.print("Servo "); Serial.print(NOMBRE_SERVO[id]);
  Serial.print(" angulo solicitado "); Serial.println(anguloServo[id]);
  servidor.send(200, "text/plain; charset=utf-8",
                String(NOMBRE_SERVO[id]) + ": " + String(anguloServo[id]) +
                " grados solicitados. Se desactiva en 700 ms.");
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

  for (int i = 0; i < 3; ++i) {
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
  servidor.on("/servo", HTTP_GET, peticionServo);
  servidor.on("/parar", HTTP_GET, []() {
    detenerTodo();
    servidor.send(200, "text/plain; charset=utf-8", "TODO DETENIDO");
  });
  servidor.onNotFound([]() {
    servidor.send(404, "text/plain; charset=utf-8", "Ruta no encontrada");
  });
  servidor.begin();
  Serial.println("ROBOT LISTO: no hay movimientos automaticos al arrancar.");
  Serial.println("Conecta celular y abre http://192.168.4.1");
}

void loop() {
  servidor.handleClient();
  unsigned long ahora = millis();

  if (servoActivo >= 0 && ahora - inicioPulsoServo >= TIEMPO_SERVO_MS) {
    desactivarServo();
  }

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
