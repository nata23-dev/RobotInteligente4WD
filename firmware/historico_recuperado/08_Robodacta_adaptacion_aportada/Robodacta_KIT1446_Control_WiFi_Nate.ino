#include <Arduino.h>
#include <ESP32Servo.h>

// ESP32 normal: recibe comandos UART desde la ESP32-CAM y controla brazo + 4 ruedas mecano.
//
// Conexion UART:
//   ESP32-CAM GPIO14  ->  ESP32 normal GPIO16 / RX2
//   ESP32-CAM GND     ->  ESP32 normal GND
//
// Para 4 ruedas mecano necesitas 2 modulos L298N:
//   L298N #1: rueda frontal izquierda + rueda frontal derecha
//   L298N #2: rueda trasera izquierda + rueda trasera derecha
//
// Como ENA/ENB tienen jumper, no se conectan al ESP32.
// Los motores se controlan en modo digital ON/OFF para no pelear con el PWM de servos.

const int UART_RX_PIN = 16;
const int UART_TX_PIN = 17;  // opcional, puede quedar sin conectar
const long UART_BAUD = 115200;

// Servos. Quitamos por completo el servo de base.
// Pinza queda en GPIO23 porque ya se comprobo que ese pin mueve bien el servo.
// Evitamos D15/GPIO15, D2/GPIO2 y D5/GPIO5 en este montaje.
const int PIN_SERVO_PINZA = 23;
const int PIN_SERVO_IZQUIERDA = 21;
const int PIN_SERVO_DERECHA = 22;

// Puentes H del lado de D13. Cada rueda necesita 2 pines IN.
// L298 #1: D13, D12, D14, D27
// L298 #2: D26, D25, D33, D32
const int PIN_MOTOR_FL_A = 26;  // frontal izquierda
const int PIN_MOTOR_FL_B = 25;
const int PIN_MOTOR_FR_A = 33;  // frontal derecha
const int PIN_MOTOR_FR_B = 32;
const int PIN_MOTOR_RL_A = 13;  // trasera izquierda
const int PIN_MOTOR_RL_B = 12;
const int PIN_MOTOR_RR_A = 14;  // trasera derecha
const int PIN_MOTOR_RR_B = 27;

// Si alguna rueda gira al reves, cambia false por true en esa rueda.
const bool INVERTIR_FL = false;
const bool INVERTIR_FR = false;
const bool INVERTIR_RL = false;
const bool INVERTIR_RR = false;

const int PINZA_MIN = 1;
const int PINZA_MAX = 180;
const int IZQUIERDA_MIN = 70;
const int IZQUIERDA_MAX = 180;
const int DERECHA_MIN = 1;
const int DERECHA_MAX = 180;

const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2400;

const int PWM_MAX = 255;
const unsigned long MOTOR_TIMEOUT_MS = 750;
const unsigned long REPORTE_MS = 1500;

HardwareSerial camSerial(2);

Servo pinzaServo;
Servo izquierdaServo;
Servo derechaServo;

int pinzaPos = 90;
int izquierdaPos = 120;
int derechaPos = 80;

bool motoresActivos = false;
unsigned long ultimoComandoMotor = 0;
unsigned long ultimoReporte = 0;

void configurarPinMotor(int pin) {
  pinMode(pin, OUTPUT);
  digitalWrite(pin, LOW);
}

void escribirMotor(int pinA, int pinB, int velocidad, bool invertir) {
  velocidad = constrain(velocidad, -PWM_MAX, PWM_MAX);
  if (invertir) {
    velocidad = -velocidad;
  }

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
  escribirMotor(PIN_MOTOR_FL_A, PIN_MOTOR_FL_B, fl, INVERTIR_FL);
  escribirMotor(PIN_MOTOR_FR_A, PIN_MOTOR_FR_B, fr, INVERTIR_FR);
  escribirMotor(PIN_MOTOR_RL_A, PIN_MOTOR_RL_B, rl, INVERTIR_RL);
  escribirMotor(PIN_MOTOR_RR_A, PIN_MOTOR_RR_B, rr, INVERTIR_RR);
}

void detenerMotores() {
  escribirRuedas(0, 0, 0, 0);
  motoresActivos = false;
}

void moverCarro(String modo, int velocidad) {
  modo.toUpperCase();
  velocidad = constrain(velocidad, 0, PWM_MAX);

  int fl = 0;
  int fr = 0;
  int rl = 0;
  int rr = 0;

  if (modo == "F") {
    fl = -velocidad;
    fr = velocidad;
    rl = -velocidad;
    rr = velocidad;
  } else if (modo == "B") {
    fl = velocidad;
    fr = -velocidad;
    rl = velocidad;
    rr = -velocidad;
  } else if (modo == "L") {
    // Movimiento lateral izquierdo con ruedas mecanum.
    fl = -velocidad;
    fr = -velocidad;
    rl = velocidad;
    rr = velocidad;
  } else if (modo == "R") {
    // Movimiento lateral derecho con ruedas mecanum.
    fl = velocidad;
    fr = velocidad;
    rl = -velocidad;
    rr = -velocidad;
  } else if (modo == "FL") {
    // Diagonal frontal izquierda.
    fl = -velocidad;
    fr = 0;
    rl = 0;
    rr = velocidad;
  } else if (modo == "FR") {
    // Diagonal frontal derecha.
    fl = 0;
    fr = velocidad;
    rl = -velocidad;
    rr = 0;
  } else if (modo == "BL") {
    // Diagonal trasera izquierda.
    fl = 0;
    fr = -velocidad;
    rl = velocidad;
    rr = 0;
  } else if (modo == "BR") {
    // Diagonal trasera derecha.
    fl = velocidad;
    fr = 0;
    rl = 0;
    rr = -velocidad;
  } else if (modo == "TL") {
    // Giro sobre su eje a la izquierda.
    fl = -velocidad;
    fr = -velocidad;
    rl = -velocidad;
    rr = -velocidad;
  } else if (modo == "TR") {
    // Giro sobre su eje a la derecha.
    fl = velocidad;
    fr = velocidad;
    rl = velocidad;
    rr = velocidad;
  } else {
    detenerMotores();
    Serial.println("Motores detenidos");
    return;
  }

  escribirRuedas(fl, fr, rl, rr);
  ultimoComandoMotor = millis();
  motoresActivos = true;

  Serial.print("Motor ");
  Serial.print(modo);
  Serial.print(" vel=");
  Serial.println(velocidad);
}

void escribirServos() {
  pinzaServo.write(pinzaPos);
  izquierdaServo.write(izquierdaPos);
  derechaServo.write(derechaPos);
}

void imprimirPosiciones() {
  Serial.print("Pinza=");
  Serial.print(pinzaPos);
  Serial.print(" Izquierda=");
  Serial.print(izquierdaPos);
  Serial.print(" Derecha=");
  Serial.println(derechaPos);
}

void imprimirAyuda() {
  Serial.println();
  Serial.println("=== ESP32 Control Carrito Mecano ===");
  Serial.println("Comandos desde ESP32-CAM por UART:");
  Serial.println("  M F 180    adelante");
  Serial.println("  M B 180    atras");
  Serial.println("  M L 180    lateral izquierda");
  Serial.println("  M R 180    lateral derecha");
  Serial.println("  M FL 180   diagonal frontal izquierda");
  Serial.println("  M FR 180   diagonal frontal derecha");
  Serial.println("  M BL 180   diagonal trasera izquierda");
  Serial.println("  M BR 180   diagonal trasera derecha");
  Serial.println("  M TL 180   girar izquierda");
  Serial.println("  M TR 180   girar derecha");
  Serial.println("  M S 0      stop");
  Serial.println("  p 150      pinza");
  Serial.println("  i 120      izquierda");
  Serial.println("  d 80       derecha");
  Serial.println();
}

bool leerComandoServo(const String& comando, char letra, int &pos, int minimo, int maximo) {
  if (comando.length() < 3 || comando.charAt(0) != letra || comando.charAt(1) != ' ') {
    return false;
  }

  int angulo = comando.substring(2).toInt();
  pos = constrain(angulo, minimo, maximo);
  escribirServos();
  imprimirPosiciones();
  return true;
}

void procesarComando(String comando) {
  comando.trim();
  if (comando.length() == 0) {
    return;
  }

  Serial.print("RX comando: ");
  Serial.println(comando);

  String lower = comando;
  lower.toLowerCase();

  if (lower == "help" || lower == "ayuda") {
    imprimirAyuda();
    return;
  }

  if (lower == "pos") {
    imprimirPosiciones();
    return;
  }

  if (lower.startsWith("m ")) {
    int primerEspacio = lower.indexOf(' ');
    int segundoEspacio = lower.indexOf(' ', primerEspacio + 1);

    if (segundoEspacio < 0) {
      Serial.print("Comando motor incompleto: ");
      Serial.println(comando);
      return;
    }

    String modo = lower.substring(primerEspacio + 1, segundoEspacio);
    int velocidad = lower.substring(segundoEspacio + 1).toInt();
    moverCarro(modo, velocidad);
    return;
  }

  if (lower.startsWith("all ")) {
    int angulo = constrain(lower.substring(4).toInt(), 1, 180);
    pinzaPos = constrain(angulo, PINZA_MIN, PINZA_MAX);
    izquierdaPos = constrain(angulo, IZQUIERDA_MIN, IZQUIERDA_MAX);
    derechaPos = constrain(angulo, DERECHA_MIN, DERECHA_MAX);
    escribirServos();
    imprimirPosiciones();
    return;
  }

  if (leerComandoServo(lower, 'p', pinzaPos, PINZA_MIN, PINZA_MAX)) return;
  if (leerComandoServo(lower, 'i', izquierdaPos, IZQUIERDA_MIN, IZQUIERDA_MAX)) return;
  if (leerComandoServo(lower, 'd', derechaPos, DERECHA_MIN, DERECHA_MAX)) return;

  Serial.print("Comando no reconocido: ");
  Serial.println(comando);
}

void leerPuerto(Stream& puerto) {
  if (!puerto.available()) {
    return;
  }

  String comando = puerto.readStringUntil('n');
  procesarComando(comando);
}

void revisarTimeoutMotores() {
  if (motoresActivos && millis() - ultimoComandoMotor > MOTOR_TIMEOUT_MS) {
    detenerMotores();
    Serial.println("Timeout de seguridad: motores detenidos");
  }
}

void setup() {
  Serial.begin(115200);
  camSerial.begin(UART_BAUD, SERIAL_8N1, UART_RX_PIN, UART_TX_PIN);
  Serial.setTimeout(20);
  camSerial.setTimeout(20);
  delay(500);

  configurarPinMotor(PIN_MOTOR_FL_A);
  configurarPinMotor(PIN_MOTOR_FL_B);
  configurarPinMotor(PIN_MOTOR_FR_A);
  configurarPinMotor(PIN_MOTOR_FR_B);
  configurarPinMotor(PIN_MOTOR_RL_A);
  configurarPinMotor(PIN_MOTOR_RL_B);
  configurarPinMotor(PIN_MOTOR_RR_A);
  configurarPinMotor(PIN_MOTOR_RR_B);
  detenerMotores();

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  pinzaServo.setPeriodHertz(50);
  izquierdaServo.setPeriodHertz(50);
  derechaServo.setPeriodHertz(50);

  pinzaServo.attach(PIN_SERVO_PINZA, SERVO_MIN_US, SERVO_MAX_US);
  izquierdaServo.attach(PIN_SERVO_IZQUIERDA, SERVO_MIN_US, SERVO_MAX_US);
  derechaServo.attach(PIN_SERVO_DERECHA, SERVO_MIN_US, SERVO_MAX_US);

  escribirServos();
  imprimirAyuda();
  imprimirPosiciones();
}

void loop() {
  leerPuerto(camSerial);
  leerPuerto(Serial);
  revisarTimeoutMotores();

  if (millis() - ultimoReporte >= REPORTE_MS) {
    ultimoReporte = millis();
    imprimirPosiciones();
  }
}
