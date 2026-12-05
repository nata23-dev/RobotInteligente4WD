/*
  Robot 4WD Nate - PRUEBA Y CALIBRACION DEL BRAZO

  Pines usados en Robot4WD_Nate_Control_Fabricante_v3:
    Pinza (gripper): GPIO 21
    Derecho       : GPIO 23
    Izquierdo     : GPIO 22

  IMPORTANTE:
  - No mueve ningun servo al encender la placa.
  - Mantiene detenidas las 4 ruedas configurando en LOW los
    8 pines de entrada de los 2 L298N.
  - Se activa UN servo a la vez, desde una pagina WiFi.
  - Para la primera prueba, desacopla el brazo/horn de ese servo.
    Si el mecanismo esta unido a los otros servos, podria bloquearse.
  - Al cambiar de servo, el anterior queda LIBRE (sin senal de control).
    Sostener el brazo para que no caiga por su peso.
  - La pagina muestra ANGULOS ORDENADOS, no mide la posicion real.
  - No conectar los servos directamente a un pin de 3.3 V del ESP32.

  Librerias:
    ESP32 Arduino core (incluye WiFi.h y WebServer.h)
    ESP32Servo (instalar desde el Gestor de bibliotecas)

  Para usarlo:
    1. Cargar el programa al ESP32 con Arduino IDE.
    2. Encender el robot, conectarse a la red WiFi BRAZO_NATE.
    3. Contrasena: CREDENCIAL_LOCAL_NO_PUBLICADA
    4. En el navegador abrir: http://192.168.4.1
    5. Sostener el brazo y activar UN servo, preferentemente desacoplado.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>

const char* AP_SSID = "BRAZO_NATE";
const char* AP_PASSWORD = "CREDENCIAL_LOCAL_NO_PUBLICADA";

constexpr uint8_t NUM_SERVOS = 3;
const uint8_t PIN_SERVO[NUM_SERVOS] = {21, 23, 22};
const char* NOMBRE_SERVO[NUM_SERVOS] = {"Pinza", "Derecho", "Izquierdo"};

// Aunque esta prueba solo controla el brazo, los L298N permanecen
// conectados al ESP32. Si dejamos estos pines flotando, una rueda
// puede girar sola mientras los jumpers ENA/ENB esten instalados.
const uint8_t PIN_MOTORES[8] = {13, 12, 14, 27, 26, 25, 33, 32};

void detenerTodasLasRuedas() {
  for (uint8_t i = 0; i < 8; i++) {
    pinMode(PIN_MOTORES[i], OUTPUT);
    digitalWrite(PIN_MOTORES[i], LOW);
  }
}

// Limites iniciales conservadores. Ajustarlos SOLO tras verificar
// los topes mecanicos reales de cada articulacion.
constexpr int ANGULO_MIN = 10;
constexpr int ANGULO_MAX = 170;
constexpr unsigned long INTERVALO_PASO_MS = 55; // 1 grado cada 55 ms

Servo servos[NUM_SERVOS];
WebServer servidor(80);

int servoActivo = -1;
int posicionOrdenada[NUM_SERVOS] = {90, 90, 90};
int posicionBase[NUM_SERVOS] = {90, 90, 90};
int objetivo = 90;
unsigned long ultimoPaso = 0;

const char PAGINA[] PROGMEM = R"HTML(
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Calibracion del brazo - Nate</title>
  <style>
    *{box-sizing:border-box}
    body{font-family:Arial,Helvetica,sans-serif;margin:0;background:#101827;color:#e7edf7}
    main{max-width:620px;margin:0 auto;padding:18px}
    h1{font-size:23px;margin-bottom:6px}
    .sub{color:#a9bbd4;line-height:1.5;font-size:14px}
    .alerta{background:#443020;border:1px solid #bc843a;padding:12px;border-radius:10px;line-height:1.5;margin:16px 0}
    .tarjeta{background:#1c2a3e;border:1px solid #34455b;padding:15px;border-radius:12px;margin:12px 0}
    .cabecera{display:flex;align-items:center;justify-content:space-between;gap:10px}
    h2{font-size:18px;margin:0 0 8px}
    .estado{font-size:13px;color:#a9bbd4}
    .fila{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;align-items:center}
    button{background:#306bd0;color:white;border:0;border-radius:8px;padding:11px 12px;font-size:14px;cursor:pointer}
    button:active{filter:brightness(1.25)}
    button.sec{background:#47576c}
    button.warn{background:#b9503f}
    input{width:75px;padding:10px;font-size:15px;color:white;background:#111a2a;border:1px solid #73839b;border-radius:7px}
    label{font-size:13px;color:#cbd7e6}
    #mensaje{min-height:22px;color:#d5e4f8;font-size:14px;margin-top:15px}
    .nota{font-size:13px;color:#b0c1d6;line-height:1.5}
  </style>
</head>
<body>
<main>
  <h1>Control individual del brazo</h1>
  <div class="sub">ESP32 / V3 · Pinza GPIO 21 · Derecho GPIO 23 · Izquierdo GPIO 22</div>
  <div class="alerta"><b>Antes de activar:</b> sostén el brazo. Para diagnosticar, prueba primero cada servo con su varilla o soporte desacoplado. Cambiar de servo libera el anterior; si zumba o se calienta sin moverse, apaga la alimentación.</div>
  <section id="tarjetas"></section>
  <div class="fila">
    <button class="warn" onclick="accion('/api/stop')">Detener movimiento</button>
    <button class="sec" onclick="soltar()">Liberar servo activo</button>
  </div>
  <p id="mensaje"></p>
  <p class="nota">No hay movimiento automático al iniciar. Los grados son órdenes enviadas, no una lectura del ángulo real. El botón «Base» mueve SOLO el servo activo hacia la base que guardaste para él.</p>
</main>
<script>
const nombres = ['Pinza', 'Derecho', 'Izquierdo'];
const pines = [21, 23, 22];
const panel = document.querySelector('#tarjetas');
for (let id=0; id<3; id++) {
  const s = document.createElement('div');
  s.className='tarjeta';
  s.innerHTML=`<div class="cabecera"><h2>${nombres[id]}</h2><span class="estado" id="estado${id}">Sin activar</span></div>
    <div class="nota">GPIO ${pines[id]} · Posición ordenada: <b id="pos${id}">90°</b> · Base: <b id="base${id}">90°</b></div>
    <div class="fila"><label for="inicio${id}">Ángulo al activar:</label>
    <input type="number" id="inicio${id}" min="10" max="170" value="90">
    <button onclick="activar(${id})">Activar solo este</button></div>
    <div class="fila">
    <button class="sec" onclick="mover(${id},-5)">−5°</button>
    <button class="sec" onclick="mover(${id},-2)">−2°</button>
    <button onclick="mover(${id},2)">+2°</button>
    <button onclick="mover(${id},5)">+5°</button></div>
    <div class="fila"><button class="sec" onclick="accion('/api/savebase?id='+${id})">Guardar base</button>
    <button class="sec" onclick="accion('/api/base?id='+${id})">Ir a mi base</button></div>`;
  panel.appendChild(s);
}
async function accion(ruta) {
  try {
    const r=await fetch(ruta,{cache:'no-store'});
    const mensaje=await r.text();
    document.querySelector('#mensaje').textContent=mensaje;
    await refrescar();
  } catch(e) {
    document.querySelector('#mensaje').textContent='Sin comunicación con el ESP32.';
  }
}
function activar(id){
  const angulo=Number(document.getElementById('inicio'+id).value);
  if(!Number.isInteger(angulo)||angulo<10||angulo>170){alert('Elige un ángulo entre 10 y 170.');return;}
  accion('/api/activate?id='+id+'&angle='+angulo);
}
function mover(id,delta){accion('/api/move?id='+id+'&delta='+delta);}
function soltar(){if(confirm('¿El brazo está sujeto? El servo dejará de sostenerlo.'))accion('/api/release');}
async function refrescar(){
  try{
    const r=await fetch('/api/state',{cache:'no-store'});
    if(!r.ok)return;
    const s=await r.json();
    for(let i=0;i<3;i++){
      document.getElementById('pos'+i).textContent=s.angles[i]+'°';
      document.getElementById('base'+i).textContent=s.bases[i]+'°';
      document.getElementById('estado'+i).textContent=s.active===i?(s.moving?'Moviendo':'Activo'):'Sin activar';
    }
  }catch(e){}
}
refrescar();setInterval(refrescar,1000);
</script>
</body>
</html>
)HTML";

void responderTexto(int codigo, const String &mensaje) {
  servidor.send(codigo, "text/plain; charset=utf-8", mensaje);
}

bool obtenerIdValido(int &id) {
  if (!servidor.hasArg("id")) {
    responderTexto(400, "Falta seleccionar un servo.");
    return false;
  }
  id = servidor.arg("id").toInt();
  if (id < 0 || id >= NUM_SERVOS) {
    responderTexto(400, "Servo no valido.");
    return false;
  }
  return true;
}

bool exigirActivo(int id) {
  if (servoActivo != id) {
    responderTexto(409, "Primero pulsa 'Activar solo este' en ese servo.");
    return false;
  }
  return true;
}

void activarServo() {
  int id;
  if (!obtenerIdValido(id)) return;
  if (!servidor.hasArg("angle")) {
    responderTexto(400, "Falta el angulo inicial.");
    return;
  }
  const int angulo = servidor.arg("angle").toInt();
  if (angulo < ANGULO_MIN || angulo > ANGULO_MAX) {
    responderTexto(400, "Angulo fuera del rango permitido (10-170). ");
    return;
  }

  // Detener el movimiento previo antes de cambiar el servo activo.
  if (servoActivo >= 0 && servoActivo != id) {
    servos[servoActivo].detach();
  }
  if (servoActivo != id) {
    servos[id].setPeriodHertz(50);
    servos[id].attach(PIN_SERVO[id], 1000, 2000);
  }

  servoActivo = id;
  posicionOrdenada[id] = angulo;
  objetivo = angulo;
  servos[id].write(angulo);
  ultimoPaso = millis();
  responderTexto(200, String(NOMBRE_SERVO[id]) + " activado a " + String(angulo) + " grados. Vigila el movimiento.");
}

void moverServo() {
  int id;
  if (!obtenerIdValido(id) || !exigirActivo(id)) return;
  if (!servidor.hasArg("delta")) {
    responderTexto(400, "Falta el desplazamiento.");
    return;
  }
  const int delta = servidor.arg("delta").toInt();
  if (delta != -5 && delta != -2 && delta != 2 && delta != 5) {
    responderTexto(400, "Solo se permiten pasos de 2 o 5 grados.");
    return;
  }
  objetivo = constrain(objetivo + delta, ANGULO_MIN, ANGULO_MAX);
  responderTexto(200, String(NOMBRE_SERVO[id]) + ": objetivo " + String(objetivo) + " grados.");
}

void guardarBase() {
  int id;
  if (!obtenerIdValido(id) || !exigirActivo(id)) return;
  if (posicionOrdenada[id] != objetivo) {
    responderTexto(409, "Espera a que termine de moverse para guardar la base.");
    return;
  }
  posicionBase[id] = posicionOrdenada[id];
  responderTexto(200, String("Base guardada para ") + NOMBRE_SERVO[id] + ": " + String(posicionBase[id]) + " grados.");
}

void irABase() {
  int id;
  if (!obtenerIdValido(id) || !exigirActivo(id)) return;
  objetivo = posicionBase[id];
  responderTexto(200, String("Volviendo SOLO ") + NOMBRE_SERVO[id] + " a su base (" + String(objetivo) + " grados).");
}

void detener() {
  if (servoActivo >= 0) objetivo = posicionOrdenada[servoActivo];
  responderTexto(200, "Movimiento detenido. El servo sigue sosteniendo su posicion.");
}

void liberar() {
  if (servoActivo >= 0) {
    servos[servoActivo].detach();
    servoActivo = -1;
  }
  responderTexto(200, "Servo liberado. Sostener el brazo: ya no mantiene el torque.");
}

void enviarEstado() {
  String json = "{\"active\":" + String(servoActivo);
  json += ",\"moving\":";
  json += (servoActivo >= 0 && objetivo != posicionOrdenada[servoActivo]) ? "true" : "false";
  json += ",\"angles\":[";
  for (int i=0; i<NUM_SERVOS; ++i) {
    if (i) json += ',';
    json += String(posicionOrdenada[i]);
  }
  json += "],\"bases\":[";
  for (int i=0; i<NUM_SERVOS; ++i) {
    if (i) json += ',';
    json += String(posicionBase[i]);
  }
  json += "]}";
  servidor.sendHeader("Cache-Control", "no-store");
  servidor.send(200, "application/json", json);
}

void setup() {
  // Primero asegurar las entradas de los L298N, ANTES de iniciar WiFi
  // o cualquier otra parte del programa.
  detenerTodasLasRuedas();

  Serial.begin(115200);
  delay(300);
  // Aqui NO se ejecuta .attach() ni .write() para ningun servo.
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASSWORD);

  servidor.on("/", HTTP_GET, []() { servidor.send_P(200, "text/html; charset=utf-8", PAGINA); });
  servidor.on("/api/state", HTTP_GET, enviarEstado);
  servidor.on("/api/activate", HTTP_GET, activarServo);
  servidor.on("/api/move", HTTP_GET, moverServo);
  servidor.on("/api/savebase", HTTP_GET, guardarBase);
  servidor.on("/api/base", HTTP_GET, irABase);
  servidor.on("/api/stop", HTTP_GET, detener);
  servidor.on("/api/release", HTTP_GET, liberar);
  servidor.onNotFound([]() { responderTexto(404, "Ruta no encontrada."); });
  servidor.begin();

  Serial.println("\nCalibrador de brazo listo (sin movimiento inicial).");
  Serial.print("WiFi: "); Serial.println(AP_SSID);
  Serial.print("IP: "); Serial.println(WiFi.softAPIP());
}

void loop() {
  servidor.handleClient();
  if (servoActivo < 0) return;

  const unsigned long ahora = millis();
  if (objetivo == posicionOrdenada[servoActivo] || ahora - ultimoPaso < INTERVALO_PASO_MS) return;

  ultimoPaso = ahora;
  posicionOrdenada[servoActivo] += (objetivo > posicionOrdenada[servoActivo]) ? 1 : -1;
  servos[servoActivo].write(posicionOrdenada[servoActivo]);
}
