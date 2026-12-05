/*
  ROBOT 4WD NATE - PUENTE ESP32 PARA PYTHON (V6)
  Unico objetivo del ESP32: ejecutar ordenes simples con limites y timeout.
  TODA la logica de movimiento, calibracion e IA reside en Python.

  ESP32 principal, NO ESP32-CAM.
  Conexion de motores: FL 26/25, FR 33/32, RL 13/12, RR 14/27.
  SG90: garra GPIO21 (35..60, referencia abierta 60),
        base GPIO18 (35..115, referencia centro 75).
  Los otros dos servos se dejan desconectados y la estructura se fija.
  Wi-Fi AP Robot4WD_Nate, 192.168.4.1.

  SEGURIDAD:
  - Al arrancar: motores apagados y servos sin PWM.
  - Toda orden motriz expira como maximo a los 700 ms sin renovacion.
  - /api/stop siempre disponible; los servos conservan su posicion.
  - ESP32 no detecta obstaculos, corriente, colisiones ni inclinacion.
  - Conservar jumpers ENA/ENB implica velocidad fija; no hay PWM de velocidad.
  - Los servos requieren una fuente de 5 V regulados y corriente suficiente,
    con GND comun. No alimentarlos desde 3V3 ni conectar 2x18650 directamente
    a VCC del servo si su voltaje excede la especificacion.
  - Al activar un servo ya montado puede dar un salto a su referencia.

  OTA: /api/update acepta firmware .bin solo si se compilo con particion OTA.
       El envio se autentica con X-Robot-Key; no apagar durante la actualizacion.
  Requiere ESP32 Arduino core, ESP32Servo, WiFi, WebServer y Update.
*/
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>
#include <Update.h>

const char* AP_SSID = "Robot4WD_Nate";
const char* AP_PASSWORD = "CREDENCIAL_LOCAL_NO_PUBLICADA";
const char* API_KEY = "CREDENCIAL_LOCAL_NO_PUBLICADA";  // Igualar con config.json de Python
WebServer server(80);

const uint8_t MOTOR_PINS[4][2] = {
  {26,25}, // delantera izquierda (FL)
  {33,32}, // delantera derecha (FR)
  {13,12}, // trasera izquierda (RL)
  {14,27}  // trasera derecha (RR)
};
const uint8_t SERVO_PINS[2] = {21,18}; // garra, giro
const int SERVO_MIN[2] = {35,35};
const int SERVO_MAX[2] = {60,115};
const int SERVO_INICIO[2] = {60,75};
Servo brazo[2];
bool brazoActivo[2] = {false,false};
int brazoActual[2] = {60,75};
int brazoObjetivo[2] = {60,75};
uint32_t ultimoPasoBrazo = 0;
const uint16_t SERVO_INTERVAL_MS = 65;
const int SERVO_STEP_DEG = 2;

bool motorActivo = false;
uint32_t motorInicio = 0;
uint16_t motorDuracion = 0;
bool otaPermitida = false;
bool otaBien = false;

void detenerMotores() {
  for (int i=0; i<4; ++i) {
    digitalWrite(MOTOR_PINS[i][0], LOW);
    digitalWrite(MOTOR_PINS[i][1], LOW);
  }
  motorActivo = false;
  motorDuracion = 0;
}
void ponerRueda(int idx,int dir) {
  digitalWrite(MOTOR_PINS[idx][0], dir > 0 ? HIGH : LOW);
  digitalWrite(MOTOR_PINS[idx][1], dir < 0 ? HIGH : LOW);
}
bool autorizado() { return server.header("X-Robot-Key") == API_KEY; }
void json(int codigo, const String& contenido) {
  server.sendHeader("Cache-Control", "no-store");
  server.send(codigo, "application/json; charset=utf-8", contenido);
}
bool exigirClave() {
  if (autorizado()) return true;
  json(403, "{\"error\":\"clave API incorrecta\"}");
  return false;
}
bool leerEntero(const String &param,int minimo,int maximo,int &valor) {
  if (!server.hasArg(param)) return false;
  String v=server.arg(param);
  if (v.length()==0 || v.length()>6) return false;
  int start=(v[0]=='-'?1:0);
  if (start==int(v.length())) return false;
  for(int k=start;k<int(v.length());++k) if(!isDigit(v[k])) return false;
  valor=v.toInt();
  return valor>=minimo && valor<=maximo;
}
void health() {
  if(!exigirClave()) return;
  json(200,"{\"ok\":true,\"firmware\":\"PythonBridgeV6\",\"wifi\":\"AP\"}");
}
void estado() {
  if(!exigirClave()) return;
  String s="{\"ok\":true,\"motor_activo\":";
  s += (motorActivo ? "true" : "false");
  s += ",\"garra\":";
  s += String(brazoActual[0]);
  s += ",\"base\":";
  s += String(brazoActual[1]);
  s += ",\"servo_garra_activo\":";
  s += (brazoActivo[0] ? "true" : "false");
  s += ",\"servo_base_activo\":";
  s += (brazoActivo[1] ? "true" : "false");
  s += ",\"ip\":\"";
  s += WiFi.softAPIP().toString();
  s += "\"}";
  json(200,s);
}
void drive() {
  if(!exigirClave()) return;
  int m[4],duracion=0;
  bool ok=leerEntero("fl",-1,1,m[0]) && leerEntero("fr",-1,1,m[1]) &&
          leerEntero("rl",-1,1,m[2]) && leerEntero("rr",-1,1,m[3]) &&
          leerEntero("ms",50,700,duracion);
  if(!ok) {detenerMotores();json(400,"{\"error\":\"fl/fr/rl/rr=-1,0,1 y ms=50..700\"}");return;}
  // El intervalo empieza DESPUES de fijar las salidas, no desde Python.
  for(int k=0;k<4;++k) ponerRueda(k,m[k]);
  motorInicio=millis();
  motorDuracion=(uint16_t)duracion;
  motorActivo=(m[0]||m[1]||m[2]||m[3]);
  json(200,"{\"ok\":true,\"ms\":"+String(duracion)+"}");
}
void servoOrden() {
  if(!exigirClave()) return;
  const String nombre=server.arg("nombre");
  int id=(nombre=="garra")?0:(nombre=="base")?1:-1;
  int grado=0;
  if(id<0 || !leerEntero("grado",0,180,grado)) {
    json(400,"{\"error\":\"servo o angulo invalido\"}");return;
  }
  if(grado < SERVO_MIN[id] || grado > SERVO_MAX[id]) {
    json(400,"{\"error\":\"fuera de limites mecanicos calibrados\"}");return;
  }
  if(!brazoActivo[id]) {
    brazo[id].setPeriodHertz(50);
    brazo[id].attach(SERVO_PINS[id],500,2400);
    brazoActual[id]=SERVO_INICIO[id];
    brazoObjetivo[id]=SERVO_INICIO[id];
    brazo[id].write(SERVO_INICIO[id]);
    brazoActivo[id]=true;
    ultimoPasoBrazo=millis();
  }
  brazoObjetivo[id]=grado;
  json(200,"{\"ok\":true,\"objetivo\":"+String(grado)+"}");
}
void releaseServo() {
  if(!exigirClave()) return;
  String nombre=server.arg("nombre");
  int id=(nombre=="garra")?0:(nombre=="base")?1:-1;
  if(id<0){json(400,"{\"error\":\"indicar garra o base\"}");return;}
  brazo[id].detach();
  digitalWrite(SERVO_PINS[id], LOW);
  pinMode(SERVO_PINS[id],OUTPUT);
  brazoActivo[id]=false;
  brazoActual[id]=SERVO_INICIO[id];
  brazoObjetivo[id]=SERVO_INICIO[id];
  json(200,"{\"ok\":true}");
}
void pasoServos() {
  uint32_t ahora=millis();
  if(uint32_t(ahora-ultimoPasoBrazo)<SERVO_INTERVAL_MS) return;
  ultimoPasoBrazo=ahora;
  for(int id=0;id<2;++id) {
    if(!brazoActivo[id] || brazoActual[id]==brazoObjetivo[id]) continue;
    int diferencia=brazoObjetivo[id]-brazoActual[id];
    int paso=min(SERVO_STEP_DEG,abs(diferencia));
    brazoActual[id]+=(diferencia>0)?paso:-paso;
    brazo[id].write(brazoActual[id]);
  }
}
// Recepcion opcional de firmware compilado para la particion OTA.
// Autenticacion: cabecera X-Robot-Key, ademas de la clave WiFi.
void uploadBin() {
  HTTPUpload &u=server.upload();
  if(u.status==UPLOAD_FILE_START) {
    otaPermitida=autorizado();
    otaBien=false;
    detenerMotores();
    if(otaPermitida) otaBien=Update.begin(UPDATE_SIZE_UNKNOWN,U_FLASH);
  } else if(u.status==UPLOAD_FILE_WRITE) {
    if(otaPermitida && otaBien && Update.write(u.buf,u.currentSize)!=u.currentSize) otaBien=false;
  } else if(u.status==UPLOAD_FILE_END) {
    if(otaPermitida && otaBien) otaBien=Update.end(true);
  } else if(u.status==UPLOAD_FILE_ABORTED) {
    Update.abort();otaBien=false;
  }
}
void finalizarOTA() {
  if(!autorizado()) {json(403,"{\"error\":\"sin autorizacion\"}");return;}
  bool ok=otaPermitida && otaBien && !Update.hasError();
  json(ok?200:500,ok?"{\"ok\":true,\"reinicio\":true}":"{\"error\":\"actualizacion fallida; comprobar particiones OTA\"}");
  if(ok) {delay(600);ESP.restart();}
}
void setup() {
  // Antes de iniciar Wi-Fi, todos los IN de los L298N quedan en bajo.
  for(int k=0;k<4;++k) {
    for(int x=0;x<2;++x) {
      digitalWrite(MOTOR_PINS[k][x],LOW);
      pinMode(MOTOR_PINS[k][x],OUTPUT);
    }
  }
  detenerMotores();
  for(int i=0;i<2;++i){digitalWrite(SERVO_PINS[i],LOW);pinMode(SERVO_PINS[i],OUTPUT);}
  Serial.begin(115200);
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID,AP_PASSWORD);
  const char* cabeceras[]={"X-Robot-Key"};
  server.collectHeaders(cabeceras,1);
  server.on("/api/health",HTTP_GET,health);
  server.on("/api/state",HTTP_GET,estado);
  server.on("/api/drive",HTTP_GET,drive);
  server.on("/api/servo",HTTP_GET,servoOrden);
  server.on("/api/release",HTTP_GET,releaseServo);
  server.on("/api/stop",HTTP_GET,[](){
    detenerMotores();
    if(exigirClave()) json(200,"{\"ok\":true,\"mensaje\":\"ruedas detenidas\"}");
  });
  server.on("/api/update",HTTP_POST,finalizarOTA,uploadBin);
  server.onNotFound([](){json(404,"{\"error\":\"ruta desconocida\"}");});
  server.begin();
  Serial.println("Puente Python V6 listo: http://192.168.4.1/api/health");
}
void loop() {
  server.handleClient();
  if(motorActivo && uint32_t(millis()-motorInicio)>=motorDuracion) detenerMotores();
  pasoServos();
}
