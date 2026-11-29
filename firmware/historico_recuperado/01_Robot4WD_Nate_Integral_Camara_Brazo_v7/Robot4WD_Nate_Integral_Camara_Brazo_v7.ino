/*
  ROBOT 4WD NATE - PANEL INTEGRADO v7 (RESPUESTA RESTAURADA)
  Kit Robodacta 4WD Mecanum + brazo de 3 servos + ESP32-CAM.

  CARGAR EXCLUSIVAMENTE EN EL ESP32 PRINCIPAL (puerto USB-C).
  NO se modifica la ESP32-CAM, cuya transmision de video YA funciona.

  DIAGRAMA CONFIRMADO POR ROBODACTA:
    ESP32-CAM GPIO14  -> ESP32 principal GPIO16 (RX2)
    ESP32-CAM GND     -> GND comun
    ESP32-CAM recibe alimentacion de 5 V por el montaje actual.

  IMPORTANTE: ESTE CODIGO RESPETA EL CABLEADO QUE NATE PROBO CON v3/v4.
    Pinza GPIO21, derecho fisico GPIO23, izquierdo fisico GPIO22.
    Centros ordenados: pinza 90, derecho 80, izquierdo 120 grados.
    Ruedas, en orden fisico: FL 26/25, FR 33/32, RL 13/12, RR 14/27.

  La ESP32-CAM crea la red ESP32CAM-CARRO y sirve su pagina en
  http://192.168.4.1. Este ESP32 se UNE como cliente a esa red,
  y abre NUESTRO panel en http://192.168.4.200.

  Nombre de la red de la camara y clave verificados por Nate: 
    ESP32CAM-CARRO / CREDENCIAL_LOCAL_NO_PUBLICADA.

  El ESP32 principal sigue intentando conectar con la camara incluso
  si arranca antes que ella. Tambien publica una red de diagnostico:
    Robot4WD_Nate / CREDENCIAL_LOCAL_NO_PUBLICADA -> http://192.168.10.1
  En la red de diagnostico SI se ven controles pero NO la camara.
  Para video+control en una sola pagina, conectarse a ESP32CAM-CARRO
  y abrir http://192.168.4.200 (cuando el enlace este establecido).

  CUIDADO:
    * Rangos restaurados del control web de pruebas de Robodacta.
      NO son limites mecanicos seguros. En el izquierdo, Nate observo
      un tope cerca de 150 grados. NO mantener un servo forzado.
    * Conservar los jumpers ENA/ENB: motores a velocidad fija.
    * Sujetar/apoyar el brazo antes de liberar los servos.
    * No probar ruedas sobre la mesa ni cerca de cables sueltos.
    * El boton PARAR congela los movimientos y para los motores,
      pero NO corta la corriente de los servos que sostienen el brazo.
    * La unica desconexion electrica real es el interruptor.
    * Compilar para ESP32 Dev Module con biblioteca ESP32Servo.

  v7: Se recupera EXACTAMENTE la velocidad de movimiento de servos de
  Control_Fabricante_v3 (5 grados cada 80 ms, para los tres servos en
  el mismo ciclo). Se recuperan botones +/-15 grados. El arranque
  conserva activacion separada para reducir el pico inicial de consumo.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESP32Servo.h>

// ====== RED / CAMARA ===================================================
const char* CAMARA_SSID = "ESP32CAM-CARRO";
const char* CAMARA_CLAVE = "CREDENCIAL_LOCAL_NO_PUBLICADA";
const IPAddress IP_CAMARA(192, 168, 4, 1);
const IPAddress IP_PANEL(192, 168, 4, 200);
const IPAddress MASCARA_RED(255, 255, 255, 0);
const IPAddress IP_DIAGNOSTICO(192, 168, 10, 1);

const char* RESPALDO_SSID = "Robot4WD_Nate";
const char* RESPALDO_CLAVE = "CREDENCIAL_LOCAL_NO_PUBLICADA";

bool modoRespaldo = false;
bool camaraConectadaAntes = false;
unsigned long ultimoIntentoRed = 0;
unsigned int intentosConexion = 0;
const unsigned long REINTENTO_RED_MS = 12000;
WebServer servidor(80);

// El firmware original de la camara envia ordenes a RX2 por GPIO16.
HardwareSerial camSerial(2);
const int PIN_UART_RX = 16;
const int PIN_UART_TX = 17; // No conectar si el kit solo tiene un cable de senal.
const unsigned long BAUDIOS_CAMARA = 115200;
String bufferCamara;
unsigned long ultimoCaracterCamara = 0;
// Evita que la pagina original mande movimientos inadvertidos al cargar.
// Se puede habilitar expresamente desde nuestro panel.
bool permitirUARTOriginal = false;

// ====== RUEDAS: ORDEN FISICO VERIFICADO EN v3 ===========================
const int PIN_FL_A = 26, PIN_FL_B = 25;
const int PIN_FR_A = 33, PIN_FR_B = 32;
const int PIN_RL_A = 13, PIN_RL_B = 12;
const int PIN_RR_A = 14, PIN_RR_B = 27;
const bool INVERTIR_FL = false;
const bool INVERTIR_FR = false;
const bool INVERTIR_RL = false;
const bool INVERTIR_RR = false;

// Los L298N tienen ENA/ENB con jumper. No hay control real de velocidad.
const int POTENCIA_LOGICA = 180; // Solo signo: - / 0 / +.
const unsigned long TIEMPO_MAX_MOTOR_MS = 1200;
const unsigned long PULSO_PRUEBA_MS = 280;
bool motorActivo = false;
bool pulsoPrueba = false;
unsigned long ultimoComandoMotor = 0;
String direccionMotor = "S";

// ====== BRAZO: PINES Y CENTROS YA PROBADOS =============================
// Orden: 0 = PINZA, 1 = DERECHO, 2 = IZQUIERDO.
const int PIN_SERVO[3] = {21, 23, 22};
const char* NOMBRE_SERVO[3] = {"Pinza", "Derecho", "Izquierdo"};
const int CENTRO_SERVO[3] = {90, 80, 120};

// Restaurados EXACTAMENTE de los rangos del control web de pruebas v3:
// Pinza 1..180, derecho 1..180, izquierdo 70..180.
// ATENCION: Nate detecto un TOPE MECANICO izquierdo cerca de 150.
// No es seguro llegar al limite solo porque el software lo permite.
const int MIN_SERVO[3] = {1, 1, 70};
const int MAX_SERVO[3] = {180, 180, 180};

Servo servo[3];
int posicionServo[3] = {90, 80, 120};
int objetivoServo[3] = {90, 80, 120};
bool brazoActivo = false;
bool brazoActivando = false;
int siguienteServoActivar = 0;
unsigned long proximaActivacion = 0;
unsigned long ultimoPasoServo = 0;
// MISMA VELOCIDAD de v3 que Nate confirmo funcional: 5 grados/80 ms.
const int PASO_SERVO_GRADOS = 5;
const unsigned long INTERVALO_SERVO_MS = 80;
const unsigned long PAUSA_ENTRE_ACTIVACIONES_MS = 300;
const int SERVO_MIN_US = 500;
const int SERVO_MAX_US = 2400;

bool paradaBloqueada = false;

// ====== INTERFAZ COMPLETA (sin dependencias externas) ==================
const char PAGINA[] PROGMEM = R"HTMLNATE(
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
  <meta name="theme-color" content="#0b1219">
  <title>Nate · Robot 4WD</title>
  <style>
  :root{--bg:#091118;--card:#111e29;--line:#2a3e4a;--text:#edf8fa;
    --muted:#9fb3c0;--accent:#5ce2bb;--blue:#79bffd;--red:#ff7b89;
    --amber:#f2c97d;--radius:19px;}
  *{box-sizing:border-box}html{scroll-behavior:smooth}
  body{margin:0;background:radial-gradient(ellipse at 5% 0%,#132e38 0,transparent 36%),
    var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
  button,input{font:inherit}button{cursor:pointer;touch-action:manipulation}
  button:disabled{opacity:.45;cursor:not-allowed}
  .wrap{width:min(1250px,calc(100% - 32px));margin:auto;padding:24px 0 45px}
  header{display:flex;align-items:center;justify-content:space-between;gap:16px;
    border-bottom:1px solid var(--line);padding:7px 0 21px;margin-bottom:22px;flex-wrap:wrap}
  .brand{display:flex;align-items:center;gap:13px}
  .logo{width:49px;height:49px;border:1px solid #4b877b;border-radius:15px;
    display:grid;place-items:center;background:#16352f;color:var(--accent);font-weight:900;font-size:23px}
  h1{font-size:clamp(21px,3vw,28px);margin:0;letter-spacing:-.045em}
  h2{font-size:19px;margin:0 0 5px;letter-spacing:-.02em}
  h3{font-size:14px;margin:0 0 6px;color:var(--text)}
  p{margin:0;color:var(--muted)}.sub{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}
  .status{border:1px solid #2a5147;border-radius:25px;background:#112c28;
    padding:8px 13px;color:var(--accent);font-weight:650;font-size:13px;white-space:nowrap}
  .dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:currentColor;margin-right:6px}
  .columns{display:grid;grid-template-columns:minmax(0,1.12fr) minmax(320px,.88fr);gap:18px}
  .stack{display:grid;gap:18px;align-content:start}
  .panel{border:1px solid var(--line);background:linear-gradient(145deg,#152630,#111c27);
    border-radius:var(--radius);padding:20px;box-shadow:0 14px 38px #0002;min-width:0}
  .panel-head{display:flex;justify-content:space-between;align-items:start;gap:14px;margin-bottom:16px;flex-wrap:wrap}
  .tag{font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:var(--accent);border:1px solid #36534e;
    background:#162f2b;border-radius:7px;padding:5px 8px;white-space:nowrap}
  .video{width:100%;aspect-ratio:4/3;max-height:440px;display:grid;place-items:center;background:#03080d;
    border:1px solid #314854;border-radius:14px;overflow:hidden;position:relative}
  .video img{width:100%;height:100%;object-fit:contain;display:none}
  .video iframe{width:100%;height:100%;border:0;background:white;display:none}
  .cam-note{color:var(--muted);text-align:center;padding:22px}
  .toolbar{display:flex;gap:8px;flex-wrap:wrap;margin-top:11px}
  .btn{border:1px solid #3a5863;color:var(--text);background:#233a46;border-radius:11px;
    padding:11px 14px;font-weight:650;transition:background .15s,border .15s}
  .btn:hover{background:#2f505d}.btn:active{transform:translateY(1px)}
  .btn-primary{background:#205245;border-color:#438e74;color:#c9fce8}
  .btn-primary:hover{background:#276853}.btn-danger{background:#682a35;border-color:#ab5867;color:#ffe1e6}
  .btn-danger:hover{background:#87313f}.btn-muted{background:#182833;color:#c1d6dd}
  .inline-note{font-size:12px;line-height:1.5;margin-top:12px;color:var(--muted)}
  .drive{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;max-width:375px;margin:12px auto}
  .drive button{height:69px;border:1px solid #426377;background:#203643;border-radius:13px;
    color:#def1fa;font-size:25px;font-weight:800;touch-action:none;user-select:none;
    -webkit-user-select:none;-webkit-touch-callout:none}
  .drive button:active,.drive button.pressed{background:#307e72;border-color:#68ddbf;color:white}
  .drive .halt{background:#6a2935;border-color:#ad5764;color:white;font-size:14px}
  .drive .turn{font-size:16px;letter-spacing:0}
  .help{text-align:center;font-size:12px;color:var(--muted);margin-top:7px}
  .servo{padding:14px 0;border-top:1px solid var(--line)}
  .servo:first-of-type{border-top:0}
  .servo-title{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:11px}
  .name{font-weight:750;font-size:15px}.pin{display:block;font-size:11px;color:var(--muted);font-weight:450}
  .angle{font-weight:800;font-size:23px;min-width:64px;text-align:right;font-variant-numeric:tabular-nums;color:var(--accent)}
  .slider{width:100%;accent-color:var(--accent);height:26px;cursor:pointer}
  .servo-row{display:flex;align-items:center;justify-content:space-between;gap:7px;margin-top:8px}
  .servo-row .btn{flex:1;padding:10px 5px}
  .range-note{font-size:11px;color:var(--muted);margin-top:5px}
  .arm-actions{display:grid;grid-template-columns:repeat(2,1fr);gap:9px;margin-bottom:13px}
  .arm-actions button:last-child{grid-column:1/-1}
  .emergency{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:18px}
  .emergency button{padding:15px 12px}.emergency .btn-danger{font-size:18px}
  .notice{margin-top:17px;border-radius:12px;background:#302919;border:1px solid #645537;
    padding:12px;color:#f3dba5;font-size:12px}
  .log{margin-top:18px;padding:14px 16px;background:#10232a;border:1px solid #2d4b52;
    border-radius:12px;color:#b8d4dd;min-height:60px;white-space:pre-wrap;word-break:break-word}
  .footer{font-size:12px;color:#718f9c;text-align:center;margin-top:25px}
  .kbd{display:inline-block;border:1px solid #456371;border-radius:5px;padding:1px 6px;color:#c4e6f0}
  @media(max-width:850px){.columns{grid-template-columns:1fr}.video{max-height:550px}}
  @media(max-width:450px){.wrap{width:min(100% - 20px,460px);padding-top:13px}
    .panel{padding:15px}.drive button{height:59px}.arm-actions{grid-template-columns:1fr}
    .arm-actions button:last-child{grid-column:auto}.emergency{grid-template-columns:1fr}}
  </style>
</head>
<body>
<main class="wrap">
  <header>
    <div class="brand"><div class="logo">N</div><div><div class="sub">Control de misión</div>
      <h1>Robot 4WD · Nate</h1><p>Ruedas Mecanum / brazo / cámara en vivo</p></div></div>
    <div id="estadoRed" class="status"><span class="dot"></span>Conectando...</div>
  </header>
  <div class="columns">
    <div class="stack">
      <section class="panel">
        <div class="panel-head"><div><h2>Cámara en vivo</h2><p>ESP32-CAM · ESP32CAM-CARRO</p></div>
          <span class="tag">Transmisión Wi-Fi</span></div>
        <div class="video">
          <div id="mensajeVideo" class="cam-note">Buscando transmisión de la cámara...</div>
          <img id="imagenVideo" alt="Video de la cámara del robot">
          <iframe id="paginaCamara" title="Página original de video de ESP32-CAM"></iframe>
        </div>
        <div class="toolbar">
          <button class="btn btn-primary" onclick="buscarVideo()">Reintentar video</button>
          <button class="btn" onclick="verCamaraOriginal()">Vista original</button>
          <button class="btn btn-muted" onclick="pausarVideo()">Pausar video (probar respuesta)</button>
          <button class="btn btn-muted" onclick="window.open('http://192.168.4.1/','_blank')">Abrir cámara aparte</button>
        </div>
        <div class="toolbar"><button class="btn btn-muted" id="uartBoton" onclick="alternarUART()">Habilitar botones originales</button></div>
        <p id="estadoVideo" class="inline-note">La cámara conserva su programa de fábrica. Para el video, conecta el celular a ESP32CAM-CARRO y abre esta página en http://192.168.4.200. Sus botones originales están deshabilitados por seguridad.</p>
        <p id="estadoConexion" class="inline-note">Comprobando enlace entre ESP32 principal y cámara...</p>
      </section>
      <section class="panel">
        <div class="panel-head"><div><h2>Movimiento del carro</h2><p>Mantén presionado para desplazarte; suelta para parar.</p></div>
          <span class="tag">Velocidad fija</span></div>
        <div class="drive" id="drive">
          <button data-dir="FL" aria-label="Diagonal frontal izquierda">↖</button>
          <button data-dir="F" aria-label="Adelante">↑</button>
          <button data-dir="FR" aria-label="Diagonal frontal derecha">↗</button>
          <button data-dir="L" aria-label="Lateral izquierda">←</button>
          <button class="halt" onclick="pararTodo()" aria-label="Parar todo">PARAR</button>
          <button data-dir="R" aria-label="Lateral derecha">→</button>
          <button data-dir="BL" aria-label="Diagonal trasera izquierda">↙</button>
          <button data-dir="B" aria-label="Atrás">↓</button>
          <button data-dir="BR" aria-label="Diagonal trasera derecha">↘</button>
        </div>
        <div class="toolbar" style="justify-content:center">
          <button class="btn turn" data-dir="TL">↶ Girar izquierda</button>
          <button class="btn turn" data-dir="TR">Girar derecha ↷</button>
        </div>
        <p class="help">Teclado opcional: flechas y A / D para giros.</p>
        <div class="toolbar" style="justify-content:center;margin-top:16px">
          <button class="btn btn-muted" onclick="pulso('F')">Probar avance (0.28 s)</button>
          <button class="btn btn-muted" onclick="pulso('B')">Probar retroceso (0.28 s)</button>
        </div>
        <p class="inline-note">Seguridad: las ruedas se apagan automáticamente si dejan de llegar órdenes durante 1.2 segundos. Los puentes L298N tienen jumpers ENA/ENB; por eso no incluimos un deslizador de velocidad ficticio.</p>
      </section>
    </div>
    <div class="stack">
      <section class="panel">
        <div class="panel-head"><div><h2>Brazo robótico</h2><p>Movimiento de prueba recuperado: 5° cada 80 ms.</p></div>
          <span class="tag">Rangos fabricante</span></div>
        <div class="arm-actions">
          <button class="btn btn-primary" onclick="activarBrazo()">Activar brazo</button>
          <button class="btn btn-primary" onclick="posicionBase()">↺ POSICIÓN BASE</button>
          <button class="btn btn-muted" onclick="liberarBrazo()">Liberar servos (con soporte)</button>
        </div>
        <p class="inline-note" style="margin:0 0 12px">Centros comprobados: pinza 90°, derecho 80°, izquierdo 120°. Durante un ajuste se detienen las ruedas. Puedes conducir con el brazo inmóvil mientras sostiene su posición.</p>
        <div id="servos"></div>
        <div class="notice"><strong>Rangos originales recuperados:</strong> pinza 1°–180°, derecho 1°–180°, izquierdo 70°–180°. <strong>¡Cuidado!</strong> El brazo izquierdo ya mostró un tope cerca de 150°. No insistas hacia ese extremo si hay resistencia o zumbido fuerte; apaga el robot. Los ángulos mostrados son órdenes, no mediciones físicas.</div>
      </section>
      <section class="panel">
        <h2>Seguridad y estado</h2>
        <p>Al pulsar PARAR TODO se bloquean órdenes nuevas hasta REANUDAR.</p>
        <div class="emergency">
          <button class="btn btn-danger" onclick="pararTodo()">■ PARAR TODO</button>
          <button class="btn btn-primary" onclick="reanudar()">↺ REANUDAR</button>
        </div>
        <div id="estado" class="log">Listo para comprobar el estado del ESP32.</div>
        <p class="inline-note">PARAR conserva la señal de sujeción del brazo; liberar o apagar puede hacer que baje por gravedad. Levanta el carro en la primera prueba de ruedas.</p>
      </section>
    </div>
  </div>
  <p class="footer">Nate · KIT Robodacta 4WD · Control integrado v7 · Uso local, sin Internet</p>
</main>
<script>
const modelos=[
  {nombre:'Pinza',pin:21,centro:90,min:1,max:180},
  {nombre:'Derecho',pin:23,centro:80,min:1,max:180},
  {nombre:'Izquierdo',pin:22,centro:120,min:70,max:180}
];
let bloqueo=false,brazo=false,uart=false,motorTimer=null,motorActual='',tecla='',videoIntento=0;
let camaraLista=false,videoPausado=false;
// Evita que el sondeo de estado revierta visualmente un angulo recien pedido.
const ultimaInteraccionServo=[0,0,0];
const $=id=>document.getElementById(id);
const log=m=>{$('estado').textContent=m};
async function enviar(ruta,silencioso=false){
  try{
    const r=await fetch(ruta,{cache:'no-store'});
    const t=await r.text();
    if(!r.ok||!silencioso)log((r.ok?'':'AVISO: ')+t);
    return r.ok;
  }catch(e){if(!silencioso)log('Sin comunicación: comprueba la red Wi-Fi del robot.');return false}
}
function renderServos(){
  $('servos').innerHTML=modelos.map((s,i)=>`<div class="servo">
    <div class="servo-title"><div class="name">${s.nombre}<span class="pin">GPIO ${s.pin}</span></div>
    <div class="angle" id="valor${i}">${s.centro}°</div></div>
    <input class="slider" id="slider${i}" type="range" min="${s.min}" max="${s.max}" value="${s.centro}"
      oninput="editarSlider(${i})" onchange="aplicarServo(${i})">
    <div class="servo-row"><button class="btn" onclick="sumarServo(${i},-15)">−15°</button>
    <button class="btn" onclick="sumarServo(${i},-5)">−5°</button>
    <button class="btn btn-muted" onclick="ponerCentro(${i})">Centro</button>
    <button class="btn" onclick="sumarServo(${i},5)">+5°</button>
    <button class="btn" onclick="sumarServo(${i},15)">+15°</button></div>
    <div class="range-note">Rango provisional: ${s.min}° a ${s.max}°</div></div>`).join('');
}
function valorSlider(i){$('valor'+i).textContent=$('slider'+i).value+'°'}
function editarSlider(i){ultimaInteraccionServo[i]=Date.now();valorSlider(i)}
function sumarServo(i,d){const x=$('slider'+i);x.value=Math.max(+x.min,Math.min(+x.max,+x.value+d));valorSlider(i);aplicarServo(i)}
function ponerCentro(i){$('slider'+i).value=modelos[i].centro;valorSlider(i);aplicarServo(i)}
function aplicarServo(i){
  ultimaInteraccionServo[i]=Date.now();
  if(!brazo){log('Primero toca Activar brazo.');return}
  if(bloqueo){log('Primero presiona REANUDAR.');return}
  enviar('/api/servo?id='+i+'&a='+encodeURIComponent($('slider'+i).value));
}
async function activarBrazo(){
  const ok=await enviar('/api/arm?on=1');
  // Mientras los tres servos se activan uno por uno, ya se pueden recibir
  // nuevas ordenes y aplicarlas al terminar el arranque.
  if(ok)brazo=true;
  actualizarEstado();
}
async function posicionBase(){await enviar('/api/centros');actualizarEstado()}
async function alternarUART(){await enviar('/api/uart?enabled='+(uart?'0':'1'));actualizarEstado()}
async function liberarBrazo(){
  if(confirm('El brazo puede caer al liberar los servos. ¿Ya está apoyado y sujeto?')){
    await enviar('/api/arm?on=0');actualizarEstado();
  }
}
async function pararTodo(){detenerEnvios();bloqueo=true;await enviar('/api/stop');actualizarEstado()}
async function reanudar(){await enviar('/api/resume');actualizarEstado()}

function detenerEnvios(){
  if(motorTimer!==null){clearInterval(motorTimer);motorTimer=null}
  motorActual='';document.querySelectorAll('[data-dir].pressed').forEach(b=>b.classList.remove('pressed'));
}
async function soltarMotor(){
  if(!motorActual)return;
  detenerEnvios();await enviar('/api/drive?d=S',true);
}
function sostenerMotor(dir,elemento){
  if(bloqueo){log('Robot detenido: presiona REANUDAR.');return}
  if(motorActual===dir)return;
  detenerEnvios();motorActual=dir;
  if(elemento)elemento.classList.add('pressed');
  enviar('/api/drive?d='+dir,true);
  motorTimer=setInterval(()=>{if(motorActual===dir)enviar('/api/drive?d='+dir,true)},400);
}
function pulso(dir){
  if(bloqueo){log('Primero presiona REANUDAR.');return}
  enviar('/api/pulse?d='+dir);
}
for(const b of document.querySelectorAll('[data-dir]')){
  b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);sostenerMotor(b.dataset.dir,b)});
  b.addEventListener('pointerup',e=>{e.preventDefault();soltarMotor()});
  b.addEventListener('pointercancel',()=>soltarMotor());
  b.addEventListener('lostpointercapture',()=>soltarMotor());
}
const teclas={ArrowUp:'F',ArrowDown:'B',ArrowLeft:'L',ArrowRight:'R',a:'TL',d:'TR'};
document.addEventListener('keydown',e=>{
  const d=teclas[e.key];if(!d||e.repeat||e.target.tagName==='INPUT')return;
  e.preventDefault();tecla=e.key;sostenerMotor(d,null);
});
document.addEventListener('keyup',e=>{if(e.key===tecla){tecla='';soltarMotor()}});
window.addEventListener('blur',()=>soltarMotor());
document.addEventListener('pagehide',()=>{detenerEnvios();navigator.sendBeacon?.('/api/stopmotor')});
document.addEventListener('visibilitychange',()=>{if(document.hidden)soltarMotor()});

async function actualizarEstado(){
  try{
    const r=await fetch('/api/state',{cache:'no-store'});if(!r.ok)throw new Error();
    const s=await r.json();brazo=!!s.arm||!!s.activating;bloqueo=!!s.blocked;uart=!!s.uart;
    $('uartBoton').textContent=uart?'Deshabilitar botones originales':'Habilitar botones originales';
    $('uartBoton').classList.toggle('btn-primary',uart);
    $('estadoRed').innerHTML='<span class="dot"></span>'+(s.camera?'Cámara y control conectados':'Buscando cámara...');
    $('estadoRed').style.color=s.camera?'var(--accent)':'var(--amber)';
    if(!s.camera){
      $('estadoConexion').textContent='ESP32 principal aún no conectado a la cámara. Intentos: '+s.attempts+
        '; estado Wi-Fi: '+s.wifiStatus+'. En la red Robot4WD_Nate puedes usar esta página en http://192.168.10.1; cuando conecte, usa ESP32CAM-CARRO y http://192.168.4.200 para ver video.';
    }else{
      $('estadoConexion').textContent='Enlace establecido. Para usar cámara y controles juntos: red ESP32CAM-CARRO, página http://192.168.4.200.';
    }
    const panelEnRedCamara=location.hostname==='192.168.4.200';
    if(s.camera&&panelEnRedCamara&&!camaraLista&&!videoPausado){camaraLista=true;verCamaraOriginal()}
    if((!s.camera||!panelEnRedCamara)&&camaraLista){
      camaraLista=false;ocultarVistas();$('paginaCamara').src='about:blank';
      $('mensajeVideo').textContent='Para ver video cambia a ESP32CAM-CARRO y abre http://192.168.4.200';
    }
    if(bloqueo){$('estado').textContent='PARADA DE SEGURIDAD ACTIVADA.\nPulsa REANUDAR para permitir movimientos.'}
    for(let i=0;i<3;i++){
      const x=$('slider'+i);if(!x)continue;
      // Los paquetes de estado pueden llegar antes que la orden del servo.
      // No pisar durante 2 s el ultimo cambio pedido por el usuario.
      if(Date.now()-ultimaInteraccionServo[i]<2000)continue;
      if(document.activeElement!==x&&Math.abs(+x.value-s.target[i])>0){
        x.value=s.target[i];valorSlider(i);
      }
    }
  }catch(e){$('estadoRed').innerHTML='<span class="dot"></span>Sin conexión';$('estadoRed').style.color='var(--red)'}
}

const videoUrls=[
  'http://192.168.4.1:81/stream',
  'http://192.168.4.1/stream',
  'http://192.168.4.1/video',
  'http://192.168.4.1/mjpeg'
];
function ocultarVistas(){
  $('imagenVideo').style.display='none';$('paginaCamara').style.display='none';
  $('mensajeVideo').style.display='block';
}
function pausarVideo(){
  videoPausado=true;camaraLista=false;videoIntento++;
  $('imagenVideo').src='';$('paginaCamara').src='about:blank';ocultarVistas();
  $('mensajeVideo').textContent='Video pausado. Prueba ahora los botones +/-15 del brazo y compara el tiempo de respuesta.';
  $('estadoVideo').textContent='Puedes recuperar la imagen pulsando «Vista original» o «Reintentar video».';
}
function verCamaraOriginal(){
  videoPausado=false;camaraLista=true;videoIntento++;ocultarVistas();
  $('imagenVideo').src='';$('paginaCamara').src='http://192.168.4.1/';
  $('paginaCamara').style.display='block';$('mensajeVideo').style.display='none';
  $('estadoVideo').textContent='Vista original de la ESP32-CAM. Si la página no admite incrustación, usa «Abrir cámara aparte».';
}
function buscarVideo(){
  videoPausado=false;camaraLista=true;
  const actual=++videoIntento;
  const img=$('imagenVideo');ocultarVistas();$('paginaCamara').src='about:blank';
  let indice=0,temporizador=null;
  function siguiente(){
    if(actual!==videoIntento)return;
    clearTimeout(temporizador);
    if(indice>=videoUrls.length){verCamaraOriginal();return}
    const url=videoUrls[indice++];
    $('mensajeVideo').textContent='Probando transmisión directa '+indice+'/'+videoUrls.length+'...';
    img.onload=()=>{
      if(actual!==videoIntento)return;
      clearTimeout(temporizador);img.style.display='block';$('mensajeVideo').style.display='none';
      $('estadoVideo').textContent='Video directo conectado: '+url;
    };
    img.onerror=()=>siguiente();
    img.src=url;
    temporizador=setTimeout(()=>{
      if(img.style.display!=='block')siguiente();
    },2700);
  }
  siguiente();
}
renderServos();actualizarEstado();setInterval(actualizarEstado,1300);
</script>
</body>
</html>
)HTMLNATE";

// ====== UTILIDADES =====================================================
void responder(int codigo, const String& texto) {
  servidor.send(codigo, "text/plain; charset=utf-8", texto);
}

bool esNumero(const String& s) {
  if (s.length() == 0) return false;
  for (unsigned i = 0; i < s.length(); ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
  }
  return true;
}

void escribirMotor(int a, int b, int orden, bool invertir) {
  if (invertir) orden = -orden;
  if (orden > 0) {
    digitalWrite(a, HIGH);
    digitalWrite(b, LOW);
  } else if (orden < 0) {
    digitalWrite(a, LOW);
    digitalWrite(b, HIGH);
  } else {
    digitalWrite(a, LOW);
    digitalWrite(b, LOW);
  }
}

void escribirRuedas(int fl, int fr, int rl, int rr) {
  escribirMotor(PIN_FL_A, PIN_FL_B, fl, INVERTIR_FL);
  escribirMotor(PIN_FR_A, PIN_FR_B, fr, INVERTIR_FR);
  escribirMotor(PIN_RL_A, PIN_RL_B, rl, INVERTIR_RL);
  escribirMotor(PIN_RR_A, PIN_RR_B, rr, INVERTIR_RR);
}

void pararRuedas() {
  escribirRuedas(0, 0, 0, 0);
  motorActivo = false;
  pulsoPrueba = false;
  direccionMotor = "S";
}

bool brazoSeEstaMoviendo() {
  if (brazoActivando) return true;
  if (!brazoActivo) return false;
  for (int i = 0; i < 3; ++i) {
    if (posicionServo[i] != objetivoServo[i]) return true;
  }
  return false;
}

bool direccionValida(const String& d) {
  return d == "F" || d == "B" || d == "L" || d == "R" ||
         d == "FL" || d == "FR" || d == "BL" || d == "BR" ||
         d == "TL" || d == "TR";
}

bool moverRuedas(String d, bool unPulso = false) {
  d.toUpperCase();
  if (d == "S") { pararRuedas(); return true; }
  if (!direccionValida(d) || paradaBloqueada || brazoSeEstaMoviendo()) {
    pararRuedas();
    return false;
  }
  const int v = POTENCIA_LOGICA;
  // Signos originales de Robodacta; asignacion fisica corregida en v3.
  if      (d == "F")  escribirRuedas(-v, v, -v, v);
  else if (d == "B")  escribirRuedas(v, -v, v, -v);
  else if (d == "L")  escribirRuedas(-v, -v, v, v);
  else if (d == "R")  escribirRuedas(v, v, -v, -v);
  else if (d == "FL") escribirRuedas(-v, 0, 0, v);
  else if (d == "FR") escribirRuedas(0, v, -v, 0);
  else if (d == "BL") escribirRuedas(0, -v, v, 0);
  else if (d == "BR") escribirRuedas(v, 0, 0, -v);
  else if (d == "TL") escribirRuedas(-v, -v, -v, -v);
  else if (d == "TR") escribirRuedas(v, v, v, v);
  motorActivo = true;
  pulsoPrueba = unPulso;
  direccionMotor = d;
  ultimoComandoMotor = millis();
  return true;
}

void congelarBrazo() {
  for (int i = 0; i < 3; ++i) objetivoServo[i] = posicionServo[i];
}

void pararTodo() {
  pararRuedas();
  congelarBrazo();
  paradaBloqueada = true;
}

void liberarBrazo() {
  pararRuedas();
  brazoActivando = false;
  brazoActivo = false;
  for (int i = 0; i < 3; ++i) {
    if (servo[i].attached()) servo[i].detach();
    pinMode(PIN_SERVO[i], OUTPUT);
    digitalWrite(PIN_SERVO[i], LOW);
    posicionServo[i] = CENTRO_SERVO[i];
    objetivoServo[i] = CENTRO_SERVO[i];
  }
}

bool activarBrazo() {
  if (paradaBloqueada) return false;
  if (brazoActivo || brazoActivando) return true;
  pararRuedas();
  siguienteServoActivar = 0;
  proximaActivacion = millis();
  brazoActivando = true;
  // Reposiciona uno por uno, NO los tres en un mismo instante.
  for (int i = 0; i < 3; ++i) {
    posicionServo[i] = CENTRO_SERVO[i];
    objetivoServo[i] = CENTRO_SERVO[i];
  }
  return true;
}

void actualizarBrazo(unsigned long ahora) {
  if (brazoActivando && (long)(ahora - proximaActivacion) >= 0) {
    const int i = siguienteServoActivar;
    servo[i].setPeriodHertz(50);
    servo[i].attach(PIN_SERVO[i], SERVO_MIN_US, SERVO_MAX_US);
    servo[i].write(posicionServo[i]);
    ++siguienteServoActivar;
    proximaActivacion = ahora + PAUSA_ENTRE_ACTIVACIONES_MS;
    if (siguienteServoActivar >= 3) {
      brazoActivando = false;
      brazoActivo = true;
      Serial.println("Brazo activado en centros: 90 / 80 / 120.");
    }
    return;
  }
  if (!brazoActivo || ahora - ultimoPasoServo < INTERVALO_SERVO_MS) return;
  ultimoPasoServo = ahora;
  // RESTAURADO de v3: actualizar los tres servos en el mismo ciclo.
  // La version v6 movia solo uno 2 grados cada 75 ms, multiplicando el
  // tiempo de espera cuando dos o tres articulaciones tenian ordenes.
  bool cambio = false;
  for (int i = 0; i < 3; ++i) {
    const int diferencia = objetivoServo[i] - posicionServo[i];
    if (diferencia == 0) continue;
    const int paso = min(PASO_SERVO_GRADOS, abs(diferencia));
    posicionServo[i] += (diferencia > 0) ? paso : -paso;
    cambio = true;
  }
  if (cambio) {
    for (int i = 0; i < 3; ++i) servo[i].write(posicionServo[i]);
  }
}

bool asignarObjetivoServo(int id, int angulo) {
  if (id < 0 || id > 2 || paradaBloqueada || (!brazoActivo && !brazoActivando)) return false;
  if (angulo < MIN_SERVO[id] || angulo > MAX_SERVO[id]) return false;
  pararRuedas();
  objetivoServo[id] = angulo;
  return true;
}

// ====== COMPATIBILIDAD CON EL PANEL ORIGINAL DE LA CAMARA ===============
// Robodacta utiliza, por UART a 115200: "M F 180", "M S 0",
// "p 90", "d 80", "i 120", "all 90".
// Su pagina sigue disponible en http://192.168.4.1.
void procesarComandoCamara(String linea) {
  if (!permitirUARTOriginal) return;
  linea.trim();
  if (linea.length() == 0 || linea.length() > 70) return;
  linea.toLowerCase();

  if (linea.startsWith("m ")) {
    int sep = linea.indexOf(' ', 2);
    if (sep < 0) return;
    String modo = linea.substring(2, sep);
    modo.toUpperCase();
    String valor = linea.substring(sep + 1);
    valor.trim();
    if (!esNumero(valor)) return;
    if (modo == "S") { pararRuedas(); return; }
    if (valor.toInt() > 0) moverRuedas(modo);
    return;
  }

  if (linea == "pos" || linea == "help" || linea == "ayuda") return;
  if (paradaBloqueada) return;
  if (linea.startsWith("all ")) {
    String s = linea.substring(4);
    s.trim();
    if (!esNumero(s)) return;
    // Por seguridad, no enviamos tres servos al mismo angulo a la vez:
    // esa posicion no es necesariamente posible en el brazo de Nate.
    Serial.println("ALL ignorado: el brazo requiere angulos independientes.");
    return;
  }
  if (linea.length() < 3 || linea[1] != ' ') return;
  int id = -1;
  if      (linea[0] == 'p') id = 0;
  else if (linea[0] == 'd') id = 1;
  else if (linea[0] == 'i') id = 2;
  if (id < 0) return;
  String ang = linea.substring(2);
  ang.trim();
  if (!esNumero(ang)) return;
  const int angulo = constrain(ang.toInt(), MIN_SERVO[id], MAX_SERVO[id]);
  if (!brazoActivo && !brazoActivando) activarBrazo();
  // Guardar el destino para aplicarlo luego de la activacion escalonada.
  if (brazoActivando) {
    objetivoServo[id] = angulo;
    return;
  }
  asignarObjetivoServo(id, angulo);
}

void revisarUART() {
  while (camSerial.available() > 0) {
    const char c = (char)camSerial.read();
    ultimoCaracterCamara = millis();
    if (c == '\n' || c == '\r') {
      if (bufferCamara.length()) procesarComandoCamara(bufferCamara);
      bufferCamara = "";
    } else if (c >= 32 && c <= 126 && bufferCamara.length() < 80) {
      bufferCamara += c;
    } else if (bufferCamara.length() >= 80) {
      bufferCamara = "";
    }
  }
  // Tambien admite firmwares que omiten salto de linea final.
  if (bufferCamara.length() && millis() - ultimoCaracterCamara > 90) {
    procesarComandoCamara(bufferCamara);
    bufferCamara = "";
  }
}

// ====== ENDPOINTS WEB ==================================================
void rutaConducir() {
  String d = servidor.arg("d");
  d.toUpperCase();
  if (d == "S") { pararRuedas(); responder(200, "Ruedas detenidas."); return; }
  if (!moverRuedas(d)) {
    responder(409, "No se puede mover: parada activada, brazo ajustandose o direccion invalida.");
    return;
  }
  responder(200, "Moviendo: " + d);
}

void rutaPulso() {
  String d = servidor.arg("d");
  if (!moverRuedas(d, true)) {
    responder(409, "No se puede hacer la prueba: primero libera el bloqueo o espera al brazo.");
    return;
  }
  responder(200, "Pulso de rueda: " + d + " durante 280 ms.");
}

void rutaBrazo() {
  if (servidor.arg("on") == "1") {
    if (!activarBrazo()) {
      responder(409, "PARADA activada: primero pulsa REANUDAR.");
      return;
    }
    responder(200, "Activando servos en 90 / 80 / 120. Ya puedes usar +/-15; se aplicaran al terminar el encendido.");
  } else if (servidor.arg("on") == "0") {
    liberarBrazo();
    responder(200, "Servos liberados. Apoya el brazo: puede caer por gravedad.");
  } else {
    responder(400, "Indica on=1 u on=0.");
  }
}

void rutaServo() {
  const String idTexto = servidor.arg("id");
  const String aTexto = servidor.arg("a");
  if (!esNumero(idTexto) || !esNumero(aTexto)) {
    responder(400, "Servo o angulo invalido.");
    return;
  }
  const int id = idTexto.toInt();
  const int a = aTexto.toInt();
  if (!asignarObjetivoServo(id, a)) {
    responder(409, "Fuera del limite, brazo sin activar o parada de seguridad.");
    return;
  }
  responder(200, String(NOMBRE_SERVO[id]) + " -> " + String(a) + " grados (orden enviada).");
}

void rutaCentros() {
  if (paradaBloqueada) {
    responder(409, "Primero pulsa REANUDAR para salir de la parada de seguridad.");
    return;
  }
  pararRuedas();
  if (!brazoActivo && !brazoActivando) activarBrazo();
  for (int i = 0; i < 3; ++i) objetivoServo[i] = CENTRO_SERVO[i];
  responder(200, "POSICION BASE: pinza 90, derecho 80, izquierdo 120. Activacion escalonada si era necesario.");
}

void rutaEstado() {
  String s = "{\"camera\":";
  s += (WiFi.status() == WL_CONNECTED) ? "true" : "false";
  s += ",\"attempts\":" + String((int)intentosConexion);
  s += ",\"wifiStatus\":" + String(WiFi.status());
  s += ",\"arm\":";
  s += brazoActivo ? "true" : "false";
  s += ",\"activating\":";
  s += brazoActivando ? "true" : "false";
  s += ",\"blocked\":";
  s += paradaBloqueada ? "true" : "false";
  s += ",\"uart\":";
  s += permitirUARTOriginal ? "true" : "false";
  s += ",\"motor\":\"" + direccionMotor + "\"";
  s += ",\"target\":[" + String(objetivoServo[0]) + "," + String(objetivoServo[1]) + "," + String(objetivoServo[2]) + "]";
  s += ",\"actual\":[" + String(posicionServo[0]) + "," + String(posicionServo[1]) + "," + String(posicionServo[2]) + "]}";
  servidor.sendHeader("Cache-Control", "no-store");
  servidor.send(200, "application/json; charset=utf-8", s);
}

// ====== INICIO Y BUCLE ================================================
void iniciarRed() {
  // DOS INTERFACES, PERO UN SOLO PANEL:
  // 1) AP de diagnostico: 192.168.10.1 (nunca comparte rango con camara).
  // 2) STA conectada a ESP32CAM-CARRO: 192.168.4.200 (video y control).
  // No abandonar intentos si la camara arranca tarde.
  WiFi.mode(WIFI_AP_STA);
  WiFi.setSleep(false); // Mejora la respuesta del control interactivo.
  WiFi.setAutoReconnect(true);
  WiFi.softAPConfig(IP_DIAGNOSTICO, IP_DIAGNOSTICO, MASCARA_RED);
  const bool apOK = WiFi.softAP(RESPALDO_SSID, RESPALDO_CLAVE);
  Serial.println(apOK ? "Red de diagnostico disponible: http://192.168.10.1" :
                        "ADVERTENCIA: fallo al crear red de diagnostico.");
  WiFi.config(IP_PANEL, IP_CAMARA, MASCARA_RED);
  WiFi.begin(CAMARA_SSID, CAMARA_CLAVE);
  ultimoIntentoRed = millis();
  intentosConexion = 1;
  modoRespaldo = true;
  Serial.println("Intentando conectar a ESP32CAM-CARRO...");
}

void actualizarRed(unsigned long ahora) {
  const bool conectado = (WiFi.status() == WL_CONNECTED);
  modoRespaldo = !conectado;
  if (conectado != camaraConectadaAntes) {
    camaraConectadaAntes = conectado;
    pararRuedas(); // Nunca continuar desplazandose durante cambios de red.
    if (conectado) {
      Serial.print("CAMARA CONECTADA. Abre http://");
      Serial.println(WiFi.localIP());
    } else {
      Serial.println("ENLACE CAIDO. Reintentaremos; controles: http://192.168.10.1");
    }
  }
  if (!conectado && ahora - ultimoIntentoRed >= REINTENTO_RED_MS) {
    ultimoIntentoRed = ahora;
    ++intentosConexion;
    Serial.print("Reintento conexion a camara #");
    Serial.print(intentosConexion);
    Serial.print("; estado Wi-Fi=");
    Serial.println(WiFi.status());
    WiFi.reconnect(); // Sin apagar el AP: diagnostico sigue disponible.
  }
}

void setup() {
  Serial.begin(115200);
  const int motorPins[8] = {
    PIN_FL_A, PIN_FL_B, PIN_FR_A, PIN_FR_B,
    PIN_RL_A, PIN_RL_B, PIN_RR_A, PIN_RR_B
  };
  for (int i = 0; i < 8; ++i) {
    digitalWrite(motorPins[i], LOW);
    pinMode(motorPins[i], OUTPUT);
  }
  pararRuedas();

  for (int i = 0; i < 3; ++i) {
    digitalWrite(PIN_SERVO[i], LOW);
    pinMode(PIN_SERVO[i], OUTPUT);
  }
  // Nada se mueve automaticamente al encender.
  camSerial.begin(BAUDIOS_CAMARA, SERIAL_8N1, PIN_UART_RX, PIN_UART_TX);
  iniciarRed();

  servidor.on("/", HTTP_GET, []() {
    servidor.sendHeader("Cache-Control", "no-store");
    servidor.send_P(200, "text/html; charset=utf-8", PAGINA);
  });
  servidor.on("/api/drive", HTTP_GET, rutaConducir);
  servidor.on("/api/pulse", HTTP_GET, rutaPulso);
  servidor.on("/api/arm", HTTP_GET, rutaBrazo);
  servidor.on("/api/servo", HTTP_GET, rutaServo);
  servidor.on("/api/centros", HTTP_GET, rutaCentros);
  servidor.on("/api/state", HTTP_GET, rutaEstado);
  servidor.on("/api/uart", HTTP_GET, []() {
    permitirUARTOriginal = (servidor.arg("enabled") == "1");
    pararRuedas();
    responder(200, permitirUARTOriginal ?
             "Botones de la camara original HABILITADOS: sujetos a limites de Nate." :
             "Botones de la camara original DESHABILITADOS; usa nuestro panel.");
  });
  servidor.on("/api/stop", HTTP_GET, []() {
    pararTodo();
    responder(200, "PARADA ACTIVADA: ruedas detenidas, brazo congelado. Pulsa REANUDAR para continuar.");
  });
  servidor.on("/api/stopmotor", HTTP_ANY, []() {
    pararRuedas();
    responder(200, "Ruedas detenidas.");
  });
  servidor.on("/api/resume", HTTP_GET, []() {
    pararRuedas();
    paradaBloqueada = false;
    responder(200, "Parada liberada. Robot preparado para nuevas ordenes.");
  });
  servidor.onNotFound([]() { responder(404, "Ruta no encontrada."); });
  servidor.begin();
  Serial.println("Robot Nate v7 listo: control de servos recuperado de v3, 5 grados / 80 ms.");
}

void loop() {
  servidor.handleClient();
  revisarUART();
  const unsigned long ahora = millis();
  actualizarRed(ahora);
  actualizarBrazo(ahora);
  if (motorActivo &&
      ahora - ultimoComandoMotor >=
        (pulsoPrueba ? PULSO_PRUEBA_MS : TIEMPO_MAX_MOTOR_MS)) {
    pararRuedas();
  }
}
