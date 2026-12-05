ROBOT INTELIGENTE 4WD
Proyecto de la materia de Inteligencia Artificial
=================================================

1. QUÉ ES EL PROYECTO
---------------------
Construimos un robot con cuatro ruedas Mecanum, una cámara (ESP32-CAM) y un brazo con
garra. El robot busca figuras (cubo, cilindro y prisma triangular), las reconoce, se
acerca, las agarra y las lleva a su estación, marcada con un cartel ArUco.

Todo el «cerebro» es UNA sola aplicación en Python que corre en la laptop. La placa ESP32
del robot solo mueve motores y servos y vigila la seguridad. La aplicación junta los
cuatro temas de la materia:

  - Heurística: reglas que deciden en qué etapa está el robot y qué hacer
    (buscar, acercarse, agarrar...).
  - Procesamiento de imágenes: encuentra las figuras por color (HSV), las sigue
    entre fotos y lee los carteles ArUco.
  - Redes neuronales: una CNN propia reconoce la FORMA de la figura.
  - Lógica difusa: decide hacia dónde moverse y cuánto dura cada pulso de motor.

Cada tema tiene un LEEME corto en 03_Codigos_Fuente\01... a 04... que señala su código.

2. REQUISITOS
-------------
  - Windows 10 u 11 de 64 bits.
  - Python 3.12 de 64 bits (de python.org, con Tcl/Tk y el lanzador «py»).
  - Conexión a internet solo para instalar.
  - El robot: ESP32 principal con su firmware, ESP32-CAM, batería cargada y la misma
    red Wi-Fi que la laptop.

3. INSTALACIÓN
--------------
  1. Copie o descomprima esta carpeta completa (por ejemplo en C:\RobotInteligente4WD).
     No mueva los archivos .bat de la carpeta raíz.
  2. Haga doble clic en INSTALAR.bat.
  3. Espere el mensaje «Instalación terminada». Se crea la carpeta .venv en la raíz.

Las dependencias están en 03_Codigos_Fuente\05_Integracion_del_Sistema\requirements.txt:
OpenCV (con ArUco), NumPy, Pillow y Requests, con versiones fijas. No hace falta
TensorFlow para usar la aplicación.

4. CONFIGURACIÓN
----------------
  1. Entre a 03_Codigos_Fuente\05_Integracion_del_Sistema.
  2. Copie config.example.json y nombre la copia config.local.json.
  3. Llene, con los datos de SU robot:
       - robot_url: dirección del ESP32 principal (por ejemplo http://<ip-del-robot>).
       - camera_url: dirección del video de la ESP32-CAM.
       - api_key: la clave del robot. También se puede escribir desde la aplicación
         (Configuración > Conectividad).
  4. config.local.json es privado: nunca lo suba a Git ni lo comparta.

Para NUESTRO robot conviene copiar calibration\config.compartida.json en lugar de
config.example.json: ya trae los valores que calibramos (cámara girada 270°, patrones de
motores, servos y HSV), sin la clave. Si la imagen se ve en espejo, active
flip_horizontal. Las opciones de la autonomía van en autonomy.local.json, junto a main.py.

5. EJECUCIÓN Y ENCENDIDO SEGURO (P0)
------------------------------------
Una rueda gira sola al encender el robot (problema «P0», aún sin resolver). Por eso:
  1. Ponga el robot con las ruedas en el aire, sobre un soporte.
  2. Enciéndalo y espere a que la rueda se detenga sola.
  3. Apóyelo en el suelo.
  4. Haga doble clic en INICIAR_APLICACION.bat.
  5. Tenga siempre a mano el STOP GLOBAL (botón rojo o tecla Esc) y el interruptor del robot.

La aplicación abre desarmada: nada se mueve hasta que usted lo pide.

6. MODOS DE USO
---------------
  - Control manual: usted mueve el robot y el brazo con pulsos cortos.
  - «Paso a paso»: el robot propone cada acción con su motivo. Usted la aprueba o la
    rechaza; si la rechaza, el robot propone otra.
  - «Automático»: las mismas reglas sin pedir aprobación. Solo se habilita con todas las
    calibraciones hechas.
  - «Solo agarre»: reconoce una figura, se acerca, cierra la garra y retrocede para
    comprobar si la sujetó. Se activa en autonomy.local.json con
    "comportamiento": {"solo_agarre": true}.

7. CALIBRACIONES
----------------
Sin estas mediciones el robot espera y muestra «Falta calibrar»; no inventa valores.
  1. Tabla de pulsos: cuánto avanza o gira el robot por cada pulso (medido con regla).
  2. Colores HSV: en la aplicación, pestaña de calibración de color, con la luz real.
  3. Asistente de calibración (latencia de cámara, reposo, campo de visión, agarre,
     tamaños del ArUco y asentamiento). Desde la carpeta de la app:
       ..\..\.venv\Scripts\python.exe tools\asistente_calibracion\asistente.py --modo cli
  4. Orientación de la cámara: «rotation» y «flip_horizontal» en config.local.json.
Guía completa: 01_Documentacion\docs_tecnicos\GUIA_CALIBRACION_FISICA.md

8. LIMITACIONES (LO QUE TODAVÍA NO FUNCIONA BIEN)
-------------------------------------------------
  - La CNN acierta 74,5 % en validación y 78,6 % con una sesión nueva, pero con fotos
    de días distintos baja a 55-62 %. Confunde sobre todo el cilindro con el cubo.
  - Las funciones de la lógica difusa usan valores de diseño; aún no están calibradas
    con el robot real.
  - Todavía no logramos un agarre autónomo completo con el robot real.
  - El problema P0 (la rueda que gira al encender) sigue abierto.
  - La cámara entrega la imagen en espejo; la aplicación la corrige con flip_horizontal.
  - El asistente de calibración todavía no aplica la rotación ni el espejo de la
    aplicación; téngalo en cuenta al medir.

9. MAPA DE CARPETAS
-------------------
  01_Documentacion\              Bitácora y documentos técnicos.
  02_Diagramas_y_Esquematicos\   Diagramas del sistema.
  03_Codigos_Fuente\
     01_Heuristica\              LEEME: dónde está y cómo funciona la heurística.
     02_Procesamiento_de_Imagenes\  LEEME del procesamiento de imágenes.
     03_Redes_Neuronales\        LEEME de la CNN.
     04_Logica_Difusa\           LEEME de la lógica difusa.
     05_Integracion_del_Sistema\ LA APLICACIÓN COMPLETA (main.py, pruebas, firmware).
  04_Dataset_y_Modelo_Entrenado\ Fotos, recortes de entrenamiento y modelos de la CNN.
  05_Evidencias\                 Evidencias físicas y de software (separadas en su LEEME).
  06_Presentacion\               Presentación del proyecto.
  INSTALAR.bat                   Instala el entorno.
  INICIAR_APLICACION.bat         Abre la aplicación.
  MOVER_ARCHIVOS_LOCALES.bat     Solo para quien ya usaba una versión anterior: mueve sus
                                 archivos privados a la carpeta nueva sin sobrescribir.
