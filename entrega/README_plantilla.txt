ROBOT INTELIGENTE 4WD — PAQUETE DE ENTREGA FINAL
================================================

1. QUÉ ES EL PROTOTIPO Y QUÉ DEMUESTRA
--------------------------------------
Robot móvil Mecanum 4WD basado en ESP32 principal (controlador de actuadores y
supervisor de seguridad), ESP32-CAM (flujo de video) y brazo de 2 GDL (garra
GPIO21 y base GPIO18). Toda la Inteligencia Artificial, visión artificial,
decisión, calibración y control de alto nivel viven en una única aplicación de
escritorio en Python.

El sistema integra los cuatro parciales de la materia en un solo programa
ejecutable (03_Codigos_Fuente/05_Integracion_del_Sistema/main.py), y ofrece
copias idénticas (verificadas por SHA-256) agrupadas por parcial para facilitar
la revisión:

  - Parcial 1 — Heurística, máquina de estados y simulación:
    03_Codigos_Fuente/01_Heuristica
    (máquina de estados BUSCAR → RECONOCER → ALINEAR → APROXIMAR → RECOGER →
    TRANSPORTAR → DEPOSITAR → VERIFICAR, seguridad, política sin desplazamientos
    laterales en automático y entorno de simulación E2E).

  - Parcial 2 — Procesamiento de imágenes y visión artificial:
    03_Codigos_Fuente/02_Procesamiento_de_Imagenes
    (segmentación HSV configurable, verificación robusta de color, marcadores
    ArUco de estaciones, transformaciones de cámara, preprocesamiento y captura).

  - Parcial 3 — Redes neuronales convolucionales (CNN):
    03_Codigos_Fuente/03_Redes_Neuronales
    (CNN de doble cabeza forma+color entrenada desde cero, tubería de
    entrenamiento/evaluación/exportación, inferencia en la app y consenso).

  - Parcial 4 — Lógica difusa (Mamdani + centroide):
    03_Codigos_Fuente/04_Logica_Difusa
    (inferencia Mamdani mín/máx + defuzzificación por centroide continuo para
    calcular dirección y duración de pulso motriz acotado por seguridad).

  - Integración completa del sistema (proyecto ejecutable):
    03_Codigos_Fuente/05_Integracion_del_Sistema


2. REQUISITOS DE HARDWARE, SOFTWARE Y DEPENDENCIAS
--------------------------------------------------
Hardware del prototipo:
  - Robot 4WD con ruedas Mecanum y puente H (control discreto -1/0/+1 por pulso).
  - ESP32 Dev Module (firmware en 03_Codigos_Fuente/05_Integracion_del_Sistema/firmware/Robot4WD_Firmware_V1).
  - ESP32-CAM con acceso HTTP/MJPEG.
  - Brazo de 2 GDL con servos en GPIO21 (garra) y GPIO18 (base).

Software requerido en la PC de control:
  - Windows 10/11 (64 bits).
  - Python 3.12 de 64 bits (x64) instalado desde python.org CON Tcl/Tk y lanzador py.
    Nota: main.py y INSTALAR.bat verifican explícitamente Python 3.12 x64 + tkinter.

Dependencias de la aplicación (versiones fijadas en requirements-lock.txt):
{{REQUIREMENTS_LOCK}}

Entrenamiento de la CNN (opcional, solo si desea reentrenar):
  - TensorFlow/Keras solo es necesario en un entorno virtual separado (.venv-train)
    usando 03_Codigos_Fuente/05_Integracion_del_Sistema/requirements-train.txt.
  - La aplicación principal NO requiere TensorFlow para ejecutarse (usa ONNX con
    OpenCV DNN / NumPy).


3. INSTALACIÓN Y CONFIGURACIÓN PASO A PASO
------------------------------------------
Todos los comandos se ejecutan en PowerShell dentro de la carpeta del proyecto
integrado: 03_Codigos_Fuente/05_Integracion_del_Sistema

Paso 1. Verificar Python 3.12 x64:
  py -3.12 --version

Paso 2. Crear el entorno virtual e instalar dependencias:
  .\INSTALAR.bat

Paso 3. Crear la configuración local a partir de la plantilla saneada:
  Copy-Item config.example.json config.local.json

Paso 4. Editar config.local.json (archivo privado, NO compartir ni publicar):
  Campos principales a completar para conectar con el robot real:
    - "simulation": false          (déjelo en true para probar sin hardware)
    - "robot_url": "http://<IP_DEL_ESP32>"
    - "camera_url": "http://<IP_DE_LA_ESP32_CAM>:81/stream"
    - "api_key": "<MISMA_CLAVE_API_CONFIGURADA_EN_EL_ESP32>"
  Nota: config.example.json entrega api_key vacía ("") por seguridad. Si va a
  cargar el firmware del ESP32, revise también el archivo LEEME_FIRMWARE.txt en
  03_Codigos_Fuente/05_Integracion_del_Sistema/firmware/Robot4WD_Firmware_V1.


4. CÓMO EJECUTAR EL SISTEMA
---------------------------
4.1 Modo simulación (recomendado primero; no requiere robot ni cámara):
  .\INICIAR_APLICACION.bat --simulacion

  Prueba rápida de arranque de interfaz (verifica 4 pestañas y cierra):
  .\INICIAR_APLICACION.bat --smoke-ui

  Ejecutar un ciclo autónomo simulado por consola:
  .\.venv\Scripts\python.exe scripts\run_simulated_cycle.py --shape cubo --color rojo

  Ejecutar la demo reproducible de simulación E2E con capturas por etapa:
  .\.venv\Scripts\python.exe scripts\demo_simulacion.py

4.2 Modo con robot real (SEGURIDAD OBLIGATORIA):
  ADVERTENCIA CRÍTICA (P0 ABIERTA):
  Al encender la alimentación del robot, la rueda trasera derecha puede girar
  momentáneamente antes de inicializarse los pines (incidencia P0 abierta).
  COLOQUE SIEMPRE EL ROBOT CON LAS RUEDAS EN EL AIRE AL ENCENDERLO.

  Orden de operación con hardware real:
    1. Eleve el robot con las ruedas en el aire.
    2. Encienda el ESP32-CAM y el ESP32 principal; verifique conectividad Wi-Fi.
    3. Compruebe que config.local.json contiene robot_url, camera_url y api_key.
    4. Inicie la aplicación:
       .\INICIAR_APLICACION.bat --real
    5. La aplicación arranca DESARMADA. Verifique comunicación y video antes de
       armar explícitamente. El botón STOP GLOBAL detiene el robot de inmediato
       sin pasar por la cola de comandos.


5. DATASET, MODELO ENTREGADO Y REPRODUCIBILIDAD DE LA CNN
---------------------------------------------------------
Carpeta de datos y modelo: 04_Dataset_y_Modelo_Entrenado
  - Originales aceptados de cámara real: {{DATASET_TOTAL}} fotografías en
    04_Dataset_y_Modelo_Entrenado/dataset_originales
  - Etiquetas efectivas (CSV): 04_Dataset_y_Modelo_Entrenado/etiquetas_efectivas.csv
  - Composición y criterios: 04_Dataset_y_Modelo_Entrenado/README_DATASET.txt
  - Modelo entrenado (.keras, pesos .h5, .onnx e informes):
    04_Dataset_y_Modelo_Entrenado/modelo

Cómo cargar el modelo entregado en la aplicación:
  Copie el contenido de 04_Dataset_y_Modelo_Entrenado/modelo dentro de
  models\current\ en la raíz del proyecto integrado (o seleccione la ruta del
  modelo desde la configuración de visión/CNN).

Cómo reproducir entrenamiento y evaluación (requiere .venv-train con TensorFlow):
  .\.venv-train\Scripts\python.exe scripts\train_cnn.py --modo forma_color --dataset-root <RUTA_DATASET>
  .\.venv-train\Scripts\python.exe scripts\eval_cnn.py --help


6. CÓMO EJECUTAR LAS PRUEBAS DE SOFTWARE
----------------------------------------
Desde 03_Codigos_Fuente/05_Integracion_del_Sistema:
  .\.venv\Scripts\python.exe scripts\check_software.py --output .tools\comprobaciones_locales

Qué resultado esperar:
  - Ejecuta la suite completa de unittest con la cámara física bloqueada y la
    red restringida exclusivamente a loopback (127.0.0.1 / ::1).
  - Genera unittest.txt y unittest_summary.json con "success": true y 0 fallos.


7. ESTRUCTURA DEL ZIP Y CORRESPONDENCIA CON LA RÚBRICA
------------------------------------------------------
  - 01_Documentacion               : Documento final (PDF) y documentación técnica clave.
  - 02_Diagramas_y_Esquematicos    : Diagramas de conexión (editable + imagen/PDF) y pines.
  - 03_Codigos_Fuente              : 01_Heuristica, 02_Procesamiento_de_Imagenes,
                                     03_Redes_Neuronales, 04_Logica_Difusa y
                                     05_Integracion_del_Sistema (proyecto ejecutable).
  - 04_Dataset_y_Modelo_Entrenado  : Dataset original aceptado, CSV efectivo y modelo.
  - 05_Evidencias                  : Evidencias físicas, simulación, fixtures y LINK_VIDEO.txt.
  - 06_Presentacion                : Presentación final del proyecto.
  - README.txt                     : Este archivo de instrucciones.
  - MANIFEST_ENTREGA.json          : Inventario con tamaños, SHA-256 y procedencia.
  - SHA256SUMS.txt                 : Sumas criptográficas SHA-256 de cada archivo.


8. LIMITACIONES CONOCIDAS (DECLARACIÓN HONESTA)
-----------------------------------------------
  - Clasificación de forma con CNN débil: consulte las métricas exactas en
    01_Documentacion/docs/CNN_FORMA_COLOR.md y en el informe del modelo final
    dentro de 04_Dataset_y_Modelo_Entrenado/modelo.
  - Clases azul y verde: disponen de menos muestras que rojo y no cuentan con
    prueba externa independiente.
  - Incidencia P0 abierta: la rueda trasera derecha puede girar al encender el
    robot antes de inicializar los pines; mantenga las ruedas en el aire al
    encender.
  - Validación física: el ciclo autónomo físico completo no está validado en su
    totalidad salvo lo que la operadora documente expresamente en las evidencias
    físicas (05_Evidencias).
  - Simulación ≠ física: las campañas y demos de simulación (05_Evidencias)
    demuestran el comportamiento del software y sus invariantes de seguridad,
    pero no sustituyen la validación en hardware real.
