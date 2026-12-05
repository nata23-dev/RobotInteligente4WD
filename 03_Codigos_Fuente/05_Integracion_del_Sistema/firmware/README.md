# Fuentes de firmware y electrónica

Revisión de materiales: 29/11/2026. **No se conectó al robot ni se cargó firmware durante la consolidación.**

- `Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino`: referencia principal 1.0.0 / API 1 que ya estaba publicada y que utiliza la aplicación. Se conserva sin cambios. No se identifica el binario instalado mediante una nueva consulta física.
- `LEEME_ORIGINAL.txt`: documentación aportada con la referencia principal.
- `historico_recuperado/`: ocho fuentes adicionales de Documentos/Arduino y Descargas. Incluye variantes V1, firmware configurado, pruebas de brazo, V4, panel integrado V7 y adaptaciones de patrones Robodacta. Son históricas/experimentales y **no está confirmado que estén instaladas**. Algunas usan tres servos y pines diferentes; no sustituir con ellas la referencia actual ni cargarlas automáticamente.
- `../recursos/historico/`: fuentes V7 y materiales aportados al inicio del proyecto, extraídos de los ZIP originales. Los archivos comprimidos originales permanecen en el respaldo privado porque contienen credenciales y son redundantes respecto de las copias saneadas.

Las credenciales se sustituyeron en las copias recuperadas. Mantenga los avisos de autoría originales: una adaptación del operador basada en patrones Robodacta no se presenta como código original publicado por el fabricante ni como una licencia del fabricante. No se encontró un SDK/manual adicional del fabricante con licencia independiente que incorporar. No se encontró fuente de ESP32-CAM; mencionar la cámara en un sketch del ESP32 principal no equivale a disponer de su firmware.

Cableado y contrato actuales: [arquitectura](../docs/ARQUITECTURA.md), [API](../docs/CONTRATO_API.md), [brazo](../docs/CONTROL_MANUAL_BRAZO.md). La configuración completa reproducible está en [calibration/config.compartida.json](../calibration/config.compartida.json). La procedencia y hashes de las copias están en [el registro de materiales](../docs/consolidacion/procedencia_materiales.json). No se inventaron esquemáticos ni fotografías del montaje que no estuvieran disponibles.
