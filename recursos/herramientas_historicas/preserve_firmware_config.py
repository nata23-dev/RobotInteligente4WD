from pathlib import Path
import re
import json
import shutil
source=Path('<USUARIO_LOCAL>/Documents/Robot4WD_Firmware_V1/Robot4WD_Firmware_V1.ino')
if source.exists():
    target=Path('.tools/backups/firmware_documentos.ino')
    shutil.copy2(source,target)
    text=source.read_text(encoding='utf-8-sig')
    def value(name):
        m=re.search(r'const char\*\s*'+name+r'\s*=\s*"([^"]*)"',text)
        return m.group(1) if m else None
    config=json.loads(Path('config.local.json').read_text())
    print('Copia privada del sketch de Documentos preservada sin modificar el original.')
    print('Coincide SSID reportado:',value('CAMERA_SSID')=='ESP32-CAM-CARRO')
    print('Coincide clave con cliente local:',value('API_KEY')==config['api_key'])
else:
    print('La copia externa histórica no está disponible; configuración local preservada.')
