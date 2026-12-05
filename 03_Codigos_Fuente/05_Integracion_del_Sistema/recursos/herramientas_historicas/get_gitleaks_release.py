from pathlib import Path
import json
import urllib.request
output=Path('.tools/gitleaks_portable'); output.mkdir(exist_ok=True)
request=urllib.request.Request('https://api.github.com/repos/gitleaks/gitleaks/releases/latest',headers={'User-Agent':'Robot4WD-consolidacion'})
with urllib.request.urlopen(request,timeout=30) as response:data=json.load(response)
assets=[{'name':a['name'],'url':a['browser_download_url']} for a in data['assets'] if 'windows_x64' in a['name'] or 'checksums' in a['name']]
(output/'release.json').write_text(json.dumps({'version':data['tag_name'],'assets':assets},indent=2),encoding='utf-8')
print(json.dumps({'version':data['tag_name'],'assets':[a['name'] for a in assets]}))
