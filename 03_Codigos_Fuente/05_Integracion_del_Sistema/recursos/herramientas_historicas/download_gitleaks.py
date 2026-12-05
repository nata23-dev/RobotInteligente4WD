from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile
folder=Path('.tools/gitleaks_portable')
data=json.loads((folder/'release.json').read_text())
for asset in data['assets']:
    target=folder/asset['name']
    if not target.exists():
        request=urllib.request.Request(asset['url'],headers={'User-Agent':'Robot4WD-consolidacion'})
        with urllib.request.urlopen(request,timeout=45) as response:target.write_bytes(response.read())
archive=next(folder.glob('*windows_x64.zip'))
checksums=next(folder.glob('*checksums.txt')).read_text()
expected=next(line.split()[0] for line in checksums.splitlines() if line.split()[-1].lstrip('*')==archive.name)
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
with zipfile.ZipFile(archive) as z:
    members=[n for n in z.namelist() if n.lower().endswith('gitleaks.exe')]
    assert len(members)==1
    (folder/'gitleaks.exe').write_bytes(z.read(members[0]))
print('Gitleaks portátil descargado de su repositorio oficial; SHA-256 del ZIP verificado')
