"""Audit staged materials with the current collaborative publication policy."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_publication import audit

def main():
    files=subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).decode().split('\0')
    files=[name for name in files if name]
    if not files:raise SystemExit('No hay archivos preparados para auditar')
    report=audit()
    if not report['success']:
        import json
        print(json.dumps(report,ensure_ascii=True,indent=2));raise SystemExit(1)
    print(f'Auditoria OK: {len(files)} archivos preparados; politica colaborativa, sin credenciales conocidas ni rutas privadas')
if __name__=='__main__':main()
