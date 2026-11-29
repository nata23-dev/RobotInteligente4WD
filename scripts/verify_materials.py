"""Read-only verification of shared materials; never calls dataset recovery or hardware."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path


def safe(root,name):
    root=Path(root).resolve();path=(root/name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute():raise ValueError('Ruta no portable: '+name)
    return path


def file_record(root,path):
    data=path.read_bytes()
    return {'path':path.relative_to(root).as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}


def dataset_inventory(root,decode=False):
    root=Path(root).resolve();dataset=root/'dataset'
    files=[file_record(root,p) for folder in ('images','derived','metadata') for p in (dataset/folder).rglob('*') if p.is_file()]
    manifest=dataset/'metadata/manifest.csv'
    with manifest.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    missing=[];invalid=[]
    for row in rows:
        path=safe(dataset,row['image'])
        if not path.is_file():missing.append(row['image'])
    for meta in (dataset/'metadata').glob('*.jsonl'):
        for line in meta.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            record=json.loads(line)
            for key in ('original','crop','normalized'):
                if record.get(key) and not safe(dataset,record[key]).is_file():missing.append(record[key])
    originals=list((dataset/'images').rglob('*.png'));derived=list((dataset/'derived').rglob('*.png'))
    if decode:
        import cv2
        invalid=[p.relative_to(root).as_posix() for p in originals+derived if cv2.imread(str(p),cv2.IMREAD_UNCHANGED) is None]
    pending=[p.relative_to(root).as_posix() for p in (dataset/'metadata/transactions').rglob('*') if p.is_file()]
    return {'originals':len(originals),'derived':len(derived),'manifest_rows':len(rows),'source':dict(collections.Counter(r['source'] for r in rows)),
            'by_class':dict(collections.Counter(r['shape'] for r in rows)),'by_color':dict(collections.Counter(r['color'] for r in rows)),
            'by_class_color':dict(collections.Counter(r['shape']+'/'+r['color'] for r in rows)),
            'sessions':dict(collections.Counter(r['session'] for r in rows)),'data_bytes':sum(r['bytes'] for r in files),
            'files':sorted(files,key=lambda r:r['path']),'missing_links':sorted(set(missing)),'invalid_images':invalid,'pending_transaction_files':pending,
            'labels_verified':False,'quality_filtered':False,'read_only':True}


def verify(root,manifest):
    issues=[]
    for record in manifest['files']:
        p=safe(root,record['path'])
        if not p.is_file():issues.append({'path':record['path'],'issue':'missing'})
        elif p.stat().st_size!=record['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:issues.append({'path':record['path'],'issue':'hash/size mismatch'})
    return {'success':not issues,'checked_files':len(manifest['files']),'issues':issues}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--manifest',default='docs/consolidacion/inventario_materiales.json');parser.add_argument('--output',type=Path);parser.add_argument('--decode',action='store_true');args=parser.parse_args()
    manifest=json.loads(safe(args.root,args.manifest).read_text(encoding='utf-8-sig'));report=verify(args.root,manifest);report['dataset']=dataset_inventory(args.root,args.decode)
    report['success']=report['success'] and not any(report['dataset'][k] for k in ('missing_links','invalid_images','pending_transaction_files'))
    if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='dataset'},ensure_ascii=True));print(json.dumps({k:v for k,v in report['dataset'].items() if k!='files'},ensure_ascii=True));raise SystemExit(0 if report['success'] else 1)
if __name__=='__main__':main()
