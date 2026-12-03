"""Compara capturas sintéticas en destinos temporales; jamás abre el robot."""
import json
import argparse
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import defaults
from app.models import Frame
from dataset.capture import DatasetCapture
from tests.vision_fixtures import scene
from app.video_diagnostics import distribution


def run(count=1250, repeats=5):
    results = []
    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = DatasetCapture(root)
            (root / 'metadata').mkdir(exist_ok=True)
            (root / 'metadata/vision_v2.jsonl').write_text(''.join(
                json.dumps(dict(original=f'images/cubo/s/{i}.png',
                                transform=defaults()['vision'],
                                quality=dict(sha256='0'*64, dhash='0'*16))) + '\n'
                for i in range(count)), encoding='utf-8')
            frame = Frame(1, time.monotonic(), scene(), 10, 'benchmark', 'fixture_prueba')
            started = time.perf_counter()
            try:
                capture.save_record(frame, 'cubo', 'rojo', 's', defaults())
                outcome = 'guardada'
            except Exception as exc:
                outcome = f'{type(exc).__name__}: {exc}'
            results.append(dict(elapsed_ms=round((time.perf_counter()-started)*1000, 3),
                                outcome=outcome))
    return dict(scope='fixture sintético temporal, sin hardware', records=count, results=results,
                elapsed_ms=distribution([r['elapsed_ms'] for r in results]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
