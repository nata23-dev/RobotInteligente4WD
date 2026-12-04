"""Sonda de video de solo lectura; sin Application, Dispatcher ni escritura del dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load
from app.video_diagnostics import VideoDiagnostics
from hardware.camera import Camera
from ai.vision import VisionWorker
from scripts.diagnose_communications import diagnose


def run(root, seconds, processing=False, controls=False):
    config = load(root / 'config.local.json')  # lectura, sin imprimir URLs ni claves
    diagnostics = VideoDiagnostics()
    camera = Camera(config)
    worker = VisionWorker(camera, config) if processing else None
    start, cpu = time.monotonic(), time.process_time()
    previous = None
    digests = set()
    state = None
    try:
        camera.start()
        if worker:
            worker.start()
        if controls:
            # Consultas GET mientras el video está abierto: permite comparar
            # concurrencia sin disponer de ninguna autoridad de actuación.
            state = diagnose(config, config['robot_url'], count=10, interval=.5,
                             timeout=config['timeout_s'], endpoint='state')
        start, cpu = time.monotonic(), time.process_time()
        while time.monotonic()-start < seconds:
            snap = camera.snapshot()
            frame = snap['frame']
            if frame is not None:
                diagnostics.sample('received_pc_age_s', snap['age_s'])
                identity = frame.generation, frame.id
                if identity != previous:
                    previous = identity
                    digest = hashlib.blake2b(frame.image[::8, ::8].tobytes(), digest_size=12).digest()
                    if digest in digests:
                        diagnostics.event('repeated_content')
                    # Acotar también la memoria de detección de repetidos.
                    if len(digests) >= 300:
                        digests.clear()
                    digests.add(digest)
            else:
                diagnostics.event('without_frame')
            time.sleep(.03)
        elapsed = time.monotonic()-start
        report = dict(source='fisico_lectura_autorizada', duration_s=elapsed,
                      cpu_process_percent=100*(time.process_time()-cpu)/elapsed,
                      camera=camera.diagnostics.snapshot(), observer=diagnostics.snapshot(),
                      final_status=camera.snapshot()['status'], state=state,
                      queues=dict(camera=0, perception=0),
                      limitation='FPS de retorno decodificado; FPS de bytes MJPEG y latencia sensor-PC no observables con VideoCapture. Contenido repetido no demuestra congelamiento de una escena estática.')
        if worker:
            report['vision'] = worker.diagnostics.snapshot()
            report['perception'] = worker.processor.diagnostics.snapshot()
        return report
    finally:
        if worker:
            worker.stop()
        camera.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=15)
    parser.add_argument('--processing', action='store_true')
    parser.add_argument('--state', action='store_true')
    parser.add_argument('--actuators-off', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 1800:
        parser.error('--seconds debe estar entre 1 y 1800')
    report = run(args.project_root, args.seconds, args.processing, args.state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True))
