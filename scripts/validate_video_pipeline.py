"""Comparación reproducible del flujo con imágenes sintéticas y dataset temporal."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import defaults
from app import autonomy_config
from app.video_diagnostics import VideoDiagnostics
from ai.cnn_provider import build_provider
from hardware.camera import Camera
from ai.vision import VisionWorker
from dataset.capture import DatasetCapture
from dataset.burst import Burst
from tests.vision_fixtures import scene
from tests.test_cnn_provider import provider, inputs, detection, scene as cnn_scene


class SyntheticCapture:
    def __init__(self):
        self.image = scene()
    def isOpened(self): return True
    def read(self):
        time.sleep(.03)
        return True, self.image
    def release(self): pass


class FixtureCamera(Camera):
    def snapshot(self):
        snap = super().snapshot()
        if snap['frame'] is not None:
            snap['frame'] = replace(snap['frame'], source='fixture_prueba')
        return snap


def run(seconds=3, prolonged=30, model_dir=None):
    config = defaults()
    config['camera_url'] = 'http://fixture/stream'
    camera = FixtureCamera(config, factory=lambda _: SyntheticCapture())
    camera.start()
    vision = None
    report = dict(evidence='fixtures sintéticos temporales, sin hardware', scenarios={})
    def sample(label, duration):
        camera.diagnostics = VideoDiagnostics()
        if vision:
            vision.diagnostics = VideoDiagnostics()
            vision.processor.diagnostics = VideoDiagnostics()
        first_id = camera.frame_id
        start = time.monotonic()
        while time.monotonic()-start < duration:
            time.sleep(.03)
        snap = camera.snapshot()
        report['scenarios'][label] = dict(
            duration_s=time.monotonic()-start,
            frames_advanced=snap['frame'].id-first_id,
            fresh=snap['fresh'], age_s=snap['age_s'], camera=camera.diagnostics.snapshot())
        if vision:
            report['scenarios'][label]['vision'] = vision.diagnostics.snapshot()
            report['scenarios'][label]['perception'] = vision.processor.diagnostics.snapshot()
    try:
        sample('A_recepcion_sin_proceso', seconds)
        vision = VisionWorker(camera, config)
        vision.start()
        sample('C_HSV_seguimiento_ArUco', seconds)
        p = (build_provider(model_dir, autonomy_config.defaults()['classifier'])
             if model_dir else provider())
        p._clock = time.monotonic
        image, box = cnn_scene()
        done = threading.Event()
        def classify_stream():
            fid = 0
            while not done.is_set():
                fid += 1
                p(inputs(image, [detection(box)], fid=fid, t=time.monotonic()))
                done.wait(.2)
        classifier = threading.Thread(target=classify_stream)
        classifier.start()
        try:
            sample('D_CNN_modelo_local_sobre_sinteticos' if model_dir else 'D_CNN_modelo_fixture', seconds)
            report['cnn'] = p.diagnostics.snapshot()
        finally:
            done.set()
            classifier.join(5)
        entered, release = threading.Event(), threading.Event()
        classify = p.classifier.classify
        def slow(request):
            entered.set()
            release.wait(10)
            return classify(request)
        p.classifier.classify = slow
        cnn = threading.Thread(target=lambda: p(inputs(image, [detection(box)], fid=1000,
                                                       t=time.monotonic())))
        cnn.start()
        entered.wait(2)
        try:
            sample('K_CNN_bloqueada', seconds)
            with tempfile.TemporaryDirectory() as directory:
                capture = DatasetCapture(directory)
                snap = camera.snapshot()
                path, record = capture.save_record(snap['frame'], 'cubo', 'rojo', 'individual', config)
                report['scenarios']['F_individual_con_CNN_bloqueada'] = dict(
                    saved=path.is_file(), source=record['source'], frame_id=record['frame_id'],
                    metrics=capture.diagnostics.snapshot())
                saved, events = [], []
                def save(shape, color, session, frame):
                    path, metadata = capture.save_record(frame, shape, color, session, config)
                    saved.append(metadata['frame_id'])
                burst = Burst(camera.snapshot, save, lambda: None,
                              lambda kind, event: events.append(event))
                burst.start('cubo', 'rojo', 'rafaga', count=3, interval=.2)
                burst.thread.join(10)
                burst.stop()
                report['scenarios']['G_rafaga'] = dict(saved=saved, events=events,
                                                     distinct_frames=len(set(saved)) == len(saved))
        finally:
            release.set()
            cnn.join(5)
        sample('J_estabilidad_acotada', prolonged)
        camera.stop()
        report['scenarios']['I_detencion'] = dict(fresh=camera.snapshot()['fresh'])
        camera.start()
        sample('I_reinicio', seconds)
        return report
    finally:
        if vision:
            vision.stop()
        camera.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=3)
    parser.add_argument('--prolonged', type=float, default=30)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    report = run(args.seconds, args.prolonged, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: {n:v for n,v in data.items() if n not in ('camera','vision','perception','metrics')}
                      for k,data in report['scenarios'].items()}, ensure_ascii=True))
