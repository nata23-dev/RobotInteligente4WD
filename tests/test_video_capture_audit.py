"""Regresiones de frescura, historial, CNN lenta y visor; solo fixtures temporales."""
import json
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from app.application import Application

from app.config import defaults
from app.models import Frame
from app.video_diagnostics import VideoDiagnostics, distribution
from dataset.capture import DatasetCapture
from dataset.burst import Burst
from dataset import storage
from hardware.camera import Camera
from tests.vision_fixtures import scene
from tests.test_cnn_provider import provider, inputs, detection, scene as cnn_scene
from ui.components.widgets import Video
from ui.main_window import MainWindow
from ui.tabs.dataset import DatasetTab
from ui import dataset_view
from tests.test_dispatcher import until


class CaptureAuditTests(unittest.TestCase):
    def test_slow_summary_does_not_hold_storage_lock(self):
        entered, release = threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            capture = DatasetCapture(directory)
            def slow(*args):
                entered.set()
                release.wait(3)
                return {}
            with patch.object(dataset_view, '_dataset_summary', side_effect=slow):
                worker = threading.Thread(target=lambda: dataset_view.dataset_summary(directory))
                worker.start()
                acquired = False
                try:
                    self.assertTrue(entered.wait(2))
                    acquired = capture.lock.acquire(blocking=False)
                    self.assertTrue(acquired, 'El resumen visual bloquea el almacenamiento')
                finally:
                    if acquired:
                        capture.lock.release()
                    release.set()
                    worker.join(5)

    def test_capture_does_not_compute_unused_counts(self):
        app = Application.__new__(Application)
        frame = Frame(1, time.monotonic(), scene(), 10, 'g', 'fixture_prueba')
        app.camera = SimpleNamespace(snapshot=lambda: dict(frame=frame, fresh=True))
        app.config = defaults()
        app.burst = SimpleNamespace(running=False)
        app.capture_guard = lambda: None
        def forbidden():
            self.fail('El conteo de originales no pertenece a la ruta de captura')
        app.dataset = SimpleNamespace(save_record=lambda *a,**kw: (Path('fixture.png'), {'quality': {}}),
                                      counts=forbidden)
        events = []
        app.event = lambda *event: events.append(event)
        app._write_capture('cubo', 'rojo', 's', None, None)
        self.assertEqual(events[-1], ('capture', (Path('fixture.png'), None)))

    def test_summary_requests_are_coalesced_without_losing_last_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            tab = DatasetTab.__new__(DatasetTab)
            jobs, events = [], []
            tab.app = SimpleNamespace(dataset=SimpleNamespace(root=Path(directory)),
                                      job=lambda job: (jobs.append(job) or True),
                                      event=lambda *event: events.append(event))
            tab.summary_request_lock = threading.Lock()
            tab.summary_pending = tab.summary_dirty = False
            for _ in range(20):
                tab.request_summary()
            self.assertEqual(len(jobs), 1)
            jobs.pop(0)()
            self.assertEqual(len(jobs), 1)
            jobs.pop(0)()
            self.assertEqual(jobs, [])
            self.assertFalse(tab.summary_pending)
            self.assertEqual(len(events), 2)

    def test_window_destruction_is_idempotent(self):
        window = MainWindow.__new__(MainWindow)
        tk.Tk.__init__(window)
        window.withdraw()
        window.destroy()
        window.destroy()

    def test_history_quality_does_not_visit_every_original(self):
        # review() provocaba un recorrido de disco por todos los originales.
        # Simular el coste de ese recorrido sin una prueba cronométrica frágil.
        clock = [100.]
        def slow_review(_):
            clock[0] += 2
            return []
        with tempfile.TemporaryDirectory() as directory:
            capture = DatasetCapture(directory)
            root = Path(directory)
            (root/'metadata').mkdir(exist_ok=True)
            (root/'metadata/vision_v2.jsonl').write_text(''.join(
                json.dumps(dict(original=f'images/cubo/s/{i}.png', quality={}))+'\n'
                for i in range(1250)), encoding='utf-8')
            with patch('dataset.tools.review', side_effect=slow_review), patch(
                'dataset.capture.time.monotonic', side_effect=lambda: clock[0]
            ):
                frame = Frame(1, clock[0], scene(), 10, 'g', 'fixture_prueba')
                path, record = capture.save_record(frame, 'cubo', 'rojo', 's', defaults())
            self.assertTrue(path.is_file())
            self.assertEqual(record['camera_generation'], 'g')
            self.assertEqual(record['received_at'], 100.)

    def test_frame_expiring_during_commit_still_rolls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            capture = DatasetCapture(directory)
            clock = [100.]
            write = storage.atomic_bytes
            def delayed_write(path, data):
                write(path, data)
                if 'images' in Path(path).parts:
                    clock[0] += 2
            with patch('dataset.capture.time.monotonic', side_effect=lambda: clock[0]), patch.object(
                storage, 'atomic_bytes', delayed_write
            ), self.assertRaisesRegex(ValueError, 'Fotograma atrasado'):
                capture.save_record(Frame(1, 100., scene(), 10, 'g', 'fixture_prueba'),
                                    'cubo', 'rojo', 's', defaults())
            self.assertEqual(list(Path(directory).rglob('*.png')), [])
            self.assertFalse((Path(directory)/'metadata/manifest.csv').exists())

    def test_camera_rejects_future_timestamp(self):
        camera = Camera(defaults())
        camera.latest = Frame(1, time.monotonic()+20, scene())
        self.assertFalse(camera.snapshot()['fresh'])
        camera.latest = Frame(2, time.monotonic(), scene())
        camera.thread = SimpleNamespace(is_alive=lambda: False)
        self.assertFalse(camera.snapshot()['fresh'])
        self.assertEqual(camera.snapshot()['status'], 'Trabajador de cámara detenido')

    def test_burst_waits_for_new_fresh_frame_when_interval_is_shorter_than_video(self):
        started = time.monotonic()
        image = scene()
        saved, events = [], []
        def snapshot():
            second = time.monotonic()-started >= .35
            frame = Frame(2 if second else 1, started+(.35 if second else 0),
                          image, 3, 'g', 'fixture_prueba')
            return dict(frame=frame, fresh=True, max_age_s=.8)
        burst = Burst(snapshot, lambda s,c,session,f: saved.append(f.id), lambda: None,
                      lambda kind,event: events.append(event))
        burst.start('cubo', 'rojo', 's', count=2, interval=.2)
        try:
            until(lambda: not burst.running, timeout=2)
            self.assertEqual(saved, [1, 2])
            self.assertEqual(events[-1]['reason'], 'Completada')
        finally:
            burst.stop()

    def test_backend_release_failure_does_not_kill_reconnection(self):
        config = defaults()
        config.update(camera_url='http://fixture/stream', camera_retry_s=.01)
        class Broken:
            def isOpened(self): return True
            def read(self): return False, None
            def release(self): raise OSError('liberación fallida del fixture')
        camera = Camera(config, factory=lambda _: Broken())
        camera.start()
        try:
            until(lambda: camera.errors >= 4)
            self.assertTrue(camera.thread.is_alive())
            self.assertIsNone(camera.snapshot()['frame'])
        finally:
            camera.stop()

    def test_resize_cannot_redisplay_expired_snapshot(self):
        root = tk.Tk()
        root.withdraw()
        try:
            video = Video(root)
            frame = Frame(1, 10., scene(), 10, 'g', 'fixture_prueba')
            snap = dict(frame=frame, fresh=True, age_s=0., status='Conectada', max_age_s=.8)
            with patch('ui.components.widgets.time.monotonic', return_value=10.):
                video.update_frame(snap)
            with patch('ui.components.widgets.time.monotonic', return_value=12.):
                video._resize(None)
            self.assertFalse(video.last_snapshot['fresh'])
            self.assertIsNone(video.photo)
            self.assertEqual(video.empty_state, 'Video atrasado')
        finally:
            root.destroy()


class SlowCNNTests(unittest.TestCase):
    def test_ui_snapshot_does_not_wait_for_inference(self):
        p = provider()
        image, box = cnn_scene()
        entered, release, read_done = threading.Event(), threading.Event(), threading.Event()
        classify = p.classifier.classify
        def slow(request):
            entered.set()
            release.wait(3)
            return classify(request)
        p.classifier.classify = slow
        worker = threading.Thread(target=lambda: p(inputs(image, [detection(box)])))
        reader = threading.Thread(target=lambda: (p.track_text(1), p.agreement_summary(), read_done.set()))
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            reader.start()
            self.assertTrue(read_done.wait(.5), 'La UI espera el cerrojo de inferencia')
        finally:
            release.set()
            worker.join(5)
            if reader.ident is not None:
                reader.join(5)

    def test_inference_completion_clock_expires_vote(self):
        p = provider()
        image, box = cnn_scene()
        clock = [10.]
        p._clock = lambda: clock[0]
        classify = p.classifier.classify
        def late(request):
            result = classify(request)
            clock[0] = 12.
            return result
        p.classifier.classify = late
        result = p(inputs(image, [detection(box)], t=10.))
        self.assertEqual(result[1].frames_seen, 0)
        self.assertNotEqual(result[1].state, 'confirmada')


class DiagnosticTests(unittest.TestCase):
    def test_bounded_samples_and_percentiles(self):
        metrics = VideoDiagnostics()
        for i in range(1000):
            metrics.sample('latency_ms', i)
        snap = metrics.snapshot()['samples']['latency_ms']
        self.assertEqual(snap['n'], 300)
        self.assertEqual(snap['min'], 700.)
        self.assertLessEqual(snap['p50'], snap['p95'])
        self.assertLessEqual(snap['p95'], snap['p99'])
        self.assertEqual(distribution([]), None)
        app = Application.__new__(Application)
        app.capture_lock = threading.Lock()
        app.dataset = SimpleNamespace(diagnostics=metrics)
        for error, category in ((PermissionError(13, 'Sin permiso de escritura'), 'técnico'),
                                (PermissionError('Remoto armado'), 'seguridad'),
                                (ValueError('Duplicado exacto'), 'calidad')):
            with patch.object(app, '_write_capture', side_effect=error), self.assertRaises(type(error)):
                app._capture_now('cubo', 'rojo', 's')
            self.assertEqual(metrics.snapshot()['rejections'][-1]['category'], category)
