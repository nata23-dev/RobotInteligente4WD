"""Métricas acotadas en memoria; sin imágenes, rutas, claves ni E/S por frame."""
from collections import Counter, deque
import math
import threading
import time


def working_set_bytes():
    """Memoria residente del proceso en Windows; desconocida si no hay API."""
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if ok else None
    except (AttributeError, OSError):
        return None


def distribution(values):
    values = sorted(values)
    if not values:
        return None

    def percentile(q):
        index = (len(values) - 1) * q
        low = int(index)
        return values[low] + (values[min(low + 1, len(values)-1)] - values[low]) * (index-low)

    return dict(n=len(values), min=values[0], max=values[-1], mean=sum(values)/len(values),
                p50=percentile(.5), p95=percentile(.95), p99=percentile(.99))


class VideoDiagnostics:
    """Hasta 300 muestras por etapa; percentiles calculados solo al consultar."""
    def __init__(self):
        self.lock = threading.Lock()
        self.samples = {}
        self.events = {}
        self.counts = Counter()
        self.rejections = deque(maxlen=50)
        self.started, self.cpu_started = time.monotonic(), time.process_time()

    def sample(self, name, value):
        if math.isfinite(value):
            with self.lock:
                self.samples.setdefault(name, deque(maxlen=300)).append(float(value))

    def event(self, name, count=1):
        if count <= 0:
            return
        with self.lock:
            self.counts[name] += count
            events = self.events.setdefault(name, deque(maxlen=300))
            now = time.monotonic()
            for _ in range(min(count, 300)):
                events.append(now)

    def reject(self, category, reason):
        with self.lock:
            self.rejections.append(dict(category=category, reason=reason))
            self.counts['capture_rejected'] += 1

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            samples = {k: tuple(v) for k, v in self.samples.items()}
            events = {k: tuple(t for t in v if now-t <= 60) for k, v in self.events.items()}
            counts, rejections = dict(self.counts), list(self.rejections)
        return dict(samples={k: distribution(v) for k, v in samples.items()}, counts=counts,
                    fps={k: (len(v)-1)/(v[-1]-v[0]) if len(v)>1 and v[-1]>v[0] else 0.
                         for k, v in events.items()}, rejections=rejections,
                    process=dict(working_set_bytes=working_set_bytes(),
                                 cpu_percent_since_start=100*(time.process_time()-self.cpu_started)
                                 / max(.001, now-self.started)),
                    age_reference='segundos desde retorno de decodificación en PC; no latencia de cámara')
