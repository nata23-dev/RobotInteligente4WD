"""Dobles deterministas para las pruebas del Runner (M5). Sin pruebas propias.

Todo es SINTÉTICO: un "mundo" numérico mínimo, una cámara falsa que publica
``Percept`` con identidad completa, un ``MotionPort`` espía y dobles de la
heurística (M4) y de la difusa (M3). Nada de esto es evidencia física ni de
rendimiento de M3/M4: solo ejercita la mecánica y la seguridad del Runner.
"""

from concurrent.futures import Future
import hashlib
import threading
import time

from app import autonomy_config
from app.config import defaults as app_defaults
from app.contracts import (
    ActionKind,
    BehaviorStage,
    Decision,
    FuzzyOutput,
    FuzzyTrace,
    MotionCaps,
    MotionRequest,
    ObservationIdentity,
    Percept,
    ServoIntent,
    TargetEstimate,
    TrackShape,
)
from app.autonomy_config import GateReport
from app.pulse_table import PulseTable
from control.autonomy import AutonomyRunner, ProposalBox, RunnerSettings

TRACK = 7
CAPS = MotionCaps(200, ("girar_izquierda", "girar_derecha", "adelante"))
TRACE = FuzzyTrace({}, (), {}, None, {}, ())
# Efecto sintético (no medido) de 100 ms de cada patrón sobre ex.
EFFECT_PER_100MS = {
    "girar_izquierda": +0.10,
    "girar_derecha": -0.10,
    "izquierda": +0.05,
    "derecha": -0.05,
    "adelante": 0.0,
    "atras": 0.0,
}


def autonomy_cfg(mode="hardware", **sections):
    """Configuración de autonomía válida con esperas cortas para pruebas."""
    cfg = autonomy_config.defaults()
    cfg["mode"] = mode
    if mode == "hardware" and "hardware_allowed" not in sections:
        cfg["hardware_allowed"] = True
    cfg["visual_feedback"].update(settle_ms=0, camera_latency_ms=0)
    for name, values in sections.items():
        if isinstance(cfg.get(name), dict):
            cfg[name].update(values)
        else:
            cfg[name] = values
    return autonomy_config.validate(cfg)


def settings(mode="hardware", app=None, **sections):
    app = app or app_defaults()
    return RunnerSettings.from_configs(autonomy_cfg(mode, **sections), app)


def sin_modelo(track_id, generation, revision, provenance):
    return TrackShape(track_id, generation, revision, provenance, None, "sin_modelo",
                      None, None, 0, 0, 0, ())


class FakeWorld:
    """Escena sintética con un objetivo. La cámara publica fotogramas cada
    ``period`` segundos; ``latency`` retrasa el contenido (frames atrasados)."""

    def __init__(self, ex=0.4, size=0.3, period=0.02, provenance="camara_real",
                 generation="g1", latency=0.0, clock=time.monotonic):
        self.lock = threading.Lock()
        self.clock = clock
        self.ex, self.size = ex, size
        self.period = period
        self.provenance = provenance
        self.generation = generation
        self.revision = 0
        self.latency = latency
        self.frozen = False
        self.target_visible = True
        self.stale_offset = 0.0  # >0: fotogramas con received_at antiguo
        self.effect_scale = 1.0
        self.history = [(clock(), ex, size)]
        self.frame_id = 0
        self.digest = None
        self.percept = None
        self.paused = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._camera, daemon=True)

    def start(self):
        self._publish()
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        self._thread.join(1)

    def apply(self, pattern, ms):
        """Efecto sintético del pulso al terminar su duración."""
        def later():
            time.sleep(ms / 1000.0)
            with self.lock:
                self.ex = max(-2.0, min(2.0, self.ex + self.effect_scale
                                         * EFFECT_PER_100MS.get(pattern, 0.0) * ms / 100))
                if pattern == "adelante":
                    self.size = min(1.5, self.size + 0.02 * self.effect_scale * ms / 100)
                self.history.append((self.clock(), self.ex, self.size))
        threading.Thread(target=later, daemon=True).start()

    def _state_at(self, t):
        state = self.history[0]
        for item in self.history:
            if item[0] <= t:
                state = item
        return state

    def _publish(self):
        with self.lock:
            now = self.clock()
            _, ex, size = self._state_at(now - self.latency)
            frozen = self.frozen and self.percept is not None
            if frozen:
                digest = self.digest  # mismo contenido: video congelado
            else:
                raw = f"{self.frame_id}|{ex:.6f}|{size:.6f}|{self.target_visible}".encode()
                digest = hashlib.sha256(raw).hexdigest()[:16]
            self.frame_id += 1
            ident = ObservationIdentity(self.generation, self.frame_id, self.revision,
                                        max(0.0, now - self.stale_offset), self.provenance,
                                        digest)
            targets = ()
            if frozen:
                targets = tuple(
                    TargetEstimate(t.track_id, t.color, t.box, t.ex, t.size_norm, t.bottom_y,
                                   t.in_grip_roi, t.confirmed_frames,
                                   sin_modelo(t.track_id, self.generation, self.revision,
                                              self.provenance))
                    for t in self.percept.targets
                )
            elif self.target_visible:
                shape = sin_modelo(TRACK, self.generation, self.revision, self.provenance)
                targets = (TargetEstimate(TRACK, "rojo", (100, 100, 40, 40), ex, size, 0.5,
                                          False, 3, shape),)
            self.digest = digest
            self.percept = Percept(ident, targets, (), 1.0)

    def _camera(self):
        while not self._stop.wait(self.period):
            if not self.paused:
                self._publish()

    # ObservationPort
    def latest_percept(self):
        with self.lock:
            return self.percept

    def now(self):
        return self.clock()


class SpyMotion:
    """``MotionPort`` espía. ``script`` decide la respuesta de cada orden:
    'ok', 'busy' (APIError actuators_busy), 'perm' (PermissionError),
    'never' (Future que nunca completa)."""

    def __init__(self, world=None, script=None, ack_delay=0.005):
        from hardware.protocol import APIError
        self.APIError = APIError
        self.world = world
        self.script = list(script or [])
        self.ack_delay = ack_delay
        self.calls = []  # (t, acción, args)
        self.stops = []
        self.lock = threading.Lock()
        self.pending = []

    def _respond(self, action, args):
        with self.lock:
            self.calls.append((time.monotonic(), action, args))
            mode = self.script.pop(0) if self.script else "ok"
        future = Future()
        self.pending.append(future)
        if mode == "never":
            return future

        def complete():
            time.sleep(self.ack_delay)
            if not future.set_running_or_notify_cancel():
                return
            if mode == "busy":
                future.set_exception(self.APIError("actuators_busy", 409))
            elif mode == "perm":
                future.set_exception(PermissionError("Orden bloqueada"))
            else:
                if action == "drive" and self.world is not None:
                    self.world.apply(*args)
                future.set_result({"ok": True})
        threading.Thread(target=complete, daemon=True).start()
        return future

    def submit_drive(self, pattern, ms):
        return self._respond("drive", (pattern, ms))

    def submit_servo(self, name, degrees):
        return self._respond("servo", (name, degrees))

    def enable_servo(self, name):
        return self._respond("enable", (name,))

    def stop(self, reason):
        self.stops.append(reason)

    def drives(self):
        return [c for c in self.calls if c[1] == "drive"]


def move(stage=BehaviorStage.ALINEAR, caps=CAPS, track=TRACK, profile="alineacion"):
    return Decision(stage, ActionKind.MOVE, profile, track, None, caps, None, "alinear")


def wait(reason="esperar"):
    return Decision(BehaviorStage.BUSCAR, ActionKind.WAIT, None, None, None, None, None, reason)


def done():
    return Decision(BehaviorStage.COMPLETADO, ActionKind.DONE, None, None, None, None, None,
                    "completado")


def abort(reason="prueba"):
    return Decision(BehaviorStage.ABORTADO, ActionKind.ABORT, None, None, None, None, None,
                    "abortar", reason)


def servo(name, degrees, enable=False):
    kind = ActionKind.ENABLE_SERVO if enable else ActionKind.SERVO
    return Decision(BehaviorStage.RECOGER, kind, None, None, None, None,
                    ServoIntent(name, degrees), "servo")


class AlignDecide:
    """Doble de la heurística: alinea el track hasta |ex| < tol y termina."""

    def __init__(self, tol=0.08, decisions=None):
        self.tol = tol
        self.calls = []  # (percept, outcome, now)
        self.not_executed = []
        self.decisions = list(decisions or [])
        self.lock = threading.Lock()

    def __call__(self, percept, outcome, now):
        with self.lock:
            self.calls.append((percept, outcome, now))
        if self.decisions:
            item = self.decisions.pop(0)
            return item(percept, outcome, now) if callable(item) else item
        target = percept.target(TRACK) if percept is not None else None
        if target is not None and abs(target.ex) < self.tol:
            return done()
        return move()

    def on_not_executed(self, decision, reason, now):
        self.not_executed.append(reason)

    def outcomes(self):
        return [o for _, o, _ in self.calls if o is not None]


class ProportionalFuzzy:
    """Doble de la difusa: patrón por signo de ex, ms proporcional (sin
    calibrar), respetando mínimo efectivo y tope. ``override`` fuerza salidas."""

    def __init__(self, gain=400, override=None):
        self.gain = gain
        self.override = list(override or [])
        self.inputs = []

    def __call__(self, fi):
        self.inputs.append(fi)
        if self.override:
            item = self.override.pop(0)
            return item(fi) if callable(item) else item
        if abs(fi.ex) < 0.02:
            return FuzzyOutput("zona_muerta", None, TRACE)
        pattern = "girar_derecha" if fi.ex > 0 else "girar_izquierda"
        if pattern not in fi.caps.allowed_patterns or pattern not in fi.min_effective_ms:
            return FuzzyOutput("sin_datos", None, TRACE)
        ms = int(abs(fi.ex) * self.gain)
        ms = max(fi.min_effective_ms[pattern], min(fi.caps.max_ms, ms))
        return FuzzyOutput("mover", MotionRequest(pattern, ms), TRACE)


def gate_ok(warnings=()):
    return lambda facts: GateReport((), True, tuple(warnings))


def build_runner(mode="hardware", world=None, motion=None, decide=None, fuzzy=None,
                 gate=None, session=None, records=None, activity=None, cfg=None, app=None):
    """Runner con dobles; ``session`` es un dict mutable {'ok': bool}."""
    app = app or app_defaults()
    cfg = cfg or autonomy_cfg(mode)
    s = RunnerSettings.from_configs(cfg, app)
    session = session if session is not None else {"ok": True}
    kwargs = dict(settings=s, decide=decide or AlignDecide(), fuzzy=fuzzy or ProportionalFuzzy(),
                  observation=world, pulse_table=PulseTable.placeholder(),
                  telemetry=(records.append if records is not None else None),
                  motion=motion, gate=gate or gate_ok(),
                  session_ok=lambda: session["ok"],
                  report_activity=activity,
                  proposals=ProposalBox() if mode == "propuesta" else None)
    return AutonomyRunner(**kwargs)


def wait_until(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    raise AssertionError("No se cumplió la condición dentro del plazo")
