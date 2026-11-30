"""Arbitraje de modos, autorización de armado autónomo y arranque del Runner.

Reglas (plan v2 §4.2–4.4, M5):

* La autonomía está **bloqueada por defecto**: sin ``configure_autonomy`` la
  configuración es ``autonomy_config.defaults()`` (``mode: "off"``) y
  ``start_autonomous`` lanza ``AutonomyBlocked``. El Controller no lee
  ``autonomy.local.json`` por sí mismo; lo carga y se lo pasa M6.
* ``authorize_autonomous_arm`` emite una autorización de **un solo uso**
  (generación vigente + caducidad ``limits.arm_authorization_ttl_s``) solo
  tras la confirmación explícita del operador. La consume el despachador.
* El Runner recibe únicamente ``MotionPort``/``ObservationPort`` y funciones de
  solo lectura (compuertas, sesión propia, informe de actividad). Nunca recibe
  el despachador, ``Safety`` ni este Controller.
* Durante una sesión autónoma, ``tick`` solo renueva el lease si el Runner
  informó actividad en el último segundo: un Runner colgado deja caducar el
  lease y el supervisor existente detiene la sesión.
"""

import logging
import threading
import time

from app import autonomy_config
from app.models import Command
from control.autonomy import (
    MOTION_MODES,
    RUNNER_ACTIVITY_MAX_AGE_S,
    AutonomyRunner,
    DispatcherMotionPort,
    JsonlTelemetry,
    ProposalBox,
    RunnerSettings,
)
from control.communication import HEARTBEAT_CONFIRMATION_LIMIT_S
from control.safety import OWNER_AUTONOMOUS

log = logging.getLogger(__name__)

# Hechos de runtime que aporta la aplicación (M6) mediante ``runtime_probe``.
# El resto de claves normativas las calcula el Controller: la sonda no puede
# declarar por sí misma una sesión armada, un estado remoto fresco, la
# ausencia de STOP ni la confirmación del operador.
PROBE_KEYS = ("video_fresco_camara_real", "sin_captura_dataset", "p0_contenido")
# Tiempo máximo que ``shutdown`` espera al hilo del Runner (no bloquea el cierre).
SHUTDOWN_JOIN_S = 0.5


class AutonomyBlocked(PermissionError):
    """La autonomía no puede iniciarse o armarse en el estado actual."""


class Controller:
    def __init__(self, dispatcher, autonomy=None, pulse_table=None, runtime_probe=None,
                 telemetry=None):
        self.dispatcher = dispatcher
        self._lock = threading.RLock()
        self.runner = None
        self.proposals = None
        self._runner_activity_at = 0.0
        self._start_confirmed = False
        self.autonomy = autonomy_config.validate(autonomy_config.defaults())
        self.pulse_table = None
        self.runtime_probe = None
        self.telemetry = None
        self.configure_autonomy(autonomy, pulse_table, runtime_probe, telemetry)
        # El despachador consulta estas compuertas al armar como "autonomo".
        dispatcher.autonomous_arm_gate = self._arm_gate
        dispatcher.close_hooks.append(self.shutdown)

    # -- configuración -------------------------------------------------------

    def configure_autonomy(self, autonomy=None, pulse_table=None, runtime_probe=None,
                           telemetry=None):
        """Fija configuración de autonomía (validada; ``None`` ⇒ ``off``),
        tabla de pulsos, sonda de runtime de la aplicación y destino de la
        telemetría (invocable que recibe ``CycleRecord``; ``None`` ⇒ JSONL en
        ``logs/``). Solo sin Runner activo ni sesión autónoma."""
        with self._lock:
            safety = self.dispatcher.safety
            with safety.lock:
                if self._runner_active() or safety.session_owner == OWNER_AUTONOMOUS:
                    raise PermissionError("Detenga la autonomía antes de reconfigurarla")
            cfg = autonomy if autonomy is not None else autonomy_config.defaults()
            self.autonomy = autonomy_config.validate(
                cfg, app_simulation=self.dispatcher.config["simulation"]
            )
            self.pulse_table = pulse_table
            self.runtime_probe = runtime_probe
            self.telemetry = telemetry
            safety.cancel_arm_authorization()

    # -- salud y modos -------------------------------------------------------

    def tick(self):
        # Solo la aplicación principal sana puede renovar esta autorización temporal.
        safety = self.dispatcher.safety
        with safety.lock:
            if safety.session and safety.session_owner == OWNER_AUTONOMOUS:
                # Sesión autónoma: el lease depende también de la salud del Runner.
                # Tras el ACK de armado hay el mismo plazo para arrancarlo.
                last = max(self._runner_activity_at, safety.session_started_at)
                if time.monotonic() - last > RUNNER_ACTIVITY_MAX_AGE_S:
                    return
            safety.touch()

    def _report_activity(self):
        self._runner_activity_at = time.monotonic()

    def change_mode(self, mode):
        if mode not in ('manual', 'dataset', 'automatico'):
            raise ValueError('Modo desconocido')
        if mode != self.dispatcher.safety.mode:
            # Antes de cambiar el modo: se cancela la autorización pendiente y
            # se señala la cancelación del Runner (sin esperar a su hilo).
            self.dispatcher.safety.cancel_arm_authorization()
            self._cancel_runner('Cambio de modo')
            if self.dispatcher.safety.connected or self.dispatcher.safety.session or self.dispatcher.active:
                self.dispatcher.stop('Cambio de modo')
            else:
                self.dispatcher.safety.invalidate('Cambio de modo / desarmado')
            with self.dispatcher.safety.lock:
                self.dispatcher.safety.mode = mode

    # -- armado autónomo -----------------------------------------------------

    def authorize_autonomous_arm(self, confirmed):
        """Emite la autorización de un solo uso tras confirmación EXPLÍCITA del
        operador en la UI (``confirmed is True``). No arma nada."""
        if confirmed is not True:
            raise AutonomyBlocked('Se requiere confirmación explícita del operador')
        mode = self.autonomy['mode']
        if mode not in MOTION_MODES:
            raise AutonomyBlocked(f"El modo de autonomía '{mode}' no arma el robot")
        ttl = self.autonomy['limits']['arm_authorization_ttl_s']
        try:
            return self.dispatcher.safety.issue_arm_authorization(ttl)
        except PermissionError as exc:
            raise AutonomyBlocked(str(exc)) from None

    def arm_autonomous(self, authorization):
        """Envía el armado autónomo con la autorización (lo usa la UI, nunca el
        Runner). El despachador consume la autorización y evalúa compuertas."""
        return self.dispatcher.submit(
            Command('arm', owner=OWNER_AUTONOMOUS, authorization=authorization)
        )

    def _probe(self):
        """Hechos de la aplicación; ausentes o no booleanos ⇒ falla cerrada."""
        probe = self.runtime_probe
        if probe is None:
            return {}
        try:
            facts = probe()
        except Exception as exc:
            log.warning('Sonda de runtime falló (%s)', type(exc).__name__)
            return {}
        if not hasattr(facts, 'get'):
            return {}
        return {k: facts.get(k) is True for k in PROBE_KEYS if k in facts}

    def _remote_facts(self):
        """Hechos que solo conoce el despachador (bajo su cerrojo)."""
        d = self.dispatcher
        stop_pending = bool(d.stop_thread and d.stop_thread.is_alive()) or (
            d.communication.stop_state == 'Pendiente de confirmación'
        )
        return {
            'sin_stop_pendiente': not stop_pending,
        }

    def _evaluate_gate(self, runtime):
        return autonomy_config.gate_report(
            self.autonomy, self.dispatcher.config, self.pulse_table, runtime
        )

    def _arm_gate(self, dispatcher_facts):
        """Compuertas del armado autónomo (las llama el despachador)."""
        with self._lock:
            if self.autonomy['mode'] not in MOTION_MODES:
                return autonomy_config.GateReport(('modo_autonomia_no_arma',), False)
            if self._runner_active():
                return autonomy_config.GateReport(('runner_activo',), False)
            runtime = dict(self._probe())
            with self.dispatcher.safety.lock:
                runtime.update(self._remote_facts())
            runtime['estado_remoto_fresco'] = dispatcher_facts.get('estado_remoto_fresco') is True
            # La autorización de un solo uso ya fue consumida y validada por el
            # despachador justo antes; solo se emite con confirmación explícita.
            runtime['sesion_armada'] = True
            runtime['confirmacion_ui'] = True
            return self._evaluate_gate(runtime)

    def gate_report(self, runtime=None):
        """Informe de compuertas para mostrar en la UI (no arma ni autoriza)."""
        with self._lock:
            return self._evaluate_gate(runtime)

    # -- Runner ----------------------------------------------------------------

    def _runner_active(self):
        return self.runner is not None and not self.runner.terminal

    def _cancel_runner(self, reason):
        with self._lock:
            runner = self.runner
        if runner is not None and not runner.terminal:
            runner.cancel(reason)

    def _session_ok(self, generation):
        d = self.dispatcher
        safety = d.safety
        with safety.lock:
            return bool(
                safety.connected
                and safety.session
                and safety.session_owner == OWNER_AUTONOMOUS
                and safety.generation == generation
                and safety.mode == 'automatico'
                and not d.closed.is_set()
            )

    def _runner_gate(self, generation, runner_facts):
        """Reevaluación de compuertas inmediatamente antes de cada pulso."""
        with self._lock:
            runtime = dict(self._probe())
            d = self.dispatcher
            with d.safety.lock:
                own = self._session_ok(generation)
                runtime.update(self._remote_facts())
                # Durante la sesión armada la telemetría de estado se suspende
                # (03.3-C): "fresco" = heartbeat confirmado reciente y sin
                # órdenes en curso en el despachador.
                runtime['estado_remoto_fresco'] = bool(
                    own
                    and time.monotonic() - d.last_heartbeat <= HEARTBEAT_CONFIRMATION_LIMIT_S
                    and not d.active
                    and d.queue.empty()
                )
            runtime['sesion_armada'] = own
            video = runner_facts.get('video_fresco_camara_real') is True
            # Si la aplicación informa del video, ambas fuentes deben coincidir.
            runtime['video_fresco_camara_real'] = video and runtime.get(
                'video_fresco_camara_real', True
            ) is True
            if self.autonomy['mode'] == 'propuesta':
                runtime['confirmacion_ui'] = runner_facts.get('confirmacion_ui') is True
            else:
                runtime['confirmacion_ui'] = self._start_confirmed
            return self._evaluate_gate(runtime)

    def start_autonomous(self, decide=None, fuzzy=None, observation=None, confirmed=False):
        """Inicia el Runner. Bloqueado por defecto (``mode: "off"``).

        ``decide`` (M4) y ``fuzzy`` (M3) se inyectan; ``observation`` es el
        ``ObservationPort`` de la aplicación. En modos con movimiento exige
        una sesión ya armada como ``autonomo`` y compuertas abiertas; en
        ``sombra`` no envía nada ni detiene nada.
        """
        with self._lock:
            safety = self.dispatcher.safety
            mode = self.autonomy['mode']
            if safety.mode == 'dataset':
                raise AutonomyBlocked('En modo dataset no se inicia la autonomía')
            if mode == 'off':
                raise AutonomyBlocked("Autonomía deshabilitada (autonomy.mode = 'off')")
            if self._runner_active():
                raise AutonomyBlocked('Ya hay un Runner activo')
            if decide is None or fuzzy is None or observation is None:
                raise AutonomyBlocked('Faltan decide, fuzzy u observación (puertos inyectados)')
            if self.dispatcher.closed.is_set():
                raise AutonomyBlocked('Despachador cerrado')
            settings = RunnerSettings.from_configs(self.autonomy, self.dispatcher.config)
            telemetry = self.telemetry or JsonlTelemetry()
            if mode == 'sombra':
                # Solo lectura: sin MotionPort, sin stop, sin tocar controller_at.
                runner = AutonomyRunner(
                    settings=settings, decide=decide, fuzzy=fuzzy,
                    observation=observation, pulse_table=self.pulse_table,
                    telemetry=telemetry,
                )
                self.runner, self.proposals = runner, None
                return runner.start()
            if safety.mode != 'automatico':
                raise AutonomyBlocked('Movimiento autónomo solo en modo Automático')
            if mode == 'hardware' and confirmed is not True:
                raise AutonomyBlocked('Hardware exige confirmación explícita del operador')
            with safety.lock:
                if not (safety.session and safety.session_owner == OWNER_AUTONOMOUS):
                    raise AutonomyBlocked('Arme primero la sesión autónoma (autorización del operador)')
                generation = safety.generation
            self._start_confirmed = confirmed is True
            report = self._runner_gate(
                generation, {'video_fresco_camara_real': True, 'confirmacion_ui': True}
            )
            # En el arranque aún no hay fotograma propio: el video y la
            # confirmación por pulso se revalidan antes de CADA pulso.
            if not report.allowed:
                raise AutonomyBlocked('Compuertas bloqueadas: ' + ', '.join(report.blockers))
            proposals = ProposalBox() if mode == 'propuesta' else None
            runner = AutonomyRunner(
                settings=settings, decide=decide, fuzzy=fuzzy, observation=observation,
                pulse_table=self.pulse_table,
                motion=DispatcherMotionPort(self.dispatcher, settings, generation),
                gate=lambda facts: self._runner_gate(generation, facts),
                session_ok=lambda: self._session_ok(generation),
                report_activity=self._report_activity,
                proposals=proposals,
                telemetry=telemetry,
            )
            self.runner, self.proposals = runner, proposals
            self._runner_activity_at = time.monotonic()
            return runner.start()

    def stop_autonomous(self, reason='Autonomía detenida por el operador'):
        """Cancela el Runner y detiene SOLO una sesión autónoma propia."""
        self._cancel_runner(reason)
        safety = self.dispatcher.safety
        with safety.lock:
            if safety.session_owner == OWNER_AUTONOMOUS:
                self.dispatcher.stop(reason)
        safety.cancel_arm_authorization()

    def shutdown(self):
        """Cierre: cancela el Runner y espera brevemente sin bloquear."""
        self.dispatcher.safety.cancel_arm_authorization()
        with self._lock:
            runner = self.runner
        if runner is not None:
            runner.cancel('Cierre de aplicación')
            if runner.alive and threading.current_thread() is not runner._thread:
                runner.join(SHUTDOWN_JOIN_S)

    # -- propuesta -------------------------------------------------------------

    def pending_proposal(self):
        box = self.proposals
        return box.pending() if box is not None else None

    def approve_proposal(self, proposal_id):
        """Aprobación humana de UNA propuesta (un solo uso, con caducidad)."""
        box = self.proposals
        if box is None:
            return False
        return box.approve(proposal_id, self.autonomy['limits']['approval_ttl_s'])

    def reject_proposal(self, proposal_id):
        box = self.proposals
        return box.reject(proposal_id) if box is not None else False

    def autonomy_snapshot(self):
        runner = self.runner
        return {
            'mode': self.autonomy['mode'],
            'runner': runner.snapshot() if runner is not None else None,
            'authorization_pending': self.dispatcher.safety.has_pending_authorization(),
        }

    def drive(self, directions, ms):
        return self.dispatcher.submit(Command('drive', dict(zip(('fl', 'fr', 'rl', 'rr'), directions)) | {'ms': ms}))
