from concurrent.futures import CancelledError
import threading
import time
import unittest
from unittest.mock import Mock, patch
from app.config import defaults
from app.models import Command
from control.command_dispatcher import Dispatcher
from control.controller import AutonomyBlocked, Controller
from hardware.protocol import APIError
from hardware.simulator import Simulator


def until(predicate, timeout=2):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate(): return
        time.sleep(.01)
    raise AssertionError('No se cumplió la condición dentro del plazo')


class DispatcherCompletionTests(unittest.TestCase):
    def test_completion_callback_can_submit_followup(self):
        sim = Simulator()
        dispatcher = Dispatcher(sim, sim, defaults())
        controller = Controller(dispatcher)
        controller.change_mode("manual")
        controller.tick()
        completed = dispatcher.submit(Command("verify"))
        followups = []
        callback_done = threading.Event()

        def follow_up(_):
            followups.append(dispatcher.submit(Command("verify")))
            callback_done.set()

        completed.add_done_callback(follow_up)
        self.addCleanup(dispatcher.close)
        dispatcher.start()
        completed.result(2)
        self.assertTrue(callback_done.wait(2))
        followups[0].result(2)


class DispatcherSupervisorTests(unittest.TestCase):
    def test_supervisor_distinguishes_worker_lease_and_heartbeat(self):
        for alive, controller_age, heartbeat_age, reason in (
            (False, 0.0, 0.0, "Trabajador del despachador detenido"),
            (True, 1.0, 0.0, "Controlador sin señal de salud"),
            (True, 0.0, 1.0, "Heartbeat remoto sin confirmación reciente"),
        ):
            with self.subTest(reason=reason):
                sim = Simulator()
                dispatcher = Dispatcher(sim, sim, defaults())
                dispatcher.safety.session = 1
                dispatcher.safety.controller_at = 10.0 - controller_age
                dispatcher.last_heartbeat = 10.0 - heartbeat_age
                dispatcher.closed.wait = Mock(side_effect=[False, True])
                dispatcher.worker.is_alive = Mock(return_value=alive)
                dispatcher.stop = Mock()
                with patch("control.command_dispatcher.time.monotonic", return_value=10.0):
                    dispatcher._supervise()
                dispatcher.stop.assert_called_once_with(reason)


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator()
        self.d = Dispatcher(self.sim, self.sim, defaults())
        self.ctrl = Controller(self.d)
        self.ctrl.change_mode('manual')
        self.d.start()
        self.ctrl.tick()

    def tearDown(self):
        self.d.close()

    def send(self, a, p=None):
        self.ctrl.tick()
        return self.d.submit(Command(a, p or {})).result(2)

    def arm(self):
        self.send('verify')
        self.send('arm')

    def test_initial_no_commands_and_unauthorized(self):
        time.sleep(.05)
        self.assertEqual(self.sim.history, [])
        with self.assertRaises(PermissionError):
            self.send('drive', {'fl': 1, 'fr': 1, 'rl': 1, 'rr': 1, 'ms': 150})

    def test_base_default_range_is_enforced_before_sending(self):
        self.arm()
        self.send('enable', {'nombre': 'base'})
        # El simulador sigue su reloj de pasos; mantener el tick del controlador.
        def idle():
            self.ctrl.tick()
            return not self.sim.request('state')['brazo_ocupado']
        until(idle, 3)
        for degree in (35, 75, 90):
            self.send('servo', {'nombre': 'base', 'grado': degree})
            until(idle, 4)
        before = sum(a == 'servo' for a, _ in self.sim.history)
        with self.assertRaisesRegex(ValueError, 'grado'):
            self.send('servo', {'nombre': 'base', 'grado': 91})
        self.assertEqual(sum(a == 'servo' for a, _ in self.sim.history), before)

    def test_verify_does_not_arm(self):
        self.send('verify')
        self.assertFalse(self.d.safety.session)
        self.assertFalse(self.sim.armed)

    def test_explicit_arm_and_serial_heartbeat(self):
        self.arm()
        deadline = time.monotonic() + .8
        while time.monotonic() < deadline:
            self.ctrl.tick()
            time.sleep(.03)
        self.assertTrue(self.sim.request('state')['armed'])
        seqs = [p['seq'] for a, p in self.sim.history if a == 'heartbeat']
        self.assertGreaterEqual(len(seqs), 2)
        self.assertEqual(seqs, sorted(set(seqs)))

    def test_controller_failure_does_not_renew_forever(self):
        self.arm()
        until(lambda: not self.d.safety.session, timeout=1.5)
        # "no confirmada" también contiene "confirmada": esperar el estado
        # positivo exacto antes de comprobar el STOP remoto evita una carrera.
        until(lambda: self.d.safety.status == 'Parada confirmada (estado lógico)')
        self.assertFalse(self.sim.request('state')['armed'])

    def test_stop_cancels_pending_and_latches(self):
        self.arm()
        with self.d.safety.lock:
            futures = [self.d.submit(Command('drive', {'fl': 1, 'fr': 1, 'rl': 1, 'rr': 1, 'ms': 150})) for _ in range(5)]
            self.d.stop()
            self.assertFalse(self.d.safety.session)
        until(lambda: self.d.stop_thread and not self.d.stop_thread.is_alive())
        self.assertTrue(all(f.cancelled() or f.done() for f in futures))
        with self.assertRaises(PermissionError):
            self.send('drive', {'fl': 1, 'fr': 1, 'rl': 1, 'rr': 1, 'ms': 150})

    def test_loss_invalidates_and_stop_unconfirmed(self):
        self.arm()
        self.sim.online = False
        until(lambda: not self.d.safety.session)
        until(lambda: 'no confirmada' in self.d.safety.status)
        self.assertFalse(self.d.safety.connected)

    def test_modes_are_exclusive(self):
        # M5: start_autonomous ya no lanza NotImplementedError sino
        # AutonomyBlocked (PermissionError). Se conserva el propósito: en modo
        # dataset no se arma (ni manual ni autónomo) ni se inicia autonomía, y
        # se exige además que no quede propietario, Runner ni armado remoto.
        self.arm()
        self.ctrl.change_mode('dataset')
        self.assertFalse(self.d.safety.session)
        self.assertIsNone(self.d.safety.session_owner)
        with self.assertRaises(PermissionError): self.send('arm')
        with self.assertRaises(PermissionError):
            self.d.submit(Command('arm', owner='autonomo')).result(2)
        with self.assertRaises(AutonomyBlocked): self.ctrl.start_autonomous()
        with self.assertRaises(AutonomyBlocked):
            self.ctrl.start_autonomous(lambda *a: None, lambda x: None, object())
        with self.assertRaises(AutonomyBlocked): self.ctrl.authorize_autonomous_arm(True)
        self.assertIsNone(self.ctrl.runner)
        until(lambda: not self.sim.request('state')['armed'])
        self.assertEqual([a for a, _ in self.sim.history].count('arm'), 1)

    def test_firmware_busy_no_retries(self):
        self.arm()
        self.send('enable', {'nombre': 'base'})
        with self.assertRaises(APIError):
            self.send('drive', {'fl': 1, 'fr': 1, 'rl': 1, 'rr': 1, 'ms': 150})
        self.assertEqual(len([a for a, p in self.sim.history if a == 'drive']), 1)

    def test_release_confirmation_enforced_locally(self):
        self.send('verify')
        with self.assertRaises(PermissionError): self.send('release', {'nombre': 'base', 'confirm': 0})

    def test_workers_close(self):
        self.arm()
        self.d.close()
        self.assertFalse(self.d.worker.is_alive())
        self.assertFalse(self.d.supervisor.is_alive())
        self.assertFalse(self.sim.armed)


class StopRaceTests(unittest.TestCase):
    def test_stop_during_arm_response(self):
        sim = Simulator()
        entered, unblock = threading.Event(), threading.Event()
        class Delayed:
            def request(self, action, params=None):
                result = sim.request(action, params)
                if action == 'arm':
                    entered.set()
                    unblock.wait(2)
                return result
            def close(self): pass
        d = Dispatcher(Delayed(), sim, defaults())
        d.safety.mode = 'manual'
        d.safety.touch()
        d.start()
        try:
            d.submit(Command('verify')).result(2)
            future = d.submit(Command('arm'))
            self.assertTrue(entered.wait(1))
            d.stop()
            until(lambda: not sim.request('state')['armed'])
            unblock.set()
            with self.assertRaises(PermissionError): future.result(2)
            until(lambda: not d.stop_thread.is_alive())
            self.assertFalse(d.safety.session)
            self.assertFalse(sim.request('state')['armed'])
        finally:
            unblock.set()
            d.close()

    def test_stop_bypasses_blocked_transport(self):
        sim = Simulator()
        entered, unblock = threading.Event(), threading.Event()
        class Delayed:
            def request(self, action, params=None):
                if action == 'drive':
                    entered.set()
                    unblock.wait(2)
                return sim.request(action, params)
            def close(self): pass
        d = Dispatcher(Delayed(), sim, defaults())
        d.safety.mode = 'manual'
        d.safety.touch()
        d.start()
        try:
            d.submit(Command('verify')).result(1)
            d.submit(Command('arm')).result(1)
            future = d.submit(Command('drive', {'fl': 1, 'fr': 1, 'rl': 1, 'rr': 1, 'ms': 150}))
            self.assertTrue(entered.wait(1))
            d.stop()
            until(lambda: not sim.request('state')['armed'], timeout=.5)
            self.assertFalse(d.safety.session)
            unblock.set()
            with self.assertRaises(APIError): future.result(2)
            self.assertFalse(sim.request('state')['motor_activo'])
        finally:
            unblock.set()
            d.close()
