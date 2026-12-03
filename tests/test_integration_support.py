"""Utilidades de las pruebas de integración de M6 (sin pruebas propias).

Todo es SINTÉTICO y en directorios temporales: la aplicación corre en simulación,
no lee ``config.local.json`` ni ``autonomy.local.json`` y el dataset apunta a un
temporal. Evidencia: *probado en simulación* / *probado con fixtures*.
"""

from __future__ import annotations

from pathlib import Path
import json
import tempfile
import threading
import time

from app.application import Application
from app import autonomy_config
from app.config import defaults

ACTUATIONS = ("drive", "servo", "enable")
# Único STOP adicional admitido: la supervisión del despachador, que en la ventana
# entre ``invalidate`` y el STOP remoto puede leer ``motor_activo`` del pulso en
# curso y parar otra vez (redundante y seguro; hallazgo informado para M5).
SUPERVISION_STOP = "Actuadores o armado inesperados durante supervisión"


def own_stops(stop_calls):
    """Llamadas a ``Dispatcher.stop`` que NO vienen de la supervisión."""
    return [r for r in stop_calls if r != SUPERVISION_STOP]


class Harness:
    """``Application`` sin ventana + hilo que emula ``MainWindow.tick`` (50 ms)."""

    def __init__(self, simulation=True, p0=None):
        self.temp = tempfile.TemporaryDirectory()
        work = Path(self.temp.name)
        config = defaults()
        config["dataset_dir"] = str(work / "dataset")
        # Este conjunto verifica el escenario histórico con tabla FICTICIA.
        # La tabla medida versionada se prueba por separado en M7a.
        autonomy = autonomy_config.defaults()
        autonomy["pulse_table_path"] = "calibration/fixture_tabla_ausente.json"
        # El escenario histórico prueba destinos incluso con error de forma:
        # conserva cierre FICTICIO 38°. Con contactos medidos, confundir cubo
        # con cilindro ordena 48° y ya no sujeta el cubo (contacto 45°).
        # Los contactos reales se prueban aparte con sus figuras correspondientes.
        autonomy["heuristic"]["grip_contact_deg"] = None
        (work / "autonomy.ausente.json").write_text(json.dumps(autonomy), encoding="utf-8")
        p0_path = work / "p0.json"
        if p0 is not None:
            p0_path.write_text(p0, encoding="utf-8")
        self.app = Application(
            simulation=simulation, config=config,
            autonomy_path=work / "autonomy.ausente.json",
            telemetry_path=work / "ciclos.jsonl", p0_path=p0_path,
            # M2: sin modelo CNN explícito (temporal sin models/), para no depender de
            # si el árbol de trabajo tiene un models/current local.
            model_root=work,
        )
        # Cuenta las llamadas a ``Dispatcher.stop`` (STOP "propio" pedido), distintas
        # de los STOP que el hilo prioritario reenvía al firmware si la generación
        # de seguridad cambia mientras confirma (reintento interno del despachador).
        self.stop_calls = []
        original_stop = self.app.dispatcher.stop

        def counting_stop(reason="Parada solicitada"):
            self.stop_calls.append(reason)
            return original_stop(reason)

        self.app.dispatcher.stop = counting_stop
        self._stop = threading.Event()
        self.app.controller.tick()
        self._ticker = threading.Thread(target=self._tick, daemon=True)
        self._ticker.start()
        self.app.controller.change_mode("automatico")

    def _tick(self):
        while not self._stop.wait(0.05):
            if not self.app.reconfiguring and not self.app.closed:
                self.app.controller.tick()

    def close(self):
        self._stop.set()
        self._ticker.join(1)
        try:
            self.app.close()
        finally:
            self.temp.cleanup()

    # -- utilidades ----------------------------------------------------------

    @property
    def firmware(self):
        return self.app.firmware_simulator

    def history(self):
        return [action for action, _ in list(self.firmware.history)]

    def start(self, mode="simulacion", **kwargs):
        kwargs.setdefault("confirmed", mode != "sombra")
        return self.app.start_autonomy(mode, **kwargs)

    def wait_terminal(self, session, timeout=60.0):
        end = time.monotonic() + timeout
        while not session.runner.terminal and time.monotonic() < end:
            time.sleep(0.05)
        return session.runner.terminal

    def wait_for(self, predicate, timeout=20.0, step=0.02):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(step)
        return False

    def stages(self, session):
        return [r.stage.value for r in session.records]

    def reasons(self, session):
        out = []
        for r in session.records:
            if r.decision is not None:
                out.append(r.decision.abort_reason or r.decision.reason or "")
            out.extend(r.notes)
        return out


def run_parallel(jobs):
    """Ejecuta funciones sin argumentos en hilos y devuelve sus resultados (o
    relanza la primera excepción). Cada una usa su propia ``Application``."""
    results = [None] * len(jobs)
    errors = []

    def wrap(i, job):
        try:
            results[i] = job()
        except BaseException as exc:  # noqa: BLE001 - se relanza en el hilo principal
            errors.append(exc)

    threads = [threading.Thread(target=wrap, args=(i, j), daemon=True) for i, j in enumerate(jobs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(240)
    if errors:
        raise errors[0]
    return results
