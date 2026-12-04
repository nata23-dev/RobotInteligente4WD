"""Registro por ciclo del comportamiento físico (M24b, Etapa 4).

Un archivo JSON por ciclo en ``logs/ciclos/`` (fuera de Git: ``logs/*`` está en
``.gitignore``) y un ``resumen.json`` acumulado que se RECALCULA a partir de los
archivos de ciclo (si se corrompe o se borra, el siguiente ciclo lo rehace).

El registro solo describe lo que pasó: decisiones, resultados, pulsos ordenados y
eventos de la máquina. Nada de esto es una medición física (sin encoders ni
sensores de agarre): los efectos son estimaciones de la tabla o visuales.

``metrics`` y ``suggestions`` los usa también ``scripts/resumen_ciclos.py``. Las
sugerencias son TEXTO para la operadora: este módulo nunca escribe configuración.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import secrets
import threading

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "logs" / "ciclos"
SUMMARY_NAME = "resumen.json"
PREFIX = "ciclo_"
SCHEMA = 1
TERMINAL_PREFIXES = ("completado", "abortado", "cancelado")
VERIFY_TAGS = ("confirmar_sujeta", "abrir_cerca", "abrir_lejos", "abrir_descartar")


def is_terminal(record) -> bool:
    """El Runner publica un registro final sin decisión con la nota «estado:motivo»."""
    notes = getattr(record, "notes", ())
    return (getattr(record, "decision", None) is None and bool(notes)
            and str(notes[0]).split(":", 1)[0] in TERMINAL_PREFIXES)


class CycleLog:
    """Acumula los registros de UNA ejecución y la escribe al terminar.

    Se usa desde el hilo del Runner (``_on_cycle_record``); cualquier fallo de
    disco se registra y nunca interrumpe el control."""

    def __init__(self, directory=DEFAULT_DIR, clock=None):
        self.directory = Path(directory)
        self._clock = clock or datetime.now
        self._lock = threading.Lock()
        self._reset()
        self.last_path = None

    def _reset(self):
        self._started = None
        self._mode = None
        self._first_t = None
        self._last_t = None
        self._decisions = 0
        self._pulses = Counter()  # patrón → número
        self._pulse_ms = Counter()  # patrón → ms
        self._servos = 0
        self._outcomes = Counter()
        self._proposals = Counter()

    def on_record(self, record, machine=None) -> Path | None:
        with self._lock:
            if self._started is None:
                self._started = self._clock()
                self._mode = record.mode
                self._first_t = record.started_at
            self._last_t = record.finished_at
            if record.decision is not None:
                self._decisions += 1
            outcome = record.outcome
            if outcome is not None:
                self._outcomes[outcome.status] += 1
                if outcome.kind == "drive" and outcome.accepted and outcome.pattern:
                    self._pulses[outcome.pattern] += 1
                    self._pulse_ms[outcome.pattern] += int(outcome.ms or 0)
                elif outcome.kind in ("servo", "enable") and outcome.accepted:
                    self._servos += 1
            for note in record.notes:
                if note in ("propuesta_rechazada", "propuesta_caducada"):
                    self._proposals[note] += 1
            if not is_terminal(record):
                return None
            data = self._build(record, machine)
            self._reset()
        try:
            path = write_cycle(self.directory, data)
            update_summary(self.directory)
            self.last_path = path
            return path
        except OSError as exc:
            log.error("No se pudo escribir el registro del ciclo (%s)", exc)
            return None

    def _build(self, record, machine):
        state, _, reason = str(record.notes[0]).partition(":")
        summary = {}
        if machine is not None and hasattr(machine, "summary"):
            try:
                summary = machine.summary()
            except Exception as exc:  # noqa: BLE001 - el registro no rompe el control
                summary = {"error_resumen": type(exc).__name__}
        events = summary.get("eventos", [])
        return {
            "schema": SCHEMA,
            "contract_version": 2,
            "inicio": self._started.isoformat(timespec="seconds"),
            "fin": self._clock().isoformat(timespec="seconds"),
            "modo": self._mode,
            "duracion_s": round(max(0.0, (self._last_t or 0.0) - (self._first_t or 0.0)), 3),
            "runner": {"estado": state, "motivo": reason},
            "resultado": summary.get("resultado") or state,
            "motivo": summary.get("motivo") or reason,
            "forma": summary.get("forma"),
            "decisiones": self._decisions,
            "pulsos": dict(self._pulses),
            "pulsos_ms": dict(self._pulse_ms),
            "ordenes_servo": self._servos,
            "resultados_actuacion": dict(self._outcomes),
            "propuestas": dict(self._proposals),
            "giros_busqueda": summary.get("giros_busqueda", 0),
            "giros_estacion": summary.get("giros_estacion", 0),
            "acercamientos_reconocimiento": summary.get("acercamientos_reconocimiento", 0),
            "intentos_agarre": summary.get("intentos_agarre", 0),
            "verificaciones": [e.get("clasificacion") for e in events
                               if e.get("evento") == "verificacion"],
            "agarres": [e.get("clasificacion") for e in events if e.get("evento") == "agarre"],
            "correcciones_verificacion": sum(
                1 for e in events
                if e.get("evento") == "alternativa_aprobada" and e.get("tag") in VERIFY_TAGS),
            "alternativas_aprobadas": sum(1 for e in events
                                          if e.get("evento") == "alternativa_aprobada"),
            "descartadas": summary.get("descartadas", []),
            "tiempos_por_etapa_s": summary.get("tiempos_por_etapa_s", {}),
            "verificacion_calibrada": summary.get("verificacion_calibrada"),
            "eventos": events,
            "nota": "Estimaciones visuales y de tabla; nada de esto es una medición física.",
        }


def _atomic_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_cycle(directory, data) -> Path:
    """Escribe un ciclo nuevo; nunca sobrescribe uno existente."""
    directory = Path(directory)
    stamp = str(data.get("inicio", "sin_fecha")).replace(":", "").replace("-", "")
    for _ in range(20):
        path = directory / f"{PREFIX}{stamp}_{secrets.token_hex(3)}.json"
        if not path.exists():
            _atomic_write(path, data)
            return path
    raise OSError("no se encontró un nombre libre para el registro del ciclo")


def load_cycles(directory) -> tuple[list, list]:
    """``(ciclos, ilegibles)`` ordenados por nombre. Solo lectura."""
    directory = Path(directory)
    cycles, bad = [], []
    if not directory.is_dir():
        return cycles, bad
    for path in sorted(directory.glob(f"{PREFIX}*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema") != SCHEMA:
                raise ValueError("esquema desconocido")
            cycles.append(data)
        except (OSError, ValueError) as exc:
            bad.append(f"{path.name}: {exc}")
    return cycles, bad


def update_summary(directory) -> dict:
    cycles, bad = load_cycles(directory)
    summary = metrics(cycles)
    summary["ilegibles"] = bad
    _atomic_write(Path(directory) / SUMMARY_NAME, summary)
    return summary


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def metrics(cycles) -> dict:
    """Métricas acumuladas (puras) de una lista de ciclos."""
    results = Counter(c.get("resultado") for c in cycles)
    stage_times = {}
    for c in cycles:
        for stage, seconds in (c.get("tiempos_por_etapa_s") or {}).items():
            stage_times.setdefault(stage, []).append(seconds)
    verifications = Counter(v for c in cycles for v in c.get("verificaciones", []))
    discards = Counter(d.get("motivo") for c in cycles for d in c.get("descartadas", []))
    aborts = Counter(c.get("motivo") for c in cycles if c.get("resultado") == "abortado")
    proposals = Counter()
    pulses = Counter()
    for c in cycles:
        proposals.update(c.get("propuestas") or {})
        pulses.update(c.get("pulsos") or {})
    n = len(cycles)
    return {
        "schema": SCHEMA,
        "ciclos": n,
        "por_resultado": dict(results),
        "tasa_completado": round(results.get("completado", 0) / n, 3) if n else None,
        "duracion_media_s": _mean([c.get("duracion_s") for c in cycles]),
        "tiempo_medio_por_etapa_s": {k: _mean(v) for k, v in sorted(stage_times.items())},
        "intentos_agarre_medios": _mean([c.get("intentos_agarre") for c in cycles
                                         if c.get("intentos_agarre")]),
        "verificaciones": dict(verifications),
        "correcciones_verificacion": sum(c.get("correcciones_verificacion", 0) for c in cycles),
        "descartes_por_motivo": dict(discards),
        "giros_busqueda_medios": _mean([c.get("giros_busqueda") for c in cycles]),
        "propuestas": dict(proposals),
        "pulsos_por_patron": dict(pulses),
        "motivos_de_aborto": dict(aborts.most_common(10)),
    }


def suggestions(m) -> list:
    """Sugerencias de ajuste en texto (la operadora decide; nunca se escriben)."""
    out = []
    n = m.get("ciclos", 0)
    if not n:
        return ["Sin ciclos registrados todavía: haga un primer ciclo en «Paso a paso»."]
    verifications = sum((m.get("verificaciones") or {}).values())
    corrections = m.get("correcciones_verificacion", 0)
    if verifications and corrections / verifications >= 0.3:
        out.append(f"La operadora corrigió {corrections} de {verifications} verificaciones de "
                   "agarre: revisar comportamiento.verify_size_ratio_tol / verify_ex_tol / "
                   "verify_near_ratio y mantener calibrated=false hasta medirlos.")
    v = m.get("verificaciones") or {}
    if v.get("no_sujeta_lejos", 0) > max(1, v.get("sujeta", 0)):
        out.append("Predomina «no sujeta, lejos»: la pieza queda fuera del alcance al cerrar; "
                   "revisar grip.size_norm_grip y grip_roi con el montaje definitivo.")
    discards = m.get("descartes_por_motivo") or {}
    if discards.get("reconocimiento_agotado", 0) >= max(2, n // 2):
        out.append("Muchos descartes por reconocimiento: revisar iluminación y fondo, o ampliar "
                   "el dataset; recognition_pulse_ms acerca más por intento.")
    results = m.get("por_resultado") or {}
    if results.get("estacion_no_encontrada"):
        out.append("Hubo ciclos sin estación visible: comprobar que el ArUco de cada forma se ve "
                   "desde el área y revisar heuristic.marker_size_norm_far.")
    aborts = " ".join(str(k) for k in (m.get("motivos_de_aborto") or {}))
    if "presupuesto" in aborts or "pulsos" in aborts:
        out.append("Abortos por presupuesto de etapa: si el área lo justifica, subir "
                   "limits.max_pulses_per_stage / max_ms_per_stage en autonomy.local.json "
                   "(decisión de la operadora; global_max_ms no se toca).")
    if "tiempo" in aborts or "timeout" in aborts:
        out.append("Abortos por tiempo: en «Paso a paso» conviene subir limits.cycle_timeout_s.")
    proposals = m.get("propuestas") or {}
    if proposals.get("propuesta_caducada", 0) >= max(3, n):
        out.append("Muchas propuestas caducadas: subir limits.approval_ttl_s (máx. 60 s).")
    if "sin_retroalimentacion" in aborts or "video" in aborts:
        out.append("Abortos por imagen: medir latencia de cámara y settle "
                   "(visual_feedback.camera_latency_ms / settle_ms).")
    return out or ["Sin ajustes sugeridos con los datos actuales."]
