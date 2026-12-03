"""Vigilancia de memoria y límite de hilos para el entrenamiento (M2d).

Biblioteca estándar; OpenCV y TensorFlow solo se importan dentro de ``limit_threads``.

El equipo del usuario tiene ~1 GB libre y la aplicación abierta a la vez; un
entrenamiento anterior lo dejó sin memoria. Reglas de esta corrida:

* Antes de cada ejecución pesada se comprueba la memoria libre del sistema
  (``check_before``); por debajo de ``MIN_FREE_MB`` se aborta sin empezar.
* Durante el entrenamiento, ``guard`` (llamado cada época) aborta limpiamente
  si la memoria privada del proceso supera ``MAX_PROCESS_MB`` (2 GB): los
  pliegues terminados ya están guardados y repetir el comando reanuda.

En sistemas sin estas API (no Windows) las lecturas devuelven ``None`` y no se
bloquea nada (se informa).
"""

from __future__ import annotations

import ctypes
import os
import sys

MAX_PROCESS_MB = 2048
MIN_FREE_MB = 350


class MemoryLimit(RuntimeError):
    """Límite de memoria alcanzado: se detiene la corrida (reanudable)."""


def free_mb() -> float | None:
    """Memoria física libre del sistema en MB (``None`` si no se puede leer)."""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
        except (ValueError, OSError, AttributeError):
            return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPhys / 2**20


def process_mb() -> float | None:
    """Memoria privada (commit) de este proceso en MB (``None`` si no se puede leer)."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    try:
        kernel32 = ctypes.windll.kernel32
        # Tipos explícitos: en 64 bits el pseudo-identificador del proceso es un puntero.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        query = kernel32.K32GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        query.restype = ctypes.c_int
        ok = query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    except (AttributeError, OSError):
        return None
    return counters.PrivateUsage / 2**20 if ok else None


def check_before(what: str, log=print, min_free_mb=MIN_FREE_MB) -> dict:
    """Comprueba la memoria libre ANTES de una ejecución pesada."""
    free = free_mb()
    info = {"antes_de": what, "libre_mb": None if free is None else round(free),
            "proceso_mb": None if process_mb() is None else round(process_mb())}
    log(f"memoria antes de {what}: libre {info['libre_mb']} MB · proceso {info['proceso_mb']} MB")
    if free is not None and free < min_free_mb:
        raise MemoryLimit(f"Solo {free:.0f} MB libres (< {min_free_mb}) antes de {what}: "
                          "cierra programas y repite el MISMO comando (se reanuda).")
    return info


def limit_threads(n: int = 3) -> dict:
    """Limita los hilos de TensorFlow (intra e inter), OpenMP y OpenCV a ``n``.

    M2d fase 2: la operadora usa la aplicación y la cámara en paralelo. Debe
    llamarse ANTES de que TensorFlow ejecute cualquier operación (si TensorFlow
    ya se inicializó, se informa y no se fuerza). Sin TensorFlow (entorno de la
    aplicación) solo fija variables de entorno y OpenCV.
    """
    if type(n) is not int or n < 1:
        raise ValueError("limit_threads: entero ≥ 1")
    for key in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = str(n)
    info = {"solicitados": n, "tensorflow": None}
    try:
        import cv2

        cv2.setNumThreads(n)
        info["opencv"] = cv2.getNumThreads()
    except ImportError:
        info["opencv"] = None
    import importlib.util

    if importlib.util.find_spec("tensorflow") is None:
        return info
    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(n)
        tf.config.threading.set_inter_op_parallelism_threads(n)
    except RuntimeError as exc:  # TensorFlow ya inicializado: no se puede cambiar
        info["aviso"] = f"TensorFlow ya inicializado: {exc}"
    info["tensorflow"] = {"intra": tf.config.threading.get_intra_op_parallelism_threads(),
                          "inter": tf.config.threading.get_inter_op_parallelism_threads()}
    return info


def guard(max_process_mb=MAX_PROCESS_MB):
    """Función para llamar cada época: ``MemoryLimit`` si el proceso supera el límite."""
    def check():
        used = process_mb()
        if used is not None and used > max_process_mb:
            raise MemoryLimit(f"El proceso usa {used:.0f} MB (> {max_process_mb}): corrida "
                              "detenida; repite el MISMO comando para reanudar.")
    return check
