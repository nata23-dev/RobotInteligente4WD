"""Reloj ArUco (DICT_4X4_50) para medir latencia de cámara sin mover el robot (M19).

Muestra un marcador ArUco cuyo ID cambia a ritmo conocido
``ID = floor(t_ms / periodo_ms) % 50``. Al decodificar los cuadros recibidos por
la cámara del robot se estima la latencia sin enviar ninguna orden al robot.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from tools.asistente_calibracion.calculos import (
    DEFAULT_MODULO_ARUCO,
    DEFAULT_PERIODO_ARUCO_MS,
    id_reloj_aruco,
)


def _diccionario_4x4_50():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def generar_marcador_aruco(
    marker_id: int,
    *,
    size_px: int = 360,
    borde_px: int = 40,
) -> np.ndarray:
    """Genera una imagen BGR nítida con borde blanco del marcador ArUco ``marker_id``."""
    if not 0 <= int(marker_id) < DEFAULT_MODULO_ARUCO:
        raise ValueError(f"marker_id fuera de rango 0..{DEFAULT_MODULO_ARUCO - 1}: {marker_id}")
    dic = _diccionario_4x4_50()
    gris = cv2.aruco.generateImageMarker(dic, int(marker_id), int(size_px))
    con_borde = cv2.copyMakeBorder(
        gris,
        borde_px,
        borde_px,
        borde_px,
        borde_px,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return cv2.cvtColor(con_borde, cv2.COLOR_GRAY2BGR)


def detectar_marcador_aruco(frame_bgr: np.ndarray) -> int | None:
    """Detecta el marcador ``DICT_4X4_50`` más grande en ``frame_bgr`` y devuelve su ID."""
    if frame_bgr is None or frame_bgr.ndim < 2:
        return None
    gris = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    dic = _diccionario_4x4_50()
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dic, params)
    corners, ids, _ = detector.detectMarkers(gris)
    if ids is None or len(ids) == 0:
        return None
    # Elegir el marcador de mayor área si hubiera más de uno
    mejor_idx = 0
    mejor_area = -1.0
    for idx, c in enumerate(corners):
        area = float(cv2.contourArea(c.reshape(-1, 2).astype(np.float32)))
        if area > mejor_area:
            mejor_area = area
            mejor_idx = idx
    return int(ids[mejor_idx][0])


class VentanaRelojAruco:
    """Ventana Tkinter sencilla que muestra el reloj ArUco ``DICT_4X4_50``."""

    def __init__(
        self,
        parent: Any = None,
        *,
        periodo_ms: float = DEFAULT_PERIODO_ARUCO_MS,
        modulo: int = DEFAULT_MODULO_ARUCO,
        size_px: int = 320,
    ):
        import tkinter as tk

        self.periodo_ms = float(periodo_ms)
        self.modulo = int(modulo)
        self.size_px = int(size_px)
        self.t_inicio_ms = time.monotonic() * 1000.0
        self.historial: list[dict[str, Any]] = []
        self._activo = True
        self._photo = None
        self._ultimo_id: int | None = None

        self._propia_raiz = parent is None
        self.win = tk.Tk() if parent is None else tk.Toplevel(parent)
        self.win.title("Reloj ArUco — Latencia de cámara (sin mover el robot)")
        self.win.configure(bg="white")
        self._lbl_titulo = tk.Label(
            self.win,
            text="Apunte la cámara del robot hacia este marcador.\nEl robot NO se moverá.",
            bg="white",
            fg="#111111",
            font=("Segoe UI", 11),
            pady=8,
        )
        self._lbl_titulo.pack()
        self._lbl_img = tk.Label(self.win, bg="white")
        self._lbl_img.pack(padx=16, pady=8)
        self._lbl_id = tk.Label(
            self.win,
            text="ID: --",
            bg="white",
            fg="#333333",
            font=("Consolas", 12, "bold"),
            pady=6,
        )
        self._lbl_id.pack()
        self.win.protocol("WM_DELETE_WINDOW", self.cerrar)
        self._actualizar()

    def _actualizar(self) -> None:
        if not self._activo:
            return
        import tkinter as tk

        ahora_ms = time.monotonic() * 1000.0
        mid = id_reloj_aruco(ahora_ms - self.t_inicio_ms, self.periodo_ms, self.modulo)
        if mid != self._ultimo_id:
            self._ultimo_id = mid
            self.historial.append({"marker_id": mid, "t_despliegue_ms": ahora_ms})
            bgr = generar_marcador_aruco(mid, size_px=self.size_px, borde_px=24)
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                self._photo = tk.PhotoImage(data=buf.tobytes())
                self._lbl_img.configure(image=self._photo)
            self._lbl_id.configure(text=f"ID actual: {mid:02d}  (cambio cada {int(self.periodo_ms)} ms)")
        self.win.after(max(15, int(self.periodo_ms // 4)), self._actualizar)

    def cerrar(self) -> None:
        self._activo = False
        try:
            self.win.destroy()
        except Exception:
            pass


def medir_marcador_aruco(frame_bgr: np.ndarray) -> dict | None:
    """Marcador ``DICT_4X4_50`` más grande con su tamaño aparente, calculado igual
    que la aplicación (``ai/perception.py``: lado = perímetro/4;
    ``ai/percept.py``: ``size_norm = lado / sqrt(W·H)``). ``None`` si no hay."""
    if frame_bgr is None or frame_bgr.ndim < 2:
        return None
    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    h_img, w_img = gris.shape[:2]
    detector = cv2.aruco.ArucoDetector(_diccionario_4x4_50(), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gris)
    if ids is None or len(ids) == 0:
        return None
    mejor = max(range(len(corners)), key=lambda i: float(
        cv2.contourArea(corners[i].reshape(-1, 2).astype(np.float32))))
    pts = corners[mejor].reshape(-1, 2).astype(np.float32)
    lado = float(cv2.arcLength(pts, True) / 4.0)
    x, y, w, h = cv2.boundingRect(pts)
    cx_norm = float(pts[:, 0].mean()) / float(w_img)
    return {
        "id": int(ids[mejor][0]),
        "W": int(w_img),
        "H": int(h_img),
        "bbox": [int(x), int(y), int(w), int(h)],
        "lado_px": round(lado, 3),
        "cx_norm": round(cx_norm, 6),
        "size_norm": round(min(1.5, lado / float(np.sqrt(w_img * h_img))), 6),
        "crop_px": int(round(lado)),
    }
