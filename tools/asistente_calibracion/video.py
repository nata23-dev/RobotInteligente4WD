"""Lectura de video solo-observación y detección auxiliar para el asistente (M19).

Reglas de seguridad:
* Nunca lee ni imprime claves (``api_key``, credenciales en URL, tokens).
* Nunca abre sesión de movimiento ni envía órdenes al robot.
* Solo lee video por URL (``--camera-url`` o ``camera_url`` de
  ``config.local.json`` en solo lectura) o desde una fuente simulada para
  pruebas sin hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from tools.asistente_calibracion.calculos import id_reloj_aruco
from tools.asistente_calibracion.reloj_aruco import generar_marcador_aruco

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_LOCAL = ROOT / "config.local.json"


def sanitizar_url(url: str | None) -> str:
    """Devuelve la URL sin usuario, contraseña, query ni fragmento (sin secretos)."""
    if not url:
        return "(sin URL)"
    try:
        p = urlsplit(str(url).strip())
        if not p.scheme or not p.hostname:
            return "(URL no reconocida)"
        netloc = p.hostname
        if p.port is not None:
            netloc = f"{netloc}:{p.port}"
        return urlunsplit((p.scheme, netloc, p.path or "", "", ""))
    except ValueError:
        return "(URL inválida)"


def resolver_camera_url(
    cli_url: str | None = None,
    config_path: Path | str | None = None,
) -> str | None:
    """Obtiene ``camera_url`` desde CLI o ``config.local.json`` (solo lectura).

    Nunca accede ni expone ``api_key`` u otras claves privadas.
    """
    if cli_url is not None and str(cli_url).strip():
        return str(cli_url).strip()
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_LOCAL
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    val = data.get("camera_url")
    if isinstance(val, str) and val.strip():
        return val.strip()
    return None


@dataclass(frozen=True)
class CuadroVideo:
    frame_bgr: np.ndarray
    t_recepcion_ms: float
    frame_id: int


class FuenteVideo(Protocol):
    def leer(self) -> CuadroVideo | None: ...
    def cerrar(self) -> None: ...


class FuenteVideoURL:
    """Lector de video por URL HTTP/MJPEG vía OpenCV (solo lectura)."""

    def __init__(self, url: str):
        self._url = str(url)
        self._cap = cv2.VideoCapture(self._url)
        self._frame_id = 0

    @property
    def url_segura(self) -> str:
        return sanitizar_url(self._url)

    def leer(self) -> CuadroVideo | None:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        t_ms = time.monotonic() * 1000.0
        if not ok or frame is None:
            return None
        self._frame_id += 1
        return CuadroVideo(frame_bgr=frame, t_recepcion_ms=t_ms, frame_id=self._frame_id)

    def cerrar(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class FuenteVideoSimulada:
    """Fuente de video sintética para pruebas sin cámara real.

    Modos soportados:
    * ``"objeto_rojo"``: dibuja un rectángulo rojo centrado en ``cx_norm`` con
      área relativa ``size_norm**2`` y ruido pequeño reproducible.
    * ``"reloj_aruco"``: genera un marcador ``DICT_4X4_50`` correspondiente a
      ``t_actual - latencia_ms`` para probar el reloj ArUco de extremo a extremo.
    """

    def __init__(
        self,
        *,
        modo: str = "objeto_rojo",
        ancho: int = 320,
        alto: int = 240,
        cx_norm: float = 0.5,
        cy_norm: float = 0.58,
        size_norm: float = 0.30,
        ruido_px: float = 0.8,
        latencia_ms: float = 120.0,
        periodo_aruco_ms: float = 100.0,
        paso_tiempo_ms: float = 100.0,
        semilla: int = 42,
    ):
        self.modo = modo
        self.ancho = ancho
        self.alto = alto
        self.cx_norm = cx_norm
        self.cy_norm = cy_norm
        self.size_norm = size_norm
        self.ruido_px = ruido_px
        self.latencia_ms = latencia_ms
        self.periodo_aruco_ms = periodo_aruco_ms
        self.paso_tiempo_ms = paso_tiempo_ms
        self._rng = random.Random(semilla)
        self._frame_id = 0
        self._t_ms = 0.0

    def configurar_escena(
        self,
        *,
        modo: str | None = None,
        cx_norm: float | None = None,
        cy_norm: float | None = None,
        size_norm: float | None = None,
        latencia_ms: float | None = None,
    ) -> None:
        if modo is not None:
            self.modo = modo
        if cx_norm is not None:
            self.cx_norm = cx_norm
        if cy_norm is not None:
            self.cy_norm = cy_norm
        if size_norm is not None:
            self.size_norm = size_norm
        if latencia_ms is not None:
            self.latencia_ms = latencia_ms

    def leer(self) -> CuadroVideo:
        self._frame_id += 1
        self._t_ms += self.paso_tiempo_ms
        if self.modo == "reloj_aruco":
            jitter = self._rng.uniform(-4.0, 4.0)
            t_disp = max(0.0, self._t_ms - self.latencia_ms - jitter)
            mid = id_reloj_aruco(t_disp, periodo_ms=self.periodo_aruco_ms, modulo=50)
            img = generar_marcador_aruco(mid, size_px=180, borde_px=30)
            return CuadroVideo(frame_bgr=img, t_recepcion_ms=self._t_ms, frame_id=self._frame_id)

        # Modo objeto_rojo
        img = np.full((self.alto, self.ancho, 3), 235, dtype=np.uint8)
        area_objetivo = (self.size_norm ** 2) * (self.ancho * self.alto)
        lado = max(12, int(round(math.sqrt(area_objetivo))))
        jx = self._rng.uniform(-self.ruido_px, self.ruido_px)
        jy = self._rng.uniform(-self.ruido_px, self.ruido_px)
        js = self._rng.uniform(-self.ruido_px, self.ruido_px)
        w = max(10, min(self.ancho - 4, int(round(lado + js))))
        h = max(10, min(self.alto - 4, int(round(lado + js))))
        cx = int(round(self.cx_norm * self.ancho + jx))
        cy = int(round(self.cy_norm * self.alto + jy))
        x0 = max(1, min(self.ancho - w - 1, cx - w // 2))
        y0 = max(1, min(self.alto - h - 1, cy - h // 2))
        # Rojo vivo en BGR: (30, 30, 225)
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), (30, 30, 225), thickness=-1)
        return CuadroVideo(frame_bgr=img, t_recepcion_ms=self._t_ms, frame_id=self._frame_id)

    def cerrar(self) -> None:
        return None


def detectar_figura_roja(
    frame_bgr: np.ndarray,
    *,
    area_min_px: int = 80,
) -> dict[str, Any] | None:
    """Detecta la figura roja principal en un fotograma BGR.

    Devuelve ``cx_norm``, ``cy_norm``, ``ex`` (en ``[-1, 1]`` respecto al centro
    ``0.5``), ``size_norm = sqrt(area_ratio)``, ``area_ratio``, ``bbox``, ``W``,
    ``H`` y ``crop_px``. Devuelve ``None`` si no hay figura visible.
    """
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    if w_img <= 0 or h_img <= 0:
        return None
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 90, 70], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    mask2 = cv2.inRange(hsv, np.array([165, 90, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    mask = cv2.bitwise_or(mask1, mask2)
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    mayor = max(contornos, key=cv2.contourArea)
    area = float(cv2.contourArea(mayor))
    if area < area_min_px:
        return None
    x, y, w, h = cv2.boundingRect(mayor)
    cx_norm = (x + w / 2.0) / float(w_img)
    cy_norm = (y + h / 2.0) / float(h_img)
    area_ratio = area / float(w_img * h_img)
    size_norm = math.sqrt(max(area_ratio, 1e-12))
    ex = (cx_norm - 0.5) * 2.0
    return {
        "W": int(w_img),
        "H": int(h_img),
        "bbox": [int(x), int(y), int(w), int(h)],
        "cx_norm": round(cx_norm, 6),
        "cy_norm": round(cy_norm, 6),
        "ex": round(ex, 6),
        "area_ratio": round(area_ratio, 6),
        "size_norm": round(size_norm, 6),
        "crop_px": int(min(w, h)),
    }


DetectorFn = Callable[[np.ndarray], dict[str, Any] | None]
