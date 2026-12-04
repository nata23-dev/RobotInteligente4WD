"""Núcleo lógico del anotador de cajas: coordenadas, orientación y guardado atómico.

Diseñado sin dependencia de Tkinter para permitir pruebas automatizadas rápidas y
deterministas sin entorno gráfico.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import cv2
import numpy as np

from ai.transforms import normalize as normalize_bgr
from tools.anotador_cajas import SCHEMA_VERSION, TOOL_VERSION

VALID_STATES = ("caja", "sin_figura", "dudosa")
MIN_BOX_NORM = 0.005


@dataclass(frozen=True)
class Viewport:
    """Transformación afín entre la imagen orientada (px) y el lienzo (px)."""

    img_w: int
    img_h: int
    canvas_w: int
    canvas_h: int
    scale: float
    offset_x: float
    offset_y: float

    @classmethod
    def fit(cls, img_w: int, img_h: int, canvas_w: int, canvas_h: int, pad: int = 12) -> "Viewport":
        cw = max(1, int(canvas_w) - 2 * pad)
        ch = max(1, int(canvas_h) - 2 * pad)
        iw = max(1, int(img_w))
        ih = max(1, int(img_h))
        scale = min(cw / iw, ch / ih)
        disp_w = iw * scale
        disp_h = ih * scale
        offset_x = (max(1, int(canvas_w)) - disp_w) / 2.0
        offset_y = (max(1, int(canvas_h)) - disp_h) / 2.0
        return cls(iw, ih, max(1, int(canvas_w)), max(1, int(canvas_h)), scale, offset_x, offset_y)

    def norm_to_canvas(self, box_norm: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Convierte ``(x, y, w, h)`` normalizado a ``(x0, y0, x1, y1)`` en el lienzo."""
        x, y, w, h = clamp_box_norm(box_norm)
        x0 = self.offset_x + x * self.img_w * self.scale
        y0 = self.offset_y + y * self.img_h * self.scale
        x1 = self.offset_x + (x + w) * self.img_w * self.scale
        y1 = self.offset_y + (y + h) * self.img_h * self.scale
        return (x0, y0, x1, y1)

    def canvas_to_norm_point(self, cx: float, cy: float) -> tuple[float, float]:
        """Convierte un punto del lienzo a coordenadas normalizadas ``[0, 1]``."""
        nx = (cx - self.offset_x) / (self.img_w * self.scale)
        ny = (cy - self.offset_y) / (self.img_h * self.scale)
        return (min(1.0, max(0.0, nx)), min(1.0, max(0.0, ny)))

    def canvas_rect_to_norm(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> tuple[float, float, float, float] | None:
        """Convierte un rectángulo arrastrado en el lienzo a ``(x, y, w, h)`` normalizado."""
        nx0, ny0 = self.canvas_to_norm_point(x0, y0)
        nx1, ny1 = self.canvas_to_norm_point(x1, y1)
        left, right = min(nx0, nx1), max(nx0, nx1)
        top, bottom = min(ny0, ny1), max(ny0, ny1)
        w = right - left
        h = bottom - top
        if w < MIN_BOX_NORM or h < MIN_BOX_NORM:
            return None
        return clamp_box_norm((left, top, w, h))


def clamp_box_norm(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Asegura que ``(x, y, w, h)`` quede dentro de ``[0, 1]`` con ancho y alto válidos."""
    x, y, w, h = (float(v) for v in box)
    x0 = min(1.0, max(0.0, x))
    y0 = min(1.0, max(0.0, y))
    x1 = min(1.0, max(x0, x + w))
    y1 = min(1.0, max(y0, y + h))
    return (round(x0, 6), round(y0, 6), round(x1 - x0, 6), round(y1 - y0, 6))


def box_norm_to_pixels(
    box_norm: tuple[float, float, float, float], img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    """Convierte ``(x, y, w, h)`` normalizado a píxeles enteros ``(x, y, w, h)``."""
    x, y, w, h = clamp_box_norm(box_norm)
    px = int(round(x * img_w))
    py = int(round(y * img_h))
    pw = max(1, int(round(w * img_w)))
    ph = max(1, int(round(h * img_h)))
    pw = min(pw, max(1, img_w - px))
    ph = min(ph, max(1, img_h - py))
    return (px, py, pw, ph)


def pixels_to_box_norm(
    box_px: tuple[float, float, float, float], img_w: int, img_h: int
) -> tuple[float, float, float, float]:
    """Convierte ``(x, y, w, h)`` en píxeles a coordenadas normalizadas ``[0, 1]``."""
    x, y, w, h = box_px
    iw = max(1, float(img_w))
    ih = max(1, float(img_h))
    return clamp_box_norm((x / iw, y / ih, w / iw, h / ih))


def move_box_norm(
    box_norm: tuple[float, float, float, float], dx_norm: float, dy_norm: float
) -> tuple[float, float, float, float]:
    """Desplaza una caja manteniendo su tamaño dentro de ``[0, 1]``."""
    x, y, w, h = clamp_box_norm(box_norm)
    nx = min(1.0 - w, max(0.0, x + dx_norm))
    ny = min(1.0 - h, max(0.0, y + dy_norm))
    return (round(nx, 6), round(ny, 6), w, h)


def resize_box_norm(
    box_norm: tuple[float, float, float, float],
    handle: str,
    nx: float,
    ny: float,
) -> tuple[float, float, float, float]:
    """Redimensiona una caja arrastrando uno de los 8 tiradores (nw, n, ne, e, se, s, sw, w)."""
    x, y, w, h = clamp_box_norm(box_norm)
    left, top, right, bottom = x, y, x + w, y + h
    nx = min(1.0, max(0.0, nx))
    ny = min(1.0, max(0.0, ny))

    if "w" in handle:
        left = min(nx, right - MIN_BOX_NORM)
    if "e" in handle:
        right = max(nx, left + MIN_BOX_NORM)
    if "n" in handle:
        top = min(ny, bottom - MIN_BOX_NORM)
    if "s" in handle:
        bottom = max(ny, top + MIN_BOX_NORM)
    return clamp_box_norm((left, top, right - left, bottom - top))


def load_oriented_bgr(image_path: Path, transform: dict | None) -> np.ndarray:
    """Lee una imagen en modo solo lectura y aplica la misma orientación que la CNN."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"No se pudo leer la imagen: {image_path}")
    cfg = {
        "rotation": int((transform or {}).get("rotation", 0)),
        "flip_horizontal": bool((transform or {}).get("flip_horizontal", False)),
        "flip_vertical": bool((transform or {}).get("flip_vertical", False)),
    }
    return normalize_bgr(bgr, cfg)


def ensure_outside_dataset(output_path: Path, dataset_root: Path | None) -> None:
    """Impide escribir anotaciones dentro del dataset o de su carpeta metadata."""
    out_resolved = Path(output_path).resolve()
    parts_lower = [p.lower() for p in out_resolved.parts]
    if dataset_root is not None:
        ds_resolved = Path(dataset_root).resolve()
        try:
            out_resolved.relative_to(ds_resolved)
            raise ValueError(
                f"Prohibido escribir dentro del dataset de solo lectura: {output_path}"
            )
        except ValueError as exc:
            if "Prohibido escribir" in str(exc):
                raise
    for forbidden in ("dataset", "metadata"):
        if forbidden in parts_lower:
            # Permitir solo si está bajo evidencias/fase18_anotaciones o fuera de dataset/metadata
            idx = parts_lower.index(forbidden)
            if idx < len(parts_lower) - 1:
                raise ValueError(
                    f"La ruta de salida no debe apuntar dentro de '{forbidden}/': {output_path}"
                )


class AnnotationStore:
    """Almacén JSONL atómico y tolerante a cierres bruscos para anotaciones de cajas."""

    def __init__(self, path: Path, dataset_root: Path | None = None):
        self.path = Path(path)
        self.dataset_root = Path(dataset_root) if dataset_root is not None else None
        ensure_outside_dataset(self.path, self.dataset_root)
        self.records: dict[str, dict] = {}
        self.corrupt_lines: int = 0
        self.load()

    def load(self) -> None:
        """Carga anotaciones previas tolerando líneas truncadas o corruptas al final."""
        self.records.clear()
        self.corrupt_lines = 0
        if not self.path.is_file():
            return
        raw = self.path.read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                self.corrupt_lines += 1
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str):
                self.corrupt_lines += 1
                continue
            if obj.get("estado") not in VALID_STATES:
                self.corrupt_lines += 1
                continue
            self.records[obj["id"]] = obj

    def get(self, item_id: str) -> dict | None:
        return self.records.get(item_id)

    def put(
        self,
        item: dict,
        *,
        estado: str,
        caja_norm: tuple[float, float, float, float] | None,
        imagen_orientada_px: tuple[int, int],
        save_now: bool = True,
    ) -> dict:
        if estado not in VALID_STATES:
            raise ValueError(f"Estado inválido: {estado!r}")
        if estado == "caja":
            if caja_norm is None:
                raise ValueError("El estado 'caja' requiere una caja normalizada.")
            caja_clean = list(clamp_box_norm(caja_norm))
        else:
            caja_clean = None
        record = {
            "schema_version": SCHEMA_VERSION,
            "tool_version": TOOL_VERSION,
            "id": item["id"],
            "original": item["original"],
            "original_sha256": item["original_sha256"],
            "session": item["session"],
            "es_prueba_externa": bool(item.get("es_prueba_externa", False)),
            "estado": estado,
            "caja_norm": caja_clean,
            "imagen_orientada_px": [int(imagen_orientada_px[0]), int(imagen_orientada_px[1])],
            "transform": dict(item.get("transform") or {}),
            "fecha_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.records[item["id"]] = record
        if save_now:
            self.save()
        return record

    def delete(self, item_id: str, save_now: bool = True) -> bool:
        existed = item_id in self.records
        self.records.pop(item_id, None)
        if existed and save_now:
            self.save()
        return existed

    def save(self) -> None:
        """Escritura atómica (archivo temporal + flush + fsync + os.replace)."""
        ensure_outside_dataset(self.path, self.dataset_root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp.{os.getpid()}")
        ordered = [self.records[k] for k in sorted(self.records.keys())]
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for rec in ordered:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def first_pending_index(self, items: list[dict]) -> int:
        """Devuelve el índice de la primera foto aún no anotada (para reanudar)."""
        for idx, item in enumerate(items):
            if item["id"] not in self.records:
                return idx
        return 0

    def count_annotated(self, items: list[dict]) -> int:
        ids = {item["id"] for item in items}
        return sum(1 for k in self.records if k in ids)
