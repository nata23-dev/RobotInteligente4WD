"""Gestión de sesiones de calibración y manifiesto en ``evidencias/fase19_calibracion/`` (M19)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tools.asistente_calibracion.video import sanitizar_url

ROOT = Path(__file__).resolve().parents[2]
# M24c: las evidencias viven en 05_Evidencias, en la raíz del repositorio (dos niveles arriba).
DEFAULT_BASE_DIR = ROOT.parents[1] / "05_Evidencias" / "fase19_calibracion"


def crear_directorio_sesion(
    base_dir: Path | str | None = None,
    ahora: datetime | None = None,
) -> Path:
    """Crea ``sesion_AAAAMMDD_HHMM`` (con sufijo si ya existe en el mismo minuto)."""
    base = Path(base_dir) if base_dir is not None else DEFAULT_BASE_DIR
    base.mkdir(parents=True, exist_ok=True)
    ts = (ahora or datetime.now()).strftime("%Y%m%d_%H%M")
    candidato = base / f"sesion_{ts}"
    if not candidato.exists():
        candidato.mkdir(parents=True, exist_ok=False)
        return candidato
    for idx in range(1, 100):
        alt = base / f"sesion_{ts}_{idx:02d}"
        if not alt.exists():
            alt.mkdir(parents=True, exist_ok=False)
            return alt
    raise OSError(f"No se pudo crear directorio único de sesión en {base}")


class SesionCalibracion:
    """Administra capturas, propuestas y ``manifiesto.json`` de una sesión.

    Nunca guarda credenciales ni secretos. Las capturas son nuevas y no forman
    parte del dataset de entrenamiento.
    """

    def __init__(
        self,
        base_dir: Path | str | None = None,
        *,
        camera_url: str | None = None,
        simulacion: bool = False,
        ahora: datetime | None = None,
    ):
        self.directorio = crear_directorio_sesion(base_dir=base_dir, ahora=ahora)
        self.manifiesto_path = self.directorio / "manifiesto.json"
        self.datos: dict[str, Any] = {
            "version": 1,
            "creado_en": (ahora or datetime.now()).isoformat(timespec="seconds"),
            "no_es_dataset": True,
            "origen_video": "simulacion_sintetica" if simulacion else sanitizar_url(camera_url),
            "simulacion": bool(simulacion),
            "archivos": [],
            "propuestas": {},
            "notas": [],
        }
        self.guardar_manifiesto()

    def guardar_imagen(self, nombre_relativo: str, frame_bgr: np.ndarray) -> Path:
        destino = self.directorio / nombre_relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destino), frame_bgr)
        rel = destino.relative_to(self.directorio).as_posix()
        if rel not in self.datos["archivos"]:
            self.datos["archivos"].append(rel)
        self.guardar_manifiesto()
        return destino

    def guardar_json(self, nombre_relativo: str, contenido: Any) -> Path:
        destino = self.directorio / nombre_relativo
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(
            json.dumps(contenido, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        rel = destino.relative_to(self.directorio).as_posix()
        if rel not in self.datos["archivos"]:
            self.datos["archivos"].append(rel)
        self.guardar_manifiesto()
        return destino

    def registrar_propuesta(self, clave: str, propuesta: dict[str, Any]) -> None:
        self.datos["propuestas"][clave] = propuesta
        self.guardar_manifiesto()

    def agregar_nota(self, nota: str) -> None:
        self.datos["notas"].append(str(nota))
        self.guardar_manifiesto()

    def guardar_manifiesto(self) -> None:
        tmp = self.manifiesto_path.with_name(self.manifiesto_path.name + ".tmp")
        try:
            tmp.write_text(
                json.dumps(self.datos, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self.manifiesto_path)
        finally:
            if tmp.exists():
                tmp.unlink()
