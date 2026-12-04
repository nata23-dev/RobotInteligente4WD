"""Grabación pasiva de cuadros y análisis de asentamiento (settle_ms, M19 — §2.3).

Regla de seguridad inviolable:
* La sesión de movimiento pertenece EXCLUSIVAMENTE a la aplicación principal
  (armado, heartbeat, STOP). Este módulo **nunca** abre sesión ni envía
  órdenes de movimiento al robot.
* Solo graba fotogramas con marcas de tiempo mientras la operadora ejecuta
  pulsos cortos (<= 100 ms, primero ruedas en el aire, luego suelo) desde la
  aplicación principal, y analiza esa grabación con ``calculos.calcular_asentamiento``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import random
from typing import Any, Callable

from tools.asistente_calibracion.calculos import (
    DEFAULT_MIN_PULSOS_ASENTAMIENTO,
    DEFAULT_PERCENTIL_ASENTAMIENTO,
    ErrorCalibracion,
    PropuestaAsentamiento,
    calcular_asentamiento,
)
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import (
    DetectorFn,
    FuenteVideo,
    detectar_figura_roja,
)

MAX_PULSO_SEGURO_MS = 100
InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


class GrabadorAsentamiento:
    """Graba únicamente cuadros con marcas de tiempo tras cada pulso manual."""

    def __init__(
        self,
        fuente: FuenteVideo,
        *,
        detector: DetectorFn = detectar_figura_roja,
    ):
        self._fuente = fuente
        self._detector = detector
        self.pulsos: list[dict[str, Any]] = []

    def grabar_ventana_pulso(
        self,
        *,
        pulso_id: int,
        duracion_pulso_ms: int,
        n_cuadros: int = 35,
        t_fin_pulso_ms: float | None = None,
        superficie: str = "suelo",
    ) -> dict[str, Any]:
        """Graba ``n_cuadros`` consecutivos tras un pulso ejecutado en la aplicación principal."""
        if duracion_pulso_ms <= 0 or duracion_pulso_ms > MAX_PULSO_SEGURO_MS:
            raise ErrorCalibracion(
                f"duracion_pulso_ms debe estar en 1..{MAX_PULSO_SEGURO_MS} ms "
                f"(recibido: {duracion_pulso_ms})"
            )
        cuadros: list[dict[str, Any]] = []
        t_ref = t_fin_pulso_ms
        for _ in range(n_cuadros):
            cuadro = self._fuente.leer()
            if cuadro is None:
                continue
            if t_ref is None:
                t_ref = cuadro.t_recepcion_ms
            det = self._detector(cuadro.frame_bgr)
            if det is None:
                continue
            cuadros.append(
                {
                    "t_ms": round(cuadro.t_recepcion_ms, 2),
                    "frame_id": cuadro.frame_id,
                    "ex": det["ex"],
                    "size_norm": det["size_norm"],
                }
            )
        registro = {
            "pulso_id": int(pulso_id),
            "duracion_ms": int(duracion_pulso_ms),
            "superficie": str(superficie),
            "t_fin_pulso_ms": round(float(t_ref or 0.0), 2),
            "cuadros": cuadros,
        }
        self.pulsos.append(registro)
        return registro

    def documento(self) -> dict[str, Any]:
        return {
            "version": 1,
            "procedimiento": "grabacion_solo_video_sin_ordenes",
            "max_pulso_seguro_ms": MAX_PULSO_SEGURO_MS,
            "pulsos": list(self.pulsos),
        }

    def exportar(self, destino: Path | str) -> Path:
        path = Path(destino)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.documento(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path


def generar_grabacion_sintetica_asentamiento(
    *,
    tiempos_asentamiento_ms: Sequence[float],
    rest_epsilon: float = 0.01,
    camera_latency_ms: float = 100.0,
    paso_cuadro_ms: float = 20.0,
    duracion_pulso_ms: int = 80,
    ruido_reposo: float = 0.0015,
    semilla: int = 42,
) -> dict[str, Any]:
    """Genera una grabación sintética realista para pruebas sin hardware."""
    rng = random.Random(semilla)
    pulsos: list[dict[str, Any]] = []
    t_base = 1000.0
    fid = 1
    for idx, t_settle in enumerate(tiempos_asentamiento_ms, start=1):
        t_fin = t_base + (idx - 1) * 3000.0
        t_quieto = t_fin + camera_latency_ms + float(t_settle)
        cuadros: list[dict[str, Any]] = []
        ex = 0.35
        size_norm = 0.22
        total_pasos = int((camera_latency_ms + float(t_settle) + 400.0) / paso_cuadro_ms) + 6
        for s in range(total_pasos):
            t_ms = t_fin + s * paso_cuadro_ms
            if t_ms <= t_quieto:
                ex -= max(rest_epsilon * 2.5, 0.025)
                size_norm = min(1.0, size_norm + 0.002)
            else:
                ex += rng.uniform(-ruido_reposo, ruido_reposo)
                size_norm += rng.uniform(-ruido_reposo * 0.5, ruido_reposo * 0.5)
            cuadros.append(
                {
                    "t_ms": round(t_ms, 2),
                    "frame_id": fid,
                    "ex": round(ex, 6),
                    "size_norm": round(max(0.05, size_norm), 6),
                }
            )
            fid += 1
        pulsos.append(
            {
                "pulso_id": idx,
                "duracion_ms": duracion_pulso_ms,
                "superficie": "sintetica",
                "t_fin_pulso_ms": round(t_fin, 2),
                "cuadros": cuadros,
            }
        )
    return {
        "version": 1,
        "procedimiento": "grabacion_sintetica_asentamiento",
        "max_pulso_seguro_ms": MAX_PULSO_SEGURO_MS,
        "camera_latency_ms_sintetica": camera_latency_ms,
        "rest_epsilon_sintetico": rest_epsilon,
        "pulsos": pulsos,
    }


def analizar_grabacion_asentamiento(
    fuente_datos: Path | str | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    rest_epsilon: float,
    camera_latency_ms: float = 0.0,
    min_pulsos: int = DEFAULT_MIN_PULSOS_ASENTAMIENTO,
    percentil_objetivo: float = DEFAULT_PERCENTIL_ASENTAMIENTO,
) -> PropuestaAsentamiento:
    """Carga una grabación JSON (o estructura en memoria) y calcula ``settle_ms``."""
    if isinstance(fuente_datos, (Path, str)):
        path = Path(fuente_datos)
        if not path.exists():
            raise ErrorCalibracion(f"No existe el archivo de grabación: {path}")
        try:
            datos = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ErrorCalibracion(f"Grabación JSON inválida: {exc.msg}") from None
    else:
        datos = fuente_datos

    if isinstance(datos, Mapping):
        pulsos = datos.get("pulsos")
    else:
        pulsos = datos
    if not isinstance(pulsos, Sequence) or isinstance(pulsos, (str, bytes)):
        raise ErrorCalibracion("La grabación debe contener una lista 'pulsos'")

    return calcular_asentamiento(
        pulsos,
        rest_epsilon=rest_epsilon,
        camera_latency_ms=camera_latency_ms,
        min_pulsos=min_pulsos,
        percentil_objetivo=percentil_objetivo,
    )


def flujo_asentamiento_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_pulsos: int = DEFAULT_MIN_PULSOS_ASENTAMIENTO,
) -> dict[str, Any]:
    """Flujo CLI seguro para grabar pasivamente o analizar una grabación de asentamiento."""
    output_fn("")
    output_fn("=== Asentamiento (settle_ms) — Procedimiento seguro ===")
    output_fn("AVISO: Este asistente NUNCA arma ni mueve el robot.")
    output_fn("Si vas a grabar en vivo: arma desde la aplicación principal, prueba primero")
    output_fn("con ruedas en el aire y luego en el suelo, usando pulsos <= 100 ms y STOP a mano.")

    propuestas = sesion.datos.get("propuestas", {})
    eps_default = (
        propuestas.get("reposo_visual", {}).get("rest_epsilon")
        if isinstance(propuestas, dict)
        else None
    )
    lat_default = (
        propuestas.get("latencia_camara", {}).get("camera_latency_ms")
        if isinstance(propuestas, dict)
        else None
    )

    eps_txt = input_fn(
        f"rest_epsilon a usar [{eps_default if eps_default is not None else 'ej. 0.01'}]: "
    ).strip()
    if not eps_txt and eps_default is not None:
        rest_epsilon = float(eps_default)
    else:
        try:
            rest_epsilon = float(eps_txt)
        except ValueError as exc:
            raise ErrorCalibracion("rest_epsilon inválido") from exc

    lat_txt = input_fn(
        f"camera_latency_ms a descontar [{lat_default if lat_default is not None else 0}]: "
    ).strip()
    if not lat_txt:
        camera_latency_ms = float(lat_default or 0.0)
    else:
        try:
            camera_latency_ms = float(lat_txt)
        except ValueError as exc:
            raise ErrorCalibracion("camera_latency_ms inválido") from exc

    modo = input_fn("¿Analizar archivo existente (a) o grabar pasivamente ahora (g)? [a/g]: ").strip().lower()
    if modo == "g":
        grabador = GrabadorAsentamiento(fuente)
        for idx in range(1, min_pulsos + 1):
            resp = input_fn(
                f"Pulso [{idx}/{min_pulsos}]: ejecuta un pulso <= 100 ms en la aplicación y pulsa Enter "
                "justo al terminar (o 'c' para cancelar): "
            ).strip().lower()
            if resp in ("c", "cancelar", "q"):
                raise ErrorCalibracion("Grabación de asentamiento cancelada por la operadora.")
            grabador.grabar_ventana_pulso(pulso_id=idx, duracion_pulso_ms=80, n_cuadros=35)
        ruta_grab = sesion.directorio / "grabacion_asentamiento.json"
        grabador.exportar(ruta_grab)
        sesion.datos["archivos"].append("grabacion_asentamiento.json")
        sesion.guardar_manifiesto()
        fuente_datos: Any = ruta_grab
    else:
        ruta_txt = input_fn("Ruta del archivo JSON de grabación: ").strip()
        fuente_datos = Path(ruta_txt)

    prop = analizar_grabacion_asentamiento(
        fuente_datos,
        rest_epsilon=rest_epsilon,
        camera_latency_ms=camera_latency_ms,
        min_pulsos=min_pulsos,
    ).to_dict()
    sesion.registrar_propuesta("asentamiento", prop)
    output_fn("")
    output_fn("Propuesta de asentamiento calculada:")
    output_fn(
        f"  settle_ms = {prop['settle_ms']} ms "
        f"(mediana={prop['mediana_ms']} ms, P{prop['percentil_usado']:g}={prop['valor_percentil_ms']} ms, "
        f"pulsos asentados={prop['n_asentados']}/{prop['n_pulsos_total']})"
    )
    return prop
