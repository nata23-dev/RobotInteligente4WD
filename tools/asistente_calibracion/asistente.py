"""Asistente guiado de calibración física (CLI y Tkinter simple, M19).

Uso::

    python tools/asistente_calibracion/asistente.py [--modo cli|gui] [--camera-url URL] [--simulacion]

Reglas de seguridad:
* Nunca abre sesión de movimiento ni envía órdenes al robot.
* Agarre, latencia de cámara y reposo visual se ejecutan con el robot inmóvil.
* Asentamiento solo graba cuadros con marcas de tiempo mientras la operadora
  arma y envía pulsos cortos (<= 100 ms) desde la aplicación principal.
* Nunca imprime ni guarda claves privadas (``api_key`` ni credenciales en URL).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.asistente_calibracion.calculos import (
    DEFAULT_MIN_CAPTURAS_AGARRE,
    DEFAULT_MIN_CUADROS_LATENCIA,
    DEFAULT_MIN_PARES_REPOSO,
    DEFAULT_PERIODO_ARUCO_MS,
    ErrorCalibracion,
    DEFAULT_MIN_CAPTURAS_HFOV,
    DEFAULT_MIN_CAPTURAS_MARCADOR,
    GRASP_BASE_DEG,
    calcular_agarre,
    calcular_campo_vision,
    calcular_marcadores,
    calcular_latencia_aruco,
    calcular_reposo_visual,
)
from tools.asistente_calibracion.reloj_aruco import detectar_marcador_aruco, medir_marcador_aruco
from tools.asistente_calibracion.sesion import SesionCalibracion
from tools.asistente_calibracion.video import (
    DetectorFn,
    FuenteVideo,
    FuenteVideoSimulada,
    FuenteVideoURL,
    detectar_figura_roja,
    resolver_camera_url,
    sanitizar_url,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


class CalibracionCancelada(Exception):
    """La operadora canceló el paso actual."""


# ---------------------------------------------------------------------------
# Flujos guiados (reutilizables en CLI, GUI y pruebas)
# ---------------------------------------------------------------------------


def capturar_pasos_estaticos(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    etiqueta: str,
    instruccion: str,
    cantidad: int,
    input_fn: InputFn,
    output_fn: OutputFn,
    detector: DetectorFn = detectar_figura_roja,
    guardar_png: bool = True,
    base_deg: int | None = None,
) -> list[dict[str, Any]]:
    """Captura ``cantidad`` fotogramas estáticos uno por pantalla con progreso, reintento y cancelar."""
    capturas: list[dict[str, Any]] = []
    output_fn("")
    output_fn(f"=== {etiqueta} ===")
    output_fn(instruccion)
    output_fn("El robot NO se moverá. No muevas la figura durante cada captura.")

    while len(capturas) < cantidad:
        progreso = f"[{len(capturas) + 1}/{cantidad}]"
        resp = input_fn(
            f"{progreso} Pulsa Enter para Capturar, 'r' para Reintentar última, 'c' para Cancelar: "
        ).strip().lower()
        if resp in ("c", "cancelar", "q"):
            raise CalibracionCancelada(f"Cancelado durante '{etiqueta}'.")
        if resp in ("r", "reintentar"):
            if capturas:
                capturas.pop()
                output_fn("Última captura descartada. Vuelve a colocar la figura y captura de nuevo.")
            else:
                output_fn("Aún no hay capturas para descartar.")
            continue

        cuadro = fuente.leer()
        if cuadro is None:
            output_fn("No se recibió imagen de la cámara. Revisa la conexión y pulsa Enter para reintentar.")
            continue
        det = detector(cuadro.frame_bgr)
        if det is None:
            output_fn("No se detectó el objeto buscado (figura roja o marcador ArUco) en el cuadro. Ajusta la luz o la posición y reintenta.")
            continue

        registro = dict(det)
        registro["t_recepcion_ms"] = round(cuadro.t_recepcion_ms, 2)
        registro["frame_id"] = cuadro.frame_id
        if base_deg is not None:
            registro["base_deg"] = base_deg
        if guardar_png:
            nombre_png = f"{etiqueta.lower().replace(' ', '_')}_{len(capturas) + 1:02d}.png"
            sesion.guardar_imagen(nombre_png, cuadro.frame_bgr)
            registro["imagen"] = nombre_png
        capturas.append(registro)
        output_fn(
            f"  OK {progreso}: cx={registro['cx_norm']:.3f}, "
            f"size_norm={registro['size_norm']:.3f}, crop={registro['crop_px']} px"
        )

    return capturas


def flujo_agarre_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_AGARRE,
    detector: DetectorFn = detectar_figura_roja,
    guardar_png: bool = True,
    on_cambio_posicion: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Paso a paso para calibrar agarre (punta de garra + distancia lejana)."""
    if on_cambio_posicion is not None:
        on_cambio_posicion("agarre")
    capturas_agarre = capturar_pasos_estaticos(
        fuente,
        sesion,
        etiqueta="Agarre (punta de la garra)",
        instruccion=(
            f"1) Pon la figura roja en la punta de la garra (base en {GRASP_BASE_DEG}°).\n"
            "2) Retira la mano y no muevas nada."
        ),
        cantidad=min_capturas,
        input_fn=input_fn,
        output_fn=output_fn,
        detector=detector,
        guardar_png=guardar_png,
        base_deg=GRASP_BASE_DEG,
    )

    if on_cambio_posicion is not None:
        on_cambio_posicion("lejos")
    capturas_lejos = capturar_pasos_estaticos(
        fuente,
        sesion,
        etiqueta="Distancia lejana",
        instruccion=(
            "1) Coloca la figura roja lejos (donde debe empezar la aproximación fina).\n"
            "2) Asegúrate de que se vea completa en la cámara y no muevas nada."
        ),
        cantidad=min_capturas,
        input_fn=input_fn,
        output_fn=output_fn,
        detector=detector,
        guardar_png=guardar_png,
        base_deg=None,
    )

    sesion.guardar_json(
        "capturas_agarre.json",
        {"capturas_agarre": capturas_agarre, "capturas_lejos": capturas_lejos},
    )
    propuesta = calcular_agarre(
        capturas_agarre,
        capturas_lejos,
        min_capturas_por_posicion=min_capturas,
    ).to_dict()
    sesion.registrar_propuesta("agarre", propuesta)
    output_fn("")
    output_fn("Propuesta de agarre calculada:")
    output_fn(f"  x_target       = {propuesta['x_target']}")
    output_fn(f"  size_norm_grip = {propuesta['size_norm_grip']}")
    output_fn(f"  size_norm_far  = {propuesta['size_norm_far']}")
    output_fn(f"  min_crop_px    = {propuesta['min_crop_px']}")
    return propuesta


def pedir_numero(
    pregunta: str,
    lo: float,
    hi: float,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> float:
    """Pide un número en ``[lo, hi]`` (acepta coma decimal); 'c' cancela."""
    while True:
        resp = input_fn(f"{pregunta} [{lo:g}–{hi:g}] ('c' cancela): ").strip().lower()
        if resp in ("c", "cancelar", "q"):
            raise CalibracionCancelada(f"Cancelado en: {pregunta}")
        try:
            valor = float(resp.replace(",", "."))
        except ValueError:
            output_fn("Escribe un número (por ejemplo 7,5).")
            continue
        if lo <= valor <= hi:
            return valor
        output_fn(f"Fuera de rango: debe estar entre {lo:g} y {hi:g}.")


def flujo_campo_vision_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_HFOV,
    detector: DetectorFn = detectar_figura_roja,
    guardar_png: bool = True,
) -> dict[str, Any]:
    """M24b: ``camera_hfov_deg`` con un objeto rojo de ancho conocido a una
    distancia medida (modelo estenopeico). El robot NO se mueve."""
    output_fn("")
    output_fn("=== Campo de visión horizontal (camera_hfov_deg) ===")
    output_fn("Necesitas un objeto ROJO plano o la cara de un cubo, de ancho conocido, y una "
              "regla o cinta métrica.")
    ancho = pedir_numero("Ancho real del objeto, de lado a lado, en cm", 1.0, 100.0,
                         input_fn=input_fn, output_fn=output_fn)
    distancia = pedir_numero("Distancia desde la lente de la cámara hasta la cara del objeto, "
                             "en cm", 5.0, 500.0, input_fn=input_fn, output_fn=output_fn)
    capturas = capturar_pasos_estaticos(
        fuente,
        sesion,
        etiqueta="Campo de vision",
        instruccion=(
            f"1) Coloca el objeto a {distancia:g} cm, de frente a la cámara y en el CENTRO de "
            "la imagen.\n"
            "2) La cara medida debe quedar perpendicular a la cámara; no lo muevas."
        ),
        cantidad=min_capturas,
        input_fn=input_fn,
        output_fn=output_fn,
        detector=detector,
        guardar_png=guardar_png,
    )
    sesion.guardar_json("capturas_campo_vision.json", {
        "ancho_objeto_cm": ancho, "distancia_cm": distancia, "capturas": capturas})
    propuesta = calcular_campo_vision(capturas, ancho_objeto_cm=ancho, distancia_cm=distancia,
                                      min_capturas=min_capturas).to_dict()
    sesion.registrar_propuesta("campo_vision", propuesta)
    output_fn("")
    output_fn(f"Propuesta: camera_hfov_deg = {propuesta['camera_hfov_deg']}° "
              f"(std {propuesta['incertidumbre']['std']}°). Aplícala con la opción 5.")
    return propuesta


def flujo_marcadores_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_MARCADOR,
    detector: DetectorFn = medir_marcador_aruco,
    guardar_png: bool = True,
) -> dict[str, Any]:
    """M24b: ``marker_size_norm_far`` y ``marker_size_norm_deposit``. La operadora
    coloca el robot A MANO (apagado o desarmado); el asistente no lo mueve."""
    output_fn("")
    output_fn("Mueve el robot con la mano, con los motores desarmados. Este asistente no envía "
              "órdenes.")
    lejos = capturar_pasos_estaticos(
        fuente,
        sesion,
        etiqueta="Marcador lejos",
        instruccion=(
            "1) Base del brazo a 35° (como al buscar la estación).\n"
            "2) Coloca el robot en el punto MÁS LEJANO del área desde el que debe empezar a "
            "acercarse a una estación, mirando a su marcador ArUco."
        ),
        cantidad=min_capturas,
        input_fn=input_fn,
        output_fn=output_fn,
        detector=detector,
        guardar_png=guardar_png,
        base_deg=35,
    )
    deposito = capturar_pasos_estaticos(
        fuente,
        sesion,
        etiqueta="Marcador deposito",
        instruccion=(
            "1) Base del brazo a 35°, con la pieza en la garra si es posible.\n"
            "2) Coloca el robot JUSTO donde debe soltar la pieza en la estación, mirando a su "
            "marcador ArUco (el mismo de antes)."
        ),
        cantidad=min_capturas,
        input_fn=input_fn,
        output_fn=output_fn,
        detector=detector,
        guardar_png=guardar_png,
        base_deg=35,
    )
    sesion.guardar_json("capturas_marcadores.json",
                        {"capturas_lejos": lejos, "capturas_deposito": deposito})
    propuesta = calcular_marcadores(lejos, deposito, min_capturas=min_capturas).to_dict()
    sesion.registrar_propuesta("marcadores", propuesta)
    output_fn("")
    output_fn(f"Propuesta: marker_size_norm_far = {propuesta['marker_size_norm_far']}, "
              f"marker_size_norm_deposit = {propuesta['marker_size_norm_deposit']}. "
              "Aplícala con la opción 5.")
    return propuesta


def flujo_latencia_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_cuadros: int = DEFAULT_MIN_CUADROS_LATENCIA,
    periodo_ms: float = DEFAULT_PERIODO_ARUCO_MS,
    max_lecturas: int = 120,
    t_inicio_ms: float | None = None,
    abrir_ventana_reloj: bool = False,
) -> dict[str, Any]:
    """Paso a paso para calibrar latencia de cámara con reloj ArUco (sin mover el robot)."""
    output_fn("")
    output_fn("=== Latencia de cámara (Reloj ArUco DICT_4X4_50) ===")
    output_fn("1) Apunta la cámara del robot hacia la ventana del Reloj ArUco en la pantalla.")
    output_fn("2) El robot permanece completamente inmóvil.")
    resp = input_fn("Pulsa Enter para comenzar la medición o 'c' para Cancelar: ").strip().lower()
    if resp in ("c", "cancelar", "q"):
        raise CalibracionCancelada("Cancelado antes de medir latencia.")

    ventana = None
    if abrir_ventana_reloj:
        from tools.asistente_calibracion.reloj_aruco import VentanaRelojAruco

        ventana = VentanaRelojAruco(periodo_ms=periodo_ms)
        t_ref_ms = ventana.t_inicio_ms
    else:
        t_ref_ms = 0.0 if t_inicio_ms is None else float(t_inicio_ms)

    observaciones: list[dict[str, Any]] = []
    detectados = 0
    ultimo_id: int | None = None
    transiciones = 0
    objetivo_transiciones = max(min_cuadros + 4, 14)

    try:
        for _ in range(max_lecturas):
            if ventana is not None:
                ventana.win.update()
            cuadro = fuente.leer()
            if cuadro is None:
                continue
            mid = detectar_marcador_aruco(cuadro.frame_bgr)
            if mid is None:
                continue
            detectados += 1
            observaciones.append(
                {
                    "t_recepcion_ms": round(cuadro.t_recepcion_ms, 2),
                    "marker_id": int(mid),
                    "frame_id": cuadro.frame_id,
                }
            )
            if mid != ultimo_id:
                transiciones += 1
                ultimo_id = mid
                output_fn(f"  Progreso reloj ArUco: [{transiciones}/{objetivo_transiciones}] ID={mid:02d}")
            if transiciones >= objetivo_transiciones:
                break
    finally:
        if ventana is not None:
            ventana.cerrar()

    sesion.guardar_json(
        "observaciones_latencia_aruco.json",
        {
            "periodo_ms": periodo_ms,
            "t_inicio_ms": t_ref_ms,
            "observaciones": observaciones,
        },
    )
    propuesta = calcular_latencia_aruco(
        observaciones,
        periodo_ms=periodo_ms,
        t_inicio_ms=t_ref_ms,
        min_cuadros=min_cuadros,
    ).to_dict()
    sesion.registrar_propuesta("latencia_camara", propuesta)
    output_fn("")
    output_fn("Propuesta de latencia de cámara calculada:")
    output_fn(f"  camera_latency_ms = {propuesta['camera_latency_ms']} ms (criterio ceil(p95))")
    output_fn(
        f"  mediana={propuesta['mediana_ms']} ms | p95={propuesta['p95_ms']} ms | "
        f"cuadros válidos={propuesta['n_cuadros']} | repetidos={propuesta['n_repetidos_descartados']} | "
        f"desfases={propuesta['n_desfases_descartados']}"
    )
    return propuesta


def flujo_reposo_visual_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_pares: int = DEFAULT_MIN_PARES_REPOSO,
    detector: DetectorFn = detectar_figura_roja,
) -> dict[str, Any]:
    """Paso a paso para medir ruido estático y proponer ``rest_epsilon`` (sin mover el robot)."""
    output_fn("")
    output_fn("=== Reposo visual (ruido estático -> rest_epsilon) ===")
    output_fn("1) Deja el robot totalmente inmóvil frente a la figura roja.")
    output_fn("2) No toques la mesa ni la figura durante la captura.")
    resp = input_fn("Pulsa Enter para comenzar o 'c' para Cancelar: ").strip().lower()
    if resp in ("c", "cancelar", "q"):
        raise CalibracionCancelada("Cancelado antes de medir reposo visual.")

    objetivo_cuadros = min_pares + 5
    muestras: list[dict[str, Any]] = []
    intentos = 0
    max_intentos = objetivo_cuadros * 3

    while len(muestras) < objetivo_cuadros and intentos < max_intentos:
        intentos += 1
        cuadro = fuente.leer()
        if cuadro is None:
            continue
        det = detector(cuadro.frame_bgr)
        if det is None:
            continue
        muestras.append(
            {
                "t_recepcion_ms": round(cuadro.t_recepcion_ms, 2),
                "frame_id": cuadro.frame_id,
                "ex": det["ex"],
                "size_norm": det["size_norm"],
            }
        )
        if len(muestras) % 5 == 0 or len(muestras) == objetivo_cuadros:
            output_fn(f"  Progreso reposo visual: [{len(muestras)}/{objetivo_cuadros}] cuadros")

    sesion.guardar_json("muestras_reposo_visual.json", {"muestras": muestras})
    propuesta = calcular_reposo_visual(muestras, min_pares=min_pares).to_dict()
    sesion.registrar_propuesta("reposo_visual", propuesta)
    output_fn("")
    output_fn("Propuesta de reposo visual calculada:")
    output_fn(
        f"  rest_epsilon = {propuesta['rest_epsilon']} "
        f"(fórmula: {propuesta['factor_k']} × P{propuesta['percentil_usado']:g} = "
        f"{propuesta['factor_k']} × {propuesta['valor_percentil']})"
    )
    return propuesta


# ---------------------------------------------------------------------------
# Menú CLI principal
# ---------------------------------------------------------------------------


def ejecutar_cli(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_AGARRE,
    min_cuadros_latencia: int = DEFAULT_MIN_CUADROS_LATENCIA,
    min_pares_reposo: int = DEFAULT_MIN_PARES_REPOSO,
    abrir_ventana_reloj: bool = False,
) -> SesionCalibracion:
    """Menú interactivo en español, paso a paso."""
    output_fn("========================================================")
    output_fn("  Asistente de Calibración Física Guiada (Robot 4WD)")
    output_fn("========================================================")
    output_fn(f"Sesión: {sesion.directorio}")
    output_fn(f"Video:  {sesion.datos['origen_video']}")
    output_fn("Aviso:  Este asistente NUNCA mueve el robot ni toca hardware_allowed.")

    while True:
        output_fn("")
        output_fn("Menú principal:")
        output_fn("  1) Calibrar agarre (x_target, size_norm_grip, size_norm_far)")
        output_fn("  2) Calibrar latencia de cámara (Reloj ArUco)")
        output_fn("  3) Calibrar reposo visual (rest_epsilon)")
        output_fn("  4) Analizar asentamiento desde grabación (settle_ms)")
        output_fn("  5) Revisar propuestas y aplicar en autonomy.local.json")
        output_fn("  6) Calibrar campo de visión (camera_hfov_deg)")
        output_fn("  7) Calibrar tamaño del marcador ArUco (lejos y depósito)")
        output_fn("  0) Salir")
        opcion = input_fn("Elige una opción [0-7]: ").strip()

        try:
            if opcion == "1":
                flujo_agarre_cli(
                    fuente,
                    sesion,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    min_capturas=min_capturas,
                )
            elif opcion == "2":
                flujo_latencia_cli(
                    fuente,
                    sesion,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    min_cuadros=min_cuadros_latencia,
                    abrir_ventana_reloj=abrir_ventana_reloj,
                )
            elif opcion == "3":
                flujo_reposo_visual_cli(
                    fuente,
                    sesion,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    min_pares=min_pares_reposo,
                )
            elif opcion == "4":
                from tools.asistente_calibracion.asentamiento import flujo_asentamiento_cli

                flujo_asentamiento_cli(
                    fuente,
                    sesion,
                    input_fn=input_fn,
                    output_fn=output_fn,
                )
            elif opcion == "5":
                from tools.asistente_calibracion.escribir_config import aplicar_propuestas_sesion

                aplicar_propuestas_sesion(
                    sesion.datos.get("propuestas", {}),
                    input_fn=input_fn,
                    output_fn=output_fn,
                )
            elif opcion == "6":
                flujo_campo_vision_cli(fuente, sesion, input_fn=input_fn, output_fn=output_fn)
            elif opcion == "7":
                flujo_marcadores_cli(fuente, sesion, input_fn=input_fn, output_fn=output_fn)
            elif opcion in ("0", "salir", "q"):
                output_fn(f"Sesión guardada en: {sesion.directorio}")
                break
            else:
                output_fn("Opción no válida. Elige un número del 0 al 7.")
        except CalibracionCancelada as exc:
            output_fn(f"[Cancelado] {exc}")
        except ErrorCalibracion as exc:
            output_fn(f"[Rechazado] {exc}")
            output_fn("Puedes repetir el paso con más cuidado o revisar la cámara/iluminación.")
    return sesion


# ---------------------------------------------------------------------------
# Interfaz Tkinter simple (un paso por pantalla)
# ---------------------------------------------------------------------------


def ejecutar_gui(
    fuente: FuenteVideo,
    sesion: SesionCalibracion,
    *,
    min_capturas: int = DEFAULT_MIN_CAPTURAS_AGARRE,
) -> None:
    """Ventana Tkinter simple: un paso por pantalla con Capturar, Reintentar y Cancelar."""
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("Asistente de Calibración Física (sin mover el robot)")
    root.geometry("560x380")
    root.configure(bg="#F7F9FC")

    estado: dict[str, Any] = {
        "etapa": "menu",
        "capturas_agarre": [],
        "capturas_lejos": [],
    }

    lbl_titulo = tk.Label(
        root,
        text="Asistente de Calibración Física",
        font=("Segoe UI", 14, "bold"),
        bg="#F7F9FC",
        fg="#1B263B",
        pady=10,
    )
    lbl_titulo.pack()

    lbl_progreso = tk.Label(
        root,
        text="El robot NO se moverá desde este asistente.",
        font=("Segoe UI", 10, "bold"),
        bg="#F7F9FC",
        fg="#2D6A4F",
    )
    lbl_progreso.pack(pady=4)

    lbl_texto = tk.Label(
        root,
        text=(
            "Elige la calibración que deseas hacer.\n"
            f"Sesión: {sesion.directorio.name}\n"
            f"Video: {sesion.datos['origen_video']}"
        ),
        font=("Segoe UI", 10),
        bg="#F7F9FC",
        fg="#333333",
        wraplength=500,
        justify="left",
        pady=12,
    )
    lbl_texto.pack(expand=True)

    marco_botones = tk.Frame(root, bg="#F7F9FC", pady=12)
    marco_botones.pack()

    def limpiar_botones():
        for w in marco_botones.winfo_children():
            w.destroy()

    def mostrar_menu():
        estado["etapa"] = "menu"
        estado["capturas_agarre"] = []
        estado["capturas_lejos"] = []
        lbl_titulo.configure(text="Asistente de Calibración Física")
        lbl_progreso.configure(text="Paso a paso · sin movimiento del robot")
        lbl_texto.configure(
            text=(
                "Selecciona un asistente:\n"
                "• Agarre: coloca la figura en la garra y luego lejos.\n"
                "• Reposo visual: mide el ruido con el robot quieto.\n"
                "• Latencia: usa la consola (--modo cli) o el reloj ArUco.\n"
                "• Campo de visión y marcador ArUco: usa la consola (--modo cli)."
            )
        )
        limpiar_botones()
        tk.Button(marco_botones, text="1. Calibrar agarre", width=20, command=iniciar_agarre).pack(
            side="left", padx=6
        )
        tk.Button(marco_botones, text="2. Reposo visual", width=18, command=iniciar_reposo).pack(
            side="left", padx=6
        )
        tk.Button(marco_botones, text="Salir", width=10, command=root.destroy).pack(
            side="left", padx=6
        )

    def iniciar_agarre():
        estado["etapa"] = "agarre"
        estado["capturas_agarre"] = []
        estado["capturas_lejos"] = []
        actualizar_pantalla_agarre()

    def actualizar_pantalla_agarre():
        es_agarre = estado["etapa"] == "agarre"
        lista = estado["capturas_agarre"] if es_agarre else estado["capturas_lejos"]
        lbl_titulo.configure(
            text="Agarre: punta de la garra" if es_agarre else "Agarre: distancia lejana"
        )
        lbl_progreso.configure(text=f"Progreso: {len(lista)} / {min_capturas}")
        lbl_texto.configure(
            text=(
                f"Pon la figura roja en la punta de la garra (base en {GRASP_BASE_DEG}°).\n"
                "Retira la mano, no muevas nada y pulsa Capturar."
                if es_agarre
                else "Coloca la figura roja lejos (inicio de aproximación fina).\n"
                "No muevas nada y pulsa Capturar."
            )
        )
        limpiar_botones()
        tk.Button(marco_botones, text="Capturar", width=14, command=capturar_uno_agarre).pack(
            side="left", padx=6
        )
        tk.Button(marco_botones, text="Reintentar último", width=16, command=reintentar_agarre).pack(
            side="left", padx=6
        )
        tk.Button(marco_botones, text="Cancelar", width=12, command=mostrar_menu).pack(
            side="left", padx=6
        )

    def reintentar_agarre():
        lista = (
            estado["capturas_agarre"]
            if estado["etapa"] == "agarre"
            else estado["capturas_lejos"]
        )
        if lista:
            lista.pop()
        actualizar_pantalla_agarre()

    def capturar_uno_agarre():
        cuadro = fuente.leer()
        if cuadro is None:
            messagebox.showwarning("Cámara", "No se recibió cuadro de la cámara.")
            return
        det = detectar_figura_roja(cuadro.frame_bgr)
        if det is None:
            messagebox.showwarning("Detección", "No se detectó la figura roja. Reintenta.")
            return
        es_agarre = estado["etapa"] == "agarre"
        if es_agarre:
            det["base_deg"] = GRASP_BASE_DEG
            estado["capturas_agarre"].append(det)
            if len(estado["capturas_agarre"]) >= min_capturas:
                estado["etapa"] = "lejos"
        else:
            estado["capturas_lejos"].append(det)
            if len(estado["capturas_lejos"]) >= min_capturas:
                try:
                    prop = calcular_agarre(
                        estado["capturas_agarre"],
                        estado["capturas_lejos"],
                        min_capturas_por_posicion=min_capturas,
                    ).to_dict()
                    sesion.registrar_propuesta("agarre", prop)
                    messagebox.showinfo(
                        "Propuesta de agarre",
                        f"x_target={prop['x_target']}\n"
                        f"size_norm_grip={prop['size_norm_grip']}\n"
                        f"size_norm_far={prop['size_norm_far']}\n"
                        f"Guardado en {sesion.manifiesto_path}",
                    )
                except ErrorCalibracion as exc:
                    messagebox.showerror("Calibración rechazada", str(exc))
                mostrar_menu()
                return
        actualizar_pantalla_agarre()

    def iniciar_reposo():
        muestras = []
        for _ in range(DEFAULT_MIN_PARES_REPOSO + 5):
            cuadro = fuente.leer()
            if cuadro is None:
                continue
            det = detectar_figura_roja(cuadro.frame_bgr)
            if det is not None:
                muestras.append(
                    {
                        "frame_id": cuadro.frame_id,
                        "ex": det["ex"],
                        "size_norm": det["size_norm"],
                    }
                )
        try:
            prop = calcular_reposo_visual(muestras, min_pares=DEFAULT_MIN_PARES_REPOSO).to_dict()
            sesion.registrar_propuesta("reposo_visual", prop)
            messagebox.showinfo(
                "Reposo visual",
                f"rest_epsilon propuesto = {prop['rest_epsilon']}\n"
                f"Guardado en {sesion.manifiesto_path}",
            )
        except ErrorCalibracion as exc:
            messagebox.showerror("Reposo visual rechazado", str(exc))
        mostrar_menu()

    mostrar_menu()
    root.mainloop()


# ---------------------------------------------------------------------------
# Punto de entrada CLI
# ---------------------------------------------------------------------------


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Asistente guiado de calibración física (M19). Nunca mueve el robot."
    )
    parser.add_argument(
        "--modo",
        choices=("cli", "gui"),
        default="cli",
        help="Interfaz: consola paso a paso (cli) o ventana Tkinter simple (gui).",
    )
    parser.add_argument(
        "--camera-url",
        default=None,
        help="URL de video de la cámara (si se omite, intenta leer camera_url de config.local.json).",
    )
    parser.add_argument(
        "--simulacion",
        action="store_true",
        help="Usa una fuente de video sintética (sin cámara física) para pruebas.",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help="Directorio base donde crear sesion_AAAAMMDD_HHMM/.",
    )
    parser.add_argument(
        "--min-capturas",
        type=int,
        default=DEFAULT_MIN_CAPTURAS_AGARRE,
        help="Mínimo de capturas por posición para agarre (por defecto 5).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    url = None if args.simulacion else resolver_camera_url(args.camera_url)
    if not args.simulacion and not url:
        print(
            "No se indicó --camera-url ni existe camera_url en config.local.json.\n"
            "Usa --camera-url http://<ip>:<puerto>/... o --simulacion para probar sin cámara."
        )
        return 2

    fuente: FuenteVideo = (
        FuenteVideoSimulada() if args.simulacion else FuenteVideoURL(url)  # type: ignore[arg-type]
    )
    sesion = SesionCalibracion(
        base_dir=args.salida,
        camera_url=sanitizar_url(url) if url else None,
        simulacion=args.simulacion,
    )
    try:
        if args.modo == "gui":
            ejecutar_gui(fuente, sesion, min_capturas=args.min_capturas)
        else:
            ejecutar_cli(
                fuente,
                sesion,
                min_capturas=args.min_capturas,
                abrir_ventana_reloj=not args.simulacion,
            )
    finally:
        fuente.cerrar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
