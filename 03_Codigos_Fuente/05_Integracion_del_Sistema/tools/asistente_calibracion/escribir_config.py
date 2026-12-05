"""Escritura segura de propuestas de calibración en ``autonomy.local.json`` (M19 — §2.4).

Garantías de seguridad:
* Muestra valores propuestos, incertidumbre y procedencia antes de escribir.
* Exige confirmación explícita (``SI``) antes de modificar cualquier archivo.
* Crea respaldo con marca de tiempo (``autonomy.local.json.bak_AAAAMMDD_HHMMSS``).
* Valida con ``app/autonomy_config.py::validate`` y escribe de forma atómica vía
  ``app/autonomy_config.py::save``.
* Activa **únicamente** las banderas ``*_calibrated`` de lo que se midió con
  evidencia válida; **nunca** cambia ``hardware_allowed``, ``mode`` ni claves ajenas.
* Rechaza valores fuera de rango, sin evidencia o con incertidumbre alta.
* Ejecuta ``gate_report`` en solo lectura para mostrar qué bloqueos desaparecen
  y cuáles permanecen activos.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import autonomy_config
from app.pulse_table import PulseTable
from tools.asistente_calibracion.calculos import (
    DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS,
    DEFAULT_MAX_DISPERSION_LATENCIA_MS,
    DEFAULT_MAX_DISPERSION_SIZE,
    DEFAULT_MAX_DISPERSION_X,
    DEFAULT_MAX_LATENCIA_MS,
    DEFAULT_MAX_REST_EPSILON,
    DEFAULT_MAX_DISPERSION_HFOV_DEG,
    DEFAULT_MAX_DISPERSION_MARCADOR,
    DEFAULT_MAX_SETTLE_MS,
    ErrorCalibracion,
    HFOV_RANGO_DEG,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

SECCIONES_PERMITIDAS = frozenset(
    {"agarre", "latencia_camara", "reposo_visual", "asentamiento",
     # M24b (Etapa 5): campo de visión y tamaños del marcador ArUco.
     "campo_vision", "marcadores"}
)
CLAVES_PROHIBIDAS = frozenset({"hardware_allowed", "mode", "api_key", "robot_url", "camera_url"})


def _num_finito(val: Any, nombre: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ErrorCalibracion(f"{nombre}: número finito requerido")
    return float(val)


def _int_en_rango(val: Any, lo: int, hi: int, nombre: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not lo <= val <= hi:
        raise ErrorCalibracion(f"{nombre}: entero en [{lo}, {hi}] requerido (recibido: {val!r})")
    return int(val)


def _exigir_evidencia(seccion: Mapping[str, Any], nombre: str) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    inc = seccion.get("incertidumbre")
    proc = seccion.get("procedencia")
    if not isinstance(inc, Mapping) or not inc:
        raise ErrorCalibracion(f"{nombre}: falta 'incertidumbre' (no se calibra sin evidencia)")
    if not isinstance(proc, Mapping) or not proc:
        raise ErrorCalibracion(f"{nombre}: falta 'procedencia' (no se calibra sin trazabilidad)")
    return inc, proc


def _validar_claves_prohibidas(obj: Any, ruta: str = "propuestas") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in CLAVES_PROHIBIDAS:
                raise ErrorCalibracion(
                    f"{ruta}.{k}: clave prohibida en propuesta de calibración "
                    "(nunca se modifica hardware_allowed ni mode)"
                )
            _validar_claves_prohibidas(v, f"{ruta}.{k}")


def preparar_actualizacion(
    cfg_actual: Mapping[str, Any],
    propuestas: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Valida ``propuestas`` y devuelve ``(nueva_cfg_validada, resumen_cambios)``.

    Nunca muta ``cfg_actual``, nunca cambia ``hardware_allowed`` ni claves ajenas.
    """
    if not isinstance(propuestas, Mapping) or not propuestas:
        raise ErrorCalibracion("No hay propuestas de calibración para aplicar.")

    _validar_claves_prohibidas(propuestas)

    desconocidas = sorted(set(propuestas.keys()) - SECCIONES_PERMITIDAS)
    if desconocidas:
        raise ErrorCalibracion(f"Secciones de propuesta no permitidas: {desconocidas}")

    base = autonomy_config.validate(copy.deepcopy(dict(cfg_actual)))
    nueva = copy.deepcopy(base)
    cambios: list[dict[str, Any]] = []

    if "agarre" in propuestas:
        ag = propuestas["agarre"]
        if not isinstance(ag, Mapping):
            raise ErrorCalibracion("agarre: objeto requerido")
        inc, proc = _exigir_evidencia(ag, "agarre")
        x_target = _num_finito(ag.get("x_target"), "agarre.x_target")
        size_grip = _num_finito(ag.get("size_norm_grip"), "agarre.size_norm_grip")
        size_far = _num_finito(ag.get("size_norm_far"), "agarre.size_norm_far")
        if not 0.05 <= x_target <= 0.95:
            raise ErrorCalibracion(f"agarre.x_target fuera de rango razonable [0.05, 0.95]: {x_target}")
        if not 0.0 < size_far < size_grip <= 1.5:
            raise ErrorCalibracion(
                f"agarre: requiere 0 < size_norm_far ({size_far}) < size_norm_grip ({size_grip}) <= 1.5"
            )
        for metrica, lim in (
            ("x_target", DEFAULT_MAX_DISPERSION_X),
            ("size_norm_grip", DEFAULT_MAX_DISPERSION_SIZE),
            ("size_norm_far", DEFAULT_MAX_DISPERSION_SIZE),
        ):
            m_inc = inc.get(metrica)
            if not isinstance(m_inc, Mapping):
                raise ErrorCalibracion(f"agarre.incertidumbre.{metrica}: requerida")
            std = _num_finito(m_inc.get("std"), f"agarre.incertidumbre.{metrica}.std")
            r_iqr = _num_finito(m_inc.get("iqr"), f"agarre.incertidumbre.{metrica}.iqr")
            n_usados = _int_en_rango(m_inc.get("n_usados"), 3, 10000, f"agarre.{metrica}.n_usados")
            if std > lim or r_iqr > lim:
                raise ErrorCalibracion(
                    f"agarre.{metrica}: incertidumbre demasiado alta (std={std}, iqr={r_iqr} > {lim})"
                )

        nueva["grip"]["x_target"] = round(x_target, 4)
        nueva["grip"]["size_norm_grip"] = round(size_grip, 4)
        nueva["grip"]["size_norm_far"] = round(size_far, 4)
        nueva["grip"]["calibrated"] = True
        cambios.append(
            {
                "seccion": "agarre",
                "valores": {
                    "grip.x_target": (base["grip"]["x_target"], nueva["grip"]["x_target"]),
                    "grip.size_norm_grip": (base["grip"]["size_norm_grip"], nueva["grip"]["size_norm_grip"]),
                    "grip.size_norm_far": (base["grip"]["size_norm_far"], nueva["grip"]["size_norm_far"]),
                    "grip.calibrated": (base["grip"]["calibrated"], True),
                },
                "incertidumbre": {
                    k: {"std": inc[k]["std"], "iqr": inc[k]["iqr"], "n_usados": inc[k]["n_usados"]}
                    for k in ("x_target", "size_norm_grip", "size_norm_far")
                },
                "procedencia": dict(proc),
            }
        )
        if ag.get("min_crop_px") is not None:
            min_crop = _int_en_rango(ag.get("min_crop_px"), 8, 1024, "agarre.min_crop_px")
            nueva["classifier"]["min_crop_px"] = min_crop
            cambios[-1]["valores"]["classifier.min_crop_px"] = (
                base["classifier"]["min_crop_px"],
                min_crop,
            )

    if "latencia_camara" in propuestas:
        lat = propuestas["latencia_camara"]
        if not isinstance(lat, Mapping):
            raise ErrorCalibracion("latencia_camara: objeto requerido")
        inc, proc = _exigir_evidencia(lat, "latencia_camara")
        lat_ms = _int_en_rango(
            lat.get("camera_latency_ms"),
            0,
            int(DEFAULT_MAX_LATENCIA_MS),
            "latencia_camara.camera_latency_ms",
        )
        r_iqr = _num_finito(inc.get("iqr"), "latencia_camara.incertidumbre.iqr")
        p95_diff = _num_finito(
            inc.get("p95_menos_mediana_ms", 0.0),
            "latencia_camara.incertidumbre.p95_menos_mediana_ms",
        )
        n_cuadros = _int_en_rango(lat.get("n_cuadros", inc.get("n_usados")), 3, 100000, "latencia_camara.n_cuadros")
        if r_iqr > DEFAULT_MAX_DISPERSION_LATENCIA_MS or p95_diff > DEFAULT_MAX_DISPERSION_LATENCIA_MS:
            raise ErrorCalibracion(
                f"latencia_camara: incertidumbre demasiado alta (iqr={r_iqr} ms, "
                f"p95-mediana={p95_diff} ms > {DEFAULT_MAX_DISPERSION_LATENCIA_MS} ms)"
            )
        nueva["visual_feedback"]["camera_latency_ms"] = lat_ms
        nueva["visual_feedback"]["camera_latency_calibrated"] = True
        cambios.append(
            {
                "seccion": "latencia_camara",
                "valores": {
                    "visual_feedback.camera_latency_ms": (
                        base["visual_feedback"]["camera_latency_ms"],
                        lat_ms,
                    ),
                    "visual_feedback.camera_latency_calibrated": (
                        base["visual_feedback"]["camera_latency_calibrated"],
                        True,
                    ),
                },
                "incertidumbre": {
                    "iqr_ms": r_iqr,
                    "p95_menos_mediana_ms": p95_diff,
                    "n_cuadros": n_cuadros,
                },
                "procedencia": dict(proc),
            }
        )

    if "reposo_visual" in propuestas:
        rep = propuestas["reposo_visual"]
        if not isinstance(rep, Mapping):
            raise ErrorCalibracion("reposo_visual: objeto requerido")
        inc, proc = _exigir_evidencia(rep, "reposo_visual")
        eps = _num_finito(rep.get("rest_epsilon"), "reposo_visual.rest_epsilon")
        if not 0.0 < eps <= DEFAULT_MAX_REST_EPSILON:
            raise ErrorCalibracion(
                f"reposo_visual.rest_epsilon fuera de rango seguro (0, {DEFAULT_MAX_REST_EPSILON}]: {eps}"
            )
        n_pares = _int_en_rango(rep.get("n_pares", inc.get("n_usados")), 5, 100000, "reposo_visual.n_pares")
        p_val = _num_finito(rep.get("valor_percentil", inc.get("valor_percentil")), "reposo_visual.valor_percentil")
        if p_val <= 0.0:
            raise ErrorCalibracion("reposo_visual: valor_percentil nulo o negativo (posible video congelado)")
        nueva["visual_feedback"]["rest_epsilon"] = round(eps, 5)
        nueva["visual_feedback"]["rest_calibrated"] = True
        cambios.append(
            {
                "seccion": "reposo_visual",
                "valores": {
                    "visual_feedback.rest_epsilon": (
                        base["visual_feedback"]["rest_epsilon"],
                        nueva["visual_feedback"]["rest_epsilon"],
                    ),
                    "visual_feedback.rest_calibrated": (
                        base["visual_feedback"]["rest_calibrated"],
                        True,
                    ),
                },
                "incertidumbre": {
                    "valor_percentil": p_val,
                    "iqr": inc.get("iqr"),
                    "n_pares": n_pares,
                },
                "procedencia": dict(proc),
            }
        )

    if "asentamiento" in propuestas:
        ase = propuestas["asentamiento"]
        if not isinstance(ase, Mapping):
            raise ErrorCalibracion("asentamiento: objeto requerido")
        inc, proc = _exigir_evidencia(ase, "asentamiento")
        settle_ms = _int_en_rango(
            ase.get("settle_ms"),
            0,
            DEFAULT_MAX_SETTLE_MS,
            "asentamiento.settle_ms",
        )
        r_iqr = _num_finito(inc.get("iqr"), "asentamiento.incertidumbre.iqr")
        std = _num_finito(inc.get("std"), "asentamiento.incertidumbre.std")
        n_asent = _int_en_rango(
            ase.get("n_asentados", inc.get("n_usados")),
            3,
            10000,
            "asentamiento.n_asentados",
        )
        if r_iqr > DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS or std > DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS:
            raise ErrorCalibracion(
                f"asentamiento: incertidumbre demasiado alta (iqr={r_iqr} ms, "
                f"std={std} ms > {DEFAULT_MAX_DISPERSION_ASENTAMIENTO_MS} ms)"
            )
        nueva["visual_feedback"]["settle_ms"] = settle_ms
        nueva["visual_feedback"]["settle_calibrated"] = True
        cambios.append(
            {
                "seccion": "asentamiento",
                "valores": {
                    "visual_feedback.settle_ms": (base["visual_feedback"]["settle_ms"], settle_ms),
                    "visual_feedback.settle_calibrated": (
                        base["visual_feedback"]["settle_calibrated"],
                        True,
                    ),
                },
                "incertidumbre": {"iqr_ms": r_iqr, "std_ms": std, "n_asentados": n_asent},
                "procedencia": dict(proc),
            }
        )

    if "campo_vision" in propuestas:
        cv = propuestas["campo_vision"]
        if not isinstance(cv, Mapping):
            raise ErrorCalibracion("campo_vision: objeto requerido")
        inc, proc = _exigir_evidencia(cv, "campo_vision")
        hfov = _num_finito(cv.get("camera_hfov_deg"), "campo_vision.camera_hfov_deg")
        lo, hi = HFOV_RANGO_DEG
        if not lo <= hfov <= hi:
            raise ErrorCalibracion(f"campo_vision.camera_hfov_deg fuera de [{lo}, {hi}]: {hfov}")
        std = _num_finito(inc.get("std"), "campo_vision.incertidumbre.std")
        r_iqr = _num_finito(inc.get("iqr"), "campo_vision.incertidumbre.iqr")
        n_usados = _int_en_rango(inc.get("n_usados"), 3, 10000, "campo_vision.n_usados")
        if std > DEFAULT_MAX_DISPERSION_HFOV_DEG or r_iqr > DEFAULT_MAX_DISPERSION_HFOV_DEG:
            raise ErrorCalibracion(f"campo_vision: incertidumbre demasiado alta (std={std}°, "
                                   f"iqr={r_iqr}° > {DEFAULT_MAX_DISPERSION_HFOV_DEG}°)")
        nueva["motion_policy"]["camera_hfov_deg"] = round(hfov, 2)
        cambios.append({
            "seccion": "campo_vision",
            "valores": {"motion_policy.camera_hfov_deg": (
                base["motion_policy"]["camera_hfov_deg"], round(hfov, 2))},
            "incertidumbre": {"std_deg": std, "iqr_deg": r_iqr, "n_usados": n_usados},
            "procedencia": dict(proc),
        })

    if "marcadores" in propuestas:
        from ai.heuristics import validate_config as validar_heuristica

        mk = propuestas["marcadores"]
        if not isinstance(mk, Mapping):
            raise ErrorCalibracion("marcadores: objeto requerido")
        inc, proc = _exigir_evidencia(mk, "marcadores")
        far = _num_finito(mk.get("marker_size_norm_far"), "marcadores.marker_size_norm_far")
        dep = _num_finito(mk.get("marker_size_norm_deposit"),
                          "marcadores.marker_size_norm_deposit")
        if not 0.0 < far < dep <= 1.5:
            raise ErrorCalibracion(f"marcadores: requiere 0 < far ({far}) < deposit ({dep}) <= 1.5")
        for metrica in ("marker_size_norm_far", "marker_size_norm_deposit"):
            m_inc = inc.get(metrica)
            if not isinstance(m_inc, Mapping):
                raise ErrorCalibracion(f"marcadores.incertidumbre.{metrica}: requerida")
            std = _num_finito(m_inc.get("std"), f"marcadores.{metrica}.std")
            r_iqr = _num_finito(m_inc.get("iqr"), f"marcadores.{metrica}.iqr")
            _int_en_rango(m_inc.get("n_usados"), 3, 10000, f"marcadores.{metrica}.n_usados")
            if std > DEFAULT_MAX_DISPERSION_MARCADOR or r_iqr > DEFAULT_MAX_DISPERSION_MARCADOR:
                raise ErrorCalibracion(f"marcadores.{metrica}: incertidumbre demasiado alta "
                                       f"(std={std}, iqr={r_iqr} > "
                                       f"{DEFAULT_MAX_DISPERSION_MARCADOR})")
        heur = nueva["heuristic"]
        antes = (heur.get("marker_size_norm_far"), heur.get("marker_size_norm_deposit"))
        heur["marker_size_norm_far"] = round(far, 4)
        heur["marker_size_norm_deposit"] = round(dep, 4)
        try:
            validar_heuristica(heur)  # misma validación que la aplicación
        except ValueError as exc:
            raise ErrorCalibracion(f"marcadores: {exc}") from exc
        cambios.append({
            "seccion": "marcadores",
            "valores": {
                "heuristic.marker_size_norm_far": (antes[0], round(far, 4)),
                "heuristic.marker_size_norm_deposit": (antes[1], round(dep, 4)),
            },
            "incertidumbre": {k: {"std": inc[k]["std"], "iqr": inc[k]["iqr"],
                                  "n_usados": inc[k]["n_usados"]}
                              for k in ("marker_size_norm_far", "marker_size_norm_deposit")},
            "procedencia": dict(proc),
        })

    # Validación final oficial contra app/autonomy_config.py
    validada = autonomy_config.validate(nueva)
    # Invariantes de seguridad: jamás alterar hardware_allowed ni mode
    if validada["hardware_allowed"] != base["hardware_allowed"]:
        raise ErrorCalibracion("Error interno: se intentó modificar hardware_allowed")
    if validada["mode"] != base["mode"]:
        raise ErrorCalibracion("Error interno: se intentó modificar mode")
    return validada, cambios


def formatear_resumen_propuesta(cambios: list[dict[str, Any]]) -> str:
    lineas = [
        "=== Resumen de cambios propuestos para autonomy.local.json ===",
        "(hardware_allowed y mode NO se modifican)",
    ]
    for item in cambios:
        lineas.append(f"\n[{item['seccion']}]")
        for clave, (antes, despues) in item["valores"].items():
            lineas.append(f"  - {clave}: {antes!r} -> {despues!r}")
        lineas.append(f"  Incertidumbre: {json.dumps(item['incertidumbre'], ensure_ascii=False)}")
        lineas.append(f"  Procedencia:   {json.dumps(item['procedencia'], ensure_ascii=False)}")
    return "\n".join(lineas)


def crear_respaldo(path: Path, ahora: datetime | None = None) -> Path | None:
    """Crea respaldo con marca de tiempo si ``path`` ya existe."""
    if not path.exists():
        return None
    ts = (ahora or datetime.now()).strftime("%Y%m%d_%H%M%S")
    candidato = path.with_name(f"{path.name}.bak_{ts}")
    if candidato.exists():
        for i in range(1, 100):
            alt = path.with_name(f"{path.name}.bak_{ts}_{i:02d}")
            if not alt.exists():
                candidato = alt
                break
    candidato.write_bytes(path.read_bytes())
    return candidato


def evaluar_compuertas_solo_lectura(
    cfg: Mapping[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Ejecuta ``gate_report`` en solo lectura para mostrar bloqueos actuales y de calibración."""
    pulse_table = None
    pt_rel = cfg.get("pulse_table_path")
    if isinstance(pt_rel, str) and pt_rel:
        pt_path = root / pt_rel
        if pt_path.exists():
            try:
                pulse_table = PulseTable.load(pt_path)
            except Exception:
                pulse_table = None

    app_cfg_real = {"simulation": False}
    reporte_actual = autonomy_config.gate_report(cfg, app_cfg_real, pulse_table, runtime=None)

    # Evaluación hipotética SOLO EN MEMORIA en modo hardware para detallar qué
    # bloqueos de CALIBRATION_WARNINGS quedan pendientes (sin guardar nada).
    copia_hw = copy.deepcopy(dict(cfg))
    copia_hw["mode"] = "hardware"
    copia_hw["hardware_allowed"] = True
    reporte_hw = autonomy_config.gate_report(copia_hw, app_cfg_real, pulse_table, runtime=None)

    cal_pendientes = [c for c in autonomy_config.CALIBRATION_WARNINGS if c in reporte_hw.blockers]
    cal_resueltas = [c for c in autonomy_config.CALIBRATION_WARNINGS if c not in reporte_hw.blockers]
    otros_bloqueos = [c for c in reporte_hw.blockers if c not in autonomy_config.CALIBRATION_WARNINGS]

    return {
        "modo_actual": cfg.get("mode"),
        "hardware_allowed_actual": cfg.get("hardware_allowed"),
        "bloqueos_modo_actual": list(reporte_actual.blockers),
        "calibraciones_resueltas": cal_resueltas,
        "calibraciones_pendientes": cal_pendientes,
        "otros_bloqueos_hardware": otros_bloqueos,
    }


def escribir_config_segura(
    propuestas: Mapping[str, Any],
    *,
    config_path: Path | str = autonomy_config.LOCAL,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
    dry_run: bool = False,
    ahora: datetime | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Valida, muestra propuesta, pide confirmación, respalda y escribe atómicamente."""
    path = Path(config_path)
    cfg_actual = autonomy_config.load(path)
    nueva_cfg, cambios = preparar_actualizacion(cfg_actual, propuestas)

    output_fn(formatear_resumen_propuesta(cambios))

    respaldo: Path | None = None
    aplicado = False
    if dry_run:
        output_fn("\n[Simulación --dry-run] No se escribió ningún archivo.")
        compuertas = evaluar_compuertas_solo_lectura(nueva_cfg, root=root)
    else:
        resp = input_fn(
            "\n¿Aplicar estos valores en autonomy.local.json? "
            "Escribe exactamente 'SI' para confirmar: "
        ).strip()
        if resp != "SI":
            output_fn("Cancelado por la operadora. No se modificó ningún archivo.")
            return {
                "aplicado": False,
                "respaldo": None,
                "cambios": cambios,
                "compuertas": evaluar_compuertas_solo_lectura(cfg_actual, root=root),
            }
        respaldo = crear_respaldo(path, ahora=ahora)
        autonomy_config.save(nueva_cfg, path)
        aplicado = True
        if respaldo is not None:
            output_fn(f"Respaldo creado en: {respaldo}")
        output_fn(f"Configuración escrita atómicamente en: {path}")
        compuertas = evaluar_compuertas_solo_lectura(nueva_cfg, root=root)

    output_fn("\n=== Estado de compuertas (gate_report solo lectura) ===")
    output_fn(f"  Calibraciones resueltas:  {compuertas['calibraciones_resueltas']}")
    output_fn(f"  Calibraciones pendientes: {compuertas['calibraciones_pendientes']}")
    output_fn(f"  Bloqueos actuales ({compuertas['modo_actual']}): {compuertas['bloqueos_modo_actual']}")
    output_fn(f"  Otros bloqueos hardware:  {compuertas['otros_bloqueos_hardware']}")

    return {
        "aplicado": aplicado,
        "respaldo": str(respaldo) if respaldo is not None else None,
        "cambios": cambios,
        "compuertas": compuertas,
    }


def aplicar_propuestas_sesion(
    propuestas: Mapping[str, Any],
    *,
    config_path: Path | str = autonomy_config.LOCAL,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> dict[str, Any]:
    """Punto de entrada invocado desde el menú del asistente."""
    return escribir_config_segura(
        propuestas,
        config_path=config_path,
        input_fn=input_fn,
        output_fn=output_fn,
        dry_run=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Escribe propuestas de calibración en autonomy.local.json de forma segura (M19)."
    )
    parser.add_argument(
        "propuesta",
        type=Path,
        help="Archivo JSON de propuestas o manifiesto.json de una sesión.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=autonomy_config.LOCAL,
        help="Ruta de autonomy.local.json (por defecto en la raíz del repo).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida y muestra el reporte de compuertas sin modificar el archivo.",
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not args.propuesta.exists():
        print(f"Error: no existe {args.propuesta}")
        return 2
    try:
        raw = json.loads(args.propuesta.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"Error: JSON inválido ({exc.msg})")
        return 2

    propuestas = raw.get("propuestas", raw) if isinstance(raw, Mapping) else raw
    try:
        escribir_config_segura(
            propuestas,
            config_path=args.config,
            dry_run=args.dry_run,
        )
    except (ErrorCalibracion, ValueError) as exc:
        print(f"Propuesta rechazada: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
