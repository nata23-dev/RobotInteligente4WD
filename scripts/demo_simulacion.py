"""Demo reproducible de simulación E2E de extremo a extremo (módulo M15).

Ejecutable con un solo comando (sin robot, sin cámara física y sin red)::

    .venv\\Scripts\\python.exe scripts\\demo_simulacion.py

Qué comprueba de arriba abajo sobre la aplicación real en modo simulación:
1. Arranque de ``Application(simulation=True)`` aislado (no lee ``config.local.json``
   ni ``autonomy.local.json``; dataset en directorio temporal).
2. Armado simulado en modo Automático con confirmación explícita.
3. Ciclo completo con figura roja (por defecto ``cubo`` rojo):
   BUSCAR → RECONOCER → ALINEAR → APROXIMAR → RECOGER → TRANSPORTAR → DEPOSITAR
   → VERIFICAR → COMPLETADO, usando ``HeuristicMachine`` + ``ArmSequencer`` +
   ``FuzzyController`` + ``AutonomyRunner`` + ``Dispatcher`` + ``LiveSimWorld``.
4. Capturas PNG legibles por etapa (vista de cámara simulada + vista cenital 2D
   + telemetría) y registro textual + resumen JSON en ``evidencias/fase15_M15/demo/``.
5. Comprobación de parada limpia y STOP GLOBAL en una segunda sesión simulada.

**Nivel de evidencia:** SIMULACIÓN únicamente. No es evidencia física.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.application import Application  # noqa: E402
from app.config import defaults  # noqa: E402
from app.contracts import COLORS, SHAPES, to_jsonable  # noqa: E402
from simulation import EVIDENCE_LABEL  # noqa: E402

DEFAULT_OUTPUT = ROOT / "evidencias" / "fase15_M15" / "demo"

# Colores BGR para el esquema visual (OpenCV).
_COLOR_BGR = {
    "rojo": (45, 55, 220),
    "verde": (60, 175, 65),
    "azul": (215, 115, 45),
}
_BG = (246, 248, 251)
_PANEL = (255, 255, 255)
_BORDER = (210, 218, 226)
_TEXT = (30, 40, 52)
_MUTED = (105, 115, 128)
_ACCENT = (180, 95, 30)
_OK = (55, 150, 65)


class _HeadlessSimApp:
    """Arranca ``Application(simulation=True)`` sin ventana con ``tick`` cada 50 ms."""

    def __init__(self, workdir: Path):
        config = defaults()
        config["dataset_dir"] = str(workdir / "dataset")
        self.app = Application(
            simulation=True,
            config=config,
            autonomy_path=workdir / "autonomy.ausente.json",
            telemetry_path=workdir / "autonomia_ciclos.jsonl",
            p0_path=workdir / "p0.ausente.json",
        )
        self._stop = threading.Event()
        self._ticker = threading.Thread(target=self._tick, name="demo-tick", daemon=True)
        self.app.controller.tick()
        self._ticker.start()
        self.app.controller.change_mode("automatico")

    def _tick(self):
        while not self._stop.wait(0.05):
            if not self.app.reconfiguring:
                self.app.controller.tick()

    def close(self):
        self._stop.set()
        self._ticker.join(1.0)
        self.app.close()


def render_stage_png(
    stage_name: str,
    step_idx: int,
    view: tuple,
    world_snap: dict,
    trail: list,
    detail_line: str,
    table_source: str,
    out_path: Path,
) -> Path:
    """Genera un PNG claro con vista de cámara simulada + vista cenital 2D + telemetría."""
    W, H = 980, 520
    canvas = np.full((H, W, 3), _BG, dtype=np.uint8)

    # Encabezado.
    cv2.rectangle(canvas, (0, 0), (W, 56), (34, 46, 62), -1)
    cv2.putText(
        canvas,
        f"SIMULACION E2E (NO FISICA)  |  Etapa {step_idx:02d}: {stage_name.upper()}",
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Tabla: {table_source}",
        (W - 210, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (190, 215, 240),
        1,
        cv2.LINE_AA,
    )

    # Panel izquierdo: esquema de cámara simulada (320x240 -> 440x330).
    cam_x, cam_y, cam_w, cam_h = 20, 76, 440, 330
    cv2.rectangle(canvas, (cam_x, cam_y), (cam_x + cam_w, cam_y + cam_h), (24, 28, 34), -1)
    cv2.rectangle(canvas, (cam_x, cam_y), (cam_x + cam_w, cam_y + cam_h), _BORDER, 2)
    cv2.putText(
        canvas, "Camara simulada (esquema pinhole 320x240)",
        (cam_x + 8, cam_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, _TEXT, 1, cv2.LINE_AA,
    )

    obs, percept, x_target, grip_roi = view
    if grip_roi is not None:
        rx, ry, rw, rh = grip_roi
        gx0 = cam_x + int(rx * cam_w)
        gy0 = cam_y + int(ry * cam_h)
        gx1 = cam_x + int((rx + rw) * cam_w)
        gy1 = cam_y + int((ry + rh) * cam_h)
        cv2.rectangle(canvas, (gx0, gy0), (gx1, gy1), (80, 190, 110), 1)
        cv2.putText(canvas, "ROI agarre", (gx0 + 4, gy0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 220, 130), 1, cv2.LINE_AA)

    xt_px = cam_x + int((x_target or 0.5) * cam_w)
    cv2.line(canvas, (xt_px, cam_y), (xt_px, cam_y + cam_h), (90, 130, 175), 1)

    if obs is not None:
        ow, oh = obs.dimensions
        sx, sy = cam_w / float(ow), cam_h / float(oh)
        for m in obs.markers:
            mx = cam_x + int(m.center[0] * sx)
            my = cam_y + int(m.center[1] * sy)
            half = max(10, int((m.apparent_size * sx) / 2))
            cv2.rectangle(canvas, (mx - half, my - half), (mx + half, my + half), (70, 200, 235), 2)
            cv2.putText(canvas, f"ID{m.id} {m.station[:7]}", (mx - half, max(cam_y + 14, my - half - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 225, 250), 1, cv2.LINE_AA)
        for d in obs.objects:
            bx, by, bw, bh = d.box
            x0, y0 = cam_x + int(bx * sx), cam_y + int(by * sy)
            x1, y1 = cam_x + int((bx + bw) * sx), cam_y + int((by + bh) * sy)
            col = _COLOR_BGR.get(d.color, (200, 200, 200))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, 2)
            label = f"T{d.track_id} {d.color}"
            if percept is not None:
                t = percept.target(d.track_id)
                if t is not None and t.shape and t.shape.label:
                    label = f"T{d.track_id} {t.shape.label} ({t.shape.state})"
            cv2.putText(canvas, label, (x0, max(cam_y + 14, y0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (245, 245, 245), 1, cv2.LINE_AA)

    # Panel derecho: vista cenital 2D del mundo simulado.
    map_x, map_y, map_w, map_h = 490, 76, 470, 330
    cv2.rectangle(canvas, (map_x, map_y), (map_x + map_w, map_y + map_h), _PANEL, -1)
    cv2.rectangle(canvas, (map_x, map_y), (map_x + map_w, map_y + map_h), _BORDER, 2)
    cv2.putText(
        canvas, "Vista cenital 2D (verdad terreno simulada, cm)",
        (map_x + 8, map_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, _TEXT, 1, cv2.LINE_AA,
    )

    def to_map(wx: float, wy: float) -> tuple[int, int]:
        # Mundo x in [-10, 120], y in [-45, +45] -> +x derecha, +y arriba.
        px = map_x + int(((wx + 12.0) / 132.0) * (map_w - 24)) + 12
        py = map_y + int(((45.0 - wy) / 90.0) * (map_h - 24)) + 12
        return (
            max(map_x + 6, min(map_x + map_w - 6, px)),
            max(map_y + 6, min(map_y + map_h - 6, py)),
        )

    # Cuadrícula suave.
    for gx in range(0, 121, 20):
        p0, p1 = to_map(gx, -45), to_map(gx, 45)
        cv2.line(canvas, p0, p1, (236, 240, 244), 1)
    for gy in (-30, 0, 30):
        p0, p1 = to_map(-10, gy), to_map(120, gy)
        cv2.line(canvas, p0, p1, (236, 240, 244), 1)

    # Estaciones.
    for mid, name, sx_cm, sy_cm in world_snap["stations"]:
        pt = to_map(sx_cm, sy_cm)
        cv2.rectangle(canvas, (pt[0] - 10, pt[1] - 10), (pt[0] + 10, pt[1] + 10), (40, 145, 195), 2)
        cv2.putText(canvas, f"{mid}:{name[:6]}", (pt[0] - 42, pt[1] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, _TEXT, 1, cv2.LINE_AA)

    # Trayectoria del robot.
    if len(trail) >= 2:
        pts = [to_map(tx, ty) for tx, ty in trail]
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, (170, 195, 220), 2)

    # Objetos.
    for oid, shape, color, ox, oy, state, hidden in world_snap["objects"]:
        if hidden:
            continue
        pt = to_map(ox, oy)
        col = _COLOR_BGR.get(color, (120, 120, 120))
        cv2.circle(canvas, pt, 8, col, -1)
        cv2.circle(canvas, pt, 8, (30, 30, 30), 1)
        cv2.putText(canvas, f"{shape[:5]} ({state})", (pt[0] + 10, pt[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, _TEXT, 1, cv2.LINE_AA)

    # Pose del robot.
    rx, ry, theta = world_snap["pose"]
    rp = to_map(rx, ry)
    rad = math.radians(theta)
    hx = rx + 12.0 * math.cos(rad)
    hy = ry + 12.0 * math.sin(rad)
    cv2.circle(canvas, rp, 9, _ACCENT, -1)
    cv2.arrowedLine(canvas, rp, to_map(hx, hy), (30, 30, 30), 2, tipLength=0.35)

    # Pie informativo.
    cv2.rectangle(canvas, (20, 424), (W - 20, 502), _PANEL, -1)
    cv2.rectangle(canvas, (20, 424), (W - 20, 502), _BORDER, 1)
    cv2.putText(
        canvas,
        f"Pose robot: x={rx:.1f} cm, y={ry:.1f} cm, theta={theta:.1f} deg  |  "
        f"Garra: {world_snap['gripper']} deg  |  Entregas: {world_snap['deliveries'] or 'ninguna'}",
        (34, 452),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        detail_line[:115],
        (34, 484),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        _MUTED,
        1,
        cv2.LINE_AA,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def run_demo(
    shape: str = "cubo",
    color: str = "rojo",
    seed: int = 0,
    output_dir: Path = DEFAULT_OUTPUT,
    verify_stop: bool = True,
    timeout_s: float = 120.0,
) -> dict:
    """Ejecuta la demo completa sobre ``Application(simulation=True)``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []
    png_files: list[str] = []
    stages_visited: list[str] = []
    trail: list[tuple[float, float]] = []

    def emit(msg: str):
        log_lines.append(msg)
        print(msg)

    emit("=== DEMO REPRODUCIBLE DE SIMULACION E2E (M15) ===")
    emit("Rotulo: SIMULACION (NO es evidencia fisica; camara pinhole y clasificador simulado no-CNN).")
    emit(f"Figura: {shape} {color} | semilla={seed}")

    with tempfile.TemporaryDirectory() as temp:
        harness = _HeadlessSimApp(Path(temp))
        app = harness.app
        try:
            emit("[1/4] Aplicacion iniciada en modo simulacion (sin robot, sin red, sin dataset real).")
            started = time.monotonic()
            session = app.start_autonomy(
                "simulacion", confirmed=True, scenario="ciclo_feliz",
                shape=shape, color=color, seed=seed,
            )
            emit(f"[2/4] Sesion autonoma armada en simulacion (tabla={app.pulse_table.source}).")

            last_stage = None
            last_rec_count = 0
            capture_idx = 0

            def drain_records():
                nonlocal last_stage, last_rec_count, capture_idx
                recs = list(session.records)
                if len(recs) <= last_rec_count:
                    return
                new_recs = recs[last_rec_count:]
                last_rec_count = len(recs)
                for r in new_recs:
                    st = r.stage.value
                    if st != last_stage:
                        last_stage = st
                        stages_visited.append(st)
                        capture_idx += 1
                        ws = session.live.snapshot()
                        trail.append((ws["pose"][0], ws["pose"][1]))
                        d = r.decision
                        detail = (
                            f"Decision: {d.kind.value} | {d.reason}" if d is not None
                            else f"Notas: {', '.join(r.notes)}"
                        )
                        png_path = output_dir / f"etapa_{capture_idx:02d}_{st}.png"
                        render_stage_png(
                            st, capture_idx, session.live.latest_view(), ws, trail,
                            detail, app.pulse_table.source, png_path,
                        )
                        png_files.append(png_path.name)
                        emit(f"  -> Etapa {capture_idx:02d} [{st.upper()}]: {detail[:90]} (PNG: {png_path.name})")
                    elif r.outcome is not None:
                        o = r.outcome
                        ws = session.live.snapshot()
                        trail.append((ws["pose"][0], ws["pose"][1]))
                        if o.kind == "drive":
                            emit(f"     pulso {o.pattern} {o.ms} ms -> {o.status}")
                        elif o.servo is not None:
                            emit(f"     servo {o.servo.name} {o.servo.degrees} deg -> {o.status}")

            while not session.runner.terminal and time.monotonic() - started < timeout_s:
                drain_records()
                time.sleep(0.05)

            if not session.runner.terminal:
                app.emergency_stop("Tiempo maximo de demo agotado")
                session.runner.join(2.0)
            drain_records()

            elapsed = round(time.monotonic() - started, 2)
            snap = session.runner.snapshot()
            ws = session.live.snapshot()
            trail.append((ws["pose"][0], ws["pose"][1]))

            # Captura final si no se capturó aún la etapa terminal.
            final_st = snap["state"]
            if final_st != last_stage:
                capture_idx += 1
                png_path = output_dir / f"etapa_{capture_idx:02d}_{final_st}.png"
                render_stage_png(
                    final_st, capture_idx, session.live.latest_view(), ws, trail,
                    f"Final: {snap['state']} ({snap['finish_reason']})",
                    app.pulse_table.source, png_path,
                )
                png_files.append(png_path.name)

            emit(
                f"[3/4] Ciclo terminado: estado={snap['state']} motivo={snap['finish_reason']} "
                f"entregas={ws['deliveries']} duracion={elapsed}s"
            )

            # Comprobación explícita de STOP GLOBAL en una segunda sesión simulada.
            stop_check = {"ejecutado": False}
            if verify_stop:
                app.controller.tick()
                session2 = app.start_autonomy(
                    "simulacion", confirmed=True, scenario="ciclo_feliz",
                    shape=shape, color=color, seed=seed,
                )
                time.sleep(0.4)
                app.emergency_stop("Verificacion STOP global en demo M15")
                session2.runner.join(3.0)
                snap2 = session2.runner.snapshot()
                safety_session_after = app.dispatcher.safety.session
                stop_check = {
                    "ejecutado": True,
                    "runner_terminal": bool(session2.runner.terminal),
                    "estado_tras_stop": snap2["state"],
                    "sesion_desarmada": not safety_session_after,
                    "stops_en_mundo": session2.live.stops,
                    "ok": bool(
                        session2.runner.terminal
                        and not safety_session_after
                        and session2.live.stops >= 1
                    ),
                }
                emit(
                    f"[4/4] Verificacion STOP GLOBAL: terminal={stop_check['runner_terminal']} "
                    f"estado={stop_check['estado_tras_stop']} desarmada={stop_check['sesion_desarmada']} "
                    f"stops={stop_check['stops_en_mundo']} -> {'OK' if stop_check['ok'] else 'FALLO'}"
                )

            summary = {
                "evidencia": "simulacion",
                "rotulo": EVIDENCE_LABEL,
                "advertencia": (
                    "Demo reproducible en SIMULACION. No es evidencia fisica ni valida hardware real."
                ),
                "generado": datetime.now().astimezone().isoformat(timespec="seconds"),
                "comando": ".venv\\Scripts\\python.exe scripts\\demo_simulacion.py",
                "forma": shape,
                "color": color,
                "semilla": seed,
                "tabla_pulsos": {"source": app.pulse_table.source, "date": app.pulse_table.date},
                "duracion_s": elapsed,
                "etapas_visitadas": stages_visited,
                "capturas_png": png_files,
                "runner": {
                    "estado": snap["state"],
                    "motivo_final": snap["finish_reason"],
                    "envios": snap["submissions"],
                    "pulsos_por_etapa": snap["stage_pulses"],
                    "ms_por_etapa": snap["stage_ms"],
                },
                "patrones_aceptados": dict(Counter(
                    r.outcome.pattern for r in session.records
                    if r.outcome and r.outcome.kind == "drive" and r.outcome.accepted
                )),
                "entregas": {str(k): v for k, v in ws["deliveries"].items()},
                "verificacion_stop": stop_check,
            }

            (output_dir / "registro.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            (output_dir / "resumen.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            emit(f"Evidencias guardadas en: {output_dir}")
            return summary
        finally:
            harness.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shape", choices=SHAPES, default="cubo")
    parser.add_argument("--color", choices=COLORS, default="rojo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sin-stop", action="store_true", help="Omitir segunda sesión de verificación STOP")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    summary = run_demo(
        shape=args.shape,
        color=args.color,
        seed=args.seed,
        output_dir=args.output,
        verify_stop=not args.sin_stop,
    )
    ok = summary["runner"]["estado"] == "completado"
    if not args.sin_stop:
        ok = ok and bool(summary["verificacion_stop"].get("ok"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
