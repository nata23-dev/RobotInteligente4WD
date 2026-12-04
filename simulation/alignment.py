"""Alineación angular aislada en simulación (módulo M10). Evidencia de SIMULACIÓN.

Reproduce, sin hilos ni reloj real, el lazo de la etapa ALINEAR tal como lo
ejecutan el Runner (M5) y la heurística (M4): observar ``ex`` → difusa (M3,
perfil ``alineacion``, solo giros) → **un pulso** aplicado al mundo simulado
(``World.apply_drive``, efecto tomado de la tabla de pulsos que se le pase) →
observar de nuevo. Sale cuando ``|ex| ≤ ex_tolerance`` (regla de la heurística;
tras una ``zona_muerta`` de la difusa la banda se amplía ``no_motion_factor``
veces, igual que M4) o al agotar los pulsos.

Geometría FICTICIA de ``simulation/camera.py``: cámara en el centro de giro,
campo horizontal ``hfov_deg`` (60° por defecto), ``ex = −(izq/adelante)/tan(HFOV/2)``
con ``x_target`` = 0,5 y ruido de píxel opcional. El robot real gira alrededor
de su centro con la cámara adelantada: esta simulación no lo modela.

**Limitación sobre la no linealidad medida:** ``PulseTable.predict`` interpola
linealmente ENTRE los puntos medidos (50, 100, 200 y 380 ms). La pérdida de
eficacia del pulso corto (≈ 0,18–0,20 °/ms a 50 ms frente a ≈ 0,23 °/ms a
100–380 ms) solo se refleja en esos puntos; el punto de 200 ms es una cota
inferior (la operadora indicó que «se pasa un poco») y el de 350 ms («falta un
poco») no tiene cifra, así que no está en la tabla. El ruido usa el ``std`` de
la tabla (+5 % relativo).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

from app.contracts import FuzzyInput, LastMotion, MotionCaps
from app.motion_policy import ROTATION_PATTERNS, ex_to_deg
from simulation.world import SimObject, World


@dataclass(frozen=True)
class AlignmentRun:
    theta0_deg: float
    seed: int
    converged: bool
    reason: str
    pulses: int
    sign_flips: int
    final_deg: float
    final_ex: float
    trace: tuple = field(default=(), repr=False)  # ((ex_antes, patrón, ms, ex_después), ...)


def _ex(world: World, hfov_deg: float, rng, pixel_noise: float, width: int) -> float:
    obj = world.objects[0]
    forward, left = world.relative(obj.x, obj.y)
    if forward <= 0:
        return 2.0 if left < 0 else -2.0
    ex = -(left / forward) / math.tan(math.radians(hfov_deg) / 2.0)
    if pixel_noise:
        ex += rng.gauss(0.0, pixel_noise) / (width / 2.0)
    return max(-2.0, min(2.0, ex))


def run_alignment(theta0_deg, *, table, fuzzy, ex_tolerance, max_ms=200, hfov_deg=60.0,
                  distance_cm=60.0, seed=0, noise_frac=0.05, pixel_noise=0.3, width=320,
                  max_pulses=20, no_motion_factor=2.0, max_no_motion=4) -> AlignmentRun:
    """Una alineación desde ``theta0_deg`` (positivo: objeto a la izquierda)."""
    t = math.radians(theta0_deg)
    world = World(objects=[SimObject(1, "cubo", "rojo", distance_cm * math.cos(t),
                                     distance_cm * math.sin(t))],
                  stations=[], seed=seed, table=table, noise_frac=noise_frac)
    rng = random.Random(seed + 104729)
    caps = MotionCaps(int(max_ms), ROTATION_PATTERNS)
    mins = {p: table.min_effective_ms(p) for p in ROTATION_PATTERNS
            if table.min_effective_ms(p) is not None}
    tolerance, last, no_motion, pulses = ex_tolerance, None, 0, 0
    exs, trace = [], []
    reason = "presupuesto_de_pulsos_agotado"
    converged = False
    while True:
        ex = _ex(world, hfov_deg, rng, pixel_noise, width)
        exs.append(ex)
        if abs(ex) <= tolerance:
            converged, reason = True, ("alineado" if tolerance == ex_tolerance
                                       else "alineado_banda_ampliada")
            break
        if pulses >= max_pulses:
            break
        out = fuzzy(FuzzyInput("alineacion", ex, None, caps, mins, last))
        if out.status != "mover":
            no_motion += 1
            if out.status == "zona_muerta":
                tolerance = ex_tolerance * no_motion_factor
            if no_motion > max_no_motion:
                reason = f"difusa_sin_movimiento_repetido:{out.status}"
                break
            continue
        no_motion = 0
        pattern, ms = out.motion.pattern, out.motion.ms
        world.apply_drive(pattern, ms)
        pulses += 1
        after = _ex(world, hfov_deg, rng, pixel_noise, width)
        last = LastMotion(pattern, ms, ex, after, None, None)
        trace.append((round(ex, 4), pattern, ms, round(after, 4)))
    flips = sum(1 for a, b in zip(exs, exs[1:]) if a * b < 0)
    obj = world.objects[0]
    forward, left = world.relative(obj.x, obj.y)
    final_deg = math.degrees(math.atan2(left, forward))
    return AlignmentRun(float(theta0_deg), seed, converged, reason, pulses, flips,
                        round(final_deg, 3), round(exs[-1], 4), tuple(trace))


def sweep(thetas, seeds, **kwargs) -> list:
    return [run_alignment(theta, seed=seed, **kwargs) for theta in thetas for seed in seeds]


def summarize(runs, hfov_deg=60.0) -> dict:
    """Resumen agregado de un barrido (para evidencias)."""
    n = len(runs)
    converged = [r for r in runs if r.converged]
    oscillating = [r for r in runs if r.sign_flips >= 2]
    return {
        "corridas": n,
        "convergen": len(converged),
        "no_convergen": n - len(converged),
        "con_oscilacion_(>=2_cambios_de_signo)": len(oscillating),
        "max_cambios_de_signo": max((r.sign_flips for r in runs), default=0),
        "max_pulsos": max((r.pulses for r in runs), default=0),
        "media_pulsos": round(sum(r.pulses for r in runs) / n, 3) if n else None,
        "max_error_final_deg": max((abs(r.final_deg) for r in converged), default=None),
        "motivos": sorted({r.reason for r in runs}),
        "ex_a_grados_hfov": hfov_deg,
        "ejemplo_ex_0_15_en_grados": round(ex_to_deg(0.15, hfov_deg), 3),
    }
