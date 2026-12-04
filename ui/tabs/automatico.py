"""Automático: visor protagonista y panel de autonomía (M6).

El panel muestra SOLO hechos de ``Application.autonomy_status``: etapa, razón,
salida difusa, presupuestos, procedencia, compuertas (en español) y el rótulo de
evidencia. Nunca ofrece el modo ``hardware`` ni muestra una forma o confianza sin
un ``TrackShape`` confirmado con modelo ("Sin modelo CNN"). Detener = STOP global.
"""

import math
import threading
import time
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from app.application import UI_AUTONOMY_MODES
from app.autonomy_integration import gate_text
from app.contracts import COLORS, SHAPES
from app.live_simulation import FRAME_PERIOD_S
from app.models import Frame
from simulation.scenarios import SCENARIOS
from ui import theme
from ui.components.widgets import (
    Badge, Card, EventLog, ScrollFrame, Video, button, confirm, label, set_value,
)

MODE_LABELS = {
    "off": "Apagado",
    "sombra": "Sombra (solo observa)",
    "simulacion": "Simulación",
    "propuesta": "Propuesta (aprobar cada acción)",
}
MODE_BY_LABEL = {text: mode for mode, text in MODE_LABELS.items()}
STAGE_TEXT = {
    "buscar": "Buscar", "reconocer": "Reconocer", "alinear": "Alinear",
    "aproximar": "Aproximar", "recoger": "Recoger", "transportar": "Transportar",
    "depositar": "Depositar", "verificar": "Verificar", "completado": "Completado",
    "abortado": "Abortado", "inactivo": "Inactivo", "pausado": "Pausado",
}
STAGE_STRIP = tuple((key, STAGE_TEXT[key]) for key in (
    "buscar", "reconocer", "alinear", "aproximar",
    "recoger", "transportar", "depositar", "verificar",
))
TERMINAL_RUNNER_STATES = ("completado", "abortado", "cancelado", "error")
START_CONFIRM = {
    "simulacion": ("Se armará una sesión AUTÓNOMA contra el firmware SIMULADO y se "
                   "ejecutará un ciclo en el mundo simulado (no es evidencia física)."
                   "\n\n¿Iniciar?"),
    "propuesta": ("Se armará una sesión AUTÓNOMA. Cada acción se mostrará como propuesta "
                  "y solo se ejecutará UN pulso por cada aprobación."
                  "\n\n¿Iniciar?"),
}
PAUSE_TOOLTIP = ("Sin pausa segura en esta versión: reanudar exigiría reverificar "
                 "percepción, armado y compuertas. Use Detener (STOP) y vuelva a iniciar.")
OBJECT_COLORS = {"rojo": theme.COLORS["danger"], "verde": theme.COLORS["success"],
                 "azul": theme.COLORS["primary"]}
TOP_VIEW_H = 150


SCHEMATIC_BGR = {"rojo": (72, 72, 195), "verde": (117, 133, 57), "azul": (168, 111, 66)}


def simulated_schematic(observation, percept, x_target, grip_roi):
    """Imagen BGR esquemática de UNA ``Observation`` simulada: cajas de las
    detecciones, marcadores, ROI de agarre y ``x_objetivo``. Es un dibujo de datos
    simulados (texto ASCII: OpenCV no dibuja acentos), no una imagen de cámara."""
    width, height = (int(v) for v in observation.dimensions)
    image = np.full((height, width, 3), (245, 240, 236), np.uint8)
    rx, ry, rw, rh = grip_roi
    cv2.rectangle(image, (int(rx * width), int(ry * height)),
                  (int((rx + rw) * width), int((ry + rh) * height)), (160, 160, 160), 1)
    cv2.line(image, (int(x_target * width), 0), (int(x_target * width), height),
             (190, 190, 190), 1)
    for detection in observation.objects:
        x, y, w, h = (int(v) for v in detection.box)
        cv2.rectangle(image, (x, y), (x + w, y + h),
                      SCHEMATIC_BGR.get(detection.color, (90, 90, 90)), -1)
        if detection.track_id is not None:
            cv2.putText(image, f"T{detection.track_id}", (x, max(10, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1)
    for marker in observation.markers:
        try:
            corners = np.array(marker.corners, np.int32).reshape(-1, 2)
        except (TypeError, ValueError):
            continue
        cv2.polylines(image, [corners], True, (40, 40, 40), 2)
        cv2.putText(image, f"ID {marker.id}", tuple(int(v) for v in corners[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 40, 40), 1)
    cv2.putText(image, "ESQUEMA SIMULADO - no es imagen de camara", (4, height - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (40, 90, 160), 1)
    return image


class Tooltip:
    """Ayuda emergente mínima (también sobre botones deshabilitados)."""

    def __init__(self, widget, text):
        self.widget, self.text, self.window = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _=None):
        if self.window is not None:
            return
        x = self.widget.winfo_rootx()
        y = self.widget.winfo_rooty() - 52
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry(f"+{x}+{max(0, y)}")
        tk.Label(self.window, text=self.text, wraplength=280, justify="left",
                 bg=theme.COLORS["surface"], fg=theme.COLORS["text_primary"],
                 relief="solid", borderwidth=1, font=theme.FONTS["small"],
                 padx=6, pady=4).pack()

    def hide(self, _=None):
        if self.window is not None:
            self.window.destroy()
            self.window = None


class AutomaticTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.main = ttk.Frame(self)
        self.main.grid(row=0, column=0, sticky="nsew")
        self.main.columnconfigure(0, weight=3, uniform="supervision")
        self.main.columnconfigure(1, weight=1, uniform="supervision")
        self.main.rowconfigure(0, weight=1)
        self.camera_card = Card(self.main, padding=8)
        self.camera_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.video = Video(
            self.camera_card.body,
            configure_camera=lambda: self.winfo_toplevel().navigate_config(
                "Conectividad"
            ),
        )
        self.video.pack(fill="both", expand=True)
        selector = ttk.Frame(self.video, style="Surface.TFrame")
        selector.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.view = tk.StringVar(value="Original")
        select = ttk.Combobox(
            selector,
            textvariable=self.view,
            values=["Original", "Procesada", "Máscara"],
            state="readonly",
            width=11,
        )
        select.pack(side="left")
        select.bind("<<ComboboxSelected>>", lambda e: self.select_view())
        self.mask = tk.StringVar(value="combinada")
        ttk.Combobox(
            selector,
            textvariable=self.mask,
            values=["combinada", "rojo", "verde", "azul"],
            state="readonly",
            width=11,
        ).pack(side="left", padx=4)
        self.expand_button = button(
            selector, "Ampliar", self.expand, style="Compact.TButton"
        )
        self.expand_button.pack(side="right")
        self.side = Card(self.main, padding=10)
        self.side.grid(row=0, column=1, sticky="nsew")
        tools = ttk.Frame(self.side.body, style="Surface.TFrame")
        tools.pack(fill="x", side="bottom", pady=(6, 0))
        button(tools, "Detalles técnicos", self.toggle_details,
               style="Compact.TButton").pack(fill="x", pady=2)
        # El panel se desplaza en ventanas compactas (sin recortar texto ni botones).
        self.side_scroll = ScrollFrame(self.side.body)
        self.side_scroll.canvas.configure(bg=theme.COLORS["surface"])
        self.side_scroll.body.configure(style="Surface.TFrame")
        self.side_scroll.pack(fill="both", expand=True)
        body = self.side_scroll.body
        label(body, "Autonomía", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        # Selector de modo: SIN "hardware" (se activa solo por archivo, fuera de la UI).
        row = ttk.Frame(body, style="Surface.TFrame")
        row.pack(fill="x", pady=(6, 2))
        label(row, "Modo").pack(side="left")
        self.mode_var = tk.StringVar(value=MODE_LABELS["off"])
        self.mode_select = ttk.Combobox(
            row, textvariable=self.mode_var, values=[MODE_LABELS[m] for m in UI_AUTONOMY_MODES],
            state="readonly", width=24,
        )
        self.mode_select.pack(side="right")
        self.mode_select.bind("<<ComboboxSelected>>", lambda e: self.select_mode())
        # Opciones del mundo simulado (solo con la aplicación en simulación).
        self.sim_options = ttk.Frame(body, style="Surface.TFrame")
        self.shape_var = tk.StringVar(value="cubo")
        self.color_var = tk.StringVar(value="rojo")
        self.scenario_var = tk.StringVar(value="ciclo_feliz")
        for text, var, values, width in (
            ("Figura", self.shape_var, SHAPES, 17),
            ("Color", self.color_var, COLORS, 17),
            ("Escenario", self.scenario_var, sorted(SCENARIOS), 17),
        ):
            line = ttk.Frame(self.sim_options, style="Surface.TFrame")
            line.pack(fill="x", pady=1)
            label(line, text, style="Muted.TLabel").pack(side="left")
            ttk.Combobox(line, textvariable=var, values=list(values), state="readonly",
                         width=width).pack(side="right")
        if app.config["simulation"]:
            self.sim_options.pack(fill="x", pady=(2, 4))
        self.evidence = Badge(body, "Autonomía apagada", "neutral")
        self.evidence.pack(anchor="w", pady=(4, 6))
        self.stage_strip = ttk.Frame(body, style="Surface.TFrame")
        self.stage_strip.pack(fill="x", pady=(0, 6))
        self.stage_labels = {}
        for i, (stage, text) in enumerate(STAGE_STRIP):
            cell = tk.Label(self.stage_strip, text=text, font=theme.FONTS["small"],
                            bg=theme.COLORS["surface_secondary"],
                            fg=theme.COLORS["muted_text"], padx=3, pady=1)
            cell.grid(row=i // 4, column=i % 4, sticky="ew", padx=1, pady=1)
            self.stage_strip.columnconfigure(i % 4, weight=1)
            self.stage_labels[stage] = cell
        self.context = tk.StringVar(value="Sin observación vigente")
        self.context_label = label(body, textvariable=self.context, wraplength=230,
                                   justify="left")
        self.context_label.pack(anchor="w", fill="x", pady=(0, 6))
        self.status_var = tk.StringVar(value="Autonomía apagada.")
        self.status_label = label(body, textvariable=self.status_var, wraplength=230,
                                  justify="left", style="Muted.TLabel")
        self.status_label.pack(anchor="w", fill="x")
        label(body, "Compuertas", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
        self.gates_var = tk.StringVar(value="")
        self.gates_label = label(body, textvariable=self.gates_var, wraplength=230,
                                 justify="left", style="Muted.TLabel")
        self.gates_label.pack(anchor="w", fill="x")
        # Propuesta: UNA acción concreta por aprobación (un solo uso, con caducidad).
        self.proposal_box = ttk.Frame(body, style="Surface.TFrame")
        self.proposal_box.pack(fill="x", pady=(8, 0))
        self.proposal_var = tk.StringVar(value="")
        label(self.proposal_box, textvariable=self.proposal_var, wraplength=230,
              justify="left").pack(anchor="w", fill="x")
        buttons = ttk.Frame(self.proposal_box, style="Surface.TFrame")
        buttons.pack(fill="x", pady=(2, 0))
        self.approve = button(buttons, "Aprobar", lambda: self.answer_proposal(True),
                              style="Compact.TButton", state="disabled")
        self.approve.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.reject = button(buttons, "Rechazar", lambda: self.answer_proposal(False),
                             style="Compact.TButton", state="disabled")
        self.reject.pack(side="left", fill="x", expand=True, padx=(2, 0))
        # Vista cenital SOLO del mundo simulado (verdad terreno simulada).
        self.top_view = tk.Canvas(body, height=TOP_VIEW_H, highlightthickness=1,
                                  highlightbackground=theme.COLORS["border"],
                                  bg=theme.COLORS["surface_secondary"])
        self.details = Card(self, padding=6)
        self.details.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.details.grid_remove()
        self.detail_var = tk.StringVar()
        label(
            self.details.body,
            textvariable=self.detail_var,
            style="Muted.TLabel",
            wraplength=950,
        ).pack(anchor="w")
        self.log = EventLog(self.details.body, height=2)
        self.log.pack(fill="both", expand=True)
        self.log.append("SISTEMA", "Autonomía apagada hasta elegir un modo.")
        bottom = ttk.Frame(self)
        bottom.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        bottom.columnconfigure(0, weight=1)
        self.cycle_var = tk.StringVar(value="Sin ciclo autónomo")
        self.cycle = label(bottom, textvariable=self.cycle_var, style="Muted.TLabel")
        self.cycle.grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(bottom)
        actions.grid(row=0, column=1, sticky="e")
        self.start = button(actions, "Iniciar", self.start_cycle, state="disabled")
        self.start.pack(side="left", padx=3)
        # Pausar: el Runner (M5) no tiene una pausa con semántica segura (reanudar
        # exigiría reverificar percepción, armado y compuertas). Deshabilitado.
        self.pause = button(actions, "Pausar", state="disabled")
        self.pause.pack(side="left", padx=3)
        Tooltip(self.pause, PAUSE_TOOLTIP)
        self.stop = button(actions, "Detener", self.emergency_stop, style="Danger.TButton")
        self.stop.pack(side="left")
        self.expanded = False
        self.busy = False  # una operación de autonomía en un hilo propio
        self._status_dirty = True
        self._last_status = 0.0
        self._proposal_id = None
        self._answered = set()
        self._last_finish = None
        self._showing_target = False  # el panel de autonomía rige el texto del objetivo

    # -- autonomía -------------------------------------------------------------

    def cnn_text(self):
        """E4 (M2): estado de la CNN sin inventar clase ni confianza."""
        provider = getattr(self.app, "shape_provider", None)
        if getattr(provider, "source", None) != "cnn":
            return "Sin modelo CNN"
        tag = " · modelo exploratorio" if getattr(provider, "exploratory", False) else ""
        kind = " · forma y color" if getattr(provider, "has_color", False) else ""
        return f"CNN {provider.model.version}{kind}{tag} (clasifica durante la autonomía)"

    def target_shape_text(self, shape_text, track_id=None):
        """E4 (M2): rotula «modelo exploratorio» la forma que viene del modelo real.

        M2d: con un modelo de forma y color, la etiqueta compuesta del consenso
        («cubo rojo (CNN, exploratorio)») y el acuerdo con HSV del proveedor.
        """
        provider = getattr(self.app, "shape_provider", None)
        if (
            track_id is not None
            and getattr(provider, "source", None) == "cnn"
            and getattr(provider, "has_color", False)
        ):
            text = provider.track_text(track_id)
            if text:
                return text
        if (
            getattr(provider, "source", None) == "cnn"
            and getattr(provider, "exploratory", False)
            and shape_text.endswith(f"CNN {provider.model.version}")
        ):
            return f"{shape_text} · modelo exploratorio"
        return shape_text

    def selected_mode(self):
        return MODE_BY_LABEL.get(self.mode_var.get(), "off")

    def _background(self, name, work):
        """Ejecuta ``work`` fuera del hilo de Tk; cualquier error ⇒ evento claro."""
        if self.busy:
            return False
        self.busy = True
        self.refresh_buttons()

        def task():
            try:
                work()
            except Exception as exc:  # noqa: BLE001 - nunca romper la UI
                self.app.event("error", f"{name}: {exc}")
            finally:
                self.busy = False
                self._status_dirty = True

        threading.Thread(target=task, name=f"ui-{name}", daemon=True).start()
        return True

    def select_mode(self):
        mode = self.selected_mode()
        self._background("Modo de autonomía", lambda: self.app.select_autonomy_mode(mode))

    def start_cycle(self):
        mode = self.selected_mode()
        if mode == "off":
            return
        confirmed = False
        if mode in ("simulacion", "propuesta"):
            text = START_CONFIRM[mode]
            if self.app.config["simulation"] is not True:
                text += "\n\nAplicación con robot REAL: compruebe el área y tenga el STOP a mano."
            confirmed = confirm("Iniciar autonomía", text, parent=self) is True
            if not confirmed:
                self.app.event("info", "Inicio de autonomía cancelado por el operador")
                return
        options = {}
        if self.app.config["simulation"]:
            options = dict(shape=self.shape_var.get(), color=self.color_var.get(),
                           scenario=self.scenario_var.get())
        self._background("Inicio de autonomía", lambda: self.app.start_autonomy(
            mode, confirmed=confirmed, **options))

    def emergency_stop(self):
        """Detener = STOP global (siempre operativo; no espera a ningún hilo)."""
        self.app.emergency_stop("STOP del operador (Automático)")
        self._status_dirty = True

    def answer_proposal(self, approve):
        proposal_id = self._proposal_id
        if proposal_id is None:
            return
        controller = self.app.controller
        ok = (controller.approve_proposal(proposal_id) if approve
              else controller.reject_proposal(proposal_id))
        self._answered.add(proposal_id)  # un solo uso: no se vuelve a ofrecer
        self._proposal_id = None
        self.approve.state(["disabled"])
        self.reject.state(["disabled"])
        if not ok:
            self.app.event("info", "La propuesta ya no estaba vigente (sin efecto)")
        self._status_dirty = True

    def autonomy_changed(self):
        """Evento ``autonomy`` de la cola de la aplicación (registro del Runner)."""
        self._status_dirty = True

    def refresh_buttons(self, status=None):
        runner = (status or {}).get("runner")
        active = runner is not None and runner.get("state") not in TERMINAL_RUNNER_STATES
        can_start = (
            not self.busy and not active and self.selected_mode() != "off"
            and status is not None and not status["gates"]["blockers"]
        )
        self.start.state(["!disabled"] if can_start else ["disabled"])
        self.mode_select.state(["disabled"] if self.busy or active else ["!disabled"])

    def refresh_autonomy(self, force=False):
        """Actualiza el panel con ``Application.autonomy_status`` (solo hechos)."""
        now = time.monotonic()
        if not force and not self._status_dirty and now - self._last_status < 0.5:
            return
        if not force and now - self._last_status < 0.15:
            return
        self._status_dirty = False
        self._last_status = now
        try:
            status = self.app.autonomy_status()
            self._render(status)
        except Exception as exc:  # noqa: BLE001 - la UI no cae por el panel
            set_value(self.status_var, f"Estado de autonomía no disponible ({exc})")
            self.start.state(["disabled"])

    def _render(self, status):
        session = status["session"]
        runner = status["runner"]
        last = status["last"]
        mode = status["mode"]
        # Rótulo de evidencia: nunca se presenta la simulación como física.
        if session is not None and session["provenance"] == "simulacion":
            self.evidence.set("SIMULACIÓN · no es evidencia física", "warning")
        elif mode == "off":
            self.evidence.set("Autonomía apagada", "neutral")
        elif mode == "sombra":
            self.evidence.set("Sombra · solo observa, sin órdenes", "primary")
        else:
            self.evidence.set(f"Modo {MODE_LABELS.get(mode, mode)}", "primary")
        stage = (last or {}).get("stage") if runner else None
        for key, cell in self.stage_labels.items():
            current = key == stage
            cell.configure(
                bg=theme.COLORS["primary"] if current else theme.COLORS["surface_secondary"],
                fg="#FFFFFF" if current else theme.COLORS["muted_text"],
            )
        lines = []
        if runner is None:
            lines.append("Sin ciclo autónomo en esta sesión.")
        else:
            lines.append(f"Runner: {runner['state']}"
                         + (f" · {runner['finish_reason']}" if runner["finish_reason"] else ""))
            lines.append(f"Envíos: {runner['submissions']} · etapa: "
                         f"{runner['stage_pulses'].get(stage, 0) if stage else 0} pulsos / "
                         f"{runner['stage_ms'].get(stage, 0) if stage else 0} ms")
        if last is not None:
            if last["reason"]:
                lines.append(f"Última razón: {last['reason']}")
            if last["fuzzy_status"]:
                motion = (f"{last['pattern']} {last['ms']} ms" if last["pattern"]
                          else "sin pulso")
                lines.append(f"Difusa: {last['fuzzy_status']} → {motion}")
            if last["outcome"]:
                lines.append(f"Resultado: {last['outcome']} (evidencia {last['evidence']})")
            notes = [n for n in last["notes"] if n == "retroalimentacion_no_calibrada"]
            if notes:
                lines.append(gate_text(notes[0]))
        if session is not None:
            lines.append(f"Procedencia: {session['provenance']}")
            if session["error"]:
                lines.append(f"Inicio fallido: {session['error']}")
        lines.append(f"Tabla de pulsos: {status['pulse_table'] or 'sin tabla medida'}")
        lines.append("P0: " + ("contenido (bandera privada)" if status["p0"][0]
                               else "abierto, sin diagnosticar"))
        set_value(self.status_var, "\n".join(lines))
        target = status["target"]
        if session is not None and target is not None:
            shape_text = self.target_shape_text(target.get("shape_text", "Sin objetivo a la vista"),
                                                target.get("track_id"))
            text = [f"Objetivo: {shape_text}"]
            if "track_id" in target:
                text.append(f"Seguimiento {target['track_id']} · {target['color']} · "
                            f"ex {target['ex']:+.2f} · tamaño {target['size_norm']:.2f}")
            if "marker_id" in target:
                text.append(f"Marcador {target['marker_id']} ({target['station']}) · "
                            f"ex {target['marker_ex']:+.2f}")
            set_value(self.context, "\n".join(text))
        self._showing_target = session is not None and target is not None
        gates = status["gates"]
        gate_lines = [f"✕ {gate_text(c)}" for c in gates["blockers"]]
        gate_lines += [f"• {gate_text(c)} (se comprueba al iniciar)" for c in gates["at_start"]]
        gate_lines += [f"! {gate_text(c)}" for c in gates["warnings"]]
        if session is not None and session["provenance"] == "simulacion":
            gate_lines.append(f"! {gate_text('retroalimentacion_no_calibrada')}")
        set_value(self.gates_var, "\n".join(gate_lines) or "Sin bloqueos para este modo.")
        self._render_proposal()
        self._render_world(status["world"])
        if runner is not None:
            set_value(self.cycle_var, f"Ciclo {last['cycle'] if last else 0} · "
                                      f"{STAGE_TEXT.get(stage, stage or 'sin etapa')}")
            finish = (runner["state"], runner["finish_reason"])
            if runner["state"] in TERMINAL_RUNNER_STATES and finish != self._last_finish:
                self._last_finish = finish
                self.log.append("AUTONOMÍA", f"{finish[0]}: {finish[1]}")
        self.refresh_buttons(status)

    def _render_proposal(self):
        proposal = self.app.controller.pending_proposal()
        if proposal is None or proposal.id in self._answered:
            self._proposal_id = None
            set_value(self.proposal_var, "")
            self.approve.state(["disabled"])
            self.reject.state(["disabled"])
            return
        action = (f"{proposal.pattern} {proposal.ms} ms" if proposal.kind == "drive"
                  else f"{proposal.kind} {proposal.servo.name} {proposal.servo.degrees}°"
                  if proposal.servo else proposal.kind)
        remaining = max(0.0, proposal.expires_at - time.monotonic())
        set_value(self.proposal_var, f"Propuesta ({STAGE_TEXT.get(proposal.stage.value, '')}): "
                                     f"{action}\n{proposal.reason} · caduca en {remaining:.0f} s")
        self._proposal_id = proposal.id
        self.approve.state(["!disabled"])
        self.reject.state(["!disabled"])

    def _render_world(self, world):
        canvas = self.top_view
        if world is None:
            if canvas.winfo_manager():
                canvas.pack_forget()
            return
        if not canvas.winfo_manager():
            canvas.pack(fill="x", pady=(8, 0))
        canvas.delete("all")
        width = max(120, canvas.winfo_width())
        points = [(x, y) for _, _, x, y in world["stations"]]
        points += [(o[3], o[4]) for o in world["objects"]]
        points.append(world["pose"][:2])
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 0.5) * 1.15
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        scale = min(width, TOP_VIEW_H) / span

        def to_px(x, y):
            return width / 2 + (x - cx) * scale, TOP_VIEW_H / 2 - (y - cy) * scale

        for _, name, x, y in world["stations"]:
            px, py = to_px(x, y)
            canvas.create_rectangle(px - 5, py - 5, px + 5, py + 5,
                                    outline=theme.COLORS["primary"])
            canvas.create_text(px, py + 11, text=name.split()[0], fill=theme.MUTED,
                               font=theme.FONTS["small"])
        for _, shape, color, x, y, state, hidden in world["objects"]:
            if state == "garra" or hidden:
                continue
            px, py = to_px(x, y)
            fill = OBJECT_COLORS.get(color, theme.MUTED)
            canvas.create_oval(px - 4, py - 4, px + 4, py + 4, fill=fill, outline="")
        x, y, theta = world["pose"]
        px, py = to_px(x, y)
        rad = math.radians(theta)
        canvas.create_oval(px - 7, py - 7, px + 7, py + 7, outline=theme.COLORS["text_primary"])
        canvas.create_line(px, py, px + 12 * math.cos(rad), py - 12 * math.sin(rad),
                           fill=theme.COLORS["text_primary"], width=2)
        canvas.create_text(4, 4, anchor="nw", text="Vista cenital simulada",
                           fill=theme.MUTED, font=theme.FONTS["small"])

    def select_view(self):
        self.video.processed = self.view.get() != "Original"
        self.video.empty_state = None

    def toggle_details(self):
        if self.details.winfo_manager():
            self.details.grid_remove()
        else:
            self.details.grid()

    def expand(self):
        self.expanded = not self.expanded
        if self.expanded:
            self.side.grid_remove()
            self.main.columnconfigure(1, weight=0, minsize=0, uniform="")
            self.main.columnconfigure(0, weight=1, uniform="")
        else:
            self.side.grid()
            self.main.columnconfigure(0, weight=3, uniform="supervision")
            self.main.columnconfigure(1, weight=1, uniform="supervision")
        self.expand_button.configure(text="Restaurar" if self.expanded else "Ampliar")

    def _show_schematic(self, snap, live):
        """Con un ciclo en el mundo simulado: esquema de las detecciones SIMULADAS
        (la cámara simulada no produce imagen). Rotulado; nunca es video real."""
        try:
            view = live.latest_view()
        except Exception:  # noqa: BLE001 - el visor no debe romper la UI
            view = (None,)
        if view[0] is None:
            return False
        obs = view[0]
        frame = Frame(obs.frame_id, obs.received_at, simulated_schematic(*view),
                      1.0 / FRAME_PERIOD_S, f"{obs.generation}:esquema", "simulacion")
        self.video.processed = False
        self.video.update_frame(dict(snap, frame=frame, fresh=True, status="simulacion",
                                     age_s=max(0.0, time.monotonic() - obs.received_at)))
        set_value(self.video.metrics,
                  f"ESQUEMA SIMULADO (no es imagen de cámara) · fotograma #{obs.frame_id} · "
                  f"{len(obs.objects)} detecciones · {len(obs.markers)} marcadores")
        return True

    def update_video(self, snap):
        from ui.video_source import original_snapshot
        self.video.diagnostics = getattr(self.app.camera, 'diagnostics', None)

        session = self.app.autonomy_session
        if session is not None and session.live is not None and session.live.alive:
            if self._show_schematic(snap, session.live):
                return
        v = self.app.vision.snapshot()
        r = v["result"]
        mode = self.view.get()
        if mode == "Original":
            view = original_snapshot(self.app, snap)
            self.video.processed = False
            self.video.update_frame(view)
            if snap["fresh"]:
                f = snap["frame"]
                image = view["frame"].image
                set_value(
                    self.video.metrics,
                    f"Recibida {f.image.shape[1]} × {f.image.shape[0]} · Vista {image.shape[1]} × {image.shape[0]} · {f.fps:.1f} FPS · #{f.id} · {f.source}",
                )
        if r is None:
            if mode != "Original":
                self.video.update_frame(dict(snap, frame=None, fresh=False))
            if self._showing_target:
                return
            set_value(
                self.context,
                "Sin observación vigente\n\nDestino sin determinar\nAcción: ninguna\nClasificadas: sin contador",
            )
            return
        o = r.observation
        mode = self.view.get()
        image = (
            r.normalized
            if mode == "Original"
            else (
                cv2.cvtColor(r.masks[self.mask.get()], cv2.COLOR_GRAY2BGR)
                if mode == "Máscara"
                else r.overlay
            )
        )
        f = Frame(
            r.frame.id,
            r.frame.received_at,
            image,
            r.frame.fps,
            r.frame.generation + mode + self.mask.get() + str(o.vision_revision),
            r.frame.source,
        )
        self.video.processed = False
        if mode != "Original":
            self.video.update_frame(
                dict(
                    snap,
                    frame=f,
                    fresh=True,
                    age_s=time.monotonic() - f.received_at,
                    status=f.source,
                )
            )
        h, w = r.frame.image.shape[:2]
        if mode != "Original":
            set_value(
                self.video.metrics,
                f"Recibida {w} × {h} · Vista {image.shape[1]} × {image.shape[0]} · {f.fps:.1f} FPS · #{f.id} · {f.source}",
            )
        target = o.target
        if self._showing_target:
            return
        set_value(
            self.context,
            f'{o.tracking_state}\n\n{target.color.capitalize()+" — "+self.cnn_text() if target else "Sin objetivo confirmado"}\nSeguimiento: {o.track_id or "sin ID"}\nDestino: sin determinar\nAcción: ninguna\nClasificadas: sin contador',
        )
        self.context_label.configure(wraplength=max(100, self.side.winfo_width() - 28))

    def refresh(self, metrics):
        comm = self.app.dispatcher.communication_snapshot()
        network = (
            f'Comunicación: {comm["state"]} · fallos/consecutivos {comm["errors"]}/{comm["consecutive_errors"]} · reconexiones {comm["reconnections"]}\n'
            f'STOP: {comm["stop_state"]} · remoto: {comm["remote_state"]} · último fallo: {comm["last_failure"] or "ninguno"}'
        )
        v = self.app.vision.snapshot()
        r = v["result"]
        if not r:
            set_value(
                self.detail_var,
                f"Sin percepción vigente. {self.cnn_text()}. Difusa y heurística: ver panel Autonomía.\n"
                + network,
            )
            return
        o = r.observation
        objects = (
            "; ".join(
                f"{x.color} caja={x.box} c=({x.centroid[0]:.0f},{x.centroid[1]:.0f}) área={x.area:.0f} errorX={x.error_x:+.2f}"
                for x in o.objects[:6]
            )
            or "ninguno"
        )
        set_value(
            self.detail_var,
            f"Objetos ({len(o.objects)}): {objects}\nMarcadores: "
            + ", ".join(f'{m.id}: {m.station or "desconocido"}' for m in o.markers)
            + f'\nRecepción {r.frame.fps:.1f} FPS · proceso {v["fps"]:.1f} FPS / {o.processing_ms:.1f} ms · edad {(time.monotonic()-r.frame.received_at)*1000:.0f} ms · HTTP p95 {metrics["p95"]} ms · errores visión {v["errors"]}\n{self.cnn_text()}. Difusa y heurística: ver panel Autonomía.',
        )
