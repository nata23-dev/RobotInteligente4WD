"""Aplicación Tkinter independiente para anotar cajas verdad-terreno (M18).

Uso:
    C:\\RobotInteligente4WD\\.venv\\Scripts\\python.exe tools\\anotador_cajas\\anotador.py ^
        --muestra evidencias\\fase18_anotaciones\\muestra_anotacion.json ^
        --dataset-root C:\\RobotInteligente4WD_wt\\Datos\\dataset ^
        --salida evidencias\\fase18_anotaciones\\anotaciones.jsonl

Nunca escribe dentro de ``dataset/`` ni ``metadata/``. Guarda de forma atómica y
reanuda automáticamente en la primera foto pendiente.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.anotador_cajas.modelo import (  # noqa: E402
    AnnotationStore,
    Viewport,
    load_oriented_bgr,
    move_box_norm,
    resize_box_norm,
)
from tools.anotador_cajas.muestra import load_manifest  # noqa: E402

# Paleta clara y legible para sesiones largas de anotación
BG_MAIN = "#F4F6F9"
BG_CARD = "#FFFFFF"
BG_CANVAS = "#E5E9F0"
FG_PRIMARY = "#1E293B"
FG_SECONDARY = "#475569"
ACCENT_BLUE = "#2563EB"
ACCENT_GREEN = "#15803D"
ACCENT_AMBER = "#B45309"
ACCENT_RED = "#B91C1C"
BORDER_SUBTLE = "#CBD5E1"

HANDLE_RADIUS = 6
HANDLE_CURSORS = {
    "nw": "size_nw_se",
    "se": "size_nw_se",
    "ne": "size_ne_sw",
    "sw": "size_ne_sw",
    "n": "size_ns",
    "s": "size_ns",
    "e": "size_we",
    "w": "size_we",
}


class AnotadorCajasApp(tk.Tk):
    """Ventana principal del anotador de cajas en Tkinter."""

    def __init__(self, manifest_path: Path, dataset_root: Path, output_path: Path):
        super().__init__()
        self.title("Anotador de cajas — Robot Inteligente 4WD (M18)")
        self.configure(bg=BG_MAIN)
        self.geometry("1120x780")
        self.minsize(880, 620)

        self.manifest_path = Path(manifest_path)
        self.dataset_root = Path(dataset_root)
        self.output_path = Path(output_path)

        manifest = load_manifest(self.manifest_path)
        self.items: list[dict] = manifest["items"]
        if not self.items:
            raise ValueError("El manifiesto no contiene fotos para anotar.")

        self.store = AnnotationStore(self.output_path, dataset_root=self.dataset_root)
        self.index = self.store.first_pending_index(self.items)

        # Estado de la foto actual
        self.current_bgr = None
        self.current_rgb_pil = None
        self.tk_image = None
        self.viewport: Viewport | None = None
        self.current_box: tuple[float, float, float, float] | None = None
        self.current_state: str | None = None  # "caja", "sin_figura", "dudosa", None
        self.undo_stack: list[tuple[str | None, tuple[float, float, float, float] | None]] = []

        # Estado del ratón
        self.drag_mode: str | None = None  # "draw" | "move" | "resize:<handle>"
        self.drag_start_canvas: tuple[float, float] = (0.0, 0.0)
        self.drag_start_box: tuple[float, float, float, float] | None = None

        self.autosave_var = tk.BooleanVar(value=True)
        self.status_msg = tk.StringVar(value="Listo para anotar.")
        self.progress_var = tk.StringVar(value="")
        self.photo_info_var = tk.StringVar(value="")
        self.badge_var = tk.StringVar(value="Sin anotar")

        self._build_ui()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if self.store.corrupt_lines > 0:
            self.status_msg.set(
                f"Aviso: se ignoraron {self.store.corrupt_lines} línea(s) incompleta(s) al reanudar."
            )

        self.after(60, lambda: self._load_index(self.index))

    def _build_ui(self) -> None:
        # Barra superior: instrucciones claras
        header = tk.Frame(self, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        header.pack(fill=tk.X, padx=12, pady=(10, 6))

        tk.Label(
            header,
            text="Instrucción: rodea toda la figura, incluida su base visible, sin incluir sombra.",
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=14, pady=(8, 2))

        tk.Label(
            header,
            text=(
                "Ratón: arrastra para dibujar una caja · arrastra el interior para moverla · "
                "arrastra los cuadrados blancos para ajustar los bordes."
            ),
            bg=BG_CARD,
            fg=FG_SECONDARY,
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill=tk.X, padx=14, pady=(0, 8))

        # Barra de progreso e información de la foto
        info_bar = tk.Frame(self, bg=BG_MAIN)
        info_bar.pack(fill=tk.X, padx=12, pady=(0, 6))

        tk.Label(
            info_bar,
            textvariable=self.progress_var,
            bg=BG_MAIN,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)

        self.badge_label = tk.Label(
            info_bar,
            textvariable=self.badge_var,
            bg="#E2E8F0",
            fg=FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=2,
        )
        self.badge_label.pack(side=tk.LEFT, padx=12)

        tk.Label(
            info_bar,
            textvariable=self.photo_info_var,
            bg=BG_MAIN,
            fg=FG_SECONDARY,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        # Área central: lienzo + panel lateral
        body = tk.Frame(self, bg=BG_MAIN)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        self.canvas = tk.Canvas(
            body,
            bg=BG_CANVAS,
            highlightthickness=1,
            highlightbackground=BORDER_SUBTLE,
            cursor="crosshair",
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.canvas.bind("<Motion>", self._on_mouse_move)

        # Panel lateral derecho con acciones y atajos
        side = tk.Frame(
            body,
            bg=BG_CARD,
            width=265,
            highlightbackground=BORDER_SUBTLE,
            highlightthickness=1,
        )
        side.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        side.pack_propagate(False)

        tk.Label(
            side,
            text="Acciones",
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(12, 6))

        self._make_button(
            side,
            "Guardar y siguiente  (→ / Enter)",
            self._next_and_save,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
        )
        self._make_button(
            side,
            "Foto anterior  (←)",
            self._prev_photo,
            bg="#E2E8F0",
            fg=FG_PRIMARY,
        )
        self._make_button(
            side,
            "Ir a siguiente sin anotar",
            self._jump_next_pending,
            bg="#EFF6FF",
            fg=ACCENT_BLUE,
        )

        ttk.Separator(side, orient="horizontal").pack(fill=tk.X, padx=12, pady=10)

        tk.Label(
            side,
            text="Casos especiales",
            bg=BG_CARD,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(0, 6))

        self._make_button(
            side,
            "Sin figura  (tecla S)",
            self._mark_no_figure,
            bg="#DCFCE7",
            fg=ACCENT_GREEN,
        )
        self._make_button(
            side,
            "No estoy segura / incompleta  (U)",
            self._mark_doubtful,
            bg="#FEF3C7",
            fg=ACCENT_AMBER,
        )

        ttk.Separator(side, orient="horizontal").pack(fill=tk.X, padx=12, pady=10)

        self._make_button(
            side,
            "Borrar caja  (Supr / B)",
            self._clear_box,
            bg="#FEE2E2",
            fg=ACCENT_RED,
        )
        self._make_button(
            side,
            "Deshacer  (Ctrl+Z)",
            self._undo,
            bg="#F1F5F9",
            fg=FG_PRIMARY,
        )

        ttk.Separator(side, orient="horizontal").pack(fill=tk.X, padx=12, pady=10)

        tk.Checkbutton(
            side,
            text="Guardado automático",
            variable=self.autosave_var,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            activebackground=BG_CARD,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(0, 6))

        self._make_button(
            side,
            "Guardar ahora  (Ctrl+S)",
            self._save_now,
            bg="#F0FDF4",
            fg=ACCENT_GREEN,
        )

        # Leyenda compacta
        legend = tk.Label(
            side,
            text=(
                "Atajos rápidos:\n"
                "• → / Enter / Espacio: guardar y seguir\n"
                "• ←: foto anterior\n"
                "• S: sin figura\n"
                "• U: no estoy segura / incompleta\n"
                "• Supr / B: borrar caja\n"
                "• Ctrl+Z: deshacer\n"
                "• Ctrl+S: guardar ahora\n\n"
                "Puedes cerrar en cualquier momento:\n"
                "al abrir de nuevo continuarás donde\n"
                "lo dejaste."
            ),
            bg="#F8FAFC",
            fg=FG_SECONDARY,
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            anchor="nw",
            padx=10,
            pady=8,
            relief=tk.FLAT,
        )
        legend.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 12))

        # Barra de estado inferior
        footer = tk.Frame(self, bg=BG_CARD, highlightbackground=BORDER_SUBTLE, highlightthickness=1)
        footer.pack(fill=tk.X, padx=12, pady=(0, 10))
        tk.Label(
            footer,
            textvariable=self.status_msg,
            bg=BG_CARD,
            fg=FG_SECONDARY,
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=5)

    def _make_button(self, parent, text: str, command, bg: str, fg: str) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            pady=7,
            padx=10,
        )
        btn.pack(fill=tk.X, padx=12, pady=3)
        return btn

    def _bind_shortcuts(self) -> None:
        self.bind("<Right>", lambda e: self._next_and_save())
        self.bind("<Return>", lambda e: self._next_and_save())
        self.bind("<space>", lambda e: self._next_and_save())
        self.bind("<Left>", lambda e: self._prev_photo())
        self.bind("s", lambda e: self._mark_no_figure())
        self.bind("S", lambda e: self._mark_no_figure())
        self.bind("u", lambda e: self._mark_doubtful())
        self.bind("U", lambda e: self._mark_doubtful())
        self.bind("<Delete>", lambda e: self._clear_box())
        self.bind("<BackSpace>", lambda e: self._clear_box())
        self.bind("b", lambda e: self._clear_box())
        self.bind("B", lambda e: self._clear_box())
        self.bind("<Control-z>", lambda e: self._undo())
        self.bind("<Control-Z>", lambda e: self._undo())
        self.bind("z", lambda e: self._undo())
        self.bind("<Control-s>", lambda e: self._save_now())
        self.bind("<Control-S>", lambda e: self._save_now())

    def _push_undo(self) -> None:
        self.undo_stack.append((self.current_state, self.current_box))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def _load_index(self, idx: int) -> None:
        self.index = max(0, min(len(self.items) - 1, idx))
        item = self.items[self.index]
        img_path = self.dataset_root / Path(item["original"])
        try:
            self.current_bgr = load_oriented_bgr(img_path, item.get("transform"))
        except OSError as exc:
            messagebox.showerror("Error al abrir imagen", str(exc))
            return
        rgb = cv2.cvtColor(self.current_bgr, cv2.COLOR_BGR2RGB)
        self.current_rgb_pil = Image.fromarray(rgb)

        existing = self.store.get(item["id"])
        if existing is not None:
            self.current_state = existing["estado"]
            box = existing.get("caja_norm")
            self.current_box = tuple(box) if box is not None else None
        else:
            self.current_state = None
            self.current_box = None

        self.undo_stack.clear()
        self._update_headers()
        self._redraw()

    def _update_headers(self) -> None:
        item = self.items[self.index]
        total = len(self.items)
        done = self.store.count_annotated(self.items)
        pct = 100.0 * done / max(1, total)
        self.progress_var.set(
            f"Foto {self.index + 1} / {total}   ·   Anotadas: {done} ({pct:.1f}%)   ·   Pendientes: {total - done}"
        )
        ext_tag = "  [Prueba externa]" if item.get("es_prueba_externa") else ""
        self.photo_info_var.set(f"Sesión: {item['session']}{ext_tag}  ·  ID: {Path(item['original']).name}")

        if self.current_state == "caja" and self.current_box is not None:
            self.badge_var.set("Caja dibujada")
            self.badge_label.configure(bg="#DBEAFE", fg=ACCENT_BLUE)
        elif self.current_state == "sin_figura":
            self.badge_var.set("Marcada: Sin figura")
            self.badge_label.configure(bg="#DCFCE7", fg=ACCENT_GREEN)
        elif self.current_state == "dudosa":
            self.badge_var.set("Marcada: Dudosa / incompleta")
            self.badge_label.configure(bg="#FEF3C7", fg=ACCENT_AMBER)
        else:
            self.badge_var.set("Sin anotar")
            self.badge_label.configure(bg="#E2E8F0", fg=FG_SECONDARY)

    def _redraw(self) -> None:
        if self.current_rgb_pil is None:
            return
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self.current_rgb_pil.size
        self.viewport = Viewport.fit(iw, ih, cw, ch, pad=14)

        disp_w = max(1, int(round(iw * self.viewport.scale)))
        disp_h = max(1, int(round(ih * self.viewport.scale)))
        resized = self.current_rgb_pil.resize((disp_w, disp_h), Image.Resampling.BILINEAR)
        self.tk_image = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        self.canvas.create_image(
            self.viewport.offset_x,
            self.viewport.offset_y,
            anchor="nw",
            image=self.tk_image,
        )
        # Borde sutil alrededor de la foto
        self.canvas.create_rectangle(
            self.viewport.offset_x,
            self.viewport.offset_y,
            self.viewport.offset_x + disp_w,
            self.viewport.offset_y + disp_h,
            outline="#94A3B8",
            width=1,
        )

        if self.current_box is not None:
            x0, y0, x1, y1 = self.viewport.norm_to_canvas(self.current_box)
            # Doble trazo para contraste tanto en fondos claros como oscuros
            self.canvas.create_rectangle(x0, y0, x1, y1, outline="#FFFFFF", width=4)
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=ACCENT_BLUE, width=2)
            for _, (hx, hy) in self._handle_positions(x0, y0, x1, y1).items():
                self.canvas.create_rectangle(
                    hx - HANDLE_RADIUS,
                    hy - HANDLE_RADIUS,
                    hx + HANDLE_RADIUS,
                    hy + HANDLE_RADIUS,
                    fill="#FFFFFF",
                    outline=ACCENT_BLUE,
                    width=2,
                )

    @staticmethod
    def _handle_positions(x0: float, y0: float, x1: float, y1: float) -> dict[str, tuple[float, float]]:
        xm = (x0 + x1) / 2.0
        ym = (y0 + y1) / 2.0
        return {
            "nw": (x0, y0),
            "n": (xm, y0),
            "ne": (x1, y0),
            "e": (x1, ym),
            "se": (x1, y1),
            "s": (xm, y1),
            "sw": (x0, y1),
            "w": (x0, ym),
        }

    def _hit_test(self, cx: float, cy: float) -> str | None:
        if self.current_box is None or self.viewport is None:
            return None
        x0, y0, x1, y1 = self.viewport.norm_to_canvas(self.current_box)
        for name, (hx, hy) in self._handle_positions(x0, y0, x1, y1).items():
            if abs(cx - hx) <= HANDLE_RADIUS + 4 and abs(cy - hy) <= HANDLE_RADIUS + 4:
                return f"resize:{name}"
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return "move"
        return None

    def _on_canvas_resize(self, _event) -> None:
        self._redraw()

    def _on_mouse_move(self, event) -> None:
        hit = self._hit_test(event.x, event.y)
        if hit is None:
            self.canvas.configure(cursor="crosshair")
        elif hit == "move":
            self.canvas.configure(cursor="fleur")
        elif hit.startswith("resize:"):
            handle = hit.split(":", 1)[1]
            self.canvas.configure(cursor=HANDLE_CURSORS.get(handle, "crosshair"))

    def _on_mouse_down(self, event) -> None:
        if self.viewport is None:
            return
        self._push_undo()
        hit = self._hit_test(event.x, event.y)
        self.drag_start_canvas = (event.x, event.y)
        self.drag_start_box = self.current_box
        if hit is not None:
            self.drag_mode = hit
        else:
            self.drag_mode = "draw"
            self.current_box = None
            self.current_state = None

    def _on_mouse_drag(self, event) -> None:
        if self.viewport is None or self.drag_mode is None:
            return
        if self.drag_mode == "draw":
            box = self.viewport.canvas_rect_to_norm(
                self.drag_start_canvas[0], self.drag_start_canvas[1], event.x, event.y
            )
            self.current_box = box
            self.current_state = "caja" if box is not None else None
        elif self.drag_mode == "move" and self.drag_start_box is not None:
            sx, sy = self.viewport.canvas_to_norm_point(*self.drag_start_canvas)
            nx, ny = self.viewport.canvas_to_norm_point(event.x, event.y)
            self.current_box = move_box_norm(self.drag_start_box, nx - sx, ny - sy)
            self.current_state = "caja"
        elif self.drag_mode.startswith("resize:") and self.drag_start_box is not None:
            handle = self.drag_mode.split(":", 1)[1]
            nx, ny = self.viewport.canvas_to_norm_point(event.x, event.y)
            self.current_box = resize_box_norm(self.drag_start_box, handle, nx, ny)
            self.current_state = "caja"
        self._update_headers()
        self._redraw()

    def _on_mouse_up(self, _event) -> None:
        if self.drag_mode is None:
            return
        self.drag_mode = None
        if self.autosave_var.get() and self.current_state == "caja" and self.current_box is not None:
            self._persist_current()
        self._update_headers()
        self._redraw()

    def _persist_current(self) -> bool:
        if self.current_rgb_pil is None:
            return False
        item = self.items[self.index]
        iw, ih = self.current_rgb_pil.size
        if self.current_state == "caja" and self.current_box is not None:
            self.store.put(
                item,
                estado="caja",
                caja_norm=self.current_box,
                imagen_orientada_px=(iw, ih),
                save_now=True,
            )
            self.status_msg.set(f"Guardada caja para {Path(item['original']).name}.")
            return True
        if self.current_state in ("sin_figura", "dudosa"):
            self.store.put(
                item,
                estado=self.current_state,
                caja_norm=None,
                imagen_orientada_px=(iw, ih),
                save_now=True,
            )
            self.status_msg.set(f"Guardado estado '{self.current_state}' para {Path(item['original']).name}.")
            return True
        return False

    def _save_now(self) -> None:
        if self._persist_current():
            self._update_headers()
        else:
            self.store.save()
            self.status_msg.set("Archivo guardado (la foto actual aún no tiene caja ni marca).")

    def _next_and_save(self) -> None:
        if self.autosave_var.get() or self.current_state is not None:
            self._persist_current()
        if self.index + 1 < len(self.items):
            self._load_index(self.index + 1)
        else:
            self._update_headers()
            self.status_msg.set("Llegaste a la última foto de la muestra.")

    def _prev_photo(self) -> None:
        if self.autosave_var.get():
            self._persist_current()
        if self.index > 0:
            self._load_index(self.index - 1)

    def _jump_next_pending(self) -> None:
        if self.autosave_var.get():
            self._persist_current()
        for offset in range(1, len(self.items) + 1):
            idx = (self.index + offset) % len(self.items)
            if self.items[idx]["id"] not in self.store.records:
                self._load_index(idx)
                return
        self.status_msg.set("Todas las fotos de la muestra ya están anotadas.")

    def _mark_no_figure(self) -> None:
        self._push_undo()
        self.current_box = None
        self.current_state = "sin_figura"
        self._persist_current()
        self._update_headers()
        self._redraw()
        if self.index + 1 < len(self.items):
            self._load_index(self.index + 1)

    def _mark_doubtful(self) -> None:
        self._push_undo()
        self.current_box = None
        self.current_state = "dudosa"
        self._persist_current()
        self._update_headers()
        self._redraw()
        if self.index + 1 < len(self.items):
            self._load_index(self.index + 1)

    def _clear_box(self) -> None:
        self._push_undo()
        self.current_box = None
        self.current_state = None
        item = self.items[self.index]
        if self.autosave_var.get():
            self.store.delete(item["id"], save_now=True)
        self.status_msg.set("Caja borrada.")
        self._update_headers()
        self._redraw()

    def _undo(self) -> None:
        if not self.undo_stack:
            self.status_msg.set("No hay cambios que deshacer en esta foto.")
            return
        self.current_state, self.current_box = self.undo_stack.pop()
        if self.autosave_var.get():
            if self.current_state is None:
                self.store.delete(self.items[self.index]["id"], save_now=True)
            else:
                self._persist_current()
        self.status_msg.set("Último cambio deshecho.")
        self._update_headers()
        self._redraw()

    def _on_close(self) -> None:
        try:
            if self.autosave_var.get():
                self._persist_current()
            self.store.save()
        except Exception:
            pass
        self.destroy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Anotador Tkinter de cajas verdad-terreno (M18)."
    )
    parser.add_argument(
        "--muestra",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones" / "muestra_anotacion.json",
        help="Manifiesto JSON generado por scripts/generar_muestra_anotacion.py.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"C:\RobotInteligente4WD_wt\Datos\dataset"),
        help="Raíz del dataset (solo lectura).",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=ROOT / "evidencias" / "fase18_anotaciones" / "anotaciones.jsonl",
        help="Archivo JSONL donde se guardan las anotaciones.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    app = AnotadorCajasApp(args.muestra, args.dataset_root, args.salida)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
