"""Pestaña "Revisión de etiquetas": revisión NO destructiva sobre la capa aditiva.

Lee con ``dataset.labels`` (sin escribir) y escribe solo mediante
``dataset.review_tool`` (eventos en ``label_corrections.jsonl`` y
``reviews.json``). Ninguna acción modifica, mueve ni borra originales ni
recortes. Las miniaturas se generan en segundo plano y viven solo en memoria
(caché acotada). Se deshabilita mientras haya una captura de dataset en curso.
No muestra etiquetas ni confianzas de CNN (no existe un modelo válido).
"""

from collections import OrderedDict
import itertools
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from dataset import labels
from dataset import review_tool as rt
from dataset.storage import safe_path
from ui.theme import COLORS, FONTS

TAB_TITLE = "Revisión de etiquetas"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
THUMB = (96, 72)
CELL_W, CELL_H = 112, 104
DETAIL = (360, 270)
CROP = (150, 112)
PHOTO_CACHE = 500
ALL = "(todas)"
SHAPE_KEYS = {"1": "cubo", "2": "cilindro", "3": "prisma_triangular", "0": "no_objetivo"}
SHAPE_NAMES = {
    "cubo": "Cubo",
    "cilindro": "Cilindro",
    "prisma_triangular": "Prisma",
    "no_objetivo": "No objetivo",
}
SHORT = {"cubo": "cubo", "cilindro": "cilin.", "prisma_triangular": "prisma", "no_objetivo": "no obj."}
FLAG_NAMES = {
    "iluminacion_deficiente": "Poca luz (L)",
    "sobreexpuesta": "Sobreexpuesta",
    "desenfocada": "Desenfocada",
    "objeto_ausente_o_parcial": "Ausente/parcial",
    "ocluida_por_mano": "Ocluida por mano",
    "fondo_confuso": "Fondo confuso",
    "orientacion_dudosa": "Orientación dudosa",
    "duplicada_rafaga": "Duplicada ráfaga",
}
HELP = (
    "Atajos: 1 cubo · 2 cilindro · 3 prisma · 0 no objetivo · A aceptar · R rechazar · "
    "L poca luz · Z deshacer · ←/→ navegar · Ctrl/Mayús+clic: selección múltiple"
)
TYPING = ("Entry", "TEntry", "TCombobox", "Text", "Spinbox", "TSpinbox")


def register_review_tab(notebook, app, **options):
    """Único punto de registro: añade la pestaña a un ``ttk.Notebook``."""
    tab = LabelReviewTab(notebook, app, **options)
    notebook.add(tab, text=TAB_TITLE)
    return tab


class _Worker:
    """Hilo propio: acciones (prioridad 0–1) antes que miniaturas (5)."""

    def __init__(self):
        self.tasks = queue.PriorityQueue()
        self.counter = itertools.count()
        self.stopped = threading.Event()
        self.lock = threading.Lock()
        self.pending = 0
        self.thread = threading.Thread(
            target=self._run, name="revision-etiquetas", daemon=True
        )
        self.thread.start()

    def submit(self, priority, fn):
        if not self.stopped.is_set():
            with self.lock:
                self.pending += 1
            self.tasks.put((priority, next(self.counter), fn))

    def idle(self):
        with self.lock:
            return self.pending == 0

    def _run(self):
        while not self.stopped.is_set():
            try:
                _, _, fn = self.tasks.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                fn()
            except Exception:  # una miniatura fallida no detiene el hilo
                pass
            finally:
                with self.lock:
                    self.pending -= 1

    def close(self):
        self.stopped.set()


def _oriented(image, transform):
    """Misma orientación de visualización que la app (transformación registrada)."""
    if not transform:
        return image
    from ai.transforms import normalize

    try:
        return normalize(
            image,
            {
                "rotation": transform.get("rotation") or 0,
                "flip_horizontal": bool(transform.get("flip_horizontal")),
                "flip_vertical": bool(transform.get("flip_vertical")),
            },
        )
    except (KeyError, cv2.error):
        return image


def _decode(root, relative):
    """Lee bytes y decodifica (solo lectura). None si es ilegible o de 0 bytes."""
    try:
        data = safe_path(root, relative).read_bytes()
    except (OSError, ValueError):
        return None
    if not data:
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def _pil(image, size):
    picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    picture.thumbnail(size)
    return picture


class LabelReviewTab(ttk.Frame):
    def __init__(self, parent, app, root=None, backup_dir=None):
        super().__init__(parent, padding=8)
        self.app = app
        self.root = Path(root or app.dataset.root).resolve()
        if backup_dir:
            self.backup_dir = Path(backup_dir)
        elif self.root.is_relative_to(PROJECT_ROOT):
            self.backup_dir = PROJECT_ROOT / ".tools" / "backups"
        else:
            self.backup_dir = rt.default_backup_dir(self.root)
        self.results = queue.Queue()
        self.worker = _Worker()
        self.resolution = None
        self.by_name = {}
        self.order = []
        self.filtered = []
        self.selected = set()
        self.current = None
        self.anchor = None
        self.groups = []
        self.suspects = None
        self.suspect_rank = {}
        self.photos = OrderedDict()
        self.unreadable = set()
        self.requested = set()
        self.visible = set()
        self.detail_photos = []
        self.busy = False
        self.locked = False
        self.cols = 1
        self.closed = False
        self.enlarged = False
        self._build()
        self.bind("<Destroy>", self._destroyed, add="+")
        self.winfo_toplevel().bind("<KeyPress>", self.on_key, add="+")
        if isinstance(parent, ttk.Notebook):
            parent.bind("<<NotebookTabChanged>>", self._tab_changed, add="+")
        self.reload()
        self.timer = self.after(120, self.poll)

    # ------------------------------------------------------------------ UI
    def _build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew")
        self.f_session = tk.StringVar(value=ALL)
        self.f_shape = tk.StringVar(value=ALL)
        self.f_color = tk.StringVar(value=ALL)
        self.f_state = tk.StringVar(value=ALL)
        self.only_suspects = tk.BooleanVar(value=False)
        self.only_corrected = tk.BooleanVar(value=False)
        self.only_flags = tk.BooleanVar(value=False)
        self.filter_boxes = {}
        for name, var, values, width in (
            ("Sesión", self.f_session, [ALL], 12),
            ("Forma", self.f_shape, [ALL, *labels.SHAPES], 16),
            ("Color", self.f_color, [ALL, *labels.ALL_COLORS], 9),
            ("Estado", self.f_state, [ALL, *labels.REVIEW_STATES], 11),
        ):
            ttk.Label(bar, text=name).pack(side="left", padx=(0, 4))
            box = ttk.Combobox(bar, textvariable=var, values=values, state="readonly", width=width)
            box.pack(side="left", padx=(0, 8))
            box.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())
            self.filter_boxes[name] = box
        for text, var in (
            ("Solo sospechosas", self.only_suspects),
            ("Solo corregidas", self.only_corrected),
            ("Con marcas", self.only_flags),
        ):
            ttk.Checkbutton(bar, text=text, variable=var, command=self.apply_filters).pack(
                side="left", padx=(0, 6)
            )
        ttk.Button(bar, text="Recargar", style="Compact.TButton", command=self.reload).pack(
            side="right"
        )
        ttk.Button(
            bar,
            text="Importar sospechosas…",
            style="Compact.TButton",
            command=self.ask_suspects,
        ).pack(side="right", padx=(0, 6))
        self.banner = tk.StringVar(value="")
        self.banner_label = ttk.Label(
            self, textvariable=self.banner, wraplength=1100, foreground=COLORS["warning_text"]
        )
        self.banner_label.grid(row=1, column=0, sticky="ew", pady=(6, 4))
        body = ttk.Frame(self)
        body.grid(row=2, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        grid = ttk.Frame(body)
        grid.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        grid.rowconfigure(0, weight=1)
        grid.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            grid,
            background=COLORS["surface_secondary"],
            highlightthickness=0,
            width=4 * CELL_W,
            yscrollincrement=CELL_H // 4,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(grid, orient="vertical", command=self._yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scroll.set)
        self.canvas.bind("<Configure>", lambda e: self._schedule_redraw())
        self.canvas.bind("<Button-1>", lambda e: self._click(e, "single"))
        self.canvas.bind("<Control-Button-1>", lambda e: self._click(e, "toggle"))
        self.canvas.bind("<Shift-Button-1>", lambda e: self._click(e, "range"))
        self.canvas.bind("<MouseWheel>", self._wheel)
        actions = ttk.Frame(grid)
        actions.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(
            actions, text="Seleccionar vista", style="Compact.TButton", command=self.select_view
        ).pack(side="left")
        self.selection_text = tk.StringVar(value="Sin selección")
        ttk.Label(actions, textvariable=self.selection_text, style="Caption.TLabel").pack(
            side="left", padx=8
        )
        self._build_detail(body)
        footer = ttk.Frame(self)
        footer.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        footer.columnconfigure(1, weight=1)
        self.progress = tk.StringVar(value="Leyendo metadatos…")
        ttk.Label(footer, textvariable=self.progress, font=FONTS["body"]).grid(
            row=0, column=0, sticky="w"
        )
        self.summary_text = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.summary_text, style="Caption.TLabel").grid(
            row=0, column=1, sticky="w", padx=12
        )
        ttk.Label(footer, text=HELP, style="Caption.TLabel").grid(
            row=1, column=0, columnspan=3, sticky="w"
        )
        self.status = tk.StringVar(
            value="Las correcciones se guardan como eventos; los originales no se modifican."
        )
        ttk.Label(
            footer, textvariable=self.status, style="Caption.TLabel", wraplength=520,
            foreground=COLORS["primary_text"],
        ).grid(row=0, column=2, sticky="e")

    def _build_detail(self, body):
        detail = ttk.Frame(body, style="Surface.TFrame", padding=8)
        detail.grid(row=0, column=1, sticky="nsew")
        left = ttk.Frame(detail, style="Surface.TFrame")
        left.grid(row=0, column=0, sticky="nw")
        self.image_label = ttk.Label(
            left, text="Seleccione una imagen", anchor="center", style="Muted.TLabel"
        )
        self.image_label.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.crop_label = ttk.Label(left, text="Sin recorte", anchor="center", style="Muted.TLabel")
        self.crop_label.grid(row=1, column=0, sticky="nw", pady=(6, 0))
        self.metrics = tk.StringVar(value="")
        ttk.Label(
            left, textvariable=self.metrics, style="Muted.TLabel", wraplength=200, justify="left"
        ).grid(row=1, column=1, sticky="nw", padx=8, pady=(6, 0))
        self.label_info = tk.StringVar(value="")
        ttk.Label(
            left, textvariable=self.label_info, wraplength=DETAIL[0], justify="left",
            style="Surface.TLabel",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.history = tk.Text(
            left, height=5, width=48, wrap="word", font=FONTS["mono"], relief="flat",
            background=COLORS["surface_secondary"],
        )
        self.history.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.history.configure(state="disabled")
        controls = ttk.Frame(detail, style="Surface.TFrame")
        controls.grid(row=0, column=1, sticky="n", padx=(12, 0))
        ttk.Label(controls, text="Forma", style="Heading.TLabel").pack(anchor="w")
        self.shape_var = tk.StringVar(value="cubo")
        shapes = ttk.Frame(controls, style="Surface.TFrame")
        shapes.pack(fill="x")
        for index, (key, shape) in enumerate(SHAPE_KEYS.items()):
            ttk.Radiobutton(
                shapes,
                text=f"{SHAPE_NAMES[shape]} ({key})",
                value=shape,
                variable=self.shape_var,
            ).grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 10))
        row = ttk.Frame(controls, style="Surface.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Color", style="Surface.TLabel", width=9).pack(side="left")
        self.color_var = tk.StringVar(value="rojo")
        ttk.Combobox(
            row, textvariable=self.color_var, values=labels.ALL_COLORS, state="readonly", width=12
        ).pack(side="left")
        row = ttk.Frame(controls, style="Surface.TFrame")
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Negativo", style="Surface.TLabel", width=9).pack(side="left")
        self.negative_var = tk.StringVar(value=labels.NEGATIVE_KINDS[0])
        ttk.Combobox(
            row,
            textvariable=self.negative_var,
            values=labels.NEGATIVE_KINDS,
            state="readonly",
            width=22,
        ).pack(side="left")
        ttk.Label(controls, text="Marcas (no excluyen)", style="Heading.TLabel").pack(
            anchor="w", pady=(8, 0)
        )
        self.flag_vars = {}
        marks = ttk.Frame(controls, style="Surface.TFrame")
        marks.pack(fill="x")
        for index, flag in enumerate(labels.FLAGS):
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(marks, text=FLAG_NAMES[flag], variable=var).grid(
                row=index // 2, column=index % 2, sticky="w", padx=(0, 10)
            )
            self.flag_vars[flag] = var
        row = ttk.Frame(controls, style="Surface.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Motivo", style="Surface.TLabel", width=9).pack(side="left")
        self.reason_var = tk.StringVar(value="")
        ttk.Entry(row, textvariable=self.reason_var, width=24).pack(side="left", fill="x")
        row = ttk.Frame(controls, style="Surface.TFrame")
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Revisor", style="Surface.TLabel", width=9).pack(side="left")
        self.reviewer_var = tk.StringVar(value=rt.DEFAULT_REVIEWER)
        ttk.Entry(row, textvariable=self.reviewer_var, width=24).pack(side="left", fill="x")
        self.buttons = {}
        grid = ttk.Frame(controls, style="Surface.TFrame")
        grid.pack(fill="x", pady=(8, 0))
        for index, (key, text, command, style) in enumerate(
            (
                ("apply", "Aplicar", self.apply_controls, "Primary.TButton"),
                ("accept", "Aceptar (A)", lambda: self.review("aceptada"), "TButton"),
                ("reject", "Rechazar (R)", lambda: self.review("rechazada"), "TButton"),
                ("reject_flag", "Rechazar y marcar", self.reject_and_flag, "TButton"),
                ("undo", "Deshacer última (Z)", self.undo, "TButton"),
                ("next", "Siguiente sin revisar", self.next_unreviewed, "TButton"),
            )
        ):
            button = ttk.Button(grid, text=text, command=command, style=style)
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=2, pady=2)
            self.buttons[key] = button
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

    def _tab_changed(self, event=None):
        try:
            selected = event.widget.select() if event is not None else ""
        except tk.TclError:
            return
        if selected != str(self) or self.enlarged:
            return
        self.enlarged = True
        top = self.winfo_toplevel()
        width = min(1260, top.winfo_screenwidth() - 40)
        height = min(800, top.winfo_screenheight() - 80)
        if top.winfo_width() < width or top.winfo_height() < height:
            top.geometry(f"{max(top.winfo_width(), width)}x{max(top.winfo_height(), height)}")

    # ------------------------------------------------------------ worker
    def _post(self, kind, value):
        self.results.put((kind, value))

    def _task(self, priority, fn, kind):
        def run():
            try:
                value = fn()
            except Exception as exc:  # se informa en la UI, no se interrumpe el hilo
                self._post("error", str(exc))
            else:
                self._post(kind, value)

        self.worker.submit(priority, run)

    def reload(self):
        self._task(0, lambda: labels.resolve(self.root), "loaded")

    def poll(self):
        if self.closed:
            return
        try:
            while True:
                kind, value = self.results.get_nowait()
                getattr(self, "_on_" + kind)(value)
        except queue.Empty:
            pass
        self._update_lock()
        self.timer = self.after(120, self.poll)

    def _on_error(self, message):
        self.busy = False
        self._update_lock(force=True)
        self.status.set("Error: " + message)

    def _on_loaded(self, resolution):
        self.resolution = resolution
        self.by_name = resolution.by_original()
        self.order = sorted(
            self.by_name,
            key=lambda n: (
                str(self.by_name[n]["session"]),
                str(self.by_name[n]["captured_utc"] or ""),
                n,
            ),
        )
        sessions = sorted({str(r["session"]) for r in resolution.records})
        self.filter_boxes["Sesión"].configure(values=[ALL, *sessions])
        if self.current not in self.by_name:
            self.current = None
        self.selected &= set(self.by_name)
        self.apply_filters(reset_scroll=False)
        self._update_summary()
        self._update_banner()
        if self.current:
            self.show_detail(self.current)

    def _on_written(self, value):
        message, resolution, group = value
        self.busy = False
        if group:
            self.groups.append(group)
        self.status.set(message)
        self._on_loaded(resolution)
        self._update_lock(force=True)

    def _on_suspects(self, result):
        self.suspects = result
        self.suspect_rank = {item["original"]: i for i, item in enumerate(result["queue"])}
        self.only_suspects.set(True)
        self.status.set(
            f"Sospechosas importadas: {len(result['queue'])} en cola priorizada "
            f"(pares cubo↔cilindro y color discrepante primero)"
        )
        self.apply_filters()
        self._update_banner()

    def _on_thumb(self, value):
        name, picture = value
        self.requested.discard(name)
        if picture is None:
            self.unreadable.add(name)
        else:
            self.photos[name] = ImageTk.PhotoImage(picture)
            self.photos.move_to_end(name)
            while len(self.photos) > PHOTO_CACHE:
                self.photos.popitem(last=False)
        if name in self.visible:
            self._schedule_redraw()

    def _on_detail(self, value):
        name, big, crop, metrics = value
        if name != self.current:
            return
        self.detail_photos = []
        if big is None:
            self.image_label.configure(image="", text="Imagen ilegible (0 bytes o corrupta)")
        else:
            photo = ImageTk.PhotoImage(big)
            self.detail_photos.append(photo)
            self.image_label.configure(image=photo, text="")
        if crop is None:
            self.crop_label.configure(image="", text="Sin recorte")
        else:
            photo = ImageTk.PhotoImage(crop)
            self.detail_photos.append(photo)
            self.crop_label.configure(image=photo, text="")
        self.metrics.set(metrics)

    # ----------------------------------------------------------- filters
    def apply_filters(self, reset_scroll=True):
        def passes(r):
            return (
                (self.f_session.get() == ALL or str(r["session"]) == self.f_session.get())
                and (self.f_shape.get() == ALL or r["shape"] == self.f_shape.get())
                and (self.f_color.get() == ALL or r["color"] == self.f_color.get())
                and (self.f_state.get() == ALL or r["review_state"] == self.f_state.get())
                and (not self.only_suspects.get() or r["original"] in self.suspect_rank)
                and (not self.only_corrected.get() or r["corrected"])
                and (not self.only_flags.get() or bool(r["flags"]))
            )

        names = [n for n in self.order if passes(self.by_name[n])]
        if self.only_suspects.get():
            names.sort(key=self.suspect_rank.get)
        self.filtered = names
        self.selected &= set(names)
        if self.current not in names:
            self.current = names[0] if names else None
            self.selected = {self.current} if self.current else set()
            self.anchor = self.current
            if self.current:
                self.show_detail(self.current)
            else:
                self._clear_detail()
        if reset_scroll:
            self.canvas.yview_moveto(0)
        self._schedule_redraw()
        self._update_selection_text()

    # -------------------------------------------------------------- grid
    def _yview(self, *args):
        self.canvas.yview(*args)
        self._schedule_redraw()

    def _wheel(self, event):
        self.canvas.yview_scroll(int(-event.delta / 120) * 2, "units")
        self._schedule_redraw()

    def _schedule_redraw(self):
        if not getattr(self, "_redraw_pending", False) and not self.closed:
            self._redraw_pending = True
            self._redraw_id = self.after_idle(self._redraw)

    def _redraw(self):
        self._redraw_pending = False
        if self.closed:
            return
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), CELL_W)
        self.cols = cols = max(1, width // CELL_W)
        count = len(self.filtered)
        rows = (count + cols - 1) // cols
        canvas.configure(scrollregion=(0, 0, cols * CELL_W, max(rows * CELL_H, 1)))
        if not count:
            canvas.create_text(
                12, 12, anchor="nw", fill=COLORS["muted_text"], font=FONTS["body"],
                text="Sin imágenes con estos filtros" if self.resolution else "Leyendo…",
            )
            self.visible = set()
            return
        top = canvas.canvasy(0)
        height = max(canvas.winfo_height(), CELL_H)
        first = max(0, int(top // CELL_H))
        last = min(rows, int((top + height) // CELL_H) + 1)
        start, stop = first * cols, min(count, last * cols)
        self.visible = set(self.filtered[start:stop])
        for index in range(start, stop):
            name = self.filtered[index]
            self._draw_cell(name, (index % cols) * CELL_W, (index // cols) * CELL_H)
            if name not in self.photos and name not in self.unreadable:
                self._request_thumb(name)
            elif name in self.photos:
                self.photos.move_to_end(name)

    def _draw_cell(self, name, x, y):
        canvas = self.canvas
        record = self.by_name[name]
        x0, y0, w, h = x + 4, y + 4, CELL_W - 8, CELL_H - 8
        chosen = name in self.selected
        canvas.create_rectangle(
            x0, y0, x0 + w, y0 + h,
            fill=COLORS["primary_soft"] if chosen else COLORS["surface"],
            outline=COLORS["primary"] if chosen or name == self.current else COLORS["border"],
            width=3 if name == self.current else 1,
        )
        cx, cy = x0 + w // 2, y0 + 4 + THUMB[1] // 2
        photo = self.photos.get(name)
        if photo is not None:
            canvas.create_image(cx, cy, image=photo)
        else:
            canvas.create_text(
                cx, cy, fill=COLORS["muted_text"], font=FONTS["small"],
                text="ilegible" if name in self.unreadable else "…",
            )
        canvas.create_text(
            cx, y0 + h - 9, font=("Segoe UI", 8), fill=COLORS["text_primary"],
            text=f"{SHORT.get(record['shape'], record['shape'])}/{record['color']}",
        )
        state = record["review_state"]
        if state != "sin_revisar":
            canvas.create_text(
                x0 + w - 9, y0 + 10, font=("Segoe UI", 11, "bold"),
                text="✔" if state == "aceptada" else "✖",
                fill=COLORS["success"] if state == "aceptada" else COLORS["danger"],
            )
        if record["corrected"]:
            canvas.create_text(
                x0 + 10, y0 + 10, text="✎", fill=COLORS["warning"], font=("Segoe UI", 11, "bold")
            )
        if record["flags"]:
            canvas.create_text(
                x0 + 10, y0 + 28, text="⚑", fill=COLORS["neural_accent"], font=("Segoe UI", 10)
            )

    def _request_thumb(self, name):
        if name in self.requested:
            return
        self.requested.add(name)
        record = self.by_name[name]
        transform = dict(record["transform"]) if record["transform"] else None

        def run():
            if name not in self.visible:  # ya no visible: no gastar trabajo
                self._post("thumb_skip", name)
                return
            image = _decode(self.root, name)
            picture = None if image is None else _pil(_oriented(image, transform), THUMB)
            self._post("thumb", (name, picture))

        self.worker.submit(5, run)

    def _on_thumb_skip(self, name):
        self.requested.discard(name)

    def _index_at(self, x, y):
        col = int(self.canvas.canvasx(x) // CELL_W)
        row = int(self.canvas.canvasy(y) // CELL_H)
        if col >= self.cols:
            return None
        index = row * self.cols + col
        return index if 0 <= index < len(self.filtered) else None

    def _click(self, event, mode):
        self.canvas.focus_set()
        index = self._index_at(event.x, event.y)
        if index is None:
            return
        self.select(self.filtered[index], mode)

    def select(self, name, mode="single"):
        if name not in self.by_name:
            return
        if mode == "toggle":
            self.selected ^= {name}
            if not self.selected:
                self.selected = {name}
        elif mode == "range" and self.anchor in self.filtered and name in self.filtered:
            a, b = sorted((self.filtered.index(self.anchor), self.filtered.index(name)))
            self.selected = set(self.filtered[a : b + 1])
        else:
            self.selected = {name}
            self.anchor = name
        self.current = name
        self._scroll_to(name)
        self._schedule_redraw()
        self._update_selection_text()
        self.show_detail(name)

    def select_view(self):
        if self.filtered:
            self.selected = set(self.filtered)
            self._schedule_redraw()
            self._update_selection_text()

    def _scroll_to(self, name):
        if name not in self.filtered or not self.cols:
            return
        row = self.filtered.index(name) // self.cols
        top = self.canvas.canvasy(0)
        height = max(self.canvas.winfo_height(), CELL_H)
        total = max(1, (len(self.filtered) + self.cols - 1) // self.cols) * CELL_H
        if row * CELL_H < top or (row + 1) * CELL_H > top + height:
            self.canvas.yview_moveto(max(0, row * CELL_H - CELL_H) / total)

    def navigate(self, step):
        if not self.filtered:
            return
        index = self.filtered.index(self.current) if self.current in self.filtered else -1
        self.select(self.filtered[(index + step) % len(self.filtered)])

    def next_unreviewed(self):
        if not self.filtered:
            return
        index = self.filtered.index(self.current) if self.current in self.filtered else -1
        for step in range(1, len(self.filtered) + 1):
            name = self.filtered[(index + step) % len(self.filtered)]
            if self.by_name[name]["review_state"] == "sin_revisar":
                self.select(name)
                return
        self.status.set("No quedan imágenes sin revisar en esta vista")

    def _update_selection_text(self):
        n = len(self.selected)
        self.selection_text.set(
            "Sin selección" if not n else "1 seleccionada" if n == 1 else f"{n} seleccionadas"
        )

    # ------------------------------------------------------------ detail
    def _clear_detail(self):
        self.detail_photos = []
        self.image_label.configure(image="", text="Seleccione una imagen")
        self.crop_label.configure(image="", text="Sin recorte")
        self.metrics.set("")
        self.label_info.set("")
        self._set_history("")

    def _set_history(self, text):
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        self.history.insert("1.0", text)
        self.history.configure(state="disabled")

    def show_detail(self, name):
        record = self.by_name.get(name)
        if record is None:
            return
        self._sync_controls(record)
        original = record["original_label"]
        text = (
            f"Manifiesto: {original['shape']}/{original['color']} · "
            f"Efectiva: {record['shape']}/{record['color']}"
        )
        if record["negative_kind"]:
            text += f" ({record['negative_kind']})"
        if record["corrected"]:
            text += " · corregida"
        text += f"\nRevisión: {record['review_state']} · sesión {record['session']}"
        if record["flags"]:
            text += "\nMarcas: " + ", ".join(record["flags"])
        if self.suspects and name in self.suspect_rank:
            item = self.suspects["queue"][self.suspect_rank[name]]
            text += "\nSospecha M0 (sugerencia): " + "; ".join(item["details"])[:300]
        self.label_info.set(text)
        events = [e for e in self.resolution.events if e["original"] == name]
        self._set_history(
            "\n".join(
                f"{e['utc'][:19]} · {labels.describe_event(e)} · {e['status']}"
                for e in reversed(events[-6:])
            )
            or "Sin correcciones registradas."
        )
        transform = dict(record["transform"]) if record["transform"] else None
        derived = record["derived"]

        def run():
            image = _decode(self.root, name)
            big = None if image is None else _pil(_oriented(image, transform), DETAIL)
            crop = None
            if derived:
                cropped = _decode(self.root, derived)
                crop = None if cropped is None else _pil(cropped, CROP)
            brightness, sharpness = record["brightness"], record["sharpness"]
            if image is not None and (brightness is None or sharpness is None):
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                brightness = float(gray.mean())
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            lines = [
                f"Brillo: {brightness:.1f}" if brightness is not None else "Brillo: sin dato",
                f"Nitidez: {sharpness:.1f}" if sharpness is not None else "Nitidez: sin dato",
                f"Fecha: {(record['captured_utc'] or 'sin dato')[:19]}",
                f"Fuente: {record['source']}",
                "Orientación: registrada" if transform else "Orientación: no registrada (sin rotar)",
            ]
            return name, big, crop, "\n".join(lines)

        self._task(1, run, "detail")

    def _sync_controls(self, record):
        self.shape_var.set(record["shape"] if record["shape"] in labels.SHAPES else "cubo")
        self.color_var.set(record["color"] if record["color"] in labels.ALL_COLORS else "rojo")
        if record["negative_kind"] in labels.NEGATIVE_KINDS:
            self.negative_var.set(record["negative_kind"])
        for flag, var in self.flag_vars.items():
            var.set(flag in record["flags"])

    # ----------------------------------------------------------- summary
    def _update_summary(self):
        if not self.resolution:
            return
        data = labels.summarize(self.resolution)
        self.progress.set(
            f"Revisadas {data['revisadas']} / {data['total']} · corregidas {data['corregidas']}"
            f" · con marcas {data['con_marcas']}"
        )
        self.summary_text.set(
            "Aceptadas por clase: "
            + " · ".join(
                f"{SHAPE_NAMES.get(k, k)} {v['aceptadas']}/{v['total']}"
                for k, v in data["cobertura_aceptadas"].items()
            )
        )

    def _update_banner(self):
        parts = []
        if self.locked:
            parts.append("Captura de dataset en curso: revisión deshabilitada hasta que termine.")
        if self.resolution is not None:
            if self.resolution.pending_transaction:
                parts.append("Transacción pendiente: se muestra el estado previo.")
            if self.resolution.stale:
                parts.append(
                    f"{len(self.resolution.stale)} evento(s) desfasado(s) no aplicados "
                    "(la imagen cambió)."
                )
        if self.suspects:
            parts.extend(self.suspects["global_warnings"])
            if self.suspects["findings"]:
                parts.append(f"{len(self.suspects['findings'])} aviso(s) al importar sospechosas.")
        self.banner.set("\n".join(parts))

    # ------------------------------------------------------------ guards
    def capture_active(self):
        burst = getattr(self.app, "burst", None)
        lock = getattr(self.app, "capture_lock", None)
        return bool(getattr(burst, "running", False)) or bool(
            lock is not None and lock.locked()
        )

    def _guard(self):
        if self.capture_active():
            raise PermissionError("Captura de dataset en curso; revisión deshabilitada")

    def _update_lock(self, force=False):
        locked = self.capture_active()
        if locked == self.locked and not force:
            return
        self.locked = locked
        state = ["disabled"] if locked or self.busy else ["!disabled"]
        for button in self.buttons.values():
            button.state(state)
        self._update_banner()

    def _ready(self):
        if self.capture_active():
            self.status.set("Captura de dataset en curso: espere a que termine para revisar")
            return False
        if self.busy:
            self.status.set("Guardando el cambio anterior…")
            return False
        if self.resolution is None or not self.current:
            self.status.set("Seleccione una imagen")
            return False
        return True

    def targets(self):
        names = [n for n in self.filtered if n in self.selected] or (
            [self.current] if self.current else []
        )
        return names

    def _confirm(self, names, summary):
        if len(names) <= 1:
            return True
        return messagebox.askyesno(
            "Aplicar por lote",
            f"¿Aplicar a {len(names)} imágenes?\n{summary}\n\n"
            "Se registran eventos; los originales no se modifican y se puede deshacer.",
            parent=self.winfo_toplevel(),
        )

    def _submit_write(self, fn, message, track=True):
        self.busy = True
        self._update_lock(force=True)

        def run():
            result = fn()
            group = result.get("group_id") if result.get("applied") and track else None
            text = message if result.get("applied") else "Sin cambios: ya estaba así"
            return text, labels.resolve(self.root), group

        self._task(0, run, "written")

    def _changes(self, names, **fields):
        reason = self.reason_var.get()
        return [dict(original=n, reason=reason, **fields) for n in names]

    # ----------------------------------------------------------- actions
    def apply_controls(self):
        if not self._ready():
            return
        shape, color = self.shape_var.get(), self.color_var.get()
        negative = self.negative_var.get() if shape == "no_objetivo" else None
        problem = labels.label_problem(shape, color, negative)
        if problem:
            self.status.set(problem)
            return
        names = self.targets()
        checked = [f for f, v in self.flag_vars.items() if v.get()]
        unchecked = [f for f in labels.FLAGS if f not in checked]
        summary = f"Etiqueta {shape}/{color}" + (f" ({negative})" if negative else "")
        summary += "\nMarcas: " + (", ".join(checked) or "ninguna")
        if not self._confirm(names, summary):
            return
        changes = self._changes(
            names, label=(shape, color, negative), flags_set=checked, flags_clear=unchecked
        )
        self._write_changes(changes, f"Aplicado a {len(names)} imagen(es)")

    def _write_changes(self, changes, message):
        reviewer = self.reviewer_var.get()
        self._submit_write(
            lambda: rt.apply_changes(
                self.root, changes, reviewer, backup_dir=self.backup_dir, guard=self._guard
            ),
            message,
        )

    def set_shape(self, shape):
        if not self._ready():
            return
        record = self.by_name[self.current]
        color = self.color_var.get()
        if shape != "no_objetivo" and color not in labels.POSITIVE_COLORS:
            color = record["color"] if record["color"] in labels.POSITIVE_COLORS else "rojo"
        negative = self.negative_var.get() if shape == "no_objetivo" else None
        self.shape_var.set(shape)
        self.color_var.set(color)
        names = self.targets()
        if not self._confirm(names, f"Etiqueta {shape}/{color}"):
            return
        self._write_changes(
            self._changes(names, label=(shape, color, negative)),
            f"{SHAPE_NAMES[shape]} aplicado a {len(names)} imagen(es)"
            + (f" · negativo {negative} (cámbielo y pulse Aplicar si no es correcto)" if negative else ""),
        )

    def review(self, state):
        if not self._ready():
            return
        names = self.targets()
        if not self._confirm(names, f"Revisión: {state}"):
            return
        self._write_changes(self._changes(names, review=state), f"{state}: {len(names)} imagen(es)")

    def reject_and_flag(self):
        if not self._ready():
            return
        checked = [f for f, v in self.flag_vars.items() if v.get()]
        if not checked:
            self.status.set("Marque al menos una casilla para «Rechazar y marcar»")
            return
        names = self.targets()
        if not self._confirm(names, "Rechazar y marcar: " + ", ".join(checked)):
            return
        self._write_changes(
            self._changes(names, review="rechazada", flags_set=checked),
            f"Rechazada(s) y marcada(s): {len(names)}",
        )

    def toggle_lighting(self):
        if not self._ready():
            return
        flag = "iluminacion_deficiente"
        names = self.targets()
        has = flag in self.by_name[self.current]["flags"]
        fields = {"flags_clear": [flag]} if has else {"flags_set": [flag]}
        if not self._confirm(names, ("Quitar " if has else "Poner ") + flag):
            return
        self._write_changes(
            self._changes(names, **fields),
            ("Marca quitada" if has else "Marcada iluminación deficiente") + f": {len(names)}",
        )

    def undo(self):
        if self.capture_active() or self.busy:
            self._ready()
            return
        group = self.groups.pop() if self.groups else None
        original = None if group else self.current
        if group is None and original is None:
            self.status.set("No hay cambios que deshacer")
            return
        reviewer = self.reviewer_var.get()
        self._submit_write(
            lambda: rt.undo_last(
                self.root,
                original=original,
                group_id=group,
                reviewer=reviewer,
                backup_dir=self.backup_dir,
                guard=self._guard,
            ),
            "Último cambio deshecho (evento revert registrado)",
            track=False,
        )

    # ---------------------------------------------------------- imports
    def ask_suspects(self):
        path = filedialog.askopenfilename(
            parent=self.winfo_toplevel(),
            title="Importar sospechosas.csv de M0",
            filetypes=[("CSV", "*.csv"), ("Todos", "*.*")],
        )
        if path:
            self.import_suspects(path)

    def import_suspects(self, path):
        def run():
            shapes = {r["original"]: r["shape"] for r in labels.resolve(self.root).records}
            return labels.read_suspects(Path(path), labels=shapes)

        self._task(0, run, "suspects")

    # ---------------------------------------------------------- keyboard
    def _active(self):
        if self.closed or not self.winfo_ismapped():
            return False
        parent = self.master
        if isinstance(parent, ttk.Notebook):
            try:
                return parent.select() == str(self)
            except tk.TclError:
                return False
        return True

    def on_key(self, event):
        if not self._active():
            return None
        widget = getattr(event, "widget", None)
        if widget is not None and getattr(widget, "winfo_class", lambda: "")() in TYPING:
            return None
        key = event.keysym
        key = key[3:] if key.startswith("KP_") else key
        actions = {
            "a": lambda: self.review("aceptada"),
            "r": lambda: self.review("rechazada"),
            "l": self.toggle_lighting,
            "z": self.undo,
            "Left": lambda: self.navigate(-1),
            "Right": lambda: self.navigate(1),
        }
        if key in SHAPE_KEYS:
            self.set_shape(SHAPE_KEYS[key])
        elif key.lower() in actions and len(key) == 1:
            actions[key.lower()]()
        elif key in ("Left", "Right"):
            actions[key]()
        else:
            return None
        return "break"

    # ----------------------------------------------------------- cleanup
    def _destroyed(self, event):
        if event.widget is not self or self.closed:
            return
        self.closed = True
        self.worker.close()
        for name in ("timer", "_redraw_id"):
            try:
                self.after_cancel(getattr(self, name))
            except (AttributeError, tk.TclError, ValueError):
                pass
