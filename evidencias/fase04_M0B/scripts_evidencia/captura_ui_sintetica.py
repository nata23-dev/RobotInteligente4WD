"""Captura de la pestaña con DATOS SINTÉTICOS (figuras dibujadas).

Uso: python evidencias/fase04_M0B/scripts_evidencia/captura_ui_sintetica.py <carpeta_salida>
La ventana se fija en primer plano para no capturar otras aplicaciones.
"""
import csv, json, sys, tempfile, threading, time, uuid
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # raíz del worktree
import cv2, numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import ImageGrab, ImageDraw, ImageFont
from dataset.capture import FIELDS
from dataset import labels, review_tool as rt
from ui import theme
from ui.dataset_review import register_review_tab

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
temp = Path(tempfile.mkdtemp()); root = temp / "dataset"; (root / "metadata").mkdir(parents=True)
rng = np.random.default_rng(7); rows = []
COL = {"rojo": (40, 40, 210), "azul": (200, 90, 30)}
for s in range(3):
    for i in range(10):
        shape = ("cubo", "cilindro", "prisma_triangular")[i % 3]
        color = "azul" if i == 9 else "rojo"
        img = np.full((240, 320, 3), (190 + 20 * s, 185 + 10 * s, 175), np.uint8)
        img = (img + rng.integers(-12, 12, img.shape)).clip(0, 255).astype(np.uint8)
        cx, cy = 100 + 12 * i, 120 + 5 * s
        c = COL[color]
        if shape == "cubo": cv2.rectangle(img, (cx - 40, cy - 40), (cx + 40, cy + 40), c, -1)
        elif shape == "cilindro":
            cv2.rectangle(img, (cx - 30, cy - 45), (cx + 30, cy + 45), c, -1); cv2.ellipse(img, (cx, cy - 45), (30, 10), 0, 0, 360, tuple(min(255, v + 40) for v in c), -1)
        else: cv2.fillPoly(img, [np.array([(cx, cy - 50), (cx - 50, cy + 40), (cx + 50, cy + 40)])], c)
        if s == 2 and i in (2, 5): img = (img * 0.35).astype(np.uint8)  # poca luz
        name = f"images/{shape}/sesion_0{s+1}/{uuid.uuid4().hex}.png"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(cv2.imencode(".png", img)[1].tobytes())
        rows.append(dict.fromkeys(FIELDS, "") | dict(image=name, shape=shape, color=color, session=f"sesion_0{s+1}", captured_utc=f"2026-11-2{s}T10:{i:02d}:00+00:00", source="camara_real"))
with (root / "metadata/manifest.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
names = [r["image"] for r in rows]
b = temp / "bk"
rt.apply_label(root, names[4], "cubo", "rojo", reason="ejemplo sintético", backup_dir=b)
rt.set_review_state(root, names[0], "aceptada", backup_dir=b)
rt.set_review_state(root, names[3], "aceptada", backup_dir=b)
rt.set_review_state(root, names[7], "rechazada", backup_dir=b)
rt.set_flags(root, names[22], ["iluminacion_deficiente"], backup_dir=b)
sus = temp / "sospechosas.csv"
sus.write_text(",".join(labels.SUSPECT_COLUMNS) + "\r\n"
    + f'{names[1]},duplicado_ráfaga,"misma toma que {names[0]} (grupo de 2; exacto)",baja,sesion_01,cilindro,rojo,sin_revisar\r\n'
    + f'{names[9]},color_discrepante,"dominante rojo frente a etiqueta azul",alta,sesion_01,cubo,azul,sin_revisar\r\n'
    + f'{names[20]},forma_confundida_con_sesion,"prisma_triangular: 70% de sus imágenes en sesion_03 (3 sesión(es)); riesgo de aprender el fondo/la luz",media,sesion_03,prisma_triangular,rojo,sin_revisar\r\n',
    encoding="utf-8-sig")
win = tk.Tk(); win.title("Revisión de etiquetas — DATOS SINTÉTICOS"); theme.apply(win)
W, H = min(1240, win.winfo_screenwidth() - 20), min(800, win.winfo_screenheight() - 60)
win.geometry(f"{W}x{H}+0+0"); win.attributes("-topmost", True)
nb = ttk.Notebook(win); nb.pack(fill="both", expand=True, padx=10, pady=10)
nb.add(ttk.Frame(nb), text="Plan y contexto"); nb.add(ttk.Frame(nb), text="Revisar orientación / recorte")
app = SimpleNamespace(dataset=SimpleNamespace(root=root), burst=SimpleNamespace(running=False), capture_lock=threading.Lock())
tab = register_review_tab(nb, app, backup_dir=b); nb.select(tab)
def pump(t):
    end = time.time() + t
    while time.time() < end: win.update(); time.sleep(0.02)
pump(1.0)
def shot(fname, label):
    win.lift(); win.attributes("-topmost", True); win.focus_force(); pump(0.8)
    x, y = win.winfo_rootx(), win.winfo_rooty()
    img = ImageGrab.grab((x, y, x + win.winfo_width(), y + win.winfo_height()))
    d = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("segoeuib.ttf", 18)
    except OSError: font = ImageFont.load_default()
    text = "DATOS SINTÉTICOS · " + label
    w = d.textbbox((0, 0), text, font=font)[2] + 20
    d.rectangle((img.width - w - 6, 6, img.width - 6, 34), fill="#FBF4E8", outline="#B58A42")
    d.text((img.width - w + 4, 9), text, fill="#795B25", font=font)
    img.save(out / fname)
tab.select(names[4]); shot("revision_etiquetas_general.png", "vista general")
tab.import_suspects(sus); pump(1.0); tab.select(tab.filtered[0]); shot("revision_etiquetas_sospechosas.png", "sospechosas")
app.burst.running = True; shot("revision_etiquetas_captura_en_curso.png", "captura en curso")
win.destroy()
print("ok", out)
