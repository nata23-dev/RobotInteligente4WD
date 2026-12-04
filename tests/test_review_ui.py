"""Pruebas de la pestaña "Revisión de etiquetas" (M0b) con datos SINTÉTICOS.

La pestaña se construye en una raíz Tk oculta (withdraw) con una aplicación
simulada; la integración del gancho usa el patrón existente de MainWindow.
"""

import gc
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import tkinter as tk
from tkinter import ttk
import unittest
from unittest.mock import patch

from dataset import labels
from dataset import review_tool as rt
from tests.test_labels import make_dataset, png
from tests.test_review_tool import snapshot
from ui.dataset_review import TAB_TITLE, LabelReviewTab


def wait(widget, condition, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        widget.update()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("Condición no alcanzada a tiempo")


class FakeApp:
    def __init__(self, root):
        self.dataset = SimpleNamespace(root=root)
        self.burst = SimpleNamespace(running=False)
        self.capture_lock = threading.Lock()


def key(keysym, widget=None):
    return SimpleNamespace(keysym=keysym, widget=widget)


class ReviewTabTests(unittest.TestCase):
    sessions = 4
    extra = ()

    def setUp(self):
        gc.collect()
        rt.reset_backup_session()
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root, self.names = make_dataset(self.base, sessions=self.sessions, extra=self.extra)
        self.before = snapshot(self.root)
        self.tk = tk.Tk()
        self.tk.withdraw()
        self.app = FakeApp(self.root)
        self.tab = LabelReviewTab(self.tk, self.app, backup_dir=self.base / "backups")
        self.tab.pack(fill="both", expand=True)
        wait(self.tk, lambda: self.tab.resolution is not None)
        self.active = patch.object(self.tab, "_active", return_value=True)
        self.active.start()

    def tearDown(self):
        self.active.stop()
        self.tk.destroy()
        rt.reset_backup_session()
        # Ninguna acción de la pestaña altera originales, recortes ni manifiesto.
        self.assertEqual(self.before, snapshot(self.root))
        self.temp.cleanup()
        gc.collect()

    def settle(self):
        wait(
            self.tk,
            lambda: not self.tab.busy and self.tab.worker.idle() and self.tab.results.empty(),
        )

    def record(self, name):
        return labels.resolve(self.root).by_original()[name]

    def press(self, keysym, widget=None):
        result = self.tab.on_key(key(keysym, widget or self.tab.canvas))
        self.settle()
        return result


class ConstructionAndFilterTests(ReviewTabTests):
    def test_builds_loads_and_shows_progress(self):
        self.assertEqual(len(self.tab.filtered), 12)
        self.assertIn("Revisadas 0 / 12", self.tab.progress.get())
        self.assertIn("Aceptadas por clase", self.tab.summary_text.get())
        self.assertIsNotNone(self.tab.current)
        for name in ("apply", "accept", "reject", "reject_flag", "undo", "next"):
            self.assertIn(name, self.tab.buttons)
        self.assertNotIn("CNN", self.tab.label_info.get())
        self.assertNotIn("confianza", self.tab.label_info.get().lower())

    def test_filters(self):
        tab = self.tab
        tab.f_shape.set("cilindro")
        tab.apply_filters()
        self.assertEqual(len(tab.filtered), 4)
        tab.f_session.set("s0")
        tab.apply_filters()
        self.assertEqual(tab.filtered, [self.names[1]])
        tab.f_shape.set("(todas)")
        tab.f_session.set("(todas)")
        tab.f_state.set("aceptada")
        tab.apply_filters()
        self.assertEqual(tab.filtered, [])
        tab.f_state.set("(todas)")
        tab.only_corrected.set(True)
        tab.apply_filters()
        self.assertEqual(tab.filtered, [])
        rt.apply_label(self.root, self.names[2], "cubo", "rojo", backup_dir=self.base / "b")
        rt.set_flags(self.root, self.names[3], ["sobreexpuesta"], backup_dir=self.base / "b")
        tab.reload()
        self.settle()
        self.assertEqual(tab.filtered, [self.names[2]])
        tab.only_corrected.set(False)
        tab.only_flags.set(True)
        tab.apply_filters()
        self.assertEqual(tab.filtered, [self.names[3]])

    def test_detail_shows_manifest_vs_effective_and_history(self):
        self.tab.select(self.names[0])
        self.settle()
        self.assertIn("Manifiesto: cubo/rojo", self.tab.label_info.get())
        self.press("2")
        self.assertIn("Efectiva: cilindro/rojo", self.tab.label_info.get())
        self.assertIn("corregida", self.tab.label_info.get())
        self.assertIn("cubo/rojo → cilindro/rojo", self.tab.history.get("1.0", "end"))
        wait(self.tk, lambda: "Brillo" in self.tab.metrics.get())


class ShortcutTests(ReviewTabTests):
    def test_shape_review_lighting_and_undo_shortcuts(self):
        name = self.names[0]
        self.tab.select(name)
        self.assertEqual(self.press("2"), "break")
        self.assertEqual(self.record(name)["shape"], "cilindro")
        self.press("3")
        self.assertEqual(self.record(name)["shape"], "prisma_triangular")
        self.press("0")
        record = self.record(name)
        self.assertEqual((record["shape"], record["negative_kind"]), ("no_objetivo", "objeto_rojo_ajeno"))
        self.press("1")
        self.assertEqual(self.record(name)["shape"], "cubo")
        self.press("A")
        self.assertEqual(self.record(name)["review_state"], "aceptada")
        self.press("r")
        self.assertEqual(self.record(name)["review_state"], "rechazada")
        self.press("l")
        self.assertIn("iluminacion_deficiente", self.record(name)["flags"])
        self.press("L")
        self.assertEqual(self.record(name)["flags"], ())
        for expected in (("iluminacion_deficiente",), ()):
            self.press("z")
            self.assertEqual(self.record(name)["flags"], expected)
        self.press("z")
        self.assertEqual(self.record(name)["review_state"], "aceptada")
        self.assertIn("Revisadas 1 / 12", self.tab.progress.get())

    def test_navigation_and_next_unreviewed(self):
        tab = self.tab
        first = tab.filtered[0]
        tab.select(first)
        self.press("Right")
        self.assertEqual(tab.current, tab.filtered[1])
        self.press("Left")
        self.assertEqual(tab.current, first)
        self.press("KP_2")
        self.assertEqual(self.record(first)["shape"], "cilindro")
        rt.set_review_state(self.root, tab.filtered[1], "aceptada", backup_dir=self.base / "b")
        tab.reload()
        self.settle()
        tab.select(first)
        tab.next_unreviewed()
        self.assertEqual(tab.current, tab.filtered[2])

    def test_typing_in_entries_does_not_trigger_shortcuts(self):
        name = self.tab.current
        entry = ttk.Entry(self.tab)
        self.assertIsNone(self.press("1", entry))
        self.assertIsNone(self.press("a", entry))
        self.assertEqual(self.record(name)["history_len"], 0)
        self.assertIsNone(self.press("x"))

    def test_inactive_tab_ignores_keys(self):
        self.active.stop()
        try:
            self.assertIsNone(self.tab.on_key(key("1", self.tab.canvas)))
        finally:
            self.active.start()


class ActionTests(ReviewTabTests):
    def test_apply_controls_and_undo(self):
        name = self.names[1]
        tab = self.tab
        tab.select(name)
        tab.shape_var.set("no_objetivo")
        tab.color_var.set("sin_color")
        tab.negative_var.set("mano_o_persona")
        tab.flag_vars["ocluida_por_mano"].set(True)
        tab.reason_var.set("se ve una mano")
        tab.apply_controls()
        self.settle()
        record = self.record(name)
        self.assertEqual((record["shape"], record["color"], record["negative_kind"]), ("no_objetivo", "sin_color", "mano_o_persona"))
        self.assertEqual(record["flags"], ("ocluida_por_mano",))
        events = labels.resolve(self.root).events
        self.assertEqual({e["reason"] for e in events}, {"se ve una mano"})
        self.assertEqual(len({e["group_id"] for e in events}), 1)
        tab.undo()
        self.settle()
        record = self.record(name)
        self.assertEqual((record["shape"], record["flags"]), ("cilindro", ()))
        self.assertTrue(list((self.base / "backups").iterdir()))

    def test_invalid_controls_are_reported_not_written(self):
        tab = self.tab
        tab.shape_var.set("cubo")
        tab.color_var.set("sin_color")
        tab.apply_controls()
        self.settle()
        self.assertIn("Color", tab.status.get())
        self.assertFalse((self.root / labels.CORRECTIONS).exists())

    def test_reject_and_flag(self):
        tab = self.tab
        name = tab.current
        tab.reject_and_flag()
        self.assertIn("Marque", tab.status.get())
        tab.flag_vars["desenfocada"].set(True)
        tab.reject_and_flag()
        self.settle()
        record = self.record(name)
        self.assertEqual((record["review_state"], record["flags"]), ("rechazada", ("desenfocada",)))

    def test_multiple_selection_batch_with_confirmation(self):
        tab = self.tab
        a, b, c = tab.filtered[:3]
        tab.select(a)
        tab.select(c, "range")
        self.assertEqual(tab.selected, {a, b, c})
        tab.select(b, "toggle")
        self.assertEqual(tab.selected, {a, c})
        with patch("ui.dataset_review.messagebox.askyesno", return_value=False) as asked:
            tab.review("aceptada")
            self.settle()
        asked.assert_called_once()
        self.assertFalse((self.root / labels.CORRECTIONS).exists())
        with patch("ui.dataset_review.messagebox.askyesno", return_value=True):
            tab.review("aceptada")
            self.settle()
        self.assertEqual({self.record(n)["review_state"] for n in (a, c)}, {"aceptada"})
        self.assertEqual(self.record(b)["review_state"], "sin_revisar")
        tab.undo()  # deshace el lote completo
        self.settle()
        self.assertEqual({self.record(n)["review_state"] for n in (a, c)}, {"sin_revisar"})
        tab.select_view()
        self.assertEqual(len(tab.selected), 12)

    def test_capture_in_progress_disables_review(self):
        tab = self.tab
        self.app.burst.running = True
        wait(self.tk, lambda: tab.locked)
        self.assertIn("disabled", tab.buttons["accept"].state())
        self.assertIn("Captura", tab.banner.get())
        self.press("a")
        tab.review("aceptada")
        tab.apply_controls()
        tab.undo()
        self.settle()
        self.assertFalse((self.root / labels.CORRECTIONS).exists())
        with self.assertRaises(PermissionError):
            tab._guard()
        self.app.burst.running = False
        with self.app.capture_lock:
            self.assertTrue(tab.capture_active())
        wait(self.tk, lambda: not tab.locked)
        self.assertNotIn("disabled", tab.buttons["accept"].state())

    def test_capture_starting_during_write_aborts_it(self):
        tab = self.tab
        name = tab.current

        def started():
            self.app.burst.running = True
            raise PermissionError("Captura de dataset en curso; revisión deshabilitada")

        with patch.object(tab, "_guard", side_effect=started):
            tab.review("aceptada")
            self.settle()
        self.assertIn("Captura", tab.status.get())
        self.assertEqual(self.record(name)["review_state"], "sin_revisar")


class SuspectImportTests(ReviewTabTests):
    def test_import_orders_queue_and_shows_global_warning(self):
        a, b, c = self.names[0], self.names[1], self.names[3]
        path = self.base / "sospechosas.csv"
        path.write_text(
            ",".join(labels.SUSPECT_COLUMNS)
            + "\r\n"
            + f'{c},color_discrepante,"dominante azul",alta,s1,cubo,rojo,sin_revisar\r\n'
            + f'{b},duplicado_ráfaga,"misma toma que {a} (grupo de 2)",baja,s0,cilindro,rojo,sin_revisar\r\n'
            + f'{c},forma_confundida_con_sesion,"cubo: 80% de sus imágenes en s1",media,s1,cubo,rojo,sin_revisar\r\n',
            encoding="utf-8-sig",
        )
        self.tab.import_suspects(path)
        wait(self.tk, lambda: self.tab.suspects is not None)
        self.assertTrue(self.tab.only_suspects.get())
        self.assertEqual(self.tab.filtered, sorted([a, b]) + [c])
        self.assertIn("forma_confundida_con_sesion", self.tab.banner.get())
        self.tab.select(b)
        self.assertIn("Sospecha M0", self.tab.label_info.get())

    def test_bad_suspects_file_reports_error(self):
        path = self.base / "malo.csv"
        path.write_text("a,b\r\n1,2\r\n", encoding="utf-8")
        self.tab.import_suspects(path)
        wait(self.tk, lambda: "Error" in self.tab.status.get())
        self.assertIn("Encabezado", self.tab.status.get())
        self.assertIsNone(self.tab.suspects)


class UnreadableImageTests(ReviewTabTests):
    sessions = 1
    extra = (
        ("images/cubo/x/vacia.png", "cubo", "rojo", "x", b""),
        ("images/cubo/x/corrupta.png", "cubo", "rojo", "x", b"no es png"),
        ("images/cubo/x/buena.png", "cubo", "rojo", "x", png(3)),
    )

    def test_zero_byte_and_corrupt_images_do_not_break_ui(self):
        from ui.dataset_review import _decode

        tab = self.tab
        self.assertIsNone(_decode(self.root, "images/cubo/x/vacia.png"))
        self.assertIsNone(_decode(self.root, "images/cubo/x/corrupta.png"))
        self.assertIsNotNone(_decode(self.root, "images/cubo/x/buena.png"))
        tab.f_session.set("x")
        tab.apply_filters()
        tab._redraw()
        shown = set(tab.visible)  # depende de la geometría Tk: al menos dos celdas
        self.assertIn("images/cubo/x/corrupta.png", shown)
        wait(self.tk, lambda: all(n in tab.unreadable or n in tab.photos for n in shown))
        for name in shown:
            if name.endswith("buena.png"):
                self.assertIn(name, tab.photos)
            else:
                self.assertIn(name, tab.unreadable)
        tab._redraw()
        texts = [tab.canvas.itemcget(i, "text") for i in tab.canvas.find_all() if tab.canvas.type(i) == "text"]
        self.assertIn("ilegible", texts)
        tab.select("images/cubo/x/vacia.png")
        wait(self.tk, lambda: "ilegible" in str(tab.image_label.cget("text")))
        self.press("2")
        self.assertEqual(self.record("images/cubo/x/vacia.png")["shape"], "cilindro")


class ManyThumbnailsTests(ReviewTabTests):
    sessions = 400  # 1200 originales

    def test_grid_is_virtualized(self):
        tab = self.tab
        self.assertEqual(len(tab.filtered), 1200)
        tab._redraw()
        # Solo se dibujan y piden las celdas visibles, no las 1200.
        self.assertLess(len(tab.visible), 60)
        self.assertLess(len(tab.canvas.find_all()), 6 * len(tab.visible) + 5)
        self.assertLessEqual(len(tab.requested | set(tab.photos) | tab.unreadable), 2 * len(tab.visible))
        tab.select(tab.filtered[-1])
        tab._redraw()
        self.assertIn(tab.filtered[-1], tab.visible)


class HookIntegrationTests(unittest.TestCase):
    """El gancho registra la pestaña en Dataset Studio (patrón MainWindow existente)."""

    def test_tab_registered_in_dataset_advanced(self):
        from app.application import Application
        from app.config import defaults
        from hardware.bridge import HTTPBridge
        from hardware.camera import Camera
        from tests.test_ui_redesign import pump
        from ui.dataset_advanced import DatasetAdvanced
        from ui.main_window import MainWindow

        gc.collect()
        with tempfile.TemporaryDirectory() as d:
            root, names = make_dataset(d, sessions=1)
            config = defaults()
            config["dataset_dir"] = str(root)
            with patch("app.application.load", return_value=config), patch.object(
                HTTPBridge, "request", side_effect=AssertionError("Hardware prohibido")
            ), patch.object(Camera, "_open", side_effect=AssertionError("Cámara prohibida")):
                from hardware.simulator import Simulator
                app = Application(bridge_factory=lambda _c: (s := Simulator(), s, s, s))
                window = MainWindow(app)
                try:
                    pump(window, 0.1)
                    advanced = DatasetAdvanced(window.dataset)
                    tab = advanced.label_review
                    notebook = tab.master
                    titles = [notebook.tab(t, "text") for t in notebook.tabs()]
                    self.assertEqual(titles[-1], TAB_TITLE)
                    self.assertEqual(len(titles), 3)
                    wait(window, lambda: tab.resolution is not None)
                    self.assertEqual(len(tab.filtered), 3)
                    self.assertFalse(tab._active())  # otra pestaña seleccionada
                    notebook.select(tab)
                    pump(window, 0.1)
                    self.assertTrue(tab._active())
                    advanced.close()
                    pump(window, 0.05)
                    self.assertTrue(tab.closed)
                    self.assertFalse((root / labels.CORRECTIONS).exists())
                finally:
                    app.close()
                    window.destroy()
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
