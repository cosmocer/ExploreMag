"""Scale embedded TkAgg figures using the Windows window that contains them."""

from types import SimpleNamespace
from weakref import WeakKeyDictionary, WeakSet

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from windows_display import constrain_window, monitor_metrics


class PlotDisplay:
    def __init__(self, root):
        self.root = root
        self.main_scale = monitor_metrics(root)[2] / 96
        self.canvases = WeakSet()
        self.windows = WeakKeyDictionary()

        class WindowsCanvas(FigureCanvasTkAgg):
            def __init__(canvas, figure=None, master=None):
                super().__init__(figure, master)
                self.canvases.add(canvas)

            def _update_device_pixel_ratio(canvas, event=None):
                widget = canvas.get_tk_widget()
                width, height = widget.winfo_width(), widget.winfo_height()
                if min(width, height) < 2:
                    return
                window = widget.winfo_toplevel()
                ratio = self.main_scale if window is self.root else monitor_metrics(window)[2] / 96
                if canvas._set_device_pixel_ratio(ratio):
                    # Recreate the Tk photo buffer at the viewport's existing size.
                    canvas.resize(SimpleNamespace(width=width, height=height))

        self.canvas_class = WindowsCanvas

    def set_main_scale(self, ratio):
        self.main_scale = ratio
        for canvas in self.canvases:
            widget = canvas.get_tk_widget()
            if widget.winfo_exists() and widget.winfo_toplevel() is self.root:
                canvas._update_device_pixel_ratio()

    def sync_windows(self):
        for canvas in self.canvases:
            widget = canvas.get_tk_widget()
            if not widget.winfo_exists() or not widget.winfo_ismapped():
                continue
            window = widget.winfo_toplevel()
            if window is self.root:
                continue
            metrics = monitor_metrics(window), window.state()
            previous, minimum = self.windows.get(window, (None, window.minsize()))
            if metrics != previous:
                constrain_window(window, metrics[0][1], minimum)
                self.windows[window] = (metrics, minimum)
            canvas._update_device_pixel_ratio()
