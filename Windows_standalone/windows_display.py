"""Windows monitor metrics and scaling for the ExploreMag controls."""

import ctypes
from ctypes import wintypes
from tkinter import font as tkfont, ttk
from weakref import WeakKeyDictionary


_user = ctypes.WinDLL("user32", use_last_error=True)


def _winapi(name, result, *arguments):
    function = getattr(_user, name)
    function.restype = result
    function.argtypes = arguments
    return function


class _MonitorInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD), ("bounds", wintypes.RECT),
        ("work", wintypes.RECT), ("flags", wintypes.DWORD),
    ]


_get_ancestor = _winapi("GetAncestor", wintypes.HWND, wintypes.HWND, wintypes.UINT)
_monitor_from_window = _winapi(
    "MonitorFromWindow", wintypes.HMONITOR, wintypes.HWND, wintypes.DWORD
)
_get_monitor_info = _winapi(
    "GetMonitorInfoW", wintypes.BOOL, wintypes.HMONITOR, ctypes.POINTER(_MonitorInfo)
)
_get_window_rect = _winapi(
    "GetWindowRect", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT)
)
_get_client_rect = _winapi(
    "GetClientRect", wintypes.BOOL, wintypes.HWND, ctypes.POINTER(wintypes.RECT)
)
_set_window_pos = _winapi(
    "SetWindowPos", wintypes.BOOL, wintypes.HWND, wintypes.HWND, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
)
_get_dpi = None
if hasattr(_user, "GetDpiForWindow"):
    _get_dpi = _winapi("GetDpiForWindow", wintypes.UINT, wintypes.HWND)


def _window_handle(window):
    child = window.winfo_id()
    return _get_ancestor(child, 2) or child  # GA_ROOT, the native Tk wrapper


def monitor_metrics(window):
    hwnd = _window_handle(window)
    monitor = _monitor_from_window(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
    info = _MonitorInfo(size=ctypes.sizeof(_MonitorInfo))
    if _get_monitor_info(monitor, ctypes.byref(info)):
        work = (info.work.left, info.work.top, info.work.right, info.work.bottom)
    else:
        work = (0, 0, window.winfo_screenwidth(), window.winfo_screenheight())
    dpi = _get_dpi(hwnd) if _get_dpi else 0
    return monitor, work, dpi or round(float(window.tk.call("tk", "scaling")) * 72)


def constrain_window(window, work, minimum, preferred=None):
    """Cap a restored window's native bounds at the current monitor work area."""
    hwnd = _window_handle(window)
    rect, client = wintypes.RECT(), wintypes.RECT()
    if not (_get_window_rect(hwnd, ctypes.byref(rect)) and
            _get_client_rect(hwnd, ctypes.byref(client))):
        return
    left, top, right, bottom = work
    width, height = client.right, client.bottom
    frame_width = max(0, rect.right - rect.left - width)
    frame_height = max(0, rect.bottom - rect.top - height)
    available = (max(1, right - left - frame_width), max(1, bottom - top - frame_height))
    window.minsize(*(min(value, limit) for value, limit in zip(minimum, available)))
    if window.state() != "normal":
        return
    requested = preferred or (width, height)
    target = tuple(min(value, limit) for value, limit in zip(requested, available))
    outer_width, outer_height = target[0] + frame_width, target[1] + frame_height
    x = max(left, min(rect.left, right - outer_width))
    y = max(top, min(rect.top, bottom - outer_height))
    if (x, y, *target) != (rect.left, rect.top, width, height):
        _set_window_pos(hwnd, None, x, y, outer_width, outer_height, 0x14)  # no activation or z-order change
    return requested, target


class ControlScale:
    """Resize the fonts and distances owned by one widget tree from their originals."""

    def __init__(self, root):
        self.root = root
        self.style = ttk.Style(root)
        self.pixels_per_point = float(root.tk.call("tk", "scaling"))
        self.fonts = {}
        self.distances = WeakKeyDictionary()
        self.factor = 1.0

    def _font(self, specification):
        key = self.root.tk.splitlist(self.root.tk.call("font", "actual", specification))
        if key not in self.fonts:
            settings = {option[1:]: value for option, value in zip(key[::2], key[1::2])}
            font = tkfont.Font(root=self.root, **settings)
            size = font.cget("size")
            pixels = size * self.pixels_per_point if size > 0 else -size
            self.fonts[key] = (font, pixels)
        return self.fonts[key]

    @property
    def default_pixels(self):
        return self._font("TkDefaultFont")[1]

    def register(self, parent):
        pending = [parent]
        while pending:
            widget = pending.pop()
            pending.extend(widget.winfo_children())
            if widget in self.distances:
                continue
            options = widget.keys()
            if "font" in options and widget.cget("font"):
                font, _ = self._font(widget.cget("font"))
                widget.configure(font=font)
            elif isinstance(widget, (ttk.Button, ttk.Checkbutton, ttk.Label,
                                     ttk.LabelFrame, ttk.Radiobutton)):
                style = str(widget.cget("style")) or widget.winfo_class()
                label = ".Label" if isinstance(widget, ttk.LabelFrame) else ""
                font, _ = self._font(self.style.lookup(style + label, "font") or "TkDefaultFont")
                local_style = "ExploreMag." + style
                self.style.configure(local_style + label, font=font)
                widget.configure(style=local_style)

            dimensions = {}
            for name in ("padding", "wraplength"):
                if name in options and widget.cget(name):
                    dimensions[name] = self._pixels(widget, widget.cget(name))
            manager = widget.winfo_manager()
            spacing = {}
            if manager in ("grid", "pack"):
                settings = getattr(widget, manager + "_info")()
                spacing = {name: self._pixels(widget, settings[name])
                           for name in ("padx", "pady", "ipadx", "ipady") if settings.get(name)}
            self.distances[widget] = (dimensions, manager, spacing)
            self._apply_distances(widget, self.distances[widget])
        self._apply_fonts()

    @staticmethod
    def _pixels(widget, value):
        parts = widget.tk.splitlist(value if isinstance(value, tuple) else str(value))
        return tuple(widget.winfo_pixels(str(part)) for part in parts)

    def _apply_distances(self, widget, original):
        def scaled(values):
            return tuple(round(value * self.factor) for value in values)

        dimensions, manager, spacing = original
        if dimensions:
            widget.configure(**{
                name: scaled(values)[0] if name == "wraplength" else scaled(values)
                for name, values in dimensions.items()
            })
        if spacing and widget.winfo_manager() == manager:
            getattr(widget, manager + "_configure")(**{
                name: scaled(values) if len(values) > 1 else scaled(values)[0]
                for name, values in spacing.items()
            })

    def _apply_fonts(self):
        for font, pixels in self.fonts.values():
            size = -max(1, round(pixels * self.factor))
            if font.cget("size") != size:
                font.configure(size=size)

    def set_factor(self, factor):
        if factor == self.factor:
            return
        self.factor = factor
        self._apply_fonts()
        for widget, original in list(self.distances.items()):
            if widget.winfo_exists():
                self._apply_distances(widget, original)
            else:
                self.distances.pop(widget)


class MonitorLayout:
    """Fit the live main viewport within the current monitor's work area."""

    def __init__(self, root, layout, plots):
        self.root = root
        self.layout = layout
        self.plots = plots
        self.controls = ControlScale(root)
        self.initial_dpi = round(self.controls.pixels_per_point * 72)
        self.controls.register(layout.content)
        root.update_idletasks()
        self.full_size = layout.minimum_size()
        self.last_view = None
        self.last_monitor = monitor_metrics(root)
        self.last_state = root.state()
        self.minimum = root.minsize()
        self.restore_size = None
        self.constrained_size = None
        self.last_normal_size = None
        self.pending = None
        root.bind("<Configure>", self._changed, add="+")
        root.bind("<Map>", self._changed, add="+")
        self._poll()

    def _poll(self):
        self._schedule()
        self.layout.refresh()
        self.plots.sync_windows()
        self.root.after(350, self._poll)

    def _changed(self, event):
        if event.widget is self.root:
            self._schedule()

    def _schedule(self):
        if self.pending is None:
            self.pending = self.root.after_idle(self._update)

    def _update(self):
        self.pending = None
        state = self.root.state()
        if not self.root.winfo_ismapped() or state == "iconic":
            return
        metrics = monitor_metrics(self.root)
        client = (self.root.winfo_width(), self.root.winfo_height())
        if metrics != self.last_monitor or state != self.last_state:
            self.last_monitor = metrics
            self.last_state = state
            sizing = constrain_window(self.root, metrics[1], self.minimum, self.restore_size)
            if sizing is not None:
                requested, target = sizing
                if requested == target:
                    self.restore_size = None
                elif self.restore_size is None:
                    self.restore_size = self.last_normal_size or requested
                self.constrained_size = target
        elif state == "normal" and self.restore_size and client != self.constrained_size:
            # A manual resize takes precedence over the former restored size.
            self.restore_size = None
        if state == "normal":
            self.last_normal_size = client
        _, (left, top, right, bottom), dpi = metrics
        width = min(self.layout.winfo_width(), right - left)
        height = min(self.layout.winfo_height(), bottom - top)
        view = width, height, dpi
        if min(width, height) < 2 or view == self.last_view:
            return
        self.last_view = view
        native = dpi / self.initial_dpi
        # Leave the desktop font intact when there is room. A readable pixel size
        # is the lower limit; the viewport scrolls if the controls still overflow.
        pixels = self.controls.default_pixels
        fit = min(round(pixels * native), int(pixels * min(
            width / self.full_size[0], height / self.full_size[1]
        )))
        size = max(min(11, round(pixels * native)), fit)
        factor = native if size == round(pixels * native) else size / pixels
        self.controls.set_factor(factor)
        self.layout.set_compact(width < self.full_size[0] * factor)
        self.layout.set_scale(factor)
        self.plots.set_main_scale(factor * self.initial_dpi / 96)
        self.layout.refresh()


def fit_component_map(figure):
    """Lay out the geographic axes and align the full colorbar outline at draw time."""
    map_axis = figure.axes[0]
    bar = next((ax._colorbar for ax in figure.axes if hasattr(ax, "_colorbar")), None)
    # Geographic labels may be far outside a regional or polar viewport.
    # Only frame decorations should reserve surrounding figure margins.
    for label in map_axis.texts:
        if label.get_transform() != map_axis.transAxes and not hasattr(label, "xy"):
            label.set_clip_on(True)
            label.set_clip_path(map_axis.patch)
    figure.set_layout_engine("constrained")
    if bar is None:
        return
    mappable, label, extend = bar.mappable, bar.ax.get_ylabel(), bar.extend
    bar.remove()
    grid = figure.add_gridspec(1, 2, width_ratios=(32, 1))
    map_axis.set_subplotspec(grid[0])
    cax = figure.add_subplot(grid[1])
    bar = figure.colorbar(mappable, cax=cax, extend=extend, label=label)
    extension_locator = cax.get_axes_locator()

    def locate(ax, renderer):
        from matplotlib.transforms import Bbox

        slot = ax.get_position(original=True)
        body = extension_locator(ax, renderer)
        active = next(a for a in figure.axes if a is not ax and a.get_visible())
        frame = active.get_position()
        bottom = (body.y0 - slot.y0) / slot.height
        top = (body.y1 - slot.y0) / slot.height
        return Bbox.from_extents(slot.x0, frame.y0 + bottom * frame.height,
                                 slot.x1, frame.y0 + top * frame.height)

    cax.set_axes_locator(locate)
