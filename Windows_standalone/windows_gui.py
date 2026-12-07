"""Responsive startup and main-window sizing for the Windows distribution."""

import ctypes
from ctypes import wintypes
from concurrent.futures import Future
from datetime import timezone
import sys
from threading import Thread
import tkinter as tk
from tkinter import ttk
from tkinter import font as tkfont

from exploremag_startup import parse_gui_arguments, show_rules_of_the_road
from windows_layout import UnifiedLayout
from windows_display import MonitorLayout, fit_component_map, monitor_metrics


def _fit_window(window, width, height, *, minimum):
    """Center a startup window within the work area containing its owner."""
    _, (left, top, right, bottom), _ = monitor_metrics(window.master or window)
    work_width = right - left
    work_height = bottom - top
    width = min(width, max(1, work_width - 32))
    height = min(height, max(1, work_height - 64))
    x = left + (work_width - width) // 2
    y = top + (work_height - height - 32) // 2
    window.minsize(min(minimum[0], width), min(minimum[1], height))
    window.geometry(f"{width}x{height}+{x}+{max(top, y)}")


def _load_application(root):
    """Process Tk events while the scientific dependencies import."""
    loaded = Future()
    cancelled = False
    poll_timer = None

    def load():
        try:
            from ExploreMag import ExploreMagAnalyzer
        except BaseException as error:
            loaded.set_exception(error)
        else:
            loaded.set_result(ExploreMagAnalyzer)

    def poll():
        nonlocal poll_timer
        poll_timer = None
        if loaded.done():
            root.quit()
        else:
            poll_timer = root.after(40, poll)

    def cancel():
        nonlocal cancelled
        cancelled = True
        root.quit()

    root.protocol("WM_DELETE_WINDOW", cancel)
    Thread(target=load, name="ExploreMag imports", daemon=True).start()
    poll_timer = root.after(0, poll)
    root.mainloop()
    if poll_timer is not None:
        root.after_cancel(poll_timer)
    if not cancelled:
        return loaded.result()


def launch(argv):
    args = parse_gui_arguments(argv, description="ExploreMag magnetic-data viewer and analyzer")
    if not getattr(sys, "frozen", False):
        # The packaged executable gets the same setting from its manifest.
        set_context = getattr(ctypes.windll.user32, "SetProcessDpiAwarenessContext", None)
        if set_context:
            set_context.argtypes = (wintypes.HANDLE,)
            set_context.restype = wintypes.BOOL
            set_context(wintypes.HANDLE(-4))
        else:
            # Windows 8.1 supports per-monitor awareness without the V2 context.
            ctypes.windll.shcore.SetProcessDpiAwareness(2)

    root = tk.Tk()
    root.withdraw()
    try:
        show_rules_of_the_road(
            root,
            place_dialog=lambda dialog: _fit_window(dialog, 780, 620, minimum=(560, 400)),
        )
        root.title("ExploreMag")
        loading = ttk.Label(root, text="Starting ExploreMag…", padding=24, anchor="center")
        loading.pack(fill="both", expand=True)
        _fit_window(root, 360, 110, minimum=(280, 80))
        root.deiconify()
        analyzer = _load_application(root)
        if analyzer is None:
            return 0

        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        import ExploreMag
        from windows_downloads import WindowsDownloads
        from windows_figures import PlotDisplay

        plots = PlotDisplay(root)
        # Both shared GUI builders embed their own TkAgg canvases. Select the
        # Windows backend only here, after the launcher has created its root.
        ExploreMag.FigureCanvasTkAgg = ExploreMag.viewer.FigureCanvasTkAgg = plots.canvas_class

        class SingleSiteToolbar(NavigationToolbar2Tk):
            toolitems = tuple(
                tool for tool in NavigationToolbar2Tk.toolitems
                if tool[3] not in {"pan", "zoom"}
            )

        class WindowsAnalyzer(WindowsDownloads, analyzer):
            def __init__(self, initial_file=None):
                # The shared viewer always constructs its own tk.Tk(). A second
                # interpreter would orphan the launcher's window, fonts and
                # canvases, so hand it the existing root for that one call.
                tkinter_module = ExploreMag.viewer.tk
                create_root = tkinter_module.Tk
                tkinter_module.Tk = lambda *args, **kwargs: root
                try:
                    super().__init__(initial_file=initial_file)
                finally:
                    tkinter_module.Tk = create_root

            def _show_rules_of_the_road(self):
                # The launcher already obtained the acknowledgement for this run.
                pass

            MLT_LINE_COLORS = {0: "blue", 6: "orange", 12: "red", 18: "purple"}

            def _build_interface(self):
                window = self.root
                self._layout = UnifiedLayout(window)
                self._layout.pack(fill="both", expand=True)
                # The shared builders grid the query frame and the main pane
                # directly on self.root, which cannot share the window with the
                # packed scrolling layout. Point them at its content frame.
                self.root = self._layout.content
                try:
                    super()._build_interface()
                finally:
                    self.root = window
                content = self._layout.content
                query = self._find_label_frame(content, "Ground-level magnetic field data download query")
                pane = next(child for child in content.winfo_children()
                            if isinstance(child, ttk.Panedwindow))
                self._layout.index_download_button = self._find_button(
                    query, "Download and save SuperMAG indices"
                )
                self._layout.custom_supermag_button = self._find_button(query, "Custom SuperMAG")
                self._layout.fit(query, pane)

            @staticmethod
            def _find_button(parent, text):
                pending = [parent]
                while pending:
                    widget = pending.pop()
                    if isinstance(widget, ttk.Button) and widget.cget("text") == text:
                        return widget
                    pending.extend(widget.winfo_children())
                raise LookupError(text)

            def _build_left_panel(self, parent):
                super()._build_left_panel(parent)
                for listbox in (self.lat_listbox, self.lon_listbox):
                    listbox.configure(height=4)

            def _build_right_panel(self, parent):
                super()._build_right_panel(parent)
                self._map_header = self._layout.arrange_station_map(
                    self._find_label_frame(parent, "Station map")
                )
                self._single_header = self._layout.arrange_single_plot(
                    self._find_label_frame(parent, "Single-site plot")
                )
                self._layout.arrange_analysis(self._find_label_frame(parent, "Pulsation analysis"))

            def _create_component_map_figure(self, *args, **kwargs):
                figure = super()._create_component_map_figure(*args, **kwargs)
                fit_component_map(figure)
                figure._windows_component_map = True
                return figure

            def _set_map_axis_projection(self, record, polar):
                super()._set_map_axis_projection(record, polar)
                source = record["source_axis"]
                alternate = record.get("alternate_axis")
                if getattr(source.figure, "_windows_component_map", False):
                    source.set_in_layout(source.get_visible())
                    if alternate is not None:
                        alternate.set_subplotspec(source.get_subplotspec())
                        for label in alternate.texts:
                            if label.get_transform() != alternate.transAxes and not hasattr(label, "xy"):
                                label.set_clip_on(True)
                                label.set_clip_path(alternate.patch)
                    source.figure.canvas.draw_idle()

            def _mlt_meridian_coordinates(self, mlt, reference, minimum_latitude):
                if reference.utcoffset() is not None:
                    reference = reference.astimezone(timezone.utc).replace(tzinfo=None)
                return super()._mlt_meridian_coordinates(mlt, reference, minimum_latitude)

            def _place_plot_toolbar(self, container, toolbar, header, column, toolbar_class):
                # The shared draw routines create a toolbar inside the canvas
                # container. Attach its replacement to the separate header.
                if toolbar.master is header:
                    return toolbar
                canvas = toolbar.canvas
                for callback in (toolbar._id_press, toolbar._id_release, toolbar._id_drag):
                    canvas.mpl_disconnect(callback)
                toolbar.destroy()
                toolbar = toolbar_class(canvas, header, pack_toolbar=False)
                toolbar.update()
                toolbar.update_idletasks()
                buttons_width = sum(child.winfo_reqwidth() for child in toolbar.pack_slaves())
                toolbar.configure(width=buttons_width + 8)
                toolbar.grid(row=0, column=column, sticky="ew", padx=(0, "3p"))
                if hasattr(self, "_monitor_layout"):
                    self._monitor_layout.controls.register(toolbar)
                plot_height = 3 * tkfont.nametofont("TkDefaultFont").metrics("linespace")
                self._layout.set_plot_minimum(container, plot_height)
                return toolbar

            def _clear_container(self, container):
                # Header toolbars live outside the shared canvas containers.
                if container is self.map_container:
                    toolbar = self.map_toolbar
                elif container is self.single_plot_container:
                    toolbar = self.single_toolbar
                else:
                    toolbar = None
                if toolbar is not None and toolbar.winfo_exists():
                    toolbar.destroy()
                super()._clear_container(container)

            def _setup_map_toolbar(self):
                self.map_toolbar = self._place_plot_toolbar(
                    self.map_container, self.map_toolbar, self._map_header, 5, NavigationToolbar2Tk
                )
                self._layout.set_map_toolbar(self.map_toolbar)

            def _setup_single_toolbar(self):
                self.single_toolbar = self._place_plot_toolbar(
                    self.single_plot_container, self.single_toolbar, self._single_header, 2, SingleSiteToolbar
                )

            def _draw_empty_map(self):
                super()._draw_empty_map()
                self._setup_map_toolbar()

            def _draw_empty_single_plot(self):
                super()._draw_empty_single_plot()
                self._setup_single_toolbar()

            def draw_station_map(self):
                original = self.map_toolbar
                super().draw_station_map()
                if self.map_toolbar is not original:
                    self._setup_map_toolbar()

            def plot_selected_station(self):
                original = self.single_toolbar
                super().plot_selected_station()
                if self.single_toolbar is not original:
                    self._setup_single_toolbar()

        root.withdraw()
        loading.destroy()
        app = WindowsAnalyzer(initial_file=args.data_file)
        root.update_idletasks()
        _fit_window(root, 1450, 900, minimum=(640, 400))
        app._monitor_layout = MonitorLayout(root, app._layout, plots)
        root.deiconify()
        app.run()
        return 0
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass
