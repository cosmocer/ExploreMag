"""Responsive single-window layout for the Windows distribution."""

import tkinter as tk
from tkinter import ttk


class UnifiedLayout(ttk.Frame):
    """Fill the Windows work area and scroll when the shared layout needs more room."""

    def __init__(self, root):
        super().__init__(root)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.content = ttk.Frame(self.canvas, padding="8p")
        self._item = self.canvas.create_window(0, 0, anchor="nw", window=self.content)
        self._horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self._vertical = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(
            xscrollcommand=self._horizontal.set, yscrollcommand=self._vertical.set
        )
        self._resize_pending = None
        self.compact = False
        self._sash_space = self.winfo_pixels("8p")
        self._sash_pixels = self._sash_space
        self._edge_padding = self._sash_space
        self._plot_heights = {}
        self._scale = 1.0
        self._map_toolbar = None
        self.bind("<Configure>", self._schedule_resize)
        self.content.bind("<Configure>", self._schedule_resize)
        root.bind("<MouseWheel>", self._wheel, add="+")
        root.bind("<Shift-MouseWheel>", self._wheel, add="+")
        root.bind("<FocusIn>", self._focus, add="+")

    def fit(self, query, pane):
        self.pane = pane
        self.left, self.right = (pane.nametowidget(name) for name in pane.panes())
        self._arrange_query(query)
        self._compact_setup(self.left)
        for panel in (query, self.left, self.right, pane):
            panel.bind("<Configure>", self._schedule_resize, add="+")
        self._schedule_resize()

    @staticmethod
    def _compact_setup(parent):
        for widget in parent.winfo_children():
            if isinstance(widget, (ttk.Frame, ttk.LabelFrame)):
                widget.configure(padding=3)
                UnifiedLayout._compact_setup(widget)
            if widget.winfo_manager() == "grid":
                widget.grid_configure(pady=0)
            if isinstance(widget, ttk.Label) and widget.cget("text").startswith("Color bars use"):
                widget.configure(wraplength=widget.winfo_pixels("1.3i"))


    def _contains(self, widget):
        while widget is not None:
            if widget is self.content:
                return True
            widget = widget.master
        return False

    def _wheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root) or event.widget
        if widget is not self.canvas and isinstance(
            widget, (tk.Listbox, tk.Canvas, tk.Text, ttk.Treeview, ttk.Combobox)
        ):
            return
        if not event.delta or (widget is not self.canvas and not self._contains(widget)):
            return
        horizontal = event.state & 1 or not self._vertical.winfo_ismapped()
        scrollbar = self._horizontal if horizontal else self._vertical
        if scrollbar.winfo_ismapped():
            scroll = self.canvas.xview_scroll if horizontal else self.canvas.yview_scroll
            steps = max(1, abs(event.delta) // 120)
            scroll(-steps if event.delta > 0 else steps, "units")
            return "break"

    def _focus(self, event):
        if self._contains(event.widget):
            self.reveal(event.widget)

    def _arrange_query(self, query):
        # Give the inherited rows independent column widths.
        rows = {}
        for widget in query.grid_slaves():
            info = widget.grid_info()
            rows.setdefault(info["row"], []).append((info, widget))
            widget.grid_forget()
        for column in range(13):
            query.columnconfigure(column, weight=int(column == 0))
        filters = ttk.Frame(query)
        filters.grid(row=1, column=0, sticky="ew", pady=2)
        for index, controls in sorted(rows.items()):
            if index in (1, 2):
                row = ttk.Frame(filters)
                row.grid(row=0, column=index - 1, sticky="w")
                if index == 2:
                    self._bounds = row
            else:
                row = ttk.Frame(query)
                row.grid(row=index, column=0, sticky="ew", pady=2)
            for column, (info, widget) in enumerate(sorted(controls, key=lambda item: (item[0]["row"], item[0]["column"]))):
                stretch = isinstance(widget, ttk.Progressbar) or (
                    isinstance(widget, ttk.Entry) and info["columnspan"] > 1
                )
                row.columnconfigure(column, weight=int(stretch))
                if isinstance(widget, ttk.Entry) and stretch:
                    widget.configure(width=22)
                if isinstance(widget, ttk.Label) and widget.cget("textvariable"):
                    widget.configure(wraplength=query.winfo_pixels("3i"))
                widget.grid(in_=row, row=0, column=column, sticky="ew" if stretch else "w", padx=3)
                widget.lift()

    def set_compact(self, compact):
        if self.compact == compact:
            return
        self.compact = compact
        self._bounds.grid_configure(row=int(compact), column=int(not compact))
        for column, widget in enumerate(self._map_display_controls, start=9):
            widget.grid_configure(row=int(compact), column=column - (9 if compact else 0))
        self._place_map_toolbar()
        self.refresh()

    def set_scale(self, factor):
        self._scale = factor
        self._sash_space = max(1, round(self._sash_pixels * factor))
        padding = round(self._edge_padding * factor)
        self.content.configure(padding=(padding // 2 if self.compact else padding, padding))
        for container, height in self._plot_heights.items():
            container.configure(height=max(1, round(height * factor)))

    def set_plot_minimum(self, container, height):
        self._plot_heights[container] = height
        container.configure(width=1, height=max(1, round(height * self._scale)))
        container.pack_propagate(False)

    def set_map_toolbar(self, toolbar):
        self._map_toolbar = toolbar
        self._place_map_toolbar()

    def _place_map_toolbar(self):
        if self._map_toolbar is not None and self._map_toolbar.winfo_exists():
            self._map_toolbar.grid_configure(
                row=int(self.compact), column=0 if self.compact else 5,
                columnspan=7 if self.compact else 1,
                sticky="w" if self.compact else "ew",
            )

    def _schedule_resize(self, _event=None):
        if self._resize_pending is None:
            self._resize_pending = self.after_idle(self._resize)

    def refresh(self):
        self._schedule_resize()

    def minimum_size(self):
        return self.content.winfo_reqwidth(), self.content.winfo_reqheight()

    def _resize(self):
        self._resize_pending = None
        if not hasattr(self, "pane"):
            return
        left_width = self.left.winfo_reqwidth()
        right_width = self.right.winfo_reqwidth()
        sash_space = self._sash_space
        pane_width = left_width + right_width + sash_space
        pane_height = max(self.left.winfo_reqheight(), self.right.winfo_reqheight())
        if (int(self.pane.cget("width")), int(self.pane.cget("height"))) != (pane_width, pane_height):
            self.pane.configure(width=pane_width, height=pane_height)
        minimum_width, minimum_height = self.minimum_size()
        width, height = self.winfo_width(), self.winfo_height()
        bar_width = self._vertical.winfo_reqwidth()
        bar_height = self._horizontal.winfo_reqheight()
        show_y = height < minimum_height or (
            width < minimum_width and height - bar_height < minimum_height
        )
        show_x = width - (bar_width if show_y else 0) < minimum_width
        if show_x:
            self._horizontal.grid(row=1, column=0, sticky="ew")
        else:
            self._horizontal.grid_remove()
            self.canvas.xview_moveto(0)
        if show_y:
            self._vertical.grid(row=0, column=1, sticky="ns")
        else:
            self._vertical.grid_remove()
            self.canvas.yview_moveto(0)
        content_width = max(minimum_width, width - (bar_width if show_y else 0))
        content_height = max(minimum_height, height - (bar_height if show_x else 0))
        self.canvas.itemconfigure(self._item, width=content_width, height=content_height)
        self.canvas.configure(scrollregion=(0, 0, content_width, content_height))
        maximum = self.pane.winfo_width() - right_width - sash_space
        if maximum >= left_width:
            position = self.pane.sashpos(0)
            target = min(maximum, max(left_width, position))
            if position != target:
                self.pane.sashpos(0, target)

    def reveal(self, widget):
        """Bring a focused control into view when navigating by keyboard."""
        for axis in ("x", "y"):
            origin = getattr(self.content, f"winfo_root{axis}")()
            edge = getattr(widget, f"winfo_root{axis}")() - origin
            dimension = "width" if axis == "x" else "height"
            size = getattr(widget, f"winfo_{dimension}")()
            view_size = getattr(self.canvas, f"winfo_{dimension}")()
            view_start = getattr(self.canvas, f"canvas{axis}")(0)
            if edge < view_start:
                target = edge
            elif edge + size > view_start + view_size:
                target = min(edge, edge + size - view_size)
            else:
                continue
            content_size = getattr(self.content, f"winfo_{dimension}")()
            getattr(self.canvas, f"{axis}view_moveto")(target / max(1, content_size))

    @staticmethod
    def arrange_station_map(group):
        controls = group.grid_slaves(row=0, column=0)[0]
        widgets = controls.pack_slaves()
        for widget in widgets:
            widget.pack_forget()
        for column, widget in enumerate(widgets[:-1]):
            widget.grid(row=0, column=column, padx=(0, "3p"), sticky="w")
        controls.columnconfigure(5, weight=1)
        widgets[-1].grid(row=0, column=6, sticky="e")
        return controls

    @staticmethod
    def arrange_single_plot(group):
        controls = group.grid_slaves(row=0, column=0)[0]
        slider = controls.grid_slaves(row=0, column=2)[0]
        slider.grid_configure(row=1, column=0, columnspan=4)
        return controls

    def arrange_analysis(self, analysis):
        # The shared builder already puts the station actions and MLT options
        # in a single row each. Keep status text from widening that layout.
        status = analysis.grid_slaves(row=3, column=2)[0]
        status.configure(wraplength=analysis.winfo_pixels("2i"))
        options = next(frame for frame in analysis.winfo_children()
                       if isinstance(frame, ttk.LabelFrame) and frame.cget("text") == "Map display options")
        self._map_display_controls = tuple(options.grid_slaves(row=0, column=col)[0]
                                           for col in range(9, 12))
