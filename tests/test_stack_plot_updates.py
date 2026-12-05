import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.dates import date2num
from matplotlib.figure import Figure

import mag_viewer as viewer
from ExploreMag import _GroundAnalysis, _OmniPanels


class PlotUpdateTests(unittest.TestCase):
    def test_automatic_stacks_do_not_attach_multi_station_readout(self):
        owner = object.__new__(_GroundAnalysis)
        owner.plot_mode_var = SimpleNamespace(get=lambda: "stack_dbh")
        owner._automatic_stack_plots = [
            {"canvas": object(), "axis": object()}
        ]
        owner._attach_time_value_cursor = lambda *_args: self.fail(
            "white multi-station cursor was attached"
        )
        with patch.object(viewer.SuperMAGDownloadViewer, "create_selected_plots") as inherited:
            _GroundAnalysis.create_selected_plots(owner)
            inherited.assert_called_once_with()

    def test_hover_uses_actual_unshifted_sample_and_bounded_yellow_box(self):
        figure = Figure(figsize=(8, 4))
        axis = figure.add_subplot(111)
        times = [datetime(2026, 1, 1) + timedelta(seconds=i) for i in range(3)]
        line = axis.plot(times, [200, 210, 220])[0]
        line._station_code = "BRZ"
        line._station_lat = 69.2
        line._station_lon = 21.3
        line._station_sample_values = np.array([1., 2., 3.])
        line._station_quantity = "R"
        annotation = axis.annotate("", xy=(0, 0), bbox={"facecolor": "white"})

        class Cursor:
            def __init__(self):
                self.callbacks = {}

            def connect(self, event):
                def register(callback):
                    self.callbacks[event] = callback
                    return callback
                return register

        cursor = Cursor()
        with patch.object(viewer.mplcursors, "cursor", return_value=cursor) as factory:
            self.assertIs(viewer.attach_stack_station_hover([line], "nT/s"), cursor)
        self.assertFalse(factory.call_args.kwargs["multiple"])
        selection = SimpleNamespace(
            artist=line, annotation=annotation,
            target=(date2num(times[1]) + 0.1 / 86400, 210),
        )
        cursor.callbacks["add"](selection)
        self.assertIn("BRZ", annotation.get_text())
        self.assertIn("2026-01-01 00:00:01 UTC", annotation.get_text())
        self.assertIn("R: 2.00 nT/s", annotation.get_text())
        self.assertEqual(annotation.xy[1], 210)
        self.assertTrue(0 <= annotation.xyann[0] <= 1)
        self.assertTrue(0 <= annotation.xyann[1] <= 1)
        self.assertGreater(annotation.get_bbox_patch().get_facecolor()[0], 0.8)
        reference = axis._station_time_reference_line
        self.assertTrue(reference.get_visible())
        self.assertEqual(reference.get_xdata()[0], annotation.xy[0])
        self.assertEqual(reference.get_zorder(), 100)
        self.assertEqual(reference.get_linestyle(), "--")
        self.assertEqual(reference.get_alpha(), 0.65)
        second = SimpleNamespace(
            artist=line, annotation=annotation,
            target=(date2num(times[2]), 220),
        )
        cursor.callbacks["add"](second)
        self.assertEqual(reference.get_xdata()[0], date2num(times[2]))
        cursor.callbacks["remove"](selection)
        self.assertTrue(reference.get_visible())
        cursor.callbacks["remove"](second)
        self.assertFalse(reference.get_visible())
        with patch.object(viewer.mplcursors, "cursor", return_value=Cursor()):
            viewer.attach_stack_station_hover([line], "nT/s")
        self.assertEqual(sum(item.get_label() == "_cursor" for item in axis.lines), 1)

    def test_manual_magnetic_and_solar_panels_have_equal_height(self):
        figure = Figure(figsize=(11, 4), dpi=100)
        axes = [figure.add_subplot(4, 1, index + 1) for index in range(4)]
        heights = []
        widget = SimpleNamespace(configure=lambda **kwargs: heights.append(kwargs["height"]))
        canvas = SimpleNamespace(get_tk_widget=lambda: widget)
        scroll_updates = []
        scroll = SimpleNamespace(
            bbox=lambda _item: (0, 0, 1100, heights[-1]),
            configure=lambda **kwargs: scroll_updates.append(kwargs["scrollregion"]),
            after_idle=lambda callback: callback(),
        )
        owner = SimpleNamespace(
            manual_stack_figure=figure, manual_stack_canvas=canvas,
            _manual_stack_axes=axes[2:], manual_stack_scroll_canvas=scroll,
        )
        _OmniPanels._layout_manual_stack_with_solar(owner, axes[:2])
        self.assertEqual(len({round(axis.get_position().height, 8) for axis in axes}), 1)
        self.assertEqual(heights[-1], round(figure.get_figheight() * figure.dpi))
        self.assertEqual(scroll_updates[-1][3], heights[-1])


if __name__ == "__main__":
    unittest.main()
