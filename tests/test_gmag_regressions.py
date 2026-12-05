import unittest
import tempfile
import threading
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import gmag_download_and_clean as gmag
from mag_viewer import SuperMAGDownloadViewer
from ExploreMag import _GroundAnalysis, _bounded_themis_download


class TimestampAndAveragingTests(unittest.TestCase):
    def test_precision_and_native_sample_counts(self):
        start = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
        for unit in ("ns", "us"):
            for seconds, count in ((0.5, 7201), (1, 3601), (10, 361), (60, 61)):
                index = pd.date_range(start, periods=4, freq=pd.Timedelta(seconds=seconds)).as_unit(unit)
                frame = pd.DataFrame({key: [1., 2., 3., 4.] for key in "NEZ"}, index=index)
                self.assertAlmostEqual(gmag.data_resolution_seconds(frame), seconds)
                self.assertEqual(len(gmag.cadence_time_grid(start, start + pd.Timedelta(hours=1), seconds)), count)

    def test_centred_utc_windows_and_boundary_coverage(self):
        for boundary in ("2026-01-01", "2026-02-01", "2027-01-01"):
            centre = pd.Timestamp(boundary, tz="UTC")
            index = pd.date_range(centre - pd.Timedelta(seconds=30), periods=60, freq="1s")
            frame = pd.DataFrame({"N": np.arange(60, dtype=float)}, index=index)
            average = gmag.centred_boxcar_average(frame, 1, 60)
            self.assertEqual(average.loc[centre, "N"], 29.5)
            self.assertTrue(np.isnan(gmag.centred_boxcar_average(frame.iloc[7:], 1, 60).loc[centre, "N"]))
            self.assertEqual(gmag.centred_boxcar_average(frame.iloc[5:], 1, 60).loc[centre, "N"], 32.0)
            observed = frame.copy()
            observed.iloc[:7, 0] = np.nan
            self.assertTrue(np.isnan(gmag.centred_boxcar_average(
                frame, 1, 60, coverage_frame=observed
            ).loc[centre, "N"]))

    def test_overlapping_downloads_same_average(self):
        index = pd.date_range("2026-01-01 00:00:00", periods=180, freq="1s", tz="UTC")
        frame = pd.DataFrame({"N": np.arange(180, dtype=float)}, index=index)
        first = gmag.centred_boxcar_average(frame.iloc[:150], 1, 60)
        second = gmag.centred_boxcar_average(frame.iloc[30:], 1, 60)
        self.assertEqual(first.loc["2026-01-01 00:01:00", "N"], second.loc["2026-01-01 00:01:00", "N"])

    def test_rejected_window_stays_missing_after_gap_cleaning(self):
        centre = pd.Timestamp("2026-01-01 00:01:00", tz="UTC")
        index = pd.date_range(centre - pd.Timedelta(seconds=90), periods=180, freq="1s")
        frame = pd.DataFrame({key: np.ones(180) for key in "NEZ"}, index=index)
        frame.loc[centre - pd.Timedelta(seconds=30):centre - pd.Timedelta(seconds=24), :] = np.nan
        target = pd.DatetimeIndex([centre])
        filter_time = pd.date_range(centre - pd.Timedelta(minutes=1), centre + pd.Timedelta(minutes=1), freq="1min")
        _, values, quality, _ = gmag.resample_native_to_output_grid(
            frame, target, filter_time, 1, 60, 120, False, "5min", 12, 50, 2, 1, False
        )
        self.assertTrue(np.isnan(values).all())
        np.testing.assert_array_equal(quality, gmag.QUALITY_MISSING)

    def test_negative_z_and_legacy_image_horizontal_recovery(self):
        index = pd.date_range("2026-01-01", periods=3, freq="1s", tz="UTC")
        frame = pd.DataFrame({
            "BRZ_H": [np.nan] * 3, "BRZ_D": [np.nan] * 3,
            "BRZ_X": [100., 101., 102.], "BRZ_Y": [20., 21., 22.],
            "BRZ_Z": [-1., -2., 3.],
        }, index=index)
        meta = pd.DataFrame({"code": ["BRZ"], "declination": [0.]})
        result, _, _, _ = gmag.extract_station_frame(frame, "BRZ", meta)
        np.testing.assert_allclose(result["N"], frame["BRZ_X"])
        np.testing.assert_allclose(result["E"], frame["BRZ_Y"])
        np.testing.assert_allclose(result["Z"], frame["BRZ_Z"])


class FilenameTests(unittest.TestCase):
    def test_all_seven_filenames(self):
        fake = SimpleNamespace(
            start_date_var=SimpleNamespace(get=lambda: "2026-01-15"),
            start_time_var=SimpleNamespace(get=lambda: "04:00"),
            end_date_var=SimpleNamespace(get=lambda: "2026-01-15"),
            end_time_var=SimpleNamespace(get=lambda: "06:00"),
        )
        cases = [
            ("gmag-native", "2 Hz", "native_mixed"),
            ("supermag-1min", "2 Hz", "supermag_1min"),
            ("combined-1min", "2 Hz", "combined_1min"),
            ("gmag", "1-min", "gmag_1min"),
            ("gmag", "10-sec", "gmag_10sec"),
            ("gmag", "1-sec", "gmag_1sec"),
            ("gmag", "2 Hz", "gmag_2Hz"),
        ]
        for source, cadence, suffix in cases:
            fake.download_source_var = SimpleNamespace(get=lambda value=source: value)
            fake.gmag_cadence_var = SimpleNamespace(get=lambda value=cadence: value)
            actual = SuperMAGDownloadViewer._default_output_filename(fake)
            self.assertEqual(Path(actual).name, f"2026-01-15_0400_2026-01-15_0600_{suffix}.nc")

    def test_manual_name_is_preserved(self):
        class Variable:
            def __init__(self, value): self.value = value
            def get(self): return self.value
            def set(self, value): self.value = value
        fake = SimpleNamespace(
            output_file_var=Variable("/tmp/my-manual-name.nc"),
            _automatic_output_filename="/tmp/old-auto.nc",
            _default_output_filename=lambda: "/tmp/new-auto.nc",
        )
        _GroundAnalysis._refresh_automatic_output_filename(fake)
        self.assertEqual(fake.output_file_var.get(), "/tmp/my-manual-name.nc")
        fake.output_file_var.set("/tmp/new-auto.nc")
        _GroundAnalysis._refresh_automatic_output_filename(fake)
        self.assertEqual(fake.output_file_var.get(), "/tmp/new-auto.nc")

    def test_combined_keeps_selected_output_name(self):
        from ExploreMag import ExploreMagAnalyzer
        selected = Path("/tmp/2026-01-15_0400_2026-01-15_0600_combined_1min.nc")
        self.assertEqual(ExploreMagAnalyzer._combined_output_path(selected), selected)


class DownloadCacheTests(unittest.TestCase):
    def test_direct_cli_download_retry_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "BJN.cdf"
            with patch("urllib.request.urlopen", side_effect=[
                TimeoutError("transient"), io.BytesIO(b"CDF fixture")
            ]) as request, patch("time.sleep"):
                self.assertEqual(
                    gmag.bounded_gmag_wget("https://example.invalid/BJN.cdf", out=directory),
                    str(destination),
                )
                self.assertEqual(request.call_count, 2)
            with patch("urllib.request.urlopen") as request:
                gmag.bounded_gmag_wget("https://example.invalid/BJN.cdf", out=directory)
                request.assert_not_called()

    def test_themis_transient_retry_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "BJN.cdf"
            with patch("urllib.request.urlopen", side_effect=[
                TimeoutError("transient"), io.BytesIO(b"CDF fixture")
            ]) as request, patch("time.sleep"):
                self.assertEqual(
                    _bounded_themis_download("https://example.invalid/BJN.cdf", out=directory),
                    str(destination),
                )
                self.assertEqual(request.call_count, 2)
            with patch("urllib.request.urlopen") as request:
                self.assertEqual(
                    _bounded_themis_download("https://example.invalid/BJN.cdf", out=directory),
                    str(destination),
                )
                request.assert_not_called()

    def test_carisma_prefetch_reports_completion_and_uses_workers(self):
        class Catalogue:
            @staticmethod
            def list_files(site, sdate, ndays, gz=True):
                return pd.DataFrame({"dir": ["/tmp"] * 4,
                                     "fname": [f"{site}-{i}.F01" for i in range(4)],
                                     "hdir": ["https://example.invalid/"] * 4})
        updates = []
        barrier = threading.Barrier(4, timeout=2)
        def slow_file(*_args):
            barrier.wait()
            return "cached", "fixture"
        with patch.object(gmag, "_download_one_carisma_file", side_effect=slow_file):
            counts = gmag.prefetch_carisma_files(
                Catalogue, ["GILL"], pd.Timestamp("2026-01-01", tz="UTC"),
                1, False, True, 4, 1,
                progress_callback=lambda done, total, status, detail:
                    updates.append((done, total, status)),
            )
        self.assertEqual(counts["cached"], 4)
        self.assertEqual(updates[-1], (4, 4, "cached"))

    def test_carisma_cache_and_failed_download_leave_no_valid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            row = pd.Series({"dir": directory, "fname": "station.F01",
                             "hdir": "https://example.invalid/"})
            filename = Path(directory) / "station.F01"
            filename.write_bytes(b"valid cached fixture")
            with patch("requests.Session") as session:
                status, _ = gmag._download_one_carisma_file(row, False, True, 1)
                self.assertEqual(status, "cached")
                session.assert_not_called()
            filename.unlink()
            with patch("requests.Session") as session:
                session.return_value.get.side_effect = TimeoutError("test timeout")
                status, _ = gmag._download_one_carisma_file(row, False, True, 1)
                self.assertEqual(status, "error")
                self.assertFalse(filename.exists())
                self.assertFalse(filename.with_suffix(".F01.part").exists())


if __name__ == "__main__":
    unittest.main()
