"""Entry point for the packaged Windows application."""

import os
import sys

if not getattr(sys, "frozen", False):
    # Source runs: the shared application modules live one level up and GMAG
    # is vendored beside this file. PYTHONPATH carries both to the GMAG worker,
    # which the application starts as a separate interpreter.
    _here = os.path.dirname(os.path.abspath(__file__))
    _source_paths = [os.path.join(_here, "vendor"), os.path.dirname(_here)]
    sys.path[1:1] = [path for path in _source_paths if path not in sys.path]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        _source_paths + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    )

# Limit OpenBLAS startup allocations before NumPy or SciPy is imported.
if sys.platform == "win32":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # The frozen GMAG worker writes to a pipe. Flush each progress line as it
    # is emitted and match the UTF-8 decoder used by the parent process.
    if sys.stdout is not None:
        sys.stdout.reconfigure(
            encoding="utf-8", errors="backslashreplace", line_buffering=True
        )

if sys.argv[1:] == ["--self-test"]:
    from datetime import datetime
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np
    import ExploreMag
    import gmag
    from gmag import utils
    from cartopy import config as cartopy_config
    from cdflib import CDF, cdfwrite
    from netCDF4 import Dataset
    from ppigrf import igrf
    from windows_map_data import verify_map_data
    # Cover the GUI branch as well as the scientific/worker branch. Imports
    # must work from the package without opening a window or using the checkout.
    import exploremag_startup
    import windows_gui
    import windows_layout
    import windows_display
    import windows_downloads
    import windows_figures
    import mag_analyzer
    import gmag_download_and_clean
    import gmag.efield
    from gmag.arrays import themis, carisma, image, canopus

    assert exploremag_startup.parse_gui_arguments([]).data_file is None
    assert exploremag_startup._acknowledgement_text() == ExploreMag.viewer.SUPERMAG_ACKNOWLEDGEMENT_TEXT
    for module in (
        exploremag_startup, windows_gui, windows_layout, windows_display,
        windows_downloads, windows_figures, mag_analyzer, gmag_download_and_clean,
        gmag.efield, themis, carisma, image, canopus,
    ):
        assert Path(module.__file__).resolve().is_relative_to(ExploreMag._RESOURCE_ROOT)

    assert str(gmag.__file__).startswith(str(ExploreMag._RESOURCE_ROOT))
    assert ExploreMag._RESOURCE_ROOT.joinpath(
        "20250712-supermag-stations.txt"
    ).is_file()
    assert not ExploreMag._load_gmag_station_catalogue_compat(utils).empty
    # A two-point longitude line would mean AACGM failed and the map
    # silently fell back to geographic local time.
    reference = datetime(2024, 5, 12, 3, 0)
    analyzer = ExploreMag.ExploreMagAnalyzer.__new__(ExploreMag.ExploreMagAnalyzer)
    for mlt in (0, 6, 12, 18):
        longitude, latitude = analyzer._mlt_meridian_coordinates(mlt, reference, 40.0)
        assert len(longitude) > 2 and len(longitude) == len(latitude)
        assert np.all(np.isfinite(longitude)) and np.ptp(longitude) > 0
    viewer = ExploreMag.viewer
    assert viewer.HAS_CARTOPY and viewer.HAS_MPLCURSORS and viewer.HAS_SCIPY
    verify_map_data(cartopy_config["pre_existing_data_dir"])
    projected = viewer.ccrs.NorthPolarStereo().transform_point(
        -105, 55, viewer.ccrs.PlateCarree()
    )
    assert np.all(np.isfinite(projected))
    assert np.all(np.isfinite(igrf(-105, 55, 0, reference)))
    with TemporaryDirectory(prefix="exploremag-self-test-") as temporary:
        directory = Path(temporary)
        netcdf_path = directory / "test.nc"
        with Dataset(netcdf_path, "w") as dataset:
            dataset.createDimension("sample", 3)
            dataset.createVariable("field", "f8", ("sample",), zlib=True)[:] = [1, 2, 3]
        with Dataset(netcdf_path) as dataset:
            np.testing.assert_array_equal(dataset["field"][:], [1, 2, 3])

        cdf_path = directory / "test.cdf"
        cdf = cdfwrite.CDF(cdf_path)
        try:
            cdf.write_var(
                {"Variable": "field", "Data_Type": cdf.CDF_DOUBLE,
                 "Num_Elements": 1, "Rec_Vary": True, "Dim_Sizes": []},
                var_data=np.array([1.0, 2.0, 3.0]),
            )
        finally:
            cdf.close()
        np.testing.assert_array_equal(CDF(cdf_path).varget("field"), [1, 2, 3])
    # The downloader averages faster native samples onto the output grid. A
    # pandas release that hands back read-only arrays there (3.x) rejects
    # every such station, so exercise that path with the bundled libraries.
    import pandas as pd

    native = pd.date_range("2024-05-12", periods=240, freq="500ms", tz="UTC")
    grid = pd.date_range("2024-05-12", periods=120, freq="1s", tz="UTC")
    averaged = gmag_download_and_clean.resample_native_to_output_grid(
        pd.DataFrame(np.ones((240, 3)), index=native, columns=("N", "E", "Z")),
        grid, grid, native_cadence_seconds=0.5, output_cadence_seconds=1.0,
        max_gap_seconds=gmag_download_and_clean.DEFAULT_SHORT_GAP_SECONDS,
        despike=True,
        despike_rolling_window=gmag_download_and_clean.DEFAULT_DESPIKE_ROLLING_WINDOW,
        despike_mad_threshold=gmag_download_and_clean.DEFAULT_DESPIKE_MAD_THRESHOLD,
        despike_min_abs_deviation_nt=gmag_download_and_clean.DEFAULT_DESPIKE_MIN_ABS_DEVIATION_NT,
        max_despike_duration_seconds=gmag_download_and_clean.DEFAULT_MAX_DESPIKE_DURATION_SECONDS,
        zero_dropout_threshold_nt=gmag_download_and_clean.DEFAULT_ZERO_DROPOUT_THRESHOLD_NT,
        zero_dropout_check=True,
    )[1]
    assert np.isfinite(averaged[1:-1]).all()
    print("ExploreMag packaged scientific dependencies, station catalogues and offline map data verified")
elif sys.argv[1:2] == ["--gmag-worker"]:
    if sys.platform == "win32" and not {"-h", "--help"}.intersection(sys.argv[2:]):
        print("Starting GMAG worker and loading download dependencies...")
    from ExploreMag import main

    raise SystemExit(main())
else:
    from windows_gui import launch

    raise SystemExit(launch(sys.argv[1:]))

