#!/usr/bin/env python3
"""ExploreMag: independent magnetic-data and interface application.

The private classes below own the application implementation in this file.
Their order preserves cooperative super() calls and deliberate calls to a
specific implementation (notably solar controls, cursors, and ULF analyses).
All application code is local; only the current non-versioned viewer,
analyzer, and downloader are shared. No historical application is loaded.

Cache schemas and application controls are retained from v17. Magnetic-data
output preserves preprocessed values; the GMAG worker also enforces spike
duration in physical time. The subprocess reloads this file to use these local
compatibility hooks in a standalone deployment.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import csv
import json
import inspect
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from tkinter import simpledialog

import numpy as np
import matplotlib as mpl
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm
from matplotlib import dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoLocator, MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


class _UTCMinuteLocator(mdates.DateLocator):
    """Anchor uncommon minute intervals to the absolute UTC epoch grid."""

    def __init__(self, minutes: int) -> None:
        super().__init__(tz=timezone.utc)
        self.minutes = int(minutes)

    def tick_values(self, vmin, vmax):
        left = mdates.date2num(vmin) if isinstance(vmin, datetime) else float(vmin)
        right = mdates.date2num(vmax) if isinstance(vmax, datetime) else float(vmax)
        low, high = sorted((left, right))
        first = int(np.ceil((low * 1440.0 - 1e-8) / self.minutes))
        last = int(np.floor((high * 1440.0 + 1e-8) / self.minutes))
        if last < first:
            return np.asarray([], dtype=float)
        if last - first > 10000:
            return np.asarray([], dtype=float)
        return self.raise_if_exceeds(
            np.arange(first, last + 1, dtype=float) * self.minutes / 1440.0
        )

    def __call__(self):
        left, right = self.axis.get_view_interval()
        return self.tick_values(left, right)


_RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_APPLICATION_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
if str(_RESOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_RESOURCE_ROOT))


def _bounded_themis_download(url: str, out: Optional[str] = None, bar=None) -> str:
    """Download a THEMIS file with bounded waits and an atomic final write."""
    del bar
    filename = Path(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name
    if not filename and out and not Path(out).is_dir():
        filename = Path(out).name
    if not filename:
        raise ValueError("THEMIS download URL has no filename")
    output = Path(out) / filename if out and Path(out).is_dir() else Path(out or filename)
    if output.exists() and output.stat().st_size > 0:
        return str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    started = time.monotonic()
    network = "IMAGE" if "starttime=" in url else "THEMIS"
    print(f"{network} request starting: {filename}", flush=True)
    try:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    with tempfile.NamedTemporaryFile(
                        prefix=f".{filename}.", suffix=".part", dir=output.parent,
                        delete=False,
                    ) as handle:
                        temporary = Path(handle.name)
                        read_chunk = getattr(response, "read1", response.read)
                        while True:
                            if time.monotonic() - started > 180:
                                raise TimeoutError(f"THEMIS download exceeded 180 seconds: {filename}")
                            chunk = read_chunk(1024 * 1024)
                            if not chunk:
                                break
                            handle.write(chunk)
                if temporary.stat().st_size == 0:
                    raise IOError(f"empty {network} response")
                temporary.replace(output)
                break
            except Exception:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                if attempt == 2 or time.monotonic() - started > 180:
                    raise
                time.sleep(0.5 * (attempt + 1))
        print(f"{network} request completed: {filename}", flush=True)
        return str(output)
    except Exception as exc:
        print(f"{network} request failed: {filename}: {exc}", flush=True)
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

try:
    import ppigrf
except ImportError:
    ppigrf = None

try:
    from scipy import signal as scipy_signal
    from scipy.stats import chi2 as scipy_chi2
except ImportError:  # handled with a clear GUI error when an analysis is requested
    scipy_signal = None
    scipy_chi2 = None

try:
    from scipy.interpolate import Rbf as scipy_Rbf
except ImportError:
    scipy_Rbf = None

import mag_viewer as viewer
import gmag_download_and_clean as gmag_downloader
from mag_analyzer import (
    StationPi2Result,
    create_polarization_figure,
    run_pi2_analysis,
)


def horizontal_vector_rate(
    components: np.ndarray,
    times: np.ndarray,
    seconds_per_unit: float = 60.0,
    nominal_cadence_seconds: float = np.nan,
) -> np.ndarray:
    """Consecutive horizontal-vector change R, without crossing data gaps."""
    values = viewer.mask_bad_magnetometer_values(components)
    if values.ndim != 2 or values.shape[1] < 2 or len(values) != len(times):
        raise ValueError("R requires one N/E vector and timestamp per sample")
    result = np.full(len(values), np.nan, dtype=float)
    if len(values) < 2:
        return result
    seconds = np.asarray(
        [viewer.datetime_to_unix_seconds(value) for value in times], dtype=float
    )
    steps = np.diff(seconds)
    positive = steps[np.isfinite(steps) & (steps > 0)]
    cadence = float(nominal_cadence_seconds)
    if not np.isfinite(cadence) or cadence <= 0:
        cadence = float(np.median(positive)) if positive.size else np.nan
    valid = (
        np.isfinite(values[:-1, :2]).all(axis=1)
        & np.isfinite(values[1:, :2]).all(axis=1)
        & np.isfinite(steps)
        & (steps > 0)
    )
    if np.isfinite(cadence):
        valid &= steps <= 1.5 * cadence
    change = np.diff(values[:, :2], axis=0)
    result[1:][valid] = np.hypot(change[valid, 0], change[valid, 1]) * (
        float(seconds_per_unit) / steps[valid]
    )
    return result

def _gmag_station_directory_candidates(utils_module) -> list[Path]:
    """Return candidate directories containing GMAG's non-Python metadata."""
    candidates: list[Path] = []
    configured = os.environ.get("GMAG_STATION_PATH", "").strip()
    if configured:
        configured_path = Path(configured).expanduser()
        candidates.append(
            configured_path.parent
            if configured_path.name.lower() == "station_list.csv"
            else configured_path
        )

    utils_file = getattr(utils_module, "__file__", None)
    if utils_file:
        candidates.append(Path(utils_file).resolve().parent / "Stations")

    analyzer_path = Path(__file__).resolve()
    for parent in analyzer_path.parents:
        candidates.extend(
            (
                parent / "gmag" / "Stations",
                parent / "gmag" / "gmag" / "Stations",
                parent / "gmag" / "docs" / "_data",
            )
        )

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve(strict=False))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _load_gmag_station_catalogue_compat(utils_module):
    """Load GMAG station metadata even when its wheel omitted package data.

    GMAG 2.0.2's ``setup.py`` does not declare the ``Stations`` directory as
    package data. A wheel installation therefore imports successfully while
    ``utils.load_station_geo(param="ALL")`` returns ``None``. Prefer the normal
    API, then look for the same catalogue in an explicitly configured location
    or a nearby source checkout.
    """
    errors: list[str] = []
    for all_token in ("ALL", "*", "all"):
        try:
            catalogue = utils_module.load_station_geo(param=all_token)
            if isinstance(catalogue, viewer.pd.DataFrame) and not catalogue.empty:
                return catalogue.copy()
        except Exception as exc:
            errors.append(f"default param={all_token!r}: {exc!r}")

    searched: list[str] = []
    for candidate in _gmag_station_directory_candidates(utils_module):
        station_file = candidate / "station_list.csv"
        searched.append(str(station_file.resolve(strict=False)))
        if not station_file.is_file():
            continue
        try:
            catalogue = utils_module.load_station_geo(
                param="ALL", path=str(station_file.parent)
            )
            if isinstance(catalogue, viewer.pd.DataFrame) and not catalogue.empty:
                return catalogue.copy()
        except Exception as exc:
            errors.append(f"{station_file}: {exc!r}")

    details = " ; ".join(errors) if errors else "no catalogue files were readable"
    raise RuntimeError(
        "GMAG station catalogue is unavailable. GMAG imported, but its wheel "
        "did not include Stations/station_list.csv. Set GMAG_STATION_PATH to "
        "the directory containing station_list.csv or keep a gmag source "
        f"checkout beside the project. Searched: {searched}. Details: {details}"
    )


_FIRST_SAMPLE_BASELINE_ERROR = (
    "No complete N/E/Z sample is available at the beginning of the "
    "requested interval for first-data-point baselining"
)
_IMAGE_BASELINE_SEARCH_LIMIT_SECONDS = 300.0


def _call_gmag_image_load(
    image_module,
    *,
    code: str,
    day_start,
    ndays: int,
    force_download: bool,
    download_files: bool,
):
    """Call ``gmag.arrays.image.load`` across supported GMAG signatures.

    The official IMAGE loader uses the network's native product.  This helper
    deliberately does not resample it: the downloader's normal cadence check
    decides whether the returned data are suitable for the selected 1-s/2-Hz
    output mode.
    """
    start_text = viewer.pd.Timestamp(day_start).strftime("%Y-%m-%d")
    load = image_module.load
    signature = inspect.signature(load)
    parameters = signature.parameters

    kwargs: dict[str, Any] = {}
    if "ndays" in parameters:
        kwargs["ndays"] = int(ndays)
    if "dl" in parameters:
        kwargs["dl"] = bool(download_files)
    elif "download" in parameters:
        kwargs["download"] = bool(download_files)
    if "force" in parameters:
        kwargs["force"] = bool(force_download)
    elif "force_download" in parameters:
        kwargs["force_download"] = bool(force_download)

    try:
        return load(str(code).strip().upper(), start_text, **kwargs)
    except TypeError as first_error:
        # Older source checkouts used positional ndays and did not expose every
        # cache-control keyword. Retry only for an apparent signature mismatch.
        message = str(first_error).lower()
        signature_tokens = (
            "unexpected keyword", "positional argument", "required positional",
            "multiple values", "takes ",
        )
        if not any(token in message for token in signature_tokens):
            raise
        try:
            return load(str(code).strip().upper(), start_text, int(ndays))
        except TypeError:
            raise first_error


def _install_gmag_image_loader_compatibility(downloader_module) -> None:
    """Add a dedicated IMAGE fallback to the existing multi-array downloader.

    High-resolution THEMIS-hosted files remain the first attempt.  For a
    catalogue row labelled IMAGE, the official ``gmag.arrays.image`` loader is
    appended as a network-specific fallback instead of treating a missing
    THEMIS CDF as proof that the station has no data.
    """
    if getattr(downloader_module, "_exploremag_image_loader_compat", False):
        return

    required = (
        "station_load_candidates", "load_candidate_window",
        "StationLoadCandidate", "unpack_load_result", "utc_index",
    )
    missing = [name for name in required if not hasattr(downloader_module, name)]
    if missing:
        raise RuntimeError(
            "The GMAG downloader is too old for the IMAGE compatibility patch; "
            f"missing: {', '.join(missing)}"
        )

    try:
        from gmag.arrays import image as gmag_image
        image_import_error: Optional[Exception] = None
    except Exception as exc:
        # Do not disable THEMIS/CARISMA downloads merely because an older GMAG
        # checkout lacks the IMAGE module. Raise only if the IMAGE fallback is
        # actually reached for an IMAGE station.
        gmag_image = None
        image_import_error = exc

    original_candidates = downloader_module.station_load_candidates
    original_load_window = downloader_module.load_candidate_window

    def station_load_candidates_image_compat(*args, **kwargs):
        candidates = list(original_candidates(*args, **kwargs))
        station = args[0] if args else kwargs.get("station")
        if station is None:
            return candidates
        array_token = re.sub(
            r"[^a-z0-9]+", "", str(getattr(station, "array_name", "")).lower()
        )
        if "image" not in array_token:
            return candidates

        code = str(getattr(station, "code", "")).strip().upper()
        if not code:
            return candidates
        duplicate = any(
            str(getattr(candidate, "loader", "")).upper() == "IMAGE"
            and str(getattr(getattr(candidate, "load_station", None), "code", "")).upper()
            == code
            for candidate in candidates
        )
        if duplicate:
            return candidates

        candidates.append(
            downloader_module.StationLoadCandidate(
                load_station=station,
                output_station=station,
                loader="IMAGE",
                description=(
                    f"direct IMAGE archive code {code}; native cadence retained "
                    "and validated before output"
                ),
            )
        )
        return candidates

    def load_candidate_window_image_compat(
        candidate,
        window,
        *,
        themis_module,
        carisma_module,
        force_download: bool,
        download_missing: bool,
    ):
        if str(getattr(candidate, "loader", "")).upper() != "IMAGE":
            return original_load_window(
                candidate,
                window,
                themis_module=themis_module,
                carisma_module=carisma_module,
                force_download=force_download,
                download_missing=download_missing,
            )

        load_info = candidate.load_station
        try:
            if gmag_image is None:
                raise RuntimeError(
                    "The installed GMAG package has no gmag.arrays.image module. "
                    "Install/update the official GMAG source checkout before "
                    "requesting direct IMAGE fallback data. Original import error: "
                    + repr(image_import_error)
                )
            result = _call_gmag_image_load(
                gmag_image,
                code=load_info.code,
                day_start=window.day_start,
                ndays=window.ndays,
                force_download=force_download,
                download_files=download_missing,
            )
            if result is None:
                raise RuntimeError("IMAGE loader returned no result")
            data, meta = downloader_module.unpack_load_result(result)
        except Exception as exc:
            raise RuntimeError(
                f"{window.name} window {window.start} to {window.end}: {exc}"
            ) from exc

        index = downloader_module.utc_index(data.index)
        valid = ~index.isna()
        data = data.loc[np.asarray(valid)].copy()
        data.index = index[valid]
        data = data.loc[(data.index >= window.start) & (data.index <= window.end)]
        if data.empty:
            raise RuntimeError(
                f"{window.name} window {window.start} to {window.end}: "
                "no samples returned by the direct IMAGE archive"
            )
        return data, meta

    station_load_candidates_image_compat._exploremag_original = original_candidates
    load_candidate_window_image_compat._exploremag_original = original_load_window
    downloader_module.station_load_candidates = station_load_candidates_image_compat
    downloader_module.load_candidate_window = load_candidate_window_image_compat
    downloader_module._exploremag_image_loader_compat = True


def _pad_loaded_station_front(
    downloader_module,
    loaded_station,
    missing_rows: int,
) -> None:
    """Restore the omitted beginning of a station after a baseline retry."""
    if missing_rows <= 0:
        return
    for attribute in ("raw_nez", "perturbation_nez", "pi2_nez"):
        values = getattr(loaded_station, attribute, None)
        if values is None:
            continue
        array = np.asarray(values)
        shape = (missing_rows,) + array.shape[1:]
        pad = np.full(shape, np.nan, dtype=array.dtype)
        setattr(loaded_station, attribute, np.concatenate((pad, array), axis=0))

    quality = getattr(loaded_station, "quality", None)
    if quality is not None:
        quality_array = np.asarray(quality)
        missing_flag = int(getattr(downloader_module, "QUALITY_MISSING", 2))
        quality_pad = np.full(
            (missing_rows,) + quality_array.shape[1:],
            missing_flag,
            dtype=quality_array.dtype,
        )
        loaded_station.quality = np.concatenate(
            (quality_pad, quality_array), axis=0
        )

    raw = np.asarray(getattr(loaded_station, "raw_nez", np.empty((0, 3))))
    if raw.ndim == 2 and raw.shape[1] >= 2 and len(raw):
        horizontal = np.isfinite(raw[:, 0]) & np.isfinite(raw[:, 1])
        loaded_station.coverage_fraction = float(np.count_nonzero(horizontal) / len(raw))


def _install_gmag_first_sample_baseline_compatibility(downloader_module) -> None:
    """Retry first-point baselining from the first complete vector after start.

    Some high-resolution IMAGE files begin with staggered/missing components.
    The old downloader rejects the station before reaching a complete N/E/Z
    vector.  On that one specific error, this wrapper advances the station's
    processing grid to the first complete vector found within five minutes,
    lets the downloader calculate and report the real baseline timestamp, and
    then pads the omitted leading output rows back with NaNs/missing flags.
    No magnetic samples are invented or interpolated for the baseline.
    """
    if getattr(downloader_module, "_exploremag_first_sample_baseline_compat", False):
        return
    original_prepare = getattr(downloader_module, "prepare_station", None)
    extract_frame = getattr(downloader_module, "extract_station_frame", None)
    if original_prepare is None or extract_frame is None:
        raise RuntimeError(
            "The GMAG downloader does not expose prepare_station/extract_station_frame; "
            "the first-complete-vector baseline fix cannot be installed."
        )

    signature = inspect.signature(original_prepare)

    def prepare_station_first_complete_compat(*args, **kwargs):
        try:
            return original_prepare(*args, **kwargs)
        except Exception as exc:
            if _FIRST_SAMPLE_BASELINE_ERROR.lower() not in str(exc).lower():
                raise
            # Exception target variables are cleared after the except block;
            # retain the original failure under a separate name for fallback.
            original_error = exc

        bound = signature.bind_partial(*args, **kwargs)
        arguments = bound.arguments
        target_time = arguments.get("target_time")
        data = arguments.get("data")
        meta = arguments.get("meta")
        station = arguments.get("catalogue_station")
        if target_time is None or data is None or station is None:
            raise original_error

        try:
            original_target = viewer.pd.DatetimeIndex(
                viewer.pd.to_datetime(target_time, utc=True, errors="coerce")
            )
            if len(original_target) < 2 or original_target.isna().any():
                raise ValueError("target grid contains invalid times")
            code = str(getattr(station, "code", "")).strip().upper()
            frame, _columns, _mapping, _coordinate = extract_frame(data, code, meta)
            frame = frame.loc[frame.index >= original_target[0], ["N", "E", "Z"]]
            complete = frame.notna().all(axis=1)
            if not complete.any():
                raise ValueError("no complete vector occurs after the output start")
            baseline_time = viewer.pd.Timestamp(frame.index[np.flatnonzero(complete)[0]])
            delay_seconds = float(
                (baseline_time - original_target[0]) / viewer.pd.Timedelta(seconds=1)
            )
            if delay_seconds < 0.0 or delay_seconds > _IMAGE_BASELINE_SEARCH_LIMIT_SECONDS:
                raise ValueError(
                    f"first complete vector is {delay_seconds:g} s after output start"
                )

            retry_index = int(original_target.searchsorted(baseline_time))
            if retry_index >= len(original_target) - 1:
                raise ValueError("too few output samples remain after the first complete vector")
            retry_target = original_target[retry_index:]
            arguments["target_time"] = retry_target
            loaded = original_prepare(*bound.args, **bound.kwargs)
            _pad_loaded_station_front(downloader_module, loaded, retry_index)

            retry_start = viewer.pd.Timestamp(retry_target[0])
            note = (
                "first-complete-vector baseline fallback: complete vector detected at "
                f"{baseline_time.isoformat()} ({delay_seconds:g} s after the requested "
                f"start); output processing restarted at {retry_start.isoformat()} "
                "and earlier rows were retained as NaN"
            )
            existing = str(getattr(loaded, "output_resampling", "")).strip()
            loaded.output_resampling = f"{existing} | {note}" if existing else note
            return loaded
        except Exception as retry_error:
            try:
                original_error.add_note(
                    "First-complete-vector fallback also failed: " + str(retry_error)
                )
            except AttributeError:
                pass
            raise original_error

    prepare_station_first_complete_compat._exploremag_original = original_prepare
    downloader_module.prepare_station = prepare_station_first_complete_compat
    downloader_module._exploremag_first_sample_baseline_compat = True


def _install_gmag_downloader_compatibility(downloader_module) -> None:
    """Install all analyzer-side patches required by the bundled downloader."""
    _install_gmag_image_loader_compatibility(downloader_module)
    _install_gmag_first_sample_baseline_compatibility(downloader_module)


def _install_gmag_runtime_compatibility() -> None:
    """Bridge GMAG 2.0.2 to wheel installs and current cdflib releases."""
    from gmag import utils as gmag_utils
    from gmag.arrays import themis as gmag_themis

    station_directory = next(
        (
            path
            for path in _gmag_station_directory_candidates(gmag_utils)
            if (path / "station_list.csv").is_file()
        ),
        None,
    )
    if station_directory is not None and not getattr(
        gmag_utils, "_exploremag_metadata_compat", False
    ):
        original_geo = gmag_utils.load_station_geo
        original_coor = gmag_utils.load_station_coor

        def load_station_geo_compat(*args, **kwargs):
            if not kwargs.get("path"):
                kwargs["path"] = str(station_directory)
            return original_geo(*args, **kwargs)

        def load_station_coor_compat(*args, **kwargs):
            if not kwargs.get("path"):
                kwargs["path"] = str(station_directory)
            return original_coor(*args, **kwargs)

        gmag_utils.load_station_geo = load_station_geo_compat
        gmag_utils.load_station_coor = load_station_coor_compat
        gmag_utils._exploremag_metadata_compat = True

    # cdflib <=1.3.1 returned the CDF label variable as (component, 1);
    # cdflib 1.3.12 squeezes it to (component,). GMAG 2.0.2 assumes the old
    # shape and calls c_col[0].astype(str), producing the report's
    # "'str' object has no attribute 'astype'" failure. Restore the legacy
    # label shape only while GMAG's THEMIS reader is active.
    if not getattr(gmag_themis, "_exploremag_cdflib_compat", False):
        original_load = gmag_themis.load

        def themis_load_compat(*args, **kwargs):
            cdf_class = gmag_themis.cdflib.CDF
            original_varget = cdf_class.varget

            def varget_compat(cdf_self, variable, *vargs, **vkwargs):
                result = original_varget(cdf_self, variable, *vargs, **vkwargs)
                if (
                    str(variable).lower().endswith("_labl")
                    and isinstance(result, np.ndarray)
                    and result.ndim == 1
                ):
                    return result.reshape(-1, 1)
                return result

            cdf_class.varget = varget_compat
            try:
                return original_load(*args, **kwargs)
            finally:
                cdf_class.varget = original_varget

        gmag_themis.load = themis_load_compat
        gmag_themis._exploremag_cdflib_compat = True


    _install_gmag_downloader_compatibility(gmag_downloader)


from contextlib import contextmanager
import tempfile
from matplotlib.figure import Figure as MatplotlibFigure
from matplotlib.path import Path as MatplotlibPath
from matplotlib.text import Annotation

try:
    import aacgmv2
except ImportError:  # geographic fallback remains available
    aacgmv2 = None


class _GroundAnalysis(viewer.SuperMAGDownloadViewer):
    """Ground data, GMAG compatibility, station maps, and pulsation analyses."""

    @staticmethod
    def _mask_supermag_source_values(
        all_data: dict[str, dict[str, np.ndarray]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Apply source fill-value QC once, before any NetCDF write."""
        return {
            code: {
                **record,
                "nez": viewer.mask_bad_magnetometer_values(record["nez"]),
                "geo": viewer.mask_bad_magnetometer_values(record["geo"]),
            }
            for code, record in all_data.items()
        }

    def _save_downloaded_data(self, all_data, *args, **kwargs) -> None:
        """Save SuperMAG downloads without cadence-dependent output despiking."""
        viewer.save_to_netcdf(
            self._mask_supermag_source_values(all_data),
            *args,
            clean_vectors=False,
            **kwargs,
        )

    SUPERMAG_INDEX_KEYS = (
        "sme", "sml", "smu", "mlat", "mlt", "glat", "glon", "stid", "num",
        "smes", "smls", "smus", "mlats", "mlts", "glats", "glons", "stids", "nums",
        "smed", "smld", "smud", "mlatd", "mltd", "glatd", "glond", "stidd", "numd",
        "smer", "smlr", "smur", "mlatr", "mltr", "glatr", "glonr", "stidr", "numr",
        "smr", "ltsmr", "ltnum", "nsmr",
    )
    SUPERMAG_INDEX_VAR_NAMES = {
        "sme": "SME", "sml": "SML", "smu": "SMU",
        "mlat": "AACGM_LAT", "mlt": "AACGM_MLT",
        "glat": "GEO_LAT", "glon": "GEO_LON",
        "stid": "STATION_ID", "num": "STATION_NUM",
        "smes": "SME_S", "smls": "SML_S", "smus": "SMU_S",
        "mlats": "AACGM_LAT_S", "mlts": "AACGM_MLT_S",
        "glats": "GEO_LAT_S", "glons": "GEO_LON_S",
        "stids": "STATION_ID_S", "nums": "STATION_NUM_S",
        "smed": "SME_D", "smld": "SML_D", "smud": "SMU_D",
        "mlatd": "AACGM_LAT_D", "mltd": "AACGM_MLT_D",
        "glatd": "GEO_LAT_D", "glond": "GEO_LON_D",
        "stidd": "STATION_ID_D", "numd": "STATION_NUM_D",
        "smer": "SME_R", "smlr": "SML_R", "smur": "SMU_R",
        "mlatr": "AACGM_LAT_R", "mltr": "AACGM_MLT_R",
        "glatr": "GEO_LAT_R", "glonr": "GEO_LON_R",
        "stidr": "STATION_ID_R", "numr": "STATION_NUM_R",
        "smr": "SMR", "ltsmr": "SMR_LT", "ltnum": "LT_NUM",
        "nsmr": "SMR_STATION_NUM",
    }
    SUPERMAG_INDEX_PLOT_GROUPS = (
        (("sme", "sml", "smu"), "Global auroral electrojet indices"),
        (("smes", "smls", "smus"), "Sunlit-sector indices"),
        (("smed", "smld", "smud"), "Dark-sector indices"),
        (("smur",), "Regional upper electrojet index by MLT"),
        (("smlr",), "Regional lower electrojet index by MLT"),
        (("smr",), "Partial ring-current index"),
    )
    SUPERMAG_R_SELECTED_MLTS = (0, 6, 12, 18)
    SUPERMAG_R_MLT_TICKS = (0, 3, 6, 9, 12, 15, 18, 21)

    PC_BANDS = (
        ("Pc2", 5.0, 10.0),
        ("Pc3", 10.0, 45.0),
        ("Pc4", 45.0, 150.0),
        ("Pc5", 150.0, 600.0),
    )
    PI_BANDS = (
        ("Pi1", 1.0, 40.0),
        ("Pi2", 40.0, 150.0),
        ("Pi3/Ps6", 150.0, None),
    )
    SCALOGRAM_PERIOD_RANGE = (5.0, 600.0)
    TOTAL_ULF_PERIOD_RANGE = (5.0, 600.0)
    ULF_DETAIL_SCALOGRAM_RANGE = (5.0, 600.0)
    SUPERMAG_EQUIVALENT_PADDING_SECONDS = 3600.0  # one hour on each side
    MORLET_SCALE_DJ = 1.0 / 24.0
    MORLET_CDELTA = 0.776  # Torrence & Compo (1998), Morlet omega0=6
    ULF_METHOD_BROADBAND = "broadband"
    ULF_METHOD_MORLET = "morlet"
    # Optional aliases used only when associating an official SuperMAG ULF
    # NetCDF reference with the currently loaded station code.  These are the
    # explicit station-name mappings used by SuperMAG in the comparison plots.
    SUPERMAG_ULF_STATION_ALIASES = {
        "DAT": "R08", "R08": "DAT",
        "RADI": "T52", "T52": "RADI",
        "SNKQ": "T31", "SNK": "T31", "T31": "SNKQ",
        "SEPT-ILES": "T49", "SEPTILES": "T49", "T49": "SEPT-ILES",
        "OTT": "OTT",
    }
    SUPERMAG_INDEX_ABSOLUTE_LIMIT = 1.0e5

    # For a nearly circular ellipse the major-axis azimuth is poorly
    # constrained.  Classical Pi2 work commonly suppresses azimuth when
    # |b/a| exceeds about 0.8; retain the ellipse but omit its major axis.
    POLARIZATION_AZIMUTH_MAX_RATIO = 0.80

    MAP_NONE = "None"
    VECTOR_MAP_OPTIONS = (
        "H⃗",
        "rotated H⃗",
        "dH⃗/dt",
        "rotated dH⃗/dt",
    )
    VECTOR_MAP_SPECS = {
        "H⃗": (False, False, "H_vector", "horizontal magnetic field"),
        "rotated H⃗": (False, True, "H_vector_rotated",
                       "90° clockwise rotated horizontal magnetic field"),
        "dH⃗/dt": (True, False, "dH_dt_vector",
                    "horizontal magnetic-field time derivative"),
        "rotated dH⃗/dt": (True, True, "dH_dt_vector_rotated",
                            "90° clockwise rotated horizontal magnetic-field time derivative"),
    }

    def __init__(self, initial_file: Optional[str] = None) -> None:
        # These attributes are used by dynamically dispatched methods during
        # the parent constructor.
        self.selected_station_indices: set[int] = set()
        self._pi2_results: dict[int, StationPi2Result] = {}
        self._last_supermag_indices: Optional[
            tuple[datetime, datetime, np.ndarray, dict[str, np.ndarray]]
        ] = None
        self._supermag_indices_file: Optional[Path] = None
        self._pi3_ps6_map_cache: Optional[np.ndarray] = None
        self._total_ulf_map_cache: Optional[np.ndarray] = None
        self._ulf_product_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._supermag_ulf_reference: dict[str, Any] = {}
        self._map_vector_derivative_cache: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._download_start_entry = None
        self._download_end_entry = None
        self._download_start_date_entry = None
        self._download_start_time_entry = None
        self._download_end_date_entry = None
        self._download_end_time_entry = None
        self._create_plots_button = None
        self._halt_map_button = None
        self._map_generation_halted = False
        self._pulsation_processing_stopped = False
        self._gmag_process: Optional[subprocess.Popen[str]] = None
        self._gmag_process_lock = threading.Lock()
        self._gmag_progress_current = 0
        self._gmag_progress_total = 0
        self._gmag_download_active = False
        self._install_foreground_dialog_wrappers()
        super().__init__(initial_file=initial_file)
        self.root.title(
            "ExploreMag: A Software Suite for Exploratory Analysis of Ground-Level Magnetic Field Data"
        )

    def _dialog_parent(self):
        """Return the currently active application window for modal dialogs."""
        root = getattr(self, "root", None)
        if root is None:
            return None
        try:
            if not root.winfo_exists():
                return None
        except Exception:
            return None

        candidate = None
        try:
            candidate = root.grab_current()
        except Exception:
            candidate = None
        if candidate is None:
            try:
                focus = root.focus_get()
                if focus is not None:
                    candidate = focus.winfo_toplevel()
            except Exception:
                candidate = None
        if candidate is None or candidate is root:
            for window in reversed(getattr(self, "_plot_windows", [])):
                try:
                    if window.winfo_exists() and window.winfo_viewable():
                        candidate = window
                        break
                except Exception:
                    continue
        if candidate is None:
            candidate = root
        try:
            candidate.lift()
            candidate.attributes("-topmost", True)
            candidate.after_idle(lambda w=candidate: w.attributes("-topmost", False))
        except Exception:
            pass
        return candidate

    def _install_foreground_dialog_wrappers(self) -> None:
        """Make Tk message boxes and file choosers modal above the active window."""
        for module, names in (
            (
                viewer.messagebox,
                (
                    "showinfo", "showwarning", "showerror", "askquestion",
                    "askokcancel", "askyesno", "askyesnocancel", "askretrycancel",
                ),
            ),
            (
                viewer.filedialog,
                (
                    "askopenfilename", "askopenfilenames", "asksaveasfilename",
                    "askdirectory",
                ),
            ),
        ):
            for name in names:
                current = getattr(module, name, None)
                if current is None:
                    continue
                original = getattr(current, "_geomag_original_dialog", current)

                def wrapper(*args, _original=original, **kwargs):
                    if "parent" not in kwargs:
                        parent = self._dialog_parent()
                        if parent is not None:
                            kwargs["parent"] = parent
                    return _original(*args, **kwargs)

                wrapper._geomag_original_dialog = original
                setattr(module, name, wrapper)

    @staticmethod
    def _parse_gui_datetime(text: str, label: str) -> datetime:
        value = str(text).strip()
        formats = (
            viewer.MANUAL_TIME_FORMAT,
            "%Y-%m-%d %H:%M",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M",
        )
        for fmt in formats:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        raise ValueError(
            f"{label} must use YYYY-MM-DD HH:mm:SS UTC (minutes are also accepted)."
        )

    def _download_query_interval(self) -> tuple[datetime, datetime]:
        """Read and combine the separate date/time fields in the download query."""
        # mag_viewer displays four independent entries:
        # Start date, Start time, End date, and End time.  Always combine those
        # fields before parsing; a date-only value must not be treated as a full
        # timestamp.
        date_time_entries = (
            self._download_start_date_entry,
            self._download_start_time_entry,
            self._download_end_date_entry,
            self._download_end_time_entry,
        )
        if all(entry is not None for entry in date_time_entries):
            start_text = (
                f"{self._download_start_date_entry.get().strip()} "
                f"{self._download_start_time_entry.get().strip()}"
            )
            end_text = (
                f"{self._download_end_date_entry.get().strip()} "
                f"{self._download_end_time_entry.get().strip()}"
            )
            start = self._parse_gui_datetime(start_text, "Download start")
            end = self._parse_gui_datetime(end_text, "Download end")
            if end <= start:
                raise ValueError("Download end time must be later than download start time.")
            return start, end

        # Compatibility with viewer revisions that expose separate Tk variables
        # instead of discoverable Entry widgets.
        variable_quartets = (
            ("start_date_var", "start_time_var", "end_date_var", "end_time_var"),
            ("download_start_date_var", "download_start_time_var",
             "download_end_date_var", "download_end_time_var"),
            ("date_start_var", "time_start_var", "date_end_var", "time_end_var"),
        )
        for names in variable_quartets:
            variables = [getattr(self, name, None) for name in names]
            if any(variable is None for variable in variables):
                continue
            try:
                values = [str(variable.get()).strip() for variable in variables]
            except Exception:
                continue
            if not all(values):
                continue
            start = self._parse_gui_datetime(
                f"{values[0]} {values[1]}", "Download start"
            )
            end = self._parse_gui_datetime(
                f"{values[2]} {values[3]}", "Download end"
            )
            if end <= start:
                raise ValueError("Download end time must be later than download start time.")
            return start, end

        # Final compatibility fallback for a viewer that provides already
        # combined full timestamps in two entries.
        if self._download_start_entry is not None and self._download_end_entry is not None:
            start_text = str(self._download_start_entry.get()).strip()
            end_text = str(self._download_end_entry.get()).strip()
            if (" " in start_text or "T" in start_text) and (" " in end_text or "T" in end_text):
                start = self._parse_gui_datetime(start_text, "Download start")
                end = self._parse_gui_datetime(end_text, "Download end")
                if end <= start:
                    raise ValueError("Download end time must be later than download start time.")
                return start, end

        raise ValueError("Could not locate the main download date/time entries.")

    def _capture_download_time_entries(self, frame) -> None:
        labels = []
        entries = []
        for widget in frame.winfo_children():
            info = widget.grid_info()
            if not info:
                continue
            try:
                row = int(info.get("row", -1))
                column = int(info.get("column", -1))
            except (TypeError, ValueError):
                continue
            try:
                widget_class = str(widget.winfo_class())
            except Exception:
                widget_class = ""
            if "Label" in widget_class:
                try:
                    labels.append((str(widget.cget("text")).lower(), row, column))
                except Exception:
                    pass
            elif "Entry" in widget_class:
                entries.append((row, column, widget))

        def normalized_label(value: str) -> str:
            return " ".join(value.replace(":", " ").split())

        def entry_after_exact(label_text: str):
            target = normalized_label(label_text)
            matching = [
                item for item in labels
                if normalized_label(item[0]) == target
            ]
            for _, row, column in matching:
                choices = [
                    item for item in entries
                    if item[0] == row and item[1] > column
                ]
                if choices:
                    return min(choices, key=lambda item: item[1])[2]
            return None

        self._download_start_date_entry = entry_after_exact("start date")
        self._download_start_time_entry = entry_after_exact("start time")
        self._download_end_date_entry = entry_after_exact("end date")
        self._download_end_time_entry = entry_after_exact("end time")

        # Keep the old two-entry attributes only for compatibility with a
        # future/older viewer whose fields already contain complete timestamps.
        self._download_start_entry = self._download_start_date_entry
        self._download_end_entry = self._download_end_date_entry

    def _find_label_frame(self, parent, title: str):
        target = title.strip().lower()
        stack = [parent]
        while stack:
            widget = stack.pop()
            try:
                if target in str(widget.cget("text")).strip().lower():
                    return widget
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass
        return None

    def _make_variables(self) -> None:
        super()._make_variables()
        tk = viewer.tk
        self.pi2_start_var = tk.StringVar(value="")
        self.pi2_end_var = tk.StringVar(value="")
        self.quiet_start_var = tk.StringVar(value="")
        self.quiet_end_var = tk.StringVar(value="")
        self.pi2_onset_var = tk.StringVar(value="")
        self.pi2_coordinate_var = tk.StringVar(value="GEO")
        self.pi2_confirm_signs_var = tk.BooleanVar(value=True)
        self.indices_output_file_var = tk.StringVar(value="supermag_indices.nc")
        self.pi2_status_var = tk.StringVar(
            value="Select stations and choose a pulsation analysis."
        )
        self.map_cadence_var = tk.StringVar(value="")
        self.map_vector_parameter_var = tk.StringVar(value=self.MAP_NONE)
        self.map_vector_coordinate_var = tk.StringVar(value="NEZ")
        self.map_vector_scale_var = tk.StringVar(value="")
        self.map_vector_arrow_size_var = tk.StringVar(value="1")
        self.map_colormap_var = tk.StringVar(value="RdBu_r")
        self.download_source_var = tk.StringVar(value="supermag-1min")
        self.gmag_cadence_var = tk.StringVar(value="2 Hz")
        self._automatic_output_filename = self.output_file_var.get()
        for variable in (
            self.start_date_var, self.start_time_var,
            self.end_date_var, self.end_time_var,
            self.download_source_var, self.gmag_cadence_var,
        ):
            variable.trace_add("write", self._refresh_automatic_output_filename)
        self.pi2_band_min_var = tk.StringVar(value="40")
        self.pi2_band_max_var = tk.StringVar(value="150")

    def _refresh_automatic_output_filename(self, *_args) -> None:
        previous = getattr(self, "_automatic_output_filename", "")
        current = self.output_file_var.get()
        generated = self._default_output_filename()
        if current == previous or not current:
            self.output_file_var.set(generated)
        self._automatic_output_filename = generated

    def _build_interface(self) -> None:
        super()._build_interface()
        frame = self._find_label_frame(self.root, "SuperMAG download query")
        if frame is None:
            return
        frame.configure(text="Ground-level magnetic field data download query (UTC)")
        self._capture_download_time_entries(frame)

        # The station catalogue ships with exploremag and is always resolved
        # relative to this source file, independent of the launch directory.
        metadata_path = _RESOURCE_ROOT / "20250712-supermag-stations.txt"
        self.metadata_file_var.set(str(metadata_path))

        # Remove the inherited metadata chooser and obsolete high-resolution
        # checkbox; cadence/source is selected explicitly beside Logon.
        for widget in list(frame.winfo_children()):
            try:
                text = str(widget.cget("text")).strip()
            except Exception:
                text = ""
            variable = ""
            try:
                variable = str(widget.cget("textvariable"))
            except Exception:
                pass
            if (
                text in {"Station metadata file", "Browse…", "High resolution"}
                or variable == str(self.metadata_file_var)
                or variable == str(self.high_resolution_var)
            ):
                widget.destroy()

        source_frame = viewer.ttk.Frame(frame)
        source_frame.grid(row=0, column=2, columnspan=6, sticky="w", padx=(0, 8))
        for text, value in (
            ("Native", "gmag-native"),
            ("SuperMAG 1-min", "supermag-1min"),
            ("Combined 1-min", "combined-1min"),
            ("GMAG", "gmag"),
        ):
            viewer.ttk.Radiobutton(
                source_frame,
                text=text,
                value=value,
                variable=self.download_source_var,
            ).pack(side=viewer.tk.LEFT, padx=(0, 10))
        cadence_menu = viewer.ttk.Combobox(
            source_frame, textvariable=self.gmag_cadence_var,
            values=("2 Hz", "1-sec", "10-sec", "1-min"),
            state="readonly", width=7,
        )
        cadence_menu.pack(side=viewer.tk.LEFT, padx=(0, 10))
        cadence_menu.bind(
            "<<ComboboxSelected>>", lambda _event: self.download_source_var.set("gmag")
        )
        viewer.ttk.Button(
            source_frame,
            text="Custom SuperMAG",
            command=self._start_custom_supermag_conversion,
        ).pack(side=viewer.tk.LEFT, padx=(0, 10))

        # Move the parent's progress/status row down to make room for the
        # independent SuperMAG-index output row.
        row_widgets = []
        for widget in frame.winfo_children():
            info = widget.grid_info()
            if not info or "row" not in info:
                continue
            try:
                row = int(info["row"])
            except (TypeError, ValueError):
                continue
            if row >= 4:
                row_widgets.append((row, widget))
        for row, widget in sorted(row_widgets, key=lambda item: item[0], reverse=True):
            widget.grid_configure(row=row + 1)

        viewer.ttk.Label(frame, text="SuperMAG indices NetCDF").grid(
            row=4, column=0, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Entry(
            frame,
            textvariable=self.indices_output_file_var,
            width=52,
        ).grid(
            row=4, column=1, columnspan=3, sticky="ew", padx=(4, 5), pady=(5, 0)
        )
        viewer.ttk.Button(
            frame,
            text="Save as…",
            command=self.choose_supermag_indices_output_file,
        ).grid(row=4, column=4, sticky="ew", padx=(0, 5), pady=(5, 0))
        viewer.ttk.Button(
            frame,
            text="Download and save SuperMAG indices",
            command=self.download_and_save_supermag_indices,
        ).grid(row=4, column=5, sticky="ew", padx=(0, 5), pady=(5, 0))
        viewer.ttk.Button(
            frame,
            text="Open SuperMAG indices",
            command=self.open_supermag_indices_file,
        ).grid(row=4, column=6, sticky="ew", pady=(5, 0))
        viewer.ttk.Button(
            frame,
            text="Construct and plot manual index",
            command=self.construct_and_plot_manual_index,
        ).grid(row=4, column=7, sticky="ew", padx=(5, 0), pady=(5, 0))

    def start_download(self) -> None:
        """Dispatch the selected ground-magnetometer download source."""
        source = self.download_source_var.get()
        if source == "supermag-1min":
            self.high_resolution_var.set(False)
            super().start_download()
            return
        if source == "custom-supermag":
            self._start_custom_supermag_conversion()
            return
        self._start_gmag_download(source)

    def _start_custom_supermag_conversion(self) -> None:
        source = viewer.filedialog.askopenfilename(
            parent=self._dialog_parent(),
            title="Select custom SuperMAG NetCDF",
            filetypes=[("NetCDF", "*.nc *.nc4 *.netcdf"), ("All files", "*")],
        )
        if not source:
            return
        source_path = Path(source).expanduser().resolve()
        output_path = source_path.with_name(
            f"{source_path.stem}_converted_for_exploremag.nc"
        )
        self.output_file_var.set(str(output_path))
        if output_path.exists() and not viewer.messagebox.askyesno(
            "Replace NetCDF file", f"The output file already exists:\n\n{output_path}\n\nReplace it?"
        ):
            return
        self.download_button.configure(state=viewer.tk.DISABLED)
        self.stop_download_button.configure(state=viewer.tk.DISABLED)
        self.progress_var.set(10.0)
        self.status_var.set("Converting custom SuperMAG data…")

        def worker() -> None:
            try:
                viewer.convert_custom_supermag_netcdf(
                    source, str(output_path), clean_vectors=False
                )
                loaded = viewer.load_netcdf_file(str(output_path))
                self.root.after(0, lambda: self._gmag_download_finished(loaded, output_path, "custom"))
            except Exception as exc:
                self.root.after(0, lambda text=str(exc): self._gmag_download_failed(text))

        self._download_thread = threading.Thread(target=worker, daemon=True)
        self._download_thread.start()

    def _ask_gmag_baseline(self) -> Optional[tuple[str, str]]:
        """Ask for a quiet interval, or explicitly select first-sample baseline."""
        use_quiet = viewer.messagebox.askyesnocancel(
            "GMAG perturbation baseline",
            "Use a user-defined quiet-time interval for the GMAG baseline?\n\n"
            "Yes: enter quiet start/end times.\n"
            "No: subtract the first complete N/E/Z sample at each station.",
        )
        if use_quiet is None:
            return None
        if not use_quiet:
            return "", ""
        start = simpledialog.askstring(
            "Quiet-time baseline",
            "Quiet interval start (YYYY-MM-DD HH:MM:SS UTC):",
            parent=self._dialog_parent(),
        )
        if start is None:
            return None
        end = simpledialog.askstring(
            "Quiet-time baseline",
            "Quiet interval end (YYYY-MM-DD HH:MM:SS UTC):",
            parent=self._dialog_parent(),
        )
        if end is None:
            return None
        quiet_start = self._parse_gui_datetime(start, "Quiet start")
        quiet_end = self._parse_gui_datetime(end, "Quiet end")
        if quiet_end <= quiet_start:
            raise ValueError("Quiet interval end must be later than its start.")
        return quiet_start.isoformat(), quiet_end.isoformat()

    def _selected_gmag_cadence(self) -> str:
        return {
            "2 Hz": "2hz", "1-sec": "1s",
            "10-sec": "10s", "1-min": "1min",
        }[self.gmag_cadence_var.get()]

    def _start_gmag_download(self, source: str) -> None:
        if self._download_thread is not None and self._download_thread.is_alive():
            viewer.messagebox.showinfo("Download", "A download is already running.")
            return
        try:
            start, end = self._download_query_interval()
            lat_min = float(self.lat_min_var.get())
            lat_max = float(self.lat_max_var.get())
            lon_min = float(self.lon_west_var.get())
            lon_max = float(self.lon_east_var.get())
            if lat_min > lat_max:
                raise ValueError("Latitude minimum exceeds latitude maximum.")
            if lon_min > lon_max:
                raise ValueError(
                    "GMAG downloads require a non-dateline-crossing longitude range "
                    "with west ≤ east."
                )
            output_text = self.output_file_var.get().strip()
            if not output_text:
                raise ValueError("Select an output NetCDF filename.")
            output_path = Path(output_text).expanduser().resolve()
            baseline = self._ask_gmag_baseline()
            if baseline is None:
                return
        except Exception as exc:
            viewer.messagebox.showerror("GMAG download settings", str(exc))
            return
        if output_path.exists() and not viewer.messagebox.askyesno(
            "Replace NetCDF file",
            f"The output file already exists:\n\n{output_path}\n\nReplace it?",
        ):
            return

        cadence_mode = (
            self._selected_gmag_cadence() if source == "gmag"
            else {"gmag-native": "original"}.get(source)
        )
        if cadence_mode is None:
            viewer.messagebox.showerror("GMAG download settings", f"Unknown source mode: {source}")
            return
        argv = [
            "--start", start.isoformat(),
            "--end", end.isoformat(),
            "--cadence-mode", cadence_mode,
            "--data-mode", "perturbation",
            "--lat-min", str(lat_min),
            "--lat-max", str(lat_max),
            "--lon-min", str(lon_min),
            "--lon-max", str(lon_max),
            "--output", str(output_path),
            "--yes",
        ]
        if cadence_mode in {"10s", "1min", "original"}:
            # Slower common modes accept stations measured at their requested
            # cadence without fabricating higher-rate measurements.
            maximum_native_cadence = "60.1" if cadence_mode == "1min" else "10.1"
            argv.extend(["--max-native-cadence-seconds", maximum_native_cadence])
        if baseline[0]:
            argv.extend(["--quiet-start", baseline[0], "--quiet-end", baseline[1]])
        else:
            argv.extend(["--quiet-start", "", "--quiet-end", ""])

        self._download_stop_event.clear()
        self._gmag_download_active = True
        self._gmag_progress_current = 0
        self._gmag_progress_total = 0
        self.download_button.configure(state=viewer.tk.DISABLED)
        self.stop_download_button.configure(state=viewer.tk.NORMAL)
        self.progress_var.set(2.0)
        self.status_var.set(
            f"Starting GMAG {cadence_mode} download; station progress will appear below…"
        )
        self._download_thread = threading.Thread(
            target=self._gmag_download_worker,
            args=(argv, output_path, cadence_mode),
            daemon=True,
        )
        self._download_thread.start()

    @staticmethod
    def _gmag_worker_bootstrap() -> str:
        """Return child-process code that installs the analyzer compatibility hooks."""
        return r"""
import importlib.util
import os
from pathlib import Path
import sys

analyzer_path = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(analyzer_path.parent))
spec = importlib.util.spec_from_file_location("_geomag_analyzer_worker", analyzer_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load analyzer module from {analyzer_path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module._install_gmag_runtime_compatibility()
module.gmag_downloader.load_station_catalogue = module._load_gmag_station_catalogue_compat
module.gmag_downloader.STRICT_SPIKE_DURATION = True
from gmag.arrays import themis
themis.wget.download = module._bounded_themis_download
print("Bounded THEMIS file requests enabled (30 s read, 180 s file)", flush=True)
raise SystemExit(module.gmag_downloader.main(sys.argv[2:]))
"""

    def _set_gmag_process(
        self, process: Optional[subprocess.Popen[str]]
    ) -> None:
        with self._gmag_process_lock:
            self._gmag_process = process

    def _terminate_gmag_process(self, force: bool = False) -> None:
        with self._gmag_process_lock:
            process = self._gmag_process
        if process is None or process.poll() is not None:
            return
        try:
            if os.name != "nt":
                os.killpg(
                    process.pid,
                    signal.SIGKILL if force else signal.SIGTERM,
                )
            elif force:
                process.kill()
            else:
                process.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill() if force else process.terminate()
            except Exception:
                pass

    def stop_download(self) -> None:
        """Stop either the inherited SuperMAG download or a GMAG subprocess."""
        with self._gmag_process_lock:
            gmag_process = self._gmag_process
        context = getattr(self, "_combined_download_context", None)
        if context is not None:
            self._download_stop_event.set()
            self.stop_download_button.configure(state=viewer.tk.DISABLED)
            self.status_var.set("Stopping Combined download after the current request…")
            if gmag_process is not None:
                self._terminate_gmag_process(force=False)
                self.root.after(1500, lambda: self._terminate_gmag_process(force=True))
            return
        gmag_thread_running = (
            self._download_thread is not None and self._download_thread.is_alive()
        )
        if gmag_process is not None or self._gmag_download_active or (
            gmag_thread_running
            and self.download_source_var.get().strip().startswith("gmag-")
        ):
            self._download_stop_event.set()
            self.stop_download_button.configure(state=viewer.tk.DISABLED)
            self.status_var.set("Stopping GMAG download…")
            self._terminate_gmag_process(force=False)
            self.root.after(1500, lambda: self._terminate_gmag_process(force=True))
            return
        super().stop_download()

    def close(self) -> None:
        """Stop the active child process before destroying the Tk window."""
        self._download_stop_event.set()
        self._terminate_gmag_process(force=True)
        super().close()

    def _update_gmag_progress(
        self,
        current: int,
        total: int,
        detail: str,
    ) -> None:
        if self._download_stop_event.is_set():
            return
        total = max(int(total), 1)
        current = int(np.clip(current, 0, total))
        self._gmag_progress_current = current
        self._gmag_progress_total = total
        progress = 5.0 + 90.0 * current / total
        self.progress_var.set(min(progress, 95.0))
        detail = detail.strip()
        suffix = f": {detail}" if detail else ""
        self.status_var.set(
            f"GMAG station {current}/{total} ({progress:.0f}%){suffix}"
        )

    def _update_gmag_phase(self, message: str, progress: float) -> None:
        if self._download_stop_event.is_set():
            return
        self.progress_var.set(float(np.clip(progress, 0.0, 99.0)))
        self.status_var.set(message)

    def _gmag_download_worker(
        self, argv: list[str], output_path: Path, cadence_mode: str
    ) -> None:
        process: Optional[subprocess.Popen[str]] = None
        output_tail: list[str] = []
        try:
            if getattr(sys, "frozen", False):
                command = [sys.executable, "--gmag-worker", *argv]
            else:
                command = [
                    sys.executable,
                    "-u",
                    "-c",
                    self._gmag_worker_bootstrap(),
                    str(Path(__file__).resolve()),
                    *argv,
                ]
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            context = getattr(self, "_combined_download_context", None)
            if context is not None and context.get("phase") == "gmag":
                environment["EXPLOREMAG_COMBINED_GMAG"] = "1"
                self._combined_log(context, "GMAG subprocess launch: " + " ".join(argv))
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(_APPLICATION_ROOT),
                env=environment,
                start_new_session=(os.name != "nt"),
            )
            self._set_gmag_process(process)
            if self._download_stop_event.is_set():
                self._terminate_gmag_process(force=False)

            station_pattern = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]\s*(.*)")
            if process.stdout is not None:
                for raw_line in process.stdout:
                    line = raw_line.rstrip()
                    if not line:
                        continue
                    print(line)
                    output_tail.append(line)
                    del output_tail[:-30]
                    match = station_pattern.search(line)
                    if match:
                        current = int(match.group(1))
                        total = int(match.group(2))
                        detail = match.group(3)
                        self.root.after(
                            0,
                            lambda c=current, t=total, d=detail: self._update_gmag_progress(
                                c, t, d
                            ),
                        )
                    elif line.startswith(("Prefetching", "CARISMA files ")):
                        self.root.after(
                            0,
                            lambda text=line: self._update_gmag_phase(text, 4.0),
                        )
                    elif line.startswith("Catalogue sites:"):
                        self.root.after(
                            0,
                            lambda text=line: self._update_gmag_phase(text, 5.0),
                        )
                    elif line.startswith(("[Combined] THEMIS request", "THEMIS request", "IMAGE request")):
                        self.root.after(
                            0,
                            lambda text=line: self._update_gmag_phase(text, 6.0),
                        )
                    elif any(
                        token in line.lower()
                        for token in ("writing netcdf", "saved netcdf", "station report")
                    ):
                        self.root.after(
                            0,
                            lambda text=line: self._update_gmag_phase(text, 97.0),
                        )
                    if self._download_stop_event.is_set():
                        self._terminate_gmag_process(force=False)

            return_code = process.wait()
            if context is not None and context.get("phase") == "gmag":
                self._combined_log(context, f"GMAG subprocess exited: {return_code}")
            if self._download_stop_event.is_set():
                self.root.after(0, self._gmag_download_cancelled)
                return
            if return_code != 0:
                details = "\n".join(output_tail[-12:])
                raise RuntimeError(
                    f"GMAG downloader exited with status {return_code}."
                    + (f"\n\nLast output:\n{details}" if details else "")
                )

            self.root.after(
                0,
                lambda: self._update_gmag_phase(
                    "GMAG download finished; opening the NetCDF file…", 98.0
                ),
            )
            loaded = viewer.load_netcdf_file(str(output_path))
            if self._download_stop_event.is_set():
                self.root.after(0, self._gmag_download_cancelled)
                return

            generated_report = output_path.with_name(
                output_path.stem + "_station_report.csv"
            )
            software_report = _APPLICATION_ROOT / generated_report.name
            if (
                generated_report.is_file()
                and generated_report.resolve() != software_report.resolve()
            ):
                shutil.copy2(generated_report, software_report)
            self.root.after(
                0,
                lambda: self._gmag_download_finished(
                    loaded, output_path, cadence_mode
                ),
            )
        except Exception as exc:
            print(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                file=viewer.sys.stderr,
            )
            if self._download_stop_event.is_set():
                self.root.after(0, self._gmag_download_cancelled)
            else:
                self.root.after(
                    0,
                    lambda text=str(exc): self._gmag_download_failed(text),
                )
        finally:
            if process is not None and process.poll() is None:
                self._terminate_gmag_process(force=True)
            self._set_gmag_process(None)

    def _gmag_download_cancelled(self) -> None:
        self._gmag_download_active = False
        self.download_button.configure(state=viewer.tk.NORMAL)
        self.stop_download_button.configure(state=viewer.tk.DISABLED)
        self.progress_var.set(0.0)
        self.status_var.set("GMAG download stopped by the user.")

    def _gmag_download_failed(self, text: str) -> None:
        self._gmag_download_active = False
        self.download_button.configure(state=viewer.tk.NORMAL)
        self.stop_download_button.configure(state=viewer.tk.DISABLED)
        self.progress_var.set(0.0)
        self.status_var.set("GMAG download failed.")
        viewer.messagebox.showerror("GMAG download", text)

    def _gmag_download_finished(
        self, loaded: viewer.LoadedMagneticData, output_path: Path, cadence_mode: str
    ) -> None:
        self._gmag_download_active = False
        self.download_button.configure(state=viewer.tk.NORMAL)
        self.stop_download_button.configure(state=viewer.tk.DISABLED)
        self.progress_var.set(100.0)
        self.set_loaded_data(loaded)
        report_path = _APPLICATION_ROOT / (
            output_path.stem + "_station_report.csv"
        )
        if cadence_mode == "custom":
            self.status_var.set(
                f"Converted, cleaned, saved, and opened {len(loaded.station_codes)} stations."
            )
            viewer.messagebox.showinfo(
                "Custom SuperMAG conversion complete",
                f"Suite-compatible NetCDF was saved and opened automatically:\n{output_path}",
            )
            return
        self.status_var.set(
            f"Saved and opened {len(loaded.station_codes)} GMAG stations at "
            f"{cadence_mode} cadence."
        )
        viewer.messagebox.showinfo(
            "GMAG download complete",
            f"NetCDF was saved and opened automatically:\n{output_path}\n\n"
            f"Station download report:\n{report_path}",
        )

    def _build_left_panel(self, parent) -> None:
        super()._build_left_panel(parent)
        for listbox in (self.lat_listbox, self.lon_listbox):
            listbox.configure(
                selectmode=viewer.tk.EXTENDED,
                selectbackground="#c8c8c8",
                selectforeground="black",
                activestyle="dotbox",
            )

        controls = self._find_label_frame(parent, "Plot mode")
        if controls is None:
            return

        # Locate the inherited scalar-map selector before rearranging its row.
        map_parameter_box = None
        stack = [parent]
        while stack:
            widget = stack.pop()
            try:
                if str(widget.winfo_class()) == "TCombobox" and str(
                    widget.cget("textvariable")
                ) == str(self.map_parameter_var):
                    map_parameter_box = widget
                    break
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass

        # Rename the inherited map plot mode.
        for widget in controls.winfo_children():
            try:
                if str(widget.cget("text")).strip() == "Magnetic parameter map":
                    widget.configure(text="Plot maps")
                    break
            except Exception:
                pass

        # Insert the independent SuperMAG-index plot mode.
        row_widgets = []
        for widget in controls.winfo_children():
            info = widget.grid_info()
            if not info or "row" not in info:
                continue
            try:
                row = int(info["row"])
            except (TypeError, ValueError):
                continue
            if row >= 4:
                row_widgets.append((row, widget))
        for row, widget in sorted(row_widgets, key=lambda item: item[0], reverse=True):
            widget.grid_configure(row=row + 1)

        viewer.ttk.Radiobutton(
            controls,
            text="Plot SuperMAG indices",
            value="sm_indices",
            variable=self.plot_mode_var,
            command=self._on_sm_indices_mode_change,
        ).grid(row=4, column=0, columnspan=3, sticky="w")

        # Insert cadence directly below Plot end time.
        row_widgets = []
        for widget in controls.winfo_children():
            info = widget.grid_info()
            if info and int(info.get("row", -1)) >= 9:
                row_widgets.append((int(info["row"]), widget))
        for row, widget in sorted(row_widgets, key=lambda item: item[0], reverse=True):
            widget.grid_configure(row=row + 1)
        viewer.ttk.Label(controls, text="Plot cadence (s)").grid(
            row=9, column=0, sticky="w", pady=(4, 0)
        )
        cadence_entry = viewer.ttk.Entry(
            controls, textvariable=self.map_cadence_var, width=20
        )
        cadence_entry.grid(row=9, column=1, columnspan=2, sticky="ew", pady=(4, 0))
        cadence_entry.bind("<Return>", self.apply_map_time_entries)

        # Configure independent scalar and vector map selectors on one row.
        if map_parameter_box is not None:
            values = [str(value) for value in map_parameter_box.cget("values")]
            for parameter in ("Pi3/Ps6", "Total ULF"):
                if parameter not in values:
                    values.append(parameter)
            values = [value for value in values if value != self.MAP_NONE]
            map_parameter_box.configure(
                values=(self.MAP_NONE, *values),
                width=15,
            )
            map_row = int(map_parameter_box.grid_info().get("row", 0))
            map_parameter_box.grid_configure(
                row=map_row, column=1, columnspan=1, sticky="ew", padx=(0, 4)
            )
            viewer.ttk.Combobox(
                controls,
                textvariable=self.map_vector_parameter_var,
                values=(self.MAP_NONE, *self.VECTOR_MAP_OPTIONS),
                state="readonly",
                width=19,
            ).grid(row=map_row, column=2, sticky="ew", padx=(0, 4))
            viewer.ttk.Combobox(
                controls,
                textvariable=self.map_vector_coordinate_var,
                values=("NEZ", "NEZ2GEO", "GEO"),
                state="readonly",
                width=9,
            ).grid(row=map_row, column=3, sticky="ew")
            for widget in controls.winfo_children():
                try:
                    if (
                        str(widget.winfo_class()) == "TLabel"
                        and str(widget.cget("text")).strip() == "Map parameter"
                    ):
                        widget.configure(text="Map parameters")
                        break
                except Exception:
                    pass

            # Keep arrow lengths comparable between consecutive maps when the
            # user supplies a fixed reference magnitude.
            row_widgets = []
            for widget in controls.winfo_children():
                info = widget.grid_info()
                if info and int(info.get("row", -1)) > map_row:
                    row_widgets.append((int(info["row"]), widget))
            for row, widget in sorted(
                row_widgets, key=lambda item: item[0], reverse=True
            ):
                widget.grid_configure(row=row + 1)
            vector_scale_row = map_row + 1
            viewer.ttk.Label(
                controls, text="Unit vector scale"
            ).grid(row=vector_scale_row, column=0, sticky="w", pady=(4, 0))
            viewer.ttk.Entry(
                controls,
                textvariable=self.map_vector_scale_var,
                width=10,
            ).grid(
                row=vector_scale_row,
                column=1,
                sticky="ew",
                pady=(4, 0),
            )
            viewer.ttk.Label(
                controls, text="Arrow size"
            ).grid(
                row=vector_scale_row,
                column=2,
                sticky="e",
                padx=(8, 4),
                pady=(4, 0),
            )
            viewer.ttk.Entry(
                controls,
                textvariable=self.map_vector_arrow_size_var,
                width=7,
            ).grid(
                row=vector_scale_row,
                column=3,
                sticky="ew",
                pady=(4, 0),
            )

        controls.columnconfigure(1, weight=1)
        controls.columnconfigure(2, weight=1)
        controls.columnconfigure(3, weight=1)

        # Add a Matplotlib colormap selector immediately below Map color scale.
        color_scale_row = None
        for widget in controls.winfo_children():
            try:
                if str(widget.cget("text")).strip() == "Map color scale":
                    color_scale_row = int(widget.grid_info().get("row", -1))
                    break
            except Exception:
                pass
        if color_scale_row is not None and color_scale_row >= 0:
            row_widgets = []
            for widget in controls.winfo_children():
                info = widget.grid_info()
                if not info or "row" not in info:
                    continue
                row = int(info["row"])
                if row > color_scale_row:
                    row_widgets.append((row, widget))
            for row, widget in sorted(
                row_widgets, key=lambda item: item[0], reverse=True
            ):
                widget.grid_configure(row=row + 1)

            cmap_row = color_scale_row + 1
            viewer.ttk.Label(controls, text="Colormap").grid(
                row=cmap_row, column=0, sticky="w", pady=(4, 0)
            )
            viewer.ttk.Combobox(
                controls,
                textvariable=self.map_colormap_var,
                values=tuple(sorted(mpl.colormaps)),
                state="readonly",
                width=25,
            ).grid(
                row=cmap_row, column=1, columnspan=2, sticky="ew", pady=(4, 0)
            )

        # Split the inherited full-width action row into Create and Halt
        # controls.  Halt is enabled only while a consecutive map sequence is
        # being generated.
        for widget in controls.winfo_children():
            try:
                if str(widget.cget("text")).strip() != "Create selected plot(s)":
                    continue
                self._create_plots_button = widget
                # Bind explicitly to the index-aware dispatcher.  Relying on
                # the callback inherited when the button was constructed can
                # route this added mode through the magnetometer-data guard.
                widget.configure(command=self._dispatch_create_selected_plots)
                button_row = int(widget.grid_info().get("row", 0))
                widget.grid_configure(
                    row=button_row,
                    column=0,
                    columnspan=2,
                    sticky="ew",
                    padx=(0, 3),
                )
                self._halt_map_button = viewer.ttk.Button(
                    controls,
                    text="Halt process",
                    command=self.halt_map_generation,
                    state="disabled",
                )
                self._halt_map_button.grid(
                    row=button_row,
                    column=2,
                    columnspan=2,
                    sticky="ew",
                    padx=(3, 0),
                    pady=(8, 0),
                )
                break
            except Exception:
                continue

    def _build_right_panel(self, parent) -> None:
        """Build the inherited plots and label the stack button for multi-selection."""
        super()._build_right_panel(parent)
        stack = [parent]
        while stack:
            widget = stack.pop()
            try:
                if str(widget.cget("text")).strip() == "Add selected station to stack →":
                    widget.configure(text="Add selected station(s) to the stack →")
                    break
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass

    def _on_sm_indices_mode_change(self) -> None:
        # Do not dispatch to the parent mode handler: v27 does not know this
        # added value and can otherwise fall back to a stacked-component mode.
        self.plot_mode_var.set("sm_indices")
        try:
            self.status_var.set(
                "SuperMAG-index plot mode selected. Click Create selected plots."
            )
        except Exception:
            pass

    def _dispatch_create_selected_plots(self) -> None:
        """Compatibility entry point for any callbacks retained by older GUIs."""
        self.create_selected_plots()

    @classmethod
    def _find_supermag_index_value(cls, value: Any, target: str) -> Any:
        if not isinstance(value, dict):
            return None
        for key, candidate in value.items():
            if str(key).lower() != target.lower():
                continue
            if isinstance(candidate, dict):
                for nested_key in ("value", "index", "all", target, target.lower(), target.upper()):
                    if nested_key in candidate:
                        return candidate[nested_key]
            return candidate
        for candidate in value.values():
            if isinstance(candidate, dict):
                found = cls._find_supermag_index_value(candidate, target)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _normalize_supermag_index_value(value: Any) -> Any:
        if value is None:
            return np.nan
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(value, list):
            return [_GroundAnalysis._normalize_supermag_index_value(item) for item in value]
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        return value

    @staticmethod
    def _index_value_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, (list, tuple, np.ndarray)):
            return len(value) == 0 or all(
                _GroundAnalysis._index_value_missing(item) for item in value
            )
        try:
            return bool(np.isnan(float(value)))
        except (TypeError, ValueError):
            return str(value).strip() == ""

    @staticmethod
    def _pack_supermag_index_column(values: list[Any]) -> np.ndarray:
        scalar = all(not isinstance(value, (list, tuple, np.ndarray)) for value in values)
        if scalar:
            converted = []
            numeric = True
            for value in values:
                try:
                    converted.append(float(value))
                except (TypeError, ValueError):
                    numeric = False
                    break
            if numeric:
                return np.asarray(converted, dtype=float)
        return np.asarray(values, dtype=object)

    @staticmethod
    def _coerce_supermag_index_time(record: dict[str, Any]) -> Optional[datetime]:
        for key in ("tval", "time", "timestamp", "datetime", "date"):
            value = None
            for actual_key, candidate in record.items():
                if str(actual_key).lower() == key:
                    value = candidate
                    break
            if value is None:
                continue
            if isinstance(value, dict):
                value = value.get("value", value.get("tval"))
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = None
            if numeric is not None and np.isfinite(numeric):
                # SuperMAG tval is Unix time in seconds.
                return datetime.fromtimestamp(numeric, tz=timezone.utc).replace(tzinfo=None)
            if isinstance(value, str):
                candidate = value.strip().replace("Z", "+00:00")
                try:
                    parsed = datetime.fromisoformat(candidate)
                except ValueError:
                    continue
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                return parsed
        return None

    @classmethod
    def _decode_supermag_indices_response(
        cls, raw: bytes
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        response_text = raw.decode("utf-8", errors="replace").strip()
        if hasattr(viewer, "_is_supermag_backend_failure") and viewer._is_supermag_backend_failure(
            response_text
        ):
            raise RuntimeError("SuperMAG returned its temporary PHP/logon backend error.")
        if not response_text or "<html" in response_text.lower() or "fatal error" in response_text.lower():
            raise ValueError("Unexpected SuperMAG indices response:\n" + response_text[:1200])

        starts = [
            position
            for position in (response_text.find("["), response_text.find("{"))
            if position >= 0
        ]
        if starts:
            response_text = response_text[min(starts):]
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError as exc:
            closing = max(response_text.rfind("]"), response_text.rfind("}"))
            if closing < 0:
                raise ValueError("SuperMAG returned malformed indices JSON.") from exc
            try:
                payload = json.loads(response_text[: closing + 1])
            except json.JSONDecodeError as nested_exc:
                raise ValueError("SuperMAG returned malformed indices JSON.") from nested_exc

        if isinstance(payload, dict):
            for key in ("data", "indices", "records"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                payload = [payload]
        if not isinstance(payload, list):
            raise ValueError("SuperMAG indices response did not contain a record list.")

        records: list[tuple[datetime, dict[str, Any]]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            sample_time = cls._coerce_supermag_index_time(item)
            if sample_time is None:
                continue
            values = {
                key: cls._normalize_supermag_index_value(
                    cls._find_supermag_index_value(item, key)
                )
                for key in cls.SUPERMAG_INDEX_KEYS
            }
            if all(cls._index_value_missing(value) for value in values.values()):
                continue
            records.append((sample_time, values))

        if not records:
            raise ValueError("No SuperMAG index samples were returned.")
        records.sort(key=lambda item: item[0])
        times = np.asarray([item[0] for item in records], dtype=object)
        index_data = {
            key: cls._pack_supermag_index_column([item[1][key] for item in records])
            for key in cls.SUPERMAG_INDEX_KEYS
        }
        return times, index_data

    def _fetch_supermag_indices(
        self,
        start: datetime,
        end: datetime,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        extent = int((end - start).total_seconds())
        if extent <= 0:
            raise ValueError("End time must be later than start time.")
        logon = self.logon_var.get().strip()
        if not logon:
            raise ValueError("Enter your SuperMAG logon before downloading indices.")

        query = urllib.parse.urlencode(
            {
                "start": start.strftime("%Y-%m-%dT%H:%M"),
                "extent": f"{extent:012d}",
                "logon": logon,
            }
        )
        requested = urllib.parse.quote(",".join(self.SUPERMAG_INDEX_KEYS), safe=",")
        url = (
            f"{viewer.BASE_URL}indices.php?fmt=json&python&nohead&{query}"
            f"&indices={requested}"
        )
        last_error: Optional[Exception] = None
        for attempt in range(1, 4):
            self.status_var.set(
                f"Downloading all SuperMAG indices (attempt {attempt}/3)…"
            )
            self.root.update_idletasks()
            try:
                raw = viewer._open_supermag_url(url, timeout=180)
                times, data = self._decode_supermag_indices_response(raw)
                self._last_supermag_indices = (start, end, times, data)
                return times, data
            except Exception as exc:
                last_error = exc
                if attempt < 3 and hasattr(viewer, "_wait_for_retry"):
                    viewer._wait_for_retry(min(2.0 * attempt, 4.0))
        assert last_error is not None
        raise last_error

    def choose_supermag_indices_output_file(self) -> None:
        try:
            start, end = self._download_query_interval()
            initial = f"SuperMAG_indices_{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}.nc"
        except Exception:
            initial = "{start:%Y%m%d}_supermag_indices.nc"
        path = viewer.filedialog.asksaveasfilename(
            title="Save SuperMAG indices NetCDF",
            defaultextension=".nc",
            filetypes=(("NetCDF files", "*.nc"), ("All files", "*.*")),
            initialfile=initial,
        )
        if path:
            self.indices_output_file_var.set(path)

    @staticmethod
    def _netcdf_value_array(variable) -> np.ndarray:
        """Read a NetCDF variable while replacing masked values safely."""
        values = variable[:]
        if np.ma.isMaskedArray(values):
            if getattr(values.dtype, "kind", "") in "SUO":
                values = values.filled("")
            else:
                values = values.filled(np.nan)
        return np.asarray(values)

    @staticmethod
    def _decode_netcdf_time_variable(time_variable) -> np.ndarray:
        """Decode the UNIX_TIME variable written by this application."""
        raw = _GroundAnalysis._netcdf_value_array(time_variable)
        raw = np.asarray(raw, dtype=float).reshape(-1)
        units = str(getattr(time_variable, "units", "")).lower()

        # Files written by this application store Unix seconds.  Use the same
        # interpretation when units are absent, because the variable is named
        # UNIX_TIME and this avoids a dependency on netCDF4.num2date exports.
        if not units or "1970-01-01" in units or "unix" in units:
            output = []
            for value in raw:
                if not np.isfinite(value):
                    output.append(None)
                else:
                    output.append(
                        datetime.fromtimestamp(
                            float(value), tz=timezone.utc
                        ).replace(tzinfo=None)
                    )
            return np.asarray(output, dtype=object)

        num2date = getattr(viewer, "num2date", None)
        if num2date is None:
            raise ValueError(
                f"Unsupported NetCDF time units: {getattr(time_variable, 'units', '')}"
            )
        calendar = getattr(time_variable, "calendar", "standard")
        decoded = num2date(raw, units=time_variable.units, calendar=calendar)
        output = []
        for value in np.asarray(decoded, dtype=object).reshape(-1):
            if hasattr(value, "to_pydatetime"):
                value = value.to_pydatetime()
            if not isinstance(value, datetime):
                value = datetime(
                    value.year, value.month, value.day,
                    value.hour, value.minute, value.second,
                    value.microsecond,
                )
            if value.tzinfo is not None:
                value = value.astimezone(timezone.utc).replace(tzinfo=None)
            output.append(value)
        return np.asarray(output, dtype=object)

    @classmethod
    def _load_supermag_indices_netcdf(
        cls, path: str | Path
    ) -> tuple[datetime, datetime, np.ndarray, dict[str, np.ndarray]]:
        """Read a saved SuperMAG-index NetCDF file into the plot cache."""
        source = Path(path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"SuperMAG indices file not found:\n{source}")

        with viewer.Dataset(str(source), "r") as dataset:
            time_variable = None
            for candidate in ("UNIX_TIME", "unix_time", "TIME", "time"):
                if candidate in dataset.variables:
                    time_variable = dataset.variables[candidate]
                    break
            if time_variable is None:
                raise ValueError(
                    "The selected NetCDF file has no UNIX_TIME/time variable."
                )

            times = cls._decode_netcdf_time_variable(time_variable)
            valid_time_mask = np.asarray(
                [isinstance(value, datetime) for value in times], dtype=bool
            )
            if not np.any(valid_time_mask):
                raise ValueError("The indices file contains no valid timestamps.")

            variable_by_api_key: dict[str, Any] = {}
            for variable in dataset.variables.values():
                api_key = str(getattr(variable, "api_key", "")).strip().lower()
                if api_key:
                    variable_by_api_key[api_key] = variable

            index_data: dict[str, np.ndarray] = {}
            for key in cls.SUPERMAG_INDEX_KEYS:
                variable = variable_by_api_key.get(key)
                if variable is None:
                    candidates = (
                        cls.SUPERMAG_INDEX_VAR_NAMES[key],
                        key,
                        key.upper(),
                    )
                    for candidate in candidates:
                        if candidate in dataset.variables:
                            variable = dataset.variables[candidate]
                            break
                if variable is None:
                    index_data[key] = np.full(len(times), np.nan, dtype=float)
                    continue

                values = cls._netcdf_value_array(variable)
                if values.ndim == 0:
                    values = np.repeat(values.reshape(1), len(times), axis=0)
                if values.shape[0] != len(times):
                    raise ValueError(
                        f"Variable {variable.name} has {values.shape[0]} samples, "
                        f"but the time coordinate has {len(times)}."
                    )
                index_data[key] = values

            finite_plot_series = 0
            for keys, _title in cls.SUPERMAG_INDEX_PLOT_GROUPS:
                for key in keys:
                    values = cls._numeric_index_series(index_data, key)
                    if len(values) == len(times) and np.any(np.isfinite(values)):
                        finite_plot_series += 1
            if finite_plot_series == 0:
                raise ValueError(
                    "The selected file contains none of the plottable SuperMAG "
                    "index variables (SME/SML/SMU and related indices)."
                )

            valid_times = times[valid_time_mask]
            start = valid_times[0]
            end = valid_times[-1]
            start_attr = str(getattr(dataset, "request_start_utc", "")).strip()
            end_attr = str(getattr(dataset, "request_end_utc", "")).strip()
            for text_value, target in ((start_attr, "start"), (end_attr, "end")):
                if not text_value:
                    continue
                try:
                    parsed = cls._parse_gui_datetime(
                        text_value,
                        f"Indices file {target}",
                    )
                except ValueError:
                    continue
                if target == "start":
                    start = parsed
                else:
                    end = parsed

        return start, end, times, index_data

    def open_supermag_indices_file(self) -> None:
        """Choose and read a previously saved SuperMAG-index NetCDF file."""
        current = Path(self.indices_output_file_var.get().strip()).expanduser()
        initial_directory = str(current.parent) if current.parent.is_dir() else None
        initial_file = current.name if current.suffix.lower() == ".nc" else None
        options = dict(
            title="Open SuperMAG indices NetCDF",
            filetypes=(("NetCDF files", "*.nc"), ("All files", "*.*")),
        )
        if initial_directory:
            options["initialdir"] = initial_directory
        if initial_file:
            options["initialfile"] = initial_file
        path = viewer.filedialog.askopenfilename(**options)
        if not path:
            return

        try:
            start, end, times, index_data = self._load_supermag_indices_netcdf(path)
        except Exception as exc:
            self.status_var.set("Could not open the SuperMAG-index file.")
            viewer.messagebox.showerror("Open SuperMAG indices", str(exc))
            return

        self._last_supermag_indices = (start, end, times, index_data)
        self._supermag_indices_file = Path(path).expanduser()
        self.indices_output_file_var.set(str(self._supermag_indices_file))
        # An opened indices product is independent of the magnetometer data
        # cache.  Select its dedicated mode and use its own time coverage in
        # the shared Plot start/end controls.
        self.plot_mode_var.set("sm_indices")
        self.map_start_entry_var.set(self._format_gui_time(start))
        self.map_end_entry_var.set(self._format_gui_time(end))
        self.status_var.set(
            f"Opened {len(times)} SuperMAG-index samples: "
            f"{self._supermag_indices_file}"
        )
        viewer.messagebox.showinfo(
            "SuperMAG indices opened",
            f"Read {len(times)} samples from:\n\n{self._supermag_indices_file}",
        )

    def construct_and_plot_manual_index(self) -> None:
        """Plot regional upper, lower, and range indices from station N data."""
        if self.data is None:
            viewer.messagebox.showinfo(
                "Manual index", "Open or download a magnetic data file first."
            )
            return
        lats = np.asarray(self.data.glat, dtype=float)
        lons = np.asarray(viewer.normalize_longitude(self.data.glon), dtype=float)
        finite = np.isfinite(lats) & np.isfinite(lons)
        if not np.any(finite):
            viewer.messagebox.showinfo(
                "Manual index", "The data file contains no station coordinates."
            )
            return
        try:
            lat_lo, lat_hi = sorted((
                float(self.stack_lat_min_var.get()), float(self.stack_lat_max_var.get())
            ))
            lon_west = float(viewer.normalize_longitude(float(self.stack_lon_west_var.get())))
            lon_east = float(viewer.normalize_longitude(float(self.stack_lon_east_var.get())))
            region = finite & (lats >= lat_lo) & (lats <= lat_hi)
            if lon_west <= lon_east:
                region &= (lons >= lon_west) & (lons <= lon_east)
            else:
                region &= (lons >= lon_west) | (lons <= lon_east)
        except ValueError:
            region = finite
            lat_lo, lat_hi = float(np.nanmin(lats[finite])), float(np.nanmax(lats[finite]))
            center, relative, _ = viewer.choose_longitude_window(lons[finite])
            lon_west = float(viewer.normalize_longitude(center + np.nanmin(relative)))
            lon_east = float(viewer.normalize_longitude(center + np.nanmax(relative)))
        indices = np.flatnonzero(region)
        if not len(indices):
            viewer.messagebox.showinfo(
                "Manual index", "No stations lie inside the selected plot region."
            )
            return
        try:
            start, end = self._plot_interval()
        except ValueError as exc:
            viewer.messagebox.showerror("Manual index", str(exc))
            return
        times = np.asarray(self.data.times)
        time_mask = (times >= np.datetime64(start)) & (times <= np.datetime64(end))
        if not np.any(time_mask):
            viewer.messagebox.showinfo(
                "Manual index", "No samples lie inside the selected time interval."
            )
            return
        # The first component of the active geographic/geomagnetic coordinate set is N.
        _coordinate, coordinate_data, _symbols, _labels = self._active_coordinate_data()
        north = np.asarray(coordinate_data[indices][:, time_mask, 0], dtype=float)
        north[~np.isfinite(north)] = np.nan
        with np.errstate(all="ignore"):
            mu = np.nanmax(north, axis=0)
            ml = np.nanmin(north, axis=0)
        me = mu - ml
        plot_times = times[time_mask]
        figure = Figure(figsize=(13, 6.5), dpi=100)
        axis = figure.add_subplot(111)
        axis.plot(plot_times, mu, label="MU = maximum N", linewidth=1.1)
        axis.plot(plot_times, ml, label="ML = minimum N", linewidth=1.1)
        axis.plot(plot_times, me, label="ME = MU − ML", linewidth=1.1)
        axis.set_xlabel("UTC")
        axis.set_ylabel("Manual index (nT)")
        axis.grid(True, alpha=0.3)
        self._configure_time_axis(axis)
        axis.set_title(
            f"{self._format_gui_time(start)} to {self._format_gui_time(end)} UTC"
        )
        self._shared_figure_legend(figure, [axis])
        figure.tight_layout(rect=(0, 0, 1, 0.90))
        self._new_figure_window(
            "Manual regional index", figure, "manual_MU_ML_ME_index.png",
            geometry="1350x760", cursor_axes=[axis],
        )
        self.status_var.set(
            f"Constructed MU/ML/ME from {len(indices)} station(s) in the selected region."
        )

    @staticmethod
    def _index_sequence(value: Any) -> list[Any]:
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    def _save_supermag_indices_netcdf(
        self,
        path: str | Path,
        times: np.ndarray,
        index_data: dict[str, np.ndarray],
        start: datetime,
        end: datetime,
    ) -> Path:
        output = Path(path).expanduser()
        if output.suffix.lower() != ".nc":
            output = output.with_suffix(".nc")
        output.parent.mkdir(parents=True, exist_ok=True)

        with viewer.Dataset(str(output), "w", format="NETCDF4") as dataset:
            dataset.title = "SuperMAG indices"
            dataset.source = "SuperMAG indices API"
            dataset.history = (
                f"Created {datetime.now(timezone.utc).isoformat()} by "
                "ExploreMag.py"
            )
            dataset.request_start_utc = start.strftime("%Y-%m-%d %H:%M:%S")
            dataset.request_end_utc = end.strftime("%Y-%m-%d %H:%M:%S")
            dataset.requested_api_keys = ",".join(self.SUPERMAG_INDEX_KEYS)
            dataset.createDimension("UNIX_TIME", len(times))
            time_var = dataset.createVariable("UNIX_TIME", "f8", ("UNIX_TIME",))
            time_var.units = getattr(
                viewer, "TIME_UNITS", "seconds since 1970-01-01 00:00:00 UTC"
            )
            time_var.calendar = getattr(viewer, "TIME_CALENDAR", "standard")
            time_var[:] = np.asarray(
                [
                    value.replace(tzinfo=timezone.utc).timestamp()
                    if value.tzinfo is None
                    else value.astimezone(timezone.utc).timestamp()
                    for value in times
                ],
                dtype=float,
            )

            for key in self.SUPERMAG_INDEX_KEYS:
                values = list(index_data.get(key, np.full(len(times), np.nan)))
                sequences = [self._index_sequence(value) for value in values]
                width = max((len(value) for value in sequences), default=1)
                name = self.SUPERMAG_INDEX_VAR_NAMES[key]
                string_hint = "stid" in key
                numeric = not string_hint
                if numeric:
                    for sequence in sequences:
                        for value in sequence:
                            if self._index_value_missing(value):
                                continue
                            try:
                                float(value)
                            except (TypeError, ValueError):
                                numeric = False
                                break
                        if not numeric:
                            break

                dimensions = ("UNIX_TIME",)
                if width > 1:
                    dimension_name = f"{name}_ELEMENT"
                    dataset.createDimension(dimension_name, width)
                    dimensions = ("UNIX_TIME", dimension_name)

                if numeric:
                    array = np.full((len(times), width), np.nan, dtype=float)
                    for row, sequence in enumerate(sequences):
                        for column, value in enumerate(sequence[:width]):
                            try:
                                array[row, column] = float(value)
                            except (TypeError, ValueError):
                                pass
                    variable = dataset.createVariable(name, "f8", dimensions)
                    variable[:] = array[:, 0] if width == 1 else array
                else:
                    array = np.full((len(times), width), "", dtype=object)
                    for row, sequence in enumerate(sequences):
                        for column, value in enumerate(sequence[:width]):
                            if not self._index_value_missing(value):
                                array[row, column] = str(value)
                    variable = dataset.createVariable(name, str, dimensions)
                    variable[:] = array[:, 0] if width == 1 else array
                variable.api_key = key
                if key.startswith(("sme", "sml", "smu", "smr")):
                    variable.units = "nT"

        return output

    def download_and_save_supermag_indices(self) -> None:
        try:
            start, end = self._download_query_interval()
            output_text = self.indices_output_file_var.get().strip()
            if not output_text:
                raise ValueError("Choose an output NetCDF filename for the indices.")
            times, index_data = self._fetch_supermag_indices(start, end)
            output = self._save_supermag_indices_netcdf(
                output_text, times, index_data, start, end
            )
        except Exception as exc:
            message = (
                viewer.summarize_supermag_api_error(exc)
                if hasattr(viewer, "summarize_supermag_api_error")
                else str(exc)
            )
            self.status_var.set("SuperMAG-index download/save failed.")
            viewer.messagebox.showerror("SuperMAG indices", message)
            return

        self.indices_output_file_var.set(str(output))
        self._supermag_indices_file = output
        self.status_var.set(f"Saved {len(times)} SuperMAG-index samples: {output}")
        viewer.messagebox.showinfo(
            "SuperMAG indices saved",
            f"Saved {len(times)} samples and all requested index variables to:\n\n{output}",
        )

    @classmethod
    def _numeric_index_series(
        cls, index_data: dict[str, np.ndarray], key: str
    ) -> np.ndarray:
        source = index_data.get(key)
        if source is None:
            return np.array([], dtype=float)
        source = np.asarray(source, dtype=object)
        output = np.full(len(source), np.nan, dtype=float)
        for index, value in enumerate(source):
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                value = value[0] if value else np.nan
            try:
                output[index] = float(value)
            except (TypeError, ValueError):
                pass
        output[np.abs(output) > cls.SUPERMAG_INDEX_ABSOLUTE_LIMIT] = np.nan
        return output

    @classmethod
    def _numeric_index_matrix(
        cls,
        index_data: dict[str, np.ndarray],
        key: str,
        expected_time_count: Optional[int] = None,
    ) -> np.ndarray:
        """Return a numeric time-by-element matrix for a SuperMAG index.

        SuperMAG regional indices such as SMU_R and SML_R are normally stored
        as ``(time, MLT)`` arrays.  API responses may instead arrive as an
        object array containing one sequence per time sample, so both layouts
        are normalized here.
        """
        source = index_data.get(key)
        if source is None:
            return np.empty((0, 0), dtype=float)

        raw = np.asarray(source)
        if np.ma.isMaskedArray(raw):
            raw = np.ma.filled(raw, np.nan)

        if raw.ndim == 0:
            raw = raw.reshape(1, 1)
        elif raw.ndim == 1:
            rows: list[list[Any]] = []
            maximum_width = 1
            for value in raw:
                if isinstance(value, np.ndarray):
                    sequence = value.reshape(-1).tolist()
                elif isinstance(value, (list, tuple)):
                    sequence = list(value)
                else:
                    sequence = [value]
                rows.append(sequence)
                maximum_width = max(maximum_width, len(sequence))
            expanded = np.full((len(rows), maximum_width), np.nan, dtype=object)
            for row_index, sequence in enumerate(rows):
                expanded[row_index, : len(sequence)] = sequence
            raw = expanded
        else:
            raw = raw.reshape(raw.shape[0], -1)

        if (
            expected_time_count is not None
            and raw.shape[0] != expected_time_count
            and raw.ndim == 2
            and raw.shape[1] == expected_time_count
        ):
            raw = raw.T

        output = np.full(raw.shape, np.nan, dtype=float)
        for index in np.ndindex(raw.shape):
            try:
                output[index] = float(raw[index])
            except (TypeError, ValueError):
                pass
        output[np.abs(output) > cls.SUPERMAG_INDEX_ABSOLUTE_LIMIT] = np.nan
        return output

    @classmethod
    def _regional_mlt_matrix(
        cls,
        index_data: dict[str, np.ndarray],
        key: str,
        time_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and return a regional index matrix with integer MLT bins."""
        matrix = cls._numeric_index_matrix(
            index_data, key, expected_time_count=time_count
        )
        variable_name = cls.SUPERMAG_INDEX_VAR_NAMES[key]
        if matrix.ndim != 2 or matrix.shape[0] != time_count:
            raise ValueError(
                f"{variable_name} must have shape (time, MLT); got {matrix.shape}."
            )
        if matrix.shape[1] <= max(cls.SUPERMAG_R_SELECTED_MLTS):
            raise ValueError(
                f"{variable_name} has only {matrix.shape[1]} MLT columns; "
                "columns 00, 06, 12 and 18 are required."
            )
        if not np.any(np.isfinite(matrix)):
            raise ValueError(f"{variable_name} contains no finite values.")
        return matrix, np.arange(matrix.shape[1], dtype=int)

    @classmethod
    def _plot_regional_mlt_lines(
        cls,
        axis,
        times: np.ndarray,
        matrix: np.ndarray,
        variable_name: str,
    ) -> int:
        """Plot the 00, 06, 12 and 18 MLT columns of a regional index."""
        plotted = 0
        for mlt_value in cls.SUPERMAG_R_SELECTED_MLTS:
            values = matrix[:, int(mlt_value)]
            if not np.any(np.isfinite(values)):
                continue
            axis.plot(
                times,
                values,
                linewidth=1.0,
                label=f"{variable_name} {mlt_value:02d} MLT",
            )
            plotted += 1
        return plotted

    @classmethod
    def _supermag_r_image_figure(
        cls,
        times: np.ndarray,
        smu_r: np.ndarray,
        sml_r: np.ndarray,
        source_name: str,
        start: datetime,
        end: datetime,
    ) -> Figure:
        """Create the second-window time-versus-MLT SMU_R/SML_R figure."""
        time_numbers = mdates.date2num(np.asarray(times, dtype=object))
        if len(time_numbers) > 1:
            differences = np.diff(time_numbers)
            differences = differences[np.isfinite(differences) & (differences > 0.0)]
            half_step = float(np.nanmedian(differences) / 2.0) if len(differences) else 0.0
        else:
            half_step = 0.5 / (24.0 * 60.0)
        if not np.isfinite(half_step) or half_step <= 0.0:
            half_step = 0.5 / (24.0 * 60.0)

        x_extent = [time_numbers[0] - half_step, time_numbers[-1] + half_step]
        maximum_mlt_count = max(smu_r.shape[1], sml_r.shape[1])
        ticks = [
            value for value in cls.SUPERMAG_R_MLT_TICKS
            if value < maximum_mlt_count
        ]

        figure = Figure(figsize=(14, 8.5), dpi=100)
        axes = [figure.add_subplot(2, 1, 1)]
        axes.append(figure.add_subplot(2, 1, 2, sharex=axes[0]))

        image0 = axes[0].imshow(
            smu_r.T,
            aspect="auto",
            origin="lower",
            extent=[x_extent[0], x_extent[1], -0.5, smu_r.shape[1] - 0.5],
            cmap="RdYlBu_r",
        )
        axes[0].set_title("SMU: time versus magnetic local time")
        axes[0].set_ylabel("MLT")
        axes[0].set_yticks([value for value in ticks if value < smu_r.shape[1]])
        axes[0].set_yticklabels(
            [f"{value:02d}" for value in ticks if value < smu_r.shape[1]]
        )
        axes[0].set_ylim(-0.5, smu_r.shape[1] - 0.5)
        axes[0].tick_params(labelbottom=False)
        figure.colorbar(image0, ax=axes[0], pad=0.012, label="SMU (nT)")

        image1 = axes[1].imshow(
            sml_r.T,
            aspect="auto",
            origin="lower",
            extent=[x_extent[0], x_extent[1], -0.5, sml_r.shape[1] - 0.5],
            cmap="PuOr",
        )
        axes[1].set_title("SML: time versus magnetic local time")
        axes[1].set_ylabel("MLT")
        axes[1].set_xlabel("UTC (HH:MM)")
        axes[1].set_yticks([value for value in ticks if value < sml_r.shape[1]])
        axes[1].set_yticklabels(
            [f"{value:02d}" for value in ticks if value < sml_r.shape[1]]
        )
        axes[1].set_ylim(-0.5, sml_r.shape[1] - 0.5)
        figure.colorbar(image1, ax=axes[1], pad=0.012, label="SML (nT)")

        axes[1].xaxis_date()
        cls._configure_time_axis(axes[1])
        axes[1].set_xlim(times[0], times[-1])
        figure.suptitle(
            f"SuperMAG regional indices by MLT — {source_name}\n"
            f"{cls._format_gui_time(start)} to {cls._format_gui_time(end)} UTC",
            fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        return figure

    def _supermag_indices_for_plot(
        self,
    ) -> tuple[datetime, datetime, np.ndarray, dict[str, np.ndarray]]:
        """Return opened/downloaded local indices, loading the path field if needed."""
        path_text = self.indices_output_file_var.get().strip()
        path = Path(path_text).expanduser() if path_text else None

        # If the field points to a different existing file, read it immediately.
        if path is not None and path.is_file() and path != self._supermag_indices_file:
            loaded = self._load_supermag_indices_netcdf(path)
            self._last_supermag_indices = loaded
            self._supermag_indices_file = path

        if self._last_supermag_indices is None:
            if path is not None and path.is_file():
                loaded = self._load_supermag_indices_netcdf(path)
                self._last_supermag_indices = loaded
                self._supermag_indices_file = path
            else:
                raise ValueError(
                    "Open a SuperMAG indices NetCDF file, or use Download and save "
                    "SuperMAG indices first."
                )
        return self._last_supermag_indices

    @staticmethod
    def _slice_supermag_index_data(
        index_data: dict[str, np.ndarray], mask: np.ndarray
    ) -> dict[str, np.ndarray]:
        output: dict[str, np.ndarray] = {}
        for key, values in index_data.items():
            array = np.asarray(values)
            if array.ndim == 0:
                output[key] = array
            elif array.shape[0] == len(mask):
                output[key] = array[mask]
            else:
                output[key] = array
        return output

    def plot_supermag_indices(self) -> None:
        """Plot line indices and open a second SMU_R/SML_R time-MLT window."""
        try:
            file_start, file_end, all_times, all_index_data = (
                self._supermag_indices_for_plot()
            )
            all_times = np.asarray(all_times, dtype=object)
            valid = np.asarray(
                [isinstance(value, datetime) for value in all_times], dtype=bool
            )
            if np.count_nonzero(valid) < 2:
                raise ValueError(
                    "The SuperMAG indices file contains fewer than two valid times."
                )
            all_times = all_times[valid]
            all_index_data = self._slice_supermag_index_data(all_index_data, valid)
            sort_order = np.argsort(
                np.asarray([value.timestamp() for value in all_times], dtype=float)
            )
            all_times = all_times[sort_order]
            all_index_data = self._slice_supermag_index_data(
                all_index_data, sort_order
            )

            # Respect the main Plot start/end entries when they are available.
            requested_start = file_start
            requested_end = file_end
            interval_was_read = False
            try:
                if hasattr(self, "_parse_map_time_entries"):
                    requested_start, requested_end = self._parse_map_time_entries()
                    interval_was_read = True
                elif self.data is not None:
                    requested_start, requested_end = self._plot_interval()
                    interval_was_read = True
            except Exception:
                requested_start, requested_end = file_start, file_end

            mask = np.asarray(
                [
                    requested_start <= value <= requested_end
                    for value in all_times
                ],
                dtype=bool,
            )
            if np.count_nonzero(mask) < 2:
                if interval_was_read:
                    raise ValueError(
                        "The selected Plot start/end interval does not overlap the "
                        "opened SuperMAG indices file."
                    )
                mask = np.ones(len(all_times), dtype=bool)

            times = all_times[mask]
            index_data = self._slice_supermag_index_data(all_index_data, mask)
            start = times[0]
            end = times[-1]
            smu_r, _ = self._regional_mlt_matrix(
                index_data, "smur", len(times)
            )
            sml_r, _ = self._regional_mlt_matrix(
                index_data, "smlr", len(times)
            )
        except Exception as exc:
            self.status_var.set("SuperMAG-index plot failed.")
            viewer.messagebox.showerror("SuperMAG indices", str(exc))
            return

        figure = Figure(figsize=(14, 11.5), dpi=100)
        axes = [figure.add_subplot(6, 1, 1)]
        axes.extend(
            figure.add_subplot(6, 1, row, sharex=axes[0])
            for row in range(2, 7)
        )

        # Panels 1-3: scalar global, sunlit-sector, and dark-sector indices.
        for axis, (keys, title) in zip(
            axes[:3], self.SUPERMAG_INDEX_PLOT_GROUPS[:3]
        ):
            plotted = 0
            for key in keys:
                values = self._numeric_index_series(index_data, key)
                if len(values) != len(times) or not np.any(np.isfinite(values)):
                    continue
                axis.plot(
                    times,
                    values,
                    linewidth=1.0,
                    label=self.SUPERMAG_INDEX_VAR_NAMES[key],
                )
                plotted += 1
            axis.axhline(0.0, color="0.55", linewidth=0.7, zorder=0)
            axis.set_ylabel("nT")
            axis.set_title(title, fontsize=10)
            axis.grid(True, alpha=0.28)
            if plotted:
                axis.legend(
                    loc="upper right", ncol=min(3, plotted),
                    fontsize=axis.yaxis.label.get_size(),
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No finite values in selected interval",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                )

        # Panel 4: SMU_R columns corresponding to 00, 06, 12 and 18 MLT.
        regional_specs = (
            (axes[3], smu_r, "SMU", "SMU_R at selected MLT sectors"),
            (axes[4], sml_r, "SML", "SML_R at selected MLT sectors"),
        )
        for axis, matrix, variable_name, title in regional_specs:
            plotted = self._plot_regional_mlt_lines(
                axis, times, matrix, variable_name
            )
            axis.axhline(0.0, color="0.55", linewidth=0.7, zorder=0)
            axis.set_ylabel("nT")
            axis.set_title(title, fontsize=10)
            axis.grid(True, alpha=0.28)
            if plotted:
                axis.legend(
                    loc="upper right",
                    ncol=min(4, plotted),
                    fontsize=axis.yaxis.label.get_size(),
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No finite values at 00, 06, 12 or 18 MLT",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                )

        # Panel 6: scalar SMR index.
        smr_values = self._numeric_index_series(index_data, "smr")
        if len(smr_values) == len(times) and np.any(np.isfinite(smr_values)):
            axes[5].plot(times, smr_values, linewidth=1.0, label="SMR")
            axes[5].legend(
                loc="upper right", fontsize=axes[5].yaxis.label.get_size()
            )
        else:
            axes[5].text(
                0.5,
                0.5,
                "No finite values in selected interval",
                transform=axes[5].transAxes,
                ha="center",
                va="center",
            )
        axes[5].axhline(0.0, color="0.55", linewidth=0.7, zorder=0)
        axes[5].set_ylabel("nT")
        axes[5].set_title("Partial ring-current index", fontsize=10)
        axes[5].grid(True, alpha=0.28)

        for axis in axes[:-1]:
            axis.tick_params(labelbottom=False)
        axes[-1].set_xlabel("UTC (HH:MM)")
        axes[-1].set_xlim(times[0], times[-1])
        self._configure_time_axis(axes[-1])
        source_name = (
            self._supermag_indices_file.name
            if self._supermag_indices_file is not None
            else "downloaded indices"
        )
        figure.suptitle(
            f"SuperMAG indices — {source_name}\n"
            f"{self._format_gui_time(start)} to {self._format_gui_time(end)} UTC",
            fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.965))
        self._new_figure_window(
            "SuperMAG indices",
            figure,
            "supermag_indices.png",
            geometry="1450x950",
            cursor_axes=axes,
            subplot_controls=list(zip(
                (
                    "Global indices", "Sunlit-sector indices",
                    "Dark-sector indices", "SMU_R by MLT",
                    "SML_R by MLT", "SMR",
                ),
                axes,
            )),
        )

        regional_figure = self._supermag_r_image_figure(
            times, smu_r, sml_r, source_name, start, end
        )
        self._new_figure_window(
            "SuperMAG SMU_R and SML_R by MLT",
            regional_figure,
            "supermag_SMU_R_SML_R_time_MLT.png",
            geometry="1450x900",
        )
        self.status_var.set(
            f"Plotted {len(times)} SuperMAG-index samples from {source_name}; "
            "opened line and time-MLT image windows."
        )

    # Backward-compatible name retained for older callbacks or external code.
    def download_and_plot_supermag_indices(self) -> None:
        self.plot_supermag_indices()

    def _build_right_panel(self, parent) -> None:
        super()._build_right_panel(parent)
        parent.rowconfigure(2, weight=0)

        frame = viewer.ttk.LabelFrame(parent, text="Pulsation analysis", padding=6)
        frame.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        frame.columnconfigure(0, weight=0)
        for column in range(1, 4):
            frame.columnconfigure(column, weight=1)

        viewer.ttk.Label(
            frame,
            text="Single/multiple-site analysis:",
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))
        viewer.ttk.Button(
            frame,
            text="Wavelet scalogram",
            command=self.show_wavelet_scalograms,
        ).grid(row=0, column=1, sticky="ew", padx=(0, 4))
        viewer.ttk.Button(
            frame,
            text="Pi pulsations",
            command=self.show_pi_pulsation_analysis,
        ).grid(row=0, column=2, sticky="ew", padx=4)
        viewer.ttk.Button(
            frame,
            text="Pc pulsations",
            command=self.show_pc_pulsation_analysis,
        ).grid(row=0, column=3, sticky="ew", padx=(4, 0))

        viewer.ttk.Label(
            frame,
            text="Map analysis for selected stations:",
        ).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(6, 0))
        viewer.ttk.Button(
            frame,
            text="Pi2 ellipse/Polarization",
            command=self.open_pi2_analysis_window,
        ).grid(row=1, column=1, sticky="ew", padx=(0, 4), pady=(6, 0))
        viewer.ttk.Button(
            frame,
            text="ULF bandpass power",
            command=lambda: self.show_total_ulf_wave_power_map(
                method=self.ULF_METHOD_BROADBAND
            ),
        ).grid(row=1, column=2, sticky="ew", padx=4, pady=(6, 0))
        viewer.ttk.Button(
            frame,
            text="ULF SuperMAG equivalent",
            command=lambda: self.show_total_ulf_wave_power_map(
                method=self.ULF_METHOD_MORLET
            ),
        ).grid(row=1, column=3, sticky="ew", padx=(4, 0), pady=(6, 0))

        viewer.ttk.Label(
            frame,
            text="Multi-station spatial analysis:",
        ).grid(row=2, column=0, sticky="w", padx=(0, 8), pady=(6, 0))
        viewer.ttk.Button(
            frame,
            text="Latitudinal cross-phase",
            command=self.show_latitudinal_cross_phase,
        ).grid(row=2, column=1, sticky="ew", padx=(0, 4), pady=(6, 0))
        viewer.ttk.Button(
            frame,
            text="ULF onset contour map",
            command=self.show_ulf_onset_contour_map,
        ).grid(row=2, column=2, sticky="ew", padx=4, pady=(6, 0))

        selection_row = viewer.ttk.Frame(frame)
        selection_row.grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        viewer.ttk.Button(
            selection_row,
            text="Select all stations",
            command=self.select_all_stations,
        ).pack(side=viewer.tk.LEFT)
        viewer.ttk.Button(
            selection_row,
            text="Select station according to lat/lon",
            command=self.select_stations_by_plot_region,
        ).pack(side=viewer.tk.LEFT, padx=(5, 0))
        viewer.ttk.Button(
            selection_row,
            text="Clear station selection",
            command=self.clear_station_selection,
        ).pack(side=viewer.tk.LEFT, padx=(5, 0))
        viewer.ttk.Button(
            selection_row,
            text="Stop processing",
            command=self.stop_pulsation_processing,
        ).pack(side=viewer.tk.LEFT, padx=(5, 0))

        viewer.ttk.Label(
            frame,
            textvariable=self.pi2_status_var,
            wraplength=900,
        ).grid(row=3, column=2, columnspan=2, sticky="w", padx=(8, 0), pady=(6, 0))

    # ------------------------------------------------------------------
    # Multi-station selection
    # ------------------------------------------------------------------

    def set_loaded_data(self, data: viewer.LoadedMagneticData) -> None:
        requested_plot_mode = self.plot_mode_var.get().strip()
        self.selected_station_indices.clear()
        self._pi2_results.clear()
        self._pi3_ps6_map_cache = None
        self._total_ulf_map_cache = None
        self._ulf_product_cache.clear()
        self._supermag_ulf_reference = {}
        self._map_vector_derivative_cache = None
        super().set_loaded_data(data)
        # Loading station data initializes station/time controls, but must not
        # silently turn the independent indices mode into a component stack.
        if requested_plot_mode == "sm_indices":
            self.plot_mode_var.set("sm_indices")
            if self._last_supermag_indices is not None:
                index_start, index_end, _times, _values = self._last_supermag_indices
                self.map_start_entry_var.set(self._format_gui_time(index_start))
                self.map_end_entry_var.set(self._format_gui_time(index_end))
        self.pi2_coordinate_var.set("GEO" if data.geo is not None else "NEZ")
        self.pi2_start_var.set("")
        self.pi2_end_var.set("")
        self.quiet_start_var.set("")
        self.quiet_end_var.set("")
        self.pi2_onset_var.set("")
        self.pi2_status_var.set(
            f"Loaded {len(data.station_codes)} stations. Choose a pulsation analysis."
        )

    def _pi3_ps6_map_data(self) -> np.ndarray:
        """Return >150 s horizontal pulsation amplitude for every station/time."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        if self._pi3_ps6_map_cache is not None:
            return self._pi3_ps6_map_cache
        self._require_scipy()

        times = self._time_array_ns(self.data.times)
        if len(times) < 16:
            raise ValueError("At least 16 samples are required for a Pi3/Ps6 map.")
        seconds = (
            (times - times[0]).astype("timedelta64[ns]").astype(np.int64) / 1.0e9
        )
        differences = np.diff(seconds)
        differences = differences[np.isfinite(differences) & (differences > 0.0)]
        if not len(differences):
            raise ValueError("Could not determine the magnetic-data cadence.")
        cadence = float(np.median(differences))

        source = viewer.mask_bad_magnetometer_values(self.data.nez[:, :, :2])
        output = np.full(source.shape[:2], np.nan, dtype=float)
        sample_axis = np.arange(len(times), dtype=float)
        for station_index in range(source.shape[0]):
            regular = np.empty((len(times), 2), dtype=float)
            valid_station = True
            for component in range(2):
                values = source[station_index, :, component]
                finite = np.isfinite(values)
                if np.count_nonzero(finite) < 8:
                    valid_station = False
                    break
                regular[:, component] = np.interp(
                    sample_axis, sample_axis[finite], values[finite]
                )
            if not valid_station:
                continue
            try:
                filtered, _ = self._pi_band_components(
                    regular, cadence, 150.0, None
                )
            except ValueError:
                continue
            output[station_index] = np.hypot(filtered[:, 0], filtered[:, 1])

        if not np.any(np.isfinite(output)):
            raise ValueError("No station produced a finite Pi3/Ps6 map value.")
        self._pi3_ps6_map_cache = output
        return output

    @classmethod
    def _map_selection_is_none(cls, value: str) -> bool:
        return str(value).strip().lower() in {"", "none"}

    def _map_layer_description(self) -> str:
        scalar = self.map_parameter_var.get().strip()
        vector = self.map_vector_parameter_var.get().strip()
        layers = []
        if not self._map_selection_is_none(scalar):
            layers.append(scalar)
        if not self._map_selection_is_none(vector):
            coordinate = self.map_vector_coordinate_var.get().strip().upper()
            layers.append(f"{vector} ({coordinate})")
        return " + ".join(layers) if layers else "map"

    def _map_output_token_for_layers(self, scalar_token: str = "") -> str:
        vector = self.map_vector_parameter_var.get().strip()
        tokens = [scalar_token] if scalar_token else []
        if not self._map_selection_is_none(vector):
            try:
                tokens.append(self.VECTOR_MAP_SPECS[vector][2])
            except KeyError as exc:
                raise ValueError(f"Unknown vector map parameter: {vector}") from exc
            tokens.append(self.map_vector_coordinate_var.get().strip().lower())
        return "_with_".join(tokens) if tokens else "map"

    def _selected_map_colormap(self) -> str:
        name = self.map_colormap_var.get().strip()
        if not name:
            raise ValueError("Choose a Matplotlib colormap for the scalar map layer.")
        try:
            mpl.colormaps[name]
        except KeyError as exc:
            raise ValueError(f"Unknown Matplotlib colormap: {name}") from exc
        return name

    def _selected_vector_scale(self) -> Optional[float]:
        """Return the fixed reference-vector magnitude, or None for autoscaling."""
        text = self.map_vector_scale_var.get().strip()
        if not text:
            return None
        try:
            scale = float(text)
        except ValueError as exc:
            raise ValueError(
                "Vector scale must be a positive number, or blank for automatic scaling."
            ) from exc
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "Vector scale must be a positive number, or blank for automatic scaling."
            )
        return scale

    def _selected_vector_arrow_size(self) -> float:
        """Return the positive display-size multiplier for map arrows."""
        text = self.map_vector_arrow_size_var.get().strip()
        if not text:
            return 1.0
        try:
            multiplier = float(text)
        except ValueError as exc:
            raise ValueError("Arrow size must be a positive number.") from exc
        if not np.isfinite(multiplier) or multiplier <= 0.0:
            raise ValueError("Arrow size must be a positive number.")
        return multiplier

    def _horizontal_vector_derivatives(self) -> tuple[np.ndarray, np.ndarray]:
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        if self._map_vector_derivative_cache is None:
            clean = viewer.mask_bad_magnetometer_values(self.data.nez[:, :, :2])
            north_dt = np.asarray(
                [viewer.finite_time_derivative(row, self.data.times) for row in clean[:, :, 0]],
                dtype=float,
            )
            east_dt = np.asarray(
                [viewer.finite_time_derivative(row, self.data.times) for row in clean[:, :, 1]],
                dtype=float,
            )
            self._map_vector_derivative_cache = (north_dt, east_dt)
        return self._map_vector_derivative_cache

    def _rotate_nez_vectors_to_geo(
        self, north: np.ndarray, east: np.ndarray, time_index: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate local magnetic NE vectors into geographic north/east."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        if ppigrf is None:
            raise RuntimeError(
                "NEZ2GEO map vectors require ppigrf (IGRF-14). Install it with: "
                "python -m pip install ppigrf"
            )
        # ``data.times`` contains datetime-like objects (including netCDF4's
        # ``real_datetime``), not Unix timestamps.  Converting one with
        # float() raises the error reported by the map dialog.  Normalize via
        # datetime64 so Python, NumPy, pandas, and netCDF datetime values all
        # reach ppigrf as the naive UTC datetime it expects.
        epoch = self._datetime64_to_datetime(
            self._time_array_ns([self.data.times[time_index]])[0]
        )
        geo_north = np.full_like(north, np.nan, dtype=float)
        geo_east = np.full_like(east, np.nan, dtype=float)
        longitudes = np.asarray(
            viewer.normalize_longitude(self.data.glon), dtype=float
        )
        latitudes = np.asarray(self.data.glat, dtype=float)
        valid = (
            np.isfinite(longitudes)
            & np.isfinite(latitudes)
            & np.isfinite(north)
            & np.isfinite(east)
        )
        if not np.any(valid):
            return geo_north, geo_east

        # ppigrf broadcasts coordinate arrays, so calculate every usable
        # station in one call.  This also avoids rereading IGRF coefficients
        # once per station for every generated map frame.
        east_field, north_field, _up_field = ppigrf.igrf(
            longitudes[valid], latitudes[valid], 0.0, epoch
        )
        field_east = np.asarray(east_field, dtype=float).reshape(-1)
        field_north = np.asarray(north_field, dtype=float).reshape(-1)
        valid_indices = np.flatnonzero(valid)
        usable_field = np.isfinite(field_east) & np.isfinite(field_north)
        valid_indices = valid_indices[usable_field]
        declination = np.arctan2(
            field_east[usable_field], field_north[usable_field]
        )
        cosine = np.cos(declination)
        sine = np.sin(declination)
        geo_north[valid_indices] = (
            north[valid_indices] * cosine - east[valid_indices] * sine
        )
        geo_east[valid_indices] = (
            north[valid_indices] * sine + east[valid_indices] * cosine
        )
        return geo_north, geo_east

    def _vector_components_for_map(
        self, time_index: int
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        selection = self.map_vector_parameter_var.get().strip()
        if self._map_selection_is_none(selection):
            return (
                np.full(len(self.data.station_codes), np.nan),
                np.full(len(self.data.station_codes), np.nan),
                "",
                "",
            )
        try:
            derivative, rotate_clockwise, _token, long_label = (
                self.VECTOR_MAP_SPECS[selection]
            )
        except KeyError as exc:
            raise ValueError(f"Unknown vector map parameter: {selection}") from exc

        coordinate = self.map_vector_coordinate_var.get().strip().upper()
        if coordinate not in {"NEZ", "NEZ2GEO", "GEO"}:
            raise ValueError(f"Unknown vector coordinate selection: {coordinate}")

        if coordinate == "GEO":
            if self.data.geo is None:
                raise ValueError("The loaded file does not contain GEO vector data.")
            clean = viewer.mask_bad_magnetometer_values(self.data.geo[:, :, :2])
            if derivative:
                north_all = np.asarray(
                    [viewer.finite_time_derivative(row, self.data.times) for row in clean[:, :, 0]],
                    dtype=float,
                )
                east_all = np.asarray(
                    [viewer.finite_time_derivative(row, self.data.times) for row in clean[:, :, 1]],
                    dtype=float,
                )
                north = np.asarray(north_all[:, time_index], dtype=float)
                east = np.asarray(east_all[:, time_index], dtype=float)
            else:
                north = np.asarray(clean[:, time_index, 0], dtype=float)
                east = np.asarray(clean[:, time_index, 1], dtype=float)
        elif derivative:
            north_all, east_all = self._horizontal_vector_derivatives()
            north = np.asarray(north_all[:, time_index], dtype=float)
            east = np.asarray(east_all[:, time_index], dtype=float)
            if coordinate == "NEZ2GEO":
                north, east = self._rotate_nez_vectors_to_geo(
                    north, east, time_index
                )
        else:
            clean = viewer.mask_bad_magnetometer_values(self.data.nez[:, :, :2])
            north = np.asarray(clean[:, time_index, 0], dtype=float)
            east = np.asarray(clean[:, time_index, 1], dtype=float)
            if coordinate == "NEZ2GEO":
                north, east = self._rotate_nez_vectors_to_geo(
                    north, east, time_index
                )

        if derivative:
            units = "nT/min"
        else:
            units = "nT"

        # In geographic east/north coordinates, a 90° clockwise rotation is
        # (east, north) -> (north, -east).
        if rotate_clockwise:
            east, north = north.copy(), -east.copy()
        return east, north, long_label, units

    @staticmethod
    def _quiver_reference_magnitude(east: np.ndarray, north: np.ndarray) -> float:
        magnitudes = np.hypot(east, north)
        positive = magnitudes[np.isfinite(magnitudes) & (magnitudes > 0.0)]
        if not len(positive):
            return 1.0
        return float(np.nanpercentile(positive, 75.0))

    def _create_component_map_figure(
        self,
        values_all_stations: np.ndarray,
        time_index: int,
        station_indices: np.ndarray,
        bounds: tuple[float, float, float, float],
        colorbar_label: str,
        signed_values: bool,
    ) -> Figure:
        """Create a scalar map, a vector map, or a scalar/vector overlay."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")

        scalar_selected = not self._map_selection_is_none(
            self.map_parameter_var.get()
        )
        vector_selected = not self._map_selection_is_none(
            self.map_vector_parameter_var.get()
        )
        if not scalar_selected and not vector_selected:
            raise ValueError("Select a scalar map parameter, a vector map parameter, or both.")

        if scalar_selected:
            figure = viewer.SuperMAGDownloadViewer._create_component_map_figure(
                self,
                values_all_stations,
                time_index,
                station_indices,
                bounds,
                colorbar_label,
                signed_values,
            )
            axis = figure.axes[0]

            # Apply the user's Matplotlib colormap to both the interpolated
            # field and the station-value markers.
            from matplotlib.collections import PathCollection, QuadMesh

            cmap_name = self._selected_map_colormap()
            for artist in axis.collections:
                if isinstance(artist, (QuadMesh, PathCollection)):
                    values = artist.get_array()
                    if values is not None and np.size(values):
                        artist.set_cmap(cmap_name)
                        artist.changed()
        else:
            # A vector-only map must not depend on having three stations for
            # scalar interpolation, so build only the geographic base map.
            if not viewer.HAS_CARTOPY:
                raise RuntimeError(
                    "Cartopy is required for vector maps. Install cartopy in "
                    "the Python environment used to run this program."
                )
            selected = np.asarray(station_indices, dtype=int)
            lats = np.asarray(self.data.glat[selected], dtype=float)
            lons = np.asarray(
                viewer.normalize_longitude(self.data.glon[selected]), dtype=float
            )
            finite_locations = np.isfinite(lats) & np.isfinite(lons)
            if not np.any(finite_locations):
                raise ValueError("No finite station locations are available for the vector map.")
            lats = lats[finite_locations]
            lons = lons[finite_locations]
            codes = np.asarray(self.data.station_codes[selected], dtype=str)[finite_locations]
            center_lon, relative_lons, _span = viewer.choose_longitude_window(lons)
            projection = viewer.ccrs.PlateCarree(central_longitude=center_lon)
            figure = Figure(figsize=(11, 8), dpi=100)
            axis = figure.add_subplot(111, projection=projection)
            axis.add_feature(
                viewer.cfeature.LAND,
                facecolor="#f0f0f0",
                edgecolor="black",
                linewidth=0.5,
                zorder=0,
            )
            axis.add_feature(viewer.cfeature.OCEAN, facecolor="white", zorder=0)
            axis.add_feature(viewer.cfeature.COASTLINE, linewidth=0.8)
            axis.add_feature(viewer.cfeature.BORDERS, linestyle=":", linewidth=0.7)
            axis.add_feature(viewer.cfeature.LAKES, alpha=0.5)
            gridlines = axis.gridlines(
                crs=viewer.ccrs.PlateCarree(),
                draw_labels=True,
                linewidth=0.5,
                alpha=0.5,
                linestyle="--",
            )
            gridlines.top_labels = False
            gridlines.right_labels = False

            rel_min = float(np.nanmin(relative_lons))
            rel_max = float(np.nanmax(relative_lons))
            lat_min = float(np.nanmin(lats))
            lat_max = float(np.nanmax(lats))
            lon_pad = max(3.0, 0.08 * max(rel_max - rel_min, 1.0) + 2.0)
            lat_pad = max(2.5, 0.08 * max(lat_max - lat_min, 1.0) + 1.5)
            axis.set_extent(
                [
                    max(-180.0, rel_min - lon_pad),
                    min(180.0, rel_max + lon_pad),
                    max(-90.0, lat_min - lat_pad),
                    min(90.0, lat_max + lat_pad),
                ],
                crs=projection,
            )
            axis.scatter(
                lons,
                lats,
                s=34,
                facecolors="white",
                edgecolors="black",
                linewidths=0.65,
                transform=viewer.ccrs.PlateCarree(),
                zorder=3,
            )
            for lon, lat, code in zip(lons, lats, codes):
                axis.text(
                    lon,
                    lat,
                    str(code),
                    fontsize=7,
                    ha="left",
                    va="bottom",
                    transform=viewer.ccrs.PlateCarree(),
                    zorder=4,
                )
            figure.subplots_adjust(left=0.06, right=0.96, top=0.91, bottom=0.08)

        vector_count = 0
        if vector_selected:
            selected = np.asarray(station_indices, dtype=int)
            east_all, north_all, vector_label, vector_units = (
                self._vector_components_for_map(time_index)
            )
            east = np.asarray(east_all[selected], dtype=float)
            north = np.asarray(north_all[selected], dtype=float)
            lats = np.asarray(self.data.glat[selected], dtype=float)
            lons = np.asarray(viewer.normalize_longitude(self.data.glon[selected]), dtype=float)
            finite_vectors = (
                np.isfinite(lats)
                & np.isfinite(lons)
                & np.isfinite(east)
                & np.isfinite(north)
                & ((np.abs(east) > 0.0) | (np.abs(north) > 0.0))
            )
            vector_count = int(np.count_nonzero(finite_vectors))
            if vector_count == 0:
                raise ValueError(
                    f"No finite, non-zero vectors are available for {self.map_vector_parameter_var.get()}."
                )

            vector_scale = self._selected_vector_scale()
            arrow_size = self._selected_vector_arrow_size()
            east_to_plot = east[finite_vectors]
            north_to_plot = north[finite_vectors]
            reference = (
                vector_scale
                if vector_scale is not None
                else self._quiver_reference_magnitude(east_to_plot, north_to_plot)
            )
            # Normalize explicitly instead of asking Quiver/GeoAxes to
            # interpret magnetic data units as a physical scale.  A
            # normalized magnitude of 1 is always the displayed reference
            # magnitude, while Arrow size controls its physical length.
            reference_arrow_inches = 0.8 * arrow_size
            east_to_plot = east_to_plot / reference
            north_to_plot = north_to_plot / reference
            quiver_options: dict[str, Any] = {
                "scale": 1.0 / reference_arrow_inches,
                "scale_units": "inches",
                "units": "inches",
                "width": 0.025 * arrow_size,
                "minlength": 0,
            }
            quiver = axis.quiver(
                lons[finite_vectors],
                lats[finite_vectors],
                east_to_plot,
                north_to_plot,
                transform=viewer.ccrs.PlateCarree(),
                color="black",
                alpha=0.92,
                pivot="tail",
                zorder=7,
                **quiver_options,
            )
            axis.quiverkey(
                quiver,
                X=0.78,
                Y=0.035,
                U=1.0,
                label=f"{reference:.3g} {vector_units}",
                labelpos="E",
                coordinates="axes",
                color="black",
            )

        sample_time = self.data.times[time_index]
        scalar_count = int(
            np.count_nonzero(
                np.isfinite(
                    np.asarray(values_all_stations, dtype=float)[
                        np.asarray(station_indices, dtype=int), time_index
                    ]
                )
            )
        ) if scalar_selected else 0
        count_text = []
        if scalar_selected:
            count_text.append(f"{scalar_count} scalar stations")
        if vector_selected:
            count_text.append(f"{vector_count} vectors")
        axis.set_title(
            f"{self._map_layer_description()} at "
            f"{sample_time.strftime(viewer.MANUAL_TIME_FORMAT)} UTC "
            f"({', '.join(count_text)})"
        )
        return figure

    def _display_component_map(self, figure: Figure, default_name: str) -> None:
        """Use the combined layer description in the inherited map window."""
        original = self.map_parameter_var.get()
        try:
            self.map_parameter_var.set(self._map_layer_description())
            viewer.SuperMAGDownloadViewer._display_component_map(
                self, figure, default_name
            )
        finally:
            self.map_parameter_var.set(original)

    def _map_parameter_data(self) -> tuple[np.ndarray, str, str, bool]:
        selection = self.map_parameter_var.get().strip()
        if selection == "Pi3/Ps6":
            return (
                self._pi3_ps6_map_data(),
                "Pi3/Ps6 horizontal amplitude (nT; periods >150 s)",
                "Pi3_Ps6",
                False,
            )
        if selection == "Total ULF":
            return (
                self._total_ulf_map_data(),
                "Horizontal bandpass power over 5–600 s (nT²)",
                "Total_ULF",
                False,
            )
        return viewer.SuperMAGDownloadViewer._map_parameter_data(self)

    def _total_ulf_map_data(self) -> np.ndarray:
        """Return running 5–600 s horizontal bandpass power for every station/sample."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        if self._total_ulf_map_cache is not None:
            return self._total_ulf_map_cache
        self._require_scipy()
        times = self._time_array_ns(self.data.times)
        seconds = (
            (times - times[0]).astype("timedelta64[ns]").astype(np.int64) / 1.0e9
        )
        differences = np.diff(seconds)
        differences = differences[np.isfinite(differences) & (differences > 0)]
        if not len(differences):
            raise ValueError("Could not determine the magnetic-data cadence.")
        cadence = float(np.median(differences))
        source = viewer.mask_bad_magnetometer_values(self.data.nez[:, :, :2])
        output = np.full(source.shape[:2], np.nan, dtype=float)
        x = np.arange(len(times), dtype=float)
        for station in range(source.shape[0]):
            regular = np.empty((len(times), 2), dtype=float)
            if any(np.count_nonzero(np.isfinite(source[station, :, c])) < 8 for c in range(2)):
                continue
            for component in range(2):
                finite = np.isfinite(source[station, :, component])
                regular[:, component] = np.interp(
                    x, x[finite], source[station, finite, component]
                )
            try:
                filtered, _, _ = self._ulf_bandpass_components(
                    regular, cadence, *self.TOTAL_ULF_PERIOD_RANGE
                )
            except ValueError:
                continue
            instantaneous = np.sum(filtered ** 2, axis=1)
            output[station] = self._rolling_mean(
                instantaneous, max(3, int(round(10.0 / cadence)))
            )
        if not np.any(np.isfinite(output)):
            raise ValueError("No station produced finite Total ULF power.")
        self._total_ulf_map_cache = output
        return output

    def _map_plot_cadence_seconds(self) -> Optional[float]:
        text = self.map_cadence_var.get().strip()
        if not text:
            return None
        try:
            cadence = float(text)
        except ValueError as exc:
            raise ValueError("Plot cadence must be a positive number of seconds.") from exc
        if not np.isfinite(cadence) or cadence <= 0:
            raise ValueError("Plot cadence must be a positive number of seconds.")
        return cadence

    def halt_map_generation(self) -> None:
        """Request a safe stop before the next consecutive map is created."""
        self._map_generation_halted = True
        try:
            self.map_status_var.set(
                "Halting map generation after the current map operation…"
            )
        except Exception:
            pass

    def _set_map_generation_active(self, active: bool) -> None:
        """Update the Create/Halt button states for a map sequence."""
        if self._create_plots_button is not None:
            self._create_plots_button.configure(
                state="disabled" if active else "normal"
            )
        if self._halt_map_button is not None:
            self._halt_map_button.configure(
                state="normal" if active else "disabled"
            )

    def apply_map_time_entries(self, _event=None) -> bool:
        """Validate both the map interval and optional output cadence."""
        try:
            start, end = self._parse_map_time_entries()
            cadence = self._map_plot_cadence_seconds()
        except ValueError as exc:
            viewer.messagebox.showerror("Map time range", str(exc))
            return False
        cadence_text = (
            "every loaded sample" if cadence is None else f"every {cadence:g} s"
        )
        self.map_status_var.set(
            f"Map interval: {start.strftime(viewer.MANUAL_TIME_FORMAT)} → "
            f"{end.strftime(viewer.MANUAL_TIME_FORMAT)} UTC; {cadence_text}"
        )
        return True

    def create_map_output(self) -> None:
        """Create scalar maps, vector maps, or scalar/vector overlays."""
        if self.data is None:
            viewer.messagebox.showinfo("Map", "Download or open a data file first.")
            return
        try:
            scalar_selected = not self._map_selection_is_none(
                self.map_parameter_var.get()
            )
            vector_selected = not self._map_selection_is_none(
                self.map_vector_parameter_var.get()
            )
            if not scalar_selected and not vector_selected:
                raise ValueError(
                    "Select a scalar map parameter, a vector map parameter, or both."
                )

            start, end = self._parse_map_time_entries()
            station_indices, bounds = self._map_region()
            if scalar_selected:
                map_values, colorbar_label, scalar_token, signed_values = (
                    self._map_parameter_data()
                )
                # Validate the selected colormap before a long map sequence begins.
                self._selected_map_colormap()
            else:
                map_values = np.zeros(
                    (len(self.data.station_codes), len(self.data.times)),
                    dtype=float,
                )
                colorbar_label = ""
                scalar_token = ""
                signed_values = False
            token = self._map_output_token_for_layers(scalar_token)
            cadence = self._map_plot_cadence_seconds()

            if start == end:
                time_indices = [self._nearest_map_time_index(start)]
            elif cadence is None:
                time_indices = [
                    i for i, value in enumerate(self.data.times) if start <= value <= end
                ]
            else:
                requested = []
                value = start
                from datetime import timedelta
                while value <= end:
                    requested.append(value)
                    value += timedelta(seconds=cadence)
                time_indices = []
                for value in requested:
                    index = self._nearest_map_time_index(value)
                    if not time_indices or index != time_indices[-1]:
                        time_indices.append(index)

            if not time_indices:
                raise ValueError("No data samples fall inside the entered map time range.")

            if start == end:
                index = time_indices[0]
                figure = self._create_component_map_figure(
                    map_values,
                    index,
                    station_indices,
                    bounds,
                    colorbar_label,
                    signed_values,
                )
                self._display_component_map(
                    figure, self._map_filename(token, index)
                )
                actual = self.data.times[index]
                self.map_status_var.set(
                    f"Displayed {self._map_layer_description()} at the nearest sample: "
                    f"{actual.strftime(viewer.MANUAL_TIME_FORMAT)} UTC"
                )
                return

            output_directory = self._map_output_directory()
            output_directory.mkdir(parents=True, exist_ok=True)
            self._map_generation_halted = False
            saved_count = 0
            self._set_map_generation_active(True)
            try:
                for number, index in enumerate(time_indices, 1):
                    # Process Tk button events so Halt remains responsive while
                    # this otherwise synchronous sequence is running.
                    self.root.update()
                    if self._map_generation_halted:
                        break
                    self.map_status_var.set(
                        f"Saving map {number}/{len(time_indices)}…"
                    )
                    self.root.update()
                    if self._map_generation_halted:
                        break
                    figure = self._create_component_map_figure(
                        map_values,
                        index,
                        station_indices,
                        bounds,
                        colorbar_label,
                        signed_values,
                    )
                    self.root.update()
                    if self._map_generation_halted:
                        figure.clear()
                        break
                    figure.savefig(
                        output_directory / self._map_filename(token, index),
                        dpi=300,
                        bbox_inches="tight",
                    )
                    figure.clear()
                    saved_count += 1
            finally:
                self._set_map_generation_active(False)

            if self._map_generation_halted:
                message = (
                    f"Map generation halted; saved {saved_count} of "
                    f"{len(time_indices)} {self._map_layer_description()} maps "
                    f"to {output_directory}"
                )
            else:
                message = (
                    f"Saved {saved_count} {self._map_layer_description()} maps "
                    f"to {output_directory}"
                )
            self.map_status_var.set(message)
            self.status_var.set(message)
        except Exception as exc:
            self.map_status_var.set("Map creation failed")
            viewer.messagebox.showerror("Map", str(exc))

    def _apply_station_selection(
        self, indices: set[int], active_index: Optional[int] = None
    ) -> None:
        if self.data is None:
            self.selected_station_indices.clear()
            self.current_station_index = None
            return
        valid = {
            int(index)
            for index in indices
            if 0 <= int(index) < len(self.data.station_codes)
        }
        self.selected_station_indices = valid

        if active_index is not None and int(active_index) in valid:
            self.current_station_index = int(active_index)
        elif self.current_station_index not in valid:
            self.current_station_index = min(valid) if valid else None

        if not valid:
            self.station_status_var.set("No stations selected")
        else:
            codes = [str(self.data.station_codes[index]) for index in sorted(valid)]
            preview = ", ".join(codes[:5])
            if len(codes) > 5:
                preview += f", … (+{len(codes) - 5})"
            active_code = (
                str(self.data.station_codes[self.current_station_index])
                if self.current_station_index is not None
                else "none"
            )
            self.station_status_var.set(
                f"Selected {len(valid)} station(s): {preview}; active plot: {active_code}"
            )

        self._sync_station_lists(self.current_station_index)
        self.highlight_station_on_map()
        if self.plot_mode_var.get() == "single":
            if self.current_station_index is None:
                self._draw_empty_single_plot()
            else:
                self.plot_selected_station()

    def select_station_index(self, index: int) -> None:
        """Compatibility selection: replace the set with one active station."""
        self._apply_station_selection({int(index)}, active_index=int(index))

    def _sync_station_lists(self, station_index: Optional[int] = None) -> None:
        self._syncing_selection = True
        try:
            self.lat_listbox.selection_clear(0, viewer.tk.END)
            self.lon_listbox.selection_clear(0, viewer.tk.END)
            for position, data_index in enumerate(self.lat_order):
                if int(data_index) in self.selected_station_indices:
                    self.lat_listbox.selection_set(position)
            for position, data_index in enumerate(self.lon_order):
                if int(data_index) in self.selected_station_indices:
                    self.lon_listbox.selection_set(position)

            if station_index is not None:
                lat_positions = np.flatnonzero(self.lat_order == station_index)
                lon_positions = np.flatnonzero(self.lon_order == station_index)
                if len(lat_positions):
                    self.lat_listbox.see(int(lat_positions[0]))
                if len(lon_positions):
                    self.lon_listbox.see(int(lon_positions[0]))
        finally:
            self._syncing_selection = False

    def _selection_from_listbox(self, listbox, order: np.ndarray) -> None:
        positions = [int(value) for value in listbox.curselection()]
        indices = {int(order[position]) for position in positions if position < len(order)}
        active_index: Optional[int] = None
        if positions:
            active_position = int(listbox.index(viewer.tk.ACTIVE))
            if active_position in positions and active_position < len(order):
                active_index = int(order[active_position])
            else:
                active_index = int(order[positions[-1]])
        self._apply_station_selection(indices, active_index=active_index)

    def on_latitude_list_select(self, _event=None) -> None:
        if not self._syncing_selection:
            self._selection_from_listbox(self.lat_listbox, self.lat_order)

    def on_longitude_list_select(self, _event=None) -> None:
        if not self._syncing_selection:
            self._selection_from_listbox(self.lon_listbox, self.lon_order)

    def on_map_pick(self, event) -> None:
        if self.map_scatter is None or event.artist is not self.map_scatter or not len(event.ind):
            return
        local_index = int(event.ind[0])
        if local_index >= len(self.map_station_indices):
            return
        station_index = int(self.map_station_indices[local_index])
        updated = set(self.selected_station_indices)
        if station_index in updated:
            updated.remove(station_index)
            active = self.current_station_index
            if active == station_index:
                active = min(updated) if updated else None
        else:
            updated.add(station_index)
            active = station_index
        self._apply_station_selection(updated, active_index=active)

    def add_selected_station_to_manual_stack(self) -> None:
        """Add every selected station to the manual stack as a separate panel."""
        if self.data is None or not self.selected_station_indices:
            viewer.messagebox.showinfo(
                "Manual stack", "Select one or more stations after loading data."
            )
            return

        time_mask = self._selected_time_mask()
        if not np.any(time_mask):
            viewer.messagebox.showinfo(
                "Manual stack", "No samples fall inside the selected time range."
            )
            return

        selected = sorted(
            int(index)
            for index in self.selected_station_indices
            if 0 <= int(index) < len(self.data.station_codes)
        )
        if not selected:
            viewer.messagebox.showinfo(
                "Manual stack", "Select one or more valid stations."
            )
            return

        existing_station_indices = {
            int(panel["station_index"])
            for panel in self.manual_stack_panels
            if panel.get("station_index") is not None
        }
        newly_selected = [
            station_index
            for station_index in selected
            if station_index not in existing_station_indices
        ]
        if not newly_selected:
            self.manual_stack_status_var.set(
                "Manual stack unchanged: all selected stations are already plotted."
            )
            if self.manual_stack_window is not None and self.manual_stack_window.winfo_exists():
                self.manual_stack_window.deiconify()
                self.manual_stack_window.lift()
            return

        if not self.manual_stack_panels:
            self._sync_manual_time_range_to_main()
        for station_index in newly_selected:
            self.manual_stack_panels.append(
                {
                    "station_index": station_index,
                    "station": str(self.data.station_codes[station_index]),
                    "glat": float(self.data.glat[station_index]),
                    "glon": float(
                        viewer.normalize_longitude(self.data.glon[station_index])
                    ),
                    "selected_points": [],
                    "next_point_color_index": 0,
                    "ymin": None,
                    "ymax": None,
                }
            )

        self._update_manual_stack_status()
        self.show_manual_stackplot()
        self._refresh_manual_point_selection_window()
        self._rebuild_manual_stackplot()

    def highlight_station_on_map(self) -> None:
        if self.map_axes is None or self.map_canvas is None or self.data is None:
            return
        if self.map_highlight is not None:
            try:
                self.map_highlight.remove()
            except (ValueError, AttributeError):
                pass
            self.map_highlight = None

        indices = [
            index
            for index in sorted(self.selected_station_indices)
            if np.isfinite(self.data.glat[index]) and np.isfinite(self.data.glon[index])
        ]
        if not indices:
            self.map_canvas.draw_idle()
            return

        lons = viewer.normalize_longitude(self.data.glon[indices])
        lats = self.data.glat[indices]
        kwargs = dict(
            s=80,
            c="limegreen",
            alpha=0.98,
            edgecolors="black",
            linewidths=1.0,
            marker="o",
            picker=False,
            zorder=20,
        )
        if viewer.HAS_CARTOPY and hasattr(self.map_axes, "projection"):
            kwargs["transform"] = viewer.ccrs.PlateCarree()
            x_values = lons
        else:
            finite_lons = self.data.glon[np.isfinite(self.data.glon)]
            center_lon, _, _ = viewer.choose_longitude_window(finite_lons)
            x_values = viewer.normalize_longitude(lons - center_lon)
        self.map_highlight = self.map_axes.scatter(x_values, lats, **kwargs)
        self.map_canvas.draw_idle()

    def select_all_stations(self) -> None:
        if self.data is None:
            return
        indices = set(range(len(self.data.station_codes)))
        active = self.current_station_index if self.current_station_index in indices else 0
        self._apply_station_selection(indices, active_index=active)

    def select_stations_by_plot_region(self) -> None:
        """Select stations inside the latitude/longitude plot-region entries."""
        if self.data is None:
            viewer.messagebox.showinfo(
                "Station selection", "Open or download a magnetic data file first."
            )
            return
        try:
            lat_min, lat_max = sorted(
                (float(self.stack_lat_min_var.get()), float(self.stack_lat_max_var.get()))
            )
            lon_west = float(viewer.normalize_longitude(float(self.stack_lon_west_var.get())))
            lon_east = float(viewer.normalize_longitude(float(self.stack_lon_east_var.get())))
        except ValueError:
            viewer.messagebox.showerror(
                "Station selection", "Latitude and longitude ranges must be numeric."
            )
            return

        lats = np.asarray(self.data.glat, dtype=float)
        lons = np.asarray(viewer.normalize_longitude(self.data.glon), dtype=float)
        mask = np.isfinite(lats) & np.isfinite(lons)
        mask &= (lats >= lat_min) & (lats <= lat_max)
        if lon_west <= lon_east:
            mask &= (lons >= lon_west) & (lons <= lon_east)
        else:
            mask &= (lons >= lon_west) | (lons <= lon_east)
        indices = set(int(index) for index in np.flatnonzero(mask))
        self._apply_station_selection(
            indices, active_index=min(indices) if indices else None
        )
        self.pi2_status_var.set(
            f"Selected {len(indices)} station(s) in latitude {lat_min:g}–{lat_max:g}°, "
            f"longitude {lon_west:g}–{lon_east:g}°."
        )

    def clear_station_selection(self) -> None:
        self._apply_station_selection(set(), active_index=None)

    def stop_pulsation_processing(self) -> None:
        """Request cooperative cancellation of the active pulsation calculation."""
        self._pulsation_processing_stopped = True
        self.pi2_status_var.set("Stopping pulsation analysis…")

    def _begin_pulsation_processing(self) -> None:
        self._pulsation_processing_stopped = False

    def _pulsation_processing_cancelled(self) -> bool:
        # Process button events between station calculations so Stop remains responsive.
        self.root.update()
        return bool(self._pulsation_processing_stopped)

    def _confirm_small_region_map_analysis(
        self,
        analysis_name: str,
        station_indices: list[int],
    ) -> bool:
        """Confirm map creation for fewer than five tightly grouped stations."""
        if self.data is None or not (1 <= len(station_indices) < 5):
            return True

        finite_indices = [
            int(index)
            for index in station_indices
            if np.isfinite(self.data.glat[int(index)])
            and np.isfinite(self.data.glon[int(index)])
        ]
        if not finite_indices:
            return True

        latitudes = np.asarray(self.data.glat[finite_indices], dtype=float)
        longitudes = np.asarray(
            viewer.normalize_longitude(self.data.glon[finite_indices]), dtype=float
        )
        _, relative_longitudes, _ = viewer.choose_longitude_window(longitudes)
        latitude_span = float(np.ptp(latitudes)) if len(latitudes) > 1 else 0.0
        longitude_span = (
            float(np.ptp(relative_longitudes)) if len(relative_longitudes) > 1 else 0.0
        )

        # A tightly grouped selection can make Cartopy spend extra time
        # resolving a very small map extent.  Warn only for 1--4 stations.
        small_region = latitude_span <= 12.0 and longitude_span <= 20.0
        if not small_region:
            return True

        codes = [str(self.data.station_codes[index]) for index in finite_indices]
        result = {"continue": False}
        dialog = viewer.tk.Toplevel(self.root)
        dialog.title(f"{analysis_name}: small map region")
        dialog_parent = self._dialog_parent() or self.root
        dialog.transient(dialog_parent)
        dialog.resizable(False, False)
        dialog.lift()
        try:
            dialog.attributes("-topmost", True)
            dialog.after_idle(lambda: dialog.attributes("-topmost", False))
        except viewer.tk.TclError:
            pass

        body = viewer.ttk.Frame(dialog, padding=14)
        body.pack(fill=viewer.tk.BOTH, expand=True)
        viewer.ttk.Label(
            body,
            text=(
                f"Only {len(finite_indices)} station(s) are selected in a small "
                f"geographic region ({', '.join(codes)}).\n\n"
                "Maps for a few closely spaced stations may take longer to load. "
                "Continue with the analysis?"
            ),
            wraplength=520,
            justify=viewer.tk.LEFT,
        ).pack(fill=viewer.tk.X)

        buttons = viewer.ttk.Frame(body)
        buttons.pack(fill=viewer.tk.X, pady=(14, 0))

        def finish(continue_analysis: bool) -> None:
            result["continue"] = bool(continue_analysis)
            try:
                dialog.grab_release()
            except viewer.tk.TclError:
                pass
            dialog.destroy()

        viewer.ttk.Button(
            buttons, text="Cancel", command=lambda: finish(False)
        ).pack(side=viewer.tk.RIGHT)
        continue_button = viewer.ttk.Button(
            buttons, text="Continue", command=lambda: finish(True)
        )
        continue_button.pack(side=viewer.tk.RIGHT, padx=(0, 6))
        dialog.protocol("WM_DELETE_WINDOW", lambda: finish(False))
        dialog.bind("<Escape>", lambda _event: finish(False))
        dialog.bind("<Return>", lambda _event: finish(True))
        dialog.grab_set()
        continue_button.focus_set()
        self.root.wait_window(dialog)
        return bool(result["continue"])

    # ------------------------------------------------------------------
    # Pi2 time controls and onset in the existing single-site plot
    # ------------------------------------------------------------------

    @staticmethod
    def _format_gui_time(value: datetime) -> str:
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.replace(microsecond=0).strftime(viewer.MANUAL_TIME_FORMAT)

    def use_plot_range_as_pi2(self) -> None:
        if self.time_start is None or self.time_end is None:
            viewer.messagebox.showinfo("Pi2 interval", "Load data and choose a plot range first.")
            return
        self.pi2_start_var.set(self._format_gui_time(self.time_start))
        self.pi2_end_var.set(self._format_gui_time(self.time_end))

    def use_plot_range_as_quiet(self) -> None:
        if self.time_start is None or self.time_end is None:
            viewer.messagebox.showinfo("Quiet interval", "Load data and choose a plot range first.")
            return
        self.quiet_start_var.set(self._format_gui_time(self.time_start))
        self.quiet_end_var.set(self._format_gui_time(self.time_end))

    @staticmethod
    def _parse_required_time(text: str, label: str) -> datetime:
        try:
            return datetime.strptime(text.strip(), viewer.MANUAL_TIME_FORMAT)
        except ValueError as exc:
            raise ValueError(
                f"{label} must use YYYY-MM-DD HH:mm:SS UTC."
            ) from exc

    def _parse_optional_onset(self, strict: bool = True) -> Optional[datetime]:
        text = self.pi2_onset_var.get().strip()
        if not text:
            return None
        try:
            return datetime.strptime(text, viewer.MANUAL_TIME_FORMAT)
        except ValueError:
            if strict:
                raise ValueError("Optional onset must use YYYY-MM-DD HH:mm:SS UTC.")
            return None

    def plot_selected_station(self) -> None:
        super().plot_selected_station()
        if self.single_plot_ax is None or self.single_canvas is None:
            return
        # Give the title and legend separate, fixed rows.  Axis-relative title
        # placement allowed them to collide when the embedded main-window plot
        # was short, so the title now belongs to the figure itself.
        title_text = self.single_plot_ax.get_title()
        self.single_plot_ax.set_title("")
        if self.single_figure is not None and title_text:
            self.single_figure.suptitle(title_text, y=0.975)
        legend = self.single_plot_ax.get_legend()
        if legend is not None:
            legend.set_bbox_to_anchor((0.5, 1.035))
        if self.single_figure is not None:
            self.single_figure.subplots_adjust(
                left=0.08, right=0.90, top=0.74, bottom=0.18
            )
        cursor_axes = (
            self._time_series_axes(self.single_figure)
            if self.single_figure is not None else [self.single_plot_ax]
        )
        self._attach_time_value_cursor(self.single_canvas, cursor_axes)
        self._align_time_series_ticks(self.single_figure)
        onset = self._parse_optional_onset(strict=False)
        if onset is None:
            return
        self.single_plot_ax.axvline(
            onset,
            color="red",
            linestyle="--",
            linewidth=1.25,
            label="Pi2 onset",
            zorder=12,
        )
        handles = []
        labels = []
        if self.single_figure is not None:
            for axis in self.single_figure.axes:
                axis_handles, axis_labels = axis.get_legend_handles_labels()
                handles.extend(axis_handles)
                labels.extend(axis_labels)
        if handles:
            unique: dict[str, object] = {}
            for handle, label in zip(handles, labels):
                unique[label] = handle
            self.single_plot_ax.legend(
                list(unique.values()), list(unique.keys()), loc="lower center",
                bbox_to_anchor=(0.5, 1.035), ncol=min(5, len(unique)),
                fontsize=self.single_plot_ax.yaxis.label.get_size(),
                frameon=False,
            )
        self.single_canvas.draw_idle()

    def _rebuild_manual_stackplot(self) -> None:
        """Rebuild the inherited manual stack and add synchronized readouts."""
        super()._rebuild_manual_stackplot()
        if self.manual_stack_canvas is not None and self.manual_stack_figure is not None:
            if self._shared_figure_legend(
                self.manual_stack_figure, list(self._manual_stack_axes)
            ):
                self.manual_stack_figure.subplots_adjust(top=0.94)
            self._attach_time_value_cursor(
                self.manual_stack_canvas,
                self._time_series_axes(self.manual_stack_figure),
            )

    def create_selected_plots(self) -> None:
        """Dispatch indices independently; enhance inherited station stacks."""
        mode = self.plot_mode_var.get().strip()
        if mode == "sm_indices":
            self.plot_supermag_indices()
            return
        super().create_selected_plots()


    # ------------------------------------------------------------------
    # Shared pulsation-analysis utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _require_scipy() -> None:
        if scipy_signal is None:
            raise RuntimeError(
                "SciPy is required for pulsation filtering and wavelet analysis. "
                "Install it with: python -m pip install scipy"
            )

    def _plot_interval(self) -> tuple[datetime, datetime]:
        if self.data is None:
            raise ValueError("Open or download a ground-magnetometer data file first.")
        if self.time_start is not None and self.time_end is not None:
            return self.time_start, self.time_end
        times = self._time_array_ns(self.data.times)
        if len(times) < 2:
            raise ValueError("The loaded file has too few time samples.")
        return self._datetime64_to_datetime(times[0]), self._datetime64_to_datetime(times[-1])

    @staticmethod
    def _time_array_ns(values) -> np.ndarray:
        raw = np.asarray(values)
        if np.issubdtype(raw.dtype, np.datetime64):
            return raw.astype("datetime64[ns]")
        converted = []
        for value in raw:
            if isinstance(value, datetime) and value.tzinfo is not None:
                value = value.astimezone(timezone.utc).replace(tzinfo=None)
            converted.append(np.datetime64(value, "ns"))
        return np.asarray(converted, dtype="datetime64[ns]")

    @staticmethod
    def _datetime64_to_datetime(value: np.datetime64) -> datetime:
        nanoseconds = value.astype("datetime64[ns]").astype(np.int64)
        return datetime.utcfromtimestamp(float(nanoseconds) / 1.0e9)

    def _pulsation_coordinate_data(self) -> tuple[np.ndarray, tuple[str, str], str]:
        if self.data is None:
            raise ValueError("Open or download a ground-magnetometer data file first.")
        if self.data.nez is not None:
            return self.data.nez, ("N", "E"), "NEZ"
        if self.data.geo is not None:
            return self.data.geo, ("X", "Y"), "GEO"
        raise ValueError("The loaded file contains neither NEZ nor GEO magnetic components.")

    def _prepare_station_timeseries(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
        include_horizontal_magnitude: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[str, ...], str]:
        self._require_scipy()
        coordinate_data, horizontal_labels, coordinate_name = (
            self._pulsation_coordinate_data()
        )
        all_times = self._time_array_ns(self.data.times)
        start64 = np.datetime64(start.replace(tzinfo=None), "ns")
        end64 = np.datetime64(end.replace(tzinfo=None), "ns")
        mask = (all_times >= start64) & (all_times <= end64)
        if np.count_nonzero(mask) < 16:
            raise ValueError("The selected plot interval contains fewer than 16 samples.")

        station_values = viewer.mask_bad_magnetometer_values(
            coordinate_data[int(station_index), :, :]
        )
        values = np.asarray(station_values[mask, :2], dtype=float)
        times = all_times[mask]

        time_seconds = (
            (times - times[0]).astype("timedelta64[ns]").astype(np.int64) / 1.0e9
        )
        differences = np.diff(time_seconds)
        differences = differences[np.isfinite(differences) & (differences > 0.0)]
        if not len(differences):
            raise ValueError("Could not determine a positive data cadence.")
        cadence = float(np.median(differences))
        if cadence <= 0.0:
            raise ValueError("The data cadence must be positive.")
        if float(np.max(differences)) > 1.5 * cadence:
            raise ValueError(
                "The selected interval contains a timestamp gap larger than "
                "1.5 sampling intervals. Analyze continuous data segments separately."
            )

        regular_seconds = np.arange(0.0, time_seconds[-1] + 0.5 * cadence, cadence)
        regular_horizontal = np.empty((len(regular_seconds), 2), dtype=float)
        for component in range(2):
            series = values[:, component]
            finite = np.isfinite(series)
            if np.count_nonzero(finite) < 8:
                raise ValueError(
                    f"Horizontal component {horizontal_labels[component]} has fewer "
                    "than eight finite samples."
                )
            if not np.all(finite):
                raise ValueError(
                    f"Horizontal component {horizontal_labels[component]} contains "
                    "missing samples. Interpolating across gaps can manufacture "
                    "pulsation power and phase; select a continuous interval."
                )
            regular_horizontal[:, component] = np.interp(
                regular_seconds, time_seconds[finite], series[finite]
            )

        if include_horizontal_magnitude:
            # H is calculated from the interpolated physical horizontal
            # perturbations before filtering.
            horizontal_magnitude = np.hypot(
                regular_horizontal[:, 0], regular_horizontal[:, 1]
            )
            analysis_values = np.column_stack(
                (regular_horizontal, horizontal_magnitude)
            )
            labels: tuple[str, ...] = (
                horizontal_labels[0],
                horizontal_labels[1],
                "H",
            )
        else:
            analysis_values = regular_horizontal
            labels = horizontal_labels

        regular_times = (
            times[0]
            + np.rint(regular_seconds * 1.0e9).astype("timedelta64[ns]")
        )
        return regular_times, analysis_values, cadence, labels, coordinate_name

    def _prepare_station_scalogram_timeseries(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[str, str, str, str], str]:
        """Prepare already-baselined H, N/E, E/Y, and Z component series."""
        self._require_scipy()
        coordinate_data, horizontal_labels, coordinate_name = self._pulsation_coordinate_data()
        all_times = self._time_array_ns(self.data.times)
        start64 = np.datetime64(start.replace(tzinfo=None), "ns")
        end64 = np.datetime64(end.replace(tzinfo=None), "ns")
        mask = (all_times >= start64) & (all_times <= end64)
        if np.count_nonzero(mask) < 16:
            raise ValueError("The selected plot interval contains fewer than 16 samples.")

        station_values = viewer.mask_bad_magnetometer_values(
            coordinate_data[int(station_index), :, :]
        )
        values = np.asarray(station_values[mask, :3], dtype=float)
        times = all_times[mask]
        time_seconds = (
            (times - times[0]).astype("timedelta64[ns]").astype(np.int64) / 1.0e9
        )
        differences = np.diff(time_seconds)
        differences = differences[np.isfinite(differences) & (differences > 0.0)]
        if not len(differences):
            raise ValueError("Could not determine a positive data cadence.")
        cadence = float(np.median(differences))
        if float(np.max(differences)) > 1.5 * cadence:
            raise ValueError(
                "The selected interval contains a timestamp gap larger than "
                "1.5 sampling intervals. Analyze continuous data segments separately."
            )
        regular_seconds = np.arange(0.0, time_seconds[-1] + 0.5 * cadence, cadence)
        regular_components = np.empty((len(regular_seconds), 3), dtype=float)
        component_labels = (horizontal_labels[0], horizontal_labels[1], "Z")
        for component, label in enumerate(component_labels):
            series = values[:, component]
            finite = np.isfinite(series)
            if np.count_nonzero(finite) < 8:
                raise ValueError(f"Component {label} has fewer than eight finite samples.")
            if not np.all(finite):
                raise ValueError(
                    f"Component {label} contains missing samples. Interpolating "
                    "across gaps can manufacture pulsation power and phase; "
                    "select a continuous interval."
                )
            regular_components[:, component] = np.interp(
                regular_seconds, time_seconds[finite], series[finite]
            )

        # Retained for non-scalogram time-series consumers.  H scalograms are
        # formed from the two complex component wavelet coefficients below.
        horizontal_magnitude = np.hypot(
            regular_components[:, 0], regular_components[:, 1]
        )
        analysis_values = np.column_stack(
            (horizontal_magnitude, regular_components)
        )
        regular_times = times[0] + np.rint(
            regular_seconds * 1.0e9
        ).astype("timedelta64[ns]")
        labels = ("H", horizontal_labels[0], horizontal_labels[1], "Z")
        return regular_times, analysis_values, cadence, labels, coordinate_name

    @staticmethod
    def _period_grid(
        cadence_s: float,
        duration_s: float,
        requested_min_s: float = 5.0,
        requested_max_s: float = 600.0,
        count: int = 72,
    ) -> np.ndarray:
        minimum = max(float(requested_min_s), 2.2 * float(cadence_s))
        maximum = min(float(requested_max_s), max(minimum, duration_s / 3.0))
        if maximum <= minimum * 1.02:
            raise ValueError(
                f"The {cadence_s:g} s cadence and selected duration cannot resolve "
                f"the requested {requested_min_s:g}–{requested_max_s:g} s periods."
            )
        return np.geomspace(minimum, maximum, int(max(count, 16)))

    @staticmethod
    def _morlet_power(
        values: np.ndarray,
        cadence_s: float,
        periods_s: np.ndarray,
        omega0: float = 6.0,
    ) -> np.ndarray:
        """Return summed component Morlet power for regular data.

        Scale-to-period conversion follows Torrence and Compo (1998).
        """
        values = np.asarray(values, dtype=float)
        periods_s = np.asarray(periods_s, dtype=float)
        number_samples = values.shape[0]
        total_power = np.zeros((len(periods_s), number_samples), dtype=float)
        for row, period in enumerate(periods_s):
            fourier_factor = 4.0 * np.pi / (
                omega0 + np.sqrt(2.0 + omega0**2)
            )
            scale_samples = max(period / (fourier_factor * cadence_s), 1.0)
            half_width = int(max(8, np.ceil(5.0 * scale_samples)))
            sample_offset = np.arange(-half_width, half_width + 1, dtype=float)
            wavelet = (
                np.pi ** (-0.25)
                * np.exp(1j * omega0 * sample_offset / scale_samples)
                * np.exp(-0.5 * (sample_offset / scale_samples) ** 2)
                / np.sqrt(scale_samples)
            )
            for component in range(values.shape[1]):
                coefficients = scipy_signal.fftconvolve(
                    values[:, component], np.conjugate(wavelet[::-1]), mode="same"
                )
                total_power[row] += np.abs(coefficients) ** 2
        return total_power

    @staticmethod
    def _morlet_coefficients(
        values: np.ndarray,
        cadence_s: float,
        periods_s: np.ndarray,
        omega0: float = 6.0,
    ) -> np.ndarray:
        """Return Morlet coefficients using the Torrence–Compo Fourier factor."""
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        coefficients = np.empty(
            (len(periods_s), values.shape[0], values.shape[1]), dtype=complex
        )
        for row, period in enumerate(np.asarray(periods_s, dtype=float)):
            fourier_factor = 4.0 * np.pi / (
                omega0 + np.sqrt(2.0 + omega0**2)
            )
            scale = max(period / (fourier_factor * cadence_s), 1.0)
            half_width = int(max(8, np.ceil(5.0 * scale)))
            offset = np.arange(-half_width, half_width + 1, dtype=float)
            wavelet = (
                np.pi ** (-0.25)
                * np.exp(1j * omega0 * offset / scale)
                * np.exp(-0.5 * (offset / scale) ** 2)
                / np.sqrt(scale)
            )
            for component in range(values.shape[1]):
                coefficients[row, :, component] = scipy_signal.fftconvolve(
                    values[:, component], np.conjugate(wavelet[::-1]), mode="same"
                )
        return coefficients

    @classmethod
    def _horizontal_wavelet_power(
        cls, horizontal_values: np.ndarray, cadence_s: float, periods_s: np.ndarray
    ) -> np.ndarray:
        """Return total horizontal power |W_N|² + |W_E|²."""
        coefficients = cls._morlet_coefficients(
            np.asarray(horizontal_values)[:, :2], cadence_s, periods_s
        )
        return (
            np.abs(coefficients[:, :, 0]) ** 2
            + np.abs(coefficients[:, :, 1]) ** 2
        )

    @staticmethod
    def _red_noise_significance(
        source_values: np.ndarray,
        cadence_s: float,
        periods_s: np.ndarray,
    ) -> np.ndarray:
        """Approximate Torrence–Compo 95% AR(1) red-noise power threshold."""
        values = np.asarray(source_values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        threshold = np.zeros(len(periods_s), dtype=float)
        quantile = float(scipy_chi2.ppf(0.95, 2) / 2.0) if scipy_chi2 else 2.9957
        for component in range(values.shape[1]):
            series = values[:, component] - np.mean(values[:, component])
            variance = float(np.var(series))
            if len(series) > 2 and variance > 0:
                alpha = float(np.corrcoef(series[:-1], series[1:])[0, 1])
                alpha = float(np.clip(np.nan_to_num(alpha), -0.99, 0.99))
            else:
                alpha = 0.0
            frequency = cadence_s / np.asarray(periods_s, dtype=float)
            background = variance * (1.0 - alpha ** 2) / (
                1.0 + alpha ** 2 - 2.0 * alpha * np.cos(2.0 * np.pi * frequency)
            )
            threshold += background * quantile
        return threshold

    def _draw_scalogram(
        self,
        axis,
        times: np.ndarray,
        periods: np.ndarray,
        power: np.ndarray,
        source_values: np.ndarray,
        cadence: float,
        *,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ):
        """Draw power, 95% red-noise contour, and cone of influence."""
        reference = np.maximum(
            np.nanmedian(power, axis=1, keepdims=True), np.finfo(float).tiny
        )
        display_power = 10.0 * np.log10(
            np.maximum(power, np.finfo(float).tiny) / reference
        )
        finite = display_power[np.isfinite(display_power)]
        automatic_min = float(np.nanpercentile(finite, 5.0))
        automatic_max = float(np.nanpercentile(finite, 99.0))
        mesh = axis.pcolormesh(
            times,
            periods,
            display_power,
            shading="auto",
            cmap="turbo",
            vmin=automatic_min if vmin is None else vmin,
            vmax=automatic_max if vmax is None else vmax,
            rasterized=True,
        )
        threshold = self._red_noise_significance(source_values, cadence, periods)
        ratio = power / np.maximum(threshold[:, None], np.finfo(float).tiny)
        if np.nanmin(ratio) <= 1.0 <= np.nanmax(ratio):
            axis.contour(
                times, periods, ratio, levels=[1.0], colors="black",
                linewidths=0.8, linestyles="solid"
            )
        distance = np.minimum(
            np.arange(len(times)), np.arange(len(times))[::-1]
        ) * float(cadence)
        omega0 = 6.0
        fourier_factor = 4.0 * np.pi / (
            omega0 + np.sqrt(2.0 + omega0**2)
        )
        coi = np.maximum(
            float(cadence),
            (fourier_factor / np.sqrt(2.0)) * distance,
        )
        coi = np.clip(coi, float(periods[0]), float(periods[-1]))
        axis.plot(times, coi, color="white", linewidth=1.2)
        axis.fill_between(
            times, coi, float(np.max(periods)), facecolor="none", alpha=0.35,
            hatch="///", edgecolor="white", linewidth=0.0
        )
        for boundary in (40.0, 150.0):
            if periods[0] <= boundary <= periods[-1]:
                axis.axhline(
                    boundary, color="white", linestyle="--", linewidth=0.8
                )
                axis.text(
                    0.995, boundary, f"{boundary:g} s",
                    transform=axis.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=8, color="white",
                )
        return mesh

    def _ask_scalogram_color_limits(
        self, labels: tuple[str, ...], powers: list[np.ndarray]
    ) -> Optional[list[tuple[float, float]]]:
        """Allow per-panel limits, initialized to one common power range."""
        relative_powers = []
        for power in powers:
            reference = np.maximum(
                np.nanmedian(power, axis=1, keepdims=True), np.finfo(float).tiny
            )
            relative_powers.append(
                10.0 * np.log10(
                    np.maximum(power, np.finfo(float).tiny) / reference
                )
            )
        finite = np.concatenate([p[np.isfinite(p)] for p in relative_powers])
        common_min, common_max = float(np.min(finite)), float(np.max(finite))
        if common_min == common_max:
            common_max = common_min + 1.0
        dialog = viewer.tk.Toplevel(self.root)
        dialog.title("Wavelet scalogram color limits")
        dialog.transient(self.root)
        variables = []
        viewer.ttk.Label(
            dialog,
            text="Enter cmin/cmax for each subplot (all begin with identical limits).",
            padding=8,
        ).grid(row=0, column=0, columnspan=5, sticky="w")
        for row, label in enumerate(labels, 1):
            low = viewer.tk.StringVar(value="-20")
            high = viewer.tk.StringVar(value="20")
            variables.append((low, high))
            viewer.ttk.Label(dialog, text=label, padding=4).grid(row=row, column=0)
            viewer.ttk.Label(dialog, text="cmin").grid(row=row, column=1)
            viewer.ttk.Entry(dialog, textvariable=low, width=14).grid(row=row, column=2)
            viewer.ttk.Label(dialog, text="cmax").grid(row=row, column=3)
            viewer.ttk.Entry(dialog, textvariable=high, width=14).grid(row=row, column=4)
        result: list[tuple[float, float]] = []
        accepted = viewer.tk.BooleanVar(value=False)
        def accept() -> None:
            try:
                parsed = [(float(lo.get()), float(hi.get())) for lo, hi in variables]
                if any(not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi for lo, hi in parsed):
                    raise ValueError
            except ValueError:
                viewer.messagebox.showerror(
                    "Color limits", "Each cmin/cmax pair must be finite and cmin < cmax.",
                    parent=dialog
                )
                return
            result.extend(parsed)
            accepted.set(True)
            dialog.destroy()
        buttons = viewer.ttk.Frame(dialog, padding=8)
        buttons.grid(row=len(labels) + 1, column=0, columnspan=5, sticky="e")
        viewer.ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        viewer.ttk.Button(buttons, text="Plot", command=accept).pack(side="right", padx=5)
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()
        self.root.wait_window(dialog)
        return result if accepted.get() else None

    @staticmethod
    def _bandpass_components(
        values: np.ndarray,
        cadence_s: float,
        minimum_period_s: float,
        maximum_period_s: float,
    ) -> np.ndarray:
        sampling_frequency = 1.0 / float(cadence_s)
        nyquist = 0.5 * sampling_frequency
        low_frequency = 1.0 / float(maximum_period_s)
        high_frequency = 1.0 / float(minimum_period_s)
        if high_frequency >= 0.98 * nyquist:
            raise ValueError(
                f"A {cadence_s:g} s cadence cannot resolve the {minimum_period_s:g} s "
                "short-period edge without violating Nyquist."
            )
        if low_frequency <= 0.0 or low_frequency >= high_frequency:
            raise ValueError("Invalid pulsation period band.")
        sos = scipy_signal.butter(
            4,
            [low_frequency, high_frequency],
            btype="bandpass",
            fs=sampling_frequency,
            output="sos",
        )
        try:
            return scipy_signal.sosfiltfilt(sos, values, axis=0)
        except ValueError as exc:
            raise ValueError(
                "The selected interval is too short for stable zero-phase band-pass filtering."
            ) from exc

    @classmethod
    def _ulf_bandpass_components(
        cls,
        values: np.ndarray,
        cadence_s: float,
        minimum_period_s: float,
        maximum_period_s: float,
    ) -> tuple[np.ndarray, float, str]:
        """Filter the resolvable part of a ULF band and describe that band."""
        nyquist_limited_minimum = 2.0 * float(cadence_s) / 0.95
        effective_minimum = max(float(minimum_period_s), nyquist_limited_minimum)
        if effective_minimum >= float(maximum_period_s):
            raise ValueError(
                f"A {cadence_s:g} s cadence cannot resolve any part of the "
                f"{minimum_period_s:g}–{maximum_period_s:g} s ULF band."
            )
        filtered = cls._bandpass_components(
            values, cadence_s, effective_minimum, maximum_period_s
        )
        if effective_minimum > minimum_period_s * 1.01:
            note = (
                f"{effective_minimum:.1f}–{maximum_period_s:g} s "
                f"(cadence-limited from {minimum_period_s:g}–{maximum_period_s:g} s)"
            )
        else:
            note = f"{minimum_period_s:g}–{maximum_period_s:g} s"
        return filtered, effective_minimum, note

    @classmethod
    def _morlet_pc_integrated_powers(
        cls,
        horizontal_values: np.ndarray,
        cadence_s: float,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
        """Return scale-integrated Morlet power for Pc2--Pc5 in nT^2.

        The transform uses the same Morlet omega0=6 implementation as the
        ExploreMag scalograms.  Band integration follows the scale-averaged
        wavelet-power form of Torrence & Compo (1998):

            P(t) = dj / Cdelta * sum_j(|W(t,s_j)|^2 / s_j_samples)

        with logarithmically spaced scales.  This preserves nT^2 units and
        avoids summing raw wavelet coefficients whose magnitude depends on
        scale density.  The shortest usable period is cadence-limited.
        """
        values = np.asarray(horizontal_values, dtype=float)
        if values.ndim != 2 or values.shape[1] < 2:
            raise ValueError("Morlet ULF input must have shape (time, >=2).")
        if len(values) < 32:
            raise ValueError("At least 32 samples are required for Morlet ULF power.")
        cadence = float(cadence_s)
        if not np.isfinite(cadence) or cadence <= 0.0:
            raise ValueError("A positive cadence is required for Morlet ULF power.")

        minimum_period, maximum_period = cls.TOTAL_ULF_PERIOD_RANGE
        effective_minimum = max(float(minimum_period), 2.2 * cadence)
        duration_s = (len(values) - 1) * cadence
        # Preserve the requested upper edge when the record contains at least
        # two cycles.  Shorter records are explicitly cadence/duration limited.
        effective_maximum = min(float(maximum_period), duration_s / 2.0)
        if effective_maximum <= effective_minimum * 1.01:
            raise ValueError(
                f"The available {duration_s:g} s record cannot resolve a useful "
                f"{minimum_period:g}-{maximum_period:g} s Morlet ULF range."
            )

        dj = float(cls.MORLET_SCALE_DJ)
        reference_period = float(minimum_period)
        first_index = int(np.ceil(np.log2(effective_minimum / reference_period) / dj))
        last_index = int(np.floor(np.log2(effective_maximum / reference_period) / dj))
        if last_index < first_index:
            raise ValueError("No logarithmic Morlet scales fall inside the usable ULF range.")
        scale_indices = np.arange(first_index, last_index + 1, dtype=float)
        periods = reference_period * np.power(2.0, scale_indices * dj)

        horizontal_power = cls._horizontal_wavelet_power(values[:, :2], cadence, periods)
        omega0 = 6.0
        fourier_factor = 4.0 * np.pi / (omega0 + np.sqrt(2.0 + omega0**2))
        scale_samples = periods / (fourier_factor * cadence)
        scale_weight = dj / float(cls.MORLET_CDELTA)

        band_powers: dict[str, np.ndarray] = {}
        band_notes: list[str] = []
        for band_number, (name, band_min, band_max) in enumerate(cls.PC_BANDS):
            lower = max(float(band_min), effective_minimum)
            upper = min(float(band_max), effective_maximum)
            if upper <= lower:
                band_powers[name] = np.full(len(values), np.nan, dtype=float)
                band_notes.append(f"{name}: unavailable")
                continue
            if band_number == len(cls.PC_BANDS) - 1:
                band_mask = (periods >= lower) & (periods <= upper)
            else:
                band_mask = (periods >= lower) & (periods < upper)
            if not np.any(band_mask):
                band_powers[name] = np.full(len(values), np.nan, dtype=float)
                band_notes.append(f"{name}: no resolved scale")
                continue
            band_power = scale_weight * np.sum(
                horizontal_power[band_mask]
                / scale_samples[band_mask, None],
                axis=0,
            )
            band_powers[name] = np.asarray(band_power, dtype=float)
            if lower > float(band_min) * 1.01 or upper < float(band_max) * 0.99:
                band_notes.append(f"{name}: {lower:.1f}-{upper:.1f} s")

        stack = np.vstack([band_powers[name] for name, _, _ in cls.PC_BANDS])
        finite_count = np.sum(np.isfinite(stack), axis=0)
        total = np.nansum(stack, axis=0)
        total[finite_count == 0] = np.nan
        note = f"Morlet Pc2-Pc5 ({effective_minimum:.1f}-{effective_maximum:.1f} s resolved)"
        if band_notes:
            note += "; " + "; ".join(band_notes)
        return band_powers, total, note

    @classmethod
    def _separate_pc_butterworth_power(
        cls,
        horizontal_values: np.ndarray,
        cadence_s: float,
    ) -> tuple[np.ndarray, dict[str, str]]:
        """Return the sum of separately filtered Pc2--Pc5 horizontal powers."""
        values = np.asarray(horizontal_values, dtype=float)
        summed = np.zeros(len(values), dtype=float)
        used = np.zeros(len(values), dtype=bool)
        notes: dict[str, str] = {}
        for name, band_min, band_max in cls.PC_BANDS:
            try:
                filtered, _, band_note = cls._ulf_bandpass_components(
                    values[:, :2], cadence_s, band_min, band_max
                )
                summed += np.sum(filtered**2, axis=1)
                used[:] = True
                notes[name] = band_note
            except ValueError as exc:
                notes[name] = f"unavailable: {exc}"
        if not np.any(used):
            raise ValueError("None of the Pc2-Pc5 Butterworth bands is resolvable.")
        averaging_samples = max(3, int(round(10.0 / float(cadence_s))))
        return cls._rolling_mean(summed, averaging_samples), notes

    def _padded_station_ulf_timeseries(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
    ) -> tuple[np.ndarray, np.ndarray, float, tuple[str, str], str, str]:
        """Use one hour of context on each side when continuous data permit it.

        The preferred input therefore adds two hours of context in total.  If a
        gap exists only in that context, progressively shorter padding is tried
        rather than making the requested plotting interval unusable.
        """
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        all_times = self._time_array_ns(self.data.times)
        if len(all_times) < 2:
            raise ValueError("The loaded file contains too few timestamps.")
        available_start = self._datetime64_to_datetime(all_times[0])
        available_end = self._datetime64_to_datetime(all_times[-1])
        preferred = float(self.SUPERMAG_EQUIVALENT_PADDING_SECONDS)
        padding_attempts = (preferred, preferred / 2.0, preferred / 4.0, 0.0)
        errors: list[str] = []
        for padding_seconds in padding_attempts:
            padded_start = max(
                available_start, start - timedelta(seconds=padding_seconds)
            )
            padded_end = min(
                available_end, end + timedelta(seconds=padding_seconds)
            )
            try:
                times, values, cadence, labels, coordinate_name = (
                    self._prepare_station_timeseries(
                        station_index, padded_start, padded_end
                    )
                )
                left_padding = max(0.0, (start - padded_start).total_seconds())
                right_padding = max(0.0, (padded_end - end).total_seconds())
                padding_note = (
                    f"input padding: {left_padding/60.0:.1f} min before and "
                    f"{right_padding/60.0:.1f} min after"
                )
                if padding_seconds < preferred:
                    padding_note += " (reduced because full context was unavailable)"
                return times, values, cadence, labels, coordinate_name, padding_note
            except Exception as exc:
                errors.append(f"{padding_seconds/60.0:.0f}-min padding: {exc}")
        raise ValueError(
            "Could not prepare a continuous ULF interval even without extra padding. "
            + " | ".join(errors[-2:])
        )

    def _station_ulf_products(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
    ) -> dict[str, Any]:
        """Calculate the broadband and SuperMAG-comparison ULF products."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        cache_key = (
            id(self.data), int(station_index),
            start.replace(tzinfo=None), end.replace(tzinfo=None),
        )
        cached = self._ulf_product_cache.get(cache_key)
        if cached is not None:
            return cached

        minimum_period, maximum_period = self.TOTAL_ULF_PERIOD_RANGE
        padded_times, padded_values, cadence, labels, coordinate_name, padding_note = (
            self._padded_station_ulf_timeseries(station_index, start, end)
        )
        start64 = np.datetime64(start.replace(tzinfo=None), "ns")
        end64 = np.datetime64(end.replace(tzinfo=None), "ns")
        trim = (padded_times >= start64) & (padded_times <= end64)
        if np.count_nonzero(trim) < 2:
            raise ValueError(
                "The requested plotting interval contains fewer than two ULF samples."
            )

        # Product 1: the ExploreMag running horizontal broad-band power.
        broad_filtered, _, broad_note = self._ulf_bandpass_components(
            padded_values[:, :2], cadence, minimum_period, maximum_period
        )
        broad_instantaneous = np.sum(broad_filtered**2, axis=1)
        averaging_samples = max(3, int(round(10.0 / cadence)))
        broadband_power = self._rolling_mean(
            broad_instantaneous, averaging_samples
        )

        # Product 2: separately filter each conventional Pc band, square the
        # horizontal components, and sum the four band powers.  A failure here
        # must not suppress the valid broad-band product.
        try:
            butterworth_sum, butterworth_notes = self._separate_pc_butterworth_power(
                padded_values[:, :2], cadence
            )
        except Exception as exc:
            butterworth_sum = np.full(len(padded_times), np.nan, dtype=float)
            butterworth_notes = {"error": str(exc)}

        # Product 3: Morlet-integrated Pc2--Pc5.  Again, keep the broad-band
        # result available when the selected cadence/duration cannot support
        # the requested wavelet comparison.
        try:
            morlet_bands, morlet_total, morlet_note = self._morlet_pc_integrated_powers(
                padded_values[:, :2], cadence
            )
        except Exception as exc:
            morlet_bands = {
                name: np.full(len(padded_times), np.nan, dtype=float)
                for name, _, _ in self.PC_BANDS
            }
            morlet_total = np.full(len(padded_times), np.nan, dtype=float)
            morlet_note = f"Morlet Pc2-Pc5 unavailable: {exc}"

        products: dict[str, Any] = {
            "times": padded_times[trim],
            "cadence": cadence,
            "labels": labels,
            "coordinate_name": coordinate_name,
            "broadband_power": np.asarray(broadband_power[trim], dtype=float),
            "butterworth_pc_sum_power": np.asarray(butterworth_sum[trim], dtype=float),
            "morlet_total_power": np.asarray(morlet_total[trim], dtype=float),
            "morlet_band_power": {
                name: np.asarray(series[trim], dtype=float)
                for name, series in morlet_bands.items()
            },
            "broadband_note": broad_note,
            "morlet_note": morlet_note,
            "butterworth_band_notes": butterworth_notes,
            "padding_note": padding_note,
        }
        self._ulf_product_cache[cache_key] = products
        return products

    @staticmethod
    def _positive_log10(values: np.ndarray) -> np.ndarray:
        """Return log10(power), masking zero/non-finite values."""
        data = np.asarray(values, dtype=float)
        output = np.full(data.shape, np.nan, dtype=float)
        valid = np.isfinite(data) & (data > 0.0)
        output[valid] = np.log10(data[valid])
        return output

    @staticmethod
    def _rolling_mean(values: np.ndarray, samples: int) -> np.ndarray:
        samples = int(max(1, samples))
        if samples == 1:
            return np.asarray(values, dtype=float)
        kernel = np.ones(samples, dtype=float) / float(samples)
        return np.convolve(np.asarray(values, dtype=float), kernel, mode="same")

    @staticmethod
    def _configure_time_axis(axis) -> None:
        locator = mdates.AutoDateLocator(
            minticks=4, maxticks=10,
            interval_multiples=True, tz=timezone.utc,
        )
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M", tz=timezone.utc)
        )

    @classmethod
    def _configure_scalogram_axis(
        cls,
        axis,
        visible_max_s: float = 600.0,
        multiline_labels: bool = False,
    ) -> None:
        """Match the GOES scalogram: logarithmic period, short periods on top."""
        lower = max(2.5, cls.SCALOGRAM_PERIOD_RANGE[0])
        upper = float(visible_max_s)
        axis.set_yscale("log")
        axis.set_ylim(upper, lower)
        preferred = np.asarray([2.5, 5, 10, 20, 40, 60, 100, 150, 300, 600, 750])
        ticks = preferred[(preferred >= lower) & (preferred <= upper)]
        axis.set_yticks(ticks)
        axis.set_yticklabels([f"{tick:g}" for tick in ticks])
        axis.set_ylabel("Period\n(s)")
        axis.grid(False)

    @staticmethod
    def _apply_zero_phase_filter(sos: np.ndarray, values: np.ndarray) -> np.ndarray:
        try:
            return scipy_signal.sosfiltfilt(sos, values, axis=0)
        except ValueError as exc:
            raise ValueError(
                "The selected interval is too short for stable zero-phase filtering."
            ) from exc

    @classmethod
    def _pi_band_components(
        cls,
        values: np.ndarray,
        cadence_s: float,
        minimum_period_s: float,
        maximum_period_s: Optional[float],
    ) -> tuple[np.ndarray, str]:
        """Filter one Pi category and report any cadence-limited period edge."""
        sampling_frequency = 1.0 / float(cadence_s)
        nyquist = 0.5 * sampling_frequency
        if maximum_period_s is None:
            cutoff_frequency = 1.0 / float(minimum_period_s)
            if cutoff_frequency >= 0.98 * nyquist:
                raise ValueError(
                    f"A {cadence_s:g} s cadence cannot resolve periods longer than "
                    f"{minimum_period_s:g} s with a stable low-pass filter."
                )
            sos = scipy_signal.butter(
                4,
                cutoff_frequency,
                btype="lowpass",
                fs=sampling_frequency,
                output="sos",
            )
            return cls._apply_zero_phase_filter(sos, values), f">{minimum_period_s:g} s"

        low_frequency = 1.0 / float(maximum_period_s)
        requested_high = 1.0 / float(minimum_period_s)
        high_frequency = min(requested_high, 0.95 * nyquist)
        if low_frequency <= 0.0 or high_frequency <= low_frequency:
            raise ValueError(
                f"A {cadence_s:g} s cadence cannot resolve the requested "
                f"{minimum_period_s:g}–{maximum_period_s:g} s Pi band."
            )
        effective_minimum = 1.0 / high_frequency
        sos = scipy_signal.butter(
            4,
            [low_frequency, high_frequency],
            btype="bandpass",
            fs=sampling_frequency,
            output="sos",
        )
        note = f"{minimum_period_s:g}–{maximum_period_s:g} s"
        if effective_minimum > minimum_period_s * 1.01:
            note += f"; cadence-resolved edge ≥{effective_minimum:.2f} s"
        return cls._apply_zero_phase_filter(sos, values), note

    def _attach_time_value_cursor(
        self,
        canvas,
        axes,
        scalogram_data: Optional[dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> None:
        """Add synchronized crosshairs and nearest time/value readout."""
        axes = [axis for axis in axes if axis is not None]
        previous = getattr(canvas, "_pulsation_cursor_state", None)
        if previous:
            for key in ("motion_id", "button_id", "leave_id"):
                connection_id = previous.get(key)
                if connection_id is not None:
                    canvas.mpl_disconnect(connection_id)
            for artist_group in (previous.get("lines", {}), previous.get("annotations", {})):
                for artist in artist_group.values():
                    try:
                        artist.remove()
                    except (ValueError, AttributeError):
                        pass
        scalogram_data = scalogram_data or {}
        # Preserve the established datetime limits.  Creating a cursor line at
        # x=0 (1970-01-01 in Matplotlib date coordinates) can trigger autoscaling
        # and make a modern scalogram appear to vanish after the first redraw.
        original_x_limits = {axis: axis.get_xlim() for axis in axes}
        vertical_lines = {}
        for axis in axes:
            left, right = original_x_limits[axis]
            cursor_x = 0.5 * (left + right)
            vertical_lines[axis] = axis.axvline(
                cursor_x,
                color="black",
                linewidth=0.8,
                linestyle="--",
                alpha=0.65,
                visible=False,
                label="_cursor",
                zorder=100,
            )
            axis.set_xlim(left, right)
        annotations = {
            axis: axis.annotate(
                "",
                xy=(0.0, 0.0),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.88),
                visible=False,
                zorder=101,
            )
            for axis in axes
        }

        def hide_cursor(_event=None) -> None:
            changed = False
            for line in vertical_lines.values():
                if line.get_visible():
                    line.set_visible(False)
                    changed = True
            for annotation in annotations.values():
                if annotation.get_visible():
                    annotation.set_visible(False)
                    changed = True
            if changed:
                canvas.draw_idle()

        def on_motion(event) -> None:
            if event.inaxes not in axes or event.xdata is None:
                hide_cursor()
                return
            active_axis = event.inaxes
            for axis, line in vertical_lines.items():
                line.set_xdata([event.xdata, event.xdata])
                line.set_visible(True)
            for axis, annotation in annotations.items():
                annotation.set_visible(axis is active_axis)

            time_text = mdates.num2date(event.xdata).strftime("%H:%M:%S")
            annotation = annotations[active_axis]
            if active_axis in scalogram_data and event.ydata is not None:
                times, periods, power = scalogram_data[active_axis]
                time_numbers = mdates.date2num(np.asarray(times))
                time_index = int(np.argmin(np.abs(time_numbers - event.xdata)))
                period_index = int(np.argmin(np.abs(np.asarray(periods) - event.ydata)))
                value = float(power[period_index, time_index])
                period = float(periods[period_index])
                annotation.xy = (event.xdata, period)
                annotation.set_text(
                    f"{time_text} UTC\nPeriod: {period:.1f} s\nPower: {value:.3g} nT²"
                )
            else:
                readouts = []
                nearest_y = event.ydata if event.ydata is not None else 0.0
                for line in active_axis.get_lines():
                    if line is vertical_lines[active_axis] or line.get_label() == "_cursor":
                        continue
                    x_values = np.asarray(line.get_xdata())
                    y_values = np.asarray(line.get_ydata(), dtype=float)
                    if not len(x_values) or len(x_values) != len(y_values):
                        continue
                    try:
                        x_numbers = mdates.date2num(x_values)
                    except Exception:
                        continue
                    index = int(np.argmin(np.abs(x_numbers - event.xdata)))
                    value = float(y_values[index])
                    if not np.isfinite(value):
                        continue
                    label = line.get_label()
                    if not label or label.startswith("_"):
                        label = "Value"
                    readouts.append(f"{label}: {value:.3g}")
                    nearest_y = value
                annotation.xy = (event.xdata, nearest_y)
                annotation.set_text(time_text + " UTC" + ("\n" + "\n".join(readouts) if readouts else ""))
            canvas.draw_idle()

        # Retain the last readout when the pointer moves to the Save button so
        # the dashed line, time, and values are included in the PNG. Right-click
        # inside the figure to clear the retained marker.
        def on_button_press(event) -> None:
            if getattr(event, "button", None) == 3:
                hide_cursor()

        motion_id = canvas.mpl_connect("motion_notify_event", on_motion)
        button_id = canvas.mpl_connect("button_press_event", on_button_press)
        canvas._pulsation_cursor_state = {
            "motion_id": motion_id,
            "button_id": button_id,
            "lines": vertical_lines,
            "annotations": annotations,
            "callbacks": (on_motion, on_button_press, hide_cursor),
        }

    @staticmethod
    def _time_series_axes(figure: Figure) -> list[Any]:
        """Return axes containing at least one datetime-valued line."""
        output: list[Any] = []
        for axis in figure.axes:
            for line in axis.get_lines():
                values = np.asarray(line.get_xdata())
                if values.size and (
                    np.issubdtype(values.dtype, np.datetime64)
                    or isinstance(values.flat[0], (datetime, np.datetime64))
                ):
                    output.append(axis)
                    break
        return output

    @staticmethod
    def _shared_figure_legend(
        figure: Figure, axes: list[Any], fontsize: Optional[float] = None
    ) -> bool:
        """Replace matching subplot legends with one legend below the title."""
        groups: list[tuple[list[Any], list[str]]] = []
        for axis in axes:
            handles, labels = axis.get_legend_handles_labels()
            visible = [
                (handle, label) for handle, label in zip(handles, labels)
                if label and not label.startswith("_") and handle.get_visible()
            ]
            if visible:
                groups.append(
                    ([item[0] for item in visible], [item[1] for item in visible])
                )
        for legend in list(figure.legends):
            legend.remove()
        if not groups or any(
            labels != groups[0][1] for _handles, labels in groups[1:]
        ):
            return False
        for axis in axes:
            legend = axis.get_legend()
            if legend is not None:
                legend.remove()
        handles, labels = groups[0]
        if fontsize is None:
            fontsize = max(
                float(axis.yaxis.label.get_size()) for axis in axes
            )
        title_text = figure._suptitle.get_text().strip() if figure._suptitle else ""
        legend_y = 0.94 if title_text else 0.995
        figure.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, legend_y),
            ncol=min(5, len(labels)), fontsize=fontsize, frameon=False,
        )
        return True

    @staticmethod
    def _export_time_text(value: np.datetime64 | datetime) -> str:
        if isinstance(value, np.datetime64):
            nanoseconds = value.astype("datetime64[ns]").astype(np.int64)
            value = datetime.utcfromtimestamp(float(nanoseconds) / 1.0e9)
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")

    def _export_pulsation_band_data(
        self,
        analysis_kind: str,
        station_indices: list[int],
        start: datetime,
        end: datetime,
    ) -> None:
        if self.data is None or not station_indices:
            return
        analysis_kind = analysis_kind.strip().lower()
        if analysis_kind not in {"pi", "pc"}:
            raise ValueError("analysis_kind must be 'pi' or 'pc'.")

        token = "Pi" if analysis_kind == "pi" else "Pc"
        default_name = (
            f"{token}_pulsations_"
            f"{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}.csv"
        )
        filename = viewer.filedialog.asksaveasfilename(
            parent=self.root,
            title=f"Export {token} pulsation data",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filename:
            return

        failures = []
        row_count = 0
        with open(filename, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "station",
                    "time_utc",
                    "coordinate_system",
                    "analysis",
                    "band",
                    "period_range_s",
                    "component",
                    "filtered_value_nT",
                ]
            )
            for station_index in station_indices:
                code = str(self.data.station_codes[int(station_index)])
                try:
                    times, values, cadence, labels, coordinate_name = (
                        self._prepare_station_timeseries(
                            station_index,
                            start,
                            end,
                            include_horizontal_magnitude=True,
                        )
                    )
                    bands = self.PI_BANDS if analysis_kind == "pi" else self.PC_BANDS
                    for band_name, minimum_period, maximum_period in bands:
                        if analysis_kind == "pi":
                            filtered, period_text = self._pi_band_components(
                                values,
                                cadence,
                                minimum_period,
                                maximum_period,
                            )
                        else:
                            filtered = self._bandpass_components(
                                values,
                                cadence,
                                minimum_period,
                                maximum_period,
                            )
                            period_text = (
                                f"{minimum_period:g}-{maximum_period:g}"
                            )
                        for sample_index, sample_time in enumerate(times):
                            time_text = self._export_time_text(sample_time)
                            for component_index, label in enumerate(labels):
                                writer.writerow(
                                    [
                                        code,
                                        time_text,
                                        coordinate_name,
                                        token,
                                        band_name,
                                        period_text,
                                        label,
                                        f"{float(filtered[sample_index, component_index]):.10g}",
                                    ]
                                )
                                row_count += 1
                except Exception as exc:
                    failures.append(f"{code}: {exc}")

        message = f"Exported {row_count:,} rows to:\n{filename}"
        if failures:
            message += "\n\nSkipped/partial stations:\n" + "\n".join(failures[:10])
            viewer.messagebox.showwarning(f"{token} export", message)
        else:
            viewer.messagebox.showinfo(f"{token} export", message)

    @staticmethod
    def _coerce_reference_time_series(values: np.ndarray, ntime: int, label: str) -> np.ndarray:
        """Coerce one official-reference variable to a 1-D time series."""
        array = np.asarray(np.ma.filled(values, np.nan), dtype=float)
        array = np.squeeze(array)
        if array.ndim == 1 and array.size == ntime:
            return array
        if array.ndim >= 2:
            matching_axes = [axis for axis, size in enumerate(array.shape) if size == ntime]
            if len(matching_axes) == 1:
                array = np.moveaxis(array, matching_axes[0], 0)
                trailing = int(np.prod(array.shape[1:]))
                if trailing == 1:
                    return array.reshape(ntime)
        raise ValueError(
            f"{label} could not be reduced to one value per timestamp; "
            f"shape={array.shape}, expected time length={ntime}."
        )

    @staticmethod
    def _detect_ipow_log_base(metadata_text: str) -> Optional[float]:
        """Return 10 or e only when a NetCDF attribute states the base."""
        text = str(metadata_text).lower()
        if "log10" in text or "base 10" in text or "base-10" in text:
            return 10.0
        if "natural log" in text or "natural logarithm" in text or "loge" in text:
            return float(np.e)
        return None

    def _read_official_supermag_ulf_file(self, filename: str) -> dict[str, Any]:
        """Read Pc2--Pc5 IPOW from an official SuperMAG ULF NetCDF file.

        SuperMAG distributes the derived ULF product as NetCDF, but files from
        different download epochs can use either one IPOW array with a four-band
        dimension or separate band variables.  This reader accepts both forms.
        It deliberately does not guess the logarithm base when the file metadata
        does not state it; the import dialog asks the user in that case.
        """
        path = Path(filename).expanduser().resolve()
        with viewer.Dataset(str(path), "r") as dataset:
            variables = dataset.variables
            if not variables:
                raise ValueError("The NetCDF file contains no variables.")

            def normalized(name: str) -> str:
                return re.sub(r"[^a-z0-9]+", "", str(name).lower())

            # Time variable: prefer standard names, otherwise a 1-D variable
            # carrying CF-style time units.
            time_name = None
            for candidate in ("time", "tval", "epoch", "datetime", "utc"):
                for name in variables:
                    if normalized(name) == candidate:
                        time_name = name
                        break
                if time_name is not None:
                    break
            if time_name is None:
                for name, variable in variables.items():
                    units = str(getattr(variable, "units", "")).lower()
                    if getattr(variable, "ndim", 0) == 1 and " since " in units:
                        time_name = name
                        break
            if time_name is None:
                raise ValueError(
                    "Could not identify the time variable in the SuperMAG ULF NetCDF file."
                )

            time_variable = variables[time_name]
            try:
                if hasattr(time_variable, "units"):
                    datetimes = viewer.netcdf_time_to_datetimes(time_variable)
                else:
                    raw_time = np.asarray(np.ma.filled(time_variable[:], np.nan))
                    numeric = np.asarray(raw_time, dtype=float).reshape(-1)
                    finite = numeric[np.isfinite(numeric)]
                    if not len(finite) or float(np.nanmedian(np.abs(finite))) < 1.0e8:
                        raise ValueError("numeric timestamps do not look like Unix seconds")
                    datetimes = np.asarray(
                        [viewer.unix_seconds_to_datetime(value) for value in numeric],
                        dtype=object,
                    )
            except Exception as exc:
                raise ValueError(f"Could not decode {time_name!r} as UTC time: {exc}") from exc
            times = np.asarray(datetimes, dtype="datetime64[ns]")
            ntime = len(times)
            if ntime < 2:
                raise ValueError("The official ULF reference contains fewer than two timestamps.")

            band_logs: dict[str, np.ndarray] = {}
            used_variable_names: list[str] = []
            for band_name, _, _ in self.PC_BANDS:
                token = band_name.lower()
                matches = [
                    name for name in variables
                    if token in normalized(name)
                    and ("ipow" in normalized(name) or "integratedpower" in normalized(name))
                ]
                if matches:
                    name = matches[0]
                    band_logs[band_name] = self._coerce_reference_time_series(
                        variables[name][:], ntime, name
                    )
                    used_variable_names.append(name)

            if len(band_logs) != len(self.PC_BANDS):
                grouped_name = next(
                    (
                        name for name in variables
                        if normalized(name) in {"ipow", "integratedpower", "integratedulfpower"}
                    ),
                    None,
                )
                if grouped_name is not None:
                    grouped = np.asarray(
                        np.ma.filled(variables[grouped_name][:], np.nan), dtype=float
                    )
                    grouped = np.squeeze(grouped)
                    if grouped.ndim != 2:
                        raise ValueError(
                            f"{grouped_name} has shape {grouped.shape}; expected a "
                            "time-by-band or band-by-time array after singleton dimensions are removed."
                        )
                    if grouped.shape[0] == ntime and grouped.shape[1] >= 4:
                        time_by_band = grouped
                    elif grouped.shape[1] == ntime and grouped.shape[0] >= 4:
                        time_by_band = grouped.T
                    else:
                        raise ValueError(
                            f"{grouped_name} shape {grouped.shape} does not contain "
                            f"the decoded time length {ntime} and four Pc bands."
                        )
                    band_logs = {
                        band_name: np.asarray(time_by_band[:, column], dtype=float)
                        for column, (band_name, _, _) in enumerate(self.PC_BANDS)
                    }
                    used_variable_names = [grouped_name]

            missing = [name for name, _, _ in self.PC_BANDS if name not in band_logs]
            if missing:
                raise ValueError(
                    "Could not locate official IPOW for " + ", ".join(missing)
                    + ". Available variables: " + ", ".join(variables.keys())
                )

            metadata_parts: list[str] = []
            for attr in dataset.ncattrs():
                try:
                    metadata_parts.append(f"{attr}={dataset.getncattr(attr)}")
                except Exception:
                    pass
            for name in used_variable_names:
                variable = variables[name]
                for attr in variable.ncattrs():
                    try:
                        metadata_parts.append(f"{name}.{attr}={variable.getncattr(attr)}")
                    except Exception:
                        pass
            detected_base = self._detect_ipow_log_base(" | ".join(metadata_parts))

            station_code = ""
            for attr in (
                "station", "station_code", "iaga", "IAGA", "site", "site_code",
                "station_id", "Station", "STATION",
            ):
                if attr in dataset.ncattrs():
                    value = dataset.getncattr(attr)
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", errors="replace")
                    text = str(value).strip()
                    if text:
                        station_code = text.upper()
                        break

        return {
            "path": str(path),
            "times": times,
            "band_log": band_logs,
            "station_code": station_code,
            "detected_log_base": detected_base,
        }

    @staticmethod
    def _convert_official_ipow_reference(
        raw_reference: dict[str, Any], log_base: float
    ) -> dict[str, Any]:
        """Convert official per-band IPOW out of log space, then sum bands."""
        base = float(log_base)
        if not (np.isclose(base, 10.0) or np.isclose(base, np.e)):
            raise ValueError("Official IPOW log base must be e or 10.")
        band_linear: dict[str, np.ndarray] = {}
        for name, log_values in raw_reference["band_log"].items():
            values = np.asarray(log_values, dtype=float)
            if np.isclose(base, 10.0):
                linear = np.power(10.0, values)
            else:
                linear = np.exp(values)
            linear[~np.isfinite(values)] = np.nan
            band_linear[name] = linear
        stack = np.vstack([band_linear[name] for name in ("Pc2", "Pc3", "Pc4", "Pc5")])
        count = np.sum(np.isfinite(stack), axis=0)
        total_linear = np.nansum(stack, axis=0)
        total_linear[count == 0] = np.nan
        reference = dict(raw_reference)
        reference["log_base"] = base
        reference["band_linear"] = band_linear
        reference["total_linear"] = total_linear
        reference["total_log10"] = _GroundAnalysis._positive_log10(total_linear)
        return reference

    def _official_supermag_reference_for_station(
        self, station_code: str
    ) -> Optional[dict[str, Any]]:
        code = str(station_code).strip().upper()
        candidates = [code]
        alias = self.SUPERMAG_ULF_STATION_ALIASES.get(code)
        if alias:
            candidates.append(alias.upper())
        for candidate in candidates:
            reference = self._supermag_ulf_reference.get(candidate)
            if reference is not None:
                return reference
        # Also permit a loaded official code to map back to the ExploreMag code.
        for key, reference in self._supermag_ulf_reference.items():
            if self.SUPERMAG_ULF_STATION_ALIASES.get(str(key).upper(), "").upper() == code:
                return reference
        return None

    @staticmethod
    def _interpolate_reference_to_times(
        reference_times: np.ndarray,
        reference_values: np.ndarray,
        target_times: np.ndarray,
    ) -> np.ndarray:
        """Interpolate an official reference onto target timestamps inside coverage."""
        source_t = np.asarray(reference_times, dtype="datetime64[ns]").astype(np.int64) / 1.0e9
        target_t = np.asarray(target_times, dtype="datetime64[ns]").astype(np.int64) / 1.0e9
        source_y = np.asarray(reference_values, dtype=float)
        finite = np.isfinite(source_t) & np.isfinite(source_y)
        output = np.full(len(target_t), np.nan, dtype=float)
        if np.count_nonzero(finite) < 2:
            return output
        source_t = source_t[finite]
        source_y = source_y[finite]
        order = np.argsort(source_t)
        source_t = source_t[order]
        source_y = source_y[order]
        inside = (target_t >= source_t[0]) & (target_t <= source_t[-1])
        output[inside] = np.interp(target_t[inside], source_t, source_y)
        return output

    def _load_official_supermag_ulf_reference_dialog(
        self,
        parent,
        station_indices: list[int],
    ) -> int:
        """Load one or more official SuperMAG ULF NetCDF files for comparison."""
        if self.data is None:
            return 0
        filenames = viewer.filedialog.askopenfilenames(
            parent=parent,
            title="Select official SuperMAG ULF NetCDF file(s)",
            filetypes=[("NetCDF", "*.nc *.nc4 *.netcdf"), ("All files", "*.*")],
        )
        if not filenames:
            return 0

        loaded_codes = [
            str(self.data.station_codes[int(index)]).strip().upper()
            for index in station_indices
        ]
        imported = 0
        failures: list[str] = []
        for filename in filenames:
            try:
                raw = self._read_official_supermag_ulf_file(filename)
                base = raw.get("detected_log_base")
                if base is None:
                    response = simpledialog.askstring(
                        "Official SuperMAG IPOW log base",
                        "SuperMAG documents IPOW as 'Log (nT²)', but this file does not "
                        "state the logarithm base in its metadata. Enter 'e' for natural "
                        "logarithm or '10' for base-10 logarithm:",
                        initialvalue="e",
                        parent=parent,
                    )
                    if response is None:
                        continue
                    token = response.strip().lower()
                    if token in {"e", "ln", "natural", "loge"}:
                        base = float(np.e)
                    elif token in {"10", "log10", "base10", "base-10"}:
                        base = 10.0
                    else:
                        raise ValueError("Log base must be entered as e or 10.")
                reference = self._convert_official_ipow_reference(raw, float(base))

                file_code = str(reference.get("station_code", "")).strip().upper()
                associated_code = ""
                possible = {file_code}
                if file_code:
                    possible.add(self.SUPERMAG_ULF_STATION_ALIASES.get(file_code, "").upper())
                for code in loaded_codes:
                    alias = self.SUPERMAG_ULF_STATION_ALIASES.get(code, "").upper()
                    if code in possible or alias in possible:
                        associated_code = code
                        break
                if not associated_code:
                    normalized_filename = re.sub(
                        r"[^A-Z0-9]+", "", Path(filename).stem.upper()
                    )
                    for code in loaded_codes:
                        alias = self.SUPERMAG_ULF_STATION_ALIASES.get(code, "").upper()
                        if re.sub(r"[^A-Z0-9]+", "", code) in normalized_filename or (
                            alias and re.sub(r"[^A-Z0-9]+", "", alias) in normalized_filename
                        ):
                            associated_code = code
                            break
                if not associated_code and len(loaded_codes) == 1:
                    associated_code = loaded_codes[0]
                if not associated_code:
                    response = simpledialog.askstring(
                        "Associate SuperMAG ULF reference",
                        "Enter the ExploreMag station code for this file.\n\n"
                        f"File: {Path(filename).name}\n"
                        f"Station reported by file: {file_code or 'not specified'}\n"
                        f"Current plotted stations: {', '.join(loaded_codes)}",
                        initialvalue=file_code,
                        parent=parent,
                    )
                    if response is None or not response.strip():
                        continue
                    associated_code = response.strip().upper()

                reference["associated_station_code"] = associated_code
                self._supermag_ulf_reference[associated_code] = reference
                if file_code:
                    self._supermag_ulf_reference[file_code] = reference
                imported += 1
            except Exception as exc:
                failures.append(f"{Path(filename).name}: {exc}")

        if failures:
            viewer.messagebox.showwarning(
                "Official SuperMAG ULF reference",
                f"Loaded {imported} file(s).\n\nCould not load:\n" + "\n\n".join(failures[:8]),
                parent=parent,
            )
        elif imported:
            viewer.messagebox.showinfo(
                "Official SuperMAG ULF reference",
                f"Loaded {imported} official SuperMAG ULF reference file(s).",
                parent=parent,
            )
        return imported

    def _export_multi_station_ulf_data(
        self,
        station_indices: list[int],
        start: datetime,
        end: datetime,
    ) -> None:
        """Export all local ULF comparison products plus any loaded official reference."""
        if self.data is None or not station_indices:
            return
        default_name = (
            "exploremag_multi_station_ULF_comparison_"
            f"{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}.csv"
        )
        filename = viewer.filedialog.asksaveasfilename(
            parent=self.root,
            title="Export multi-station ULF comparison",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filename:
            return

        failures: list[str] = []
        row_count = 0
        with open(filename, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "station", "time_utc",
                    "broadband_5_600_power_nT2",
                    "butterworth_pc2_pc5_sum_power_nT2",
                    "morlet_pc2_pc5_power_nT2", "morlet_pc2_pc5_log10_nT2",
                    "morlet_pc2_power_nT2", "morlet_pc3_power_nT2",
                    "morlet_pc4_power_nT2", "morlet_pc5_power_nT2",
                    "official_supermag_pc2_pc5_sum_power_nT2",
                    "official_supermag_pc2_pc5_sum_log10_nT2",
                    "official_supermag_pc2_power_nT2", "official_supermag_pc3_power_nT2",
                    "official_supermag_pc4_power_nT2", "official_supermag_pc5_power_nT2",
                    "official_ipow_log_base", "input_padding_note",
                ]
            )
            for station_index in station_indices:
                code = str(self.data.station_codes[int(station_index)])
                try:
                    products = self._station_ulf_products(station_index, start, end)
                    times = np.asarray(products["times"])
                    morlet_total = np.asarray(products["morlet_total_power"], dtype=float)
                    morlet_log10 = self._positive_log10(morlet_total)
                    reference = self._official_supermag_reference_for_station(code)
                    official_total = np.full(len(times), np.nan, dtype=float)
                    official_log10 = np.full(len(times), np.nan, dtype=float)
                    official_bands = {
                        name: np.full(len(times), np.nan, dtype=float)
                        for name, _, _ in self.PC_BANDS
                    }
                    official_base = ""
                    if reference is not None:
                        official_total = self._interpolate_reference_to_times(
                            reference["times"], reference["total_linear"], times
                        )
                        official_log10 = self._positive_log10(official_total)
                        for name, _, _ in self.PC_BANDS:
                            official_bands[name] = self._interpolate_reference_to_times(
                                reference["times"], reference["band_linear"][name], times
                            )
                        official_base = (
                            "10" if np.isclose(float(reference["log_base"]), 10.0) else "e"
                        )

                    for sample in range(len(times)):
                        writer.writerow(
                            [
                                code,
                                self._export_time_text(times[sample]),
                                f"{float(products['broadband_power'][sample]):.10g}",
                                f"{float(products['butterworth_pc_sum_power'][sample]):.10g}",
                                f"{float(morlet_total[sample]):.10g}",
                                f"{float(morlet_log10[sample]):.10g}",
                                f"{float(products['morlet_band_power']['Pc2'][sample]):.10g}",
                                f"{float(products['morlet_band_power']['Pc3'][sample]):.10g}",
                                f"{float(products['morlet_band_power']['Pc4'][sample]):.10g}",
                                f"{float(products['morlet_band_power']['Pc5'][sample]):.10g}",
                                f"{float(official_total[sample]):.10g}",
                                f"{float(official_log10[sample]):.10g}",
                                f"{float(official_bands['Pc2'][sample]):.10g}",
                                f"{float(official_bands['Pc3'][sample]):.10g}",
                                f"{float(official_bands['Pc4'][sample]):.10g}",
                                f"{float(official_bands['Pc5'][sample]):.10g}",
                                official_base,
                                products["padding_note"],
                            ]
                        )
                        row_count += 1
                except Exception as exc:
                    failures.append(f"{code}: {exc}")

        message = f"Exported {row_count:,} rows to:\n{filename}"
        if failures:
            message += "\n\nSkipped stations:\n" + "\n".join(failures[:10])
            viewer.messagebox.showwarning("ULF export", message)
        else:
            viewer.messagebox.showinfo("ULF export", message)

    def save_figure_png(self, figure: Optional[Figure], default_name: str) -> None:
        if figure is None:
            viewer.messagebox.showinfo("Save PNG", "There is no figure to save.")
            return
        path = viewer.filedialog.asksaveasfilename(
            title="Save figure as PNG",
            defaultextension=".png",
            filetypes=(("PNG image", "*.png"),),
            initialfile=default_name,
        )
        if not path:
            return
        try:
            figure.savefig(path, dpi=300, bbox_inches="tight")
            self.status_var.set(f"Saved PNG: {path}")
        except Exception as exc:
            viewer.messagebox.showerror(
                "Save PNG", f"Could not save the figure:\n\n{exc}"
            )

    def _new_figure_window(
        self,
        title: str,
        figure: Figure,
        default_filename: str,
        geometry: str = "1350x850",
        cursor_axes: Optional[list[Any]] = None,
        scalogram_cursor_data: Optional[
            dict[Any, tuple[np.ndarray, np.ndarray, np.ndarray]]
        ] = None,
        component_artists: Optional[dict[str, list[Any]]] = None,
        export_callback: Optional[Callable[[], None]] = None,
        subplot_controls: Optional[list[tuple[str, Any]]] = None,
    ) -> None:
        window = viewer.tk.Toplevel(self.root)
        window.title(title)
        window.geometry(geometry)
        window.minsize(900, 600)
        self._plot_windows.append(window)

        top = viewer.ttk.Frame(window, padding=5)
        top.pack(fill=viewer.tk.X)
        viewer.ttk.Button(
            top,
            text="Save figure PNG…",
            command=lambda: self.save_figure_png(figure, default_filename),
        ).pack(side=viewer.tk.RIGHT)

        if export_callback is not None:
            viewer.ttk.Button(
                top,
                text="Export data…",
                command=export_callback,
            ).pack(side=viewer.tk.RIGHT, padx=(0, 5))

        subplot_variables: dict[Any, Any] = {}
        subplot_status = None
        if subplot_controls:
            subplot_frame = viewer.ttk.LabelFrame(
                window, text="Subplots shown", padding=(6, 4)
            )
            subplot_frame.pack(fill=viewer.tk.X, padx=5, pady=(0, 5))
            for label, axis in subplot_controls:
                variable = viewer.tk.BooleanVar(value=True)
                subplot_variables[axis] = variable
                viewer.ttk.Checkbutton(
                    subplot_frame,
                    text=label,
                    variable=variable,
                ).pack(side=viewer.tk.LEFT, padx=(0, 10))
            subplot_status = viewer.tk.StringVar(value="All subplots shown")
            viewer.ttk.Label(
                subplot_frame, textvariable=subplot_status, foreground="#555555"
            ).pack(side=viewer.tk.RIGHT)

        container = viewer.ttk.Frame(window)
        container.pack(fill=viewer.tk.BOTH, expand=True)
        canvas = FigureCanvasTkAgg(figure, master=container)

        if subplot_controls:
            controlled_axes = [axis for _label, axis in subplot_controls]

            def update_visible_subplots(*_args) -> None:
                visible_axes = [
                    axis for axis in controlled_axes
                    if bool(subplot_variables[axis].get())
                ]
                if not visible_axes:
                    # A time-series window must retain at least one plot.
                    fallback = controlled_axes[0]
                    subplot_variables[fallback].set(True)
                    visible_axes = [fallback]
                for axis in controlled_axes:
                    axis.set_visible(axis in visible_axes)
                grid = figure.add_gridspec(len(visible_axes), 1)
                for row, axis in enumerate(visible_axes):
                    axis.set_subplotspec(grid[row, 0])
                    is_bottom = row == len(visible_axes) - 1
                    axis.tick_params(axis="x", labelbottom=is_bottom)
                    axis.set_xlabel("UTC (HH:MM)" if is_bottom else "")
                figure.tight_layout(rect=(0, 0, 1, 0.965))
                if subplot_status is not None:
                    subplot_status.set(
                        f"{len(visible_axes)} of {len(controlled_axes)} subplots shown"
                    )
                canvas.draw_idle()

            for variable in subplot_variables.values():
                variable.trace_add("write", update_visible_subplots)

        if self._shared_figure_legend(figure, list(figure.axes)):
            figure.subplots_adjust(top=0.84)

        def refresh_legends() -> None:
            for axis in figure.axes:
                visible_lines = [
                    line
                    for line in axis.get_lines()
                    if line.get_visible()
                    and line.get_label()
                    and not line.get_label().startswith("_")
                ]
                legend = axis.get_legend()
                if visible_lines:
                    axis.legend(
                        visible_lines,
                        [line.get_label() for line in visible_lines],
                        loc="upper right",
                        ncol=min(3, len(visible_lines)),
                        fontsize=axis.yaxis.label.get_size(),
                    )
                elif legend is not None:
                    legend.remove()
            self._shared_figure_legend(figure, list(figure.axes))

        if component_artists:
            visibility = {name: True for name in component_artists}
            button_text = {
                name: viewer.tk.StringVar(value=f"Hide {name}")
                for name in component_artists
            }

            def toggle_component(name: str) -> None:
                visibility[name] = not visibility[name]
                for artist in component_artists[name]:
                    artist.set_visible(visibility[name])
                button_text[name].set(
                    f"Hide {name}" if visibility[name] else f"Show {name}"
                )
                refresh_legends()
                canvas.draw_idle()

            # Pack in reverse so the visual order remains N/E/H (or SMU/SML/SME)
            # from left to right, immediately before Export and Save.
            for name in reversed(list(component_artists)):
                viewer.ttk.Button(
                    top,
                    textvariable=button_text[name],
                    command=lambda key=name: toggle_component(key),
                ).pack(side=viewer.tk.RIGHT, padx=(0, 5))

        canvas.draw()
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)
        if cursor_axes is None:
            cursor_axes = self._time_series_axes(figure)
        if cursor_axes:
            self._attach_time_value_cursor(
                canvas,
                cursor_axes,
                scalogram_data=scalogram_cursor_data,
            )

        def close_window() -> None:
            try:
                self._plot_windows.remove(window)
            except ValueError:
                pass
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)

    # ------------------------------------------------------------------
    # Multi-station spatial pulsation analyses
    # ------------------------------------------------------------------

    @staticmethod
    def _wrapped_longitude_separation(lon_a: float, lon_b: float) -> float:
        """Return the smaller absolute geographic-longitude separation."""
        return float(abs(((float(lon_b) - float(lon_a) + 180.0) % 360.0) - 180.0))

    def _selected_spatial_station_indices(
        self,
        minimum: int,
        analysis_name: str,
    ) -> list[int]:
        if self.data is None:
            raise ValueError("Open or download a magnetic data file first.")
        selected = [
            int(index)
            for index in sorted(self.selected_station_indices)
            if 0 <= int(index) < len(self.data.station_codes)
            and np.isfinite(self.data.glat[int(index)])
            and np.isfinite(self.data.glon[int(index)])
        ]
        if len(selected) < int(minimum):
            raise ValueError(
                f"{analysis_name} requires at least {minimum} map-selected stations "
                "with finite latitude/longitude coordinates. Left-click stations on "
                "the main map to select them."
            )
        return selected

    def _station_component_series(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
        component_index: int,
    ) -> tuple[np.ndarray, np.ndarray, float, str, str]:
        """Return one continuous finite component series on its native time grid."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        coordinate_data, horizontal_labels, coordinate_name = self._pulsation_coordinate_data()
        all_times = self._time_array_ns(self.data.times)
        start64 = np.datetime64(start.replace(tzinfo=None), "ns")
        end64 = np.datetime64(end.replace(tzinfo=None), "ns")
        mask = (all_times >= start64) & (all_times <= end64)
        values = viewer.mask_bad_magnetometer_values(
            coordinate_data[int(station_index), :, int(component_index)]
        )
        values = np.asarray(values[mask], dtype=float)
        times = all_times[mask]
        finite = np.isfinite(values)
        if np.count_nonzero(finite) < 32:
            code = str(self.data.station_codes[int(station_index)])
            raise ValueError(f"{code} has fewer than 32 finite samples in the interval.")
        times = times[finite]
        values = values[finite]
        seconds = times.astype("datetime64[ns]").astype(np.int64).astype(float) / 1.0e9
        differences = np.diff(seconds)
        differences = differences[np.isfinite(differences) & (differences > 0.0)]
        if not len(differences):
            raise ValueError("Could not determine a positive station cadence.")
        cadence = float(np.median(differences))
        largest_gap = float(np.max(differences))
        if largest_gap > 1.5 * cadence:
            code = str(self.data.station_codes[int(station_index)])
            raise ValueError(
                f"{code} contains a {largest_gap:g} s gap, larger than 1.5 times "
                f"its {cadence:g} s cadence. Cross-phase is not calculated across gaps."
            )
        return seconds, values, cadence, horizontal_labels[int(component_index)], coordinate_name

    def _cross_phase_pair_spectrum(
        self,
        first_index: int,
        second_index: int,
        start: datetime,
        end: datetime,
        component_index: int,
        minimum_period_s: float,
        maximum_period_s: float,
    ) -> dict[str, Any]:
        """Calculate cross phase/coherence for one station pair.

        scipy.signal.csd(first, second) uses conj(first) * second, so the
        reported phase is the second station relative to the first station.
        """
        t1, x1, dt1, component_label, coordinate_name = self._station_component_series(
            first_index, start, end, component_index
        )
        t2, x2, dt2, _label2, _coordinate2 = self._station_component_series(
            second_index, start, end, component_index
        )
        common_cadence = max(float(dt1), float(dt2))
        overlap_start = max(float(t1[0]), float(t2[0]))
        overlap_end = min(float(t1[-1]), float(t2[-1]))
        if overlap_end <= overlap_start:
            raise ValueError("The two station records do not overlap in time.")
        sample_count = int(np.floor((overlap_end - overlap_start) / common_cadence)) + 1
        if sample_count < 64:
            raise ValueError("The common pair interval contains fewer than 64 samples.")
        common_time = overlap_start + np.arange(sample_count, dtype=float) * common_cadence
        first = np.interp(common_time, t1, x1)
        second = np.interp(common_time, t2, x2)

        duration_s = (sample_count - 1) * common_cadence
        effective_minimum = max(float(minimum_period_s), 2.2 * common_cadence)
        # Keep enough cycles in a Welch segment to make phase estimates useful.
        effective_maximum = min(float(maximum_period_s), duration_s / 3.0)
        if effective_maximum <= effective_minimum * 1.05:
            raise ValueError(
                f"The common {duration_s:g} s record cannot resolve a useful "
                f"{minimum_period_s:g}–{maximum_period_s:g} s cross-phase band."
            )

        desired_nperseg = int(round(4.0 * effective_maximum / common_cadence))
        nperseg = min(sample_count // 2, max(64, desired_nperseg))
        nperseg = max(16, int(nperseg))
        noverlap = nperseg // 2
        step = nperseg - noverlap
        segment_count = 1 + (sample_count - nperseg) // max(step, 1)
        if segment_count < 3:
            nperseg = max(16, sample_count // 2)
            noverlap = nperseg // 2
            step = nperseg - noverlap
            segment_count = 1 + (sample_count - nperseg) // max(step, 1)
        if segment_count < 3:
            raise ValueError("At least three Welch segments are required for cross-phase.")

        frequency, p_first = scipy_signal.welch(
            first,
            fs=1.0 / common_cadence,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend="linear",
            scaling="density",
        )
        _, p_second = scipy_signal.welch(
            second,
            fs=1.0 / common_cadence,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend="linear",
            scaling="density",
        )
        _, cross = scipy_signal.csd(
            first,
            second,
            fs=1.0 / common_cadence,
            nperseg=nperseg,
            noverlap=noverlap,
            detrend="linear",
            scaling="density",
        )
        denominator = p_first * p_second
        coherence = np.full_like(p_first, np.nan, dtype=float)
        valid = denominator > 0.0
        coherence[valid] = np.clip(np.abs(cross[valid]) ** 2 / denominator[valid], 0.0, 1.0)
        phase_deg = np.degrees(np.angle(cross))
        amplitude_ratio = np.full_like(p_first, np.nan, dtype=float)
        positive = p_first > 0.0
        amplitude_ratio[positive] = np.sqrt(np.maximum(p_second[positive], 0.0) / p_first[positive])

        band = (
            (frequency > 0.0)
            & (frequency >= 1.0 / effective_maximum)
            & (frequency <= 1.0 / effective_minimum)
        )
        if np.count_nonzero(band) < 3:
            raise ValueError("The Welch frequency grid contains fewer than three bins in the band.")
        period = 1.0 / frequency[band]
        order = np.argsort(period)
        period = period[order]
        phase_deg = phase_deg[band][order]
        coherence = coherence[band][order]
        amplitude_ratio = amplitude_ratio[band][order]
        p_first = p_first[band][order]
        p_second = p_second[band][order]
        frequency = frequency[band][order]

        return {
            "first_index": int(first_index),
            "second_index": int(second_index),
            "component_label": component_label,
            "coordinate_name": coordinate_name,
            "cadence_s": common_cadence,
            "period_s": period,
            "frequency_hz": frequency,
            "phase_deg": phase_deg,
            "coherence": coherence,
            "amplitude_ratio": amplitude_ratio,
            "first_psd": p_first,
            "second_psd": p_second,
            "effective_minimum_period_s": float(effective_minimum),
            "effective_maximum_period_s": float(effective_maximum),
            "welch_segments": int(segment_count),
        }

    def _ask_cross_phase_settings(
        self,
        selected: list[int],
    ) -> Optional[dict[str, Any]]:
        if self.data is None:
            return None
        start, end = self._plot_interval()
        coordinate_data, horizontal_labels, coordinate_name = self._pulsation_coordinate_data()
        del coordinate_data
        codes = [str(self.data.station_codes[index]) for index in selected]
        ordered_codes = [
            str(self.data.station_codes[index])
            for index in sorted(selected, key=lambda idx: float(self.data.glat[idx]))
        ]

        dialog = viewer.tk.Toplevel(self.root)
        dialog.title("Latitudinal cross-phase settings")
        dialog.transient(self._dialog_parent() or self.root)
        dialog.resizable(False, False)
        body = viewer.ttk.Frame(dialog, padding=10)
        body.pack(fill=viewer.tk.BOTH, expand=True)

        start_var = viewer.tk.StringVar(value=self._format_gui_time(start))
        end_var = viewer.tk.StringVar(value=self._format_gui_time(end))
        period_min_var = viewer.tk.StringVar(value="10")
        period_max_var = viewer.tk.StringVar(value="600")
        coherence_var = viewer.tk.StringVar(value="0.5")
        component_var = viewer.tk.StringVar(value="Northward")
        mode_var = viewer.tk.StringVar(value="Adjacent latitude pairs")
        reference_var = viewer.tk.StringVar(value=ordered_codes[len(ordered_codes) // 2])

        rows = (
            ("Analysis start (UTC)", start_var),
            ("Analysis end (UTC)", end_var),
            ("Minimum period (s)", period_min_var),
            ("Maximum period (s)", period_max_var),
            ("Coherence mask threshold", coherence_var),
        )
        for row, (label, variable) in enumerate(rows):
            viewer.ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            viewer.ttk.Entry(body, textvariable=variable, width=27).grid(
                row=row, column=1, sticky="ew", padx=(8, 0), pady=3
            )

        row = len(rows)
        viewer.ttk.Label(body, text="Component").grid(row=row, column=0, sticky="w", pady=3)
        viewer.ttk.Combobox(
            body,
            textvariable=component_var,
            values=("Northward", "Eastward"),
            state="readonly",
            width=24,
        ).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
        row += 1
        viewer.ttk.Label(body, text="Pairing").grid(row=row, column=0, sticky="w", pady=3)
        viewer.ttk.Combobox(
            body,
            textvariable=mode_var,
            values=("Adjacent latitude pairs", "Reference station"),
            state="readonly",
            width=24,
        ).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
        row += 1
        viewer.ttk.Label(body, text="Reference station").grid(row=row, column=0, sticky="w", pady=3)
        viewer.ttk.Combobox(
            body,
            textvariable=reference_var,
            values=tuple(codes),
            state="readonly",
            width=24,
        ).grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=3)
        row += 1
        viewer.ttk.Label(
            body,
            text=(
                f"Coordinates: {coordinate_name}. Adjacent mode sorts stations by geographic "
                "latitude. Cross phase is station 2 relative to station 1 (conj(S1)·S2)."
            ),
            wraplength=520,
            foreground="#555555",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(7, 2))

        result: dict[str, Any] = {}
        accepted = viewer.tk.BooleanVar(value=False)

        def accept() -> None:
            try:
                parsed_start = self._parse_gui_datetime(start_var.get(), "Analysis start")
                parsed_end = self._parse_gui_datetime(end_var.get(), "Analysis end")
                if parsed_end <= parsed_start:
                    raise ValueError("Analysis end must be later than analysis start.")
                pmin = float(period_min_var.get())
                pmax = float(period_max_var.get())
                if not np.isfinite(pmin) or not np.isfinite(pmax) or pmin <= 0 or pmax <= pmin:
                    raise ValueError("Period limits must be positive with minimum < maximum.")
                coh = float(coherence_var.get())
                if not np.isfinite(coh) or not 0.0 <= coh <= 1.0:
                    raise ValueError("Coherence threshold must be between 0 and 1.")
            except ValueError as exc:
                viewer.messagebox.showerror("Cross-phase settings", str(exc), parent=dialog)
                return
            result.update(
                start=parsed_start,
                end=parsed_end,
                period_min=pmin,
                period_max=pmax,
                coherence_threshold=coh,
                component_index=0 if component_var.get() == "Northward" else 1,
                pairing=mode_var.get(),
                reference=reference_var.get(),
            )
            accepted.set(True)
            dialog.destroy()

        buttons = viewer.ttk.Frame(body)
        buttons.grid(row=row + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        viewer.ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        viewer.ttk.Button(buttons, text="Analyze", command=accept).pack(side="right", padx=(0, 6))
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()
        self.root.wait_window(dialog)
        return result if accepted.get() else None

    def _export_cross_phase_results(
        self,
        results: list[dict[str, Any]],
        start: datetime,
        end: datetime,
    ) -> None:
        if self.data is None:
            return
        path = viewer.filedialog.asksaveasfilename(
            title="Export latitudinal cross-phase data",
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"), ("All files", "*.*")),
            initialfile=(
                f"latitudinal_cross_phase_{start:%Y%m%d_%H%M%S}_"
                f"{end:%Y%m%d_%H%M%S}.csv"
            ),
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "station_1", "station_2", "station_1_glat_deg", "station_2_glat_deg",
                "pair_mid_glat_deg", "longitude_separation_deg", "component",
                "period_s", "frequency_mHz", "cross_phase_deg_station2_relative_station1",
                "magnitude_squared_coherence", "amplitude_ratio_station2_over_station1",
                "station_1_PSD_nT2_per_Hz", "station_2_PSD_nT2_per_Hz",
            ])
            for item in results:
                i = int(item["first_index"])
                j = int(item["second_index"])
                code_i = str(self.data.station_codes[i])
                code_j = str(self.data.station_codes[j])
                lat_i = float(self.data.glat[i])
                lat_j = float(self.data.glat[j])
                lon_sep = self._wrapped_longitude_separation(self.data.glon[i], self.data.glon[j])
                for k in range(len(item["period_s"])):
                    writer.writerow([
                        code_i, code_j, lat_i, lat_j, 0.5 * (lat_i + lat_j), lon_sep,
                        item["component_label"], float(item["period_s"][k]),
                        float(item["frequency_hz"][k]) * 1000.0,
                        float(item["phase_deg"][k]), float(item["coherence"][k]),
                        float(item["amplitude_ratio"][k]), float(item["first_psd"][k]),
                        float(item["second_psd"][k]),
                    ])
        self.status_var.set(f"Exported cross-phase data: {path}")

    def show_latitudinal_cross_phase(self) -> None:
        """Analyze cross phase between multiple stations selected on the main map."""
        try:
            self._require_scipy()
            selected = self._selected_spatial_station_indices(2, "Latitudinal cross-phase")
            settings = self._ask_cross_phase_settings(selected)
            if settings is None:
                return
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("Latitudinal cross-phase", str(exc))
            return

        ordered = sorted(selected, key=lambda index: float(self.data.glat[index]))
        if settings["pairing"] == "Reference station":
            lookup = {str(self.data.station_codes[index]): index for index in selected}
            reference_index = lookup.get(str(settings["reference"]))
            if reference_index is None:
                viewer.messagebox.showerror(
                    "Latitudinal cross-phase", "The selected reference station is unavailable."
                )
                return
            pairs = [(reference_index, index) for index in ordered if index != reference_index]
        else:
            pairs = list(zip(ordered[:-1], ordered[1:]))

        longitude_separations = [
            self._wrapped_longitude_separation(self.data.glon[i], self.data.glon[j])
            for i, j in pairs
        ]
        if longitude_separations and max(longitude_separations) > 15.0:
            if not viewer.messagebox.askyesno(
                "Cross-phase station geometry",
                "At least one selected pair is separated by more than 15° in geographic "
                "longitude. Classical latitudinal cross-phase analysis is strongest for "
                "approximately meridional station chains. Continue anyway?",
            ):
                self.pi2_status_var.set("Latitudinal cross-phase analysis cancelled.")
                return

        results: list[dict[str, Any]] = []
        failures: list[str] = []
        for number, (first_index, second_index) in enumerate(pairs, start=1):
            first_code = str(self.data.station_codes[first_index])
            second_code = str(self.data.station_codes[second_index])
            self.pi2_status_var.set(
                f"Cross-phase {first_code}–{second_code} ({number}/{len(pairs)})…"
            )
            self.root.update_idletasks()
            try:
                results.append(
                    self._cross_phase_pair_spectrum(
                        first_index,
                        second_index,
                        settings["start"],
                        settings["end"],
                        settings["component_index"],
                        settings["period_min"],
                        settings["period_max"],
                    )
                )
            except Exception as exc:
                failures.append(f"{first_code}–{second_code}: {exc}")

        if not results:
            viewer.messagebox.showerror(
                "Latitudinal cross-phase",
                "No station pair produced a valid cross-phase spectrum.\n\n" + "\n".join(failures[:10]),
            )
            return

        coherence_threshold = float(settings["coherence_threshold"])
        figure = Figure(figsize=(14.5, 9.5), dpi=100)
        phase_axis = figure.add_subplot(2, 2, 1)
        coherence_axis = figure.add_subplot(2, 2, 2)
        ratio_axis = figure.add_subplot(2, 2, 3)
        contour_axis = figure.add_subplot(2, 2, 4)

        pair_labels: list[str] = []
        mid_latitudes: list[float] = []
        for item in results:
            i = int(item["first_index"])
            j = int(item["second_index"])
            code_i = str(self.data.station_codes[i])
            code_j = str(self.data.station_codes[j])
            label = f"{code_i}→{code_j}"
            pair_labels.append(label)
            mid_latitudes.append(0.5 * (float(self.data.glat[i]) + float(self.data.glat[j])))
            periods = np.asarray(item["period_s"], dtype=float)
            phase_axis.plot(periods, item["phase_deg"], label=label, linewidth=1.0)
            coherence_axis.plot(periods, item["coherence"], label=label, linewidth=1.0)
            ratio_axis.plot(periods, item["amplitude_ratio"], label=label, linewidth=1.0)

        phase_axis.axhline(0.0, color="0.35", linewidth=0.8)
        phase_axis.set_ylim(-180.0, 180.0)
        phase_axis.set_yticks([-180, -90, 0, 90, 180])
        phase_axis.set_ylabel("Cross phase (deg)")
        phase_axis.set_title("Station 2 phase relative to station 1")
        coherence_axis.axhline(
            coherence_threshold, color="0.35", linestyle="--", linewidth=0.9,
            label=f"Mask threshold {coherence_threshold:.2f}",
        )
        coherence_axis.set_ylim(0.0, 1.05)
        coherence_axis.set_ylabel("Magnitude-squared coherence")
        coherence_axis.set_title("Interstation coherence")
        ratio_axis.axhline(1.0, color="0.35", linewidth=0.8)
        ratio_axis.set_ylabel("Amplitude ratio (station 2 / station 1)")
        ratio_axis.set_title("Spectral amplitude ratio")

        for axis in (phase_axis, coherence_axis, ratio_axis):
            axis.set_xscale("log")
            axis.set_xlabel("Period (s)")
            axis.grid(True, which="both", alpha=0.28)
        if len(results) <= 10:
            phase_axis.legend(fontsize=phase_axis.yaxis.label.get_size(), loc="best")
            coherence_axis.legend(
                fontsize=coherence_axis.yaxis.label.get_size(), loc="best"
            )
            ratio_axis.legend(fontsize=ratio_axis.yaxis.label.get_size(), loc="best")

        # Build a common log-period grid and interpolate phase circularly.
        common_min = max(float(np.nanmin(item["period_s"])) for item in results)
        common_max = min(float(np.nanmax(item["period_s"])) for item in results)
        if len(results) >= 2 and common_max > common_min * 1.02:
            period_grid = np.geomspace(common_min, common_max, 140)
            phase_rows = []
            coherence_rows = []
            for item in results:
                periods = np.asarray(item["period_s"], dtype=float)
                radians = np.radians(np.asarray(item["phase_deg"], dtype=float))
                cos_interp = np.interp(period_grid, periods, np.cos(radians))
                sin_interp = np.interp(period_grid, periods, np.sin(radians))
                phase_rows.append(np.degrees(np.arctan2(sin_interp, cos_interp)))
                coherence_rows.append(
                    np.interp(period_grid, periods, np.asarray(item["coherence"], dtype=float))
                )
            order = np.argsort(mid_latitudes)
            latitudes = np.asarray(mid_latitudes, dtype=float)[order]
            phase_matrix = np.asarray(phase_rows, dtype=float)[order]
            coherence_matrix = np.asarray(coherence_rows, dtype=float)[order]
            phase_matrix = np.ma.array(
                phase_matrix,
                mask=(~np.isfinite(phase_matrix)) | (coherence_matrix < coherence_threshold),
            )
            mesh = contour_axis.pcolormesh(
                period_grid,
                latitudes,
                phase_matrix,
                shading="auto",
                cmap="twilight_shifted",
                vmin=-180.0,
                vmax=180.0,
            )
            figure.colorbar(mesh, ax=contour_axis, pad=0.02, label="Cross phase (deg)")
            contour_axis.set_xscale("log")
            contour_axis.set_xlabel("Period (s)")
            contour_axis.set_ylabel("Geographic pair-midpoint latitude (deg)")
            contour_axis.set_title(
                f"Latitude–period cross phase (coherence ≥ {coherence_threshold:.2f})"
            )
            contour_axis.grid(True, which="both", alpha=0.18)
        else:
            contour_axis.axis("off")
            contour_axis.text(
                0.5,
                0.5,
                "Select at least three successful stations\nfor a latitude–period phase image.",
                ha="center",
                va="center",
                transform=contour_axis.transAxes,
            )

        component_label = results[0]["component_label"]
        coordinate_name = results[0]["coordinate_name"]
        figure.suptitle(
            f"Latitudinal cross-phase — {component_label} component ({coordinate_name})\n"
            f"{self._format_gui_time(settings['start'])} to "
            f"{self._format_gui_time(settings['end'])} UTC",
            fontsize=13,
        )
        figure.text(
            0.5,
            0.012,
            "Adjacent-pair arrows indicate the phase convention: station 2 relative to station 1. "
            "Latitude shown here is geographic latitude.",
            ha="center",
            fontsize=8,
        )
        figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.95))
        self._new_figure_window(
            "Latitudinal cross-phase",
            figure,
            "latitudinal_cross_phase.png",
            geometry="1500x980",
            export_callback=lambda results=results, start=settings["start"], end=settings["end"]: (
                self._export_cross_phase_results(results, start, end)
            ),
        )
        self.pi2_status_var.set(
            f"Latitudinal cross-phase completed for {len(results)}/{len(pairs)} station pairs."
        )
        if failures:
            viewer.messagebox.showwarning(
                "Some cross-phase pairs failed", "\n\n".join(failures[:10])
            )

    @classmethod
    def _causal_ulf_band_power(
        cls,
        horizontal_values: np.ndarray,
        cadence_s: float,
        minimum_period_s: float,
        maximum_period_s: float,
    ) -> tuple[np.ndarray, float, float, float]:
        """Return causal Butterworth horizontal power for onset timing.

        Unlike the zero-phase filters used for display products, this detector
        uses ``sosfilt`` so future samples cannot create an apparent onset before
        the disturbance.  The squared horizontal output is smoothed with a
        trailing mean.  Absolute threshold-crossing times can lag the physical
        onset by the causal filter response, but interstation delay contours do
        not suffer from acausal pre-ringing.
        """
        values = np.asarray(horizontal_values, dtype=float)
        cadence = float(cadence_s)
        if values.ndim != 2 or values.shape[1] < 2 or len(values) < 32:
            raise ValueError("ULF onset input must contain at least 32 two-component samples.")
        if not np.isfinite(cadence) or cadence <= 0.0:
            raise ValueError("A positive cadence is required for ULF onset analysis.")
        effective_minimum = max(float(minimum_period_s), 2.2 * cadence)
        effective_maximum = float(maximum_period_s)
        if effective_maximum <= effective_minimum * 1.02:
            raise ValueError(
                f"A {cadence:g} s cadence cannot resolve the requested "
                f"{minimum_period_s:g}–{maximum_period_s:g} s onset band."
            )
        sampling_frequency = 1.0 / cadence
        low_frequency = 1.0 / effective_maximum
        high_frequency = 1.0 / effective_minimum
        sos = scipy_signal.butter(
            4,
            [low_frequency, high_frequency],
            btype="bandpass",
            fs=sampling_frequency,
            output="sos",
        )
        filtered = scipy_signal.sosfilt(sos, values[:, :2], axis=0)
        instantaneous_power = np.sum(filtered**2, axis=1)
        smoothing_seconds = min(10.0, max(2.0 * cadence, effective_minimum / 4.0))
        smoothing_samples = max(1, int(round(smoothing_seconds / cadence)))
        if smoothing_samples > 1:
            kernel = np.ones(smoothing_samples, dtype=float) / float(smoothing_samples)
            # A trailing mean keeps the timing detector causal.
            smoothed = np.convolve(instantaneous_power, kernel, mode="full")[: len(instantaneous_power)]
        else:
            smoothed = instantaneous_power
        return (
            np.asarray(smoothed, dtype=float),
            float(effective_minimum),
            float(effective_maximum),
            float(smoothing_samples * cadence),
        )

    @staticmethod
    def _first_sustained_threshold_crossing(
        values: np.ndarray,
        threshold: float,
        minimum_samples: int,
    ) -> Optional[int]:
        above = np.asarray(values, dtype=float) > float(threshold)
        minimum_samples = max(1, int(minimum_samples))
        if not np.any(above):
            return None
        padded = np.r_[False, above, False]
        changes = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        for start, end in zip(starts, ends):
            if end - start >= minimum_samples:
                return int(start)
        return None

    def _ask_ulf_onset_settings(self) -> Optional[dict[str, Any]]:
        start, end = self._plot_interval()
        duration = (end - start).total_seconds()
        if duration <= 0:
            raise ValueError("The current plot range is empty.")
        quiet_fraction = 0.20
        quiet_end = start + timedelta(seconds=max(1.0, duration * quiet_fraction))
        analysis_start = quiet_end

        dialog = viewer.tk.Toplevel(self.root)
        dialog.title("ULF onset contour settings")
        dialog.transient(self._dialog_parent() or self.root)
        dialog.resizable(False, False)
        body = viewer.ttk.Frame(dialog, padding=10)
        body.pack(fill=viewer.tk.BOTH, expand=True)

        variables = {
            "quiet_start": viewer.tk.StringVar(value=self._format_gui_time(start)),
            "quiet_end": viewer.tk.StringVar(value=self._format_gui_time(quiet_end)),
            "analysis_start": viewer.tk.StringVar(value=self._format_gui_time(analysis_start)),
            "analysis_end": viewer.tk.StringVar(value=self._format_gui_time(end)),
            "period_min": viewer.tk.StringVar(value="24"),
            "period_max": viewer.tk.StringVar(value="96"),
            "sigma": viewer.tk.StringVar(value="2"),
            "persistence": viewer.tk.StringVar(value="32"),
        }
        labels = (
            ("Quiet interval start (UTC)", "quiet_start"),
            ("Quiet interval end (UTC)", "quiet_end"),
            ("Search interval start (UTC)", "analysis_start"),
            ("Search interval end (UTC)", "analysis_end"),
            ("Band period minimum (s)", "period_min"),
            ("Band period maximum (s)", "period_max"),
            ("Threshold sigma", "sigma"),
            ("Minimum sustained duration (s)", "persistence"),
        )
        for row, (label, key) in enumerate(labels):
            viewer.ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            viewer.ttk.Entry(body, textvariable=variables[key], width=27).grid(
                row=row, column=1, sticky="ew", padx=(8, 0), pady=3
            )
        viewer.ttk.Label(
            body,
            text=(
                "Defaults reproduce the 24–96 s band and 32 s timing scale highlighted by "
                "Murphy et al. (2009). ExploreMag uses a causal Butterworth horizontal-power "
                "detector rather than their Meyer-DWT AWESOME algorithm. Threshold = quiet "
                "mean + sigma·SD; causal filtering avoids pre-onset leakage from future samples."
            ),
            wraplength=560,
            foreground="#555555",
        ).grid(row=len(labels), column=0, columnspan=2, sticky="w", pady=(8, 2))

        result: dict[str, Any] = {}
        accepted = viewer.tk.BooleanVar(value=False)

        def accept() -> None:
            try:
                quiet_start_value = self._parse_gui_datetime(variables["quiet_start"].get(), "Quiet start")
                quiet_end_value = self._parse_gui_datetime(variables["quiet_end"].get(), "Quiet end")
                analysis_start_value = self._parse_gui_datetime(
                    variables["analysis_start"].get(), "Search start"
                )
                analysis_end_value = self._parse_gui_datetime(
                    variables["analysis_end"].get(), "Search end"
                )
                if quiet_end_value <= quiet_start_value:
                    raise ValueError("Quiet interval end must be later than its start.")
                if analysis_end_value <= analysis_start_value:
                    raise ValueError("Search interval end must be later than its start.")
                if max(quiet_start_value, analysis_start_value) < min(quiet_end_value, analysis_end_value):
                    raise ValueError("Quiet and onset-search intervals must not overlap.")
                pmin = float(variables["period_min"].get())
                pmax = float(variables["period_max"].get())
                sigma = float(variables["sigma"].get())
                persistence = float(variables["persistence"].get())
                if not np.isfinite(pmin) or not np.isfinite(pmax) or pmin <= 0 or pmax <= pmin:
                    raise ValueError("Band periods must be positive with minimum < maximum.")
                if not np.isfinite(sigma) or sigma <= 0:
                    raise ValueError("Threshold sigma must be positive.")
                if not np.isfinite(persistence) or persistence <= 0:
                    raise ValueError("Minimum sustained duration must be positive.")
                quiet_duration = (quiet_end_value - quiet_start_value).total_seconds()
                if quiet_duration < 3.0 * pmax:
                    raise ValueError(
                        f"The quiet interval should span at least three maximum periods "
                        f"({3.0*pmax:g} s) for a stable threshold."
                    )
            except ValueError as exc:
                viewer.messagebox.showerror("ULF onset settings", str(exc), parent=dialog)
                return
            result.update(
                quiet_start=quiet_start_value,
                quiet_end=quiet_end_value,
                analysis_start=analysis_start_value,
                analysis_end=analysis_end_value,
                period_min=pmin,
                period_max=pmax,
                sigma=sigma,
                persistence=persistence,
            )
            accepted.set(True)
            dialog.destroy()

        buttons = viewer.ttk.Frame(body)
        buttons.grid(row=len(labels) + 1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        viewer.ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(side="right")
        viewer.ttk.Button(buttons, text="Create contours", command=accept).pack(
            side="right", padx=(0, 6)
        )
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()
        self.root.wait_window(dialog)
        return result if accepted.get() else None

    def _station_ulf_onset_result(
        self,
        station_index: int,
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        all_times = self._time_array_ns(self.data.times)
        available_start = self._datetime64_to_datetime(all_times[0])
        available_end = self._datetime64_to_datetime(all_times[-1])
        combined_start = min(settings["quiet_start"], settings["analysis_start"])
        combined_end = max(settings["quiet_end"], settings["analysis_end"])
        padding = 3.0 * float(settings["period_max"])
        load_start = max(available_start, combined_start - timedelta(seconds=padding))
        load_end = min(available_end, combined_end + timedelta(seconds=padding))
        times, values, cadence, _labels, coordinate_name = self._prepare_station_timeseries(
            station_index, load_start, load_end
        )
        band_power, effective_min, effective_max, smoothing_seconds = self._causal_ulf_band_power(
            values[:, :2], cadence, settings["period_min"], settings["period_max"]
        )
        quiet_start64 = np.datetime64(settings["quiet_start"].replace(tzinfo=None), "ns")
        quiet_end64 = np.datetime64(settings["quiet_end"].replace(tzinfo=None), "ns")
        analysis_start64 = np.datetime64(settings["analysis_start"].replace(tzinfo=None), "ns")
        analysis_end64 = np.datetime64(settings["analysis_end"].replace(tzinfo=None), "ns")
        quiet_mask = (times >= quiet_start64) & (times <= quiet_end64)
        search_mask = (times >= analysis_start64) & (times <= analysis_end64)
        quiet_values = band_power[quiet_mask]
        quiet_values = quiet_values[np.isfinite(quiet_values)]
        if len(quiet_values) < max(8, int(round(3.0 * effective_max / cadence))):
            raise ValueError("Too few quiet-time band-power samples for a stable threshold.")
        quiet_mean = float(np.mean(quiet_values))
        quiet_std = float(np.std(quiet_values, ddof=1)) if len(quiet_values) > 1 else 0.0
        threshold = quiet_mean + float(settings["sigma"]) * quiet_std
        search_indices = np.flatnonzero(search_mask)
        if len(search_indices) < 2:
            raise ValueError("The onset-search interval contains too few samples.")
        minimum_samples = max(1, int(np.ceil(float(settings["persistence"]) / cadence)))
        local_index = self._first_sustained_threshold_crossing(
            band_power[search_mask], threshold, minimum_samples
        )
        onset_time = None
        starts_above = bool(band_power[search_indices[0]] > threshold)
        if local_index is not None:
            onset_time = times[search_indices[int(local_index)]]
        return {
            "station_index": int(station_index),
            "times": times,
            "band_power": band_power,
            "cadence_s": float(cadence),
            "coordinate_name": coordinate_name,
            "effective_min_period_s": effective_min,
            "effective_max_period_s": effective_max,
            "quiet_mean": quiet_mean,
            "quiet_std": quiet_std,
            "threshold": float(threshold),
            "minimum_samples": int(minimum_samples),
            "smoothing_seconds": float(smoothing_seconds),
            "onset_time": onset_time,
            "starts_above_threshold": starts_above,
        }

    def _export_ulf_onset_results(
        self,
        results: list[dict[str, Any]],
        settings: dict[str, Any],
        earliest_time: np.datetime64,
    ) -> None:
        if self.data is None:
            return
        path = viewer.filedialog.asksaveasfilename(
            title="Export ULF onset contour data",
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"), ("All files", "*.*")),
            initialfile=(
                f"ULF_onset_contours_{settings['analysis_start']:%Y%m%d_%H%M%S}_"
                f"{settings['analysis_end']:%Y%m%d_%H%M%S}.csv"
            ),
        )
        if not path:
            return
        earliest_ns = earliest_time.astype("datetime64[ns]").astype(np.int64)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "station", "geographic_latitude_deg", "geographic_longitude_deg",
                "onset_utc", "delay_after_earliest_s", "threshold_nT2",
                "quiet_mean_nT2", "quiet_std_nT2", "effective_period_min_s",
                "effective_period_max_s", "cadence_s", "power_smoothing_s",
                "starts_above_threshold",
            ])
            for item in results:
                onset = item.get("onset_time")
                if onset is None:
                    continue
                index = int(item["station_index"])
                onset_ns = onset.astype("datetime64[ns]").astype(np.int64)
                delay = (onset_ns - earliest_ns) / 1.0e9
                writer.writerow([
                    str(self.data.station_codes[index]), float(self.data.glat[index]),
                    float(viewer.normalize_longitude(self.data.glon[index])),
                    self._format_gui_time(self._datetime64_to_datetime(onset)), float(delay),
                    float(item["threshold"]), float(item["quiet_mean"]),
                    float(item["quiet_std"]), float(item["effective_min_period_s"]),
                    float(item["effective_max_period_s"]), float(item["cadence_s"]),
                    float(item.get("smoothing_seconds", np.nan)),
                    bool(item["starts_above_threshold"]),
                ])
        self.status_var.set(f"Exported ULF onset data: {path}")

    def show_ulf_onset_contour_map(self) -> None:
        """Create a Murphy-style geographic contour map of ULF onset delays.

        The visualization follows the onset-delay contour concept of Murphy et
        al. (2009), while the numerical detector deliberately uses ExploreMag's
        causal Butterworth horizontal-power detector rather than claiming to reproduce
        the paper's Meyer-DWT AWESOME algorithm. The timing detector is causal,
        specifically to avoid acausal pre-onset leakage.
        """
        try:
            self._require_scipy()
            selected = self._selected_spatial_station_indices(3, "ULF onset contour map")
            settings = self._ask_ulf_onset_settings()
            if settings is None:
                return
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("ULF onset contour map", str(exc))
            return

        all_results: list[dict[str, Any]] = []
        failures: list[str] = []
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            self.pi2_status_var.set(
                f"Detecting {settings['period_min']:g}–{settings['period_max']:g} s ULF onset "
                f"at {code} ({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                all_results.append(self._station_ulf_onset_result(station_index, settings))
            except Exception as exc:
                failures.append(f"{code}: {exc}")

        detected = [item for item in all_results if item.get("onset_time") is not None]
        if len(detected) < 3:
            message = (
                f"Only {len(detected)} selected stations produced sustained above-threshold "
                "ULF onsets. At least three are required for a 2-D contour map."
            )
            if failures:
                message += "\n\nFailures:\n" + "\n".join(failures[:10])
            viewer.messagebox.showerror("ULF onset contour map", message)
            return

        onset_ns = np.asarray(
            [item["onset_time"].astype("datetime64[ns]").astype(np.int64) for item in detected],
            dtype=np.int64,
        )
        earliest_ns = int(np.min(onset_ns))
        earliest_time = np.datetime64(earliest_ns, "ns")
        delays = (onset_ns - earliest_ns).astype(float) / 1.0e9
        indices = np.asarray([int(item["station_index"]) for item in detected], dtype=int)
        lats = np.asarray(self.data.glat[indices], dtype=float)
        lons = np.asarray(viewer.normalize_longitude(self.data.glon[indices]), dtype=float)
        codes = np.asarray(self.data.station_codes[indices], dtype=str)
        all_finite = np.isfinite(self.data.glat) & np.isfinite(self.data.glon)
        all_lats = np.asarray(self.data.glat[all_finite], dtype=float)
        all_lons = np.asarray(
            viewer.normalize_longitude(self.data.glon[all_finite]), dtype=float
        )
        center_lon, all_relative_lons, data_lon_span = viewer.choose_longitude_window(
            all_lons
        )
        relative_lons = np.asarray(
            viewer.normalize_longitude(lons - center_lon), dtype=float
        )
        data_lat_min, data_lat_max = float(np.min(all_lats)), float(np.max(all_lats))
        data_lat_pad = max(2.0, 0.12 * max(data_lat_max - data_lat_min, 1.0))
        data_rel_min = float(np.min(all_relative_lons))
        data_rel_max = float(np.max(all_relative_lons))
        data_lon_pad = max(3.0, 0.12 * max(data_rel_max - data_rel_min, 1.0))

        points = np.column_stack((relative_lons, lats))
        centred = points - np.mean(points, axis=0, keepdims=True)
        if np.linalg.matrix_rank(centred) < 2:
            viewer.messagebox.showerror(
                "ULF onset contour map",
                "The successful stations are nearly collinear. A 2-D onset contour map "
                "requires stations distributed in both latitude and longitude.",
            )
            return
        if scipy_Rbf is None:
            viewer.messagebox.showerror(
                "ULF onset contour map",
                "SciPy's thin-plate radial-basis interpolator is unavailable in this environment.",
            )
            return

        x_pad = max(3.0, 0.10 * max(float(np.ptp(relative_lons)), 1.0))
        y_pad = max(2.0, 0.10 * max(float(np.ptp(lats)), 1.0))
        x_grid = np.linspace(float(np.min(relative_lons)) - x_pad, float(np.max(relative_lons)) + x_pad, 180)
        y_grid = np.linspace(float(np.min(lats)) - y_pad, float(np.max(lats)) + y_pad, 150)
        grid_x, grid_y = np.meshgrid(x_grid, y_grid)
        try:
            rbf = scipy_Rbf(
                relative_lons,
                lats,
                delays,
                function="thin_plate",
                smooth=1.0e-8,
            )
            grid_delay = np.asarray(rbf(grid_x, grid_y), dtype=float)
        except Exception as exc:
            viewer.messagebox.showerror(
                "ULF onset contour map", f"Thin-plate onset interpolation failed:\n\n{exc}"
            )
            return

        # Restrict the smooth surface to the station convex hull when SciPy's
        # linear grid interpolation is available, avoiding unsupported far-field contours.
        if getattr(viewer, "griddata", None) is not None:
            hull_support = viewer.griddata(
                points,
                np.ones(len(points), dtype=float),
                (grid_x, grid_y),
                method="linear",
            )
            grid_delay[~np.isfinite(hull_support)] = np.nan
        grid_delay = np.clip(grid_delay, 0.0, max(float(np.nanmax(delays)), 0.0))

        contour_step = max(float(settings["persistence"]), 1.0)
        max_delay = float(np.nanmax(delays))
        if max_delay <= contour_step:
            contour_levels = np.linspace(0.0, max(max_delay, 1.0), 5)
        else:
            contour_levels = np.arange(0.0, max_delay + contour_step, contour_step)
        if len(np.unique(contour_levels)) < 2:
            contour_levels = np.asarray([0.0, max(max_delay, 1.0)])

        figure = Figure(figsize=(12.5, 8.5), dpi=100)
        if viewer.HAS_CARTOPY:
            projection = viewer.ccrs.PlateCarree(central_longitude=center_lon)
            axis = figure.add_subplot(111, projection=projection)
            axis.add_feature(viewer.cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
            axis.add_feature(viewer.cfeature.OCEAN, facecolor="white")
            axis.add_feature(viewer.cfeature.COASTLINE, linewidth=0.7)
            axis.add_feature(viewer.cfeature.BORDERS, linewidth=0.5, linestyle=":")
            axis.add_feature(viewer.cfeature.LAKES, alpha=0.45)
            grid = axis.gridlines(
                crs=viewer.ccrs.PlateCarree(), draw_labels=True,
                linewidth=0.45, alpha=0.45, linestyle="--",
            )
            grid.top_labels = False
            grid.right_labels = False
            if data_lon_span >= 330.0:
                axis.set_global()
            else:
                axis.set_extent(
                    [max(-180.0, data_rel_min - data_lon_pad),
                     min(180.0, data_rel_max + data_lon_pad),
                     max(-90.0, data_lat_min - data_lat_pad),
                     min(90.0, data_lat_max + data_lat_pad)],
                    crs=projection,
                )
            axis.set_aspect("auto")
            # Convert the relative-longitude grid back to physical longitude.
            grid_lons = viewer.normalize_longitude(grid_x + center_lon)
            filled = axis.contourf(
                grid_lons, grid_y, grid_delay, levels=contour_levels,
                cmap="pink_r", alpha=0.70, transform=viewer.ccrs.PlateCarree(), zorder=2,
            )
            lines = axis.contour(
                grid_lons, grid_y, grid_delay, levels=contour_levels,
                colors="black", linewidths=0.7, transform=viewer.ccrs.PlateCarree(), zorder=3,
            )
            scatter = axis.scatter(
                lons, lats, c=delays, cmap="pink_r", s=72, edgecolors="black",
                linewidths=0.8, transform=viewer.ccrs.PlateCarree(), zorder=8,
            )
            text_x = lons
            text_transform = viewer.ccrs.PlateCarree()
        else:
            axis = figure.add_subplot(111)
            filled = axis.contourf(
                grid_x, grid_y, grid_delay, levels=contour_levels, cmap="pink_r", alpha=0.70
            )
            lines = axis.contour(
                grid_x, grid_y, grid_delay, levels=contour_levels, colors="black", linewidths=0.7
            )
            scatter = axis.scatter(
                relative_lons, lats, c=delays, cmap="pink_r", s=72,
                edgecolors="black", linewidths=0.8, zorder=8,
            )
            text_x = relative_lons
            text_transform = None
            axis.set_xlabel(f"Longitude relative to {center_lon:.1f}°")
            axis.set_ylabel("Geographic latitude (deg)")
            axis.grid(True, alpha=0.25)
            axis.set_xlim(data_rel_min - data_lon_pad, data_rel_max + data_lon_pad)
            axis.set_ylim(data_lat_min - data_lat_pad, data_lat_max + data_lat_pad)

        try:
            axis.clabel(lines, inline=True, fontsize=8, fmt=lambda value: f"{value:.0f} s")
        except Exception:
            pass
        earliest_local = np.flatnonzero(np.isclose(delays, np.min(delays)))
        for local, (x, lat, code, delay) in enumerate(zip(text_x, lats, codes, delays)):
            kwargs = dict(fontsize=8, ha="left", va="bottom", zorder=10)
            if text_transform is not None:
                kwargs["transform"] = text_transform
            axis.text(float(x), float(lat), f"{code}\n{delay:.0f}s", **kwargs)
        if len(earliest_local):
            first = int(earliest_local[0])
            star_kwargs = dict(
                marker="*", s=260, facecolors="none", edgecolors="black",
                linewidths=1.5, zorder=12,
            )
            if text_transform is not None:
                star_kwargs["transform"] = text_transform
            axis.scatter([float(text_x[first])], [float(lats[first])], **star_kwargs)

        # Anchor the colorbar to the map axes itself so their rendered heights
        # remain identical even for a very wide geographic extent.
        colorbar_axis = inset_axes(
            axis, width="3.2%", height="100%", loc="lower left",
            bbox_to_anchor=(1.025, 0.0, 1.0, 1.0),
            bbox_transform=axis.transAxes, borderpad=0,
        )
        figure.colorbar(
            filled, cax=colorbar_axis,
            label="Delay after earliest detected ULF onset (s)"
        )
        earliest_datetime = self._datetime64_to_datetime(earliest_time)
        axis.set_title(
            f"ULF onset-delay contours — {settings['period_min']:g}–{settings['period_max']:g} s\n"
            f"Earliest detected onset: {self._format_gui_time(earliest_datetime)} UTC"
        )
        figure.text(
            0.5,
            0.018,
            f"Causal horizontal band power; threshold = quiet mean + {settings['sigma']:g}σ; "
            f"sustained ≥ {settings['persistence']:g} s. Thin-plate interpolation in geographic "
            "latitude/longitude. Inspired by Murphy et al. (2009); not the Meyer-DWT AWESOME algorithm.",
            ha="center",
            fontsize=8,
        )
        figure.tight_layout(rect=(0.0, 0.04, 0.92, 0.97))
        self._new_figure_window(
            "ULF onset contour map",
            figure,
            "ULF_onset_contour_map.png",
            geometry="1350x900",
            export_callback=lambda detected=detected, settings=settings, earliest_time=earliest_time: (
                self._export_ulf_onset_results(detected, settings, earliest_time)
            ),
        )
        starts_above = sum(bool(item.get("starts_above_threshold")) for item in detected)
        detected_indices = {int(item["station_index"]) for item in detected}
        no_onset_codes = [
            str(self.data.station_codes[int(item["station_index"])])
            for item in all_results
            if int(item["station_index"]) not in detected_indices
        ]
        self.pi2_status_var.set(
            f"ULF onset contours created from {len(detected)}/{len(selected)} selected stations."
        )
        warning_parts = []
        if no_onset_codes:
            warning_parts.append(
                "No sustained above-threshold onset was detected at: "
                + ", ".join(no_onset_codes)
            )
        if starts_above:
            warning_parts.append(
                f"{starts_above} station(s) were already above threshold at the search-window start; "
                "their true onset may precede the displayed time."
            )
        if failures:
            warning_parts.append("Some stations failed:\n" + "\n".join(failures[:8]))
        if warning_parts:
            viewer.messagebox.showwarning("ULF onset contour notes", "\n\n".join(warning_parts))

    def show_wavelet_scalograms(self) -> None:
        """Create separate H, N, E and Z scalograms for each selected station."""
        if self.data is None:
            viewer.messagebox.showinfo(
                "Wavelet scalogram", "Open or download a magnetic data file first."
            )
            return
        if not self.selected_station_indices:
            viewer.messagebox.showinfo(
                "Wavelet scalogram", "Select one or more stations first."
            )
            return
        try:
            start, end = self._plot_interval()
            self._require_scipy()
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("Wavelet scalogram", str(exc))
            return

        failures = []
        selected = sorted(self.selected_station_indices)
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            self.pi2_status_var.set(
                f"Computing H/N/E/Z wavelet scalograms for {code} "
                f"({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                times, values, cadence, labels, coordinate_name = (
                    self._prepare_station_scalogram_timeseries(
                        station_index, start, end
                    )
                )
                duration = float((times[-1] - times[0]) / np.timedelta64(1, "s"))
                periods = self._period_grid(
                    cadence,
                    duration,
                    self.SCALOGRAM_PERIOD_RANGE[0],
                    self.SCALOGRAM_PERIOD_RANGE[1],
                )
                powers = [
                    self._horizontal_wavelet_power(values[:, 1:3], cadence, periods),
                    self._morlet_power(values[:, 1:2], cadence, periods),
                    self._morlet_power(values[:, 2:3], cadence, periods),
                    self._morlet_power(values[:, 3:4], cadence, periods),
                ]
                color_limits = self._ask_scalogram_color_limits(labels, powers)
                if color_limits is None:
                    raise RuntimeError("Color-limit entry was cancelled.")

                figure = Figure(figsize=(14, 12), dpi=100)
                axes = [figure.add_subplot(4, 1, 1)]
                axes.extend(
                    figure.add_subplot(4, 1, row, sharex=axes[0])
                    for row in range(2, 5)
                )
                cursor_data = {}
                sources = (values[:, 1:3], values[:, 1:2], values[:, 2:3], values[:, 3:4])
                for axis, label, power, source, limits in zip(
                    axes, labels, powers, sources, color_limits
                ):
                    mesh = self._draw_scalogram(
                        axis, times, periods, power, source, cadence,
                        vmin=limits[0], vmax=limits[1]
                    )
                    self._configure_scalogram_axis(axis, visible_max_s=600.0)
                    axis.set_title(f"{label} wavelet scalogram")
                    axis.grid(True, alpha=0.18)
                    figure.colorbar(
                        mesh, ax=axis, pad=0.012,
                        label=f"{label} relative wavelet power (dB)"
                    )
                    cursor_data[axis] = (times, periods, power)
                for axis in axes[:-1]:
                    axis.tick_params(labelbottom=False)
                axes[-1].set_xlabel("UTC (HH:MM)")
                axes[-1].set_xlim(times[0], times[-1])
                self._configure_time_axis(axes[-1])
                figure.suptitle(
                    f"{code} component wavelet scalograms ({coordinate_name})\n"
                    f"{self._format_gui_time(start)} to "
                    f"{self._format_gui_time(end)} UTC",
                    fontsize=13,
                )
                has_global_legend = self._shared_figure_legend(figure, axes)
                figure.tight_layout(
                    rect=(0, 0, 1, 0.90 if has_global_legend else 0.98)
                )
                self._new_figure_window(
                    f"Wavelet scalograms — {code}",
                    figure,
                    f"{code}_H_N_E_Z_wavelet_scalograms.png",
                    geometry="1450x950",
                    cursor_axes=axes,
                    scalogram_cursor_data=cursor_data,
                )
            except Exception as exc:
                failures.append(f"{code}: {exc}")

        successful = len(selected) - len(failures)
        self.pi2_status_var.set(
            f"Wavelet scalograms created for {successful}/{len(selected)} selected stations."
        )
        if failures:
            viewer.messagebox.showwarning(
                "Some scalograms failed", "\n\n".join(failures[:10])
            )

    def show_pi_pulsation_analysis(self) -> None:
        if self.data is None:
            viewer.messagebox.showinfo(
                "Pi pulsation analysis", "Open or download data file first."
            )
            return
        if not self.selected_station_indices:
            viewer.messagebox.showinfo(
                "Pi pulsation analysis", "Select one or more stations first."
            )
            return
        try:
            start, end = self._plot_interval()
            self._require_scipy()
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("Pi pulsation analysis", str(exc))
            return

        selected = sorted(self.selected_station_indices)
        failures = []
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            self.pi2_status_var.set(
                f"Computing Pi bands for {code} ({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                times, values, cadence, labels, coordinate_name = (
                    self._prepare_station_timeseries(
                        station_index, start, end, include_horizontal_magnitude=True
                    )
                )
                figure = Figure(figsize=(14, 12), dpi=100)
                axes = [figure.add_subplot(5, 1, 1)]
                axes.extend(
                    figure.add_subplot(5, 1, row, sharex=axes[0])
                    for row in range(2, 6)
                )
                component_artists = {label: [] for label in labels}
                for component_index, label in enumerate(labels):
                    line = axes[0].plot(
                        times, values[:, component_index], linewidth=0.8, label=label
                    )[0]
                    component_artists[label].append(line)
                axes[0].set_title("Magnetic perturbation components")
                axes[0].set_ylabel("dB (nT)")
                axes[0].legend(
                    loc="upper right", ncol=3,
                    fontsize=axes[0].yaxis.label.get_size(),
                )
                axes[0].grid(True, alpha=0.25)
                axes[0].tick_params(labelbottom=False)
                for axis, (band_name, minimum_period, maximum_period) in zip(
                    axes[1:4], self.PI_BANDS
                ):
                    try:
                        filtered, resolution_note = self._pi_band_components(
                            values, cadence, minimum_period, maximum_period
                        )
                        for component_index, label in enumerate(labels):
                            line = axis.plot(
                                times, filtered[:, component_index],
                                linewidth=0.9, label=label
                            )[0]
                            component_artists[label].append(line)
                        axis.legend(
                            loc="upper right", ncol=3,
                            fontsize=axis.yaxis.label.get_size(),
                        )
                        axis.set_title(f"{band_name}: {resolution_note}")
                    except ValueError as exc:
                        axis.text(
                            0.5, 0.5, str(exc), transform=axis.transAxes,
                            ha="center", va="center", wrap=True
                        )
                        nominal = (
                            f">{minimum_period:g} s" if maximum_period is None
                            else f"{minimum_period:g}–{maximum_period:g} s"
                        )
                        axis.set_title(f"{band_name}: {nominal}")
                    axis.set_ylabel("dB (nT)")
                    axis.grid(True, alpha=0.25)
                    axis.tick_params(labelbottom=False)

                duration = float((times[-1] - times[0]) / np.timedelta64(1, "s"))
                periods = self._period_grid(
                    cadence, duration,
                    self.SCALOGRAM_PERIOD_RANGE[0],
                    self.SCALOGRAM_PERIOD_RANGE[1],
                )
                h_power = self._horizontal_wavelet_power(
                    values[:, :2], cadence, periods
                )
                mesh = self._draw_scalogram(
                    axes[4], times, periods, h_power, values[:, :2], cadence
                )
                self._configure_scalogram_axis(axes[4], visible_max_s=600.0)
                axes[4].set_title("H wavelet scalogram")
                axes[4].set_xlabel("UTC (HH:MM)")
                axes[4].set_xlim(times[0], times[-1])
                self._configure_time_axis(axes[4])
                figure.colorbar(
                    mesh, ax=axes[4], pad=0.015, label="Relative wavelet power (dB)"
                )
                figure.suptitle(
                    f"{code} Pi pulsation analysis ({coordinate_name}; "
                    f"{labels[0]}/{labels[1]}/H)\n"
                    f"{self._format_gui_time(start)} to "
                    f"{self._format_gui_time(end)} UTC",
                    fontsize=13,
                )
                has_global_legend = self._shared_figure_legend(figure, axes)
                figure.tight_layout(
                    rect=(0, 0, 1, 0.90 if has_global_legend else 0.98)
                )
                self._new_figure_window(
                    f"Pi pulsation analysis — {code}",
                    figure,
                    f"mag_{code}_pi_pulsation_analysis.png",
                    geometry="1450x950",
                    cursor_axes=axes,
                    scalogram_cursor_data={axes[4]: (times, periods, h_power)},
                    component_artists=component_artists,
                    export_callback=lambda selected=selected, start=start, end=end: (
                        self._export_pulsation_band_data("pi", selected, start, end)
                    ),
                )
            except Exception as exc:
                failures.append(f"{code}: {exc}")

        successful = len(selected) - len(failures)
        self.pi2_status_var.set(
            f"Pi pulsation figures created for {successful}/{len(selected)} selected stations."
        )
        if failures:
            viewer.messagebox.showwarning(
                "Some Pi analyses failed", "\n\n".join(failures[:10])
            )

    def show_pc_pulsation_analysis(self) -> None:
        if self.data is None:
            viewer.messagebox.showinfo(
                "PC pulsation analysis", "Open or download a magnetic data file first."
            )
            return
        if not self.selected_station_indices:
            viewer.messagebox.showinfo(
                "PC pulsation analysis", "Select one or more stations first."
            )
            return
        try:
            start, end = self._plot_interval()
            self._require_scipy()
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("PC pulsation analysis", str(exc))
            return

        selected = sorted(self.selected_station_indices)
        failures = []
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            self.pi2_status_var.set(
                f"Computing PC bands for {code} ({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                times, values, cadence, labels, coordinate_name = (
                    self._prepare_station_timeseries(
                        station_index,
                        start,
                        end,
                        include_horizontal_magnitude=True,
                    )
                )
                figure = Figure(figsize=(14, 12), dpi=100)
                axes = [figure.add_subplot(6, 1, 1)]
                axes.extend(
                    figure.add_subplot(6, 1, row, sharex=axes[0])
                    for row in range(2, 7)
                )
                component_artists = {label: [] for label in labels}
                for component_index, label in enumerate(labels):
                    line = axes[0].plot(
                        times, values[:, component_index], linewidth=0.8, label=label
                    )[0]
                    component_artists[label].append(line)
                axes[0].set_title("Magnetic perturbation components")
                axes[0].set_ylabel("dB (nT)")
                axes[0].legend(
                    loc="upper right", ncol=3,
                    fontsize=axes[0].yaxis.label.get_size(),
                )
                axes[0].grid(True, alpha=0.25)
                axes[0].tick_params(labelbottom=False)
                for axis, (band_name, minimum_period, maximum_period) in zip(
                    axes[1:5], self.PC_BANDS
                ):
                    try:
                        filtered = self._bandpass_components(
                            values, cadence, minimum_period, maximum_period
                        )
                        for component_index, label in enumerate(labels):
                            line = axis.plot(
                                times,
                                filtered[:, component_index],
                                linewidth=0.9,
                                label=label,
                            )[0]
                            component_artists[label].append(line)
                        axis.legend(
                            loc="upper right", ncol=3,
                            fontsize=axis.yaxis.label.get_size(),
                        )
                    except ValueError as exc:
                        axis.text(
                            0.5,
                            0.5,
                            str(exc),
                            transform=axis.transAxes,
                            ha="center",
                            va="center",
                            wrap=True,
                        )
                    axis.set_ylabel("dB (nT)")
                    axis.set_title(
                        f"{band_name}: {minimum_period:g}–{maximum_period:g} s"
                    )
                    axis.grid(True, alpha=0.25)
                    axis.tick_params(labelbottom=False)

                duration = float((times[-1] - times[0]) / np.timedelta64(1, "s"))
                periods = self._period_grid(
                    cadence,
                    duration,
                    self.SCALOGRAM_PERIOD_RANGE[0],
                    750.0,
                )
                wavelet_power = self._horizontal_wavelet_power(
                    values[:, :2], cadence, periods
                )
                mesh = self._draw_scalogram(
                    axes[5], times, periods, wavelet_power, values[:, :2], cadence
                )
                self._configure_scalogram_axis(
                    axes[5], visible_max_s=750.0, multiline_labels=True
                )
                axes[5].set_xlabel("UTC (HH:MM)")
                axes[5].set_title("H wavelet scalogram")
                axes[5].set_xlim(times[0], times[-1])
                self._configure_time_axis(axes[5])
                figure.colorbar(
                    mesh,
                    ax=axes[5],
                    pad=0.015,
                    label="Relative wavelet power (dB)",
                )
                figure.suptitle(
                    f"{code} PC pulsation analysis ({coordinate_name}; "
                    f"{labels[0]}/{labels[1]}/H)\n"
                    f"{self._format_gui_time(start)} to "
                    f"{self._format_gui_time(end)} UTC",
                    fontsize=13,
                )
                figure.tight_layout(rect=(0, 0, 1, 0.96))
                self._new_figure_window(
                    f"PC pulsation analysis — {code}",
                    figure,
                    f"mag_{code}_pc_pulsation_analysis.png",
                    geometry="1450x950",
                    cursor_axes=axes,
                    scalogram_cursor_data={
                        axes[5]: (times, periods, wavelet_power)
                    },
                    component_artists=component_artists,
                    export_callback=lambda selected=selected, start=start, end=end: (
                        self._export_pulsation_band_data(
                            "pc", selected, start, end
                        )
                    ),
                )
            except Exception as exc:
                failures.append(f"{code}: {exc}")

        successful = len(selected) - len(failures)
        self.pi2_status_var.set(
            f"PC pulsation figures created for {successful}/{len(selected)} "
            "selected stations."
        )
        if failures:
            viewer.messagebox.showwarning(
                "Some PC analyses failed", "\n\n".join(failures[:10])
            )

    def show_total_ulf_wave_power_map(
        self,
        method: str = ULF_METHOD_BROADBAND,
    ) -> None:
        """Map either broadband 5--600 s power or the Morlet Pc2--Pc5 sum."""
        if self.data is None:
            viewer.messagebox.showinfo(
                "ULF bandpass power", "Open or download a magnetic data file first."
            )
            return
        method = str(method).strip().lower()
        if method not in {self.ULF_METHOD_BROADBAND, self.ULF_METHOD_MORLET}:
            method = self.ULF_METHOD_BROADBAND
        selected = [
            int(index)
            for index in sorted(self.selected_station_indices)
            if np.isfinite(self.data.glat[int(index)])
            and np.isfinite(self.data.glon[int(index)])
        ]
        if not selected:
            viewer.messagebox.showinfo(
                "ULF bandpass power",
                "Select one or more stations first. Use Select all stations to analyze every station.",
            )
            return
        if not self._confirm_small_region_map_analysis(
            "ULF bandpass power", selected
        ):
            self.pi2_status_var.set("ULF bandpass power analysis cancelled.")
            return
        try:
            start, end = self._plot_interval()
            self._require_scipy()
        except (ValueError, RuntimeError) as exc:
            viewer.messagebox.showerror("ULF bandpass power", str(exc))
            return

        valid_indices: list[int] = []
        map_values: list[float] = []
        method_notes: list[str] = []
        failures: list[str] = []
        station_count = len(selected)
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            method_label = (
                "Morlet Pc2-Pc5"
                if method == self.ULF_METHOD_MORLET
                else "5-600 s bandpass"
            )
            self.pi2_status_var.set(
                f"Computing {method_label} power for {code} ({number}/{station_count})…"
            )
            self.root.update_idletasks()
            try:
                products = self._station_ulf_products(station_index, start, end)
                if method == self.ULF_METHOD_MORLET:
                    linear_series = np.asarray(
                        products["morlet_total_power"], dtype=float
                    )
                    mean_linear = float(np.nanmean(linear_series))
                    mean_power = (
                        float(np.log10(mean_linear))
                        if np.isfinite(mean_linear) and mean_linear > 0.0
                        else np.nan
                    )
                    note = str(products["morlet_note"])
                else:
                    series = np.asarray(products["broadband_power"], dtype=float)
                    mean_power = float(np.nanmean(series))
                    note = str(products["broadband_note"])
                if np.isfinite(mean_power):
                    if method == self.ULF_METHOD_BROADBAND and mean_power <= 0.0:
                        continue
                    valid_indices.append(station_index)
                    map_values.append(mean_power)
                    method_notes.append(note)
            except Exception as exc:
                failures.append(f"{code}: {exc}")

        if not valid_indices:
            self.pi2_status_var.set("ULF bandpass power calculation failed.")
            viewer.messagebox.showerror(
                "ULF bandpass power",
                "No station produced finite wave power.\n\n"
                + "\n\n".join(failures[:8]),
            )
            return

        display_values = np.asarray(map_values, dtype=float)
        lats = np.asarray(self.data.glat[valid_indices], dtype=float)
        lons = np.asarray(
            viewer.normalize_longitude(self.data.glon[valid_indices]), dtype=float
        )
        center_lon, relative_lons, _ = viewer.choose_longitude_window(lons)

        if method == self.ULF_METHOD_MORLET:
            low = float(np.nanpercentile(display_values, 5.0))
            high = float(np.nanpercentile(display_values, 95.0))
            if not np.isfinite(low):
                low = float(np.nanmin(display_values))
            if not np.isfinite(high) or high <= low:
                high = float(np.nanmax(display_values))
            if high <= low:
                high = low + 1.0e-6
            norm = mpl.colors.Normalize(vmin=low, vmax=high)
            normalized = np.clip((display_values - low) / (high - low), 0.0, 1.0)
            colorbar_label = (
                "Mean Morlet-integrated Pc2-Pc5 power [log10(nT²)]"
            )
            map_title = (
                "ULF Morlet-integrated wave power as in SuperMAG "
                "Pc2 + Pc3 + Pc4 + Pc5 (log10 power)"
            )
            window_title = "ULF power map from Morlet-integrated wave power as in SuperMAG "
            default_png = "mag_supermag_method_equivalent_ulf_power_map.png"
        else:
            positive = display_values[np.isfinite(display_values) & (display_values > 0.0)]
            low = float(np.nanpercentile(positive, 5.0))
            high = float(np.nanpercentile(positive, 95.0))
            if not np.isfinite(low) or low <= 0.0:
                low = float(np.nanmin(positive))
            if not np.isfinite(high) or high <= low:
                high = float(np.nanmax(positive))
            if high <= low:
                high = low * 1.001
            norm = LogNorm(vmin=low, vmax=high)
            normalized = np.clip(
                (np.log10(display_values) - np.log10(low))
                / max(np.log10(high) - np.log10(low), 1.0e-12),
                0.0,
                1.0,
            )
            colorbar_label = (
                "Mean horizontal 5-600 s bandpass power (nT²; logarithmic scale)"
            )
            map_title = "Horizontal bandpass power over 5–600 s"
            window_title = "Horizontal bandpass power over 5–600 s"
            default_png = "mag_horizontal_bandpass_power_5_600s_map.png"

        bubble_sizes = 45.0 + 360.0 * np.sqrt(normalized)

        window = viewer.tk.Toplevel(self.root)
        window.title(window_title)
        window.geometry("1250x820")
        window.minsize(900, 620)
        self._plot_windows.append(window)

        top = viewer.ttk.Frame(window, padding=5)
        top.pack(fill=viewer.tk.X)
        selection_status = viewer.tk.StringVar(
            value="No map stations selected. Left-click bubbles to select; double-click for station detail."
        )
        viewer.ttk.Label(top, textvariable=selection_status).pack(side=viewer.tk.LEFT)

        figure = Figure(figsize=(12, 7.5), dpi=100)
        if viewer.HAS_CARTOPY:
            projection = viewer.ccrs.PlateCarree(central_longitude=center_lon)
            axis = figure.add_subplot(111, projection=projection)
            axis.add_feature(viewer.cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
            axis.add_feature(viewer.cfeature.OCEAN, facecolor="white")
            axis.add_feature(viewer.cfeature.COASTLINE, linewidth=0.7)
            axis.add_feature(viewer.cfeature.BORDERS, linewidth=0.5, linestyle=":")
            axis.add_feature(viewer.cfeature.LAKES, alpha=0.45)
            grid = axis.gridlines(
                crs=viewer.ccrs.PlateCarree(), draw_labels=True,
                linewidth=0.45, alpha=0.45, linestyle="--",
            )
            grid.top_labels = False
            grid.right_labels = False
            rel_min = float(np.nanmin(relative_lons))
            rel_max = float(np.nanmax(relative_lons))
            lat_min = float(np.nanmin(lats))
            lat_max = float(np.nanmax(lats))
            axis.set_extent(
                [
                    max(-180.0, rel_min - 6.0), min(180.0, rel_max + 6.0),
                    max(-90.0, lat_min - 4.0), min(90.0, lat_max + 4.0),
                ],
                crs=projection,
            )
            scatter = axis.scatter(
                lons, lats, s=bubble_sizes, c=display_values,
                cmap="viridis", norm=norm, edgecolors="black", linewidths=0.7,
                alpha=0.85, picker=7, transform=viewer.ccrs.PlateCarree(), zorder=12,
            )
            selected_scatter = axis.scatter(
                [], [], s=125, c="red", marker="x", linewidths=2.0,
                transform=viewer.ccrs.PlateCarree(), zorder=20,
            )
            selection_x = lons
        else:
            axis = figure.add_subplot(111)
            scatter = axis.scatter(
                relative_lons, lats, s=bubble_sizes, c=display_values,
                cmap="viridis", norm=norm, edgecolors="black", linewidths=0.7,
                alpha=0.85, picker=7, zorder=12,
            )
            selected_scatter = axis.scatter(
                [], [], s=125, c="red", marker="x", linewidths=2.0, zorder=20
            )
            selection_x = relative_lons
            axis.set_xlabel(f"Longitude relative to {center_lon:.1f}°")
            axis.set_ylabel("Geographic latitude")
            axis.grid(True, alpha=0.3)
            axis.set_xlim(
                float(np.nanmin(relative_lons)) - 5.0,
                float(np.nanmax(relative_lons)) + 5.0,
            )
            axis.set_ylim(float(np.nanmin(lats)) - 4.0, float(np.nanmax(lats)) + 4.0)

        unique_notes = list(dict.fromkeys(method_notes))
        note_display = unique_notes[0] if len(unique_notes) == 1 else "station-dependent resolved bands"
        axis.set_title(
            f"{map_title}\n"
            f"{self._format_gui_time(start)} to {self._format_gui_time(end)} UTC"
        )
        figure.colorbar(scatter, ax=axis, pad=0.02, label=colorbar_label)
        figure.tight_layout()

        selected_local_indices: set[int] = set()

        def update_map_selection() -> None:
            ordered = sorted(selected_local_indices)
            if ordered:
                offsets = np.column_stack((selection_x[ordered], lats[ordered]))
            else:
                offsets = np.empty((0, 2), dtype=float)
            selected_scatter.set_offsets(offsets)
            codes = [str(self.data.station_codes[valid_indices[index]]) for index in ordered]
            if codes:
                preview = ", ".join(codes[:8])
                if len(codes) > 8:
                    preview += f", … (+{len(codes) - 8})"
                selection_status.set(f"Selected {len(codes)} station(s): {preview}")
            else:
                selection_status.set(
                    "No map stations selected. Left-click bubbles to select; double-click for station detail."
                )
            canvas.draw_idle()

        def plot_selected_map_stations() -> None:
            if not selected_local_indices:
                viewer.messagebox.showinfo(
                    "Multi-station ULF power",
                    "Select one or more station bubbles on the map first.",
                )
                return
            station_indices = [valid_indices[index] for index in sorted(selected_local_indices)]
            self.plot_multi_station_ulf_power(
                station_indices, start, end, initial_method=method
            )

        def clear_map_selection() -> None:
            selected_local_indices.clear()
            update_map_selection()

        viewer.ttk.Button(
            top, text="Remove selection", command=clear_map_selection
        ).pack(side=viewer.tk.RIGHT, padx=(5, 0))
        viewer.ttk.Button(
            top, text="Plot multi-station time series", command=plot_selected_map_stations
        ).pack(side=viewer.tk.RIGHT, padx=(5, 0))
        viewer.ttk.Button(
            top, text="Save map PNG…",
            command=lambda: self.save_figure_png(figure, default_png),
        ).pack(side=viewer.tk.RIGHT)

        container = viewer.ttk.Frame(window)
        container.pack(fill=viewer.tk.BOTH, expand=True)
        canvas = FigureCanvasTkAgg(figure, master=container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)

        def on_pick(event) -> None:
            if event.artist is not scatter or not len(event.ind):
                return
            local_index = int(event.ind[0])
            if not 0 <= local_index < len(valid_indices):
                return
            if getattr(event.mouseevent, "dblclick", False):
                self.open_station_ulf_power_figure(
                    valid_indices[local_index], start, end, initial_method=method
                )
                return
            if local_index in selected_local_indices:
                selected_local_indices.remove(local_index)
            else:
                selected_local_indices.add(local_index)
            update_map_selection()

        canvas.mpl_connect("pick_event", on_pick)

        status = (
            f"Computed {len(valid_indices)} station(s); {len(failures)} failed or lacked "
            f"resolvable data. {note_display}."
        )
        viewer.ttk.Label(window, text=status, padding=4).pack(fill=viewer.tk.X)
        self.pi2_status_var.set(status)

        def close_window() -> None:
            try:
                self._plot_windows.remove(window)
            except ValueError:
                pass
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)

    def _station_ulf_power_series(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
        method: str = ULF_METHOD_BROADBAND,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, str], str, str]:
        """Return the selected ULF time series without changing its units.

        Broadband mode returns the running 5--600 s Butterworth-bandpass power.
        Morlet mode returns the scale-integrated Pc2+Pc3+Pc4+Pc5 power.  Log
        display is handled by the plotting layer so exports retain linear nT^2.
        """
        products = self._station_ulf_products(station_index, start, end)
        selected_method = str(method).strip().lower()
        if selected_method == self.ULF_METHOD_MORLET:
            series = np.asarray(products["morlet_total_power"], dtype=float)
            note = str(products["morlet_note"])
        else:
            series = np.asarray(products["broadband_power"], dtype=float)
            note = str(products["broadband_note"])
        return (
            np.asarray(products["times"]),
            series,
            tuple(products["labels"]),
            str(products["coordinate_name"]),
            note,
        )

    def plot_multi_station_ulf_power(
        self,
        station_indices: list[int],
        start: datetime,
        end: datetime,
        initial_method: str = ULF_METHOD_BROADBAND,
    ) -> None:
        """Plot selectable broadband or Morlet Pc2--Pc5 station power series."""
        if self.data is None or not station_indices:
            return
        initial_method = str(initial_method).strip().lower()
        if initial_method not in {self.ULF_METHOD_BROADBAND, self.ULF_METHOD_MORLET}:
            initial_method = self.ULF_METHOD_BROADBAND

        figure = Figure(
            figsize=(14, max(6.0, 2.25 * len(station_indices) + 1.0)), dpi=100
        )
        axes = [figure.add_subplot(len(station_indices), 1, 1)]
        axes.extend(
            figure.add_subplot(len(station_indices), 1, row, sharex=axes[0])
            for row in range(2, len(station_indices) + 1)
        )

        successful = 0
        axis_records: list[dict[str, Any]] = []
        available_starts: list[datetime] = []
        available_ends: list[datetime] = []
        for axis, station_index in zip(axes, station_indices):
            code = str(self.data.station_codes[int(station_index)])
            record: dict[str, Any] = {
                "axis": axis, "code": code, "station_index": int(station_index),
                "success": False,
            }
            try:
                products = self._station_ulf_products(station_index, start, end)
                record.update({"success": True, "products": products})
                times = np.asarray(products["times"])
                available_starts.append(self._datetime64_to_datetime(times[0]))
                available_ends.append(self._datetime64_to_datetime(times[-1]))
                successful += 1
            except Exception as exc:
                record["error"] = str(exc)
            axis_records.append(record)

        available_start = min(available_starts) if available_starts else start
        available_end = max(available_ends) if available_ends else end
        displayed_interval = {"start": start, "end": end}

        window = viewer.tk.Toplevel(self.root)
        window.title(
            f"Multi-station ULF wave power — {successful}/{len(station_indices)} stations"
        )
        window.geometry("1550x980")
        window.minsize(1080, 680)
        self._plot_windows.append(window)

        broad_var = viewer.tk.BooleanVar(
            value=initial_method == self.ULF_METHOD_BROADBAND
        )
        morlet_total_var = viewer.tk.BooleanVar(
            value=initial_method == self.ULF_METHOD_MORLET
        )
        log_y_state = {"enabled": initial_method == self.ULF_METHOD_MORLET}
        pc_vars = {
            name: viewer.tk.BooleanVar(value=False) for name, _, _ in self.PC_BANDS
        }

        action_row = viewer.ttk.Frame(window, padding=5)
        action_row.pack(fill=viewer.tk.X)
        station_codes = "_".join(
            str(self.data.station_codes[index]) for index in station_indices[:6]
        )
        viewer.ttk.Button(
            action_row,
            text="Save figure PNG…",
            command=lambda: self.save_figure_png(
                figure, f"multi_station_ulf_power_{station_codes}.png"
            ),
        ).pack(side=viewer.tk.RIGHT)

        time_start_var = viewer.tk.StringVar(value=self._format_gui_time(start))
        time_end_var = viewer.tk.StringVar(value=self._format_gui_time(end))
        time_status_var = viewer.tk.StringVar(
            value=(
                f"Available plotted data: {self._format_gui_time(available_start)} to "
                f"{self._format_gui_time(available_end)} UTC"
            )
        )
        time_controls = viewer.ttk.LabelFrame(
            window, text="Displayed time range (UTC)", padding=5
        )
        time_controls.pack(fill=viewer.tk.X, padx=5, pady=(0, 5))
        viewer.ttk.Label(time_controls, text="Start").grid(row=0, column=0, sticky="w")
        start_entry = viewer.ttk.Entry(time_controls, textvariable=time_start_var, width=21)
        start_entry.grid(row=0, column=1, sticky="w", padx=(4, 10))
        viewer.ttk.Label(time_controls, text="End").grid(row=0, column=2, sticky="w")
        end_entry = viewer.ttk.Entry(time_controls, textvariable=time_end_var, width=21)
        end_entry.grid(row=0, column=3, sticky="w", padx=(4, 10))

        body = viewer.ttk.Frame(window)
        body.pack(fill=viewer.tk.BOTH, expand=True)
        y_outer = viewer.ttk.LabelFrame(body, text="Y-axis controls", padding=4)
        y_outer.pack(side=viewer.tk.LEFT, fill=viewer.tk.Y, padx=(5, 2), pady=(0, 5))
        y_canvas = viewer.tk.Canvas(y_outer, width=355, highlightthickness=0)
        y_scrollbar = viewer.ttk.Scrollbar(
            y_outer, orient=viewer.tk.VERTICAL, command=y_canvas.yview
        )
        y_canvas.configure(yscrollcommand=y_scrollbar.set)
        y_scrollbar.pack(side=viewer.tk.RIGHT, fill=viewer.tk.Y)
        y_canvas.pack(side=viewer.tk.LEFT, fill=viewer.tk.BOTH, expand=True)
        y_inner = viewer.ttk.Frame(y_canvas)
        y_window_id = y_canvas.create_window((0, 0), window=y_inner, anchor="nw")
        y_inner.bind(
            "<Configure>", lambda _event=None: y_canvas.configure(scrollregion=y_canvas.bbox("all"))
        )
        y_canvas.bind(
            "<Configure>", lambda event: y_canvas.itemconfigure(y_window_id, width=event.width)
        )

        canvas_container = viewer.ttk.Frame(body)
        canvas_container.pack(
            side=viewer.tk.LEFT, fill=viewer.tk.BOTH, expand=True,
            padx=(2, 5), pady=(0, 5),
        )
        canvas = FigureCanvasTkAgg(figure, master=canvas_container)
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, canvas_container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)

        y_limit_controls: list[dict[str, Any]] = []
        log_button_holder: dict[str, Any] = {}

        def update_title() -> None:
            figure.suptitle(
                f"{self._format_gui_time(displayed_interval['start'])} to "
                f"{self._format_gui_time(displayed_interval['end'])} UTC",
                fontsize=13,
            )

        def update_y_control_values() -> None:
            for control, record in zip(y_limit_controls, axis_records):
                if not record.get("success"):
                    continue
                low, high = control["axis"].get_ylim()
                control["low_var"].set(f"{low:.6g}")
                control["high_var"].set(f"{high:.6g}")

        def refresh_plots(auto_y: bool = True) -> None:
            for row_index, record in enumerate(axis_records):
                axis = record["axis"]
                axis.clear()
                code = record["code"]
                if not record.get("success"):
                    axis.text(
                        0.5, 0.5, record.get("error", "ULF calculation failed"),
                        transform=axis.transAxes, ha="center", va="center", wrap=True,
                    )
                    axis.set_ylabel(f"{code}\nULF power")
                else:
                    products = record["products"]
                    times = np.asarray(products["times"])
                    plotted = 0
                    if broad_var.get():
                        broad_series = np.asarray(
                            products["broadband_power"], dtype=float
                        )
                        if log_y_state["enabled"]:
                            broad_series = self._positive_log10(broad_series)
                        axis.plot(
                            times, broad_series, linewidth=1.0,
                            label="Instantaneous 5–600 s broad-band power",
                        )
                        plotted += 1
                    if morlet_total_var.get():
                        total = np.asarray(products["morlet_total_power"], dtype=float)
                        display_total = (
                            self._positive_log10(total)
                            if log_y_state["enabled"] else total
                        )
                        axis.plot(
                            times, display_total, linewidth=1.05,
                            label="Morlet Pc2+Pc3+Pc4+Pc5"
                        )
                        plotted += 1
                    for name, _, _ in self.PC_BANDS:
                        if not pc_vars[name].get():
                            continue
                        band_series = np.asarray(
                            products["morlet_band_power"][name], dtype=float
                        )
                        if log_y_state["enabled"]:
                            band_series = self._positive_log10(band_series)
                        axis.plot(
                            times, band_series, linewidth=0.9,
                            label=f"Morlet {name}",
                        )
                        plotted += 1
                    axis.set_ylabel(
                        f"{code}\nULF power\n"
                        + ("log10(nT²)" if log_y_state["enabled"] else "(nT²)")
                    )
                    if not plotted:
                        axis.text(
                            0.5, 0.5, "Select one or more power series",
                            transform=axis.transAxes, ha="center", va="center",
                        )
                    axis.set_xlim(
                        displayed_interval["start"], displayed_interval["end"]
                    )
                # "Log y" means the plotted ordinate is explicitly log10(power),
                # matching the requested SuperMAG-style display rather than merely
                # changing Matplotlib tick spacing.
                axis.set_yscale("linear")
                axis.grid(True, alpha=0.3)
                if row_index != len(axes) - 1:
                    axis.tick_params(labelbottom=False)
                if auto_y and record.get("success"):
                    axis.relim(visible_only=True)
                    axis.autoscale(enable=True, axis="y", tight=False)

            axes[-1].set_xlabel("UTC (HH:MM)")
            self._configure_time_axis(axes[-1])
            axes[-1].set_xlim(displayed_interval["start"], displayed_interval["end"])
            update_title()
            has_global_legend = self._shared_figure_legend(figure, axes)
            figure.tight_layout(
                rect=(0, 0, 1, 0.90 if has_global_legend else 0.98)
            )
            self._align_time_series_ticks(figure)
            update_y_control_values()
            self._attach_time_value_cursor(canvas, axes)
            canvas.draw_idle()

        def parsed_display_interval() -> tuple[datetime, datetime]:
            new_start = self._parse_gui_datetime(time_start_var.get(), "Displayed start")
            new_end = self._parse_gui_datetime(time_end_var.get(), "Displayed end")
            if new_end <= new_start:
                raise ValueError("Displayed end time must be later than displayed start time.")
            if new_end < available_start or new_start > available_end:
                raise ValueError("The entered time range does not overlap the plotted ULF data.")
            return new_start, new_end

        def apply_time_range(_event=None) -> None:
            try:
                new_start, new_end = parsed_display_interval()
            except ValueError as exc:
                viewer.messagebox.showerror(
                    "Multi-station ULF time range", str(exc), parent=window
                )
                return
            displayed_interval["start"] = new_start
            displayed_interval["end"] = new_end
            time_status_var.set(
                f"Displayed: {self._format_gui_time(new_start)} to "
                f"{self._format_gui_time(new_end)} UTC"
            )
            refresh_plots(auto_y=False)

        def reset_time_range() -> None:
            time_start_var.set(self._format_gui_time(start))
            time_end_var.set(self._format_gui_time(end))
            apply_time_range()

        viewer.ttk.Button(
            time_controls, text="Apply time range", command=apply_time_range
        ).grid(row=0, column=4, sticky="ew", padx=(0, 5))
        viewer.ttk.Button(time_controls, text="Reset", command=reset_time_range).grid(
            row=0, column=5, sticky="ew"
        )
        viewer.ttk.Label(time_controls, textvariable=time_status_var).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(4, 0)
        )
        start_entry.bind("<Return>", apply_time_range)
        end_entry.bind("<Return>", apply_time_range)

        def export_current_range() -> None:
            try:
                export_start, export_end = parsed_display_interval()
            except ValueError as exc:
                viewer.messagebox.showerror(
                    "Multi-station ULF export", str(exc), parent=window
                )
                return
            self._export_multi_station_ulf_data(
                list(station_indices), export_start, export_end
            )

        def load_official_reference() -> None:
            if self._load_official_supermag_ulf_reference_dialog(
                window, list(station_indices)
            ):
                refresh_plots(auto_y=False)

        def show_comparison_curves() -> None:
            comparison = Figure(
                figsize=(14, max(6.0, 2.4 * len(axis_records))), dpi=100
            )
            comp_axes = [comparison.add_subplot(len(axis_records), 1, 1)]
            comp_axes.extend(
                comparison.add_subplot(len(axis_records), 1, row, sharex=comp_axes[0])
                for row in range(2, len(axis_records) + 1)
            )
            for row_index, (axis, record) in enumerate(zip(comp_axes, axis_records)):
                code = record["code"]
                if record.get("success"):
                    products = record["products"]
                    times = np.asarray(products["times"])
                    axis.plot(
                        times, self._positive_log10(products["broadband_power"]),
                        label="Instantaneous 5–600 s broad-band",
                    )
                    axis.plot(
                        times, self._positive_log10(products["butterworth_pc_sum_power"]),
                        label="Separate Butterworth Pc2+Pc3+Pc4+Pc5",
                    )
                    axis.plot(
                        times, self._positive_log10(products["morlet_total_power"]),
                        label="Morlet Pc2+Pc3+Pc4+Pc5",
                    )
                    reference = self._official_supermag_reference_for_station(code)
                    if reference is not None:
                        official_times = np.asarray(reference["times"])
                        mask = (
                            (official_times >= np.datetime64(displayed_interval["start"], "ns"))
                            & (official_times <= np.datetime64(displayed_interval["end"], "ns"))
                        )
                        axis.plot(
                            official_times[mask],
                            np.asarray(reference["total_log10"])[mask],
                            label="Official SuperMAG Pc2+Pc3+Pc4+Pc5",
                        )
                    else:
                        axis.text(
                            0.99, 0.95, "Official reference not loaded",
                            transform=axis.transAxes, ha="right", va="top", fontsize=8,
                        )
                    axis.set_yscale("linear")
                    axis.set_xlim(displayed_interval["start"], displayed_interval["end"])
                    axis.legend(
                        loc="upper right", ncol=2,
                        fontsize=axis.yaxis.label.get_size(),
                    )
                else:
                    axis.text(
                        0.5, 0.5, record.get("error", "ULF calculation failed"),
                        transform=axis.transAxes, ha="center", va="center", wrap=True,
                    )
                axis.set_ylabel(f"{code}\nlog10 power\n(nT²)")
                axis.grid(True, alpha=0.3)
                if row_index != len(comp_axes) - 1:
                    axis.tick_params(labelbottom=False)
            comp_axes[-1].set_xlabel("UTC (HH:MM)")
            self._configure_time_axis(comp_axes[-1])
            comparison.suptitle(
                "ULF method comparison: Instantaneous broad-band, separate Butterworth Pc bands, \n"
                "Morlet Pc bands, and official SuperMAG reference (if imported)",
                fontsize=12,
            )
            has_global_legend = self._shared_figure_legend(
                comparison, comp_axes
            )
            comparison.tight_layout(
                rect=(0, 0, 1, 0.90 if has_global_legend else 0.98)
            )
            self._new_figure_window(
                "ULF method comparison",
                comparison,
                "ulf_method_comparison.png",
                geometry="1500x950",
                cursor_axes=comp_axes,
            )

        viewer.ttk.Button(
            action_row, text="Export displayed-range data…", command=export_current_range
        ).pack(side=viewer.tk.RIGHT, padx=(0, 5))
        viewer.ttk.Button(
            action_row, text="Show four-method comparison", command=show_comparison_curves
        ).pack(side=viewer.tk.RIGHT, padx=(0, 5))
        viewer.ttk.Button(
            action_row, text="Load official SuperMAG ULF NetCDF…", command=load_official_reference
        ).pack(side=viewer.tk.RIGHT, padx=(0, 5))
        viewer.ttk.Label(
            action_row,
            text="Local calculations use one hour of context on each side when available.",
        ).pack(side=viewer.tk.LEFT)

        viewer.ttk.Label(y_inner, text="Station").grid(
            row=0, column=0, sticky="w", padx=(2, 4)
        )
        viewer.ttk.Label(y_inner, text="Y min").grid(
            row=0, column=1, sticky="w", padx=2
        )
        viewer.ttk.Label(y_inner, text="Y max").grid(
            row=0, column=2, sticky="w", padx=2
        )

        def apply_y_limits(control: dict[str, Any], _event=None) -> None:
            axis = control["axis"]
            code = control["code"]
            low_text = control["low_var"].get().strip()
            high_text = control["high_var"].get().strip()
            try:
                current_low, current_high = axis.get_ylim()
                low = float(low_text) if low_text else float(current_low)
                high = float(high_text) if high_text else float(current_high)
                if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                    raise ValueError
            except ValueError:
                viewer.messagebox.showerror(
                    "ULF y-axis limits",
                    f"{code}: enter finite values with Y min < Y max.",
                    parent=window,
                )
                return
            axis.set_ylim(low, high)
            control["low_var"].set(f"{low:.6g}")
            control["high_var"].set(f"{high:.6g}")
            canvas.draw_idle()

        def auto_y_limits(control: dict[str, Any]) -> None:
            axis = control["axis"]
            axis.set_autoscaley_on(True)
            axis.relim(visible_only=True)
            axis.autoscale(enable=True, axis="y", tight=False)
            low, high = axis.get_ylim()
            control["low_var"].set(f"{low:.6g}")
            control["high_var"].set(f"{high:.6g}")
            canvas.draw_idle()

        for row, record in enumerate(axis_records, start=1):
            axis = record["axis"]
            low_var = viewer.tk.StringVar(value="")
            high_var = viewer.tk.StringVar(value="")
            control = {
                "axis": axis, "code": record["code"],
                "low_var": low_var, "high_var": high_var,
            }
            y_limit_controls.append(control)
            viewer.ttk.Label(y_inner, text=record["code"]).grid(
                row=row, column=0, sticky="w", padx=(2, 4), pady=2
            )
            low_entry = viewer.ttk.Entry(y_inner, textvariable=low_var, width=10)
            low_entry.grid(row=row, column=1, sticky="ew", padx=2, pady=2)
            high_entry = viewer.ttk.Entry(y_inner, textvariable=high_var, width=10)
            high_entry.grid(row=row, column=2, sticky="ew", padx=2, pady=2)
            apply_button = viewer.ttk.Button(
                y_inner, text="Apply", command=lambda item=control: apply_y_limits(item)
            )
            apply_button.grid(row=row, column=3, sticky="ew", padx=2, pady=2)
            auto_button = viewer.ttk.Button(
                y_inner, text="Auto", command=lambda item=control: auto_y_limits(item)
            )
            auto_button.grid(row=row, column=4, sticky="ew", padx=(2, 4), pady=2)
            low_entry.bind(
                "<Return>", lambda event, item=control: apply_y_limits(item, event)
            )
            high_entry.bind(
                "<Return>", lambda event, item=control: apply_y_limits(item, event)
            )
            if not record.get("success"):
                for widget in (low_entry, high_entry, apply_button, auto_button):
                    widget.configure(state="disabled")

        def auto_all_y_limits() -> None:
            for control, record in zip(y_limit_controls, axis_records):
                if record.get("success"):
                    auto_y_limits(control)

        separator_row = len(axis_records) + 1
        viewer.ttk.Separator(y_inner, orient=viewer.tk.HORIZONTAL).grid(
            row=separator_row, column=0, columnspan=5, sticky="ew", pady=(6, 4)
        )
        viewer.ttk.Button(
            y_inner, text="Auto-scale all Y axes", command=auto_all_y_limits
        ).grid(
            row=separator_row + 1, column=0, columnspan=5,
            sticky="ew", padx=2, pady=(0, 4),
        )

        def update_log_button_text() -> None:
            button = log_button_holder.get("button")
            if button is not None:
                button.configure(
                    text=(
                        "Switch to linear y-axes"
                        if log_y_state["enabled"] else "Switch to log y-axes"
                    )
                )

        def toggle_log_y_axes() -> None:
            log_y_state["enabled"] = not log_y_state["enabled"]
            update_log_button_text()
            refresh_plots(auto_y=True)

        log_button = viewer.ttk.Button(
            y_inner, text="Switch to log y-axes", command=toggle_log_y_axes
        )
        log_button.grid(
            row=separator_row + 2, column=0, columnspan=5,
            sticky="ew", padx=2, pady=(0, 6),
        )
        log_button_holder["button"] = log_button
        update_log_button_text()

        method_frame = viewer.ttk.LabelFrame(
            y_inner, text="Power shown in all subplots", padding=4
        )
        method_frame.grid(
            row=separator_row + 3, column=0, columnspan=5,
            sticky="ew", padx=2, pady=(0, 6),
        )

        def series_changed() -> None:
            refresh_plots(auto_y=True)

        viewer.ttk.Checkbutton(
            method_frame,
            text="Instantaneous 5–600 s broad-band power",
            variable=broad_var,
            command=series_changed,
        ).pack(anchor="w")
        viewer.ttk.Checkbutton(
            method_frame,
            text="Morlet-integrated Pc2 + Pc3 + Pc4 + Pc5",
            variable=morlet_total_var,
            command=series_changed,
        ).pack(anchor="w")

        band_frame = viewer.ttk.Frame(method_frame, padding=(16, 2, 0, 0))
        band_frame.pack(fill=viewer.tk.X)
        viewer.ttk.Label(band_frame, text="Also show individual Morlet bands:").pack(anchor="w")
        for name, _, _ in self.PC_BANDS:
            widget = viewer.ttk.Checkbutton(
                band_frame,
                text=name,
                variable=pc_vars[name],
                command=series_changed,
            )
            widget.pack(side=viewer.tk.LEFT, padx=(0, 8))
        for column in (1, 2):
            y_inner.columnconfigure(column, weight=1)

        refresh_plots(auto_y=True)
        canvas.draw()

        def close_window() -> None:
            try:
                self._plot_windows.remove(window)
            except ValueError:
                pass
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)

    def open_station_ulf_power_figure(
        self,
        station_index: int,
        start: datetime,
        end: datetime,
        initial_method: str = ULF_METHOD_BROADBAND,
    ) -> None:
        """Open a station-level ULF method-comparison figure."""
        if self.data is None:
            return
        code = str(self.data.station_codes[int(station_index)])
        try:
            products = self._station_ulf_products(station_index, start, end)
            times = np.asarray(products["times"])
            labels = tuple(products["labels"])
            coordinate_name = str(products["coordinate_name"])
            _, values, cadence, _, _ = self._prepare_station_timeseries(
                station_index, start, end
            )
            duration = float((times[-1] - times[0]) / np.timedelta64(1, "s"))
            periods = self._period_grid(
                cadence,
                duration,
                self.ULF_DETAIL_SCALOGRAM_RANGE[0],
                self.ULF_DETAIL_SCALOGRAM_RANGE[1],
            )
            scalogram_power = self._horizontal_wavelet_power(
                values[:, :2], cadence, periods
            )
        except Exception as exc:
            viewer.messagebox.showerror(
                "Station ULF wave power", f"Could not analyze {code}:\n\n{exc}"
            )
            return

        figure = Figure(figsize=(14, 11), dpi=100)
        band_axis = figure.add_subplot(3, 1, 1)
        morlet_axis = figure.add_subplot(3, 1, 2, sharex=band_axis)
        scale_axis = figure.add_subplot(3, 1, 3, sharex=band_axis)

        band_axis.plot(
            times, products["broadband_power"], linewidth=1.0,
            label="Instantaneous 5–600 s broad-band power",
        )
        band_axis.plot(
            times, products["butterworth_pc_sum_power"], linewidth=0.9,
            label="Separate Butterworth Pc2² + Pc3² + Pc4² + Pc5²",
        )
        band_axis.set_ylabel("Power (nT²)")
        band_axis.set_title(
            f"{code} bandpass-method comparison "
            f"({coordinate_name} {labels[0]}/{labels[1]})"
        )
        band_axis.grid(True, alpha=0.3)
        band_axis.legend(
            loc="upper right", fontsize=band_axis.yaxis.label.get_size()
        )
        band_axis.tick_params(labelbottom=False)

        morlet_axis.plot(
            times, self._positive_log10(products["morlet_total_power"]),
            linewidth=1.1, label="Morlet Pc2+Pc3+Pc4+Pc5",
        )
        for name, _, _ in self.PC_BANDS:
            morlet_axis.plot(
                times, self._positive_log10(products["morlet_band_power"][name]),
                linewidth=0.8, label=name,
            )
        reference = self._official_supermag_reference_for_station(code)
        if reference is not None:
            official_times = np.asarray(reference["times"])
            mask = (
                (official_times >= np.datetime64(start, "ns"))
                & (official_times <= np.datetime64(end, "ns"))
            )
            morlet_axis.plot(
                official_times[mask], np.asarray(reference["total_log10"])[mask],
                linewidth=1.1, linestyle="--",
                label="Official SuperMAG Pc2+Pc3+Pc4+Pc5",
            )
        morlet_axis.set_yscale("linear")
        morlet_axis.set_ylabel("log10 power (nT²)")
        morlet_axis.set_title(
            "Pc bands for ULF as in SuperMAG "
            + (" + official reference" if reference is not None else "")
        )
        morlet_axis.grid(True, alpha=0.3)
        morlet_axis.legend(
            loc="upper right", ncol=3,
            fontsize=morlet_axis.yaxis.label.get_size(),
        )
        morlet_axis.tick_params(labelbottom=False)

        mesh = self._draw_scalogram(
            scale_axis, times, periods, scalogram_power, values[:, :2], cadence
        )
        self._configure_scalogram_axis(scale_axis, visible_max_s=600.0)
        scale_axis.set_xlabel("UTC (HH:MM)")
        scale_axis.set_title("Station horizontal wavelet scalogram")
        scale_axis.grid(True, alpha=0.18)
        scale_axis.set_xlim(times[0], times[-1])
        self._configure_time_axis(scale_axis)
        figure.colorbar(
            mesh, ax=scale_axis, pad=0.015,
            label="Horizontal relative wavelet power (dB)",
        )
        figure.suptitle(
            f"{code} ULF power comparison\n"
            f"{self._format_gui_time(start)} to {self._format_gui_time(end)} UTC\n"
            f"{products['padding_note']}",
            fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.93))
        self._new_figure_window(
            f"ULF power comparison — {code}",
            figure,
            f"{code}_ulf_power_comparison.png",
            geometry="1450x980",
            cursor_axes=[band_axis, morlet_axis, scale_axis],
            scalogram_cursor_data={scale_axis: (times, periods, scalogram_power)},
        )


    # ------------------------------------------------------------------
    # Pi2 analysis and result map
    # ------------------------------------------------------------------

    def _analysis_settings(
        self,
    ) -> tuple[datetime, datetime, datetime, datetime, Optional[datetime], str]:
        event_start = self._parse_required_time(self.pi2_start_var.get(), "Pi2 start")
        event_end = self._parse_required_time(self.pi2_end_var.get(), "Pi2 end")
        quiet_start = self._parse_required_time(
            self.quiet_start_var.get(), "Quiet/pre-event start"
        )
        quiet_end = self._parse_required_time(
            self.quiet_end_var.get(), "Quiet/pre-event end"
        )
        onset = self._parse_optional_onset(strict=True)
        coordinate = self.pi2_coordinate_var.get().strip().upper()
        if coordinate not in {"NEZ", "GEO"}:
            raise ValueError("Pi2 coordinates must be NEZ or GEO.")
        if event_end <= event_start:
            raise ValueError("Pi2 end time must be later than Pi2 start time.")
        if quiet_end <= quiet_start:
            raise ValueError("Quiet/pre-event end time must be later than its start time.")
        if max(event_start, quiet_start) <= min(event_end, quiet_end):
            raise ValueError("Pi2 and quiet/pre-event intervals must not overlap.")
        return event_start, event_end, quiet_start, quiet_end, onset, coordinate

    @staticmethod
    def _normalized_rotation_sense(value: Any) -> str:
        """Normalize the core result to a display-safe rotation label."""
        sense = str(value).strip().lower()
        if sense in {"clockwise", "cw"}:
            return "clockwise"
        if sense in {"counterclockwise", "anticlockwise", "ccw", "acw"}:
            return "counterclockwise"
        return "indeterminate"

    @classmethod
    def _apparent_map_rotation_sense(cls, value: Any) -> str:
        """Return the apparent sense after changing from hodogram to map axes.

        The literature-style horizontal hodogram has magnetic/geographic north
        on the x axis and east on the y axis.  A geographic map has east on x
        and north on y.  Interchanging the axes is a reflection, so the
        apparent clockwise/counterclockwise tracing is reversed.  Numerical
        results and colours continue to use the stated H-E/N-E hodogram
        convention; this helper is used only to explain the map view.
        """
        sense = cls._normalized_rotation_sense(value)
        if sense == "clockwise":
            return "counterclockwise"
        if sense == "counterclockwise":
            return "clockwise"
        return "indeterminate"

    @staticmethod
    def _ellipse_map_azimuth(
        longitude: float,
        latitude: float,
        result: StationPi2Result,
    ) -> tuple[float, Optional[float]]:
        """Return a geographic map bearing and the applied declination.

        Spectral azimuth is measured clockwise from the first horizontal
        component toward the second.  GEO X/Y already means geographic
        north/east. Magnetic NEZ is local magnetic north/east, so its bearing
        is rotated into geographic coordinates using station- and epoch-
        specific IGRF declination (positive east of true north).
        """
        spectral_azimuth = float(
            result.spectra["spectral_major_azimuth_deg"]
        ) % 180.0
        if str(result.coordinate_system).strip().upper() != "NEZ":
            return spectral_azimuth, None
        if ppigrf is None:
            raise RuntimeError(
                "Displaying NEZ polarization ellipses on a geographic map "
                "requires ppigrf (IGRF-14). Install it with: "
                "python -m pip install ppigrf"
            )

        event_times = np.asarray(result.times, dtype=float)[
            np.asarray(result.event_mask, dtype=bool)
        ]
        if not len(event_times) or not np.all(np.isfinite(event_times)):
            raise ValueError(
                f"{result.station_code}: cannot determine the Pi2 event epoch "
                "for the NEZ-to-GEO rotation."
            )
        epoch = datetime.fromtimestamp(
            float(0.5 * (event_times[0] + event_times[-1])),
            tz=timezone.utc,
        ).replace(tzinfo=None)
        east_field, north_field, _up_field = ppigrf.igrf(
            float(viewer.normalize_longitude(longitude)),
            float(latitude),
            0.0,
            epoch,
        )
        east_nt = float(np.asarray(east_field, dtype=float).reshape(-1)[0])
        north_nt = float(np.asarray(north_field, dtype=float).reshape(-1)[0])
        horizontal_nt = float(np.hypot(east_nt, north_nt))
        if not np.isfinite(horizontal_nt) or horizontal_nt <= 1.0:
            raise ValueError(
                f"{result.station_code}: IGRF returned an invalid horizontal "
                "field, so the NEZ ellipse cannot be oriented geographically."
            )
        declination_deg = float(
            np.degrees(np.arctan2(east_nt, north_nt))
        )
        return (spectral_azimuth + declination_deg) % 180.0, declination_deg

    @staticmethod
    def _ellipse_vertices(
        longitude: float,
        latitude: float,
        result: StationPi2Result,
        base_scale_degrees: float,
        amplitude_factor: float,
        map_azimuth_deg: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if map_azimuth_deg is None:
            map_azimuth_deg = float(
                result.spectra["spectral_major_azimuth_deg"]
            )
        azimuth = np.radians(float(map_azimuth_deg))
        ratio = float(result.spectra["spectral_minor_to_major_ratio"])
        if not np.isfinite(ratio):
            ratio = 0.0
        ratio = float(np.clip(ratio, 0.0, 1.0))
        major = base_scale_degrees * amplitude_factor
        minor = major * ratio
        theta = np.linspace(0.0, 2.0 * np.pi, 181)
        north = (
            major * np.cos(theta) * np.cos(azimuth)
            - minor * np.sin(theta) * np.sin(azimuth)
        )
        east = (
            major * np.cos(theta) * np.sin(azimuth)
            + minor * np.sin(theta) * np.cos(azimuth)
        )
        cosine_latitude = max(abs(np.cos(np.radians(latitude))), 0.20)
        ellipse_lon = viewer.normalize_longitude(longitude + east / cosine_latitude)
        ellipse_lat = latitude + north
        return np.asarray(ellipse_lon, dtype=float), np.asarray(ellipse_lat, dtype=float)

    @staticmethod
    def _major_axis_vertices(
        longitude: float,
        latitude: float,
        result: StationPi2Result,
        base_scale_degrees: float,
        amplitude_factor: float,
        map_azimuth_deg: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return both endpoints of the undirected full major axis.

        Polarization azimuth is axial, with a 180-degree ambiguity.  Drawing a
        one-sided ray incorrectly suggests a directed bearing, so the map uses
        the complete line through the station.
        """
        if map_azimuth_deg is None:
            map_azimuth_deg = float(
                result.spectra["spectral_major_azimuth_deg"]
            )
        azimuth = np.radians(float(map_azimuth_deg))
        major = base_scale_degrees * amplitude_factor
        north = major * np.cos(azimuth)
        east = major * np.sin(azimuth)
        cosine_latitude = max(abs(np.cos(np.radians(latitude))), 0.20)
        axis_lon = viewer.normalize_longitude(
            longitude + np.asarray([-east, east]) / cosine_latitude
        )
        axis_lat = latitude + np.asarray([-north, north])
        return np.asarray(axis_lon, dtype=float), np.asarray(axis_lat, dtype=float)

    def open_pi2_analysis_window(self) -> None:
        if self.data is None:
            viewer.messagebox.showinfo(
                "Pi2 analysis", "Open or download a magnetic data file first."
            )
            return
        selected = [
            index
            for index in sorted(self.selected_station_indices)
            if np.isfinite(self.data.glat[index]) and np.isfinite(self.data.glon[index])
        ]
        if not selected:
            viewer.messagebox.showinfo(
                "Pi2 analysis",
                "Select one or more stations with finite geographic coordinates first.",
            )
            return
        if not self._confirm_small_region_map_analysis("Pi2 analysis", selected):
            self.pi2_status_var.set("Pi2 map analysis cancelled.")
            return

        window = viewer.tk.Toplevel(self.root)
        window.title("Selected-station dominant-frequency Pi2 spectral ellipses")
        window.geometry("1280x900")
        window.minsize(980, 680)
        self._plot_windows.append(window)

        settings = viewer.ttk.LabelFrame(window, text="Pi2 analysis settings (UTC)", padding=6)
        settings.pack(fill=viewer.tk.X, padx=5, pady=(5, 2))
        for column in range(8):
            settings.columnconfigure(column, weight=0)
        settings.columnconfigure(7, weight=1)

        viewer.ttk.Label(settings, text="Pi2 start").grid(row=0, column=0, sticky="w")
        viewer.ttk.Entry(settings, textvariable=self.pi2_start_var, width=20).grid(
            row=0, column=1, sticky="w", padx=(4, 10)
        )
        viewer.ttk.Label(settings, text="Pi2 end").grid(row=0, column=2, sticky="w")
        viewer.ttk.Entry(settings, textvariable=self.pi2_end_var, width=20).grid(
            row=0, column=3, sticky="w", padx=(4, 10)
        )
        viewer.ttk.Label(settings, text="Optional onset").grid(row=0, column=4, sticky="w")
        viewer.ttk.Entry(settings, textvariable=self.pi2_onset_var, width=20).grid(
            row=0, column=5, sticky="w", padx=(4, 10)
        )
        viewer.ttk.Label(
            settings,
            text="Format: YYYY-MM-DD HH:mm:SS",
            foreground="#555555",
        ).grid(row=0, column=6, columnspan=2, sticky="w")

        viewer.ttk.Label(settings, text="Quiet/pre-event start").grid(
            row=1, column=0, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Entry(settings, textvariable=self.quiet_start_var, width=20).grid(
            row=1, column=1, sticky="w", padx=(4, 10), pady=(5, 0)
        )
        viewer.ttk.Label(settings, text="Quiet/pre-event end").grid(
            row=1, column=2, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Entry(settings, textvariable=self.quiet_end_var, width=20).grid(
            row=1, column=3, sticky="w", padx=(4, 10), pady=(5, 0)
        )
        viewer.ttk.Label(settings, text="Pi2 Coordinates").grid(
            row=1, column=4, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Combobox(
            settings,
            textvariable=self.pi2_coordinate_var,
            values=("GEO", "NEZ"),
            state="readonly",
            width=8,
        ).grid(row=1, column=5, sticky="w", padx=(4, 10), pady=(5, 0))
        viewer.ttk.Checkbutton(
            settings,
            text="Confirm +north, +east and +Z downward signs",
            variable=self.pi2_confirm_signs_var,
        ).grid(row=1, column=6, columnspan=2, sticky="w", pady=(5, 0))

        viewer.ttk.Label(settings, text="Band period min (s)").grid(
            row=2, column=0, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Entry(
            settings, textvariable=self.pi2_band_min_var, width=10
        ).grid(row=2, column=1, sticky="w", padx=(4, 10), pady=(5, 0))
        viewer.ttk.Label(settings, text="Band period max (s)").grid(
            row=2, column=2, sticky="w", pady=(5, 0)
        )
        viewer.ttk.Entry(
            settings, textvariable=self.pi2_band_max_var, width=10
        ).grid(row=2, column=3, sticky="w", padx=(4, 10), pady=(5, 0))
        viewer.ttk.Label(
            settings,
            text="The filter, spectra, ellipses, and map use this period band.",
            foreground="#555555",
        ).grid(row=2, column=4, columnspan=4, sticky="w", pady=(5, 0))

        utility_row = viewer.ttk.Frame(settings)
        utility_row.grid(row=3, column=0, columnspan=8, sticky="ew", pady=(6, 0))
        viewer.ttk.Button(
            utility_row,
            text="Use plot range as Pi2",
            command=self.use_plot_range_as_pi2,
        ).pack(side=viewer.tk.LEFT)
        viewer.ttk.Button(
            utility_row,
            text="Use plot range as quiet",
            command=self.use_plot_range_as_quiet,
        ).pack(side=viewer.tk.LEFT, padx=(5, 0))

        action_row = viewer.ttk.Frame(window, padding=(5, 2, 5, 3))
        action_row.pack(fill=viewer.tk.X)
        status_var = viewer.tk.StringVar(
            value=(
                f"{len(selected)} selected station(s). Enter intervals, then click "
                "Analyze selected stations."
            )
        )
        viewer.ttk.Label(action_row, textvariable=status_var).pack(side=viewer.tk.RIGHT)

        lats = np.asarray(self.data.glat[selected], dtype=float)
        lons = np.asarray(viewer.normalize_longitude(self.data.glon[selected]), dtype=float)
        codes = [str(self.data.station_codes[index]) for index in selected]
        center_lon, relative_lons, lon_span = viewer.choose_longitude_window(lons)
        lat_span = float(max(np.ptp(lats), 1.0))
        base_scale = float(np.clip(0.035 * max(lon_span, lat_span, 12.0), 0.45, 3.5))

        figure = Figure(figsize=(12, 7.2), dpi=100)
        if viewer.HAS_CARTOPY:
            projection = viewer.ccrs.PlateCarree(central_longitude=center_lon)
            axis = figure.add_subplot(111, projection=projection)
            axis.add_feature(viewer.cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
            axis.add_feature(viewer.cfeature.OCEAN, facecolor="white")
            axis.add_feature(viewer.cfeature.COASTLINE, linewidth=0.7)
            axis.add_feature(viewer.cfeature.BORDERS, linewidth=0.5, linestyle=":")
            axis.add_feature(viewer.cfeature.LAKES, alpha=0.45)
            grid = axis.gridlines(
                crs=viewer.ccrs.PlateCarree(),
                draw_labels=True,
                linewidth=0.45,
                alpha=0.45,
                linestyle="--",
            )
            grid.top_labels = False
            grid.right_labels = False
            rel_min = float(np.nanmin(relative_lons))
            rel_max = float(np.nanmax(relative_lons))
            lon_pad = max(4.0, 0.15 * max(rel_max - rel_min, 1.0) + 3.0 * base_scale)
            lat_pad = max(3.0, 0.15 * lat_span + 2.0 * base_scale)
            axis.set_extent(
                [
                    max(-180.0, rel_min - lon_pad),
                    min(180.0, rel_max + lon_pad),
                    max(-90.0, float(np.nanmin(lats)) - lat_pad),
                    min(90.0, float(np.nanmax(lats)) + lat_pad),
                ],
                crs=projection,
            )
            scatter = axis.scatter(
                lons,
                lats,
                s=82,
                c="limegreen",
                edgecolors="black",
                linewidths=1.0,
                picker=7,
                transform=viewer.ccrs.PlateCarree(),
                zorder=15,
            )
        else:
            axis = figure.add_subplot(111)
            scatter = axis.scatter(
                relative_lons,
                lats,
                s=82,
                c="limegreen",
                edgecolors="black",
                linewidths=1.0,
                picker=7,
                zorder=15,
            )
            axis.set_xlabel(f"Longitude relative to {center_lon:.1f}°")
            axis.set_ylabel("Geographic latitude")
            axis.grid(True, alpha=0.3)
            axis.set_xlim(float(np.min(relative_lons)) - 5.0, float(np.max(relative_lons)) + 5.0)
            axis.set_ylim(float(np.min(lats)) - 4.0, float(np.max(lats)) + 4.0)

        station_labels = []
        for local_index, code in enumerate(codes):
            annotation_x = float(lons[local_index]) if viewer.HAS_CARTOPY else float(relative_lons[local_index])
            kwargs = dict(
                xy=(annotation_x, float(lats[local_index])),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                zorder=16,
            )
            if viewer.HAS_CARTOPY:
                kwargs["transform"] = viewer.ccrs.PlateCarree()
            station_labels.append(axis.annotate(code, **kwargs))

        axis.set_title(
            "Selected stations for dominant-frequency Pi2 spectral-ellipse analysis\n"
            "Ellipses are calculated only after Analyze selected stations is clicked."
        )
        figure.tight_layout()

        container = viewer.ttk.Frame(window)
        container.pack(fill=viewer.tk.BOTH, expand=True)
        canvas = FigureCanvasTkAgg(figure, master=container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)

        ellipse_button_text = viewer.tk.StringVar(value="Hide ellipses")
        indeterminate_button_text = viewer.tk.StringVar(
            value="Hide indeterminate ellipses"
        )
        major_button_text = viewer.tk.StringVar(value="Hide major axis")
        state: dict[str, Any] = {
            "window": window,
            "figure": figure,
            "axis": axis,
            "canvas": canvas,
            "scatter": scatter,
            "indices": selected,
            "lats": lats,
            "lons": lons,
            "relative_lons": relative_lons,
            "center_lon": center_lon,
            "base_scale": base_scale,
            "station_labels": station_labels,
            "ellipse_artists": [],
            "indeterminate_ellipse_artists": [],
            "major_axis_artists": [],
            "ellipse_visible": True,
            "indeterminate_visible": True,
            "major_visible": True,
            "status_var": status_var,
            "ellipse_button_text": ellipse_button_text,
            "indeterminate_button_text": indeterminate_button_text,
            "major_button_text": major_button_text,
            "results": {},
        }

        analyze_button = viewer.ttk.Button(
            action_row,
            text="Analyze selected stations",
            command=lambda: self.analyze_selected_stations(state),
        )
        analyze_button.pack(side=viewer.tk.LEFT)

        def toggle_major_axis() -> None:
            state["major_visible"] = not bool(state["major_visible"])
            for artist in state["major_axis_artists"]:
                artist.set_visible(bool(state["major_visible"]))
            major_button_text.set(
                "Hide major axis" if state["major_visible"] else "Show major axis"
            )
            canvas.draw_idle()

        def apply_ellipse_visibility() -> None:
            indeterminate_artists = set(state["indeterminate_ellipse_artists"])
            for artist in state["ellipse_artists"]:
                visible = bool(state["ellipse_visible"])
                if artist in indeterminate_artists:
                    visible = visible and bool(state["indeterminate_visible"])
                artist.set_visible(visible)

        def toggle_ellipses() -> None:
            state["ellipse_visible"] = not bool(state["ellipse_visible"])
            apply_ellipse_visibility()
            ellipse_button_text.set(
                "Hide ellipses" if state["ellipse_visible"] else "Show ellipses"
            )
            canvas.draw_idle()

        def toggle_indeterminate_ellipses() -> None:
            state["indeterminate_visible"] = not bool(
                state["indeterminate_visible"]
            )
            apply_ellipse_visibility()
            indeterminate_button_text.set(
                "Hide indeterminate ellipses"
                if state["indeterminate_visible"]
                else "Display indeterminate ellipses"
            )
            canvas.draw_idle()

        major_button = viewer.ttk.Button(
            action_row,
            textvariable=major_button_text,
            command=toggle_major_axis,
            state="disabled",
        )
        major_button.pack(side=viewer.tk.LEFT, padx=(5, 0))
        ellipse_button = viewer.ttk.Button(
            action_row,
            textvariable=ellipse_button_text,
            command=toggle_ellipses,
            state="disabled",
        )
        ellipse_button.pack(side=viewer.tk.LEFT, padx=(5, 0))
        indeterminate_button = viewer.ttk.Button(
            action_row,
            textvariable=indeterminate_button_text,
            command=toggle_indeterminate_ellipses,
            state="disabled",
        )
        indeterminate_button.pack(side=viewer.tk.LEFT, padx=(5, 0))
        viewer.ttk.Button(
            action_row,
            text="Save ellipse map PNG…",
            command=lambda: self.save_figure_png(
                figure, "pi2_spectral_ellipse_map.png"
            ),
        ).pack(side=viewer.tk.LEFT, padx=(5, 0))
        state["major_button"] = major_button
        state["ellipse_button"] = ellipse_button
        state["indeterminate_button"] = indeterminate_button

        def on_pick(event) -> None:
            if event.artist is not scatter or not len(event.ind):
                return
            local = int(event.ind[0])
            if 0 <= local < len(selected):
                station_index = selected[local]
                result = state["results"].get(station_index)
                if result is not None:
                    self.open_pi2_station_figure(station_index, result=result)
                else:
                    status_var.set(
                        f"{codes[local]} has not been analyzed successfully yet."
                    )

        canvas.mpl_connect("pick_event", on_pick)

        def close_window() -> None:
            try:
                self._plot_windows.remove(window)
            except ValueError:
                pass
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)

    def analyze_selected_stations(self, map_state: Optional[dict[str, Any]] = None) -> None:
        if map_state is None:
            self.open_pi2_analysis_window()
            return
        if self.data is None:
            return
        selected = [int(index) for index in map_state["indices"]]
        try:
            event_start, event_end, quiet_start, quiet_end, onset, coordinate = (
                self._analysis_settings()
            )
            period_min = float(self.pi2_band_min_var.get())
            period_max = float(self.pi2_band_max_var.get())
            if not (np.isfinite(period_min) and np.isfinite(period_max)):
                raise ValueError("Pi2 band periods must be finite.")
            if period_min <= 0.0 or period_max <= period_min:
                raise ValueError(
                    "Pi2 band period minimum must be positive and less than its maximum."
                )
        except ValueError as exc:
            viewer.messagebox.showerror("Pi2 analysis settings", str(exc))
            return

        if coordinate == "GEO":
            if self.data.geo is None:
                viewer.messagebox.showerror(
                    "Pi2 analysis", "The loaded file does not contain GEO components. Use NEZ."
                )
                return
            coordinate_data = self.data.geo
            labels = ("X", "Y", "Z")
            coordinate_description = (
                "GEO: +X geographic north, +Y east, +Z downward"
            )
        else:
            if self.data.nez is None:
                viewer.messagebox.showerror(
                    "Pi2 analysis", "The loaded file does not contain NEZ components. Use GEO."
                )
                return
            coordinate_data = self.data.nez
            labels = ("N", "E", "Z")
            coordinate_description = (
                "NEZ: +N local magnetic north, +E east, +Z downward"
            )

        results: dict[int, StationPi2Result] = {}
        failures: dict[str, str] = {}
        warnings_by_station: dict[str, list[str]] = {}
        status_var = map_state["status_var"]
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self.pi2_status_var.set("Pulsation analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            message = f"Analyzing {code} ({number}/{len(selected)})…"
            status_var.set(message)
            self.pi2_status_var.set(message)
            self.root.update_idletasks()
            try:
                station_values = viewer.mask_bad_magnetometer_values(
                    coordinate_data[station_index, :, :]
                )
                result = run_pi2_analysis(
                    station_code=code,
                    datetimes=self.data.times,
                    values=station_values,
                    event_interval=(event_start, event_end),
                    background_interval=(quiet_start, quiet_end),
                    onset_time=onset,
                    coordinate_system=coordinate,
                    component_labels=labels,
                    coordinate_description=coordinate_description,
                    coordinate_signs_verified=bool(self.pi2_confirm_signs_var.get()),
                    pi2_period_range=(period_min, period_max),
                )
                results[station_index] = result
                if result.warnings:
                    warnings_by_station[code] = result.warnings
            except Exception as exc:
                failures[code] = str(exc)

        self._pi2_results = results
        map_state["results"] = results
        if not results:
            message = "No selected station could be analyzed."
            if failures:
                message += "\n\n" + "\n\n".join(
                    f"{code}: {reason}" for code, reason in list(failures.items())[:8]
                )
            message += (
                "\n\nFor the nominal 40–150 s Pi2 band, the cadence must be faster "
                "than 20 s; standard 60 s data are insufficient."
            )
            status_var.set("Pi2 analysis failed for all selected stations.")
            self.pi2_status_var.set(status_var.get())
            viewer.messagebox.showerror("Pi2 analysis", message)
            return

        self._render_pi2_results_on_map(map_state, results, event_start, event_end)
        summary = f"Analyzed {len(results)} station(s); {len(failures)} failed."
        status_var.set(summary + " Click a green station for its detailed figure.")
        self.pi2_status_var.set(summary)

        if failures:
            failure_text = "\n\n".join(
                f"{code}: {reason}" for code, reason in list(failures.items())[:8]
            )
            viewer.messagebox.showwarning(
                "Some Pi2 analyses failed",
                "The map contains ellipses for successful stations only.\n\n"
                + failure_text,
            )
        elif warnings_by_station:
            warning_text = "\n\n".join(
                f"{code}: {' | '.join(messages)}"
                for code, messages in list(warnings_by_station.items())[:8]
            )
            viewer.messagebox.showwarning("Pi2 analysis warnings", warning_text)

    def _render_pi2_results_on_map(
        self,
        map_state: dict[str, Any],
        results: dict[int, StationPi2Result],
        event_start: datetime,
        event_end: datetime,
    ) -> None:
        """Render normalized spectral ellipses using explicit Pi2 conventions.

        The map shows geographic orientation without a numerical axis-ratio
        label. All ellipses have the same displayed semi-major length so that station-to-station
        shape and azimuth are not confounded with an undocumented amplitude
        scale.  Rotation colours retain the conventional horizontal hodogram
        definition: first horizontal component on x, eastward component on y.
        """
        axis = map_state["axis"]
        canvas = map_state["canvas"]
        for artist in map_state["ellipse_artists"] + map_state["major_axis_artists"]:
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        map_state["ellipse_artists"] = []
        map_state["indeterminate_ellipse_artists"] = []
        map_state["major_axis_artists"] = []
        map_state["ellipse_visible"] = True
        map_state["indeterminate_visible"] = True
        map_state["major_visible"] = True
        map_state["ellipse_button_text"].set("Hide ellipses")
        map_state["indeterminate_button_text"].set(
            "Hide indeterminate ellipses"
        )
        map_state["major_button_text"].set("Hide major axis")

        indices = map_state["indices"]
        lats = map_state["lats"]
        lons = map_state["lons"]
        center_lon = float(map_state["center_lon"])
        base_scale = float(map_state["base_scale"])
        applied_declinations: list[float] = []
        omitted_azimuth_count = 0

        for local_index, station_index in enumerate(indices):
            code = str(self.data.station_codes[station_index])
            label = map_state["station_labels"][local_index]
            result = results.get(station_index)
            if result is None:
                label.set_text(f"{code}\nfailed")
                continue

            period_s = float(result.spectra["dominant_period_s"])
            axis_ratio = float(result.spectra["spectral_minor_to_major_ratio"])
            if not np.isfinite(axis_ratio):
                axis_ratio = 0.0
            axis_ratio = float(np.clip(axis_ratio, 0.0, 1.0))
            label.set_text(f"{code}\n{period_s:.0f} s")

            map_azimuth_deg, declination_deg = self._ellipse_map_azimuth(
                float(lons[local_index]),
                float(lats[local_index]),
                result,
            )
            if declination_deg is not None:
                applied_declinations.append(float(declination_deg))

            # Equal major-axis length is intentional.  Amplitude remains a
            # numerical result in the station detail; it is not encoded by an
            # undocumented nonlinear map-size transform.
            amplitude_factor = 1.0
            ellipse_lon, ellipse_lat = self._ellipse_vertices(
                float(lons[local_index]),
                float(lats[local_index]),
                result,
                base_scale,
                amplitude_factor,
                map_azimuth_deg,
            )

            rotation_reliable = bool(result.spectra["rotation_reliable"])
            linestyle = "-" if rotation_reliable else "--"
            hodogram_sense = self._normalized_rotation_sense(
                result.spectra["rotation_sense"]
            )
            if hodogram_sense == "clockwise":
                ellipse_color = "red"
            elif hodogram_sense == "counterclockwise":
                ellipse_color = "blue"
            else:
                ellipse_color = "0.35"

            if viewer.HAS_CARTOPY:
                ellipse_line, = axis.plot(
                    ellipse_lon,
                    ellipse_lat,
                    color=ellipse_color,
                    linewidth=1.7,
                    linestyle=linestyle,
                    transform=viewer.ccrs.PlateCarree(),
                    zorder=12,
                )
            else:
                ellipse_line, = axis.plot(
                    viewer.normalize_longitude(ellipse_lon - center_lon),
                    ellipse_lat,
                    color=ellipse_color,
                    linewidth=1.7,
                    linestyle=linestyle,
                    zorder=12,
                )
            map_state["ellipse_artists"].append(ellipse_line)
            if not rotation_reliable:
                map_state["indeterminate_ellipse_artists"].append(ellipse_line)

            # Azimuth is not meaningful for a nearly circular ellipse.
            if axis_ratio < self.POLARIZATION_AZIMUTH_MAX_RATIO:
                axis_lon, axis_lat = self._major_axis_vertices(
                    float(lons[local_index]),
                    float(lats[local_index]),
                    result,
                    base_scale,
                    amplitude_factor,
                    map_azimuth_deg,
                )
                if viewer.HAS_CARTOPY:
                    major_line, = axis.plot(
                        axis_lon,
                        axis_lat,
                        color="black",
                        linewidth=1.2,
                        transform=viewer.ccrs.PlateCarree(),
                        zorder=13,
                    )
                else:
                    major_line, = axis.plot(
                        viewer.normalize_longitude(axis_lon - center_lon),
                        axis_lat,
                        color="black",
                        linewidth=1.2,
                        zorder=13,
                    )
                map_state["major_axis_artists"].append(major_line)
            else:
                omitted_azimuth_count += 1

        first_result = next(iter(results.values()))
        horizontal_labels = tuple(first_result.config.component_labels[:2])
        first_label = str(horizontal_labels[0]) if horizontal_labels else "N"
        second_label = str(horizontal_labels[1]) if len(horizontal_labels) > 1 else "E"
        orientation_note = (
            "GEO azimuths use geographic north/east."
            if first_result.coordinate_system == "GEO"
            else (
                "NEZ azimuths are rotated to geographic bearings with "
                "station/epoch IGRF-14 declination."
            )
        )
        if applied_declinations:
            orientation_note += (
                f" Applied D: {min(applied_declinations):+.1f}° to "
                f"{max(applied_declinations):+.1f}° (east-positive)."
            )
        if omitted_azimuth_count:
            orientation_note += (
                f" Major axis omitted for {omitted_azimuth_count} near-circular "
                "ellipse(s)."
            )

        axis.set_title(
            "Dominant-frequency Pi2 spectral ellipses — "
            f"{self._format_gui_time(event_start)} to "
            f"{self._format_gui_time(event_end)} UTC\n"
            f"{orientation_note} Azimuth is axial, clockwise from north toward east; "
            "ellipses have equal displayed major-axis length.\n"
            f"Colours report the {first_label}–{second_label} hodogram sense "
            f"(+{first_label} right, +{second_label} up): red CW, blue CCW; "
            "grey/dashed indeterminate. Apparent tracing on a north-up map is opposite."
        )
        legend_handles = [
            Line2D([0], [0], color="red", linewidth=1.7, label="CW hodogram"),
            Line2D([0], [0], color="blue", linewidth=1.7, label="CCW hodogram"),
            Line2D(
                [0], [0], color="0.35", linewidth=1.7, linestyle="--",
                label="Indeterminate rotation",
            ),
            Line2D([0], [0], color="black", linewidth=1.2, label="Full major axis"),
        ]
        axis.legend(
            handles=legend_handles,
            loc="lower left",
            fontsize=8,
            framealpha=0.90,
            title=f"{first_label}–{second_label} convention",
            title_fontsize=8,
        )
        map_state["major_button"].configure(
            state="normal" if map_state["major_axis_artists"] else "disabled"
        )
        map_state["ellipse_button"].configure(
            state="normal" if map_state["ellipse_artists"] else "disabled"
        )
        map_state["indeterminate_button"].configure(
            state=(
                "normal"
                if map_state["indeterminate_ellipse_artists"]
                else "disabled"
            )
        )
        canvas.draw_idle()


    def open_pi2_station_figure(
        self,
        station_index: int,
        result: Optional[StationPi2Result] = None,
    ) -> None:
        if result is None:
            result = self._pi2_results.get(int(station_index))
        if result is None:
            return

        labels = tuple(result.config.component_labels)
        first_label = str(labels[0]) if labels else "N"
        second_label = str(labels[1]) if len(labels) > 1 else "E"
        hodogram_sense = self._normalized_rotation_sense(
            result.spectra["rotation_sense"]
        )
        apparent_map_sense = self._apparent_map_rotation_sense(hodogram_sense)
        axis_ratio = float(result.spectra["spectral_minor_to_major_ratio"])
        if not np.isfinite(axis_ratio):
            axis_ratio = 0.0
        axis_ratio = float(np.clip(axis_ratio, 0.0, 1.0))
        azimuth_deg = float(result.spectra["spectral_major_azimuth_deg"]) % 180.0
        azimuth_reliable = axis_ratio < self.POLARIZATION_AZIMUTH_MAX_RATIO

        try:
            figure = create_polarization_figure(result)
            for axis in figure.axes:
                descriptor = " ".join(
                    (
                        axis.get_title(),
                        axis.get_xlabel(),
                        axis.get_ylabel(),
                    )
                ).lower()
                is_psd_axis = (
                    "psd" in descriptor
                    or "power spectral density" in descriptor
                    or "power spectrum" in descriptor
                    or "power spectra" in descriptor
                    or "/hz" in descriptor
                )
                if is_psd_axis:
                    axis.set_yscale("log", nonpositive="clip")
                    axis.relim()
                    axis.autoscale_view()

                # Hodograms and reconstructed ellipses must use equal data
                # scaling; otherwise the displayed |b/a| and azimuth are
                # visually distorted by the subplot aspect ratio.
                if "hodogram" in descriptor or "spectral ellipse" in descriptor:
                    axis.set_aspect("equal", adjustable="box")

                title = axis.get_title()
                if "spectral ellipse" in title.lower() and "right" not in title.lower():
                    axis.set_title(
                        title + f"\n(+{first_label} right, +{second_label} up)"
                    )

                # Make the unsigned ellipticity and viewpoint explicit even if
                # the imported core still uses the older terse annotations.
                for text_artist in axis.texts:
                    value = text_artist.get_text()
                    value = value.replace("b/a:", "|b/a|:")
                    value = value.replace("Sense:", "Hodogram sense:")
                    value = value.replace("Rotation:", "Hodogram sense:")
                    text_artist.set_text(value)

            figure.text(
                0.5,
                0.012,
                (
                    f"Convention: horizontal hodogram has +{first_label} to the right "
                    f"and +{second_label} upward, with +Z downward. CW/CCW refers to "
                    "that plotted hodogram. A geographic map has east right and north "
                    "up, so its apparent tracing sense is reversed. Azimuth is axial "
                    f"(0–180°); |b/a| is unsigned. Azimuth is suppressed on the map "
                    f"when |b/a| ≥ {self.POLARIZATION_AZIMUTH_MAX_RATIO:.2f}."
                ),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
            figure.tight_layout(rect=(0.0, 0.055, 1.0, 0.94))
            self._align_utc_date_axes(figure)
        except Exception as exc:
            viewer.messagebox.showerror(
                "Pi2 polarization figure", f"Could not create the figure:\n\n{exc}"
            )
            return

        window = viewer.tk.Toplevel(self.root)
        window.title(f"Pi2 polarization — {result.station_code}")
        window.geometry("1500x900")
        window.minsize(980, 650)
        self._plot_windows.append(window)

        top = viewer.ttk.Frame(window, padding=5)
        top.pack(fill=viewer.tk.X)
        azimuth_summary = (
            f"azimuth {azimuth_deg:.1f}° from +{first_label} toward +{second_label}"
            if azimuth_reliable
            else (
                f"azimuth poorly constrained (near-circular; "
                f"|b/a|={axis_ratio:.2f})"
            )
        )
        summary = (
            f"{result.station_code} | dominant period "
            f"{float(result.spectra['dominant_period_s']):.1f} s | "
            f"coherence {float(result.spectra['he_coherence']):.2f} | "
            f"{azimuth_summary} | |b/a| {axis_ratio:.2f} | "
            f"hodogram {hodogram_sense}; apparent north-up map {apparent_map_sense}"
        )
        viewer.ttk.Label(top, text=summary).pack(side=viewer.tk.LEFT)
        viewer.ttk.Button(
            top,
            text="Save figure PNG…",
            command=lambda: self.save_figure_png(
                figure, f"{result.station_code}_pi2_polarization.png"
            ),
        ).pack(side=viewer.tk.RIGHT)

        container = viewer.ttk.Frame(window)
        container.pack(fill=viewer.tk.BOTH, expand=True)
        canvas = FigureCanvasTkAgg(figure, master=container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)

        if result.warnings:
            viewer.ttk.Label(
                window,
                text="Warnings: " + " | ".join(result.warnings),
                foreground="#7a4d00",
                wraplength=1400,
                padding=4,
            ).pack(fill=viewer.tk.X)

        def close_window() -> None:
            try:
                self._plot_windows.remove(window)
            except ValueError:
                pass
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)


class _OmniPanels(_GroundAnalysis):
    """OMNI loading, solar controls, and time-series panels."""

    OMNI_API_ROOT = (
        "https://cdaweb.gsfc.nasa.gov/WS/cdasr/1/dataviews/"
        "sp_phys/datasets"
    )
    OMNI_RESOLUTIONS = {
        "1 minute": ("OMNI_HRO_1MIN", "hro_1min"),
        "5 minutes": ("OMNI_HRO_5MIN", "hro_5min"),
        "1 hour": ("OMNI2_H0_MRG1HR", "hourly"),
    }
    OMNI_PARAMETERS = {
        "IMF Bx (GSE)": (("BX_GSE", "BX_GSM", "BX"), "nT"),
        "IMF By (GSM)": (("BY_GSM", "BY_GSE", "BY"), "nT"),
        "IMF Bz (GSM)": (("BZ_GSM", "BZ_GSE", "BZ"), "nT"),
        "Solar-wind speed": (("flow_speed", "V", "Speed", "V_SW"), "km/s"),
        "Proton density": (("proton_density", "N", "Density", "N_p"), "cm⁻³"),
        "Dynamic pressure": (("Pressure", "flow_pressure", "P"), "nPa"),
    }

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self.omni_data: dict[str, Any] = {}
        self.omni_files: list[Path] = []
        self.solar_wind_window = None
        self._omni_parameter_vars: dict[str, Any] = {}
        self._omni_position_var = None
        self._omni_start_date_var = None
        self._omni_start_time_var = None
        self._omni_end_date_var = None
        self._omni_end_time_var = None
        self._omni_folder_var = None
        self._omni_resolution_var = None
        self._omni_status_var = None
        self._omni_preview_frame = None
        self._omni_preview_canvas = None
        self._manual_omni_vars: dict[str, Any] = {}
        self._figure_canvases: dict[Any, Any] = {}
        self._last_ulf_canvas = None
        self.solar_wind_button = None
        super().__init__(initial_file=initial_file)

    def _build_interface(self) -> None:
        super()._build_interface()
        frame = self._find_label_frame(self.root, "Ground-level magnetic field data download query")
        if frame is None:
            return
        # Make room immediately to the right of the inherited onset button.
        onset = None
        for widget in frame.winfo_children():
            try:
                text = str(widget.cget("text")).strip().lower()
                textvariable = str(widget.cget("textvariable"))
                if (
                    textvariable == str(self.substorm_toggle_button_var)
                    or text in {"mark substorm onset", "unmark substorm onset"}
                ):
                    onset = widget
                    break
            except Exception:
                continue
        if onset is None:
            return
        info = onset.grid_info()
        row, column = int(info.get("row", 0)), int(info.get("column", 9))
        loaded_label = None
        for widget in frame.winfo_children():
            grid = widget.grid_info()
            if not grid or widget is onset:
                continue
            try:
                if str(widget.cget("textvariable")) == str(self.loaded_file_var):
                    loaded_label = widget
            except Exception:
                pass
        if loaded_label is not None:
            loaded_label.grid_configure(
                row=row, column=column + 2, columnspan=1, sticky="ew", padx=4
            )
        frame.columnconfigure(column + 1, weight=0)
        frame.columnconfigure(column + 2, weight=1)
        self.solar_wind_button = viewer.ttk.Button(
            frame, text="Solar Wind", command=self.open_solar_wind_window
        )
        self.solar_wind_button.grid(
            row=row, column=column + 1, sticky="w", padx=4
        )
        self.solar_wind_button.lift()

    def _main_interval_text(self) -> tuple[str, str, str, str]:
        try:
            return (
                self._download_start_date_entry.get().strip(),
                self._download_start_time_entry.get().strip(),
                self._download_end_date_entry.get().strip(),
                self._download_end_time_entry.get().strip(),
            )
        except Exception:
            pass
        return "", "", "", ""

    def open_solar_wind_window(self) -> None:
        if self.solar_wind_window is not None:
            try:
                if self.solar_wind_window.winfo_exists():
                    self.solar_wind_window.deiconify(); self.solar_wind_window.lift()
                    return
            except Exception:
                pass
        tk, ttk = viewer.tk, viewer.ttk
        window = tk.Toplevel(self.root)
        window.title("Solar Wind — CDAWeb OMNI")
        window.geometry("1100x850")
        window.minsize(880, 650)
        self.solar_wind_window = window
        start_date, start_time, end_date, end_time = self._main_interval_text()
        self._omni_start_date_var = tk.StringVar(value=start_date)
        self._omni_start_time_var = tk.StringVar(value=start_time)
        self._omni_end_date_var = tk.StringVar(value=end_date)
        self._omni_end_time_var = tk.StringVar(value=end_time)
        self._omni_folder_var = tk.StringVar(
            value=str(_APPLICATION_ROOT / "solar_wind_data")
        )
        self._omni_position_var = tk.StringVar(value="bottom")
        self._omni_resolution_var = tk.StringVar(value="1 minute")
        self._omni_status_var = tk.StringVar(value="No OMNI file loaded.")

        times = ttk.LabelFrame(window, text="Time interval (UTC)", padding=8)
        times.pack(fill=tk.X, padx=8, pady=(8, 4))
        ttk.Label(times, text="Start date").grid(row=0, column=0, sticky="w")
        ttk.Entry(times, textvariable=self._omni_start_date_var, width=12).grid(row=0, column=1, padx=(5, 12))
        ttk.Label(times, text="Start time").grid(row=0, column=2, sticky="w")
        ttk.Entry(times, textvariable=self._omni_start_time_var, width=10).grid(row=0, column=3, padx=(5, 12))
        ttk.Label(times, text="End date").grid(row=0, column=4, sticky="w")
        ttk.Entry(times, textvariable=self._omni_end_date_var, width=12).grid(row=0, column=5, padx=(5, 12))
        ttk.Label(times, text="End time").grid(row=0, column=6, sticky="w")
        ttk.Entry(times, textvariable=self._omni_end_time_var, width=10).grid(row=0, column=7, padx=5)
        ttk.Label(times, text="Format: YYYY-MM-DD, HH:MM[:SS]").grid(row=1, column=0, columnspan=8, sticky="w", pady=(4, 0))

        folder = ttk.LabelFrame(window, text="Local OMNI folder", padding=8)
        folder.pack(fill=tk.X, padx=8, pady=4)
        folder.columnconfigure(0, weight=1)
        ttk.Entry(folder, textvariable=self._omni_folder_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(folder, text="Browse…", command=self._choose_omni_folder).grid(row=0, column=1, padx=(6, 0))

        actions = ttk.Frame(window, padding=(8, 5))
        actions.pack(fill=tk.X)
        ttk.Label(actions, text="Resolution").pack(side=tk.LEFT, padx=(0, 5))
        ttk.Combobox(
            actions,
            textvariable=self._omni_resolution_var,
            values=tuple(self.OMNI_RESOLUTIONS),
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(actions, text="Download OMNI", command=self.download_omni).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions, text="Open existing OMNI", command=self.open_existing_omni).pack(side=tk.LEFT)

        choices = ttk.LabelFrame(window, text="Solar-wind subplots", padding=8)
        choices.pack(fill=tk.X, padx=8, pady=4)
        self._omni_parameter_vars = {}
        for row, name in enumerate(self.OMNI_PARAMETERS):
            variable = tk.BooleanVar(value=name in {"IMF Bz (GSM)", "Dynamic pressure"})
            self._omni_parameter_vars[name] = variable
            ttk.Checkbutton(
                choices,
                text=name,
                variable=variable,
                command=self._refresh_solar_wind_preview,
            ).grid(row=row, column=0, sticky="w", pady=2)
        position = ttk.LabelFrame(choices, text="Place selected subplots", padding=6)
        position.grid(row=0, column=1, rowspan=6, sticky="nw", padx=(35, 0))
        ttk.Radiobutton(position, text="Top", value="top", variable=self._omni_position_var).pack(anchor="w")
        ttk.Radiobutton(position, text="Bottom", value="bottom", variable=self._omni_position_var).pack(anchor="w")
        ttk.Label(window, textvariable=self._omni_status_var, padding=8, wraplength=720).pack(fill=tk.X)
        self._omni_preview_frame = ttk.LabelFrame(
            window, text="Selected OMNI time series", padding=4
        )
        self._omni_preview_frame.pack(
            fill=tk.BOTH, expand=True, padx=8, pady=(0, 8)
        )
        ttk.Label(
            self._omni_preview_frame,
            text="Download or open an OMNI CDF file to display the selected parameters.",
            padding=20,
        ).pack(anchor="center")

        def close() -> None:
            self.solar_wind_window = None
            self._omni_preview_frame = None
            self._omni_preview_canvas = None
            window.destroy()
        window.protocol("WM_DELETE_WINDOW", close)
        if self.omni_data:
            self._refresh_solar_wind_preview()

    def _choose_omni_folder(self) -> None:
        folder = viewer.filedialog.askdirectory(title="Select local OMNI folder")
        if folder:
            self._omni_folder_var.set(folder)

    def _solar_interval(self) -> tuple[datetime, datetime]:
        variables = (
            self._omni_start_date_var, self._omni_start_time_var,
            self._omni_end_date_var, self._omni_end_time_var,
        )
        if any(variable is None for variable in variables):
            raise ValueError("Open Solar Wind and specify a time interval first.")
        fields = [variable.get().strip() for variable in variables]
        if not all(fields):
            raise ValueError("Specify start/end dates and times in the Solar Wind window.")
        start_text, end_text = f"{fields[0]} {fields[1]}", f"{fields[2]} {fields[3]}"
        start = self._parse_gui_datetime(start_text, "OMNI start")
        end = self._parse_gui_datetime(end_text, "OMNI end")
        if end <= start:
            raise ValueError("OMNI end time must be later than OMNI start time.")
        return start, end

    @staticmethod
    def _omni_api_intervals(start: datetime, end: datetime):
        """Split requests below CDAWeb's 200-day original-file limit."""
        current = start
        while current < end:
            stop = min(end, current + timedelta(days=199))
            yield current, stop
            current = stop

    def download_omni(self) -> None:
        try:
            start, end = self._solar_interval()
            folder = Path(self._omni_folder_var.get()).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            resolution = self._omni_resolution_var.get().strip()
            dataset, local_subfolder = self.OMNI_RESOLUTIONS[resolution]
        except Exception as exc:
            viewer.messagebox.showerror("Download OMNI", str(exc)); return
        self._omni_status_var.set(f"Locating CDAWeb {resolution} OMNI files…")

        def worker() -> None:
            try:
                import requests
                urls: dict[str, dict[str, Any]] = {}
                for query_start, query_end in self._omni_api_intervals(start, end):
                    interval = (
                        f"{query_start:%Y%m%dT%H%M%SZ},"
                        f"{query_end:%Y%m%dT%H%M%SZ}"
                    )
                    api_url = f"{self.OMNI_API_ROOT}/{dataset}/orig_data/{interval}/"
                    response = requests.get(
                        api_url,
                        headers={"Accept": "application/json"},
                        timeout=90,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    descriptions = payload.get("FileDescription", [])
                    if isinstance(descriptions, dict):
                        descriptions = [descriptions]
                    for description in descriptions:
                        url = str(description.get("Name", "")).strip()
                        if url.lower().endswith(".cdf"):
                            urls[url] = description
                if not urls:
                    raise RuntimeError(
                        f"CDAWeb returned no {resolution} OMNI files for the "
                        "requested interval. Check that the dates fall within "
                        "the dataset's available coverage."
                    )

                files = []
                for url in sorted(urls):
                    name = Path(urllib.parse.urlparse(url).path).name
                    year_match = next(
                        (part for part in Path(urllib.parse.urlparse(url).path).parts
                         if len(part) == 4 and part.isdigit()),
                        str(start.year),
                    )
                    target = folder / local_subfolder / year_match / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    expected_size = int(urls[url].get("Length", 0) or 0)
                    if (
                        not target.exists()
                        or target.stat().st_size == 0
                        or (expected_size and target.stat().st_size != expected_size)
                    ):
                        file_response = requests.get(url, timeout=240)
                        file_response.raise_for_status()
                        target.write_bytes(file_response.content)
                    files.append(target)
                data = self._read_omni_files(files, start, end)
                self.root.after(
                    0,
                    lambda: self._finish_omni_load(
                        files, data, f"Downloaded {resolution}"
                    ),
                )
            except Exception as exc:
                self.root.after(0, lambda message=str(exc): self._omni_failed(message))
        threading.Thread(target=worker, daemon=True).start()

    def open_existing_omni(self) -> None:
        filenames = viewer.filedialog.askopenfilenames(
            title="Open existing CDAWeb OMNI CDF file(s)",
            filetypes=[("CDF files", "*.cdf"), ("All files", "*")],
        )
        if not filenames:
            return
        try:
            start, end = self._solar_interval()
            files = [Path(name).resolve() for name in filenames]
            data = self._read_omni_files(files, start, end)
            self._finish_omni_load(files, data, "Opened")
        except Exception as exc:
            viewer.messagebox.showerror("Open existing OMNI", str(exc))

    @staticmethod
    def _cdf_variables(cdf) -> list[str]:
        info = cdf.cdf_info()
        if isinstance(info, dict):
            return list(info.get("zVariables", [])) + list(info.get("rVariables", []))
        return list(getattr(info, "zVariables", [])) + list(getattr(info, "rVariables", []))

    @classmethod
    def _read_omni_files(cls, files, start=None, end=None) -> dict[str, Any]:
        import cdflib
        time_parts: list[np.ndarray] = []
        value_parts = {name: [] for name in cls.OMNI_PARAMETERS}
        for filename in files:
            cdf = cdflib.CDF(str(filename))
            try:
                variables = cls._cdf_variables(cdf)
                lookup = {name.lower(): name for name in variables}
                epoch_name = next((lookup[key] for key in ("epoch", "epoch1", "time") if key in lookup), None)
                if epoch_name is None:
                    raise ValueError(f"{filename.name} has no Epoch variable.")
                times = np.asarray(cdflib.cdfepoch.to_datetime(cdf.varget(epoch_name)), dtype="datetime64[ns]")
                time_parts.append(times)
                for label, (aliases, _unit) in cls.OMNI_PARAMETERS.items():
                    variable = next((lookup[a.lower()] for a in aliases if a.lower() in lookup), None)
                    if variable is None:
                        value_parts[label].append(np.full(len(times), np.nan))
                        continue
                    values = np.asarray(cdf.varget(variable), dtype=float).squeeze()
                    if values.ndim != 1 or len(values) != len(times):
                        values = np.full(len(times), np.nan)
                    attributes = cdf.varattsget(variable)
                    fill = attributes.get("FILLVAL") if isinstance(attributes, dict) else None
                    if fill is not None:
                        try:
                            values[np.isclose(values, float(np.asarray(fill).squeeze()))] = np.nan
                        except (TypeError, ValueError):
                            pass
                    values[(np.abs(values) >= 1e30) | (values <= -1e4)] = np.nan
                    value_parts[label].append(values)
            finally:
                close = getattr(cdf, "close", None)
                if callable(close):
                    close()
        if not time_parts:
            raise ValueError("No OMNI samples were read.")
        times = np.concatenate(time_parts)
        values = {name: np.concatenate(parts) for name, parts in value_parts.items()}
        order = np.argsort(times)
        times = times[order]
        mask = np.ones(len(times), dtype=bool)
        if start is not None: mask &= times >= np.datetime64(start, "ns")
        if end is not None: mask &= times <= np.datetime64(end, "ns")
        if not np.any(mask):
            raise ValueError("The OMNI file(s) contain no samples in the requested interval.")
        result: dict[str, Any] = {"times": times[mask]}
        result.update({name: series[order][mask] for name, series in values.items()})
        return result

    def _finish_omni_load(self, files, data, verb: str) -> None:
        self.omni_files = list(files)
        self.omni_data = data
        if self._omni_status_var is not None:
            self._omni_status_var.set(
                f"{verb} {len(files)} file(s); loaded {len(data['times']):,} samples."
            )
        self._refresh_solar_wind_preview()

    def _omni_failed(self, message: str) -> None:
        if self._omni_status_var is not None: self._omni_status_var.set("OMNI load failed.")
        viewer.messagebox.showerror("OMNI solar wind", message)

    def _selected_omni_parameters(self) -> list[str]:
        return [name for name, variable in self._omni_parameter_vars.items() if variable.get()]

    def _selected_omni_groups(
        self, selected_names: Optional[list[str]] = None
    ) -> list[tuple[str, list[str]]]:
        """Return the requested fixed-format OMNI panel groups."""
        selected = set(
            self._selected_omni_parameters()
            if selected_names is None else selected_names
        )
        groups = []
        magnetic = [
            name for name in ("IMF Bx (GSE)", "IMF By (GSM)", "IMF Bz (GSM)")
            if name in selected
        ]
        plasma = [
            name for name in ("Proton density", "Solar-wind speed")
            if name in selected
        ]
        pressure = ["Dynamic pressure"] if "Dynamic pressure" in selected else []
        if magnetic:
            groups.append(("magnetic", magnetic))
        if plasma:
            groups.append(("plasma", plasma))
        if pressure:
            groups.append(("pressure", pressure))
        return groups

    def _draw_omni_group(self, axis, group: str, names: list[str]) -> list[Any]:
        """Draw one standardized OMNI group and return all axes it uses."""
        times = np.asarray(self.omni_data["times"])
        axis.grid(True, alpha=0.25)
        if group == "magnetic":
            colors = {
                "IMF Bx (GSE)": "#1f77b4",
                "IMF By (GSM)": "#ff7f0e",
                "IMF Bz (GSM)": "#2ca02c",
            }
            short = {
                "IMF Bx (GSE)": "Bx GSE",
                "IMF By (GSM)": "By GSM",
                "IMF Bz (GSM)": "Bz GSM",
            }
            for name in names:
                axis.plot(
                    times, self.omni_data[name], color=colors[name],
                    linewidth=0.9, label=short[name],
                )
            axis.set_ylabel("IMF (nT)")
            axis.legend(loc="upper right", ncol=len(names), fontsize=8)
            return [axis]

        if group == "plasma":
            density_selected = "Proton density" in names
            speed_selected = "Solar-wind speed" in names
            if density_selected:
                axis.plot(
                    times, self.omni_data["Proton density"],
                    color="#9467bd", linewidth=0.9, label="Density",
                )
                axis.set_ylabel("Density (cm⁻³)", color="#9467bd")
                axis.tick_params(axis="y", labelcolor="#9467bd")
            if speed_selected and density_selected:
                speed_axis = axis.twinx()
                speed_axis.plot(
                    times, self.omni_data["Solar-wind speed"],
                    color="#d62728", linewidth=0.9, label="Speed",
                )
                speed_axis.set_ylabel("Speed (km/s)", color="#d62728")
                speed_axis.tick_params(axis="y", labelcolor="#d62728")
                return [axis, speed_axis]
            if speed_selected:
                axis.plot(
                    times, self.omni_data["Solar-wind speed"],
                    color="#d62728", linewidth=0.9, label="Speed",
                )
                axis.set_ylabel("Speed (km/s)", color="#d62728")
                axis.tick_params(axis="y", labelcolor="#d62728")
            return [axis]

        axis.plot(
            times, self.omni_data["Dynamic pressure"],
            color="#6a3d9a", linewidth=0.9, label="Dynamic pressure",
        )
        axis.set_ylabel("Pressure (nPa)")
        return [axis]

    def _refresh_solar_wind_preview(self) -> None:
        """Render selected OMNI series inside the downloader/plotter window."""
        frame = self._omni_preview_frame
        if frame is None:
            return
        try:
            if not frame.winfo_exists():
                return
        except Exception:
            return
        for widget in frame.winfo_children():
            widget.destroy()
        groups = self._selected_omni_groups()
        if not self.omni_data:
            viewer.ttk.Label(
                frame,
                text="Download or open an OMNI CDF file to display the selected parameters.",
                padding=20,
            ).pack(anchor="center")
            return
        if not groups:
            viewer.ttk.Label(
                frame, text="Select one or more OMNI parameters to plot.", padding=20
            ).pack(anchor="center")
            return

        figure = Figure(figsize=(10.5, max(3.0, 2.0 * len(groups))), dpi=100)
        primary_axes = [figure.add_subplot(len(groups), 1, 1)]
        primary_axes.extend(
            figure.add_subplot(len(groups), 1, row, sharex=primary_axes[0])
            for row in range(2, len(groups) + 1)
        )
        cursor_axes = []
        for index, (axis, (group, names)) in enumerate(zip(primary_axes, groups)):
            cursor_axes.extend(self._draw_omni_group(axis, group, names))
            if index != len(primary_axes) - 1:
                axis.tick_params(labelbottom=False)
        primary_axes[-1].set_xlabel("UTC (HH:MM)")
        self._configure_time_axis(primary_axes[-1])
        times = np.asarray(self.omni_data["times"])
        primary_axes[-1].set_xlim(times[0], times[-1])
        figure.tight_layout()

        canvas = FigureCanvasTkAgg(figure, master=frame)
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)
        super()._attach_time_value_cursor(canvas, cursor_axes)
        self._align_time_series_ticks(figure)
        canvas.draw()
        self._omni_preview_canvas = canvas

    OMNI_CONTROL_LABELS = {
        "IMF Bx (GSE)": "IMF Bx",
        "IMF By (GSM)": "IMF By",
        "IMF Bz (GSM)": "IMF Bz",
        "Solar-wind speed": "Vsw",
        "Proton density": "nsw",
        "Dynamic pressure": "Pdyn",
    }

    @staticmethod
    def _variables_selected(variables: dict[str, Any]) -> list[str]:
        return [name for name, variable in variables.items() if variable.get()]

    def _new_omni_control_variables(self) -> dict[str, Any]:
        return {
            name: viewer.tk.BooleanVar(value=False)
            for name in self.OMNI_PARAMETERS
        }

    def _validate_omni_selection(
        self, variables: dict[str, Any], changed_variable=None, parent=None
    ) -> bool:
        if self.omni_data or not self._variables_selected(variables):
            return True
        if changed_variable is not None:
            changed_variable.set(False)
        viewer.messagebox.showinfo(
            "Solar wind data required",
            "First use the Solar Wind button in the main interface to download "
            "or open OMNI data, then select the desired solar-wind parameter.",
            parent=parent,
        )
        return False

    def _make_omni_controls(
        self,
        parent,
        variables: dict[str, Any],
        callback,
        include_position: bool = False,
        position_var=None,
        horizontal: bool = False,
    ) -> None:
        for name, variable in variables.items():
            command = lambda var=variable: callback(var)
            check = viewer.ttk.Checkbutton(
                parent,
                text=self.OMNI_CONTROL_LABELS[name],
                variable=variable,
                command=command,
            )
            if horizontal:
                check.pack(side=viewer.tk.LEFT, padx=(4, 0))
            else:
                check.pack(anchor="w")
        if include_position:
            viewer.ttk.Separator(parent, orient=viewer.tk.HORIZONTAL).pack(
                fill=viewer.tk.X, pady=(5, 3)
            )
            viewer.ttk.Label(parent, text="OMNI plot placement").pack(anchor="w")
            for text, value in (("Top", "top"), ("Bottom", "bottom")):
                viewer.ttk.Radiobutton(
                    parent, text=text, value=value, variable=position_var,
                    command=lambda: callback(None),
                ).pack(anchor="w")

    def _configure_figure_omni(
        self, figure, canvas, base_axes, variables, position_var
    ) -> None:
        base_axes = [axis for axis in base_axes if axis in figure.axes]
        if not base_axes:
            return
        original_axes = list(figure.axes)
        figure._exploremag_omni_config = {
            "canvas": canvas,
            "base_axes": base_axes,
            "original_axes": original_axes,
            "original_positions": {
                axis: axis.get_position().frozen() for axis in original_axes
            },
            "variables": variables,
            "position_var": position_var,
            "solar_axes": [],
        }

    def _apply_figure_omni(self, figure, redraw: bool = True) -> list[Any]:
        config = getattr(figure, "_exploremag_omni_config", None)
        if not config:
            return []
        for axis in list(config["solar_axes"]):
            try:
                axis.remove()
            except (KeyError, ValueError):
                pass
        config["solar_axes"] = []
        for axis, box in config["original_positions"].items():
            if axis in figure.axes:
                axis.set_position(box)

        base_axes = [axis for axis in config["base_axes"] if axis in figure.axes]
        selected = self._variables_selected(config["variables"])
        groups = self._selected_omni_groups(selected)
        if not groups or not self.omni_data or not base_axes:
            for index, axis in enumerate(base_axes):
                axis.tick_params(labelbottom=index == len(base_axes) - 1)
            if redraw:
                config["canvas"].draw_idle()
            return []

        original_axes = [axis for axis in config["original_axes"] if axis in figure.axes]
        boxes = [config["original_positions"][axis] for axis in base_axes]
        left, right = min(box.x0 for box in boxes), max(box.x1 for box in boxes)
        bottom, top = min(box.y0 for box in boxes), max(box.y1 for box in boxes)
        span = top - bottom
        solar_span = min(span * 0.50, 0.135 * len(groups))
        gap = 0.014
        scale = (span - solar_span - gap) / span
        position = config["position_var"].get()
        shift = 0.0 if position == "top" else solar_span + gap
        for axis in original_axes:
            box = config["original_positions"][axis]
            axis.set_position(
                [box.x0, bottom + shift + (box.y0 - bottom) * scale,
                 box.width, box.height * scale]
            )
        solar_bottom = bottom + span * scale + gap if position == "top" else bottom
        height = solar_span / len(groups)
        solar_axes = []
        primary_axes = []
        for index, (group, names) in enumerate(groups):
            y = solar_bottom + solar_span - (index + 1) * height
            axis = figure.add_axes(
                [left, y, right - left, height * 0.86], sharex=base_axes[0]
            )
            primary_axes.append(axis)
            solar_axes.extend(self._draw_omni_group(axis, group, names))
            axis.tick_params(labelbottom=False)
        if position == "bottom":
            for axis in base_axes:
                axis.tick_params(labelbottom=False)
            primary_axes[-1].tick_params(labelbottom=True)
            primary_axes[-1].set_xlabel("UTC (HH:MM)")
            self._configure_time_axis(primary_axes[-1])
        else:
            for index, axis in enumerate(base_axes):
                axis.tick_params(labelbottom=index == len(base_axes) - 1)
        config["solar_axes"] = solar_axes
        if redraw:
            super()._attach_time_value_cursor(
                config["canvas"], base_axes + solar_axes
            )
            config["canvas"].draw_idle()
        return solar_axes

    def _attach_time_value_cursor(self, canvas, axes, *args, **kwargs):
        """Track canvases, but add OMNI only when that window's controls request it."""
        axes = list(axes)
        self._figure_canvases[canvas.figure] = canvas
        labels = " ".join(str(axis.get_ylabel()).lower() for axis in axes)
        if "ulf power" in labels:
            self._last_ulf_canvas = canvas
        solar_axes = self._apply_figure_omni(canvas.figure, redraw=False)
        return super()._attach_time_value_cursor(
            canvas, axes + solar_axes, *args, **kwargs
        )

    def show_manual_stackplot(self) -> None:
        existed = (
            self.manual_stack_window is not None
            and self.manual_stack_window.winfo_exists()
        )
        super().show_manual_stackplot()
        if existed or self.manual_stack_window is None:
            return
        top = next(
            (child for child in self.manual_stack_window.winfo_children()
             if str(child.winfo_class()) in {"TFrame", "Frame"}),
            None,
        )
        if top is None:
            return
        self._manual_omni_vars = self._new_omni_control_variables()

        def changed(variable) -> None:
            if self._validate_omni_selection(
                self._manual_omni_vars, variable, self.manual_stack_window
            ):
                self._rebuild_manual_stackplot()

        self._make_omni_controls(
            top, self._manual_omni_vars, changed, horizontal=True
        )

    def _rebuild_manual_stackplot(self) -> None:
        super()._rebuild_manual_stackplot()
        if self.manual_stack_figure is None or self.manual_stack_canvas is None:
            return
        selected = self._variables_selected(self._manual_omni_vars)
        if not selected or not self.omni_data:
            return
        position = viewer.tk.StringVar(value="top")
        self._configure_figure_omni(
            self.manual_stack_figure,
            self.manual_stack_canvas,
            list(self._manual_stack_axes),
            self._manual_omni_vars,
            position,
        )
        solar = self._apply_figure_omni(self.manual_stack_figure, redraw=False)
        self._layout_manual_stack_with_solar(solar)
        super()._attach_time_value_cursor(
            self.manual_stack_canvas, list(self._manual_stack_axes) + solar
        )
        self.manual_stack_canvas.draw_idle()

    def _layout_manual_stack_with_solar(self, solar_axes) -> None:
        """Give magnetic and solar rows equal physical height in the scroller."""
        figure = self.manual_stack_figure
        canvas = self.manual_stack_canvas
        if figure is None or canvas is None or not solar_axes:
            return
        base_axes = list(self._manual_stack_axes)
        rows = list(solar_axes) + base_axes
        height_in = max(3.4, 0.35 + 1.40 * len(rows))
        figure.set_size_inches(figure.get_figwidth(), height_in, forward=False)
        top = 1.0 - 0.20 / height_in
        bottom = 0.35 / height_in
        gap = 0.10 / height_in
        row_height = (top - bottom - gap * (len(rows) - 1)) / len(rows)
        for index, axis in enumerate(rows):
            y = top - (index + 1) * row_height - index * gap
            axis.set_position([0.12, y, 0.82, row_height])
        widget = canvas.get_tk_widget()
        widget.configure(height=int(round(height_in * figure.dpi)))
        if self.manual_stack_scroll_canvas is not None:
            self.manual_stack_scroll_canvas.after_idle(
                lambda: self.manual_stack_scroll_canvas.configure(
                    scrollregion=self.manual_stack_scroll_canvas.bbox("all")
                )
            )

    def _align_pulsation_scalogram(self, figure, base_axes) -> None:
        if len(base_axes) < 2:
            return
        reference = base_axes[0].get_position()
        scalogram = base_axes[-1]
        scalar_box = scalogram.get_position()
        scalogram.set_position(
            [reference.x0, scalar_box.y0, reference.width, scalar_box.height]
        )
        for axis in figure.axes:
            if axis in base_axes:
                continue
            label = str(axis.get_ylabel()).lower()
            if "wavelet power" in label:
                axis.set_position(
                    [reference.x1 + 0.012, scalar_box.y0, 0.014, scalar_box.height]
                )

    def _manual_index_region_text(self) -> str:
        """Return the geographic bounds used by manual-index construction."""
        try:
            lat_lo, lat_hi = sorted((
                float(self.stack_lat_min_var.get()),
                float(self.stack_lat_max_var.get()),
            ))
            lon_west = float(viewer.normalize_longitude(
                float(self.stack_lon_west_var.get())
            ))
            lon_east = float(viewer.normalize_longitude(
                float(self.stack_lon_east_var.get())
            ))
        except (AttributeError, TypeError, ValueError):
            if self.data is None:
                return ""
            lats = np.asarray(self.data.glat, dtype=float)
            lons = np.asarray(
                viewer.normalize_longitude(self.data.glon), dtype=float
            )
            finite = np.isfinite(lats) & np.isfinite(lons)
            if not np.any(finite):
                return ""
            lat_lo = float(np.nanmin(lats[finite]))
            lat_hi = float(np.nanmax(lats[finite]))
            center, relative, _ = viewer.choose_longitude_window(lons[finite])
            lon_west = float(viewer.normalize_longitude(
                center + np.nanmin(relative)
            ))
            lon_east = float(viewer.normalize_longitude(
                center + np.nanmax(relative)
            ))
        crossing = " (crosses ±180°)" if lon_west > lon_east else ""
        return (
            f"Geographic region used: latitude {lat_lo:g}° to {lat_hi:g}°; "
            f"longitude {lon_west:g}° to {lon_east:g}°{crossing}"
        )

    def _new_figure_window(self, title, figure, default_filename, **kwargs) -> None:
        base_axes = list(kwargs.get("cursor_axes") or self._time_series_axes(figure))
        lower_title = title.lower()
        if lower_title == "manual regional index":
            region_text = self._manual_index_region_text()
            if region_text:
                figure.text(
                    0.5, 0.945, region_text,
                    ha="center", va="top", fontsize=9, color="#333333",
                )
        supported = (
            "wavelet scalogram" in lower_title
            or "pi pulsation" in lower_title
            or "pc pulsation" in lower_title
        )
        if "pi pulsation" in lower_title or "pc pulsation" in lower_title:
            self._align_pulsation_scalogram(figure, base_axes)
        super()._new_figure_window(title, figure, default_filename, **kwargs)
        if not supported or not self._plot_windows:
            return
        window = self._plot_windows[-1]
        canvas = self._figure_canvases.get(figure)
        if canvas is None:
            return
        if "pi pulsation" in lower_title or "pc pulsation" in lower_title:
            # The inherited shared-legend adjustment can reapply the original
            # GridSpec widths, so enforce full alignment once more afterward.
            self._align_pulsation_scalogram(figure, base_axes)
            canvas.draw_idle()
        variables = self._new_omni_control_variables()
        position = viewer.tk.StringVar(value="top")
        children = window.winfo_children()
        container = next(
            (child for child in children
             if str(child.winfo_class()) in {"TFrame", "Frame"}
             and child is not children[0]),
            None,
        )
        controls = viewer.ttk.LabelFrame(
            window, text="Solar wind (OMNI)", padding=(6, 4)
        )
        if container is not None:
            controls.pack(fill=viewer.tk.X, padx=5, pady=(0, 5), before=container)
        else:
            controls.pack(fill=viewer.tk.X, padx=5, pady=(0, 5))

        def changed(variable) -> None:
            if self._validate_omni_selection(variables, variable, window):
                self._apply_figure_omni(figure)

        self._make_omni_controls(
            controls, variables, changed, horizontal=True
        )
        self._configure_figure_omni(
            figure, canvas, base_axes, variables, position
        )

    def plot_multi_station_ulf_power(self, *args, **kwargs) -> None:
        self._last_ulf_canvas = None
        super().plot_multi_station_ulf_power(*args, **kwargs)
        canvas = self._last_ulf_canvas
        if canvas is None or not self._plot_windows:
            return
        window = self._plot_windows[-1]
        method_frame = self._find_label_frame(window, "Power shown in all subplots")
        if method_frame is None:
            return
        parent = method_frame.master
        rows = [
            int(child.grid_info().get("row", -1))
            for child in parent.winfo_children() if child.grid_info()
        ]
        solar_frame = viewer.ttk.LabelFrame(
            parent, text="Solar wind", padding=4
        )
        solar_frame.grid(
            row=max(rows, default=0) + 1, column=0, columnspan=5,
            sticky="ew", padx=2, pady=(0, 6),
        )
        variables = self._new_omni_control_variables()
        position = viewer.tk.StringVar(value="bottom")
        base_axes = [axis for axis in canvas.figure.axes if "ulf power" in str(axis.get_ylabel()).lower()]

        def changed(variable) -> None:
            if self._validate_omni_selection(variables, variable, window):
                self._apply_figure_omni(canvas.figure)

        self._make_omni_controls(
            solar_frame, variables, changed,
            include_position=True, position_var=position,
        )
        self._configure_figure_omni(
            canvas.figure, canvas, base_axes, variables, position
        )


class _SpacecraftData(_OmniPanels):
    """Mission-native spacecraft loading and propagation."""

    SOLAR_SOURCES = ("OMNI (bow-shock propagated)", "ACE (propagate)", "Wind (propagate)")
    SOURCE_DATASETS = {
        "ACE (propagate)": {
            "token": "ace",
            "mfi": "AC_H0_MFI",
            "mfi_parameters": "BGSEc,BGSM",
            "plasma": "AC_H0_SWE",
            "plasma_parameters": "Np,Vp,SC_pos_GSE",
            "mfi_gse": "BGSEc",
            "position": "SC_pos_GSE",
            "speed": "Vp",
            "density": "Np",
        },
        "Wind (propagate)": {
            "token": "wind",
            "mfi": "WI_H0_MFI@0",
            "mfi_parameters": "BGSM,BGSE",
            "plasma": "WI_K0_SWE",
            "plasma_parameters": "SC_pos_gse,V_GSE,Np",
            "mfi_gse": "BGSE",
            "position": "SC_pos_gse",
            "speed": "V_GSE",
            "density": "Np",
        },
    }
    RESOLUTION_SECONDS = {"1 minute": 60, "5 minutes": 300, "1 hour": 3600}
    HAPI_DATA_URL = "https://cdaweb.gsfc.nasa.gov/hapi/data"
    EARTH_RADIUS_KM = 6378.137
    BOW_SHOCK_NOSE_RE = 15.0

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self._solar_source_var = None
        super().__init__(initial_file=initial_file)

    def open_solar_wind_window(self) -> None:
        existed = self.solar_wind_window is not None
        super().open_solar_wind_window()
        if existed or self.solar_wind_window is None:
            return
        tk, ttk = viewer.tk, viewer.ttk
        self.solar_wind_window.title("Solar Wind — CDAWeb OMNI / ACE / Wind")
        self._solar_source_var = tk.StringVar(value=self.SOLAR_SOURCES[0])
        actions = None
        stack = list(self.solar_wind_window.winfo_children())
        while stack:
            widget = stack.pop()
            try:
                children = widget.winfo_children()
            except Exception:
                children = []
            if any(
                str(getattr(child, "cget", lambda _key: "")("text")).strip()
                == "Resolution"
                for child in children
            ):
                actions = widget
                break
            stack.extend(children)
        if actions is None:
            return
        ttk.Label(actions, text="Data source").pack(side=tk.LEFT, padx=(16, 5))
        ttk.Combobox(
            actions,
            textvariable=self._solar_source_var,
            values=self.SOLAR_SOURCES,
            state="readonly",
            width=25,
        ).pack(side=tk.LEFT)
        self._omni_status_var.set(
            "OMNI is officially bow-shock propagated. ACE/Wind selections use "
            "v8 ballistic GSE-X propagation to a nominal 15 Re bow-shock nose."
        )

    def download_omni(self) -> None:
        source = (
            self._solar_source_var.get()
            if self._solar_source_var is not None else self.SOLAR_SOURCES[0]
        )
        if source == self.SOLAR_SOURCES[0]:
            super().download_omni()
            return
        self._download_and_propagate_spacecraft(source)

    @staticmethod
    def _hapi_array(payload: dict[str, Any], name: str) -> np.ndarray:
        parameters = payload.get("parameters", [])
        names = [str(item.get("name", "")) for item in parameters]
        try:
            index = names.index(name)
        except ValueError as exc:
            raise ValueError(f"CDAWeb response omitted {name}.") from exc
        parameter = parameters[index]
        values = np.asarray([row[index] for row in payload.get("data", [])], dtype=float)
        fill = parameter.get("fill")
        if fill is not None:
            try:
                values[np.isclose(values, float(fill))] = np.nan
            except (TypeError, ValueError):
                pass
        values[np.abs(values) >= 1.0e30] = np.nan
        return values

    @classmethod
    def _hapi_time(cls, payload: dict[str, Any]) -> np.ndarray:
        data = payload.get("data", [])
        if not data:
            raise ValueError("CDAWeb returned no samples for this interval.")
        return np.asarray(
            [str(row[0]).replace("Z", "") for row in data], dtype="datetime64[ns]"
        )

    @classmethod
    def _fetch_hapi(cls, dataset, parameters, start, end) -> dict[str, Any]:
        import requests
        response = requests.get(
            cls.HAPI_DATA_URL,
            params={
                "id": dataset,
                "parameters": parameters,
                "time.min": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "time.max": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "format": "json",
            },
            timeout=240,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            detail = response.text.strip().strip(",")[:500]
            raise RuntimeError(
                f"CDAWeb returned an invalid HAPI response: {detail or 'empty response'}"
            ) from exc
        status = payload.get("status", {})
        if int(status.get("code", 1200)) != 1200:
            raise RuntimeError(status.get("message", "CDAWeb HAPI request failed."))
        return payload

    @staticmethod
    def _interpolate(times, values, targets) -> np.ndarray:
        times_s = np.asarray(times, dtype="datetime64[ns]").astype(np.int64) / 1e9
        targets_s = np.asarray(targets, dtype="datetime64[ns]").astype(np.int64) / 1e9
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(times_s) & np.isfinite(values)
        if np.count_nonzero(finite) < 2:
            return np.full(len(targets_s), np.nan)
        x = times_s[finite]
        y = values[finite]
        order = np.argsort(x)
        x, y = x[order], y[order]
        unique = np.concatenate(([True], np.diff(x) > 0))
        output = np.interp(targets_s, x[unique], y[unique], left=np.nan, right=np.nan)
        return output

    @classmethod
    def _propagate_spacecraft_data(
        cls, source: str, spec: dict[str, str], mfi, plasma, start, end, cadence_s
    ) -> dict[str, Any]:
        mfi_times = cls._hapi_time(mfi)
        plasma_times = cls._hapi_time(plasma)
        bgsm = cls._hapi_array(mfi, "BGSM")
        bgse = cls._hapi_array(mfi, spec["mfi_gse"])
        density_native = cls._hapi_array(plasma, spec["density"])
        speed_raw = cls._hapi_array(plasma, spec["speed"])
        speed_native = (
            np.linalg.norm(speed_raw, axis=1) if speed_raw.ndim == 2 else speed_raw
        )
        position = cls._hapi_array(plasma, spec["position"])
        if position.ndim != 2 or position.shape[1] < 1:
            raise ValueError("Spacecraft GSE position is unavailable for propagation.")

        start64 = np.datetime64(start, "s")
        end64 = np.datetime64(end, "s")
        observation_grid = np.arange(
            start64 - np.timedelta64(2, "h"),
            end64 + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")
        bx = cls._interpolate(mfi_times, bgse[:, 0], observation_grid)
        by = cls._interpolate(mfi_times, bgsm[:, 1], observation_grid)
        bz = cls._interpolate(mfi_times, bgsm[:, 2], observation_grid)
        speed = cls._interpolate(plasma_times, speed_native, observation_grid)
        density = cls._interpolate(plasma_times, density_native, observation_grid)
        x_gse = cls._interpolate(plasma_times, position[:, 0], observation_grid)

        target_x_km = cls.BOW_SHOCK_NOSE_RE * cls.EARTH_RADIUS_KM
        with np.errstate(invalid="ignore", divide="ignore"):
            delay_s = (x_gse - target_x_km) / speed
        delay_s[(speed < 100.0) | (delay_s < 0.0) | (delay_s > 4 * 3600.0)] = np.nan
        valid_delay = np.isfinite(delay_s)
        if np.count_nonzero(valid_delay) < 2:
            raise ValueError("Insufficient valid position/speed samples for propagation.")
        arrival_times = observation_grid[valid_delay] + (
            delay_s[valid_delay] * 1e9
        ).astype("timedelta64[ns]")
        output_times = np.arange(
            start64, end64 + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")

        result: dict[str, Any] = {
            "times": output_times,
            "source": source,
            "propagation": (
                "Ballistic 1-D convection from spacecraft GSE X to a nominal "
                "15 Re bow-shock nose using measured solar-wind speed"
            ),
        }
        for name, values in (
            ("IMF Bx (GSE)", bx), ("IMF By (GSM)", by),
            ("IMF Bz (GSM)", bz), ("Solar-wind speed", speed),
            ("Proton density", density),
        ):
            result[name] = cls._interpolate(
                arrival_times, values[valid_delay], output_times
            )
        result["Dynamic pressure"] = (
            1.67262192369e-6
            * result["Proton density"] * result["Solar-wind speed"] ** 2
        )
        return result

    def _download_and_propagate_spacecraft(self, source: str) -> None:
        try:
            start, end = self._solar_interval()
            resolution = self._omni_resolution_var.get().strip()
            cadence_s = self.RESOLUTION_SECONDS[resolution]
            folder = Path(self._omni_folder_var.get()).expanduser().resolve()
            spec = self.SOURCE_DATASETS[source]
        except Exception as exc:
            viewer.messagebox.showerror("Solar-wind download", str(exc))
            return
        self._omni_status_var.set(
            f"Downloading {source.split()[0]} magnetic, plasma, and position data…"
        )

        def worker() -> None:
            try:
                # Extra upstream context is needed because arrival times are later.
                query_start = start - timedelta(hours=4)
                mfi = self._fetch_hapi(
                    spec["mfi"], spec["mfi_parameters"], query_start, end
                )
                plasma = self._fetch_hapi(
                    spec["plasma"], spec["plasma_parameters"], query_start, end
                )
                data = self._propagate_spacecraft_data(
                    source, spec, mfi, plasma, start, end, cadence_s
                )
                target_dir = folder / spec["token"] / resolution.replace(" ", "_") / f"{start:%Y}"
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / (
                    f"{spec['token']}_propagated_{resolution.replace(' ', '')}_"
                    f"{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.npz"
                )
                np.savez_compressed(
                    target,
                    times=data["times"].astype("datetime64[ns]").astype(np.int64),
                    bx=data["IMF Bx (GSE)"], by=data["IMF By (GSM)"],
                    bz=data["IMF Bz (GSM)"], speed=data["Solar-wind speed"],
                    density=data["Proton density"], pressure=data["Dynamic pressure"],
                    source=np.asarray(data["source"]),
                    propagation=np.asarray(data["propagation"]),
                )
                self.root.after(
                    0, lambda: self._finish_omni_load(
                        [target], data, f"Downloaded and propagated {source.split()[0]}"
                    )
                )
            except Exception as exc:
                self.root.after(0, lambda message=str(exc): self._omni_failed(message))
        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _read_propagated_npz(filename: Path, start, end) -> dict[str, Any]:
        with np.load(filename, allow_pickle=False) as product:
            times = product["times"].astype("datetime64[ns]")
            mask = (times >= np.datetime64(start, "ns")) & (times <= np.datetime64(end, "ns"))
            if not np.any(mask):
                raise ValueError("The propagated product has no samples in the requested interval.")
            return {
                "times": times[mask],
                "IMF Bx (GSE)": product["bx"][mask],
                "IMF By (GSM)": product["by"][mask],
                "IMF Bz (GSM)": product["bz"][mask],
                "Solar-wind speed": product["speed"][mask],
                "Proton density": product["density"][mask],
                "Dynamic pressure": product["pressure"][mask],
                "source": str(product["source"]),
                "propagation": str(product["propagation"]),
            }

    def open_existing_omni(self) -> None:
        filenames = viewer.filedialog.askopenfilenames(
            title="Open OMNI CDF or propagated ACE/Wind product",
            filetypes=[
                ("Solar-wind files", "*.cdf *.npz"),
                ("CDF files", "*.cdf"),
                ("Propagated products", "*.npz"),
                ("All files", "*"),
            ],
        )
        if not filenames:
            return
        try:
            start, end = self._solar_interval()
            files = [Path(name).resolve() for name in filenames]
            suffixes = {path.suffix.lower() for path in files}
            if suffixes == {".npz"}:
                if len(files) != 1:
                    raise ValueError("Open one propagated ACE/Wind NPZ product at a time.")
                data = self._read_propagated_npz(files[0], start, end)
            elif suffixes == {".cdf"}:
                data = self._read_omni_files(files, start, end)
            else:
                raise ValueError("Do not mix OMNI CDF and propagated NPZ files.")
            source_name = str(data.get("source", "OMNI"))
            self._finish_omni_load(files, data, f"Opened {source_name}")
        except Exception as exc:
            viewer.messagebox.showerror("Open solar-wind data", str(exc))


class _MultiSourceSolar(_SpacecraftData):
    """Multiple solar sources and shared substorm-onset controls."""

    SOLAR_SOURCES = ("OMNI", "ACE (propagated)", "WIND (propagated)")
    SOURCE_DATASETS = {
        "ACE (propagated)": _SpacecraftData.SOURCE_DATASETS["ACE (propagate)"],
        "WIND (propagated)": _SpacecraftData.SOURCE_DATASETS["Wind (propagate)"],
    }
    SOURCE_STYLES = {
        "OMNI": {"short": "OMNI", "linestyle": "-", "alpha": 0.95},
        "ACE (propagated)": {
            "short": "ACE", "linestyle": "--", "alpha": 0.95,
        },
        "WIND (propagated)": {
            "short": "WIND", "linestyle": ":", "alpha": 1.0,
        },
    }

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self.solar_wind_data: dict[str, dict[str, Any]] = {}
        self.solar_wind_files: dict[str, list[Path]] = {}
        self._solar_source_vars: dict[str, Any] = {}
        self._show_solar_onsets_var = None
        self._onset_plot_records: list[dict[str, Any]] = []
        super().__init__(initial_file=initial_file)

    # ------------------------------------------------------------------
    # Solar-wind window and source selection
    # ------------------------------------------------------------------

    def _selected_solar_sources(self) -> list[str]:
        if not self._solar_source_vars:
            return [self.SOLAR_SOURCES[0]]
        return [
            source for source in self.SOLAR_SOURCES
            if bool(self._solar_source_vars[source].get())
        ]

    def _active_solar_data(self) -> list[tuple[str, dict[str, Any]]]:
        selected = set(self._selected_solar_sources())
        return [
            (source, self.solar_wind_data[source])
            for source in self.SOLAR_SOURCES
            if source in selected and source in self.solar_wind_data
        ]

    @staticmethod
    def _find_action_frame(window) -> Any:
        stack = list(window.winfo_children())
        while stack:
            widget = stack.pop()
            try:
                children = widget.winfo_children()
            except Exception:
                children = []
            if any(
                str(getattr(child, "cget", lambda _key: "")("text")).strip()
                == "Resolution"
                for child in children
            ):
                return widget
            stack.extend(children)
        return None

    def open_solar_wind_window(self) -> None:
        existed = self.solar_wind_window is not None
        # Call v7 directly so v8's single-choice combobox is not installed.
        _OmniPanels.open_solar_wind_window(self)
        if existed or self.solar_wind_window is None:
            return

        tk, ttk = viewer.tk, viewer.ttk
        window = self.solar_wind_window
        window.title("Solar Wind - CDAWeb OMNI/ACE/Wind")
        self._omni_folder_var.set(str(_APPLICATION_ROOT / "solar_wind_data"))
        actions = self._find_action_frame(window)
        if actions is None:
            return

        download_button = None
        open_button = None
        for child in actions.winfo_children():
            try:
                text = str(child.cget("text")).strip()
            except Exception:
                continue
            if text == "Download OMNI":
                download_button = child
                child.configure(text="Download data", command=self.download_omni)
            elif text == "Open existing OMNI":
                open_button = child
                child.configure(
                    text="Open existing data", command=self.open_existing_omni
                )

        before = download_button or open_button
        self._solar_source_vars = {
            source: tk.BooleanVar(value=(source == "OMNI"))
            for source in self.SOLAR_SOURCES
        }
        source_frame = ttk.Frame(actions)
        pack_options = {"side": tk.LEFT, "padx": (0, 12)}
        if before is not None:
            pack_options["before"] = before
        source_frame.pack(**pack_options)
        ttk.Label(source_frame, text="Data Source").pack(
            side=tk.LEFT, padx=(0, 5)
        )
        for source in self.SOLAR_SOURCES:
            ttk.Checkbutton(
                source_frame,
                text=source,
                variable=self._solar_source_vars[source],
                command=self._source_selection_changed,
            ).pack(side=tk.LEFT, padx=(0, 7))

        self._show_solar_onsets_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            actions,
            text="Show substorm onsets",
            variable=self._show_solar_onsets_var,
            command=self._refresh_solar_wind_preview,
        ).pack(side=tk.LEFT, padx=(8, 0))

        for child in window.winfo_children():
            try:
                if str(child.cget("text")) == "Local OMNI folder":
                    child.configure(text="Local solar-wind data folder")
                elif str(child.cget("text")) == "Selected OMNI time series":
                    child.configure(text="Selected solar-wind time series")
            except Exception:
                pass
        self._omni_status_var.set(
            "Select one or more sources. OMNI is CDAWeb bow-shock propagated; "
            "ACE and WIND use ballistic GSE-X propagation to a nominal 15 Re "
            "bow-shock nose."
        )

    def _source_selection_changed(self) -> None:
        active = self._active_solar_data()
        if len(active) == 1:
            self.omni_data = active[0][1]
        self._refresh_solar_wind_preview()
        for figure in list(getattr(self, "_figure_canvases", {})):
            if getattr(figure, "_exploremag_omni_config", None):
                self._apply_figure_omni(figure)

    # ------------------------------------------------------------------
    # Propagated products
    # ------------------------------------------------------------------

    @classmethod
    def _propagate_spacecraft_data(
        cls, source: str, spec: dict[str, str], mfi, plasma,
        start: datetime, end: datetime, cadence_s: int,
    ) -> dict[str, Any]:
        """Propagate one spacecraft product and retain the applied delay."""
        mfi_times = cls._hapi_time(mfi)
        plasma_times = cls._hapi_time(plasma)
        bgsm = cls._hapi_array(mfi, "BGSM")
        bgse = cls._hapi_array(mfi, spec["mfi_gse"])
        density_native = cls._hapi_array(plasma, spec["density"])
        speed_raw = cls._hapi_array(plasma, spec["speed"])
        speed_native = (
            np.linalg.norm(speed_raw, axis=1)
            if speed_raw.ndim == 2 else speed_raw
        )
        position = cls._hapi_array(plasma, spec["position"])
        if position.ndim != 2 or position.shape[1] < 1:
            raise ValueError("Spacecraft GSE position is unavailable for propagation.")

        start64 = np.datetime64(start, "s")
        end64 = np.datetime64(end, "s")
        observation_grid = np.arange(
            start64 - np.timedelta64(2, "h"),
            end64 + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")
        bx = cls._interpolate(mfi_times, bgse[:, 0], observation_grid)
        by = cls._interpolate(mfi_times, bgsm[:, 1], observation_grid)
        bz = cls._interpolate(mfi_times, bgsm[:, 2], observation_grid)
        speed = cls._interpolate(plasma_times, speed_native, observation_grid)
        density = cls._interpolate(plasma_times, density_native, observation_grid)
        x_gse = cls._interpolate(plasma_times, position[:, 0], observation_grid)

        target_x_km = cls.BOW_SHOCK_NOSE_RE * cls.EARTH_RADIUS_KM
        with np.errstate(invalid="ignore", divide="ignore"):
            delay_s = (x_gse - target_x_km) / speed
        delay_s[(speed < 100.0) | (delay_s < 0.0) | (delay_s > 4 * 3600.0)] = np.nan
        valid_delay = np.isfinite(delay_s)
        if np.count_nonzero(valid_delay) < 2:
            raise ValueError(
                "Insufficient valid position/speed samples for propagation."
            )
        arrival_times = observation_grid[valid_delay] + (
            delay_s[valid_delay] * 1e9
        ).astype("timedelta64[ns]")
        output_times = np.arange(
            start64,
            end64 + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")

        result: dict[str, Any] = {
            "times": output_times,
            "source": source,
            "propagation": (
                "Ballistic 1-D convection from spacecraft GSE X to a nominal "
                "15 Re bow-shock nose using measured solar-wind speed"
            ),
            # Delay is interpolated at arrival time, exactly like the aligned
            # physical variables, and retained in seconds in the product.
            "Propagation time": cls._interpolate(
                arrival_times, delay_s[valid_delay], output_times
            ),
        }
        for name, values in (
            ("IMF Bx (GSE)", bx),
            ("IMF By (GSM)", by),
            ("IMF Bz (GSM)", bz),
            ("Solar-wind speed", speed),
            ("Proton density", density),
        ):
            result[name] = cls._interpolate(
                arrival_times, values[valid_delay], output_times
            )
        result["Dynamic pressure"] = (
            1.67262192369e-6
            * result["Proton density"]
            * result["Solar-wind speed"] ** 2
        )
        return result

    @staticmethod
    def _save_propagated_npz(target: Path, data: dict[str, Any]) -> None:
        np.savez_compressed(
            target,
            times=data["times"].astype("datetime64[ns]").astype(np.int64),
            bx=data["IMF Bx (GSE)"],
            by=data["IMF By (GSM)"],
            bz=data["IMF Bz (GSM)"],
            speed=data["Solar-wind speed"],
            density=data["Proton density"],
            pressure=data["Dynamic pressure"],
            propagation_seconds=data["Propagation time"],
            source=np.asarray(data["source"]),
            propagation=np.asarray(data["propagation"]),
        )

    @staticmethod
    def _read_propagated_npz(filename: Path, start, end) -> dict[str, Any]:
        with np.load(filename, allow_pickle=False) as product:
            times = product["times"].astype("datetime64[ns]")
            mask = (
                (times >= np.datetime64(start, "ns"))
                & (times <= np.datetime64(end, "ns"))
            )
            if not np.any(mask):
                raise ValueError(
                    f"{filename.name} has no samples in the requested interval."
                )
            delay = (
                product["propagation_seconds"][mask]
                if "propagation_seconds" in product.files
                else np.full(np.count_nonzero(mask), np.nan)
            )
            return {
                "times": times[mask],
                "IMF Bx (GSE)": product["bx"][mask],
                "IMF By (GSM)": product["by"][mask],
                "IMF Bz (GSM)": product["bz"][mask],
                "Solar-wind speed": product["speed"][mask],
                "Proton density": product["density"][mask],
                "Dynamic pressure": product["pressure"][mask],
                "Propagation time": delay,
                "source": str(np.asarray(product["source"]).item()),
                "propagation": str(np.asarray(product["propagation"]).item()),
            }

    @classmethod
    def _read_propagated_files(
        cls, files: list[Path], start: datetime, end: datetime
    ) -> dict[str, Any]:
        parts = [cls._read_propagated_npz(path, start, end) for path in files]
        sources = {cls._canonical_source(part["source"]) for part in parts}
        if len(sources) != 1:
            raise ValueError("Propagated files from different spacecraft were mixed.")
        keys = tuple(cls.OMNI_PARAMETERS) + ("Propagation time",)
        times = np.concatenate([np.asarray(part["times"]) for part in parts])
        order = np.argsort(times)
        ordered_times = times[order]
        unique = np.concatenate(([True], np.diff(ordered_times.astype(np.int64)) > 0))
        result: dict[str, Any] = {
            "times": ordered_times[unique],
            "source": next(iter(sources)),
            "propagation": parts[0].get("propagation", ""),
        }
        for key in keys:
            values = np.concatenate([np.asarray(part[key]) for part in parts])[order]
            result[key] = values[unique]
        return result

    @classmethod
    def _canonical_source(cls, value: str) -> str:
        text = str(value).strip().lower()
        if "ace" in text:
            return "ACE (propagated)"
        if "wind" in text:
            return "WIND (propagated)"
        return "OMNI"

    # ------------------------------------------------------------------
    # Combined open/download workflows
    # ------------------------------------------------------------------

    def _download_omni_sync(
        self, start: datetime, end: datetime, folder: Path, resolution: str
    ) -> tuple[list[Path], dict[str, Any]]:
        import requests

        dataset, local_subfolder = self.OMNI_RESOLUTIONS[resolution]
        urls: dict[str, dict[str, Any]] = {}
        for query_start, query_end in self._omni_api_intervals(start, end):
            interval = (
                f"{query_start:%Y%m%dT%H%M%SZ},"
                f"{query_end:%Y%m%dT%H%M%SZ}"
            )
            api_url = f"{self.OMNI_API_ROOT}/{dataset}/orig_data/{interval}/"
            response = requests.get(
                api_url, headers={"Accept": "application/json"}, timeout=90
            )
            response.raise_for_status()
            descriptions = response.json().get("FileDescription", [])
            if isinstance(descriptions, dict):
                descriptions = [descriptions]
            for description in descriptions:
                url = str(description.get("Name", "")).strip()
                if url.lower().endswith(".cdf"):
                    urls[url] = description
        if not urls:
            raise RuntimeError(
                f"CDAWeb returned no {resolution} OMNI files for the interval."
            )

        files: list[Path] = []
        for url in sorted(urls):
            parsed_path = Path(urllib.parse.urlparse(url).path)
            year = next(
                (part for part in parsed_path.parts
                 if len(part) == 4 and part.isdigit()),
                str(start.year),
            )
            target = folder / local_subfolder / year / parsed_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = int(urls[url].get("Length", 0) or 0)
            if (
                not target.exists()
                or target.stat().st_size == 0
                or (expected and target.stat().st_size != expected)
            ):
                response = requests.get(url, timeout=240)
                response.raise_for_status()
                target.write_bytes(response.content)
            files.append(target)
        data = self._read_omni_files(files, start, end)
        data["source"] = "OMNI"
        return files, data

    def _download_spacecraft_sync(
        self, source: str, start: datetime, end: datetime,
        folder: Path, resolution: str,
    ) -> tuple[list[Path], dict[str, Any]]:
        spec = self.SOURCE_DATASETS[source]
        query_start = start - timedelta(hours=4)
        mfi = self._fetch_hapi(
            spec["mfi"], spec["mfi_parameters"], query_start, end
        )
        plasma = self._fetch_hapi(
            spec["plasma"], spec["plasma_parameters"], query_start, end
        )
        data = self._propagate_spacecraft_data(
            source, spec, mfi, plasma, start, end,
            self.RESOLUTION_SECONDS[resolution],
        )
        target_dir = (
            folder / spec["token"] / resolution.replace(" ", "_") / f"{start:%Y}"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / (
            f"{spec['token']}_propagated_{resolution.replace(' ', '')}_"
            f"{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.npz"
        )
        self._save_propagated_npz(target, data)
        return [target], data

    def download_omni(self) -> None:
        sources = self._selected_solar_sources()
        if not sources:
            viewer.messagebox.showerror(
                "Download data", "Select at least one data source."
            )
            return
        try:
            start, end = self._solar_interval()
            folder = Path(self._omni_folder_var.get()).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            resolution = self._omni_resolution_var.get().strip()
            if resolution not in self.OMNI_RESOLUTIONS:
                raise ValueError(f"Unknown resolution: {resolution}")
        except Exception as exc:
            viewer.messagebox.showerror("Download data", str(exc))
            return
        self._omni_status_var.set(
            "Downloading " + ", ".join(self.SOURCE_STYLES[s]["short"] for s in sources) + "…"
        )

        def worker() -> None:
            files_by_source: dict[str, list[Path]] = {}
            data_by_source: dict[str, dict[str, Any]] = {}
            try:
                for source in sources:
                    self.root.after(
                        0,
                        lambda current=source: self._omni_status_var.set(
                            f"Downloading and preparing {current}…"
                        ),
                    )
                    if source == "OMNI":
                        files, data = self._download_omni_sync(
                            start, end, folder, resolution
                        )
                    else:
                        files, data = self._download_spacecraft_sync(
                            source, start, end, folder, resolution
                        )
                    files_by_source[source] = files
                    data_by_source[source] = data
                self.root.after(
                    0,
                    lambda: self._finish_solar_load(
                        files_by_source, data_by_source, "Downloaded"
                    ),
                )
            except Exception as exc:
                self.root.after(
                    0, lambda message=str(exc): self._solar_load_failed(message)
                )

        threading.Thread(target=worker, daemon=True).start()

    def open_existing_omni(self) -> None:
        sources = self._selected_solar_sources()
        if not sources:
            viewer.messagebox.showerror(
                "Open existing data", "Select at least one data source."
            )
            return
        filenames = viewer.filedialog.askopenfilenames(
            title="Open selected OMNI CDF and/or propagated ACE/WIND products",
            filetypes=[
                ("Solar-wind files", "*.cdf *.npz"),
                ("OMNI CDF files", "*.cdf"),
                ("Propagated products", "*.npz"),
                ("All files", "*"),
            ],
        )
        if not filenames:
            return
        try:
            start, end = self._solar_interval()
            paths = [Path(name).resolve() for name in filenames]
            cdf_files = [path for path in paths if path.suffix.lower() == ".cdf"]
            npz_files = [path for path in paths if path.suffix.lower() == ".npz"]
            if len(cdf_files) + len(npz_files) != len(paths):
                raise ValueError("Only CDAWeb CDF and propagated NPZ files are supported.")

            grouped_npz: dict[str, list[Path]] = {}
            for path in npz_files:
                with np.load(path, allow_pickle=False) as product:
                    source = self._canonical_source(
                        str(np.asarray(product["source"]).item())
                    )
                grouped_npz.setdefault(source, []).append(path)

            files_by_source: dict[str, list[Path]] = {}
            data_by_source: dict[str, dict[str, Any]] = {}
            for source in sources:
                if source == "OMNI":
                    if not cdf_files:
                        raise ValueError("Select one or more OMNI CDF files.")
                    data = self._read_omni_files(cdf_files, start, end)
                    data["source"] = "OMNI"
                    files_by_source[source] = cdf_files
                else:
                    source_files = grouped_npz.get(source, [])
                    if not source_files:
                        raise ValueError(f"Select a {source} NPZ product.")
                    data = self._read_propagated_files(source_files, start, end)
                    files_by_source[source] = source_files
                data_by_source[source] = data
            self._finish_solar_load(files_by_source, data_by_source, "Opened")
        except Exception as exc:
            viewer.messagebox.showerror("Open existing data", str(exc))

    def _finish_solar_load(
        self,
        files_by_source: dict[str, list[Path]],
        data_by_source: dict[str, dict[str, Any]],
        verb: str,
    ) -> None:
        self.solar_wind_files.update(files_by_source)
        self.solar_wind_data.update(data_by_source)
        selected_loaded = [
            source for source in self._selected_solar_sources()
            if source in self.solar_wind_data
        ]
        # The inherited plotting/analysis controls continue to see a normal
        # single-source dictionary.  Multi-source drawing uses solar_wind_data.
        if selected_loaded:
            self.omni_data = self.solar_wind_data[selected_loaded[0]]
            self.omni_files = [
                path for source in selected_loaded
                for path in self.solar_wind_files.get(source, [])
            ]
        sample_text = ", ".join(
            f"{self.SOURCE_STYLES[source]['short']} "
            f"({len(data_by_source[source]['times']):,} samples)"
            for source in data_by_source
        )
        self._omni_status_var.set(f"{verb}: {sample_text}.")
        self._refresh_solar_wind_preview()

    def _solar_load_failed(self, message: str) -> None:
        self._omni_status_var.set("Solar-wind data load failed.")
        viewer.messagebox.showerror("Solar-wind data", message)

    # ------------------------------------------------------------------
    # Multi-source rendering and propagation-time subplot
    # ------------------------------------------------------------------

    def _selected_omni_groups(
        self, selected_names: Optional[list[str]] = None
    ) -> list[tuple[str, list[str]]]:
        groups = _OmniPanels._selected_omni_groups(
            self, selected_names
        )
        if any(
            source != "OMNI" and "Propagation time" in data
            for source, data in self._active_solar_data()
        ):
            groups.append(("propagation", ["Propagation time"]))
        return groups

    def _draw_omni_group(self, axis, group: str, names: list[str]) -> list[Any]:
        active = self._active_solar_data()
        if not active and not self._solar_source_vars and self.omni_data:
            active = [(self._canonical_source(self.omni_data.get("source", "OMNI")), self.omni_data)]
        if not active:
            axis.grid(True, alpha=0.25)
            axis.text(
                0.5, 0.5, "No selected source is loaded",
                transform=axis.transAxes, ha="center", va="center", fontsize=9,
            )
            return [axis]
        if len(active) == 1 and group != "propagation":
            saved = self.omni_data
            try:
                self.omni_data = active[0][1]
                return _OmniPanels._draw_omni_group(
                    self, axis, group, names
                )
            finally:
                self.omni_data = saved

        axis.grid(True, alpha=0.25)
        if group == "propagation":
            plotted = 0
            for source, data in active:
                if source == "OMNI" or "Propagation time" not in data:
                    continue
                style = self.SOURCE_STYLES[source]
                delay_minutes = np.asarray(data["Propagation time"], dtype=float) / 60.0
                if not np.any(np.isfinite(delay_minutes)):
                    continue
                axis.plot(
                    data["times"], delay_minutes,
                    color="#7b3294", linestyle=style["linestyle"],
                    alpha=style["alpha"], linewidth=1.15,
                    label=style["short"],
                )
                plotted += 1
            axis.set_ylabel("Propagation\ntime (min)")
            axis.set_title("Propagation time", fontsize=10)
            if plotted:
                axis.legend(loc="upper right", ncol=plotted, fontsize=8)
            else:
                axis.text(
                    0.5, 0.5, "Propagation values unavailable in this product",
                    transform=axis.transAxes, ha="center", va="center", fontsize=9,
                )
            return [axis]

        colors = {
            "IMF Bx (GSE)": "#1f77b4",
            "IMF By (GSM)": "#ff7f0e",
            "IMF Bz (GSM)": "#2ca02c",
            "Proton density": "#9467bd",
            "Solar-wind speed": "#d62728",
            "Dynamic pressure": "#6a3d9a",
        }
        short_names = {
            "IMF Bx (GSE)": "Bx GSE",
            "IMF By (GSM)": "By GSM",
            "IMF Bz (GSM)": "Bz GSM",
            "Proton density": "Density",
            "Solar-wind speed": "Speed",
            "Dynamic pressure": "Dynamic pressure",
        }
        axes = [axis]
        speed_axis = None
        for source, data in active:
            style = self.SOURCE_STYLES[source]
            for name in names:
                target = axis
                if group == "plasma" and name == "Solar-wind speed" and "Proton density" in names:
                    if speed_axis is None:
                        speed_axis = axis.twinx()
                        axes.append(speed_axis)
                    target = speed_axis
                target.plot(
                    data["times"], data[name], color=colors[name],
                    linestyle=style["linestyle"], alpha=style["alpha"],
                    linewidth=1.0,
                    label=f"{short_names[name]} — {style['short']}",
                )

        if group == "magnetic":
            axis.set_ylabel("IMF (nT)")
        elif group == "plasma":
            if "Proton density" in names:
                axis.set_ylabel("Density (cm⁻³)", color=colors["Proton density"])
                axis.tick_params(axis="y", labelcolor=colors["Proton density"])
            elif "Solar-wind speed" in names:
                axis.set_ylabel("Speed (km/s)", color=colors["Solar-wind speed"])
                axis.tick_params(axis="y", labelcolor=colors["Solar-wind speed"])
            if speed_axis is not None:
                speed_axis.set_ylabel("Speed (km/s)", color=colors["Solar-wind speed"])
                speed_axis.tick_params(axis="y", labelcolor=colors["Solar-wind speed"])
        else:
            axis.set_ylabel("Pressure (nPa)")

        handles: list[Any] = []
        labels: list[str] = []
        for current in axes:
            current_handles, current_labels = current.get_legend_handles_labels()
            handles.extend(current_handles)
            labels.extend(current_labels)
        if handles:
            axis.legend(handles, labels, loc="upper right", ncol=min(3, len(handles)), fontsize=8)
        return axes

    def _draw_onsets_on_axes(self, axes: list[Any]) -> list[Any]:
        artists: list[Any] = []
        if not self.selected_substorm_events:
            return artists
        for index, axis in enumerate(axes):
            artists.extend(
                self._draw_selected_substorm_lines(
                    axis,
                    show_numbers=(index == 0),
                    line_color="#e31a1c",
                    line_alpha=0.9,
                    line_zorder=5.0,
                )
            )
        return artists

    def _refresh_solar_wind_preview(self) -> None:
        _OmniPanels._refresh_solar_wind_preview(self)
        canvas = self._omni_preview_canvas
        if canvas is None:
            return
        figure = canvas.figure
        old = getattr(figure, "_exploremag_onset_artists", [])
        for artist in old:
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        show = (
            self._show_solar_onsets_var is None
            or bool(self._show_solar_onsets_var.get())
        )
        primary_axes = [axis for axis in figure.axes if not hasattr(axis, "_exploremag_twin")]
        # Exclude duplicate twinx axes by retaining axes with a title or a left ylabel.
        primary_axes = [
            axis for axis in primary_axes
            if axis.yaxis.get_label_position() == "left"
        ]
        artists = self._draw_onsets_on_axes(primary_axes) if show else []
        figure._exploremag_onset_artists = artists
        canvas.draw_idle()

    # ------------------------------------------------------------------
    # Onset controls for SML and regional/custom index windows
    # ------------------------------------------------------------------

    @staticmethod
    def _is_onset_target_window(title: str, figure) -> bool:
        lower_title = title.lower()
        if any(
            token in lower_title
            for token in ("supermag indices", "sml", "regional index")
        ):
            return True
        labels = " ".join(
            f"{axis.get_title()} {axis.get_ylabel()}".lower()
            for axis in figure.axes
        )
        return "sml" in labels or "manual index" in labels

    @staticmethod
    def _onset_axes_for_figure(figure, requested_axes=None) -> list[Any]:
        if requested_axes:
            return [axis for axis in requested_axes if axis in figure.axes]
        time_axes = _GroundAnalysis._time_series_axes(figure)
        if time_axes:
            return time_axes
        return [
            axis for axis in figure.axes
            if "smu" in axis.get_title().lower()
            or "sml" in axis.get_title().lower()
        ]

    def _new_figure_window(self, title, figure, default_filename, **kwargs) -> None:
        is_target = self._is_onset_target_window(title, figure)
        cursor_axes = list(kwargs.get("cursor_axes") or [])
        if is_target and not cursor_axes:
            cursor_axes = self._onset_axes_for_figure(figure)
            if cursor_axes:
                # This also lets v7 retain the canvas needed for live marker
                # updates in image-style SMU_R/SML_R windows.
                kwargs["cursor_axes"] = cursor_axes
        _OmniPanels._new_figure_window(
            self, title, figure, default_filename, **kwargs
        )
        if not is_target or not self._plot_windows:
            return
        window = self._plot_windows[-1]
        canvas = self._figure_canvases.get(figure)
        if canvas is None:
            return
        axes = self._onset_axes_for_figure(figure, cursor_axes)
        if not axes:
            return

        variable = viewer.tk.BooleanVar(value=True)
        record: dict[str, Any] = {
            "window": window,
            "canvas": canvas,
            "axes": axes,
            "variable": variable,
            "artists": [],
        }
        controls = viewer.ttk.Frame(window, padding=(6, 2))
        container = next(
            (child for child in window.winfo_children()
             if str(child.winfo_class()) in {"TFrame", "Frame"}
             and any(str(grand.winfo_class()) == "Canvas" for grand in child.winfo_children())),
            None,
        )
        pack_options = {"fill": viewer.tk.X, "padx": 5, "pady": (0, 4)}
        if container is not None:
            pack_options["before"] = container
        controls.pack(**pack_options)
        viewer.ttk.Checkbutton(
            controls,
            text="Show substorm onsets",
            variable=variable,
            command=lambda item=record: self._refresh_onset_record(item),
        ).pack(side=viewer.tk.LEFT)
        self._onset_plot_records.append(record)
        self._refresh_onset_record(record)

    def _refresh_onset_record(self, record: dict[str, Any]) -> None:
        for artist in record.get("artists", []):
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        record["artists"] = []
        window = record.get("window")
        if window is None or not window.winfo_exists():
            return
        if bool(record["variable"].get()):
            record["artists"] = self._draw_onsets_on_axes(record["axes"])
        record["canvas"].draw_idle()

    def _refresh_onset_plot_records(self) -> None:
        active: list[dict[str, Any]] = []
        for record in self._onset_plot_records:
            window = record.get("window")
            if window is not None and window.winfo_exists():
                self._refresh_onset_record(record)
                active.append(record)
        self._onset_plot_records = active
        if self.solar_wind_window is not None:
            try:
                if self.solar_wind_window.winfo_exists():
                    self._refresh_solar_wind_preview()
            except Exception:
                pass

    def apply_selected_substorms(self) -> None:
        super().apply_selected_substorms()
        self._refresh_onset_plot_records()

    def unmark_substorm_onsets(self) -> None:
        super().unmark_substorm_onsets()
        self._refresh_onset_plot_records()


class _SolarTimingAndULFMaps(_MultiSourceSolar):
    """Solar time shifts and comparative ULF maps."""

    RATIO_PRESETS = {
        "24–96 s / 150–600 s": (24.0, 96.0, 150.0, 600.0),
        "60–100 s / 150–600 s": (60.0, 100.0, 150.0, 600.0),
        "80–120 s / 150–600 s": (80.0, 120.0, 150.0, 600.0),
        "24–96 s / 80–120 s": (24.0, 96.0, 80.0, 120.0),
        "60–100 s / 80–120 s": (60.0, 100.0, 80.0, 120.0),
    }
    RATIO_STATISTICS = {
        "Ratio at selected time": "selected",
        "Maximum ratio in analysis interval": "maximum",
        "Median ratio in analysis interval": "median",
        "Ratio at each station's detected ULF onset time": "onset",
    }

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self._solar_shift_vars: dict[str, Any] = {}
        self._solar_shift_seconds = {
            "ACE (propagated)": 0.0,
            "WIND (propagated)": 0.0,
        }
        self._capture_ulf_onset_results = False
        self._captured_ulf_settings: Optional[dict[str, Any]] = None
        self._captured_ulf_results: list[dict[str, Any]] = []
        self.ulf_ratio_window = None
        super().__init__(initial_file=initial_file)

    # ------------------------------------------------------------------
    # Solar wind: OMNI Timeshift and user-controlled ACE/WIND shifts
    # ------------------------------------------------------------------

    def open_solar_wind_window(self) -> None:
        existed = self.solar_wind_window is not None
        super().open_solar_wind_window()
        if existed or self.solar_wind_window is None:
            return
        actions = self._find_action_frame(self.solar_wind_window)
        if actions is None:
            return
        tk, ttk = viewer.tk, viewer.ttk
        stack = list(actions.winfo_children())
        while stack:
            widget = stack.pop()
            try:
                text = str(widget.cget("text"))
                if text == "ACE (propagated)":
                    widget.configure(text="ACE (raw timestamps)")
                elif text == "WIND (propagated)":
                    widget.configure(text="WIND (raw timestamps)")
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass
        choices = next(
            (
                child for child in self.solar_wind_window.winfo_children()
                if str(getattr(child, "cget", lambda _key: "")("text"))
                == "Solar-wind subplots"
            ),
            None,
        )
        shift_frame = ttk.Frame(self.solar_wind_window, padding=(8, 3))
        pack_options = {"fill": tk.X}
        if choices is not None:
            pack_options["before"] = choices
        shift_frame.pack(**pack_options)
        self._solar_shift_vars = {}
        for source, label in (
            ("ACE (propagated)", "ACE time shift (s)"),
            ("WIND (propagated)", "WIND time shift (s)"),
        ):
            variable = tk.StringVar(
                value=f"{self._solar_shift_seconds.get(source, 0.0):g}"
            )
            self._solar_shift_vars[source] = variable
            ttk.Label(shift_frame, text=label).pack(side=tk.LEFT, padx=(0, 4))
            entry = ttk.Entry(shift_frame, textvariable=variable, width=8)
            entry.pack(side=tk.LEFT, padx=(0, 8))
            variable.trace_add(
                "write", lambda *_args, selected=source: self._solar_shift_changed(selected)
            )
        self._omni_status_var.set(
            "ACE and WIND are displayed on their unshifted observation-time grid. "
            "Enter an optional shift in seconds; positive values move that source forward."
        )

    def _solar_shift_changed(self, source: str) -> None:
        variable = self._solar_shift_vars.get(source)
        if variable is None:
            return
        text = variable.get().strip()
        try:
            value = float(text)
            if not np.isfinite(value):
                raise ValueError
        except ValueError:
            return
        self._solar_shift_seconds[source] = value
        self._refresh_solar_wind_preview()
        for figure in list(getattr(self, "_figure_canvases", {})):
            if getattr(figure, "_exploremag_omni_config", None):
                self._apply_figure_omni(figure)

    def _source_plot_times(self, source: str, data: dict[str, Any]) -> np.ndarray:
        times = np.asarray(data["times"], dtype="datetime64[ns]")
        seconds = float(self._solar_shift_seconds.get(source, 0.0))
        if source == "OMNI" or seconds == 0.0:
            return times
        nanoseconds = int(np.rint(seconds * 1.0e9))
        return times + np.timedelta64(nanoseconds, "ns")

    @classmethod
    def _read_omni_files(cls, files, start=None, end=None) -> dict[str, Any]:
        """Read normal OMNI parameters plus the native Timeshift variable."""
        data = super()._read_omni_files(files, start, end)
        try:
            import cdflib
        except ImportError:
            data["Propagation time"] = np.full(len(data["times"]), np.nan)
            return data

        values_by_time: dict[int, float] = {}
        for filename in files:
            cdf = cdflib.CDF(str(filename))
            try:
                variables = cls._cdf_variables(cdf)
                lookup = {name.lower(): name for name in variables}
                epoch_name = next(
                    (lookup[key] for key in ("epoch", "epoch1", "time") if key in lookup),
                    None,
                )
                shift_name = lookup.get("timeshift")
                if epoch_name is None or shift_name is None:
                    continue
                times = np.asarray(
                    cdflib.cdfepoch.to_datetime(cdf.varget(epoch_name)),
                    dtype="datetime64[ns]",
                )
                shifts = np.asarray(cdf.varget(shift_name), dtype=float).squeeze()
                if shifts.ndim != 1 or len(shifts) != len(times):
                    continue
                attributes = cdf.varattsget(shift_name)
                if isinstance(attributes, dict):
                    fill = attributes.get("FILLVAL")
                    if fill is not None:
                        try:
                            shifts[np.isclose(shifts, float(np.asarray(fill).squeeze()))] = np.nan
                        except (TypeError, ValueError):
                            pass
                    valid_min = attributes.get("VALIDMIN")
                    valid_max = attributes.get("VALIDMAX")
                    if valid_min is not None:
                        shifts[shifts < float(np.asarray(valid_min).squeeze())] = np.nan
                    if valid_max is not None:
                        shifts[shifts > float(np.asarray(valid_max).squeeze())] = np.nan
                for stamp, shift in zip(times.astype(np.int64), shifts):
                    values_by_time[int(stamp)] = float(shift)
            finally:
                close = getattr(cdf, "close", None)
                if callable(close):
                    close()
        data["Propagation time"] = np.asarray(
            [values_by_time.get(int(stamp), np.nan)
             for stamp in np.asarray(data["times"], dtype="datetime64[ns]").astype(np.int64)],
            dtype=float,
        )
        return data

    @classmethod
    def _raw_spacecraft_data(
        cls, source: str, spec: dict[str, str], mfi, plasma,
        start: datetime, end: datetime, cadence_s: int,
    ) -> dict[str, Any]:
        """Place ACE/WIND values on an unshifted regular observation-time grid."""
        mfi_times = cls._hapi_time(mfi)
        plasma_times = cls._hapi_time(plasma)
        bgsm = cls._hapi_array(mfi, "BGSM")
        bgse = cls._hapi_array(mfi, spec["mfi_gse"])
        density_native = cls._hapi_array(plasma, spec["density"])
        speed_raw = cls._hapi_array(plasma, spec["speed"])
        speed_native = (
            np.linalg.norm(speed_raw, axis=1)
            if speed_raw.ndim == 2 else speed_raw
        )
        output_times = np.arange(
            np.datetime64(start, "s"),
            np.datetime64(end, "s") + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")
        result: dict[str, Any] = {
            "times": output_times,
            "source": source,
            "propagation": "None; unshifted spacecraft observation timestamps",
        }
        result["IMF Bx (GSE)"] = cls._interpolate(
            mfi_times, bgse[:, 0], output_times
        )
        result["IMF By (GSM)"] = cls._interpolate(
            mfi_times, bgsm[:, 1], output_times
        )
        result["IMF Bz (GSM)"] = cls._interpolate(
            mfi_times, bgsm[:, 2], output_times
        )
        result["Solar-wind speed"] = cls._interpolate(
            plasma_times, speed_native, output_times
        )
        result["Proton density"] = cls._interpolate(
            plasma_times, density_native, output_times
        )
        result["Dynamic pressure"] = (
            1.67262192369e-6
            * result["Proton density"]
            * result["Solar-wind speed"] ** 2
        )
        return result

    @staticmethod
    def _save_raw_spacecraft_npz(target: Path, data: dict[str, Any]) -> None:
        np.savez_compressed(
            target,
            times=data["times"].astype("datetime64[ns]").astype(np.int64),
            bx=data["IMF Bx (GSE)"],
            by=data["IMF By (GSM)"],
            bz=data["IMF Bz (GSM)"],
            speed=data["Solar-wind speed"],
            density=data["Proton density"],
            pressure=data["Dynamic pressure"],
            source=np.asarray(data["source"]),
            propagation=np.asarray(data["propagation"]),
            timestamp_mode=np.asarray("raw_observation_time"),
        )

    @staticmethod
    def _read_propagated_npz(filename: Path, start, end) -> dict[str, Any]:
        """Open only v10 raw ACE/WIND products, never mislabeled legacy shifts."""
        with np.load(filename, allow_pickle=False) as product:
            source = _SolarTimingAndULFMaps._canonical_source(
                str(np.asarray(product["source"]).item())
            )
            mode = (
                str(np.asarray(product["timestamp_mode"]).item())
                if "timestamp_mode" in product.files else ""
            )
        if source != "OMNI" and mode != "raw_observation_time":
            raise ValueError(
                f"{filename.name} is a legacy ACE/WIND product whose timestamps "
                "were already propagated. Its raw timestamps cannot be recovered; "
                "download the source again with ExploreMag."
            )
        return _MultiSourceSolar._read_propagated_npz(filename, start, end)

    def _download_spacecraft_sync(
        self, source: str, start: datetime, end: datetime,
        folder: Path, resolution: str,
    ) -> tuple[list[Path], dict[str, Any]]:
        spec = self.SOURCE_DATASETS[source]
        # Extra context stabilizes interpolation at the requested boundaries;
        # no arrival-time propagation is applied.
        query_start = start - timedelta(hours=1)
        query_end = end + timedelta(hours=1)
        mfi = self._fetch_hapi(
            spec["mfi"], spec["mfi_parameters"], query_start, query_end
        )
        plasma_parameters = ",".join(
            parameter for parameter in spec["plasma_parameters"].split(",")
            if parameter.strip() != spec["position"]
        )
        plasma = self._fetch_hapi(
            spec["plasma"], plasma_parameters, query_start, query_end
        )
        data = self._raw_spacecraft_data(
            source, spec, mfi, plasma, start, end,
            self.RESOLUTION_SECONDS[resolution],
        )
        target_dir = (
            folder / spec["token"] / resolution.replace(" ", "_") / f"{start:%Y}"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / (
            f"{spec['token']}_raw_{resolution.replace(' ', '')}_"
            f"{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.npz"
        )
        self._save_raw_spacecraft_npz(target, data)
        return [target], data

    def _selected_omni_groups(
        self, selected_names: Optional[list[str]] = None
    ) -> list[tuple[str, list[str]]]:
        groups = _OmniPanels._selected_omni_groups(
            self, selected_names
        )
        if any(
            source == "OMNI" and "Propagation time" in data
            for source, data in self._active_solar_data()
        ):
            groups.append(("propagation", ["Propagation time"]))
        return groups

    def _draw_omni_group(self, axis, group: str, names: list[str]) -> list[Any]:
        if group == "propagation":
            axis.grid(True, alpha=0.25)
            plotted = False
            for source, data in self._active_solar_data():
                if source != "OMNI" or "Propagation time" not in data:
                    continue
                values = np.asarray(data["Propagation time"], dtype=float)
                if not np.any(np.isfinite(values)):
                    continue
                axis.plot(
                    data["times"], values, color="#7b3294", linewidth=1.05,
                    label="OMNI Timeshift",
                )
                plotted = True
            axis.set_ylabel("Propagation\ntime (s)")
            axis.set_title("Propagation time", fontsize=10)
            if plotted:
                axis.legend(loc="upper right", fontsize=8)
            else:
                axis.text(
                    0.5, 0.5, "OMNI Timeshift is unavailable",
                    transform=axis.transAxes, ha="center", va="center", fontsize=9,
                )
            return [axis]

        original = self.solar_wind_data
        shifted: dict[str, dict[str, Any]] = {}
        for source, data in original.items():
            shifted_data = dict(data)
            shifted_data["times"] = self._source_plot_times(source, data)
            shifted[source] = shifted_data
        self.solar_wind_data = shifted
        try:
            return super()._draw_omni_group(axis, group, names)
        finally:
            self.solar_wind_data = original

    def _refresh_solar_wind_preview(self) -> None:
        super()._refresh_solar_wind_preview()
        canvas = self._omni_preview_canvas
        active = self._active_solar_data()
        if canvas is None or not active:
            return
        shifted_times = [self._source_plot_times(source, data) for source, data in active]
        finite_ranges = [times for times in shifted_times if len(times)]
        if not finite_ranges:
            return
        start = min(times[0] for times in finite_ranges)
        end = max(times[-1] for times in finite_ranges)
        primary_axes = [
            axis for axis in canvas.figure.axes
            if axis.yaxis.get_label_position() == "left"
        ]
        if primary_axes:
            primary_axes[-1].set_xlim(start, end)
            for artist in getattr(canvas.figure, "_exploremag_onset_artists", []):
                try:
                    artist.remove()
                except (ValueError, AttributeError):
                    pass
            show_onsets = (
                self._show_solar_onsets_var is None
                or bool(self._show_solar_onsets_var.get())
            )
            canvas.figure._exploremag_onset_artists = (
                self._draw_onsets_on_axes(primary_axes) if show_onsets else []
            )
            canvas.draw_idle()

    # ------------------------------------------------------------------
    # Shared scalar ULF contour-map renderer
    # ------------------------------------------------------------------

    def _create_ulf_scalar_contour_map(
        self,
        station_indices: np.ndarray,
        values: np.ndarray,
        *,
        window_title: str,
        filename: str,
        map_title: str,
        colorbar_label: str,
        value_format,
        cmap: str = "viridis",
        symmetric: bool = False,
        footer: str = "",
    ) -> None:
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        station_indices = np.asarray(station_indices, dtype=int)
        values = np.asarray(values, dtype=float)
        lats = np.asarray(self.data.glat[station_indices], dtype=float)
        lons = np.asarray(
            viewer.normalize_longitude(self.data.glon[station_indices]), dtype=float
        )
        finite = np.isfinite(values) & np.isfinite(lats) & np.isfinite(lons)
        station_indices, values = station_indices[finite], values[finite]
        lats, lons = lats[finite], lons[finite]
        if len(values) < 3:
            raise ValueError("At least three stations with finite values are required.")
        codes = np.asarray(self.data.station_codes[station_indices], dtype=str)

        all_finite = np.isfinite(self.data.glat) & np.isfinite(self.data.glon)
        all_lats = np.asarray(self.data.glat[all_finite], dtype=float)
        all_lons = np.asarray(
            viewer.normalize_longitude(self.data.glon[all_finite]), dtype=float
        )
        center_lon, all_relative_lons, data_lon_span = viewer.choose_longitude_window(
            all_lons
        )
        relative_lons = np.asarray(
            viewer.normalize_longitude(lons - center_lon), dtype=float
        )
        points = np.column_stack((relative_lons, lats))
        centred = points - np.mean(points, axis=0, keepdims=True)
        if np.linalg.matrix_rank(centred) < 2:
            raise ValueError(
                "The successful stations are nearly collinear; a 2-D contour map "
                "requires latitude and longitude coverage."
            )
        if scipy_Rbf is None:
            raise RuntimeError("SciPy's thin-plate radial-basis interpolator is unavailable.")

        data_lat_min, data_lat_max = float(np.min(all_lats)), float(np.max(all_lats))
        data_lat_pad = max(2.0, 0.12 * max(data_lat_max - data_lat_min, 1.0))
        data_rel_min = float(np.min(all_relative_lons))
        data_rel_max = float(np.max(all_relative_lons))
        data_lon_pad = max(3.0, 0.12 * max(data_rel_max - data_rel_min, 1.0))
        x_pad = max(3.0, 0.10 * max(float(np.ptp(relative_lons)), 1.0))
        y_pad = max(2.0, 0.10 * max(float(np.ptp(lats)), 1.0))
        x_grid = np.linspace(
            float(np.min(relative_lons)) - x_pad,
            float(np.max(relative_lons)) + x_pad,
            180,
        )
        y_grid = np.linspace(
            float(np.min(lats)) - y_pad,
            float(np.max(lats)) + y_pad,
            150,
        )
        grid_x, grid_y = np.meshgrid(x_grid, y_grid)
        rbf = scipy_Rbf(
            relative_lons, lats, values, function="thin_plate", smooth=1.0e-8
        )
        grid_values = np.asarray(rbf(grid_x, grid_y), dtype=float)
        if getattr(viewer, "griddata", None) is not None:
            hull_support = viewer.griddata(
                points,
                np.ones(len(points), dtype=float),
                (grid_x, grid_y),
                method="linear",
            )
            grid_values[~np.isfinite(hull_support)] = np.nan

        value_min, value_max = float(np.min(values)), float(np.max(values))
        if symmetric:
            bound = max(abs(value_min), abs(value_max), 1.0e-6)
            value_min, value_max = -bound, bound
        elif np.isclose(value_min, value_max):
            padding = max(abs(value_min) * 0.05, 1.0e-6)
            value_min, value_max = value_min - padding, value_max + padding
        grid_values = np.clip(grid_values, value_min, value_max)
        levels = np.linspace(value_min, value_max, 17)

        figure = Figure(figsize=(12.5, 8.5), dpi=100)
        if viewer.HAS_CARTOPY:
            projection = viewer.ccrs.PlateCarree(central_longitude=center_lon)
            axis = figure.add_subplot(111, projection=projection)
            axis.add_feature(viewer.cfeature.LAND, facecolor="#f0f0f0", edgecolor="none")
            axis.add_feature(viewer.cfeature.OCEAN, facecolor="white")
            axis.add_feature(viewer.cfeature.COASTLINE, linewidth=0.7)
            axis.add_feature(viewer.cfeature.BORDERS, linewidth=0.5, linestyle=":")
            axis.add_feature(viewer.cfeature.LAKES, alpha=0.45)
            grid = axis.gridlines(
                crs=viewer.ccrs.PlateCarree(), draw_labels=True,
                linewidth=0.45, alpha=0.45, linestyle="--",
            )
            grid.top_labels = False
            grid.right_labels = False
            if data_lon_span >= 330.0:
                axis.set_global()
            else:
                axis.set_extent(
                    [max(-180.0, data_rel_min - data_lon_pad),
                     min(180.0, data_rel_max + data_lon_pad),
                     max(-90.0, data_lat_min - data_lat_pad),
                     min(90.0, data_lat_max + data_lat_pad)],
                    crs=projection,
                )
            axis.set_aspect("auto")
            grid_lons = viewer.normalize_longitude(grid_x + center_lon)
            filled = axis.contourf(
                grid_lons, grid_y, grid_values, levels=levels, cmap=cmap,
                alpha=0.76, transform=viewer.ccrs.PlateCarree(), zorder=2,
            )
            lines = axis.contour(
                grid_lons, grid_y, grid_values, levels=levels,
                colors="black", linewidths=0.55,
                transform=viewer.ccrs.PlateCarree(), zorder=3,
            )
            axis.scatter(
                lons, lats, c=values, cmap=cmap, vmin=value_min, vmax=value_max,
                s=74, edgecolors="black", linewidths=0.8,
                transform=viewer.ccrs.PlateCarree(), zorder=8,
            )
            text_x = lons
            text_transform = viewer.ccrs.PlateCarree()
        else:
            axis = figure.add_subplot(111)
            filled = axis.contourf(
                grid_x, grid_y, grid_values, levels=levels, cmap=cmap, alpha=0.76
            )
            lines = axis.contour(
                grid_x, grid_y, grid_values, levels=levels,
                colors="black", linewidths=0.55,
            )
            axis.scatter(
                relative_lons, lats, c=values, cmap=cmap,
                vmin=value_min, vmax=value_max, s=74,
                edgecolors="black", linewidths=0.8, zorder=8,
            )
            text_x = relative_lons
            text_transform = None
            axis.set_xlabel(f"Longitude relative to {center_lon:.1f}°")
            axis.set_ylabel("Geographic latitude (deg)")
            axis.grid(True, alpha=0.25)
            axis.set_xlim(data_rel_min - data_lon_pad, data_rel_max + data_lon_pad)
            axis.set_ylim(data_lat_min - data_lat_pad, data_lat_max + data_lat_pad)
        try:
            axis.clabel(lines, inline=True, fontsize=7, fmt=value_format)
        except Exception:
            pass
        for x, lat, code, value in zip(text_x, lats, codes, values):
            options = dict(fontsize=8, ha="left", va="bottom", zorder=10)
            if text_transform is not None:
                options["transform"] = text_transform
            axis.text(
                float(x), float(lat), f"{code}\n{value_format(float(value))}",
                **options,
            )
        colorbar_axis = inset_axes(
            axis, width="3.2%", height="100%", loc="lower left",
            bbox_to_anchor=(1.025, 0.0, 1.0, 1.0),
            bbox_transform=axis.transAxes, borderpad=0,
        )
        figure.colorbar(filled, cax=colorbar_axis, label=colorbar_label)
        axis.set_title(map_title)
        if footer:
            figure.text(0.5, 0.018, footer, ha="center", fontsize=8)
        figure.tight_layout(rect=(0.0, 0.04, 0.92, 0.97))
        self._new_figure_window(
            window_title, figure, filename, geometry="1350x900"
        )

    # ------------------------------------------------------------------
    # Standardized ULF enhancement companion to onset-delay contours
    # ------------------------------------------------------------------

    def _ask_ulf_onset_settings(self) -> Optional[dict[str, Any]]:
        settings = super()._ask_ulf_onset_settings()
        if self._capture_ulf_onset_results:
            self._captured_ulf_settings = settings
        return settings

    def _station_ulf_onset_result(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        result = super()._station_ulf_onset_result(station_index, settings)
        result["z_max"] = np.nan
        quiet_std = float(result.get("quiet_std", np.nan))
        quiet_mean = float(result.get("quiet_mean", np.nan))
        if np.isfinite(quiet_mean) and np.isfinite(quiet_std) and quiet_std > 0.0:
            times = np.asarray(result["times"], dtype="datetime64[ns]")
            start64 = np.datetime64(settings["analysis_start"].replace(tzinfo=None), "ns")
            end64 = np.datetime64(settings["analysis_end"].replace(tzinfo=None), "ns")
            analysis = (times >= start64) & (times <= end64)
            z_values = (
                np.asarray(result["band_power"], dtype=float)[analysis] - quiet_mean
            ) / quiet_std
            finite_z = z_values[np.isfinite(z_values)]
            if len(finite_z):
                result["z_max"] = float(np.max(finite_z))
        if self._capture_ulf_onset_results:
            self._captured_ulf_results.append(result)
        return result

    def show_ulf_onset_contour_map(self) -> None:
        self._captured_ulf_settings = None
        self._captured_ulf_results = []
        self._capture_ulf_onset_results = True
        try:
            # The inherited onset-delay calculation and figure remain unchanged.
            super().show_ulf_onset_contour_map()
        finally:
            self._capture_ulf_onset_results = False
        settings = self._captured_ulf_settings
        valid = [
            item for item in self._captured_ulf_results
            if np.isfinite(float(item.get("z_max", np.nan)))
        ]
        if settings is None or len(valid) < 3:
            if settings is not None:
                viewer.messagebox.showwarning(
                    "Standardized ULF Enhancement",
                    "Fewer than three stations had a valid nonzero background "
                    "standard deviation, so the companion Zmax map was not created.",
                )
            return
        indices = np.asarray([item["station_index"] for item in valid], dtype=int)
        z_max = np.asarray([item["z_max"] for item in valid], dtype=float)
        try:
            self._create_ulf_scalar_contour_map(
                indices,
                z_max,
                window_title="Standardized ULF Enhancement",
                filename="standardized_ULF_enhancement_Zmax.png",
                map_title=(
                    f"Standardized ULF Enhancement — "
                    f"{settings['period_min']:g}–{settings['period_max']:g} s\n"
                    f"Maximum during {self._format_gui_time(settings['analysis_start'])} to "
                    f"{self._format_gui_time(settings['analysis_end'])} UTC"
                ),
                colorbar_label=(
                    "Maximum standardized ULF enhancement, Zmax (σ above background)"
                ),
                value_format=lambda value: f"{value:.2f}",
                cmap="magma",
                footer=(
                    "Zmax = max[(P(t) − μbg)/σbg] in the onset-analysis interval; "
                    "stations with insufficient background data or invalid/zero σbg are excluded."
                ),
            )
            self.pi2_status_var.set(
                f"Created onset-delay and standardized-enhancement maps; "
                f"Zmax used {len(valid)} station(s)."
            )
        except Exception as exc:
            viewer.messagebox.showerror("Standardized ULF Enhancement", str(exc))

    # ------------------------------------------------------------------
    # Band-dominance ratio interface and calculation
    # ------------------------------------------------------------------

    def _build_right_panel(self, parent) -> None:
        super()._build_right_panel(parent)
        frame = self._find_label_frame(parent, "Pulsation analysis")
        if frame is None:
            return
        viewer.ttk.Button(
            frame,
            text="Band dominance ratio",
            command=self.open_band_dominance_ratio_window,
        ).grid(row=2, column=3, sticky="ew", padx=(4, 0), pady=(6, 0))

    def open_band_dominance_ratio_window(self) -> None:
        if self.ulf_ratio_window is not None:
            try:
                if self.ulf_ratio_window.winfo_exists():
                    self.ulf_ratio_window.deiconify()
                    self.ulf_ratio_window.lift()
                    return
            except Exception:
                pass
        try:
            start, end = self._plot_interval()
        except ValueError as exc:
            viewer.messagebox.showerror("Band dominance ratio", str(exc))
            return
        duration = (end - start).total_seconds()
        quiet_end = start + timedelta(seconds=max(1.0, 0.20 * duration))
        analysis_start = quiet_end
        midpoint = analysis_start + (end - analysis_start) / 2

        tk, ttk = viewer.tk, viewer.ttk
        window = tk.Toplevel(self.root)
        window.title("ULF Band-Dominance Ratio")
        window.geometry("720x720")
        window.minsize(650, 650)
        self.ulf_ratio_window = window
        body = ttk.Frame(window, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        variables = {
            "preset": tk.StringVar(value=next(iter(self.RATIO_PRESETS))),
            "a_min": tk.StringVar(value="24"),
            "a_max": tk.StringVar(value="96"),
            "b_min": tk.StringVar(value="150"),
            "b_max": tk.StringVar(value="600"),
            "direction": tk.StringVar(value="A/B"),
            "quiet_start": tk.StringVar(value=self._format_gui_time(start)),
            "quiet_end": tk.StringVar(value=self._format_gui_time(quiet_end)),
            "analysis_start": tk.StringVar(value=self._format_gui_time(analysis_start)),
            "analysis_end": tk.StringVar(value=self._format_gui_time(end)),
            "statistic": tk.StringVar(value="Maximum ratio in analysis interval"),
            "selected_time": tk.StringVar(value=self._format_gui_time(midpoint)),
            "log10": tk.BooleanVar(value=False),
        }
        ttk.Label(body, text="Preset").grid(row=0, column=0, sticky="w", pady=3)
        preset_box = ttk.Combobox(
            body, textvariable=variables["preset"],
            values=tuple(self.RATIO_PRESETS), state="readonly", width=36,
        )
        preset_box.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=3)

        def apply_preset(*_args) -> None:
            values = self.RATIO_PRESETS.get(variables["preset"].get())
            if values is None:
                return
            for key, value in zip(("a_min", "a_max", "b_min", "b_max"), values):
                variables[key].set(f"{value:g}")

        preset_box.bind("<<ComboboxSelected>>", apply_preset)
        band_fields = (
            ("Band A minimum period (s)", "a_min"),
            ("Band A maximum period (s)", "a_max"),
            ("Band B minimum period (s)", "b_min"),
            ("Band B maximum period (s)", "b_max"),
        )
        for row, (label, key) in enumerate(band_fields, start=1):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=variables[key], width=14).grid(
                row=row, column=1, sticky="w", padx=(8, 18), pady=3
            )
        ttk.Label(body, text="Ratio direction").grid(row=5, column=0, sticky="w", pady=3)
        direction = ttk.Frame(body)
        direction.grid(row=5, column=1, columnspan=2, sticky="w", padx=(8, 0))
        ttk.Radiobutton(
            direction, text="A/B", value="A/B", variable=variables["direction"]
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            direction, text="B/A", value="B/A", variable=variables["direction"]
        ).pack(side=tk.LEFT, padx=(12, 0))

        time_fields = (
            ("Background start (UTC)", "quiet_start"),
            ("Background end (UTC)", "quiet_end"),
            ("Analysis start (UTC)", "analysis_start"),
            ("Analysis end (UTC)", "analysis_end"),
        )
        for row, (label, key) in enumerate(time_fields, start=6):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=variables[key], width=24).grid(
                row=row, column=1, columnspan=2, sticky="w", padx=(8, 0), pady=3
            )
        ttk.Label(body, text="Mapped value").grid(row=10, column=0, sticky="w", pady=3)
        ttk.Combobox(
            body, textvariable=variables["statistic"],
            values=tuple(self.RATIO_STATISTICS), state="readonly", width=43,
        ).grid(row=10, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=3)
        ttk.Label(body, text="Selected time (UTC)").grid(row=11, column=0, sticky="w", pady=3)
        ttk.Entry(body, textvariable=variables["selected_time"], width=24).grid(
            row=11, column=1, columnspan=2, sticky="w", padx=(8, 0), pady=3
        )
        ttk.Checkbutton(
            body, text="Display log10(power ratio)", variable=variables["log10"]
        ).grid(row=12, column=0, columnspan=3, sticky="w", pady=(8, 3))
        ttk.Label(
            body,
            text=(
                "Both bands use the causal horizontal Butterworth band-power calculation. "
                "The denominator must exceed its background mean + 2σ floor. For the "
                "onset-time option, onset is detected independently in Band A using the "
                "existing 2σ, 32 s sustained-crossing rule. In the log10 display, 0 means "
                "equal power, positive values mean numerator-band dominance, and negative "
                "values mean denominator-band dominance."
            ),
            wraplength=660,
            foreground="#555555",
        ).grid(row=13, column=0, columnspan=4, sticky="w", pady=(8, 4))
        status = tk.StringVar(value="Select at least three stations on the map.")
        ttk.Label(body, textvariable=status, foreground="#444444", wraplength=650).grid(
            row=14, column=0, columnspan=4, sticky="w", pady=(6, 4)
        )
        body.columnconfigure(3, weight=1)

        def create_map() -> None:
            try:
                settings = self._parse_ratio_settings(variables)
                self._create_band_dominance_ratio_map(settings, status)
            except Exception as exc:
                viewer.messagebox.showerror(
                    "Band dominance ratio", str(exc), parent=window
                )

        buttons = ttk.Frame(body)
        buttons.grid(row=15, column=0, columnspan=4, sticky="e", pady=(10, 0))
        ttk.Button(buttons, text="Close", command=lambda: close()).pack(side=tk.RIGHT)
        ttk.Button(buttons, text="Create contour map", command=create_map).pack(
            side=tk.RIGHT, padx=(0, 6)
        )

        def close() -> None:
            self.ulf_ratio_window = None
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close)

    def _parse_ratio_settings(self, variables: dict[str, Any]) -> dict[str, Any]:
        settings = {
            "a_min": float(variables["a_min"].get()),
            "a_max": float(variables["a_max"].get()),
            "b_min": float(variables["b_min"].get()),
            "b_max": float(variables["b_max"].get()),
            "direction": variables["direction"].get(),
            "quiet_start": self._parse_gui_datetime(
                variables["quiet_start"].get(), "Background start"
            ),
            "quiet_end": self._parse_gui_datetime(
                variables["quiet_end"].get(), "Background end"
            ),
            "analysis_start": self._parse_gui_datetime(
                variables["analysis_start"].get(), "Analysis start"
            ),
            "analysis_end": self._parse_gui_datetime(
                variables["analysis_end"].get(), "Analysis end"
            ),
            "statistic": self.RATIO_STATISTICS[variables["statistic"].get()],
            "log10": bool(variables["log10"].get()),
        }
        for prefix in ("a", "b"):
            low, high = settings[f"{prefix}_min"], settings[f"{prefix}_max"]
            if not np.isfinite(low) or not np.isfinite(high) or low <= 0 or high <= low:
                raise ValueError(
                    f"Band {prefix.upper()} periods must be positive with minimum < maximum."
                )
        if settings["quiet_end"] <= settings["quiet_start"]:
            raise ValueError("Background end must be later than background start.")
        if settings["analysis_end"] <= settings["analysis_start"]:
            raise ValueError("Analysis end must be later than analysis start.")
        if max(settings["quiet_start"], settings["analysis_start"]) < min(
            settings["quiet_end"], settings["analysis_end"]
        ):
            raise ValueError("Background and analysis intervals must not overlap.")
        max_period = max(settings["a_max"], settings["b_max"])
        if (settings["quiet_end"] - settings["quiet_start"]).total_seconds() < 3 * max_period:
            raise ValueError(
                f"The background interval must span at least three maximum periods "
                f"({3*max_period:g} s)."
            )
        if settings["statistic"] == "selected":
            selected_time = self._parse_gui_datetime(
                variables["selected_time"].get(), "Selected ratio time"
            )
            if not settings["analysis_start"] <= selected_time <= settings["analysis_end"]:
                raise ValueError("Selected ratio time must fall in the analysis interval.")
            settings["selected_time"] = selected_time
        return settings

    def _station_band_ratio_result(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        all_times = self._time_array_ns(self.data.times)
        available_start = self._datetime64_to_datetime(all_times[0])
        available_end = self._datetime64_to_datetime(all_times[-1])
        combined_start = min(settings["quiet_start"], settings["analysis_start"])
        combined_end = max(settings["quiet_end"], settings["analysis_end"])
        padding = 3.0 * max(settings["a_max"], settings["b_max"])
        load_start = max(available_start, combined_start - timedelta(seconds=padding))
        load_end = min(available_end, combined_end + timedelta(seconds=padding))
        times, components, cadence, _labels, coordinate_name = (
            self._prepare_station_timeseries(station_index, load_start, load_end)
        )
        power_a, a_min, a_max, _smooth_a = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["a_min"], settings["a_max"]
        )
        power_b, b_min, b_max, _smooth_b = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["b_min"], settings["b_max"]
        )
        quiet_start = np.datetime64(settings["quiet_start"].replace(tzinfo=None), "ns")
        quiet_end = np.datetime64(settings["quiet_end"].replace(tzinfo=None), "ns")
        analysis_start = np.datetime64(settings["analysis_start"].replace(tzinfo=None), "ns")
        analysis_end = np.datetime64(settings["analysis_end"].replace(tzinfo=None), "ns")
        quiet_mask = (times >= quiet_start) & (times <= quiet_end)
        analysis_mask = (times >= analysis_start) & (times <= analysis_end)
        if np.count_nonzero(analysis_mask) < 2:
            raise ValueError("The analysis interval contains too few samples.")

        if settings["direction"] == "A/B":
            numerator, denominator = power_a, power_b
            denominator_max_period = b_max
        else:
            numerator, denominator = power_b, power_a
            denominator_max_period = a_max
        background_denominator = np.asarray(denominator[quiet_mask], dtype=float)
        background_denominator = background_denominator[
            np.isfinite(background_denominator)
        ]
        minimum_background = max(8, int(round(3.0 * denominator_max_period / cadence)))
        if len(background_denominator) < minimum_background:
            raise ValueError("Too few denominator-band background samples.")
        denominator_mean = float(np.mean(background_denominator))
        denominator_std = float(np.std(background_denominator, ddof=1))
        if not np.isfinite(denominator_mean) or not np.isfinite(denominator_std):
            raise ValueError("Invalid denominator-band background statistics.")
        denominator_floor = denominator_mean + 2.0 * denominator_std
        denominator_floor = max(
            denominator_floor,
            np.finfo(float).eps * max(1.0, float(np.nanmax(background_denominator))),
        )
        ratio = np.full(len(times), np.nan, dtype=float)
        valid = (
            analysis_mask
            & np.isfinite(numerator)
            & np.isfinite(denominator)
            & (numerator >= 0.0)
            & (denominator > denominator_floor)
        )
        ratio[valid] = numerator[valid] / denominator[valid]
        valid_analysis = ratio[analysis_mask]
        valid_analysis = valid_analysis[np.isfinite(valid_analysis)]
        if not len(valid_analysis):
            raise ValueError("No ratios survived the denominator background/noise floor.")

        statistic = settings["statistic"]
        sample_time = None
        if statistic == "maximum":
            mapped_value = float(np.max(valid_analysis))
        elif statistic == "median":
            mapped_value = float(np.median(valid_analysis))
        elif statistic == "selected":
            target = np.datetime64(settings["selected_time"].replace(tzinfo=None), "ns")
            local = int(np.argmin(np.abs(times.astype(np.int64) - target.astype(np.int64))))
            mapped_value = float(ratio[local])
            sample_time = times[local]
        else:
            quiet_a = np.asarray(power_a[quiet_mask], dtype=float)
            quiet_a = quiet_a[np.isfinite(quiet_a)]
            minimum_a = max(8, int(round(3.0 * a_max / cadence)))
            if len(quiet_a) < minimum_a:
                raise ValueError("Too few Band-A background samples for onset detection.")
            onset_threshold = float(np.mean(quiet_a)) + 2.0 * float(
                np.std(quiet_a, ddof=1)
            )
            search_indices = np.flatnonzero(analysis_mask)
            persistence_samples = max(1, int(np.ceil(32.0 / cadence)))
            local_onset = self._first_sustained_threshold_crossing(
                power_a[analysis_mask], onset_threshold, persistence_samples
            )
            if local_onset is None:
                raise ValueError("No sustained Band-A ULF onset was detected.")
            sample_index = int(search_indices[int(local_onset)])
            mapped_value = float(ratio[sample_index])
            sample_time = times[sample_index]
        if not np.isfinite(mapped_value) or mapped_value <= 0.0:
            raise ValueError("The selected mapped ratio is invalid or masked.")
        if settings["log10"]:
            mapped_value = float(np.log10(mapped_value))
        return {
            "station_index": int(station_index),
            "value": mapped_value,
            "sample_time": sample_time,
            "denominator_floor": denominator_floor,
            "coordinate_name": coordinate_name,
            "effective_a": (a_min, a_max),
            "effective_b": (b_min, b_max),
        }

    def _create_band_dominance_ratio_map(self, settings, status_variable) -> None:
        self._require_scipy()
        selected = self._selected_spatial_station_indices(
            3, "Band-dominance ratio map"
        )
        results: list[dict[str, Any]] = []
        failures: list[str] = []
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                status_variable.set("Band-ratio analysis stopped by user.")
                return
            code = str(self.data.station_codes[station_index])
            status_variable.set(
                f"Calculating band ratio at {code} ({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                results.append(self._station_band_ratio_result(station_index, settings))
            except Exception as exc:
                failures.append(f"{code}: {exc}")
        if len(results) < 3:
            message = (
                f"Only {len(results)} station(s) produced valid ratios; at least three "
                "are required."
            )
            if failures:
                message += "\n\nFailures:\n" + "\n".join(failures[:10])
            raise ValueError(message)

        if settings["direction"] == "A/B":
            numerator = (settings["a_min"], settings["a_max"])
            denominator = (settings["b_min"], settings["b_max"])
        else:
            numerator = (settings["b_min"], settings["b_max"])
            denominator = (settings["a_min"], settings["a_max"])
        numerator_text = f"{numerator[0]:g}–{numerator[1]:g}"
        denominator_text = f"{denominator[0]:g}–{denominator[1]:g}"
        statistic_titles = {
            "selected": f"ratio at {self._format_gui_time(settings['selected_time'])} UTC",
            "maximum": "maximum ratio in the analysis interval",
            "median": "median ratio in the analysis interval",
            "onset": "ratio at each station's Band-A detected ULF onset",
        }
        if settings["log10"]:
            colorbar = f"log10(P{numerator_text} / P{denominator_text})"
            formatter = lambda value: f"{value:+.2f}"
            cmap = "RdBu_r"
        else:
            colorbar = f"Power ratio P{numerator_text} / P{denominator_text}"
            formatter = lambda value: f"{value:.2g}"
            cmap = "viridis"
        indices = np.asarray([item["station_index"] for item in results], dtype=int)
        values = np.asarray([item["value"] for item in results], dtype=float)
        self._create_ulf_scalar_contour_map(
            indices,
            values,
            window_title="Band-Dominance Ratio contour map",
            filename=(
                f"ULF_band_dominance_{numerator[0]:g}-{numerator[1]:g}_over_"
                f"{denominator[0]:g}-{denominator[1]:g}.png"
            ),
            map_title=(
                f"ULF Band-Dominance Ratio: {numerator_text} s / {denominator_text} s\n"
                f"{statistic_titles[settings['statistic']]}"
            ),
            colorbar_label=colorbar,
            value_format=formatter,
            cmap=cmap,
            symmetric=bool(settings["log10"]),
            footer=(
                "Causal horizontal band powers; denominator samples must exceed "
                "background mean + 2σ. Thin-plate interpolation with convex-hull masking."
            ),
        )
        status_variable.set(
            f"Created band-dominance map from {len(results)}/{len(selected)} station(s)."
        )
        self.pi2_status_var.set(status_variable.get())
        if failures:
            viewer.messagebox.showwarning(
                "Band dominance ratio notes",
                "Some stations were excluded:\n" + "\n".join(failures[:10]),
            )


class _ULFDiagnostics(_SolarTimingAndULFMaps):
    """ULF onset, band-ratio, and stack-plot refinements."""

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self._manual_stack_solar_only = False
        super().__init__(initial_file=initial_file)

    # ------------------------------------------------------------------
    # Solar source controls: fixed shifts entered in minutes
    # ------------------------------------------------------------------

    def open_solar_wind_window(self) -> None:
        existed = self.solar_wind_window is not None
        # Build the v9 source row directly, avoiding v10's separate seconds row.
        _MultiSourceSolar.open_solar_wind_window(self)
        if existed or self.solar_wind_window is None:
            return
        tk, ttk = viewer.tk, viewer.ttk
        window = self.solar_wind_window
        window.geometry("1500x900")
        window.minsize(1180, 700)
        # v7-v10 may be archived, but new solar products belong beside the
        # active application and shared modules rather than in the archive.
        self._omni_folder_var.set(str(_APPLICATION_ROOT / "solar_wind_data"))
        actions = self._find_action_frame(window)
        if actions is None:
            return

        source_checks: dict[str, Any] = {}
        stack = list(actions.winfo_children())
        while stack:
            widget = stack.pop()
            try:
                text = str(widget.cget("text"))
                if text == "ACE (propagated)":
                    widget.configure(text="ACE")
                    source_checks["ACE (propagated)"] = widget
                elif text == "WIND (propagated)":
                    widget.configure(text="WIND")
                    source_checks["WIND (propagated)"] = widget
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass

        self._solar_shift_vars = {}
        for source, label in (
            ("ACE (propagated)", "ACE time shift (min)"),
            ("WIND (propagated)", "WIND time shift (min)"),
        ):
            check = source_checks.get(source)
            if check is None:
                continue
            parent = check.master
            label_widget = ttk.Label(parent, text=label)
            label_widget.pack(side=tk.LEFT, padx=(5, 3), after=check)
            variable = tk.StringVar(
                value=f"{self._solar_shift_seconds.get(source, 0.0) / 60.0:g}"
            )
            self._solar_shift_vars[source] = variable
            entry = ttk.Entry(parent, textvariable=variable, width=7)
            entry.pack(side=tk.LEFT, padx=(0, 7), after=label_widget)
            variable.trace_add(
                "write",
                lambda *_args, selected=source: self._solar_shift_changed(selected),
            )
        self._omni_status_var.set(
            "ACE and WIND use unmodified data on their observation-time grids. "
            "Optional fixed shifts are in minutes; positive values move timestamps "
            "forward and negative values move them backward."
        )

    def _solar_shift_changed(self, source: str) -> None:
        variable = self._solar_shift_vars.get(source)
        if variable is None:
            return
        try:
            minutes = float(variable.get().strip())
            if not np.isfinite(minutes):
                raise ValueError
        except ValueError:
            return
        # v10's timestamp renderer stores fixed offsets internally in seconds.
        self._solar_shift_seconds[source] = minutes * 60.0
        self._refresh_solar_wind_preview()
        for figure in list(getattr(self, "_figure_canvases", {})):
            if getattr(figure, "_exploremag_omni_config", None):
                self._apply_figure_omni(figure)

    # ------------------------------------------------------------------
    # Manual station stacks: only explicitly requested solar parameters
    # ------------------------------------------------------------------

    def _selected_omni_groups(
        self, selected_names: Optional[list[str]] = None
    ) -> list[tuple[str, list[str]]]:
        groups = super()._selected_omni_groups(selected_names)
        if self._manual_stack_solar_only:
            groups = [item for item in groups if item[0] != "propagation"]
        return groups

    def _rebuild_manual_stackplot(self) -> None:
        self._manual_stack_solar_only = True
        try:
            super()._rebuild_manual_stackplot()
        finally:
            self._manual_stack_solar_only = False

    # ------------------------------------------------------------------
    # ULF onset map: scored star and lower-right onset-time annotation
    # ------------------------------------------------------------------

    def _station_ulf_onset_result(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        result = super()._station_ulf_onset_result(station_index, settings)
        result["onset_score"] = np.nan
        result["z_max_time"] = None
        onset_time = result.get("onset_time")
        quiet_mean = float(result.get("quiet_mean", np.nan))
        quiet_std = float(result.get("quiet_std", np.nan))
        if (
            np.isfinite(float(result.get("z_max", np.nan)))
            and np.isfinite(quiet_mean)
            and np.isfinite(quiet_std)
            and quiet_std > 0.0
        ):
            times = np.asarray(result["times"], dtype="datetime64[ns]")
            start64 = np.datetime64(
                settings["analysis_start"].replace(tzinfo=None), "ns"
            )
            end64 = np.datetime64(
                settings["analysis_end"].replace(tzinfo=None), "ns"
            )
            analysis_indices = np.flatnonzero(
                (times >= start64) & (times <= end64)
            )
            power = np.asarray(result["band_power"], dtype=float)
            z_values = (power[analysis_indices] - quiet_mean) / quiet_std
            finite_local = np.flatnonzero(np.isfinite(z_values))
            if len(finite_local):
                maximum_local = int(
                    finite_local[np.argmax(z_values[finite_local])]
                )
                result["z_max_time"] = times[
                    int(analysis_indices[maximum_local])
                ]
        if (
            onset_time is not None
            and np.isfinite(quiet_mean)
            and np.isfinite(quiet_std)
            and quiet_std > 0.0
        ):
            times = np.asarray(result["times"], dtype="datetime64[ns]")
            onset64 = np.asarray(onset_time).astype("datetime64[ns]")
            sample = int(np.argmin(np.abs(times.astype(np.int64) - onset64.astype(np.int64))))
            onset_power = float(np.asarray(result["band_power"], dtype=float)[sample])
            if np.isfinite(onset_power):
                result["onset_score"] = (onset_power - quiet_mean) / quiet_std
        return result

    def _decorate_ulf_onset_map(self, figure) -> None:
        if self.data is None or not figure.axes:
            return
        detected = [
            result for result in self._captured_ulf_results
            if result.get("onset_time") is not None
        ]
        if not detected:
            return
        axis = figure.axes[0]
        earliest = min(
            np.asarray(result["onset_time"]).astype("datetime64[ns]")
            for result in detected
        )
        earliest_datetime = self._datetime64_to_datetime(earliest)
        scored = [
            result for result in detected
            if np.isfinite(float(result.get("onset_score", np.nan)))
        ]
        annotation = (
            "Detected onset time\n"
            f"{self._format_gui_time(earliest_datetime)} UTC"
        )
        if not scored:
            axis.text(
                0.985, 0.02, annotation, transform=axis.transAxes,
                ha="right", va="bottom", fontsize=9, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="0.35", alpha=0.86, pad=4),
                zorder=30,
            )
            return

        best = max(scored, key=lambda item: float(item["onset_score"]))
        best_index = int(best["station_index"])
        best_code = str(self.data.station_codes[best_index])
        best_score = float(best["onset_score"])
        best_time = self._datetime64_to_datetime(
            np.asarray(best["onset_time"]).astype("datetime64[ns]")
        )
        annotation += (
            f"\nHighest onset score: {best_code} ({best_score:.2f}σ)"
            f"\nStation onset: {self._format_gui_time(best_time)} UTC"
        )
        axis.text(
            0.985, 0.02, annotation, transform=axis.transAxes,
            ha="right", va="bottom", fontsize=9, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="0.35", alpha=0.86, pad=4),
            zorder=30,
        )

        # Replace the inherited earliest-station star while leaving the station
        # scatter and contour collections untouched.
        for collection in list(axis.collections):
            get_sizes = getattr(collection, "get_sizes", None)
            if not callable(get_sizes):
                continue
            sizes = np.asarray(get_sizes(), dtype=float)
            if sizes.size == 1 and np.isclose(sizes[0], 260.0):
                collection.remove()

        latitude = float(self.data.glat[best_index])
        longitude = float(viewer.normalize_longitude(self.data.glon[best_index]))
        star_options = dict(
            marker="*", s=310, facecolors="#ffd92f", edgecolors="black",
            linewidths=1.4, zorder=25,
        )
        if viewer.HAS_CARTOPY and hasattr(axis, "projection"):
            x_value = longitude
            star_options["transform"] = viewer.ccrs.PlateCarree()
        else:
            finite = np.isfinite(self.data.glon)
            all_lons = np.asarray(
                viewer.normalize_longitude(self.data.glon[finite]), dtype=float
            )
            center_lon, _relative, _span = viewer.choose_longitude_window(all_lons)
            x_value = float(viewer.normalize_longitude(longitude - center_lon))
        axis.scatter([x_value], [latitude], **star_options)

    def _decorate_standardized_enhancement_map(self, figure) -> None:
        if self.data is None or not figure.axes:
            return
        timed = [
            result for result in self._captured_ulf_results
            if np.isfinite(float(result.get("z_max", np.nan)))
            and result.get("z_max_time") is not None
        ]
        if not timed:
            return
        best = max(timed, key=lambda item: float(item["z_max"]))
        best_index = int(best["station_index"])
        best_code = str(self.data.station_codes[best_index])
        best_value = float(best["z_max"])
        best_time64 = np.asarray(best["z_max_time"]).astype("datetime64[ns]")
        best_time = self._datetime64_to_datetime(best_time64)
        all_times = sorted(
            np.asarray(result["z_max_time"]).astype("datetime64[ns]")
            for result in timed
        )
        first_time = self._datetime64_to_datetime(all_times[0])
        last_time = self._datetime64_to_datetime(all_times[-1])
        annotation = (
            "Maximum enhancement timing\n"
            f"Highest Zmax: {best_code} ({best_value:.2f}σ)\n"
            f"{self._format_gui_time(best_time)} UTC\n"
            "Station Zmax span:\n"
            f"{self._format_gui_time(first_time)} to "
            f"{self._format_gui_time(last_time)} UTC"
        )
        figure.axes[0].text(
            0.985,
            0.02,
            annotation,
            transform=figure.axes[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="0.35", alpha=0.86, pad=4),
            zorder=30,
        )

    def _new_figure_window(self, title, figure, default_filename, **kwargs) -> None:
        lower_title = str(title).strip().lower()
        if lower_title == "ulf onset contour map":
            self._decorate_ulf_onset_map(figure)
        elif lower_title == "standardized ulf enhancement":
            self._decorate_standardized_enhancement_map(figure)
        super()._new_figure_window(title, figure, default_filename, **kwargs)

    # ------------------------------------------------------------------
    # Band-ratio settings: complete time information for every mode
    # ------------------------------------------------------------------

    def open_band_dominance_ratio_window(self) -> None:
        super().open_band_dominance_ratio_window()
        window = self.ulf_ratio_window
        if window is None:
            return
        stack = list(window.winfo_children())
        while stack:
            widget = stack.pop()
            try:
                text = str(widget.cget("text"))
                if "background mean + 2σ floor" in text:
                    widget.configure(
                        text=text.replace(
                            "background mean + 2σ floor",
                            "near-zero floor (5% of median positive background power)",
                        )
                    )
            except Exception:
                pass
            try:
                stack.extend(widget.winfo_children())
            except Exception:
                pass

    def _parse_ratio_settings(self, variables: dict[str, Any]) -> dict[str, Any]:
        statistic_label = variables["statistic"].get()
        statistic = self.RATIO_STATISTICS.get(statistic_label)
        if statistic is None:
            raise ValueError("Choose a valid band-ratio mapped value.")
        analysis_start = self._parse_gui_datetime(
            variables["analysis_start"].get(), "Analysis start"
        )
        analysis_end = self._parse_gui_datetime(
            variables["analysis_end"].get(), "Analysis end"
        )
        if analysis_end <= analysis_start:
            raise ValueError("Analysis end must be later than analysis start.")
        midpoint = analysis_start + (analysis_end - analysis_start) / 2

        if statistic == "selected" and not variables["selected_time"].get().strip():
            variables["selected_time"].set(self._format_gui_time(midpoint))
        settings = super()._parse_ratio_settings(variables)
        # Non-selected modes do not consume this time numerically, but carrying
        # a valid value prevents eager title construction from raising a key error.
        settings.setdefault("selected_time", midpoint)
        if statistic == "selected":
            selected_time = settings["selected_time"]
            if not analysis_start <= selected_time <= analysis_end:
                raise ValueError(
                    "Selected ratio time must be within the analysis interval "
                    f"({self._format_gui_time(analysis_start)} to "
                    f"{self._format_gui_time(analysis_end)} UTC)."
                )
        return settings

    def _station_band_ratio_result(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        if settings.get("statistic") == "selected" and not isinstance(
            settings.get("selected_time"), type(settings.get("analysis_start"))
        ):
            raise ValueError(
                "Selected-time ratio mode requires a valid selected UTC time."
            )
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        all_times = self._time_array_ns(self.data.times)
        available_start = self._datetime64_to_datetime(all_times[0])
        available_end = self._datetime64_to_datetime(all_times[-1])
        combined_start = min(settings["quiet_start"], settings["analysis_start"])
        combined_end = max(settings["quiet_end"], settings["analysis_end"])
        padding = 3.0 * max(settings["a_max"], settings["b_max"])
        load_start = max(available_start, combined_start - timedelta(seconds=padding))
        load_end = min(available_end, combined_end + timedelta(seconds=padding))
        times, components, cadence, _labels, coordinate_name = (
            self._prepare_station_timeseries(station_index, load_start, load_end)
        )
        power_a, a_min, a_max, smooth_a = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["a_min"], settings["a_max"]
        )
        power_b, b_min, b_max, smooth_b = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["b_min"], settings["b_max"]
        )
        quiet_start = np.datetime64(settings["quiet_start"].replace(tzinfo=None), "ns")
        quiet_end = np.datetime64(settings["quiet_end"].replace(tzinfo=None), "ns")
        analysis_start = np.datetime64(settings["analysis_start"].replace(tzinfo=None), "ns")
        analysis_end = np.datetime64(settings["analysis_end"].replace(tzinfo=None), "ns")
        quiet_mask = (times >= quiet_start) & (times <= quiet_end)
        analysis_mask = (times >= analysis_start) & (times <= analysis_end)
        if np.count_nonzero(analysis_mask) < 2:
            raise ValueError("The analysis interval contains too few samples.")

        if settings["direction"] == "A/B":
            numerator, denominator = power_a, power_b
            denominator_max_period = b_max
        else:
            numerator, denominator = power_b, power_a
            denominator_max_period = a_max
        background_denominator = np.asarray(denominator[quiet_mask], dtype=float)
        background_denominator = background_denominator[
            np.isfinite(background_denominator)
        ]
        minimum_background = max(
            8, int(round(3.0 * denominator_max_period / cadence))
        )
        if len(background_denominator) < minimum_background:
            raise ValueError("Too few denominator-band background samples.")
        positive_background = background_denominator[background_denominator > 0.0]
        if not len(positive_background):
            raise ValueError("The denominator band has no positive background power.")
        background_median = float(np.median(positive_background))
        if not np.isfinite(background_median) or background_median <= 0.0:
            raise ValueError("Invalid denominator-band background power.")
        denominator_floor = max(
            0.05 * background_median,
            np.finfo(float).eps
            * max(1.0, float(np.nanmax(positive_background))),
        )
        ratio = np.full(len(times), np.nan, dtype=float)
        valid = (
            analysis_mask
            & np.isfinite(numerator)
            & np.isfinite(denominator)
            & (numerator >= 0.0)
            & (denominator > denominator_floor)
        )
        ratio[valid] = numerator[valid] / denominator[valid]
        valid_indices = np.flatnonzero(np.isfinite(ratio))
        if not len(valid_indices):
            raise ValueError(
                "No ratios survived the denominator background/noise floor."
            )

        # A selected instant or onset can fall on one masked power sample even
        # though adjacent samples are valid. Use only a nearby valid sample
        # within the causal smoothing scale; never bridge a longer masked gap.
        tolerance_s = max(float(cadence), float(smooth_a), float(smooth_b))

        def nearest_valid_ratio(target: np.datetime64, description: str):
            target_ns = target.astype("datetime64[ns]").astype(np.int64)
            distances_ns = np.abs(times[valid_indices].astype(np.int64) - target_ns)
            nearest_local = int(np.argmin(distances_ns))
            sample_index = int(valid_indices[nearest_local])
            distance_s = float(distances_ns[nearest_local]) / 1.0e9
            if distance_s > tolerance_s:
                raise ValueError(
                    f"The {description} is masked by the denominator noise floor, "
                    f"and no valid ratio exists within {tolerance_s:g} s."
                )
            return float(ratio[sample_index]), times[sample_index]

        statistic = settings["statistic"]
        sample_time = None
        if statistic == "maximum":
            mapped_value = float(np.nanmax(ratio[analysis_mask]))
        elif statistic == "median":
            mapped_value = float(np.nanmedian(ratio[analysis_mask]))
        elif statistic == "selected":
            target = np.datetime64(settings["selected_time"].replace(tzinfo=None), "ns")
            mapped_value, sample_time = nearest_valid_ratio(
                target, "selected time"
            )
        elif statistic == "onset":
            quiet_a = np.asarray(power_a[quiet_mask], dtype=float)
            quiet_a = quiet_a[np.isfinite(quiet_a)]
            minimum_a = max(8, int(round(3.0 * a_max / cadence)))
            if len(quiet_a) < minimum_a:
                raise ValueError("Too few Band-A background samples for onset detection.")
            onset_threshold = float(np.mean(quiet_a)) + 2.0 * float(
                np.std(quiet_a, ddof=1)
            )
            search_indices = np.flatnonzero(analysis_mask)
            persistence_samples = max(1, int(np.ceil(32.0 / cadence)))
            local_onset = self._first_sustained_threshold_crossing(
                power_a[analysis_mask], onset_threshold, persistence_samples
            )
            if local_onset is None:
                raise ValueError("No sustained Band-A ULF onset was detected.")
            onset_index = int(search_indices[int(local_onset)])
            mapped_value, sample_time = nearest_valid_ratio(
                times[onset_index], "detected ULF onset time"
            )
        else:
            raise ValueError(f"Unknown ratio statistic: {statistic}")
        if not np.isfinite(mapped_value) or mapped_value <= 0.0:
            raise ValueError("The mapped ratio is invalid after noise-floor masking.")
        if settings["log10"]:
            mapped_value = float(np.log10(mapped_value))
        return {
            "station_index": int(station_index),
            "value": mapped_value,
            "sample_time": sample_time,
            "denominator_floor": denominator_floor,
            "coordinate_name": coordinate_name,
            "effective_a": (a_min, a_max),
            "effective_b": (b_min, b_max),
        }

    def _create_band_dominance_ratio_map(self, settings, status_variable) -> None:
        settings = dict(settings)
        if "selected_time" not in settings:
            settings["selected_time"] = (
                settings["analysis_start"]
                + (settings["analysis_end"] - settings["analysis_start"]) / 2
            )
        original_renderer = self._create_ulf_scalar_contour_map

        def renderer(indices, values, **kwargs):
            kwargs["footer"] = (
                "Causal horizontal band powers; near-zero denominator samples below "
                "5% of median positive background power are masked. Thin-plate "
                "interpolation with convex-hull masking."
            )
            return original_renderer(indices, values, **kwargs)

        self._create_ulf_scalar_contour_map = renderer
        try:
            super()._create_band_dominance_ratio_map(settings, status_variable)
        finally:
            self._create_ulf_scalar_contour_map = original_renderer


class _BandDominanceDiagnostics(_ULFDiagnostics):
    """Rmax timing and growth-phase-relative band-dominance diagnostics."""

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self._band_dominance_vars: dict[str, Any] = {}
        self._band_dominance_status_var = None
        self._last_band_dominance_results: list[dict[str, Any]] = []
        self._last_band_dominance_settings: dict[str, Any] = {}
        super().__init__(initial_file=initial_file)

    # ------------------------------------------------------------------
    # One shared station calculation for legacy and new ratio diagnostics
    # ------------------------------------------------------------------

    def _station_band_ratio_products(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        """Return masked log-ratio products and all requested diagnostics."""
        if self.data is None:
            raise ValueError("No magnetic data are loaded.")
        all_times = self._time_array_ns(self.data.times)
        available_start = self._datetime64_to_datetime(all_times[0])
        available_end = self._datetime64_to_datetime(all_times[-1])
        intervals = [
            (settings["quiet_start"], settings["quiet_end"]),
            (settings["analysis_start"], settings["analysis_end"]),
        ]
        reference_start = settings.get("reference_start")
        reference_end = settings.get("reference_end")
        if reference_start is not None and reference_end is not None:
            if reference_start < available_start or reference_end > available_end:
                raise ValueError(
                    "The pre-onset/reference interval lies outside this station's "
                    "available data."
                )
            intervals.append((reference_start, reference_end))
        combined_start = min(item[0] for item in intervals)
        combined_end = max(item[1] for item in intervals)
        padding = 3.0 * max(settings["a_max"], settings["b_max"])
        load_start = max(available_start, combined_start - timedelta(seconds=padding))
        load_end = min(available_end, combined_end + timedelta(seconds=padding))
        times, components, cadence, _labels, coordinate_name = (
            self._prepare_station_timeseries(station_index, load_start, load_end)
        )
        power_a, a_min, a_max, smooth_a = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["a_min"], settings["a_max"]
        )
        power_b, b_min, b_max, smooth_b = self._causal_ulf_band_power(
            components[:, :2], cadence, settings["b_min"], settings["b_max"]
        )
        quiet_start64 = np.datetime64(
            settings["quiet_start"].replace(tzinfo=None), "ns"
        )
        quiet_end64 = np.datetime64(
            settings["quiet_end"].replace(tzinfo=None), "ns"
        )
        analysis_start64 = np.datetime64(
            settings["analysis_start"].replace(tzinfo=None), "ns"
        )
        analysis_end64 = np.datetime64(
            settings["analysis_end"].replace(tzinfo=None), "ns"
        )
        quiet_mask = (times >= quiet_start64) & (times <= quiet_end64)
        analysis_mask = (times >= analysis_start64) & (times <= analysis_end64)
        if np.count_nonzero(analysis_mask) < 2:
            raise ValueError("The analysis interval contains too few samples.")

        if settings["direction"] == "A/B":
            numerator, denominator = power_a, power_b
            denominator_max_period = b_max
        else:
            numerator, denominator = power_b, power_a
            denominator_max_period = a_max
        denominator_background = np.asarray(denominator[quiet_mask], dtype=float)
        denominator_background = denominator_background[
            np.isfinite(denominator_background) & (denominator_background > 0.0)
        ]
        minimum_background = max(
            8, int(round(3.0 * denominator_max_period / cadence))
        )
        if len(denominator_background) < minimum_background:
            raise ValueError("Too few denominator-band background samples.")
        denominator_median = float(np.median(denominator_background))
        if not np.isfinite(denominator_median) or denominator_median <= 0.0:
            raise ValueError("Invalid denominator-band background power.")
        denominator_floor = max(
            0.05 * denominator_median,
            np.finfo(float).eps
            * max(1.0, float(np.nanmax(denominator_background))),
        )

        combined_background = np.asarray(
            numerator[quiet_mask] + denominator[quiet_mask], dtype=float
        )
        combined_background = combined_background[
            np.isfinite(combined_background) & (combined_background > 0.0)
        ]
        if len(combined_background) < 8:
            raise ValueError("Too few absolute-power background samples.")
        absolute_power_floor = max(
            0.05 * float(np.median(combined_background)),
            np.finfo(float).eps
            * max(1.0, float(np.nanmax(combined_background))),
        )

        valid = (
            np.isfinite(numerator)
            & np.isfinite(denominator)
            & (numerator >= 0.0)
            & (denominator > denominator_floor)
            & ((numerator + denominator) > absolute_power_floor)
        )
        log_ratio = np.full(len(times), np.nan, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio[valid] = np.log10(numerator[valid] / denominator[valid])
        analysis_indices = np.flatnonzero(analysis_mask & np.isfinite(log_ratio))
        if not len(analysis_indices):
            raise ValueError(
                "No analysis ratios survived the denominator and absolute-power floors."
            )
        maximum_local = int(np.nanargmax(log_ratio[analysis_indices]))
        maximum_index = int(analysis_indices[maximum_local])
        r_max = float(log_ratio[maximum_index])
        t_max = times[maximum_index]

        r_pre = np.nan
        delta_r_max = np.nan
        if reference_start is not None and reference_end is not None:
            reference_start64 = np.datetime64(
                reference_start.replace(tzinfo=None), "ns"
            )
            reference_end64 = np.datetime64(reference_end.replace(tzinfo=None), "ns")
            reference_mask = (
                (times >= reference_start64)
                & (times <= reference_end64)
                & np.isfinite(log_ratio)
            )
            reference_values = log_ratio[reference_mask]
            if len(reference_values) < 2:
                raise ValueError(
                    "The pre-onset/reference interval contains fewer than two valid "
                    "masked band-ratio samples."
                )
            r_pre = float(np.nanmedian(reference_values))
            delta_values = log_ratio[analysis_indices] - r_pre
            if not np.any(np.isfinite(delta_values)):
                raise ValueError("No finite ΔR samples exist in the analysis interval.")
            delta_r_max = float(np.nanmax(delta_values))

        onset_time = settings.get("substorm_onset")
        t_max_minus_onset = np.nan
        if onset_time is not None:
            onset64 = np.datetime64(onset_time.replace(tzinfo=None), "ns")
            t_max_minus_onset = float(
                (t_max.astype(np.int64) - onset64.astype(np.int64)) / 60.0e9
            )
        return {
            "station_index": int(station_index),
            "times": times,
            "power_a": power_a,
            "power_b": power_b,
            "log_ratio": log_ratio,
            "analysis_mask": analysis_mask,
            "quiet_mask": quiet_mask,
            "cadence_s": float(cadence),
            "smoothing_s": max(float(smooth_a), float(smooth_b)),
            "coordinate_name": coordinate_name,
            "effective_a": (a_min, a_max),
            "effective_b": (b_min, b_max),
            "denominator_floor": denominator_floor,
            "absolute_power_floor": absolute_power_floor,
            "r_max": r_max,
            "t_max": t_max,
            "t_max_minus_onset": t_max_minus_onset,
            "r_pre": r_pre,
            "delta_r_max": delta_r_max,
        }

    @staticmethod
    def _nearest_valid_log_ratio(
        products: dict[str, Any], target: np.datetime64, description: str
    ) -> tuple[float, np.datetime64]:
        times = np.asarray(products["times"], dtype="datetime64[ns]")
        ratio = np.asarray(products["log_ratio"], dtype=float)
        valid = np.flatnonzero(
            np.asarray(products["analysis_mask"], dtype=bool) & np.isfinite(ratio)
        )
        if not len(valid):
            raise ValueError("No valid ratios exist in the analysis interval.")
        target_ns = target.astype("datetime64[ns]").astype(np.int64)
        distances = np.abs(times[valid].astype(np.int64) - target_ns)
        local = int(np.argmin(distances))
        sample = int(valid[local])
        distance_s = float(distances[local]) / 1.0e9
        tolerance = max(
            float(products["cadence_s"]), float(products["smoothing_s"])
        )
        if distance_s > tolerance:
            raise ValueError(
                f"The {description} is masked, and no valid ratio exists within "
                f"{tolerance:g} s."
            )
        return float(ratio[sample]), times[sample]

    def _station_band_ratio_result(
        self, station_index: int, settings: dict[str, Any]
    ) -> dict[str, Any]:
        """Preserve every legacy ratio mode using the shared products."""
        products = self._station_band_ratio_products(station_index, settings)
        statistic = settings["statistic"]
        sample_time = None
        if statistic == "maximum":
            log_value = float(products["r_max"])
            sample_time = products["t_max"]
        elif statistic == "median":
            values = products["log_ratio"][products["analysis_mask"]]
            log_value = float(np.nanmedian(values))
        elif statistic == "selected":
            selected_time = settings.get("selected_time")
            if not isinstance(selected_time, datetime):
                raise ValueError(
                    "Selected-time mode requires a valid selected UTC time."
                )
            log_value, sample_time = self._nearest_valid_log_ratio(
                products,
                np.datetime64(selected_time.replace(tzinfo=None), "ns"),
                "selected time",
            )
        elif statistic == "onset":
            power_a = np.asarray(products["power_a"], dtype=float)
            quiet_a = power_a[products["quiet_mask"]]
            quiet_a = quiet_a[np.isfinite(quiet_a)]
            a_max = float(products["effective_a"][1])
            minimum_a = max(
                8, int(round(3.0 * a_max / products["cadence_s"]))
            )
            if len(quiet_a) < minimum_a:
                raise ValueError("Too few Band-A background samples for onset detection.")
            threshold = float(np.mean(quiet_a)) + 2.0 * float(
                np.std(quiet_a, ddof=1)
            )
            search_indices = np.flatnonzero(products["analysis_mask"])
            persistence = max(1, int(np.ceil(32.0 / products["cadence_s"])))
            local_onset = self._first_sustained_threshold_crossing(
                power_a[products["analysis_mask"]], threshold, persistence
            )
            if local_onset is None:
                raise ValueError("No sustained Band-A ULF onset was detected.")
            onset_index = int(search_indices[int(local_onset)])
            log_value, sample_time = self._nearest_valid_log_ratio(
                products, products["times"][onset_index], "detected ULF onset time"
            )
        else:
            raise ValueError(f"Unknown ratio statistic: {statistic}")
        mapped_value = log_value if settings["log10"] else float(10.0**log_value)
        result = dict(products)
        result.update(value=mapped_value, sample_time=sample_time)
        return result

    # ------------------------------------------------------------------
    # Extended ULF Band Dominance interface
    # ------------------------------------------------------------------

    def _default_substorm_onset_text(self, start: datetime, end: datetime) -> str:
        candidates = [
            value for value in getattr(self, "selected_substorm_times", [])
            if isinstance(value, datetime) and start <= value <= end
        ]
        return self._format_gui_time(min(candidates)) if candidates else ""

    def open_band_dominance_ratio_window(self) -> None:
        if self.ulf_ratio_window is not None:
            try:
                if self.ulf_ratio_window.winfo_exists():
                    self.ulf_ratio_window.deiconify()
                    self.ulf_ratio_window.lift()
                    return
            except Exception:
                pass
        try:
            start, end = self._plot_interval()
        except ValueError as exc:
            viewer.messagebox.showerror("ULF Band Dominance", str(exc))
            return
        duration = (end - start).total_seconds()
        quiet_end = start + timedelta(seconds=max(1.0, 0.20 * duration))
        analysis_start = quiet_end
        midpoint = analysis_start + (end - analysis_start) / 2
        tk, ttk = viewer.tk, viewer.ttk
        window = tk.Toplevel(self.root)
        window.title("ULF Band Dominance")
        window.geometry("850x900")
        window.minsize(760, 780)
        self.ulf_ratio_window = window
        body = ttk.Frame(window, padding=10)
        body.pack(fill=tk.BOTH, expand=True)
        variables = {
            "preset": tk.StringVar(value=next(iter(self.RATIO_PRESETS))),
            "a_min": tk.StringVar(value="24"),
            "a_max": tk.StringVar(value="96"),
            "b_min": tk.StringVar(value="150"),
            "b_max": tk.StringVar(value="600"),
            "direction": tk.StringVar(value="A/B"),
            "quiet_start": tk.StringVar(value=self._format_gui_time(start)),
            "quiet_end": tk.StringVar(value=self._format_gui_time(quiet_end)),
            "analysis_start": tk.StringVar(value=self._format_gui_time(analysis_start)),
            "analysis_end": tk.StringVar(value=self._format_gui_time(end)),
            "statistic": tk.StringVar(value="Maximum ratio in analysis interval"),
            "selected_time": tk.StringVar(value=self._format_gui_time(midpoint)),
            "log10": tk.BooleanVar(value=True),
            "substorm_onset": tk.StringVar(
                value=self._default_substorm_onset_text(start, end)
            ),
            "reference_start": tk.StringVar(value=self._format_gui_time(start)),
            "reference_end": tk.StringVar(value=self._format_gui_time(quiet_end)),
        }
        self._band_dominance_vars = variables

        ttk.Label(body, text="Preset").grid(row=0, column=0, sticky="w", pady=3)
        preset_box = ttk.Combobox(
            body, textvariable=variables["preset"],
            values=tuple(self.RATIO_PRESETS), state="readonly", width=36,
        )
        preset_box.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(8, 0), pady=3)

        def apply_preset(*_args) -> None:
            preset = self.RATIO_PRESETS.get(variables["preset"].get())
            if preset is None:
                return
            for key, value in zip(("a_min", "a_max", "b_min", "b_max"), preset):
                variables[key].set(f"{value:g}")

        preset_box.bind("<<ComboboxSelected>>", apply_preset)
        fields = (
            ("Band A minimum period (s)", "a_min"),
            ("Band A maximum period (s)", "a_max"),
            ("Band B minimum period (s)", "b_min"),
            ("Band B maximum period (s)", "b_max"),
        )
        for row, (label, key) in enumerate(fields, start=1):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=variables[key], width=14).grid(
                row=row, column=1, sticky="w", padx=(8, 18), pady=3
            )
        ttk.Label(body, text="Ratio direction").grid(row=5, column=0, sticky="w", pady=3)
        direction = ttk.Frame(body)
        direction.grid(row=5, column=1, columnspan=2, sticky="w", padx=(8, 0))
        for label in ("A/B", "B/A"):
            ttk.Radiobutton(
                direction, text=label, value=label, variable=variables["direction"]
            ).pack(side=tk.LEFT, padx=(0, 12))

        time_fields = (
            ("Mask-background start (UTC)", "quiet_start"),
            ("Mask-background end (UTC)", "quiet_end"),
            ("Analysis start (UTC)", "analysis_start"),
            ("Analysis end (UTC)", "analysis_end"),
        )
        for row, (label, key) in enumerate(time_fields, start=6):
            ttk.Label(body, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(body, textvariable=variables[key], width=24).grid(
                row=row, column=1, columnspan=2, sticky="w", padx=(8, 0), pady=3
            )

        legacy = ttk.LabelFrame(body, text="Existing ratio map", padding=6)
        legacy.grid(row=10, column=0, columnspan=4, sticky="ew", pady=(8, 4))
        ttk.Combobox(
            legacy, textvariable=variables["statistic"],
            values=tuple(self.RATIO_STATISTICS), state="readonly", width=43,
        ).pack(side=tk.LEFT)
        ttk.Label(legacy, text="Selected time (UTC)").pack(side=tk.LEFT, padx=(10, 4))
        ttk.Entry(legacy, textvariable=variables["selected_time"], width=21).pack(
            side=tk.LEFT
        )
        ttk.Checkbutton(
            legacy, text="log10", variable=variables["log10"]
        ).pack(side=tk.LEFT, padx=(10, 0))

        diagnostics = ttk.LabelFrame(
            body, text="Substorm-onset diagnostics", padding=6
        )
        diagnostics.grid(row=11, column=0, columnspan=4, sticky="ew", pady=4)
        diagnostic_fields = (
            ("Optional substorm onset time", "substorm_onset"),
            ("Pre-onset/reference start", "reference_start"),
            ("Pre-onset/reference end", "reference_end"),
        )
        for row, (label, key) in enumerate(diagnostic_fields):
            ttk.Label(diagnostics, text=label).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(diagnostics, textvariable=variables[key], width=24).grid(
                row=row, column=1, sticky="w", padx=(8, 0), pady=2
            )
        diagnostic_buttons = ttk.Frame(diagnostics)
        diagnostic_buttons.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(7, 0))
        ttk.Button(
            diagnostic_buttons, text="Maximum band-dominance ratio",
            command=lambda: self._run_band_dominance_diagnostic("maximum"),
        ).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(
            diagnostic_buttons, text="Time of maximum ratio",
            command=lambda: self._run_band_dominance_diagnostic("time"),
        ).pack(side=tk.LEFT, padx=5)
        ttk.Button(
            diagnostic_buttons,
            text="Maximum change from pre-onset dominance (ΔRmax)",
            command=lambda: self._run_band_dominance_diagnostic("delta"),
        ).pack(side=tk.LEFT, padx=5)

        ttk.Label(
            body,
            text=(
                "R = log10(Pnumerator/Pdenominator). Rmax is an independent "
                "event-window maximum at each station; mapped values need not be "
                "simultaneous. Near-zero denominator and negligible absolute-power "
                "samples are masked before all diagnostics."
            ),
            wraplength=790, foreground="#555555",
        ).grid(row=12, column=0, columnspan=4, sticky="w", pady=(7, 3))
        status = tk.StringVar(value="Select at least three stations on the map.")
        self._band_dominance_status_var = status
        ttk.Label(body, textvariable=status, wraplength=790, foreground="#444444").grid(
            row=13, column=0, columnspan=4, sticky="w", pady=3
        )

        def close() -> None:
            self.ulf_ratio_window = None
            window.destroy()

        buttons = ttk.Frame(body)
        buttons.grid(row=14, column=0, columnspan=4, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Close", command=close).pack(side=tk.RIGHT)
        ttk.Button(
            buttons, text="Export last station diagnostics…",
            command=self._export_band_dominance_results,
        ).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(
            buttons, text="Create existing ratio map",
            command=self._run_existing_band_ratio_map,
        ).pack(side=tk.RIGHT, padx=(0, 6))
        body.columnconfigure(3, weight=1)
        window.protocol("WM_DELETE_WINDOW", close)

    def _base_band_settings(self) -> dict[str, Any]:
        if not self._band_dominance_vars:
            raise ValueError("Open the ULF Band Dominance interface first.")
        return self._parse_ratio_settings(self._band_dominance_vars)

    def _optional_onset_time(self, settings: dict[str, Any]) -> Optional[datetime]:
        text = self._band_dominance_vars["substorm_onset"].get().strip()
        if not text:
            return None
        onset = self._parse_gui_datetime(text, "Substorm onset time")
        data_times = self._time_array_ns(self.data.times)
        available_start = self._datetime64_to_datetime(data_times[0])
        available_end = self._datetime64_to_datetime(data_times[-1])
        if onset < available_start or onset > available_end:
            raise ValueError("Substorm onset time lies outside the available data.")
        return onset

    def _diagnostic_settings(self, diagnostic: str) -> dict[str, Any]:
        settings = self._base_band_settings()
        settings["substorm_onset"] = self._optional_onset_time(settings)
        if diagnostic == "delta":
            start_text = self._band_dominance_vars["reference_start"].get().strip()
            end_text = self._band_dominance_vars["reference_end"].get().strip()
            if not start_text or not end_text:
                raise ValueError(
                    "ΔRmax requires pre-onset/reference start and end times."
                )
            reference_start = self._parse_gui_datetime(
                start_text, "Pre-onset/reference start"
            )
            reference_end = self._parse_gui_datetime(
                end_text, "Pre-onset/reference end"
            )
            if reference_end <= reference_start:
                raise ValueError(
                    "Pre-onset/reference end must be later than its start."
                )
            onset = settings["substorm_onset"]
            if onset is not None and reference_end > onset:
                raise ValueError(
                    "The pre-onset/reference interval must end no later than the "
                    "supplied substorm onset."
                )
            data_times = self._time_array_ns(self.data.times)
            available_start = self._datetime64_to_datetime(data_times[0])
            available_end = self._datetime64_to_datetime(data_times[-1])
            if reference_start < available_start or reference_end > available_end:
                raise ValueError(
                    "The pre-onset/reference interval lies outside the available data."
                )
            settings["reference_start"] = reference_start
            settings["reference_end"] = reference_end
        return settings

    def _run_existing_band_ratio_map(self) -> None:
        try:
            settings = self._base_band_settings()
            settings["substorm_onset"] = self._optional_onset_time(settings)
            self._create_band_dominance_ratio_map(
                settings, self._band_dominance_status_var
            )
        except Exception as exc:
            viewer.messagebox.showerror(
                "ULF Band Dominance", str(exc), parent=self.ulf_ratio_window
            )

    # ------------------------------------------------------------------
    # New diagnostic maps and station-level export
    # ------------------------------------------------------------------

    def _run_band_dominance_diagnostic(self, diagnostic: str) -> None:
        try:
            settings = self._diagnostic_settings(diagnostic)
            self._create_band_dominance_diagnostic_map(diagnostic, settings)
        except Exception as exc:
            viewer.messagebox.showerror(
                "ULF Band Dominance", str(exc), parent=self.ulf_ratio_window
            )

    def _create_band_dominance_diagnostic_map(
        self, diagnostic: str, settings: dict[str, Any]
    ) -> None:
        self._require_scipy()
        selected = self._selected_spatial_station_indices(
            3, "ULF Band Dominance diagnostic"
        )
        results: list[dict[str, Any]] = []
        failures: list[str] = []
        self._begin_pulsation_processing()
        for number, station_index in enumerate(selected, start=1):
            if self._pulsation_processing_cancelled():
                self._band_dominance_status_var.set("Band-dominance analysis stopped.")
                return
            code = str(self.data.station_codes[station_index])
            self._band_dominance_status_var.set(
                f"Calculating {diagnostic} diagnostic at {code} "
                f"({number}/{len(selected)})…"
            )
            self.root.update_idletasks()
            try:
                product = self._station_band_ratio_products(station_index, settings)
                product.update(
                    station=code,
                    latitude=float(self.data.glat[station_index]),
                    longitude=float(
                        viewer.normalize_longitude(self.data.glon[station_index])
                    ),
                )
                results.append(product)
            except Exception as exc:
                failures.append(f"{code}: {exc}")
        if len(results) < 3:
            message = (
                f"Only {len(results)} station(s) produced valid {diagnostic} values; "
                "at least three are required."
            )
            if failures:
                message += "\n\nFailures:\n" + "\n".join(failures[:10])
            raise ValueError(message)

        if settings["direction"] == "A/B":
            numerator = (settings["a_min"], settings["a_max"])
            denominator = (settings["b_min"], settings["b_max"])
        else:
            numerator = (settings["b_min"], settings["b_max"])
            denominator = (settings["a_min"], settings["a_max"])
        numerator_text = f"{numerator[0]:g}–{numerator[1]:g}"
        denominator_text = f"{denominator[0]:g}–{denominator[1]:g}"
        indices = np.asarray([item["station_index"] for item in results], dtype=int)

        if diagnostic == "maximum":
            if settings["log10"]:
                values = np.asarray([item["r_max"] for item in results], dtype=float)
                colorbar = f"Maximum log10(P{numerator_text}/P{denominator_text})"
                formatter = lambda value: f"{value:+.2f}"
                symmetric, cmap = True, "RdBu_r"
            else:
                values = np.asarray([10.0 ** item["r_max"] for item in results])
                colorbar = f"Maximum power ratio P{numerator_text}/P{denominator_text}"
                formatter = lambda value: f"{value:.2g}"
                symmetric, cmap = False, "viridis"
            title = (
                "Maximum ULF Band-Dominance Ratio During Analysis Interval\n"
                f"{numerator_text} s / {denominator_text} s"
            )
            filename = "maximum_ULF_band_dominance_ratio.png"
            footer = (
                "Event-window maximum calculated independently at each station; "
                "mapped values are not assumed to occur simultaneously."
            )
        elif diagnostic == "time":
            onset = settings.get("substorm_onset")
            if onset is not None:
                values = np.asarray(
                    [item["t_max_minus_onset"] for item in results], dtype=float
                )
                title = (
                    "Time of Maximum Band-Dominance Relative to Substorm Onset\n"
                    f"{numerator_text} s / {denominator_text} s — onset "
                    f"{self._format_gui_time(onset)} UTC"
                )
                colorbar = "tmax − substorm onset (min)"
                formatter = lambda value: f"{value:+.1f} min"
                symmetric, cmap = True, "RdBu_r"
            else:
                origin = settings["analysis_start"]
                origin64 = np.datetime64(origin.replace(tzinfo=None), "ns")
                values = np.asarray(
                    [
                        (item["t_max"].astype(np.int64) - origin64.astype(np.int64))
                        / 60.0e9
                        for item in results
                    ],
                    dtype=float,
                )
                title = (
                    "Time of Maximum ULF Band-Dominance During Analysis Interval\n"
                    f"{numerator_text} s / {denominator_text} s"
                )
                colorbar = (
                    "Minutes after analysis start "
                    f"({self._format_gui_time(origin)} UTC)"
                )
                formatter = lambda value: f"{value:.1f} min"
                symmetric, cmap = False, "viridis"
            filename = "time_of_maximum_ULF_band_dominance.png"
            footer = (
                "Each station time is the valid, unmasked sample at its own Rmax; "
                "negative onset-relative values are pre-onset."
            )
        elif diagnostic == "delta":
            values = np.asarray(
                [item["delta_r_max"] for item in results], dtype=float
            )
            title = (
                "Maximum Change in Band Dominance Relative to Pre-Onset Background\n"
                f"{numerator_text} s / {denominator_text} s"
            )
            colorbar = "ΔRmax = max[R(t) − Rpre] (log10 power ratio)"
            formatter = lambda value: f"{value:+.2f}"
            symmetric, cmap = True, "RdBu_r"
            filename = "maximum_change_ULF_band_dominance.png"
            footer = (
                "Rpre is each station's median masked log-ratio in the selected "
                "pre-onset/reference interval."
            )
        else:
            raise ValueError(f"Unknown band-dominance diagnostic: {diagnostic}")

        self._create_ulf_scalar_contour_map(
            indices,
            values,
            window_title=title.split("\n", 1)[0],
            filename=filename,
            map_title=title,
            colorbar_label=colorbar,
            value_format=formatter,
            cmap=cmap,
            symmetric=symmetric,
            footer=(
                footer
                + " Near-zero denominator and negligible absolute-power samples "
                "are excluded; thin-plate interpolation uses convex-hull masking."
            ),
        )
        self._last_band_dominance_results = results
        self._last_band_dominance_settings = dict(settings)
        self._band_dominance_status_var.set(
            f"Created {diagnostic} map from {len(results)}/{len(selected)} station(s)."
        )
        self.pi2_status_var.set(self._band_dominance_status_var.get())
        if failures:
            viewer.messagebox.showwarning(
                "ULF Band Dominance notes",
                "Some stations were excluded:\n" + "\n".join(failures[:10]),
            )

    def _export_band_dominance_results(self) -> None:
        if not self._last_band_dominance_results:
            viewer.messagebox.showinfo(
                "Export ULF Band Dominance",
                "Create one of the new diagnostic maps first.",
                parent=self.ulf_ratio_window,
            )
            return
        filename = viewer.filedialog.asksaveasfilename(
            title="Export ULF Band Dominance station diagnostics",
            defaultextension=".csv",
            filetypes=(("CSV", "*.csv"), ("All files", "*.*")),
            initialfile="ULF_band_dominance_station_diagnostics.csv",
        )
        if not filename:
            return
        with Path(filename).expanduser().open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "station", "latitude", "longitude", "R_max_log10",
                    "t_max_UTC", "t_max_minus_onset_min", "R_pre_log10",
                    "delta_R_max_log10",
                ]
            )
            for item in self._last_band_dominance_results:
                t_max = self._datetime64_to_datetime(item["t_max"])
                writer.writerow(
                    [
                        item["station"], item["latitude"], item["longitude"],
                        item["r_max"], self._format_gui_time(t_max),
                        item["t_max_minus_onset"], item["r_pre"],
                        item["delta_r_max"],
                    ]
                )
        self._band_dominance_status_var.set(
            f"Exported station diagnostics: {filename}"
        )


class _IndexSolarPanels(_BandDominanceDiagnostics):
    """Solar-wind panels for SuperMAG-index figures."""

    SUPERMAG_SOLAR_CONTROL_LABELS = {
        "IMF Bx (GSE)": "IMF Bx",
        "IMF By (GSM)": "IMF By",
        "IMF Bz (GSM)": "IMF Bz",
        "Solar-wind speed": "V_sw",
        "Proton density": "n_sw",
        "Dynamic pressure": "Pdyn",
    }

    def __init__(self, initial_file: Optional[str] = None) -> None:
        # Keep every window's Tk variables alive independently so changing a
        # newer index plot never changes an older one.
        self._supermag_solar_plot_records: list[dict[str, Any]] = []
        super().__init__(initial_file=initial_file)

    @staticmethod
    def _plot_canvas_container(window):
        """Return the child frame which owns a plot window's Tk canvas."""
        for child in window.winfo_children():
            try:
                if str(child.winfo_class()) not in {"TFrame", "Frame"}:
                    continue
                if any(
                    str(grandchild.winfo_class()) == "Canvas"
                    for grandchild in child.winfo_children()
                ):
                    return child
            except Exception:
                continue
        return None

    def _apply_figure_omni(self, figure, redraw: bool = True) -> list[Any]:
        """Suppress automatic propagation panels in SuperMAG-index figures."""
        config = getattr(figure, "_exploremag_omni_config", None) or {}
        previous = self._manual_stack_solar_only
        if config.get("supermag_indices"):
            # v11 uses this flag to keep solar additions limited to parameters
            # explicitly represented by checkboxes.  The same rule belongs in
            # a SuperMAG-index plot: do not silently add propagation time.
            self._manual_stack_solar_only = True
        try:
            return super()._apply_figure_omni(figure, redraw=redraw)
        finally:
            self._manual_stack_solar_only = previous

    def _add_supermag_solar_controls(
        self, window, figure, canvas, base_axes: list[Any]
    ) -> None:
        """Install live solar-wind selectors above one SuperMAG-index figure."""
        tk, ttk = viewer.tk, viewer.ttk
        variables = self._new_omni_control_variables()
        position = tk.StringVar(value="bottom")
        controls = ttk.LabelFrame(
            window, text="Solar-wind subplots", padding=(6, 4)
        )
        container = self._plot_canvas_container(window)
        pack_options = {"fill": tk.X, "padx": 5, "pady": (0, 5)}
        if container is not None:
            pack_options["before"] = container
        controls.pack(**pack_options)

        def changed(variable=None) -> None:
            if self._validate_omni_selection(variables, variable, window):
                self._apply_figure_omni(figure)

        for parameter, variable in variables.items():
            ttk.Checkbutton(
                controls,
                text=self.SUPERMAG_SOLAR_CONTROL_LABELS.get(
                    parameter, parameter
                ),
                variable=variable,
                command=lambda selected=variable: changed(selected),
            ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(controls, orient=tk.VERTICAL).pack(
            side=tk.LEFT, fill=tk.Y, padx=(4, 10)
        )
        ttk.Label(controls, text="Place at:").pack(side=tk.LEFT, padx=(0, 4))
        for label, value in (("Top", "top"), ("Bottom", "bottom")):
            ttk.Radiobutton(
                controls,
                text=label,
                value=value,
                variable=position,
                command=changed,
            ).pack(side=tk.LEFT, padx=(0, 8))

        self._configure_figure_omni(
            figure, canvas, base_axes, variables, position
        )
        figure._exploremag_omni_config["supermag_indices"] = True
        self._supermag_solar_plot_records.append(
            {
                "window": window,
                "figure": figure,
                "canvas": canvas,
                "variables": variables,
                "position": position,
            }
        )

    def _new_figure_window(
        self, title, figure, default_filename, *args, **kwargs
    ) -> None:
        """Opt the SuperMAG line-index window into the OMNI subplot engine."""
        requested_axes = kwargs.get("cursor_axes")
        if requested_axes is None and len(args) >= 2:
            requested_axes = args[1]
        base_axes = list(requested_axes or self._time_series_axes(figure))
        super()._new_figure_window(
            title, figure, default_filename, *args, **kwargs
        )
        if str(title).strip().lower() != "supermag indices":
            return
        if not self._plot_windows:
            return
        window = self._plot_windows[-1]
        canvas = self._figure_canvases.get(figure)
        base_axes = [axis for axis in base_axes if axis in figure.axes]
        if canvas is None or not base_axes:
            return
        self._add_supermag_solar_controls(
            window, figure, canvas, base_axes
        )


class _CachedSolarData(_IndexSolarPanels):
    """Complete-interval solar cache reuse and panel integration."""

    def _apply_figure_omni(self, figure, redraw: bool = True) -> list[Any]:
        """Lay out visible SuperMAG and solar panels as one compact stack."""
        config = getattr(figure, "_exploremag_omni_config", None) or {}
        if not config.get("supermag_indices"):
            return super()._apply_figure_omni(figure, redraw=redraw)

        # Solar axes are temporary: removing them means an unchecked solar
        # group has neither an axis nor a reserved layout row.
        for axis in list(config.get("solar_axes", [])):
            try:
                axis.remove()
            except (KeyError, ValueError):
                pass
        config["solar_axes"] = []

        base_axes = [
            axis
            for axis in config.get("base_axes", [])
            if axis in figure.axes
        ]
        visible_base_axes = [axis for axis in base_axes if axis.get_visible()]
        if not visible_base_axes:
            return []

        selected = self._variables_selected(config["variables"])
        previous = self._manual_stack_solar_only
        self._manual_stack_solar_only = True
        try:
            groups = (
                self._selected_omni_groups(selected)
                if selected and self.omni_data
                else []
            )
        finally:
            self._manual_stack_solar_only = previous

        original_positions = config.get("original_positions", {})
        reference_boxes = [
            original_positions[axis]
            for axis in base_axes
            if axis in original_positions
        ]
        if not reference_boxes:
            reference_boxes = [axis.get_position().frozen() for axis in base_axes]
        left = min(box.x0 for box in reference_boxes)
        right = max(box.x1 for box in reference_boxes)
        bottom = min(box.y0 for box in reference_boxes)
        top = max(box.y1 for box in reference_boxes)

        position = config["position_var"].get()
        items: list[tuple[str, Any]] = [
            ("base", axis) for axis in visible_base_axes
        ]
        solar_items = [("solar", group) for group in groups]
        if position == "top":
            items = solar_items + items
        else:
            items.extend(solar_items)

        panel_count = len(items)
        span = top - bottom
        gap = min(0.016, span * 0.12 / max(1, panel_count - 1))
        panel_height = (
            span - gap * max(0, panel_count - 1)
        ) / panel_count
        solar_axes: list[Any] = []
        solar_primary_axes: list[Any] = []

        # Clear all inherited bottom labels before assigning the one true
        # bottom axis for the new visible stack.
        for axis in base_axes:
            axis.tick_params(axis="x", labelbottom=False)
            axis.set_xlabel("")

        for row, (kind, value) in enumerate(items):
            y = top - (row + 1) * panel_height - row * gap
            box = [left, y, right - left, panel_height]
            if kind == "base":
                value.set_position(box)
                continue
            group, names = value
            axis = figure.add_axes(box, sharex=visible_base_axes[0])
            solar_primary_axes.append(axis)
            drawn_axes = self._draw_omni_group(axis, group, names)
            for drawn_axis in drawn_axes:
                drawn_axis.set_position(box)
                drawn_axis.tick_params(axis="x", labelbottom=False)
            solar_axes.extend(drawn_axes)

        bottom_kind, bottom_value = items[-1]
        if bottom_kind == "base":
            bottom_axis = bottom_value
        else:
            bottom_axis = solar_primary_axes[-1]
        bottom_axis.tick_params(axis="x", labelbottom=True)
        bottom_axis.set_xlabel("UTC (HH:MM)")
        self._configure_time_axis(bottom_axis)

        config["solar_axes"] = solar_axes
        if redraw:
            # Call the pre-solar cursor implementation directly.  The v7
            # wrapper invokes _apply_figure_omni and would recurse here.
            _GroundAnalysis._attach_time_value_cursor(
                self,
                config["canvas"], visible_base_axes + solar_axes
            )
            config["canvas"].draw_idle()
        return solar_axes

    def _add_supermag_solar_controls(
        self, window, figure, canvas, base_axes: list[Any]
    ) -> None:
        """Make index-checkbox changes invoke the shared compact layout."""
        super()._add_supermag_solar_controls(
            window, figure, canvas, base_axes
        )
        # These are panels 2-4 when the two sector-summary panels are hidden,
        # as in the compact SuperMAG + solar-wind view.  Their former titles
        # occupied the inter-panel gap and overlapped the preceding axes.
        for axis, ylabel in zip(
            base_axes[3:6], ("SMU_R (nT)", "SML_R (nT)", "SMR (nT)")
        ):
            axis.set_title("")
            axis.set_ylabel(ylabel)
        canvas.draw_idle()

        subplot_frame = None
        for child in window.winfo_children():
            try:
                label = str(child.cget("text"))
            except (AttributeError, viewer.tk.TclError):
                # Frames such as the plot canvas container have no -text
                # option; they are normal siblings of the labelled frame.
                continue
            if label == "Subplots shown":
                subplot_frame = child
                break
        if subplot_frame is None:
            return
        for child in subplot_frame.winfo_children():
            if str(child.winfo_class()) != "TCheckbutton":
                continue
            # Tk variable traces run before a checkbutton command, so the
            # inherited visibility update completes before this layout pass.
            child.configure(
                command=lambda current_figure=figure: self._apply_figure_omni(
                    current_figure
                )
            )

    @staticmethod
    def _covering_files(
        records: list[tuple[Path, np.datetime64, np.datetime64]],
        start: datetime,
        end: datetime,
        cadence_seconds: int,
    ) -> list[Path]:
        """Return local files whose combined time bounds cover the request."""
        if not records:
            return []
        start64 = np.datetime64(start, "ns")
        end64 = np.datetime64(end, "ns")
        tolerance = np.timedelta64(max(1, int(cadence_seconds * 1.5)), "s")
        candidates = sorted(records, key=lambda item: (item[1], item[2]))
        selected: list[Path] = []
        cursor = start64

        # Greedily choose the file extending furthest from the current edge.
        # One cadence of edge tolerance permits a request between data samples.
        while cursor < end64 - tolerance:
            available = [
                item
                for item in candidates
                if item[1] <= cursor + tolerance
                and item[2] >= cursor - tolerance
                and item[2] > cursor
            ]
            if not available:
                return []
            chosen = max(available, key=lambda item: item[2])
            if chosen[0] not in selected:
                selected.append(chosen[0])
            new_cursor = max(cursor, chosen[2])
            if new_cursor <= cursor:
                return []
            cursor = new_cursor
            candidates = [item for item in candidates if item[0] != chosen[0]]

        # Short requests can complete without entering the loop.  They still
        # need at least one file containing the interval.
        if not selected:
            available = [
                item
                for item in candidates
                if item[1] <= start64 + tolerance
                and item[2] >= end64 - tolerance
            ]
            if not available:
                return []
            selected.append(max(available, key=lambda item: item[2])[0])
        return selected

    @classmethod
    def _cdf_time_bounds(
        cls, filename: Path
    ) -> Optional[tuple[np.datetime64, np.datetime64]]:
        """Read only a CDF's epoch variable to determine local coverage."""
        try:
            import cdflib

            cdf = cdflib.CDF(str(filename))
            try:
                variables = cls._cdf_variables(cdf)
                lookup = {name.lower(): name for name in variables}
                epoch_name = next(
                    (
                        lookup[name]
                        for name in ("epoch", "epoch1", "time")
                        if name in lookup
                    ),
                    None,
                )
                if epoch_name is None:
                    return None
                times = np.asarray(
                    cdflib.cdfepoch.to_datetime(cdf.varget(epoch_name)),
                    dtype="datetime64[ns]",
                ).reshape(-1)
            finally:
                close = getattr(cdf, "close", None)
                if callable(close):
                    close()
            if times.size == 0:
                return None
            return times.min(), times.max()
        except Exception:
            # A corrupt/incomplete file is not a usable cache entry.  The
            # normal download path can replace it if CDAWeb still has it.
            return None

    @classmethod
    def _spacecraft_time_bounds(
        cls, filename: Path, expected_source: str
    ) -> Optional[tuple[np.datetime64, np.datetime64]]:
        """Return bounds only for compatible raw-timestamp ACE/WIND products."""
        try:
            with np.load(filename, allow_pickle=False) as product:
                source = cls._canonical_source(
                    str(np.asarray(product["source"]).item())
                )
                mode = (
                    str(np.asarray(product["timestamp_mode"]).item())
                    if "timestamp_mode" in product.files
                    else ""
                )
                times = np.asarray(product["times"], dtype=np.int64).astype(
                    "datetime64[ns]"
                )
            if (
                source != expected_source
                or mode != "raw_observation_time"
                or times.size == 0
            ):
                return None
            return times.min(), times.max()
        except Exception:
            return None

    def _cached_source_data(
        self,
        source: str,
        start: datetime,
        end: datetime,
        folder: Path,
        resolution: str,
    ) -> Optional[tuple[list[Path], dict[str, Any]]]:
        """Find and read a complete cached interval for one selected source."""
        cadence = self.RESOLUTION_SECONDS[resolution]
        records: list[tuple[Path, np.datetime64, np.datetime64]] = []

        if source == "OMNI":
            _dataset, local_subfolder = self.OMNI_RESOLUTIONS[resolution]
            search_root = folder / local_subfolder
            if not search_root.is_dir() and folder.name == local_subfolder:
                search_root = folder
            if not search_root.is_dir():
                return None
            for path in search_root.rglob("*.cdf"):
                bounds = self._cdf_time_bounds(path)
                if bounds is not None:
                    records.append((path.resolve(), bounds[0], bounds[1]))
            files = self._covering_files(records, start, end, cadence)
            if not files:
                return None
            try:
                data = self._read_omni_files(files, start, end)
            except Exception:
                return None
            data["source"] = "OMNI"
            return files, data

        spec = self.SOURCE_DATASETS[source]
        search_root = folder / spec["token"] / resolution.replace(" ", "_")
        if not search_root.is_dir():
            return None
        for path in search_root.rglob("*.npz"):
            bounds = self._spacecraft_time_bounds(path, source)
            if bounds is not None:
                records.append((path.resolve(), bounds[0], bounds[1]))
        files = self._covering_files(records, start, end, cadence)
        if not files:
            return None
        try:
            data = self._read_propagated_files(files, start, end)
        except Exception:
            return None
        return files, data

    def open_solar_wind_window(self) -> None:
        """Label the cache-aware action clearly in the solar-wind window."""
        existed = self.solar_wind_window is not None
        super().open_solar_wind_window()
        if existed or self.solar_wind_window is None:
            return
        actions = self._find_action_frame(self.solar_wind_window)
        if actions is None:
            return
        for child in actions.winfo_children():
            try:
                if str(child.cget("text")).strip() == "Download data":
                    child.configure(text="Load / Download data")
            except Exception:
                continue

    def download_omni(self) -> None:
        """Load complete local products and download only missing sources."""
        sources = self._selected_solar_sources()
        if not sources:
            viewer.messagebox.showerror(
                "Load solar-wind data", "Select at least one data source."
            )
            return
        try:
            start, end = self._solar_interval()
            folder = Path(self._omni_folder_var.get()).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            resolution = self._omni_resolution_var.get().strip()
            if resolution not in self.OMNI_RESOLUTIONS:
                raise ValueError(f"Unknown resolution: {resolution}")
        except Exception as exc:
            viewer.messagebox.showerror("Load solar-wind data", str(exc))
            return

        self._omni_status_var.set(
            "Checking the local folder for the requested interval…"
        )

        def worker() -> None:
            files_by_source: dict[str, list[Path]] = {}
            data_by_source: dict[str, dict[str, Any]] = {}
            cached: list[str] = []
            downloaded: list[str] = []
            try:
                for source in sources:
                    self.root.after(
                        0,
                        lambda current=source: self._omni_status_var.set(
                            f"Checking local {current} coverage…"
                        ),
                    )
                    local = self._cached_source_data(
                        source, start, end, folder, resolution
                    )
                    if local is not None:
                        files, data = local
                        cached.append(source)
                    else:
                        self.root.after(
                            0,
                            lambda current=source: self._omni_status_var.set(
                                f"No complete local {current} interval; "
                                "downloading it…"
                            ),
                        )
                        if source == "OMNI":
                            files, data = self._download_omni_sync(
                                start, end, folder, resolution
                            )
                        else:
                            files, data = self._download_spacecraft_sync(
                                source, start, end, folder, resolution
                            )
                        downloaded.append(source)
                    files_by_source[source] = files
                    data_by_source[source] = data

                if cached and downloaded:
                    verb = "Loaded local data; downloaded missing sources"
                elif cached:
                    verb = "Loaded from local cache (no download)"
                else:
                    verb = "Downloaded"
                self.root.after(
                    0,
                    lambda: self._finish_solar_load(
                        files_by_source, data_by_source, verb
                    ),
                )
            except Exception as exc:
                self.root.after(
                    0, lambda message=str(exc): self._solar_load_failed(message)
                )

        threading.Thread(target=worker, daemon=True).start()


class ExploreMagAnalyzer(_CachedSolarData):
    """Active application with explicit solar panels, plot controls, and polar maps."""

    OMNI_PARAMETERS = {
        "IMF Bx (GSE)": (("BX_GSE", "BX_GSE1800"), "nT"),
        "IMF By (GSE)": (("BY_GSE", "BY_GSE1800"), "nT"),
        "IMF Bz (GSE)": (("BZ_GSE", "BZ_GSE1800"), "nT"),
        "Solar-wind speed": (
            ("flow_speed", "V1800", "V", "Speed", "V_SW"),
            "km/s",
        ),
        "Proton density": (
            ("proton_density", "N1800", "N", "Density", "N_p"),
            "cm⁻³",
        ),
        "Dynamic pressure": (
            ("Pressure", "Pressure1800", "flow_pressure", "P"),
            "nPa",
        ),
    }
    OMNI_CONTROL_LABELS = {
        "IMF Bx (GSE)": "IMF Bx",
        "IMF By (GSE)": "IMF By",
        "IMF Bz (GSE)": "IMF Bz",
        "Dynamic pressure": "Pdyn",
        "Solar-wind speed": "V_sw",
        "Proton density": "n_sw",
        "Timeshift": "Timeshift",
    }
    SUPERMAG_SOLAR_CONTROL_LABELS = {
        **_CachedSolarData.SUPERMAG_SOLAR_CONTROL_LABELS,
        "IMF By (GSE)": "IMF By",
        "IMF Bz (GSE)": "IMF Bz",
        "Solar-wind speed": "V_sw",
        "Proton density": "n_sw",
        "Timeshift": "Timeshift",
    }
    SOLAR_PARAMETER_LABELS = {
        "IMF Bx (GSE)": "IMF Bx",
        "IMF By (GSE)": "IMF By",
        "IMF Bz (GSE)": "IMF Bz",
        "Solar-wind speed": "V_sw",
        "Proton density": "n_sw",
        "Dynamic pressure": "Pdyn",
        "Timeshift": "Timeshift",
    }
    SOLAR_YLABELS = {
        "IMF Bx (GSE)": "IMF Bx (nT)",
        "IMF By (GSE)": "IMF By (nT)",
        "IMF Bz (GSE)": "IMF Bz (nT)",
        "Solar-wind speed": r"$V_{sw}$ (km/s)",
        "Proton density": r"$n_{sw}$ (cm$^{-3}$)",
        "Dynamic pressure": r"$P_{dyn}$ (nPa)",
    }
    SOLAR_COLORS = {
        "IMF Bx (GSE)": "#1f77b4",
        "IMF By (GSE)": "#ff7f0e",
        "IMF Bz (GSE)": "#2ca02c",
        "Solar-wind speed": "#d62728",
        "Proton density": "#9467bd",
        "Dynamic pressure": "#6a3d9a",
    }
    SOLAR_CACHE_SCHEMA_VERSION = 15
    SOLAR_DATA_PRODUCTS = {
        "OMNI": {
            "1 minute": (
                {
                    "dataset": "OMNI_HRO2_1MIN",
                    "product_type": "definitive",
                    "cache_subfolder": "hro2_1min",
                    "time_variable": "Epoch",
                    "cadence_seconds": 60,
                },
                {
                    "dataset": "OMNI_HRO_1MIN",
                    "product_type": "definitive",
                    "product_role": "fallback",
                    "cache_subfolder": "hro_1min",
                    "time_variable": "Epoch",
                    "cadence_seconds": 60,
                },
            ),
            "5 minutes": (
                {
                    "dataset": "OMNI_HRO2_5MIN",
                    "product_type": "definitive",
                    "cache_subfolder": "hro2_5min",
                    "time_variable": "Epoch",
                    "cadence_seconds": 300,
                },
                {
                    "dataset": "OMNI_HRO_5MIN",
                    "product_type": "definitive",
                    "product_role": "fallback",
                    "cache_subfolder": "hro_5min",
                    "time_variable": "Epoch",
                    "cadence_seconds": 300,
                },
            ),
            "1 hour": (
                {
                    "dataset": "OMNI2_H0_MRG1HR",
                    "product_type": "definitive",
                    "cache_subfolder": "hourly",
                    "time_variable": "Epoch",
                    "cadence_seconds": 3600,
                },
            ),
        },
        "ACE (propagated)": {
            "token": "ace",
            "mfi": (
                {
                    "dataset": "AC_H0_MFI",
                    "product_type": "definitive",
                    "time_variable": "Time",
                    "gse_vector": "BGSEc",
                    "cadence_seconds": 16,
                    "fill_handling": "HAPI fill metadata",
                    "units": "nT",
                },
                {
                    "dataset": "AC_K1_MFI",
                    "product_type": "key_parameters",
                    "time_variable": "Time",
                    "gse_vector": "BGSEc",
                    "cadence_seconds": 16,
                    "fill_handling": "HAPI fill metadata",
                    "units": "nT",
                },
            ),
            "plasma": (
                {
                    "dataset": "AC_H0_SWE",
                    "product_type": "definitive",
                    "time_variable": "Time",
                    "speed": "Vp",
                    "density": "Np",
                    "pressure": None,
                    "cadence_seconds": 64,
                    "fill_handling": "HAPI fill metadata",
                    "units": {"speed": "km/s", "density": "#/cc"},
                },
                {
                    "dataset": "AC_K0_SWE",
                    "product_type": "key_parameters",
                    "time_variable": "Time",
                    "speed": "Vp",
                    "density": "Np",
                    "pressure": None,
                    "cadence_seconds": 300,
                    "fill_handling": "HAPI fill metadata",
                    "units": {"speed": "km/s", "density": "#/cc"},
                },
            ),
        },
        "WIND (propagated)": {
            "token": "wind",
            "mfi": (
                {
                    "dataset": "WI_H0_MFI@0",
                    "product_type": "definitive",
                    "time_variable": "Time",
                    "gse_vector": "BGSE",
                    "cadence_seconds": 60,
                    "fill_handling": "HAPI fill metadata",
                    "units": "nT",
                },
                {
                    "dataset": "WI_K0_MFI",
                    "product_type": "key_parameters",
                    "time_variable": "Time",
                    "gse_vector": "BGSEc",
                    "cadence_seconds": 92,
                    "fill_handling": "HAPI fill metadata",
                    "units": "nT",
                },
            ),
            "plasma": (
                {
                    "dataset": "WI_H1_SWE",
                    "product_type": "definitive",
                    "time_variable": "Time",
                    "speed": "Proton_V_nonlin",
                    "density": "Proton_Np_nonlin",
                    "pressure": None,
                    "cadence_seconds": 92,
                    "fill_handling": "HAPI fill metadata",
                    "units": {"speed": "km/s", "density": "n/cc"},
                },
                {
                    "dataset": "WI_K0_SWE",
                    "product_type": "key_parameters",
                    "time_variable": "Time",
                    "speed": "V_GSE",
                    "density": "Np",
                    "pressure": "Pressure",
                    "cadence_seconds": 99,
                    "fill_handling": "HAPI fill metadata",
                    "units": {"speed": "km/s", "density": "#/cc"},
                },
            ),
        },
    }
    MLT_VALUES = (0, 6, 12, 18)
    MLT_LINE_COLORS = {0: "black", 6: "orange", 12: "red", 18: "blue"}
    MLT_ORIENTATIONS = (
        "12 MLT at top (00 MLT at bottom)",
        "00 MLT at top (12 MLT at bottom)",
    )

    @staticmethod
    def _align_utc_date_axes(figure) -> None:
        """Anchor automatic date ticks and labels to UTC in place."""
        if figure is None:
            return
        for axis in figure.axes:
            if not axis.get_visible():
                continue
            for locator in (
                axis.xaxis.get_major_locator(),
                axis.xaxis.get_minor_locator(),
            ):
                if isinstance(locator, mdates.AutoDateLocator):
                    locator.interval_multiples = True
                    locator.tz = timezone.utc
            formatter = axis.xaxis.get_major_formatter()
            if isinstance(formatter, (
                mdates.ConciseDateFormatter, mdates.AutoDateFormatter,
            )):
                formatter._tz = timezone.utc
            elif isinstance(formatter, mdates.DateFormatter):
                formatter.tz = timezone.utc

    @staticmethod
    def _align_time_series_ticks(figure) -> None:
        """Keep existing numeric alignment and align date ticks in UTC."""
        if figure is None:
            return
        ExploreMagAnalyzer._align_utc_date_axes(figure)
        for axis in figure.axes:
            if not axis.get_visible() or not axis.lines or axis.images:
                continue
            locator = axis.xaxis.get_major_locator()
            if not isinstance(locator, (
                mdates.AutoDateLocator, mdates.MinuteLocator,
                mdates.HourLocator, _UTCMinuteLocator,
            )):
                continue
            if axis.get_yscale() != "linear":
                continue
            if getattr(axis, "_exploremag_fixed_y_limits", False):
                continue
            y_locator = axis.yaxis.get_major_locator()
            if not isinstance(y_locator, AutoLocator):
                continue
            bottom, top = axis.get_ylim()
            if not np.isfinite(bottom + top) or top <= bottom:
                continue
            numeric_locator = MaxNLocator(nbins="auto", steps=[1, 2, 2.5, 5, 10])
            axis.yaxis.set_major_locator(numeric_locator)
            y_ticks = np.asarray(numeric_locator.tick_values(bottom, top), dtype=float)
            prior = y_ticks[y_ticks <= bottom + 1e-10]
            if prior.size and prior[-1] < bottom:
                axis.set_ylim(float(prior[-1]), top)
        if figure.canvas is not None:
            figure.canvas.draw_idle()

    def __init__(self, initial_file: Optional[str] = None) -> None:
        self._explicit_solar_parameters = False
        self._map_capture_depth = 0
        self._captured_map_axes: list[Any] = []
        self._map_reference_time_override: Optional[datetime] = None
        self._map_polar_override: Optional[bool] = None
        self._combined_download_context: Optional[dict[str, Any]] = None
        self._station_codes_visible = True
        self._manual_solar_limits: dict[str, dict[str, Any]] = {}
        self._solar_tick_variables: Optional[tuple[Any, Any]] = None
        super().__init__(initial_file=initial_file)

    def _make_variables(self) -> None:
        """Create v15 controls early enough for interface construction."""
        super()._make_variables()
        tk = viewer.tk
        # Keep the original aggregate variable for compatibility with older
        # code, but expose independent major-meridian selections in v15.
        self.map_display_mlt_var = tk.BooleanVar(value=False)
        self.map_mlt_meridian_vars = {
            mlt: tk.BooleanVar(value=False) for mlt in self.MLT_VALUES
        }
        self.map_polar_var = tk.BooleanVar(value=False)
        self.station_map_polar_var = tk.BooleanVar(value=False)
        self.station_map_time_var = tk.StringVar(value="")
        self.station_map_button_var = tk.StringVar(value="Polar map")
        self.map_mlt_min_var = tk.StringVar(value="")
        self.map_mlt_max_var = tk.StringVar(value="")
        self.map_mlt_orientation_var = tk.StringVar(
            value=self.MLT_ORIENTATIONS[0]
        )
        self.map_view_button_var = tk.StringVar(value="Map view: PlateCarree")
        self.manual_major_tick_var = tk.StringVar(value="30")
        self.manual_minor_tick_var = tk.StringVar(value="10")

    def _build_interface(self) -> None:
        """Use the source menu assembled by the ground-analysis controls."""
        super()._build_interface()

    def _build_right_panel(self, parent) -> None:
        """Build compact MLT/polar choices shared by every map renderer."""
        super()._build_right_panel(parent)
        self._add_station_map_controls(parent)
        frame = self._find_label_frame(parent, "Pulsation analysis")
        if frame is None:
            return
        options = viewer.ttk.LabelFrame(
            frame, text="Map display options", padding=(6, 3)
        )
        options.grid(
            row=4, column=0, columnspan=4, sticky="ew", pady=(6, 0)
        )
        viewer.ttk.Label(options, text="MLTmin").grid(
            row=0, column=0, sticky="w"
        )
        minimum = viewer.ttk.Entry(
            options, textvariable=self.map_mlt_min_var, width=5
        )
        minimum.grid(row=0, column=1, sticky="w", padx=(3, 8))
        viewer.ttk.Label(options, text="MLTmax").grid(
            row=0, column=2, sticky="w"
        )
        maximum = viewer.ttk.Entry(
            options, textvariable=self.map_mlt_max_var, width=5
        )
        maximum.grid(row=0, column=3, sticky="w", padx=(3, 10))
        viewer.ttk.Label(options, text="Display MLT").grid(
            row=0, column=4, sticky="w", padx=(0, 4)
        )
        for column, mlt in enumerate(self.MLT_VALUES, start=5):
            viewer.ttk.Checkbutton(
                options,
                text=f"{mlt:02d} MLT",
                variable=self.map_mlt_meridian_vars[mlt],
                command=self._map_display_options_changed,
            ).grid(row=0, column=column, sticky="w", padx=(0, 7))
        polar = viewer.ttk.Checkbutton(
            options,
            text="Polar map",
            variable=self.map_polar_var,
            command=self._global_map_view_changed,
        )
        polar.grid(row=0, column=9, sticky="w", padx=(4, 8))
        if not viewer.HAS_CARTOPY:
            polar.configure(state=viewer.tk.DISABLED)
        viewer.ttk.Label(
            options, text="Orientation"
        ).grid(row=0, column=10, sticky="w")
        orientation = viewer.ttk.Combobox(
            options,
            textvariable=self.map_mlt_orientation_var,
            values=self.MLT_ORIENTATIONS,
            state="readonly",
            width=34,
        )
        orientation.grid(row=0, column=11, sticky="w", padx=(3, 0))
        orientation.bind(
            "<<ComboboxSelected>>", self._map_display_options_changed
        )
        minimum.bind("<Return>", self._map_display_options_changed)
        maximum.bind("<Return>", self._map_display_options_changed)
        minimum.bind("<FocusOut>", self._map_display_options_changed)
        maximum.bind("<FocusOut>", self._map_display_options_changed)

    def _build_left_panel_v18(self, parent) -> None:
        """Add the shared normal/polar switch beside Plot maps."""
        super()._build_left_panel(parent)
        controls = self._find_label_frame(parent, "Plot mode")
        if controls is None:
            return
        for widget in controls.winfo_children():
            try:
                if str(widget.cget("text")).strip() != "Plot maps":
                    continue
                row = int(widget.grid_info().get("row", 5))
                widget.grid_configure(columnspan=2)
                viewer.ttk.Checkbutton(
                    controls,
                    textvariable=self.map_view_button_var,
                    variable=self.map_polar_var,
                    command=self._global_map_view_changed,
                ).grid(row=row, column=2, columnspan=2, sticky="w", padx=(8, 0))
                break
            except Exception:
                continue

    def _add_station_map_controls(self, parent) -> None:
        """Add controls that belong only to the persistent station map."""
        group = self._find_label_frame(parent, "Station map")
        if group is None:
            return
        frames = [
            child
            for child in group.winfo_children()
            if "Frame" in str(child.winfo_class())
        ]
        if not frames:
            return
        controls = frames[0]
        children = list(controls.winfo_children())
        fit_button = next(
            (
                child
                for child in children
                if str(child.cget("text")).strip() == "Fit map to stations"
            ),
            None,
        )
        save_button = next(
            (
                child
                for child in children
                if str(child.cget("text")).strip().startswith("Save map PNG")
            ),
            None,
        )
        pack_options = {"side": viewer.tk.LEFT, "padx": (6, 0)}
        if fit_button is not None:
            pack_options["after"] = fit_button
        polar = viewer.ttk.Button(
            controls,
            textvariable=self.station_map_button_var,
            command=self._toggle_station_map_projection,
        )
        polar.pack(**pack_options)
        if not viewer.HAS_CARTOPY:
            polar.configure(state=viewer.tk.DISABLED)

        label_options = {"side": viewer.tk.LEFT, "padx": (10, 3)}
        if save_button is not None:
            label_options["before"] = save_button
        viewer.ttk.Label(controls, text="Station map time").pack(**label_options)
        entry_options = {"side": viewer.tk.LEFT}
        if save_button is not None:
            entry_options["before"] = save_button
        entry = viewer.ttk.Entry(
            controls, textvariable=self.station_map_time_var, width=19
        )
        entry.pack(**entry_options)
        entry.bind("<Return>", self._station_map_time_changed)
        entry.bind("<FocusOut>", self._station_map_time_changed)
        toggle = viewer.ttk.Button(
            controls, text="Hide/show station codes",
            command=self._toggle_station_codes,
        )
        if save_button is not None:
            toggle.pack(side=viewer.tk.LEFT, padx=(8, 3), before=save_button)
        else:
            toggle.pack(side=viewer.tk.LEFT, padx=(8, 3))

    def _toggle_station_codes(self) -> None:
        self._station_codes_visible = not self._station_codes_visible
        self._apply_station_code_visibility()

    def _apply_station_code_visibility(self) -> None:
        axis = getattr(self, "map_axes", None)
        data = getattr(self, "data", None)
        if axis is None or data is None:
            return
        codes = {str(code) for code in data.station_codes}
        for label in axis.texts:
            if label.get_text() in codes:
                label.set_visible(self._station_codes_visible)
        canvas = getattr(self, "map_canvas", None)
        if canvas is not None:
            canvas.draw_idle()

    def _toggle_station_map_projection(self) -> None:
        """Switch only the main station map between regional and polar views."""
        if not viewer.HAS_CARTOPY:
            return
        polar = not bool(self.station_map_polar_var.get())
        self.station_map_polar_var.set(polar)
        self.station_map_button_var.set("Regional map" if polar else "Polar map")
        if getattr(self, "data", None) is not None:
            self.draw_station_map()

    def _station_map_reference_time(self, *, show_errors: bool = False) -> datetime:
        text = self.station_map_time_var.get().strip()
        if text:
            try:
                return self._parse_gui_datetime(text, "Station map time")
            except Exception as exc:
                if show_errors:
                    viewer.messagebox.showerror("Station map time", str(exc))
                raise
        reference = self._reference_time_from_data()
        self.station_map_time_var.set(self._format_gui_time(reference))
        return reference

    def _station_map_time_changed(self, _event=None) -> None:
        try:
            self._station_map_reference_time(show_errors=True)
        except Exception:
            return
        if getattr(self, "data", None) is not None:
            self.draw_station_map()

    # ------------------------------------------------------------------
    # Combined SuperMAG + GMAG one-minute download
    # ------------------------------------------------------------------

    @staticmethod
    def _combined_output_path(output_path: Path) -> Path:
        return output_path

    @staticmethod
    def _combined_log(context: dict[str, Any], stage: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"[Combined {context.get('run_id', '?')} {stamp}] {stage}", flush=True)

    def start_download(self) -> None:
        """Dispatch standalone modes unchanged; orchestrate Combined 1-min."""
        if self.download_source_var.get().strip() != "combined-1min":
            self._combined_download_context = None
            super().start_download()
            return
        if self._download_thread is not None and self._download_thread.is_alive():
            viewer.messagebox.showinfo("Download", "A download is already running.")
            return
        try:
            start, end = self._download_query_interval()
            lat_min = float(self.lat_min_var.get())
            lat_max = float(self.lat_max_var.get())
            lon_west = float(self.lon_west_var.get())
            lon_east = float(self.lon_east_var.get())
            if lat_min > lat_max:
                raise ValueError("Latitude minimum exceeds latitude maximum.")
            logon = self.logon_var.get().strip()
            metadata_path = self.metadata_file_var.get().strip()
            if not logon:
                raise ValueError("Enter the SuperMAG logon name used for API access.")
            if not metadata_path or not Path(metadata_path).is_file():
                raise ValueError("Select a valid SuperMAG station metadata text file.")
            output_text = self.output_file_var.get().strip()
            if not output_text:
                raise ValueError("Select an output NetCDF filename.")
            output_path = Path(output_text).expanduser().resolve()
            combined_path = self._combined_output_path(output_path)
            baseline = self._ask_gmag_baseline()
            if baseline is None:
                return
        except Exception as exc:
            viewer.messagebox.showerror("Combined download settings", str(exc))
            return
        if combined_path.exists() and not viewer.messagebox.askyesno(
            "Replace combined NetCDF file",
            f"The combined output file already exists:\n\n{combined_path}\n\nReplace it?",
        ):
            return
        self._combined_download_context = {
            "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
            "phase": "inventory",
            "start": start,
            "end": end,
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lon_west": lon_west,
            "lon_east": lon_east,
            "logon": logon,
            "metadata_path": metadata_path,
            "output_path": output_path,
            "combined_path": combined_path,
            "baseline": baseline,
            "supermag": None,
            "supermag_error": "",
            "temporary_paths": [],
        }
        self.high_resolution_var.set(False)
        output_directory = combined_path.parent
        output_directory.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".exploremag_supermag_1min_",
            suffix=".nc",
            dir=output_directory,
            delete=False,
        )
        handle.close()
        temporary_supermag = Path(handle.name)
        temporary_supermag.unlink(missing_ok=True)
        self._combined_download_context["temporary_supermag"] = temporary_supermag
        self._combined_download_context["temporary_paths"].append(temporary_supermag)
        self._download_stop_event.clear()
        self.download_button.configure(state=viewer.tk.DISABLED)
        self.stop_download_button.configure(state=viewer.tk.NORMAL)
        self.progress_var.set(0.0)
        self.status_var.set("Building combined SuperMAG + gmag station inventory…")
        self._download_thread = threading.Thread(
            target=self._combined_inventory_and_supermag_worker,
            args=(self._combined_download_context,),
            daemon=True,
        )
        self._combined_log(self._combined_download_context, "Inventory worker starting")
        self._download_thread.start()

    @staticmethod
    def _combined_gmag_catalogue() -> list[Any]:
        """Load the same augmented station catalogue as the existing gmag path."""
        _install_gmag_runtime_compatibility()
        from gmag import utils as gmag_utils

        catalogue_raw = _load_gmag_station_catalogue_compat(gmag_utils)
        catalogue = gmag_downloader.standardize_catalogue(catalogue_raw)
        catalogue = gmag_downloader.canonicalize_carisma_alias_rows(catalogue)
        catalogue = gmag_downloader.merge_missing_station_catalogues(
            catalogue, gmag_downloader.built_in_carisma_catalogue()
        )
        catalogue = gmag_downloader.merge_missing_station_catalogues(
            catalogue, gmag_downloader.built_in_general_supplements()
        )
        return gmag_downloader.merge_station_catalogues(
            catalogue, gmag_downloader.built_in_magstar_catalogue()
        )

    @staticmethod
    def _load_supermag_station_networks(path: str) -> dict[str, str]:
        """Read operator/network names from the distributed SuperMAG table."""
        networks: dict[str, str] = {}
        in_table = False
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                upper = line.upper()
                if upper.startswith("IAGA") and "GEOLON" in upper and "GEOLAT" in upper:
                    in_table = True
                    continue
                if not in_table or line.startswith("="):
                    continue
                parts = raw_line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    parts = line.split()
                if len(parts) < 3:
                    continue
                code = parts[0].strip().upper()
                operators = [
                    value.strip().strip('"')
                    for value in parts[8:]
                    if value.strip().strip('"')
                ]
                networks[code] = "; ".join(operators)
        return networks

    @classmethod
    def _matching_supermag_metadata_code(
        cls,
        station: Any,
        metadata: dict[str, viewer.StationMetadata],
    ) -> Optional[str]:
        target_key = cls._combined_station_key(station.code)
        for code in metadata:
            if cls._combined_station_key(code) == target_key:
                return code
        for code, item in metadata.items():
            if (
                abs(float(station.glat) - float(item.glat)) <= 0.05
                and abs(
                    float(viewer.normalize_longitude(station.glon - item.glon))
                ) <= 0.05
            ):
                return code
        return None

    @classmethod
    def _build_combined_candidate_inventory(
        cls,
        supermag_codes: list[str],
        supermag_metadata: dict[str, viewer.StationMetadata],
        supermag_networks: dict[str, str],
        gmag_catalogue: list[Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return one deduplicated union row for every source candidate."""
        candidates: list[dict[str, Any]] = []
        by_key: dict[str, dict[str, Any]] = {}

        for raw_code in sorted(set(supermag_codes)):
            code = str(raw_code).strip().upper()
            item = supermag_metadata.get(code)
            if item is None:
                continue
            key = cls._combined_station_key(code)
            candidate = {
                "identity": key,
                "station": code,
                "station_name": item.name or code,
                "glat": float(item.glat),
                "glon": float(item.glon),
                "supermag_code": code,
                "supermag_network": supermag_networks.get(code, ""),
                "supermag_in_inventory": True,
                "supermag_attempted": True,
                "supermag_status": "pending",
                "supermag_reason": "",
                "gmag_code": "",
                "gmag_network": "",
                "gmag_station_name": "",
                "gmag_status": "not applicable",
                "fallback_to_gmag": False,
                "fallback_reason": "",
                "selected_source": "",
            }
            candidates.append(candidate)
            by_key[key] = candidate

        for station in gmag_catalogue:
            if not cls._station_inside_requested_region(
                float(station.glat), float(station.glon), context
            ):
                continue
            key = cls._combined_station_key(station.code)
            candidate = by_key.get(key)
            if candidate is None:
                candidate = next(
                    (
                        row
                        for row in candidates
                        if abs(float(station.glat) - float(row["glat"])) <= 0.05
                        and abs(
                            float(
                                viewer.normalize_longitude(
                                    station.glon - float(row["glon"])
                                )
                            )
                        ) <= 0.05
                    ),
                    None,
                )
            if candidate is None:
                supermag_code = cls._matching_supermag_metadata_code(
                    station, supermag_metadata
                )
                meta = supermag_metadata.get(supermag_code or "")
                candidate = {
                    "identity": key,
                    "station": str(station.code).strip().upper(),
                    "station_name": (
                        meta.name if meta is not None and meta.name else station.station_name
                    ),
                    "glat": float(station.glat),
                    "glon": float(station.glon),
                    "supermag_code": supermag_code or "",
                    "supermag_network": supermag_networks.get(supermag_code or "", ""),
                    "supermag_in_inventory": False,
                    "supermag_attempted": True,
                    "supermag_status": "unavailable",
                    "supermag_reason": (
                        "SuperMAG interval inventory did not list this station"
                    ),
                    "gmag_code": "",
                    "gmag_network": "",
                    "gmag_station_name": "",
                    "gmag_status": "pending",
                    "fallback_to_gmag": False,
                    "fallback_reason": "",
                    "selected_source": "",
                }
                candidates.append(candidate)
                by_key[key] = candidate
            candidate["gmag_code"] = str(station.code).strip().upper()
            candidate["gmag_network"] = str(station.array_name).strip()
            candidate["gmag_station_name"] = str(station.station_name).strip()
            candidate["gmag_status"] = "pending"

        return sorted(
            candidates,
            key=lambda row: (-float(row["glat"]), float(row["glon"]), row["station"]),
        )

    def _combined_inventory_and_supermag_worker(
        self, context: dict[str, Any]
    ) -> None:
        """Inventory first; download SuperMAG after the priority GMAG request."""
        try:
            if not context.get("inventory_ready"):
                self._combined_log(context, "Loading station catalogues")
                metadata = viewer.load_station_metadata(context["metadata_path"])
                networks = self._load_supermag_station_networks(context["metadata_path"])
                gmag_catalogue = self._combined_gmag_catalogue()
                if self._download_stop_event.is_set():
                    raise viewer.DownloadCancelled("Download stopped by the user.")
                inventory_warning = None
                try:
                    self._combined_log(context, "SuperMAG inventory request starting")
                    inventory = viewer.fetch_inventory(
                        context["start"], context["end"], context["logon"],
                        progress_callback=lambda attempt, attempts, text: self._thread_status(
                            f"{text} for combined inventory ({attempt}/{attempts})…", 1.0
                        ),
                        stop_event=self._download_stop_event,
                    )
                except viewer.DownloadCancelled:
                    raise
                except Exception as exc:
                    inventory_warning = viewer.summarize_supermag_api_error(exc)
                    inventory = list(metadata)
                    self._combined_log(context, f"SuperMAG inventory fallback: {inventory_warning}")

                supermag_codes = viewer.geographic_filter(
                    inventory, metadata,
                    context["lat_min"], context["lat_max"],
                    context["lon_west"], context["lon_east"],
                )
                candidates = self._build_combined_candidate_inventory(
                    supermag_codes, metadata, networks, gmag_catalogue, context
                )
                if not candidates:
                    raise ValueError(
                        "Neither the SuperMAG nor GMAG station database contains "
                        "candidate stations inside the requested region."
                    )
                context["candidates"] = candidates
                context["supermag_metadata"] = metadata
                context["supermag_codes"] = supermag_codes
                context["supermag_inventory_warning"] = inventory_warning
                context["inventory_ready"] = True
                if self._download_stop_event.is_set():
                    raise viewer.DownloadCancelled("Download stopped by the user.")
                self._combined_log(context, f"Inventory ready: {len(candidates)} candidates")
                self.root.after(0, self._begin_combined_gmag_download)
                return

            metadata = context["supermag_metadata"]
            supermag_codes = context["supermag_codes"]
            inventory_warning = context.get("supermag_inventory_warning")
            self._thread_status(
                f"GMAG request complete; checking SuperMAG for "
                f"{len(supermag_codes)} interval-available stations…",
                2.0,
            )

            def progress(done: int, total: int, text: str) -> None:
                percent = 2.0 + (done / max(total, 1)) * 43.0
                self._thread_status(
                    f"{text} [SuperMAG 1-minute] ({done}/{total})", percent
                )

            if supermag_codes:
                self._combined_log(context, f"SuperMAG station retrieval starting: {len(supermag_codes)}")
                all_data, failures = viewer.fetch_many_stations(
                    context["start"],
                    context["end"],
                    context["logon"],
                    supermag_codes,
                    high_resolution=False,
                    progress_callback=progress,
                    stop_event=self._download_stop_event,
                )
            else:
                all_data, failures = {}, {}
            self._combined_log(context, f"SuperMAG retrieval finished: {len(all_data)} stations, {len(failures)} failures")
            interval_start = viewer.datetime_to_unix_seconds(context["start"])
            interval_end = viewer.datetime_to_unix_seconds(context["end"])
            for code, record in list(all_data.items()):
                times = np.asarray(record.get("tval", []), dtype=float)
                values = np.asarray(record.get("nez", []), dtype=float)
                in_interval = (
                    np.isfinite(times)
                    & (times >= interval_start)
                    & (times <= interval_end)
                )
                usable = (
                    values.ndim == 2
                    and values.shape[0] == len(times)
                    and values.shape[1] == 3
                    and np.any(np.isfinite(values[in_interval]))
                )
                if not usable:
                    all_data.pop(code)
                    failures[code] = (
                        "SuperMAG returned no finite N/E/Z data in the requested interval"
                    )
            context["supermag_native_cadence"] = {
                self._combined_station_key(code): float(
                    record.get("median_cadence_seconds", np.nan)
                )
                for code, record in all_data.items()
            }
            if self._download_stop_event.is_set():
                raise viewer.DownloadCancelled("Download stopped by the user.")

            loaded = None
            if all_data:
                temporary = Path(context["temporary_supermag"])
                viewer.save_to_netcdf(
                    self._mask_supermag_source_values(all_data),
                    str(temporary),
                    metadata,
                    start=context["start"],
                    end=context["end"],
                    geographic_bounds=(
                        context["lat_min"], context["lat_max"],
                        context["lon_west"], context["lon_east"],
                    ),
                    requested_high_resolution=False,
                    clean_vectors=False,
                )
                loaded = viewer.load_netcdf_file(str(temporary))
            self.root.after(
                0,
                lambda: self._combined_supermag_inventory_finished(
                    loaded, failures, inventory_warning
                ),
            )
            self._combined_log(context, "SuperMAG worker completion queued")
        except viewer.DownloadCancelled:
            self._combined_log(context, "Combined worker cancelled")
            self.root.after(0, self._download_cancelled)
        except Exception as exc:
            self._combined_log(context, f"Combined worker failed: {exc}")
            print(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                file=sys.stderr,
            )
            self.root.after(
                0,
                lambda text=str(exc): (
                    self._download_failed(text)
                    if context.get("phase") == "supermag"
                    else self._combined_inventory_failed(text)
                ),
            )

    def _combined_supermag_inventory_finished(
        self,
        loaded: Optional[viewer.LoadedMagneticData],
        failures: dict[str, str],
        inventory_warning: Optional[str],
    ) -> None:
        context = self._combined_download_context
        if context is None:
            return
        if self._download_stop_event.is_set():
            self._download_cancelled()
            return
        context["supermag"] = loaded
        context["supermag_failures"] = failures
        context["inventory_warning"] = inventory_warning
        successful = {
            self._combined_station_key(str(code))
            for code in (loaded.station_codes if loaded is not None else [])
        }
        for candidate in context.get("candidates", []):
            if not candidate.get("supermag_in_inventory"):
                continue
            if self._combined_station_key(candidate["supermag_code"]) in successful:
                candidate["supermag_status"] = "downloaded"
            else:
                candidate["supermag_status"] = "unavailable"
                candidate["supermag_reason"] = failures.get(
                    candidate["supermag_code"],
                    "SuperMAG returned no usable data for the requested interval",
                )
        self._finalize_combined_download(
            context.get("gmag"), context.get("gmag_note", "")
        )

    def _combined_inventory_failed(self, text: str) -> None:
        context = self._combined_download_context
        if context is None:
            return
        self.download_button.configure(state=viewer.tk.NORMAL)
        self.stop_download_button.configure(state=viewer.tk.DISABLED)
        self.progress_var.set(0.0)
        self.status_var.set("Combined station-inventory query failed.")
        self._cleanup_combined_temporary_files(context)
        self._combined_download_context = None
        viewer.messagebox.showerror("Combined download", text)

    def _combined_gmag_argv(
        self, context: dict[str, Any], output_path: Path
    ) -> list[str]:
        baseline = context["baseline"]
        argv = [
            "--start", context["start"].isoformat(),
            "--end", context["end"].isoformat(),
            "--cadence-mode", "1min",
            "--data-mode", "perturbation",
            "--lat-min", str(context["lat_min"]),
            "--lat-max", str(context["lat_max"]),
            "--lon-min", str(context.get("gmag_download_lon_west", context["lon_west"])),
            "--lon-max", str(context.get("gmag_download_lon_east", context["lon_east"])),
            "--max-native-cadence-seconds", "60.1",
            "--output", str(output_path),
            "--yes",
        ]
        if baseline[0]:
            argv.extend(["--quiet-start", baseline[0], "--quiet-end", baseline[1]])
        else:
            argv.extend(["--quiet-start", "", "--quiet-end", ""])
        stations = list(context.get("requested_gmag_stations", []))
        if stations:
            argv.extend(["--stations", *stations])
        return argv

    def _combined_missing_gmag_stations(
        self,
        supermag: Optional[viewer.LoadedMagneticData],
        context: dict[str, Any],
    ) -> list[str]:
        """Request every eligible GMAG station, regardless of SuperMAG coverage."""
        del supermag
        return sorted(
            {
                str(candidate["gmag_code"]).strip().upper()
                for candidate in context.get("candidates", [])
                if candidate.get("gmag_code")
            }
        )

    def _begin_combined_gmag_download(self) -> None:
        context = self._combined_download_context
        if context is None:
            return
        if self._download_stop_event.is_set():
            self._download_cancelled()
            return
        self._combined_log(context, "GMAG stage starting")
        missing_stations = self._combined_missing_gmag_stations(
            context.get("supermag"), context
        )
        context["requested_gmag_stations"] = missing_stations
        context["missing_gmag_station_count"] = len(missing_stations)
        if not missing_stations:
            self._combined_log(context, "No GMAG candidates; starting SuperMAG stage")
            self._begin_combined_supermag_download()
            return
        if float(context["lon_west"]) > float(context["lon_east"]):
            # The existing GMAG downloader accepts one ordinary longitude
            # interval.  Query the full longitude range for a crossing request;
            # the merge below applies the exact requested geographic filter.
            context["gmag_download_lon_west"] = -180.0
            context["gmag_download_lon_east"] = 180.0
        output_directory = Path(context["combined_path"]).parent
        output_directory.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".exploremag_gmag_1min_",
            suffix=".nc",
            dir=output_directory,
            delete=False,
        )
        handle.close()
        temporary_output = Path(handle.name)
        temporary_output.unlink(missing_ok=True)
        context["temporary_paths"].extend(
            [
                temporary_output,
                temporary_output.with_name(
                    temporary_output.stem + "_station_report.csv"
                ),
                _APPLICATION_ROOT / (temporary_output.stem + "_station_report.csv"),
                temporary_output.with_name(
                    temporary_output.stem + "_accepted_station_map.png"
                ),
            ]
        )
        context["gmag_report_path"] = temporary_output.with_name(
            temporary_output.stem + "_station_report.csv"
        )
        context["phase"] = "gmag"
        self._gmag_download_active = True
        self._gmag_progress_current = 0
        self._gmag_progress_total = 0
        self.download_button.configure(state=viewer.tk.DISABLED)
        self.stop_download_button.configure(state=viewer.tk.NORMAL)
        self.progress_var.set(2.0)
        self.status_var.set(
            f"SuperMAG inventory complete; requesting priority GMAG data for "
            f"{len(missing_stations)} station(s) at one-minute cadence…"
        )
        argv = self._combined_gmag_argv(context, temporary_output)
        self._combined_log(
            context,
            f"GMAG request: {len(missing_stations)} stations, "
            f"lat {context['lat_min']}..{context['lat_max']}, "
            f"lon {context.get('gmag_download_lon_west', context['lon_west'])}.."
            f"{context.get('gmag_download_lon_east', context['lon_east'])}",
        )
        self._download_thread = threading.Thread(
            target=self._gmag_download_worker,
            args=(argv, temporary_output, "1min"),
            daemon=True,
        )
        self._download_thread.start()

    def _begin_combined_supermag_download(self) -> None:
        context = self._combined_download_context
        if context is None:
            return
        if self._download_stop_event.is_set():
            self._download_cancelled()
            return
        self._combined_log(context, "SuperMAG stage starting")
        context["phase"] = "supermag"
        self.download_button.configure(state=viewer.tk.DISABLED)
        self.stop_download_button.configure(state=viewer.tk.NORMAL)
        self.status_var.set("Checking SuperMAG minute coverage after GMAG…")
        self._download_thread = threading.Thread(
            target=self._combined_inventory_and_supermag_worker,
            args=(context,), daemon=True,
        )
        self._download_thread.start()

    @staticmethod
    def _combined_station_key(code: str) -> str:
        normalized = str(code).strip().upper()
        normalized = gmag_downloader.CARISMA_ALIAS_TO_CANONICAL.get(
            normalized, normalized
        )
        for catalogue_code, fallbacks in (
            gmag_downloader.STATION_CODE_FALLBACKS.items()
        ):
            fallback_codes = {value[0].upper() for value in fallbacks}
            if normalized == catalogue_code.upper() or normalized in fallback_codes:
                return catalogue_code.upper()
        return normalized

    @staticmethod
    def _station_inside_requested_region(
        latitude: float,
        longitude: float,
        context: dict[str, Any],
    ) -> bool:
        if not (np.isfinite(latitude) and np.isfinite(longitude)):
            return False
        if not float(context["lat_min"]) <= latitude <= float(context["lat_max"]):
            return False
        longitude = float(viewer.normalize_longitude(longitude))
        west = float(context.get("gmag_query_lon_west", context["lon_west"]))
        east = float(context.get("gmag_query_lon_east", context["lon_east"]))
        if abs(east - west) >= 360.0:
            return True
        west = float(viewer.normalize_longitude(west))
        east = float(viewer.normalize_longitude(east))
        return west <= longitude <= east if west <= east else longitude >= west or longitude <= east

    @staticmethod
    def _loaded_station_record(
        data: viewer.LoadedMagneticData, station_index: int
    ) -> dict[str, np.ndarray]:
        seconds = np.asarray(
            [viewer.datetime_to_unix_seconds(value) for value in data.times],
            dtype=float,
        )
        # Both source modes nominally produce exact minute marks.  Snap tiny
        # timestamp differences so their grids merge without duplicate times.
        seconds = np.rint(seconds / 60.0) * 60.0
        seconds, unique_indices = np.unique(seconds, return_index=True)
        nez = np.asarray(data.nez[station_index], dtype=float)[unique_indices]
        if data.geo is None:
            geo = np.full_like(nez, np.nan)
        else:
            geo = np.asarray(data.geo[station_index], dtype=float)[unique_indices]
        return {
            "tval": seconds,
            "nez": nez,
            "geo": geo,
            "median_cadence_seconds": 60.0,
        }

    @staticmethod
    def _read_gmag_baseline_metadata(path: Path) -> dict[str, dict[str, Any]]:
        """Read the baseline provenance written by the existing GMAG worker."""
        metadata: dict[str, dict[str, Any]] = {}
        with viewer.Dataset(str(path), "r") as dataset:
            codes = viewer.decode_station_names(dataset["station"][:])
            methods = (
                viewer.decode_station_names(dataset["baseline_method"][:])
                if "baseline_method" in dataset.variables
                else np.asarray([""] * len(codes), dtype=str)
            )
            timestamps = (
                viewer.decode_station_names(dataset["baseline_timestamp"][:])
                if "baseline_timestamp" in dataset.variables
                else np.asarray([""] * len(codes), dtype=str)
            )
            baselines = (
                np.asarray(
                    np.ma.filled(dataset["subtracted_baseline"][:], np.nan),
                    dtype=float,
                )
                if "subtracted_baseline" in dataset.variables
                else np.full((len(codes), 3), np.nan, dtype=float)
            )
            for index, code in enumerate(codes):
                method = str(methods[index]).strip()
                metadata[str(code).strip().upper()] = {
                    "method": method,
                    "timestamp": str(timestamps[index]).strip(),
                    "subtracted_baseline": np.asarray(
                        baselines[index], dtype=float
                    ),
                    "applied": method.lower() not in {"", "none"},
                }
        return metadata

    @staticmethod
    def _read_gmag_station_report(path: Path) -> list[dict[str, str]]:
        if not path.is_file():
            return []
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    @classmethod
    def _combined_candidate_for_station(
        cls,
        code: str,
        latitude: float,
        longitude: float,
        candidates: list[dict[str, Any]],
        source: str,
    ) -> Optional[dict[str, Any]]:
        code_field = "supermag_code" if source == "SuperMAG" else "gmag_code"
        target_key = cls._combined_station_key(code)
        for candidate in candidates:
            candidate_code = str(candidate.get(code_field, ""))
            if candidate_code and cls._combined_station_key(candidate_code) == target_key:
                return candidate
        return next(
            (
                candidate
                for candidate in candidates
                if abs(float(candidate["glat"]) - latitude) <= 0.05
                and abs(
                    float(
                        viewer.normalize_longitude(
                            float(candidate["glon"]) - longitude
                        )
                    )
                ) <= 0.05
            ),
            None,
        )

    @classmethod
    def _gmag_report_row_for_candidate(
        cls,
        candidate: dict[str, Any],
        rows: list[dict[str, str]],
    ) -> Optional[dict[str, str]]:
        target_key = cls._combined_station_key(candidate.get("gmag_code", ""))
        for row in rows:
            if cls._combined_station_key(row.get("station", "")) == target_key:
                return row
        return next(
            (
                row
                for row in rows
                if row.get("glat") and row.get("glon")
                and abs(float(row["glat"]) - float(candidate["glat"])) <= 0.05
                and abs(
                    float(
                        viewer.normalize_longitude(
                            float(row["glon"]) - float(candidate["glon"])
                        )
                    )
                ) <= 0.05
            ),
            None,
        )

    def _write_combined_station_report(self, context: dict[str, Any]) -> Path:
        """Write one source-selection and processing row for every union candidate."""
        report_path = Path(context["combined_path"]).with_name(
            Path(context["combined_path"]).stem + "_station_report.csv"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        gmag_rows = context.get("gmag_report_rows", [])
        fieldnames = [
            "station", "station_name", "network_name", "glat", "glon",
            "in_supermag_interval_inventory", "in_gmag_inventory",
            "selected_data_source", "selected_network",
            "native_cadence_seconds", "processed_output_cadence_seconds",
            "status", "availability_detail", "supermag_attempted",
            "supermag_status", "supermag_detail", "fallback_to_gmag",
            "fallback_reason", "gmag_status", "gmag_detail",
            "coverage_fraction", "quiet_native_cadence_seconds",
            "quiet_coverage_fraction", "baseline_method", "baseline_timestamp",
            "subtracted_n_nt", "subtracted_e_nt", "subtracted_z_nt",
            "output_resampling",
            "supermag_fill_samples",
        ]
        with report_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for candidate in context.get("candidates", []):
                selected = candidate.get("selected_source", "")
                gmag_row = self._gmag_report_row_for_candidate(candidate, gmag_rows)
                if selected == "SuperMAG":
                    native = context.get("supermag_native_cadence", {}).get(
                        self._combined_station_key(candidate.get("supermag_code", "")),
                        60.0,
                    )
                    output = 60.0
                    status = "downloaded"
                    network = candidate.get("supermag_network", "")
                    baseline_method = (
                        "none (SuperMAG magnetic perturbation product; no additional "
                        "ExploreMag baseline subtraction)"
                    )
                    availability = "Usable SuperMAG data selected"
                elif selected in {"gmag", "gmag + SuperMAG"}:
                    native = (gmag_row or {}).get("native_cadence_seconds", "")
                    output = (gmag_row or {}).get("output_cadence_seconds", 60.0)
                    status = "downloaded"
                    network = candidate.get("gmag_network", "")
                    baseline_method = (gmag_row or {}).get("baseline_method", "")
                    availability = (
                        "GMAG selected; observed SuperMAG filled compatible minute gaps"
                        if selected == "gmag + SuperMAG" else
                        "GMAG selected as the priority source"
                    )
                else:
                    native = (gmag_row or {}).get("native_cadence_seconds", "")
                    output = (gmag_row or {}).get("output_cadence_seconds", "")
                    status = "unavailable from both sources"
                    network = candidate.get("gmag_network", "") or candidate.get(
                        "supermag_network", ""
                    )
                    baseline_method = (gmag_row or {}).get("baseline_method", "")
                    availability = (
                        "Neither SuperMAG nor gmag provided usable data for the "
                        "requested interval"
                    )
                writer.writerow(
                    {
                        "station": candidate.get("selected_station", candidate["station"]),
                        "station_name": (
                            candidate.get("gmag_station_name", "")
                            if selected in {"gmag", "gmag + SuperMAG"}
                            else candidate.get("station_name", "")
                        ),
                        "network_name": network,
                        "glat": candidate["glat"],
                        "glon": candidate["glon"],
                        "in_supermag_interval_inventory": bool(
                            candidate.get("supermag_in_inventory")
                        ),
                        "in_gmag_inventory": bool(candidate.get("gmag_code")),
                        "selected_data_source": selected,
                        "selected_network": network,
                        "native_cadence_seconds": native,
                        "processed_output_cadence_seconds": output,
                        "status": status,
                        "availability_detail": availability,
                        "supermag_attempted": bool(candidate.get("supermag_attempted")),
                        "supermag_status": candidate.get("supermag_status", ""),
                        "supermag_detail": candidate.get("supermag_reason", ""),
                        "fallback_to_gmag": bool(candidate.get("fallback_to_gmag")),
                        "fallback_reason": candidate.get("fallback_reason", ""),
                        "gmag_status": candidate.get("gmag_status", ""),
                        "gmag_detail": (gmag_row or {}).get("reason", ""),
                        "coverage_fraction": (gmag_row or {}).get(
                            "coverage_fraction", ""
                        ),
                        "quiet_native_cadence_seconds": (gmag_row or {}).get(
                            "quiet_native_cadence_seconds", ""
                        ),
                        "quiet_coverage_fraction": (gmag_row or {}).get(
                            "quiet_coverage_fraction", ""
                        ),
                        "baseline_method": baseline_method,
                        "baseline_timestamp": (gmag_row or {}).get(
                            "baseline_timestamp", ""
                        ),
                        "subtracted_n_nt": (gmag_row or {}).get("subtracted_n_nt", 0.0 if selected == "SuperMAG" else ""),
                        "subtracted_e_nt": (gmag_row or {}).get("subtracted_e_nt", 0.0 if selected == "SuperMAG" else ""),
                        "subtracted_z_nt": (gmag_row or {}).get("subtracted_z_nt", 0.0 if selected == "SuperMAG" else ""),
                        "output_resampling": (gmag_row or {}).get(
                            "output_resampling",
                            "SuperMAG standard one-minute product retained" if selected == "SuperMAG" else "",
                        ),
                        "supermag_fill_samples": candidate.get("supermag_fill_samples", 0),
                    }
                )
        context["combined_report_path"] = report_path
        return report_path

    @staticmethod
    def _merge_priority_vectors(
        gmag_record: dict[str, np.ndarray],
        supermag_record: dict[str, np.ndarray],
        baseline_method: str,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Fill complete GMAG vector gaps with original SuperMAG NEZ.

        No time interpolation or SuperMAG baseline adjustment is performed.
        A stable overlap is required to check component compatibility.
        """
        g_time = np.asarray(gmag_record["tval"], dtype=float)
        s_time = np.asarray(supermag_record["tval"], dtype=float)
        time = np.union1d(g_time, s_time)
        g_positions = np.searchsorted(time, g_time)
        s_positions = np.searchsorted(time, s_time)
        g_nez = np.full((len(time), 3), np.nan)
        s_nez = np.full_like(g_nez, np.nan)
        g_geo = np.full_like(g_nez, np.nan)
        s_geo = np.full_like(g_nez, np.nan)
        g_nez[g_positions] = gmag_record["nez"]
        s_nez[s_positions] = supermag_record["nez"]
        g_geo[g_positions] = gmag_record["geo"]
        s_geo[s_positions] = supermag_record["geo"]
        source = np.where(np.isfinite(g_nez).any(axis=1), 1, 0).astype(np.uint8)
        method = str(baseline_method).strip().lower()
        if not method or method.startswith("none") or "unknown" in method:
            return {"tval": time, "nez": g_nez, "geo": g_geo}, source
        overlap = np.isfinite(g_nez).all(axis=1) & np.isfinite(s_nez).all(axis=1)
        if np.count_nonzero(overlap) < 5:
            return {"tval": time, "nez": g_nez, "geo": g_geo}, source
        difference = s_nez[overlap] - g_nez[overlap]
        # Check whether the source difference stays stable without calculating
        # or applying a baseline offset to the SuperMAG measurements.
        residual = np.abs(difference - difference[0])
        scatter = 1.4826 * np.median(residual, axis=0)
        if np.any(scatter > 20.0) or np.any(np.quantile(residual, 0.9, axis=0) > 30.0):
            return {"tval": time, "nez": g_nez, "geo": g_geo}, source
        fill = (
            ~np.isfinite(g_nez).any(axis=1)
            & np.isfinite(s_nez).all(axis=1)
        )
        # A local overlap on either side must agree with the source difference;
        # otherwise the handoff could add a source-dependent step.
        starts = np.flatnonzero(fill & np.r_[True, ~fill[:-1]])
        ends = np.flatnonzero(fill & np.r_[~fill[1:], True])
        for start, end in zip(starts, ends):
            neighbors = []
            before = np.flatnonzero(overlap[:start])
            after = np.flatnonzero(overlap[end + 1:]) + end + 1
            if before.size and time[start] - time[before[-1]] <= 1800.0:
                neighbors.append(before[-1])
            if after.size and time[after[0]] - time[end] <= 1800.0:
                neighbors.append(after[0])
            tolerance = np.maximum(10.0, 4.0 * scatter)
            if not neighbors or np.any(residual[np.searchsorted(
                np.flatnonzero(overlap), neighbors
            )] > tolerance):
                fill[start:end + 1] = False
        if not np.any(fill):
            return {"tval": time, "nez": g_nez, "geo": g_geo}, source
        merged = g_nez.copy()
        merged[fill] = s_nez[fill]
        # GEO is a different coordinate frame; retain GMAG GEO where present.
        # SuperMAG GEO is left missing for filled rows to preserve the existing
        # combined-file component convention.
        source[fill] = 2
        return {"tval": time, "nez": merged, "geo": g_geo}, source

    def _write_combined_netcdf(
        self,
        supermag: Optional[viewer.LoadedMagneticData],
        gmag: Optional[viewer.LoadedMagneticData],
        context: dict[str, Any],
    ) -> tuple[viewer.LoadedMagneticData, int, int]:
        all_data: dict[str, dict[str, np.ndarray]] = {}
        metadata: dict[str, viewer.StationMetadata] = {}
        sources: dict[str, str] = {}
        station_names: dict[str, str] = {}
        network_names: dict[str, str] = {}
        native_cadences: dict[str, float] = {}
        baseline_metadata: dict[str, dict[str, Any]] = {}
        provenance: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        candidates = context.get("candidates", [])

        gmag_added = 0
        if gmag is not None:
            for index, raw_code in enumerate(gmag.station_codes):
                code = str(raw_code).strip().upper()
                latitude = float(gmag.glat[index])
                longitude = float(gmag.glon[index])
                if not self._station_inside_requested_region(
                    latitude, longitude, context
                ):
                    continue
                if not np.isfinite(gmag.nez[index]).any():
                    continue
                output_code = code
                number = 2
                while output_code in all_data:
                    output_code = f"{code}_{number}"
                    number += 1
                all_data[output_code] = self._loaded_station_record(gmag, index)
                gmag_rows = np.isfinite(all_data[output_code]["nez"]).any(axis=1)
                provenance[output_code] = (
                    all_data[output_code]["tval"],
                    np.where(gmag_rows, 1, 0).astype(np.uint8),
                )
                metadata[output_code] = viewer.StationMetadata(
                    output_code, latitude, longitude
                )
                sources[output_code] = "gmag"
                candidate = self._combined_candidate_for_station(
                    code, latitude, longitude, candidates, "gmag"
                )
                if candidate is not None:
                    candidate["selected_source"] = "gmag"
                    candidate["selected_station"] = output_code
                    candidate["gmag_status"] = "downloaded"
                    candidate["fallback_to_gmag"] = False
                    candidate["fallback_reason"] = ""
                    station_names[output_code] = (
                        candidate.get("gmag_station_name")
                        or candidate.get("station_name")
                        or output_code
                    )
                    network_names[output_code] = candidate.get("gmag_network", "")
                    report_row = self._gmag_report_row_for_candidate(
                        candidate, context.get("gmag_report_rows", [])
                    )
                    try:
                        native_cadences[output_code] = float(
                            (report_row or {}).get("native_cadence_seconds", np.nan)
                        )
                    except (TypeError, ValueError):
                        native_cadences[output_code] = np.nan
                else:
                    station_names[output_code] = output_code
                    network_names[output_code] = ""
                    native_cadences[output_code] = np.nan
                gmag_baselines = context.get("gmag_baseline_metadata", {})
                baseline_metadata[output_code] = gmag_baselines.get(
                    code,
                    {
                        "method": "unknown (GMAG perturbation workflow)",
                        "timestamp": "",
                        "subtracted_baseline": np.full(3, np.nan, dtype=float),
                        "applied": True,
                    },
                )
                gmag_added += 1

        supermag_added = 0
        if supermag is not None:
            for index, raw_code in enumerate(supermag.station_codes):
                code = str(raw_code).strip().upper()
                latitude = float(supermag.glat[index])
                longitude = float(supermag.glon[index])
                if not self._station_inside_requested_region(latitude, longitude, context):
                    continue
                record = self._loaded_station_record(supermag, index)
                match = next(
                    (
                        name for name, meta in metadata.items()
                        if self._combined_station_key(name) == self._combined_station_key(code)
                        or (abs(meta.glat - latitude) <= 0.05 and abs(float(
                            viewer.normalize_longitude(meta.glon - longitude)
                        )) <= 0.05)
                    ), None,
                )
                candidate = self._combined_candidate_for_station(
                    code, latitude, longitude, candidates, "SuperMAG"
                )
                if match is not None:
                    method = baseline_metadata[match]["method"]
                    merged, flags = self._merge_priority_vectors(
                        all_data[match], record, method
                    )
                    all_data[match] = merged
                    provenance[match] = (merged["tval"], flags)
                    if np.any(flags == 2):
                        sources[match] = "gmag + SuperMAG"
                        if candidate is not None:
                            candidate["selected_source"] = "gmag + SuperMAG"
                            candidate["selected_station"] = match
                            candidate["supermag_fill_samples"] = int(np.sum(flags == 2))
                    continue
                if not np.isfinite(record["nez"]).any():
                    continue
                output_code = code
                number = 2
                while output_code in all_data:
                    output_code = f"{code}_{number}"
                    number += 1
                all_data[output_code] = record
                rows = np.isfinite(record["nez"]).any(axis=1)
                provenance[output_code] = (
                    record["tval"], np.where(rows, 2, 0).astype(np.uint8)
                )
                metadata[output_code] = viewer.StationMetadata(
                    output_code, latitude, longitude
                )
                sources[output_code] = "SuperMAG"
                station_names[output_code] = (
                    candidate.get("station_name", code) if candidate else code
                )
                network_names[output_code] = (
                    candidate.get("supermag_network", "") if candidate else ""
                )
                native_cadences[output_code] = context.get(
                    "supermag_native_cadence", {}
                ).get(self._combined_station_key(code), 60.0)
                baseline_metadata[output_code] = {
                    "method": "none (SuperMAG API magnetic perturbation product)",
                    "timestamp": "",
                    "subtracted_baseline": np.zeros(3, dtype=float),
                    "applied": False,
                }
                if candidate is not None:
                    candidate["selected_source"] = "SuperMAG"
                    candidate["selected_station"] = output_code
                    candidate["supermag_status"] = "downloaded"
                supermag_added += 1

        for candidate in candidates:
            if candidate.get("gmag_code") and not candidate.get("selected_source"):
                report_row = self._gmag_report_row_for_candidate(
                    candidate, context.get("gmag_report_rows", [])
                )
                candidate["gmag_status"] = (
                    (report_row or {}).get("status") or "unavailable"
                )

        if not all_data:
            raise ValueError(
                "Neither SuperMAG nor GMAG returned usable one-minute station data."
            )
        combined_path = Path(context["combined_path"])
        viewer.save_to_netcdf(
            all_data,
            str(combined_path),
            metadata,
            start=context["start"],
            end=context["end"],
            geographic_bounds=(
                context["lat_min"], context["lat_max"],
                context.get("gmag_query_lon_west", context["lon_west"]),
                context.get("gmag_query_lon_east", context["lon_east"]),
            ),
            requested_high_resolution=False,
            clean_vectors=False,
        )
        with viewer.Dataset(str(combined_path), "a") as dataset:
            dataset.title = "Combined SuperMAG and GMAG one-minute magnetometer data"
            dataset.source = (
                "GMAG station sources have minute-level priority; compatible "
                "SuperMAG observations fill complete missing GMAG vectors"
            )
            dataset.magnetic_field_quantity = (
                "baseline-corrected magnetic perturbation (dB), nT"
            )
            dataset.supermag_api_product = (
                "SuperMAG data-api.php standard one-minute product requested with "
                "the flag 'all'; N/E/Z values are read from the returned nez and "
                "geo magnetic-perturbation fields"
            )
            dataset.supermag_baseline_treatment = (
                "No ExploreMag baseline subtraction: SuperMAG N/E/Z are already "
                "magnetic perturbations"
            )
            dataset.gmag_baseline_treatment = (
                "GMAG absolute measurements are converted to perturbations by the "
                "existing GMAG --data-mode perturbation workflow; per-station "
                "baseline_method and subtracted_baseline record the operation"
            )
            dataset.cadence_mode = "1min"
            dataset.output_cadence_seconds = 60.0
            dataset.combination_rule = (
                "GMAG has priority at each minute; calibrated observed SuperMAG "
                "NEZ vectors fill complete GMAG vector gaps only when overlapping "
                "perturbations establish compatible baselines; no gap interpolation"
            )
            source_variable = dataset.createVariable(
                "data_source", str, ("station",)
            )
            station_codes = viewer.decode_station_names(dataset["station"][:])
            source_variable[:] = np.asarray(
                [sources[str(code)] for code in station_codes], dtype=object
            )
            source_variable.long_name = "source selected for each station"
            sample_source = dataset.createVariable(
                "data_source_by_time", "u1", ("station", "time"),
                zlib=True, complevel=4,
            )
            sample_flags = np.zeros(
                (len(station_codes), len(dataset.dimensions["time"])), dtype=np.uint8
            )
            common_time = np.asarray(dataset["time"][:], dtype=float)
            for station_index, code in enumerate(station_codes):
                station_time, flags = provenance[str(code)]
                positions = np.searchsorted(common_time, station_time)
                sample_flags[station_index, positions] = flags
            sample_source[:] = sample_flags
            sample_source.flag_values = np.asarray([0, 1, 2], dtype=np.uint8)
            sample_source.flag_meanings = "missing gmag supermag"
            station_name_variable = dataset.createVariable(
                "station_name", str, ("station",)
            )
            network_name_variable = dataset.createVariable(
                "network_name", str, ("station",)
            )
            native_cadence_variable = dataset.createVariable(
                "native_cadence_seconds", "f4", ("station",), fill_value=np.nan
            )
            processed_cadence_variable = dataset.createVariable(
                "processed_output_cadence_seconds", "f4", ("station",),
                fill_value=np.nan,
            )
            station_name_variable[:] = np.asarray(
                [station_names[str(code)] for code in station_codes], dtype=object
            )
            network_name_variable[:] = np.asarray(
                [network_names[str(code)] for code in station_codes], dtype=object
            )
            native_cadence_variable[:] = np.asarray(
                [native_cadences[str(code)] for code in station_codes], dtype=np.float32
            )
            processed_cadence_variable[:] = np.full(
                len(station_codes), 60.0, dtype=np.float32
            )
            station_name_variable.long_name = "station name from the selected source inventory"
            network_name_variable.long_name = "selected magnetometer network/operator"
            native_cadence_variable.units = "s"
            native_cadence_variable.long_name = "native cadence reported by the selected source"
            processed_cadence_variable.units = "s"
            processed_cadence_variable.long_name = "cadence in the combined output"
            baseline_method_variable = dataset.createVariable(
                "baseline_method", str, ("station",)
            )
            baseline_timestamp_variable = dataset.createVariable(
                "baseline_timestamp", str, ("station",)
            )
            baseline_applied_variable = dataset.createVariable(
                "baseline_subtraction_applied", "u1", ("station",)
            )
            subtracted_baseline_variable = dataset.createVariable(
                "subtracted_baseline",
                "f4",
                ("station", "component"),
                fill_value=np.nan,
            )
            station_baselines = [
                baseline_metadata[str(code)] for code in station_codes
            ]
            baseline_method_variable[:] = np.asarray(
                [item["method"] for item in station_baselines], dtype=object
            )
            baseline_timestamp_variable[:] = np.asarray(
                [item["timestamp"] for item in station_baselines], dtype=object
            )
            baseline_applied_variable[:] = np.asarray(
                [bool(item["applied"]) for item in station_baselines],
                dtype=np.uint8,
            )
            subtracted_baseline_variable[:] = np.asarray(
                [item["subtracted_baseline"] for item in station_baselines],
                dtype=np.float32,
            )
            baseline_method_variable.long_name = (
                "per-station baseline treatment before combination"
            )
            baseline_timestamp_variable.long_name = (
                "timestamp of the subtracted GMAG first-sample baseline when applicable"
            )
            baseline_applied_variable.long_name = (
                "1 when ExploreMag's GMAG workflow subtracted a baseline; "
                "0 for the already-corrected SuperMAG perturbation product"
            )
            subtracted_baseline_variable.units = "nT"
            subtracted_baseline_variable.long_name = (
                "N/E/Z baseline subtracted by ExploreMag; zero for SuperMAG stations"
            )
        loaded = viewer.load_netcdf_file(str(combined_path))
        return loaded, supermag_added, gmag_added

    def _cleanup_combined_temporary_files(self, context: dict[str, Any]) -> None:
        for path in context.get("temporary_paths", []):
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass

    def _finalize_combined_download(
        self, gmag: Optional[viewer.LoadedMagneticData], gmag_note: str = ""
    ) -> None:
        context = self._combined_download_context
        if context is None:
            return
        self._combined_log(context, "Combined NetCDF write starting")
        try:
            loaded, supermag_count, gmag_count = self._write_combined_netcdf(
                context.get("supermag"), gmag, context
            )
            report_path = self._write_combined_station_report(context)
            self.set_loaded_data(loaded)
            self.download_button.configure(state=viewer.tk.NORMAL)
            self.stop_download_button.configure(state=viewer.tk.DISABLED)
            self._download_stop_event.clear()
            self._gmag_download_active = False
            self.progress_var.set(100.0)
            filled_minutes = sum(
                int(candidate.get("supermag_fill_samples", 0))
                for candidate in context.get("candidates", [])
            )
            self.status_var.set(
                f"Saved combined one-minute data: {gmag_count} GMAG stations, "
                f"{supermag_count} SuperMAG-only stations, "
                f"{filled_minutes} SuperMAG-filled minute gaps."
            )
            self._combined_log(context, "Combined NetCDF write completed")
            details = (
                f"Priority GMAG stations: {gmag_count}\n"
                f"SuperMAG-only stations: {supermag_count}\n"
                f"Compatible SuperMAG minute fills: {filled_minutes}\n"
                f"Combined NetCDF:\n{context['combined_path']}\n\n"
                f"Combined station report:\n{report_path}"
            )
            if context.get("supermag_error"):
                details += f"\n\nSuperMAG note:\n{context['supermag_error']}"
            if gmag_note:
                details += f"\n\nGMAG note:\n{gmag_note}"
            if context.get("gmag_baseline_metadata_warning"):
                details += (
                    "\n\nGMAG baseline-metadata note:\n"
                    f"{context['gmag_baseline_metadata_warning']}"
                )
            viewer.messagebox.showinfo("Combined download complete", details)
        except Exception as exc:
            self._combined_log(context, f"Combined NetCDF write failed: {exc}")
            report_note = ""
            try:
                report_path = self._write_combined_station_report(context)
                report_note = f"\n\nCombined station report:\n{report_path}"
            except Exception as report_exc:
                report_note = f"\n\nStation report could not be written: {report_exc}"
            self.download_button.configure(state=viewer.tk.NORMAL)
            self.stop_download_button.configure(state=viewer.tk.DISABLED)
            self.progress_var.set(0.0)
            self.status_var.set("Combined one-minute download failed.")
            viewer.messagebox.showerror("Combined download", str(exc) + report_note)
        finally:
            self._cleanup_combined_temporary_files(context)
            self._combined_log(context, "Combined temporary files cleaned; worker sequence ended")
            self._combined_download_context = None

    def _download_finished(
        self,
        loaded: viewer.LoadedMagneticData,
        output_path: str,
        failures: dict[str, str],
        selected_count: int,
        inventory_warning: Optional[str] = None,
        high_resolution: bool = False,
    ) -> None:
        context = self._combined_download_context
        if context is None or context.get("phase") != "supermag":
            super()._download_finished(
                loaded, output_path, failures, selected_count,
                inventory_warning, high_resolution
            )
            return
        context["supermag"] = loaded
        context["supermag_failures"] = failures
        context["inventory_warning"] = inventory_warning
        self._finalize_combined_download(
            context.get("gmag"), context.get("gmag_note", "")
        )

    def _download_failed(self, error_text: str) -> None:
        context = self._combined_download_context
        if context is not None and context.get("phase") == "supermag":
            context["supermag_error"] = error_text
            self._finalize_combined_download(
                context.get("gmag"), context.get("gmag_note", "")
            )
            return
        super()._download_failed(error_text)

    def _gmag_download_finished(
        self,
        loaded: viewer.LoadedMagneticData,
        output_path: Path,
        cadence_mode: str,
    ) -> None:
        context = self._combined_download_context
        if context is not None and context.get("phase") == "gmag":
            if self._download_stop_event.is_set():
                self._gmag_download_cancelled()
                return
            self._combined_log(context, "GMAG completion callback received")
            context["gmag_report_rows"] = self._read_gmag_station_report(
                Path(context.get("gmag_report_path", ""))
            )
            try:
                context["gmag_baseline_metadata"] = (
                    self._read_gmag_baseline_metadata(Path(output_path))
                )
            except Exception as exc:
                context["gmag_baseline_metadata"] = {}
                context["gmag_baseline_metadata_warning"] = str(exc)
            context["gmag"] = loaded
            self._begin_combined_supermag_download()
            return
        super()._gmag_download_finished(loaded, output_path, cadence_mode)

    def _gmag_download_failed(self, text: str) -> None:
        context = self._combined_download_context
        if context is not None and context.get("phase") == "gmag":
            if self._download_stop_event.is_set():
                self._gmag_download_cancelled()
                return
            self._combined_log(context, f"GMAG failure callback received: {text}")
            context["gmag_report_rows"] = self._read_gmag_station_report(
                Path(context.get("gmag_report_path", ""))
            )
            context["gmag"] = None
            context["gmag_note"] = text
            self._begin_combined_supermag_download()
            return
        super()._gmag_download_failed(text)

    def _download_cancelled(self) -> None:
        context = self._combined_download_context
        if context is not None:
            self._cleanup_combined_temporary_files(context)
            self._combined_download_context = None
        super()._download_cancelled()

    def _gmag_download_cancelled(self) -> None:
        context = self._combined_download_context
        if context is not None:
            self._cleanup_combined_temporary_files(context)
            self._combined_download_context = None
        super()._gmag_download_cancelled()

    # ------------------------------------------------------------------
    # Definitive-first, GSE-only CDAWeb data selection and cache metadata
    # ------------------------------------------------------------------

    @staticmethod
    def _metadata_scalar(value: Any, default: str = "") -> str:
        if isinstance(value, (list, tuple)):
            value = value[0] if value else default
        try:
            return str(np.asarray(value).reshape(-1)[0])
        except Exception:
            return str(default)

    @classmethod
    def _known_product(cls, dataset: str) -> Optional[dict[str, Any]]:
        target = str(dataset).upper()
        for source_spec in cls.SOLAR_DATA_PRODUCTS.values():
            for value in source_spec.values():
                if not isinstance(value, tuple):
                    continue
                for product in value:
                    if str(product.get("dataset", "")).upper() == target:
                        return product
        return None

    @classmethod
    def _hapi_info(cls, dataset: str) -> dict[str, Any]:
        import requests

        response = requests.get(
            "https://cdaweb.gsfc.nasa.gov/hapi/info",
            params={"id": dataset},
            timeout=90,
        )
        response.raise_for_status()
        payload = response.json()
        status = payload.get("status", {})
        if int(status.get("code", 1200)) != 1200:
            raise RuntimeError(
                status.get("message", f"CDAWeb has no metadata for {dataset}.")
            )
        return payload

    @staticmethod
    def _info_covers_interval(
        info: dict[str, Any], start: datetime, end: datetime
    ) -> bool:
        try:
            available_start = np.datetime64(
                str(info["startDate"]).replace("Z", ""), "ns"
            )
            available_end = np.datetime64(
                str(info["stopDate"]).replace("Z", ""), "ns"
            )
        except Exception:
            return True
        return bool(
            available_start <= np.datetime64(start, "ns")
            and available_end >= np.datetime64(end, "ns")
        )

    @classmethod
    def _candidate_is_advertised(
        cls,
        product: dict[str, Any],
        start: datetime,
        end: datetime,
        notes: list[str],
    ) -> bool:
        dataset = str(product["dataset"])
        try:
            info = cls._hapi_info(dataset)
        except Exception as exc:
            notes.append(
                f"{dataset}: coverage metadata unavailable ({exc}); "
                "checking the data endpoint directly"
            )
            return True
        if cls._info_covers_interval(info, start, end):
            return True
        notes.append(f"{dataset}: does not cover the requested interval")
        return False

    @classmethod
    def _payload_covers_interval(
        cls,
        payload: dict[str, Any],
        start: datetime,
        end: datetime,
        cadence_seconds: int,
    ) -> bool:
        try:
            times = cls._hapi_time(payload)
        except Exception:
            return False
        if not len(times):
            return False
        tolerance = np.timedelta64(max(1, int(cadence_seconds * 2)), "s")
        return bool(
            np.min(times) <= np.datetime64(start, "ns") + tolerance
            and np.max(times) >= np.datetime64(end, "ns") - tolerance
        )

    @classmethod
    def _payload_has_required_data(
        cls, payload: dict[str, Any], variables: list[str]
    ) -> bool:
        for variable in variables:
            try:
                values = cls._hapi_array(payload, variable)
            except Exception:
                return False
            if values.ndim == 2:
                if values.shape[1] < 3 or any(
                    not np.any(np.isfinite(values[:, index]))
                    for index in range(3)
                ):
                    return False
            elif not np.any(np.isfinite(values)):
                return False
        return True

    @classmethod
    def _ordered_hapi_variables(
        cls, dataset: str, variables: list[str]
    ) -> list[str]:
        """Follow each dataset's declared HAPI parameter order."""
        unique = list(dict.fromkeys(variables))
        try:
            info = cls._hapi_info(dataset)
            declared = [
                str(parameter.get("name", ""))
                for parameter in info.get("parameters", [])
            ]
            positions = {name: index for index, name in enumerate(declared)}
            return sorted(unique, key=lambda name: positions.get(name, len(declared)))
        except Exception:
            return unique

    @classmethod
    def _fetch_best_hapi_product(
        cls,
        candidates: tuple[dict[str, Any], ...],
        start: datetime,
        end: datetime,
        query_start: datetime,
        query_end: datetime,
        variable_keys: tuple[str, ...],
    ) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        notes: list[str] = []
        failures: list[str] = []
        for product in candidates:
            dataset = str(product["dataset"])
            if not cls._candidate_is_advertised(
                product, start, end, notes
            ):
                continue
            variables = [
                str(product[key])
                for key in variable_keys
                if product.get(key)
            ]
            variables = cls._ordered_hapi_variables(dataset, variables)
            try:
                payload = cls._fetch_hapi(
                    dataset, ",".join(dict.fromkeys(variables)),
                    query_start, query_end,
                )
                if not cls._payload_covers_interval(
                    payload, start, end, int(product["cadence_seconds"])
                ):
                    raise ValueError(
                        "returned samples do not cover both interval boundaries"
                    )
                if not cls._payload_has_required_data(payload, variables[:2]):
                    raise ValueError("required variables contain no finite data")
            except Exception as exc:
                failures.append(f"{dataset}: {exc}")
                continue
            if product["product_type"] != "definitive":
                notes.append(
                    f"using {dataset} ({product['product_type']}) fallback"
                )
            return product, payload, notes
        detail = "; ".join(failures + notes)
        raise RuntimeError(
            "No compatible CDAWeb product covers the requested interval"
            + (f": {detail}" if detail else ".")
        )

    @classmethod
    def _cdf_product_metadata(cls, filename: Path) -> dict[str, Any]:
        import cdflib

        cdf = cdflib.CDF(str(filename))
        attributes = cdf.globalattsget()
        variables = cls._cdf_variables(cdf)
        logical_source = cls._metadata_scalar(
            attributes.get("Logical_source"), filename.stem
        ).upper()
        product = cls._known_product(logical_source)
        return {
            "dataset": logical_source,
            "product_type": (
                str(product["product_type"]) if product else "unknown"
            ),
            "coordinate_system": "GSE" if all(
                any(
                    alias.lower() == variable.lower()
                    for alias in aliases
                    for variable in variables
                )
                for aliases in (
                    cls.OMNI_PARAMETERS["IMF Bx (GSE)"][0],
                    cls.OMNI_PARAMETERS["IMF By (GSE)"][0],
                    cls.OMNI_PARAMETERS["IMF Bz (GSE)"][0],
                )
            ) else "unknown",
            "cadence": cls._metadata_scalar(
                attributes.get("Time_resolution"), "unknown"
            ),
        }

    @classmethod
    def _read_omni_files(cls, files, start=None, end=None) -> dict[str, Any]:
        metadata = [cls._cdf_product_metadata(Path(path)) for path in files]
        if any(item["coordinate_system"] != "GSE" for item in metadata):
            raise ValueError(
                "OMNI CDF input does not contain actual BX_GSE, BY_GSE, and "
                "BZ_GSE variables; GSM data will not be relabeled as GSE."
            )
        datasets = {item["dataset"] for item in metadata}
        if len(datasets) != 1:
            raise ValueError(
                "OMNI CDF files from different CDAWeb products cannot be mixed."
            )
        data = super()._read_omni_files(files, start, end)
        dataset = next(iter(datasets))
        product = cls._known_product(dataset)
        data.update(
            {
                "source": "OMNI",
                "coordinate_system": "GSE",
                "dataset": dataset,
                "mfi_dataset": dataset,
                "plasma_dataset": dataset,
                "product_type": (
                    str(product["product_type"]) if product else "unknown"
                ),
                "mfi_product_type": (
                    str(product["product_type"]) if product else "unknown"
                ),
                "plasma_product_type": (
                    str(product["product_type"]) if product else "unknown"
                ),
                "cadence": metadata[0]["cadence"],
                "cache_schema_version": cls.SOLAR_CACHE_SCHEMA_VERSION,
            }
        )
        return data

    @staticmethod
    def _data_covers_interval(
        data: dict[str, Any], start: datetime, end: datetime, cadence: int
    ) -> bool:
        times = np.asarray(data.get("times", []), dtype="datetime64[ns]")
        if not len(times):
            return False
        tolerance = np.timedelta64(max(1, int(cadence * 2)), "s")
        return bool(
            np.min(times) <= np.datetime64(start, "ns") + tolerance
            and np.max(times) >= np.datetime64(end, "ns") - tolerance
        )

    def _download_omni_product(
        self,
        product: dict[str, Any],
        start: datetime,
        end: datetime,
        folder: Path,
    ) -> tuple[list[Path], dict[str, Any]]:
        import requests

        dataset = str(product["dataset"])
        urls: dict[str, dict[str, Any]] = {}
        for query_start, query_end in self._omni_api_intervals(start, end):
            interval = (
                f"{query_start:%Y%m%dT%H%M%SZ},"
                f"{query_end:%Y%m%dT%H%M%SZ}"
            )
            response = requests.get(
                f"{self.OMNI_API_ROOT}/{dataset}/orig_data/{interval}/",
                headers={"Accept": "application/json"}, timeout=90,
            )
            response.raise_for_status()
            descriptions = response.json().get("FileDescription", [])
            if isinstance(descriptions, dict):
                descriptions = [descriptions]
            for description in descriptions:
                url = str(description.get("Name", "")).strip()
                if url.lower().endswith(".cdf"):
                    urls[url] = description
        if not urls:
            raise RuntimeError(f"{dataset} returned no CDF files.")

        files: list[Path] = []
        for url in sorted(urls):
            parsed = Path(urllib.parse.urlparse(url).path)
            year = next(
                (part for part in parsed.parts if len(part) == 4 and part.isdigit()),
                str(start.year),
            )
            target = (
                folder / str(product["cache_subfolder"]) / year / parsed.name
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = int(urls[url].get("Length", 0) or 0)
            if (
                not target.exists()
                or target.stat().st_size == 0
                or (expected and target.stat().st_size != expected)
            ):
                response = requests.get(url, timeout=240)
                response.raise_for_status()
                target.write_bytes(response.content)
            files.append(target)
        data = self._read_omni_files(files, start, end)
        if data.get("dataset") != dataset:
            raise ValueError(
                f"CDAWeb returned {data.get('dataset')} while {dataset} was requested."
            )
        if not self._data_covers_interval(
            data, start, end, int(product["cadence_seconds"])
        ):
            raise ValueError(
                f"{dataset} does not completely cover the requested interval."
            )
        return files, data

    def _download_omni_sync(
        self, start: datetime, end: datetime, folder: Path, resolution: str
    ) -> tuple[list[Path], dict[str, Any]]:
        candidates = self.SOLAR_DATA_PRODUCTS["OMNI"][resolution]
        notes: list[str] = []
        failures: list[str] = []
        for candidate_index, product in enumerate(candidates):
            if not self._candidate_is_advertised(product, start, end, notes):
                continue
            try:
                files, data = self._download_omni_product(
                    product, start, end, folder
                )
            except Exception as exc:
                failures.append(f"{product['dataset']}: {exc}")
                continue
            if candidate_index:
                notes.append(
                    f"preferred OMNI product unavailable; using definitive "
                    f"fallback {product['dataset']}"
                )
            data["selection_notes"] = tuple(notes)
            return files, data
        detail = "; ".join(failures + notes)
        raise RuntimeError(
            "No OMNI CDAWeb product covers the requested interval"
            + (f": {detail}" if detail else ".")
        )

    @classmethod
    def _raw_spacecraft_data(
        cls,
        source: str,
        spec: dict[str, Any],
        mfi: dict[str, Any],
        plasma: dict[str, Any],
        start: datetime,
        end: datetime,
        cadence_s: int,
    ) -> dict[str, Any]:
        """Resample actual GSE vectors without reading or relabeling GSM."""
        mfi_times = cls._hapi_time(mfi)
        plasma_times = cls._hapi_time(plasma)
        gse = cls._hapi_array(mfi, str(spec["mfi_gse"]))
        if gse.ndim != 2 or gse.shape[1] < 3:
            raise ValueError("CDAWeb did not return a three-component GSE field.")
        density_native = cls._hapi_array(plasma, str(spec["density"]))
        speed_raw = cls._hapi_array(plasma, str(spec["speed"]))
        speed_native = (
            np.linalg.norm(speed_raw[:, :3], axis=1)
            if speed_raw.ndim == 2 else speed_raw
        )
        output_times = np.arange(
            np.datetime64(start, "s"),
            np.datetime64(end, "s") + np.timedelta64(cadence_s, "s"),
            np.timedelta64(cadence_s, "s"),
        ).astype("datetime64[ns]")
        result: dict[str, Any] = {
            "times": output_times,
            "source": source,
            "coordinate_system": "GSE",
            "propagation": "None; unshifted spacecraft observation timestamps",
            "Propagation time": np.full(len(output_times), np.nan),
            "IMF Bx (GSE)": cls._interpolate(
                mfi_times, gse[:, 0], output_times
            ),
            "IMF By (GSE)": cls._interpolate(
                mfi_times, gse[:, 1], output_times
            ),
            "IMF Bz (GSE)": cls._interpolate(
                mfi_times, gse[:, 2], output_times
            ),
            "Solar-wind speed": cls._interpolate(
                plasma_times, speed_native, output_times
            ),
            "Proton density": cls._interpolate(
                plasma_times, density_native, output_times
            ),
        }
        pressure_name = spec.get("pressure")
        if pressure_name:
            try:
                pressure_native = cls._hapi_array(plasma, str(pressure_name))
                result["Dynamic pressure"] = cls._interpolate(
                    plasma_times, pressure_native, output_times
                )
            except Exception:
                pressure_name = None
        if not pressure_name:
            result["Dynamic pressure"] = (
                1.67262192369e-6
                * result["Proton density"]
                * result["Solar-wind speed"] ** 2
            )
        return result

    @classmethod
    def _spacecraft_product_type(
        cls, mfi_product: dict[str, Any], plasma_product: dict[str, Any]
    ) -> str:
        kinds = {
            str(mfi_product["product_type"]),
            str(plasma_product["product_type"]),
        }
        return next(iter(kinds)) if len(kinds) == 1 else "mixed"

    @classmethod
    def _save_raw_spacecraft_npz(
        cls, target: Path, data: dict[str, Any]
    ) -> None:
        np.savez_compressed(
            target,
            times=np.asarray(data["times"], dtype="datetime64[ns]").astype(
                np.int64
            ),
            bx_gse=data["IMF Bx (GSE)"],
            by_gse=data["IMF By (GSE)"],
            bz_gse=data["IMF Bz (GSE)"],
            speed=data["Solar-wind speed"],
            density=data["Proton density"],
            pressure=data["Dynamic pressure"],
            propagation_seconds=data.get(
                "Propagation time", np.full(len(data["times"]), np.nan)
            ),
            source=np.asarray(data["source"]),
            propagation=np.asarray(data["propagation"]),
            timestamp_mode=np.asarray("raw_observation_time"),
            cache_schema_version=np.asarray(cls.SOLAR_CACHE_SCHEMA_VERSION),
            coordinate_system=np.asarray("GSE"),
            mfi_dataset=np.asarray(data["mfi_dataset"]),
            plasma_dataset=np.asarray(data["plasma_dataset"]),
            mfi_product_type=np.asarray(data["mfi_product_type"]),
            plasma_product_type=np.asarray(data["plasma_product_type"]),
            product_type=np.asarray(data["product_type"]),
            cadence_seconds=np.asarray(int(data["cadence_seconds"])),
            resolution=np.asarray(data["resolution"]),
        )

    @classmethod
    def _read_propagated_npz(
        cls, filename: Path, start: datetime, end: datetime
    ) -> dict[str, Any]:
        with np.load(filename, allow_pickle=False) as product:
            required_metadata = {
                "cache_schema_version",
                "coordinate_system",
                "mfi_dataset",
                "plasma_dataset",
                "mfi_product_type",
                "plasma_product_type",
                "cadence_seconds",
                "resolution",
            }
            required_values = {
                "times", "bx_gse", "by_gse", "bz_gse",
                "speed", "density", "pressure", "source",
            }
            missing = (required_metadata | required_values) - set(product.files)
            if missing:
                raise ValueError(
                    f"{filename.name} lacks v15 GSE/product metadata "
                    f"({', '.join(sorted(missing))}). It will not be treated "
                    "as a GSE cache."
                )
            schema = int(np.asarray(product["cache_schema_version"]).item())
            coordinate = cls._metadata_scalar(product["coordinate_system"])
            if schema < cls.SOLAR_CACHE_SCHEMA_VERSION or coordinate != "GSE":
                raise ValueError(
                    f"{filename.name} is not a compatible v15 GSE cache."
                )
            times = np.asarray(product["times"], dtype=np.int64).astype(
                "datetime64[ns]"
            )
            mask = (
                (times >= np.datetime64(start, "ns"))
                & (times <= np.datetime64(end, "ns"))
            )
            if not np.any(mask):
                raise ValueError(
                    f"{filename.name} has no samples in the requested interval."
                )
            delay = (
                np.asarray(product["propagation_seconds"], dtype=float)[mask]
                if "propagation_seconds" in product.files
                else np.full(np.count_nonzero(mask), np.nan)
            )
            mfi_type = cls._metadata_scalar(product["mfi_product_type"])
            plasma_type = cls._metadata_scalar(product["plasma_product_type"])
            return {
                "times": times[mask],
                "IMF Bx (GSE)": np.asarray(product["bx_gse"])[mask],
                "IMF By (GSE)": np.asarray(product["by_gse"])[mask],
                "IMF Bz (GSE)": np.asarray(product["bz_gse"])[mask],
                "Solar-wind speed": np.asarray(product["speed"])[mask],
                "Proton density": np.asarray(product["density"])[mask],
                "Dynamic pressure": np.asarray(product["pressure"])[mask],
                "Propagation time": delay,
                "source": cls._canonical_source(
                    cls._metadata_scalar(product["source"])
                ),
                "propagation": cls._metadata_scalar(
                    product.get("propagation", "")
                ),
                "coordinate_system": "GSE",
                "mfi_dataset": cls._metadata_scalar(product["mfi_dataset"]),
                "plasma_dataset": cls._metadata_scalar(
                    product["plasma_dataset"]
                ),
                "mfi_product_type": mfi_type,
                "plasma_product_type": plasma_type,
                "product_type": (
                    mfi_type if mfi_type == plasma_type else "mixed"
                ),
                "cadence_seconds": int(
                    np.asarray(product["cadence_seconds"]).item()
                ),
                "resolution": cls._metadata_scalar(product["resolution"]),
                "cache_schema_version": schema,
            }

    @classmethod
    def _read_propagated_files(
        cls, files: list[Path], start: datetime, end: datetime
    ) -> dict[str, Any]:
        parts = [cls._read_propagated_npz(path, start, end) for path in files]
        identity_keys = (
            "source", "coordinate_system", "mfi_dataset", "plasma_dataset",
            "mfi_product_type", "plasma_product_type", "resolution",
        )
        for key in identity_keys:
            if len({str(part[key]) for part in parts}) != 1:
                raise ValueError(
                    f"Cached spacecraft files with different {key} values "
                    "cannot be merged."
                )
        times = np.concatenate([np.asarray(part["times"]) for part in parts])
        order = np.argsort(times)
        ordered_times = times[order]
        unique = np.concatenate(
            ([True], np.diff(ordered_times.astype(np.int64)) > 0)
        )
        result = {
            key: parts[0][key]
            for key in identity_keys
        }
        result.update(
            {
                "times": ordered_times[unique],
                "product_type": parts[0]["product_type"],
                "cadence_seconds": parts[0]["cadence_seconds"],
                "cache_schema_version": cls.SOLAR_CACHE_SCHEMA_VERSION,
                "propagation": parts[0].get("propagation", ""),
            }
        )
        for key in tuple(cls.OMNI_PARAMETERS) + ("Propagation time",):
            values = np.concatenate(
                [np.asarray(part[key]) for part in parts]
            )[order]
            result[key] = values[unique]
        return result

    def _download_spacecraft_sync(
        self,
        source: str,
        start: datetime,
        end: datetime,
        folder: Path,
        resolution: str,
    ) -> tuple[list[Path], dict[str, Any]]:
        source_spec = self.SOLAR_DATA_PRODUCTS[source]
        query_start = start - timedelta(hours=1)
        query_end = end + timedelta(hours=1)
        mfi_product, mfi, mfi_notes = self._fetch_best_hapi_product(
            source_spec["mfi"], start, end, query_start, query_end,
            ("gse_vector",),
        )
        plasma_product, plasma, plasma_notes = self._fetch_best_hapi_product(
            source_spec["plasma"], start, end, query_start, query_end,
            ("speed", "density", "pressure"),
        )
        processing_spec = {
            "mfi_gse": mfi_product["gse_vector"],
            "speed": plasma_product["speed"],
            "density": plasma_product["density"],
            "pressure": plasma_product.get("pressure"),
        }
        data = self._raw_spacecraft_data(
            source, processing_spec, mfi, plasma, start, end,
            self.RESOLUTION_SECONDS[resolution],
        )
        data.update(
            {
                "mfi_dataset": mfi_product["dataset"],
                "plasma_dataset": plasma_product["dataset"],
                "mfi_product_type": mfi_product["product_type"],
                "plasma_product_type": plasma_product["product_type"],
                "product_type": self._spacecraft_product_type(
                    mfi_product, plasma_product
                ),
                "cadence_seconds": self.RESOLUTION_SECONDS[resolution],
                "resolution": resolution,
                "cache_schema_version": self.SOLAR_CACHE_SCHEMA_VERSION,
                "selection_notes": tuple(mfi_notes + plasma_notes),
            }
        )
        token = str(source_spec["token"])
        target_dir = (
            folder / token / resolution.replace(" ", "_") / f"{start:%Y}"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        dataset_token = (
            f"{mfi_product['dataset']}_{plasma_product['dataset']}"
            .lower().replace("@", "-")
        )
        target = target_dir / (
            f"{token}_gse_{dataset_token}_{resolution.replace(' ', '')}_"
            f"{start:%Y%m%dT%H%M%S}_{end:%Y%m%dT%H%M%S}.npz"
        )
        self._save_raw_spacecraft_npz(target, data)
        return [target], data

    @classmethod
    def _planned_product(
        cls,
        candidates: tuple[dict[str, Any], ...],
        start: datetime,
        end: datetime,
    ) -> Optional[dict[str, Any]]:
        notes: list[str] = []
        for product in candidates:
            if cls._candidate_is_advertised(product, start, end, notes):
                return product
        return None

    @classmethod
    def _spacecraft_cache_metadata(
        cls, filename: Path
    ) -> Optional[dict[str, Any]]:
        try:
            with np.load(filename, allow_pickle=False) as product:
                required = {
                    "cache_schema_version", "coordinate_system", "source",
                    "mfi_dataset", "plasma_dataset", "times", "cadence_seconds",
                    "bx_gse", "by_gse", "bz_gse",
                }
                if not required.issubset(product.files):
                    return None
                schema = int(np.asarray(product["cache_schema_version"]).item())
                coordinate = cls._metadata_scalar(product["coordinate_system"])
                times = np.asarray(product["times"], dtype=np.int64).astype(
                    "datetime64[ns]"
                )
                if (
                    schema < cls.SOLAR_CACHE_SCHEMA_VERSION
                    or coordinate != "GSE"
                    or not len(times)
                ):
                    return None
                return {
                    "source": cls._canonical_source(
                        cls._metadata_scalar(product["source"])
                    ),
                    "mfi_dataset": cls._metadata_scalar(
                        product["mfi_dataset"]
                    ),
                    "plasma_dataset": cls._metadata_scalar(
                        product["plasma_dataset"]
                    ),
                    "start": np.min(times),
                    "end": np.max(times),
                    "cadence_seconds": int(
                        np.asarray(product["cadence_seconds"]).item()
                    ),
                }
        except Exception:
            return None

    def _cached_source_data(
        self,
        source: str,
        start: datetime,
        end: datetime,
        folder: Path,
        resolution: str,
    ) -> Optional[tuple[list[Path], dict[str, Any]]]:
        """Load only the highest-priority compatible product for this interval."""
        cadence = self.RESOLUTION_SECONDS[resolution]
        if source == "OMNI":
            product = self._planned_product(
                self.SOLAR_DATA_PRODUCTS["OMNI"][resolution], start, end
            )
            if product is None:
                return None
            search_root = folder / str(product["cache_subfolder"])
            if not search_root.is_dir() and folder.name == str(
                product["cache_subfolder"]
            ):
                search_root = folder
            if not search_root.is_dir():
                return None
            records: list[tuple[Path, np.datetime64, np.datetime64]] = []
            for path in search_root.rglob("*.cdf"):
                try:
                    metadata = self._cdf_product_metadata(path)
                except Exception:
                    continue
                if metadata["dataset"] != product["dataset"]:
                    continue
                bounds = self._cdf_time_bounds(path)
                if bounds is not None:
                    records.append((path.resolve(), bounds[0], bounds[1]))
            files = self._covering_files(records, start, end, cadence)
            if not files:
                return None
            try:
                data = self._read_omni_files(files, start, end)
            except Exception:
                return None
            if not self._data_covers_interval(data, start, end, cadence):
                return None
            data["selection_notes"] = ("loaded compatible local cache",)
            return files, data

        source_spec = self.SOLAR_DATA_PRODUCTS[source]
        mfi_product = self._planned_product(
            source_spec["mfi"], start, end
        )
        plasma_product = self._planned_product(
            source_spec["plasma"], start, end
        )
        if mfi_product is None or plasma_product is None:
            return None
        search_root = (
            folder / str(source_spec["token"])
            / resolution.replace(" ", "_")
        )
        if not search_root.is_dir():
            return None
        records = []
        for path in search_root.rglob("*.npz"):
            metadata = self._spacecraft_cache_metadata(path)
            if metadata is None:
                continue
            if (
                metadata["source"] != source
                or metadata["mfi_dataset"] != mfi_product["dataset"]
                or metadata["plasma_dataset"] != plasma_product["dataset"]
                or metadata["cadence_seconds"] != cadence
            ):
                continue
            records.append(
                (path.resolve(), metadata["start"], metadata["end"])
            )
        files = self._covering_files(records, start, end, cadence)
        if not files:
            return None
        try:
            data = self._read_propagated_files(files, start, end)
        except Exception:
            return None
        if not self._data_covers_interval(data, start, end, cadence):
            return None
        data["selection_notes"] = ("loaded compatible local cache",)
        return files, data

    @staticmethod
    def _product_type_text(value: str) -> str:
        return {
            "definitive": "definitive",
            "key_parameters": "Key Parameters",
            "operational": "operational",
            "mixed": "mixed definitive/Key Parameters",
        }.get(str(value), str(value))

    def _solar_data_status(self, source: str, data: dict[str, Any]) -> str:
        short = self.SOURCE_STYLES[source]["short"]
        samples = len(data.get("times", []))
        coordinate = data.get("coordinate_system", "unknown coordinates")
        mfi_dataset = str(data.get("mfi_dataset", data.get("dataset", "unknown")))
        plasma_dataset = str(
            data.get("plasma_dataset", data.get("dataset", "unknown"))
        )
        mfi_type = self._product_type_text(
            str(data.get("mfi_product_type", data.get("product_type", "unknown")))
        )
        plasma_type = self._product_type_text(
            str(data.get("plasma_product_type", data.get("product_type", "unknown")))
        )
        if mfi_dataset == plasma_dataset and mfi_type == plasma_type:
            product_text = f"{mfi_type} {mfi_dataset}"
        else:
            product_text = (
                f"magnetic {mfi_type} {mfi_dataset}; "
                f"plasma {plasma_type} {plasma_dataset}"
            )
        return f"{short}: {product_text}, {coordinate} ({samples:,} samples)"

    def _finish_solar_load(
        self,
        files_by_source: dict[str, list[Path]],
        data_by_source: dict[str, dict[str, Any]],
        verb: str,
    ) -> None:
        super()._finish_solar_load(files_by_source, data_by_source, verb)
        summaries = [
            self._solar_data_status(source, data_by_source[source])
            for source in data_by_source
        ]
        fallback_notes = [
            note
            for data in data_by_source.values()
            for note in data.get("selection_notes", ())
            if "fallback" in str(note) or "does not cover" in str(note)
        ]
        suffix = (
            " Fallback: " + "; ".join(dict.fromkeys(map(str, fallback_notes)))
            if fallback_notes else ""
        )
        self._omni_status_var.set(
            f"{verb}: " + " | ".join(summaries) + "." + suffix
        )

    # ------------------------------------------------------------------
    # Explicit solar-wind parameters and the solar-window layout
    # ------------------------------------------------------------------

    def _new_omni_control_variables(self) -> dict[str, Any]:
        variables = super()._new_omni_control_variables()
        variables["Timeshift"] = viewer.tk.BooleanVar(value=False)
        return variables

    @staticmethod
    def _solar_group_for_parameter(name: str) -> str:
        if name.startswith("IMF "):
            return "magnetic"
        if name in {"Solar-wind speed", "Proton density"}:
            return "plasma"
        if name == "Dynamic pressure":
            return "pressure"
        return "propagation"

    def _selected_omni_groups(
        self, selected_names: Optional[list[str]] = None
    ) -> list[tuple[str, list[str]]]:
        """Return only explicitly checked panels, including Timeshift."""
        selected = list(
            self._selected_omni_parameters()
            if selected_names is None
            else selected_names
        )
        timeshift_selected = "Timeshift" in selected
        regular = [name for name in selected if name != "Timeshift"]
        # Every selected physical quantity owns a y-axis.  In particular,
        # speed and density are never combined with twinx().
        groups = [
            (self._solar_group_for_parameter(name), [name])
            for name in regular
        ]
        if timeshift_selected:
            groups.append(("propagation", ["Propagation time"]))
        return groups

    def _draw_omni_group(
        self, axis, group: str, names: list[str]
    ) -> list[Any]:
        if group == "propagation":
            axes = super()._draw_omni_group(axis, group, names)
            parameter = "Timeshift"
            axis.set_ylabel("Timeshift (s)")
            axis.set_title("Timeshift", fontsize=10)
            if axis.get_lines():
                for line in axis.get_lines():
                    line.set_label("OMNI")
                axis.legend(loc="upper right", fontsize=8)
            for current in axes:
                current._exploremag_solar_parameter = parameter
            return axes

        parameter = names[0]
        active = self._active_solar_data()
        if not active and not self._solar_source_vars and self.omni_data:
            source = self._canonical_source(
                self.omni_data.get("source", "OMNI")
            )
            active = [(source, self.omni_data)]
        axis.grid(True, alpha=0.25)
        plotted = 0
        for source, data in active:
            if parameter not in data:
                continue
            values = np.asarray(data[parameter], dtype=float)
            if not np.any(np.isfinite(values)):
                continue
            style = self.SOURCE_STYLES[source]
            times = self._source_plot_times(source, data)
            axis.plot(
                times,
                values,
                color=self.SOLAR_COLORS[parameter],
                linestyle=style["linestyle"],
                alpha=style["alpha"],
                linewidth=1.0,
                label=self._solar_source_label(source, parameter),
            )
            plotted += 1
        axis.set_ylabel(self.SOLAR_YLABELS[parameter])
        axis.set_title(self.SOLAR_PARAMETER_LABELS[parameter], fontsize=10)
        if plotted:
            axis.legend(
                loc="upper right", ncol=min(3, plotted), fontsize=8
            )
        else:
            axis.text(
                0.5,
                0.5,
                "Selected parameter is unavailable",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=9,
            )
        axis._exploremag_solar_parameter = parameter
        return [axis]

    def _solar_source_label(self, source: str, parameter: str) -> str:
        """Return source-only solar legend text, with IMF coordinates."""
        label = self.SOURCE_STYLES[source]["short"]
        if parameter.startswith("IMF "):
            data = self.solar_wind_data.get(source, {})
            coordinate = str(
                data.get(
                    "coordinate_system",
                    "GSE" if "(GSE)" in parameter else "unknown",
                )
            )
            return f"{label}_{coordinate}"
        return label

    @staticmethod
    def _rename_solar_wind_widgets(widget) -> None:
        stack = [widget]
        while stack:
            current = stack.pop()
            try:
                text = str(current.cget("text"))
                replacement = text.replace("Solar-wind", "Solar wind").replace(
                    "solar-wind", "solar wind"
                )
                if replacement != text:
                    current.configure(text=replacement)
            except Exception:
                pass
            try:
                stack.extend(current.winfo_children())
            except Exception:
                pass

    def open_solar_wind_window(self) -> None:
        existed = bool(
            self.solar_wind_window is not None
            and self.solar_wind_window.winfo_exists()
        )
        super().open_solar_wind_window()
        window = self.solar_wind_window
        if window is None:
            return
        self._rename_solar_wind_widgets(window)
        if existed:
            return

        # Compact the inherited time row without replacing any widget or Tk
        # variable.  The format hint belongs beside the final entry rather
        # than in a second row of its own.
        time_frame = self._find_label_frame(window, "Time interval (UTC)")
        if time_frame is not None:
            time_frame.configure(padding=(6, 4))
            time_frame.pack_configure(padx=6, pady=(6, 2))
            for child in time_frame.winfo_children():
                grid = child.grid_info()
                if grid:
                    child.grid_configure(pady=0)
                try:
                    if str(child.cget("text")) == (
                        "Format: YYYY-MM-DD, HH:MM[:SS]"
                    ):
                        child.grid_configure(
                            row=0,
                            column=8,
                            columnspan=1,
                            sticky="w",
                            padx=(8, 0),
                            pady=0,
                        )
                except Exception:
                    pass
            for column in range(9):
                time_frame.columnconfigure(column, weight=0)

        folder_frame = self._find_label_frame(window, "Local OMNI folder")
        if folder_frame is not None:
            folder_frame.configure(padding=(6, 4))
            folder_frame.pack_configure(padx=6, pady=2)
            # The inherited path entry occupies column 0 and remains the only
            # horizontally expanding control in this row.
            folder_frame.columnconfigure(0, weight=1)

        actions = self._find_action_frame(window)
        if actions is not None:
            actions.configure(padding=(6, 2))
            actions.pack_configure(padx=0, pady=0)

        choices = self._find_label_frame(window, "Solar wind subplots")
        if choices is not None:
            choices.configure(padding=(6, 4))
            choices.pack_configure(padx=6, pady=2)
            checks = [
                child
                for child in choices.winfo_children()
                if str(child.winfo_class()) == "TCheckbutton"
            ]
            for column, check in enumerate(checks):
                check.grid_configure(
                    row=0, column=column, sticky="w", padx=(0, 10), pady=1
                )
                try:
                    check.configure(
                        text=str(check.cget("text")).replace(
                            "Solar-wind", "Solar wind"
                        )
                    )
                except Exception:
                    pass

            timeshift = viewer.tk.BooleanVar(value=False)
            self._omni_parameter_vars["Timeshift"] = timeshift
            viewer.ttk.Checkbutton(
                choices,
                text="Timeshift",
                variable=timeshift,
                command=self._refresh_solar_wind_preview,
            ).grid(
                row=0,
                column=len(checks),
                sticky="w",
                padx=(0, 10),
                pady=1,
            )
            for child in choices.winfo_children():
                try:
                    if str(child.cget("text")) == "Place selected subplots":
                        child.grid_configure(
                            row=1,
                            column=0,
                            columnspan=2,
                            rowspan=1,
                            sticky="nw",
                            padx=0,
                            pady=(4, 0),
                        )
                except Exception:
                    pass
            for column in range(len(checks) + 1):
                choices.columnconfigure(column, weight=0)

        self._solar_tick_variables = (
            viewer.tk.StringVar(value="30"),
            viewer.tk.StringVar(value="10"),
        )
        if choices is not None:
            tick_frame = viewer.ttk.LabelFrame(
                choices,
                text="X-axis tick intervals",
                padding=(6, 3),
            )
            tick_frame.grid(
                row=1,
                column=2,
                columnspan=max(1, len(checks) - 1),
                sticky="nw",
                padx=(12, 0),
                pady=(4, 0),
            )
            self._populate_tick_controls(
                tick_frame,
                self._solar_tick_variables,
                lambda: self._apply_preview_tick_intervals(show_errors=True),
            )

        status_label = None
        for child in window.winfo_children():
            try:
                if str(child.cget("textvariable")) == str(self._omni_status_var):
                    status_label = child
                    break
            except Exception:
                pass
        if status_label is not None:
            status_label.configure(padding=(6, 2), wraplength=0, anchor="w")
            status_label.pack_configure(padx=0, pady=0)
        if self._omni_preview_frame is not None:
            self._omni_preview_frame.configure(padding=3)
            self._omni_preview_frame.pack_configure(
                padx=6, pady=(0, 6), expand=True
            )
        self._refresh_solar_wind_preview()

    def _refresh_solar_wind_preview(self) -> None:
        super()._refresh_solar_wind_preview()
        self._apply_preview_tick_intervals(show_errors=False)
        if self._omni_preview_canvas is not None:
            self._align_utc_date_axes(self._omni_preview_canvas.figure)
            self._omni_preview_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Reusable major/minor time tick controls
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tick_intervals(variables: tuple[Any, Any]) -> tuple[int, int]:
        try:
            major = int(variables[0].get().strip())
            minor = int(variables[1].get().strip())
        except (TypeError, ValueError) as exc:
            raise ValueError("Major and minor tick intervals must be whole minutes.") from exc
        if major <= 0 or minor <= 0:
            raise ValueError("Major and minor tick intervals must be positive.")
        return major, minor

    @staticmethod
    def _utc_clock_locator(minutes: int):
        """Return a UTC locator whose phase never depends on view limits."""
        if minutes <= 60 and 60 % minutes == 0:
            return mdates.MinuteLocator(
                byminute=tuple(range(0, 60, minutes)),
                interval=1, tz=timezone.utc,
            )
        if minutes % 60 == 0 and 1440 % minutes == 0:
            hours = minutes // 60
            return mdates.HourLocator(
                byhour=tuple(range(0, 24, hours)),
                interval=1, tz=timezone.utc,
            )
        return _UTCMinuteLocator(minutes)

    def _apply_tick_intervals(
        self,
        figure,
        axes: list[Any],
        variables: tuple[Any, Any],
        *,
        show_errors: bool = False,
    ) -> bool:
        try:
            major, minor = self._parse_tick_intervals(variables)
        except ValueError as exc:
            if show_errors:
                viewer.messagebox.showerror("X-axis tick intervals", str(exc))
            return False
        valid_axes = {axis for axis in axes if axis in figure.axes}
        for axis in tuple(valid_axes):
            valid_axes.update(
                sibling for sibling in axis.get_shared_x_axes().get_siblings(axis)
                if sibling in figure.axes
            )
        for axis in valid_axes:
            axis.xaxis.set_major_locator(self._utc_clock_locator(major))
            axis.xaxis.set_major_formatter(
                mdates.DateFormatter("%H:%M", tz=timezone.utc)
            )
            axis.xaxis.set_minor_locator(self._utc_clock_locator(minor))
            axis.tick_params(axis="x", which="minor", labelbottom=False)
        figure._exploremag_tick_variables = variables
        canvas = getattr(figure, "canvas", None)
        if canvas is not None:
            canvas.draw_idle()
        return True

    def _populate_tick_controls(
        self,
        frame,
        variables: tuple[Any, Any],
        callback,
    ) -> None:
        ttk = viewer.ttk
        ttk.Label(frame, text="Major X ticks (min)").pack(side=viewer.tk.LEFT)
        major_entry = ttk.Entry(frame, textvariable=variables[0], width=5)
        major_entry.pack(side=viewer.tk.LEFT, padx=(4, 12))
        ttk.Label(frame, text="Minor X ticks (min)").pack(side=viewer.tk.LEFT)
        minor_entry = ttk.Entry(frame, textvariable=variables[1], width=5)
        minor_entry.pack(side=viewer.tk.LEFT, padx=(4, 8))
        ttk.Button(frame, text="Apply ticks", command=callback).pack(
            side=viewer.tk.LEFT
        )
        major_entry.bind("<Return>", lambda _event: callback())
        minor_entry.bind("<Return>", lambda _event: callback())

    def _add_tick_interval_controls(
        self,
        window,
        figure,
        axes: list[Any],
        *,
        variables: Optional[tuple[Any, Any]] = None,
        before=None,
    ) -> tuple[Any, Any]:
        existing = getattr(window, "_exploremag_tick_variables", None)
        if existing is not None:
            return existing
        if variables is None:
            variables = (
                viewer.tk.StringVar(value="30"),
                viewer.tk.StringVar(value="10"),
            )
        frame = viewer.ttk.LabelFrame(
            window, text="X-axis tick intervals", padding=(6, 3)
        )
        pack_options: dict[str, Any] = {
            "fill": viewer.tk.X,
            "padx": 5,
            "pady": (0, 5),
        }
        if before is not None:
            pack_options["before"] = before
        frame.pack(**pack_options)
        callback = lambda: self._apply_tick_intervals(
            figure, self._time_series_axes(figure) or axes, variables,
            show_errors=True,
        )
        self._populate_tick_controls(frame, variables, callback)
        window._exploremag_tick_variables = variables
        figure._exploremag_tick_variables = variables
        self._apply_tick_intervals(figure, axes, variables)
        return variables

    def _apply_preview_tick_intervals(self, *, show_errors: bool) -> None:
        canvas = self._omni_preview_canvas
        variables = self._solar_tick_variables
        if canvas is None or variables is None:
            return
        axes = [
            axis
            for axis in canvas.figure.axes
            if axis.yaxis.get_label_position() == "left"
        ]
        self._apply_tick_intervals(
            canvas.figure, axes, variables, show_errors=show_errors
        )

    def _apply_figure_omni(self, figure, redraw: bool = True) -> list[Any]:
        config = getattr(figure, "_exploremag_omni_config", None) or {}
        previous = self._explicit_solar_parameters
        self._explicit_solar_parameters = bool(
            config.get("explicit_solar_parameters", False)
        )
        try:
            axes = super()._apply_figure_omni(figure, redraw=redraw)
        finally:
            self._explicit_solar_parameters = previous
        variables = getattr(figure, "_exploremag_tick_variables", None)
        if variables is not None:
            self._apply_tick_intervals(
                figure, self._time_series_axes(figure), variables
            )
        self._align_utc_date_axes(figure)
        self._apply_manual_solar_limits(figure)
        return axes

    def _new_figure_window(
        self, title, figure, default_filename, *args, **kwargs
    ) -> None:
        base_axes = list(
            kwargs.get("cursor_axes")
            or (args[1] if len(args) >= 2 else [])
            or self._time_series_axes(figure)
        )
        super()._new_figure_window(
            title, figure, default_filename, *args, **kwargs
        )
        self._align_time_series_ticks(figure)
        if self._plot_windows:
            self._install_map_window_toggle(self._plot_windows[-1], figure)
        lower_title = str(title).strip().lower()
        supported = (
            "wavelet scalogram" in lower_title
            or "pi pulsation" in lower_title
            or "pc pulsation" in lower_title
            or lower_title == "supermag indices"
        )
        if not supported or not self._plot_windows:
            return
        config = getattr(figure, "_exploremag_omni_config", None)
        if config is not None and (
            "wavelet scalogram" in lower_title
            or "pi pulsation" in lower_title
            or "pc pulsation" in lower_title
        ):
            config["explicit_solar_parameters"] = True
        window = self._plot_windows[-1]
        container = self._plot_canvas_container(window)
        self._add_tick_interval_controls(
            window, figure, base_axes, before=container
        )

    # ------------------------------------------------------------------
    # Manual station/solar stack
    # ------------------------------------------------------------------

    def _manual_selected_solar_parameters(self) -> list[str]:
        return self._variables_selected(getattr(self, "_manual_omni_vars", {}))

    def _manual_solar_rows(self) -> list[tuple[str, str, str]]:
        rows: list[tuple[str, str, str]] = []
        active = self._active_solar_data()
        for parameter in self._manual_selected_solar_parameters():
            data_key = "Propagation time" if parameter == "Timeshift" else parameter
            sources: list[str] = []
            for source, data in active:
                if data_key not in data:
                    continue
                sources.append(self.SOURCE_STYLES[source]["short"])
            rows.append(
                (
                    "/".join(sources),
                    self.SOLAR_PARAMETER_LABELS[parameter],
                    parameter,
                )
            )
        return rows

    def _configure_manual_tree_columns(self, tree) -> None:
        columns = (
            "station", "parameter", "latitude", "longitude",
            "points", "ymin", "ymax",
        )
        tree.configure(columns=columns)
        headings = {
            "station": "Station",
            "parameter": "Parameter",
            "latitude": "Latitude",
            "longitude": "Longitude",
            "points": "Points",
            "ymin": "ymin",
            "ymax": "ymax",
        }
        widths = {
            "station": 90, "parameter": 105, "latitude": 85,
            "longitude": 90, "points": 60, "ymin": 85, "ymax": 85,
        }
        for name in columns:
            tree.heading(name, text=headings[name])
            tree.column(
                name,
                width=widths[name],
                anchor="center" if name not in {"latitude", "longitude"} else "e",
                stretch=name in {"ymin", "ymax"},
            )

    def _refresh_manual_stack_tree(self) -> None:
        tree = getattr(self, "manual_stack_tree", None)
        if tree is None or not tree.winfo_exists():
            return
        self._configure_manual_tree_columns(tree)
        previous_selection = set(tree.selection())
        for item in tree.get_children():
            tree.delete(item)

        for panel_index, panel in enumerate(self.manual_stack_panels):
            glat = float(panel.get("glat", np.nan))
            glon = float(viewer.normalize_longitude(panel.get("glon", np.nan)))
            selected_points = panel.get("selected_points", [])
            point_count = (
                len(selected_points) if isinstance(selected_points, list) else 0
            )
            values = (
                str(panel.get("station", "")),
                "",
                f"{glat:.2f}°" if np.isfinite(glat) else "",
                f"{glon:.2f}°" if np.isfinite(glon) else "",
                point_count,
                "" if panel.get("ymin") is None else str(panel.get("ymin")),
                "" if panel.get("ymax") is None else str(panel.get("ymax")),
            )
            item_id = f"panel_{panel_index}"
            tree.insert("", viewer.tk.END, iid=item_id, values=values)
            if item_id in previous_selection:
                tree.selection_add(item_id)

        for row_index, (source, label, parameter) in enumerate(
            self._manual_solar_rows()
        ):
            limits = self._manual_solar_limits.setdefault(
                parameter, {"ymin": None, "ymax": None}
            )
            item_id = f"solar_{row_index}"
            tree.insert(
                "",
                viewer.tk.END,
                iid=item_id,
                values=(
                    source, label, "", "", 0,
                    "" if limits["ymin"] is None else str(limits["ymin"]),
                    "" if limits["ymax"] is None else str(limits["ymax"]),
                ),
                tags=(f"solar_parameter:{parameter}",),
            )
            if item_id in previous_selection:
                tree.selection_add(item_id)

    def _solar_parameter_for_tree_item(self, item_id: str) -> Optional[str]:
        tree = self.manual_stack_tree
        if tree is None or not item_id.startswith("solar_"):
            return None
        for tag in tree.item(item_id, "tags"):
            prefix = "solar_parameter:"
            if str(tag).startswith(prefix):
                return str(tag)[len(prefix):]
        return None

    def _edit_manual_y_axis_cell(self, event) -> None:
        tree = self.manual_stack_tree
        if tree is None:
            return
        item_id = tree.identify_row(event.y)
        column_id = tree.identify_column(event.x)
        field = {"#6": "ymin", "#7": "ymax"}.get(column_id)
        if not item_id or field is None:
            return
        parameter = self._solar_parameter_for_tree_item(item_id)
        if parameter is None:
            try:
                panel_index = int(item_id.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                return
            if not item_id.startswith("panel_") or not (
                0 <= panel_index < len(self.manual_stack_panels)
            ):
                return
            target = self.manual_stack_panels[panel_index]
        else:
            target = self._manual_solar_limits.setdefault(
                parameter, {"ymin": None, "ymax": None}
            )
        bbox = tree.bbox(item_id, column_id)
        if not bbox:
            return
        x_value, y_value, width, height = bbox
        editor = viewer.ttk.Entry(tree)
        current = target.get(field)
        editor.insert(0, "" if current is None else str(current))
        editor.select_range(0, viewer.tk.END)
        editor.place(x=x_value, y=y_value, width=width, height=height)
        editor.focus_set()

        def commit(_event=None) -> None:
            if not editor.winfo_exists():
                return
            target[field] = editor.get().strip() or None
            editor.destroy()
            self._refresh_manual_stack_tree()

        editor.bind("<Return>", commit)
        editor.bind("<FocusOut>", commit)
        editor.bind("<Escape>", lambda _event: editor.destroy())

    @staticmethod
    def _validated_axis_limits(
        label: str, target: dict[str, Any]
    ) -> tuple[Optional[float], Optional[float]]:
        ymin, ymax = target.get("ymin"), target.get("ymax")
        if ymin in (None, "") and ymax in (None, ""):
            return None, None
        if ymin in (None, "") or ymax in (None, ""):
            raise ValueError(
                f"Enter both ymin and ymax for {label}, or leave both blank."
            )
        try:
            low, high = float(ymin), float(ymax)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"The ymin and ymax values for {label} must be numbers.") from exc
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            raise ValueError(
                f"For {label}, ymax must be a finite number greater than ymin."
            )
        return low, high

    def apply_manual_y_axes(self) -> None:
        try:
            for panel in self.manual_stack_panels:
                low, high = self._validated_axis_limits(
                    str(panel.get("station", "station")), panel
                )
                panel["ymin"], panel["ymax"] = low, high
            for parameter, limits in self._manual_solar_limits.items():
                low, high = self._validated_axis_limits(
                    self.SOLAR_PARAMETER_LABELS.get(parameter, parameter), limits
                )
                limits["ymin"], limits["ymax"] = low, high
        except ValueError as exc:
            viewer.messagebox.showerror("Manual y-axis", str(exc))
            return
        self._refresh_manual_stack_tree()
        self._rebuild_manual_stackplot()

    def remove_selected_manual_stack_panels(self) -> None:
        tree = self.manual_stack_tree
        if tree is None or not tree.winfo_exists():
            return
        selected = [
            item_id for item_id in tree.selection()
            if str(item_id).startswith("panel_")
        ]
        if not selected:
            viewer.messagebox.showinfo(
                "Manual stack",
                "Select one or more station subplots. Solar rows are removed "
                "by clearing their subplot checkboxes.",
            )
            return
        indices = []
        for item_id in selected:
            try:
                indices.append(int(str(item_id).rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                pass
        for panel_index in sorted(set(indices), reverse=True):
            if 0 <= panel_index < len(self.manual_stack_panels):
                del self.manual_stack_panels[panel_index]
        self._manual_last_clicked_panel_index = None
        self._update_manual_stack_status()
        self._refresh_manual_stack_tree()
        self._refresh_manual_point_selection_window()
        self._rebuild_manual_stackplot()

    def _set_manual_stack_mode(self, mode: str) -> None:
        self.manual_stack_view_mode_var.set(mode)
        self.manual_stack_view_button_var.set(
            "Show components" if mode == "dbh" else "Show dBh"
        )
        self._rebuild_manual_stackplot()
        self._refresh_manual_point_selection_window()

    def toggle_manual_stack_view(self) -> None:
        current = self.manual_stack_view_mode_var.get().strip().lower()
        self._set_manual_stack_mode("components" if current == "dbh" else "dbh")

    def show_manual_stackplot(self) -> None:
        existed = bool(
            self.manual_stack_window is not None
            and self.manual_stack_window.winfo_exists()
        )
        super().show_manual_stackplot()
        window = self.manual_stack_window
        if window is None:
            return
        self._rename_solar_wind_widgets(window)
        for child in window.winfo_children():
            try:
                if str(child.cget("text")) == "Stations in the manual stack":
                    child.configure(text="Subplots")
            except Exception:
                pass
        if existed:
            return

        interaction = self._find_label_frame(window, "Manual-stack plot controls")
        if interaction is not None:
            view_button = None
            for child in interaction.winfo_children():
                try:
                    if str(child.cget("textvariable")) == str(
                        self.manual_stack_view_button_var
                    ):
                        view_button = child
                        break
                except Exception:
                    pass
            dbdt_button = viewer.ttk.Button(
                interaction,
                text="dB/dt",
                command=lambda: self._set_manual_stack_mode("dbdt"),
            )
            options = {"side": viewer.tk.LEFT, "padx": (4, 4)}
            if view_button is not None:
                options["after"] = view_button
            dbdt_button.pack(**options)
            viewer.ttk.Button(
                interaction,
                text="dBh/dt",
                command=lambda: self._set_manual_stack_mode("dbhdt"),
            ).pack(side=viewer.tk.LEFT, padx=(4, 4), after=dbdt_button)

        tick_frame = viewer.ttk.LabelFrame(
            window, text="X-axis tick intervals", padding=(6, 3)
        )
        before = None
        for child in window.winfo_children():
            try:
                if str(child.cget("text")) == "Subplots":
                    before = child
                    break
            except Exception:
                pass
        options = {"fill": viewer.tk.X, "padx": 5, "pady": (0, 5)}
        if before is not None:
            options["before"] = before
        tick_frame.pack(**options)
        variables = (self.manual_major_tick_var, self.manual_minor_tick_var)
        self._populate_tick_controls(
            tick_frame,
            variables,
            lambda: self._apply_manual_tick_intervals(show_errors=True),
        )
        self._refresh_manual_stack_tree()
        self._rebuild_manual_stackplot()

    def _apply_manual_tick_intervals(self, *, show_errors: bool) -> None:
        if self.manual_stack_figure is None:
            return
        self._apply_tick_intervals(
            self.manual_stack_figure,
            self._time_series_axes(self.manual_stack_figure)
            or list(self._manual_stack_axes),
            (self.manual_major_tick_var, self.manual_minor_tick_var),
            show_errors=show_errors,
        )

    def _transform_manual_derivative_v18(self, mode: str) -> None:
        if self.data is None or self.manual_stack_figure is None:
            return
        scale, units = viewer.derivative_display(self.data)
        all_values: list[np.ndarray] = []
        dbh_derivative = mode == "dbhdt"
        legend_handles: dict[str, Line2D] = {}
        for panel_index, (axis, plot_data, panel) in enumerate(
            zip(
                self._manual_stack_axes,
                self._manual_stack_plot_data,
                self.manual_stack_panels,
            )
        ):
            values = np.asarray(plot_data.get("values", []), dtype=float)
            times = np.asarray(plot_data.get("plot_times", []), dtype=object)
            if values.ndim != 2:
                continue
            global_indices = np.asarray(
                plot_data.get("global_indices", []), dtype=int
            )
            station_index = int(panel.get("station_index", -1))
            if (
                not dbh_derivative
                and 0 <= station_index < len(self.data.station_codes)
                and len(global_indices) == len(times)
            ):
                values = viewer.mask_bad_magnetometer_values(
                    np.asarray(
                        self.data.nez[station_index, global_indices, :],
                        dtype=float,
                    )
                )
            derivatives = np.full_like(values, np.nan, dtype=float)
            for column in range(values.shape[1]):
                derivatives[:, column] = viewer.finite_time_derivative(
                    values[:, column], times, scale
                )
            labels = ["dBh/dt"] if dbh_derivative else [
                "dBn/dt", "dBe/dt", "dBz/dt"
            ]
            base_trace_labels = (
                {"dBh (horizontal)", "dBh"}
                if dbh_derivative
                else {
                    "dBn (North)",
                    "dBe (East)",
                    "dBz (Vertical)",
                    "dBx (geographic north)",
                    "dBy (geographic east)",
                    "dBz (vertical)",
                    "dBn",
                    "dBe",
                    "dBz",
                }
            )
            trace_lines = [
                line for line in axis.get_lines()
                if str(line.get_label()) in base_trace_labels
            ]
            enabled_columns = (
                [0]
                if dbh_derivative
                else [
                    index
                    for index, variable in enumerate(self.manual_component_vars)
                    if bool(variable.get())
                ]
            )
            for line, column in zip(trace_lines, enabled_columns):
                line.set_ydata(derivatives[:, column])
                line.set_label(labels[column])
                label = labels[column]
                if label not in legend_handles:
                    legend_handles[label] = Line2D(
                        [],
                        [],
                        color=line.get_color(),
                        linestyle=line.get_linestyle(),
                        linewidth=line.get_linewidth(),
                        alpha=line.get_alpha(),
                        label=label,
                    )
            plot_data["values"] = derivatives
            plot_data["component_symbols"] = tuple(labels)
            plot_data["view_mode"] = mode
            finite = derivatives[np.isfinite(derivatives)]
            if finite.size:
                all_values.append(finite)
            station = str(panel.get("station", ""))
            glat = float(panel.get("glat", np.nan))
            glon = float(viewer.normalize_longitude(panel.get("glon", np.nan)))
            lat_text = f"{glat:.2f}°" if np.isfinite(glat) else "n/a"
            lon_text = f"{glon:.2f}°" if np.isfinite(glon) else "n/a"
            quantity = "dBh/dt" if dbh_derivative else "dB/dt"
            axis.set_ylabel(
                f"{station}, {quantity} ({units})\n{lat_text} N, {lon_text} E",
                fontsize=8,
            )
            current_legend = axis.get_legend()
            if current_legend is not None:
                current_legend.remove()
            axis.relim()
            axis.autoscale_view(scalex=False, scaley=True)

        if self.manual_equal_y_scale and all_values:
            combined = np.concatenate(all_values)
            low, high = float(np.nanmin(combined)), float(np.nanmax(combined))
            padding = max((high - low) * 0.05, 1.0e-9)
            for axis in self._manual_stack_axes:
                axis.set_ylim(low - padding, high + padding)
        for axis, panel in zip(self._manual_stack_axes, self.manual_stack_panels):
            low, high = panel.get("ymin"), panel.get("ymax")
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                if np.isfinite(low) and np.isfinite(high) and high > low:
                    axis.set_ylim(float(low), float(high))
                    axis._exploremag_fixed_y_limits = True

        figure = self.manual_stack_figure
        for legend in list(figure.legends):
            legend.remove()
        ordered_labels = (
            ["dBh/dt"]
            if dbh_derivative
            else ["dBn/dt", "dBe/dt", "dBz/dt"]
        )
        handles = [
            legend_handles[label]
            for label in ordered_labels
            if label in legend_handles
        ]
        if handles:
            figure.legend(
                handles=handles,
                labels=[handle.get_label() for handle in handles],
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=len(handles),
                frameon=False,
            )

    def _apply_manual_solar_limits(self, figure) -> None:
        if (
            figure is None
            or figure is not getattr(self, "manual_stack_figure", None)
        ):
            return
        for axis in figure.axes:
            parameter = getattr(axis, "_exploremag_solar_parameter", None)
            limits = self._manual_solar_limits.get(str(parameter))
            if not limits or axis.yaxis.get_label_position() != "left":
                continue
            low, high = limits.get("ymin"), limits.get("ymax")
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                if np.isfinite(low) and np.isfinite(high) and high > low:
                    axis.set_ylim(float(low), float(high))
                    axis._exploremag_fixed_y_limits = True

    def _rebuild_manual_stackplot(self) -> None:
        requested_mode = self.manual_stack_view_mode_var.get().strip().lower()
        derivative_mode = requested_mode in {"dbdt", "dbhdt"}
        if derivative_mode:
            self.manual_stack_view_mode_var.set(
                "dbh" if requested_mode == "dbhdt" else "components"
            )
        try:
            super()._rebuild_manual_stackplot()
        finally:
            if derivative_mode:
                self.manual_stack_view_mode_var.set(requested_mode)
        if derivative_mode:
            self._transform_manual_derivative(requested_mode)
        self._apply_manual_solar_limits(self.manual_stack_figure)
        self._apply_manual_tick_intervals(show_errors=False)
        self._align_time_series_ticks(self.manual_stack_figure)
        if self.manual_stack_canvas is not None:
            self.manual_stack_canvas.draw_idle()

    def save_manual_stackplot(self) -> None:
        if self.manual_stack_figure is None:
            viewer.messagebox.showinfo(
                "Save manual stack", "There is no manual stack to save."
            )
            return
        mode = self.manual_stack_view_mode_var.get().strip().lower()
        token = {
            "dbh": "dBh",
            "dbdt": f"{self.plot_coordinate_var.get().strip().upper()}_dB_dt",
            "dbhdt": "dBh_dt",
        }.get(mode, self.plot_coordinate_var.get().strip().upper())
        self.save_figure_png(
            self.manual_stack_figure,
            self._plot_filename(f"{token}_manual_station_stack"),
        )

    # ------------------------------------------------------------------
    # Automatic stacked-component windows and clean PNG export
    # ------------------------------------------------------------------

    def _add_latest_stack_tick_controls(self, start_index: int) -> None:
        for record in self._automatic_stack_plots[start_index:]:
            window = record.get("window")
            axis = record.get("axis")
            canvas = record.get("canvas")
            if window is None or axis is None or canvas is None:
                continue
            children = window.winfo_children()
            before = children[1] if len(children) > 1 else None
            self._add_tick_interval_controls(
                window, canvas.figure, [axis], before=before
            )

            def hide_hover_annotations(_event, figure=canvas.figure) -> None:
                changed = False
                for annotation in self._hover_annotations(figure):
                    if annotation.get_visible():
                        annotation.set_visible(False)
                        changed = True
                if changed:
                    figure.canvas.draw_idle()

            # This also covers PNGs saved from Matplotlib's toolbar: moving
            # from the plot to either Save control clears the hover readout.
            record["leave_cid"] = canvas.mpl_connect(
                "figure_leave_event", hide_hover_annotations
            )

    def _create_stack_plot_window(self, *args, **kwargs) -> None:
        start = len(self._automatic_stack_plots)
        super()._create_stack_plot_window(*args, **kwargs)
        self._add_latest_stack_tick_controls(start)
        for record in self._automatic_stack_plots[start:]:
            self._align_time_series_ticks(record["canvas"].figure)

    def _create_dbh_stack_plot_window(self, *args, **kwargs) -> None:
        start = len(self._automatic_stack_plots)
        super()._create_dbh_stack_plot_window(*args, **kwargs)
        self._add_latest_stack_tick_controls(start)
        for record in self._automatic_stack_plots[start:]:
            self._align_time_series_ticks(record["canvas"].figure)

    @staticmethod
    def _is_stacked_component_figure(figure) -> bool:
        return any(
            str(axis.get_title()).strip().lower().startswith("stacked ")
            for axis in figure.axes
        )

    @staticmethod
    def _hover_annotations(figure) -> list[Annotation]:
        annotations: list[Annotation] = []
        for artist in figure.findobj(match=Annotation):
            patch = artist.get_bbox_patch()
            if patch is None or getattr(artist, "arrow_patch", None) is None:
                continue
            red, green, blue, _alpha = patch.get_facecolor()
            if red >= 0.80 and green >= 0.80 and blue <= 0.85:
                annotations.append(artist)
        return annotations

    def save_figure_png(self, figure, default_name: str) -> None:
        hidden: list[tuple[Any, bool]] = []
        if figure is not None and self._is_stacked_component_figure(figure):
            for annotation in self._hover_annotations(figure):
                hidden.append((annotation, bool(annotation.get_visible())))
                annotation.set_visible(False)
        try:
            super().save_figure_png(figure, default_name)
        finally:
            for annotation, visible in hidden:
                annotation.set_visible(visible)
            canvas = getattr(figure, "canvas", None) if figure is not None else None
            if canvas is not None:
                canvas.draw_idle()

    # ------------------------------------------------------------------
    # MLT meridians and north-polar map projection
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_mlt(value: float) -> float:
        """Normalize an MLT hour to [0, 24)."""
        return float(value) % 24.0

    @classmethod
    def calculate_mlt_span(cls, minimum: float, maximum: float) -> float:
        """Return the positive wrapped MLT span; equal ends mean 24 h."""
        span = (cls.normalize_mlt(maximum) - cls.normalize_mlt(minimum)) % 24.0
        return 24.0 if np.isclose(span, 0.0) else float(span)

    @classmethod
    def _mlt_is_in_range(
        cls, mlt: float, mlt_range: Optional[tuple[float, float, float]]
    ) -> bool:
        if mlt_range is None:
            return True
        minimum, _maximum, span = mlt_range
        offset = (cls.normalize_mlt(mlt) - minimum) % 24.0
        return bool(offset <= span + 1.0e-9)

    def _selected_mlt_range(
        self, *, show_errors: bool = False
    ) -> Optional[tuple[float, float, float]]:
        minimum_text = self.map_mlt_min_var.get().strip()
        maximum_text = self.map_mlt_max_var.get().strip()
        if not minimum_text and not maximum_text:
            return None
        try:
            if not minimum_text or not maximum_text:
                raise ValueError(
                    "Enter both MLTmin and MLTmax, or leave both blank."
                )
            minimum_raw = float(minimum_text)
            maximum_raw = float(maximum_text)
            if not (
                np.isfinite(minimum_raw)
                and np.isfinite(maximum_raw)
                and 0.0 <= minimum_raw <= 24.0
                and 0.0 <= maximum_raw <= 24.0
            ):
                raise ValueError("MLTmin and MLTmax must be between 0 and 24.")
        except ValueError as exc:
            if show_errors:
                viewer.messagebox.showerror("Map display options", str(exc))
            return None
        minimum = self.normalize_mlt(minimum_raw)
        maximum = self.normalize_mlt(maximum_raw)
        span = self.calculate_mlt_span(minimum_raw, maximum_raw)
        return minimum, maximum, span

    def _map_display_options_changed(self, _event=None) -> None:
        """Validate shared controls and refresh the persistent station map."""
        minimum_text = self.map_mlt_min_var.get().strip()
        maximum_text = self.map_mlt_max_var.get().strip()
        selected_range = self._selected_mlt_range(
            show_errors=bool(minimum_text or maximum_text)
        )
        if (minimum_text or maximum_text) and selected_range is None:
            return
        any_meridian = any(
            bool(variable.get())
            for variable in self.map_mlt_meridian_vars.values()
        )
        self.map_display_mlt_var.set(any_meridian)
        self.map_view_button_var.set(
            "Map view: Polar"
            if self.map_polar_var.get()
            else "Map view: PlateCarree"
        )
        station_axis = getattr(self, "map_axes", None)
        if station_axis is not None and getattr(
            station_axis, "projection", None
        ) is not None:
            previous = self._map_polar_override
            self._map_polar_override = bool(self.station_map_polar_var.get())
            try:
                with self._map_reference(self._station_map_reference_time()):
                    self._decorate_map_axis(station_axis)
            finally:
                self._map_polar_override = previous
        for window in list(getattr(self, "_plot_windows", [])):
            record = getattr(window, "_exploremag_map_toggle", None)
            if record is None:
                continue
            active = (
                record["alternate_axis"]
                if record.get("alternate_axis") is not None
                else record["source_axis"]
            )
            reference = getattr(
                record["source_axis"],
                "_exploremag_reference_time",
                self._map_reference_time(),
            )
            previous = self._map_polar_override
            self._map_polar_override = bool(record["polar"])
            try:
                with self._map_reference(reference):
                    self._decorate_map_axis(active)
            finally:
                self._map_polar_override = previous

    def _global_map_view_changed(self, _event=None) -> None:
        """Apply Plot mode's projection choice to non-station map windows."""
        self._map_display_options_changed(_event)
        requested_polar = bool(self.map_polar_var.get())
        for window in list(getattr(self, "_plot_windows", [])):
            record = getattr(window, "_exploremag_map_toggle", None)
            if record is None or bool(record["polar"]) == requested_polar:
                continue
            self._set_map_axis_projection(record, requested_polar)

    _MAP_SCENE_METHODS = (
        "add_feature", "gridlines", "set_global", "set_extent", "set_aspect",
        "scatter", "plot", "quiver", "contour", "contourf", "pcolormesh",
        "text", "annotate", "add_patch", "clabel", "set_title", "set_xlabel",
        "set_ylabel", "grid", "axvline", "axhline",
    )

    def _install_map_scene_recorder(
        self, axis, requested_projection, polar: bool
    ) -> None:
        """Record geographic drawing calls so the same scene can be reprojected."""
        if getattr(axis, "_exploremag_scene", None) is not None:
            return
        axis._exploremag_scene = []
        axis._exploremag_scene_recording = True
        axis._exploremag_source_polar = bool(polar)
        axis._exploremag_regional_projection = requested_projection
        for method_name in self._MAP_SCENE_METHODS:
            original_method = getattr(axis, method_name, None)
            if original_method is None or not callable(original_method):
                continue

            def recorded(*args, _name=method_name, _method=original_method, **kwargs):
                result = _method(*args, **kwargs)
                if getattr(axis, "_exploremag_scene_recording", False):
                    axis._exploremag_scene.append((_name, args, kwargs, result))
                return result

            setattr(axis, method_name, recorded)

    @staticmethod
    def _replace_map_scene_value(value, replacements: dict[int, Any], source, target):
        replacement = replacements.get(id(value))
        if replacement is not None:
            return replacement
        if value is source.transAxes:
            return target.transAxes
        if value is source.transData:
            return target.transData
        if isinstance(value, tuple):
            return tuple(
                ExploreMagAnalyzer._replace_map_scene_value(
                    item, replacements, source, target
                )
                for item in value
            )
        if isinstance(value, list):
            return [
                ExploreMagAnalyzer._replace_map_scene_value(
                    item, replacements, source, target
                )
                for item in value
            ]
        if isinstance(value, dict):
            return {
                key: ExploreMagAnalyzer._replace_map_scene_value(
                    item, replacements, source, target
                )
                for key, item in value.items()
            }
        return value

    def _replay_map_scene(self, source, target) -> None:
        replacements: dict[int, Any] = {}

        def copy_artist_state(old, new) -> None:
            try:
                new.set_visible(old.get_visible())
            except Exception:
                pass
            try:
                new.set_offsets(old.get_offsets())
            except Exception:
                pass
            try:
                new.set_data(*old.get_data())
            except Exception:
                pass

        for method_name, args, kwargs, old_result in list(source._exploremag_scene):
            method = getattr(target, method_name, None)
            if method is None:
                continue
            replay_args = self._replace_map_scene_value(
                args, replacements, source, target
            )
            replay_kwargs = self._replace_map_scene_value(
                kwargs, replacements, source, target
            )
            try:
                new_result = method(*replay_args, **replay_kwargs)
            except Exception:
                # A failed optional label or transform must not discard the
                # station/vector/contour layers that can still be replayed.
                continue
            replacements[id(old_result)] = new_result
            copy_artist_state(old_result, new_result)
            old_items = old_result if isinstance(old_result, (list, tuple)) else ()
            new_items = new_result if isinstance(new_result, (list, tuple)) else ()
            for old_item, new_item in zip(old_items, new_items):
                replacements[id(old_item)] = new_item
                copy_artist_state(old_item, new_item)
            for attribute in (
                "top_labels", "bottom_labels", "left_labels", "right_labels"
            ):
                if hasattr(old_result, attribute) and hasattr(new_result, attribute):
                    setattr(new_result, attribute, getattr(old_result, attribute))

    def _set_map_axis_projection(self, record: dict[str, Any], polar: bool) -> None:
        source = record["source_axis"]
        figure = source.figure
        alternate = record.get("alternate_axis")
        if alternate is not None:
            try:
                alternate.remove()
            except Exception:
                pass
            record["alternate_axis"] = None
        if polar == bool(source._exploremag_source_polar):
            source.set_visible(True)
            active = source
        else:
            source.set_visible(False)
            reference = getattr(
                source, "_exploremag_reference_time", self._map_reference_time()
            )
            previous = self._map_polar_override
            self._map_polar_override = bool(polar)
            try:
                with self._map_reference(reference):
                    if polar:
                        projection = viewer.ccrs.NorthPolarStereo(
                            central_longitude=self._polar_central_longitude()
                        )
                    else:
                        projection = source._exploremag_regional_projection
                    active = figure.add_axes(
                        source.get_position(), projection=projection
                    )
                    active._exploremag_station_latitudes = list(
                        getattr(source, "_exploremag_station_latitudes", [])
                    )
                    self._replay_map_scene(source, active)
                    self._decorate_map_axis(active)
            finally:
                self._map_polar_override = previous
            record["alternate_axis"] = active
        record["polar"] = bool(polar)
        record["button_var"].set("Regional Map" if polar else "Polar Map")
        canvas = getattr(figure, "canvas", None)
        if canvas is not None:
            canvas.draw_idle()

    def _install_map_window_toggle(self, window, figure) -> None:
        axes = [
            axis
            for axis in figure.axes
            if getattr(axis, "_exploremag_scene", None) is not None
        ]
        if not axes or getattr(window, "_exploremag_map_toggle", None) is not None:
            return
        # Current ExploreMag map windows contain one geographic analysis axes;
        # colorbar and time-series axes are deliberately left untouched.
        source = axes[0]
        polar = bool(source._exploremag_source_polar)
        button_var = viewer.tk.StringVar(
            value="Regional Map" if polar else "Polar Map"
        )
        frames = [
            child
            for child in window.winfo_children()
            if "Frame" in str(child.winfo_class())
        ]
        button_frame = next(
            (
                frame
                for frame in frames
                if not frame.winfo_children()
                or all(
                    child.winfo_manager() in {"", "pack"}
                    for child in frame.winfo_children()
                )
            ),
            None,
        )
        if button_frame is None:
            return
        record = {
            "source_axis": source,
            "alternate_axis": None,
            "polar": polar,
            "button_var": button_var,
        }

        def toggle() -> None:
            self._set_map_axis_projection(record, not bool(record["polar"]))

        button = viewer.ttk.Button(
            button_frame, textvariable=button_var, command=toggle
        )
        button.pack(side=viewer.tk.RIGHT, padx=(0, 5))
        if not viewer.HAS_CARTOPY:
            button.configure(state=viewer.tk.DISABLED)
        record["button"] = button
        window._exploremag_map_toggle = record

    @contextmanager
    def _capture_map_axes(self, *, polar_override: Optional[bool] = None):
        """Capture geographic axes and optionally substitute NorthPolarStereo."""
        if self._map_capture_depth:
            self._map_capture_depth += 1
            try:
                yield self._captured_map_axes
            finally:
                self._map_capture_depth -= 1
            return

        self._map_capture_depth = 1
        self._captured_map_axes = []
        previous_polar_override = self._map_polar_override
        if polar_override is not None:
            self._map_polar_override = bool(polar_override)
        original = MatplotlibFigure.add_subplot
        polar_requested = bool(
            (
                self._map_polar_override
                if self._map_polar_override is not None
                else self.map_polar_var.get()
            )
            and viewer.HAS_CARTOPY
        )
        selected_range = self._selected_mlt_range(show_errors=False)

        def add_subplot(figure, *args, **kwargs):
            projection = kwargs.get("projection")
            requested_projection = projection
            geographic = bool(
                viewer.HAS_CARTOPY
                and projection is not None
                and isinstance(projection, viewer.ccrs.PlateCarree)
            )
            if geographic and polar_requested:
                kwargs["projection"] = viewer.ccrs.NorthPolarStereo(
                    central_longitude=self._polar_central_longitude()
                )
            elif geographic and selected_range is not None:
                minimum, _maximum, span = selected_range
                sector_center = self.normalize_mlt(minimum + span / 2.0)
                kwargs["projection"] = viewer.ccrs.PlateCarree(
                    central_longitude=self._mlt_geographic_longitude(
                        sector_center
                    )
                )
            axis = original(figure, *args, **kwargs)
            if geographic:
                self._install_map_scene_recorder(
                    axis, requested_projection, polar_requested
                )
                if polar_requested:
                    self._track_map_station_latitudes(axis)
                self._captured_map_axes.append(axis)
            return axis

        MatplotlibFigure.add_subplot = add_subplot
        try:
            yield self._captured_map_axes
        finally:
            MatplotlibFigure.add_subplot = original
            self._map_capture_depth = 0
            self._map_polar_override = previous_polar_override

    def _map_reference_time(self) -> datetime:
        if self._map_reference_time_override is not None:
            return self._map_reference_time_override
        for variable_name in (
            "pi2_start_var",
            "map_start_entry_var",
            "manual_start_entry_var",
        ):
            variable = getattr(self, variable_name, None)
            if variable is None:
                continue
            try:
                text = variable.get().strip()
                if text:
                    return self._parse_gui_datetime(text, "Map reference time")
            except Exception:
                pass
        try:
            start, end = self._plot_interval()
            return start + (end - start) / 2
        except Exception:
            return datetime.utcnow()

    def _polar_central_longitude(self) -> float:
        """Orient the projection using the geographic location of 00 MLT."""
        reference = self._map_reference_time()
        longitudes, _latitudes = self._mlt_meridian_coordinates(
            0.0, reference, self._polar_minimum_latitude()
        )
        longitude = float(longitudes[0]) if len(longitudes) else 0.0
        if self.map_mlt_orientation_var.get() == self.MLT_ORIENTATIONS[1]:
            longitude += 180.0
        return float(viewer.normalize_longitude(longitude))

    def _mlt_geographic_longitude(self, mlt: float) -> float:
        longitudes, _latitudes = self._mlt_meridian_coordinates(
            mlt,
            self._map_reference_time(),
            self._nonpolar_minimum_latitude(),
        )
        return float(longitudes[0]) if len(longitudes) else 0.0

    def _plot_reference_time(self) -> datetime:
        try:
            start, end = self._plot_interval()
            return start + (end - start) / 2
        except Exception:
            return self._reference_time_from_data()

    @staticmethod
    def _geographic_latitudes_from_plot_call(
        args: tuple[Any, ...], kwargs: dict[str, Any], *, minimum_args: int
    ) -> np.ndarray:
        """Return latitude inputs from a geographic scatter/quiver call."""
        if len(args) < minimum_args:
            return np.empty(0, dtype=float)
        transform = kwargs.get("transform")
        if not (
            viewer.HAS_CARTOPY
            and transform is not None
            and isinstance(transform, viewer.ccrs.PlateCarree)
        ):
            return np.empty(0, dtype=float)
        try:
            latitudes = np.ma.asarray(args[1], dtype=float).compressed()
        except (TypeError, ValueError):
            return np.empty(0, dtype=float)
        return latitudes[
            np.isfinite(latitudes)
            & (latitudes >= -90.0)
            & (latitudes <= 90.0)
        ]

    def _track_map_station_latitudes(self, axis) -> None:
        """Record station latitudes passed to shared map marker/vector layers.

        The inherited renderers use several different station subsets: all
        loaded stations, a requested map region, successfully processed ULF
        stations, or the current Pi2 selection.  Recording the coordinates at
        the common GeoAxes boundary keeps the polar extent tied to the data
        that each renderer actually plots without section-specific limits.
        """
        if getattr(axis, "_exploremag_tracks_station_latitudes", False):
            return
        axis._exploremag_tracks_station_latitudes = True
        axis._exploremag_station_latitudes = []

        original_scatter = axis.scatter

        def tracked_scatter(*args, **kwargs):
            # Hollow oversized circles/stars are event or emphasis overlays,
            # not station-data layers.  Their locations must not change the
            # station-derived polar boundary.
            facecolors = kwargs.get("facecolors", kwargs.get("facecolor"))
            hollow_overlay = (
                isinstance(facecolors, str)
                and facecolors.strip().lower() == "none"
            )
            latitudes = (
                np.empty(0, dtype=float)
                if hollow_overlay
                else self._geographic_latitudes_from_plot_call(
                    args, kwargs, minimum_args=2
                )
            )
            if len(latitudes):
                axis._exploremag_station_latitudes.append(latitudes)
            return original_scatter(*args, **kwargs)

        original_quiver = axis.quiver

        def tracked_quiver(*args, **kwargs):
            latitudes = self._geographic_latitudes_from_plot_call(
                args, kwargs, minimum_args=4
            )
            if len(latitudes):
                axis._exploremag_station_latitudes.append(latitudes)
            return original_quiver(*args, **kwargs)

        axis.scatter = tracked_scatter
        axis.quiver = tracked_quiver

    def _nonpolar_minimum_latitude(self) -> float:
        """Retain the existing meridian/sector bounds for normal maps."""
        if self.data is None:
            return 40.0
        selected = sorted(getattr(self, "selected_station_indices", set()))
        indices = np.asarray(
            selected if selected else np.arange(len(self.data.glat)), dtype=int
        )
        latitudes = np.asarray(self.data.glat[indices], dtype=float)
        latitudes = latitudes[np.isfinite(latitudes)]
        if not len(latitudes):
            return 40.0
        return float(np.clip(np.min(latitudes) - 5.0, 20.0, 75.0))

    def _polar_minimum_latitude(self, axis=None) -> float:
        """Return the lowest plotted station latitude with a 3° margin."""
        latitude_groups = (
            getattr(axis, "_exploremag_station_latitudes", [])
            if axis is not None
            else []
        )
        if latitude_groups:
            latitudes = np.concatenate(latitude_groups)
            latitudes = latitudes[np.isfinite(latitudes)]
            if len(latitudes):
                # Latitude extents cannot extend beyond the geographic pole.
                return float(max(-90.0, np.min(latitudes) - 3.0))
        if self.data is None:
            return 40.0
        selected = sorted(getattr(self, "selected_station_indices", set()))
        indices = np.asarray(
            selected if selected else np.arange(len(self.data.glat)), dtype=int
        )
        latitudes = np.asarray(self.data.glat[indices], dtype=float)
        latitudes = latitudes[np.isfinite(latitudes)]
        if not len(latitudes):
            return 40.0
        return float(max(-90.0, np.min(latitudes) - 3.0))

    def _mlt_meridian_coordinates(
        self,
        mlt: float,
        reference: datetime,
        minimum_latitude: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a north-hemisphere AACGM meridian in geographic coordinates."""
        # AACGM-v2 2.6.x uses IGRF-12 coefficients covering [1990, 2025).
        # Avoid its noisy native-code error path outside that supported range.
        if aacgmv2 is not None and 1990 <= reference.year < 2025:
            try:
                magnetic_longitude = float(
                    np.asarray(
                        aacgmv2.convert_mlt(
                            np.asarray([float(mlt)]), reference, m2a=True
                        ),
                        dtype=float,
                    ).reshape(-1)[0]
                )
                magnetic_latitudes = np.linspace(
                    max(40.0, minimum_latitude - 3.0), 89.0, 180
                )
                geographic_latitudes, geographic_longitudes, _radii = (
                    aacgmv2.convert_latlon_arr(
                        magnetic_latitudes,
                        np.full_like(magnetic_latitudes, magnetic_longitude),
                        np.zeros_like(magnetic_latitudes),
                        reference,
                        method_code="A2G",
                    )
                )
                geographic_latitudes = np.asarray(
                    geographic_latitudes, dtype=float
                )
                geographic_longitudes = np.asarray(
                    viewer.normalize_longitude(geographic_longitudes), dtype=float
                )
                finite = np.isfinite(geographic_latitudes) & np.isfinite(
                    geographic_longitudes
                )
                if np.count_nonzero(finite) >= 2:
                    return (
                        geographic_longitudes[finite],
                        geographic_latitudes[finite],
                    )
            except Exception:
                pass

        # Fallback: approximate local time from UT and geographic longitude.
        utc_hours = (
            reference.hour
            + reference.minute / 60.0
            + reference.second / 3600.0
        )
        longitude = float(
            viewer.normalize_longitude(15.0 * (float(mlt) - utc_hours))
        )
        return (
            np.asarray([longitude, longitude], dtype=float),
            np.asarray([minimum_latitude, 89.0], dtype=float),
        )

    def _mlt_sector_points(
        self,
        mlt_range: tuple[float, float, float],
        reference: datetime,
        minimum_latitude: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample the actual wrapped magnetic-local-time sector."""
        minimum, _maximum, span = mlt_range
        samples = np.linspace(minimum, minimum + span, 17)
        longitude_parts: list[np.ndarray] = []
        latitude_parts: list[np.ndarray] = []
        for sample in samples:
            longitudes, latitudes = self._mlt_meridian_coordinates(
                self.normalize_mlt(float(sample)), reference, minimum_latitude
            )
            longitude_parts.append(longitudes)
            latitude_parts.append(latitudes)
        return np.concatenate(longitude_parts), np.concatenate(latitude_parts)

    def _apply_mlt_limits(
        self,
        axis,
        mlt_range: Optional[tuple[float, float, float]],
        reference: datetime,
        minimum_latitude: float,
        polar: bool,
    ) -> None:
        """Apply full-polar or sector-specific projected bounds."""
        data_crs = viewer.ccrs.PlateCarree()
        if polar and (mlt_range is None or mlt_range[2] >= 12.0):
            axis.set_extent(
                [-180.0, 180.0, minimum_latitude, 90.0], crs=data_crs
            )
            theta = np.linspace(0.0, 2.0 * np.pi, 361)
            circle = np.column_stack(
                (0.5 + 0.5 * np.sin(theta), 0.5 + 0.5 * np.cos(theta))
            )
            axis.set_boundary(MatplotlibPath(circle), transform=axis.transAxes)
            axis.set_aspect("equal")
            for gridliner in getattr(axis, "_gridliners", []):
                gridliner.top_labels = False
                gridliner.bottom_labels = False
                gridliner.left_labels = False
                gridliner.right_labels = False
            return
        if mlt_range is None:
            return
        longitudes, latitudes = self._mlt_sector_points(
            mlt_range, reference, minimum_latitude
        )
        projected = axis.projection.transform_points(
            data_crs, longitudes, latitudes
        )
        finite = np.isfinite(projected[:, 0]) & np.isfinite(projected[:, 1])
        if np.count_nonzero(finite) < 2:
            return
        x_values = projected[finite, 0]
        y_values = projected[finite, 1]
        x_low, x_high = float(np.min(x_values)), float(np.max(x_values))
        y_low, y_high = float(np.min(y_values)), float(np.max(y_values))
        x_padding = max((x_high - x_low) * 0.04, 1.0e-6)
        y_padding = max((y_high - y_low) * 0.04, 1.0e-6)
        axis.set_xlim(x_low - x_padding, x_high + x_padding)
        axis.set_ylim(y_low - y_padding, y_high + y_padding)
        if polar:
            axis.set_aspect("equal")
            for gridliner in getattr(axis, "_gridliners", []):
                gridliner.top_labels = False
                gridliner.bottom_labels = False
                gridliner.left_labels = False
                gridliner.right_labels = False

    @staticmethod
    def _visible_meridian_indices(axis, longitudes, latitudes) -> np.ndarray:
        projected = axis.projection.transform_points(
            viewer.ccrs.PlateCarree(), longitudes, latitudes
        )
        x_low, x_high = sorted(axis.get_xlim())
        y_low, y_high = sorted(axis.get_ylim())
        return np.flatnonzero(
            np.isfinite(projected[:, 0])
            & np.isfinite(projected[:, 1])
            & (projected[:, 0] >= x_low)
            & (projected[:, 0] <= x_high)
            & (projected[:, 1] >= y_low)
            & (projected[:, 1] <= y_high)
        )

    def _decorate_map_axis(self, axis) -> None:
        if not viewer.HAS_CARTOPY:
            return
        polar = bool(
            self._map_polar_override
            if self._map_polar_override is not None
            else self.map_polar_var.get()
        )
        minimum_latitude = (
            self._polar_minimum_latitude(axis)
            if polar
            else self._nonpolar_minimum_latitude()
        )
        data_crs = viewer.ccrs.PlateCarree()
        reference = self._map_reference_time()
        mlt_range = self._selected_mlt_range(show_errors=False)
        self._apply_mlt_limits(
            axis, mlt_range, reference, minimum_latitude, polar
        )
        old_artists = getattr(axis, "_exploremag_mlt_artists", [])
        for artist in old_artists:
            try:
                artist.remove()
            except Exception:
                pass
        old_legend = getattr(axis, "_exploremag_mlt_legend", None)
        if old_legend is not None:
            old_legend.remove()
            axis._exploremag_mlt_legend = None
        existing_legend = axis.get_legend()
        artists = []
        legend_handles = []
        for mlt in self.MLT_VALUES:
            if not self.map_mlt_meridian_vars[mlt].get():
                continue
            if not self._mlt_is_in_range(mlt, mlt_range):
                continue
            longitudes, latitudes = self._mlt_meridian_coordinates(
                mlt, reference, minimum_latitude
            )
            visible_indices = self._visible_meridian_indices(
                axis, longitudes, latitudes
            )
            if not len(visible_indices):
                continue
            line = axis.plot(
                longitudes,
                latitudes,
                color=self.MLT_LINE_COLORS[mlt],
                linewidth=2,
                linestyle="--",
                alpha=0.82,
                transform=data_crs,
                zorder=18,
            )[0]
            legend_handles.append(Line2D(
                [0], [0], color=self.MLT_LINE_COLORS[mlt],
                linestyle="--", linewidth=2, label=f"{mlt:02d} MLT",
            ))
            if polar:
                label_index = int(
                    visible_indices[np.argmin(latitudes[visible_indices])]
                )
            else:
                label_index = int(
                    visible_indices[np.argmax(latitudes[visible_indices])]
                )
            label = axis.annotate(
                f"{mlt:02d} MLT",
                xy=(float(longitudes[label_index]), float(latitudes[label_index])),
                xycoords=data_crs._as_mpl_transform(axis),
                xytext=(0, 5 if not polar else 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=self.MLT_LINE_COLORS[mlt],
                bbox=dict(
                    facecolor="white", edgecolor="none", alpha=0.70, pad=1.0
                ),
                zorder=19,
            )
            artists.extend((line, label))
        axis._exploremag_mlt_artists = artists
        if legend_handles:
            axis._exploremag_mlt_legend = axis.legend(
                handles=legend_handles, loc="lower left", title="MLT",
                fontsize=7, title_fontsize=7, framealpha=0.8,
            )
            if existing_legend is not None:
                axis.add_artist(existing_legend)
        canvas = getattr(axis.figure, "canvas", None)
        if canvas is not None:
            canvas.draw_idle()

    def _finish_captured_maps(self, axes: list[Any]) -> None:
        seen: set[int] = set()
        for axis in axes:
            if id(axis) in seen:
                continue
            seen.add(id(axis))
            axis._exploremag_reference_time = self._map_reference_time()
            recording = getattr(axis, "_exploremag_scene_recording", None)
            if recording is not None:
                axis._exploremag_scene_recording = False
            try:
                self._decorate_map_axis(axis)
            finally:
                if recording is not None:
                    axis._exploremag_scene_recording = recording

    def _reference_time_from_data(self, index: Optional[int] = None) -> datetime:
        if self.data is None or not len(self.data.times):
            return self._map_reference_time()
        if index is None:
            index = len(self.data.times) // 2
        value = self.data.times[int(np.clip(index, 0, len(self.data.times) - 1))]
        if isinstance(value, datetime):
            return value
        try:
            return np.datetime64(value, "us").astype(datetime)
        except Exception:
            return self._map_reference_time()

    @contextmanager
    def _map_reference(self, reference: datetime):
        previous = self._map_reference_time_override
        self._map_reference_time_override = reference
        try:
            yield
        finally:
            self._map_reference_time_override = previous

    def draw_station_map(self) -> None:
        """Render the main station map with its independent time and projection."""
        reference = self._station_map_reference_time()
        with self._map_reference(reference):
            with self._capture_map_axes(
                polar_override=bool(self.station_map_polar_var.get())
            ) as axes:
                super().draw_station_map()
                self._finish_captured_maps(axes)
        scatter = getattr(self, "map_scatter", None)
        if scatter is not None:
            scatter.set_sizes(np.full(len(self.map_station_indices), 32.0))
        self._apply_station_code_visibility()

    def _create_component_map_figure(
        self,
        values_all_stations: np.ndarray,
        time_index: int,
        station_indices: np.ndarray,
        bounds: tuple[float, float, float, float],
        colorbar_label: str,
        signed_values: bool,
    ):
        """Apply shared MLT display settings to Plot maps output."""
        reference = self._reference_time_from_data(time_index)
        with self._map_reference(reference):
            with self._capture_map_axes() as axes:
                figure = super()._create_component_map_figure(
                    values_all_stations,
                    time_index,
                    station_indices,
                    bounds,
                    colorbar_label,
                    signed_values,
                )
            self._finish_captured_maps(axes)
        return figure

    def _display_component_map(self, figure, default_name: str) -> None:
        super()._display_component_map(figure, default_name)
        if self._plot_windows:
            self._install_map_window_toggle(self._plot_windows[-1], figure)

    def show_ulf_onset_contour_map(self) -> None:
        with self._map_reference(self._plot_reference_time()):
            with self._capture_map_axes() as axes:
                super().show_ulf_onset_contour_map()
            self._finish_captured_maps(axes)

    def show_total_ulf_wave_power_map(self, *args, **kwargs) -> None:
        with self._map_reference(self._plot_reference_time()):
            with self._capture_map_axes() as axes:
                super().show_total_ulf_wave_power_map(*args, **kwargs)
            self._finish_captured_maps(axes)
        if axes and self._plot_windows:
            self._install_map_window_toggle(
                self._plot_windows[-1], axes[0].figure
            )

    def open_pi2_analysis_window(self) -> None:
        with self._capture_map_axes() as axes:
            super().open_pi2_analysis_window()
        self._finish_captured_maps(axes)
        if axes and self._plot_windows:
            self._install_map_window_toggle(
                self._plot_windows[-1], axes[0].figure
            )

    def _create_ulf_scalar_contour_map(self, *args, **kwargs) -> None:
        with self._map_reference(self._plot_reference_time()):
            with self._capture_map_axes() as axes:
                result = super()._create_ulf_scalar_contour_map(*args, **kwargs)
            self._finish_captured_maps(axes)
        return result

    def _build_left_panel(self, parent) -> None:
        """Update the two existing stack-mode labels without changing layout."""
        self._build_left_panel_v18(parent)
        labels = {
            "stack_dbh": "Stacked dBh, dBh/dt and R (three windows)",
            "stack_derivative": "Stacked component dB/dt and R (four windows)",
        }

        def update(widget) -> None:
            for child in widget.winfo_children():
                try:
                    mode = str(child.cget("value"))
                except Exception:
                    mode = ""
                if mode in labels:
                    child.configure(text=labels[mode])
                update(child)

        update(parent)

    def create_selected_plots(self) -> None:
        """Append an R window to the two automatic derivative-related modes."""
        mode = self.plot_mode_var.get().strip()
        start = len(self._automatic_stack_plots)
        super().create_selected_plots()
        if mode not in {"stack_dbh", "stack_derivative"} or self.data is None:
            return
        original_records = self._automatic_stack_plots[start:]
        expected = 2 if mode == "stack_dbh" else 3
        if len(original_records) != expected:
            return
        order = self._stack_station_order()
        time_mask = self._selected_time_mask()
        offset = float(self.derivative_offset_var.get())
        self._create_r_stack_plot_window(order, offset, time_mask)
        self._link_stack_x_axes(self._automatic_stack_plots[start:])

    @staticmethod
    def _link_stack_x_axes(records: list[dict[str, object]]) -> None:
        """Keep the windows from one stack request at the same UTC range."""
        axes = [record.get("axis") for record in records]
        canvases = [record.get("canvas") for record in records]
        busy = False

        def changed(source) -> None:
            nonlocal busy
            if busy:
                return
            busy = True
            try:
                limits = source.get_xlim()
                for axis, canvas in zip(axes, canvases):
                    if axis is None or axis is source:
                        continue
                    axis.set_xlim(limits)
                    if canvas is not None:
                        canvas.draw_idle()
            finally:
                busy = False

        for axis in axes:
            if axis is not None:
                axis.callbacks.connect("xlim_changed", changed)

    def _create_r_stack_plot_window(
        self, order: np.ndarray, offset: float, time_mask: np.ndarray
    ) -> None:
        """Create the R companion with the existing stack-window controls."""
        if self.data is None:
            return
        scale, units = viewer.derivative_display(self.data)
        plot_times = self.data.times[time_mask]
        window = viewer.tk.Toplevel(self.root)
        window.title("Stacked R")
        window.geometry("1250x760")
        window.minsize(850, 520)
        self._plot_windows.append(window)
        top = viewer.ttk.Frame(window, padding=4)
        top.pack(fill=viewer.tk.X)
        range_text = (
            f"; {plot_times[0]:%Y-%m-%d %H:%M:%S} to "
            f"{plot_times[-1]:%Y-%m-%d %H:%M:%S} UTC"
        ) if len(plot_times) else ""
        viewer.ttk.Label(
            top,
            text=f"R — {len(order)} stations; offset={offset:g} {units}{range_text}",
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side=viewer.tk.LEFT)
        figure = Figure(figsize=(13, 7), dpi=100)
        axis = figure.add_subplot(111)
        frame = viewer.ttk.Frame(window)
        frame.pack(fill=viewer.tk.BOTH, expand=True)
        cmap = mpl.colormaps["tab20"]
        lines = []
        for stack_index, station_index in enumerate(order):
            full_rate = horizontal_vector_rate(
                self.data.nez[station_index], self.data.times, scale,
                self.data.cadence_seconds,
            )
            y = full_rate[time_mask].copy()
            if offset != 0.0 and np.any(np.isfinite(y)):
                y = y - np.nanmedian(y) + stack_index * offset
            color = cmap((stack_index % 20) / 19 if len(order) > 1 else 0.0)
            line = axis.plot(
                plot_times, y, linewidth=0.8, alpha=0.86, color=color,
                label=str(self.data.station_codes[station_index]), zorder=2,
            )[0]
            line._station_code = self.data.station_codes[station_index]
            line._station_lat = self.data.glat[station_index]
            line._station_lon = viewer.normalize_longitude(
                self.data.glon[station_index]
            )
            line._station_sample_values = full_rate[time_mask].copy()
            line._station_quantity = "R"
            lines.append(line)
            finite_y = np.flatnonzero(np.isfinite(y))
            if finite_y.size:
                axis.text(
                    1.003, y[finite_y[-1]], line._station_code,
                    transform=axis.get_yaxis_transform(), color=color,
                    fontsize=7, va="center", ha="left", clip_on=False,
                )
        axis.set_title(
            f"Stacked R ({self.stack_sort_var.get().lower()}; active time range)"
        )
        axis.set_xlabel("Time (UTC)")
        axis.set_ylabel(f"R ({units})")
        axis.grid(True, alpha=0.28)
        locator = mdates.AutoDateLocator()
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        figure.subplots_adjust(left=0.08, right=0.91, top=0.86, bottom=0.13)
        onset_artists = self._draw_selected_substorm_lines(
            axis, show_numbers=True, line_color="black",
            line_alpha=0.85, line_zorder=0.25,
        )
        canvas = FigureCanvasTkAgg(figure, master=frame)
        viewer.attach_stack_station_hover(lines, units)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=viewer.tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(fill=viewer.tk.X)
        record = {
            "window": window, "axis": axis, "canvas": canvas,
            "onset_artists": onset_artists,
        }
        self._automatic_stack_plots.append(record)
        viewer.ttk.Button(
            top, text="Save PNG…",
            command=lambda: self.save_figure_png(figure, self._plot_filename("R")),
        ).pack(side=viewer.tk.RIGHT)
        viewer.ttk.Button(
            top, textvariable=self.substorm_toggle_button_var,
            command=lambda: self.toggle_substorm_marking("main"),
        ).pack(side=viewer.tk.RIGHT, padx=(0, 5))

        def close_window() -> None:
            if window in self._plot_windows:
                self._plot_windows.remove(window)
            if record in self._automatic_stack_plots:
                self._automatic_stack_plots.remove(record)
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_window)
        self._add_latest_stack_tick_controls(len(self._automatic_stack_plots) - 1)
        self._align_time_series_ticks(figure)

    def _transform_manual_derivative(self, mode: str) -> None:
        self._transform_manual_derivative_v18(mode)
        if mode != "dbhdt" or self.data is None:
            return
        scale, units = viewer.derivative_display(self.data)
        all_values = []
        original_line = None
        for axis, plot_data, panel in zip(
            self._manual_stack_axes, self._manual_stack_plot_data,
            self.manual_stack_panels,
        ):
            station_index = int(panel.get("station_index", -1))
            indices = np.asarray(plot_data.get("global_indices", []), dtype=int)
            times = np.asarray(plot_data.get("plot_times", []), dtype=object)
            if not (0 <= station_index < len(self.data.station_codes)):
                continue
            if not len(indices) or len(indices) != len(times):
                continue
            rate = horizontal_vector_rate(
                self.data.nez[station_index], self.data.times, scale,
                self.data.cadence_seconds,
            )[indices]
            axis.plot(
                times, rate, color="tab:pink", linewidth=1.1,
                alpha=0.95, label="R", zorder=3,
            )
            plot_data["r_values"] = rate
            original_line = original_line or next(
                (line for line in axis.get_lines()
                 if line.get_label() == "dBh/dt"), None
            )
            original = np.asarray(plot_data.get("values", []), dtype=float)
            if original.ndim == 2 and original.shape[1] >= 1:
                plot_data["values"] = np.column_stack((original[:, 0], rate))
                plot_data["component_symbols"] = ("dBh/dt", "R")
                plot_data["view_mode"] = "dbhdt"
            finite = np.concatenate((original[np.isfinite(original)], rate[np.isfinite(rate)]))
            if finite.size:
                all_values.append(finite)
            station = str(panel.get("station", ""))
            lat = float(panel.get("glat", np.nan))
            lon = float(viewer.normalize_longitude(panel.get("glon", np.nan)))
            axis.set_ylabel(
                f"{station}, dBh/dt and R ({units})\n{lat:.2f}° N, {lon:.2f}° E",
                fontsize=8,
            )
            axis.relim()
            axis.autoscale_view(scalex=False, scaley=True)
        if self.manual_equal_y_scale and all_values:
            finite = np.concatenate(all_values)
            low, high = float(np.min(finite)), float(np.max(finite))
            padding = max((high - low) * 0.05, 1.0e-9)
            for axis in self._manual_stack_axes:
                axis.set_ylim(low - padding, high + padding)
        for axis, panel in zip(self._manual_stack_axes, self.manual_stack_panels):
            low, high = panel.get("ymin"), panel.get("ymax")
            if isinstance(low, (int, float)) and isinstance(high, (int, float)):
                if np.isfinite(low) and np.isfinite(high) and high > low:
                    axis.set_ylim(float(low), float(high))
        figure = self.manual_stack_figure
        if figure is not None:
            for legend in list(figure.legends):
                legend.remove()
            if original_line is not None:
                figure.legend(
                    handles=[
                        Line2D([], [], color=original_line.get_color(),
                               linestyle=original_line.get_linestyle(),
                               linewidth=original_line.get_linewidth(),
                               label="dBh/dt"),
                        Line2D([], [], color="tab:pink", linewidth=1.1, label="R"),
                    ],
                    loc="upper center", bbox_to_anchor=(0.5, 0.995),
                    ncol=2, frameon=False,
                )
        for panel_index in range(len(self._manual_stack_plot_data)):
            self._refresh_manual_selected_point_artists(panel_index)

    @staticmethod
    def _manual_point_view_mode(point: dict[str, object]) -> str:
        mode = str(point.get("view_mode", "components")).strip().lower()
        return "dbhdt" if mode == "dbhdt" else (
            "dbh" if mode == "dbh" else "components"
        )

    def _on_manual_stack_click(self, event) -> None:
        if self.manual_stack_view_mode_var.get().strip().lower() != "dbhdt":
            super()._on_manual_stack_click(event)
            return
        if not self.manual_point_selection_var.get() or event.button != 1:
            return
        panel_index = getattr(event.inaxes, "_manual_panel_index", None)
        if panel_index is None:
            return
        panel_index = int(panel_index)
        self._manual_last_clicked_panel_index = panel_index
        self._select_manual_panel_in_tree(panel_index)
        nearest = self._nearest_manual_data_point(event, panel_index)
        if nearest is None:
            return
        time_index, component_index = nearest
        panel = self.manual_stack_panels[panel_index]
        points = panel.get("selected_points", [])
        if not isinstance(points, list):
            points = []
        matching = next(
            (index for index, point in enumerate(points)
             if isinstance(point, dict)
             and self._manual_point_view_mode(point) == "dbhdt"
             and int(point.get("time_index", -1)) == time_index
             and int(point.get("component_index", -1)) == component_index),
            None,
        )
        if matching is None:
            color_index = max(int(panel.get("next_point_color_index", 0)), 0)
            points.append({
                "time_index": int(time_index),
                "component_index": int(component_index),
                "view_mode": "dbhdt",
                "color_index": color_index,
                "color": self._manual_point_color(color_index),
            })
            panel["next_point_color_index"] = color_index + 1
        else:
            del points[matching]
        panel["selected_points"] = points
        self._refresh_manual_selected_point_artists(panel_index)
        self._refresh_manual_stack_tree()
        self._refresh_manual_point_selection_window()
        if self.manual_stack_canvas is not None:
            self.manual_stack_canvas.draw_idle()

    def _refresh_manual_selected_point_artists(self, panel_index: int) -> None:
        if not (0 <= panel_index < len(self._manual_stack_plot_data)):
            return super()._refresh_manual_selected_point_artists(panel_index)
        plot_data = self._manual_stack_plot_data[panel_index]
        if plot_data.get("view_mode") != "dbhdt":
            return super()._refresh_manual_selected_point_artists(panel_index)
        for artist in self._manual_point_artists.get(panel_index, []):
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        self._manual_point_artists[panel_index] = []
        axis = plot_data.get("axis")
        indices = np.asarray(plot_data.get("global_indices", []), dtype=int)
        times = np.asarray(plot_data.get("plot_times", []), dtype=object)
        values = np.asarray(plot_data.get("values", []), dtype=float)
        if axis is None or values.ndim != 2:
            return
        lookup = {int(value): i for i, value in enumerate(indices)}
        panel = self.manual_stack_panels[panel_index]
        self._ensure_manual_point_colors(panel)
        for point in self._sorted_manual_points(panel):
            if self._manual_point_view_mode(point) != "dbhdt":
                continue
            row = lookup.get(int(point.get("time_index", -1)))
            column = int(point.get("component_index", -1))
            if row is None or not (0 <= column < values.shape[1]):
                continue
            value = float(values[row, column])
            if not np.isfinite(value):
                continue
            marker = axis.plot(
                [times[row]], [value], marker="o", markersize=7,
                markerfacecolor=str(point.get("color", "#000000")),
                markeredgecolor="black", markeredgewidth=0.9,
                linestyle="None", zorder=9,
            )[0]
            self._manual_point_artists[panel_index].append(marker)

    def _manual_point_display_record(
        self, panel, point, coordinate_data, component_long_labels
    ):
        if self._manual_point_view_mode(point) != "dbhdt":
            return super()._manual_point_display_record(
                panel, point, coordinate_data, component_long_labels
            )
        panel_index = next(
            (index for index, candidate in enumerate(self.manual_stack_panels)
             if candidate is panel), None
        )
        if panel_index is None or panel_index >= len(self._manual_stack_plot_data):
            return None
        plot_data = self._manual_stack_plot_data[panel_index]
        indices = np.asarray(plot_data.get("global_indices", []), dtype=int)
        values = np.asarray(plot_data.get("values", []), dtype=float)
        column = int(point.get("component_index", -1))
        time_index = int(point.get("time_index", -1))
        station_index = int(panel.get("station_index", -1))
        if not (0 <= column <= 1 and 0 <= time_index < len(self.data.times)
                and 0 <= station_index < len(self.data.station_codes)):
            return None
        rows = np.flatnonzero(indices == time_index)
        if (plot_data.get("view_mode") == "dbhdt" and rows.size
                and values.ndim == 2 and column < values.shape[1]):
            value = float(values[rows[0], column])
        else:
            scale, _units = viewer.derivative_display(self.data)
            if column == 0:
                dbh = (self.data.dbh[station_index] if self.data.dbh is not None
                       else viewer.calculate_dbh(self.data.nez[station_index]))
                value = float(viewer.finite_time_derivative(
                    dbh, self.data.times, scale
                )[time_index])
            else:
                value = float(horizontal_vector_rate(
                    self.data.nez[station_index], self.data.times, scale,
                    self.data.cadence_seconds,
                )[time_index])
        if not np.isfinite(value):
            return None
        time_value = self.data.times[int(point["time_index"])]
        _scale, units = viewer.derivative_display(self.data)
        label = "dBh/dt" if column == 0 else "R"
        return (
            str(point.get("color", "#000000")),
            f"{label}, {time_value:%Y-%m-%d %H:%M:%S} UTC, {value:.3f} {units}",
        )


def main(argv: Optional[list[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "--gmag-worker":
        _install_gmag_runtime_compatibility()
        gmag_downloader.load_station_catalogue = _load_gmag_station_catalogue_compat
        gmag_downloader.STRICT_SPIKE_DURATION = True
        if os.environ.get("EXPLOREMAG_COMBINED_GMAG") == "1":
            from gmag.arrays import themis
            themis.wget.download = _bounded_themis_download
            print("[Combined] Bounded THEMIS file requests enabled (30 s read, 180 s file)", flush=True)
        return gmag_downloader.main(argv[1:])
    args = viewer.parse_arguments(argv)
    app = ExploreMagAnalyzer(initial_file=args.data_file)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
