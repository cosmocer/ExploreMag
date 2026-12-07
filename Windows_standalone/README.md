# Building ExploreMag for Windows

Use **64-bit x64 CPython 3.11 on Windows 10/11**. No C/C++ compiler,
Visual Studio Build Tools, Conda, or separately installed scientific libraries
are needed. Python is required only on the build computer. Recipients run the
unzipped application without installing Python or Python dependencies.

Build from the complete repository checkout. Keep `ExploreMag.py`,
`mag_viewer.py`, `mag_analyzer.py`, `gmag_download_and_clean.py`, the station catalogue, and
`Windows_standalone` together. The existing PyInstaller spec, launcher,
vendored GMAG, and `dist/ExploreMag/_internal` layout are retained.

## Build

1. Install [Python 3.11.9 for Windows x64](https://www.python.org/downloads/release/python-3119/)
   (`python-3.11.9-amd64.exe`). Include the Python launcher and Tcl/Tk support;
   enable the long-path option when offered. Use the same Python patch release
   when reproducing a release. ARM64 and 32-bit Python are unsupported.
2. Download/extract the complete repository, including `Windows_standalone/wheels`.
3. Open PowerShell in `Windows_standalone` and run:

   ```powershell
   py -3.11 --version
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   Unblock-File .\build.ps1
   .\build.ps1
   ```

For a clean rebuild, rename any existing `.venv` directory first. The script
creates `.venv`, checks the interpreter, installs the pinned, hash-verified
requirements, runs `pip check` and a native AACGM conversion, prepares offline
map data, and invokes the PyInstaller spec. Before dependency installation it
also checks and stages the local application sources. It then runs the packaged
`--self-test`, `--gmag-worker --help`, and GUI `--help` checks before creating
`dist\ExploreMag-Windows.zip`. Activation of the virtual environment is optional.
Do not run an unpinned `pip install --upgrade` before building.

To inspect dependency installation separately, use Command Prompt from this
same directory:

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.venv\Scripts\python.exe -m pip check
```

The requirements file enables `--only-binary=:all:`, `--require-hashes`, and the
local `wheels` directory. All direct and transitive dependencies, including pip,
setuptools, PyInstaller, its hooks, and Windows-only dependencies, have exact
versions and wheel hashes. Other wheels come from PyPI. Missing/incompatible
wheels cause an error instead of a source compilation attempt. Internet access
is needed for those downloads and initial Cartopy map preparation.

## Run and validate the standalone package

Extract the **whole** ZIP and run `ExploreMag\ExploreMag.exe`. Keep its
`_internal` folder intact: it contains the embedded Python runtime, native
libraries, coefficients, station catalogues, and offline map data. The console
shows download progress and errors. GMAG downloads use `~\.gmag\data`; an
existing `~\.gmag\gmagrc` takes precedence. Magnetometer downloads need internet;
local files can be opened offline.

Before distributing a rebuilt ZIP, test it on a clean Windows 10/11 x64 machine
or VM with no Python, compilers, or development environment installed:

```powershell
.\ExploreMag\ExploreMag.exe --self-test
.\ExploreMag\ExploreMag.exe --gmag-worker --help
.\ExploreMag\ExploreMag.exe --help
.\ExploreMag\ExploreMag.exe
```

All checks must exit successfully. Also open a local data file, view a map with
MLT meridians, and exercise a GMAG download. The existing packaged self-test
checks AACGM meridians, offline maps, IGRF, NetCDF/CDF, and station resources.
It also imports all Windows GUI helpers and vendored download providers, checks
their bundled locations, and verifies the startup acknowledgement text.
PyInstaller bundles the Python runtime and required extension libraries; this
clean-machine check is the final verification that no external runtime install
is needed. Windows executables and these runtime checks cannot be produced or
executed by this Linux preparation alone.

## Local source packaging and startup crash

The startup crash reporting `No module named 'exploremag_startup'` came from
`windows_gui.py` importing a helper that was absent from the repository. Adding
a hidden import cannot bundle an absent source file. The previous self-test
covered the scientific code but never imported the Windows GUI. There was also
no source staging/audit step; the spec searched the project and vendor paths.

`exploremag_startup.py` now supplies the lightweight argument parser and modal
acknowledgement used before the background scientific imports. It preserves the
existing viewer's acknowledgement and the Windows dialog placement callback.
The existing Windows loading, layout, download, figure, and display code is
unchanged.

`prepare_sources.py` defines the required local module manifest, checks all
nested local imports, and recreates `build/sources` from the checkout. The spec
also invokes it directly so manual PyInstaller builds cannot use stale staged
files. The stage includes all seven Windows/startup helpers and four shared
application modules plus the launcher. It extracts the exact acknowledgement
text from `mag_viewer.py` using the standard library, without importing the
scientific stack or editing any shared/Linux source.

PyInstaller analyzes the staged launcher with explicit staged-source and vendor
search paths. Every manifest module and every vendored GMAG Python module is
included as a hidden import. After analysis the spec rejects absent modules or
modules resolved outside the expected directories. Python sources are bundled
as modules, and the acknowledgement is bundled as a data resource. Existing
scientific hooks, map data, coefficients, station data, and metadata collection
remain in place. Basemap remains an optional fallback; Cartopy is required and
checked by the scientific self-test.

Run the platform-independent packaging checks on Linux or Windows:

```bash
python3 -m unittest -v test_packaging
python3 prepare_sources.py
```

The tests use a temporary source-only checkout, check missing/stale sources,
verify lightweight startup parsing and text, and exercise the spec configuration
with a simulated Analysis result. They do not replace native PyInstaller
analysis or Windows runtime validation. The pinned wheel-only requirements and
bundled AACGM/wget wheels are unchanged; no compiler dependency was added.

## Windows launch and download fixes

These were found by building and running the package on Windows 11. All of
them are confined to `Windows_standalone`; the shared application modules are
unchanged.

- **No window after starting the executable.** The launcher hides its root
  window while it asks for the Rules-of-the-Road acknowledgement, and the
  dialog was made a transient of that hidden window. Tk keeps such a dialog
  withdrawn, so the application waited forever for a dialog that was never
  shown. `exploremag_startup.py` now makes the dialog transient only when its
  parent is visible.
- **Crash while building the main window.** `windows_gui.py` overrode two
  hooks (`_create_root`, `_interface_parent`) that the shared viewer never
  calls. The viewer therefore created a second Tk root and mixed `grid` with
  the packed scrolling layout. The Windows subclass now hands the launcher's
  root to the shared constructor and points the shared builders at the
  scrolling content frame.
- **GMAG downloads rejected almost every station.** With pandas 3 the shared
  downloader fails with `assignment destination is read-only` for each station
  whose samples are averaged to the output cadence (for example 2 Hz data at
  1 s), and the vendored IMAGE reader uses `read_csv` arguments that pandas 3
  removed. `requirements-build.txt` pins pandas 2.3.3 (with `pytz`, which it
  requires) instead. Do not move to pandas 3 without changing the shared
  downloader.

`--self-test` now also runs the downloader's averaging step with the bundled
libraries, and `test_packaging` checks that the acknowledgement becomes visible
on a hidden parent and that every Windows override matches a shared method.

The launcher can also be run from the checkout, which is the quickest way to
reproduce a problem without rebuilding:

```powershell
.\.venv\Scripts\python.exe launcher.py
```

Keep the extracted `ExploreMag` folder somewhere writable: the application
writes a copy of each GMAG station report beside `ExploreMag.exe`.

## Why a clean build started requesting a compiler

The initial Windows packaging commit `cf6fc73` did not list AACGM. Commit
`d3e5447` added `aacgmv2==2.6.3`, AACGM data/metadata collection in the spec,
and a packaged test requiring working AACGM meridians. Later commit `efbacef`
did not change the dependency requirements or build script. Thus the dependency
addition predates the most recent updates; the failure is reproducible from a
clean environment, rather than evidence of a recent PyInstaller redesign.

[PyPI's AACGM 2.6.3 release](https://pypi.org/project/aacgmv2/2.6.3/#files)
provides a source archive and a macOS CPython 3.9 wheel, with no Windows wheel.
A clean Windows installation therefore tried to compile its C extension.
A successful existing environment could already contain the extension or a
cached wheel; the repository does not record how that environment was created.
Unpinned dependencies also allowed unrelated version drift.

The repair includes a Windows CPython 3.11 x64 AACGM 2.6.3 wheel using the
**unchanged extension from ExploreMag's own published Windows release** and
matching upstream Python code and coefficients. No numerical implementation or
AACGM version was changed. A universal wheel for the pure Python `wget==3.2`
source-only release is also included so the entire installation can forbid
source builds. See [wheel provenance and regeneration](wheels/README.md).

## Maintainer preparation from Linux

The two exceptional wheels are already included; ordinary Windows builders do
not need to regenerate them. `prepare_wheels.py` can reproduce them using only
the Python standard library and the hash-verified original artifacts documented
in `wheels/README.md`.

To prefetch all pinned Windows wheels on Linux for transfer to a build computer:

```bash
cd Windows_standalone
python3 -m pip download --only-binary=:all: --platform win_amd64 \
  --python-version 3.11 --implementation cp --abi cp311 \
  -r requirements-build.txt --dest build/wheelhouse
```

On Windows, install from that transferred wheelhouse with:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --find-links=build/wheelhouse -r requirements-build.txt
```

The normal build script still prepares map data and requires access to the map
source unless those data are already present. Updating dependencies requires
regenerating wheel hashes, checking Windows environment markers, and repeating
the packaged and clean-machine checks. Do not replace a missing Windows wheel
with a renamed Linux/macOS wheel.
