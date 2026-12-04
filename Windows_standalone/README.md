# ExploreMag for Windows

This directory builds a portable Windows app. The finished `ExploreMag-Windows.zip`
contains `ExploreMag.exe`, the Python runtime, the application dependencies,
and GMAG 2.0.2 with its station tables. Users of the finished app do not need
Python or a separate GMAG installation.

## Build on Windows

Install 64-bit Python 3.11, then run in PowerShell:

```powershell
cd Windows_standalone
.\build.ps1
```

The script creates `dist\ExploreMag-Windows.zip` and verifies the packaged
imports, station catalogues, and GMAG worker. Unzip the whole archive and run
`ExploreMag\ExploreMag.exe`. Keep the `ExploreMag` folder intact; the executable
uses files in its `_internal` directory. The app opens a console window for
download progress and errors.

This build includes GMAG source under `vendor\gmag` and its license in
`vendor\GMAG_LICENSE.md`. GMAG downloads use the packaged default configuration,
which stores downloaded data in the user's `~\.gmag\data` folder. An existing
`~\.gmag\gmagrc` takes precedence. Network access remains necessary to download
magnetometer data; local files can be opened offline.

Build artifacts are generated on Windows because PyInstaller cannot create a
Windows executable on Linux. The build requires internet access to install the
Python dependencies. It does not install GMAG from pip or GitHub.
