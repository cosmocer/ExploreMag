# Installing Python 3.11 on Windows for ExploreMag

These instructions prepare a Windows computer to build ExploreMag from the `Windows_standalone` directory:

https://github.com/cosmocer/ExploreMag/tree/main/Windows_standalone

Build from the complete current repository checkout. The Windows spec imports
`ExploreMag.py`, `mag_viewer.py`, and `gmag_download_and_clean.py` from the
repository root, plus the GMAG source in `Windows_standalone/vendor/gmag`.
Keep those files together when copying the checkout to Windows; editing or
building only the `Windows_standalone` folder will miss shared source changes.

## 1. Download Python 3.11

Download the 64-bit Windows installer for Python 3.11.9 from the official Python website:

https://www.python.org/downloads/release/python-3119/

Under **Files**, select **Windows installer (64-bit)** (`python-3.11.9-amd64.exe`). Python 3.11.9 was the last Python 3.11 release to provide the traditional Windows installer.

For a reproducible build, use Python 3.11 rather than assuming newer Python versions are compatible with all ExploreMag dependencies.

## 2. Install Python

1. Run `python-3.11.9-amd64.exe`.
2. Check **Add python.exe to PATH** on the first installer screen.
3. Leave the Python launcher option enabled if offered.
4. Click **Install Now**.
5. At the end, click **Disable path length limit** if offered.

## 3. Verify the installation

Open **Command Prompt** (`cmd`) from the Windows Start menu and run:

```bat
py -3.11 --version
py -3.11 -m pip --version
```

The first command should report `Python 3.11.9`. The `py -3.11` launcher selects Python 3.11 even if other Python versions are installed.

## 4. Download ExploreMag

Open the repository:

https://github.com/cosmocer/ExploreMag

Choose **Code > Download ZIP** and extract the ZIP. For example, if the extracted folder is `C:\ExploreMag\ExploreMag-main`, open Command Prompt and run:

```bat
cd /d C:\ExploreMag\ExploreMag-main\Windows_standalone
```

Change this path if you extracted the repository elsewhere.

## 5. Create a virtual environment

From the `Windows_standalone` directory, run:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

The command prompt should now begin with `(.venv)`.

If the build instructions specify a requirements file in the current directory, install it with:

```bat
python -m pip install -r requirements-build.txt
```

### Using PowerShell instead of Command Prompt

The virtual-environment activation command is different in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by PowerShell's execution policy, use Command Prompt and `activate.bat` instead. You can also execute virtual-environment tools without activating it, for example:

```powershell
.\.venv\Scripts\python.exe -m pip --version
```

-------------------------------------------------

Then run in PowerShell:

```powershell
Unblock-File .\build.ps1
.\build.ps1
```

To run the source regression tests before packaging, run this from the
repository root after creating the virtual environment:

```powershell
.\Windows_standalone\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test*.py'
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
