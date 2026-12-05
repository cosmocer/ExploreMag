$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$python = Get-Command py -ErrorAction SilentlyContinue
if ($python) {
    & py -3.11 -m venv .venv
} else {
    & python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw 'Could not create a Python virtual environment.' }

$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $venvPython -c "import platform, struct, sys; assert sys.platform == 'win32' and sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 and platform.machine().upper() in ('AMD64', 'X86_64'), 'Use Windows x64 CPython 3.11 (not ARM64 or 32-bit Python).'"
if ($LASTEXITCODE -ne 0) { throw 'Unsupported build interpreter.' }
& $venvPython prepare_sources.py
if ($LASTEXITCODE -ne 0) { throw 'Incomplete Windows application sources.' }
& $venvPython -m pip install -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install build dependencies.' }
& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Incompatible build dependencies.' }
& $venvPython -c "from datetime import datetime; import aacgmv2; from aacgmv2 import _aacgmv2; assert aacgmv2.__version__ == '2.6.3'; print('AACGM Windows extension:', _aacgmv2.__file__); print(aacgmv2.convert_latlon(60, -100, 0, datetime(2024, 5, 12)))"
if ($LASTEXITCODE -ne 0) { throw 'Precompiled AACGM dependency check failed.' }
& $venvPython windows_map_data.py
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare offline map data.' }
& $venvPython -m PyInstaller --noconfirm --clean ExploreMag.spec
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag build failed.' }

$app = Join-Path $PSScriptRoot 'dist\ExploreMag\ExploreMag.exe'
& $app --self-test
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag packaged self-test failed.' }
& $app --gmag-worker --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag GMAG worker self-test failed.' }
& $app --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag Windows GUI import check failed.' }

$zip = Join-Path $PSScriptRoot 'dist\ExploreMag-Windows.zip'
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path (Join-Path $PSScriptRoot 'dist\ExploreMag') -DestinationPath $zip
Write-Host "Built $zip"
