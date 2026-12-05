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
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip.' }
& $venvPython -m pip install -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install build dependencies.' }
& $venvPython windows_map_data.py
if ($LASTEXITCODE -ne 0) { throw 'Could not prepare offline map data.' }
& $venvPython -m PyInstaller --noconfirm --clean ExploreMag.spec
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag build failed.' }

$app = Join-Path $PSScriptRoot 'dist\ExploreMag\ExploreMag.exe'
& $app --self-test
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag packaged self-test failed.' }
& $app --gmag-worker --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'ExploreMag GMAG worker self-test failed.' }

$zip = Join-Path $PSScriptRoot 'dist\ExploreMag-Windows.zip'
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path (Join-Path $PSScriptRoot 'dist\ExploreMag') -DestinationPath $zip
Write-Host "Built $zip"
