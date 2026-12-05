# Build on Windows with: pyinstaller --noconfirm ExploreMag.spec
from pathlib import Path
import runpy

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

standalone = Path(SPECPATH).resolve()
project = standalone.parent
vendor = standalone / "vendor"
# Always rebuild the source snapshot, even when invoking the spec directly.
packaging = runpy.run_path(str(standalone / "prepare_sources.py"))
sources = packaging["stage_sources"](standalone)
local_modules = list(packaging["LOCAL_MODULES"])
gmag_modules = [
    ".".join(path.relative_to(vendor).with_suffix("").parts).removesuffix(".__init__")
    for path in (vendor / "gmag").rglob("*.py")
]
map_data = standalone / "build" / "cartopy-data"
if not map_data.is_dir():
    raise SystemExit("Run windows_map_data.py before building ExploreMag.")

datas = [
    (str(sources / "supermag_acknowledgement.txt"), "."),
    (str(project / "20250712-supermag-stations.txt"), "."),
    (str(project / "LICENSE"), "licenses"),
    (str(vendor / "gmag" / "Stations"), "gmag/Stations"),
    (str(vendor / "gmag" / "gmagrc"), "gmag"),
    (str(vendor / "GMAG_LICENSE.md"), "licenses"),
    (str(map_data / "shapefiles"), "cartopy-data/shapefiles"),
]
datas += collect_data_files("cartopy", include_py_files=False)
datas += collect_data_files("ppigrf", include_py_files=False)
datas += collect_data_files("cdflib", include_py_files=False)
datas += collect_data_files(
    "aacgmv2", includes=["aacgm_coeffs/*.asc", "magmodel_1590-2020.txt"]
)
datas += copy_metadata("aacgmv2")

a = Analysis(
    [str(sources / "launcher.py")],
    pathex=[str(sources), str(vendor)],
    binaries=[],
    datas=datas,
    hiddenimports=local_modules + gmag_modules,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(standalone / "cartopy_runtime_hook.py")],
    excludes=[],
    noarchive=False,
)
# Missing local imports otherwise only produce warnings and a broken executable.
collected = {name: path for name, path, _ in a.pure}
for name in local_modules + gmag_modules:
    if name not in collected:
        raise SystemExit(f"Required local module was not bundled: {name}")
    expected_root = vendor if name.startswith("gmag") and name not in local_modules else sources
    if not Path(collected[name]).resolve().is_relative_to(expected_root):
        raise SystemExit(f"Local module resolved outside staged sources/vendor: {name}")
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ExploreMag",
    console=True,
    manifest="""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <supportedOS Id="{e2011457-1546-43c5-a5fe-008deee3d3f0}"/>
      <supportedOS Id="{35138b9a-5d96-4fbd-8e2d-a2440225f93a}"/>
      <supportedOS Id="{4a2f28e3-53b9-4441-ba9c-d69d4a4a6e38}"/>
      <supportedOS Id="{1f676c76-80e1-4239-95bb-83d0f6d0da78}"/>
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
</assembly>""",
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ExploreMag",
)


