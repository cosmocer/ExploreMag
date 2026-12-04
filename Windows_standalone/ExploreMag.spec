# Build on Windows with: pyinstaller --noconfirm ExploreMag.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

standalone = Path(SPECPATH).resolve()
project = standalone.parent
vendor = standalone / "vendor"

datas = [
    (str(project / "20250712-supermag-stations.txt"), "."),
    (str(project / "LICENSE"), "licenses"),
    (str(vendor / "gmag" / "Stations"), "gmag/Stations"),
    (str(vendor / "gmag" / "gmagrc"), "gmag"),
    (str(vendor / "GMAG_LICENSE.md"), "licenses"),
]
datas += collect_data_files("cartopy", include_py_files=False)
datas += collect_data_files("ppigrf", include_py_files=False)
datas += collect_data_files("cdflib", include_py_files=False)

a = Analysis(
    [str(standalone / "launcher.py")],
    pathex=[str(vendor), str(project)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "gmag.arrays.themis",
        "gmag.arrays.carisma",
        "gmag.arrays.image",
        "gmag.arrays.canopus",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ExploreMag",
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ExploreMag",
)
