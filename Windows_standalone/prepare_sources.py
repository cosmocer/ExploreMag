"""Stage and audit Windows application sources using only the standard library."""

import ast
from pathlib import Path
import shutil


STANDALONE_MODULES = (
    "exploremag_startup", "windows_gui", "windows_layout", "windows_display",
    "windows_downloads", "windows_figures", "windows_map_data",
)
PROJECT_MODULES = (
    "ExploreMag", "mag_viewer", "mag_analyzer", "gmag_download_and_clean",
)
LOCAL_MODULES = STANDALONE_MODULES + PROJECT_MODULES


def acknowledgement_text(viewer_source):
    """Extract the existing acknowledgement without importing scientific code."""
    tree = ast.parse(viewer_source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id == "SUPERMAG_ACKNOWLEDGEMENT_TEXT"
            for target in node.targets
        ):
            text = ast.literal_eval(node.value)
            if isinstance(text, str) and text.strip():
                return text
    raise ValueError(f"Missing acknowledgement in {viewer_source}")


def source_files(standalone):
    files = {name: standalone / f"{name}.py" for name in STANDALONE_MODULES}
    files.update({name: standalone.parent / f"{name}.py" for name in PROJECT_MODULES})
    return files


def validate_sources(standalone):
    files = source_files(standalone)
    # Audit every nested/lazy import, including the vendored download providers.
    vendor_files = list((standalone / "vendor" / "gmag").rglob("*.py"))
    available = set(files) | {"gmag"}
    candidates = set(available)
    for directory in (standalone, standalone.parent):
        candidates.update(path.stem for path in directory.glob("*.py"))
    for path in [*files.values(), standalone / "launcher.py", *vendor_files]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                root = name.split(".")[0]
                if (root in candidates or root.startswith(("windows_", "exploremag_"))) and root not in available:
                    raise ValueError(f"Local import {name!r} in {path} is not staged")
    for relative in ("20250712-supermag-stations.txt", "LICENSE"):
        if not (standalone.parent / relative).is_file():
            raise FileNotFoundError(standalone.parent / relative)
    for relative in ("vendor/gmag/Stations/station_list.csv", "vendor/gmag/gmagrc", "vendor/GMAG_LICENSE.md"):
        if not (standalone / relative).is_file():
            raise FileNotFoundError(standalone / relative)
    acknowledgement_text(files["mag_viewer"])
    return files


def stage_sources(standalone):
    files = validate_sources(standalone)
    staged = standalone / "build" / "sources"
    # Recreate only our generated directory so removed modules cannot linger.
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    for name, source in files.items():
        shutil.copy2(source, staged / f"{name}.py")
    shutil.copy2(standalone / "launcher.py", staged / "launcher.py")
    (staged / "supermag_acknowledgement.txt").write_text(
        acknowledgement_text(files["mag_viewer"]), encoding="utf-8"
    )
    return staged


if __name__ == "__main__":
    print("Staged Windows sources:", stage_sources(Path(__file__).resolve().parent))
