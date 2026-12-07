"""Linux-safe packaging regression checks: python3 -m unittest -v test_packaging."""

import ast
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import prepare_sources


HERE = Path(__file__).resolve().parent


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.standalone = self.root / "Windows_standalone"
        self.standalone.mkdir()
        # Fresh source-only checkout: no generated sources or bytecode.
        for name, source in prepare_sources.source_files(HERE).items():
            destination = (self.standalone if name in prepare_sources.STANDALONE_MODULES else self.root) / source.name
            shutil.copy2(source, destination)
        for name in ("launcher.py", "prepare_sources.py", "ExploreMag.spec"):
            shutil.copy2(HERE / name, self.standalone / name)
        for name in ("20250712-supermag-stations.txt", "LICENSE"):
            shutil.copy2(HERE.parent / name, self.root / name)
        shutil.copytree(HERE / "vendor", self.standalone / "vendor", ignore=shutil.ignore_patterns("__pycache__"))

    def test_fresh_staging_and_cleanup(self):
        staged = prepare_sources.stage_sources(self.standalone)
        for name, original in prepare_sources.source_files(self.standalone).items():
            self.assertEqual(original.read_bytes(), (staged / f"{name}.py").read_bytes())
        for source in staged.glob("*.py"):
            compile(source.read_text(encoding="utf-8"), str(source), "exec")
        (staged / "obsolete.py").touch()
        prepare_sources.stage_sources(self.standalone)
        self.assertFalse((staged / "obsolete.py").exists())
        self.assertEqual(
            (staged / "supermag_acknowledgement.txt").read_text(encoding="utf-8"),
            prepare_sources.acknowledgement_text(self.root / "mag_viewer.py"),
        )

    def test_every_missing_local_module_fails_before_build(self):
        for source in prepare_sources.source_files(self.standalone).values():
            with self.subTest(source=source.name):
                contents = source.read_bytes()
                source.unlink()
                try:
                    with self.assertRaises(FileNotFoundError):
                        prepare_sources.validate_sources(self.standalone)
                finally:
                    source.write_bytes(contents)

    def test_unstaged_local_import_fails(self):
        with (self.standalone / "windows_gui.py").open("a") as stream:
            stream.write("\nimport exploremag_future_helper\n")
        with self.assertRaisesRegex(ValueError, "not staged"):
            prepare_sources.validate_sources(self.standalone)

    def test_startup_stays_lightweight_and_uses_staged_text(self):
        staged = prepare_sources.stage_sources(self.standalone)
        result = subprocess.run(
            [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
             "import exploremag_startup as startup; "
             "assert startup.parse_gui_arguments([]).data_file is None; "
             "assert startup.parse_gui_arguments(['sample.nc']).data_file == 'sample.nc'; "
             "assert 'RULES OF THE ROAD' in startup._acknowledgement_text(); "
             "assert not {'numpy', 'matplotlib', 'ExploreMag', 'mag_viewer'} & sys.modules.keys()", str(staged)],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_acknowledgement_dialog_retains_text_and_placement(self):
        import exploremag_startup as startup

        root = MagicMock()
        place = MagicMock()
        with patch.object(startup, "tk") as tk, patch.object(startup, "ttk") as ttk:
            startup.show_rules_of_the_road(root, place_dialog=place)
            dialog = tk.Toplevel.return_value
            tk.Text.return_value.insert.assert_called_once_with(
                "1.0", prepare_sources.acknowledgement_text(HERE.parent / "mag_viewer.py")
            )
            place.assert_called_once_with(dialog)
            dialog.grab_set.assert_called_once()
            root.wait_window.assert_called_once_with(dialog)
            ttk.Button.assert_called_once_with(
                ttk.Frame.return_value, text="OK", command=dialog.destroy, width=12
            )

    def test_acknowledgement_appears_while_the_main_window_is_hidden(self):
        # The launcher withdraws its root before asking for the acknowledgement.
        # A dialog that never becomes visible leaves the application waiting
        # for it forever with no window on screen.
        import tkinter as tk
        import exploremag_startup as startup

        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"Tk needs a display: {error}")
        root.withdraw()
        visible = []

        def acknowledge():
            dialog = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
            visible.append(bool(dialog.winfo_viewable()))
            dialog.destroy()

        root.after(1500, acknowledge)
        try:
            startup.show_rules_of_the_road(root)
        except tk.TclError:
            pass  # Destroyed above while it was still waiting to become visible.
        finally:
            root.destroy()
        self.assertEqual(visible, [True])

    def test_windows_overrides_match_the_shared_application(self):
        # A method on the Windows subclass that the shared application never
        # defines and the Windows code never calls is a hook nobody invokes
        # (the startup crash caused by _create_root/_interface_parent).
        def methods(tree, class_names=None):
            return {
                item.name
                for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                and (class_names is None or node.name in class_names)
                for item in node.body if isinstance(item, ast.FunctionDef)
            }

        def parse(path):
            return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        shared = set()
        for name in prepare_sources.PROJECT_MODULES:
            shared |= methods(parse(HERE.parent / f"{name}.py"))
        windows = [parse(HERE / f"{name}.py") for name in prepare_sources.STANDALONE_MODULES]
        called = {
            node.attr for tree in windows for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        }
        defined = set()
        for tree in windows:
            defined |= methods(tree, {"WindowsAnalyzer", "WindowsDownloads"})
        self.assertTrue({"_build_interface", "search_substorm_list"} <= defined)
        self.assertEqual(sorted(defined - shared - called), [])

    def run_spec(self, *, omit=None, wrong_origin=None):
        # Exercise the real spec wiring without PyInstaller or native extensions.
        # This checks configuration, not PyInstaller's dependency analysis.
        hooks = ModuleType("PyInstaller.utils.hooks")
        hooks.collect_data_files = lambda *args, **kwargs: []
        hooks.copy_metadata = lambda *args: []
        captured = {}

        def analysis(scripts, **kwargs):
            captured.update(kwargs, scripts=scripts)
            pure = []
            for name in kwargs["hiddenimports"]:
                if name == omit:
                    continue
                if name.startswith("gmag") and name not in prepare_sources.LOCAL_MODULES:
                    base = self.standalone / "vendor"
                    source = base.joinpath(*name.split(".")).with_suffix(".py")
                    if not source.exists():
                        source = base.joinpath(*name.split("."), "__init__.py")
                else:
                    source = self.standalone / "build" / "sources" / f"{name}.py"
                if name == wrong_origin:
                    source = self.root / source.name
                pure.append((name, str(source), "PYMODULE"))
            return SimpleNamespace(pure=pure, scripts=[], binaries=[], datas=[])

        (self.standalone / "build" / "cartopy-data").mkdir(parents=True, exist_ok=True)
        with patch.dict(sys.modules, {"PyInstaller.utils.hooks": hooks}):
            runpy.run_path(str(self.standalone / "ExploreMag.spec"), init_globals={
                "SPECPATH": str(self.standalone), "Analysis": analysis,
                "PYZ": lambda *a, **k: None, "EXE": lambda *a, **k: None,
                "COLLECT": lambda *a, **k: None,
            })
        return captured

    def test_spec_stages_every_local_and_vendored_module(self):
        config = self.run_spec()
        sources = self.standalone / "build" / "sources"
        self.assertEqual(config["pathex"], [str(sources), str(self.standalone / "vendor")])
        self.assertEqual(config["scripts"], [str(sources / "launcher.py")])
        self.assertTrue(set(prepare_sources.LOCAL_MODULES) <= set(config["hiddenimports"]))
        self.assertIn("gmag.efield", config["hiddenimports"])
        self.assertIn((str(sources / "supermag_acknowledgement.txt"), "."), config["datas"])

    def test_spec_rejects_missing_or_shadowed_module(self):
        with self.assertRaisesRegex(SystemExit, "not bundled"):
            self.run_spec(omit="exploremag_startup")
        with self.assertRaisesRegex(SystemExit, "outside staged"):
            self.run_spec(wrong_origin="windows_gui")


if __name__ == "__main__":
    unittest.main()
