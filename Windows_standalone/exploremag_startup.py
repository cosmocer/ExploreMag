"""Lightweight Windows startup UI; scientific imports remain in the loader thread."""

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk


def parse_gui_arguments(argv=None, *, description=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "data_file", nargs="?",
        help="Optional existing NetCDF or legacy CSV file to load at startup.",
    )
    return parser.parse_args(argv)


def _acknowledgement_text():
    resource_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    resource = resource_root / "supermag_acknowledgement.txt"
    if getattr(sys, "frozen", False) or resource.is_file():
        return resource.read_text(encoding="utf-8")
    # Source runs retain the same text as the shared viewer, without importing it.
    import ast
    viewer = Path(__file__).resolve().parent.parent / "mag_viewer.py"
    for node in ast.parse(viewer.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SUPERMAG_ACKNOWLEDGEMENT_TEXT"
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("Missing SuperMAG acknowledgement")


def show_rules_of_the_road(root, *, place_dialog=None):
    """Show the SuperMAG Rules-of-the-Road acknowledgement and block until
    the user clicks OK. Must be dismissed before the main window is usable."""
    root.update_idletasks()

    dialog = tk.Toplevel(root)
    dialog.title("ATTENTION! RULES OF THE ROAD")
    dialog.geometry("780x620")
    dialog.minsize(560, 400)
    # Tk keeps a transient of a hidden window withdrawn, and the Windows
    # launcher asks for this acknowledgement before it shows its main window.
    if root.winfo_viewable():
        dialog.transient(root)
    dialog.protocol("WM_DELETE_WINDOW", lambda: None)  # force use of OK button

    dialog.columnconfigure(0, weight=1)
    dialog.rowconfigure(1, weight=1)

    heading = tk.Label(
        dialog,
        text="ATTENTION! RULES OF THE ROAD",
        fg="red",
        font=("TkDefaultFont", 24, "bold"),
        pady=8,
    )
    heading.grid(row=0, column=0, sticky="ew")

    text_frame = ttk.Frame(dialog, padding=(10, 0, 10, 10))
    text_frame.grid(row=1, column=0, sticky="nsew")
    text_frame.columnconfigure(0, weight=1)
    text_frame.rowconfigure(0, weight=1)

    text_widget = tk.Text(text_frame, wrap="word", font=("TkDefaultFont", 10))
    text_widget.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=text_widget.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    text_widget.configure(yscrollcommand=scrollbar.set)
    text_widget.insert("1.0", _acknowledgement_text())
    text_widget.configure(state="disabled")

    button_frame = ttk.Frame(dialog, padding=(10, 0, 10, 10))
    button_frame.grid(row=2, column=0, sticky="ew")
    button_frame.columnconfigure(0, weight=1)

    ok_button = ttk.Button(
        button_frame, text="OK", command=dialog.destroy, width=12
    )
    ok_button.grid(row=0, column=0)

    dialog.update_idletasks()
    if place_dialog is not None:
        place_dialog(dialog)
    dialog.deiconify()
    dialog.attributes("-topmost", True)
    dialog.lift()
    dialog.after(300, lambda: dialog.attributes("-topmost", False))
    try:
        dialog.wait_visibility(dialog)
        dialog.grab_set()
    except tk.TclError:
        pass
    ok_button.focus_set()
    root.wait_window(dialog)
