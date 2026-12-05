"""Point Cartopy at the Windows bundle's offline map layers."""

import os
from pathlib import Path
import sys


os.environ["CARTOPY_DATA_DIR"] = str(Path(sys._MEIPASS) / "cartopy-data")
