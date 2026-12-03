"""Open a stitched LifeCanvas acquisition in a selectable XY, XZ or YZ view."""

import argparse
from pathlib import Path
import sys
import tkinter as tk

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lightsheet.ims import ImsVolume, ims_path
from lightsheet.atlas_overlay import AtlasOverlay
from lightsheet.viewer import VolumeViewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Acquisition folder containing one .ims, or the .ims file.")
    parser.add_argument("--level", type=int, help="Lock to a stored IMS level (0 = native). Default: adapt to zoom.")
    parser.add_argument("--atlas-fit", type=Path, help="Overlay specimen-space boundaries from registration.json.")
    parser.add_argument("--filtered-3d", action="store_true",
                        help="Open 3D with rolling-ball subtraction and a 95th-percentile threshold.")
    args = parser.parse_args()
    try:
        with h5py.File(ims_path(args.path), "r") as file:
            volume = ImsVolume(file, 0 if args.level is None else args.level)
            atlas = AtlasOverlay(args.atlas_fit, volume) if args.atlas_fit else None
            root = tk.Tk()
            viewer = VolumeViewer(root, volume, adaptive=args.level is None, filtered_3d=args.filtered_3d, atlas=atlas)
            root.mainloop()
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
