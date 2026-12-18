"""Fit native Waxholm Space or an oriented atlas TIFF pair to a calibrated IMS."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lightsheet.atlas_registration import fit_atlas


def edit_screen_right(ims, channel, initial):
    import h5py
    import tkinter as tk
    from lightsheet.ims import ImsVolume, ims_path
    from lightsheet.viewer import VolumeViewer
    with h5py.File(ims_path(ims), "r") as f:
        volume = ImsVolume(f, 0)
        if not volume.calibrated or channel not in volume.labels:
            raise ValueError("Choose a calibrated IMS and an existing registration channel.")
        root = tk.Tk()
        selected = []
        def accept(path):
            selected.append(path)
            root.destroy()
        try:
            record = json.loads(initial.read_text(encoding="utf-8-sig")) if initial else None
            view = VolumeViewer(root, volume, midline=record, on_fit=accept)
            view.selector.current(view.channels.index(channel))
            view._select(None)
            view.midline.toggle()
            root.mainloop()
        finally:
            try:
                root.destroy()
            except tk.TclError:
                pass
        return selected[0] if selected else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ims", type=Path)
    parser.add_argument("output", type=Path, help="New run directory (must not already exist).")
    parser.add_argument("--waxholm", type=Path, help="Directory with native WHS T2-star v1.01 and v4 labels.")
    parser.add_argument("--screen-right", type=Path, metavar="MIDLINE.json",
                        help="Fit only specimen high X using the manual midline saved by the viewer.")
    parser.add_argument("--draw-screen-right", action="store_true",
                        help="Mark the midline in XZ and start the right-side fit. --screen-right can supply initial marks.")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--table", type=Path, help="Matching ITK-SNAP .label table.")
    parser.add_argument("--elastix", type=Path, required=True)
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--anterior-at-high-y", action="store_true",
                        help="Use when the olfactory bulbs are at high specimen Y (native Waxholm).")
    parser.add_argument("--atlas-axes", type=int, nargs=3,
                        help="Signed, 1-based input TIFF array axes for specimen Z Y X.")
    parser.add_argument("--atlas-pitch-um", type=float, help="TIFF grid pitch in micrometers (default 25).")
    parser.add_argument("--valid-mask", type=Path, help="Optional boolean specimen-grid ZYX .npy.")
    parser.add_argument("--hemisphere", type=Path, help="JSON specifying the retained X side and paired Y,X midlines in mm.")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--affine-only", action="store_true")
    a = parser.parse_args()
    if a.waxholm:
        if any((a.template, a.annotation, a.table, a.atlas_axes, a.hemisphere)) or a.atlas_pitch_um is not None:
            parser.error("--waxholm supplies its own MRI, region table, axis order and atlas midline")
        a.template = a.waxholm / "WHS_SD_rat_T2star_v1.01.nii.gz"
        a.annotation = a.waxholm / "WHS_SD_rat_atlas_v4.nii.gz"
        a.table = a.waxholm / "WHS_SD_rat_atlas_v4.label"
    elif not all((a.template, a.annotation, a.table, a.atlas_axes)) or a.screen_right or a.draw_screen_right:
        parser.error("choose --waxholm or provide the template, annotation, table and atlas axes")
    if a.draw_screen_right:
        if a.output.exists():
            parser.error("choose a new output folder for this fit")
        a.screen_right = edit_screen_right(a.ims, a.channel, a.screen_right)
        if a.screen_right is None:
            return
    result = fit_atlas(a.ims, a.template, a.annotation, a.table, a.output, a.elastix,
                       channel=a.channel, level=a.level, atlas_axes=a.atlas_axes,
                       atlas_pitch_um=25 if a.atlas_pitch_um is None else a.atlas_pitch_um,
                       threads=a.threads, valid_mask=a.valid_mask, refine=not a.affine_only, hemisphere=a.hemisphere,
                       waxholm=a.waxholm is not None, screen_right=a.screen_right,
                       anterior_at_high_y=a.anterior_at_high_y)
    print(result)
    if a.draw_screen_right:
        subprocess.Popen([sys.executable, str(Path(__file__).with_name("view_lightsheet.py")),
                          str(a.ims), "--atlas-fit", str(result)])


if __name__ == "__main__":
    main()
