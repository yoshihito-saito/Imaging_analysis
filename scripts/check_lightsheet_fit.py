"""Compare preselected anatomical landmarks and inspect the fit inside estimated tissue."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lightsheet.atlas_overlay import AtlasOverlay
from lightsheet.ims import ImsVolume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("landmarks", type=Path, help="CSV containing site and specimen/atlas x,y,z in mm.")
    parser.add_argument("--transformix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New QC directory.")
    args = parser.parse_args()
    run = args.manifest.resolve().parent
    record = json.loads(args.manifest.read_text(encoding="utf-8"))
    with args.landmarks.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    def points(space):
        return np.array([[float(r[f"{space}_{a}_mm"]) for a in "xyz"] for r in rows])
    fixed, atlas = points("specimen"), points("atlas")
    if not len(fixed) or not np.isfinite([fixed, atlas]).all():
        raise ValueError("Need finite paired landmarks in physical mm.")
    pitch = np.array(record["fixed_spacing_mm"])
    origin = np.array(record["fixed_origin_mm"])
    mask = np.load(run / "observed.npy", mmap_mode="r")
    step = np.maximum(1, np.rint(.5 / pitch).astype(int))
    z, y, x = np.mgrid[0:mask.shape[0]:step[2], 0:mask.shape[1]:step[1], 0:mask.shape[2]:step[0]]
    grid = np.stack([x, y, z], axis=-1)
    indices = np.rint((fixed - origin) / pitch).astype(int)
    if np.any(indices < 0) or np.any(indices >= mask.shape[::-1]):
        raise ValueError("Landmark outside the specimen image.")
    all_points = np.vstack([fixed, grid.reshape(-1, 3) * pitch + origin])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p = out / "specimen-points.txt"
    np.savetxt(p, all_points, header=f"point\n{len(all_points)}", comments="", fmt="%.8f")
    summary = {"landmarks": rows, "specimen_points_in_tissue_mask": mask[tuple(indices.T[::-1])].tolist(),
               "grid_step_mm_xyz": (pitch * step).tolist(), "stages": {}}
    for stage in record["labels"]:
        folder = out / stage
        folder.mkdir()
        with (folder / "points.log").open("w") as log:
            subprocess.run([str(args.transformix), "-tp", str(run / stage / "TransformParameters.0.txt"),
                            "-def", str(p), "-out", str(folder), "-threads", "4"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        text = (folder / "outputpoints.txt").read_text()
        mapped = np.array([np.fromstring(s, sep=" ") for s in re.findall(r"OutputPoint = \[([^\]]+)\]", text)])
        if mapped.shape != all_points.shape:
            raise ValueError("Unexpected transformix point count.")
        distance = np.linalg.norm(mapped[:len(fixed)] - atlas, axis=1)
        field = mapped[len(fixed):].reshape(grid.shape)
        derivatives = [np.gradient(field, dx, axis=2-i) for i, dx in enumerate(pitch * step)]
        det = np.linalg.det(np.stack(derivatives, axis=-1))[mask[z, y, x]]
        expected_sign = int(np.prod(record.get("initial_specimen_to_atlas_axis_signs_xyz", [1, 1, 1])))
        summary["stages"][stage] = dict(atlas_error_mm=distance.tolist(), median_mm=np.median(distance),
                                        grid_tissue_sites=len(det), nonpositive_jacobian=int((det <= 0).sum()),
                                        expected_jacobian_sign=expected_sign,
                                        folded_or_singular_sites=int((expected_sign*det <= 0).sum()),
                                        determinant_min=float(det.min()), determinant_max=float(det.max()))
    (out / "quality.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    specimen = record["specimen"]
    with h5py.File(specimen["path"], "r") as f:
        view = ImsVolume(f, specimen["level"])
        overlay = AtlasOverlay(args.manifest, view)
        stages = [None, *overlay.labels]
        # Place the orthogonal review sections through the selected anatomical landmarks.
        sections = [(1, indices[0, 1]), (1, indices[-2, 1]), (2, indices[0, 2]), (0, indices[-1, 0])]
        fig, axes = plt.subplots(len(stages), len(sections), figsize=(15, 9), layout="constrained")
        for col, (normal, idx) in enumerate(sections):
            frame = view.plane(specimen["channel"], normal, idx)
            lo, hi = np.percentile(frame, [1, 99.5])
            horizontal, vertical = [a for a in range(3) if a != normal]
            extent = (*view.bounds[horizontal], *view.bounds[vertical, ::-1])
            for row, stage in enumerate(stages):
                ax = axes[row, col]
                ax.imshow(frame, cmap="gray", vmin=lo, vmax=hi, extent=extent)
                if stage:
                    ax.imshow(overlay.edges(stage, normal, idx), interpolation="nearest", extent=extent)
                ax.set_title(f"{stage or 'Structural channel'}  |  {'XYZ'[normal]} = {origin[normal] + idx*pitch[normal]:.2f} mm")
                ax.axis("off")
        fig.savefig(out / "atlas-overlay.png", dpi=140)
        plt.close(fig)
    print(json.dumps(summary["stages"], indent=2))


if __name__ == "__main__":
    main()
