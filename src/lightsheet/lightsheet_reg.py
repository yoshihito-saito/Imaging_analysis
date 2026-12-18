"""Register a stitched LifeCanvas acquisition with stock brainreg and native WHS v4 IDs."""

import argparse
import configparser
import json
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile
from importlib.metadata import version

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage
import tifffile

from .ims import ImsVolume, ims_path


ATLAS = "whs_native_v4_no76_39um"
PACKAGE = ATLAS + "_v1.0"
MRI = "WHS_SD_rat_T2star_v1.01.nii.gz"
ANNOTATION = "WHS_SD_rat_atlas_v4.nii.gz"
TABLE = "WHS_SD_rat_atlas_v4.label"
LABEL_OUTPUT = "registered_atlas_original_orientation.tiff"
PITCH_UM = 39.0625


def _json(path, value):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def _read_table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        fields = shlex.split(line, comments=True)
        if fields:
            label = int(fields[0])
            if label in rows or len(fields) != 8:
                raise ValueError(f"Invalid native Waxholm label entry: {line}")
            rows[label] = (fields[7].strip(), list(map(int, fields[1:4])))
    if rows.get(76, ("",))[0].casefold() != "spinal trigeminal tract":
        raise ValueError("Native WHS v4 table must identify ID 76 as spinal trigeminal tract.")
    return rows


def prepare_atlas(source, cache):
    """Create a new local BrainGlobe registration atlas from the native WHS files."""
    source, cache = Path(source).resolve(), Path(cache).resolve()
    destination = cache / PACKAGE
    if destination.exists():
        raise FileExistsError(destination)
    rows = _read_table(source / TABLE)
    reference, annotation = [nib.load(source / filename) for filename in (MRI, ANNOTATION)]
    affine = annotation.affine
    # Native WHS v4 uses RAS+ indices with RAS x=0 at the anatomical midline.
    if (len(annotation.shape) != 3 or reference.shape != annotation.shape
            or any(i.header.get_xyzt_units()[0] != "mm" for i in (reference, annotation))
            or not np.allclose(reference.affine, affine, atol=1e-6, rtol=0)
            or not np.allclose(affine[:3, :3], np.eye(3) * PITCH_UM / 1000,
                               atol=1e-7, rtol=0)):
        raise ValueError("Expected matching native 39.0625 um RAS+ Waxholm v4 grids in mm.")
    # BrainGlobe ASR origin means increasing toward posterior, inferior, left.
    def to_asr(img):
        return np.asanyarray(img.dataobj).transpose(1, 2, 0)[::-1, ::-1, ::-1]

    ids = to_asr(annotation)
    if not np.issubdtype(ids.dtype, np.unsignedinteger):
        raise ValueError("Expected unsigned native annotation IDs.")
    intensity = to_asr(reference)
    right = affine[0, 3] + np.arange(annotation.shape[0])[::-1] * affine[0, 0] > 0
    counts = np.zeros(np.iinfo(np.uint16).max + 1, dtype=np.int64)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        folder = Path(staging) / PACKAGE
        folder.mkdir()
        with (tifffile.TiffWriter(folder / "annotation.tiff") as labels,
              tifffile.TiffWriter(folder / "reference.tiff") as mri,
              tifffile.TiffWriter(folder / "hemispheres.tiff") as hemis):
            for plane, signal in zip(ids, intensity):
                if plane.max() >= len(counts):
                    raise ValueError("Unexpected native WHS ID outside uint16 range.")
                present, n = np.unique(plane, return_counts=True)
                counts[present] += n
                keep = (plane != 76) & (plane != 0)
                for writer, image in ((labels, np.where(keep, plane, 0)),
                                      (mri, np.where(keep, signal, 0)),
                                      (hemis, np.where(keep, 1 + right, 0).astype("u1"))):
                    writer.write(image, photometric="minisblack", contiguous=True)
        if not counts[76] or set(np.flatnonzero(counts)) - rows.keys():
            raise ValueError("Annotation lacks ID 76 or contains IDs absent from the label table.")
        root = 1 + max(rows)
        structures = [dict(id=root, name="Root", acronym="root", rgb_triplet=[255]*3,
                           structure_id_path=[root])]
        for label, (name, color) in rows.items():
            if label not in (0, 76):
                structures.append(dict(id=label, name=name, acronym=f"WHS{label}",
                                       rgb_triplet=color, structure_id_path=[root, label]))
        _json(folder / "structures.json", structures)
        _json(folder / "metadata.json", dict(name=ATLAS, version="1.0", species="Rattus norvegicus",
              citation="Kleven et al., Nature Methods, doi:10.1038/s41592-023-02034-3",
              atlas_link="https://www.nitrc.org/projects/whs-sd-atlas", atlas_packager="Imaging_analysis",
              orientation="asr", symmetric=False, resolution=[PITCH_UM]*3, shape=list(ids.shape),
              additional_references=[]))
        _json(folder / "source.json", dict(template=str(source / MRI), annotation=str(source / ANNOTATION),
              label_table=str(source / TABLE), native_ras_affine_mm=affine.tolist(),
              excluded_id=76, excluded_voxels=int(counts[76]), background_ids=[0, 76],
              hemisphere_rule="native RAS x > 0 mm is right; x <= 0 is left"))
        folder.rename(destination)
    return destination


def _orientation(code):
    code = code.lower()
    if len(code) != 3 or any(sum(c in pair for c in code) != 1 for pair in ("ap", "si", "lr")):
        raise ValueError("Supply one AP, SI and LR origin letter in IMS array order Z,Y,X.")
    return code


def export_structural(ims, output, channel=1, level=None):
    """Linearly sample the structural intensity on a centred, isotropic specimen grid."""
    path = ims_path(Path(ims)).resolve()
    with h5py.File(path, "r") as file:
        volume = ImsVolume(file, level=0 if level is None else level)
        if not volume.calibrated or channel not in volume.datasets:
            raise ValueError(f"Known physical spacing and IMS Channel {channel} are required.")
        span = np.diff(volume.bounds, axis=1).ravel()
        if level is None:
            # Coarsest stored grid still resolving the registration pitch on every axis.
            candidates = [i for i, size in volume.level_sizes.items() if np.all(span / size <= PITCH_UM)]
            volume = ImsVolume(file, level=max(candidates, default=0))
        ds = volume.datasets[channel]
        nx, ny, nz = map(int, volume.size_xyz)
        shape_xyz = np.ceil(span / PITCH_UM).astype(int)
        lower = volume.bounds.mean(axis=1) - shape_xyz * PITCH_UM / 2
        first = lower + PITCH_UM / 2
        scale = PITCH_UM / volume.pitch
        offset = (first - volume.bounds[:, 0]) / volume.pitch - 0.5
        # Read only unpadded Z planes. Keep one neighbouring pair for interpolation.
        last = {}
        bigtiff = np.prod(shape_xyz) * ds.dtype.itemsize >= 2**32 - 2**25
        with Path(output).open("xb") as stream, tifffile.TiffWriter(stream, bigtiff=bigtiff) as tif:
            for z in range(shape_xyz[2]):
                index = np.clip(offset[2] + z * scale[2], 0, nz - 1)
                lo, hi = int(np.floor(index)), int(np.ceil(index))
                last = {i: last[i] if i in last else ds[i, :ny, :nx].astype(np.float32)
                        for i in {lo, hi}}
                fraction = index - lo
                signal = last[lo] if hi == lo else (1-fraction) * last[lo] + fraction * last[hi]
                plane = ndimage.affine_transform(signal, np.diag(scale[1::-1]), offset[1::-1],
                        output_shape=tuple(shape_xyz[1::-1]), output=ds.dtype, order=1, mode="nearest")
                tif.write(plane, photometric="minisblack", contiguous=True)
        return dict(ims=str(path), ims_channel_id=channel, channel_label=volume.labels[channel],
                    ims_level=volume.level, ims_level_shape_xyz=volume.size_xyz.tolist(),
                    ims_level_pitch_um_xyz=volume.pitch.tolist(), native_shape_xyz=list(volume.native_xyz),
                    native_outer_bounds_um_xyz=volume.bounds.tolist(), fitted_shape_zyx=shape_xyz[::-1].tolist(),
                    fitted_first_center_um_xyz=first.tolist(), fitted_pitch_um=PITCH_UM,
                    intensity_interpolation="trilinear, nearest edge extension")


def native_label_ids(labels_zyx, geometry, native_xyz):
    """Look up fitted labels at native IMS voxel centres (zero-based XYZ), nearest neighbour."""
    points = np.asarray(native_xyz)
    size = np.asarray(geometry["native_shape_xyz"])
    if (points.ndim == 0 or points.shape[-1] != 3 or not np.issubdtype(points.dtype, np.integer)
            or np.any(points < 0) or np.any(points >= size)):
        raise ValueError("Expected in-bounds integer native XYZ voxel indices.")
    if tuple(labels_zyx.shape) != tuple(geometry["fitted_shape_zyx"]):
        raise ValueError("Labels must be on the fitted grid in original IMS orientation.")
    bounds = np.asarray(geometry["native_outer_bounds_um_xyz"])
    centers = bounds[:, 0] + (points + 0.5) * np.diff(bounds, axis=1).ravel() / size
    fitted = np.floor((centers - geometry["fitted_first_center_um_xyz"]) /
                      geometry["fitted_pitch_um"] + 0.5).astype(int)
    x, y, z = np.moveaxis(fitted, -1, 0)
    return labels_zyx[z, y, x]


def fit(ims, output, cache, orientation, *, channel=1, level=None, n_free_cpus=None):
    """Fit the full atlas to the structural channel and keep stock brainreg transforms."""
    orientation = _orientation(orientation)
    cache, output = Path(cache).resolve(), Path(output).resolve()
    atlas = cache / PACKAGE
    provenance = json.loads((atlas / "source.json").read_text(encoding="utf-8"))
    if provenance["excluded_id"] != 76 or provenance["excluded_voxels"] < 1:
        raise ValueError("Use the native WHS v4 package generated by prepare-atlas.")
    exe = Path(sysconfig.get_path("scripts")) / ("brainreg.exe" if os.name == "nt" else "brainreg")
    if not exe.is_file():
        raise FileNotFoundError("Install the lightsheet-brainreg extra in the active Python environment.")
    output.mkdir(parents=True, exist_ok=False)
    # AtlasAPI consults the version index even for local-only atlases. Seed its
    # offline cache without replacing an existing BrainGlobe catalogue.
    try:
        with (cache / "last_versions.conf").open("x", encoding="utf-8") as index:
            index.write(f"[atlases]\n{ATLAS} = 1.0\n")
    except FileExistsError:
        pass
    conf_dir = output / "config"
    conf_dir.mkdir()
    config = configparser.ConfigParser(interpolation=None)
    config["default_dirs"] = dict(brainglobe_dir=str(cache), interm_download_dir=str(conf_dir))
    with (conf_dir / "bg_config.conf").open("w", encoding="utf-8") as f:
        config.write(f)
    structural = output / "structural.tiff"
    result = output / "brainreg"
    command = [str(exe), str(structural), str(result), "-v", *([str(PITCH_UM)]*3),
               "--orientation", orientation, "--atlas", ATLAS, "--backend", "niftyreg",
               "--save-original-orientation", "--debug"]
    if n_free_cpus is not None:
        command.extend(["--n-free-cpus", str(n_free_cpus)])
    run = dict(atlas=str(atlas), atlas_source=provenance, orientation_zyx=orientation,
               ims_input=str(Path(ims).resolve()), ims_channel_id=channel, requested_level=level,
               labels_in_specimen=f"brainreg/{LABEL_OUTPUT}", label_interpolation="nearest neighbour",
               brainreg_version=version("brainreg"), atlasapi_version=version("brainglobe-atlasapi"),
               command=command, status="started")
    _json(output / "registration.json", run)
    try:
        geometry = export_structural(ims, structural, channel, level)
        run["geometry"] = geometry
        _json(output / "registration.json", run)
        subprocess.run(command, check=True, env=dict(os.environ, BRAINGLOBE_CONFIG_DIR=str(conf_dir)))
        structures = json.loads((atlas / "structures.json").read_text(encoding="utf-8"))
        allowed = {s["id"] for s in structures if len(s["structure_id_path"]) > 1} | {0}
        present = set()
        with tifffile.TiffFile(result / LABEL_OUTPUT) as tiff:
            series = tiff.series[0]
            if list(series.shape) != geometry["fitted_shape_zyx"] or series.dtype.kind not in "ui":
                raise ValueError("Unexpected brainreg specimen label shape or dtype.")
            for page in series.pages:
                present.update(np.unique(page.asarray()).tolist())
        if present - allowed or not (present - {0}):
            raise ValueError("brainreg returned unknown labels or empty foreground.")
        run.update(status="complete", observed_region_ids=sorted(present - {0}))
    except Exception as exc:
        run.update(status="failed", error=str(exc))
        raise
    finally:
        _json(output / "registration.json", run)
    return result / LABEL_OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    atlas = sub.add_parser("prepare-atlas", help="Package native WHS v4 without the spinal trigeminal tract.")
    atlas.add_argument("source", type=Path)
    atlas.add_argument("cache", type=Path)
    register = sub.add_parser("fit", help="Fit the prepared atlas to one structural IMS channel.")
    register.add_argument("ims", type=Path)
    register.add_argument("output", type=Path, help="A new run directory.")
    register.add_argument("--atlas-cache", type=Path, required=True)
    register.add_argument("--orientation", required=True, help="Anatomical origins of IMS axes Z,Y,X.")
    register.add_argument("--channel", type=int, default=1, help="Zero-based IMS channel ID (RF005 GUI Ch2 = 1).")
    register.add_argument("--level", type=int, help="Use this stored IMS pyramid level as the intensity source.")
    register.add_argument("--n-free-cpus", type=int, help="Number of CPU cores to leave free (brainreg option).")
    args = parser.parse_args()
    if args.action == "prepare-atlas":
        print(prepare_atlas(args.source, args.cache))
    else:
        print(fit(args.ims, args.output, args.atlas_cache, args.orientation, channel=args.channel,
                  level=args.level, n_free_cpus=args.n_free_cpus))


if __name__ == "__main__":
    main()
