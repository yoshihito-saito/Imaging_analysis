"""Fit an anatomical atlas to a stitched IMS in specimen coordinates (mm)."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import h5py
import numpy as np
import SimpleITK as sitk
import tifffile
from scipy import ndimage
from skimage.filters import threshold_otsu

from .ims import ImsVolume, ims_path
from .midline import right_domain, validate_midline


def read_waxholm(template, annotation):
    """Reorder native WHS NIfTI data to RPI while preserving native world coordinates."""
    mri, ids = [sitk.ReadImage(str(p)) for p in (template, annotation)]
    if (mri.GetDimension() != 3 or mri.GetSize() != ids.GetSize() or
            any(not np.allclose(f(), g(), rtol=0, atol=1e-6) for f, g in (
                (mri.GetOrigin, ids.GetOrigin), (mri.GetSpacing, ids.GetSpacing),
                (mri.GetDirection, ids.GetDirection)))):
        raise ValueError("Waxholm MRI and annotation must share one native physical grid.")
    mri, ids = [sitk.DICOMOrient(img, "RPI") for img in (mri, ids)]
    direction = np.array(mri.GetDirection()).reshape(3, 3)
    if not np.allclose(direction, np.diag([-1, 1, -1]), rtol=0, atol=1e-6):
        raise ValueError("Expected the cardinal native Waxholm Space MRI grid.")
    lps = np.eye(4)
    lps[:3, :3], lps[:3, 3] = direction, mri.GetOrigin()
    ras = np.diag([-1, -1, 1, 1]) @ lps
    return (sitk.GetArrayFromImage(mri), sitk.GetArrayFromImage(ids), np.array(mri.GetSpacing()),
            dict(reference="Native Waxholm Space SD rat T2-star v1.01, annotation v4",
                 orientation="RPI", oriented_mm_to_native_ras_mm=ras.tolist(),
                 pitch_um_xyz=(np.array(mri.GetSpacing())*1000).tolist(),
                 midsagittal_x_mm=-ras[0, 3]/ras[0, 0]))


def _metric_band(mask, pitch):
    # Include 0.5 mm of surrounding background along each axis so the
    # optimizer samples the outer brain boundary even near a truncated cortex.
    size = 2 * np.ceil(.5 / np.asarray(pitch)[::-1]).astype(int) + 1
    return ndimage.maximum_filter(mask, size=tuple(size), mode="constant", cval=0)


def orient_atlas(array, axes):
    """Each signed entry names the input TIFF array axis (1,2,3) for output Z,Y,X."""
    if sorted(abs(i) for i in axes) != [1, 2, 3]:
        raise ValueError("Atlas orientation must be a signed permutation of 1,2,3.")
    ordered = array.transpose([abs(i) - 1 for i in axes])
    return ordered[tuple(slice(None, None, 1 if i > 0 else -1) for i in axes)]


def _image(array, spacing, origin):
    image = sitk.GetImageFromArray(np.ascontiguousarray(array))
    image.SetSpacing(tuple(spacing))
    image.SetOrigin(tuple(origin))
    return image


def _foreground(array):
    # Estimate the gross tissue silhouette at a reduced resolution. Fill enclosed
    # dark anatomy. A user mask can further exclude known missing or damaged tissue.
    small = np.log1p(array[::4, ::4, ::4].astype(np.float32))
    smooth = ndimage.gaussian_filter(small, 1)
    ids, number = ndimage.label(smooth > threshold_otsu(smooth))
    if not number:
        raise ValueError("No tissue foreground in the registration image.")
    largest = ids == (1 + np.argmax(np.bincount(ids.ravel())[1:]))
    padded = np.pad(largest, 2, mode="edge")
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(padded, iterations=2))[2:-2, 2:-2, 2:-2]
    # The sample grid uses indices 0,4,8,..., independent of odd image dimensions.
    mapping = [np.minimum((np.arange(n) + 2) // 4, m - 1) for n, m in zip(array.shape, mask.shape)]
    return mask[np.ix_(*mapping)]


def _prepare_image(array, mask):
    sample = array[::4, ::4, ::4][mask[::4, ::4, ::4]]
    lo, hi = np.percentile(sample, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("Insufficient tissue contrast for registration.")
    values = np.clip(array.astype(np.float32), lo, hi)
    values -= lo
    values *= 254 / (hi - lo)
    values += 1
    values[~mask] = 0
    return values.astype(np.uint8)


def _moments(mask, pitch, origin):
    coords = np.stack(np.nonzero(mask[::4, ::4, ::4]))[::-1] * 4
    if coords.shape[1] == 0:
        raise ValueError("The registration domain has no sampled tissue.")
    return origin + coords.mean(axis=1) * pitch, coords.std(axis=1) * pitch


def hemisphere_xy(shape_zyx, pitch, origin, midline_yx, side):
    """Selected YX half-plane per coronal section, in oriented physical mm."""
    knots = np.asarray(midline_yx, dtype=float)
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2 or
            not np.isfinite(knots).all() or not np.all(np.diff(knots[:, 0]) > 0)):
        raise ValueError("Midline needs two or more ordered finite (Y, X) points in mm.")
    y = origin[1] + np.arange(shape_zyx[1]) * pitch[1]
    x = origin[0] + np.arange(shape_zyx[2]) * pitch[0]
    if not np.all((knots[:, 1] > x[0]) & (knots[:, 1] < x[-1])):
        raise ValueError("Midline X outside the physical image grid.")
    mid = np.interp(y, knots[:, 0], knots[:, 1])
    if side == "high-x":
        return x >= mid[:, None]
    if side == "low-x":
        return x < mid[:, None]
    raise ValueError("Hemisphere side must be high-x or low-x.")


def _parameters(stage):
    transform = {"rigid": "EulerTransform", "affine": "AffineTransform", "bspline": "BSplineTransform"}[stage]
    props = {
        "FixedImageDimension": 3, "MovingImageDimension": 3,
        "FixedInternalImagePixelType": '"float"', "MovingInternalImagePixelType": '"float"',
        "Registration": '"MultiResolutionRegistration"', "Transform": f'"{transform}"',
        "Metric": '"AdvancedMattesMutualInformation"', "Optimizer": '"AdaptiveStochasticGradientDescent"',
        "Interpolator": '"LinearInterpolator"', "ResampleInterpolator": '"FinalLinearInterpolator"',
        "Resampler": '"DefaultResampler"', "ImageSampler": '"RandomCoordinate"',
        "FixedImagePyramid": '"FixedRecursiveImagePyramid"', "MovingImagePyramid": '"MovingRecursiveImagePyramid"',
        "NumberOfResolutions": 3, "ImagePyramidSchedule": "4 4 4 2 2 2 1 1 1",
        "MaximumNumberOfIterations": 320, "NumberOfSpatialSamples": 8192,
        "NumberOfHistogramBins": 32, "NewSamplesEveryIteration": '"true"',
        "MaximumNumberOfSamplingAttempts": 8, "AutomaticScalesEstimation": '"true"',
        "AutomaticTransformInitialization": '"false"', "HowToCombineTransforms": '"Compose"',
        "ErodeMask": '"false"', "WriteResultImage": '"false"' if stage == "rigid" else '"true"',
        "ResultImagePixelType": '"unsigned char"', "ResultImageFormat": '"mhd"',
        "UseDirectionCosines": '"true"', "RandomSeed": 121212,
    }
    if stage == "bspline":
        props.update(FinalGridSpacingInPhysicalUnits=2.0, GridSpacingSchedule="4 2 1",
                     Registration='"MultiMetricMultiResolutionRegistration"',
                     Metric='"AdvancedMattesMutualInformation" "TransformBendingEnergyPenalty"',
                     Metric0Weight=1, Metric1Weight=1)
    return "".join(f"({k} {v})\n" for k, v in props.items())


def read_label_names(path):
    names = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r'^\s*(\d+)\s+[^#]*?"([^"]+)"', line)
        if match:
            names[int(match[1])] = match[2]
    if not names:
        raise ValueError("Expected an ITK-SNAP .label table with integer IDs and quoted names.")
    return names


def _run(args, log):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([str(a) for a in args], stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Registration program exited {result.returncode}. See {log}")


def _save_array(path, array):
    with path.open("wb") as file:
        np.save(file, array, allow_pickle=False)


def fit_atlas(ims, template, annotation, label_table, output, elastix, *, channel, level=2,
              atlas_axes=(3, 2, 1), atlas_pitch_um=25.0, threads=8, valid_mask=None, refine=True,
              hemisphere=None, waxholm=False, screen_right=None, anterior_at_high_y=False):
    """Write an independent run. The manifest is published after all stages succeed."""
    ims = ims_path(Path(ims)).resolve()
    output, template, annotation = (Path(p).resolve() for p in (output, template, annotation))
    elastix = Path(elastix).resolve()
    transformix = elastix.with_name("transformix" + elastix.suffix)
    if not elastix.is_file() or not transformix.is_file():
        raise FileNotFoundError("Select an elastix binary with transformix alongside it.")
    if atlas_pitch_um <= 0 or not np.isfinite(atlas_pitch_um) or threads < 1:
        raise ValueError("Atlas pitch and thread count must be positive.")
    names = read_label_names(label_table)
    if anterior_at_high_y and not waxholm:
        raise ValueError("Anterior-at-high-Y requires the native Waxholm RPI atlas.")
    domain = None
    if screen_right is not None and (not waxholm or hemisphere is not None):
        raise ValueError("A screen-right specimen midline requires native Waxholm without another hemisphere mask.")
    if waxholm and hemisphere is not None:
        raise ValueError("Use the native Waxholm midline with the screen-right option.")
    if hemisphere is not None:
        domain = json.loads(Path(hemisphere).read_text(encoding="utf-8-sig"))
        if not isinstance(domain, dict) or not {"side", "specimen_midline_yx_mm", "atlas_midline_yx_mm"} <= domain.keys():
            raise ValueError("Hemisphere JSON requires side and both specimen and atlas midlines.")
    output.mkdir(parents=True, exist_ok=False)
    work = output / "inputs"
    work.mkdir()
    with h5py.File(ims, "r") as file:
        vol = ImsVolume(file, level)
        if not vol.calibrated or channel not in vol.labels:
            raise ValueError("A calibrated IMS and an existing channel are required.")
        voxels = vol.datasets[channel][tuple(slice(0, n) for n in vol.shape_zyx)]
        fixed_pitch = vol.pitch / 1000
        fixed_origin = vol.bounds[:, 0] / 1000 + fixed_pitch / 2
        specimen = dict(name=ims.name, bytes=ims.stat().st_size, native_xyz=vol.native_xyz,
                        bounds_um=vol.bounds.tolist(), channel=channel, channel_label=vol.labels[channel],
                        level=level, grid_xyz=vol.size_xyz.tolist(), path=str(ims))
        if screen_right is not None:
            marks = json.loads(Path(screen_right).read_text(encoding="utf-8-sig"))
            lines = validate_midline(marks, vol)
            domain = dict(side="high-x", specimen_midline=marks, atlas_plane="native WHS RAS X = 0 mm")
    mask = _foreground(voxels)
    if valid_mask is not None:
        supplied = np.load(valid_mask, mmap_mode="r", allow_pickle=False)
        if supplied.shape != mask.shape or supplied.dtype != np.bool_:
            raise ValueError("The valid mask must be a boolean NPY on the fixed registration ZYX grid.")
        mask &= supplied
        if not mask.any():
            raise ValueError("The supplied mask excludes all specimen tissue.")
    fixed_file, fixed_mask = work / "specimen.mhd", work / "observed.mhd"
    # Keep the original tissue intensities across the midline for interpolation.
    # Restrict the sampled domain separately, without creating an artificial dark edge.
    sitk.WriteImage(_image(_prepare_image(voxels, mask), fixed_pitch, fixed_origin), str(fixed_file))
    sampling = _metric_band(mask, fixed_pitch) if waxholm else mask
    if waxholm and valid_mask is not None:
        sampling &= supplied
    if domain:
        half = (right_domain(mask.shape, fixed_pitch, fixed_origin, lines) if waxholm else
                hemisphere_xy(mask.shape, fixed_pitch, fixed_origin, domain["specimen_midline_yx_mm"], domain["side"]))
        mask &= half
        sampling &= half
        del half
    _save_array(output / "observed.npy", mask)
    if not mask.any():
        raise ValueError("The supplied mask excludes all specimen tissue.")
    fixed_center, fixed_spread = _moments(mask, fixed_pitch, fixed_origin)
    if np.any(fixed_spread <= 0):
        raise ValueError("Need observed tissue spanning all three dimensions.")
    sitk.WriteImage(_image(sampling.astype(np.uint8), fixed_pitch, fixed_origin), str(fixed_mask))
    del voxels, mask, sampling

    # The two PRA TIFFs share an index grid. Explicit reorientation applies to both.
    if waxholm:
        atlas, labels, pitch, atlas_meta = read_waxholm(template, annotation)
    else:
        atlas = orient_atlas(tifffile.imread(template), atlas_axes)
        labels = orient_atlas(tifffile.imread(annotation), atlas_axes)
        pitch = np.full(3, atlas_pitch_um / 1000)
        atlas_meta = dict(tiff_axes_for_zyx=atlas_axes, pitch_um=atlas_pitch_um)
    if atlas.shape != labels.shape or atlas.ndim != 3:
        raise ValueError("Atlas template and labels must share one 3D grid.")
    origin = np.zeros(3)
    # Validate the float-valued TIFF in slabs before converting region IDs.
    present = set()
    for slab in labels:
        if not np.isfinite(slab).all() or slab.min() < 0 or slab.max() > 65535 or np.any(slab != np.floor(slab)):
            raise ValueError("Invalid atlas label values.")
        present.update(np.unique(slab).tolist())
    missing = present - {0} - set(names)
    if missing:
        raise ValueError(f"IDs absent from the supplied label table: {sorted(missing)}")
    atlas_mask = ndimage.binary_fill_holes(labels > 0) if waxholm else _foreground(atlas)
    moving_file, label_file = work / "atlas.mhd", work / "atlas_labels.mhd"
    sitk.WriteImage(_image(_prepare_image(atlas, atlas_mask), pitch, origin), str(moving_file))
    label_ids = labels.astype(np.uint16)
    moving_mask_args = []
    if waxholm or domain:
        sampling = _metric_band(atlas_mask, pitch) if waxholm else atlas_mask
    if domain:
        half = (np.arange(atlas.shape[2]) * pitch[0] >= atlas_meta["midsagittal_x_mm"] if waxholm else
                hemisphere_xy(atlas.shape, pitch, origin, domain["atlas_midline_yx_mm"], domain["side"]))
        atlas_mask &= half
        sampling &= half
        label_ids *= half
    if waxholm or domain:
        mask_file = work / "atlas-metric-mask.mhd"
        sitk.WriteImage(_image(sampling.astype(np.uint8), pitch, origin), str(mask_file))
        moving_mask_args = ["-mMask", mask_file]
        del sampling
    if not atlas_mask.any():
        raise ValueError("Selected atlas domain contains no tissue.")
    moving_center, moving_spread = _moments(atlas_mask, pitch, origin)
    if np.any(moving_spread <= 0):
        raise ValueError("Need atlas tissue spanning all three dimensions.")
    sitk.WriteImage(_image(label_ids, pitch, origin), str(label_file))
    del label_ids
    del labels, atlas, atlas_mask
    # Axis-aligned foreground moments initialize scale and translation ahead of MI optimization.
    scale = moving_spread / fixed_spread
    signs = np.array([1, -1 if anterior_at_high_y else 1, 1])
    coefficients = np.r_[np.diag(scale*signs).ravel(), moving_center - fixed_center]
    previous = work / "initial.txt"
    previous.write_text('\n'.join([
        '(Transform "AffineTransform")', '(NumberOfParameters 12)',
        '(TransformParameters ' + ' '.join(map(str, coefficients)) + ')',
        '(CenterOfRotationPoint ' + ' '.join(map(str, fixed_center)) + ')',
        '(InitialTransformParameterFileName "NoInitialTransform")',
        '(HowToCombineTransforms "Compose")', '(FixedImageDimension 3)',
        '(MovingImageDimension 3)', '(UseDirectionCosines "true")', '',
    ]), encoding="ascii")
    stages = ["rigid", "affine"] + (["bspline"] if refine else [])
    available = {}
    for stage in stages:
        folder = output / stage
        folder.mkdir()
        params = folder / "parameters.txt"
        params.write_text(_parameters(stage), encoding="ascii")
        _run([elastix, "-f", fixed_file, "-fMask", fixed_mask, "-m", moving_file, *moving_mask_args, "-p", params,
              "-t0", previous, "-out", folder, "-threads", threads], folder / "registration.log")
        previous = folder / "TransformParameters.0.txt"
        if stage == "rigid":
            continue
        label_dir = folder / "label-resample"
        label_dir.mkdir()
        # Nearest-neighbor label interpolation with an unsigned integer output grid.
        rules = previous.read_text()
        for key, value in (("ResampleInterpolator", '"FinalNearestNeighborInterpolator"'),
                           ("ResultImagePixelType", '"unsigned short"')):
            rules, count = re.subn(rf"(?m)^\({key}\s+[^)]+\)", f"({key} {value})", rules)
            if count != 1:
                raise ValueError(f"Missing or duplicated elastix setting {key}.")
        label_params = folder / "label-transform.txt"
        label_params.write_text(rules, encoding="utf-8")
        _run([transformix, "-in", label_file, "-tp", label_params, "-out", label_dir,
              "-threads", threads], label_dir / "resample.log")
        result = sitk.ReadImage(str(label_dir / "result.mhd"))
        if (tuple(result.GetSize()) != tuple(specimen["grid_xyz"]) or
                not np.allclose(result.GetSpacing(), fixed_pitch) or not np.allclose(result.GetOrigin(), fixed_origin)):
            raise ValueError("Resampled atlas does not match the specimen grid.")
        array = sitk.GetArrayViewFromImage(result)
        if domain or waxholm:
            array = np.where(np.load(output / "observed.npy", mmap_mode="r"), array, np.uint16(0))
        _save_array(folder / "labels.npy", array)
        available[stage] = f"{stage}/labels.npy"
    def fingerprint(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024**2), b""):
                digest.update(chunk)
        return digest.hexdigest()
    specimen["sha256"] = fingerprint(ims)
    manifest = dict(specimen=specimen, atlas=dict(template=str(template), annotation=str(annotation),
                    table=str(Path(label_table).resolve()), template_sha256=fingerprint(template),
                    annotation_sha256=fingerprint(annotation), table_sha256=fingerprint(label_table),
                    **atlas_meta),
                    metric_collar_mm_per_axis=.5 if waxholm else 0,
                    transform_direction="specimen mm to reoriented atlas mm for pull resampling",
                    fixed_origin_mm=fixed_origin.tolist(), fixed_spacing_mm=fixed_pitch.tolist(),
                    initial_specimen_to_atlas_axis_signs_xyz=signs.tolist(),
                    foreground_scale_xyz=scale.tolist(), valid_mask=str(valid_mask) if valid_mask else None,
                    hemisphere="physical specimen laterality unverified", hemisphere_domain=domain,
                    labels=available, names=names,
                    elastix_version=subprocess.check_output([str(elastix), "--version"], text=True).strip())
    temp = output / "registration.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temp, output / "registration.json")
    return output / "registration.json"
