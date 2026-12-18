"""Refine the observed lateral displacement where caudate-putamen borders CSF."""
import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from .surface_registration import _support_image, canonical_image, sample, save_json


def dark_edge(profile, pitch):
    """Signed subvoxel offset in mm on a profile running from tissue to lumen."""
    profile = np.asarray(profile, dtype=float)
    center = (len(profile)-1)/2
    coord = (np.arange(len(profile))-center)*pitch
    if profile.ndim != 1 or not (coord[0] <= -.74 and coord[-1] >= .74):
        raise ValueError("Expected a centred optical transect spanning at least 1.48 mm.")
    reference = np.median(profile[(coord >= -.78) & (coord < -.56)])
    if not np.isfinite(profile).all() or reference <= 0:
        return None
    offsets = []
    for sigma in (.038, .072):
        values = ndimage.gaussian_filter1d(profile/reference, sigma/pitch)
        inside = np.interp(coord-.095, coord, values)
        outside = np.interp(coord+.095, coord, values)
        score = inside-outside
        allowed = (abs(coord) <= .55) & (inside > .46) & (outside < .51)
        if not allowed.any():
            return None
        k = np.argmax(np.where(allowed, score, -np.inf))
        rival = allowed & (abs(coord-coord[k]) > .22)
        if score[k] < .23 or (rival.any() and score[rival].max() >= .82*score[k]):
            return None
        curvature = 2*score[k]-score[k-1]-score[k+1]
        subvoxel = np.clip((score[k+1]-score[k-1])/(2*curvature), -.5, .5) if curvature > 0 else 0.
        offsets.append(coord[k]+pitch*subvoxel)
    return float(np.mean(offsets)) if abs(offsets[0]-offsets[1]) <= .1 else None


def detect(raw, labels, pitch):
    """Return target ZYX voxels, observed-to-atlas X shifts and constraint diagnostics."""
    if raw.shape != labels.shape or raw.ndim != 3 or not 0 < pitch <= .065:
        raise ValueError("Expected co-calibrated 3D images at 65 µm or finer.")
    step = max(1, round(.155/pitch))
    radius = int(np.ceil(.83/pitch))
    span = np.arange(-radius, radius+1)
    candidates = []
    eligible = 0
    for z in range(step, raw.shape[0]-step, step):
        for y in range(step, raw.shape[1]-step, step):
            row = labels[z,y]
            for direction in (1, -1):
                line = row if direction == 1 else row[::-1]
                # Three CSF voxels reject isolated label speckles.
                hits = np.flatnonzero((line[:-3] == 197) & (line[1:-2] == 33)
                                      & (line[2:-1] == 33) & (line[3:] == 33))
                for k in hits:
                    if k < radius+1 or k+radius+1 >= len(row):
                        continue
                    eligible += 1
                    x = k if direction == 1 else len(row)-1-k
                    # Centre samples on the same half voxel as the categorical interface.
                    xs = x+direction*span
                    local = np.median(raw[z-1:z+2,y-1:y+2,:][:,:,xs], axis=(0,1))
                    adjacent = np.median(raw[z-1:z+2,y-1:y+2,:][:,:,xs+direction], axis=(0,1))
                    offset = dark_edge(.5*(local.astype(float)+adjacent), pitch)
                    if offset is not None:
                        target = x+direction*(.5+offset/pitch)
                        candidates.append((z, y, target, -offset*direction, direction))
    values = np.asarray(candidates, dtype=float).reshape(-1, 5)
    keep = np.zeros(len(values), dtype=bool)
    if len(values):
        tree = cKDTree(values[:,:3]*pitch)
        for i, neighbours in enumerate(tree.query_ball_point(values[:,:3]*pitch, .49)):
            local = values[neighbours]
            same = local[(local[:,4] == values[i,4]) & (abs(local[:,3]-values[i,3]) <= .13)]
            # Require corroboration in both AP and DV, not repeated pixels on one line.
            keep[i] = len(same) >= 5 and np.ptp(same[:,0]) >= step and np.ptp(same[:,1]) >= step
    selected = values[keep]
    record = dict(atlas_interfaces=eligible, optical_matches=len(values), corroborated=len(selected),
                  sampling_mm=pitch*step, neighbourhood_mm=.49, consistency_mm=.13,
                  tissue_id=197, lumen_id=33)
    return selected[:,:3], selected[:,3], record


def lateral_field(shape, pitch, valid, support, points_zyx_mm, pulls_mm):
    """Kernel-average the observed lateral pulls, with compact support and a slope bound."""
    counts = np.zeros(shape, dtype="f4")
    sums = np.zeros(shape, dtype="f4")
    indices = np.rint(points_zyx_mm/pitch).astype(int)
    if len(indices) == 0:
        return np.zeros(shape, "f4"), dict(bound=0., scale=1., constraints=0)
    inside = np.all((indices >= 0) & (indices < np.asarray(shape)), axis=1)
    indices, pulls_mm = indices[inside], np.asarray(pulls_mm)[inside]
    accepted = valid[tuple(indices.T)]
    idx = tuple(indices[accepted].T)
    np.add.at(counts, idx, 1.)
    np.add.at(sums, idx, pulls_mm[accepted])
    if not accepted.any():
        return np.zeros(shape, "f4"), dict(bound=0., scale=1., constraints=0)
    sigma = .36/pitch
    density = ndimage.gaussian_filter(counts, sigma)
    lateral = ndimage.gaussian_filter(sums, sigma)/(density+.001)
    distance = pitch*ndimage.distance_transform_edt(counts == 0)
    taper = np.clip((1.35-distance)/.65, 0, 1)
    lateral *= taper*taper*(3-2*taper)
    depth = pitch*ndimage.distance_transform_edt(support & valid)
    taper = np.clip((depth-.55)/.65, 0, 1)
    lateral *= taper*taper*(3-2*taper)
    # A pure X displacement preserves orientation if 1 + d(ux)/dx > 0.
    bound = float(np.max(np.abs(np.diff(lateral, axis=2)))/pitch)
    scale = min(1., .78/max(bound, 1e-9))
    return lateral*scale, dict(bound=bound*scale, scale=scale, constraints=int(accepted.sum()))


def refine(parent, output):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    manifest = json.loads((parent/"registration.json").read_text(encoding="utf-8"))
    if (manifest["status"] != "complete" or manifest.get("validation_status") == "excluded"
            or manifest["atlas_source"]["excluded_id"] != 76 or manifest["orientation_zyx"] != "spl"):
        raise ValueError("Expected a completed native Waxholm no-76 SPL fit.")
    g = manifest["geometry"]
    pitch = g["fitted_pitch_um"]/1000
    raw = tifffile.memmap(Path(manifest["parent"])/"structural.tiff", mode="r")
    ids = tifffile.memmap(parent/manifest["labels_in_specimen"], mode="r")
    if list(raw.shape) != g["fitted_shape_zyx"]:
        raise ValueError("The fitted lattice does not match the structural volume.")
    def grid(stride):
        image = sitk.Image([(size-1)//stride+1 for size in raw.shape[::-1]], sitk.sitkUInt8)
        image.SetOrigin(np.asarray(g["fitted_first_center_um_xyz"])/1000)
        image.SetSpacing([stride*pitch]*3)
        return image
    output.mkdir(parents=True, exist_ok=False)
    rec = {k:manifest[k] for k in ("geometry","parent","observed","valid","orientation_zyx","atlas_source")}
    rec.update(status="started", refinement_parent=str(parent),
               method="local caudate–CSF optical interface; measured X component only",
               transform="parent(local(specimen XYZ mm)) to native atlas index-axis mm",
               software={"SimpleITK":sitk.Version_VersionString(), "numpy":np.__version__})
    save_json(output/"registration.json", rec)
    try:
        points, moves, rec["detection"] = detect(raw, ids, pitch)
        np.savez_compressed(output/"wall-observations.npz", target_zyx_vox=points, pull_x_mm=moves)
        stride = 3
        work = grid(stride)
        observed = _support_image(rec["observed"], work, g)
        support = np.stack([ndimage.binary_fill_holes(plane) for plane in observed.swapaxes(0,1)], axis=1)
        valid = _support_image(rec["valid"], work, g) if rec["valid"] else np.ones_like(support)
        field, rec["field"] = lateral_field(support.shape, pitch*stride, valid, support, points*pitch, moves)
        if rec["field"]["constraints"] == 0:
            rec["status"] = "no_supported_sites"
            return rec
        components = np.zeros((*field.shape,3), dtype="f8")
        components[...,0] = field
        image = sitk.GetImageFromArray(components, isVector=True)
        image.CopyInformation(work)
        pull = sitk.CompositeTransform([sitk.ReadTransform(str(parent/"specimen_to_atlas.h5")),
                                        sitk.DisplacementFieldTransform(image)])
        pull.FlattenTransform()
        source = canonical_image(Path(rec["parent"])/"brainreg/niftyreg/annotations.nii", pitch)
        warped = sample(source, grid(1), pull, categorical=True)
        labels = sitk.GetArrayViewFromImage(warped)
        if not labels.any() or (labels == 76).any():
            raise ValueError("Invalid output label field.")
        name = "registered_atlas_original_orientation.tiff"
        tifffile.imwrite(output/name, labels, photometric="minisblack")
        sitk.WriteTransform(pull, str(output/"specimen_to_atlas.h5"))
        rec.update(status="complete", labels_in_specimen=name, label_interpolation="single nearest neighbour")
    except Exception as exc:
        rec.update(status="failed", error=str(exc))
        raise
    finally:
        save_json(output/"registration.json", rec)
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = refine(args.parent, args.output)
    print(json.dumps({k:result.get(k) for k in ("status","detection","field")}))
