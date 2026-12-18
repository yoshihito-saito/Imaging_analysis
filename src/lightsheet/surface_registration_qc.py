"""Compare the affine, stock 3D fit and surface-constrained fit on reserved Ch2 planes."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
import SimpleITK as sitk
import tifffile

from .atlas_overlay import boundary_pixels
from .surface_registration import affine_from_specimen, canonical_image, read_support, sample, save_json


REGIONS = {"callosum": (67,), "dentate_gyrus": (96,), "ventricles": (33,125)}


def landmark_errors_um(specimen_xyz_mm, atlas_xyz_mm, specimen_to_atlas):
    """Euclidean 3D errors in the physical atlas frame for independently paired points."""
    specimen = np.asarray(specimen_xyz_mm, dtype=float)
    atlas = np.asarray(atlas_xyz_mm, dtype=float)
    if specimen.ndim != 2 or specimen.shape[1] != 3 or specimen.shape != atlas.shape:
        raise ValueError("Expected paired N by 3 specimen and atlas coordinates in mm.")
    if not np.isfinite(specimen).all() or not np.isfinite(atlas).all():
        raise ValueError("Landmark coordinates must be finite.")
    mapped = np.asarray([specimen_to_atlas.TransformPoint(p) for p in specimen]).reshape(-1, 3)
    return 1000 * np.linalg.norm(mapped - atlas, axis=1)


def wall_errors_um(plane_mask, zx, pitch_mm):
    """Directed distances from specimen points to a labelled in-plane inner boundary."""
    plane_mask = np.asarray(plane_mask, dtype=bool)
    wall = plane_mask & ~ndimage.binary_erosion(plane_mask)
    points = np.asarray(zx)
    if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "iu":
        raise ValueError("Expected integer Z,X plane coordinates.")
    if np.any(points < 0) or np.any(points >= plane_mask.shape):
        raise ValueError("Wall point outside the measured section.")
    if not wall.any():
        return [None] * len(points)
    distances = ndimage.distance_transform_edt(~wall, sampling=pitch_mm)
    return (1000 * distances[tuple(points.T)]).tolist()


def exterior(mask):
    groups,n = ndimage.label(mask)
    if not n:
        raise ValueError("Cannot measure an empty tissue silhouette.")
    filled = ndimage.binary_fill_holes(groups == 1 + np.argmax(np.bincount(groups.ravel())[1:]))
    edge = filled & ~ndimage.binary_erosion(filled)
    edge[[0,-1],:] = False
    edge[:,[0,-1]] = False
    return edge


def plane_scores(raw, tissue, ids, pitch, *, regions=None):
    obs, atlas = exterior(tissue), exterior(ids > 0)
    nearest = [ndimage.distance_transform_edt(~a, sampling=pitch)[b] for a,b in ((obs,atlas),(atlas,obs))]
    median, p95 = np.percentile(np.concatenate(nearest),[50,95])
    core = ndimage.binary_erosion(tissue,iterations=4)
    grad = ndimage.gaussian_gradient_magnitude(np.log1p(raw.astype("f4")),sigma=1)
    ref = np.sort(grad[core])
    internal = {}
    for name, selected in (REGIONS if regions is None else regions).items():
        edge = boundary_pixels(np.isin(ids,selected), core)
        # Compare anatomical interfaces rather than a label bordering empty atlas background.
        edge &= ndimage.binary_erosion(ids > 0)
        count = int(edge.sum())
        ranks = 100*np.searchsorted(ref,grad[edge],side="right")/max(1,len(ref))
        internal[name] = dict(pixels=count, gradient_percentile=float(np.median(ranks)) if count>=20 else None)
    return dict(outer_median_mm=float(median), outer_p95_mm=float(p95),
                labelled_area_mm2=float(np.count_nonzero(ids)*pitch**2),internal=internal)


def summarize(rows, methods=("affine","stock","surface")):
    outer = {m:{k:float(np.median([r[m][k] for r in rows])) for k in ("outer_median_mm","outer_p95_mm")}
             for m in methods}
    internal = {}
    for name in REGIONS:
        common = [r for r in rows if all(r[m]["internal"][name]["gradient_percentile"] is not None for m in methods)]
        internal[name] = dict(n=len(common),**{m:float(np.median([r[m]["internal"][name]["gradient_percentile"]
                                               for r in common])) if common else None for m in methods})
    return outer,internal


def evaluate(run, output, *, save_affine=False):
    run,output = Path(run).resolve(),Path(output).resolve()
    m = json.loads((run/"registration.json").read_text(encoding="utf-8"))
    if m["status"] != "complete" or not m["holdout_y_mm"]:
        raise ValueError("A completed fit with prespecified holdouts is required.")
    parent = Path(m["parent"])
    base = json.loads((parent/"registration.json").read_text(encoding="utf-8"))
    g = m["geometry"]
    pitch = g["fitted_pitch_um"]/1000
    first = np.array(g["fitted_first_center_um_xyz"])/1000
    native = parent/"brainreg/niftyreg"
    affine = affine_from_specimen(g,base["orientation_zyx"],np.loadtxt(native/"affine_matrix.txt"))
    atlas = canonical_image(native/"annotations.nii",pitch)
    observed = read_support(m["observed"], g)
    raw = tifffile.imread(parent/"structural.tiff")
    stock = tifffile.imread(parent/base["labels_in_specimen"])
    result = tifffile.memmap(run/m["labels_in_specimen"],mode="r")
    if m.get("surface_distance_weight", 6.0) != 6.0 or "surface_parent" in m:
        raise ValueError("Expected a surface-constrained fit for comparison with brainreg.")
    candidate = "surface"
    comparisons = {"stock": stock, candidate: result}
    if list(raw.shape)!=g["fitted_shape_zyx"] or any(raw.shape != v.shape for v in comparisons.values()):
        raise ValueError("Registration candidate, baseline and structural grids differ.")
    output.mkdir(parents=True,exist_ok=False)
    if save_affine:
        directory = output / "affine"
        directory.mkdir()
        grid = sitk.Image(list(raw.shape[::-1]), sitk.sitkUInt8)
        grid.SetSpacing([pitch] * 3)
        grid.SetOrigin(first)
        labels = sample(atlas, grid, affine, categorical=True)
        volume = sitk.GetArrayViewFromImage(labels)
        if volume.dtype.kind not in "iu" or np.any(volume == 76):
            raise ValueError("Affine export requires integer atlas labels with ID 76 excluded.")
        filename = "registered_atlas_original_orientation.tiff"
        tifffile.imwrite(directory / filename, volume, photometric="minisblack")
        sitk.WriteTransform(affine, str(directory / "specimen_to_atlas.tfm"))
        save_json(directory / "registration.json", dict(
            status="complete", method="global affine only", parent=str(parent),
            geometry=g, orientation_zyx=base["orientation_zyx"], atlas_source=base["atlas_source"],
            labels_in_specimen=filename, label_interpolation="nearest neighbour",
            transform="specimen_to_atlas.tfm: specimen XYZ mm to atlas ASR index-axis mm",
        ))
        del volume, labels
    locations = [(float(y), True) for y in m["holdout_y_mm"]]
    # Optional diagnostic section used in earlier RF005 figures is outside the holdout comparison.
    if first[1] <= 12.506 <= first[1]+(raw.shape[1]-1)*pitch:
        locations.append((12.506, False))
    tile_w,tile_h = raw.shape[2], raw.shape[0]
    header=28
    methods = ("affine", *comparisons)
    sheet=Image.new("RGB",((1+len(methods))*tile_w,len(locations)*(tile_h+header)),"#111419")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.load_default(size=16)
    rows = []
    for row,(y,held) in enumerate(locations):
        index = round((y-first[1])/pitch)
        pos = first[1]+index*pitch
        grid = sitk.Image([tile_w,1,tile_h],sitk.sitkUInt8)
        grid.SetOrigin([first[0],pos,first[2]])
        grid.SetSpacing([pitch]*3)
        tissue = sitk.GetArrayFromImage(sample(observed,grid,categorical=True))[:,0,:].astype(bool)
        ids = {"affine":sitk.GetArrayFromImage(sample(atlas,grid,affine,categorical=True))[:,0,:],
               **{name: volume[:,index,:] for name,volume in comparisons.items()}}
        ch=raw[:,index,:]
        values = dict(y_mm=float(pos),reserved=held)
        lo,hi = np.percentile(ch[tissue],[1,99])
        gray=(215*np.sqrt(np.clip((ch.astype(float)-lo)/max(hi-lo,1),0,1))).astype("u1")
        for col,(title,labels) in enumerate([("Ch2",None),*ids.items()]):
            rgb=np.repeat(gray[:,:,None],3,axis=2)
            if labels is not None:
                values[title]=plane_scores(ch,tissue,labels,pitch)
                rgb[boundary_pixels(labels,np.ones(ch.shape,bool))] = (241,175,62)
            else:
                rgb[exterior(tissue)] = (68,217,219)
            z0=row*(tile_h+header)
            draw.text((col*tile_w+5,z0+3),f"{title}   |   Y {pos:.2f} mm",fill="white",font=font)
            sheet.paste(Image.fromarray(rgb),(col*tile_w,z0+header))
        rows.append(values)
    outer,internal = summarize([r for r in rows if r["reserved"]], methods)
    shape_pass = all(outer[candidate][k]<outer["affine"][k] for k in outer[candidate])
    contrast_pass = sum(v["n"]>=2 and v[candidate]>=v["affine"] for v in internal.values())>=2
    jacobian_min = m["residual_jacobian_min"]
    jacobian_pass = jacobian_min>0 and m["nifti_affine_determinant"]>0
    report = dict(run=str(run), candidate=candidate, surface_reference=None,
                  planes=rows,outer=outer,internal=internal,
                  unit="mm",shape_pass=shape_pass,contrast_proxy_pass=bool(contrast_pass),
                  positive_sampled_jacobians=bool(jacobian_pass),
                  meets_proxy_criteria=bool(shape_pass and contrast_pass and jacobian_pass),
                  residual_jacobian_min=jacobian_min,
                  interpretation="Within-specimen held-out planes for residual only. Anatomy and affine are shared. Ch2 tissue and edge contrast are proxies, not manual landmarks.")
    sheet.save(output/"coronal-comparison.jpg",quality=94,subsampling=0)
    if not locations[-1][1]:
        sheet.crop((0, sheet.height - tile_h - header, sheet.width, sheet.height)).save(
            output / "injection-comparison.jpg", quality=94, subsampling=0)
    save_json(output/"qc.json",report)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--save-affine", action="store_true",
                        help="Also export the affine baseline as a specimen-grid label TIFF and transform.")
    args=parser.parse_args()
    report=evaluate(**vars(args))
    print(json.dumps({k:report[k] for k in ("outer","internal","residual_jacobian_min","meets_proxy_criteria")},indent=2))
