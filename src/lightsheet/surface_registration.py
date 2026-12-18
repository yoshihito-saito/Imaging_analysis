"""Fit a surface- and intensity-constrained 3D residual from an existing WHS affine."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy import ndimage
import SimpleITK as sitk
import tifffile

from .atlas_registration import _image, _run


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def affine_from_specimen(geometry, orientation, nifty_matrix):
    """Pull specimen XYZ mm to brainreg atlas ASR index-axis mm (voxel centres)."""
    shape = np.array(geometry["fitted_shape_zyx"])[::-1]
    pitch = geometry["fitted_pitch_um"] / 1000
    first = np.array(geometry["fitted_first_center_um_xyz"]) / 1000
    frame = np.eye(4)
    frame[:3] = 0
    orientation = orientation.lower()
    if len(orientation) != 3 or any(sum(c in s for c in orientation) != 1 for s in ("ap","si","rl")):
        raise ValueError("Invalid anatomical origin code for specimen ZYX.")
    for axis, (positive, opposite) in enumerate(zip("asr", "pil")):
        j = next(i for i, c in enumerate(orientation[::-1]) if c in (positive, opposite))
        sign = 1 if orientation[::-1][j] == positive else -1
        frame[axis, j] = sign
        frame[axis, 3] = -sign * first[j] + ((shape[j]-1)*pitch if sign < 0 else 0)
    matrix = np.asarray(nifty_matrix) @ frame
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix[3], [0,0,0,1]):
        raise ValueError("Invalid NiftyReg affine.")
    t = sitk.AffineTransform(3)
    t.SetMatrix(matrix[:3,:3].ravel().tolist())
    t.SetTranslation(matrix[:3,3].tolist())
    return t


def canonical_image(path, pitch):
    """Read the axis-aligned NIfTI written by brainreg, in its index-axis mm convention."""
    im = sitk.ReadImage(str(path))
    if (im.GetDimension() != 3 or not np.allclose(im.GetOrigin(), 0)
            or not np.allclose(im.GetDirection(), np.diag([-1,-1,1]).ravel())
            or not np.allclose(im.GetSpacing(), pitch)):
        raise ValueError(f"Unexpected brainreg NIfTI physical grid in {path}.")
    im.SetDirection(np.eye(3).ravel().tolist())
    return im


def sample(image, grid, transform=None, *, categorical=False):
    return sitk.Resample(image, grid, transform if transform is not None else sitk.Transform(3, sitk.sitkIdentity),
                         sitk.sitkNearestNeighbor if categorical else sitk.sitkLinear, 0,
                         image.GetPixelID() if categorical else sitk.sitkFloat32)


def tissue_distance(mask, pitch, band=1.0):
    """Signed distance (positive inside) in band units, saturated beyond the physical band."""
    if not mask.any() or mask.all():
        raise ValueError("Need tissue and background to estimate the external surface.")
    mask = ndimage.binary_fill_holes(mask)
    dist = ndimage.distance_transform_edt(mask, sampling=pitch) - ndimage.distance_transform_edt(~mask, sampling=pitch)
    return np.clip(dist/band, -1, 1).astype("f4")


def training_planes(y_mm, holdout_y):
    keep = np.ones(len(y_mm), dtype=bool)
    for y in holdout_y:
        chosen = np.abs(y_mm-y) <= .35
        if not chosen.any():
            raise ValueError(f"Held-out Y {y} mm lies outside the working grid.")
        keep &= ~chosen
    if not keep.any():
        raise ValueError("No remaining training planes.")
    nearest = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)[0]
    return keep, nearest


def _intensity(data, mask):
    low, high = np.percentile(data[mask], [1,99.5])
    if not high > low:
        raise ValueError("Insufficient tissue intensity contrast.")
    return (np.clip((data-low)/(high-low), 0, 1)).astype("f4")


def _residual_parameters():
    # Distances are in units of the 1 mm capture band. Shape and MI use separate samples.
    return """(FixedImageDimension 3)
(MovingImageDimension 3)
(Registration "MultiMetricMultiResolutionRegistration")
(Transform "BSplineTransform")
(HowToCombineTransforms "Compose")
(Metric "AdvancedMattesMutualInformation" "AdvancedMeanSquares" "TransformBendingEnergyPenalty")
(Metric0Weight 1.0)
(Metric1Weight 6.0)
(Metric2Weight 1.0)
(Optimizer "AdaptiveStochasticGradientDescent")
(NumberOfResolutions 3)
(FixedImagePyramid "FixedRecursiveImagePyramid" "FixedRecursiveImagePyramid" "FixedRecursiveImagePyramid")
(MovingImagePyramid "MovingRecursiveImagePyramid" "MovingRecursiveImagePyramid" "MovingRecursiveImagePyramid")
(ImagePyramidSchedule 4 4 4 2 2 2 1 1 1)
(Interpolator "LinearInterpolator" "LinearInterpolator" "LinearInterpolator")
(ImageSampler "RandomCoordinate" "RandomCoordinate" "RandomCoordinate")
(NumberOfSpatialSamples 8192)
(NumberOfHistogramBins 32)
(NumberOfSamplesForExactGradient 20000)
(MaximumNumberOfIterations 240)
(MaximumNumberOfSamplingAttempts 8)
(NewSamplesEveryIteration "true")
(FinalGridSpacingInPhysicalUnits 2.0)
(GridSpacingSchedule 4 2 1)
(BSplineTransformSplineOrder 3)
(AutomaticScalesEstimation "true")
(ErodeMask "false")
(UseDirectionCosines "true")
(RandomSeed 121212)
(Resampler "DefaultResampler")
(ResampleInterpolator "FinalLinearInterpolator")
(WriteResultImage "false")
"""


def load_residual(path):
    values = dict(re.findall(r"^\((\w+) (.*?)\)$", path.read_text().strip(), re.MULTILINE))
    if values["Transform"] != '"BSplineTransform"' or values["BSplineTransformSplineOrder"] != "3":
        raise ValueError("Expected a cubic elastix B-spline.")
    params = lambda key: list(map(float, values[key].split()))
    if not np.allclose(params("GridDirection"), np.eye(3).ravel()):
        raise ValueError("Expected a specimen-aligned spline grid.")
    residual = sitk.BSplineTransform(3,3)
    residual.SetFixedParameters(params("GridSize")+params("GridOrigin")+params("GridSpacing")+params("GridDirection"))
    residual.SetParameters(params("TransformParameters"))
    return residual


def read_support(path, geometry):
    path = Path(path)
    if path.name == "observed.mhd" and path.parent.name == "inputs" and (path.parent.parent/"registration.json").is_file():
        raise ValueError("This legacy observed.mhd is a metric collar. Use the fit's observed.npy tissue silhouette.")
    if path.suffix.lower() == ".npy":
        record = json.loads((path.parent/"registration.json").read_text(encoding="utf-8"))
        data = np.load(path,mmap_mode="r",allow_pickle=False)
        meta = record["specimen"]
        if (meta["name"] != Path(geometry["ims"]).name or list(meta["native_xyz"]) != geometry["native_shape_xyz"]
                or not np.allclose(meta["bounds_um"],geometry["native_outer_bounds_um_xyz"])
                or list(data.shape[::-1]) != meta["grid_xyz"] or data.dtype != np.bool_):
            raise ValueError("Tissue-mask acquisition or recorded ZYX grid differs from the specimen.")
        return _image(data.astype("u1"),record["fixed_spacing_mm"],record["fixed_origin_mm"])
    return sitk.ReadImage(str(path))


def _support_image(path, grid, geometry):
    image = read_support(path, geometry)
    if (image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or
            not np.allclose(image.GetDirection(), np.eye(3).ravel())):
        raise ValueError("Support mask must be a calibrated specimen XYZ image.")
    for corner in (grid.GetOrigin(), grid.TransformIndexToPhysicalPoint([v-1 for v in grid.GetSize()])):
        index = np.asarray(image.TransformPhysicalPointToContinuousIndex(corner))
        if np.any(index < -0.501) or np.any(index > np.array(image.GetSize())-.499):
            raise ValueError("Support mask physical bounds do not cover the registration grid.")
    return sitk.GetArrayFromImage(sample(image, grid, categorical=True)) != 0


def fit(parent, output, observed, elastix, *, valid=None, holdout_y=(), threads=8):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    previous = json.loads((parent/"registration.json").read_text(encoding="utf-8"))
    if previous["status"] != "complete" or previous["atlas_source"]["excluded_id"] != 76:
        raise ValueError("Expected a completed native WHS v4 run with ID 76 excluded.")
    g = previous["geometry"]
    pitch = g["fitted_pitch_um"]/1000
    origin = np.array(g["fitted_first_center_um_xyz"])/1000
    initial_dir = parent/"brainreg/niftyreg"
    affine = affine_from_specimen(g, previous["orientation_zyx"], np.loadtxt(initial_dir/"affine_matrix.txt"))
    atlas = canonical_image(initial_dir/"annotations.nii", pitch)
    mri = canonical_image(initial_dir/"brain_filtered.nii", pitch)
    if mri.GetSize() != atlas.GetSize():
        raise ValueError("Atlas MRI and labels must share the same grid.")
    ch2 = tifffile.imread(parent/"structural.tiff")
    if list(ch2.shape) != g["fitted_shape_zyx"]:
        raise ValueError("Structural channel shape disagrees with recorded geometry.")
    fixed = _image(ch2, [pitch]*3, origin)
    del ch2
    # Optimize at twice the output pitch, keeping the first native voxel centre.
    step = 2*pitch
    grid = sitk.Image([int((v+1)//2) for v in fixed.GetSize()], sitk.sitkUInt8)
    grid.SetSpacing([step]*3)
    grid.SetOrigin(origin)
    tissue = _support_image(observed, grid, g)
    reliable = _support_image(valid, grid, g) if valid else np.ones(tissue.shape,bool)
    if threads < 1:
        raise ValueError("threads must be positive.")
    keep, proxy = training_planes(origin[1]+step*np.arange(tissue.shape[1]), holdout_y)
    output.mkdir(parents=True, exist_ok=False)
    work = output/"residual"
    work.mkdir()
    method = "affine plus intensity/surface 3D B-spline"
    record = dict(status="started", parent=str(parent), method=method,
                  surface_distance_weight=6.0,
                  geometry=g, orientation_zyx=previous["orientation_zyx"], atlas_source=previous["atlas_source"],
                  observed=str(Path(observed).resolve()), valid=str(Path(valid).resolve()) if valid else None,
                  holdout_y_mm=list(holdout_y), holdout_half_width_mm=.35, surface_band_mm=1.,
                  working_pitch_mm=step, surface_excluded_face_margin_mm=1., elastix=str(Path(elastix).resolve()),
                  labels_in_specimen="registered_atlas_original_orientation.tiff",
                  transform="specimen XYZ mm to brainreg atlas ASR index-axis mm; affine(residual(point))")
    save_json(output/"registration.json", record)
    try:
        # No raw held-out intensities or outline samples enter the residual features.
        tissue = tissue[:,proxy,:]
        intensity = sitk.GetArrayFromImage(sample(fixed,grid))[:,proxy,:]
        atlas_work = sitk.GetArrayFromImage(sample(atlas,grid,affine,categorical=True)) != 0
        mri_work = sitk.GetArrayFromImage(sample(mri,grid,affine))
        fixed_dist = tissue_distance(tissue,step)
        moving_dist = tissue_distance(atlas_work,step)
        # Exclude censored acquisition faces and a physical halo around known invalid areas.
        reliable[[0,-1],:,:] = False
        reliable[:,[0,-1],:] = False
        reliable[:,:,[0,-1]] = False
        safe = ndimage.distance_transform_edt(reliable,sampling=step) > 1.
        inside = tissue & reliable & keep[None,:,None]
        surface = (np.abs(fixed_dist) < 1) & safe & keep[None,:,None]
        if not surface.any() or not inside.any():
            raise ValueError("Empty intensity or trusted surface domain.")
        def write(name, data):
            sitk.WriteImage(_image(data,[step]*3,origin),str(work/(name+".mha")))
        write("fixed",_intensity(intensity,inside))
        write("moving",_intensity(mri_work,atlas_work))
        write("fixed-distance",fixed_dist)
        write("moving-distance",moving_dist)
        write("inside",inside.astype("u1"))
        write("surface",surface.astype("u1"))
        params = work/"parameters.txt"
        params.write_text(_residual_parameters(),encoding="ascii")
        cmd = [Path(elastix).resolve(), "-f0",work/"fixed.mha","-m0",work/"moving.mha",
               "-f1",work/"fixed-distance.mha","-m1",work/"moving-distance.mha",
               "-f2",work/"fixed.mha","-m2",work/"moving.mha",
               "-fMask0",work/"inside.mha","-fMask1",work/"surface.mha","-fMask2",work/"inside.mha",
               "-p",params,"-out",work,"-threads",threads]
        _run(cmd,work/"registration.log")
        residual = load_residual(work/"TransformParameters.0.txt")
        # Independently verify the elastix -> ITK transform convention before propagating IDs.
        points = np.array([grid.TransformContinuousIndexToPhysicalPoint((np.array(grid.GetSize())*f).tolist())
                           for f in ((.2,.4,.6),(.8,.65,.3),(.55,.35,.45))])
        np.savetxt(work/"check-points.txt",points,header="point\n3",comments="")
        tool = Path(elastix).resolve().with_name("transformix"+Path(elastix).suffix)
        _run([tool,"-tp",work/"TransformParameters.0.txt","-def",work/"check-points.txt","-out",work],
             work/"check-transform.log")
        mapped = re.findall(r"OutputPoint = \[([^]]+)\]",(work/"outputpoints.txt").read_text())
        np.testing.assert_allclose([residual.TransformPoint(p) for p in points],
                                   [np.fromstring(p,sep=" ") for p in mapped],rtol=0,atol=1e-4)
        transform = sitk.CompositeTransform([affine,residual])
        sitk.WriteTransform(transform,str(output/"specimen_to_atlas.h5"))
        warped = sample(atlas,fixed,transform,categorical=True)
        warped_ids = sitk.GetArrayViewFromImage(warped)
        present = np.unique(warped_ids)
        if 76 in present or not np.any(present):
            raise ValueError("Unexpected excluded label or empty result.")
        tifffile.imwrite(output/record["labels_in_specimen"],warped_ids,photometric="minisblack")
        field = sitk.TransformToDisplacementField(residual,sitk.sitkVectorFloat64,grid.GetSize(),
                                                   grid.GetOrigin(),grid.GetSpacing(),grid.GetDirection())
        jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
        record.update(status="complete", observed_region_ids=present[present!=0].tolist(),
                      residual_jacobian_min=float(jac.min()), residual_jacobian_percentiles=np.percentile(jac,[1,50,99]).tolist(),
                      nifti_affine_determinant=float(np.linalg.det(np.loadtxt(initial_dir/"affine_matrix.txt")[:3,:3])),
                      label_interpolation="single nearest-neighbour pull from native WHS annotation")
    except Exception as exc:
        record.update(status="failed",error=str(exc))
        raise
    finally:
        save_json(output/"registration.json", record)
    return output/record["labels_in_specimen"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path,help="Completed lightsheet_reg fit with its saved affine and NIfTIs.")
    parser.add_argument("output",type=Path,help="New output directory.")
    parser.add_argument("--observed",type=Path,required=True,help="Calibrated Ch2 tissue silhouette, specimen XYZ mm.")
    parser.add_argument("--elastix",type=Path,required=True)
    parser.add_argument("--valid",type=Path,help="Optional reliable acquisition domain; zero denotes missing/damaged data.")
    parser.add_argument("--holdout-y",nargs="+",type=float,default=())
    parser.add_argument("--threads",type=int,default=8)
    print(fit(**vars(parser.parse_args())))
