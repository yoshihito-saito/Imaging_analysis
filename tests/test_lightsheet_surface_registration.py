import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
import tifffile

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")
from lightsheet.surface_registration import (
    _residual_parameters, affine_from_specimen, fit, read_support, tissue_distance, training_planes,
)
from lightsheet.surface_registration_qc import evaluate, landmark_errors_um, plane_scores, wall_errors_um


def test_pull_affine_includes_orientation_spacing_and_first_voxel():
    geometry = dict(fitted_shape_zyx=[7,11,13], fitted_pitch_um=50,
                    fitted_first_center_um_xyz=[120,230,340])
    matrix = np.eye(4)
    matrix[2,0] = .2
    matrix[:3,3] = [.3,-.5,1.1]
    p = np.array([.12,.23,.34]) + .05*np.array([3,7,5])
    # SPL in ZYX -> ASR as (reversed Y, Z, reversed X).
    expected = (matrix @ np.array([.15,.25,.45,1]))[:3]
    np.testing.assert_allclose(affine_from_specimen(geometry,"spl",matrix).TransformPoint(p),expected)
    with pytest.raises(ValueError,match="origin"):
        affine_from_specimen(geometry,"apa",matrix)


def test_distance_and_withheld_values():
    mask = np.zeros((11,12,13), dtype=bool)
    mask[2:9,2:10,2:11] = True
    mask[5,5,5] = False
    distance = tissue_distance(mask,.2)
    assert distance[5,5,5] > 0 and distance[1,5,5] == pytest.approx(-.2)
    assert distance[2,5,5] == pytest.approx(.2)
    y = np.arange(18)*.1
    keep, source = training_planes(y,[.8])
    assert np.array_equal(keep,np.abs(y-.8)>.35)
    assert np.all(keep[source])
    np.testing.assert_equal(source[keep],np.flatnonzero(keep))
    with pytest.raises(ValueError,match="outside"):
        training_planes(y,[4])


def test_identical_silhouettes_and_missing_internal_regions():
    labels = np.zeros((35,48),"u2")
    labels[3:31,6:43] = 67
    scores = plane_scores(labels,labels>0,labels,.04)
    assert scores["outer_median_mm"] == scores["outer_p95_mm"] == 0
    assert scores["internal"]["dentate_gyrus"]["gradient_percentile"] is None


def test_native_tissue_mask_and_metric_collar_are_distinct(tmp_path):
    path = tmp_path/"observed.npy"
    mask = np.zeros((7,8,9),bool)
    mask[3,2,6]=True
    np.save(path,mask)
    geometry=dict(ims="q.ims",native_shape_xyz=[9,8,7],native_outer_bounds_um_xyz=[[0,900],[0,800],[0,700]])
    record=dict(specimen=dict(name="q.ims",native_xyz=[9,8,7],bounds_um=geometry["native_outer_bounds_um_xyz"],
                              grid_xyz=[9,8,7]), fixed_spacing_mm=[.1]*3,fixed_origin_mm=[.05]*3)
    (tmp_path/"registration.json").write_text(json.dumps(record))
    image=read_support(path,geometry)
    assert image[6,2,3]==1 and image.GetOrigin()==(.05,)*3
    with pytest.raises(ValueError,match="collar"):
        read_support(tmp_path/"inputs/observed.mhd",geometry)
    with pytest.raises(ValueError,match="acquisition"):
        read_support(path,dict(geometry,ims="other.ims"))


def test_surface_distance_metric_weight():
    assert "(Metric1Weight 6.0)" in _residual_parameters()


def test_direct_anatomical_distance_uses_transform_direction_and_plane_units():
    pull = sitk.TranslationTransform(3, [.15, -.2, .3])
    got = landmark_errors_um([[1, 2, 3]], [[1.15, 1.8, 3.2]], pull)
    np.testing.assert_allclose(got, [100])
    patch = np.zeros((9, 13), bool)
    patch[2:7, 3:9] = True
    assert wall_errors_um(patch, [[3, 8], [4, 10]], .05) == [0, 100]
    assert wall_errors_um(~np.ones_like(patch), [[4, 10]], .05) == [None]


def test_known_3d_warp_through_cli_inputs(tmp_path):
    exe = os.getenv("ELASTIX_EXECUTABLE")
    if not exe:
        pytest.skip("Set ELASTIX_EXECUTABLE to run the end-to-end synthetic warp.")
    parent = tmp_path/"parent"
    native=parent/"brainreg/niftyreg"
    native.mkdir(parents=True)
    shape = (57,69,75)
    p=.16
    z,y,x=np.indices(shape,dtype=float)
    radius = ((z-26)/21)**2 + ((y-34)/27)**2 + ((x-35)/28)**2
    labels = np.where(radius<1,4,0).astype("u2")
    labels[(radius<.6) & (z<26)] = 96
    labels[(radius<.55) & (x>37) & (z>=26)] = 67
    mri = np.where(labels,900+700*(1-radius)+250*(labels==96)+300*(labels==67)
                   +80*np.cos(x/3)+65*np.cos(y/3),0).astype("u2")
    def image(arr, nifti=False):
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing([p]*3)
        if nifti:
            im.SetDirection(np.diag([-1.,-1.,1.]).ravel())
        return im
    for name,data in (("annotations",labels),("brain_filtered",mri)):
        sitk.WriteImage(image(data,True),str(native/(name+".nii")))
    np.savetxt(native/"affine_matrix.txt",np.eye(4))
    dx = 3.4 + 1.8*np.sin((y-34)/14)
    coords = (z,y,x+dx)
    truth = ndimage.map_coordinates(labels,coords,order=0,prefilter=False)
    signal = ndimage.map_coordinates(mri,coords,order=1,prefilter=False)
    tifffile.imwrite(parent/"structural.tiff",signal,photometric="minisblack")
    tifffile.imwrite(parent/"comparison.tiff",labels,photometric="minisblack")
    mask = parent/"observed.mha"
    sitk.WriteImage(image((truth>0).astype("u1")),str(mask))
    record=dict(status="complete",atlas_source=dict(excluded_id=76),orientation_zyx="rsa",
                labels_in_specimen="comparison.tiff",
                geometry=dict(fitted_shape_zyx=list(shape),fitted_first_center_um_xyz=[0]*3,
                              fitted_pitch_um=1000*p))
    (parent/"registration.json").write_text(json.dumps(record))
    out=tmp_path/"fitted"
    result = fit(parent,out,mask,Path(exe),holdout_y=[p*34],threads=2)
    got=tifffile.imread(result)
    # Known 3D internal displacements, sampled on a withheld plane and on either side.
    transform=sitk.ReadTransform(str(out/"specimen_to_atlas.h5"))
    errors,baseline=[],[]
    for zz,yy,xx in ((20,17,28),(30,34,45),(34,50,29),(22,42,45)):
        point=p*np.array([xx,yy,zz])
        known=point+np.array([p*dx[zz,yy,xx],0,0])
        errors.append(np.linalg.norm(np.asarray(transform.TransformPoint(point))-known))
        baseline.append(np.linalg.norm(point-known))
    assert np.median(errors)<np.median(baseline)
    assert np.mean(got[:,34,:]!=truth[:,34,:])<np.mean(labels[:,34,:]!=truth[:,34,:])
    assert set(np.unique(got)) == {0,4,67,96}
    assert json.loads((out/"registration.json").read_text())["residual_jacobian_min"]>0
    qc = evaluate(out, tmp_path/"comparison", save_affine=True)
    assert qc["candidate"] == "surface"
    exported = tmp_path/"comparison"/"affine"
    manifest = json.loads((exported/"registration.json").read_text())
    np.testing.assert_array_equal(tifffile.imread(exported/manifest["labels_in_specimen"]), labels)
