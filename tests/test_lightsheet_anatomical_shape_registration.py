import json
import numpy as np
import pytest
from scipy import ndimage

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.anatomical_shape_registration import (
    bundle_shift, incremental_flow, surface_step,
)
from lightsheet.optical_cap import end_arc, structural_tip
from lightsheet.sagittal_landmarks import landmark_field


def test_bundle_alignment_uses_evidence_from_both_sides():
    zz,yy,xx=np.indices((75,89,25))
    guide=np.array([12,44,37])
    ellipsoid=(((zz-37)/5)**2+((yy-44)/8)**2+((xx-12)/13)**2)<1
    ids=ellipsoid.astype("u1")*36
    displacement=(3,-2,0)
    target=20+80*ndimage.gaussian_filter(np.roll(ellipsoid,displacement,axis=(0,1,2)).astype("f4"),.7)
    hit=bundle_shift(target,ids,guide,(36,),.078125)
    assert hit["accepted"]
    np.testing.assert_allclose(hit["shift_zy_mm"],np.array(displacement[:2])*.078125,atol=.040)
    target[:,:,13:]=20
    assert not bundle_shift(target,ids,guide,(36,),.078125)["accepted"]


def test_surface_moves_toward_specimen_and_leaves_deep_tissue_stationary():
    z,y,x=np.indices((42,48,54))
    atlas=((z-21)**2+(y-24)**2+(x-26)**2)<16**2
    specimen=np.roll(atlas,2,axis=2)
    grid=sitk.Image([54,48,42],sitk.sitkUInt8)
    grid.SetSpacing([.16]*3)
    shift=surface_step(specimen,atlas,grid,np.ones_like(atlas))
    assert shift[21,24,43,0] < -.08
    np.testing.assert_allclose(shift[21,24,26],0)
    steps,receipt=incremental_flow(shift,grid)
    assert len(steps)>=1 and receipt["per_step_gradient_bound"]<=.70
    assert np.allclose(shift[:,:,0],0)


def test_fine_optical_arc_returns_physical_tip_and_rejects_flat_intensity():
    p=.02
    z,y=np.mgrid[:165,:185]*p
    tip=np.array([1.53,1.63])
    rz,ry=.29,.31
    ellipse=((z-tip[0])/rz)**2+((y-tip[1]-ry)/ry)**2<=1
    plane=15+90*ndimage.gaussian_filter(ellipse.astype("f4"),.8)
    guide=tip-np.array([.10,-.15])
    result=end_arc(plane,guide,[p,p],[(rz,ry)])
    assert result["accepted"]
    np.testing.assert_allclose(guide+result["delta_zy_mm"],tip,atol=.05)
    assert not end_arc(np.ones_like(plane),guide,[p,p],[(rz,ry)])["accepted"]


def test_midplane_segment_uses_its_observed_side_and_reports_unobserved_side(tmp_path):
    p=.016
    z,y,x=np.ogrid[:155,:210,:35]
    tip_z,tip_y=1.2,1.52
    rz,ry=.28,.30
    tract=(((z*p-tip_z)/rz)**2+(np.minimum(y*p-tip_y-ry,0)/ry)**2)<=1
    raw=12+90*ndimage.gaussian_filter((tract & (x*p>=.22)).astype("f4"),.7)
    np.save(tmp_path/"cap-roi-ch1.npy",raw)
    meta={"ims":"test.ims","origin_xyz_mm":[0.,0.,0.],"pitch_xyz_mm":[p]*3,"shape_zyx":list(raw.shape)}
    roi=tmp_path/"roi.json"
    roi.write_text(json.dumps(meta))
    guide=[.26,1.38,1.1]
    mid=tmp_path/"mid.json"
    mid.write_text(json.dumps(dict(ims="test.ims",guide_xyz_mm=guide,accepted=True,
                                   subgroup_predictions_x_mm=[.24]*4)))
    geometry=dict(ims="test.ims",ims_channel_id=1,fitted_pitch_um=40,fitted_first_center_um_xyz=[0.]*3)
    zz,yy,xx=np.ogrid[:64,:88,:16]
    labels=np.broadcast_to((((zz*.04-guide[2])/rz)**2+
                            (np.minimum(yy*.04-guide[1]-ry,0)/ry)**2<=1),(64,88,16)).astype("u1")*67
    result=structural_tip(roi,mid,guide,geometry,labels)
    assert not result["accepted"]
    segment=result["midplane_segment"]
    assert segment["x_offsets_mm"]==[0.,.04,.08]
    np.testing.assert_allclose(segment["specimen_xyz_mm"],[.24,tip_y,tip_z],atol=.045)


def test_optical_point_can_move_laterally_under_a_three_axis_derivative_bound():
    shape=(41,43,45)
    pitch=.1
    point=np.array([2.2,2.1,2.])
    move=np.array([.15,-.20,.08])
    field,bound,scale=landmark_field(shape,pitch,np.ones(shape,bool),[point],[move],
                                     radius=2.,lateral=True)
    np.testing.assert_allclose(field[20,21,22],move*scale)
    assert bound<=.800001
