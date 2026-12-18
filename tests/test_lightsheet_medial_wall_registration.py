import numpy as np
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.medial_wall_registration import build_side_pull, medial_landmarks


def example():
    shape = (11,21,65)
    x = np.indices(shape)[2]
    atlas = (x>=17)&(x<29)
    labels = np.where(x<17,197,np.where(atlas,33,40))
    optical = (x>=17)&(x<34)
    return labels,atlas,optical,np.where(optical,1.,3.),np.ones(shape,bool)


def test_match_direction_on_holdout_and_strictly_fixed_striatum():
    lab,atlas,fluid,img,ok = example()
    train = np.ones(lab.shape[1],bool)
    train[10] = False
    walls,w = medial_landmarks(lab,atlas,fluid,img,ok,train,.05,10.)
    assert np.isfinite(walls[5,4,2]) and not np.isfinite(walls[:,10,2]).any()
    shift,observed,used = build_side_pull(walls,w,ok & (lab!=197),.05,10.)
    assert not observed[:,10].any() and used[5,10]
    assert abs(np.interp(33.5,np.arange(65),shift[5,10])+5)<.3
    assert not shift[:,:,:19].any()
    assert (np.diff(shift,axis=2)>-1).all()
    assert not shift[:,:,-2:].any()


def test_blank_missing_or_outside_fixed_interval_supplies_no_control():
    lab,atlas,fluid,img,ok = example()
    train = np.ones(lab.shape[1],bool)
    for mask,raw in ((fluid,img*0),(fluid*False,img)):
        walls,w = medial_landmarks(lab,atlas,mask,raw,ok,train,.05,10.)
        field,anchors,used = build_side_pull(walls,w,ok,.05,10.)
        assert not (field.any() or anchors.any() or used.any())
    walls,w = medial_landmarks(lab,atlas,fluid,img,ok,train,.05,10.)
    ok[:,:,31:34] = False
    field,anchors,_ = build_side_pull(walls,w,ok,.05,10.)
    assert not field.any() and not anchors.any()


def test_two_hemispheres_can_shrink_tissue_without_common_translation():
    lab,atlas,fluid,img,ok = example()
    train = np.ones(lab.shape[1],bool)
    for sign in (-1,1):
        walls,w = medial_landmarks(lab,atlas,fluid,img,ok,train,.05,10.)
        side,_,_ = build_side_pull(walls,w,ok & (lab!=197),.05,10.)
        world = sign*side[:,:,::sign]
        assert (np.diff(world,axis=2)>-1).all()
        assert np.sign(world[5,8,33 if sign==1 else lab.shape[2]-34])==-sign


def test_corroboration_uses_three_real_contiguous_ap_planes_without_crossing_holdout():
    lab,atlas,fluid,img,ok = example()
    train = np.zeros(lab.shape[1],bool)
    train[4:7] = True
    train[10:12] = True
    train[13] = True
    walls,_ = medial_landmarks(lab,atlas,fluid,img,ok,train,.039,15.4)
    assert np.isfinite(walls[:,4:7,2]).all()
    assert not np.isfinite(walls[:,7:,2]).any()
