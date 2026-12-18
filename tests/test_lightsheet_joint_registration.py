import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.joint_anatomy import Contacts
from lightsheet.joint_registration import canonical_frame, solve_field
from lightsheet.ventricular_surface import optical_compartment


def test_flipped_permuted_frame_preserves_native_physical_points():
    raw = np.arange(4*5*6).reshape(4,5,6)
    origin = np.array([3.,17.,9.])
    view,first,direction = canonical_frame(raw,origin,.25,"ria")
    assert view.shape==(5,6,4)
    for k in ((0,0,0),(1,3,2),(4,5,3)):
        at = np.argwhere(raw==view[k])[0][::-1]
        assert np.allclose(origin+at*.25,first+direction@(np.array(k[::-1])*.25))
    with pytest.raises(ValueError):
        canonical_frame(raw,origin,.25,"rrp")


def test_one_field_changes_width_preserves_midpoint_and_ignores_unknown_directions():
    p = .05
    usable = np.ones((45,51,71),bool)
    usable[:,:,:3] = False
    clear = ndimage.distance_transform_edt(usable)*p
    obs = Contacts(p,usable)
    zy = np.indices((17,17)).reshape(2,-1).T+13
    for name,x,d in (("entry",24,-.14),("exit",36,.14)):
        obs.add(name,np.column_stack((zy,np.full(len(zy),x))),[0,0,1],d,1)
    field,h,support,_ = solve_field(obs,clear,9.)
    ix = np.array([[20,20,x] for x in (24,30,36)]).T*p/h
    pull = ndimage.map_coordinates(field[...,2],ix,order=1)
    assert pull[0]<-.05 and pull[2]>.05 and abs(pull[1])<.025
    assert np.max(abs(field[...,:2]))==0
    assert np.any(support==1) and np.any(support==2)
    assert np.all(field[support==3]==0) and np.all(field[support==0]==0)
    # Repeated samples in the same family and cells carry the same evidence.
    obs.parts += obs.parts[:1]
    doubled = solve_field(obs,clear,9.)[0]
    np.testing.assert_allclose(doubled,field,atol=1.e-6)


def test_medial_step_is_separately_verified_from_structural_intensity():
    raw = np.full((9,11,130),85.)
    raw[:,:,44:72] = 12
    walls = optical_compartment(raw,[.05,.05,.025])
    assert walls["supported"].all() and walls["exit_supported"].all()
    np.testing.assert_allclose(walls["exit"],71.5,atol=1)
    assert not optical_compartment(raw*0,[.05,.05,.025])["exit_supported"].any()
