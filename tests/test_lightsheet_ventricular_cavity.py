import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.joint_anatomy import Contacts
from lightsheet.joint_registration import pair_equations, solve_field
from lightsheet.ventricular_cavity import cavity_contacts, optical_cavity, surface_pairs


def test_inflated_roof_and_medial_wall_give_inward_pull_but_lateral_face_stays():
    z,y,x = np.indices((58,65,67))
    atlas = ((z-30)/10)**2+((y-32)/17)**2+((x-35)/11)**2<1
    lumen = ((z-27)/13)**2+((y-32)/17)**2+((x-33)/13)**2<1
    image = np.where(lumen,12,90).astype(float)
    # Bright inclusion fully surrounded by fluid and a disconnected dark distractor.
    image[(z-27)**2+(y-32)**2+(x-33)**2<4]=72
    image[(z-20)**2+(y-13)**2+(x-32)**2<7]=8
    domain = np.ones_like(atlas)
    optical,raw = optical_cavity(image,atlas,domain,.06,10.)
    assert optical[27,32,33] and not optical[20,13,32]
    assert 2*(optical&lumen).sum()/(optical.sum()+lumen.sum())>.94
    points,n,offset,w = surface_pairs(optical,atlas,domain,raw,.06,10.)
    for axis,sign,lo,hi in ((0,-1,-.42,-.19),(2,-1,-.35,-.07),(2,1,-.09,.09)):
        picked = n[:,axis]*sign>.92
        assert picked.sum()>=5
        assert lo<np.median(offset[picked])<hi
    assert np.all((w>0)&(w<=1))


def test_bilateral_components_keep_identity_with_missing_contrast_on_one_side():
    z,y,x = np.indices((48,53,88))
    l = ((z-24)/8)**2+((y-28)/12)**2+((x-27)/7)**2<1
    rr = ((z-24)/8)**2+((y-28)/12)**2+((x-61)/7)**2<1
    lab = np.full(l.shape,197,dtype="u1")
    lab[l|rr] = 33
    raw = np.where(l,12.,80.)
    tissue = np.ones_like(l)
    obs = Contacts(.06,tissue)
    optical,guide = cavity_contacts(obs,raw,lab,tissue,88-x,44.,10)
    assert set(np.unique(guide))=={0,1,2}
    assert set(np.unique(optical))=={0,1}
    assert set(obs.arrays()[0])=={"cavity_left"}
    empty,_ = optical_cavity(raw*0,guide!=0,tissue,.06,10)
    assert not empty.any()


def test_truncated_domain_does_not_supply_a_false_midline_face():
    z,y,x = np.indices((41,43,45))
    mask = ((z-20)**2+(y-20)**2+(x-22)**2<130)&(x>21)
    valid = x>21
    raw = ndimage.gaussian_filter(np.where(mask,2.,5.),.6)
    pts,n,_,_ = surface_pairs(mask,mask,valid,raw,.08,10)
    assert len(pts)>10
    assert not np.any((pts[:,2]<23)&(n[:,2]<-.8))


def test_coupled_width_cancels_translation_and_abstains_on_missing_partner():
    names = np.array(["section_left_lateral","section_left_medial","section_right_medial",
                      "section_right_lateral","section_left_medial"])
    pts = np.array([[8,10,3],[8,10,7],[8,10,15],[8,10,20],[8,11,7]],float)
    normals = np.array([[0,0,-1],[.6,0,.8],[0,0,-1],[0,0,1],[0,0,1]])
    diff,pairs,titles = pair_equations(names,pts,normals)
    np.testing.assert_allclose(diff@(normals[:,2]*.2),0,atol=1.e-12)
    assert len(pairs)==3 and 4 not in pairs
    change = diff@(normals[:,2]*[0.,-.15,.15,0.,0.])
    assert change[titles=="interventricular_width"]>0
    assert (change[titles!="interventricular_width"]<0).all()


def test_cavity_coupling_measures_both_sides_of_a_three_dimensional_septum():
    z,y,x = np.indices((45,51,81))
    atlas = np.full(z.shape,197,dtype="u1")
    fluid = np.zeros(z.shape,bool)
    for centre,shift in ((24,1),(56,-1)):
        atlas[((z-22)/8)**2+((y-25)/13)**2+((x-centre)/7)**2<1] = 33
        fluid |= ((z-22)/8)**2+((y-25)/13)**2+((x-centre-shift)/8)**2<1
    ok = np.ones(z.shape,bool)
    obs = Contacts(.07,ok)
    cavity_contacts(obs,np.where(fluid,10.,80.),atlas,ok,80-x,40.,10,coupled=True)
    field,h,_,report = solve_field(obs,np.full(z.shape,2.),10,coupled=True)
    assert report["pair_counts"]["interventricular_width"]>0
    xpull = ndimage.map_coordinates(field[...,2],np.array([[22,25,33],[22,25,47]]).T*.07/h,order=1)
    assert xpull[0]<0<xpull[1]
