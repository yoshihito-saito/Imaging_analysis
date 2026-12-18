import json

import numpy as np
import pytest
from scipy import ndimage
import tifffile

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from lightsheet.sagittal_landmarks import _symmetry_x, atlas_template, detect, inverse_pose, landmark_field, match_sagittal
from lightsheet.surface_registration import affine_from_specimen
from lightsheet.surface_registration_qc import plane_scores


def test_landmark_definitions_and_ch2_detection():
    p = .05
    z,y = np.indices((100,120))
    ac = ((z-46)/7)**2+((y-65)/5)**2 <= 1
    cc = (abs(z-23-.004*(y-51)**2) < 3) & (y>21) & (y<85)
    ids = np.where(ac,36,np.where(cc,67,0))
    centre, contour,normals = atlas_template(ids,"commissure",p)
    np.testing.assert_array_equal(centre, [46,65])
    end, tail, _ = atlas_template(ids,"splenium",p)
    assert end[1]==84 and tail[:,1].min() >= -1.10
    ch = ndimage.gaussian_filter(100+400.*np.roll(ac,(-5,7),axis=(0,1)),.7)
    # Weak texture supplies a nonuniform background in the search region.
    ch += 2*np.cos(y/5)+1.5*np.sin(z/4)
    hit = match_sagittal(ch,centre,contour,normals,p)
    assert hit["confident"]
    np.testing.assert_allclose(hit["zy"], centre+[-5,7],atol=1)
    assert match_sagittal(np.full_like(ch,50.),centre,contour,normals,p) is None
    repeated=100.+350.*(np.roll(ac,10,axis=1)|np.roll(ac,-10,axis=1))+2*np.sin(z/4)
    assert not match_sagittal(repeated,centre,contour,normals,p)["confident"]


def test_caudal_cap_and_independent_white_matter_scoring():
    p=.05
    z,y=np.indices((110,150))
    cc=((z-42-.002*(y-63)**2)/7)**2+((y-61)/35)**2<=1
    labels=np.where(cc,67,4)
    end,tail,normal=atlas_template(labels,"splenium",p)
    image=ndimage.gaussian_filter(100+250.*np.roll(cc,(4,-5),axis=(0,1)),.7)+3*np.sin(y/6)
    hit=match_sagittal(image,end,tail,normal,p)
    assert hit["confident"]
    np.testing.assert_allclose(hit["zy"],end+[4,-5],atol=1)
    # The additional white-matter proxy measures its requested WHS ID.
    # Supply a visible tissue exterior as required by the joint QC readout.
    tissue=(z>5)&(z<104)&(y>6)&(y<144)
    separate=np.where(tissue,labels,0)
    separate[70:83,60:85]=59
    q=plane_scores(image,tissue,separate,p,regions={"fimbria":(59,)})
    assert set(q["internal"])=={"fimbria"} and q["internal"]["fimbria"]["pixels"]>=20
    mid,info=_symmetry_x(np.ones((53,64,60)),[29,33,24],p)
    assert mid is None and info["reason"]=="weak symmetry"


def test_physical_pull_and_surface_protection():
    aff=sitk.AffineTransform(3)
    aff.SetMatrix([0,-1.1,0,0,0,1.2,-.9,0,0])
    aff.SetTranslation([12,3,11])
    point=np.array([4.,3.,2.])
    target=aff.TransformPoint(point)
    recovered,j=inverse_pose(aff,aff,np.array(target),.05)
    np.testing.assert_allclose(recovered,point)
    np.testing.assert_allclose(j,np.linalg.inv(np.reshape(aff.GetMatrix(),(3,3))),atol=1e-10)
    shape=(45,66,81)
    domain=np.ones(shape,bool)
    domain[:8]=False
    field,bound,scale=landmark_field(shape,.1,domain,[[4,3,2]],[[.5,-.2,.3]])
    np.testing.assert_allclose(field[20,30,40],[0,-.2,.3],atol=.01)
    assert not field[...,0].any() and not field[:10].any() and bound<1 and scale>0


def test_detect_from_separate_calibrated_volumes_and_mask(tmp_path):
    p=.06
    z,y,x=np.indices((99,144,77))
    mid=38
    ac=((z-62)/7)**2+((y-93)/5)**2<1
    cc=((z-32)/6)**2+((y-57)/22)**2<1
    ids=np.where(ac,36,np.where(cc,67,4)).astype("u2")
    template=sitk.GetImageFromArray(ids[:,::-1,::-1].transpose(2,0,1).copy())
    template.SetSpacing([p]*3)
    template.SetDirection(np.diag([-1.,-1.,1.]).ravel())
    parent=tmp_path/"base"
    native=parent/"brainreg/niftyreg"
    native.mkdir(parents=True)
    sitk.WriteImage(template,str(native/"annotations.nii"))
    np.savetxt(native/"affine_matrix.txt",np.eye(4))
    surf=tmp_path/"surface"
    surf.mkdir()
    ras=np.diag([p,p,p,1.])
    ras[0,3]=-p*mid
    g=dict(fitted_shape_zyx=list(ids.shape),fitted_first_center_um_xyz=[0.]*3,fitted_pitch_um=1000*p)
    tf=affine_from_specimen(g,"spl",np.eye(4))
    sitk.WriteTransform(tf,str(surf/"specimen_to_atlas.h5"))
    meta=dict(parent=str(parent),status="complete",orientation_zyx="spl",geometry=g,
              method="affine plus intensity/surface 3D B-spline",valid=None,
              atlas_source=dict(native_ras_affine_mm=ras.tolist(),excluded_id=76))
    manifest=surf/"registration.json"
    manifest.write_text(json.dumps(meta))
    rng=np.random.default_rng(423)
    # Independent bilateral texture identifies the midline in an image
    # whose translated landmarks otherwise extend uniformly across ML.
    texture=ndimage.gaussian_filter(rng.normal(size=(99,144,mid+1)),(.8,.8,0))[:,:,abs(np.arange(77)-mid)]
    raw=200+25*texture+500*ndimage.gaussian_filter(np.roll((ids!=4).astype(float),(3,-4),(0,1)),(.7,.7,0))
    tifffile.imwrite(parent/"structural.tiff",raw.astype("u2"),photometric="minisblack")
    result=detect(surf,tmp_path/"detected")
    for site in result["sites"].values():
        assert site["accepted"] and site["mid_x"]==mid
        move=(np.array(site["specimen_xyz_mm"])-site["guide_xyz_mm"])/p
        np.testing.assert_allclose(move,[0,-4,3],atol=1)
    mask=sitk.GetImageFromArray(np.zeros(ids.shape,"u1"))
    mask.SetSpacing([p]*3)
    sitk.WriteImage(mask,str(tmp_path/"invalid.mha"))
    meta["valid"]=str(tmp_path/"invalid.mha")
    manifest.write_text(json.dumps(meta))
    rejected=detect(surf,tmp_path/"masked")
    for site in rejected["sites"].values():
        assert not site["accepted"] and "invalid-data mask" in site["reason"]


def test_shape_fit_composes_supported_landmarks_with_the_parent(tmp_path, monkeypatch):
    from lightsheet import anatomical_shape_registration as registration

    # Fix the measured shift to isolate the direction and composition of the pull.
    def detect_bundle(raw, labels, guide, ids, pitch, posterior_tip):
        if posterior_tip:
            return dict(accepted=False, reason="unresolved tip")
        return dict(accepted=True, shift_zy_mm=[-.3, -.3])

    monkeypatch.setattr(registration, "bundle_shift", detect_bundle)
    surf=tmp_path/"surface"
    native=tmp_path/"base"/"brainreg"/"niftyreg"
    native.mkdir(parents=True)
    surf.mkdir()
    p=.10
    shape=(61,73,67)
    g=dict(fitted_first_center_um_xyz=[0]*3,fitted_pitch_um=p*1000,fitted_shape_zyx=shape)
    z,y,x=np.indices(shape)
    domain=((x-32)/30)**2+((y-35)/34)**2+((z-30)/28)**2<1
    ids=np.where(domain, np.where((y>30)&(z<32),36,4),0).astype("u2")
    tifffile.imwrite(surf/"labels.tiff",ids,photometric="minisblack")
    tifffile.imwrite(native.parent.parent/"structural.tiff", ids, photometric="minisblack")
    atlas=sitk.GetImageFromArray(np.roll(ids,2,axis=2))
    atlas.SetSpacing([p]*3)
    atlas.SetDirection(np.diag([-1.,-1.,1.]).ravel())
    sitk.WriteImage(atlas,str(native/"annotations.nii"))
    tf=sitk.TranslationTransform(3,[2*p,0,0])
    sitk.WriteTransform(tf,str(surf/"specimen_to_atlas.h5"))
    observed=sitk.GetImageFromArray(domain.astype("u1"))
    observed.SetSpacing([p]*3)
    mask=tmp_path/"mask.mha"
    sitk.WriteImage(observed,str(mask))
    meta=dict(status="complete",geometry=g,atlas_source=dict(excluded_id=76),parent=str(native.parent.parent),
              observed=str(mask),valid=None,orientation_zyx="spl",labels_in_specimen="labels.tiff")
    (surf/"registration.json").write_text(json.dumps(meta))
    d=dict(surface=str(surf),geometry=g,atlas_source=meta["atlas_source"],sites={
        "commissure":dict(guide_xyz_mm=[3.3,3.3,3.3]),
        "splenium":dict(guide_xyz_mm=[3.3,1.5,3.3])})
    path=tmp_path/"detections.json"
    path.write_text(json.dumps(d))
    output=tmp_path/"result"
    m=registration.fit(surf,path,output)
    assert m["bundle_evidence"]["commissure"]["accepted"]
    assert not m["bundle_evidence"]["splenium"]["accepted"]
    got=tifffile.imread(output/m["labels_in_specimen"])
    assert set(np.unique(got))=={0,4,36}
    np.testing.assert_array_equal(got>0,ids>0)
    saved=sitk.ReadTransform(str(output/"specimen_to_atlas.h5"))
    mapped=saved.TransformPoint([3.3,3.,3.])
    np.testing.assert_allclose(mapped,[3.5,3.3,3.3],atol=.012)
    source=np.roll(ids,2,axis=2)
    for zz,yy,xx in ((30,30,32),(29,29,31),(27,33,30),(50,40,20)):
        pos=np.array([xx,yy,zz])*p
        idx=np.rint(np.array(saved.TransformPoint(pos))/p).astype(int)[::-1]
        assert got[zz,yy,xx]==source[tuple(idx)]
