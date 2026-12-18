"""Match a specimen silhouette and bilaterally supported commissural shapes in 3D."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import SimpleITK as sitk
import tifffile

from .sagittal_landmarks import landmark_field
from .optical_cap import structural_tip
from .surface_registration import _support_image, canonical_image, sample, save_json


def bundle_shift(raw, labels, guide_xyz_vox, ids, pitch, posterior_tip=False):
    """Locate a bright bundle by directed inside/outside contrast across both half-slabs."""
    center = np.asarray(guide_xyz_vox)[::-1]
    # Each crop extends beyond the largest allowed displacement in every searched direction.
    lo = np.maximum(0,np.floor(center - np.array([2.6,2.9,.65])/pitch).astype(int))
    hi = np.minimum(raw.shape,np.ceil(center + np.array([2.6,2.9,.65])/pitch).astype(int)+1)
    box = tuple(slice(a,b) for a,b in zip(lo,hi))
    img = np.log1p(raw[box].astype("f4"))
    bundle = np.isin(labels[box],ids)
    if not bundle.any():
        return dict(accepted=False,reason="empty guide")
    smooth = ndimage.gaussian_filter(bundle.astype("f4"),1.5)
    points = np.argwhere(bundle & ~ndimage.binary_erosion(bundle))
    rel = (points + lo - center)*pitch
    z,y,x = rel.T
    eligible = (np.abs(z)<.72) & (np.abs(x)<.43) & (np.abs(x)>.06)
    eligible &= ((y>-.28)&(y<.95)) if posterior_tip else (np.abs(y)<.7)
    points = points[eligible]
    if not len(points):
        return dict(accepted=False,reason="empty boundary")
    normals = -np.stack([g[tuple(points.T)] for g in np.gradient(smooth)],axis=1)
    keep = np.linalg.norm(normals[:,:2],axis=1) > .09
    points,normals = points[keep], normals[keep]
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-6)
    span = round(.94/pitch)
    rr,cc = np.mgrid[-span:span+1,-span:span+1]
    shifts = np.stack((rr,cc),axis=-1)
    disk = rr*rr+cc*cc<=span*span
    # Signed differences along each boundary normal, clipped to limit influence of dark clefts.
    # Evaluate offsets via summed shifted patches, avoiding repeated interpolation per point.
    center_grid = np.array(img.shape)
    shell = .10/pitch
    half_scores = []
    for side in (-1,1):
        # Keep filtering and both normal samples inside this half-slab. Near
        # the midline, smoothing the full image leaks evidence into a missing half.
        split = center[2]-lo[2]
        start_x = int(np.floor(split))+1 if side>0 else 0
        end_x = img.shape[2] if side>0 else int(np.ceil(split))
        half_image = ndimage.gaussian_filter(img[:,:,start_x:end_x],1.05)
        groups = []
        for direction in range(4):
            angle = (np.floor((np.arctan2(normals[:,0],normals[:,1])+np.pi+np.pi/4)/(np.pi/2)).astype(int)%4)
            selected = (side*(points[:,2]+lo[2]-center[2])>0)&(angle==direction)
            pts, ns = points[selected], normals[selected]
            if len(pts)<5:
                continue
            # Deterministic sampling over the full anatomical face.
            indices = np.linspace(0,len(pts)-1,min(48,len(pts))).astype(int)
            pts,ns = pts[indices],ns[indices]
            locations = pts[None,None,:,:] + np.pad(shifts,((0,0),(0,0),(0,1)))[:,:,None,:]
            if np.any(locations.min(axis=(0,1,2))-shell<0) or np.any(locations.max(axis=(0,1,2))+shell>=center_grid):
                return dict(accepted=False,reason="field of view truncates search")
            locations[:,:,:,2] -= start_x
            a = ndimage.map_coordinates(half_image,np.moveaxis(locations-shell*ns,-1,0),order=1,mode="nearest")
            b = ndimage.map_coordinates(half_image,np.moveaxis(locations+shell*ns,-1,0),order=1,mode="nearest")
            contrast=a-b
            groups.append(np.mean(contrast/np.hypot(contrast,.20),axis=2))
        if len(groups)<3:
            return dict(accepted=False,reason="insufficient oriented surfaces")
        half_scores.append(np.mean(groups,axis=0))
    mean = np.mean(half_scores,axis=0)
    mean[~disk] = -np.inf
    loc = np.unravel_index(mean.argmax(),mean.shape)
    delta = shifts[loc]
    rival = disk & (np.linalg.norm(shifts-delta,axis=-1)*pitch>=.30)
    margin = float(mean[loc]-mean[rival].max())
    votes = np.array([shifts[np.unravel_index(np.argmax(np.where(disk,s,-np.inf)),s.shape)] for s in half_scores])
    spread = float(np.linalg.norm(votes[0]-votes[1])*pitch)
    accepted = bool(min(s[loc] for s in half_scores)>.12 and margin>.025 and spread<=.20
                    and np.linalg.norm(delta)<span-1)
    return dict(accepted=accepted,shift_zy_mm=(delta*pitch).tolist(),peak=float(mean[loc]),margin=margin,
                half_slab_votes_zy_mm=(votes*pitch).tolist(),half_slab_separation_mm=spread)


def surface_step(observed, labelled, grid, valid):
    """Solve 3D signed-distance alignment, localized to a collar around the surfaces."""
    pitch = grid.GetSpacing()[0]
    def signed(volume):
        solid = np.empty_like(volume,dtype=bool)
        for y in range(volume.shape[1]):
            solid[:,y,:] = ndimage.binary_fill_holes(volume[:,y,:])
        return ((ndimage.distance_transform_edt(solid)-ndimage.distance_transform_edt(~solid))*pitch).astype("f4")
    fixed, moving = signed(observed), signed(labelled)
    def image(a):
        im = sitk.GetImageFromArray(np.clip(a,-2,2))
        im.CopyInformation(grid)
        return im
    solver = sitk.DemonsRegistrationFilter()
    solver.SetNumberOfIterations(40)
    solver.SetStandardDeviations(.48/pitch)
    proposal = sitk.GetArrayFromImage(solver.Execute(image(fixed),image(moving)))
    depth = np.minimum(np.abs(fixed),np.abs(moving))
    collar = np.clip((2.-depth)/1.25,0,1)
    valid = valid.copy()
    for axis in range(3):
        np.swapaxes(valid,axis,0)[[0,-1]]=False
    frame = np.clip((ndimage.distance_transform_edt(valid)*pitch-.15)/.60,0,1)
    speed = np.linalg.norm(proposal,axis=-1)
    proposal *= (np.minimum(1.,1.2/np.maximum(speed,1e-12))*collar*frame)[...,None]
    return proposal


def incremental_flow(field, grid):
    """Use repeated small pulls so a single steep site does not scale down all motion."""
    pitch = grid.GetSpacing()[0]
    bound = np.linalg.norm([np.abs(np.diff(field[...,c],axis=a)).max()/pitch
                            for c in range(3) for a in range(3)])
    n = max(1,int(np.ceil(bound/.70)))
    im = sitk.GetImageFromArray((field/n).astype("f8"),isVector=True)
    im.CopyInformation(grid)
    step = sitk.DisplacementFieldTransform(im)
    return [step]*n, dict(steps=n, per_step_gradient_bound=float(bound/n))


def fit(surface, detections, output, optical_roi=None, midplane=None):
    surface, output=Path(surface).resolve(),Path(output).resolve()
    if bool(optical_roi)!=bool(midplane):
        raise ValueError("The fine optical slab and independently estimated midplane are a pair.")
    m=json.loads((surface/"registration.json").read_text(encoding="utf-8"))
    guides=json.loads(Path(detections).read_text(encoding="utf-8"))
    g=m["geometry"]
    if (m["status"]!="complete" or m.get("validation_status")=="excluded" or m["atlas_source"]["excluded_id"]!=76
            or g!=guides["geometry"] or m["atlas_source"]!=guides["atlas_source"]
            or Path(guides["surface"]).resolve()!=surface or m["orientation_zyx"]!="spl"):
        raise ValueError("Expected compatible SPL surface fit and native anatomical guides.")
    p=g["fitted_pitch_um"]/1000
    origin=np.array(g["fitted_first_center_um_xyz"])/1000
    raw=tifffile.memmap(Path(m["parent"])/"structural.tiff",mode="r")
    labels=tifffile.memmap(surface/m["labels_in_specimen"],mode="r")
    if raw.shape!=labels.shape or list(labels.shape)!=g["fitted_shape_zyx"]:
        raise ValueError("Mismatched input grids.")
    def grid(n):
        im=sitk.Image([(k-1)//n+1 for k in raw.shape[::-1]],sitk.sitkUInt8)
        im.SetOrigin(origin)
        im.SetSpacing([p*n]*3)
        return im
    output.mkdir(parents=True,exist_ok=False)
    record={k:m[k] for k in ("geometry","parent","observed","valid","orientation_zyx","atlas_source")}
    record.update(status="started",method="3D outer distance and bilateral commissural shape",
                  surface_parent=str(surface),guide_source=str(Path(detections).resolve()),terminal_cap=False,
                  transform="surface(exterior(bundle(specimen XYZ mm))) to native atlas index-axis mm",
                  parameters=dict(working_stride=3,silhouette_iterations=40,silhouette_smoothing_mm=.48,
                                  exterior_speed_cap_mm=1.2,shape_search_mm=.94,shape_step_margin=.025,
                                  shape_min_half_score=.12,shape_max_half_disagreement_mm=.20),
                  software={"SimpleITK":sitk.Version_VersionString(),"numpy":np.__version__})
    save_json(output/"registration.json",record)
    try:
        stride=3
        work=grid(stride)
        obs=_support_image(m["observed"],work,g)
        small=labels[::stride,::stride,::stride]!=0
        valid=_support_image(m["valid"],work,g) if m["valid"] else np.ones_like(obs)
        ext=surface_step(obs,small,work,valid)
        steps,record["exterior_flow"]=incremental_flow(ext,work)
        common=np.zeros_like(obs)
        for y in range(obs.shape[1]):
            common[:,y]=ndimage.binary_fill_holes(obs[:,y]) & ndimage.binary_fill_holes(small[:,y])
        # Only the native anatomical location projected by the parent is read from the
        # guide record. The specimen detections and review marks never enter this solver.
        anchors,moves=[],[]
        optical_site=None
        record["bundle_evidence"]={}
        for name,ids in (("commissure",(36,37)),("splenium",(67,))):
            guide=np.array(guides["sites"][name]["guide_xyz_mm"])
            loc=(guide-origin)/p
            if name=="splenium" and optical_roi:
                if Path(json.loads(Path(midplane).read_text())["surface"]).resolve()!=surface:
                    raise ValueError("Optical midplane and surface parent differ.")
                hit=structural_tip(optical_roi,midplane,guide,g,labels)
                segment=hit.get("midplane_segment")
                if segment and m["valid"]:
                    roi=json.loads(Path(optical_roi).read_text())
                    lo=(np.array(roi["origin_xyz_mm"])-origin)/(p*stride)
                    hi=lo+(np.array(roi["shape_zyx"])[::-1]-1)*np.array(roi["pitch_xyz_mm"])/(p*stride)
                    box=tuple(slice(max(0,int(np.floor(a))),int(np.ceil(b))+1) for a,b in zip(lo[::-1],hi[::-1]))
                    if not valid[box].all():
                        segment=None
                        hit["point_constraint_rejected"]="fine optical slab overlaps invalid tissue"
                if segment:
                    optical_site=np.array(segment["specimen_xyz_mm"])
                    hit["applied_to_midplane_point"]=True
                    hit["point_pull_xyz_mm"]=(guide-optical_site).tolist()
                record["bundle_evidence"][name]=hit
                record["optical_roi"]=str(Path(optical_roi).resolve())
                record["off_target_midplane"]=str(Path(midplane).resolve())
                continue
            hit=bundle_shift(raw,labels,loc,ids,p,posterior_tip=name=="splenium")
            if m["valid"]:
                k=np.rint(loc[::-1]/stride).astype(int)
                pad=np.ceil(np.array([2.6,2.9,.65])/(p*stride)).astype(int)
                if not valid[tuple(slice(max(0,i-j),i+j+1) for i,j in zip(k,pad))].all():
                    hit.update(accepted=False,reason="invalid acquisition region")
            record["bundle_evidence"][name]=hit
            if hit["accepted"]:
                dz,dy=hit["shift_zy_mm"]
                move=np.array([0,dy,dz])
                anchors.append(guide+move-origin)
                moves.append(-move)
        field,bound,scale=landmark_field(obs.shape,p*stride,common&valid,anchors,moves)
        inside=sitk.GetImageFromArray(field,isVector=True)
        inside.CopyInformation(work)
        inner_steps=[sitk.DisplacementFieldTransform(inside)]
        if optical_site is not None:
            # A single finite-support point constraint. Surrounding motion is
            # interpolation, including on the side without a measured trajectory.
            native_guide=np.array(guides["sites"]["splenium"]["guide_xyz_mm"])
            cap_field,cap_bound,cap_scale=landmark_field(obs.shape,p*stride,common&valid,
                [optical_site-origin],[native_guide-optical_site],radius=2.,lateral=True)
            cap_im=sitk.GetImageFromArray(cap_field,isVector=True)
            cap_im.CopyInformation(work)
            inner_steps.append(sitk.DisplacementFieldTransform(cap_im))
            record["optical_local_field"]=dict(radius_mm=2.,bound=cap_bound,scale=cap_scale)
        comp=sitk.CompositeTransform([sitk.ReadTransform(str(surface/"specimen_to_atlas.h5")),
                                      *steps,*inner_steps])
        comp.FlattenTransform()
        native=canonical_image(Path(m["parent"])/"brainreg/niftyreg/annotations.nii",p)
        warped=sample(native,grid(1),comp,categorical=True)
        arr=sitk.GetArrayViewFromImage(warped)
        if not arr.any() or np.any(arr==76):
            raise ValueError("Empty or invalid registered label field.")
        name="registered_atlas_original_orientation.tiff"
        tifffile.imwrite(output/name,arr,photometric="minisblack")
        sitk.WriteTransform(comp,str(output/"specimen_to_atlas.h5"))
        record.update(status="complete",labels_in_specimen=name,label_interpolation="single nearest neighbour",
                      internal_bound=bound,internal_scale=scale)
    except Exception as exc:
        record.update(status="failed",error=str(exc))
        raise
    finally:
        save_json(output/"registration.json",record)
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("surface","detections","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--optical-roi",type=Path,help="Calibrated fine optical slab receipt for the callosal tip.")
    parser.add_argument("--midplane",type=Path,help="Independent off-target reflection estimate paired with --optical-roi.")
    args=parser.parse_args()
    print(json.dumps(fit(**vars(args))["bundle_evidence"]))
