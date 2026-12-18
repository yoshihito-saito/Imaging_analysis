"""Detect a rounded callosal terminus in co-calibrated, fine two-channel sagittal slabs."""
from pathlib import Path
import json
import numpy as np
from scipy import ndimage


def end_arc(plane, guide_zy, pitch_zy, radii):
    """Score the sustained contrast on the central, dorsal and ventral parts of a curved rim."""
    pitch=np.asarray(pitch_zy,float)
    image=ndimage.gaussian_filter(np.log1p(np.maximum(plane,0).astype("f4")), .026/pitch)
    off=np.arange(-.60,.6001,.025)
    zz,yy=np.meshgrid(off,off,indexing="ij")
    points=np.stack((zz,yy),axis=-1)+guide_zy
    valid=np.hypot(zz,yy)<=.60
    theta=np.deg2rad(np.linspace(-72,72,15))
    score=np.full(valid.shape,-np.inf)
    for rz,ry in radii:
        arc=np.stack((rz*np.sin(theta),ry*(1-np.cos(theta))),axis=-1)
        inward=np.stack((-np.sin(theta)/rz,np.cos(theta)/ry),axis=-1)
        inward/=np.linalg.norm(inward,axis=1,keepdims=True)
        loc=points[:,:,None,:]+arc
        signs=[]
        for distance in (.048,.112):
            a=ndimage.map_coordinates(image,np.moveaxis((loc+distance*inward)/pitch,-1,0),order=1,mode="constant",cval=np.nan)
            b=ndimage.map_coordinates(image,np.moveaxis((loc-distance*inward)/pitch,-1,0),order=1,mode="constant",cval=np.nan)
            diff=a-b
            signs.append(diff/np.hypot(.28,diff))
        values=np.minimum(*signs)
        # A straight edge crossing only one part of the arc is insufficient.
        sectors=np.stack([v.mean(axis=-1) for v in np.array_split(values,3,axis=-1)])
        value=.6*sectors.mean(axis=0)+.4*sectors.min(axis=0)
        score=np.fmax(score,np.where(valid,value,-np.inf))
    if not np.isfinite(score).any():
        return None
    at=np.unravel_index(score.argmax(),score.shape)
    delta=np.array([zz[at],yy[at]])
    rivals=valid&(np.hypot(zz-delta[0],yy-delta[1])>=.25)
    if not np.isfinite(score[rivals]).any():
        return None
    return dict(delta_zy_mm=delta.tolist(),score=float(score[at]),
                margin=float(score[at]-score[rivals].max()),
                accepted=bool(score[at]>.22 and score[at]-score[rivals].max()>.045
                              and np.linalg.norm(delta)<.575))


def optical_cap(roi_file, guide_xyz_mm, geometry, labels):
    meta=json.loads(Path(roi_file).read_text())
    if meta["ims"]!=geometry["ims"] or meta["channels"]!=[0,1]:
        raise ValueError("Fine optical slab is not the same acquisition and pair of channels.")
    p=np.array(meta["pitch_xyz_mm"])
    origin=np.array(meta["origin_xyz_mm"])
    if np.any(p<=0) or np.max(p)>.0161:
        raise ValueError("The optical cap requires a calibrated slab at 16 µm or finer.")
    volumes=[np.load(Path(roi_file).parent/f"cap-roi-ch{i}.npy",mmap_mode="r") for i in meta["channels"]]
    if any(list(v.shape)!=meta["shape_zyx"] for v in volumes):
        raise ValueError("ROI geometry does not match its array.")
    guide=np.array(guide_xyz_mm)
    g_pitch=geometry["fitted_pitch_um"]/1000
    ix,iy,iz=np.rint((guide-np.array(geometry["fitted_first_center_um_xyz"])/1000)/g_pitch).astype(int)
    region=labels[:,iy+round(.27/g_pitch),ix]==67
    groups,_=ndimage.label(region)
    candidates=np.flatnonzero(region)
    if not len(candidates):
        return dict(accepted=False,reason="missing callosal guide")
    ident=groups[candidates[np.argmin(np.abs(candidates-iz))]]
    rz=np.clip(.5*(groups==ident).sum()*g_pitch,.17,.45)
    radii=[(rz*k,rz*h) for k in (.8,1.,1.2) for h in (.7,1.,1.4)]
    votes=[]
    # A trajectory can move along X. Require agreement between channels at the
    # same physical X, then test continuity of the resulting trajectory.
    for offset in (-.12,-.06,0.,.06,.12):
        x=round((guide[0]+offset-origin[0])/p[0])
        if not 1<=x<volumes[0].shape[2]-1:
            return dict(accepted=False,reason="slab boundary")
        local=(guide-origin)[[2,1]]
        hits=[end_arc(np.median(v[::2,::2,x-1:x+2],axis=2),local,p[[2,1]]*2,radii) for v in volumes]
        consistent=all(h is not None and h["accepted"] for h in hits)
        deltas=np.array([h["delta_zy_mm"] for h in hits if h is not None])
        agreement=float(np.linalg.norm(deltas[0]-deltas[1])) if len(deltas)==2 else None
        votes.append(dict(x_offset_mm=offset,channels=hits,separation_mm=agreement,
                          accepted=bool(consistent and agreement<=.12),
                          shift_zy_mm=deltas.mean(axis=0).tolist() if len(deltas) else None))
    accepted=[v for v in votes if v["accepted"]]
    if not (votes[2]["accepted"] and len(accepted)>=3 and min(v["x_offset_mm"] for v in accepted)<0
            and max(v["x_offset_mm"] for v in accepted)>0):
        return dict(accepted=False,reason="insufficient two-channel support across the guide plane",slices=votes)
    x=np.array([v["x_offset_mm"] for v in accepted])
    delta=np.array([v["shift_zy_mm"] for v in accepted])
    design=np.column_stack((x,np.ones_like(x)))
    line=np.linalg.lstsq(design,delta,rcond=None)[0]
    error=float(np.linalg.norm(design@line-delta,axis=1).max())
    ok=bool(error<=.10 and np.linalg.norm(line[0])<=1.0)
    return dict(accepted=ok,reason="continuous local cap" if ok else "inconsistent 3D cap trajectory",
                shift_zy_mm=line[1].tolist(),max_residual_mm=error,slope_zy=line[0].tolist(),slices=votes)


def structural_tip(roi_file, midplane_file, guide_xyz_mm, geometry, labels):
    """Confirm the Ch2 arc with a contiguous bright tract and threshold-stable caudal edge."""
    plane=json.loads(Path(midplane_file).read_text())
    if plane["ims"]!=geometry["ims"] or not np.allclose(plane["guide_xyz_mm"],guide_xyz_mm):
        raise ValueError("Off-target midplane and anatomical guide refer to different inputs.")
    if not plane["accepted"] or len(plane["subgroup_predictions_x_mm"])!=4:
        return dict(accepted=False,reason="unsupported off-target midplane")
    xmid=float(np.median(plane["subgroup_predictions_x_mm"]))
    guide=np.asarray(guide_xyz_mm).copy()
    guide[0]=xmid
    meta=json.loads(Path(roi_file).read_text())
    if meta["ims"]!=geometry["ims"] or geometry["ims_channel_id"]!=1:
        raise ValueError("Expected the calibrated structural Ch2 ROI from the same acquisition.")
    origin=np.asarray(meta["origin_xyz_mm"])
    p=np.asarray(meta["pitch_xyz_mm"])
    raw=np.load(Path(roi_file).parent/"cap-roi-ch1.npy",mmap_mode="r")
    if list(raw.shape)!=meta["shape_zyx"] or np.max(p)>.0161 or np.any(p<=0):
        raise ValueError("Unexpected ROI grid or physical units.")
    coarse_pitch=geometry["fitted_pitch_um"]/1000
    ix,iy,iz=np.rint((guide-np.array(geometry["fitted_first_center_um_xyz"])/1000)/coarse_pitch).astype(int)
    col=labels[:,iy+round(.27/coarse_pitch),ix]==67
    cc,_=ndimage.label(col)
    occupied=np.flatnonzero(col)
    if not len(occupied):
        return dict(accepted=False,reason="missing guide")
    component=cc[occupied[np.argmin(np.abs(occupied-iz))]]
    rz=np.clip((cc==component).sum()*coarse_pitch/2,.17,.45)
    radii=[(rz*a,rz*b) for a in (.8,1.,1.2) for b in (.7,1.,1.4)]
    ycoord=origin[1]+p[1]*np.arange(raw.shape[1])
    votes=[]
    for off in (-.08,-.04,0.,.04,.08):
        x=round((xmid+off-origin[0])/p[0])
        if not 1<=x<raw.shape[2]-1:
            return dict(accepted=False,reason="midplane outside slab")
        image=np.median(raw[:,:,x-1:x+2],axis=2)
        arc=end_arc(image[::2,::2],(guide-origin)[[2,1]],p[[2,1]]*2,radii)
        vote=dict(offset_x_mm=off,arc=arc,accepted=False)
        votes.append(vote)
        if arc is None or not arc["accepted"]:
            continue
        z,y=guide[[2,1]]+arc["delta_zy_mm"]
        zz=int(round((z-origin[2])/p[2]))
        r=max(1,round(.032/p[2]))
        profile=ndimage.gaussian_filter1d(np.median(np.log1p(image[zz-r:zz+r+1].astype("f4")),axis=0),.020/p[1])
        inside=(ycoord>=y+.12)&(ycoord<=y+.40)
        outside=(ycoord>=y-.20)&(ycoord<=y-.08)
        bright=np.median(profile[inside])
        dark=np.median(profile[outside])
        if bright-dark<.28:
            continue
        bounds=[]
        for fraction in (.30,.50,.70):
            solid=profile>=dark+fraction*(bright-dark)
            groups,_=ndimage.label(solid)
            seed=int(round((y+.23-origin[1])/p[1]))
            if groups[seed]==0:
                continue
            selected=np.flatnonzero(groups==groups[seed])
            if ycoord[selected[-1]]<y+.32:
                continue
            bounds.append(float(ycoord[selected[0]]))
        vote["ch2_threshold_edges_y_mm"]=bounds
        if len(bounds)==3 and np.ptp(bounds)<=.08 and abs(np.median(bounds)-y)<=.09:
            vote.update(accepted=True,target_zy_mm=[float(z),float(np.median(bounds))])
    good=[v for v in votes if v["accepted"]]
    central=votes[2]
    segment=None
    # Report support for the observable midplane point separately from support
    # for a single displacement on both sides of the midplane.
    for neighborhood in (votes[:3],votes[1:4],votes[2:]):
        if all(v["accepted"] for v in neighborhood):
            shifts=np.array([v["target_zy_mm"] for v in neighborhood])
            if np.max(np.linalg.norm(np.diff(shifts,axis=0),axis=1))<=.08:
                z,y=central["target_zy_mm"]
                segment=dict(specimen_xyz_mm=[xmid,y,z],x_offsets_mm=[v["offset_x_mm"] for v in neighborhood])
                break
    if len(good)<3 or not central["accepted"] or not any(v["offset_x_mm"]<0 for v in good) or not any(v["offset_x_mm"]>0 for v in good):
        return dict(accepted=False,reason="uncorroborated bilateral structural tip",slices=votes,midplane_segment=segment)
    design=np.array([[v["offset_x_mm"],1.] for v in good])
    zy=np.array([v["target_zy_mm"] for v in good])
    line=np.linalg.lstsq(design,zy,rcond=None)[0]
    residual=float(np.max(np.linalg.norm(design@line-zy,axis=1)))
    ok=bool(residual<=.08 and np.linalg.norm(line[0])<=1.)
    return dict(accepted=ok,reason="independent midplane and continuous Ch2 tract edge" if ok else "discontinuous structural tip",
                specimen_xyz_mm=[xmid,float(line[1,1]),float(line[1,0])],slices=votes,max_residual_mm=residual,
                midplane_segment=segment)
